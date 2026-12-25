"""Static binary surgeon for patching cubins inside `.cubin`, `.o`, `.so`, `.fatbin`, and `.whl`.

Supports:
1. Raw `.cubin` (ELF64 with ``e_machine == EM_CUDA``): validates ELF64/EM_CUDA and optional
   ``cubit.disassemble_frozen`` round-trip check.
2. Raw NVIDIA fatbin container (``0xBA55ED50``) and Host ELF64 `.o` / `.so` containing fatbin
   sections (``.nv_fatbin``, ``__nv_relfatbin``, ``.nvFatBinSegment``): locates embedded cubins
   by ``orig_sha256`` via ``sasskit.backend.fatbin`` and supports BOTH equal-size and
   different-size (growing or shrinking) cubin replacements, updating fatbin ``fat_size``,
   member ``padded_size``/``body_size``, containing ELF section ``sh_size``, and cleanly
   shifting subsequent ``sh_offset``s, program headers, and ``e_shoff`` with 8-byte alignment.
3. Python `.whl` (ZIP archive): scans `.so`/`.o`/`.cubin`/`.fatbin` members, patches matching
   members in memory, refreshes matching ``*.dist-info/RECORD`` hashes if present, and writes
   a valid updated `.whl`.
"""

from __future__ import annotations

import base64
import hashlib
import io
import os
import struct
import uuid
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sasskit.backend.cubit_bridge import CubitBridge, canonical_arch
from sasskit.backend.fatbin import (
    EM_CUDA,
    FATBIN_FLAG_COMPRESSED_ANY,
    FATBIN_FLAG_COMPRESSED_LZ4,
    FATBIN_FLAG_COMPRESSED_ZLIB,
    FATBIN_FLAG_COMPRESSED_ZSTD,
    FATBIN_FLAG_COMPRESSED_ZSTD_ANY,
    FATBIN_FLAG_COMPRESSED_ZSTD_CUDA13,
    FATBIN_KIND_ELF,
    FATBIN_MAGIC,
    FATBIN_MAGIC_BYTES,
    FATBIN_SECTION_NAMES,
    FATBIN_WRAPPER_MAGIC,
    FatbinDecompressionError,
    _decompress_member,
    compress_zstd,
    detect_cubin_arch,
    extract_cubins_from_bytes,
    is_elf64,
    parse_elf64_header,
    parse_elf64_sections,
    parse_fatbin_container,
)

SHT_SYMTAB = 2
SHT_RELA = 4
SHT_NOBITS = 8
SHT_DYNSYM = 11

PT_LOAD = 1
PT_PHDR = 6
PF_R = 4

EM_X86_64 = 62
EM_AARCH64 = 183
R_X86_64_64 = 1
R_X86_64_RELATIVE = 8
R_AARCH64_ABS64 = 257
R_AARCH64_RELATIVE = 1027


class PatchError(RuntimeError):
    """Raised when binary patching or round-trip validation fails."""


@dataclass(frozen=True)
class PatchReport:
    """Result summary produced by :func:`patch_binary`."""

    input_path: str
    output_path: str
    container_kind: str
    replacements_applied: int
    orig_size: int
    new_size: int
    verified_roundtrip: bool
    details: list[dict[str, Any]] = field(default_factory=list)


def _align_up(value: int, align: int) -> int:
    if align <= 1:
        return value
    rem = value % align
    return value if rem == 0 else value + (align - rem)


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        with open(tmp, "wb") as fp:
            fp.write(data)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, dest)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _validate_replacement_cubin(
    cubin_bytes: bytes,
    bridge: CubitBridge | None,
) -> dict[str, Any]:
    """Validate that replacement bytes are a valid ELF64 EM_CUDA cubin (+ optional cubit check)."""
    if not is_elf64(cubin_bytes):
        raise PatchError("Replacement cubin is not a valid little-endian ELF64 binary")
    hdr = parse_elf64_header(cubin_bytes)
    if hdr["e_machine"] != EM_CUDA:
        raise PatchError(
            f"Replacement cubin has e_machine={hdr['e_machine']}, expected EM_CUDA ({EM_CUDA})"
        )
    arch = detect_cubin_arch(cubin_bytes)
    info: dict[str, Any] = {
        "arch": arch,
        "kernels": [],
        "cubit_disasm_verified": False,
    }
    if bridge is not None:
        try:
            disasm = bridge.disassemble_frozen(cubin_bytes)
        except Exception as exc:
            raise PatchError(f"cubit disassemble_frozen round-trip check failed: {exc}") from exc
        if not disasm:
            raise PatchError("cubit disassemble_frozen returned zero kernels for replacement cubin")
        info["kernels"] = sorted(disasm.keys())
        info["cubit_disasm_verified"] = True
    return info


def _patch_fatbin_bytes_tracked(
    data: bytes,
    replacements: dict[str, bytes],
    bridge: CubitBridge | None,
    *,
    allow_wildcard: bool,
    location_prefix: str = "fatbin",
    prefer_in_place: bool = False,
) -> tuple[bytes, int, list[dict[str, Any]], dict[int, int]]:
    """Patch concatenated ``0xBA55ED50`` fatbin containers and track container offset shifts.

    Returns ``(new_bytes, applied_count, details, container_offset_map)`` where
    ``container_offset_map`` maps every container's ``old_rel_offset -> new_rel_offset``.
    """
    wildcard_ok = False
    if allow_wildcard and "*" in replacements:
        existing = parse_fatbin_container(data, strict_decompression=False)
        wildcard_ok = len(existing) == 1

    out = bytearray()
    pos = 0
    n = len(data)
    container_idx = 0
    applied = 0
    details: list[dict[str, Any]] = []
    container_offset_map: dict[int, int] = {}

    while pos + 16 <= n:
        (magic,) = struct.unpack_from("<I", data, pos)
        if magic != FATBIN_MAGIC:
            next_hit = data.find(FATBIN_MAGIC_BYTES, pos + 1)
            if next_hit == -1:
                out.extend(data[pos:])
                pos = n
                break
            out.extend(data[pos:next_hit])
            pos = next_hit
            continue

        _magic, version, hdr_size, fat_size = struct.unpack_from("<IHHQ", data, pos)
        if hdr_size < 16 or pos + hdr_size > n:
            raise PatchError(f"Malformed fatbin header at offset {pos}: hdr_size={hdr_size}")

        # Keep container start 8-byte aligned if prior containers grew/shrank
        if len(out) % 8:
            out.extend(b"\x00" * (8 - (len(out) % 8)))

        container_offset_map[pos] = len(out)

        container_end = min(n, pos + hdr_size + fat_size)
        hdr_extra = data[pos + 16 : pos + hdr_size]
        mpos = pos + hdr_size
        member_idx = 0
        new_body = bytearray()

        while mpos + 64 <= container_end:
            (
                kind,
                unk1,
                mhdr_size,
                padded_size,
                compressed_size,
                unk2,
                minor,
                major,
                arch_num,
                name_off,
                name_len,
                flags,
                zero_field,
                decomp_size,
            ) = struct.unpack_from("<HHIQIIHHIIIQQQ", data, mpos)

            if mhdr_size < 64 or mpos + mhdr_size > container_end:
                new_body.extend(data[mpos:container_end])
                mpos = container_end
                break

            payload_start = mpos + mhdr_size
            payload_end = min(container_end, payload_start + padded_size)
            raw_payload = data[payload_start:payload_end]
            mhdr_extra = data[mpos + 64 : mpos + mhdr_size]

            replaced_member = False
            if kind == FATBIN_KIND_ELF and payload_end > payload_start:
                orig_cubin = _decompress_member(
                    raw_payload, flags, compressed_size, decomp_size
                )
                orig_sha = hashlib.sha256(orig_cubin).hexdigest()
                repl_cubin = replacements.get(orig_sha)
                if repl_cubin is None and wildcard_ok:
                    repl_cubin = replacements.get("*")

                if repl_cubin is not None:
                    val_info = _validate_replacement_cubin(repl_cubin, bridge)
                    new_sha = hashlib.sha256(repl_cubin).hexdigest()

                    if flags & FATBIN_FLAG_COMPRESSED_ZLIB:
                        stored = zlib.compress(repl_cubin)
                        if prefer_in_place and _align_up(len(stored), 8) > padded_size:
                            stored_hi = zlib.compress(repl_cubin, level=9)
                            if len(stored_hi) < len(stored):
                                stored = stored_hi
                        new_flags = flags
                        new_comp_size = len(stored)
                        new_decomp_size = len(repl_cubin)
                    elif flags & FATBIN_FLAG_COMPRESSED_ZSTD_ANY:
                        stored = compress_zstd(repl_cubin, level=3)
                        if prefer_in_place and _align_up(len(stored), 8) > padded_size:
                            for lvl in (9, 19):
                                stored_hi = compress_zstd(repl_cubin, level=lvl)
                                if len(stored_hi) < len(stored):
                                    stored = stored_hi
                                if _align_up(len(stored), 8) <= padded_size:
                                    break
                        new_flags = flags  # preserves 0x4000 or 0x8000
                        new_comp_size = len(stored)
                        new_decomp_size = len(repl_cubin)
                    elif prefer_in_place and len(repl_cubin) > padded_size:
                        z_stored = zlib.compress(repl_cubin, level=6)
                        if _align_up(len(z_stored), 8) > padded_size:
                            z_hi = zlib.compress(repl_cubin, level=9)
                            if len(z_hi) < len(z_stored):
                                z_stored = z_hi
                        z_padded_len = _align_up(len(z_stored), 8)
                        if z_padded_len <= padded_size:
                            stored = z_stored
                            new_flags = (
                                flags & ~FATBIN_FLAG_COMPRESSED_ANY
                            ) | FATBIN_FLAG_COMPRESSED_ZLIB
                            new_comp_size = len(z_stored)
                            new_decomp_size = len(repl_cubin)
                        else:
                            zstd_stored: bytes | None = None
                            try:
                                for lvl in (6, 19):
                                    cand = compress_zstd(repl_cubin, level=lvl)
                                    if _align_up(len(cand), 8) <= padded_size:
                                        zstd_stored = cand
                                        break
                            except FatbinDecompressionError:
                                zstd_stored = None
                            if zstd_stored is not None:
                                stored = zstd_stored
                                new_flags = (
                                    flags & ~FATBIN_FLAG_COMPRESSED_ANY
                                ) | FATBIN_FLAG_COMPRESSED_ZSTD_CUDA13
                                new_comp_size = len(zstd_stored)
                                new_decomp_size = len(repl_cubin)
                            else:
                                stored = repl_cubin
                                new_flags = flags & ~FATBIN_FLAG_COMPRESSED_ANY
                                new_comp_size = 0
                                new_decomp_size = 0
                    else:
                        stored = repl_cubin
                        new_flags = flags & ~FATBIN_FLAG_COMPRESSED_ANY
                        new_comp_size = 0
                        new_decomp_size = 0

                    # Rule A (zero-shift in-place): whenever prefer_in_place is set and the
                    # replacement fits in the original member slot, pad back to exact original
                    # padded_size so container byte size changes by 0 bytes and ZERO later
                    # containers shift offset.
                    min_padded_size = _align_up(len(stored), 8)
                    if prefer_in_place and min_padded_size <= padded_size:
                        new_padded_size = padded_size
                    else:
                        new_padded_size = min_padded_size
                    pad_len = new_padded_size - len(stored)
                    new_padded = stored + (b"\x00" * pad_len)

                    new_mhdr = struct.pack(
                        "<HHIQIIHHIIIQQQ",
                        kind,
                        unk1,
                        mhdr_size,
                        new_padded_size,
                        new_comp_size,
                        unk2,
                        minor,
                        major,
                        arch_num,
                        name_off,
                        name_len,
                        new_flags,
                        zero_field,
                        new_decomp_size,
                    )
                    new_body.extend(new_mhdr)
                    new_body.extend(mhdr_extra)
                    new_body.extend(new_padded)

                    applied += 1
                    replaced_member = True
                    details.append(
                        {
                            "location": f"{location_prefix}[{container_idx}:{member_idx}]",
                            "orig_sha256": orig_sha,
                            "new_sha256": new_sha,
                            "orig_cubin_size": len(orig_cubin),
                            "new_cubin_size": len(repl_cubin),
                            "orig_body_size": padded_size,
                            "new_body_size": new_padded_size,
                            "in_place": new_padded_size == padded_size,
                            "arch": val_info["arch"],
                            "cubit_disasm_verified": val_info["cubit_disasm_verified"],
                        }
                    )

            if not replaced_member:
                new_body.extend(data[mpos:payload_end])

            step = mhdr_size + padded_size
            if step == 0:
                break
            mpos += step
            member_idx += 1

        if mpos < container_end:
            new_body.extend(data[mpos:container_end])

        new_chdr = struct.pack("<IHHQ", FATBIN_MAGIC, version, hdr_size, len(new_body))
        out.extend(new_chdr)
        out.extend(hdr_extra)
        out.extend(new_body)

        next_pos = pos + hdr_size + fat_size
        aligned_next = _align_up(next_pos, 8)
        if aligned_next < n and aligned_next > next_pos:
            # Preserve 8-byte inter-container padding only if another container follows
            pad_between = (8 - (len(out) % 8)) % 8
            out.extend(b"\x00" * pad_between)
            next_pos = aligned_next
        if next_pos <= pos:
            break
        pos = next_pos
        container_idx += 1

    if pos < n:
        out.extend(data[pos:])

    return bytes(out), applied, details, container_offset_map


def _patch_fatbin_bytes(
    data: bytes,
    replacements: dict[str, bytes],
    bridge: CubitBridge | None,
    *,
    allow_wildcard: bool,
    location_prefix: str = "fatbin",
    prefer_in_place: bool = False,
) -> tuple[bytes, int, list[dict[str, Any]]]:
    """Patch one or more concatenated ``0xBA55ED50`` fatbin containers in memory."""
    out, applied, details, _offset_map = _patch_fatbin_bytes_tracked(
        data,
        replacements,
        bridge,
        allow_wildcard=allow_wildcard,
        location_prefix=location_prefix,
        prefer_in_place=prefer_in_place,
    )
    return out, applied, details


def _splice_elf64_section(
    elf_bytes: bytes,
    sec_index: int,
    new_sec_bytes: bytes,
) -> bytes:
    """Replace section ``sec_index`` payload in an ELF64 binary, shifting offsets cleanly (8B-aligned)."""
    hdr = parse_elf64_header(elf_bytes)
    shoff = hdr["e_shoff"]
    shentsize = hdr["e_shentsize"]
    shnum = hdr["e_shnum"]
    phoff = hdr["e_phoff"]
    phentsize = hdr["e_phentsize"]
    phnum = hdr["e_phnum"]

    if shoff == 0 or sec_index < 0 or sec_index >= shnum:
        raise PatchError(f"Invalid ELF64 section index {sec_index} (shnum={shnum})")

    # Read raw section headers
    sec_entries: list[tuple[int, int, int, int, int, int, int, int, int, int]] = []
    for idx in range(shnum):
        off = shoff + idx * shentsize
        sec_entries.append(struct.unpack_from("<IIQQQQIIQQ", elf_bytes, off))

    target = sec_entries[sec_index]
    old_off = target[4]
    old_size = target[5]
    old_end = old_off + old_size
    new_size = len(new_sec_bytes)

    if new_size == old_size:
        out = bytearray(elf_bytes)
        out[old_off:old_end] = new_sec_bytes
        return bytes(out)

    # For linked ELF64 binaries with program headers (e.g. ET_DYN .so loaded via dlopen),
    # prefer zero-shift in-place replacement whenever new_size <= old_size so PT_LOAD segments,
    # sh_addr virtual addresses, and __fatBinC_Wrapper_t pointers remain 100% untouched.
    if phnum > 0 and phoff != 0 and new_size < old_size:
        out = bytearray(elf_bytes)
        out[old_off : old_off + new_size] = new_sec_bytes
        out[old_off + new_size : old_end] = b"\x00" * (old_size - new_size)
        return bytes(out)

    # Preserve 8-byte alignment (and any stronger power-of-two alignment of following sections
    # AND following PT_LOAD segments so p_offset % p_align == p_vaddr % p_align for dlopen!).
    align = 8
    for idx, sec in enumerate(sec_entries):
        if idx == sec_index:
            continue
        s_type = sec[1]
        s_off = sec[4]
        s_align = sec[8]
        if s_type != SHT_NOBITS and s_off >= old_end and s_align > align and s_align <= 4096:
            if (s_align & (s_align - 1)) == 0:
                align = s_align
    if phoff != 0 and phnum > 0 and phentsize >= 56:
        for pidx in range(phnum):
            ph_pos = phoff + pidx * phentsize
            p_type, _pf, p_off, _pv, _pp, _pfsz, _pmsz, p_align = struct.unpack_from(
                "<IIQQQQQQ", elf_bytes, ph_pos
            )
            if p_type == 1 and p_off >= old_end and p_align > align and p_align <= 65536:
                if (p_align & (p_align - 1)) == 0:
                    align = p_align

    raw_delta = new_size - old_size
    pad_len = (-raw_delta) % align
    delta = raw_delta + pad_len

    out = bytearray()
    out.extend(elf_bytes[:old_off])
    out.extend(new_sec_bytes)
    if pad_len > 0:
        out.extend(b"\x00" * pad_len)
    out.extend(elf_bytes[old_end:])

    new_shoff = shoff + delta if shoff >= old_end else shoff
    new_phoff = phoff + delta if (phoff != 0 and phoff >= old_end) else phoff

    # Patch ELF64 header e_phoff (+32) and e_shoff (+40)
    struct.pack_into("<Q", out, 32, new_phoff)
    struct.pack_into("<Q", out, 40, new_shoff)

    # Patch section header table entries at new_shoff
    for idx, sec in enumerate(sec_entries):
        sh_pos = new_shoff + idx * shentsize
        if idx == sec_index:
            struct.pack_into("<Q", out, sh_pos + 32, new_size)
        else:
            s_off = sec[4]
            if s_off >= old_end and s_off > 0:
                struct.pack_into("<Q", out, sh_pos + 24, s_off + delta)

    # Patch program headers (if present)
    if new_phoff != 0 and phnum > 0 and phentsize >= 56:
        for pidx in range(phnum):
            ph_pos = new_phoff + pidx * phentsize
            _p_type, _p_flags, p_offset, _p_vaddr, _p_paddr, p_filesz, p_memsz, _p_align = (
                struct.unpack_from("<IIQQQQQQ", out, ph_pos)
            )
            if p_offset <= old_off and p_offset + p_filesz >= old_end:
                struct.pack_into("<Q", out, ph_pos + 32, p_filesz + delta)
                struct.pack_into("<Q", out, ph_pos + 40, p_memsz + delta)
            elif p_offset >= old_end:
                struct.pack_into("<Q", out, ph_pos + 8, p_offset + delta)

    return bytes(out)


def _vaddr_to_file_offset(elf_bytes: bytes | bytearray, vaddr: int) -> int | None:
    """Translate a virtual address to its file offset using ELF64 ``PT_LOAD`` program headers."""
    hdr = parse_elf64_header(bytes(elf_bytes[:64]))
    phoff = hdr["e_phoff"]
    phentsize = hdr["e_phentsize"]
    phnum = hdr["e_phnum"]
    if phoff == 0 or phnum == 0 or phentsize < 56:
        return None
    for pidx in range(phnum):
        ph_pos = phoff + pidx * phentsize
        if ph_pos + 56 > len(elf_bytes):
            break
        p_type, _p_flags, p_offset, p_vaddr, _p_paddr, p_filesz, _p_memsz, _p_align = (
            struct.unpack_from("<IIQQQQQQ", elf_bytes, ph_pos)
        )
        if p_type == PT_LOAD and p_vaddr <= vaddr < p_vaddr + p_filesz:
            return p_offset + (vaddr - p_vaddr)
    return None


def _rewrite_elf64_fatbin_references(
    out: bytearray,
    sec_index: int,
    old_sec_addr: int,
    old_sec_size: int,
    new_sec_addr: int,
    vaddr_map: dict[int, int],
) -> dict[str, int]:
    """Rewrite all ELF64 references pointing into relocated/shifted ``.nv_fatbin`` containers.

    Updates:
    - ``SHT_RELA`` entries (``.rela.dyn`` / ``.rela.plt``) with ``R_X86_64_RELATIVE`` /
      ``R_AARCH64_RELATIVE`` (and section-relative ABS64 entries) whose target lies inside
      ``[old_sec_addr, old_sec_addr + old_sec_size)``, plus the matching in-file pointer slot.
    - ``.nvFatBinSegment`` ``__fatBinC_Wrapper_t.data`` 64-bit pointers (supports both
      24-byte and 32-byte wrapper strides, as well as ``ET_EXEC`` and ``SHT_RELR`` binaries).
    - ``SHT_SYMTAB`` and ``SHT_DYNSYM`` symbols bound to ``sec_index`` (e.g. ``fatbinData``).
    """
    stats = {"rela_updated": 0, "wrappers_updated": 0, "symbols_updated": 0}
    if old_sec_addr == 0 or old_sec_size == 0 or not vaddr_map:
        return stats

    old_sec_end = old_sec_addr + old_sec_size
    hdr = parse_elf64_header(bytes(out[:64]))
    shoff = hdr["e_shoff"]
    shentsize = hdr["e_shentsize"]
    shnum = hdr["e_shnum"]
    if shoff == 0 or shnum == 0 or shentsize < 64:
        return stats

    raw_secs: list[tuple[int, int, int, int, int, int, int, int, int, int]] = []
    for idx in range(shnum):
        raw_secs.append(struct.unpack_from("<IIQQQQIIQQ", out, shoff + idx * shentsize))
    sec_views = parse_elf64_sections(bytes(out))

    e_machine = hdr["e_machine"]
    if e_machine == EM_X86_64:
        rel_types: tuple[int, ...] = (R_X86_64_RELATIVE,)
        abs64_types: tuple[int, ...] = (R_X86_64_64,)
    elif e_machine == EM_AARCH64:
        rel_types = (R_AARCH64_RELATIVE,)
        abs64_types = (R_AARCH64_ABS64,)
    else:
        rel_types = (R_X86_64_RELATIVE, R_AARCH64_RELATIVE)
        abs64_types = ()

    patched_data_foffs: set[int] = set()

    # Pass 1: SHT_RELA sections (.rela.dyn, .rela.plt, etc.)
    for s_idx, sec_raw in enumerate(raw_secs):
        _sn, sh_type, _sf, _sa, sh_offset, sh_size, sh_link, _si, _sal, sh_entsize = sec_raw
        if sh_type != SHT_RELA or sh_size < 24:
            continue
        sec_name = sec_views[s_idx].name if s_idx < len(sec_views) else f"sec[{s_idx}]"
        entsize = sh_entsize if sh_entsize >= 24 else 24
        for off in range(0, sh_size - 23, entsize):
            entry_foff = sh_offset + off
            r_offset, r_info, r_addend = struct.unpack_from("<QQq", out, entry_foff)
            r_type = r_info & 0xFFFFFFFF
            r_sym = r_info >> 32

            if r_type in rel_types and old_sec_addr <= r_addend < old_sec_end:
                new_v = vaddr_map.get(r_addend)
                if new_v is None:
                    raise PatchError(
                        f"Unmapped fatbin relocation target 0x{r_addend:x} in {sec_name} "
                        f"(r_offset=0x{r_offset:x})"
                    )
                struct.pack_into("<q", out, entry_foff + 16, new_v)
                stats["rela_updated"] += 1

                target_foff = _vaddr_to_file_offset(out, r_offset)
                if (
                    target_foff is not None
                    and target_foff + 8 <= len(out)
                    and target_foff not in patched_data_foffs
                ):
                    cur_val = struct.unpack_from("<Q", out, target_foff)[0]
                    if cur_val == r_addend:
                        struct.pack_into("<Q", out, target_foff, new_v)
                        patched_data_foffs.add(target_foff)

            elif r_type in abs64_types and r_sym != 0 and 0 < sh_link < len(raw_secs):
                sym_sec = raw_secs[sh_link]
                sym_entsize = sym_sec[9] if sym_sec[9] >= 24 else 24
                sym_foff = sym_sec[4] + r_sym * sym_entsize
                if sym_foff + 24 <= sym_sec[4] + sym_sec[5]:
                    _ssn, _ssi, _sso, st_shndx, st_value, _sss = struct.unpack_from(
                        "<IBBHQQ", out, sym_foff
                    )
                    if st_shndx == sec_index:
                        target_old = st_value + r_addend
                        if old_sec_addr <= target_old < old_sec_end:
                            new_target = vaddr_map.get(target_old)
                            if new_target is None:
                                raise PatchError(
                                    f"Unmapped fatbin ABS64 target 0x{target_old:x} in {sec_name}"
                                )
                            new_sym_val = vaddr_map.get(
                                st_value,
                                new_sec_addr if st_value == old_sec_addr else st_value,
                            )
                            struct.pack_into("<q", out, entry_foff + 16, new_target - new_sym_val)
                            stats["rela_updated"] += 1

    # Pass 2: .nvFatBinSegment __fatBinC_Wrapper_t.data pointers
    for s_idx, sec_raw in enumerate(raw_secs):
        sec_name = sec_views[s_idx].name if s_idx < len(sec_views) else ""
        sh_type, sh_offset, sh_size = sec_raw[1], sec_raw[4], sec_raw[5]
        if sec_name != ".nvFatBinSegment" or sh_type == SHT_NOBITS or sh_size < 16:
            continue
        for off in range(0, sh_size - 15, 8):
            magic, version, data_ptr = struct.unpack_from("<IIQ", out, sh_offset + off)
            if magic != FATBIN_WRAPPER_MAGIC or version not in (1, 2):
                continue
            ptr_foff = sh_offset + off + 8
            if ptr_foff in patched_data_foffs:
                stats["wrappers_updated"] += 1
                continue
            if old_sec_addr <= data_ptr < old_sec_end:
                new_v = vaddr_map.get(data_ptr)
                if new_v is None:
                    raise PatchError(
                        f".nvFatBinSegment wrapper at +0x{off:x} points to unmapped "
                        f"fatbin address 0x{data_ptr:x}"
                    )
                struct.pack_into("<Q", out, ptr_foff, new_v)
                patched_data_foffs.add(ptr_foff)
                stats["wrappers_updated"] += 1

    # Pass 3: .symtab and .dynsym symbols referencing sec_index
    for sec_raw in raw_secs:
        sh_type, sh_offset, sh_size, sh_entsize = sec_raw[1], sec_raw[4], sec_raw[5], sec_raw[9]
        if sh_type not in (SHT_SYMTAB, SHT_DYNSYM) or sh_size < 24:
            continue
        entsize = sh_entsize if sh_entsize >= 24 else 24
        for off in range(0, sh_size - 23, entsize):
            sym_foff = sh_offset + off
            _ssn, _ssi, _sso, st_shndx, st_value, _sss = struct.unpack_from("<IBBHQQ", out, sym_foff)
            if st_shndx == sec_index:
                if st_value in vaddr_map:
                    struct.pack_into("<Q", out, sym_foff + 8, vaddr_map[st_value])
                    stats["symbols_updated"] += 1
                elif st_value == old_sec_addr:
                    struct.pack_into("<Q", out, sym_foff + 8, new_sec_addr)
                    stats["symbols_updated"] += 1

    return stats


def _relocate_elf64_fatbin_section(
    elf_bytes: bytes,
    sec_index: int,
    new_sec_bytes: bytes,
    container_offset_map: dict[int, int],
) -> bytes:
    """Relocate a grown fatbin section inside a linked ELF64 (``e_phnum > 0``) without shifting
    ANY existing section's virtual address.

    - If ``sec_index`` is already the tail of the last ``PT_LOAD`` segment (e.g. when re-patching
      a previously relocated ``.so``), extends that ``PT_LOAD`` segment in place at EOF.
    - Otherwise, zeroes out the old fatbin slot and appends a NEW read-only ``PT_LOAD`` segment
      at EOF containing the relocated Program Header Table + relocated fatbin section, updates
      ``sec_index``'s ``(sh_addr, sh_offset, sh_size)``, moves the Section Header Table to EOF,
      and rewrites every ``.nvFatBinSegment``, ``.rela.dyn`` (``R_X86_64_RELATIVE`` /
      ``R_AARCH64_RELATIVE``), and symbol-table reference to the new container virtual addresses.
    """
    hdr = parse_elf64_header(elf_bytes)
    shoff = hdr["e_shoff"]
    shentsize = hdr["e_shentsize"]
    shnum = hdr["e_shnum"]
    phoff = hdr["e_phoff"]
    phentsize = hdr["e_phentsize"]
    phnum = hdr["e_phnum"]

    if shoff == 0 or sec_index < 0 or sec_index >= shnum:
        raise PatchError(f"Invalid ELF64 section index {sec_index} (shnum={shnum})")
    if phoff == 0 or phnum == 0 or phentsize < 56:
        return _splice_elf64_section(elf_bytes, sec_index, new_sec_bytes)

    sec_entries: list[tuple[int, int, int, int, int, int, int, int, int, int]] = []
    for idx in range(shnum):
        sec_entries.append(struct.unpack_from("<IIQQQQIIQQ", elf_bytes, shoff + idx * shentsize))

    target = sec_entries[sec_index]
    old_addr = target[3]
    old_off = target[4]
    old_size = target[5]
    old_end = old_off + old_size
    new_size = len(new_sec_bytes)

    phdrs: list[tuple[int, int, int, int, int, int, int, int]] = []
    for pidx in range(phnum):
        phdrs.append(struct.unpack_from("<IIQQQQQQ", elf_bytes, phoff + pidx * phentsize))

    load_indices = [i for i, ph in enumerate(phdrs) if ph[0] == PT_LOAD]
    if not load_indices:
        return _splice_elf64_section(elf_bytes, sec_index, new_sec_bytes)

    # Fast path: if sec_index is ALREADY at the tail of the highest-vaddr PT_LOAD segment
    # with no .bss and no following non-NOBITS sections, extend that PT_LOAD directly at EOF.
    last_load_idx = max(load_indices, key=lambda i: phdrs[i][3])
    last_load = phdrs[last_load_idx]
    _lt, _lf, l_off, _lv, _lp, l_filesz, l_memsz, _la = last_load
    has_trailing_sec = any(
        idx != sec_index and sec[1] != SHT_NOBITS and sec[5] > 0 and sec[4] >= old_end
        for idx, sec in enumerate(sec_entries)
    )
    if (
        l_off <= old_off
        and old_end == l_off + l_filesz
        and l_filesz == l_memsz
        and not has_trailing_sec
        and shoff >= old_end
        and phoff + phnum * phentsize <= old_off
    ):
        raw_sht = bytearray(elf_bytes[shoff : shoff + shnum * shentsize])
        struct.pack_into("<Q", raw_sht, sec_index * shentsize + 32, new_size)

        out = bytearray(elf_bytes[:old_off])
        out.extend(new_sec_bytes)
        new_shoff = _align_up(len(out), 8)
        if new_shoff > len(out):
            out.extend(b"\x00" * (new_shoff - len(out)))
        out.extend(raw_sht)

        size_delta = new_size - old_size
        ph_pos = phoff + last_load_idx * phentsize
        struct.pack_into("<Q", out, ph_pos + 32, l_filesz + size_delta)
        struct.pack_into("<Q", out, ph_pos + 40, l_memsz + size_delta)
        struct.pack_into("<Q", out, 40, new_shoff)

        vaddr_map = {old_addr + old_r: old_addr + new_r for old_r, new_r in container_offset_map.items()}
        _rewrite_elf64_fatbin_references(out, sec_index, old_addr, old_size, old_addr, vaddr_map)
        return bytes(out)

    # General path: append a NEW read-only PT_LOAD segment at EOF containing the relocated
    # Program Header Table + relocated fatbin section so ZERO existing sections move vaddr.
    raw_sht = bytearray(elf_bytes[shoff : shoff + shnum * shentsize])
    out = bytearray(elf_bytes)

    # Zero out the old fatbin slot so no stale 0xBA55ED50 magic remains in PT_LOAD[old]
    out[old_off:old_end] = b"\x00" * old_size

    # Trim dead old Section Header Table if it sits cleanly at EOF with no overlapping data
    sh_table_end = shoff + shnum * shentsize
    if sh_table_end == len(out):
        sht_overlapped = any(
            sec[1] != SHT_NOBITS and sec[5] > 0 and sec[4] + sec[5] > shoff
            for sec in sec_entries
        ) or any(
            ph[0] == PT_LOAD and ph[2] + ph[5] > shoff
            for ph in phdrs
        )
        if not sht_overlapped:
            del out[shoff:]

    max_vaddr_end = max(phdrs[i][3] + phdrs[i][6] for i in load_indices)
    seg_align = max(
        (
            phdrs[i][7]
            for i in load_indices
            if phdrs[i][7] >= 4096 and (phdrs[i][7] & (phdrs[i][7] - 1)) == 0
        ),
        default=4096,
    )

    new_seg_off = _align_up(len(out), 4096)
    new_seg_vaddr = _align_up(max_vaddr_end, seg_align) + (new_seg_off % seg_align)

    new_phnum = phnum + 1
    new_pht_size = new_phnum * phentsize

    raw_fb_align = target[8]
    if raw_fb_align >= 8 and raw_fb_align <= 4096 and (raw_fb_align & (raw_fb_align - 1)) == 0:
        fb_align = raw_fb_align
    else:
        fb_align = 8

    fb_rel_in_seg = _align_up(new_pht_size, fb_align)
    new_fb_off = new_seg_off + fb_rel_in_seg
    new_fb_vaddr = new_seg_vaddr + fb_rel_in_seg
    new_seg_size = fb_rel_in_seg + new_size

    # Build relocated Program Header Table with new PT_LOAD inserted right after the last PT_LOAD
    ph_chunks: list[bytearray] = []
    for pidx in range(phnum):
        chunk = bytearray(elf_bytes[phoff + pidx * phentsize : phoff + (pidx + 1) * phentsize])
        if phdrs[pidx][0] == PT_PHDR:
            struct.pack_into(
                "<QQQQQ",
                chunk,
                8,
                new_seg_off,
                new_seg_vaddr,
                new_seg_vaddr,
                new_pht_size,
                new_pht_size,
            )
        ph_chunks.append(chunk)

    new_load_chunk = bytearray(phentsize)
    struct.pack_into(
        "<IIQQQQQQ",
        new_load_chunk,
        0,
        PT_LOAD,
        PF_R,
        new_seg_off,
        new_seg_vaddr,
        new_seg_vaddr,
        new_seg_size,
        new_seg_size,
        seg_align,
    )
    insert_pos = max(load_indices) + 1
    ph_chunks.insert(insert_pos, new_load_chunk)
    new_pht_bytes = b"".join(ph_chunks)

    # Append [padding -> new PHT -> padding -> new fatbin section -> padding -> updated SHT]
    if new_seg_off > len(out):
        out.extend(b"\x00" * (new_seg_off - len(out)))
    out.extend(new_pht_bytes)
    if new_fb_off > len(out):
        out.extend(b"\x00" * (new_fb_off - len(out)))
    out.extend(new_sec_bytes)

    new_shoff = _align_up(len(out), 8)
    if new_shoff > len(out):
        out.extend(b"\x00" * (new_shoff - len(out)))

    # Update sec_index's sh_addr (+16), sh_offset (+24), sh_size (+32) in SHT
    sh_ent_off = sec_index * shentsize
    struct.pack_into("<QQQ", raw_sht, sh_ent_off + 16, new_fb_vaddr, new_fb_off, new_size)
    out.extend(raw_sht)

    # Patch ELF64 header: e_phoff (+32), e_shoff (+40), e_phnum (+56)
    struct.pack_into("<Q", out, 32, new_seg_off)
    struct.pack_into("<Q", out, 40, new_shoff)
    struct.pack_into("<H", out, 56, new_phnum)

    # Rewrite every .nvFatBinSegment pointer, .rela.dyn R_*_RELATIVE addend, and symbol entry
    vaddr_map = {old_addr + old_r: new_fb_vaddr + new_r for old_r, new_r in container_offset_map.items()}
    _rewrite_elf64_fatbin_references(out, sec_index, old_addr, old_size, new_fb_vaddr, vaddr_map)
    return bytes(out)


def _patch_host_elf_bytes(
    data: bytes,
    replacements: dict[str, bytes],
    bridge: CubitBridge | None,
    *,
    location_prefix: str = "",
) -> tuple[bytes, int, list[dict[str, Any]]]:
    """Patch fatbin sections inside a host ELF64 `.o` or `.so` binary."""
    sections = parse_elf64_sections(data)
    fatbin_indices = [
        idx
        for idx, sec in enumerate(sections)
        if sec.name in FATBIN_SECTION_NAMES and sec.sh_size >= 16
    ]

    if not fatbin_indices:
        # Fallback for stripped ELF with raw embedded 0xBA55ED50
        if FATBIN_MAGIC_BYTES not in data:
            return data, 0, []
        patched_raw, applied, details = _patch_fatbin_bytes(
            data,
            replacements,
            bridge,
            allow_wildcard=True,
            location_prefix=f"{location_prefix}raw_fatbin" if location_prefix else "raw_fatbin",
        )
        if applied > 0 and len(patched_raw) != len(data):
            raise PatchError(
                "Cannot resize fatbin inside stripped ELF without section headers"
            )
        return patched_raw, applied, details

    total_cubins = len(extract_cubins_from_bytes(data, strict_decompression=False))
    allow_wildcard = total_cubins == 1

    current = data
    total_applied = 0
    all_details: list[dict[str, Any]] = []

    hdr0 = parse_elf64_header(data)
    has_phdrs = hdr0["e_phnum"] > 0 and hdr0["e_phoff"] != 0

    for sec_idx in fatbin_indices:
        cur_sections = parse_elf64_sections(current)
        sec = cur_sections[sec_idx]
        sec_end = min(len(current), sec.sh_offset + sec.sh_size)
        sec_bytes = current[sec.sh_offset : sec_end]
        prefix = f"{location_prefix}{sec.name}" if location_prefix else sec.name

        new_sec_bytes, sec_applied, sec_details, offset_map = _patch_fatbin_bytes_tracked(
            sec_bytes,
            replacements,
            bridge,
            allow_wildcard=allow_wildcard,
            location_prefix=prefix,
            prefer_in_place=has_phdrs,
        )
        if sec_applied > 0:
            offsets_unchanged = all(old_r == new_r for old_r, new_r in offset_map.items())
            if has_phdrs and sec.sh_addr > 0:
                if len(new_sec_bytes) <= sec.sh_size and offsets_unchanged:
                    # Rule A: exact zero-shift in-place replacement (0 bytes moved anywhere)
                    out_buf = bytearray(current)
                    out_buf[sec.sh_offset : sec.sh_offset + len(new_sec_bytes)] = new_sec_bytes
                    if len(new_sec_bytes) < sec.sh_size:
                        out_buf[sec.sh_offset + len(new_sec_bytes) : sec_end] = b"\x00" * (
                            sec.sh_size - len(new_sec_bytes)
                        )
                    current = bytes(out_buf)
                elif len(new_sec_bytes) <= sec.sh_size:
                    # Fits inside existing section slot, but internal containers shifted ->
                    # keep section in place and rewrite .nvFatBinSegment / .rela.dyn / symbols.
                    out_buf = bytearray(current)
                    out_buf[sec.sh_offset : sec.sh_offset + len(new_sec_bytes)] = new_sec_bytes
                    if len(new_sec_bytes) < sec.sh_size:
                        out_buf[sec.sh_offset + len(new_sec_bytes) : sec_end] = b"\x00" * (
                            sec.sh_size - len(new_sec_bytes)
                        )
                    vaddr_map = {
                        sec.sh_addr + old_r: sec.sh_addr + new_r
                        for old_r, new_r in offset_map.items()
                    }
                    _rewrite_elf64_fatbin_references(
                        out_buf,
                        sec_idx,
                        sec.sh_addr,
                        sec.sh_size,
                        sec.sh_addr,
                        vaddr_map,
                    )
                    current = bytes(out_buf)
                else:
                    # Rule B: grown fatbin section -> relocate into appended PT_LOAD + rewrite refs
                    current = _relocate_elf64_fatbin_section(
                        current,
                        sec_idx,
                        new_sec_bytes,
                        offset_map,
                    )
            else:
                current = _splice_elf64_section(current, sec_idx, new_sec_bytes)
            total_applied += sec_applied
            all_details.extend(sec_details)

    return current, total_applied, all_details


def _update_wheel_record(
    record_bytes: bytes,
    updated_members: dict[str, bytes],
) -> bytes:
    """Refresh SHA-256 and byte-size entries in PEP 427 ``*.dist-info/RECORD`` for patched members."""
    lines = record_bytes.decode("utf-8", errors="replace").splitlines()
    out_lines: list[str] = []
    for line in lines:
        parts = line.split(",")
        if len(parts) == 3 and parts[0] in updated_members:
            new_b = updated_members[parts[0]]
            digest = base64.urlsafe_b64encode(hashlib.sha256(new_b).digest()).rstrip(b"=").decode("ascii")
            out_lines.append(f"{parts[0]},sha256={digest},{len(new_b)}")
        else:
            out_lines.append(line)
    return ("\n".join(out_lines) + "\n").encode("utf-8")


def _patch_whl_bytes(
    data: bytes,
    replacements: dict[str, bytes],
    bridge: CubitBridge | None,
) -> tuple[bytes, int, list[dict[str, Any]]]:
    """Scan a ZIP / Python `.whl` archive and patch matching `.cubin`/`.o`/`.so`/`.fatbin` members."""
    total_applied = 0
    all_details: list[dict[str, Any]] = []
    updated_members: dict[str, bytes] = {}
    member_payloads: list[tuple[zipfile.ZipInfo, bytes]] = []

    with zipfile.ZipFile(io.BytesIO(data), "r") as zf_in:
        infos = zf_in.infolist()
        for info in infos:
            raw = zf_in.read(info.filename)
            if info.is_dir():
                member_payloads.append((info, raw))
                continue
            lname = info.filename.lower()
            if lname.endswith((".cubin", ".o", ".so", ".fatbin")) or ".so." in lname:
                patched_member, m_applied, m_details, _kind = _patch_bytes(
                    raw,
                    replacements,
                    bridge,
                    location_prefix=f"{info.filename}::",
                )
                if m_applied > 0:
                    total_applied += m_applied
                    all_details.extend(m_details)
                    updated_members[info.filename] = patched_member
                    raw = patched_member
            member_payloads.append((info, raw))

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf_out:
        for info, raw in member_payloads:
            if updated_members and info.filename.endswith(".dist-info/RECORD"):
                raw = _update_wheel_record(raw, updated_members)
            new_info = zipfile.ZipInfo(filename=info.filename, date_time=info.date_time)
            new_info.compress_type = info.compress_type
            new_info.comment = info.comment
            new_info.extra = info.extra
            new_info.create_system = info.create_system
            new_info.external_attr = info.external_attr
            new_info.internal_attr = info.internal_attr
            zf_out.writestr(new_info, raw, compress_type=info.compress_type)

    return buf.getvalue(), total_applied, all_details


def _patch_bytes(
    data: bytes,
    replacements: dict[str, bytes],
    bridge: CubitBridge | None,
    *,
    location_prefix: str = "",
) -> tuple[bytes, int, list[dict[str, Any]], str]:
    """Dispatch binary patching in memory by container magic/format."""
    # 1. ZIP / Python .whl
    if len(data) >= 4 and data[:4] == b"PK\x03\x04":
        out, applied, details = _patch_whl_bytes(data, replacements, bridge)
        return out, applied, details, "whl"

    # 2. Direct NVIDIA fatbin container (0xBA55ED50)
    if len(data) >= 16 and struct.unpack_from("<I", data, 0)[0] == FATBIN_MAGIC:
        out, applied, details = _patch_fatbin_bytes(
            data,
            replacements,
            bridge,
            allow_wildcard=True,
            location_prefix=f"{location_prefix}fatbin" if location_prefix else "fatbin",
        )
        return out, applied, details, "fatbin"

    # 3. ELF64 binary (raw .cubin vs host .o/.so)
    if is_elf64(data):
        hdr = parse_elf64_header(data)
        if hdr["e_machine"] == EM_CUDA:
            orig_sha = hashlib.sha256(data).hexdigest()
            repl_cubin = replacements.get(orig_sha)
            if repl_cubin is None:
                repl_cubin = replacements.get("*")
            if repl_cubin is None:
                return data, 0, [], "cubin"
            val_info = _validate_replacement_cubin(repl_cubin, bridge)
            new_sha = hashlib.sha256(repl_cubin).hexdigest()
            detail = {
                "location": location_prefix.rstrip(":") or "cubin",
                "orig_sha256": orig_sha,
                "new_sha256": new_sha,
                "orig_cubin_size": len(data),
                "new_cubin_size": len(repl_cubin),
                "arch": val_info["arch"],
                "cubit_disasm_verified": val_info["cubit_disasm_verified"],
            }
            return repl_cubin, 1, [detail], "cubin"

        out, applied, details = _patch_host_elf_bytes(
            data,
            replacements,
            bridge,
            location_prefix=location_prefix,
        )
        return out, applied, details, "elf_fatbin"

    raise PatchError("Unsupported container format (expected .cubin, ELF64 .o/.so, fatbin, or .whl)")


def patch_binary(
    input_path: Path | str,
    replacements: dict[str, bytes],
    output_path: Path | str,
    bridge: CubitBridge | None = None,
) -> PatchReport:
    """Patch one or more cubins inside ``input_path`` and write the result to ``output_path``.

    Parameters
    ----------
    input_path:
        Path to a raw `.cubin`, host ELF `.o`/`.so` with fatbin, raw fatbin, or `.whl` ZIP archive.
    replacements:
        Mapping ``orig_sha256 -> new_cubin_bytes`` (or ``"*" -> new_cubin_bytes`` for single-cubin
        direct replacement).
    output_path:
        Destination path written atomically.
    bridge:
        Optional :class:`CubitBridge`. When provided, every replacement cubin is additionally
        verified with ``bridge.disassemble_frozen``.
    """
    in_p = Path(input_path)
    out_p = Path(output_path)
    if not in_p.is_file():
        raise FileNotFoundError(f"Input binary not found: {in_p}")

    norm_repl: dict[str, bytes] = {}
    for k, v in replacements.items():
        if not isinstance(v, (bytes, bytearray, memoryview)):
            raise TypeError(f"Replacement value for {k!r} must be bytes")
        norm_repl[k.strip().lower()] = bytes(v)

    orig_bytes = in_p.read_bytes()
    patched_bytes, applied, details, container_kind = _patch_bytes(
        orig_bytes,
        norm_repl,
        bridge,
    )

    # Round-trip structural verification on output bytes via fatbin.py
    verified = False
    if applied > 0:
        extracted = extract_cubins_from_bytes(
            patched_bytes,
            source_path=str(out_p),
            strict_decompression=True,
        )
        extracted_shas = {c.sha256 for c in extracted}
        expected_shas = {str(d["new_sha256"]) for d in details}
        if not expected_shas.issubset(extracted_shas):
            raise PatchError(
                f"Post-patch round-trip extraction failed: missing {expected_shas - extracted_shas}"
            )
        verified = True
    else:
        verified = True

    _atomic_write_bytes(out_p, patched_bytes)

    return PatchReport(
        input_path=str(in_p),
        output_path=str(out_p),
        container_kind=container_kind,
        replacements_applied=applied,
        orig_size=len(orig_bytes),
        new_size=len(patched_bytes),
        verified_roundtrip=verified,
        details=details,
    )


def compose_multi_kernel_cubin(
    base_cubin: bytes,
    kernel_replacements: dict[str, str | bytes],
    *,
    arch: str | None = None,
    bridge: CubitBridge | None = None,
    verify_legality: bool = True,
    legality_configs: dict[str, dict[str, Any]] | None = None,
    allow_regcount_change: bool = False,
    relocate_metadata: bool = True,
) -> tuple[bytes, dict[str, Any]]:
    """Compose multiple per-symbol optimized kernels into one unified multi-kernel cubin.

    Each entry in ``kernel_replacements`` maps a kernel symbol name present in ``base_cubin``
    to either frozen SASS text (``str``) or an already-assembled cubin (``bytes``) containing
    that optimized symbol. Every symbol is spliced sequentially via ``cubit.asm_template``
    with fail-closed ``allow_stale_metadata=False`` and optional Gate 1 ``legality_diff == 0``
    verification against ``base_cubin``.

    When ``arch`` is omitted, ``None``, or ``"auto"``, the SM architecture is auto-detected
    directly from ``base_cubin``'s ELF ``e_flags`` (falling back to ``"sm_120"`` only if
    ``base_cubin`` has no recognizable ELF header).
    """
    br = bridge or CubitBridge()
    if arch is None or canonical_arch(arch) in ("auto", "unknown"):
        detected = br.cubin_arch(base_cubin)
        if detected in ("auto", "unknown"):
            detected = detect_cubin_arch(base_cubin)
        resolved_arch = detected if detected not in ("auto", "unknown") else "sm_120"
    else:
        resolved_arch = canonical_arch(arch)

    orig_sha = hashlib.sha256(base_cubin).hexdigest()
    orig_map = br.disassemble_frozen(base_cubin, arch=resolved_arch)
    cur_cubin = bytes(base_cubin)
    applied: list[dict[str, Any]] = []

    for sym, payload in kernel_replacements.items():
        if sym not in orig_map:
            raise PatchError(f"Kernel symbol {sym!r} not found in base cubin ({len(orig_map)} symbols)")
        if isinstance(payload, (bytes, bytearray, memoryview)):
            sub_map = br.disassemble_frozen(bytes(payload), kernel=sym, arch=resolved_arch)
            if sym not in sub_map:
                raise PatchError(f"Kernel symbol {sym!r} not found in replacement cubin blob")
            opt_sass = sub_map[sym]
        elif isinstance(payload, str):
            opt_sass = payload
        else:
            raise TypeError(f"Unsupported replacement payload type for {sym!r}: {type(payload)!r}")

        if verify_legality:
            sym_cfg = (legality_configs or {}).get(sym)
            seed_leg = br.legality_report(orig_map[sym], arch=resolved_arch, config=sym_cfg, flow=True)
            cand_leg = br.legality_report(opt_sass, arch=resolved_arch, config=sym_cfg, flow=True)
            if seed_leg and cand_leg:
                diff = br.legality_diff(seed_leg[0], cand_leg[0])
                diff_ok = bool(diff.get("ok", False))
                if not diff_ok and diff.get("not_comparable"):
                    from sasskit.rewrite.pipeline import _validate_length_changed_legality

                    diff_ok, lc_reason = _validate_length_changed_legality(
                        seed_leg[0], cand_leg[0]
                    )
                    if not diff_ok:
                        raise PatchError(
                            f"Gate 1 length-changed legality failed while composing {sym!r}: {lc_reason}"
                        )
                elif not diff_ok:
                    raise PatchError(
                        f"Gate 1 legality_diff failed while composing {sym!r}: {diff.get('summary') or diff}"
                    )

        new_cubin, meta = br.asm_template(
            opt_sass,
            cur_cubin,
            arch=resolved_arch,
            allow_regcount_change=allow_regcount_change,
            allow_stale_metadata=False,
            relocate_metadata=relocate_metadata,
        )
        cur_cubin = bytes(new_cubin)
        applied.append({
            "symbol": sym,
            "cubin_size": len(cur_cubin),
            "meta": dict(meta) if isinstance(meta, dict) else {},
        })

    # Verify round-trip disassembly of the final composite cubin
    final_map = br.disassemble_frozen(cur_cubin, arch=resolved_arch)
    missing = [s for s in kernel_replacements if s not in final_map]
    if missing:
        raise PatchError(f"Composite cubin lost symbol(s) after round-trip: {missing}")

    return cur_cubin, {
        "orig_sha256": orig_sha,
        "new_sha256": hashlib.sha256(cur_cubin).hexdigest(),
        "arch": resolved_arch,
        "kernels_composed": len(applied),
        "total_symbols": len(final_map),
        "applied": applied,
    }
