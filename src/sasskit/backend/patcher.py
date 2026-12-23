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

SHT_NOBITS = 8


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
                        new_flags = flags
                        new_comp_size = len(stored)
                        new_decomp_size = len(repl_cubin)
                    elif flags & FATBIN_FLAG_COMPRESSED_ZSTD_ANY:
                        stored = compress_zstd(repl_cubin, level=3)
                        if prefer_in_place and _align_up(len(stored), 8) > padded_size:
                            stored_hi = compress_zstd(repl_cubin, level=9)
                            if len(stored_hi) < len(stored):
                                stored = stored_hi
                        new_flags = flags  # preserves 0x4000 or 0x8000
                        new_comp_size = len(stored)
                        new_decomp_size = len(repl_cubin)
                    elif prefer_in_place and len(repl_cubin) > padded_size:
                        z_stored = zlib.compress(repl_cubin, level=6)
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
                                cand = compress_zstd(repl_cubin, level=6)
                                if _align_up(len(cand), 8) <= padded_size:
                                    zstd_stored = cand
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

                    pad_len = (8 - (len(stored) % 8)) % 8
                    new_padded = stored + (b"\x00" * pad_len)
                    new_padded_size = len(new_padded)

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
        if aligned_next <= n and aligned_next > next_pos:
            # Preserve 8-byte inter-container padding only if another container follows
            if aligned_next < n:
                pad_between = (8 - (len(out) % 8)) % 8
                out.extend(b"\x00" * pad_between)
            next_pos = aligned_next
        if next_pos <= pos:
            break
        pos = next_pos
        container_idx += 1

    if pos < n:
        out.extend(data[pos:])

    return bytes(out), applied, details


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

        new_sec_bytes, sec_applied, sec_details = _patch_fatbin_bytes(
            sec_bytes,
            replacements,
            bridge,
            allow_wildcard=allow_wildcard,
            location_prefix=prefix,
            prefer_in_place=has_phdrs,
        )
        if sec_applied > 0:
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
