"""Unit tests for multi-container ELF64 .nv_fatbin + .nvFatBinSegment + .rela.dyn patching.

Covers:
1. Rule A (in-place zero-shift): shrinking and ZSTD-level-escalated replacements preserve exact
   member ``padded_size`` so container offsets, ``.nvFatBinSegment`` pointers, ``.rela.dyn``
   ``R_X86_64_RELATIVE`` addends, and file size remain 100% untouched.
2. Rule B (relocated appended ``PT_LOAD``): growing replacements move ``.nv_fatbin`` + PHT into
   a new read-only ``PT_LOAD`` segment at EOF with ZERO shift to any other section's vaddr,
   zero out the old slot, and accurately rewrite ``.nvFatBinSegment``, ``.rela.dyn``, and
   ``.symtab`` references for every container.
3. Re-patching an already-relocated ``.so`` extends the tail ``PT_LOAD`` cleanly without
   proliferating extra ``PT_LOAD`` segments.
4. Direct ``.nvFatBinSegment`` relocation without ``.rela.dyn`` (``ET_EXEC`` / ``SHT_RELR``),
   32-byte wrapper stride, ``EM_AARCH64`` ``R_AARCH64_RELATIVE``, and fail-closed error on
   unmapped mid-section fatbin pointers.
"""

from __future__ import annotations

import hashlib
import random
import struct
from pathlib import Path

import pytest

from conftest import (
    FATBIN_KIND_ELF,
    make_fatbin_container,
    make_minimal_cubin,
)
from sasskit.backend import fatbin as fatbin_mod
from sasskit.backend.fatbin import (
    ELF_MAGIC,
    ELFCLASS64,
    ELFDATA2LSB,
    FATBIN_FLAG_COMPRESSED_ZSTD_CUDA13,
    FATBIN_MAGIC,
    FATBIN_MAGIC_BYTES,
    FATBIN_WRAPPER_MAGIC,
    compress_zstd,
    extract_cubins,
    parse_elf64_header,
    parse_elf64_sections,
)
from sasskit.backend.patcher import (
    EM_AARCH64,
    EM_X86_64,
    PF_R,
    PT_LOAD,
    R_AARCH64_RELATIVE,
    R_X86_64_RELATIVE,
    SHT_RELA,
    SHT_SYMTAB,
    PatchError,
    patch_binary,
)


def _align_up(val: int, align: int) -> int:
    rem = val % align
    return val if rem == 0 else val + (align - rem)


def _build_realistic_linked_cuda_so(
    containers: list[bytes],
    *,
    e_machine: int = EM_X86_64,
    include_rela: bool = True,
    wrapper_stride: int = 24,
    corrupt_rela_offset_delta: int = 0,
) -> tuple[bytes, dict[str, int]]:
    """Construct a realistic linked ET_DYN ELF64 .so mimicking FlashInfer SM120 libraries.

    Layout:
      PT_LOAD[0] (R):  ELF header + PHT + .rela.dyn (with non-fatbin + per-container R_*_RELATIVE)
      PT_LOAD[1] (R):  .rodata + .nv_fatbin (concatenated 0xBA55ED50 containers) + .eh_frame_hdr
      PT_LOAD[2] (RW): .data + .nvFatBinSegment (wrappers) + .bss (NOBITS)
      Non-alloc:       .symtab (with per-container `fatbinData` symbols) + .strtab + .shstrtab
    """
    assert wrapper_stride in (24, 32)
    rel_type = R_AARCH64_RELATIVE if e_machine == EM_AARCH64 else R_X86_64_RELATIVE

    # Concatenate 0xBA55ED50 containers at 8-byte aligned relative offsets
    nv_fatbin = bytearray()
    container_rel_offs: list[int] = []
    for cbytes in containers:
        if len(nv_fatbin) % 8:
            nv_fatbin.extend(b"\x00" * (8 - (len(nv_fatbin) % 8)))
        container_rel_offs.append(len(nv_fatbin))
        nv_fatbin.extend(cbytes)

    rodata_bytes = b"RODATA_SENTINEL_BEFORE_NV_FATBIN"
    eh_frame_bytes = b"EH_FRAME_HDR_SENTINEL_AFTER_NV_FATBIN_MUST_NOT_MOVE"
    data_bytes = struct.pack("<QQ", 0xDEADBEEFCAFEBABE, 0x1122334455667788)

    # Section names & .shstrtab
    sec_names = [
        "",
        ".rela.dyn",
        ".rodata",
        ".nv_fatbin",
        ".eh_frame_hdr",
        ".data",
        ".nvFatBinSegment",
        ".bss",
        ".symtab",
        ".strtab",
        ".shstrtab",
    ]
    shstrtab = bytearray(b"\x00")
    sh_name_offs = [0]
    for name in sec_names[1:]:
        sh_name_offs.append(len(shstrtab))
        shstrtab.extend(name.encode("ascii") + b"\x00")

    strtab = b"\x00fatbinData\x00"
    sym_name_off = 1

    phoff = 64
    phnum = 3
    phentsize = 56
    ehdr_and_pht_end = phoff + phnum * phentsize

    # Segment 0 (R): [0 .. rela_end]
    n_rela = (1 + len(containers)) if include_rela else 0
    rela_off = _align_up(ehdr_and_pht_end, 8)
    rela_size = n_rela * 24
    seg0_filesz = rela_off + rela_size

    # Segment 1 (R): starts on next 4096B page
    seg1_off = _align_up(seg0_filesz, 4096)
    seg1_vaddr = seg1_off
    rodata_off = seg1_off
    rodata_vaddr = seg1_vaddr
    fb_off = _align_up(rodata_off + len(rodata_bytes), 8)
    fb_vaddr = seg1_vaddr + (fb_off - seg1_off)
    eh_off = _align_up(fb_off + len(nv_fatbin), 8)
    eh_vaddr = seg1_vaddr + (eh_off - seg1_off)
    seg1_filesz = (eh_off + len(eh_frame_bytes)) - seg1_off

    # Segment 2 (RW): starts on next 4096B page, with .bss extending memsz > filesz
    seg2_off = _align_up(seg1_off + seg1_filesz, 4096)
    seg2_vaddr = seg2_off + 0x1000  # realistic vaddr != file_off delta (like real ld output!)
    data_off = seg2_off
    data_vaddr = seg2_vaddr
    seg_wrap_off = _align_up(data_off + len(data_bytes), 8)
    seg_wrap_vaddr = seg2_vaddr + (seg_wrap_off - seg2_off)
    seg_wrap_size = len(containers) * wrapper_stride
    bss_off = seg_wrap_off + seg_wrap_size
    bss_vaddr = seg_wrap_vaddr + seg_wrap_size
    bss_size = 0x5000
    seg2_filesz = (seg_wrap_off + seg_wrap_size) - seg2_off
    seg2_memsz = seg2_filesz + bss_size

    # Non-alloc sections after Segment 2
    symtab_off = _align_up(seg2_off + seg2_filesz, 8)
    # 1 NULL symbol + 1 per container
    symtab_size = (1 + len(containers)) * 24
    strtab_off = symtab_off + symtab_size
    shstrtab_off = strtab_off + len(strtab)
    shoff = _align_up(shstrtab_off + len(shstrtab), 8)
    shnum = len(sec_names)
    total_size = shoff + shnum * 64

    buf = bytearray(total_size)

    # ELF64 header
    e_ident = bytearray(16)
    e_ident[0:4] = ELF_MAGIC
    e_ident[4] = ELFCLASS64
    e_ident[5] = ELFDATA2LSB
    e_ident[6] = 1
    ehdr = bytes(e_ident) + struct.pack(
        "<HHIQQQIHHHHHH",
        3,           # ET_DYN
        e_machine,
        1,           # EV_CURRENT
        0,           # e_entry
        phoff,
        shoff,
        0,           # e_flags
        64,          # e_ehsize
        phentsize,
        phnum,
        64,          # e_shentsize
        shnum,
        shnum - 1,   # e_shstrndx -> .shstrtab
    )
    buf[0:64] = ehdr

    # Program headers (3 PT_LOAD)
    ph0 = struct.pack("<IIQQQQQQ", PT_LOAD, PF_R, 0, 0, 0, seg0_filesz, seg0_filesz, 4096)
    ph1 = struct.pack("<IIQQQQQQ", PT_LOAD, PF_R, seg1_off, seg1_vaddr, seg1_vaddr, seg1_filesz, seg1_filesz, 4096)
    ph2 = struct.pack("<IIQQQQQQ", PT_LOAD, 6, seg2_off, seg2_vaddr, seg2_vaddr, seg2_filesz, seg2_memsz, 4096)
    buf[phoff : phoff + 56] = ph0
    buf[phoff + 56 : phoff + 112] = ph1
    buf[phoff + 112 : phoff + 168] = ph2

    # Populate .rodata, .nv_fatbin, .eh_frame_hdr, .data
    buf[rodata_off : rodata_off + len(rodata_bytes)] = rodata_bytes
    buf[fb_off : fb_off + len(nv_fatbin)] = nv_fatbin
    buf[eh_off : eh_off + len(eh_frame_bytes)] = eh_frame_bytes
    buf[data_off : data_off + len(data_bytes)] = data_bytes

    # Populate .nvFatBinSegment wrappers + .rela.dyn + .symtab
    if include_rela:
        # Entry 0: unrelated R_*_RELATIVE pointing into .rodata (MUST remain untouched!)
        struct.pack_into("<QQq", buf, rela_off, data_vaddr, rel_type, rodata_vaddr)

    for idx, rel_off in enumerate(container_rel_offs):
        c_vaddr = fb_vaddr + rel_off
        w_off = seg_wrap_off + idx * wrapper_stride
        w_ptr_vaddr = seg_wrap_vaddr + idx * wrapper_stride + 8
        struct.pack_into("<IIQQ", buf, w_off, FATBIN_WRAPPER_MAGIC, 1, c_vaddr, 0)

        if include_rela:
            addend = c_vaddr + (corrupt_rela_offset_delta if idx == 0 else 0)
            struct.pack_into("<QQq", buf, rela_off + (idx + 1) * 24, w_ptr_vaddr, rel_type, addend)

        # Symbol index idx + 1 in .symtab bound to sec_idx=3 (.nv_fatbin)
        struct.pack_into("<IBBHQQ", buf, symtab_off + (idx + 1) * 24, sym_name_off, 0, 0, 3, c_vaddr, 0)

    buf[strtab_off : strtab_off + len(strtab)] = strtab
    buf[shstrtab_off : shstrtab_off + len(shstrtab)] = shstrtab

    # Section headers
    shdrs = [
        struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        struct.pack("<IIQQQQIIQQ", sh_name_offs[1], SHT_RELA, 2, rela_off, rela_off, rela_size, 8, 0, 8, 24),
        struct.pack("<IIQQQQIIQQ", sh_name_offs[2], 1, 2, rodata_vaddr, rodata_off, len(rodata_bytes), 0, 0, 8, 0),
        struct.pack("<IIQQQQIIQQ", sh_name_offs[3], 1, 2, fb_vaddr, fb_off, len(nv_fatbin), 0, 0, 8, 0),
        struct.pack("<IIQQQQIIQQ", sh_name_offs[4], 1, 2, eh_vaddr, eh_off, len(eh_frame_bytes), 0, 0, 8, 0),
        struct.pack("<IIQQQQIIQQ", sh_name_offs[5], 1, 3, data_vaddr, data_off, len(data_bytes), 0, 0, 8, 0),
        struct.pack("<IIQQQQIIQQ", sh_name_offs[6], 1, 3, seg_wrap_vaddr, seg_wrap_off, seg_wrap_size, 0, 0, 8, 0),
        struct.pack("<IIQQQQIIQQ", sh_name_offs[7], 8, 3, bss_vaddr, bss_off, bss_size, 0, 0, 32, 0),
        struct.pack("<IIQQQQIIQQ", sh_name_offs[8], SHT_SYMTAB, 0, 0, symtab_off, symtab_size, 9, 1 + len(containers), 8, 24),
        struct.pack("<IIQQQQIIQQ", sh_name_offs[9], 3, 0, 0, strtab_off, len(strtab), 0, 0, 1, 0),
        struct.pack("<IIQQQQIIQQ", sh_name_offs[10], 3, 0, 0, shstrtab_off, len(shstrtab), 0, 0, 1, 0),
    ]
    for idx, sh in enumerate(shdrs):
        buf[shoff + idx * 64 : shoff + (idx + 1) * 64] = sh

    meta = {
        "rodata_vaddr": rodata_vaddr,
        "fb_vaddr": fb_vaddr,
        "fb_off": fb_off,
        "fb_size": len(nv_fatbin),
        "eh_vaddr": eh_vaddr,
        "eh_off": eh_off,
        "data_vaddr": data_vaddr,
        "wrap_vaddr": seg_wrap_vaddr,
        "wrap_off": seg_wrap_off,
        "rela_off": rela_off,
        "symtab_off": symtab_off,
        "seg2_vaddr_end": seg2_vaddr + seg2_memsz,
    }
    return bytes(buf), meta


def _vaddr_to_foff(data: bytes, vaddr: int) -> int:
    hdr = parse_elf64_header(data)
    for i in range(hdr["e_phnum"]):
        pt, _pf, po, pv, _pp, pfsz, _pmsz, _pa = struct.unpack_from(
            "<IIQQQQQQ", data, hdr["e_phoff"] + i * hdr["e_phentsize"]
        )
        if pt == PT_LOAD and pv <= vaddr < pv + pfsz:
            return po + (vaddr - pv)
    raise AssertionError(f"vaddr 0x{vaddr:x} not mapped in any PT_LOAD")


def _read_wrappers_rela_syms(
    data: bytes,
    n_containers: int,
    *,
    wrapper_stride: int = 24,
    include_rela: bool = True,
) -> tuple[list[int], list[tuple[int, int]], list[int]]:
    secs = {s.name: s for s in parse_elf64_sections(data)}
    wsec = secs[".nvFatBinSegment"]
    wrappers: list[int] = []
    for i in range(n_containers):
        m, v, ptr = struct.unpack_from("<IIQ", data, wsec.sh_offset + i * wrapper_stride)
        assert m == FATBIN_WRAPPER_MAGIC and v == 1
        wrappers.append(ptr)

    relas: list[tuple[int, int]] = []
    if include_rela:
        rsec = secs[".rela.dyn"]
        for off in range(0, rsec.sh_size, 24):
            ro, _ri, ra = struct.unpack_from("<QQq", data, rsec.sh_offset + off)
            relas.append((ro, ra))

    ssec = secs[".symtab"]
    syms: list[int] = []
    for i in range(1, n_containers + 1):
        _sn, _si, _so, _shndx, st_val, _sz = struct.unpack_from("<IBBHQQ", data, ssec.sh_offset + i * 24)
        syms.append(st_val)

    return wrappers, relas, syms


def _assert_all_pt_loads_valid_and_disjoint(data: bytes) -> list[tuple[int, int, int, int, int, int]]:
    hdr = parse_elf64_header(data)
    loads: list[tuple[int, int, int, int, int, int]] = []
    pht_start = hdr["e_phoff"]
    pht_end = pht_start + hdr["e_phnum"] * hdr["e_phentsize"]
    pht_covered = False

    for i in range(hdr["e_phnum"]):
        pt, pf, po, pv, _pp, pfsz, pmsz, pa = struct.unpack_from(
            "<IIQQQQQQ", data, pht_start + i * hdr["e_phentsize"]
        )
        if pt == PT_LOAD:
            assert pa >= 4096 and (pa & (pa - 1)) == 0
            assert (po % pa) == (pv % pa), f"Misaligned PT_LOAD: off=0x{po:x} vaddr=0x{pv:x} align=0x{pa:x}"
            assert po + pfsz <= len(data)
            if po <= pht_start and po + pfsz >= pht_end:
                pht_covered = True
            loads.append((pf, po, pv, pfsz, pmsz, pa))

    assert pht_covered, "Program Header Table must be mapped inside a PT_LOAD segment"
    for a, b in zip(loads, loads[1:]):
        assert a[2] < b[2], "PT_LOAD vaddrs must be strictly ascending"
        assert a[2] + a[4] <= b[2], f"Overlapping PT_LOAD segments: 0x{a[2]+a[4]:x} > 0x{b[2]:x}"
    return loads


def test_multicontainer_rule_a_shrinking_and_zstd_inplace_zero_shift(tmp_path: Path) -> None:
    """Rule A: shrinking or fitting ZSTD/uncompressed replacements in a multi-container .nv_fatbin
    pad back to exact original padded_size -> 0 byte file shift and ZERO container pointer movement."""
    has_zstd = fatbin_mod._load_libzstd() is not None
    rng = random.Random(20261225)

    c0 = make_minimal_cubin(0x0600_7802, bytes(rng.getrandbits(8) for _ in range(1024)))
    c1 = make_minimal_cubin(0x0600_7802, bytes(rng.getrandbits(8) for _ in range(2048)))
    c2 = make_minimal_cubin(0x0600_7802, bytes(rng.getrandbits(8) for _ in range(1024)))

    # Replacement for c1 is SMALLER (shrinks!) so naive patching would shift c2 backwards!
    c1_smaller = make_minimal_cubin(0x0600_7802, b"\x5a" * 256)

    if has_zstd:
        z0 = compress_zstd(c0, level=3)
        z1 = compress_zstd(c1, level=3)
        z2 = compress_zstd(c2, level=3)
        flags = FATBIN_FLAG_COMPRESSED_ZSTD_CUDA13 | 0x11
        containers = [
            make_fatbin_container([(FATBIN_KIND_ELF, 120, z0, flags, len(c0))]),
            make_fatbin_container([(FATBIN_KIND_ELF, 120, z1, flags, len(c1))]),
            make_fatbin_container([(FATBIN_KIND_ELF, 120, z2, flags, len(c2))]),
        ]
    else:
        containers = [
            make_fatbin_container([(FATBIN_KIND_ELF, 120, c0, 0, 0)]),
            make_fatbin_container([(FATBIN_KIND_ELF, 120, c1, 0, 0)]),
            make_fatbin_container([(FATBIN_KIND_ELF, 120, c2, 0, 0)]),
        ]

    so_bytes, meta = _build_realistic_linked_cuda_so(containers)
    in_so = tmp_path / "multi_orig.so"
    out_so = tmp_path / "multi_rule_a.so"
    in_so.write_bytes(so_bytes)

    orig_wrappers, orig_relas, orig_syms = _read_wrappers_rela_syms(so_bytes, 3)

    c0_sha = hashlib.sha256(c0).hexdigest()
    c1_sha = hashlib.sha256(c1).hexdigest()
    c1_small_sha = hashlib.sha256(c1_smaller).hexdigest()
    c2_sha = hashlib.sha256(c2).hexdigest()

    rep = patch_binary(in_so, {c1_sha: c1_smaller}, out_so)
    assert rep.replacements_applied == 1
    assert rep.verified_roundtrip is True
    assert rep.new_size == rep.orig_size
    assert rep.details[0]["in_place"] is True

    patched = out_so.read_bytes()
    new_wrappers, new_relas, new_syms = _read_wrappers_rela_syms(patched, 3)
    assert new_wrappers == orig_wrappers
    assert new_relas == orig_relas
    assert new_syms == orig_syms

    # Every single container pointer MUST still land on 0xBA55ED50 magic!
    for ptr in new_wrappers:
        foff = _vaddr_to_foff(patched, ptr)
        assert struct.unpack_from("<I", patched, foff)[0] == FATBIN_MAGIC

    assert [c.sha256 for c in extract_cubins(out_so)] == [c0_sha, c1_small_sha, c2_sha]


def test_multicontainer_rule_b_growing_relocates_pt_load_and_rewrites_all_refs_and_repatches(
    tmp_path: Path,
) -> None:
    """Rule B: growing containers inside multi-container .nv_fatbin relocate .nv_fatbin to a new
    read-only PT_LOAD without moving ANY other section's vaddr, rewrite .nvFatBinSegment +
    .rela.dyn + .symtab accurately, and support idempotent re-patching via the tail PT_LOAD fast path."""
    has_zstd = fatbin_mod._load_libzstd() is not None
    rng = random.Random(20261226)

    c0 = make_minimal_cubin(0x0600_7802, bytes(rng.getrandbits(8) for _ in range(1024)))
    c1 = make_minimal_cubin(0x0600_7802, bytes(rng.getrandbits(8) for _ in range(1024)))
    c2 = make_minimal_cubin(0x0600_7802, bytes(rng.getrandbits(8) for _ in range(1024)))

    # Growing incompressible replacements (guaranteed larger even at ZSTD level 19!)
    c0_big = make_minimal_cubin(0x0600_7802, bytes(rng.getrandbits(8) for _ in range(6144)))
    c1_big = make_minimal_cubin(0x0600_7802, bytes(rng.getrandbits(8) for _ in range(5120)))
    c2_bigger = make_minimal_cubin(0x0600_7802, bytes(rng.getrandbits(8) for _ in range(8192)))

    if has_zstd:
        flags = FATBIN_FLAG_COMPRESSED_ZSTD_CUDA13 | 0x11
        containers = [
            make_fatbin_container([(FATBIN_KIND_ELF, 120, compress_zstd(c0, 3), flags, len(c0))]),
            make_fatbin_container([(FATBIN_KIND_ELF, 120, compress_zstd(c1, 3), flags, len(c1))]),
            make_fatbin_container([(FATBIN_KIND_ELF, 120, compress_zstd(c2, 3), flags, len(c2))]),
        ]
    else:
        containers = [
            make_fatbin_container([(FATBIN_KIND_ELF, 120, c0, 0, 0)]),
            make_fatbin_container([(FATBIN_KIND_ELF, 120, c1, 0, 0)]),
            make_fatbin_container([(FATBIN_KIND_ELF, 120, c2, 0, 0)]),
        ]

    so_bytes, meta = _build_realistic_linked_cuda_so(containers)
    in_so = tmp_path / "multi_grow_orig.so"
    out_so1 = tmp_path / "multi_grow_v1.so"
    out_so2 = tmp_path / "multi_grow_v2.so"
    in_so.write_bytes(so_bytes)

    orig_hdr = parse_elf64_header(so_bytes)
    orig_secs = {s.name: s for s in parse_elf64_sections(so_bytes)}

    shas = {
        "c0": hashlib.sha256(c0).hexdigest(),
        "c1": hashlib.sha256(c1).hexdigest(),
        "c2": hashlib.sha256(c2).hexdigest(),
        "c0_big": hashlib.sha256(c0_big).hexdigest(),
        "c1_big": hashlib.sha256(c1_big).hexdigest(),
        "c2_bigger": hashlib.sha256(c2_bigger).hexdigest(),
    }

    # Patch #1: grow c0 and c1, leaving c2 untouched (all 3 containers move to new PT_LOAD!)
    rep1 = patch_binary(in_so, {shas["c0"]: c0_big, shas["c1"]: c1_big}, out_so1)
    assert rep1.replacements_applied == 2
    assert rep1.verified_roundtrip is True

    b1 = out_so1.read_bytes()
    h1 = parse_elf64_header(b1)
    s1 = {s.name: s for s in parse_elf64_sections(b1)}
    loads1 = _assert_all_pt_loads_valid_and_disjoint(b1)

    # New read-only PT_LOAD appended strictly after .bss end!
    assert h1["e_phnum"] == orig_hdr["e_phnum"] + 1
    assert len(loads1) == 4
    assert loads1[-1][0] == PF_R
    assert loads1[-1][2] >= meta["seg2_vaddr_end"]

    # ZERO non-.nv_fatbin sections moved vaddr or file offset!
    for sname in (".rela.dyn", ".rodata", ".eh_frame_hdr", ".data", ".nvFatBinSegment", ".bss", ".symtab"):
        assert s1[sname].sh_addr == orig_secs[sname].sh_addr, f"{sname} sh_addr moved!"
        assert s1[sname].sh_offset == orig_secs[sname].sh_offset, f"{sname} sh_offset moved!"

    # Old .nv_fatbin slot zeroed out (no stale 0xBA55ED50 magic left behind!)
    old_slot = b1[meta["fb_off"] : meta["fb_off"] + meta["fb_size"]]
    assert FATBIN_MAGIC_BYTES not in old_slot
    assert old_slot == b"\x00" * meta["fb_size"]

    # .eh_frame_hdr sentinel bytes intact at exact original file offset!
    assert b1[meta["eh_off"] : meta["eh_off"] + 12] == b"EH_FRAME_HDR"

    # All 3 .nvFatBinSegment wrappers, .rela.dyn R_X86_64_RELATIVE entries, and .symtab fatbinData
    # symbols agree and resolve directly to 0xBA55ED50 headers inside the new .nv_fatbin!
    w1, r1, syms1 = _read_wrappers_rela_syms(b1, 3)
    assert r1[0] == (meta["data_vaddr"], meta["rodata_vaddr"])  # unrelated relocation untouched!
    rela_fatbin_addends = [ra for _ro, ra in r1[1:]]
    assert w1 == rela_fatbin_addends == syms1
    assert len(set(w1)) == 3
    for ptr in w1:
        assert s1[".nv_fatbin"].sh_addr <= ptr < s1[".nv_fatbin"].sh_addr + s1[".nv_fatbin"].sh_size
        foff = _vaddr_to_foff(b1, ptr)
        assert struct.unpack_from("<I", b1, foff)[0] == FATBIN_MAGIC

    assert [c.sha256 for c in extract_cubins(out_so1)] == [shas["c0_big"], shas["c1_big"], shas["c2"]]

    # Patch #2 (Re-patch already-relocated .so!): grow c2 -> fast path extends tail PT_LOAD in place!
    rep2 = patch_binary(out_so1, {shas["c2"]: c2_bigger}, out_so2)
    assert rep2.replacements_applied == 1
    assert rep2.verified_roundtrip is True

    b2 = out_so2.read_bytes()
    h2 = parse_elf64_header(b2)
    loads2 = _assert_all_pt_loads_valid_and_disjoint(b2)
    assert h2["e_phnum"] == h1["e_phnum"]  # NO redundant extra PT_LOAD added!
    assert len(loads2) == 4
    w2, r2, syms2 = _read_wrappers_rela_syms(b2, 3)
    assert w2 == [ra for _ro, ra in r2[1:]] == syms2
    for ptr in w2:
        foff = _vaddr_to_foff(b2, ptr)
        assert struct.unpack_from("<I", b2, foff)[0] == FATBIN_MAGIC
    assert [c.sha256 for c in extract_cubins(out_so2)] == [shas["c0_big"], shas["c1_big"], shas["c2_bigger"]]


def test_multicontainer_et_exec_32b_stride_aarch64_and_fail_closed(tmp_path: Path) -> None:
    """Verify: (1) direct .nvFatBinSegment relocation without .rela.dyn + 32-byte wrapper stride,
    (2) EM_AARCH64 R_AARCH64_RELATIVE relocation, and (3) fail-closed PatchError on unmapped pointer."""
    rng = random.Random(20261227)
    c0 = make_minimal_cubin(0x0600_7802, bytes(rng.getrandbits(8) for _ in range(512)))
    c1 = make_minimal_cubin(0x0600_7802, bytes(rng.getrandbits(8) for _ in range(512)))
    c0_big = make_minimal_cubin(0x0600_7802, bytes(rng.getrandbits(8) for _ in range(4096)))

    c0_sha = hashlib.sha256(c0).hexdigest()
    c1_sha = hashlib.sha256(c1).hexdigest()
    c0_big_sha = hashlib.sha256(c0_big).hexdigest()
    containers = [
        make_fatbin_container([(FATBIN_KIND_ELF, 120, c0, 0, 0)]),
        make_fatbin_container([(FATBIN_KIND_ELF, 120, c1, 0, 0)]),
    ]

    # 1. No .rela.dyn (ET_EXEC / SHT_RELR style) + 32-byte wrapper stride
    so_norela, _ = _build_realistic_linked_cuda_so(containers, include_rela=False, wrapper_stride=32)
    p_in1 = tmp_path / "norela.so"
    p_out1 = tmp_path / "norela_patched.so"
    p_in1.write_bytes(so_norela)
    rep1 = patch_binary(p_in1, {c0_sha: c0_big}, p_out1)
    assert rep1.replacements_applied == 1 and rep1.verified_roundtrip
    b1 = p_out1.read_bytes()
    _assert_all_pt_loads_valid_and_disjoint(b1)
    w1, _, syms1 = _read_wrappers_rela_syms(b1, 2, wrapper_stride=32, include_rela=False)
    assert w1 == syms1
    for ptr in w1:
        assert struct.unpack_from("<I", b1, _vaddr_to_foff(b1, ptr))[0] == FATBIN_MAGIC
    assert [c.sha256 for c in extract_cubins(p_out1)] == [c0_big_sha, c1_sha]

    # 2. AArch64 R_AARCH64_RELATIVE relocation
    so_arm, _ = _build_realistic_linked_cuda_so(containers, e_machine=EM_AARCH64, include_rela=True)
    p_in2 = tmp_path / "arm64.so"
    p_out2 = tmp_path / "arm64_patched.so"
    p_in2.write_bytes(so_arm)
    rep2 = patch_binary(p_in2, {c0_sha: c0_big}, p_out2)
    assert rep2.replacements_applied == 1 and rep2.verified_roundtrip
    b2 = p_out2.read_bytes()
    _assert_all_pt_loads_valid_and_disjoint(b2)
    w2, r2, syms2 = _read_wrappers_rela_syms(b2, 2)
    assert w2 == [ra for _ro, ra in r2[1:]] == syms2
    for ptr in w2:
        assert struct.unpack_from("<I", b2, _vaddr_to_foff(b2, ptr))[0] == FATBIN_MAGIC

    # 3. Fail-closed on corrupt/unmapped mid-section .rela.dyn fatbin target
    so_bad, _ = _build_realistic_linked_cuda_so(containers, corrupt_rela_offset_delta=12)
    p_bad = tmp_path / "bad_rela.so"
    p_bad.write_bytes(so_bad)
    with pytest.raises(PatchError, match="Unmapped fatbin relocation target"):
        patch_binary(p_bad, {c0_sha: c0_big}, tmp_path / "bad_out.so")
