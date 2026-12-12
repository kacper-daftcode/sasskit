"""Shared test configuration and synthetic binary helpers for sasskit v2."""

from __future__ import annotations

import hashlib
import json
import struct
import zlib

from sasskit.backend.fatbin import (
    ELF_MAGIC,
    ELFCLASS64,
    ELFDATA2LSB,
    EM_CUDA,
    FATBIN_FLAG_COMPRESSED_LZ4,
    FATBIN_FLAG_COMPRESSED_ZLIB,
    FATBIN_FLAG_COMPRESSED_ZSTD,
    FATBIN_KIND_ELF,
    FATBIN_KIND_PTX,
    FATBIN_MAGIC,
    ZSTD_MAGIC,
)


def make_minimal_cubin(
    e_flags: int = 0x0600_7802,
    text_payload: bytes = b"\x00" * 32,
    *,
    abi13: bool = True,
) -> bytes:
    """Build a valid minimal little-endian ELF64 CUDA cubin with one `.text.k` section."""
    shstrtab = b"\x00.shstrtab\x00.text.k\x00"
    ehdr_size = 64
    shstr_off = ehdr_size
    text_off = shstr_off + len(shstrtab)
    if text_off % 16:
        text_off += 16 - (text_off % 16)
    shoff = text_off + len(text_payload)
    if shoff % 8:
        shoff += 8 - (shoff % 8)

    e_ident = bytearray(16)
    e_ident[0:4] = ELF_MAGIC
    e_ident[4] = ELFCLASS64
    e_ident[5] = ELFDATA2LSB
    e_ident[6] = 1  # EV_CURRENT
    e_ident[7] = 0x41 if abi13 else 0x33
    e_ident[8] = 8 if abi13 else 7

    ehdr = bytes(e_ident) + struct.pack(
        "<HHIQQQIHHHHHH",
        2,          # ET_EXEC
        EM_CUDA,    # e_machine = 190
        1,          # e_version
        0,          # e_entry
        0,          # e_phoff
        shoff,      # e_shoff
        e_flags,    # e_flags
        64,         # e_ehsize
        56,         # e_phentsize
        0,          # e_phnum
        64,         # e_shentsize
        3,          # e_shnum (NULL, .shstrtab, .text.k)
        1,          # e_shstrndx
    )

    sec_null = b"\x00" * 64
    # sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, sh_info, sh_addralign, sh_entsize
    sec_shstr = struct.pack("<IIQQQQIIQQ", 1, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0)
    sec_text = struct.pack("<IIQQQQIIQQ", 11, 1, 6, 0, text_off, len(text_payload), 0, 0, 16, 0)

    buf = bytearray(shoff + 3 * 64)
    buf[0:64] = ehdr
    buf[shstr_off : shstr_off + len(shstrtab)] = shstrtab
    buf[text_off : text_off + len(text_payload)] = text_payload
    buf[shoff : shoff + 64] = sec_null
    buf[shoff + 64 : shoff + 128] = sec_shstr
    buf[shoff + 128 : shoff + 192] = sec_text
    return bytes(buf)


def make_fatbin_container(
    members: list[tuple[int, int, bytes, int, int]],
) -> bytes:
    """Build a standard NVIDIA `0xBA55ED50` fatbin container.

    Each member tuple is ``(kind, arch_num, raw_payload, flags, decompressed_size)``.
    """
    body = bytearray()
    for kind, arch_num, payload, flags, decomp_size in members:
        comp_size = len(payload) if flags else 0
        padded = payload
        if len(padded) % 8:
            padded = padded + b"\x00" * (8 - (len(padded) % 8))
        mhdr = struct.pack(
            "<HHIQIIHHIIIQQQ",
            kind,
            0x0101,
            64,           # header_size
            len(padded),  # padded_size
            comp_size,    # compressed_size
            0,            # unknown2
            3,            # minor
            13,           # major
            arch_num,     # arch
            0,            # name_off
            0,            # name_len
            flags,        # flags
            0,            # zero
            decomp_size,  # decompressed_size
        )
        body.extend(mhdr)
        body.extend(padded)

    chdr = struct.pack("<IHHQ", FATBIN_MAGIC, 1, 16, len(body))
    return chdr + bytes(body)


def make_host_elf_with_fatbin(fatbin_bytes: bytes, section_name: str = ".nv_fatbin") -> bytes:
    """Build a valid host x86_64 ELF64 `.so`/`.o` containing a `.nv_fatbin` section."""
    sec_name_b = section_name.encode("ascii")
    shstrtab = b"\x00.shstrtab\x00" + sec_name_b + b"\x00"
    shstr_off = 64
    fb_off = shstr_off + len(shstrtab)
    if fb_off % 8:
        fb_off += 8 - (fb_off % 8)
    shoff = fb_off + len(fatbin_bytes)
    if shoff % 8:
        shoff += 8 - (shoff % 8)

    e_ident = bytearray(16)
    e_ident[0:4] = ELF_MAGIC
    e_ident[4] = ELFCLASS64
    e_ident[5] = ELFDATA2LSB
    e_ident[6] = 1

    ehdr = bytes(e_ident) + struct.pack(
        "<HHIQQQIHHHHHH",
        3,       # ET_DYN (.so)
        62,      # EM_X86_64
        1,
        0,
        0,
        shoff,
        0,
        64,
        56,
        0,
        64,
        3,
        1,
    )
    sec_null = b"\x00" * 64
    sec_shstr = struct.pack("<IIQQQQIIQQ", 1, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0)
    sec_fb = struct.pack("<IIQQQQIIQQ", 11, 1, 2, 0, fb_off, len(fatbin_bytes), 0, 0, 8, 0)

    buf = bytearray(shoff + 3 * 64)
    buf[0:64] = ehdr
    buf[shstr_off : shstr_off + len(shstrtab)] = shstrtab
    buf[fb_off : fb_off + len(fatbin_bytes)] = fatbin_bytes
    buf[shoff : shoff + 64] = sec_null
    buf[shoff + 64 : shoff + 128] = sec_shstr
    buf[shoff + 128 : shoff + 192] = sec_fb
    return bytes(buf)


def make_nvlop_json(
    sass_bytes: bytes,
    *,
    name: str = "op_tcgen05_v1",
    arch: str = "sm_103a",
    max_regs: int = 168,
    corrupt_sha: bool = False,
) -> bytes:
    """Build a synthetic `.nvlop` JSON package matching NVL-os `NvlopPackage`."""
    sha = hashlib.sha256(sass_bytes).hexdigest()
    if corrupt_sha:
        sha = "0" * 64
    pkg = {
        "manifest": {
            "schema_version": 1,
            "name": name,
            "version": "1.0.0",
            "arch": arch,
            "max_regs": max_regs,
            "max_uregs": 64,
            "ret_mode": "RET.REL.NODEC",
            "strict_dep_floors": True,
            "strict_tma_sfi": False,
            "sass_bytes_len": len(sass_bytes),
            "sass_sha256": sha,
        },
        "sass_hex": sass_bytes.hex(),
        "pubkey_hex": "aa" * 32,
        "signature_hex": "bb" * 64,
    }
    return json.dumps(pkg).encode("utf-8")


__all__ = [
    "FATBIN_FLAG_COMPRESSED_LZ4",
    "FATBIN_FLAG_COMPRESSED_ZLIB",
    "FATBIN_FLAG_COMPRESSED_ZSTD",
    "FATBIN_KIND_ELF",
    "FATBIN_KIND_PTX",
    "ZSTD_MAGIC",
    "make_fatbin_container",
    "make_host_elf_with_fatbin",
    "make_minimal_cubin",
    "make_nvlop_json",
    "zlib",
]
