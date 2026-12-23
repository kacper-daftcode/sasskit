"""Pure-stdlib ELF64, CUDA fatbin, wheel (.whl), and .nvlop container extractor.

Supports:
- Raw `.cubin` (ELF64 with ``e_machine == EM_CUDA (190)``)
- Host ELF64 `.o` / `.so` containing ``.nv_fatbin``, ``__nv_relfatbin``, or ``.nvFatBinSegment``
- Raw NVIDIA fatbin containers (magic ``0xBA55ED50``)
- Python wheels / zip archives (``.whl`` / ``.zip``) containing cubins, shared libs, or ``.nvlop``
- Signed MegaVM ``.nvlop`` JSON tasklet packages
"""

from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import importlib
import json
import struct
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ELF_MAGIC = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1
EM_CUDA = 190

FATBIN_MAGIC = 0xBA55ED50
FATBIN_MAGIC_BYTES = struct.pack("<I", FATBIN_MAGIC)
FATBIN_WRAPPER_MAGIC = 0x466243B1

FATBIN_KIND_PTX = 1
FATBIN_KIND_ELF = 2
FATBIN_KIND_NVVM = 4

# Known NVIDIA fatbin member header compression flags (u64 @ +0x28)
FATBIN_FLAG_COMPRESSED_ZLIB = 0x1000
FATBIN_FLAG_COMPRESSED_LZ4 = 0x2000
FATBIN_FLAG_COMPRESSED_ZSTD = 0x4000
FATBIN_FLAG_COMPRESSED_ZSTD_CUDA13 = 0x8000
FATBIN_FLAG_COMPRESSED_ZSTD_ANY = (
    FATBIN_FLAG_COMPRESSED_ZSTD | FATBIN_FLAG_COMPRESSED_ZSTD_CUDA13
)
FATBIN_FLAG_COMPRESSED_ANY = (
    FATBIN_FLAG_COMPRESSED_ZLIB
    | FATBIN_FLAG_COMPRESSED_LZ4
    | FATBIN_FLAG_COMPRESSED_ZSTD_ANY
)
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
_ZSTD_CONTENTSIZE_UNKNOWN = (1 << 64) - 1
_ZSTD_CONTENTSIZE_ERROR = (1 << 64) - 2
_LIBZSTD_CACHE: ctypes.CDLL | None | bool = False

FATBIN_SECTION_NAMES = frozenset({
    ".nv_fatbin",
    "__nv_relfatbin",
    ".nvFatBinSegment",
})


class FatbinError(RuntimeError):
    """Base error raised on malformed ELF, fatbin, or container inputs."""


class FatbinDecompressionError(FatbinError):
    """Raised when a compressed fatbin member cannot be decompressed."""


@dataclass(frozen=True)
class ExtractedCubin:
    """One extracted cubin (or raw `.nvlop` SASS tasklet) from a binary container."""

    source_path: str
    offset: int
    size: int
    arch: str
    data: bytes
    sha256: str
    member_name: str
    kind: str = "cubin"  # "cubin" | "nvlop"
    manifest: dict[str, Any] | None = None


@dataclass(frozen=True)
class Elf64Section:
    """Minimal ELF64 section header view."""

    name: str
    sh_type: int
    sh_flags: int
    sh_addr: int
    sh_offset: int
    sh_size: int


def _sm_number_to_canonical_arch(sm: int, is_arch_specific: bool = False) -> str:
    """Map numeric SM version + 'a' bit to canonical cubit/sasskit arch string."""
    if sm == 120:
        return "sm_120"
    if sm == 103:
        return "sm_103a"
    if sm == 100:
        return "sm_100a"
    if sm == 121:
        return "sm_121a"
    if sm == 107:
        return "sm_107"
    if sm <= 0:
        return "unknown"
    return f"sm_{sm}a" if is_arch_specific else f"sm_{sm}"


def detect_cubin_arch(data: bytes) -> str:
    """Decode canonical SM architecture from a CUDA ELF64 cubin header's ``e_flags``.

    Mirrors ``cubit::elf::parse_sm_version`` for both CUDA 12 and CUDA 13 ABIs:
    - CUDA 13 layout: low byte ``< 0x10`` (feature flags; bit 3 = ``'a'`` variant),
      SM number in bits ``[19:8]`` (e.g. ``0x0600_7802 -> sm_120``,
      ``0x0600_6702 -> sm_103a``, ``0x0600_640a -> sm_100a``,
      ``0x0600_7902 -> sm_121a``).
    - CUDA 12 / legacy layout: low byte ``>= 0x10`` is SM number,
      ``'a'`` variant bit in ``(e_flags >> 8) & 0x8``.
    """
    if len(data) < 0x34 or data[:4] != ELF_MAGIC or data[4] != ELFCLASS64 or data[5] != ELFDATA2LSB:
        return "unknown"
    (e_flags,) = struct.unpack_from("<I", data, 0x30)
    low = e_flags & 0xFF
    if low < 0x10:
        sm = (e_flags >> 8) & 0xFFF
        is_a = bool(e_flags & 0x08)
    else:
        sm = low
        is_a = bool((e_flags >> 8) & 0x08)
    return _sm_number_to_canonical_arch(sm, is_a)


def is_elf64(data: bytes) -> bool:
    """Return True if ``data`` starts with a valid little-endian ELF64 header."""
    return len(data) >= 64 and data[:4] == ELF_MAGIC and data[4] == ELFCLASS64 and data[5] == ELFDATA2LSB


def parse_elf64_header(data: bytes) -> dict[str, int]:
    """Parse a little-endian ELF64 file header using stdlib ``struct``."""
    if not is_elf64(data):
        raise FatbinError("Not a little-endian ELF64 binary")
    (
        e_type,
        e_machine,
        e_version,
        e_entry,
        e_phoff,
        e_shoff,
        e_flags,
        e_ehsize,
        e_phentsize,
        e_phnum,
        e_shentsize,
        e_shnum,
        e_shstrndx,
    ) = struct.unpack_from("<HHIQQQIHHHHHH", data, 16)
    return {
        "e_type": e_type,
        "e_machine": e_machine,
        "e_version": e_version,
        "e_entry": e_entry,
        "e_phoff": e_phoff,
        "e_shoff": e_shoff,
        "e_flags": e_flags,
        "e_ehsize": e_ehsize,
        "e_phentsize": e_phentsize,
        "e_phnum": e_phnum,
        "e_shentsize": e_shentsize,
        "e_shnum": e_shnum,
        "e_shstrndx": e_shstrndx,
    }


def parse_elf64_sections(data: bytes) -> list[Elf64Section]:
    """Parse ELF64 section headers and resolve section names via ``.shstrtab``."""
    hdr = parse_elf64_header(data)
    shoff = hdr["e_shoff"]
    shentsize = hdr["e_shentsize"]
    shnum = hdr["e_shnum"]
    shstrndx = hdr["e_shstrndx"]

    if shoff == 0 or shnum == 0 or shentsize < 64:
        return []
    if shoff + shnum * shentsize > len(data):
        raise FatbinError(
            f"ELF64 section table out of bounds (shoff={shoff}, shnum={shnum}, len={len(data)})"
        )

    raw_secs: list[tuple[int, int, int, int, int, int]] = []
    for idx in range(shnum):
        off = shoff + idx * shentsize
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size = struct.unpack_from(
            "<IIQQQQ", data, off
        )
        raw_secs.append((sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size))

    strtab = b""
    if 0 <= shstrndx < len(raw_secs):
        _, _, _, _, st_off, st_size = raw_secs[shstrndx]
        if st_off + st_size <= len(data):
            strtab = data[st_off : st_off + st_size]

    sections: list[Elf64Section] = []
    for sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size in raw_secs:
        name = ""
        if sh_name < len(strtab):
            end = strtab.find(b"\x00", sh_name)
            raw_name = strtab[sh_name:] if end == -1 else strtab[sh_name:end]
            name = raw_name.decode("utf-8", errors="replace")
        sections.append(
            Elf64Section(
                name=name,
                sh_type=sh_type,
                sh_flags=sh_flags,
                sh_addr=sh_addr,
                sh_offset=sh_offset,
                sh_size=sh_size,
            )
        )
    return sections


def _elf64_exact_extent(data: bytes) -> int:
    """Compute exact byte length of an ELF64 image to trim fatbin trailing padding."""
    if not is_elf64(data):
        return len(data)
    try:
        hdr = parse_elf64_header(data)
    except FatbinError:
        return len(data)

    extent = hdr["e_ehsize"] or 64
    if hdr["e_phoff"] and hdr["e_phnum"] and hdr["e_phentsize"]:
        ph_end = hdr["e_phoff"] + hdr["e_phnum"] * hdr["e_phentsize"]
        extent = max(extent, ph_end)
        for i in range(hdr["e_phnum"]):
            poff = hdr["e_phoff"] + i * hdr["e_phentsize"]
            if poff + 40 <= len(data):
                _p_type, _p_flags, p_offset, _p_vaddr, _p_paddr, p_filesz = struct.unpack_from(
                    "<IIQQQQ", data, poff
                )
                if p_offset + p_filesz <= len(data):
                    extent = max(extent, p_offset + p_filesz)

    if hdr["e_shoff"] and hdr["e_shnum"] and hdr["e_shentsize"]:
        sh_end = hdr["e_shoff"] + hdr["e_shnum"] * hdr["e_shentsize"]
        extent = max(extent, sh_end)
        for i in range(hdr["e_shnum"]):
            soff = hdr["e_shoff"] + i * hdr["e_shentsize"]
            if soff + 40 <= len(data):
                _sh_name, sh_type, _sh_flags, _sh_addr, sh_offset, sh_size = struct.unpack_from(
                    "<IIQQQQ", data, soff
                )
                # SHT_NOBITS == 8 occupies 0 bytes in file
                if sh_type != 8 and sh_offset + sh_size <= len(data):
                    extent = max(extent, sh_offset + sh_size)

    return min(extent, len(data))


def _load_libzstd() -> ctypes.CDLL | None:
    """Load system ``libzstd.so.1`` via ``ctypes`` as a zero-dependency zstd fallback."""
    global _LIBZSTD_CACHE
    if _LIBZSTD_CACHE is not False:
        return _LIBZSTD_CACHE  # type: ignore[return-value]

    candidates: list[str] = ["libzstd.so.1", "libzstd.so"]
    found = ctypes.util.find_library("zstd")
    if found and found not in candidates:
        candidates.append(found)

    for lib_name in candidates:
        try:
            lib = ctypes.CDLL(lib_name)
            lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
            lib.ZSTD_isError.restype = ctypes.c_uint
            lib.ZSTD_getErrorName.argtypes = [ctypes.c_size_t]
            lib.ZSTD_getErrorName.restype = ctypes.c_char_p
            lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            lib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
            lib.ZSTD_decompress.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            lib.ZSTD_decompress.restype = ctypes.c_size_t
            lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
            lib.ZSTD_compressBound.restype = ctypes.c_size_t
            lib.ZSTD_compress.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
            ]
            lib.ZSTD_compress.restype = ctypes.c_size_t
            _LIBZSTD_CACHE = lib
            return lib
        except (OSError, AttributeError):
            continue

    _LIBZSTD_CACHE = None
    return None


def _decompress_zstd_ctypes(
    lib: ctypes.CDLL,
    payload: bytes,
    expected_size: int | None = None,
) -> bytes:
    """Decompress a zstd payload using system ``libzstd`` via ``ctypes``."""
    src_len = len(payload)
    fcs = int(lib.ZSTD_getFrameContentSize(payload, src_len))
    if fcs == _ZSTD_CONTENTSIZE_ERROR:
        raise FatbinDecompressionError("zstd frame content size error via libzstd")

    exp = expected_size if (expected_size is not None and expected_size > 0) else 0
    if exp > 0 and fcs != _ZSTD_CONTENTSIZE_UNKNOWN and fcs > 0:
        cap = max(exp, fcs)
    elif exp > 0:
        cap = exp
    elif fcs != _ZSTD_CONTENTSIZE_UNKNOWN:
        cap = fcs
    else:
        cap = max(4096, src_len * 4)

    if cap == 0 and fcs == 0:
        return b""

    max_cap = max(cap, 512 * 1024 * 1024)
    while True:
        dst = ctypes.create_string_buffer(max(1, cap))
        res = int(lib.ZSTD_decompress(dst, cap, payload, src_len))
        if not lib.ZSTD_isError(res):
            return dst.raw[:res]
        err_raw = lib.ZSTD_getErrorName(res)
        err_str = err_raw.decode("utf-8", errors="replace") if err_raw else f"code {res}"
        if "too small" in err_str.lower() and cap < max_cap:
            cap = min(max_cap, max(cap * 2, 4096))
            continue
        raise FatbinDecompressionError(f"zstd decompression via libzstd failed: {err_str}")


def compress_zstd(data: bytes, level: int = 3) -> bytes:
    """Compress ``data`` with zstd via stdlib/Python modules or system ``libzstd.so.1``."""
    # Python 3.14+ stdlib compression.zstd
    try:
        mod = importlib.import_module("compression.zstd")
        try:
            return bytes(mod.compress(data, level=level))
        except TypeError:
            return bytes(mod.compress(data))
    except ImportError:
        pass
    # Third-party `zstandard`
    try:
        zstd = importlib.import_module("zstandard")
        cctx = zstd.ZstdCompressor(level=level)
        return bytes(cctx.compress(data))
    except ImportError:
        pass
    # Third-party `zstd`
    try:
        zstd_mod = importlib.import_module("zstd")
        try:
            return bytes(zstd_mod.compress(data, level))
        except TypeError:
            return bytes(zstd_mod.compress(data))
    except ImportError:
        pass
    # System libzstd.so.1 ctypes fallback
    lib = _load_libzstd()
    if lib is not None:
        src_len = len(data)
        bound = int(lib.ZSTD_compressBound(src_len))
        dst = ctypes.create_string_buffer(max(1, bound))
        res = int(lib.ZSTD_compress(dst, bound, data, src_len, int(level)))
        if lib.ZSTD_isError(res):
            err_raw = lib.ZSTD_getErrorName(res)
            err_str = err_raw.decode("utf-8", errors="replace") if err_raw else f"code {res}"
            raise FatbinDecompressionError(f"zstd compression via libzstd failed: {err_str}")
        return dst.raw[:res]
    raise FatbinDecompressionError(
        "Cannot zstd-compress fatbin member: no zstd backend is installed "
        "(install optional extra: `pip install zstandard`, or provide libzstd.so.1)."
    )


def _decompress_zstd(payload: bytes, expected_size: int | None = None) -> bytes:
    """Decompress zstd payload via Python modules or ``ctypes libzstd.so.1`` fallback."""
    exp = expected_size if (expected_size is not None and expected_size > 0) else 0
    # Python 3.14+ stdlib compression.zstd
    try:
        mod = importlib.import_module("compression.zstd")
        return bytes(mod.decompress(payload))
    except ImportError:
        pass
    # Third-party `zstandard`
    try:
        zstd = importlib.import_module("zstandard")
        dctx = zstd.ZstdDecompressor()
        if exp > 0:
            try:
                return bytes(dctx.decompress(payload, max_output_size=exp))
            except Exception:
                pass
        with dctx.stream_reader(payload) as reader:
            return bytes(reader.read())
    except ImportError:
        pass
    # Third-party `zstd`
    try:
        zstd_mod = importlib.import_module("zstd")
        return bytes(zstd_mod.decompress(payload))
    except ImportError:
        pass
    # System libzstd.so.1 ctypes fallback
    lib = _load_libzstd()
    if lib is not None:
        return _decompress_zstd_ctypes(lib, payload, expected_size=expected_size)
    raise FatbinDecompressionError(
        "Fatbin member is zstd-compressed, but no zstd decompressor is installed "
        "(install optional extra: `pip install zstandard`, or provide libzstd.so.1)."
    )


def _decompress_lz4(payload: bytes, expected_size: int) -> bytes:
    """Decompress LZ4-compressed fatbin payload if ``lz4`` is installed, else raise cleanly."""
    try:
        lz4_block = importlib.import_module("lz4.block")
        if expected_size > 0:
            return bytes(lz4_block.decompress(payload, uncompressed_size=expected_size))
        return bytes(lz4_block.decompress(payload))
    except ImportError:
        pass
    try:
        lz4_frame = importlib.import_module("lz4.frame")
        return bytes(lz4_frame.decompress(payload))
    except ImportError:
        pass
    raise FatbinDecompressionError(
        "Fatbin member is LZ4-compressed, but no lz4 decompressor is installed "
        "(install optional extra: `pip install lz4`)."
    )


def _decompress_member(
    payload: bytes,
    flags: int,
    compressed_size: int,
    decompressed_size: int,
) -> bytes:
    """Return uncompressed cubin bytes for a fatbin member, or raise FatbinDecompressionError."""
    # Uncompressed ELF fast path
    if payload[:4] == ELF_MAGIC and not (flags & FATBIN_FLAG_COMPRESSED_ANY):
        exact = _elf64_exact_extent(payload)
        return payload[:exact]

    raw = payload[:compressed_size] if 0 < compressed_size <= len(payload) else payload

    if (flags & FATBIN_FLAG_COMPRESSED_ZSTD_ANY) or raw.startswith(ZSTD_MAGIC):
        out = _decompress_zstd(raw, decompressed_size)
        return out[:decompressed_size] if decompressed_size > 0 else out

    if flags & FATBIN_FLAG_COMPRESSED_LZ4:
        out = _decompress_lz4(raw, decompressed_size)
        return out[:decompressed_size] if decompressed_size > 0 else out

    if (flags & FATBIN_FLAG_COMPRESSED_ZLIB) or (compressed_size > 0 and raw[:1] == b"\x78"):
        try:
            out = zlib.decompress(raw)
            return out[:decompressed_size] if decompressed_size > 0 else out
        except zlib.error as exc:
            raise FatbinDecompressionError(f"zlib fatbin decompression failed: {exc}") from exc

    # Unflagged but still non-ELF with decompressed_size set
    if decompressed_size > 0 and payload[:4] != ELF_MAGIC:
        raise FatbinDecompressionError(
            f"Fatbin member appears compressed (flags=0x{flags:x}, "
            f"compressed_size={compressed_size}, decompressed_size={decompressed_size}) "
            "with an unsupported compression algorithm."
        )

    return payload


def parse_fatbin_container(
    data: bytes,
    *,
    source_path: str = "<memory>",
    base_offset: int = 0,
    section_prefix: str = "fatbin",
    strict_decompression: bool = True,
) -> list[ExtractedCubin]:
    """Parse one or more concatenated NVIDIA ``0xBA55ED50`` fatbin containers."""
    results: list[ExtractedCubin] = []
    pos = 0
    container_idx = 0
    n = len(data)

    while pos + 16 <= n:
        (magic,) = struct.unpack_from("<I", data, pos)
        if magic != FATBIN_MAGIC:
            # Advance to next 0xBA55ED50 occurrence if padded between containers
            next_hit = data.find(FATBIN_MAGIC_BYTES, pos + 1)
            if next_hit == -1:
                break
            pos = next_hit
            continue

        _magic, _version, hdr_size, fat_size = struct.unpack_from("<IHHQ", data, pos)
        if hdr_size < 16 or pos + hdr_size > n:
            raise FatbinError(
                f"Invalid fatbin header at offset {base_offset + pos}: hdr_size={hdr_size}"
            )
        container_end = min(n, pos + hdr_size + fat_size)
        mpos = pos + hdr_size
        member_idx = 0

        while mpos + 64 <= container_end:
            (
                kind,
                _unk1,
                mhdr_size,
                padded_size,
                compressed_size,
                _unk2,
                _minor,
                _major,
                arch_num,
                name_off,
                name_len,
                flags,
                _zero,
                decomp_size,
            ) = struct.unpack_from("<HHIQIIHHIIIQQQ", data, mpos)

            if mhdr_size < 64 or mpos + mhdr_size > container_end:
                break

            payload_start = mpos + mhdr_size
            payload_end = min(container_end, payload_start + padded_size)

            if kind == FATBIN_KIND_ELF and payload_end > payload_start:
                raw_payload = data[payload_start:payload_end]
                obj_name = ""
                if name_off and name_len and mpos + name_off + name_len <= mpos + mhdr_size:
                    obj_name = (
                        data[mpos + name_off : mpos + name_off + name_len]
                        .rstrip(b"\x00")
                        .decode("utf-8", errors="replace")
                    )
                label = obj_name or f"{section_prefix}[{container_idx}:{member_idx}]"

                try:
                    cubin_bytes = _decompress_member(
                        raw_payload, flags, compressed_size, decomp_size
                    )
                except FatbinDecompressionError:
                    if strict_decompression:
                        raise
                    cubin_bytes = b""

                if cubin_bytes:
                    arch = detect_cubin_arch(cubin_bytes)
                    if arch == "unknown" and arch_num:
                        arch = _sm_number_to_canonical_arch(arch_num)
                    digest = hashlib.sha256(cubin_bytes).hexdigest()
                    results.append(
                        ExtractedCubin(
                            source_path=source_path,
                            offset=base_offset + payload_start,
                            size=len(cubin_bytes),
                            arch=arch,
                            data=cubin_bytes,
                            sha256=digest,
                            member_name=label,
                            kind="cubin",
                        )
                    )

            step = mhdr_size + padded_size
            if step == 0:
                break
            mpos += step
            member_idx += 1

        next_pos = pos + hdr_size + fat_size
        # Fatbin containers in .nv_fatbin are typically 8-byte aligned
        if next_pos % 8:
            next_pos += 8 - (next_pos % 8)
        if next_pos <= pos:
            break
        pos = next_pos
        container_idx += 1

    return results


def parse_nvlop_bytes(
    data: bytes,
    *,
    source_path: str = "<memory>",
    member_name: str = "",
) -> ExtractedCubin:
    """Parse a signed MegaVM ``.nvlop`` JSON tasklet package."""
    try:
        pkg = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FatbinError(f"Invalid .nvlop JSON package in {source_path}: {exc}") from exc

    if not isinstance(pkg, dict) or "manifest" not in pkg or "sass_hex" not in pkg:
        raise FatbinError(
            f"Malformed .nvlop package in {source_path}: expected 'manifest' and 'sass_hex'"
        )

    manifest = pkg["manifest"]
    if not isinstance(manifest, dict):
        raise FatbinError(f"Malformed .nvlop manifest in {source_path}")

    try:
        sass_bytes = bytes.fromhex(pkg["sass_hex"])
    except ValueError as exc:
        raise FatbinError(f"Invalid sass_hex in .nvlop {source_path}: {exc}") from exc

    digest = hashlib.sha256(sass_bytes).hexdigest()
    expected_sha = manifest.get("sass_sha256")
    if expected_sha and expected_sha.lower() != digest.lower():
        raise FatbinError(
            f".nvlop SHA-256 mismatch in {source_path}: "
            f"manifest={expected_sha} actual={digest}"
        )

    arch = str(manifest.get("arch", "unknown"))
    name = member_name or str(manifest.get("name", Path(source_path).stem))
    return ExtractedCubin(
        source_path=source_path,
        offset=0,
        size=len(sass_bytes),
        arch=arch,
        data=sass_bytes,
        sha256=digest,
        member_name=name,
        kind="nvlop",
        manifest=dict(manifest),
    )


def extract_cubins_from_bytes(
    data: bytes,
    *,
    source_path: str = "<memory>",
    member_prefix: str = "",
    strict_decompression: bool = True,
) -> list[ExtractedCubin]:
    """Extract cubins (or `.nvlop` tasklets) from raw bytes of any supported container."""
    prefix = f"{member_prefix}::" if member_prefix else ""

    # 1. ZIP / Python wheel (.whl)
    if len(data) >= 4 and data[:4] == b"PK\x03\x04":
        import io

        found: list[ExtractedCubin] = []
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                lname = info.filename.lower()
                if (
                    lname.endswith((".cubin", ".o", ".so", ".fatbin", ".nvlop"))
                    or ".so." in lname
                ):
                    member_bytes = zf.read(info.filename)
                    sub_prefix = f"{prefix}{info.filename}"
                    found.extend(
                        extract_cubins_from_bytes(
                            member_bytes,
                            source_path=source_path,
                            member_prefix=sub_prefix,
                            strict_decompression=strict_decompression,
                        )
                    )
        return found

    # 2. Signed .nvlop JSON package
    stripped = data.lstrip()
    if stripped.startswith(b"{") and (
        source_path.lower().endswith(".nvlop")
        or member_prefix.lower().endswith(".nvlop")
        or b'"sass_hex"' in data[:4096]
    ):
        return [
            parse_nvlop_bytes(
                data,
                source_path=source_path,
                member_name=member_prefix,
            )
        ]

    # 3. Direct raw fatbin container (0xBA55ED50)
    if len(data) >= 16 and struct.unpack_from("<I", data, 0)[0] == FATBIN_MAGIC:
        return parse_fatbin_container(
            data,
            source_path=source_path,
            base_offset=0,
            section_prefix=f"{prefix}fatbin",
            strict_decompression=strict_decompression,
        )

    # 4. ELF64 binary (.cubin, .o, .so)
    if is_elf64(data):
        hdr = parse_elf64_header(data)
        if hdr["e_machine"] == EM_CUDA:
            arch = detect_cubin_arch(data)
            digest = hashlib.sha256(data).hexdigest()
            return [
                ExtractedCubin(
                    source_path=source_path,
                    offset=0,
                    size=len(data),
                    arch=arch,
                    data=data,
                    sha256=digest,
                    member_name=member_prefix or Path(source_path).name,
                    kind="cubin",
                )
            ]

        sections = parse_elf64_sections(data)
        found = []
        fatbin_secs = [s for s in sections if s.name in FATBIN_SECTION_NAMES and s.sh_size >= 16]
        for sec in fatbin_secs:
            end = min(len(data), sec.sh_offset + sec.sh_size)
            sec_bytes = data[sec.sh_offset : end]
            found.extend(
                parse_fatbin_container(
                    sec_bytes,
                    source_path=source_path,
                    base_offset=sec.sh_offset,
                    section_prefix=f"{prefix}{sec.name}",
                    strict_decompression=strict_decompression,
                )
            )
        if found:
            return found

        # Fallback: stripped ELF without section headers but containing fatbin magic
        if FATBIN_MAGIC_BYTES in data:
            return parse_fatbin_container(
                data,
                source_path=source_path,
                base_offset=0,
                section_prefix=f"{prefix}raw_fatbin",
                strict_decompression=strict_decompression,
            )
        return []

    return []


def extract_cubins(
    path: str | Path,
    *,
    strict_decompression: bool = True,
) -> list[ExtractedCubin]:
    """Extract all cubins (or `.nvlop` tasklets) from a `.cubin`, `.o`, `.so`, `.whl`, or `.nvlop` file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Input file not found: {p}")
    data = p.read_bytes()
    return extract_cubins_from_bytes(
        data,
        source_path=str(p),
        strict_decompression=strict_decompression,
    )
