"""Tests for T16: libsasskit_hook.so (C11 LD_PRELOAD), ArtifactStore, static patcher, and live SM120 silicon swap.

GPU SAFETY: All live CUDA tests pin strictly to idle GPU 0 (``CUDA_VISIBLE_DEVICES=0``).
Busy GPU 5 is never touched.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import struct
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path

import pytest

from conftest import (
    FATBIN_FLAG_COMPRESSED_ZLIB,
    FATBIN_KIND_ELF,
    FATBIN_KIND_PTX,
    make_fatbin_container,
    make_host_elf_with_fatbin,
    make_minimal_cubin,
)
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.backend.fatbin import (
    ELF_MAGIC,
    ELFCLASS64,
    ELFDATA2LSB,
    extract_cubins,
    parse_elf64_header,
    parse_elf64_sections,
)
from sasskit.backend.patcher import PatchError, PatchReport, patch_binary
from sasskit.store.registry import ArtifactStore, StoreEntry

REPO_ROOT = Path(__file__).resolve().parents[1]
CSRC_DIR = REPO_ROOT / "csrc"
HOOK_SO = REPO_ROOT / "build" / "libsasskit_hook.so"


def _sm120_write_const_sass(value_u32: int, name: str = "write_const") -> str:
    """Minimal standalone SM120 kernel writing a 32-bit constant to ``out[0]``."""
    return (
        f".entry {name}\n"
        "    .reg R0-R7\n"
        "    .param ptr out offset=0x0\n"
        "    LDCU.64 UR4, c[0x0][0x358] ;\n"
        "    LDC.64 R2, c[0x0][0x380] ;\n"
        f"    MOV R4, 0x{value_u32:08x} ;\n"
        "    STG.E desc[UR4][R2.64], R4 ;\n"
        "    EXIT ;\n"
        ".endentry\n"
    )


def _make_host_elf_with_fatbin_and_trailing_section(
    fatbin_bytes: bytes,
    trailing_payload: bytes,
    section_name: str = ".nv_fatbin",
) -> bytes:
    """Build a host x86_64 ELF64 `.so` with `.nv_fatbin` followed by a `.rodata` section."""
    sec_name_b = section_name.encode("ascii")
    shstrtab = b"\x00.shstrtab\x00" + sec_name_b + b"\x00.rodata\x00"
    fb_name_idx = len(b"\x00.shstrtab\x00")
    ro_name_idx = fb_name_idx + len(sec_name_b) + 1

    shstr_off = 64
    fb_off = shstr_off + len(shstrtab)
    if fb_off % 8:
        fb_off += 8 - (fb_off % 8)
    ro_off = fb_off + len(fatbin_bytes)
    if ro_off % 8:
        ro_off += 8 - (ro_off % 8)
    shoff = ro_off + len(trailing_payload)
    if shoff % 8:
        shoff += 8 - (shoff % 8)

    e_ident = bytearray(16)
    e_ident[0:4] = ELF_MAGIC
    e_ident[4] = ELFCLASS64
    e_ident[5] = ELFDATA2LSB
    e_ident[6] = 1

    ehdr = bytes(e_ident) + struct.pack(
        "<HHIQQQIHHHHHH",
        3,   # ET_DYN
        62,  # EM_X86_64
        1,
        0,
        0,
        shoff,
        0,
        64,
        56,
        0,
        64,
        4,   # NULL, .shstrtab, .nv_fatbin, .rodata
        1,
    )
    sec_null = b"\x00" * 64
    sec_shstr = struct.pack("<IIQQQQIIQQ", 1, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0)
    sec_fb = struct.pack("<IIQQQQIIQQ", fb_name_idx, 1, 2, 0, fb_off, len(fatbin_bytes), 0, 0, 8, 0)
    sec_ro = struct.pack("<IIQQQQIIQQ", ro_name_idx, 1, 2, 0, ro_off, len(trailing_payload), 0, 0, 8, 0)

    buf = bytearray(shoff + 4 * 64)
    buf[0:64] = ehdr
    buf[shstr_off : shstr_off + len(shstrtab)] = shstrtab
    buf[fb_off : fb_off + len(fatbin_bytes)] = fatbin_bytes
    buf[ro_off : ro_off + len(trailing_payload)] = trailing_payload
    buf[shoff : shoff + 64] = sec_null
    buf[shoff + 64 : shoff + 128] = sec_shstr
    buf[shoff + 128 : shoff + 192] = sec_fb
    buf[shoff + 192 : shoff + 256] = sec_ro
    return bytes(buf)


def _write_unmodified_cuda_runner(script_path: Path) -> None:
    """Write a standalone Python script that loads a cubin/fatbin on GPU 0 via CUDA Driver API.

    Uses ``RTLD_GLOBAL`` + global symbol lookup (``ctypes.CDLL(None)``) so standard Linux
    ``LD_PRELOAD`` interposition transparently intercepts CUDA Driver API calls without
    modifying a single line of the runner between baseline, record, and apply runs.
    """
    code = r'''
import ctypes
import sys
from pathlib import Path

mode = sys.argv[1]  # "load_data" | "load_data_ex" | "load_fatbin" | "load_fatbin_wrapper" | "load_library" | "ptx"
path = Path(sys.argv[2])
kernel_name = sys.argv[3].encode("utf-8") if len(sys.argv) > 3 else b"write_const"

# Load libcuda into global symbol scope, then resolve via default dynamic linker scope
ctypes.CDLL("libcuda.so.1", mode=ctypes.RTLD_GLOBAL)
cu = ctypes.CDLL(None)

c_int = ctypes.c_int
c_uint = ctypes.c_uint
c_size_t = ctypes.c_size_t
c_uint64 = ctypes.c_uint64
c_void_p = ctypes.c_void_p
c_char_p = ctypes.c_char_p
P = ctypes.POINTER

cu.cuInit.argtypes = [c_uint]
cu.cuInit.restype = c_int
cu.cuDeviceGet.argtypes = [P(c_int), c_int]
cu.cuDeviceGet.restype = c_int
cu.cuCtxCreate_v2.argtypes = [P(c_void_p), c_uint, c_int]
cu.cuCtxCreate_v2.restype = c_int
cu.cuCtxDestroy_v2.argtypes = [c_void_p]
cu.cuCtxDestroy_v2.restype = c_int
cu.cuCtxSynchronize.argtypes = []
cu.cuCtxSynchronize.restype = c_int
cu.cuMemAlloc_v2.argtypes = [P(c_uint64), c_size_t]
cu.cuMemAlloc_v2.restype = c_int
cu.cuMemFree_v2.argtypes = [c_uint64]
cu.cuMemFree_v2.restype = c_int
cu.cuMemcpyDtoH_v2.argtypes = [c_void_p, c_uint64, c_size_t]
cu.cuMemcpyDtoH_v2.restype = c_int
cu.cuModuleLoadData.argtypes = [P(c_void_p), c_void_p]
cu.cuModuleLoadData.restype = c_int
cu.cuModuleLoadDataEx.argtypes = [P(c_void_p), c_void_p, c_uint, c_void_p, P(c_void_p)]
cu.cuModuleLoadDataEx.restype = c_int
cu.cuModuleLoadFatBinary.argtypes = [P(c_void_p), c_void_p]
cu.cuModuleLoadFatBinary.restype = c_int
cu.cuModuleUnload.argtypes = [c_void_p]
cu.cuModuleUnload.restype = c_int
cu.cuModuleGetFunction.argtypes = [P(c_void_p), c_void_p, c_char_p]
cu.cuModuleGetFunction.restype = c_int
cu.cuLibraryLoadData.argtypes = [P(c_void_p), c_void_p, c_void_p, P(c_void_p), c_uint, c_void_p, P(c_void_p), c_uint]
cu.cuLibraryLoadData.restype = c_int
cu.cuLibraryGetKernel.argtypes = [P(c_void_p), c_void_p, c_char_p]
cu.cuLibraryGetKernel.restype = c_int
cu.cuLibraryUnload.argtypes = [c_void_p]
cu.cuLibraryUnload.restype = c_int
cu.cuKernelGetFunction.argtypes = [P(c_void_p), c_void_p]
cu.cuKernelGetFunction.restype = c_int
cu.cuLaunchKernel.argtypes = [
    c_void_p, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint,
    c_uint, c_void_p, P(c_void_p), P(c_void_p),
]
cu.cuLaunchKernel.restype = c_int

def check(rc, label):
    if rc != 0:
        raise RuntimeError(f"{label} failed with CUresult={rc}")

check(cu.cuInit(0), "cuInit")
dev = c_int(0)
check(cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet(0)")
ctx = c_void_p()
check(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev.value), "cuCtxCreate")

raw = path.read_bytes()
buf = ctypes.create_string_buffer(raw, len(raw))

if mode == "ptx":
    # ASCII PTX buffer (null-terminated) - hook must ignore and pass straight through
    ptx_buf = ctypes.create_string_buffer(raw)
    mod = c_void_p()
    rc = cu.cuModuleLoadData(ctypes.byref(mod), ptx_buf)
    if rc == 0:
        cu.cuModuleUnload(mod)
    cu.cuCtxDestroy_v2(ctx)
    print(f"ptx_rc={rc}")
    sys.exit(0)

mod = c_void_p()
lib = c_void_p()
fn = c_void_p()

if mode == "load_data":
    check(cu.cuModuleLoadData(ctypes.byref(mod), buf), "cuModuleLoadData")
    check(cu.cuModuleGetFunction(ctypes.byref(fn), mod, kernel_name), "cuModuleGetFunction")
elif mode == "load_data_ex":
    check(cu.cuModuleLoadDataEx(ctypes.byref(mod), buf, 0, None, None), "cuModuleLoadDataEx")
    check(cu.cuModuleGetFunction(ctypes.byref(fn), mod, kernel_name), "cuModuleGetFunction")
elif mode == "load_fatbin":
    check(cu.cuModuleLoadFatBinary(ctypes.byref(mod), buf), "cuModuleLoadFatBinary")
    check(cu.cuModuleGetFunction(ctypes.byref(fn), mod, kernel_name), "cuModuleGetFunction")
elif mode == "load_library":
    check(cu.cuLibraryLoadData(ctypes.byref(lib), buf, None, None, 0, None, None, 0), "cuLibraryLoadData")
    kern = c_void_p()
    check(cu.cuLibraryGetKernel(ctypes.byref(kern), lib, kernel_name), "cuLibraryGetKernel")
    check(cu.cuKernelGetFunction(ctypes.byref(fn), kern), "cuKernelGetFunction")
elif mode == "load_library_wrapper":
    class FatbinWrapper(ctypes.Structure):
        _fields_ = [
            ("magic", ctypes.c_uint32),
            ("version", ctypes.c_uint32),
            ("data", ctypes.c_void_p),
            ("filename_or_fatbins", ctypes.c_void_p),
        ]
    wrapper = FatbinWrapper(0x466243B1, 1, ctypes.addressof(buf), None)
    check(
        cu.cuLibraryLoadData(ctypes.byref(lib), ctypes.byref(wrapper), None, None, 0, None, None, 0),
        "cuLibraryLoadData(wrapper)",
    )
    kern = c_void_p()
    check(cu.cuLibraryGetKernel(ctypes.byref(kern), lib, kernel_name), "cuLibraryGetKernel")
    check(cu.cuKernelGetFunction(ctypes.byref(fn), kern), "cuKernelGetFunction")
else:
    raise ValueError(f"Unknown mode: {mode}")

d_out = c_uint64(0)
check(cu.cuMemAlloc_v2(ctypes.byref(d_out), 4), "cuMemAlloc")
params = (c_void_p * 1)(ctypes.addressof(d_out))
check(cu.cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, None, params, None), "cuLaunchKernel")
check(cu.cuCtxSynchronize(), "cuCtxSynchronize")

h_out = ctypes.c_uint32(0)
check(cu.cuMemcpyDtoH_v2(ctypes.byref(h_out), d_out, 4), "cuMemcpyDtoH")
check(cu.cuMemFree_v2(d_out), "cuMemFree")
if mod.value:
    check(cu.cuModuleUnload(mod), "cuModuleUnload")
if lib.value:
    check(cu.cuLibraryUnload(lib), "cuLibraryUnload")
check(cu.cuCtxDestroy_v2(ctx), "cuCtxDestroy")

print(hex(h_out.value))
'''
    script_path.write_text(code.lstrip(), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. C11 Build Verification (zero warnings with -Wall -Wextra -Werror)
# ---------------------------------------------------------------------------


def test_build_libsasskit_hook_clean_zero_warnings() -> None:
    proc = subprocess.run(
        ["make", "-C", str(CSRC_DIR), "clean", "all"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"make failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "warning:" not in proc.stderr.lower()
    assert HOOK_SO.is_file()

    # Verify zero external library dependencies (no OpenSSL, no libcuda/libcudart DT_NEEDED)
    ldd_proc = subprocess.run(["ldd", str(HOOK_SO)], capture_output=True, text=True, check=True)
    assert "libssl" not in ldd_proc.stdout
    assert "libcrypto" not in ldd_proc.stdout
    assert "libcuda" not in ldd_proc.stdout
    assert "libcudart" not in ldd_proc.stdout

    # Verify all CUDA Driver API, CUDART, and dlsym hooks are exported
    nm_proc = subprocess.run(
        ["nm", "-D", "--defined-only", str(HOOK_SO)],
        capture_output=True,
        text=True,
        check=True,
    )
    for sym in (
        "cuModuleLoad",
        "cuModuleLoadData",
        "cuModuleLoadDataEx",
        "cuModuleLoadFatBinary",
        "cuLibraryLoadData",
        "cuLibraryLoadFromFile",
        "cuLinkComplete",
        "cuGetProcAddress",
        "cuGetProcAddress_v2",
        "cudaGetDriverEntryPoint@@libcudart.so.13",
        "cudaGetDriverEntryPointByVersion@@libcudart.so.13",
        "cudaLibraryLoadData@@libcudart.so.13",
        "cudaLibraryLoadData@libcudart.so.12",
        "cudaLibraryLoadFromFile@@libcudart.so.13",
        "__cudaRegisterFatBinary@@libcudart.so.13",
        "__cudaRegisterFatBinary@libcudart.so.12",
        "__cudaRegisterFatBinaryEnd@@libcudart.so.13",
        "__cudaRegisterFunction@@libcudart.so.13",
        "dlsym",
    ):
        assert sym in nm_proc.stdout


def _ensure_hook_so() -> None:
    if not HOOK_SO.is_file():
        proc = subprocess.run(
            ["make", "-C", str(CSRC_DIR), "all"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"make failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


def test_hook_file_load_apis_offline_cpu(tmp_path: Path) -> None:
    """Offline CPU-only test (zero GPU touched) verifying cuModuleLoad, cuLibraryLoadFromFile,
    and cuGetProcAddress{,_v2} interception in both record and apply modes plus fail-safe edges.
    """
    _ensure_hook_so()
    assert HOOK_SO.is_file(), f"Missing compiled hook: {HOOK_SO}"

    # Build a tiny fake libcuda mock + driver harness executable in tmp_path
    mock_c = tmp_path / "mock_cuda.c"
    mock_so = tmp_path / "libmock_cuda.so"
    harness_c = tmp_path / "harness.c"
    harness_bin = tmp_path / "harness"

    mock_c.write_text(
        r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int cuModuleLoad(void **module, const char *fname) {
    if (module) *module = (void *)0x1111;
    printf("REAL cuModuleLoad:%s\n", fname ? fname : "(null)");
    return 0;
}

int cuLibraryLoadFromFile(
    void **library,
    const char *fileName,
    void *jitOptions,
    void **jitOptionsValues,
    unsigned int numJitOptions,
    void *libraryOptions,
    void **libraryOptionValues,
    unsigned int numLibraryOptions
) {
    (void)jitOptions; (void)jitOptionsValues; (void)numJitOptions;
    (void)libraryOptions; (void)libraryOptionValues; (void)numLibraryOptions;
    if (library) *library = (void *)0x2222;
    printf("REAL cuLibraryLoadFromFile:%s\n", fileName ? fileName : "(null)");
    return 0;
}

int cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, uint64_t flags) {
    (void)cudaVersion; (void)flags;
    if (!symbol || !pfn) return 1;
    if (strcmp(symbol, "cuModuleLoad") == 0) {
        *pfn = (void *)cuModuleLoad;
        return 0;
    }
    if (strcmp(symbol, "cuLibraryLoadFromFile") == 0) {
        *pfn = (void *)cuLibraryLoadFromFile;
        return 0;
    }
    return 1;
}

int cuGetProcAddress_v2(
    const char *symbol,
    void **pfn,
    int cudaVersion,
    uint64_t flags,
    int *symbolStatus
) {
    if (symbolStatus) *symbolStatus = 0;
    return cuGetProcAddress(symbol, pfn, cudaVersion, flags);
}
""",
        encoding="utf-8",
    )

    harness_c.write_text(
        r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern int cuModuleLoad(void **module, const char *fname);
extern int cuLibraryLoadFromFile(
    void **library,
    const char *fileName,
    void *jitOptions,
    void **jitOptionsValues,
    unsigned int numJitOptions,
    void *libraryOptions,
    void **libraryOptionValues,
    unsigned int numLibraryOptions
);
extern int cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, uint64_t flags);
extern int cuGetProcAddress_v2(
    const char *symbol,
    void **pfn,
    int cudaVersion,
    uint64_t flags,
    int *symbolStatus
);

typedef int (*fn_mod_load_t)(void **, const char *);
typedef int (*fn_lib_load_t)(void **, const char *, void *, void **, unsigned int, void *, void **, unsigned int);

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const char *mode = argv[1];
    const char *path = argv[2];
    void *handle = NULL;
    if (strcmp(mode, "mod") == 0) {
        return cuModuleLoad(&handle, path);
    }
    if (strcmp(mode, "lib") == 0) {
        return cuLibraryLoadFromFile(&handle, path, NULL, NULL, 0, NULL, NULL, 0);
    }
    if (strcmp(mode, "gpa_mod") == 0) {
        void *pfn = NULL;
        if (cuGetProcAddress("cuModuleLoad", &pfn, 12000, 0) != 0 || !pfn) return 3;
        fn_mod_load_t fn = NULL;
        memcpy(&fn, &pfn, sizeof(fn));
        return fn(&handle, path);
    }
    if (strcmp(mode, "gpa2_lib") == 0) {
        void *pfn = NULL;
        int st = -1;
        if (cuGetProcAddress_v2("cuLibraryLoadFromFile", &pfn, 12000, 0, &st) != 0 || !pfn) return 4;
        fn_lib_load_t fn = NULL;
        memcpy(&fn, &pfn, sizeof(fn));
        return fn(&handle, path, NULL, NULL, 0, NULL, NULL, 0);
    }
    return 5;
}
""",
        encoding="utf-8",
    )

    subprocess.run(
        ["gcc", "-std=c11", "-O2", "-shared", "-fPIC", "-o", str(mock_so), str(mock_c)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            "gcc",
            "-std=c11",
            "-O2",
            "-o",
            str(harness_bin),
            str(harness_c),
            f"-L{tmp_path}",
            "-lmock_cuda",
            f"-Wl,-rpath,{tmp_path}",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    orig_cubin = make_minimal_cubin(0x0600_7802, b"\x11" * 64)
    opt_cubin = make_minimal_cubin(0x0600_7802, b"\x22" * 80)
    orig_fb = make_fatbin_container([(FATBIN_KIND_ELF, 120, orig_cubin, 0, 0)])
    opt_fb = make_fatbin_container([(FATBIN_KIND_ELF, 120, opt_cubin, 0, 0)])

    orig_sha = hashlib.sha256(orig_cubin).hexdigest()
    orig_fb_sha = hashlib.sha256(orig_fb).hexdigest()

    orig_cubin_path = tmp_path / "kernel.cubin"
    orig_cubin_path.write_bytes(orig_cubin)
    orig_fb_path = tmp_path / "kernel.fatbin"
    orig_fb_path.write_bytes(orig_fb)
    ptx_path = tmp_path / "kernel.ptx"
    ptx_path.write_text(".version 8.8\n.target sm_120\n", encoding="utf-8")
    empty_path = tmp_path / "empty.cubin"
    empty_path.write_bytes(b"")

    store_dir = tmp_path / "store"
    store = ArtifactStore(store_dir)
    entry_cubin = store.register(orig_cubin, opt_cubin, arch="sm_120", kernel_name="k_file")
    entry_fb = store.register(orig_fb, opt_fb, arch="sm_120", kernel_name="k_fb")

    def run_hook(mode_arg: str, target: Path, hook_env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        for k in ("LD_PRELOAD", "SASSKIT_MODE", "SASSKIT_STORE", "SASSKIT_VERBOSE", "NVL_SASSKIT_MODE", "NVL_SASSKIT_STORE"):
            env.pop(k, None)
        env["LD_PRELOAD"] = str(HOOK_SO)
        env.update(hook_env)
        return subprocess.run(
            [str(harness_bin), mode_arg, str(target)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    # 1. Record mode: cuModuleLoad (cubin) and cuLibraryLoadFromFile (fatbin)
    p_rec_mod = run_hook("mod", orig_cubin_path, {"SASSKIT_MODE": "record", "SASSKIT_STORE": str(store_dir), "SASSKIT_VERBOSE": "1"})
    assert p_rec_mod.returncode == 0, p_rec_mod.stderr
    assert p_rec_mod.stdout.strip() == f"REAL cuModuleLoad:{orig_cubin_path}"
    assert (store_dir / "captured" / f"{orig_sha}.cubin").read_bytes() == orig_cubin

    p_rec_lib = run_hook("lib", orig_fb_path, {"SASSKIT_MODE": "record", "SASSKIT_STORE": str(store_dir), "SASSKIT_VERBOSE": "1"})
    assert p_rec_lib.returncode == 0, p_rec_lib.stderr
    assert p_rec_lib.stdout.strip() == f"REAL cuLibraryLoadFromFile:{orig_fb_path}"
    assert (store_dir / "captured" / f"{orig_fb_sha}.cubin").read_bytes() == orig_fb

    events = [json.loads(ln) for ln in (store_dir / "captured" / "events.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [e["api"] for e in events] == ["cuModuleLoad", "cuLibraryLoadFromFile"]
    assert [e["sha256"] for e in events] == [orig_sha, orig_fb_sha]

    # 2. Apply mode: direct calls + cuGetProcAddress / cuGetProcAddress_v2 overrides!
    expected_opt_cubin_path = store_dir / entry_cubin.rel_path
    expected_opt_fb_path = store_dir / entry_fb.rel_path

    p_app_mod = run_hook("mod", orig_cubin_path, {"SASSKIT_MODE": "apply", "SASSKIT_STORE": str(store_dir), "SASSKIT_VERBOSE": "1"})
    assert p_app_mod.returncode == 0, p_app_mod.stderr
    assert p_app_mod.stdout.strip() == f"REAL cuModuleLoad:{expected_opt_cubin_path}"
    assert "[sasskit_hook] apply: api=cuModuleLoad" in p_app_mod.stderr

    p_app_lib = run_hook("lib", orig_fb_path, {"SASSKIT_MODE": "apply", "SASSKIT_STORE": str(store_dir), "SASSKIT_VERBOSE": "1"})
    assert p_app_lib.returncode == 0, p_app_lib.stderr
    assert p_app_lib.stdout.strip() == f"REAL cuLibraryLoadFromFile:{expected_opt_fb_path}"
    assert "[sasskit_hook] apply: api=cuLibraryLoadFromFile" in p_app_lib.stderr

    p_gpa_mod = run_hook("gpa_mod", orig_cubin_path, {"SASSKIT_MODE": "apply", "SASSKIT_STORE": str(store_dir)})
    assert p_gpa_mod.returncode == 0, p_gpa_mod.stderr
    assert p_gpa_mod.stdout.strip() == f"REAL cuModuleLoad:{expected_opt_cubin_path}"

    p_gpa2_lib = run_hook("gpa2_lib", orig_fb_path, {"SASSKIT_MODE": "apply", "SASSKIT_STORE": str(store_dir)})
    assert p_gpa2_lib.returncode == 0, p_gpa2_lib.stderr
    assert p_gpa2_lib.stdout.strip() == f"REAL cuLibraryLoadFromFile:{expected_opt_fb_path}"

    applied = store.list_applied_events()
    assert len(applied) == 4
    assert [a["api"] for a in applied] == [
        "cuModuleLoad",
        "cuLibraryLoadFromFile",
        "cuModuleLoad",
        "cuLibraryLoadFromFile",
    ]

    # 3. Fail-safe edge cases: PTX text, empty file, directory -> passed untouched!
    for passthrough_path in (ptx_path, empty_path, tmp_path):
        p_pt = run_hook("mod", passthrough_path, {"SASSKIT_MODE": "record", "SASSKIT_STORE": str(store_dir)})
        assert p_pt.returncode == 0
        assert p_pt.stdout.strip() == f"REAL cuModuleLoad:{passthrough_path}"

    # 4. Fail-safe apply on missing/unreadable replacement -> passes original untouched!
    bad_store = tmp_path / "bad_file_store"
    bad_store.mkdir()
    (bad_store / "index.tsv").write_text(f"{orig_sha}\tsm_120\t0\tblobs/missing.cubin\n", encoding="utf-8")
    p_miss = run_hook("mod", orig_cubin_path, {"SASSKIT_MODE": "apply", "SASSKIT_STORE": str(bad_store), "SASSKIT_VERBOSE": "1"})
    assert p_miss.returncode == 0
    assert p_miss.stdout.strip() == f"REAL cuModuleLoad:{orig_cubin_path}"
    assert "passing original" in p_miss.stderr


# ---------------------------------------------------------------------------
# 2. Content-Addressed ArtifactStore Tests
# ---------------------------------------------------------------------------


def test_artifact_store_register_lookup_tsv_and_tamper_detection(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "store")
    orig = make_minimal_cubin(0x0600_7802, b"\x11" * 64)
    opt = make_minimal_cubin(0x0600_7802, b"\x22" * 80)
    opt_slice = make_minimal_cubin(0x0600_7802, b"\x33" * 80)

    orig_sha = hashlib.sha256(orig).hexdigest()
    opt_sha = hashlib.sha256(opt).hexdigest()

    entry = store.register(
        orig,
        opt,
        arch="sm120",
        kernel_name="gemm_k",
        sm_slice=0,
        cert={"accepted": True, "speedup": 1.42},
        speedup=1.42,
        metadata={"pass": "reuse_inject"},
    )
    assert isinstance(entry, StoreEntry)
    assert entry.orig_sha256 == orig_sha
    assert entry.opt_sha256 == opt_sha
    assert entry.arch == "sm_120"
    assert entry.kernel_name == "gemm_k"
    assert entry.sm_slice == 0
    assert entry.rel_path == f"blobs/{opt_sha}.cubin"
    assert entry.cert_path == f"certs/{opt_sha}.json"
    assert entry.speedup == pytest.approx(1.42)
    assert (store.root / entry.rel_path).read_bytes() == opt
    assert json.loads((store.root / entry.cert_path).read_text(encoding="utf-8"))["accepted"] is True

    # Register slice-specific variant for same orig cubin
    entry_s24 = store.register(
        orig,
        opt_slice,
        arch="sm_120",
        kernel_name="gemm_k",
        sm_slice=24,
        speedup=1.55,
    )
    assert len(store.list_entries()) == 2

    # Lookup semantics
    assert store.lookup(orig_sha) == entry  # defaults to sm_slice=0
    assert store.lookup(orig_sha, arch="sm_120", sm_slice=24) == entry_s24
    assert store.lookup(orig_sha, arch="sm_103a") is None
    assert store.lookup("0" * 64) is None

    # Verify exact index.tsv format expected by libsasskit_hook.so
    tsv_lines = [
        ln
        for ln in store.index_tsv_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    assert len(tsv_lines) == 2
    assert tsv_lines[0] == f"{orig_sha}\tsm_120\t0\tblobs/{opt_sha}.cubin"
    assert tsv_lines[1] == f"{orig_sha}\tsm_120\t24\tblobs/{entry_s24.opt_sha256}.cubin"

    # Integrity check passes on clean store
    assert store.verify_integrity() == []

    # Tamper detection: flip 1 byte in stored blob -> verify_integrity catches SHA-256 mismatch!
    blob_path = store.root / entry.rel_path
    tampered = bytearray(blob_path.read_bytes())
    tampered[-1] ^= 0xFF
    blob_path.write_bytes(bytes(tampered))
    errs = store.verify_integrity()
    assert len(errs) == 1
    assert "SHA-256 mismatch" in errs[0]

    # Restore blob and verify out-of-sync index.tsv detection
    blob_path.write_bytes(opt)
    assert store.verify_integrity() == []
    store.index_tsv_path.write_text("# truncated\n", encoding="utf-8")
    errs_tsv = store.verify_integrity()
    assert any("index.tsv" in e for e in errs_tsv)


def test_artifact_store_list_captured(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "store")
    cap_dir = store.captured_dir
    cap_dir.mkdir(parents=True, exist_ok=True)
    cubin = make_minimal_cubin(0x0600_7802, b"\xaa" * 32)
    sha = hashlib.sha256(cubin).hexdigest()
    (cap_dir / f"{sha}.cubin").write_bytes(cubin)
    ev1 = {"ts_ns": 1000, "pid": 42, "api": "cuModuleLoadData", "sha256": sha, "size": len(cubin)}
    ev2 = {"ts_ns": 2000, "pid": 42, "api": "cuModuleLoadDataEx", "sha256": sha, "size": len(cubin)}
    (cap_dir / "events.jsonl").write_text(json.dumps(ev1) + "\n" + json.dumps(ev2) + "\n", encoding="utf-8")

    captured = store.list_captured()
    assert len(captured) == 1
    rec = captured[0]
    assert rec["sha256"] == sha
    assert rec["exists"] is True
    assert rec["size"] == len(cubin)
    assert rec["arch"] == "sm_120"
    assert rec["event_count"] == 2
    assert rec["apis"] == ["cuModuleLoadData", "cuModuleLoadDataEx"]
    assert rec["first_ts_ns"] == 1000
    assert rec["last_ts_ns"] == 2000


# ---------------------------------------------------------------------------
# 3. Static Binary Surgeon (patch_binary) Tests: .cubin, .o/.so, .whl
# ---------------------------------------------------------------------------


def test_patch_binary_raw_cubin_with_cubit_roundtrip(tmp_path: Path) -> None:
    bridge = CubitBridge()
    if not bridge.has_v2_api:
        pytest.skip("Requires live `cubit` PyO3 v2 wheel")
    orig_cubin, _ = bridge.asm_standalone(_sm120_write_const_sass(0x11111111), arch="sm_120")
    opt_cubin, _ = bridge.asm_standalone(_sm120_write_const_sass(0xCAFEBABE), arch="sm_120")
    orig_sha = hashlib.sha256(orig_cubin).hexdigest()
    opt_sha = hashlib.sha256(opt_cubin).hexdigest()

    in_path = tmp_path / "orig.cubin"
    out_path = tmp_path / "patched.cubin"
    in_path.write_bytes(orig_cubin)

    # Exact SHA-256 replacement + cubit disassemble_frozen round-trip verification
    rep = patch_binary(in_path, {orig_sha: opt_cubin}, out_path, bridge=bridge)
    assert isinstance(rep, PatchReport)
    assert rep.container_kind == "cubin"
    assert rep.replacements_applied == 1
    assert rep.verified_roundtrip is True
    assert out_path.read_bytes() == opt_cubin
    assert rep.details[0]["new_sha256"] == opt_sha
    assert rep.details[0]["cubit_disasm_verified"] is True

    # Wildcard "*" direct replacement
    out_wild = tmp_path / "patched_wild.cubin"
    rep_wild = patch_binary(in_path, {"*": opt_cubin}, out_wild, bridge=bridge)
    assert rep_wild.replacements_applied == 1
    assert out_wild.read_bytes() == opt_cubin

    # Invalid replacement fails closed
    with pytest.raises(PatchError, match="ELF64"):
        patch_binary(in_path, {orig_sha: b"NOT_AN_ELF"}, tmp_path / "bad.cubin")


def test_patch_binary_host_elf_same_size_growing_shrinking_and_zlib(tmp_path: Path) -> None:
    orig_120 = make_minimal_cubin(0x0600_7802, b"\x11" * 32)
    same_120 = make_minimal_cubin(0x0600_7802, b"\x22" * 32)
    bigger_120 = make_minimal_cubin(0x0600_7802, b"\x33" * 240)
    smaller_120 = make_minimal_cubin(0x0600_7802, b"\x44" * 16)
    sibling_103 = make_minimal_cubin(0x0600_6702, b"\x55" * 48)
    opt_103 = make_minimal_cubin(0x0600_6702, b"\x66" * 128)

    orig_120_sha = hashlib.sha256(orig_120).hexdigest()
    same_120_sha = hashlib.sha256(same_120).hexdigest()
    bigger_120_sha = hashlib.sha256(bigger_120).hexdigest()
    smaller_120_sha = hashlib.sha256(smaller_120).hexdigest()
    sibling_103_sha = hashlib.sha256(sibling_103).hexdigest()
    opt_103_sha = hashlib.sha256(opt_103).hexdigest()

    # Build synthetic host .so with uncompressed SM120 + PTX + zlib-compressed SM103a + trailing .rodata!
    trailing_rodata = b"SASSKIT_TRAILING_RODATA_SENTINEL_1234567890"
    fb = make_fatbin_container([
        (FATBIN_KIND_ELF, 120, orig_120, 0, 0),
        (FATBIN_KIND_PTX, 120, b".version 8.8\n.target sm_120\n", 0, 0),
        (FATBIN_KIND_ELF, 103, zlib.compress(sibling_103), FATBIN_FLAG_COMPRESSED_ZLIB, len(sibling_103)),
    ])
    so_bytes = _make_host_elf_with_fatbin_and_trailing_section(fb, trailing_rodata)
    in_so = tmp_path / "libtest.so"
    in_so.write_bytes(so_bytes)

    # 1. Same-size replacement
    out_same = tmp_path / "libtest_same.so"
    rep_same = patch_binary(in_so, {orig_120_sha: same_120}, out_same)
    assert rep_same.container_kind == "elf_fatbin"
    assert rep_same.replacements_applied == 1
    assert rep_same.verified_roundtrip is True
    assert rep_same.new_size == rep_same.orig_size
    ext_same = extract_cubins(out_same)
    assert [c.sha256 for c in ext_same] == [same_120_sha, sibling_103_sha]

    # 2. Size-GROWING replacement (both uncompressed SM120 AND zlib SM103a!)
    out_grow = tmp_path / "libtest_grow.so"
    rep_grow = patch_binary(in_so, {orig_120_sha: bigger_120, sibling_103_sha: opt_103}, out_grow)
    assert rep_grow.replacements_applied == 2
    assert rep_grow.verified_roundtrip is True
    assert rep_grow.new_size > rep_grow.orig_size

    # Re-parse ELF64 section headers: verify 8-byte alignment and intact trailing .rodata!
    grow_bytes = out_grow.read_bytes()
    grow_hdr = parse_elf64_header(grow_bytes)
    assert grow_hdr["e_shoff"] % 8 == 0
    grow_secs = {s.name: s for s in parse_elf64_sections(grow_bytes)}
    assert grow_secs[".nv_fatbin"].sh_offset % 8 == 0
    assert grow_secs[".rodata"].sh_offset % 8 == 0
    ro_sec = grow_secs[".rodata"]
    assert grow_bytes[ro_sec.sh_offset : ro_sec.sh_offset + ro_sec.sh_size] == trailing_rodata

    # Re-parse via extract_cubins confirming exact new SHA-256s!
    ext_grow = extract_cubins(out_grow)
    assert [c.sha256 for c in ext_grow] == [bigger_120_sha, opt_103_sha]
    assert ext_grow[0].data == bigger_120
    assert ext_grow[1].data == opt_103

    # 3. Size-SHRINKING replacement
    out_shrink = tmp_path / "libtest_shrink.so"
    rep_shrink = patch_binary(out_grow, {bigger_120_sha: smaller_120}, out_shrink)
    assert rep_shrink.replacements_applied == 1
    assert rep_shrink.new_size < rep_shrink.orig_size
    shrink_bytes = out_shrink.read_bytes()
    shrink_secs = {s.name: s for s in parse_elf64_sections(shrink_bytes)}
    ro_s = shrink_secs[".rodata"]
    assert ro_s.sh_offset % 8 == 0
    assert shrink_bytes[ro_s.sh_offset : ro_s.sh_offset + ro_s.sh_size] == trailing_rodata
    assert [c.sha256 for c in extract_cubins(out_shrink)] == [smaller_120_sha, opt_103_sha]


def test_patch_binary_linked_elf_with_pt_load_zero_shift_and_page_aligned(tmp_path: Path) -> None:
    """Linked ET_DYN .so binaries with PT_LOAD segments stay dlopen-safe:
    1. Slightly larger replacement cubins compress via zlib into the existing .nv_fatbin slot (0 byte shift).
    2. Incompressible growing replacements shift following PT_LOAD segments by a 4096-byte page multiple.
    """
    orig_120 = make_minimal_cubin(0x0600_7802, b"\x11" * 4096)
    slightly_bigger_comp = make_minimal_cubin(0x0600_7802, b"\x22" * 4224)  # +128 B, compresses easily
    incomp_payload = bytes((i * 131 + (i >> 3) * 17) & 0xFF for i in range(12288))
    # Mix with PRNG-like bytes so zlib cannot shrink below 4096 B
    import random
    rng = random.Random(20261214)
    incomp_bigger = make_minimal_cubin(0x0600_7802, bytes(rng.getrandbits(8) for _ in range(8192)))
    orig_sha = hashlib.sha256(orig_120).hexdigest()
    comp_sha = hashlib.sha256(slightly_bigger_comp).hexdigest()
    incomp_sha = hashlib.sha256(incomp_bigger).hexdigest()

    fb = make_fatbin_container([(FATBIN_KIND_ELF, 120, orig_120, 0, 0)])
    # Build minimal linked ELF64 with 2 PT_LOAD segments (p_align=4096):
    #   seg0 covers header + .shstrtab + .nv_fatbin (p_offset=0, p_vaddr=0)
    #   seg1 starts at page-aligned 0x3000 covering .data (p_offset=0x3000, p_vaddr=0x3000)
    shstrtab = b"\x00.shstrtab\x00.nv_fatbin\x00.data\x00"
    phoff = 64
    shstr_off = phoff + 2 * 56
    fb_off = (shstr_off + len(shstrtab) + 7) & ~7
    fb_end = fb_off + len(fb)
    seg1_off = (fb_end + 4095) & ~4095
    data_payload = b"DATA_SEGMENT_SENTINEL"
    shoff = ((seg1_off + len(data_payload)) + 7) & ~7

    e_ident = bytearray(16)
    e_ident[0:4] = ELF_MAGIC
    e_ident[4] = ELFCLASS64
    e_ident[5] = ELFDATA2LSB
    e_ident[6] = 1
    ehdr = bytes(e_ident) + struct.pack("<HHIQQQIHHHHHH", 3, 62, 1, 0, phoff, shoff, 0, 64, 56, 2, 64, 4, 1)
    ph0 = struct.pack("<IIQQQQQQ", 1, 4, 0, 0, 0, fb_end, fb_end, 4096)
    ph1 = struct.pack("<IIQQQQQQ", 1, 6, seg1_off, seg1_off, seg1_off, len(data_payload), len(data_payload), 4096)
    sec_null = b"\x00" * 64
    sec_shstr = struct.pack("<IIQQQQIIQQ", 1, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0)
    sec_fb = struct.pack("<IIQQQQIIQQ", 11, 1, 2, fb_off, fb_off, len(fb), 0, 0, 8, 0)
    sec_data = struct.pack("<IIQQQQIIQQ", 22, 1, 3, seg1_off, seg1_off, len(data_payload), 0, 0, 8, 0)

    buf = bytearray(shoff + 4 * 64)
    buf[0:64] = ehdr
    buf[phoff : phoff + 56] = ph0
    buf[phoff + 56 : phoff + 112] = ph1
    buf[shstr_off : shstr_off + len(shstrtab)] = shstrtab
    buf[fb_off : fb_end] = fb
    buf[seg1_off : seg1_off + len(data_payload)] = data_payload
    buf[shoff : shoff + 64] = sec_null
    buf[shoff + 64 : shoff + 128] = sec_shstr
    buf[shoff + 128 : shoff + 192] = sec_fb
    buf[shoff + 192 : shoff + 256] = sec_data

    in_so = tmp_path / "linked.so"
    in_so.write_bytes(bytes(buf))

    # 1. +128B compressible cubin -> zlib fits inside original .nv_fatbin -> ZERO file-size shift!
    out_ip = tmp_path / "linked_inplace.so"
    rep_ip = patch_binary(in_so, {orig_sha: slightly_bigger_comp}, out_ip)
    assert rep_ip.replacements_applied == 1 and rep_ip.verified_roundtrip
    assert rep_ip.new_size == rep_ip.orig_size
    assert [c.sha256 for c in extract_cubins(out_ip)] == [comp_sha]

    # 2. Incompressible growing cubin -> following PT_LOAD stays page-aligned (p_offset % 4096 == p_vaddr % 4096)!
    out_gr = tmp_path / "linked_grow.so"
    rep_gr = patch_binary(in_so, {orig_sha: incomp_bigger}, out_gr)
    assert rep_gr.replacements_applied == 1 and rep_gr.verified_roundtrip
    gr_bytes = out_gr.read_bytes()
    _pt, _pf, new_p_off, new_p_vaddr, _pp, _pfsz, _pmsz, new_p_align = struct.unpack_from("<IIQQQQQQ", gr_bytes, phoff + 56)
    assert (new_p_off % new_p_align) == (new_p_vaddr % new_p_align)
    assert gr_bytes[new_p_off : new_p_off + len(data_payload)] == data_payload
    assert [c.sha256 for c in extract_cubins(out_gr)] == [incomp_sha]


def test_patch_binary_wheel_zip(tmp_path: Path) -> None:
    orig_120 = make_minimal_cubin(0x0600_7802, b"\x10" * 32)
    opt_120 = make_minimal_cubin(0x0600_7802, b"\x99" * 160)
    orig_sha = hashlib.sha256(orig_120).hexdigest()
    opt_sha = hashlib.sha256(opt_120).hexdigest()

    fb = make_fatbin_container([(FATBIN_KIND_ELF, 120, orig_120, 0, 0)])
    so_bytes = make_host_elf_with_fatbin(fb, ".nv_fatbin")
    py_bytes = b"VALUE = 42\n"

    def _rec_line(name: str, data: bytes) -> str:
        b64 = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
        return f"{name},sha256={b64},{len(data)}"

    record_text = "\n".join([
        _rec_line("demo/libkernel.so", so_bytes),
        _rec_line("demo/extra.cubin", orig_120),
        _rec_line("demo/__init__.py", py_bytes),
        "demo-1.0.dist-info/RECORD,,",
    ]) + "\n"

    in_whl = tmp_path / "demo-1.0-cp312-linux_x86_64.whl"
    with zipfile.ZipFile(in_whl, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("demo/libkernel.so", so_bytes)
        zf.writestr("demo/extra.cubin", orig_120)
        zf.writestr("demo/__init__.py", py_bytes)
        zf.writestr("demo-1.0.dist-info/RECORD", record_text)

    out_whl = tmp_path / "demo-1.0-patched.whl"
    rep = patch_binary(in_whl, {orig_sha: opt_120}, out_whl)
    assert rep.container_kind == "whl"
    assert rep.replacements_applied == 2
    assert rep.verified_roundtrip is True

    extracted = extract_cubins(out_whl)
    assert len(extracted) == 2
    assert all(c.sha256 == opt_sha for c in extracted)

    with zipfile.ZipFile(out_whl, "r") as zf:
        assert zf.read("demo/__init__.py") == py_bytes
        patched_extra = zf.read("demo/extra.cubin")
        assert patched_extra == opt_120
        updated_record = zf.read("demo-1.0.dist-info/RECORD").decode("utf-8")
        expected_extra_b64 = base64.urlsafe_b64encode(hashlib.sha256(opt_120).digest()).rstrip(b"=").decode("ascii")
        assert f"demo/extra.cubin,sha256={expected_extra_b64},{len(opt_120)}" in updated_record


# ---------------------------------------------------------------------------
# 4. LIVE SM120 SILICON LD_PRELOAD END-TO-END PROOF (Idle GPU 0 ONLY!)
# ---------------------------------------------------------------------------


def _gpu0_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Build subprocess environment honoring caller CUDA_VISIBLE_DEVICES (defaulting to logical 0)."""
    env = dict(os.environ)
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    for k in (
        "LD_PRELOAD",
        "SASSKIT_MODE",
        "SASSKIT_STORE",
        "SASSKIT_VERBOSE",
        "SASSKIT_SM_SLICE",
        "NVL_SASSKIT_MODE",
        "NVL_SASSKIT_STORE",
    ):
        env.pop(k, None)
    if extra:
        env.update(extra)
    return env


def test_live_sm120_silicon_ld_preload_record_and_apply_swap(tmp_path: Path) -> None:
    """End-to-end proof on live RTX PRO 6000 Blackwell (SM120, idle GPU 0):

    1. Assemble ``orig.cubin`` (writes ``0x11111111``) and ``opt.cubin`` (writes ``0xCAFEBABE``).
    2. Run #1 (baseline, no hook): unmodified runner prints ``0x11111111``.
    3. Run #2 (``LD_PRELOAD=libsasskit_hook.so SASSKIT_MODE=record``): prints ``0x11111111``,
       captures ``captured/<orig_sha256>.cubin`` byte-for-byte identical to ``orig.cubin``
       (proving C FIPS-180-4 SHA-256 == Python ``hashlib.sha256`` and exact ELF64 sizing),
       and logs valid ``events.jsonl``.
    4. Register ``orig.cubin -> opt.cubin`` in ``ArtifactStore``.
    5. Run #3 (``LD_PRELOAD=libsasskit_hook.so SASSKIT_MODE=apply``): the EXACT SAME
       unmodified runner script loading ``orig.cubin`` now runs ``opt.cubin`` on live SM120
       silicon and prints ``0xcafebabe``!
    """
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        pytest.skip("Skipping live SM120 silicon test in CPU-only mode (CUDA_VISIBLE_DEVICES='')")
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "5":
        pytest.skip("Refusing to touch busy GPU 5")
    assert HOOK_SO.is_file(), f"Missing compiled hook: {HOOK_SO}"

    bridge = CubitBridge()
    orig_cubin, _ = bridge.asm_standalone(_sm120_write_const_sass(0x11111111), arch="sm_120")
    opt_cubin, _ = bridge.asm_standalone(_sm120_write_const_sass(0xCAFEBABE), arch="sm_120")
    orig_sha = hashlib.sha256(orig_cubin).hexdigest()
    opt_sha = hashlib.sha256(opt_cubin).hexdigest()
    assert orig_sha != opt_sha

    orig_path = tmp_path / "orig.cubin"
    orig_path.write_bytes(orig_cubin)
    runner = tmp_path / "run_kernel.py"
    _write_unmodified_cuda_runner(runner)

    store_dir = tmp_path / "sasskit_store"
    cmd = [sys.executable, str(runner), "load_data", str(orig_path)]

    # Run #1: Baseline (no hook) -> 0x11111111
    p1 = subprocess.run(cmd, env=_gpu0_env(), capture_output=True, text=True, check=False)
    assert p1.returncode == 0, f"Baseline failed: {p1.stderr}"
    assert p1.stdout.strip() == "0x11111111"

    # Run #2: LD_PRELOAD record mode -> still prints 0x11111111 + exact capture & events.jsonl
    p2 = subprocess.run(
        cmd,
        env=_gpu0_env({
            "LD_PRELOAD": str(HOOK_SO),
            "SASSKIT_MODE": "record",
            "SASSKIT_STORE": str(store_dir),
            "SASSKIT_VERBOSE": "1",
        }),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0, f"Record run failed: {p2.stderr}"
    assert p2.stdout.strip() == "0x11111111"
    assert "[sasskit_hook] record:" in p2.stderr

    captured_file = store_dir / "captured" / f"{orig_sha}.cubin"
    assert captured_file.is_file(), f"Expected captured cubin at {captured_file}"
    assert captured_file.read_bytes() == orig_cubin  # Proves pure-C SHA-256 == Python hashlib + exact ELF64 bounds!

    events_file = store_dir / "captured" / "events.jsonl"
    assert events_file.is_file()
    events = [json.loads(ln) for ln in events_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(events) == 1
    assert events[0]["api"] == "cuModuleLoadData"
    assert events[0]["sha256"] == orig_sha
    assert events[0]["size"] == len(orig_cubin)
    assert events[0]["ts_ns"] > 0
    assert events[0]["pid"] > 0

    store = ArtifactStore(store_dir)
    cap_records = store.list_captured()
    assert len(cap_records) == 1
    assert cap_records[0]["sha256"] == orig_sha
    assert cap_records[0]["arch"] == "sm_120"

    # Register orig.cubin -> opt.cubin in ArtifactStore
    entry = store.register(orig_cubin, opt_cubin, arch="sm_120", kernel_name="write_const")
    assert entry.opt_sha256 == opt_sha
    assert store.verify_integrity() == []

    # Run #3: LD_PRELOAD apply mode -> EXACT SAME unmodified runner + orig.cubin executes opt.cubin -> 0xcafebabe!!
    p3 = subprocess.run(
        cmd,
        env=_gpu0_env({
            "LD_PRELOAD": str(HOOK_SO),
            "SASSKIT_MODE": "apply",
            "SASSKIT_STORE": str(store_dir),
            "SASSKIT_VERBOSE": "1",
        }),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p3.returncode == 0, f"Apply run failed: {p3.stderr}"
    assert p3.stdout.strip() == "0xcafebabe"
    assert "[sasskit_hook] apply:" in p3.stderr

    applied = store.list_applied_events()
    assert len(applied) == 1
    assert applied[0]["api"] == "cuModuleLoadData"
    assert applied[0]["orig_sha256"] == orig_sha
    assert applied[0]["opt_path"] == f"blobs/{opt_sha}.cubin"
    assert applied[0]["orig_size"] == len(orig_cubin)
    assert applied[0]["opt_size"] == len(opt_cubin)


def test_live_sm120_hook_all_apis_fatbin_wrapper_ptx_and_failsafe(tmp_path: Path) -> None:
    """Verify cuModuleLoadDataEx, cuModuleLoadFatBinary (raw + __fatBinC_Wrapper_t),
    cuLibraryLoadData, PTX pass-through, NVL_SASSKIT_* env fallback, and fail-safe apply."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        pytest.skip("Skipping live SM120 silicon test in CPU-only mode (CUDA_VISIBLE_DEVICES='')")
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "5":
        pytest.skip("Refusing to touch busy GPU 5")
    assert HOOK_SO.is_file()

    bridge = CubitBridge()
    orig_cubin, _ = bridge.asm_standalone(_sm120_write_const_sass(0x11111111), arch="sm_120")
    opt_cubin, _ = bridge.asm_standalone(_sm120_write_const_sass(0xCAFEBABE), arch="sm_120")

    orig_fb = make_fatbin_container([(FATBIN_KIND_ELF, 120, orig_cubin, 0, 0)])
    opt_fb = make_fatbin_container([(FATBIN_KIND_ELF, 120, opt_cubin, 0, 0)])
    orig_fb_sha = hashlib.sha256(orig_fb).hexdigest()

    # Also build a fatbin whose byte length hits len % 64 == 56 (exercises SHA-256 2-block final padding!)
    ptx_pad_len = (56 - ((len(orig_fb) + 64) % 64)) % 64
    if ptx_pad_len == 0:
        ptx_pad_len = 64
    orig_fb_56 = make_fatbin_container([
        (FATBIN_KIND_ELF, 120, orig_cubin, 0, 0),
        (FATBIN_KIND_PTX, 120, b" " * ptx_pad_len, 0, 0),
    ])
    assert len(orig_fb_56) % 64 == 56
    orig_fb_56_sha = hashlib.sha256(orig_fb_56).hexdigest()

    orig_cubin_path = tmp_path / "orig.cubin"
    orig_cubin_path.write_bytes(orig_cubin)
    orig_fb_path = tmp_path / "orig.fatbin"
    orig_fb_path.write_bytes(orig_fb)
    orig_fb_56_path = tmp_path / "orig_56.fatbin"
    orig_fb_56_path.write_bytes(orig_fb_56)
    ptx_path = tmp_path / "dummy.ptx"
    ptx_path.write_text(".version 8.8\n.target sm_120\n.address_size 64\n", encoding="utf-8")

    runner = tmp_path / "run_kernel.py"
    _write_unmodified_cuda_runner(runner)

    store_dir = tmp_path / "store"
    store = ArtifactStore(store_dir)
    store.register(orig_cubin, opt_cubin, arch="sm_120", kernel_name="write_const")
    store.register(orig_fb, opt_fb, arch="sm_120", kernel_name="write_const")

    # 1. cuModuleLoadDataEx swap (using NVL_SASSKIT_* fallback env vars!)
    p_ex = subprocess.run(
        [sys.executable, str(runner), "load_data_ex", str(orig_cubin_path)],
        env=_gpu0_env({
            "LD_PRELOAD": str(HOOK_SO),
            "NVL_SASSKIT_MODE": "apply",
            "NVL_SASSKIT_STORE": str(store_dir),
        }),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_ex.returncode == 0, p_ex.stderr
    assert p_ex.stdout.strip() == "0xcafebabe"

    # 2. cuLibraryLoadData swap
    p_lib = subprocess.run(
        [sys.executable, str(runner), "load_library", str(orig_cubin_path)],
        env=_gpu0_env({
            "LD_PRELOAD": str(HOOK_SO),
            "SASSKIT_MODE": "apply",
            "SASSKIT_STORE": str(store_dir),
        }),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_lib.returncode == 0, p_lib.stderr
    assert p_lib.stdout.strip() == "0xcafebabe"

    # 3. cuModuleLoadFatBinary with raw 0xBA55ED50 fatbin (record + apply)
    rec_fb_store = tmp_path / "rec_fb_store"
    p_fb_rec = subprocess.run(
        [sys.executable, str(runner), "load_fatbin", str(orig_fb_path)],
        env=_gpu0_env({
            "LD_PRELOAD": str(HOOK_SO),
            "SASSKIT_MODE": "record",
            "SASSKIT_STORE": str(rec_fb_store),
        }),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_fb_rec.returncode == 0, p_fb_rec.stderr
    assert p_fb_rec.stdout.strip() == "0x11111111"
    assert (rec_fb_store / "captured" / f"{orig_fb_sha}.cubin").read_bytes() == orig_fb

    # Record len % 64 == 56 fatbin to verify SHA-256 2-block finalization path matches Python hashlib!
    p_fb56_rec = subprocess.run(
        [sys.executable, str(runner), "load_fatbin", str(orig_fb_56_path)],
        env=_gpu0_env({
            "LD_PRELOAD": str(HOOK_SO),
            "SASSKIT_MODE": "record",
            "SASSKIT_STORE": str(rec_fb_store),
        }),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_fb56_rec.returncode == 0, p_fb56_rec.stderr
    assert p_fb56_rec.stdout.strip() == "0x11111111"
    assert (rec_fb_store / "captured" / f"{orig_fb_56_sha}.cubin").read_bytes() == orig_fb_56

    p_fb_apply = subprocess.run(
        [sys.executable, str(runner), "load_fatbin", str(orig_fb_path)],
        env=_gpu0_env({
            "LD_PRELOAD": str(HOOK_SO),
            "SASSKIT_MODE": "apply",
            "SASSKIT_STORE": str(store_dir),
        }),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_fb_apply.returncode == 0, p_fb_apply.stderr
    assert p_fb_apply.stdout.strip() == "0xcafebabe"

    # 4. cuLibraryLoadData with __fatBinC_Wrapper_t (0x466243B1 -> 0xBA55ED50) record + apply
    rec_wrap_store = tmp_path / "rec_wrapper_store"
    p_wrap_rec = subprocess.run(
        [sys.executable, str(runner), "load_library_wrapper", str(orig_fb_path)],
        env=_gpu0_env({
            "LD_PRELOAD": str(HOOK_SO),
            "SASSKIT_MODE": "record",
            "SASSKIT_STORE": str(rec_wrap_store),
        }),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_wrap_rec.returncode == 0, p_wrap_rec.stderr
    assert p_wrap_rec.stdout.strip() == "0x11111111"
    assert (rec_wrap_store / "captured" / f"{orig_fb_sha}.cubin").read_bytes() == orig_fb

    p_wrap_apply = subprocess.run(
        [sys.executable, str(runner), "load_library_wrapper", str(orig_fb_path)],
        env=_gpu0_env({
            "LD_PRELOAD": str(HOOK_SO),
            "SASSKIT_MODE": "apply",
            "SASSKIT_STORE": str(store_dir),
        }),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_wrap_apply.returncode == 0, p_wrap_apply.stderr
    assert p_wrap_apply.stdout.strip() == "0xcafebabe"

    # 4. PTX ASCII buffer ignored cleanly in record mode (no capture created!)
    ptx_store = tmp_path / "ptx_store"
    p_ptx = subprocess.run(
        [sys.executable, str(runner), "ptx", str(ptx_path)],
        env=_gpu0_env({
            "LD_PRELOAD": str(HOOK_SO),
            "SASSKIT_MODE": "record",
            "SASSKIT_STORE": str(ptx_store),
        }),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_ptx.returncode == 0, p_ptx.stderr
    assert not (ptx_store / "captured").exists()

    # 5. Fail-safe apply: corrupt/missing replacement file passes original cubin untouched!
    bad_store = tmp_path / "bad_store"
    bad_store.mkdir()
    (bad_store / "blobs").mkdir()
    (bad_store / "blobs" / "corrupt.cubin").write_bytes(b"\x7fELF_TRUNCATED_GARBAGE")
    orig_sha = hashlib.sha256(orig_cubin).hexdigest()
    (bad_store / "index.tsv").write_text(
        f"{orig_sha}\tsm_120\t0\tblobs/corrupt.cubin\n",
        encoding="utf-8",
    )
    p_failsafe = subprocess.run(
        [sys.executable, str(runner), "load_data", str(orig_cubin_path)],
        env=_gpu0_env({
            "LD_PRELOAD": str(HOOK_SO),
            "SASSKIT_MODE": "apply",
            "SASSKIT_STORE": str(bad_store),
            "SASSKIT_VERBOSE": "1",
        }),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_failsafe.returncode == 0, p_failsafe.stderr
    assert p_failsafe.stdout.strip() == "0x11111111"
    assert "passing original" in p_failsafe.stderr


def test_hook_dlsym_and_cudart_entrypoint_interposition() -> None:
    """Verify libsasskit_hook.so intercepts dlsym(dlopen('libcuda.so.1'), 'cuModuleLoad*')
    used by PyTorch 2.x StaticCudaLauncher (torch.compile / Inductor) and exports
    cudaGetDriverEntryPoint* wrappers."""
    _ensure_hook_so()
    assert HOOK_SO.is_file(), f"Missing {HOOK_SO}"
    probe = r"""
import ctypes, sys
libc = ctypes.CDLL(None)
libc.dlopen.argtypes = [ctypes.c_char_p, ctypes.c_int]
libc.dlopen.restype = ctypes.c_void_p
libc.dlsym.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
libc.dlsym.restype = ctypes.c_void_p

h_hook = libc.dlopen(sys.argv[1].encode(), 1)
assert h_hook, "dlopen hook failed"
for sym in (b"cudaGetDriverEntryPoint", b"cudaGetDriverEntryPointByVersion"):
    assert libc.dlsym(h_hook, sym), f"missing export {sym}"

h_cuda = libc.dlopen(b"libcuda.so.1", 1)
if not h_cuda:
    print("NO_LIBCUDA")
    sys.exit(0)
for sym in (b"cuModuleLoad", b"cuModuleLoadData", b"cuLibraryLoadData", b"cuGetProcAddress_v2"):
    via_hook = libc.dlsym(h_hook, sym)
    via_cuda_handle = libc.dlsym(h_cuda, sym)
    assert via_hook and via_cuda_handle == via_hook, (sym, hex(via_hook or 0), hex(via_cuda_handle or 0))
print("DLSYM_INTERCEPT_OK")
"""
    env = dict(os.environ)
    env["LD_PRELOAD"] = str(HOOK_SO)
    env["SASSKIT_MODE"] = "off"
    proc = subprocess.run(
        [sys.executable, "-c", probe, str(HOOK_SO)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert proc.stdout.strip() in ("DLSYM_INTERCEPT_OK", "NO_LIBCUDA")


def _clean_hook_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for k in (
        "LD_PRELOAD",
        "SASSKIT_MODE",
        "SASSKIT_STORE",
        "SASSKIT_VERBOSE",
        "SASSKIT_SM_SLICE",
        "NVL_SASSKIT_MODE",
        "NVL_SASSKIT_STORE",
    ):
        env.pop(k, None)
    env["LD_PRELOAD"] = str(HOOK_SO)
    if extra:
        env.update(extra)
    return env


def test_hook_cuLinkComplete_offline_cpu(tmp_path: Path) -> None:
    """Offline CPU test verifying cuLinkComplete interception via direct call,
    cuGetProcAddress, cuGetProcAddress_v2, and dlsym in record and apply modes."""
    _ensure_hook_so()

    mock_c = tmp_path / "mock_link.c"
    mock_so = tmp_path / "libmock_link.so"
    harness_c = tmp_path / "link_harness.c"
    harness_bin = tmp_path / "link_harness"

    mock_c.write_text(
        r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint8_t *g_orig_buf = NULL;
static size_t g_orig_sz = 0;

void mock_set_link_output(const uint8_t *data, size_t sz) {
    free(g_orig_buf);
    g_orig_buf = (uint8_t *)malloc(sz);
    memcpy(g_orig_buf, data, sz);
    g_orig_sz = sz;
}

void mock_destroy_link_output(void) {
    if (g_orig_buf) {
        memset(g_orig_buf, 0xAA, g_orig_sz);
        free(g_orig_buf);
        g_orig_buf = NULL;
        g_orig_sz = 0;
    }
}

int cuLinkComplete(void *state, void **cubinOut, size_t *sizeOut) {
    (void)state;
    if (cubinOut) *cubinOut = g_orig_buf;
    if (sizeOut) *sizeOut = g_orig_sz;
    return 0;
}

int cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, uint64_t flags) {
    (void)cudaVersion; (void)flags;
    if (symbol && pfn && strcmp(symbol, "cuLinkComplete") == 0) {
        *pfn = (void *)cuLinkComplete;
        return 0;
    }
    return 1;
}

int cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion, uint64_t flags, int *status) {
    if (status) *status = 0;
    return cuGetProcAddress(symbol, pfn, cudaVersion, flags);
}
""",
        encoding="utf-8",
    )

    harness_c.write_text(
        r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void mock_set_link_output(const uint8_t *data, size_t sz);
extern void mock_destroy_link_output(void);
extern int cuLinkComplete(void *state, void **cubinOut, size_t *sizeOut);
extern int cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, uint64_t flags);
extern int cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion, uint64_t flags, int *status);

typedef int (*fn_link_t)(void *, void **, size_t *);

static uint8_t *read_all(const char *path, size_t *out_sz) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) { fclose(fp); free(buf); return NULL; }
    fclose(fp);
    *out_sz = (size_t)sz;
    return buf;
}

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    const char *mode = argv[1];
    const char *in_path = argv[2];
    const char *out_path = argv[3];
    const char *so_path = (argc > 4) ? argv[4] : NULL;

    size_t in_sz = 0;
    uint8_t *in_buf = read_all(in_path, &in_sz);
    if (!in_buf) return 3;
    mock_set_link_output(in_buf, in_sz);
    free(in_buf);

    void *cubin = NULL;
    size_t csz = 0;
    int rc = -1;

    if (strcmp(mode, "direct") == 0) {
        rc = cuLinkComplete((void *)0x1, &cubin, &csz);
    } else if (strcmp(mode, "gpa") == 0) {
        void *pfn = NULL;
        if (cuGetProcAddress("cuLinkComplete", &pfn, 13000, 0) != 0 || !pfn) return 4;
        fn_link_t fn = NULL;
        memcpy(&fn, &pfn, sizeof(fn));
        rc = fn((void *)0x1, &cubin, &csz);
    } else if (strcmp(mode, "gpa2") == 0) {
        void *pfn = NULL;
        int st = -1;
        if (cuGetProcAddress_v2("cuLinkComplete", &pfn, 13000, 0, &st) != 0 || !pfn) return 5;
        fn_link_t fn = NULL;
        memcpy(&fn, &pfn, sizeof(fn));
        rc = fn((void *)0x1, &cubin, &csz);
    } else if (strcmp(mode, "dlsym") == 0 && so_path) {
        void *h = dlopen(so_path, RTLD_LAZY);
        if (!h) return 6;
        void *pfn = dlsym(h, "cuLinkComplete");
        if (!pfn) return 7;
        fn_link_t fn = NULL;
        memcpy(&fn, &pfn, sizeof(fn));
        rc = fn((void *)0x1, &cubin, &csz);
    } else {
        return 8;
    }

    if (rc != 0 || !cubin || csz == 0) return 9;

    /* Destroy original linker buffer in apply mode to verify replacement buffer lifetime! */
    if (argc > 5 && strcmp(argv[5], "destroy_orig") == 0) {
        mock_destroy_link_output();
    }

    FILE *ofp = fopen(out_path, "wb");
    if (!ofp) return 10;
    if (fwrite(cubin, 1, csz, ofp) != csz) { fclose(ofp); return 11; }
    fclose(ofp);
    printf("OUT_SIZE=%zu\n", csz);
    return 0;
}
""",
        encoding="utf-8",
    )

    subprocess.run(
        ["gcc", "-std=c11", "-O2", "-shared", "-fPIC", "-o", str(mock_so), str(mock_c)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            "gcc", "-std=c11", "-O2", "-o", str(harness_bin), str(harness_c),
            f"-L{tmp_path}", "-lmock_link", f"-Wl,-rpath,{tmp_path}", "-ldl",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    orig_cubin = make_minimal_cubin(0x0600_6702, b"\x31" * 64)
    opt_cubin = make_minimal_cubin(0x0600_6702, b"\x77" * 112)
    orig_sha = hashlib.sha256(orig_cubin).hexdigest()
    orig_path = tmp_path / "orig_link.cubin"
    orig_path.write_bytes(orig_cubin)

    store_dir = tmp_path / "link_store"
    store = ArtifactStore(store_dir)
    store.register(orig_cubin, opt_cubin, arch="sm_103a", kernel_name="linked_k")

    # 1. Record mode
    out_rec = tmp_path / "out_rec.cubin"
    p_rec = subprocess.run(
        [str(harness_bin), "direct", str(orig_path), str(out_rec)],
        env=_clean_hook_env({"SASSKIT_MODE": "record", "SASSKIT_STORE": str(store_dir)}),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_rec.returncode == 0, p_rec.stderr
    assert out_rec.read_bytes() == orig_cubin
    assert (store_dir / "captured" / f"{orig_sha}.cubin").read_bytes() == orig_cubin
    rec_events = [
        json.loads(ln)
        for ln in (store_dir / "captured" / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(rec_events) == 1
    assert rec_events[0]["api"] == "cuLinkComplete"
    assert rec_events[0]["sha256"] == orig_sha
    assert rec_events[0]["size"] == len(orig_cubin)

    # 2. Apply mode across direct, cuGetProcAddress, cuGetProcAddress_v2, and dlsym
    for idx, call_mode in enumerate(("direct", "gpa", "gpa2", "dlsym")):
        out_app = tmp_path / f"out_app_{idx}.cubin"
        p_app = subprocess.run(
            [str(harness_bin), call_mode, str(orig_path), str(out_app), str(mock_so), "destroy_orig"],
            env=_clean_hook_env({"SASSKIT_MODE": "apply", "SASSKIT_STORE": str(store_dir)}),
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_app.returncode == 0, f"{call_mode} failed: {p_app.stderr}"
        assert out_app.read_bytes() == opt_cubin

    applied = store.list_applied_events()
    assert len(applied) == 4
    assert all(a["api"] == "cuLinkComplete" for a in applied)
    assert all(a["orig_size"] == len(orig_cubin) and a["opt_size"] == len(opt_cubin) for a in applied)


def test_hook_cudaLibraryLoadData_versioned_and_dlsym_offline_cpu(tmp_path: Path) -> None:
    """Offline CPU test verifying cudaLibraryLoadData interception for BOTH
    CUDA-13-versioned (@libcudart.so.13) callers, unversioned callers, and dlsym."""
    _ensure_hook_so()

    ver_map = tmp_path / "mock_cudart13.map"
    ver_map.write_text(
        "libcudart.so.13 {\n"
        "  global:\n"
        "    cudaLibraryLoadData;\n"
        "    cudaLibraryLoadFromFile;\n"
        "    mock_get_last_code;\n"
        "  local:\n"
        "    *;\n"
        "};\n",
        encoding="utf-8",
    )

    mock_c = tmp_path / "mock_cudart.c"
    mock_c.write_text(
        r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static const void *g_last_code = NULL;

const void *mock_get_last_code(void) {
    return g_last_code;
}

int cudaLibraryLoadData(
    void **library,
    const void *code,
    void *jitOptions,
    void **jitOptionsValues,
    unsigned int numJitOptions,
    void *libraryOptions,
    void **libraryOptionValues,
    unsigned int numLibraryOptions
) {
    (void)jitOptions; (void)jitOptionsValues; (void)numJitOptions;
    (void)libraryOptions; (void)libraryOptionValues; (void)numLibraryOptions;
    if (library) *library = (void *)0x3333;
    g_last_code = code;
    return 0;
}

int cudaLibraryLoadFromFile(
    void **library,
    const char *fileName,
    void *jitOptions,
    void **jitOptionsValues,
    unsigned int numJitOptions,
    void *libraryOptions,
    void **libraryOptionValues,
    unsigned int numLibraryOptions
) {
    (void)jitOptions; (void)jitOptionsValues; (void)numJitOptions;
    (void)libraryOptions; (void)libraryOptionValues; (void)numLibraryOptions;
    if (library) *library = (void *)0x4444;
    printf("REAL cudaLibraryLoadFromFile:%s\n", fileName ? fileName : "(null)");
    return 0;
}
""",
        encoding="utf-8",
    )

    harness_c = tmp_path / "clld_harness.c"
    harness_c.write_text(
        r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t magic;
    uint32_t version;
    const void *data;
    void *filename_or_fatbins;
} wrapper_t;

extern const void *mock_get_last_code(void);
extern int cudaLibraryLoadData(void **, const void *, void *, void **, unsigned int, void *, void **, unsigned int);
extern int cudaLibraryLoadFromFile(void **, const char *, void *, void **, unsigned int, void *, void **, unsigned int);
typedef int (*fn_clld_t)(void **, const void *, void *, void **, unsigned int, void *, void **, unsigned int);

static uint8_t *read_all(const char *path, size_t *out_sz) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) { fclose(fp); free(buf); return NULL; }
    fclose(fp);
    *out_sz = (size_t)sz;
    return buf;
}

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    const char *mode = argv[1];
    const char *in_path = argv[2];
    const char *out_path = argv[3];
    const char *so_path = (argc > 4) ? argv[4] : NULL;

    void *lib = NULL;
    if (strcmp(mode, "file") == 0) {
        return cudaLibraryLoadFromFile(&lib, in_path, NULL, NULL, 0, NULL, NULL, 0);
    }

    size_t sz = 0;
    uint8_t *buf = read_all(in_path, &sz);
    if (!buf) return 3;

    wrapper_t wrap = { 0x466243B1U, 1U, buf, (void *)0x5555 };
    const void *arg = (strcmp(mode, "wrapper") == 0) ? (const void *)&wrap : (const void *)buf;

    int rc = -1;
    if (strcmp(mode, "dlsym") == 0 && so_path) {
        void *h = dlopen(so_path, RTLD_LAZY);
        if (!h) return 4;
        void *pfn = dlsym(h, "cudaLibraryLoadData");
        if (!pfn) return 5;
        fn_clld_t fn = NULL;
        memcpy(&fn, &pfn, sizeof(fn));
        rc = fn(&lib, arg, NULL, NULL, 0, NULL, NULL, 0);
    } else {
        rc = cudaLibraryLoadData(&lib, arg, NULL, NULL, 0, NULL, NULL, 0);
    }
    if (rc != 0) return 6;

    const void *seen = mock_get_last_code();
    if (!seen) return 7;

    const uint8_t *dump_ptr = NULL;
    size_t dump_sz = 0;
    if (strcmp(mode, "wrapper") == 0) {
        const wrapper_t *sw = (const wrapper_t *)seen;
        if (sw->magic != 0x466243B1U || sw->filename_or_fatbins != (void *)0x5555 || !sw->data) return 8;
        const uint8_t *fb = (const uint8_t *)sw->data;
        uint16_t hsz = (uint16_t)fb[6] | ((uint16_t)fb[7] << 8);
        uint64_t fsz = 0;
        memcpy(&fsz, fb + 8, sizeof(fsz));
        dump_ptr = fb;
        dump_sz = (size_t)hsz + (size_t)fsz;
    } else {
        const uint8_t *ep = (const uint8_t *)seen;
        uint64_t shoff = 0;
        uint16_t shent = 0, shnum = 0;
        memcpy(&shoff, ep + 40, sizeof(shoff));
        memcpy(&shent, ep + 58, sizeof(shent));
        memcpy(&shnum, ep + 60, sizeof(shnum));
        dump_ptr = ep;
        dump_sz = (size_t)(shoff + (uint64_t)shent * (uint64_t)shnum);
    }

    FILE *ofp = fopen(out_path, "wb");
    if (!ofp) return 9;
    if (fwrite(dump_ptr, 1, dump_sz, ofp) != dump_sz) { fclose(ofp); return 10; }
    fclose(ofp);
    free(buf);
    return 0;
}
""",
        encoding="utf-8",
    )

    mock_v13_so = tmp_path / "libmock_cudart13.so"
    mock_unver_so = tmp_path / "libmock_cudart_unver.so"
    harness_v13 = tmp_path / "clld_v13"
    harness_unver = tmp_path / "clld_unver"

    subprocess.run(
        [
            "gcc", "-std=c11", "-O2", "-shared", "-fPIC",
            f"-Wl,--version-script={ver_map}", "-o", str(mock_v13_so), str(mock_c),
        ],
        check=True, capture_output=True, text=True,
    )
    subprocess.run(
        ["gcc", "-std=c11", "-O2", "-shared", "-fPIC", "-o", str(mock_unver_so), str(mock_c)],
        check=True, capture_output=True, text=True,
    )
    subprocess.run(
        [
            "gcc", "-std=c11", "-O2", "-o", str(harness_v13), str(harness_c),
            f"-L{tmp_path}", "-lmock_cudart13", f"-Wl,-rpath,{tmp_path}", "-ldl",
        ],
        check=True, capture_output=True, text=True,
    )
    subprocess.run(
        [
            "gcc", "-std=c11", "-O2", "-o", str(harness_unver), str(harness_c),
            f"-L{tmp_path}", "-lmock_cudart_unver", f"-Wl,-rpath,{tmp_path}", "-ldl",
        ],
        check=True, capture_output=True, text=True,
    )

    orig_cubin = make_minimal_cubin(0x0600_6702, b"\x41" * 64)
    opt_cubin = make_minimal_cubin(0x0600_6702, b"\x42" * 96)
    orig_fb = make_fatbin_container([(FATBIN_KIND_ELF, 103, orig_cubin, 0, 0)])
    opt_fb = make_fatbin_container([(FATBIN_KIND_ELF, 103, opt_cubin, 0, 0)])
    orig_cubin_sha = hashlib.sha256(orig_cubin).hexdigest()
    orig_fb_sha = hashlib.sha256(orig_fb).hexdigest()

    orig_cubin_path = tmp_path / "quack.cubin"
    orig_cubin_path.write_bytes(orig_cubin)
    orig_fb_path = tmp_path / "quack.fatbin"
    orig_fb_path.write_bytes(orig_fb)

    store_dir = tmp_path / "clld_store"
    store = ArtifactStore(store_dir)
    entry_cubin = store.register(orig_cubin, opt_cubin, arch="sm_103a", kernel_name="quack_gemm")
    store.register(orig_fb, opt_fb, arch="sm_103a", kernel_name="quack_gemm_fb")

    # 1. Record mode on versioned CUDA 13 binary (raw cubin + wrapper)
    p_rec = subprocess.run(
        [str(harness_v13), "raw", str(orig_cubin_path), str(tmp_path / "seen_rec.cubin")],
        env=_clean_hook_env({"SASSKIT_MODE": "record", "SASSKIT_STORE": str(store_dir)}),
        capture_output=True, text=True, check=False,
    )
    assert p_rec.returncode == 0, p_rec.stderr
    assert (store_dir / "captured" / f"{orig_cubin_sha}.cubin").read_bytes() == orig_cubin

    p_rec_w = subprocess.run(
        [str(harness_v13), "wrapper", str(orig_fb_path), str(tmp_path / "seen_rec.fatbin")],
        env=_clean_hook_env({"SASSKIT_MODE": "record", "SASSKIT_STORE": str(store_dir)}),
        capture_output=True, text=True, check=False,
    )
    assert p_rec_w.returncode == 0, p_rec_w.stderr
    assert (store_dir / "captured" / f"{orig_fb_sha}.cubin").read_bytes() == orig_fb

    rec_events = [
        json.loads(ln)
        for ln in (store_dir / "captured" / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert [e["api"] for e in rec_events] == ["cudaLibraryLoadData", "cudaLibraryLoadData"]

    # 2. Apply mode: versioned raw, versioned wrapper (retained heap wrapper!), unversioned raw, dlsym, and file
    for label, bin_path, mode_arg, inp, expected, extra_so in (
        ("v13_raw", harness_v13, "raw", orig_cubin_path, opt_cubin, None),
        ("v13_wrap", harness_v13, "wrapper", orig_fb_path, opt_fb, None),
        ("unver_raw", harness_unver, "raw", orig_cubin_path, opt_cubin, None),
        ("v13_dlsym", harness_v13, "dlsym", orig_cubin_path, opt_cubin, str(mock_v13_so)),
    ):
        out_p = tmp_path / f"out_{label}.bin"
        cmd = [str(bin_path), mode_arg, str(inp), str(out_p)]
        if extra_so:
            cmd.append(extra_so)
        p_app = subprocess.run(
            cmd,
            env=_clean_hook_env({"SASSKIT_MODE": "apply", "SASSKIT_STORE": str(store_dir)}),
            capture_output=True, text=True, check=False,
        )
        assert p_app.returncode == 0, f"{label} failed: {p_app.stderr}"
        assert out_p.read_bytes() == expected

    p_file = subprocess.run(
        [str(harness_v13), "file", str(orig_cubin_path), str(tmp_path / "unused")],
        env=_clean_hook_env({"SASSKIT_MODE": "apply", "SASSKIT_STORE": str(store_dir)}),
        capture_output=True, text=True, check=False,
    )
    assert p_file.returncode == 0, p_file.stderr
    assert p_file.stdout.strip() == f"REAL cudaLibraryLoadFromFile:{store_dir / entry_cubin.rel_path}"


def test_hook_cudaRegisterFatBinary_constructor_and_slice_apply_offline_cpu(tmp_path: Path) -> None:
    """Offline CPU test simulating libtorch_cuda.so's static C++ constructor registration
    via versioned __cudaRegisterFatBinary@libcudart.so.13, __cudaRegisterFunction, and
    __cudaRegisterFatBinaryEnd in record mode, whole-fatbin apply mode, and cubin-slice apply mode."""
    _ensure_hook_so()

    ver_map = tmp_path / "mock_reg13.map"
    ver_map.write_text(
        "libcudart.so.13 {\n"
        "  global:\n"
        "    __cudaRegisterFatBinary;\n"
        "    __cudaRegisterFatBinaryEnd;\n"
        "    __cudaRegisterFunction;\n"
        "    mock_reg_get_wrapper;\n"
        "    mock_reg_get_counts;\n"
        "  local:\n"
        "    *;\n"
        "};\n",
        encoding="utf-8",
    )

    mock_c = tmp_path / "mock_reg13.c"
    mock_c.write_text(
        r"""
#include <stdint.h>
#include <string.h>

static void *g_seen_wrapper = NULL;
static void *g_handle_slot = (void *)0xCAFE0001;
static int g_reg_cnt = 0;
static int g_end_cnt = 0;
static int g_func_cnt = 0;
static char g_last_func_name[128];

void **__cudaRegisterFatBinary(void *fatCubin) {
    g_seen_wrapper = fatCubin;
    g_reg_cnt++;
    return &g_handle_slot;
}

void __cudaRegisterFatBinaryEnd(void **fatCubinHandle) {
    if (fatCubinHandle == &g_handle_slot) g_end_cnt++;
}

void __cudaRegisterFunction(
    void **fatCubinHandle,
    const char *hostFun,
    char *deviceFun,
    const char *deviceName,
    int thread_limit,
    void *tid, void *bid, void *bDim, void *gDim, int *wSize
) {
    (void)hostFun; (void)deviceFun; (void)thread_limit;
    (void)tid; (void)bid; (void)bDim; (void)gDim; (void)wSize;
    if (fatCubinHandle == &g_handle_slot) {
        g_func_cnt++;
        if (deviceName) {
            strncpy(g_last_func_name, deviceName, sizeof(g_last_func_name) - 1);
        }
    }
}

void *mock_reg_get_wrapper(void) { return g_seen_wrapper; }
void mock_reg_get_counts(int *r, int *e, int *f, const char **name) {
    if (r) *r = g_reg_cnt;
    if (e) *e = g_end_cnt;
    if (f) *f = g_func_cnt;
    if (name) *name = g_last_func_name;
}
""",
        encoding="utf-8",
    )

    # Build synthetic 2-member fatbin embedded statically in a constructor-driven shared lib!
    orig_cubin = make_minimal_cubin(0x0600_6702, b"\x51" * 64)
    sibling_cubin = make_minimal_cubin(0x0600_7802, b"\x61" * 48)
    opt_cubin = make_minimal_cubin(0x0600_6702, b"\x59" * 128)
    orig_fb = make_fatbin_container([
        (FATBIN_KIND_ELF, 103, orig_cubin, 0, 0),
        (FATBIN_KIND_ELF, 120, sibling_cubin, 0, 0),
    ])
    opt_whole_fb = make_fatbin_container([
        (FATBIN_KIND_ELF, 103, opt_cubin, 0, 0),
    ])
    orig_fb_sha = hashlib.sha256(orig_fb).hexdigest()
    opt_cubin_sha = hashlib.sha256(opt_cubin).hexdigest()
    sibling_sha = hashlib.sha256(sibling_cubin).hexdigest()

    fb_bytes_c = ", ".join(f"0x{b:02x}" for b in orig_fb)
    fake_torch_c = tmp_path / "fake_torch_cuda.c"
    fake_torch_c.write_text(
        f"""
#include <stdint.h>
#include <stddef.h>

typedef struct {{
    uint32_t magic;
    uint32_t version;
    const void *data;
    void *filename_or_fatbins;
}} fatbin_wrapper_t;

extern void **__cudaRegisterFatBinary(void *fatCubin);
extern void __cudaRegisterFatBinaryEnd(void **fatCubinHandle);
extern void __cudaRegisterFunction(
    void **fatCubinHandle, const char *hostFun, char *deviceFun,
    const char *deviceName, int thread_limit,
    void *tid, void *bid, void *bDim, void *gDim, int *wSize
);

static const uint8_t k_embedded_fatbin[{len(orig_fb)}] = {{ {fb_bytes_c} }};
static fatbin_wrapper_t k_wrapper = {{ 0x466243B1U, 1U, k_embedded_fatbin, NULL }};

__attribute__((constructor))
static void register_static_fatbin_before_main(void) {{
    void **h = __cudaRegisterFatBinary(&k_wrapper);
    __cudaRegisterFunction(h, (const char *)0x1234, (char *)"grouped_mm_k", "grouped_mm_k", -1,
                           NULL, NULL, NULL, NULL, NULL);
    __cudaRegisterFatBinaryEnd(h);
}}
""",
        encoding="utf-8",
    )

    main_c = tmp_path / "reg_main.c"
    main_c.write_text(
        r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    uint32_t magic;
    uint32_t version;
    const void *data;
    void *filename_or_fatbins;
} fatbin_wrapper_t;

extern void *mock_reg_get_wrapper(void);
extern void mock_reg_get_counts(int *r, int *e, int *f, const char **name);

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    int r = 0, e = 0, f = 0;
    const char *name = "";
    mock_reg_get_counts(&r, &e, &f, &name);
    printf("COUNTS=%d,%d,%d,%s\n", r, e, f, name);
    fatbin_wrapper_t *w = (fatbin_wrapper_t *)mock_reg_get_wrapper();
    if (!w || w->magic != 0x466243B1U || !w->data) return 3;
    const uint8_t *fb = (const uint8_t *)w->data;
    uint16_t hsz = (uint16_t)fb[6] | ((uint16_t)fb[7] << 8);
    uint64_t fsz = 0;
    memcpy(&fsz, fb + 8, sizeof(fsz));
    size_t total = (size_t)hsz + (size_t)fsz;
    FILE *fp = fopen(argv[1], "wb");
    if (!fp) return 4;
    if (fwrite(fb, 1, total, fp) != total) { fclose(fp); return 5; }
    fclose(fp);
    return 0;
}
""",
        encoding="utf-8",
    )

    mock_so = tmp_path / "libmock_reg13.so"
    fake_torch_so = tmp_path / "libfake_torch_cuda.so"
    reg_bin = tmp_path / "reg_main"

    subprocess.run(
        [
            "gcc", "-std=c11", "-O2", "-shared", "-fPIC",
            f"-Wl,--version-script={ver_map}", "-o", str(mock_so), str(mock_c),
        ],
        check=True, capture_output=True, text=True,
    )
    subprocess.run(
        [
            "gcc", "-std=c11", "-O2", "-shared", "-fPIC", "-o", str(fake_torch_so), str(fake_torch_c),
            f"-L{tmp_path}", "-lmock_reg13", f"-Wl,-rpath,{tmp_path}",
        ],
        check=True, capture_output=True, text=True,
    )
    subprocess.run(
        [
            "gcc", "-std=c11", "-O2", "-o", str(reg_bin), str(main_c),
            "-Wl,--no-as-needed", f"-L{tmp_path}", "-lfake_torch_cuda", "-lmock_reg13",
            f"-Wl,-rpath,{tmp_path}",
        ],
        check=True, capture_output=True, text=True,
    )

    # 1. Record mode: constructor fires BEFORE main(), captures fatbin cleanly!
    rec_store = tmp_path / "reg_rec_store"
    out_rec = tmp_path / "seen_reg_rec.fatbin"
    p_rec = subprocess.run(
        [str(reg_bin), str(out_rec)],
        env=_clean_hook_env({"SASSKIT_MODE": "record", "SASSKIT_STORE": str(rec_store)}),
        capture_output=True, text=True, check=False,
    )
    assert p_rec.returncode == 0, p_rec.stderr
    assert p_rec.stdout.strip() == "COUNTS=1,1,1,grouped_mm_k"
    assert out_rec.read_bytes() == orig_fb
    assert (rec_store / "captured" / f"{orig_fb_sha}.cubin").read_bytes() == orig_fb
    rec_evs = [
        json.loads(ln)
        for ln in (rec_store / "captured" / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(rec_evs) == 1
    assert rec_evs[0]["api"] == "cudaRegisterFatBinary"
    assert rec_evs[0]["sha256"] == orig_fb_sha

    # 2. Apply mode (whole-fatbin SHA match)
    whole_store_dir = tmp_path / "reg_whole_store"
    whole_store = ArtifactStore(whole_store_dir)
    whole_store.register(orig_fb, opt_whole_fb, arch="sm_103a", kernel_name="grouped_mm_k")
    out_whole = tmp_path / "seen_reg_whole.fatbin"
    p_whole = subprocess.run(
        [str(reg_bin), str(out_whole)],
        env=_clean_hook_env({"SASSKIT_MODE": "apply", "SASSKIT_STORE": str(whole_store_dir)}),
        capture_output=True, text=True, check=False,
    )
    assert p_whole.returncode == 0, p_whole.stderr
    assert p_whole.stdout.strip() == "COUNTS=1,1,1,grouped_mm_k"
    assert out_whole.read_bytes() == opt_whole_fb
    whole_applied = whole_store.list_applied_events()
    assert len(whole_applied) == 1
    assert whole_applied[0]["api"] == "cudaRegisterFatBinary"

    # 3. Apply mode (uncompressed cubin SLICE SHA match inside multi-member fatbin!)
    slice_store_dir = tmp_path / "reg_slice_store"
    slice_store = ArtifactStore(slice_store_dir)
    slice_store.register(orig_cubin, opt_cubin, arch="sm_103a", kernel_name="grouped_mm_slice")
    out_slice = tmp_path / "seen_reg_slice.fatbin"
    p_slice = subprocess.run(
        [str(reg_bin), str(out_slice)],
        env=_clean_hook_env({"SASSKIT_MODE": "apply", "SASSKIT_STORE": str(slice_store_dir)}),
        capture_output=True, text=True, check=False,
    )
    assert p_slice.returncode == 0, p_slice.stderr
    assert p_slice.stdout.strip() == "COUNTS=1,1,1,grouped_mm_k"
    extracted = extract_cubins(out_slice)
    assert [c.sha256 for c in extracted] == [opt_cubin_sha, sibling_sha]
    assert extracted[0].data == opt_cubin
    assert extracted[1].data == sibling_cubin
    slice_applied = slice_store.list_applied_events()
    assert len(slice_applied) == 1
    assert slice_applied[0]["api"] == "cudaRegisterFatBinary"


def test_hook_malformed_index_tsv_warning_and_readonly_store_offline_cpu(tmp_path: Path) -> None:
    """Verify malformed index.tsv rows ALWAYS emit a clear stderr warning even without
    SASSKIT_VERBOSE, while valid rows still apply and read-only applied_events.jsonl fails silently."""
    _ensure_hook_so()

    mock_c = tmp_path / "mock_idx.c"
    harness_c = tmp_path / "idx_harness.c"
    mock_so = tmp_path / "libmock_idx.so"
    harness_bin = tmp_path / "idx_harness"

    mock_c.write_text(
        r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int cuModuleLoadData(void **mod, const void *image) {
    (void)mod;
    const uint8_t *p = (const uint8_t *)image;
    uint64_t shoff = 0; uint16_t shent = 0, shnum = 0;
    memcpy(&shoff, p + 40, sizeof(shoff));
    memcpy(&shent, p + 58, sizeof(shent));
    memcpy(&shnum, p + 60, sizeof(shnum));
    size_t sz = (size_t)(shoff + (uint64_t)shent * (uint64_t)shnum);
    printf("SEEN_SIZE=%zu\n", sz);
    return 0;
}
""",
        encoding="utf-8",
    )
    harness_c.write_text(
        r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern int cuModuleLoadData(void **mod, const void *image);

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) return 3;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) return 4;
    fclose(fp);
    void *mod = NULL;
    int rc = cuModuleLoadData(&mod, buf);
    free(buf);
    return rc;
}
""",
        encoding="utf-8",
    )

    subprocess.run(
        ["gcc", "-std=c11", "-O2", "-shared", "-fPIC", "-o", str(mock_so), str(mock_c)],
        check=True, capture_output=True, text=True,
    )
    subprocess.run(
        [
            "gcc", "-std=c11", "-O2", "-o", str(harness_bin), str(harness_c),
            f"-L{tmp_path}", "-lmock_idx", f"-Wl,-rpath,{tmp_path}",
        ],
        check=True, capture_output=True, text=True,
    )

    orig_cubin = make_minimal_cubin(0x0600_7802, b"\x11" * 64)
    opt_cubin = make_minimal_cubin(0x0600_7802, b"\x22" * 112)
    orig_sha = hashlib.sha256(orig_cubin).hexdigest()
    orig_path = tmp_path / "orig.cubin"
    orig_path.write_bytes(orig_cubin)

    # 1. Malformed rows (63-char SHA typo, unsafe ../ path, missing tabs) alongside valid row
    warn_store = tmp_path / "warn_store"
    (warn_store / "blobs").mkdir(parents=True)
    (warn_store / "blobs" / "opt.cubin").write_bytes(opt_cubin)
    typo_sha63 = orig_sha[:63]  # 63-char hex typo!
    (warn_store / "index.tsv").write_text(
        "# valid comment line\n"
        "\n"
        f"{typo_sha63}\tsm_120\t0\tblobs/opt.cubin\n"          # line 3: bad sha (63 chars)
        f"{orig_sha}\tsm_120\t0\t../escape.cubin\n"             # line 4: unsafe path
        "missing_tab_columns_only\n"                            # line 5: bad columns
        f"{orig_sha}\tsm_120\t0\tblobs/opt.cubin\n",            # line 6: valid row!
        encoding="utf-8",
    )

    # Note: SASSKIT_VERBOSE intentionally UNSET — warnings must still be emitted!
    p_warn = subprocess.run(
        [str(harness_bin), str(orig_path)],
        env=_clean_hook_env({"SASSKIT_MODE": "apply", "SASSKIT_STORE": str(warn_store)}),
        capture_output=True, text=True, check=False,
    )
    assert p_warn.returncode == 0, p_warn.stderr
    assert p_warn.stdout.strip() == f"SEEN_SIZE={len(opt_cubin)}"
    assert "[sasskit_hook] WARNING: index.tsv:3 skipped malformed row (bad sha256/path)" in p_warn.stderr
    assert "[sasskit_hook] WARNING: index.tsv:4 skipped malformed row (bad sha256/path)" in p_warn.stderr
    assert "[sasskit_hook] WARNING: index.tsv:5 skipped malformed row (bad sha256/path)" in p_warn.stderr
    assert "index.tsv:1" not in p_warn.stderr
    assert "index.tsv:2" not in p_warn.stderr
    assert "index.tsv:6" not in p_warn.stderr

    # 2. Unwritable applied_events.jsonl (directory causes EISDIR even under root) -> silent & non-fatal!
    ro_store = tmp_path / "ro_store"
    (ro_store / "blobs").mkdir(parents=True)
    (ro_store / "blobs" / "opt.cubin").write_bytes(opt_cubin)
    (ro_store / "index.tsv").write_text(
        f"{orig_sha}\tsm_120\t0\tblobs/opt.cubin\n",
        encoding="utf-8",
    )
    (ro_store / "applied_events.jsonl").mkdir()  # unwritable even for uid=0
    p_ro = subprocess.run(
        [str(harness_bin), str(orig_path)],
        env=_clean_hook_env({"SASSKIT_MODE": "apply", "SASSKIT_STORE": str(ro_store)}),
        capture_output=True, text=True, check=False,
    )
    assert p_ro.returncode == 0, p_ro.stderr
    assert p_ro.stdout.strip() == f"SEEN_SIZE={len(opt_cubin)}"
    assert p_ro.stderr == ""


def test_hook_dlsym_reentrancy_and_multithreaded_dlopen_offline_cpu(tmp_path: Path) -> None:
    """Stress test proving zero infinite recursion, zero ABBA mutex deadlock, zero
    double-capture on nested CUDA-to-CUDA + dlopen + dlsym + constructor calls, and fork safety."""
    _ensure_hook_so()

    orig_cubin = make_minimal_cubin(0x0600_6702, b"\x88" * 64)
    opt_cubin = make_minimal_cubin(0x0600_6702, b"\x99" * 96)
    orig_fb = make_fatbin_container([(FATBIN_KIND_ELF, 103, orig_cubin, 0, 0)])
    orig_sha = hashlib.sha256(orig_cubin).hexdigest()
    fb_bytes_c = ", ".join(f"0x{b:02x}" for b in orig_fb)

    # Plugin loaded via dlopen() INSIDE cuModuleLoadData whose constructor calls dlsym + __cudaRegisterFatBinary!
    plugin_c = tmp_path / "reent_plugin.c"
    plugin_so = tmp_path / "libreent_plugin.so"
    plugin_c.write_text(
        f"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {{
    uint32_t magic;
    uint32_t version;
    const void *data;
    void *filename_or_fatbins;
}} wrapper_t;

extern void **__cudaRegisterFatBinary(void *fatCubin);

static const uint8_t k_fb[{len(orig_fb)}] = {{ {fb_bytes_c} }};
static wrapper_t k_wrap = {{ 0x466243B1U, 1U, k_fb, NULL }};

__attribute__((constructor))
static void plugin_ctor(void) {{
    (void)dlsym(RTLD_DEFAULT, "cuModuleLoadData");
    (void)dlsym(RTLD_DEFAULT, "__cudaRegisterFatBinary");
    (void)dlsym(RTLD_DEFAULT, "nonexistent_plain_symbol");
    (void)__cudaRegisterFatBinary(&k_wrap);
}}

int plugin_ping(void) {{ return 123; }}
""",
        encoding="utf-8",
    )

    mock_c = tmp_path / "mock_reent.c"
    mock_so = tmp_path / "libmock_reent.so"
    mock_c.write_text(
        f"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <string.h>

static void *g_h_slot = (void *)0xBEEF;

void **__cudaRegisterFatBinary(void *fatCubin) {{
    (void)fatCubin;
    return &g_h_slot;
}}

int cuModuleLoadDataEx(void **mod, const void *image, unsigned int n, void *o, void **v) {{
    (void)mod; (void)image; (void)n; (void)o; (void)v;
    return 0;
}}

int cuModuleLoadData(void **mod, const void *image) {{
    /* Re-enter dynamic linker (dlopen + constructor + dlsym) AND nested CUDA API inside real fn! */
    void *h = dlopen("{plugin_so}", RTLD_NOW | RTLD_LOCAL);
    if (h) {{
        (void)dlsym(h, "plugin_ping");
    }}
    (void)dlsym(RTLD_DEFAULT, "cuModuleLoadDataEx");
    (void)cuModuleLoadDataEx(mod, image, 0, NULL, NULL);
    return 0;
}}
""",
        encoding="utf-8",
    )

    harness_c = tmp_path / "reent_harness.c"
    harness_bin = tmp_path / "reent_harness"
    harness_c.write_text(
        r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

extern int cuModuleLoadData(void **mod, const void *image);

static uint8_t *g_cubin = NULL;

static void *worker(void *arg) {
    int id = *(int *)arg;
    for (int i = 0; i < 40; ++i) {
        void *mod = NULL;
        if (cuModuleLoadData(&mod, g_cubin) != 0) {
            return (void *)1;
        }
        if ((i + id) % 3 == 0) {
            (void)dlsym(RTLD_DEFAULT, "cuModuleLoadData");
            (void)dlsym(RTLD_DEFAULT, "cudaLibraryLoadData");
            (void)dlsym(RTLD_DEFAULT, "__cudaRegisterFatBinary");
            (void)dlsym(RTLD_DEFAULT, "malloc");
        }
    }
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) return 3;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    g_cubin = (uint8_t *)malloc((size_t)sz);
    if (fread(g_cubin, 1, (size_t)sz, fp) != (size_t)sz) return 4;
    fclose(fp);

    pthread_t th[8];
    int ids[8];
    for (int i = 0; i < 8; ++i) {
        ids[i] = i;
        if (pthread_create(&th[i], NULL, worker, &ids[i]) != 0) return 5;
    }
    for (int i = 0; i < 8; ++i) {
        void *ret = NULL;
        pthread_join(th[i], &ret);
        if (ret != NULL) return 6;
    }

    /* Fork 4 child workers (simulating TorchInductor worker pool) */
    for (int c = 0; c < 4; ++c) {
        pid_t pid = fork();
        if (pid == 0) {
            void *mod = NULL;
            int rc = cuModuleLoadData(&mod, g_cubin);
            _exit(rc == 0 ? 0 : 10);
        }
        int status = 0;
        if (waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            return 7;
        }
    }

    free(g_cubin);
    printf("REENT_STRESS_OK\n");
    return 0;
}
""",
        encoding="utf-8",
    )

    subprocess.run(
        ["gcc", "-std=c11", "-O2", "-shared", "-fPIC", "-o", str(mock_so), str(mock_c), "-ldl"],
        check=True, capture_output=True, text=True,
    )
    subprocess.run(
        [
            "gcc", "-std=c11", "-O2", "-shared", "-fPIC", "-o", str(plugin_so), str(plugin_c),
            f"-L{tmp_path}", "-lmock_reent", f"-Wl,-rpath,{tmp_path}", "-ldl",
        ],
        check=True, capture_output=True, text=True,
    )
    subprocess.run(
        [
            "gcc", "-std=c11", "-O2", "-o", str(harness_bin), str(harness_c),
            f"-L{tmp_path}", "-lmock_reent", f"-Wl,-rpath,{tmp_path}", "-ldl", "-lpthread",
        ],
        check=True, capture_output=True, text=True,
    )

    cubin_path = tmp_path / "reent.cubin"
    cubin_path.write_bytes(orig_cubin)

    # 1. Record mode under 8 threads + nested dlopen/dlsym/cuModuleLoadDataEx + 4 forked children
    rec_store = tmp_path / "reent_rec_store"
    p_rec = subprocess.run(
        [str(harness_bin), str(cubin_path)],
        env=_clean_hook_env({"SASSKIT_MODE": "record", "SASSKIT_STORE": str(rec_store)}),
        capture_output=True, text=True, check=False, timeout=15,
    )
    assert p_rec.returncode == 0, p_rec.stderr
    assert p_rec.stdout.strip() == "REENT_STRESS_OK"
    events = [
        json.loads(ln)
        for ln in (rec_store / "captured" / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    # 8 threads * 40 + 4 forked children = 324 outer cuModuleLoadData calls; ZERO nested double-captures!
    assert len(events) == 324
    assert all(e["api"] == "cuModuleLoadData" and e["sha256"] == orig_sha for e in events)

    # 2. Apply mode under same 8-thread + fork stress
    app_store_dir = tmp_path / "reent_app_store"
    app_store = ArtifactStore(app_store_dir)
    app_store.register(orig_cubin, opt_cubin, arch="sm_103a", kernel_name="reent_k")
    p_app = subprocess.run(
        [str(harness_bin), str(cubin_path)],
        env=_clean_hook_env({"SASSKIT_MODE": "apply", "SASSKIT_STORE": str(app_store_dir)}),
        capture_output=True, text=True, check=False, timeout=15,
    )
    assert p_app.returncode == 0, p_app.stderr
    assert p_app.stdout.strip() == "REENT_STRESS_OK"
    assert len(app_store.list_applied_events()) == 324


