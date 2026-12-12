"""Local silicon AB/BA benchmarking harnesses (`SubprocessBenchExecutor` & `CudaDriverBenchExecutor`).

Implements:
- Pluggable ``BenchExecutor`` protocol (shared with NVL-os Zone B executor in Wave 3).
- Strict counter-ordered A-B / B-A statistical judge (``evaluate_abba_pairs``).
- ``SubprocessBenchExecutor`` for arbitrary ``--bench-cmd`` harnesses.
- ``CudaDriverBenchExecutor`` built directly on ``ctypes`` CUDA Driver API (``libcuda.so.1``)
  with cold-L2 flush (128 MiB default, auto-clamped safely to available VRAM), >250 us VRM
  warmup (eliminating SM120's 175 us VRM ramp from Note #011), 3x bit-exact determinism check,
  and 15-rep counter-ordered A-B-B-A timing.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from sasskit.certify.correctness import (
    CorrectnessResult,
    run_memcheck,
    sha256_hex,
    verify_buffers,
    verify_determinism,
)

_US_RE = re.compile(r"(?:elapsed_us|time_us|us)\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)|([0-9]+(?:\.[0-9]+)?)\s*us\b", re.I)
_MS_RE = re.compile(r"(?:elapsed_ms|time_ms|ms)\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)|([0-9]+(?:\.[0-9]+)?)\s*ms\b", re.I)
_SHA_RE = re.compile(r"(?:output_sha256|sha256)\s*[=:]\s*([0-9a-fA-F]{64})")


@dataclass
class AbbaResult:
    """Counter-ordered A-B / B-A silicon benchmark result."""

    reps: int
    wins: int
    seed_median_us: float
    cand_median_us: float
    speedup: float
    gain_pct: float
    pairs_us: list[tuple[float, float]]
    power_mode: str
    accepted: bool
    correctness: CorrectnessResult | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "reps": self.reps,
            "wins": self.wins,
            "seed_median_us": self.seed_median_us,
            "cand_median_us": self.cand_median_us,
            "speedup": self.speedup,
            "gain_pct": self.gain_pct,
            "pairs_us": [[a, b] for a, b in self.pairs_us],
            "power_mode": self.power_mode,
            "accepted": self.accepted,
            "correctness": self.correctness.to_dict() if self.correctness is not None else None,
            "detail": self.detail,
        }


def evaluate_abba_pairs(
    pairs: list[tuple[float, float]],
    min_wins: int = 13,
    min_gain_pct: float = 1.0,
    power_mode: str = "iso-clock",
    *,
    correctness: CorrectnessResult | None = None,
) -> AbbaResult:
    """Evaluate counter-ordered ``(seed_us, cand_us)`` AB/BA timing pairs.

    Acceptance requires:
    1. ``correctness.ok`` (when correctness result is supplied),
    2. ``wins >= min_wins`` (default 13/15), and
    3. median improvement ``gain_pct >= min_gain_pct`` (default 1.0%).
    """
    reps = len(pairs)
    if reps == 0:
        return AbbaResult(
            reps=0,
            wins=0,
            seed_median_us=0.0,
            cand_median_us=0.0,
            speedup=0.0,
            gain_pct=0.0,
            pairs_us=[],
            power_mode=power_mode,
            accepted=False,
            correctness=correctness,
            detail="REJECTED: no AB/BA timing pairs provided",
        )

    seed_times = [float(a) for a, _ in pairs]
    cand_times = [float(b) for _, b in pairs]
    wins = sum(1 for a, b in pairs if b < a)
    seed_med = float(statistics.median(seed_times))
    cand_med = float(statistics.median(cand_times))

    speedup = (seed_med / cand_med) if cand_med > 0.0 else 0.0
    gain_pct = ((seed_med - cand_med) / seed_med * 100.0) if seed_med > 0.0 else 0.0

    reasons: list[str] = []
    if correctness is not None and not correctness.ok:
        reasons.append(f"correctness failed ({correctness.detail})")
    if wins < min_wins:
        reasons.append(f"wins {wins}/{reps} < {min_wins} required")
    if gain_pct < min_gain_pct:
        reasons.append(f"gain {gain_pct:+.2f}% < {min_gain_pct:.2f}% noise floor")

    accepted = len(reasons) == 0
    if accepted:
        detail = (
            f"ACCEPTED ({power_mode}): {wins}/{reps} wins, "
            f"median {seed_med:.2f} -> {cand_med:.2f} us ({gain_pct:+.2f}%, {speedup:.3f}x)"
        )
    else:
        detail = (
            f"REJECTED ({power_mode}): {'; '.join(reasons)} "
            f"[median {seed_med:.2f} -> {cand_med:.2f} us, {gain_pct:+.2f}%]"
        )

    return AbbaResult(
        reps=reps,
        wins=wins,
        seed_median_us=seed_med,
        cand_median_us=cand_med,
        speedup=speedup,
        gain_pct=gain_pct,
        pairs_us=[(float(a), float(b)) for a, b in pairs],
        power_mode=power_mode,
        accepted=accepted,
        correctness=correctness,
        detail=detail,
    )


@runtime_checkable
class BenchExecutor(Protocol):
    """Pluggable AB/BA benchmark executor protocol (local GPU or NVL-os Zone B)."""

    def run_abba(
        self,
        seed_cubin: bytes,
        cand_cubin: bytes,
        kernel_name: str,
        *,
        reps: int = 15,
        min_wins: int = 13,
        min_gain_pct: float = 1.0,
        power_mode: str = "iso-clock",
        warmup_us: float = 250.0,
        l2_flush_mb: int = 128,
        determinism_runs: int = 3,
    ) -> AbbaResult: ...


def parse_bench_stdout(stdout: str) -> tuple[float, str | None, bytes | None]:
    """Parse ``elapsed_us``, optional ``output_sha256``, and optional raw output bytes from stdout.

    Supports JSON lines ``{"elapsed_us": ..., "output_sha256": ..., "output_hex": ...}``
    as well as ``us=...`` / ``ms=...`` plain-text formats.
    """
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    for line in reversed(lines):
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    elapsed: float | None = None
                    if "elapsed_us" in obj:
                        elapsed = float(obj["elapsed_us"])
                    elif "time_us" in obj:
                        elapsed = float(obj["time_us"])
                    elif "elapsed_ms" in obj:
                        elapsed = float(obj["elapsed_ms"]) * 1000.0
                    elif "time_ms" in obj:
                        elapsed = float(obj["time_ms"]) * 1000.0
                    if elapsed is not None:
                        out_bytes = bytes.fromhex(obj["output_hex"]) if "output_hex" in obj else None
                        out_sha = obj.get("output_sha256")
                        if out_sha is None and out_bytes is not None:
                            out_sha = sha256_hex(out_bytes)
                        return elapsed, str(out_sha) if out_sha else None, out_bytes
            except (json.JSONDecodeError, ValueError, TypeError):
                pass

    sha_match = _SHA_RE.search(stdout)
    out_sha = sha_match.group(1).lower() if sha_match else None

    us_match = _US_RE.search(stdout)
    if us_match:
        val = float(us_match.group(1) or us_match.group(2))
        return val, out_sha, None

    ms_match = _MS_RE.search(stdout)
    if ms_match:
        val = float(ms_match.group(1) or ms_match.group(2)) * 1000.0
        return val, out_sha, None

    raise ValueError(f"Could not parse benchmark timing from stdout: {stdout[:300]!r}")


class SubprocessBenchExecutor:
    """Runs an external ``--bench-cmd`` in strict counter-ordered A-B / B-A sequence."""

    def __init__(
        self,
        cmd_template: str | list[str],
        *,
        timeout: float = 60.0,
        device: int | None = 0,
        env: dict[str, str] | None = None,
        run_sanitizer: bool = False,
        dtype: str = "u8",
        max_abs_tol: float = 0.0,
        max_ulp: int = 0,
    ) -> None:
        self.cmd_template = cmd_template
        self.timeout = timeout
        self.device = device
        self.extra_env = dict(env) if env else {}
        self.run_sanitizer = run_sanitizer
        self.dtype = dtype
        self.max_abs_tol = max_abs_tol
        self.max_ulp = max_ulp

    def _build_cmd(self, cubin_path: str, kernel_name: str, power_mode: str) -> list[str]:
        if isinstance(self.cmd_template, str):
            raw_tokens = shlex.split(self.cmd_template)
        else:
            raw_tokens = list(self.cmd_template)
        return [
            tok.format(
                cubin=cubin_path,
                kernel=kernel_name,
                device=self.device if self.device is not None else 0,
                power_mode=power_mode,
            )
            for tok in raw_tokens
        ]

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env.update(self.extra_env)
        if self.device is not None and "CUDA_VISIBLE_DEVICES" not in env:
            env["CUDA_VISIBLE_DEVICES"] = str(self.device)
        return env

    def _invoke(self, cubin_path: str, kernel_name: str, power_mode: str) -> tuple[float, str | None, bytes | None]:
        cmd = self._build_cmd(cubin_path, kernel_name, power_mode)
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.timeout,
            env=self._build_env(),
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Benchmark command failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
            )
        return parse_bench_stdout(proc.stdout)

    def run_abba(
        self,
        seed_cubin: bytes,
        cand_cubin: bytes,
        kernel_name: str,
        *,
        reps: int = 15,
        min_wins: int = 13,
        min_gain_pct: float = 1.0,
        power_mode: str = "iso-clock",
        warmup_us: float = 250.0,
        l2_flush_mb: int = 128,
        determinism_runs: int = 3,
    ) -> AbbaResult:
        del warmup_us, l2_flush_mb  # Managed inside external bench command when used
        with tempfile.TemporaryDirectory(prefix="sasskit_abba_") as tmpdir:
            seed_path = str(Path(tmpdir) / "seed.cubin")
            cand_path = str(Path(tmpdir) / "cand.cubin")
            Path(seed_path).write_bytes(seed_cubin)
            Path(cand_path).write_bytes(cand_cubin)

            # Warmup both binaries once
            seed_t0, seed_sha0, seed_bytes0 = self._invoke(seed_path, kernel_name, power_mode)
            _ = seed_t0

            cand_shas: list[str] = []
            cand_bytes_list: list[bytes] = []
            for _ in range(max(1, determinism_runs)):
                _, c_sha, c_bytes = self._invoke(cand_path, kernel_name, power_mode)
                if c_sha is not None:
                    cand_shas.append(c_sha)
                if c_bytes is not None:
                    cand_bytes_list.append(c_bytes)

            correctness: CorrectnessResult | None = None
            if cand_bytes_list and seed_bytes0 is not None:
                det = verify_determinism(cand_bytes_list, min_runs=max(1, determinism_runs))
                buf = verify_buffers(
                    seed_bytes0,
                    cand_bytes_list[0],
                    dtype=self.dtype,
                    max_abs_tol=self.max_abs_tol,
                    max_ulp=self.max_ulp,
                )
                correctness = CorrectnessResult(
                    ok=det.ok and buf.ok,
                    bit_exact=det.bit_exact and buf.bit_exact,
                    max_abs_err=buf.max_abs_err,
                    max_ulp_err=buf.max_ulp_err,
                    deterministic_runs=det.deterministic_runs,
                    sha256_digests=det.sha256_digests,
                    memcheck_ok=None,
                    detail=f"{buf.detail}; {det.detail}",
                )
            elif cand_shas:
                all_det = len(set(cand_shas)) == 1
                matches_seed = (seed_sha0 is None) or (cand_shas[0] == seed_sha0)
                ok = all_det and matches_seed
                correctness = CorrectnessResult(
                    ok=ok,
                    bit_exact=ok,
                    max_abs_err=0.0 if ok else float("inf"),
                    max_ulp_err=0 if ok else 1,
                    deterministic_runs=len(cand_shas),
                    sha256_digests=cand_shas,
                    memcheck_ok=None,
                    detail=(
                        f"sha256 parity PASS ({len(cand_shas)} runs, sha={cand_shas[0][:16]}...)"
                        if ok
                        else f"sha256 mismatch (seed={seed_sha0}, cand={cand_shas})"
                    ),
                )

            if correctness is not None and not correctness.ok:
                return AbbaResult(
                    reps=0,
                    wins=0,
                    seed_median_us=0.0,
                    cand_median_us=0.0,
                    speedup=0.0,
                    gain_pct=0.0,
                    pairs_us=[],
                    power_mode=power_mode,
                    accepted=False,
                    correctness=correctness,
                    detail=f"REJECTED before AB/BA timing: {correctness.detail}",
                )

            # Strict counter-ordered A-B / B-A measurement
            pairs: list[tuple[float, float]] = []
            for rep in range(reps):
                if rep % 2 == 0:
                    t_a, _, _ = self._invoke(seed_path, kernel_name, power_mode)
                    t_b, _, _ = self._invoke(cand_path, kernel_name, power_mode)
                else:
                    t_b, _, _ = self._invoke(cand_path, kernel_name, power_mode)
                    t_a, _, _ = self._invoke(seed_path, kernel_name, power_mode)
                pairs.append((t_a, t_b))

            res = evaluate_abba_pairs(
                pairs,
                min_wins=min_wins,
                min_gain_pct=min_gain_pct,
                power_mode=power_mode,
                correctness=correctness,
            )

            if res.accepted and self.run_sanitizer:
                mc_ok, mc_detail = run_memcheck(
                    self._build_cmd(cand_path, kernel_name, power_mode),
                    timeout=self.timeout,
                    env=self._build_env(),
                )
                if res.correctness is None:
                    res.correctness = CorrectnessResult(
                        ok=(mc_ok is not False),
                        bit_exact=True,
                        max_abs_err=0.0,
                        max_ulp_err=0,
                        deterministic_runs=determinism_runs,
                        sha256_digests=[],
                        memcheck_ok=mc_ok,
                        detail=mc_detail,
                    )
                else:
                    res.correctness.memcheck_ok = mc_ok
                    res.correctness.detail += f"; {mc_detail}"
                if mc_ok is False:
                    res.accepted = False
                    res.correctness.ok = False
                    res.detail = f"REJECTED by compute-sanitizer: {mc_detail}"

            return res


# ─────────────────────── Native ctypes CUDA Driver API Harness ───────────────────────


@dataclass(frozen=True)
class KernelArg:
    """Typed kernel launch argument specification for ``CudaDriverBenchExecutor``."""

    kind: str  # "output" | "input" | "u32" | "i32" | "u64" | "f32"
    nbytes: int = 0
    data: bytes = b""
    value: int | float = 0
    dtype: str = "u32"

    @classmethod
    def output(cls, nbytes: int, *, dtype: str = "u32") -> KernelArg:
        return cls(kind="output", nbytes=nbytes, dtype=dtype)

    @classmethod
    def input(cls, data: bytes) -> KernelArg:
        return cls(kind="input", nbytes=len(data), data=data)

    @classmethod
    def scalar_u32(cls, value: int) -> KernelArg:
        return cls(kind="u32", value=int(value))

    @classmethod
    def scalar_i32(cls, value: int) -> KernelArg:
        return cls(kind="i32", value=int(value))

    @classmethod
    def scalar_u64(cls, value: int) -> KernelArg:
        return cls(kind="u64", value=int(value))

    @classmethod
    def scalar_f32(cls, value: float) -> KernelArg:
        return cls(kind="f32", value=float(value))


class CudaDriverError(RuntimeError):
    """Raised when a CUDA Driver API call returns a non-zero ``CUresult``."""


def _resolve_physical_device(logical_device: int) -> int | None:
    """Map CUDA logical device ordinal to physical GPU index via ``CUDA_VISIBLE_DEVICES``."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is None or not vis.strip():
        return logical_device
    parts = [p.strip() for p in vis.split(",") if p.strip()]
    if logical_device < 0 or logical_device >= len(parts):
        return None
    if parts[logical_device].isdigit():
        return int(parts[logical_device])
    return None


def _query_gpu_utilization_pct(phys_device: int) -> int | None:
    """Query GPU utilization via ``nvidia-smi`` without initializing CUDA on that device."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        proc = subprocess.run(
            [
                smi,
                f"-i={phys_device}",
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip().isdigit():
            return int(proc.stdout.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return None


class _CudaDriverAPI:
    """Thin ``ctypes`` wrapper over ``libcuda.so.1`` with explicit argtypes and error checking."""

    def __init__(self, lib_path: str | None = None) -> None:
        if lib_path:
            self.lib = ctypes.CDLL(lib_path)
        else:
            try:
                self.lib = ctypes.CDLL("libcuda.so.1")
            except OSError:
                found = ctypes.util.find_library("cuda")
                if not found:
                    raise CudaDriverError("libcuda.so.1 not found on host") from None
                self.lib = ctypes.CDLL(found)
        self._bind()

    def _fn(self, *names: str) -> Any:
        for name in names:
            if hasattr(self.lib, name):
                return getattr(self.lib, name)
        raise CudaDriverError(f"Missing CUDA Driver symbol(s): {names}")

    def _bind(self) -> None:
        c_int = ctypes.c_int
        c_uint = ctypes.c_uint
        c_float = ctypes.c_float
        c_size_t = ctypes.c_size_t
        c_uint64 = ctypes.c_uint64
        c_void_p = ctypes.c_void_p
        c_char_p = ctypes.c_char_p
        P = ctypes.POINTER

        self.cuInit = self._fn("cuInit")
        self.cuInit.argtypes = [c_uint]
        self.cuInit.restype = c_int

        self.cuDeviceGetCount = self._fn("cuDeviceGetCount")
        self.cuDeviceGetCount.argtypes = [P(c_int)]
        self.cuDeviceGetCount.restype = c_int

        self.cuDeviceGet = self._fn("cuDeviceGet")
        self.cuDeviceGet.argtypes = [P(c_int), c_int]
        self.cuDeviceGet.restype = c_int

        self.cuDeviceGetName = self._fn("cuDeviceGetName")
        self.cuDeviceGetName.argtypes = [c_char_p, c_int, c_int]
        self.cuDeviceGetName.restype = c_int

        self.cuCtxCreate = self._fn("cuCtxCreate_v2", "cuCtxCreate")
        self.cuCtxCreate.argtypes = [P(c_void_p), c_uint, c_int]
        self.cuCtxCreate.restype = c_int

        self.cuCtxDestroy = self._fn("cuCtxDestroy_v2", "cuCtxDestroy")
        self.cuCtxDestroy.argtypes = [c_void_p]
        self.cuCtxDestroy.restype = c_int

        self.cuCtxSetCurrent = self._fn("cuCtxSetCurrent")
        self.cuCtxSetCurrent.argtypes = [c_void_p]
        self.cuCtxSetCurrent.restype = c_int

        self.cuCtxSynchronize = self._fn("cuCtxSynchronize")
        self.cuCtxSynchronize.argtypes = []
        self.cuCtxSynchronize.restype = c_int

        self.cuMemGetInfo = self._fn("cuMemGetInfo_v2", "cuMemGetInfo")
        self.cuMemGetInfo.argtypes = [P(c_size_t), P(c_size_t)]
        self.cuMemGetInfo.restype = c_int

        self.cuMemAlloc = self._fn("cuMemAlloc_v2", "cuMemAlloc")
        self.cuMemAlloc.argtypes = [P(c_uint64), c_size_t]
        self.cuMemAlloc.restype = c_int

        self.cuMemFree = self._fn("cuMemFree_v2", "cuMemFree")
        self.cuMemFree.argtypes = [c_uint64]
        self.cuMemFree.restype = c_int

        self.cuMemcpyHtoD = self._fn("cuMemcpyHtoD_v2", "cuMemcpyHtoD")
        self.cuMemcpyHtoD.argtypes = [c_uint64, c_void_p, c_size_t]
        self.cuMemcpyHtoD.restype = c_int

        self.cuMemcpyDtoH = self._fn("cuMemcpyDtoH_v2", "cuMemcpyDtoH")
        self.cuMemcpyDtoH.argtypes = [c_void_p, c_uint64, c_size_t]
        self.cuMemcpyDtoH.restype = c_int

        self.cuMemsetD32 = self._fn("cuMemsetD32_v2", "cuMemsetD32")
        self.cuMemsetD32.argtypes = [c_uint64, c_uint, c_size_t]
        self.cuMemsetD32.restype = c_int

        self.cuMemsetD8 = self._fn("cuMemsetD8_v2", "cuMemsetD8")
        self.cuMemsetD8.argtypes = [c_uint64, ctypes.c_ubyte, c_size_t]
        self.cuMemsetD8.restype = c_int

        self.cuModuleLoadData = self._fn("cuModuleLoadData")
        self.cuModuleLoadData.argtypes = [P(c_void_p), c_void_p]
        self.cuModuleLoadData.restype = c_int

        self.cuModuleUnload = self._fn("cuModuleUnload")
        self.cuModuleUnload.argtypes = [c_void_p]
        self.cuModuleUnload.restype = c_int

        self.cuModuleGetFunction = self._fn("cuModuleGetFunction")
        self.cuModuleGetFunction.argtypes = [P(c_void_p), c_void_p, c_char_p]
        self.cuModuleGetFunction.restype = c_int

        self.cuLaunchKernel = self._fn("cuLaunchKernel")
        self.cuLaunchKernel.argtypes = [
            c_void_p,  # CUfunction
            c_uint, c_uint, c_uint,  # grid
            c_uint, c_uint, c_uint,  # block
            c_uint,    # sharedMemBytes
            c_void_p,  # hStream
            P(c_void_p),  # kernelParams
            P(c_void_p),  # extra
        ]
        self.cuLaunchKernel.restype = c_int

        self.cuEventCreate = self._fn("cuEventCreate")
        self.cuEventCreate.argtypes = [P(c_void_p), c_uint]
        self.cuEventCreate.restype = c_int

        self.cuEventDestroy = self._fn("cuEventDestroy_v2", "cuEventDestroy")
        self.cuEventDestroy.argtypes = [c_void_p]
        self.cuEventDestroy.restype = c_int

        self.cuEventRecord = self._fn("cuEventRecord")
        self.cuEventRecord.argtypes = [c_void_p, c_void_p]
        self.cuEventRecord.restype = c_int

        self.cuEventSynchronize = self._fn("cuEventSynchronize")
        self.cuEventSynchronize.argtypes = [c_void_p]
        self.cuEventSynchronize.restype = c_int

        self.cuEventElapsedTime = self._fn("cuEventElapsedTime")
        self.cuEventElapsedTime.argtypes = [P(c_float), c_void_p, c_void_p]
        self.cuEventElapsedTime.restype = c_int

        self.cuGetErrorName = getattr(self.lib, "cuGetErrorName", None)
        if self.cuGetErrorName is not None:
            self.cuGetErrorName.argtypes = [c_int, P(c_char_p)]
            self.cuGetErrorName.restype = c_int

        self.cuGetErrorString = getattr(self.lib, "cuGetErrorString", None)
        if self.cuGetErrorString is not None:
            self.cuGetErrorString.argtypes = [c_int, P(c_char_p)]
            self.cuGetErrorString.restype = c_int

    def check(self, res: int, call_name: str) -> None:
        if res == 0:
            return
        err_name = f"CUresult({res})"
        err_str = ""
        if self.cuGetErrorName is not None:
            p = ctypes.c_char_p()
            if self.cuGetErrorName(res, ctypes.byref(p)) == 0 and p.value:
                err_name = p.value.decode("utf-8", errors="replace")
        if self.cuGetErrorString is not None:
            p = ctypes.c_char_p()
            if self.cuGetErrorString(res, ctypes.byref(p)) == 0 and p.value:
                err_str = p.value.decode("utf-8", errors="replace")
        raise CudaDriverError(f"{call_name} failed: {err_name} ({err_str})")


class CudaDriverBenchExecutor:
    """Native ``ctypes`` CUDA Driver API (``libcuda.so.1``) AB/BA benchmark executor.

    Features:
    - Safe device selection (defaults to ``device=0``, honors ``CUDA_VISIBLE_DEVICES``,
      refuses physical GPU 5 if busy unless explicitly overridden).
    - Cold-L2 cache flush (``128 MiB`` default, auto-clamped safely to available VRAM with
      multi-pass memset when free VRAM is tight).
    - VRM warmup burst exceeding ``warmup_us`` (default ``>250 us`` to eliminate SM120's
      ``175 us`` VRM ramp from Note #011).
    - 3x bit-exact determinism verification + ``verify_buffers`` against seed output.
    - 15-rep strict counter-ordered ``A-B-B-A`` GPU event timing.
    """

    def __init__(
        self,
        *,
        device: int = 0,
        grid: tuple[int, int, int] = (64, 1, 1),
        block: tuple[int, int, int] = (256, 1, 1),
        shared_mem_bytes: int = 0,
        arg_specs: list[KernelArg] | None = None,
        output_bytes: int = 64 * 256 * 4,
        output_dtype: str = "u32",
        max_abs_tol: float = 0.0,
        max_ulp: int = 0,
        launches_per_rep: int = 1,
        allow_busy_device: bool = False,
        busy_util_threshold_pct: int = 50,
    ) -> None:
        self.device = int(device)
        self.grid = grid
        self.block = block
        self.shared_mem_bytes = int(shared_mem_bytes)
        self.arg_specs = list(arg_specs) if arg_specs is not None else [KernelArg.output(output_bytes, dtype=output_dtype)]
        self.output_dtype = output_dtype
        self.max_abs_tol = max_abs_tol
        self.max_ulp = max_ulp
        self.launches_per_rep = max(1, int(launches_per_rep))
        self.allow_busy_device = allow_busy_device
        self.busy_util_threshold_pct = busy_util_threshold_pct
        self._api: _CudaDriverAPI | None = None

    def _get_api(self) -> _CudaDriverAPI:
        if self._api is None:
            self._api = _CudaDriverAPI()
        return self._api

    def _guard_device_safety(self) -> None:
        phys = _resolve_physical_device(self.device)
        if phys is None:
            return
        if not self.allow_busy_device and phys == 5:
            util = _query_gpu_utilization_pct(phys)
            if util is None or util >= self.busy_util_threshold_pct:
                raise RuntimeError(
                    f"GPU safety guard: refusing to run on physical device {phys} "
                    f"(utilization={util}%). Pin to an idle device such as device=0."
                )

    def _prepare_args(
        self,
        api: _CudaDriverAPI,
    ) -> tuple[
        list[int],  # all device ptrs to free
        list[tuple[int, int, str]],  # output buffers: (dev_ptr, nbytes, dtype)
        list[Any],  # ctypes storage objects (keep alive)
        Any,  # (c_void_p * N) kernelParams array
    ]:
        dev_ptrs: list[int] = []
        output_bufs: list[tuple[int, int, str]] = []
        storage: list[Any] = []
        param_ptrs: list[int] = []

        for spec in self.arg_specs:
            if spec.kind == "output":
                nbytes = max(4, int(spec.nbytes))
                dptr = ctypes.c_uint64(0)
                api.check(api.cuMemAlloc(ctypes.byref(dptr), nbytes), "cuMemAlloc(output)")
                dev_ptrs.append(dptr.value)
                output_bufs.append((dptr.value, nbytes, spec.dtype))
                storage.append(dptr)
                param_ptrs.append(ctypes.addressof(dptr))
            elif spec.kind == "input":
                raw = bytes(spec.data)
                nbytes = max(4, len(raw))
                dptr = ctypes.c_uint64(0)
                api.check(api.cuMemAlloc(ctypes.byref(dptr), nbytes), "cuMemAlloc(input)")
                dev_ptrs.append(dptr.value)
                if raw:
                    hbuf = ctypes.create_string_buffer(raw, len(raw))
                    api.check(api.cuMemcpyHtoD(dptr.value, hbuf, len(raw)), "cuMemcpyHtoD")
                storage.append(dptr)
                param_ptrs.append(ctypes.addressof(dptr))
            elif spec.kind == "u32":
                v = ctypes.c_uint32(int(spec.value))
                storage.append(v)
                param_ptrs.append(ctypes.addressof(v))
            elif spec.kind == "i32":
                v = ctypes.c_int32(int(spec.value))
                storage.append(v)
                param_ptrs.append(ctypes.addressof(v))
            elif spec.kind == "u64":
                v = ctypes.c_uint64(int(spec.value))
                storage.append(v)
                param_ptrs.append(ctypes.addressof(v))
            elif spec.kind == "f32":
                v = ctypes.c_float(float(spec.value))
                storage.append(v)
                param_ptrs.append(ctypes.addressof(v))
            else:
                raise ValueError(f"Unknown KernelArg kind: {spec.kind!r}")

        arr_type = ctypes.c_void_p * len(param_ptrs)
        params_arr = arr_type(*param_ptrs)
        return dev_ptrs, output_bufs, storage, params_arr

    def _launch(self, api: _CudaDriverAPI, fn: ctypes.c_void_p, params_arr: Any) -> None:
        api.check(
            api.cuLaunchKernel(
                fn,
                self.grid[0], self.grid[1], self.grid[2],
                self.block[0], self.block[1], self.block[2],
                self.shared_mem_bytes,
                None,
                params_arr,
                None,
            ),
            "cuLaunchKernel",
        )

    def _time_launch_us(
        self,
        api: _CudaDriverAPI,
        fn: ctypes.c_void_p,
        params_arr: Any,
        ev_start: ctypes.c_void_p,
        ev_stop: ctypes.c_void_p,
        *,
        n_launches: int = 1,
    ) -> float:
        api.check(api.cuEventRecord(ev_start, None), "cuEventRecord(start)")
        for _ in range(n_launches):
            self._launch(api, fn, params_arr)
        api.check(api.cuEventRecord(ev_stop, None), "cuEventRecord(stop)")
        api.check(api.cuEventSynchronize(ev_stop), "cuEventSynchronize")
        ms = ctypes.c_float(0.0)
        api.check(api.cuEventElapsedTime(ctypes.byref(ms), ev_start, ev_stop), "cuEventElapsedTime")
        return float(ms.value) * 1000.0 / float(n_launches)

    def _zero_outputs(self, api: _CudaDriverAPI, output_bufs: list[tuple[int, int, str]]) -> None:
        for dptr, nbytes, _dtype in output_bufs:
            api.check(api.cuMemsetD8(dptr, 0, nbytes), "cuMemsetD8(zero_output)")
        api.check(api.cuCtxSynchronize(), "cuCtxSynchronize(zero_output)")

    def _read_outputs(self, api: _CudaDriverAPI, output_bufs: list[tuple[int, int, str]]) -> list[bytes]:
        out: list[bytes] = []
        for dptr, nbytes, _dtype in output_bufs:
            hbuf = ctypes.create_string_buffer(nbytes)
            api.check(api.cuMemcpyDtoH(hbuf, dptr, nbytes), "cuMemcpyDtoH")
            out.append(hbuf.raw)
        return out

    def run_abba(
        self,
        seed_cubin: bytes,
        cand_cubin: bytes,
        kernel_name: str,
        *,
        reps: int = 15,
        min_wins: int = 13,
        min_gain_pct: float = 1.0,
        power_mode: str = "iso-clock",
        warmup_us: float = 250.0,
        l2_flush_mb: int = 128,
        determinism_runs: int = 3,
    ) -> AbbaResult:
        self._guard_device_safety()
        api = self._get_api()
        api.check(api.cuInit(0), "cuInit")

        dev = ctypes.c_int(0)
        api.check(api.cuDeviceGet(ctypes.byref(dev), self.device), f"cuDeviceGet({self.device})")

        ctx = ctypes.c_void_p()
        api.check(api.cuCtxCreate(ctypes.byref(ctx), 0, dev.value), "cuCtxCreate")

        mod_seed = ctypes.c_void_p()
        mod_cand = ctypes.c_void_p()
        ev_start = ctypes.c_void_p()
        ev_stop = ctypes.c_void_p()
        dev_ptrs: list[int] = []
        flush_ptr = ctypes.c_uint64(0)

        try:
            # Load seed & candidate modules in memory
            seed_buf = ctypes.create_string_buffer(seed_cubin, len(seed_cubin))
            cand_buf = ctypes.create_string_buffer(cand_cubin, len(cand_cubin))
            api.check(api.cuModuleLoadData(ctypes.byref(mod_seed), seed_buf), "cuModuleLoadData(seed)")
            api.check(api.cuModuleLoadData(ctypes.byref(mod_cand), cand_buf), "cuModuleLoadData(cand)")

            kname_b = kernel_name.encode("utf-8")
            fn_seed = ctypes.c_void_p()
            fn_cand = ctypes.c_void_p()
            api.check(api.cuModuleGetFunction(ctypes.byref(fn_seed), mod_seed, kname_b), "cuModuleGetFunction(seed)")
            api.check(api.cuModuleGetFunction(ctypes.byref(fn_cand), mod_cand, kname_b), "cuModuleGetFunction(cand)")

            api.check(api.cuEventCreate(ctypes.byref(ev_start), 0), "cuEventCreate(start)")
            api.check(api.cuEventCreate(ctypes.byref(ev_stop), 0), "cuEventCreate(stop)")

            # Allocate kernel I/O arguments
            dev_ptrs, output_bufs, _storage, params_arr = self._prepare_args(api)

            # Allocate cold-L2 flush buffer (128 MiB default, safely clamped to free VRAM)
            target_flush_bytes = max(0, int(l2_flush_mb)) * 1024 * 1024
            flush_alloc_bytes = 0
            flush_passes = 0
            if target_flush_bytes > 0:
                free_mem = ctypes.c_size_t(0)
                total_mem = ctypes.c_size_t(0)
                api.check(api.cuMemGetInfo(ctypes.byref(free_mem), ctypes.byref(total_mem)), "cuMemGetInfo")
                headroom = 32 * 1024 * 1024
                avail = max(4 * 1024 * 1024, int(free_mem.value) - headroom) if free_mem.value > 8 * 1024 * 1024 else int(free_mem.value // 2)
                flush_alloc_bytes = min(target_flush_bytes, avail)
                flush_alloc_bytes = (flush_alloc_bytes // 4) * 4
                if flush_alloc_bytes >= 4096:
                    api.check(api.cuMemAlloc(ctypes.byref(flush_ptr), flush_alloc_bytes), "cuMemAlloc(l2_flush)")
                    flush_passes = max(1, math.ceil(target_flush_bytes / flush_alloc_bytes))

            def flush_l2(seed_val: int) -> None:
                if flush_ptr.value and flush_alloc_bytes > 0:
                    n_u32 = flush_alloc_bytes // 4
                    for p_idx in range(flush_passes):
                        pat = (0xA5A50000 ^ ((seed_val * 31 + p_idx) & 0xFFFF)) & 0xFFFFFFFF
                        api.check(api.cuMemsetD32(flush_ptr.value, pat, n_u32), "cuMemsetD32(l2_flush)")
                    api.check(api.cuCtxSynchronize(), "cuCtxSynchronize(l2_flush)")

            # 1. Correctness + 3x determinism verification (before AB/BA timing)
            correctness: CorrectnessResult | None = None
            if output_bufs:
                self._zero_outputs(api, output_bufs)
                self._launch(api, fn_seed, params_arr)
                api.check(api.cuCtxSynchronize(), "cuCtxSynchronize(seed_correctness)")
                seed_outs = self._read_outputs(api, output_bufs)

                cand_runs: list[list[bytes]] = []
                n_det = max(1, int(determinism_runs))
                for _ in range(n_det):
                    self._zero_outputs(api, output_bufs)
                    self._launch(api, fn_cand, params_arr)
                    api.check(api.cuCtxSynchronize(), "cuCtxSynchronize(cand_correctness)")
                    cand_runs.append(self._read_outputs(api, output_bufs))

                # Flatten multi-output buffers per run for determinism check
                joined_runs = [b"".join(run) for run in cand_runs]
                det_res = verify_determinism(joined_runs, min_runs=n_det)

                buf_ok = True
                buf_bit_exact = True
                worst_abs = 0.0
                worst_ulp = 0
                buf_details: list[str] = []
                for idx, ((_, _, buf_dtype), s_buf) in enumerate(zip(output_bufs, seed_outs)):
                    c_buf = cand_runs[0][idx]
                    bres = verify_buffers(
                        s_buf,
                        c_buf,
                        dtype=buf_dtype,
                        max_abs_tol=self.max_abs_tol,
                        max_ulp=self.max_ulp,
                    )
                    buf_ok = buf_ok and bres.ok
                    buf_bit_exact = buf_bit_exact and bres.bit_exact
                    worst_abs = max(worst_abs, bres.max_abs_err)
                    worst_ulp = max(worst_ulp, bres.max_ulp_err)
                    buf_details.append(bres.detail)

                correctness = CorrectnessResult(
                    ok=det_res.ok and buf_ok,
                    bit_exact=det_res.bit_exact and buf_bit_exact,
                    max_abs_err=worst_abs,
                    max_ulp_err=worst_ulp,
                    deterministic_runs=det_res.deterministic_runs,
                    sha256_digests=det_res.sha256_digests,
                    memcheck_ok=None,
                    detail=f"{'; '.join(buf_details)}; {det_res.detail}",
                )

                if not correctness.ok:
                    return AbbaResult(
                        reps=0,
                        wins=0,
                        seed_median_us=0.0,
                        cand_median_us=0.0,
                        speedup=0.0,
                        gain_pct=0.0,
                        pairs_us=[],
                        power_mode=power_mode,
                        accepted=False,
                        correctness=correctness,
                        detail=f"REJECTED on correctness before AB/BA: {correctness.detail}",
                    )

            # 2. VRM warmup burst (>250 us to eliminate SM120 175 us VRM ramp, Note #011)
            warmed_us = 0.0
            warm_iters = 0
            target_warmup = max(250.0, float(warmup_us))
            while warmed_us < target_warmup and warm_iters < 256:
                dt_a = self._time_launch_us(api, fn_seed, params_arr, ev_start, ev_stop)
                dt_b = self._time_launch_us(api, fn_cand, params_arr, ev_start, ev_stop)
                warmed_us += dt_a + dt_b
                warm_iters += 1

            # 3. Strict counter-ordered A-B / B-A timing with cold-L2 flush
            pairs: list[tuple[float, float]] = []
            for rep in range(reps):
                if rep % 2 == 0:
                    flush_l2(rep * 2)
                    t_a = self._time_launch_us(
                        api, fn_seed, params_arr, ev_start, ev_stop, n_launches=self.launches_per_rep
                    )
                    flush_l2(rep * 2 + 1)
                    t_b = self._time_launch_us(
                        api, fn_cand, params_arr, ev_start, ev_stop, n_launches=self.launches_per_rep
                    )
                else:
                    flush_l2(rep * 2)
                    t_b = self._time_launch_us(
                        api, fn_cand, params_arr, ev_start, ev_stop, n_launches=self.launches_per_rep
                    )
                    flush_l2(rep * 2 + 1)
                    t_a = self._time_launch_us(
                        api, fn_seed, params_arr, ev_start, ev_stop, n_launches=self.launches_per_rep
                    )
                pairs.append((t_a, t_b))

            return evaluate_abba_pairs(
                pairs,
                min_wins=min_wins,
                min_gain_pct=min_gain_pct,
                power_mode=power_mode,
                correctness=correctness,
            )

        finally:
            if flush_ptr.value:
                api.cuMemFree(flush_ptr.value)
            for ptr in dev_ptrs:
                if ptr:
                    api.cuMemFree(ptr)
            if ev_start.value:
                api.cuEventDestroy(ev_start)
            if ev_stop.value:
                api.cuEventDestroy(ev_stop)
            if mod_cand.value:
                api.cuModuleUnload(mod_cand)
            if mod_seed.value:
                api.cuModuleUnload(mod_seed)
            if ctx.value:
                api.cuCtxDestroy(ctx)
