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

import atexit
import base64
import ctypes
import ctypes.util
import json
import math
import os
import re
import select
import shlex
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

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


def _resolve_cooldown_ms(cooldown_ms: float = 0.0) -> float:
    """Resolve optional inter-rep thermal/TDP cooldown in ms (explicit arg > SASSKIT_BENCH_COOLDOWN_MS > 0.0)."""
    val = float(cooldown_ms)
    if val > 0.0:
        return val
    env_val = os.environ.get("SASSKIT_BENCH_COOLDOWN_MS", "").strip()
    if env_val:
        try:
            return max(0.0, float(env_val))
        except ValueError:
            return 0.0
    return 0.0


def _sleep_cooldown(cooldown_ms: float) -> None:
    """Sleep ``cooldown_ms`` milliseconds between timed reps when ``cooldown_ms > 0``."""
    if cooldown_ms > 0.0:
        time.sleep(cooldown_ms / 1000.0)


@dataclass
class AbbaResult:
    """Counter-ordered A-B / B-A silicon benchmark result with Student's t paired contrast."""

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
    p_two_sided: float | None = None
    ci95_low_pct: float | None = None
    ci95_high_pct: float | None = None
    t_stat: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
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
        if self.p_two_sided is not None:
            out["p_two_sided"] = round(self.p_two_sided, 6)
            out["ci95_low_pct"] = round(self.ci95_low_pct or 0.0, 4)
            out["ci95_high_pct"] = round(self.ci95_high_pct or 0.0, 4)
            out["t_stat"] = round(self.t_stat or 0.0, 4)
        return out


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

    p_two_sided: float | None = None
    ci95_low_pct: float | None = None
    ci95_high_pct: float | None = None
    t_stat: float | None = None
    valid_logs = [
        math.log(b / a)
        for a, b in zip(seed_times, cand_times)
        if a > 0.0 and b > 0.0
    ]
    if len(valid_logs) >= 2:
        from sasskit.physics.metrology import analyze_paired_log_contrast

        st = analyze_paired_log_contrast("abba", valid_logs)
        p_two_sided = st.p_two_sided
        ci95_low_pct = st.ci95_low_pct
        ci95_high_pct = st.ci95_high_pct
        t_stat = st.t_stat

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
        p_two_sided=p_two_sided,
        ci95_low_pct=ci95_low_pct,
        ci95_high_pct=ci95_high_pct,
        t_stat=t_stat,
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
        cooldown_ms: float = 0.0,
    ) -> None:
        self.cmd_template = cmd_template
        self.timeout = timeout
        self.device = device
        self.extra_env = dict(env) if env else {}
        self.run_sanitizer = run_sanitizer
        self.dtype = dtype
        self.max_abs_tol = max_abs_tol
        self.max_ulp = max_ulp
        self.cooldown_ms = _resolve_cooldown_ms(cooldown_ms)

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
        cooldown_ms: float | None = None,
    ) -> AbbaResult:
        del warmup_us, l2_flush_mb  # Managed inside external bench command when used
        eff_cooldown_ms = _resolve_cooldown_ms(self.cooldown_ms if cooldown_ms is None else cooldown_ms)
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
                if rep > 0 and eff_cooldown_ms > 0.0:
                    _sleep_cooldown(eff_cooldown_ms)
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


class PersistentSubprocessBenchExecutor(SubprocessBenchExecutor):
    """Persistent JSON-RPC daemon wrapper around ``--bench-cmd``.

    Spawns the benchmark worker ONCE and exchanges newline-delimited JSON-RPC
    messages over ``stdin``/``stdout``, eliminating per-launch Python/CUDA startup
    and HtoD copy overhead across all 30 AB/BA launches and across every candidate
    in a ``sasskit tune`` run (~10x faster Gate 3 certification).

    Wire protocol (one JSON object per line):
    - Request:  ``{"op": "bench", "cubin": "<path>", "kernel": "<name>",
                  "power_mode": "<mode>", "want_output": true|false}``
    - Response: ``{"elapsed_us": <float>, "output_sha256": "<hex>"|null,
                  "output_hex": "<hex>"|null, "output_b64": "<b64>"|null}``
      (``median_us`` / ``time_us`` / ``elapsed_ms`` aliases also accepted;
      ``{"error": "<msg>"}`` raises ``RuntimeError``).
    - Shutdown: ``{"op": "quit"}`` on ``close()``.
    """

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
        cooldown_ms: float = 0.0,
    ) -> None:
        super().__init__(
            cmd_template,
            timeout=timeout,
            device=device,
            env=env,
            run_sanitizer=run_sanitizer,
            dtype=dtype,
            max_abs_tol=max_abs_tol,
            max_ulp=max_ulp,
            cooldown_ms=cooldown_ms,
        )
        self._proc: subprocess.Popen[str] | None = None
        atexit.register(self.close)

    def _build_daemon_cmd(self) -> list[str]:
        if isinstance(self.cmd_template, str):
            raw_tokens = shlex.split(self.cmd_template)
        else:
            raw_tokens = list(self.cmd_template)
        return [
            tok.format(
                cubin="",
                kernel="",
                device=self.device if self.device is not None else 0,
                power_mode="iso-clock",
            )
            for tok in raw_tokens
        ]

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self.close()
        cmd = self._build_daemon_cmd()
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=self._build_env(),
        )
        return self._proc

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass

    def __enter__(self) -> PersistentSubprocessBenchExecutor:
        self._ensure_started()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _rpc_bench(
        self,
        cubin_path: str,
        kernel_name: str,
        power_mode: str,
        *,
        want_output: bool = True,
    ) -> tuple[float, str | None, bytes | None]:
        proc = self._ensure_started()
        assert proc.stdin is not None and proc.stdout is not None
        req = {
            "op": "bench",
            "cubin": cubin_path,
            "kernel": kernel_name,
            "power_mode": power_mode,
            "want_output": bool(want_output),
        }
        try:
            proc.stdin.write(json.dumps(req) + "\n")
            proc.stdin.flush()
        except OSError as exc:
            self.close()
            raise RuntimeError(f"Persistent bench daemon write failed: {exc}") from exc

        ready, _, _ = select.select([proc.stdout], [], [], self.timeout)
        if not ready:
            self.close()
            raise RuntimeError(f"Persistent bench daemon timed out after {self.timeout:.1f}s")

        line = proc.stdout.readline()
        if not line:
            err_txt = ""
            if proc.stderr is not None:
                try:
                    err_txt = proc.stderr.read()
                except OSError:
                    pass
            rc = proc.poll()
            self.close()
            raise RuntimeError(
                f"Persistent bench daemon exited unexpectedly (rc={rc}): {err_txt.strip()}"
            )

        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            return parse_bench_stdout(line)

        if not isinstance(obj, dict):
            raise RuntimeError(f"Persistent bench daemon returned non-object JSON: {line[:200]!r}")
        if obj.get("error"):
            raise RuntimeError(f"Persistent bench daemon error: {obj['error']}")

        elapsed: float | None = None
        for key, scale in (
            ("elapsed_us", 1.0),
            ("median_us", 1.0),
            ("time_us", 1.0),
            ("elapsed_ms", 1000.0),
            ("time_ms", 1000.0),
        ):
            if key in obj and obj[key] is not None:
                elapsed = float(obj[key]) * scale
                break
        if elapsed is None:
            raise RuntimeError(f"Persistent bench daemon response missing timing field: {obj!r}")

        out_bytes: bytes | None = None
        if obj.get("output_b64"):
            out_bytes = base64.b64decode(str(obj["output_b64"]))
        elif obj.get("output_hex"):
            out_bytes = bytes.fromhex(str(obj["output_hex"]))

        out_sha = obj.get("output_sha256")
        if out_sha is None and out_bytes is not None:
            out_sha = sha256_hex(out_bytes)
        return elapsed, str(out_sha).lower() if out_sha else None, out_bytes

    def _invoke(
        self,
        cubin_path: str,
        kernel_name: str,
        power_mode: str,
    ) -> tuple[float, str | None, bytes | None]:
        return self._rpc_bench(cubin_path, kernel_name, power_mode, want_output=True)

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
        cooldown_ms: float | None = None,
    ) -> AbbaResult:
        del warmup_us, l2_flush_mb
        eff_cooldown_ms = _resolve_cooldown_ms(self.cooldown_ms if cooldown_ms is None else cooldown_ms)
        with tempfile.TemporaryDirectory(prefix="sasskit_abba_rpc_") as tmpdir:
            seed_path = str(Path(tmpdir) / "seed.cubin")
            cand_path = str(Path(tmpdir) / "cand.cubin")
            Path(seed_path).write_bytes(seed_cubin)
            Path(cand_path).write_bytes(cand_cubin)

            # Warmup + correctness capture (want_output=True)
            _, seed_sha0, seed_bytes0 = self._rpc_bench(seed_path, kernel_name, power_mode, want_output=True)

            cand_shas: list[str] = []
            cand_bytes_list: list[bytes] = []
            for _ in range(max(1, determinism_runs)):
                _, c_sha, c_bytes = self._rpc_bench(cand_path, kernel_name, power_mode, want_output=True)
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

            # Strict counter-ordered A-B / B-A measurement (want_output=False skips DtoH copy!)
            pairs: list[tuple[float, float]] = []
            for rep in range(reps):
                if rep > 0 and eff_cooldown_ms > 0.0:
                    _sleep_cooldown(eff_cooldown_ms)
                if rep % 2 == 0:
                    t_a, _, _ = self._rpc_bench(seed_path, kernel_name, power_mode, want_output=False)
                    t_b, _, _ = self._rpc_bench(cand_path, kernel_name, power_mode, want_output=False)
                else:
                    t_b, _, _ = self._rpc_bench(cand_path, kernel_name, power_mode, want_output=False)
                    t_a, _, _ = self._rpc_bench(seed_path, kernel_name, power_mode, want_output=False)
                pairs.append((t_a, t_b))

            return evaluate_abba_pairs(
                pairs,
                min_wins=min_wins,
                min_gain_pct=min_gain_pct,
                power_mode=power_mode,
                correctness=correctness,
            )


def run_bench_daemon_loop(
    bench_fn: Callable[[str, str, str, bool], dict[str, Any]],
) -> None:
    """Serve newline-delimited JSON-RPC requests for ``PersistentSubprocessBenchExecutor``.

    ``bench_fn(cubin_path, kernel_name, power_mode, want_output) -> dict`` should return
    at least ``{"elapsed_us": float}`` and optionally ``"output_sha256"`` / ``"output_b64"``.
    """
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            op = req.get("op", "bench")
            if op == "quit":
                sys.stdout.write(json.dumps({"ok": True}) + "\n")
                sys.stdout.flush()
                break
            if op != "bench":
                resp: dict[str, Any] = {"error": f"unsupported op: {op!r}"}
            else:
                resp = bench_fn(
                    str(req["cubin"]),
                    str(req.get("kernel", "")),
                    str(req.get("power_mode", "iso-clock")),
                    bool(req.get("want_output", True)),
                )
        except Exception as exc:
            resp = {"error": f"{type(exc).__name__}: {exc}"}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


class _SoBenchDaemonClient:
    """Line-delimited JSON-RPC client for one isolated single-`.so` CUDA process."""

    def __init__(
        self,
        cmd: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self._timeout_s = float(timeout_s)
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        assert self._proc.stdout is not None
        ready = self._proc.stdout.readline()
        if not ready:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"SO bench daemon failed to start ({cmd}): {err[-400:]}")
        try:
            payload = json.loads(ready)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"SO bench daemon emitted non-JSON ready line: {ready!r}") from exc
        if not payload.get("ready"):
            raise RuntimeError(f"SO bench daemon rejected startup: {payload}")

    def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        resp = self._proc.stdout.readline()
        if not resp:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"SO bench daemon crashed: {err[-400:]}")
        out = json.loads(resp)
        if "error" in out:
            raise RuntimeError(f"SO bench daemon error: {out['error']}")
        return out

    def close(self) -> None:
        try:
            if self._proc.stdin and not self._proc.stdin.closed:
                self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self._proc.stdin.flush()
            self._proc.wait(timeout=3.0)
        except Exception:
            try:
                self._proc.kill()
                self._proc.wait(timeout=2.0)
            except Exception:
                pass


class DualProcessSoBenchExecutor:
    """True isolated dual-process AB/BA executor for compiled CUDA C++ ``.so`` binaries.

    Solves ``libcudart``'s process-global static ``.nv_fatbin`` registration collision when
    ``dlopen``-ing two copies of the same CUDA C++ extension (original vs patched ``.so``)
    inside one Python process. Keeps ``proc_A`` (``orig_so``) persistent while spawning a
    separate ``proc_B`` (patched ``cand_so``) per candidate, ping-ponging strictly in
    counter-ordered A-B / B-A order with ``determinism_runs``× bit-exact SHA-256 verification.

    The daemon command must accept ``{so}`` (or receives the ``.so`` path appended) and speak
    the newline-delimited JSON-RPC protocol served by :func:`run_so_bench_daemon_loop`:
      - startup line: ``{"ready": true}``
      - request ``{"cmd": "hash"}`` -> ``{"sha256": "<hex>"}``
      - request ``{"cmd": "time"}`` -> ``{"us": <float>}``
      - request ``{"cmd": "quit"}`` -> exit 0
    """

    def __init__(
        self,
        *,
        orig_so: Path | str,
        orig_cubin_sha: str,
        daemon_cmd: str | list[str] | tuple[str, ...],
        tmp_dir: Path | str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: float = 120.0,
        cooldown_ms: float = 0.0,
    ) -> None:
        self.orig_so = Path(orig_so)
        self.orig_cubin_sha = orig_cubin_sha.strip().lower()
        self._daemon_cmd = list(daemon_cmd) if isinstance(daemon_cmd, (list, tuple)) else shlex.split(daemon_cmd)
        self._env = dict(env) if env is not None else None
        self._timeout_s = float(timeout_s)
        self.cooldown_ms = _resolve_cooldown_ms(cooldown_ms)
        self._owns_tmp = tmp_dir is None
        self._tmp_dir = (
            Path(tempfile.mkdtemp(prefix="sasskit_dualproc_"))
            if tmp_dir is None
            else Path(tmp_dir)
        )
        self._tmp_dir.mkdir(parents=True, exist_ok=True)
        self._counter = 0
        self._orig_daemon = _SoBenchDaemonClient(
            self._build_cmd(self.orig_so),
            env=self._env,
            timeout_s=self._timeout_s,
        )
        self._ref_sha = str(self._orig_daemon.call({"cmd": "hash"})["sha256"])

    def _build_cmd(self, so_path: Path) -> list[str]:
        replaced = False
        out: list[str] = []
        for tok in self._daemon_cmd:
            if "{so}" in tok:
                out.append(tok.replace("{so}", str(so_path)))
                replaced = True
            else:
                out.append(tok)
        if not replaced:
            out.append(str(so_path))
        return out

    def close(self) -> None:
        self._orig_daemon.close()
        if self._owns_tmp:
            import shutil

            shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def __enter__(self) -> DualProcessSoBenchExecutor:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def run_abba(
        self,
        seed_cubin: bytes,
        cand_cubin: bytes,
        kernel_name: str,
        *,
        reps: int = 15,
        min_wins: int = 13,
        min_gain_pct: float = 1.0,
        power_mode: str = "power-cap",
        warmup_us: float = 250.0,
        l2_flush_mb: int = 128,
        determinism_runs: int = 3,
        cooldown_ms: float | None = None,
    ) -> AbbaResult:
        from sasskit.backend.patcher import patch_binary

        _ = (seed_cubin, kernel_name, warmup_us, l2_flush_mb)
        eff_cooldown_ms = _resolve_cooldown_ms(self.cooldown_ms if cooldown_ms is None else cooldown_ms)
        self._counter += 1
        cand_so = self._tmp_dir / f"{self.orig_so.stem}__cand_{self._counter}.so"
        patch_binary(self.orig_so, {self.orig_cubin_sha: cand_cubin}, cand_so)

        cand_daemon = _SoBenchDaemonClient(
            self._build_cmd(cand_so),
            env=self._env,
            timeout_s=self._timeout_s,
        )
        try:
            cand_shas = [
                str(cand_daemon.call({"cmd": "hash"})["sha256"])
                for _ in range(max(1, int(determinism_runs)))
            ]
            bit_exact = all(s == self._ref_sha for s in cand_shas)
            det_ok = len(set(cand_shas)) == 1
            corr = CorrectnessResult(
                ok=(bit_exact and det_ok),
                bit_exact=bit_exact,
                max_abs_err=0.0 if bit_exact else float("inf"),
                max_ulp_err=0 if bit_exact else 999999,
                deterministic_runs=len(cand_shas),
                sha256_digests=cand_shas,
                detail=(
                    f"bit-exact {len(cand_shas)}x SHA-256 match"
                    if (bit_exact and det_ok)
                    else f"MISMATCH ref={self._ref_sha[:12]} cand={cand_shas[0][:12]}"
                ),
            )
            if not corr.ok:
                return evaluate_abba_pairs(
                    [],
                    min_wins=min_wins,
                    min_gain_pct=min_gain_pct,
                    power_mode=power_mode,
                    correctness=corr,
                )

            # Warmup pair + strictly counter-ordered AB/BA across separate OS processes
            self._orig_daemon.call({"cmd": "time"})
            cand_daemon.call({"cmd": "time"})
            pairs: list[tuple[float, float]] = []
            for rep in range(int(reps)):
                if rep > 0 and eff_cooldown_ms > 0.0:
                    _sleep_cooldown(eff_cooldown_ms)
                if rep % 2 == 0:
                    a_us = float(self._orig_daemon.call({"cmd": "time"})["us"])
                    b_us = float(cand_daemon.call({"cmd": "time"})["us"])
                else:
                    b_us = float(cand_daemon.call({"cmd": "time"})["us"])
                    a_us = float(self._orig_daemon.call({"cmd": "time"})["us"])
                pairs.append((a_us, b_us))

            return evaluate_abba_pairs(
                pairs,
                min_wins=min_wins,
                min_gain_pct=min_gain_pct,
                power_mode=power_mode,
                correctness=corr,
            )
        finally:
            cand_daemon.close()
            try:
                cand_so.unlink(missing_ok=True)
            except Exception:
                pass


def run_so_bench_daemon_loop(
    *,
    hash_fn: Callable[[], str],
    time_fn: Callable[[], float],
) -> None:
    """Serve newline-delimited JSON-RPC requests for :class:`DualProcessSoBenchExecutor`."""
    sys.stdout.write(json.dumps({"ready": True}) + "\n")
    sys.stdout.flush()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "quit":
                break
            elif cmd == "hash":
                resp: dict[str, Any] = {"sha256": str(hash_fn())}
            elif cmd == "time":
                resp = {"us": float(time_fn())}
            else:
                resp = {"error": f"unsupported cmd: {cmd!r}"}
        except Exception as exc:
            resp = {"error": f"{type(exc).__name__}: {exc}"}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


# ─────────────────────── Native ctypes CUDA Driver API Harness ───────────────────────


@dataclass(frozen=True)
class KernelArg:
    """Typed kernel launch argument specification for ``CudaDriverBenchExecutor``."""

    kind: str  # "output" | "input" | "inout" | "u32" | "i32" | "u64" | "i64" | "f32"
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
    def inout(cls, data: bytes, *, dtype: str = "u32") -> KernelArg:
        return cls(kind="inout", nbytes=len(data), data=data, dtype=dtype)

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
    def scalar_i64(cls, value: int) -> KernelArg:
        return cls(kind="i64", value=int(value))

    @classmethod
    def scalar_f32(cls, value: float) -> KernelArg:
        return cls(kind="f32", value=float(value))


@dataclass(frozen=True)
class TritonParamSpec:
    """Parsed parameter from a Triton ``.ttir`` kernel signature."""

    name: str
    ttir_type: str  # e.g. "!tt.ptr<bf16>", "i32", "i64", "f32"
    is_ptr: bool
    elem_dtype: str  # "bf16", "f16", "f32", "f64", "i32", "i64", "u8", "i8"
    role: str  # "input" | "output" | "inout" | "scalar"


@dataclass(frozen=True)
class TritonKernelSpec:
    """Launch metadata and typed parameter layout loaded from Triton ``.json`` + ``.ttir``."""

    kernel_name: str
    num_warps: int
    block: tuple[int, int, int]
    grid: tuple[int, int, int]
    shared_mem_bytes: int
    global_scratch_size: int
    profile_scratch_size: int
    params: tuple[TritonParamSpec, ...]
    trailing_scratch_ptrs: int
    xblock: int
    r0_block: int | None
    arg_specs: tuple[KernelArg, ...]


_TRITON_DTYPE_BYTES: dict[str, int] = {
    "i1": 1,
    "i8": 1,
    "u8": 1,
    "i16": 2,
    "u16": 2,
    "f16": 2,
    "bf16": 2,
    "i32": 4,
    "u32": 4,
    "f32": 4,
    "i64": 8,
    "u64": 8,
    "f64": 8,
}


def _dtype_for_verify(elem_dtype: str) -> str:
    if elem_dtype in ("f32", "f64"):
        return elem_dtype
    if elem_dtype == "f16":
        return "u16"
    if elem_dtype == "bf16":
        return "u16"
    if elem_dtype in ("i32", "u32"):
        return "u32"
    if elem_dtype in ("i64", "u64"):
        return "u64"
    return "u8"


def _make_deterministic_buffer(
    elem_dtype: str,
    nbytes: int,
    *,
    param_name: str = "",
    seed: int = 0,
    max_index: int = 64,
) -> bytes:
    """Fast pure-Python deterministic non-NaN buffer generator (zero numpy dependency)."""
    nbytes = max(16, int(nbytes))
    lname = param_name.lower()

    # Special monotonic cumulative offsets (e.g. cu_num_draft_tokens_ptr, query_start_loc_ptr)
    if elem_dtype in ("i32", "u32") and ("cu_num" in lname or "start_loc" in lname):
        n_elem = nbytes // 4
        return struct.pack(f"<{n_elem}i", *(i + 1 for i in range(n_elem)))

    # Build a 4096-byte deterministic tile and repeat to target size (~5 ms for 64 MiB!)
    tile_bytes = min(nbytes, 4096)
    state = (0x9E3779B97F4A7C15 ^ (seed * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF

    def _next_u32() -> int:
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return (state >> 32) & 0xFFFFFFFF

    buf = bytearray()
    if elem_dtype == "f32":
        cnt = max(1, tile_bytes // 4)
        for _ in range(cnt):
            # Safe positive/negative floats in [0.05, 0.95] (zero NaN/Inf, safe for rsqrt/log/probs)
            v = 0.05 + (_next_u32() / 4294967296.0) * 0.90
            buf.extend(struct.pack("<f", v))
    elif elem_dtype == "bf16":
        cnt = max(1, tile_bytes // 2)
        for _ in range(cnt):
            v = 0.05 + (_next_u32() / 4294967296.0) * 0.90
            u32 = struct.unpack("<I", struct.pack("<f", v))[0]
            buf.extend(struct.pack("<H", (u32 >> 16) & 0xFFFF))
    elif elem_dtype == "f16":
        cnt = max(1, tile_bytes // 2)
        for _ in range(cnt):
            # IEEE FP16 values in ~[0.125, 0.99] (exponent 12..14 -> 0x3000..0x3BFF)
            h = 0x3000 + (_next_u32() % 0x0C00)
            buf.extend(struct.pack("<H", h))
    elif elem_dtype == "f64":
        cnt = max(1, tile_bytes // 8)
        for _ in range(cnt):
            v = 0.05 + (_next_u32() / 4294967296.0) * 0.90
            buf.extend(struct.pack("<d", v))
    elif elem_dtype in ("i64", "u64"):
        cnt = max(1, tile_bytes // 8)
        lim = max(1, int(max_index))
        for _ in range(cnt):
            buf.extend(struct.pack("<q", _next_u32() % lim))
    elif elem_dtype in ("i32", "u32"):
        cnt = max(1, tile_bytes // 4)
        lim = max(1, int(max_index))
        for _ in range(cnt):
            buf.extend(struct.pack("<i", _next_u32() % lim))
    elif elem_dtype in ("i16", "u16"):
        cnt = max(1, tile_bytes // 2)
        for _ in range(cnt):
            buf.extend(struct.pack("<H", _next_u32() % 64))
    else:
        for _ in range(tile_bytes):
            buf.append((_next_u32() % 63) + 1)

    tile = bytes(buf)
    reps = (nbytes + len(tile) - 1) // len(tile)
    return (tile * reps)[:nbytes]


def _split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    depth_paren = 0
    depth_brace = 0
    depth_angle = 0
    for ch in text:
        if ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren = max(0, depth_paren - 1)
        elif ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace = max(0, depth_brace - 1)
        elif ch == "<":
            depth_angle += 1
        elif ch == ">":
            depth_angle = max(0, depth_angle - 1)
        elif ch == "," and depth_paren == 0 and depth_brace == 0 and depth_angle == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_ttir_params(ttir_text: str) -> tuple[str, list[TritonParamSpec], int, int | None]:
    """Parse ``tt.func public @<name>(...)`` parameters and block sizes from ``.ttir``."""
    m = re.search(r"tt\.func\s+public\s+@([^\s(]+)\(", ttir_text)
    if not m:
        raise ValueError("Could not find `tt.func public @...(` in Triton .ttir")
    kname = m.group(1)
    # Match balanced closing ')' of the argument list
    pos = m.end()
    depth = 1
    while pos < len(ttir_text) and depth > 0:
        ch = ttir_text[pos]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        pos += 1
    sig_str = ttir_text[m.end() : pos - 1]
    raw_params = _split_top_level_commas(sig_str)

    # Trace which SSA pointer params flow into tt.store / tt.atomic_*
    # Build direct SSA parent map: %dst = ... %src ...
    ssa_deps: dict[str, set[str]] = {}
    stored_vals: set[str] = set()
    loaded_vals: set[str] = set()
    for line in ttir_text.splitlines():
        ls = line.strip()
        m_st = re.search(r"tt\.(?:store|atomic_\w+)\s+(%\w+)", ls)
        if m_st:
            stored_vals.add(m_st.group(1))
        m_ld = re.search(r"tt\.load\s+(%\w+)", ls)
        if m_ld:
            loaded_vals.add(m_ld.group(1))
        m_def = re.match(r"(%\w+)\s*=\s*(.+)", ls)
        if m_def:
            lhs = m_def.group(1)
            rhs_refs = set(re.findall(r"%\w+", m_def.group(2)))
            ssa_deps[lhs] = rhs_refs

    def _trace_roots(seeds: set[str]) -> set[str]:
        visited: set[str] = set()
        stack = list(seeds)
        while stack:
            v = stack.pop()
            if v in visited:
                continue
            visited.add(v)
            for parent in ssa_deps.get(v, ()):
                if parent not in visited:
                    stack.append(parent)
        return visited

    store_roots = _trace_roots(stored_vals)
    load_roots = _trace_roots(loaded_vals)

    params: list[TritonParamSpec] = []
    for item in raw_params:
        pm = re.match(r"%(\w+)\s*:\s*(!tt\.ptr<([^>]+)>|[ifu]\d+)", item)
        if not pm:
            continue
        pname = pm.group(1)
        ptype = pm.group(2)
        ptr_elem = pm.group(3)
        is_ptr = ptr_elem is not None
        elem_dtype = ptr_elem if ptr_elem is not None else ptype
        if not is_ptr:
            role = "scalar"
        else:
            lname = pname.lower()
            ssa_sym = f"%{pname}"
            is_stored = ssa_sym in store_roots
            is_loaded = ssa_sym in load_roots
            if lname.startswith("in_out_ptr") or (is_stored and is_loaded):
                role = "inout"
            elif (
                lname.startswith("out_ptr")
                or "output" in lname
                or "slot_mapping" in lname
                or is_stored
            ):
                role = "output"
            else:
                role = "input"
        params.append(
            TritonParamSpec(
                name=pname,
                ttir_type=ptype,
                is_ptr=is_ptr,
                elem_dtype=elem_dtype,
                role=role,
            )
        )

    # Infer XBLOCK / R0_BLOCK from tt.make_range {end = N : i32, start = 0 : i32}
    ranges = [
        int(x)
        for x in re.findall(r"tt\.make_range\s*\{[^}]*end\s*=\s*(\d+)\s*:\s*i32", ttir_text)
    ]
    xblock = ranges[0] if ranges else 256
    r0_block = max(ranges[1:]) if len(ranges) >= 2 else None
    return kname, params, xblock, r0_block


def load_triton_kernel_spec(
    cubin_path: str | Path,
    *,
    xnumel: int | None = None,
    r0_numel: int | None = None,
    scalar_overrides: dict[str, int | float] | None = None,
    buffer_bytes: int | None = None,
    target_footprint_mb: float = 64.0,
    grid: tuple[int, int, int] | None = None,
) -> TritonKernelSpec:
    """Load kernel launch parameters and typed I/O specs from Triton companion ``.json`` + ``.ttir``.

    Supports Triton 3.x cubins from ``~/.triton/cache`` and ``~/.cache/vllm/triton``.
    Automatically appends Triton's trailing ``global_scratch`` and ``profile_scratch`` pointer
    arguments when the cubin's ELF ``.nv.info`` parameter count exceeds ``len(ttir_params)``.
    """
    cpath = Path(cubin_path)
    json_path = cpath.with_suffix(".json")
    ttir_path = cpath.with_suffix(".ttir")
    if not json_path.is_file():
        raise FileNotFoundError(f"Missing companion Triton metadata JSON: {json_path}")
    if not ttir_path.is_file():
        raise FileNotFoundError(f"Missing companion Triton IR file: {ttir_path}")

    meta = json.loads(json_path.read_text(encoding="utf-8"))
    ttir_text = ttir_path.read_text(encoding="utf-8")

    kname_ttir, params, xblock, r0_block = _parse_ttir_params(ttir_text)
    kernel_name = str(meta.get("name") or kname_ttir)
    num_warps = int(meta.get("num_warps") or 4)
    warp_size = int(meta.get("warp_size") or 32)
    shared_mem_bytes = int(meta.get("shared") or 0)
    global_scratch = int(meta.get("global_scratch_size") or 0)
    profile_scratch = int(meta.get("profile_scratch_size") or 0)
    block = (num_warps * warp_size, 1, 1)

    # Check how many trailing scratch pointers Triton's ELF actually expects (usually 2 in Triton 3.x)
    trailing_scratch = 2
    try:
        import cubit as _cubit  # optional fast ELF param-count verification

        dis = _cubit.disassemble_frozen(cpath.read_bytes())
        sass_txt = dis.get(kernel_name) or next(iter(dis.values()), "")
        elf_nparams = sum(1 for ln in sass_txt.splitlines() if ln.strip().startswith(".param "))
        if elf_nparams >= len(params):
            trailing_scratch = elf_nparams - len(params)
    except Exception:
        pass

    overrides = dict(scalar_overrides or {})
    ptr_params = [p for p in params if p.is_ptr]
    n_ptrs = max(1, len(ptr_params))
    max_elem_bytes = max((_TRITON_DTYPE_BYTES.get(p.elem_dtype, 4) for p in ptr_params), default=4)

    # Detect reduction / strided kernels from param names, kernel name, and compile-time .ttir constants
    has_r0 = any(p.name.lower() == "r0_numel" for p in params)
    has_multi_xnumel = sum(1 for p in params if p.name.lower().startswith("xnumel")) >= 2
    is_reduction = has_r0 or "red_fused" in kernel_name.lower() or (r0_block is not None and r0_block >= 128)
    ttir_consts = [
        int(x)
        for x in re.findall(r"arith\.constant\s+(\d+)\s*:\s*i32", ttir_text)
        if 256 <= int(x) <= 262144
    ]
    inferred_inner = max(
        [r0_block or 0] + ([max(ttir_consts)] if (is_reduction and ttir_consts) else [])
    )
    eff_r0 = int(
        overrides.get(
            "r0_numel",
            r0_numel if r0_numel is not None else (inferred_inner if inferred_inner >= 256 else 4096),
        )
    )

    # Cap per-tensor buffer size generously while keeping total VRAM footprint bounded (~512 MiB)
    if buffer_bytes is not None:
        default_buf_bytes = max(4096, int(buffer_bytes))
    else:
        per_tensor_cap = min(64 * 1024 * 1024, max(8 * 1024 * 1024, (512 * 1024 * 1024) // n_ptrs))
        target_per_tensor = int((target_footprint_mb * 1024 * 1024) // n_ptrs)
        default_buf_bytes = min(per_tensor_cap, max(8 * 1024 * 1024, target_per_tensor))

    # Determine realistic, strictly in-bounds workload dimensions (with >= 4x safety margin against slicing/striding)
    if xnumel is not None:
        eff_x = int(xnumel)
    elif is_reduction or has_multi_xnumel:
        row_stride_bytes = max(1, max(eff_r0, 1024) * max(max_elem_bytes, 2) * 2)
        eff_x = max(64, min(8192, default_buf_bytes // row_stride_bytes))
    else:
        eff_x = max(65536, min(8 * 1024 * 1024, default_buf_bytes // max(4, max_elem_bytes * 4)))

    # Build scalar defaults for common vLLM / TorchInductor / Triton names
    def _default_scalar(p: TritonParamSpec) -> int | float:
        if p.name in overrides:
            return overrides[p.name]
        ln = p.name.lower()
        if ln == "r0_numel":
            return eff_r0
        if ln.startswith("xnumel"):
            return eff_x
        if ln == "vocab_size":
            return 32768
        if ln == "batch_size":
            return 1024
        if ln == "logits_stride_0":
            return 32768
        if ln in ("num_tokens", "max_num_tokens"):
            return 4096
        if ln == "block_table_stride":
            return 64
        if ln == "block_size":
            return 16
        if ln.startswith("ks"):
            # TorchInductor symbolic size/stride: safe positive multiple of 16
            return 1024
        if "stride" in ln:
            return 1024
        return 1024

    # Safe upper bound for integer index buffers (keeps gather/index_select strictly in-bounds)
    safe_max_index = max(16, min(1024, default_buf_bytes // 1024))

    arg_specs: list[KernelArg] = []
    for idx, p in enumerate(params):
        if p.is_ptr:
            v_dtype = _dtype_for_verify(p.elem_dtype)
            if p.role == "output":
                arg_specs.append(KernelArg.output(default_buf_bytes, dtype=v_dtype))
            elif p.role == "inout":
                init = _make_deterministic_buffer(
                    p.elem_dtype,
                    default_buf_bytes,
                    param_name=p.name,
                    seed=idx + 1,
                    max_index=safe_max_index,
                )
                arg_specs.append(KernelArg.inout(init, dtype=v_dtype))
            else:
                init = _make_deterministic_buffer(
                    p.elem_dtype,
                    default_buf_bytes,
                    param_name=p.name,
                    seed=idx + 1,
                    max_index=safe_max_index,
                )
                arg_specs.append(KernelArg.input(init))
        else:
            val = _default_scalar(p)
            if p.elem_dtype == "f32":
                arg_specs.append(KernelArg.scalar_f32(float(val)))
            elif p.elem_dtype == "i64":
                arg_specs.append(KernelArg.scalar_i64(int(val)))
            elif p.elem_dtype == "u64":
                arg_specs.append(KernelArg.scalar_u64(int(val)))
            elif p.elem_dtype == "u32":
                arg_specs.append(KernelArg.scalar_u32(int(val)))
            else:
                arg_specs.append(KernelArg.scalar_i32(int(val)))

    # Append trailing Triton 3.x scratch pointers (global_scratch, profile_scratch)
    for s_idx in range(trailing_scratch):
        sz = global_scratch if s_idx == 0 else (profile_scratch if s_idx == 1 else 0)
        if sz > 0:
            arg_specs.append(KernelArg.input(b"\x00" * sz))
        else:
            arg_specs.append(KernelArg.scalar_u64(0))

    if grid is not None:
        eff_grid = grid
    elif has_r0:
        eff_grid = (eff_x, 1, 1)
    elif any(p.name.lower() == "batch_size" for p in params):
        bs = int(_default_scalar(next(p for p in params if p.name.lower() == "batch_size")))
        eff_grid = (bs, 1, 1)
    elif any(p.name.lower() == "vocab_size" for p in params):
        eff_grid = (2048, 1, 1)
    elif is_reduction or has_multi_xnumel:
        eff_grid = (max(1, (eff_x + xblock - 1) // max(1, xblock)), 1, 1)
    else:
        eff_grid = (max(1, (eff_x + xblock - 1) // max(1, xblock)), 1, 1)

    return TritonKernelSpec(
        kernel_name=kernel_name,
        num_warps=num_warps,
        block=block,
        grid=eff_grid,
        shared_mem_bytes=shared_mem_bytes,
        global_scratch_size=global_scratch,
        profile_scratch_size=profile_scratch,
        params=tuple(params),
        trailing_scratch_ptrs=trailing_scratch,
        xblock=xblock,
        r0_block=r0_block,
        arg_specs=tuple(arg_specs),
    )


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


def _query_gpu_compute_pids(phys_device: int) -> list[int]:
    """Return PIDs of foreign compute processes running on ``phys_device`` without touching CUDA."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        proc = subprocess.run(
            [
                smi,
                f"-i={phys_device}",
                "--query-compute-apps=pid",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode != 0:
            return []
        my_pid = os.getpid()
        pids: list[int] = []
        for ln in proc.stdout.splitlines():
            s = ln.strip()
            if s.isdigit():
                pid = int(s)
                if pid != my_pid:
                    pids.append(pid)
        return pids
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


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

        self.cuFuncSetAttribute = getattr(self.lib, "cuFuncSetAttribute", None)
        if self.cuFuncSetAttribute is not None:
            self.cuFuncSetAttribute.argtypes = [c_void_p, c_int, c_int]
            self.cuFuncSetAttribute.restype = c_int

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
      refuses any physical GPU hosting foreign compute processes or busy GPU 5 unless
      explicitly overridden).
    - Persistent CUDA context + device buffer reuse across candidates in a tune run
      (``persistent_context=True`` default) — eliminates repeated context setup and
      HtoD input uploads across Gate 3 evaluations (~10x faster multi-candidate sweeps).
    - Built-in Triton ``.json`` + ``.ttir`` loader (``CudaDriverBenchExecutor.from_triton_cubin``).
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
        persistent_context: bool = True,
        cooldown_ms: float = 0.0,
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
        self.persistent_context = bool(persistent_context)
        self.cooldown_ms = _resolve_cooldown_ms(cooldown_ms)
        self._api: _CudaDriverAPI | None = None
        # Persistent CUDA session state (allocated lazily once when persistent_context=True)
        self._ctx: ctypes.c_void_p | None = None
        self._ev_start: ctypes.c_void_p | None = None
        self._ev_stop: ctypes.c_void_p | None = None
        self._dev_ptrs: list[int] = []
        self._output_bufs: list[tuple[int, int, str]] = []
        self._inout_bufs: list[tuple[int, bytes, str]] = []
        self._storage: list[Any] = []
        self._params_arr: Any = None
        self._flush_ptr: int = 0
        self._flush_alloc_bytes: int = 0
        self._flush_passes: int = 0
        self._flush_target_mb: int = -1
        self._cached_seed_sha: str | None = None
        self._cached_seed_mod: ctypes.c_void_p | None = None
        self._cached_seed_fn: ctypes.c_void_p | None = None
        self._cached_seed_kname: str | None = None
        self._cached_seed_outs: list[bytes] | None = None
        if self.persistent_context:
            atexit.register(self.close)

    @classmethod
    def from_triton_cubin(
        cls,
        cubin_path: str | Path,
        *,
        device: int = 0,
        xnumel: int | None = None,
        r0_numel: int | None = None,
        scalar_overrides: dict[str, int | float] | None = None,
        buffer_bytes: int | None = None,
        target_footprint_mb: float = 64.0,
        grid: tuple[int, int, int] | None = None,
        launches_per_rep: int = 1,
        max_abs_tol: float = 0.0,
        max_ulp: int = 0,
        allow_busy_device: bool = False,
        persistent_context: bool = True,
        cooldown_ms: float = 0.0,
    ) -> CudaDriverBenchExecutor:
        """Construct a ready-to-run executor from a Triton ``.cubin`` and companion ``.json``/``.ttir``."""
        spec = load_triton_kernel_spec(
            cubin_path,
            xnumel=xnumel,
            r0_numel=r0_numel,
            scalar_overrides=scalar_overrides,
            buffer_bytes=buffer_bytes,
            target_footprint_mb=target_footprint_mb,
            grid=grid,
        )
        ex = cls(
            device=device,
            grid=spec.grid,
            block=spec.block,
            shared_mem_bytes=spec.shared_mem_bytes,
            arg_specs=list(spec.arg_specs),
            max_abs_tol=max_abs_tol,
            max_ulp=max_ulp,
            launches_per_rep=launches_per_rep,
            allow_busy_device=allow_busy_device,
            persistent_context=persistent_context,
            cooldown_ms=cooldown_ms,
        )
        ex.triton_spec = spec  # type: ignore[attr-defined]
        return ex

    def _get_api(self) -> _CudaDriverAPI:
        if self._api is None:
            self._api = _CudaDriverAPI()
        return self._api

    def _guard_device_safety(self) -> None:
        phys = _resolve_physical_device(self.device)
        if phys is None or self.allow_busy_device:
            return
        foreign_pids = _query_gpu_compute_pids(phys)
        if foreign_pids:
            raise RuntimeError(
                f"GPU safety guard: refusing to run on physical device {phys} "
                f"with foreign compute processes {foreign_pids}. Pin to an idle GPU via CUDA_VISIBLE_DEVICES."
            )
        if phys == 5 and self._ctx is None:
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
        list[tuple[int, bytes, str]],  # inout buffers: (dev_ptr, initial_bytes, dtype)
        list[Any],  # ctypes storage objects (keep alive)
        Any,  # (c_void_p * N) kernelParams array
    ]:
        dev_ptrs: list[int] = []
        output_bufs: list[tuple[int, int, str]] = []
        inout_bufs: list[tuple[int, bytes, str]] = []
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
            elif spec.kind == "inout":
                raw = bytes(spec.data)
                nbytes = max(4, len(raw))
                dptr = ctypes.c_uint64(0)
                api.check(api.cuMemAlloc(ctypes.byref(dptr), nbytes), "cuMemAlloc(inout)")
                dev_ptrs.append(dptr.value)
                if raw:
                    hbuf = ctypes.create_string_buffer(raw, len(raw))
                    api.check(api.cuMemcpyHtoD(dptr.value, hbuf, len(raw)), "cuMemcpyHtoD(inout)")
                output_bufs.append((dptr.value, nbytes, spec.dtype))
                inout_bufs.append((dptr.value, raw, spec.dtype))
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
            elif spec.kind == "i64":
                v = ctypes.c_int64(int(spec.value))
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
        return dev_ptrs, output_bufs, inout_bufs, storage, params_arr

    def _configure_smem(self, api: _CudaDriverAPI, fn: ctypes.c_void_p) -> None:
        if self.shared_mem_bytes > 48 * 1024 and api.cuFuncSetAttribute is not None:
            # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
            api.check(
                api.cuFuncSetAttribute(fn, 8, int(self.shared_mem_bytes)),
                "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
            )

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

    def _reset_outputs(
        self,
        api: _CudaDriverAPI,
        output_bufs: list[tuple[int, int, str]],
        inout_bufs: list[tuple[int, bytes, str]],
    ) -> None:
        inout_map = {dptr: raw for dptr, raw, _ in inout_bufs}
        for dptr, nbytes, _dtype in output_bufs:
            if dptr in inout_map:
                raw = inout_map[dptr]
                if raw:
                    hbuf = ctypes.create_string_buffer(raw, len(raw))
                    api.check(api.cuMemcpyHtoD(dptr, hbuf, len(raw)), "cuMemcpyHtoD(reset_inout)")
            else:
                api.check(api.cuMemsetD8(dptr, 0, nbytes), "cuMemsetD8(zero_output)")
        api.check(api.cuCtxSynchronize(), "cuCtxSynchronize(reset_outputs)")

    def _read_outputs(self, api: _CudaDriverAPI, output_bufs: list[tuple[int, int, str]]) -> list[bytes]:
        out: list[bytes] = []
        for dptr, nbytes, _dtype in output_bufs:
            hbuf = ctypes.create_string_buffer(nbytes)
            api.check(api.cuMemcpyDtoH(hbuf, dptr, nbytes), "cuMemcpyDtoH")
            out.append(hbuf.raw)
        return out

    def _ensure_l2_flush(self, api: _CudaDriverAPI, l2_flush_mb: int) -> tuple[int, int, int]:
        target_mb = max(0, int(l2_flush_mb))
        if self._flush_target_mb == target_mb:
            return self._flush_ptr, self._flush_alloc_bytes, self._flush_passes
        if self._flush_ptr:
            api.cuMemFree(self._flush_ptr)
            self._flush_ptr = 0
            self._flush_alloc_bytes = 0
            self._flush_passes = 0
        target_flush_bytes = target_mb * 1024 * 1024
        if target_flush_bytes > 0:
            free_mem = ctypes.c_size_t(0)
            total_mem = ctypes.c_size_t(0)
            api.check(api.cuMemGetInfo(ctypes.byref(free_mem), ctypes.byref(total_mem)), "cuMemGetInfo")
            headroom = 32 * 1024 * 1024
            avail = (
                max(4 * 1024 * 1024, int(free_mem.value) - headroom)
                if free_mem.value > 8 * 1024 * 1024
                else int(free_mem.value // 2)
            )
            alloc_bytes = (min(target_flush_bytes, avail) // 4) * 4
            if alloc_bytes >= 4096:
                fptr = ctypes.c_uint64(0)
                api.check(api.cuMemAlloc(ctypes.byref(fptr), alloc_bytes), "cuMemAlloc(l2_flush)")
                self._flush_ptr = int(fptr.value)
                self._flush_alloc_bytes = alloc_bytes
                self._flush_passes = max(1, math.ceil(target_flush_bytes / alloc_bytes))
        self._flush_target_mb = target_mb
        return self._flush_ptr, self._flush_alloc_bytes, self._flush_passes

    def _ensure_session(self, api: _CudaDriverAPI) -> None:
        if self._ctx is not None:
            api.check(api.cuCtxSetCurrent(self._ctx), "cuCtxSetCurrent")
            return
        api.check(api.cuInit(0), "cuInit")
        dev = ctypes.c_int(0)
        api.check(api.cuDeviceGet(ctypes.byref(dev), self.device), f"cuDeviceGet({self.device})")
        ctx = ctypes.c_void_p()
        api.check(api.cuCtxCreate(ctypes.byref(ctx), 0, dev.value), "cuCtxCreate")
        self._ctx = ctx
        ev_start = ctypes.c_void_p()
        ev_stop = ctypes.c_void_p()
        api.check(api.cuEventCreate(ctypes.byref(ev_start), 0), "cuEventCreate(start)")
        api.check(api.cuEventCreate(ctypes.byref(ev_stop), 0), "cuEventCreate(stop)")
        self._ev_start = ev_start
        self._ev_stop = ev_stop
        (
            self._dev_ptrs,
            self._output_bufs,
            self._inout_bufs,
            self._storage,
            self._params_arr,
        ) = self._prepare_args(api)

    def close(self) -> None:
        api = self._api
        if api is None or self._ctx is None:
            return
        try:
            api.cuCtxSetCurrent(self._ctx)
        except Exception:
            pass
        try:
            if self._cached_seed_mod is not None and self._cached_seed_mod.value:
                api.cuModuleUnload(self._cached_seed_mod)
            self._cached_seed_mod = None
            self._cached_seed_fn = None
            self._cached_seed_sha = None
            self._cached_seed_kname = None
            self._cached_seed_outs = None
            if self._flush_ptr:
                api.cuMemFree(self._flush_ptr)
                self._flush_ptr = 0
                self._flush_alloc_bytes = 0
                self._flush_passes = 0
                self._flush_target_mb = -1
            for ptr in self._dev_ptrs:
                if ptr:
                    api.cuMemFree(ptr)
            self._dev_ptrs = []
            self._output_bufs = []
            self._inout_bufs = []
            self._storage = []
            self._params_arr = None
            if self._ev_start is not None and self._ev_start.value:
                api.cuEventDestroy(self._ev_start)
            self._ev_start = None
            if self._ev_stop is not None and self._ev_stop.value:
                api.cuEventDestroy(self._ev_stop)
            self._ev_stop = None
            if self._ctx is not None and self._ctx.value:
                api.cuCtxDestroy(self._ctx)
            self._ctx = None
        except Exception:
            self._ctx = None

    def __enter__(self) -> CudaDriverBenchExecutor:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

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
        cooldown_ms: float | None = None,
    ) -> AbbaResult:
        eff_cooldown_ms = _resolve_cooldown_ms(self.cooldown_ms if cooldown_ms is None else cooldown_ms)
        self._guard_device_safety()
        api = self._get_api()
        self._ensure_session(api)
        assert self._ev_start is not None and self._ev_stop is not None

        mod_cand = ctypes.c_void_p()
        try:
            kname_b = kernel_name.encode("utf-8")
            seed_sha = sha256_hex(seed_cubin)

            # Reuse loaded seed module + reference output across candidates in persistent mode!
            if (
                self._cached_seed_mod is None
                or self._cached_seed_sha != seed_sha
                or self._cached_seed_kname != kernel_name
            ):
                if self._cached_seed_mod is not None and self._cached_seed_mod.value:
                    api.cuModuleUnload(self._cached_seed_mod)
                mod_seed = ctypes.c_void_p()
                seed_buf = ctypes.create_string_buffer(seed_cubin, len(seed_cubin))
                api.check(api.cuModuleLoadData(ctypes.byref(mod_seed), seed_buf), "cuModuleLoadData(seed)")
                fn_seed = ctypes.c_void_p()
                api.check(api.cuModuleGetFunction(ctypes.byref(fn_seed), mod_seed, kname_b), "cuModuleGetFunction(seed)")
                self._configure_smem(api, fn_seed)
                self._cached_seed_mod = mod_seed
                self._cached_seed_fn = fn_seed
                self._cached_seed_sha = seed_sha
                self._cached_seed_kname = kernel_name
                self._cached_seed_outs = None

            assert self._cached_seed_fn is not None
            fn_seed = self._cached_seed_fn

            cand_buf = ctypes.create_string_buffer(cand_cubin, len(cand_cubin))
            api.check(api.cuModuleLoadData(ctypes.byref(mod_cand), cand_buf), "cuModuleLoadData(cand)")
            fn_cand = ctypes.c_void_p()
            api.check(api.cuModuleGetFunction(ctypes.byref(fn_cand), mod_cand, kname_b), "cuModuleGetFunction(cand)")
            self._configure_smem(api, fn_cand)

            flush_ptr, flush_alloc_bytes, flush_passes = self._ensure_l2_flush(api, l2_flush_mb)

            def flush_l2(seed_val: int) -> None:
                if flush_ptr and flush_alloc_bytes > 0:
                    n_u32 = flush_alloc_bytes // 4
                    for p_idx in range(flush_passes):
                        pat = (0xA5A50000 ^ ((seed_val * 31 + p_idx) & 0xFFFF)) & 0xFFFFFFFF
                        api.check(api.cuMemsetD32(flush_ptr, pat, n_u32), "cuMemsetD32(l2_flush)")
                    api.check(api.cuCtxSynchronize(), "cuCtxSynchronize(l2_flush)")

            # 1. Correctness + 3x determinism verification (before AB/BA timing)
            correctness: CorrectnessResult | None = None
            if self._output_bufs:
                if self._cached_seed_outs is None:
                    self._reset_outputs(api, self._output_bufs, self._inout_bufs)
                    self._launch(api, fn_seed, self._params_arr)
                    api.check(api.cuCtxSynchronize(), "cuCtxSynchronize(seed_correctness)")
                    self._cached_seed_outs = self._read_outputs(api, self._output_bufs)
                seed_outs = self._cached_seed_outs

                cand_runs: list[list[bytes]] = []
                n_det = max(1, int(determinism_runs))
                for _ in range(n_det):
                    self._reset_outputs(api, self._output_bufs, self._inout_bufs)
                    self._launch(api, fn_cand, self._params_arr)
                    api.check(api.cuCtxSynchronize(), "cuCtxSynchronize(cand_correctness)")
                    cand_runs.append(self._read_outputs(api, self._output_bufs))

                joined_runs = [b"".join(run) for run in cand_runs]
                det_res = verify_determinism(joined_runs, min_runs=n_det)

                buf_ok = True
                buf_bit_exact = True
                worst_abs = 0.0
                worst_ulp = 0
                buf_details: list[str] = []
                for idx, ((_, _, buf_dtype), s_buf) in enumerate(zip(self._output_bufs, seed_outs)):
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
                dt_a = self._time_launch_us(api, fn_seed, self._params_arr, self._ev_start, self._ev_stop)
                dt_b = self._time_launch_us(api, fn_cand, self._params_arr, self._ev_start, self._ev_stop)
                warmed_us += dt_a + dt_b
                warm_iters += 1

            # 3. Strict counter-ordered A-B / B-A timing with cold-L2 flush
            pairs: list[tuple[float, float]] = []
            for rep in range(reps):
                if rep > 0 and eff_cooldown_ms > 0.0:
                    _sleep_cooldown(eff_cooldown_ms)
                if rep % 2 == 0:
                    flush_l2(rep * 2)
                    t_a = self._time_launch_us(
                        api, fn_seed, self._params_arr, self._ev_start, self._ev_stop, n_launches=self.launches_per_rep
                    )
                    flush_l2(rep * 2 + 1)
                    t_b = self._time_launch_us(
                        api, fn_cand, self._params_arr, self._ev_start, self._ev_stop, n_launches=self.launches_per_rep
                    )
                else:
                    flush_l2(rep * 2)
                    t_b = self._time_launch_us(
                        api, fn_cand, self._params_arr, self._ev_start, self._ev_stop, n_launches=self.launches_per_rep
                    )
                    flush_l2(rep * 2 + 1)
                    t_a = self._time_launch_us(
                        api, fn_seed, self._params_arr, self._ev_start, self._ev_stop, n_launches=self.launches_per_rep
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
            if mod_cand.value:
                try:
                    api.cuModuleUnload(mod_cand)
                except Exception:
                    pass
            if not self.persistent_context:
                self.close()
