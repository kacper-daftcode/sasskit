"""Correctness verification: bit-exact / ULP buffer checks, 3x determinism, and compute-sanitizer."""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import struct
import subprocess
from dataclasses import dataclass, field
from typing import Any

_F32_NAN_ULP = 0xFFFFFFFF
_BF16_NAN_ULP = 0xFFFF


@dataclass
class CorrectnessResult:
    """Structured outcome of buffer parity, determinism, and sanitizer checks."""

    ok: bool
    bit_exact: bool
    max_abs_err: float
    max_ulp_err: int
    deterministic_runs: int
    sha256_digests: list[str] = field(default_factory=list)
    memcheck_ok: bool | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "bit_exact": self.bit_exact,
            "max_abs_err": self.max_abs_err if math.isfinite(self.max_abs_err) else str(self.max_abs_err),
            "max_ulp_err": self.max_ulp_err,
            "deterministic_runs": self.deterministic_runs,
            "sha256_digests": list(self.sha256_digests),
            "memcheck_ok": self.memcheck_ok,
            "detail": self.detail,
        }


def sha256_hex(data: bytes) -> str:
    """Return lowercase SHA-256 hex digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def verify_determinism(
    outputs: list[bytes],
    *,
    min_runs: int = 1,
) -> CorrectnessResult:
    """Verify bit-exact parity across repeated runs (3x check per Note #015).

    All output buffers must have identical length and SHA-256 digest.
    """
    if not outputs:
        return CorrectnessResult(
            ok=False,
            bit_exact=False,
            max_abs_err=float("inf"),
            max_ulp_err=_F32_NAN_ULP,
            deterministic_runs=0,
            sha256_digests=[],
            memcheck_ok=None,
            detail="no output buffers provided for determinism check",
        )

    digests = [sha256_hex(buf) for buf in outputs]
    lengths = {len(buf) for buf in outputs}
    unique_digests = set(digests)
    runs = len(outputs)

    if runs < min_runs:
        return CorrectnessResult(
            ok=False,
            bit_exact=len(unique_digests) == 1 and len(lengths) == 1,
            max_abs_err=0.0 if len(unique_digests) == 1 else float("inf"),
            max_ulp_err=0 if len(unique_digests) == 1 else 1,
            deterministic_runs=runs,
            sha256_digests=digests,
            memcheck_ok=None,
            detail=f"insufficient determinism runs: got {runs}, required >= {min_runs}",
        )

    if len(lengths) != 1:
        return CorrectnessResult(
            ok=False,
            bit_exact=False,
            max_abs_err=float("inf"),
            max_ulp_err=_F32_NAN_ULP,
            deterministic_runs=runs,
            sha256_digests=digests,
            memcheck_ok=None,
            detail=f"non-deterministic output lengths across {runs} runs: {sorted(lengths)}",
        )

    if len(unique_digests) != 1:
        return CorrectnessResult(
            ok=False,
            bit_exact=False,
            max_abs_err=float("inf"),
            max_ulp_err=_F32_NAN_ULP,
            deterministic_runs=runs,
            sha256_digests=digests,
            memcheck_ok=None,
            detail=(
                f"non-deterministic outputs across {runs} runs: "
                f"{len(unique_digests)} distinct SHA-256 digests"
            ),
        )

    return CorrectnessResult(
        ok=True,
        bit_exact=True,
        max_abs_err=0.0,
        max_ulp_err=0,
        deterministic_runs=runs,
        sha256_digests=digests,
        memcheck_ok=None,
        detail=f"deterministic across {runs} runs (sha256={digests[0][:16]}...)",
    )


def _f32_ordered_int(bits: int) -> int:
    """Map IEEE-754 binary32 bit pattern to a lexicographically ordered integer for ULP distance."""
    if bits & 0x80000000:
        return 0x80000000 - (bits & 0x7FFFFFFF)
    return bits + 0x80000000


def _bf16_ordered_int(bits: int) -> int:
    """Map bfloat16 (upper 16 bits of IEEE-754 binary32) to an ordered integer for ULP distance."""
    if bits & 0x8000:
        return 0x8000 - (bits & 0x7FFF)
    return bits + 0x8000


def _bf16_to_f32(bits: int) -> float:
    """Convert raw uint16 bfloat16 bit pattern to Python float."""
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def _normalize_dtype(dtype: str) -> str:
    d = dtype.strip().lower()
    aliases = {
        "u8": "u8",
        "uint8": "u8",
        "byte": "u8",
        "bytes": "u8",
        "u16": "u16",
        "uint16": "u16",
        "u32": "u32",
        "uint32": "u32",
        "i32": "i32",
        "int32": "i32",
        "u64": "u64",
        "uint64": "u64",
        "f32": "f32",
        "fp32": "f32",
        "float32": "f32",
        "bf16": "bf16",
        "bfloat16": "bf16",
    }
    if d not in aliases:
        raise ValueError(f"Unsupported dtype {dtype!r}; supported: u8, u16, u32, i32, u64, f32, bf16")
    return aliases[d]


def _element_passes(
    abs_err: float,
    ulp_err: int,
    max_abs_tol: float,
    max_ulp: int,
    *,
    exact_bits: bool,
) -> bool:
    if max_abs_tol == 0.0 and max_ulp == 0:
        return exact_bits
    if max_abs_tol > 0.0 and max_ulp == 0:
        return abs_err <= max_abs_tol
    if max_abs_tol == 0.0 and max_ulp > 0:
        return ulp_err <= max_ulp
    return (abs_err <= max_abs_tol) or (ulp_err <= max_ulp)


def verify_buffers(
    ref: bytes,
    cand: bytes,
    dtype: str = "u8",
    max_abs_tol: float = 0.0,
    max_ulp: int = 0,
) -> CorrectnessResult:
    """Compare reference and candidate output buffers using pure stdlib ``struct``.

    Supports ``u8``, ``u16``, ``u32``, ``i32``, ``u64``, ``f32``, and ``bf16``.
    When both ``max_abs_tol == 0.0`` and ``max_ulp == 0``, enforces strict bit-exactness.
    """
    norm_dtype = _normalize_dtype(dtype)
    ref_sha = sha256_hex(ref)
    cand_sha = sha256_hex(cand)
    digests = [ref_sha, cand_sha]

    if len(ref) != len(cand):
        return CorrectnessResult(
            ok=False,
            bit_exact=False,
            max_abs_err=float("inf"),
            max_ulp_err=_F32_NAN_ULP,
            deterministic_runs=1,
            sha256_digests=digests,
            memcheck_ok=None,
            detail=f"buffer length mismatch: ref={len(ref)} bytes vs cand={len(cand)} bytes",
        )

    elem_sizes = {"u8": 1, "u16": 2, "u32": 4, "i32": 4, "u64": 8, "f32": 4, "bf16": 2}
    esize = elem_sizes[norm_dtype]
    if len(ref) % esize != 0:
        return CorrectnessResult(
            ok=False,
            bit_exact=False,
            max_abs_err=float("inf"),
            max_ulp_err=_F32_NAN_ULP,
            deterministic_runs=1,
            sha256_digests=digests,
            memcheck_ok=None,
            detail=f"buffer size {len(ref)} not divisible by {norm_dtype} element size ({esize}B)",
        )

    if ref == cand:
        n_elem = len(ref) // esize
        return CorrectnessResult(
            ok=True,
            bit_exact=True,
            max_abs_err=0.0,
            max_ulp_err=0,
            deterministic_runs=1,
            sha256_digests=digests,
            memcheck_ok=None,
            detail=f"bit-exact match ({n_elem} {norm_dtype} elements, sha256={ref_sha[:16]}...)",
        )

    n_elem = len(ref) // esize
    max_abs_err = 0.0
    max_ulp_err = 0
    mismatches = 0
    first_bad: str | None = None

    if norm_dtype in ("u8", "u16", "u32", "i32", "u64"):
        fmt_map = {"u8": "B", "u16": "H", "u32": "I", "i32": "i", "u64": "Q"}
        fmt = f"<{n_elem}{fmt_map[norm_dtype]}"
        ref_vals = struct.unpack(fmt, ref)
        cand_vals = struct.unpack(fmt, cand)
        for idx, (a, b) in enumerate(zip(ref_vals, cand_vals)):
            if a == b:
                continue
            diff = abs(a - b)
            err_f = float(diff)
            if err_f > max_abs_err:
                max_abs_err = err_f
            if diff > max_ulp_err:
                max_ulp_err = diff
            if not _element_passes(err_f, diff, max_abs_tol, max_ulp, exact_bits=False):
                mismatches += 1
                if first_bad is None:
                    first_bad = f"idx={idx}: ref={a} cand={b} diff={diff}"

    elif norm_dtype == "f32":
        bits_fmt = f"<{n_elem}I"
        vals_fmt = f"<{n_elem}f"
        ref_bits = struct.unpack(bits_fmt, ref)
        cand_bits = struct.unpack(bits_fmt, cand)
        ref_vals = struct.unpack(vals_fmt, ref)
        cand_vals = struct.unpack(vals_fmt, cand)
        for idx, (ab, bb, av, bv) in enumerate(zip(ref_bits, cand_bits, ref_vals, cand_vals)):
            if ab == bb:
                continue
            a_nan = (ab & 0x7FFFFFFF) > 0x7F800000
            b_nan = (bb & 0x7FFFFFFF) > 0x7F800000
            if a_nan or b_nan:
                if a_nan and b_nan and (max_abs_tol > 0.0 or max_ulp > 0):
                    # Both NaN with non-zero tolerance: treat as matching NaN class
                    continue
                max_abs_err = float("inf")
                max_ulp_err = _F32_NAN_ULP
                mismatches += 1
                if first_bad is None:
                    first_bad = f"idx={idx}: NaN mismatch (ref=0x{ab:08x}, cand=0x{bb:08x})"
                continue

            if math.isinf(av) or math.isinf(bv):
                if av == bv:
                    abs_err = 0.0
                    ulp_err = 0
                else:
                    abs_err = float("inf")
                    ulp_err = abs(_f32_ordered_int(ab) - _f32_ordered_int(bb))
            else:
                abs_err = abs(av - bv)
                ulp_err = abs(_f32_ordered_int(ab) - _f32_ordered_int(bb))

            if abs_err > max_abs_err:
                max_abs_err = abs_err
            if ulp_err > max_ulp_err:
                max_ulp_err = ulp_err

            if not _element_passes(abs_err, ulp_err, max_abs_tol, max_ulp, exact_bits=False):
                mismatches += 1
                if first_bad is None:
                    first_bad = f"idx={idx}: ref={av!r} cand={bv!r} abs={abs_err:.3e} ulp={ulp_err}"

    elif norm_dtype == "bf16":
        bits_fmt = f"<{n_elem}H"
        ref_bits = struct.unpack(bits_fmt, ref)
        cand_bits = struct.unpack(bits_fmt, cand)
        for idx, (ab, bb) in enumerate(zip(ref_bits, cand_bits)):
            if ab == bb:
                continue
            a_nan = (ab & 0x7FFF) > 0x7F80
            b_nan = (bb & 0x7FFF) > 0x7F80
            if a_nan or b_nan:
                if a_nan and b_nan and (max_abs_tol > 0.0 or max_ulp > 0):
                    continue
                max_abs_err = float("inf")
                max_ulp_err = _BF16_NAN_ULP
                mismatches += 1
                if first_bad is None:
                    first_bad = f"idx={idx}: bf16 NaN mismatch (ref=0x{ab:04x}, cand=0x{bb:04x})"
                continue

            av = _bf16_to_f32(ab)
            bv = _bf16_to_f32(bb)
            if math.isinf(av) or math.isinf(bv):
                if av == bv:
                    abs_err = 0.0
                    ulp_err = 0
                else:
                    abs_err = float("inf")
                    ulp_err = abs(_bf16_ordered_int(ab) - _bf16_ordered_int(bb))
            else:
                abs_err = abs(av - bv)
                ulp_err = abs(_bf16_ordered_int(ab) - _bf16_ordered_int(bb))

            if abs_err > max_abs_err:
                max_abs_err = abs_err
            if ulp_err > max_ulp_err:
                max_ulp_err = ulp_err

            if not _element_passes(abs_err, ulp_err, max_abs_tol, max_ulp, exact_bits=False):
                mismatches += 1
                if first_bad is None:
                    first_bad = f"idx={idx}: ref={av!r} cand={bv!r} abs={abs_err:.3e} ulp={ulp_err}"

    ok = mismatches == 0
    if ok:
        detail = (
            f"within tolerance ({n_elem} {norm_dtype} elements, "
            f"max_abs={max_abs_err:.3e} <= {max_abs_tol:.3e}, "
            f"max_ulp={max_ulp_err} <= {max_ulp})"
        )
    else:
        detail = (
            f"{mismatches}/{n_elem} {norm_dtype} elements exceeded tolerance "
            f"(max_abs={max_abs_err:.3e}, max_ulp={max_ulp_err}; first: {first_bad})"
        )

    return CorrectnessResult(
        ok=ok,
        bit_exact=False,
        max_abs_err=max_abs_err,
        max_ulp_err=max_ulp_err,
        deterministic_runs=1,
        sha256_digests=digests,
        memcheck_ok=None,
        detail=detail,
    )


def find_compute_sanitizer() -> str | None:
    """Locate NVIDIA ``compute-sanitizer`` executable if installed on this host."""
    found = shutil.which("compute-sanitizer")
    if found:
        return found
    for candidate in (
        "/usr/local/cuda/bin/compute-sanitizer",
        "/opt/cuda/bin/compute-sanitizer",
    ):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def run_memcheck(
    cmd: list[str],
    timeout: float = 60.0,
    *,
    env: dict[str, str] | None = None,
) -> tuple[bool | None, str]:
    """Run ``compute-sanitizer --tool memcheck --error-exitcode 1 <cmd>``.

    Returns ``(None, detail)`` cleanly when ``compute-sanitizer`` is not installed on host,
    ``(True, detail)`` on 0 errors, and ``(False, detail)`` on sanitizer errors or timeout.
    """
    sanitizer = find_compute_sanitizer()
    if sanitizer is None:
        return None, "compute-sanitizer not installed on host; skipping memcheck"

    full_cmd = [sanitizer, "--tool", "memcheck", "--error-exitcode", "1", *cmd]
    try:
        proc = subprocess.run(
            full_cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"compute-sanitizer memcheck timed out after {timeout:.1f}s"
    except OSError as exc:
        return False, f"failed to launch compute-sanitizer: {exc}"

    combined = (proc.stdout + "\n" + proc.stderr).strip()
    summary_lines = [
        line.strip()
        for line in combined.splitlines()
        if "ERROR SUMMARY" in line or "Invalid" in line or "error" in line.lower()
    ]
    summary = "; ".join(summary_lines[-3:]) if summary_lines else f"exit_code={proc.returncode}"

    if proc.returncode == 0:
        return True, f"memcheck PASS ({summary})"
    return False, f"memcheck FAIL (rc={proc.returncode}): {summary}"
