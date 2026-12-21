"""Optional bridge to `mercury.so` (`LD_PRELOAD` + `MERCURY_KNOBS` + `ptxas`) for PTX seed generation.

Fails gracefully when `mercury.so` or `ptxas` is unavailable on the host.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sasskit.backend.cubit_bridge import canonical_arch


@dataclass
class MercurySeedResult:
    """Result of compiling a PTX source with one `mercury.so` knob preset."""

    name: str
    arch: str
    ok: bool
    knobs: dict[str, Any] = field(default_factory=dict)
    cubin_bytes: bytes | None = None
    sha256: str = ""
    elapsed_ms: float = 0.0
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arch": self.arch,
            "ok": self.ok,
            "knobs": dict(self.knobs),
            "cubin_size": len(self.cubin_bytes) if self.cubin_bytes is not None else 0,
            "sha256": self.sha256,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "detail": self.detail,
        }


def _find_mercury_so(explicit: str | Path | None = None) -> Path | None:
    if explicit is not None:
        p = Path(explicit)
        return p if p.is_file() else None

    env_val = os.environ.get("MERCURY_SO")
    if env_val:
        p = Path(env_val)
        if p.is_file():
            return p

    repo_root = Path(__file__).resolve().parents[3]
    candidates = [
        repo_root.parent / "mercury" / "mercury.so",
        repo_root.parent / "mercury" / "build" / "mercury.so",
        repo_root.parent / "mercury" / "libmercury.so",
        Path("/root/workspace/mercury/mercury.so"),
        Path("/root/workspace/mercury/build/mercury.so"),
        Path("/root/mercury/mercury.so"),
    ]
    for cand in candidates:
        try:
            if cand.is_file():
                return cand
        except OSError:
            continue
    return None


def _find_ptxas(explicit: str | Path | None = None) -> Path | None:
    if explicit is not None:
        p = Path(explicit)
        try:
            return p if (p.is_file() and os.access(p, os.X_OK)) else None
        except OSError:
            return None

    env_val = os.environ.get("PTXAS_BIN")
    if env_val:
        p = Path(env_val)
        try:
            if p.is_file() and os.access(p, os.X_OK):
                return p
        except OSError:
            pass

    on_path = shutil.which("ptxas")
    if on_path:
        return Path(on_path)

    candidates = [
        Path("/usr/local/cuda/bin/ptxas"),
        Path("/opt/cuda/bin/ptxas"),
        Path("/usr/local/lib/python3.12/dist-packages/triton/backends/nvidia/bin/ptxas"),
        Path("/usr/local/lib/python3.12/dist-packages/torch/bin/ptxas"),
    ]
    for cand in candidates:
        try:
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand
        except OSError:
            continue
    return None


class MercuryBridge:
    """Adapter around ``LD_PRELOAD=mercury.so MERCURY_KNOBS=<ini> ptxas`` for PTX seed diversity."""

    def __init__(
        self,
        *,
        mercury_so: str | Path | None = None,
        ptxas_bin: str | Path | None = None,
    ) -> None:
        self.mercury_so: Path | None = _find_mercury_so(mercury_so)
        self.ptxas_bin: Path | None = _find_ptxas(ptxas_bin)

    @property
    def available(self) -> bool:
        """True when both ``mercury.so`` and ``ptxas`` are present on this host."""
        return self.mercury_so is not None and self.ptxas_bin is not None

    @property
    def ptxas_available(self) -> bool:
        """True when ``ptxas`` alone is available (without ``mercury.so``)."""
        return self.ptxas_bin is not None

    @staticmethod
    def format_knobs_ini(knobs: dict[str, Any]) -> str:
        """Serialize a knob dict to ``MERCURY_KNOBS`` INI format."""
        lines = [f"{k}={v}" for k, v in sorted(knobs.items())]
        return "\n".join(lines) + ("\n" if lines else "")

    @staticmethod
    def default_knob_sets(arch: str) -> list[tuple[str, dict[str, Any]]]:
        """Curated diverse ``ptxas`` / ``mercury.so`` knob sets for PTX seed generation."""
        canon = canonical_arch(arch)
        common: list[tuple[str, dict[str, Any]]] = [
            ("mercury_baseline", {}),
            ("mercury_sched_latency", {"OriSchedMode": 1, "OriRegPressure": 0}),
            ("mercury_sched_occupancy", {"OriSchedMode": 2, "OriRegPressure": 1}),
            ("mercury_sched_balanced", {"OriSchedMode": 3, "OriMaxLiveAdjust": 4}),
            ("mercury_dual_issue", {"OriDualIssueBias": 1, "OriReuseEnable": 1}),
        ]
        if canon in ("sm_103a", "sm_100a"):
            common.append(("mercury_b300_tmem_pace", {"OriTensorPace": 1, "OriReuseEnable": 1}))
        else:
            common.append(("mercury_sm120_load_hoist", {"OriLoadHoist": 1, "OriReuseEnable": 1}))
        return common

    def compile_ptx(
        self,
        ptx_source: str | Path,
        *,
        arch: str = "sm_120",
        knobs: dict[str, Any] | None = None,
        name: str = "mercury_seed",
        extra_flags: list[str] | None = None,
        require_mercury: bool = True,
        timeout: float = 60.0,
    ) -> MercurySeedResult:
        """Compile PTX to a cubin under ``LD_PRELOAD=mercury.so MERCURY_KNOBS=<ini> ptxas``.

        Never raises on missing ``mercury.so`` or ``ptxas`` — returns ``ok=False`` cleanly.
        """
        t0 = time.perf_counter()
        canon = canonical_arch(arch)
        if canon in ("auto", "unknown"):
            canon = "sm_120"

        if require_mercury and self.mercury_so is None:
            return MercurySeedResult(
                name=name,
                arch=canon,
                ok=False,
                knobs=dict(knobs or {}),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                detail="mercury.so not found (set MERCURY_SO or install sibling mercury repo)",
            )

        if self.ptxas_bin is None:
            return MercurySeedResult(
                name=name,
                arch=canon,
                ok=False,
                knobs=dict(knobs or {}),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                detail="ptxas binary not found on host",
            )

        with tempfile.TemporaryDirectory(prefix="sasskit_mercury_") as tmpdir:
            tmp = Path(tmpdir)
            if isinstance(ptx_source, Path) or (
                isinstance(ptx_source, str) and "\n" not in ptx_source and Path(ptx_source).is_file()
            ):
                ptx_path = Path(ptx_source)
            else:
                ptx_path = tmp / "input.ptx"
                ptx_path.write_text(str(ptx_source), encoding="utf-8")

            out_cubin = tmp / "out.cubin"
            cmd = [str(self.ptxas_bin), f"-arch={canon}", "-o", str(out_cubin)]
            if extra_flags:
                cmd.extend(extra_flags)
            cmd.append(str(ptx_path))

            env = dict(os.environ)
            if self.mercury_so is not None:
                prev_preload = env.get("LD_PRELOAD", "").strip()
                env["LD_PRELOAD"] = (
                    f"{self.mercury_so}:{prev_preload}" if prev_preload else str(self.mercury_so)
                )
            if knobs:
                ini_path = tmp / "knobs.ini"
                ini_path.write_text(self.format_knobs_ini(knobs), encoding="utf-8")
                env["MERCURY_KNOBS"] = str(ini_path)

            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return MercurySeedResult(
                    name=name,
                    arch=canon,
                    ok=False,
                    knobs=dict(knobs or {}),
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    detail=f"ptxas timed out after {timeout:.1f}s",
                )
            except OSError as exc:
                return MercurySeedResult(
                    name=name,
                    arch=canon,
                    ok=False,
                    knobs=dict(knobs or {}),
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    detail=f"failed to invoke ptxas: {exc}",
                )

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if proc.returncode != 0 or not out_cubin.is_file():
                err = (proc.stderr or proc.stdout).strip()
                return MercurySeedResult(
                    name=name,
                    arch=canon,
                    ok=False,
                    knobs=dict(knobs or {}),
                    elapsed_ms=elapsed_ms,
                    detail=f"ptxas failed (rc={proc.returncode}): {err[:300]}",
                )

            data = out_cubin.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            return MercurySeedResult(
                name=name,
                arch=canon,
                ok=True,
                knobs=dict(knobs or {}),
                cubin_bytes=data,
                sha256=sha,
                elapsed_ms=elapsed_ms,
                detail=f"compiled {len(data)}B cubin (sha={sha[:12]})",
            )

    def generate_seeds(
        self,
        ptx_source: str | Path,
        *,
        arch: str = "sm_120",
        knob_sets: list[tuple[str, dict[str, Any]]] | None = None,
        max_seeds: int = 8,
        extra_flags: list[str] | None = None,
        timeout: float = 60.0,
    ) -> list[MercurySeedResult]:
        """Generate deduplicated seed cubins from a PTX input; returns ``[]`` if unavailable."""
        if not self.available:
            return []

        sets = knob_sets if knob_sets is not None else self.default_knob_sets(arch)
        results: list[MercurySeedResult] = []
        seen_sha: set[str] = set()

        for name, knobs in sets:
            if len(results) >= max_seeds:
                break
            res = self.compile_ptx(
                ptx_source,
                arch=arch,
                knobs=knobs,
                name=name,
                extra_flags=extra_flags,
                require_mercury=True,
                timeout=timeout,
            )
            if res.ok and res.cubin_bytes is not None and res.sha256 not in seen_sha:
                seen_sha.add(res.sha256)
                results.append(res)

        return results
