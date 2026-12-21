"""Symbolic SASS register allocator helper and deterministic `cubit ra --mode full` compiler.

Matches the contract in ``cubit/docs/RA_SYMBOLIC_REGISTERS.md``:
- Agents and generators allocate symbolic registers via :class:`SymbolicRegs`
  (`r(width=1)`, `ur(width=1)`, `p()`), never numbering physical registers or
  hand-scheduling stalls/barriers.
- :func:`compile_symbolic_sass` runs ``cubit ra --mode full`` (with ``--target sm120``
  on SM120 targets and optional ``--no-share``) followed by ``cubit.asm_template``
  or ``cubit.asm_standalone``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sasskit.backend.cubit_bridge import (
    CubitBridge,
    canonical_arch,
    table_spec_for_arch,
)
from sasskit.ir.model import compute_gpr_liveness, parse_frozen_sass

MAX_SYMBOLIC_GPR = 253  # R0..R252 (R253/R254 shadow, R255=RZ)
MAX_SYMBOLIC_UR = 62    # UR0..UR61 (UR62/UR63 reserved/URZ)
MAX_SYMBOLIC_P = 7      # P0..P6 (P7=PT)
MAX_SYMBOLIC_UP = 7     # UP0..UP6 (UP7=UPT)

_SM120_TARGETS = frozenset({"sm_120", "sm_120a", "sm_121a"})


class SymReg(str):
    """String-compatible symbolic register token carrying domain, numeral, width, and name.

    Behaves as a plain ``str`` (e.g. ``"R4"``, ``"UR0"``, ``"P0"``) in f-strings and
    comparisons while also exposing ``.index``, ``.width``, ``.domain``, ``.name``,
    ``.sub(offset)``, ``.lanes()``, ``.b64``, and ``.reuse``.
    """

    index: int
    width: int
    domain: str
    name: str | None

    def __new__(
        cls,
        domain: str,
        index: int,
        width: int = 1,
        name: str | None = None,
    ) -> "SymReg":
        obj = super().__new__(cls, f"{domain}{index}")
        obj.domain = domain
        obj.index = index
        obj.width = width
        obj.name = name
        return obj

    def sub(self, offset: int) -> "SymReg":
        """Return sub-register at ``offset`` within a multi-register tuple (pair/quad)."""
        if offset < 0 or offset >= self.width:
            raise IndexError(
                f"Sub-register offset {offset} out of bounds for {self} (width={self.width})."
            )
        sub_name = f"{self.name}[{offset}]" if self.name else None
        return SymReg(self.domain, self.index + offset, width=1, name=sub_name)

    def lanes(self) -> tuple["SymReg", ...]:
        """Return all component scalar registers of this tuple."""
        return tuple(self.sub(k) for k in range(self.width))

    @property
    def lo(self) -> "SymReg":
        return self.sub(0)

    @property
    def hi(self) -> "SymReg":
        return self.sub(1)

    @property
    def b64(self) -> str:
        return f"{self}.64"

    @property
    def reuse(self) -> str:
        return f"{self}.reuse"


def _required_alignment(width: int) -> int:
    """Silicon grid alignment: pairs `% 2 == 0`, quads `% 4 == 0`, wider power-of-4 `% 4 == 0`."""
    if width < 1:
        raise ValueError(f"Register width must be >= 1, got {width}.")
    if width == 1:
        return 1
    if width == 2:
        return 2
    if width % 4 == 0:
        return 4
    if width % 2 == 0:
        return 2
    return 1


class SymbolicRegs:
    """Ergonomic symbolic register allocator matching ``cubit/docs/RA_SYMBOLIC_REGISTERS.md``.

    Hands out grid-aligned symbolic numerals for GPRs (max 253), Uniform GPRs
    (max 62), Predicates (max 7), and Uniform Predicates (max 7) while tracking
    symbolic name -> numeral mappings.
    """

    def __init__(
        self,
        *,
        max_r: int = MAX_SYMBOLIC_GPR,
        max_ur: int = MAX_SYMBOLIC_UR,
        max_p: int = MAX_SYMBOLIC_P,
        max_up: int = MAX_SYMBOLIC_UP,
    ) -> None:
        self.max_r = max_r
        self.max_ur = max_ur
        self.max_p = max_p
        self.max_up = max_up

        self._next_r = 0
        self._next_ur = 0
        self._next_p = 0
        self._next_up = 0

        # Symbolic name -> numeral tracking across domains
        self.r_map: dict[str, int] = {}
        self.ur_map: dict[str, int] = {}
        self.p_map: dict[str, int] = {}
        self.up_map: dict[str, int] = {}
        self.symbols: dict[str, SymReg] = {}
        self.widths: dict[str, int] = {}

    def r(self, width: int = 1, name: str | None = None) -> SymReg:
        """Allocate a symbolic GPR (scalar, `% 2 == 0` pair, or `% 4 == 0` quad)."""
        align = _required_alignment(width)
        base = -(-self._next_r // align) * align
        if base + width > self.max_r:
            raise ValueError(
                f"Symbolic GPR budget exceeded: requested width={width} at R{base} "
                f"(needs {base + width} > max {self.max_r})."
            )
        self._next_r = base + width
        sym = SymReg("R", base, width=width, name=name)
        key = name if name is not None else str(sym)
        self.r_map[key] = base
        self.symbols[key] = sym
        self.widths[key] = width
        return sym

    def ur(self, width: int = 1, name: str | None = None) -> SymReg:
        """Allocate a symbolic Uniform GPR (scalar, `% 2 == 0` pair, or `% 4 == 0` 128-bit quad).

        Blackwell's URF implements a single 128-bit aligned quad read port ``UR[4k:4k+3]``
        indexed by ``UR >> 2`` (Note #024); co-allocate simultaneously read uniform operands
        via ``ur(width=4)`` or :meth:`ur_quad` to avoid multi-quad stalls.
        """
        align = _required_alignment(width)
        base = -(-self._next_ur // align) * align
        if base + width > self.max_ur:
            raise ValueError(
                f"Symbolic UR budget exceeded: requested width={width} at UR{base} "
                f"(needs {base + width} > max {self.max_ur})."
            )
        self._next_ur = base + width
        sym = SymReg("UR", base, width=width, name=name)
        key = name if name is not None else str(sym)
        self.ur_map[key] = base
        self.symbols[key] = sym
        self.widths[key] = width
        return sym

    def ur_quad(self, *names: str) -> tuple[SymReg, ...]:
        """Co-allocate 1..4 scalar Uniform GPRs into a single 128-bit aligned quad ``UR[4k:4k+3]`` (#024)."""
        count = len(names) if names else 4
        if count < 1 or count > 4:
            raise ValueError(f"ur_quad supports 1..4 uniform registers per 128-bit quad, got {count}.")
        base = -(-self._next_ur // 4) * 4
        if base + 4 > self.max_ur:
            raise ValueError(
                f"Symbolic UR budget exceeded: requested 128-bit quad at UR{base} "
                f"(needs {base + 4} > max {self.max_ur})."
            )
        self._next_ur = base + count
        out: list[SymReg] = []
        for off in range(count):
            nm = names[off] if names else None
            sym = SymReg("UR", base + off, width=1, name=nm)
            key = nm if nm is not None else str(sym)
            self.ur_map[key] = base + off
            self.symbols[key] = sym
            self.widths[key] = 1
            out.append(sym)
        return tuple(out)

    def p(self, name: str | None = None) -> SymReg:
        """Allocate a symbolic predicate (`P0`..`P6`, max 7)."""
        base = self._next_p
        if base + 1 > self.max_p:
            raise ValueError(
                f"Symbolic predicate budget exceeded: P{base} >= max {self.max_p}."
            )
        self._next_p = base + 1
        sym = SymReg("P", base, width=1, name=name)
        key = name if name is not None else str(sym)
        self.p_map[key] = base
        self.symbols[key] = sym
        self.widths[key] = 1
        return sym

    def up(self, name: str | None = None) -> SymReg:
        """Allocate a symbolic uniform predicate (`UP0`..`UP6`, max 7)."""
        base = self._next_up
        if base + 1 > self.max_up:
            raise ValueError(
                f"Symbolic uniform predicate budget exceeded: UP{base} >= max {self.max_up}."
            )
        self._next_up = base + 1
        sym = SymReg("UP", base, width=1, name=name)
        key = name if name is not None else str(sym)
        self.up_map[key] = base
        self.symbols[key] = sym
        self.widths[key] = 1
        return sym

    @property
    def r_watermark(self) -> int:
        return self._next_r

    @property
    def ur_watermark(self) -> int:
        return self._next_ur

    @property
    def p_watermark(self) -> int:
        return self._next_p

    @property
    def up_watermark(self) -> int:
        return self._next_up

    def reg_directive(self, *, full_range: bool = False) -> str:
        """Emit `.reg R0-R<N>` covering all allocated symbolic GPRs."""
        hi = (self.max_r - 1) if full_range else max(0, self._next_r - 1)
        return f".reg R0-R{hi}"


@dataclass
class SymbolicCompileResult:
    """Output of deterministic symbolic compilation (`cubit ra --mode full` -> `cubit asm`)."""

    ok: bool
    allocated_sass: str
    cubin_bytes: bytes | None
    regcount: int | None
    peak_live_r: int | None
    watermark_r: int | None
    ra_report: dict[str, Any] | None
    meta: dict[str, Any] | None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "regcount": self.regcount,
            "peak_live_r": self.peak_live_r,
            "watermark_r": self.watermark_r,
            "cubin_bytes_len": len(self.cubin_bytes) if self.cubin_bytes is not None else 0,
            "ra_report": self.ra_report,
            "meta": self.meta,
            "error": self.error,
        }


def _find_cubit_cli(bridge: CubitBridge) -> str | None:
    if hasattr(bridge, "_find_cli_binary"):
        found = bridge._find_cli_binary()
        if found:
            return str(found)
    on_path = shutil.which("cubit")
    if on_path:
        return on_path
    repo_root = Path(__file__).resolve().parents[3]
    for cand in (
        Path("/workspace/cubit/target/release/cubit"),
        repo_root.parent / "cubit" / "target" / "release" / "cubit",
        Path("/root/workspace/cubit/target/release/cubit"),
    ):
        try:
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
        except OSError:
            continue
    return None


def _run_ra_full_cli(
    cli_bin: str,
    symbolic_sass: str,
    *,
    target: str | None,
    no_share: bool,
    arch: str,
) -> tuple[str, dict[str, Any]]:
    """Invoke `cubit ra --mode full [--target ...] [--no-share]` and parse its JSON report."""
    with tempfile.TemporaryDirectory(prefix="sasskit_ra_") as td:
        td_path = Path(td)
        in_p = td_path / "input.sym.sass"
        out_p = td_path / "output.alloc.sass"
        rep_p = td_path / "ra_report.json"
        in_p.write_text(symbolic_sass, encoding="utf-8")

        cmd = [cli_bin, "ra", "--mode", "full"]
        if target:
            cmd.extend(["--target", target])
        if no_share:
            cmd.append("--no-share")
        cmd.extend([str(in_p), "-o", str(out_p), "--report", str(rep_p)])

        env = dict(os.environ)
        if arch not in ("auto", "unknown"):
            env["CUBIT_TABLE"] = table_spec_for_arch(arch)

        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"cubit ra failed (rc={proc.returncode}): {err}")

        allocated_sass = out_p.read_text(encoding="utf-8")
        raw_rep = json.loads(rep_p.read_text(encoding="utf-8"))
        kernels = raw_rep.get("kernels", [])
        k_rep = kernels[0] if isinstance(kernels, list) and kernels else raw_rep
        return allocated_sass, dict(k_rep)


def _run_ra_full(
    symbolic_sass: str,
    *,
    arch: str,
    target: str | None,
    no_share: bool,
    bridge: CubitBridge,
) -> tuple[str, dict[str, Any]]:
    """Run `cubit ra --mode full` preferring target-aware PyO3 if supported, else cubit CLI."""
    # 1. If PyO3 `cubit.ra_full` accepts `target` / `no_share` (future build or mock), use in-memory
    mod = getattr(bridge, "_mod", None)
    if mod is not None and hasattr(mod, "ra_full"):
        if target is None and not no_share:
            allocated_sass, reps = bridge.ra_full(symbolic_sass, arch=arch)
            return allocated_sass, dict(reps[0]) if reps else {}
        try:
            bridge._auto_select_for_arch(arch)
            out_text, reps = mod.ra_full(symbolic_sass, target=target, no_share=no_share)
            rep = dict(reps[0]) if isinstance(reps, (list, tuple)) and reps else dict(reps or {})
            return str(out_text), rep
        except TypeError:
            # Current PyO3 `cubit.ra_full(text)` is target-neutral; fall through to CLI for --target/--no-share
            pass

    # 2. Target-aware / `--no-share` path via `cubit ra --mode full --target ...` CLI
    cli_bin = _find_cubit_cli(bridge)
    if cli_bin is not None:
        return _run_ra_full_cli(
            cli_bin,
            symbolic_sass,
            target=target,
            no_share=no_share,
            arch=arch,
        )

    # 3. Last-resort fallback to target-neutral PyO3 `ra_full`
    allocated_sass, reps = bridge.ra_full(symbolic_sass, arch=arch)
    return allocated_sass, dict(reps[0]) if reps else {}


def _extract_ra_metrics(
    ra_report: dict[str, Any],
    allocated_sass: str,
    arch: str,
) -> tuple[int | None, int | None, int | None]:
    """Normalize `(watermark_r, peak_live_r, regcount)` across CLI and PyO3 RA report schemas."""
    watermark_r: int | None = None
    peak_live_r: int | None = None
    regcount: int | None = None

    full = ra_report.get("full")
    if isinstance(full, dict):
        if isinstance(full.get("r"), dict) and full["r"].get("watermark") is not None:
            watermark_r = int(full["r"]["watermark"])
        elif full.get("r_watermark") is not None:
            watermark_r = int(full["r_watermark"])

    if ra_report.get("peak_live_r") is not None:
        peak_live_r = int(ra_report["peak_live_r"])
    else:
        parsed = parse_frozen_sass(allocated_sass, arch=arch)
        if parsed:
            _li, _lo, peak_live_r = compute_gpr_liveness(parsed[0])

    if ra_report.get("regcount") is not None:
        regcount = int(ra_report["regcount"])

    return watermark_r, peak_live_r, regcount


def compile_symbolic_sass(
    symbolic_sass: str,
    arch: str = "sm_120",
    bridge: CubitBridge | None = None,
    template_bytes: bytes | None = None,
    no_share: bool = False,
    sched_config: dict[str, Any] | None = None,
) -> SymbolicCompileResult:
    """Allocate registers from zero (`cubit ra --mode full`) and assemble to a cubin.

    On SM120 targets (`sm_120`, `sm_120a`, `sm_121a`), enforces ``target="sm120"``
    so 64-bit pairs sit on even registers and 128-bit quads sit on multiples of 4.
    """
    br = bridge or CubitBridge()
    canon_arch = canonical_arch(arch)
    if canon_arch in ("auto", "unknown"):
        canon_arch = "sm_120"
    ra_target = "sm120" if canon_arch in _SM120_TARGETS else None

    # Step 1: Register allocation (`cubit ra --mode full`)
    try:
        allocated_sass, ra_report = _run_ra_full(
            symbolic_sass,
            arch=canon_arch,
            target=ra_target,
            no_share=no_share,
            bridge=br,
        )
    except Exception as exc:
        return SymbolicCompileResult(
            ok=False,
            allocated_sass="",
            cubin_bytes=None,
            regcount=None,
            peak_live_r=None,
            watermark_r=None,
            ra_report=None,
            meta=None,
            error=f"register allocation failed: {exc}",
        )

    watermark_r, peak_live_r, ra_regcount = _extract_ra_metrics(
        ra_report, allocated_sass, canon_arch
    )

    # Step 2: Assemble (`cubit.asm_template` or `cubit.asm_standalone`)
    try:
        if template_bytes is not None:
            cubin_bytes, meta = br.asm_template(
                allocated_sass,
                template_bytes,
                config=sched_config,
                allow_regcount_change=True,
                arch=canon_arch,
            )
        else:
            cubin_bytes, meta = br.asm_standalone(
                allocated_sass,
                config=sched_config,
                arch=canon_arch,
            )
    except Exception as exc:
        return SymbolicCompileResult(
            ok=False,
            allocated_sass=allocated_sass,
            cubin_bytes=None,
            regcount=ra_regcount,
            peak_live_r=peak_live_r,
            watermark_r=watermark_r,
            ra_report=ra_report,
            meta=None,
            error=f"assembly failed: {exc}",
        )

    regcount = ra_regcount
    kernels_meta = meta.get("kernels", []) if isinstance(meta, dict) else []
    if kernels_meta and isinstance(kernels_meta[0], dict) and kernels_meta[0].get("regcount") is not None:
        regcount = int(kernels_meta[0]["regcount"])

    return SymbolicCompileResult(
        ok=True,
        allocated_sass=allocated_sass,
        cubin_bytes=cubin_bytes,
        regcount=regcount,
        peak_live_r=peak_live_r,
        watermark_r=watermark_r,
        ra_report=ra_report,
        meta=meta,
        error=None,
    )
