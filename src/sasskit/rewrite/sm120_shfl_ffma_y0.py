"""Opt-in SM120 1-bit ``hi[45]: yield=1 -> 0`` cure for split-warp ``SHFL || FFMA`` lock-in (Notes #023, #028).

On GB202 (``sm_120`` / ``sm_121a``), stock ``ptxas`` emits loop vector ``FFMA`` instructions
with ``hi[45] = 1`` (``yield_flag=True`` / ``Y`` = hardware ``NO-YIELD``) and ``stall=1``.
When co-scheduled with ``SHFL`` collective warps in the same SMSP (e.g. 16 warps/SM =
2 ``SHFL`` + 2 ``FFMA`` per SMSP), two greedy ``NO-YIELD`` ``FFMA`` warps monopolize the
GTO issue slot and starve ``SHFL`` warps down to ``eta = 1.00`` (full serialization).

Clearing the single control bit ``hi[45]: 1 -> 0`` (``yield_flag=False`` / ``-`` = hardware
``YIELD``) on vector ``FFMA`` instructions in a split-warp ``W >= 8`` ``SHFL || FFMA`` loop restores:
- default (``s1``): ``eta = 1.00 -> 1.86`` (``-45.9%`` wall time in ``W >= 8`` split-warp context)
- ``s2`` mode (``stall >= 2``): ``eta = 1.00 -> 1.92`` (``-47.8%`` wall time in ``W >= 8`` split-warp context)

RD8 Front T C9 Hardware Floor Guards (Note #028):
- ``[Y=0, S01]`` enforces a universal **``2.000``-cycle per-warp re-issue floor**
  (``[Y=0, S01] == [S02]`` per warp across ALL ops on both SM120 and B300):
  - Regresses **solo ``FFMA``/``FADD`` by ``-50.0%``** at ``W <= 4`` (``1`` warp/SMSP) —
    never apply to non-split-warp solo loops!
  - Regresses **interleaved ``FFMA || UDP`` by ``-15%`` to ``-35%``** even at ``W = 8, 16`` —
    skip loops interleaving vector ``FFMA`` with uniform datapath (UDP) ops!
  - Regresses **SM120 ``T5-C`` blanket ``Y00`` by ``-6.9%``** (while targeted ``Y01`` wins ``+20.4%``).

Any ``.reuse`` operand flag on modified ``FFMA`` instructions is stripped cleanly so
``cubit.legality_report`` keeps ``without_yield == 0`` (Note #023 proved
``PATCH_Y0_S1_NOREUSE == PATCH_Y0_S1_REUSE`` at identical ``282,012`` cycles).

Strictly scoped to SM120/SM121a split-warp vector ``FFMA`` (never applied to B300 ``FFMA2`` or ``UFFMA``).
"""

from __future__ import annotations

import re
from dataclasses import replace

from sasskit.audit.engine import AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.ir.model import KernelIR
from sasskit.rewrite.pipeline import (
    RewriteResult,
    Site,
    format_insn_line,
    locate_insn_lines,
    rewrite_insn_lines,
    split_inline_label,
)

_STRIP_REUSE_RE = re.compile(r"\.reuse\b")

# Uniform datapath (UDP) ops whose interleaving with S01 FFMA regresses -15..-35% under Y=0 (RD8 Front T C9)
_UDP_INTERLEAVE_OPS = frozenset({
    "UIADD3",
    "UIMAD",
    "ULOP3",
    "USHF",
    "ULEA",
    "UISETP",
    "UFSETP",
    "UPLOP3",
    "UMOV",
    "USEL",
    "UPRMT",
    "USGXT",
    "UFFMA",
    "UFMUL",
    "UFADD",
    "UIMNMX",
    "UVIMNMX",
    "UFMNMX",
    "UVIADD",
    "UIADD",
})


def _is_interleaved_ffma_udp(kernel: KernelIR, body_insns: tuple[int, ...] | list[int], ffma_idxs: list[int]) -> bool:
    """True when ``body_insns`` interleaves ``S01`` ``FFMA`` with UDP ops (RD8 Front T C9 -15..-35% trap)."""
    has_s01_ffma = any(
        kernel.insns[i].ctrl is not None and kernel.insns[i].ctrl.stall <= 1
        for i in ffma_idxs
    )
    if not has_s01_ffma:
        return False
    udp_idxs = [i for i in body_insns if kernel.insns[i].base_op.upper() in _UDP_INTERLEAVE_OPS]
    if len(udp_idxs) < 2:
        return False
    for pos in range(len(body_insns) - 1):
        op_a = kernel.insns[body_insns[pos]].base_op.upper()
        op_b = kernel.insns[body_insns[pos + 1]].base_op.upper()
        if (op_a == "FFMA" and op_b in _UDP_INTERLEAVE_OPS) or (
            op_b == "FFMA" and op_a in _UDP_INTERLEAVE_OPS
        ):
            return True
    return len(udp_idxs) * 2 >= len(ffma_idxs)


class Sm120ShflFfmaY0Pass:
    """Clear ``hi[45]`` (``yield=1 -> 0``) on SM120 split-warp vector ``FFMA`` in ``SHFL || FFMA`` loops."""

    name: str = "sm120-shfl-ffma-y0"
    supported_archs: frozenset[str] = frozenset({"sm_120", "sm_121a"})

    def __init__(
        self,
        *,
        mode: str | None = None,
        min_ffma_y1: int = 4,
        min_shfl_ops: int = 1,
        require_split_warp: bool = True,
        allow_interleaved_udp: bool = False,
        bridge: CubitBridge | None = None,
    ) -> None:
        norm = (mode or "s1").strip().lower()
        if norm not in ("s1", "s2", "default"):
            raise ValueError(
                f"Unsupported sm120-shfl-ffma-y0 mode `{mode}`; expected 's1' (default) or 's2'."
            )
        self.mode = "s2" if norm == "s2" else "s1"
        self.set_stall_2 = self.mode == "s2"
        self.min_ffma_y1 = int(min_ffma_y1)
        self.min_shfl_ops = int(min_shfl_ops)
        self.require_split_warp = bool(require_split_warp)
        self.allow_interleaved_udp = bool(allow_interleaved_udp)
        self.bridge = bridge

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        if not kernel.insns:
            return []

        shfl_idxs = [ins.idx for ins in kernel.insns if ins.base_op.upper() == "SHFL"]
        if len(shfl_idxs) < self.min_shfl_ops:
            return []

        target_idxs: list[int] = []
        if kernel.loops:
            shfl_loops = {
                id(lp)
                for lp in kernel.loops
                if any(kernel.insns[i].base_op.upper() == "SHFL" for i in lp.body_insns)
            }
            for lp in kernel.loops:
                ffma_y1 = [
                    i
                    for i in lp.body_insns
                    if kernel.insns[i].base_op.upper() == "FFMA"
                    and kernel.insns[i].ctrl is not None
                    and kernel.insns[i].ctrl.yield_flag
                ]
                if len(ffma_y1) < self.min_ffma_y1:
                    continue
                lp_shfl = [i for i in lp.body_insns if kernel.insns[i].base_op.upper() == "SHFL"]
                other_shfl = len(shfl_idxs) - len(lp_shfl)
                split_warp = other_shfl > 0 or bool(shfl_loops - {id(lp)})
                # RD8 Front T C9: require split-warp context (W>=8) — [Y=0, S01] imposes a 2.000c
                # per-warp re-issue floor (-50% on solo FFMA at W<=4)
                if self.require_split_warp and not split_warp:
                    continue
                if not split_warp and len(lp_shfl) < max(2, self.min_shfl_ops):
                    continue
                # RD8 Front T C9: skip interleaved FFMA||UDP loops (-15..-35% even at W=8, 16)
                if not self.allow_interleaved_udp and _is_interleaved_ffma_udp(
                    kernel, lp.body_insns, ffma_y1
                ):
                    continue
                target_idxs.extend(ffma_y1)
        else:
            ffma_y1 = [
                ins.idx
                for ins in kernel.insns
                if ins.base_op.upper() == "FFMA"
                and ins.ctrl is not None
                and ins.ctrl.yield_flag
            ]
            if len(ffma_y1) >= self.min_ffma_y1:
                shfl_blks = {b.id for i in shfl_idxs if (b := kernel.block_of(i)) is not None}
                ffma_blks = {b.id for i in ffma_y1 if (b := kernel.block_of(i)) is not None}
                if bool(shfl_blks - ffma_blks) or bool(ffma_blks - shfl_blks):
                    if self.allow_interleaved_udp or not _is_interleaved_ffma_udp(
                        kernel, list(range(kernel.tail)), ffma_y1
                    ):
                        target_idxs.extend(ffma_y1)

        sites: list[Site] = []
        for idx in sorted(set(target_idxs)):
            ins = kernel.insns[idx]
            assert ins.ctrl is not None
            new_stall = max(ins.ctrl.stall, 2) if self.set_stall_2 else ins.ctrl.stall
            sites.append(
                Site(
                    insn_idx=idx,
                    end_idx=idx + 1,
                    detail=(
                        f"Clear hi[45] (yield=1->0) on SM120 vector FFMA insn[{idx}]"
                        + (f", stall {ins.ctrl.stall}->{new_stall}" if new_stall != ins.ctrl.stall else "")
                        + (" (stripping .reuse)" if ins.has_reuse else "")
                        + "."
                    ),
                    metadata={
                        "action": "clear_ffma_yield",
                        "strip_reuse": ins.has_reuse,
                        "new_stall": new_stall,
                        "mode": self.mode,
                    },
                )
            )
        return sites

    def apply(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult:
        if not sites:
            return RewriteResult(
                pass_name=self.name,
                applied=False,
                sites_found=0,
                sites_applied=0,
                sass_text=kernel.raw_text,
                detail="No SM120 SHFL || FFMA yield=1 lock-in sites found.",
            )

        lines = kernel.raw_text.splitlines()
        insn_lines = locate_insn_lines(kernel.raw_text)
        replacements: dict[int, list[str]] = {}
        stripped_reuse = 0

        for s in sites:
            ins = kernel.insns[s.insn_idx]
            if ins.ctrl is None or not ins.ctrl.yield_flag:
                continue
            indent, inline_lbl, _ = split_inline_label(lines[insn_lines[s.insn_idx]])
            new_stall = int(s.metadata.get("new_stall", ins.ctrl.stall))
            new_ctrl = replace(ins.ctrl, yield_flag=False, stall=new_stall)
            if ins.has_reuse:
                new_ops = tuple(_STRIP_REUSE_RE.sub("", op) for op in ins.operands)
                stripped_reuse += 1
            else:
                new_ops = ins.operands
            replacements[s.insn_idx] = [
                format_insn_line(
                    new_ctrl,
                    ins.guard,
                    ins.opcode_full,
                    new_ops,
                    indent=indent,
                    inline_label=inline_lbl,
                )
            ]

        if not replacements:
            return RewriteResult(
                pass_name=self.name,
                applied=False,
                sites_found=len(sites),
                sites_applied=0,
                sass_text=kernel.raw_text,
                detail="No SM120 SHFL || FFMA yield changes applied.",
            )

        new_sass = rewrite_insn_lines(kernel.raw_text, replacements)
        return RewriteResult(
            pass_name=self.name,
            applied=True,
            sites_found=len(sites),
            sites_applied=len(replacements),
            sass_text=new_sass,
            detail=(
                f"Cleared hi[45] (yield=1->0, mode={self.mode}) on {len(replacements)} SM120 "
                f"vector FFMA insn(s) (stripped .reuse on {stripped_reuse})."
            ),
        )
