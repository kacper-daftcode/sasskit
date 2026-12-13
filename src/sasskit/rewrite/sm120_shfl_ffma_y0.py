"""Opt-in SM120 1-bit ``hi[45]: yield=1 -> 0`` cure for split-warp ``SHFL || FFMA`` lock-in (Note #023).

On GB202 (``sm_120`` / ``sm_121a``), stock ``ptxas`` emits loop vector ``FFMA`` instructions
with ``hi[45] = 1`` (``yield_flag=True`` / ``Y`` = hardware ``NO-YIELD``) and ``stall=1``.
When co-scheduled with ``SHFL`` collective warps in the same SMSP (e.g. 16 warps/SM =
2 ``SHFL`` + 2 ``FFMA`` per SMSP), two greedy ``NO-YIELD`` ``FFMA`` warps monopolize the
GTO issue slot and starve ``SHFL`` warps down to ``eta = 1.00`` (full serialization).

Clearing the single control bit ``hi[45]: 1 -> 0`` (``yield_flag=False`` / ``-`` = hardware
``YIELD``) on vector ``FFMA`` instructions in the ``FFMA`` loop restores:
- default (``s1``): ``eta = 1.00 -> 1.86`` (``-45.9%`` wall time, ``+0.40%`` solo)
- ``s2`` mode (``stall >= 2``): ``eta = 1.00 -> 1.92`` (``-47.8%`` wall time, ``+0.41%`` solo)

Any ``.reuse`` operand flag on modified ``FFMA`` instructions is stripped cleanly so
``cubit.legality_report`` keeps ``without_yield == 0`` (Note #023 proved
``PATCH_Y0_S1_NOREUSE == PATCH_Y0_S1_REUSE`` at identical ``282,012`` cycles).

Strictly scoped to SM120/SM121a vector ``FFMA`` (never applied to B300 ``FFMA2`` or ``UFFMA``).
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


class Sm120ShflFfmaY0Pass:
    """Clear ``hi[45]`` (``yield=1 -> 0``) on SM120 vector ``FFMA`` in ``SHFL || FFMA`` loops."""

    name: str = "sm120-shfl-ffma-y0"
    supported_archs: frozenset[str] = frozenset({"sm_120", "sm_121a"})

    def __init__(
        self,
        *,
        mode: str | None = None,
        min_ffma_y1: int = 4,
        min_shfl_ops: int = 1,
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
                if not split_warp and len(lp_shfl) < max(2, self.min_shfl_ops):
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
