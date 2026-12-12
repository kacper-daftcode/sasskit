"""Warp-specialized SM120 ``HMMA`` yield polarization (Note #005).

On GB202 (SM120), co-resident warp-specialized CTAs running ``HMMA`` loops alongside
ALU paths experience ~26% quadrant skew when ``HMMA`` carries ``Y=0``. Polarizing
``Y=1`` on ``HMMA`` instructions (only when ``stall < 12`` to preserve OPEX legality)
and ``Y=0`` on co-resident ALU instructions (stripping ``.reuse`` whenever ``Y`` is
cleared so ``without_yield == 0``) eliminates the skew down to ~0.02%.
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

_ALU_OPS = frozenset({
    "IADD3",
    "IMAD",
    "LOP3",
    "SHF",
    "PRMT",
    "LEA",
    "SGXT",
    "SEL",
    "ISETP",
    "FFMA",
    "FMUL",
    "FADD",
    "HFMA2",
    "HADD2",
    "HMUL2",
    "MOV",
    "FSEL",
})

_STRIP_REUSE_RE = re.compile(r"\.reuse\b")


class WsYieldPolarizePass:
    """Set ``Y=1`` on ``HMMA`` (``stall < 12``) and ``Y=0`` on co-resident ALU in SM120 CTA."""

    name: str = "ws-yield-polarize"
    supported_archs: frozenset[str] = frozenset({"sm_120", "sm_121a"})

    def __init__(
        self,
        *,
        min_hmma_ops: int = 1,
        min_co_alu_ops: int = 2,
        bridge: CubitBridge | None = None,
    ) -> None:
        self.min_hmma_ops = min_hmma_ops
        self.min_co_alu_ops = min_co_alu_ops
        self.bridge = bridge

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        hmma_insns = [ins for ins in kernel.insns if ins.base_op.upper() == "HMMA"]
        if len(hmma_insns) < self.min_hmma_ops:
            return []

        # Identify HMMA blocks/loops vs co-resident ALU blocks/loops
        hmma_blocks: set[int] = set()
        for ins in hmma_insns:
            blk = kernel.block_of(ins.idx)
            if blk is not None:
                hmma_blocks.add(blk.id)
        hmma_loops = {
            id(lp)
            for lp in kernel.loops
            if any(kernel.insns[i].base_op.upper() == "HMMA" for i in lp.body_insns)
        }

        co_alu_insns = []
        for ins in kernel.insns:
            if ins.base_op.upper() not in _ALU_OPS:
                continue
            lp = kernel.loop_of(ins.idx)
            blk = kernel.block_of(ins.idx)
            # Prefer ALU ops outside HMMA loops/blocks; also include general co-resident ALU
            if (lp is not None and id(lp) not in hmma_loops) or (
                blk is not None and blk.id not in hmma_blocks
            ):
                co_alu_insns.append(ins)

        # Fallback: if kernel has single block or mixed ALU+HMMA, count all ALU ops
        if len(co_alu_insns) < self.min_co_alu_ops:
            all_alu = [ins for ins in kernel.insns if ins.base_op.upper() in _ALU_OPS]
            if len(all_alu) < self.min_co_alu_ops:
                return []
            co_alu_insns = all_alu

        sites: list[Site] = []

        # 1. Polarize HMMA -> Y=1 (strictly requiring stall < 12 to avoid OPEX!)
        for ins in hmma_insns:
            if ins.ctrl is not None and not ins.ctrl.yield_flag and ins.ctrl.stall < 12:
                sites.append(
                    Site(
                        insn_idx=ins.idx,
                        end_idx=ins.idx + 1,
                        detail=f"Polarize HMMA insn[{ins.idx}] to Y=1 (stall={ins.ctrl.stall} < 12).",
                        metadata={"action": "set_hmma_yield"},
                    )
                )

        # 2. Polarize co-resident ALU -> Y=0 (stripping .reuse if present)
        for ins in co_alu_insns:
            if ins.ctrl is not None and ins.ctrl.yield_flag:
                sites.append(
                    Site(
                        insn_idx=ins.idx,
                        end_idx=ins.idx + 1,
                        detail=(
                            f"Polarize co-resident ALU insn[{ins.idx}] {ins.opcode_full} to Y=0"
                            + (" (stripping .reuse)" if ins.has_reuse else "")
                            + "."
                        ),
                        metadata={"action": "clear_alu_yield"},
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
                detail="No warp-spec HMMA/ALU yield polarization sites.",
            )

        lines = kernel.raw_text.splitlines()
        insn_lines = locate_insn_lines(kernel.raw_text)
        replacements: dict[int, list[str]] = {}
        hmma_cnt = 0
        alu_cnt = 0

        for s in sites:
            ins = kernel.insns[s.insn_idx]
            if ins.ctrl is None:
                continue
            indent, inline_lbl, _ = split_inline_label(lines[insn_lines[s.insn_idx]])
            action = s.metadata.get("action")

            if action == "set_hmma_yield" and ins.ctrl.stall < 12:
                new_ctrl = replace(ins.ctrl, yield_flag=True)
                replacements[s.insn_idx] = [
                    format_insn_line(
                        new_ctrl,
                        ins.guard,
                        ins.opcode_full,
                        ins.operands,
                        indent=indent,
                        inline_label=inline_lbl,
                    )
                ]
                hmma_cnt += 1
            elif action == "clear_alu_yield":
                new_ctrl = replace(ins.ctrl, yield_flag=False)
                new_ops = tuple(_STRIP_REUSE_RE.sub("", op) for op in ins.operands)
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
                alu_cnt += 1

        if not replacements:
            return RewriteResult(
                pass_name=self.name,
                applied=False,
                sites_found=len(sites),
                sites_applied=0,
                sass_text=kernel.raw_text,
                detail="No yield polarization changes applied.",
            )

        new_sass = rewrite_insn_lines(kernel.raw_text, replacements)
        return RewriteResult(
            pass_name=self.name,
            applied=True,
            sites_found=len(sites),
            sites_applied=hmma_cnt + alu_cnt,
            sass_text=new_sass,
            detail=f"Polarized {hmma_cnt} HMMA (Y=1) and {alu_cnt} co-resident ALU (Y=0).",
        )
