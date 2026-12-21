"""Track I: Guard-Origin-Aware `@P` Predication -> `@!P BRA L_skip` Rewrite (RD8 Front U C9-C10).

Enforces RedTeam-U's certified guard-origin crossover law (`W=32`, SM120 & B300):
- Never converts short blocks (`L < 4`, where `@P` predication beats branching on R-origin guards).
- Never inserts `R2UR + UISETP + BRA.U` for R-origin predicates (loses 6-8c at all `L`).
- Emits clean vector `@!P_k BRA L_rd8_skip_<i>` over contiguous single-predicate straight-line
  blocks (`>= min_block_len` ops, no internal labels/branches/writes to `P_k`) and strips the
  redundant `@P_k` guard inside the skipped body.
- Fail-closed on kernels containing PC-sensitive ops (`CALL`/`RET`/`BRX`/`JMX`/`LEPC`).
"""

from __future__ import annotations

import re

from sasskit.audit.engine import AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.ir.model import KernelIR
from sasskit.rewrite.pipeline import (
    RewriteResult,
    Site,
    locate_insn_lines,
    split_inline_label,
)

_PC_SENSITIVE_OPS = frozenset({"CALL", "RET", "PRET", "BRX", "BRXU", "JMX", "JMXU", "LEPC"})
_STOP_OPS = frozenset({"BRA", "BRX", "BRXU", "JMP", "CALL", "RET", "EXIT", "BAR", "BSSY", "BSYNC"})


class PredToBraPass:
    """Convert contiguous single-predicate straight-line blocks (`L >= 4`) to `@!P BRA L_skip`."""

    name: str = "pred-to-bra"
    supported_archs: frozenset[str] = frozenset({"sm_120", "sm_121a", "sm_103a", "sm_100a"})

    def __init__(self, *, min_block_len: int = 4, bridge: CubitBridge | None = None) -> None:
        self.min_block_len = max(4, int(min_block_len))
        self.bridge = bridge

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        _ = plan
        insns = kernel.insns
        if len(insns) < self.min_block_len + 2:
            return []
        if any(ins.base_op.upper() in _PC_SENSITIVE_OPS for ins in insns):
            return []

        runs: list[tuple[int, int, str]] = []
        i = 0
        while i < len(insns):
            g = insns[i].guard
            m_g = re.fullmatch(r"@(!?)P([0-6])", g or "")
            if not m_g or insns[i].base_op.upper() in _STOP_OPS:
                i += 1
                continue
            p_idx = int(m_g.group(2))
            j = i
            ok_run = True
            while j < len(insns) and insns[j].guard == g:
                xj = insns[j]
                if (j > i and xj.label_before) or xj.base_op.upper() in _STOP_OPS:
                    ok_run = False
                    break
                if p_idx in xj.dst_preds():
                    ok_run = False
                    break
                j += 1
            if ok_run and (j - i) >= self.min_block_len and j < len(insns):
                runs.append((i, j, g))  # type: ignore[arg-type]
            i = max(i + 1, j)

        if not runs:
            return []

        s, e, guard = max(runs, key=lambda r: r[1] - r[0])
        return [
            Site(
                insn_idx=s,
                end_idx=e,
                detail=f"Predicated run [{s}:{e}) ({e - s} ops under {guard}) -> skip branch",
                metadata={"guard": guard, "length": e - s},
            )
        ]

    def apply(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult:
        if not sites:
            return RewriteResult(
                pass_name=self.name,
                applied=False,
                sites_found=0,
                sites_applied=0,
                sass_text=kernel.raw_text,
                detail="No contiguous predicated blocks (L >= 4) found.",
            )
        site = sites[0]
        s, e = site.insn_idx, site.end_idx
        guard = str(site.metadata["guard"])
        inv_guard = f"@{guard[2:]}" if guard.startswith("@!") else f"@!{guard[1:]}"

        lines = kernel.raw_text.splitlines()
        insn_lines = locate_insn_lines(kernel.raw_text)
        if len(insn_lines) < len(kernel.insns):
            return RewriteResult(
                pass_name=self.name,
                applied=False,
                sites_found=len(sites),
                sites_applied=0,
                sass_text=kernel.raw_text,
                detail="Line map mismatch; aborted safely.",
            )
        had_nl = kernel.raw_text.endswith("\n")

        used_labels = set(kernel.labels.keys())
        for ins in kernel.insns:
            used_labels.update(ins.label_before)
        lbl_idx = 0
        while f"L_RD8_SKIP_{lbl_idx}" in used_labels:
            lbl_idx += 1
        skip_lbl = f"L_RD8_SKIP_{lbl_idx}"

        first_lno = insn_lines[s]
        after_lno = insn_lines[e]
        body_lnos = {insn_lines[k] for k in range(s, e)}

        out_lines: list[str] = []
        for lno, ln in enumerate(lines):
            if lno == first_lno:
                indent, inline_lbl, body = split_inline_label(ln)
                lbl_pref = f"{inline_lbl}:  " if inline_lbl else ""
                out_lines.append(f"{indent}{lbl_pref}[B------:R-:W-:Y:S05] {inv_guard} BRA {skip_lbl} ;")
                stripped_body = f"{indent}{body}" if inline_lbl else ln
                out_lines.append(re.sub(rf"{re.escape(guard)}\s+", "", stripped_body, count=1))
            elif lno in body_lnos:
                out_lines.append(re.sub(rf"{re.escape(guard)}\s+", "", ln, count=1))
            elif lno == after_lno:
                out_lines.append(f"{skip_lbl}:")
                out_lines.append(ln)
            else:
                out_lines.append(ln)

        new_sass = "\n".join(out_lines) + ("\n" if had_nl else "")
        return RewriteResult(
            pass_name=self.name,
            applied=new_sass != kernel.raw_text,
            sites_found=1,
            sites_applied=1 if new_sass != kernel.raw_text else 0,
            sass_text=new_sass,
            detail=f"Rewrote {e - s}-op {guard} block [{s}:{e}) to {inv_guard} BRA {skip_lbl}",
        )
