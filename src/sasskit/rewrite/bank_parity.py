"""Track I: Blackwell 2-Bank RF Parity Recoloring (`IMAD.WIDE EE/OO -> EO`, BWM #024).

Fixes `IMAD.WIDE` same-parity `(src0, src1)` 2-bank RF conflicts (4->5c wall + 43/35 pJ
collector-hold energy) strictly inside the kernel's existing `.regcount` / `.reg` envelope
(respecting SM120 BUG-040 +2 shadow register headroom -> zero occupancy penalty!).

Allocates an unused opposite-parity GPR, inserts `MOV R_opp, R_orig` in the loop preheader
(using in-place NOP scavenging when available for zero offset shift), and rewrites the
conflicting loop-invariant source operand (`EE/OO -> EO`).
"""

from __future__ import annotations

import re

from sasskit.audit.engine import AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.ir.model import KernelIR, SassInsn, parse_frozen_sass
from sasskit.rewrite.pipeline import (
    RewriteResult,
    Site,
    locate_insn_lines,
    scavenge_or_insert_before_insn,
    split_inline_label,
)
from sasskit.rewrite.udp_offload import _get_loop_spans

_PC_SENSITIVE_OPS = frozenset({"CALL", "RET", "PRET", "BRX", "BRXU", "JMX", "JMXU", "LEPC"})
_GPR_RE = re.compile(r"\bR(\d+)\b")


def _max_legal_gpr(kernel: KernelIR) -> int:
    """Maximum legal GPR index strictly inside `.reg` / `.regcount` (preserving BUG-040 +2 shadow)."""
    max_r = 250
    for d in kernel.directives:
        m = re.search(r"\.reg\b[^\n]*R\d+-R(\d+)", d)
        if m:
            max_r = min(max_r, int(m.group(1)))
    if kernel.regcount is not None and kernel.regcount > 4:
        max_r = min(max_r, int(kernel.regcount) - 3)
    return max(0, max_r)


def _used_gprs(kernel: KernelIR) -> set[int]:
    used: set[int] = set()
    for ins in kernel.insns:
        used.update(ins.dst_gprs())
        used.update(ins.src_gprs())
        for op in ins.operands:
            for m in _GPR_RE.finditer(op):
                r = int(m.group(1))
                if r < 255:
                    used.add(r)
    return used


def _src_reg_ports(ins: SassInsn) -> list[tuple[int, bool]]:
    """Return ordered source GPR `(reg, has_reuse)` list after skipping destination and predicates."""
    out: list[tuple[int, bool]] = []
    dst_skipped = False
    for tok in ins.operands:
        t = tok.strip()
        if re.fullmatch(r"!?(?:UP|P)(?:T|\d+)", t):
            continue
        m = re.search(r"\bR(\d+)(\.reuse)?\b", t)
        if not m:
            continue
        r = int(m.group(1))
        if not dst_skipped:
            dst_skipped = True
            continue
        if r < 255:
            out.append((r, bool(m.group(2))))
    return out


class BankParityPass:
    """Recolor loop-invariant `IMAD.WIDE` same-parity sources (`EE/OO -> EO`) within `.regcount`."""

    name: str = "bank-parity"
    supported_archs: frozenset[str] = frozenset({"sm_120", "sm_121a", "sm_103a", "sm_100a"})

    def __init__(self, *, bridge: CubitBridge | None = None) -> None:
        self.bridge = bridge

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        _ = plan
        insns = kernel.insns
        loops = _get_loop_spans(kernel)
        if not loops:
            return []

        has_pc_sens = any(ins.base_op.upper() in _PC_SENSITIVE_OPS for ins in insns)
        used_r = _used_gprs(kernel)
        max_r = _max_legal_gpr(kernel)
        lines = kernel.raw_text.splitlines()
        insn_lines = locate_insn_lines(kernel.raw_text)
        if len(insn_lines) < len(insns):
            return []
        had_nl = kernel.raw_text.endswith("\n")

        for ls, le, _depth in loops[:2]:
            body = insns[ls:le]
            written_in_loop: set[int] = set()
            for x in body:
                written_in_loop.update(x.dst_gprs())

            conflict_targets: dict[int, list[tuple[SassInsn, int]]] = {}
            for x in body:
                if x.base_op.upper() == "IMAD" and ".WIDE" in x.opcode_full.upper():
                    ports = _src_reg_ports(x)
                    if len(ports) >= 2:
                        (r0, ru0), (r1, ru1) = ports[0], ports[1]
                        if not ru0 and not ru1 and (r0 & 1) == (r1 & 1):
                            if r1 not in written_in_loop:
                                conflict_targets.setdefault(r1, []).append((x, 1))
                            elif r0 not in written_in_loop:
                                conflict_targets.setdefault(r0, []).append((x, 0))

            if not conflict_targets:
                continue

            out_lines = list(lines)
            alloc_r = set(used_r)
            preheader: list[str] = []
            rewritten = 0

            for orig_r, sites in sorted(conflict_targets.items(), key=lambda kv: len(kv[1]), reverse=True):
                need_parity = 1 - (orig_r & 1)
                free_opp = next((r for r in range(2, max_r + 1) if (r & 1) == need_parity and r not in alloc_r), None)
                if free_opp is None:
                    continue
                alloc_r.add(free_opp)
                preheader.append(f"    [B------:R-:W-:Y:S06] MOV R{free_opp}, R{orig_r} ;")
                for x, src_slot in sites:
                    toks = list(x.operands)
                    gpr_seen = -1
                    dst_skipped = False
                    for ti, tok in enumerate(toks):
                        if re.fullmatch(r"!?(?:UP|P)(?:T|\d+)", tok):
                            continue
                        if re.search(r"\bR\d+\b", tok):
                            if not dst_skipped:
                                dst_skipped = True
                                continue
                            gpr_seen += 1
                            if gpr_seen == src_slot and re.fullmatch(rf"R{orig_r}(?:\.reuse)?", tok):
                                toks[ti] = tok.replace(f"R{orig_r}", f"R{free_opp}", 1)
                                rewritten += 1
                                break
                    ctrl = x.ctrl.format() if x.ctrl is not None else "[B------:R-:W-:Y:S01]"
                    lno = insn_lines[x.idx]
                    indent, inline_lbl, _ = split_inline_label(out_lines[lno])
                    lbl_pref = f"{inline_lbl}:  " if inline_lbl else ""
                    out_lines[lno] = f"{indent}{lbl_pref}{ctrl} {x.opcode_full} {', '.join(toks)} ;"

            if rewritten > 0 and preheader:
                text_eo = "\n".join(out_lines) + ("\n" if had_nl else "")
                k_eo = parse_frozen_sass(text_eo, arch=kernel.arch)[0]
                final_eo, _scav = scavenge_or_insert_before_insn(
                    text_eo, k_eo, ls, preheader, allow_insert=not has_pc_sens
                )
                if final_eo is not None and final_eo != kernel.raw_text:
                    return [
                        Site(
                            insn_idx=ls,
                            end_idx=le,
                            detail=f"Bank parity recolor (IMAD.WIDE EE/OO->EO): {rewritten} site(s), {len(preheader)} copy(ies)",
                            metadata={"rewritten_sass": final_eo, "rewritten": rewritten},
                        )
                    ]

        return []

    def apply(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult:
        if not sites:
            return RewriteResult(
                pass_name=self.name,
                applied=False,
                sites_found=0,
                sites_applied=0,
                sass_text=kernel.raw_text,
                detail="No IMAD.WIDE bank-parity conflicts found.",
            )
        site = sites[0]
        new_sass = str(site.metadata.get("rewritten_sass", kernel.raw_text))
        count = int(site.metadata.get("rewritten", 0))
        changed = new_sass != kernel.raw_text and count > 0
        return RewriteResult(
            pass_name=self.name,
            applied=changed,
            sites_found=count,
            sites_applied=count if changed else 0,
            sass_text=new_sass if changed else kernel.raw_text,
            detail=site.detail,
        )
