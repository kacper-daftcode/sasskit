"""B300 (SM103a) ``FFMA2_R_R_R_R -> FFMA2_R_R_UR_R`` loop-invariant hoist (Note #011).

Eliminates the 6-read RF port wall on ``FFMA2`` loops (3.00 -> 2.00 cy, +50.5%):
- Detects ``FFMA2 Rd, Ra, Rb, Rc ;`` inside a natural loop where ``Rb`` is an even-aligned
  GPR pair defined strictly outside the loop and never written inside the loop.
- Allocates a free even-aligned ``URk:URk+1`` pair.
- Inserts ``R2UR URk, Rb ;`` and ``R2UR UR{k+1}, R{b+1} ;`` in the loop preheader
  (with silicon-safe uniform stall >= 13 and ``Y=0`` on ``S13``, respecting ``dep_latency_sm103a.json``).
- Rewrites the loop-body ``FFMA2`` to ``FFMA2 Rd, Ra, URk, Rc ;`` (verified against
  ``cubit.encode`` on ``sm103a``).
"""

from __future__ import annotations

import re
from dataclasses import replace

from sasskit.audit.engine import AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.ir.model import ControlWord, KernelIR, SassInsn
from sasskit.rewrite.pipeline import (
    RewriteResult,
    Site,
    find_free_ur_pair,
    format_insn_body,
    format_insn_line,
    locate_insn_lines,
    rewrite_insn_lines,
    split_inline_label,
    try_encode,
)

_GPR_HEAD_RE = re.compile(r"^R(\d+)\b")
_RC_RE = re.compile(r"^(-?)R(\d+)(.*)$")


def _extract_plain_even_gpr(op: str) -> int | None:
    """Return even GPR index if ``op`` is an un-negated, non-abs, direct GPR (not RZ/UR)."""
    tok = op.strip()
    if tok.startswith(("-", "|", "!", "~", "[", "desc[", "c[", "tmem[", "UR", "RZ")):
        return None
    m = _GPR_HEAD_RE.match(tok)
    if not m:
        return None
    r = int(m.group(1))
    if r >= 254 or r % 2 != 0:
        return None
    return r


def _clean_ra_for_ur_form(ra_op: str) -> str | None:
    """Validate & normalize Ra for ``FFMA2_R_R_UR_R`` (no neg/abs/reuse fields on Ra)."""
    tok = ra_op.strip()
    if tok.startswith(("-", "|", "!", "~")) or ".reuse" in tok or tok.upper().startswith("UR"):
        return None
    m = _GPR_HEAD_RE.match(tok)
    if not m:
        return None
    r = int(m.group(1))
    if r >= 254:
        return None
    # Keep plain R{r} (or R{r}.F32x2.HI_LO) — both encode identically in FFMA2_R_R_UR_R
    if ".LO_HI" in tok.upper() or ".NP" in tok.upper() or (".F32" in tok.upper() and ".F32X2" not in tok.upper()):
        return None
    return f"R{r}"


def _clean_rc_for_ur_form(rc_op: str) -> str | None:
    """Validate & normalize Rc for ``FFMA2_R_R_UR_R`` (supports optional ``-`` and ``.reuse``)."""
    tok = rc_op.strip()
    if "|" in tok or tok.upper().startswith(("UR", "-UR")):
        return None
    m = _RC_RE.match(tok)
    if not m:
        return None
    neg, r_str, rest = m.groups()
    r = int(r_str)
    if r >= 254:
        return None
    has_reuse = ".reuse" in rest
    suffix = ".reuse" if has_reuse else ""
    return f"{neg}R{r}{suffix}"


def _preheader_sync_for_pair(
    kernel: KernelIR,
    header_idx: int,
    rb: int,
) -> tuple[int, int | None]:
    """Check if ``Rb``/``Rb+1`` was defined right before ``header_idx`` by a load or short-stall op.

    Returns ``(wait_mask_for_r2ur, bump_stall_insn_idx_or_none)``.
    """
    pair = {rb, rb + 1}
    wait_mask = 0
    bump_idx: int | None = None
    acc_cycles = 0

    for j in range(header_idx - 1, max(-1, header_idx - 10), -1):
        ins = kernel.insns[j]
        if ins.ctrl is not None:
            acc_cycles += ins.ctrl.stall
        dsts = set(ins.dst_gprs())
        if dsts & pair:
            if ins.ctrl is not None and ins.ctrl.write_bar is not None:
                wb = ins.ctrl.write_bar
                # Check if any instruction between j+1 and header_idx already waited on wb
                already_waited = any(
                    kernel.insns[k].ctrl is not None and (kernel.insns[k].ctrl.wait_mask & (1 << wb))
                    for k in range(j + 1, header_idx)
                )
                if not already_waited:
                    wait_mask |= 1 << wb
            elif ins.ctrl is not None and acc_cycles < 5 and j == header_idx - 1:
                bump_idx = j
            break

    return wait_mask, bump_idx


class B300Ffma2UrPass:
    """Hoist loop-invariant ``Rb`` pairs of ``FFMA2`` via ``R2UR`` to ``FFMA2_R_R_UR_R``."""

    name: str = "b300-ffma2-ur"
    supported_archs: frozenset[str] = frozenset({"sm_103a", "sm_100a"})

    def __init__(self, *, bridge: CubitBridge | None = None) -> None:
        self.bridge = bridge

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        if not kernel.loops:
            return []

        sites: list[Site] = []
        reserved_urs: set[int] = set()

        for lp in kernel.loops:
            loop_body_set = set(lp.body_insns)
            written_in_loop: set[int] = set()
            for i in lp.body_insns:
                written_in_loop.update(kernel.insns[i].dst_gprs())

            defined_before: set[int] = set()
            defined_after: set[int] = set()
            for ins in kernel.insns:
                if ins.idx in loop_body_set:
                    continue
                if ins.idx < lp.header:
                    defined_before.update(ins.dst_gprs())
                else:
                    defined_after.update(ins.dst_gprs())

            # Group candidate FFMA2 instructions by their loop-invariant Rb register
            by_rb: dict[int, list[tuple[int, str, str]]] = {}
            for i in lp.body_insns:
                ins = kernel.insns[i]
                if ins.base_op.upper() != "FFMA2" or ins.guard is not None or len(ins.operands) != 4:
                    continue
                rb = _extract_plain_even_gpr(ins.operands[2])
                if rb is None:
                    continue
                # Must be strictly loop-invariant (neither Rb nor Rb+1 written in loop)
                if rb in written_in_loop or (rb + 1) in written_in_loop:
                    continue
                # Must be defined before the loop (or entry-live and not only defined after the loop)
                if lp.header > 0 and rb not in defined_before and (rb + 1) not in defined_before:
                    if rb in defined_after or (rb + 1) in defined_after:
                        continue
                ra_clean = _clean_ra_for_ur_form(ins.operands[1])
                rc_clean = _clean_rc_for_ur_form(ins.operands[3])
                if ra_clean is None or rc_clean is None:
                    continue
                by_rb.setdefault(rb, []).append((i, ra_clean, rc_clean))

            for rb, group in sorted(by_rb.items()):
                free_ur = find_free_ur_pair(
                    kernel,
                    self.bridge,
                    min_ur=4,
                    max_ur=60,
                    exclude=reserved_urs,
                )
                if free_ur is None:
                    break

                # Verify R2UR pair and rewritten FFMA2 instructions encode cleanly on sm103a
                if not (
                    try_encode(self.bridge, f"R2UR UR{free_ur}, R{rb}", kernel.arch)
                    and try_encode(self.bridge, f"R2UR UR{free_ur + 1}, R{rb + 1}", kernel.arch)
                ):
                    continue

                verified_insns: list[tuple[int, str, str]] = []
                for idx, ra_clean, rc_clean in group:
                    ins = kernel.insns[idx]
                    rd_tok = ins.operands[0].strip()
                    cand_body = format_insn_body(None, "FFMA2", (rd_tok, ra_clean, f"UR{free_ur}", rc_clean))
                    if try_encode(self.bridge, cand_body, kernel.arch):
                        verified_insns.append((idx, ra_clean, rc_clean))

                if not verified_insns:
                    continue

                reserved_urs.update({free_ur, free_ur + 1})
                sites.append(
                    Site(
                        insn_idx=lp.header,
                        end_idx=lp.end,
                        detail=(
                            f"Hoist loop-invariant R{rb}:R{rb + 1} -> UR{free_ur}:UR{free_ur + 1} "
                            f"via R2UR before insn[{lp.header}] for {len(verified_insns)} FFMA2 site(s)."
                        ),
                        metadata={
                            "loop_header": lp.header,
                            "rb": rb,
                            "ur": free_ur,
                            "ffma2_sites": [
                                {"idx": idx, "ra": ra_c, "rc": rc_c}
                                for idx, ra_c, rc_c in verified_insns
                            ],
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
                detail="No loop-invariant FFMA2 Rb pairs eligible for R2UR hoisting.",
            )

        lines = kernel.raw_text.splitlines()
        insn_lines = locate_insn_lines(kernel.raw_text)
        is_frozen = any(ins.is_frozen for ins in kernel.insns)

        replacements: dict[int, list[str]] = {}
        insertions_before_label: dict[int, list[str]] = {}
        ffma2_rewritten = 0

        for s in sites:
            header = int(s.metadata["loop_header"])
            rb = int(s.metadata["rb"])
            ur = int(s.metadata["ur"])
            ffma2_list = s.metadata["ffma2_sites"]

            hdr_indent, _, _ = split_inline_label(lines[insn_lines[header]])
            if not hdr_indent:
                hdr_indent = "    "

            if is_frozen:
                wait_mask, bump_idx = _preheader_sync_for_pair(kernel, header, rb)
                if bump_idx is not None and bump_idx not in replacements:
                    b_ins = kernel.insns[bump_idx]
                    if b_ins.ctrl is not None and b_ins.ctrl.stall < 5:
                        b_indent, b_lbl, _ = split_inline_label(lines[insn_lines[bump_idx]])
                        new_b_ctrl = replace(b_ins.ctrl, stall=5)
                        replacements[bump_idx] = [
                            format_insn_line(
                                new_b_ctrl,
                                b_ins.guard,
                                b_ins.opcode_full,
                                b_ins.operands,
                                indent=b_indent,
                                inline_label=b_lbl,
                            )
                        ]

                # S01 + S13 (Y=0 on S13 -> 0 OPEX) satisfies R2UR -> vector (10 cy) & stage0 (13 cy)
                c0 = ControlWord(wait_mask=wait_mask, read_bar=None, write_bar=None, yield_flag=True, stall=1)
                c1 = ControlWord(wait_mask=0, read_bar=None, write_bar=None, yield_flag=False, stall=13)
                hoist_lines = [
                    format_insn_line(c0, None, "R2UR", (f"UR{ur}", f"R{rb}"), indent=hdr_indent),
                    format_insn_line(c1, None, "R2UR", (f"UR{ur + 1}", f"R{rb + 1}"), indent=hdr_indent),
                ]
            else:
                hoist_lines = [
                    format_insn_line(None, None, "R2UR", (f"UR{ur}", f"R{rb}"), indent=hdr_indent),
                    format_insn_line(None, None, "R2UR", (f"UR{ur + 1}", f"R{rb + 1}"), indent=hdr_indent),
                ]

            insertions_before_label.setdefault(header, []).extend(hoist_lines)

            for item in ffma2_list:
                idx = int(item["idx"])
                ra_c = str(item["ra"])
                rc_c = str(item["rc"])
                ins = kernel.insns[idx]
                rd_tok = ins.operands[0].strip()
                indent, inline_lbl, _ = split_inline_label(lines[insn_lines[idx]])
                replacements[idx] = [
                    format_insn_line(
                        ins.ctrl,
                        None,
                        "FFMA2",
                        (rd_tok, ra_c, f"UR{ur}", rc_c),
                        indent=indent,
                        inline_label=inline_lbl,
                    )
                ]
                ffma2_rewritten += 1

        new_sass = rewrite_insn_lines(
            kernel.raw_text,
            replacements,
            insertions_before_label=insertions_before_label,
        )
        return RewriteResult(
            pass_name=self.name,
            applied=True,
            sites_found=len(sites),
            sites_applied=ffma2_rewritten,
            sass_text=new_sass,
            detail=f"Hoisted {len(sites)} loop-invariant pair(s) via R2UR across {ffma2_rewritten} FFMA2 site(s).",
        )
