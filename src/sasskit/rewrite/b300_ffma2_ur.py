"""B300 (SM103a) ``FFMA2_R_R_R_R -> FFMA2_R_R_UR_R`` loop-invariant hoist (Note #011).

Eliminates the 6-read RF port wall on ``FFMA2`` loops (3.00 -> 2.00 cy, +50.5%):
- Detects ``FFMA2 Rd, Ra, Rb, Rc ;`` inside a natural loop where EITHER ``Rb`` (`operands[2]`)
  OR ``Ra`` (`operands[1]`, safely commuted since FP32 multiply is commutative) is a
  loop-invariant GPR pair (``R{b}:R{b+1}``) or scalar ``.F32`` broadcast (``R{b}.F32``)
  defined strictly outside the loop and never written inside the loop.
- Allocates a free even-aligned ``URk:URk+1`` pair (for ``.F32x2`` pairs) or single ``URk``
  (for scalar ``.F32`` broadcasts).
- Inserts ``R2UR`` in the loop preheader (via zero-shift NOP scavenging when available, else
  pre-label insertion with silicon-safe uniform stall >= 13 and ``Y=0`` on ``S13``).
- Rewrites the loop-body ``FFMA2`` to ``FFMA2 Rd, Ra_vec, URk[.F32], Rc ;`` (verified against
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
    find_free_ur,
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
_REUSE_RE = re.compile(r"\.reuse\b", re.IGNORECASE)
_PC_SENSITIVE_OPS = frozenset({"CALL", "RET", "PRET", "BRX", "BRXU", "JMX", "JMXU", "LEPC"})


def _extract_plain_even_gpr(op: str) -> int | None:
    """Return even GPR index if ``op`` is an un-negated, non-abs, direct GPR (not RZ/UR)."""
    tok = _REUSE_RE.sub("", op.strip())
    if tok.startswith(("-", "|", "!", "~", "[", "desc[", "c[", "tmem[", "UR", "RZ")):
        return None
    m = _GPR_HEAD_RE.match(tok)
    if not m:
        return None
    r = int(m.group(1))
    if r >= 254 or r % 2 != 0:
        return None
    return r


def _classify_hoistable_mul_operand(op: str) -> tuple[int, bool] | None:
    """Classify a multiplicand operand (``Ra`` or ``Rb``) as hoistable ``(gpr, is_scalar_f32)``.

    - ``R{r}.F32`` (with optional ``.reuse``): single 32-bit scalar broadcast (``r`` even or odd, ``< 255``).
    - Plain ``R{r}`` or ``R{r}.F32x2.HI_LO`` (with optional ``.reuse``): 64-bit even pair (``r`` even, ``< 254``).
    Rejects negated/abs/special operands and unsupported ``.LO_HI`` / ``.NP`` modifiers.
    """
    tok = _REUSE_RE.sub("", op.strip())
    if tok.startswith(("-", "|", "!", "~", "[", "desc[", "c[", "tmem[", "UR", "RZ")):
        return None
    tok_u = tok.upper()
    if ".LO_HI" in tok_u or ".NP" in tok_u:
        return None
    m = _GPR_HEAD_RE.match(tok)
    if not m:
        return None
    r = int(m.group(1))
    is_scalar_f32 = ".F32" in tok_u and ".F32X2" not in tok_u
    if is_scalar_f32:
        if r >= 255:
            return None
        return (r, True)
    if r >= 254 or r % 2 != 0:
        return None
    return (r, False)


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


def _preheader_sync_for_regs(
    kernel: KernelIR,
    header_idx: int,
    regs: tuple[int, ...],
) -> tuple[int, int | None]:
    """Check if ``regs`` were defined right before ``header_idx`` by a load or short-stall op.

    Returns ``(wait_mask_for_r2ur, bump_stall_insn_idx_or_none)``.
    """
    reg_set = set(regs)
    wait_mask = 0
    bump_idx: int | None = None
    acc_cycles = 0

    for j in range(header_idx - 1, max(-1, header_idx - 10), -1):
        ins = kernel.insns[j]
        if ins.ctrl is not None:
            acc_cycles += ins.ctrl.stall
        dsts = set(ins.dst_gprs())
        if dsts & reg_set:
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


def _preheader_sync_for_pair(
    kernel: KernelIR,
    header_idx: int,
    rb: int,
) -> tuple[int, int | None]:
    return _preheader_sync_for_regs(kernel, header_idx, (rb, rb + 1))


def _pre_raw_guarded_indices(kernel: KernelIR) -> set[int]:
    guarded: set[int] = set()
    for ins in kernel.insns:
        if ins.base_op.lower().startswith("__raw__") or "__raw__0x" in ins.raw_line.lower():
            r_blk = kernel.block_of(ins.idx)
            lo = max(0, ins.idx - 16)
            if r_blk is not None:
                lo = max(lo, r_blk.start)
            guarded.update(range(lo, ins.idx))
    return guarded


def _find_preheader_nops(
    kernel: KernelIR,
    header_idx: int,
    needed: int,
    blocked_idxs: set[int],
) -> list[int]:
    """Find ``needed`` contiguous safe NOPs directly before ``header_idx`` (0 offset shift)."""
    label_idxs = set(kernel.labels.values())
    slots: list[int] = []
    for idx in range(header_idx - 1, -1, -1):
        ins = kernel.insns[idx]
        if idx in blocked_idxs or idx in label_idxs or ins.label_before:
            break
        if (
            ins.base_op.upper() == "NOP"
            and ins.guard is None
            and (
                ins.ctrl is None
                or (ins.ctrl.wait_mask == 0 and ins.ctrl.read_bar is None and ins.ctrl.write_bar is None)
            )
        ):
            slots.append(idx)
            if len(slots) == needed:
                slots.reverse()
                return slots
        else:
            break
    return []


class B300Ffma2UrPass:
    """Hoist loop-invariant ``Rb`` or ``Ra`` (commuted) of ``FFMA2`` via ``R2UR`` to ``FFMA2_R_R_UR_R``."""

    name: str = "b300-ffma2-ur"
    supported_archs: frozenset[str] = frozenset({"sm_103a", "sm_100a"})

    def __init__(self, *, bridge: CubitBridge | None = None) -> None:
        self.bridge = bridge

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        if not kernel.loops:
            return []

        has_pc_sensitive = any(ins.base_op.upper() in _PC_SENSITIVE_OPS for ins in kernel.insns)
        has_opaque_raw = "__raw__" in kernel.raw_text.lower()
        pre_raw_guarded = _pre_raw_guarded_indices(kernel)

        sites: list[Site] = []
        reserved_urs: set[int] = set()
        handled_ffma2: set[int] = set()
        claimed_nops: set[int] = set()

        # Process innermost loops first so inner loop-invariant operands hoist cleanly
        ordered_loops = sorted(kernel.loops, key=lambda lp: (-lp.depth, lp.start))

        for lp in ordered_loops:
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

            def _is_loop_invariant(span: tuple[int, ...]) -> bool:
                if any(r in written_in_loop for r in span):
                    return False
                if lp.header > 0 and not any(r in defined_before for r in span):
                    if any(r in defined_after for r in span):
                        return False
                return True

            # Group candidate FFMA2 instructions by (hoisted_gpr, is_scalar_f32):
            # checks BOTH Rb (operands[2]) AND Ra (operands[1], commuting Ra <-> Rb safely).
            by_key: dict[tuple[int, bool], list[tuple[int, str, str, bool]]] = {}
            for i in lp.body_insns:
                if i in handled_ffma2 or i in pre_raw_guarded:
                    continue
                ins = kernel.insns[i]
                if ins.base_op.upper() != "FFMA2" or ins.guard is not None or len(ins.operands) != 4:
                    continue
                rc_clean = _clean_rc_for_ur_form(ins.operands[3])
                if rc_clean is None:
                    continue

                # 1. Check Rb (operands[2]) directly
                matched: tuple[int, bool, str, bool] | None = None
                cand_b = _classify_hoistable_mul_operand(ins.operands[2])
                if cand_b is not None:
                    reg_b, is_sc_b = cand_b
                    span_b = (reg_b,) if is_sc_b else (reg_b, reg_b + 1)
                    ra_clean = _clean_ra_for_ur_form(ins.operands[1])
                    if ra_clean is not None and _is_loop_invariant(span_b):
                        matched = (reg_b, is_sc_b, ra_clean, False)

                # 2. Otherwise check Ra (operands[1]) and commute Ra <-> Rb when safe
                if matched is None:
                    cand_a = _classify_hoistable_mul_operand(ins.operands[1])
                    if cand_a is not None:
                        reg_a, is_sc_a = cand_a
                        span_a = (reg_a,) if is_sc_a else (reg_a, reg_a + 1)
                        new_ra_clean = _clean_ra_for_ur_form(ins.operands[2])
                        if new_ra_clean is not None and _is_loop_invariant(span_a):
                            matched = (reg_a, is_sc_a, new_ra_clean, True)

                if matched is not None:
                    reg_h, is_sc, vec_ra, commuted = matched
                    by_key.setdefault((reg_h, is_sc), []).append((i, vec_ra, rc_clean, commuted))

            for (reg_h, is_sc), group in sorted(by_key.items()):
                if is_sc:
                    free_ur = find_free_ur(
                        kernel,
                        self.bridge,
                        min_ur=4,
                        max_ur=62,
                        exclude=reserved_urs,
                    )
                    if free_ur is None:
                        continue
                    if not try_encode(self.bridge, f"R2UR UR{free_ur}, R{reg_h}", kernel.arch):
                        continue
                    ur_operand = f"UR{free_ur}.F32"
                    hoist_regs = (reg_h,)
                    need_nops = 1
                else:
                    free_ur = find_free_ur_pair(
                        kernel,
                        self.bridge,
                        min_ur=4,
                        max_ur=60,
                        exclude=reserved_urs,
                    )
                    if free_ur is None:
                        continue
                    if not (
                        try_encode(self.bridge, f"R2UR UR{free_ur}, R{reg_h}", kernel.arch)
                        and try_encode(self.bridge, f"R2UR UR{free_ur + 1}, R{reg_h + 1}", kernel.arch)
                    ):
                        continue
                    ur_operand = f"UR{free_ur}"
                    hoist_regs = (reg_h, reg_h + 1)
                    need_nops = 2

                verified_insns: list[tuple[int, str, str, bool]] = []
                for idx, ra_clean, rc_clean, commuted in group:
                    ins = kernel.insns[idx]
                    rd_tok = ins.operands[0].strip()
                    cand_body = format_insn_body(None, "FFMA2", (rd_tok, ra_clean, ur_operand, rc_clean))
                    if try_encode(self.bridge, cand_body, kernel.arch):
                        verified_insns.append((idx, ra_clean, rc_clean, commuted))

                if not verified_insns:
                    continue

                wait_mask, _bump_idx = _preheader_sync_for_regs(kernel, lp.header, hoist_regs)
                scav_slots: list[int] = []
                if wait_mask == 0:
                    scav_slots = _find_preheader_nops(
                        kernel,
                        lp.header,
                        need_nops,
                        blocked_idxs=claimed_nops | pre_raw_guarded,
                    )
                if (has_pc_sensitive or has_opaque_raw) and len(scav_slots) < need_nops:
                    continue

                if scav_slots:
                    claimed_nops.update(scav_slots)
                if is_sc:
                    reserved_urs.add(free_ur)
                else:
                    reserved_urs.update({free_ur, free_ur + 1})
                handled_ffma2.update(idx for idx, _, _, _ in verified_insns)

                commuted_cnt = sum(1 for _, _, _, comm in verified_insns if comm)
                reg_desc = f"R{reg_h}.F32 -> UR{free_ur}.F32" if is_sc else f"R{reg_h}:R{reg_h + 1} -> UR{free_ur}:UR{free_ur + 1}"
                comm_note = f" ({commuted_cnt} commuted Ra<->Rb)" if commuted_cnt else ""
                sites.append(
                    Site(
                        insn_idx=lp.header,
                        end_idx=lp.end,
                        detail=(
                            f"Hoist loop-invariant {reg_desc} via R2UR before insn[{lp.header}] "
                            f"for {len(verified_insns)} FFMA2 site(s){comm_note}."
                        ),
                        metadata={
                            "loop_header": lp.header,
                            "rb": reg_h,
                            "is_scalar": is_sc,
                            "ur": free_ur,
                            "ur_operand": ur_operand,
                            "commuted_count": commuted_cnt,
                            "scavenged_slots": scav_slots,
                            "ffma2_sites": [
                                {"idx": idx, "ra": ra_c, "rc": rc_c, "commuted": comm}
                                for idx, ra_c, rc_c, comm in verified_insns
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
                detail="No loop-invariant FFMA2 Ra/Rb operands eligible for R2UR hoisting.",
            )

        lines = kernel.raw_text.splitlines()
        insn_lines = locate_insn_lines(kernel.raw_text)
        is_frozen = any(ins.is_frozen for ins in kernel.insns)

        replacements: dict[int, list[str]] = {}
        insertions_before_label: dict[int, list[str]] = {}
        ffma2_rewritten = 0
        commuted_total = 0

        for s in sites:
            header = int(s.metadata["loop_header"])
            rb = int(s.metadata["rb"])
            is_sc = bool(s.metadata.get("is_scalar", False))
            ur = int(s.metadata["ur"])
            ur_operand = str(s.metadata.get("ur_operand") or (f"UR{ur}.F32" if is_sc else f"UR{ur}"))
            scav_slots: list[int] = list(s.metadata.get("scavenged_slots", []))
            ffma2_list = s.metadata["ffma2_sites"]

            hdr_indent, _, _ = split_inline_label(lines[insn_lines[header]])
            if not hdr_indent:
                hdr_indent = "    "

            hoist_regs = (rb,) if is_sc else (rb, rb + 1)
            if is_frozen:
                wait_mask, bump_idx = _preheader_sync_for_regs(kernel, header, hoist_regs)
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

                # S13 (Y=0 -> 0 OPEX) satisfies R2UR -> vector (10 cy) & stage0 (12-13 cy)
                if is_sc:
                    c_sc = ControlWord(wait_mask=wait_mask, read_bar=None, write_bar=None, yield_flag=False, stall=13)
                    hoist_lines = [
                        format_insn_line(c_sc, None, "R2UR", (f"UR{ur}", f"R{rb}"), indent=hdr_indent),
                    ]
                else:
                    c0 = ControlWord(wait_mask=wait_mask, read_bar=None, write_bar=None, yield_flag=True, stall=1)
                    c1 = ControlWord(wait_mask=0, read_bar=None, write_bar=None, yield_flag=False, stall=13)
                    hoist_lines = [
                        format_insn_line(c0, None, "R2UR", (f"UR{ur}", f"R{rb}"), indent=hdr_indent),
                        format_insn_line(c1, None, "R2UR", (f"UR{ur + 1}", f"R{rb + 1}"), indent=hdr_indent),
                    ]
            else:
                if is_sc:
                    hoist_lines = [
                        format_insn_line(None, None, "R2UR", (f"UR{ur}", f"R{rb}"), indent=hdr_indent),
                    ]
                else:
                    hoist_lines = [
                        format_insn_line(None, None, "R2UR", (f"UR{ur}", f"R{rb}"), indent=hdr_indent),
                        format_insn_line(None, None, "R2UR", (f"UR{ur + 1}", f"R{rb + 1}"), indent=hdr_indent),
                    ]

            if len(scav_slots) == len(hoist_lines) and all(sl not in replacements for sl in scav_slots):
                for slot_idx, hline in zip(scav_slots, hoist_lines):
                    s_indent, s_lbl, _ = split_inline_label(lines[insn_lines[slot_idx]])
                    replacements[slot_idx] = [f"{s_indent}{s_lbl}: {hline.lstrip()}" if s_lbl else hline]
            else:
                insertions_before_label.setdefault(header, []).extend(hoist_lines)

            for item in ffma2_list:
                idx = int(item["idx"])
                ra_c = str(item["ra"])
                rc_c = str(item["rc"])
                if item.get("commuted"):
                    commuted_total += 1
                ins = kernel.insns[idx]
                rd_tok = ins.operands[0].strip()
                indent, inline_lbl, _ = split_inline_label(lines[insn_lines[idx]])
                replacements[idx] = [
                    format_insn_line(
                        ins.ctrl,
                        None,
                        "FFMA2",
                        (rd_tok, ra_c, ur_operand, rc_c),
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
        comm_note = f" ({commuted_total} commuted Ra<->Rb)" if commuted_total else ""
        return RewriteResult(
            pass_name=self.name,
            applied=True,
            sites_found=len(sites),
            sites_applied=ffma2_rewritten,
            sass_text=new_sass,
            detail=(
                f"Hoisted {len(sites)} loop-invariant operand(s) via R2UR "
                f"across {ffma2_rewritten} FFMA2 site(s){comm_note}."
            ),
        )
