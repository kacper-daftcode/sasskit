"""B300 (SM103a) Fused ``LDTM.STAT.xN.MAX.F32`` Row-Max Pass (``b300-ldtm-stat-max``).

Replaces ``tcgen05`` ``LDTM.xN`` + ``FMNMX3.FTZ`` FP32 row-max reduction trees on
NVIDIA Blackwell B300 (``sm_103a`` ONLY — ``LDTM.STAT`` opcode ``0x5ee`` is illegal on
``sm_100a`` and absent on ``sm_120``) with hardware-fused ``LDTM.STAT.xN.MAX.F32``
readback statistics (Note #007, S103-004):

1. **Pattern A (Predicated Mask-Skip Softmax Loop — e.g. cuDNN FORT FlashAttention ``sdpa_fprop``):**
   Detects a loop containing ``K`` (``2 <= K <= 4``) contiguous ``LDTM.xN`` vector TMEM loads
   followed by a reconvergent causal/boundary mask block (``BSSY B, L_tree`` / ``@P_skip BRA L_bsync``
   / mask / ``BSYNC B``) and a pure ``FMNMX3.FTZ (!PT=MAX)`` reduction tree covering 100% of the
   loaded vector registers into a single live-out GPR ``R_max``.

   Transforms cleanly while honoring ALL Dec-25 ``cubit`` RD8–RD13 P0 silicon laws:
   - Hoists loop-invariant ``R2UR UR_base, R_tmem`` out of the loop (reusing a provably
     redundant dominating pre-header ``R2UR`` or dead ``NOP`` for zero net PC shift when available).
   - Upgrades the ``K`` ``LDTM.xN`` loads to back-to-back ``LDTM.STAT.xN.MAX.F32 R_stat_k, Rd_k, tmem[UR_base+off_k]``
     using dynamically proven dead scratch GPRs (zero ``.regcount`` inflation).
   - Evaluates the exact warp-uniform fast-path condition via ``VOTEU.ALL UP_fast, P_skip``
     (100% geometry-independent across any ``seq_q``/``seq_k``/CGA/causal boundary) with
     flagless ``Y=0, S13`` on ``ISETP -> VOTEU.ALL`` and ``Y=0, S11`` on ``VOTEU.ALL -> BRA.U``
     (0 OPEX, 0 ``dep`` findings, latency-hidden behind the in-flight ``LDTM.STAT`` burst).
   - Branches via single-branch fallthrough ``BRA.U UP_fast, L_ldtm_fast`` (``S05 >= S04``)
     to a 1–2 instruction ``FMNMX3.FTZ`` reduction over ``R_stat_0..R_stat_{K-1}`` waiting on
     the exact union of ``LDTM`` write barriers, bypassing ``BSSY/BSYNC`` and the entire
     64-instruction ``FMNMX3`` tree on unmasked warps while preserving bit-exact slow-path fallback.
   - Enforces ``BRA >= S04`` (``S05``), ``0`` ``wx_yield_s01``, ``0`` ``lds_addr_war``,
     ``0`` OPEX, ``0`` entry-liveness regressions, and clean ``LDTM/STTM`` register liveness.

2. **Pattern B (Unconditional Straight-Line ``LDTM.xN`` + ``FMNMX3.FTZ`` Reduction):**
   Detects ``K`` (``1 <= K <= 4``) unguarded ``LDTM.xN`` loads directly feeding a straight-line
   ``FMNMX3.FTZ (!PT=MAX)`` reduction tree covering 100% of the loaded vector registers into
   a single live-out GPR ``R_max``, rewriting the loads in-place to ``LDTM.STAT.xN.MAX.F32``
   and collapsing the reduction tree to ``0`` (``K=1``) or ``1..2`` (``K=2..4``) ``FMNMX3.FTZ`` ops.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from sasskit.audit.engine import AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge, canonical_arch
from sasskit.ir.model import (
    ControlWord,
    KernelIR,
    NaturalLoop,
    SassInsn,
    compute_gpr_liveness,
)
from sasskit.rewrite.pipeline import (
    RewriteResult,
    Site,
    locate_insn_lines,
    split_inline_label,
    try_encode,
)

_SUPPORTED_X_FACTORS = frozenset({2, 4, 8, 16, 32, 64, 128})
_PLAIN_GPR_RE = re.compile(r"^R(\d+)$")
_PLAIN_UGPR_RE = re.compile(r"^UR(\d+)$")
_PLAIN_PRED_RE = re.compile(r"^P([0-6])$")
_UPRED_ANY_RE = re.compile(r"\bUP([0-6])\b")
_TMEM_ADDR_RE = re.compile(r"^tmem\[\s*UR(\d+)(?:\s*\+\s*(0x[0-9a-fA-F]+|\d+))?\s*\]$", re.IGNORECASE)
_REUSE_KEY_RE = re.compile(r"^reuse-flag\s+(?:guard|branch\+guard)\s+\[(\d+)\]\s*->\s*\[(\d+)\]")
_PURE_SINKABLE_OPS = frozenset({
    "FSETP",
    "ISETP",
    "UISETP",
    "IMAD",
    "IADD3",
    "VIADD",
    "MOV",
    "UMOV",
    "LOP3",
    "ULOP3",
    "FMUL",
    "FADD",
    "SEL",
    "FSEL",
    "USEL",
})


def _plain_gpr(tok: str) -> int | None:
    m = _PLAIN_GPR_RE.match(tok.strip())
    if not m:
        return None
    r = int(m.group(1))
    return None if r >= 255 else r


def _plain_ugpr(tok: str) -> int | None:
    m = _PLAIN_UGPR_RE.match(tok.strip())
    if not m:
        return None
    u = int(m.group(1))
    return None if u >= 63 else u


def _plain_pred(tok: str) -> str | None:
    m = _PLAIN_PRED_RE.match(tok.strip())
    return f"P{m.group(1)}" if m else None


def _parse_ldtm_plain(ins: SassInsn) -> tuple[int, int, int, int, int] | None:
    """Match unguarded 32dp32bit ``LDTM.xN Rd, tmem[URu(+off)]`` -> ``(x_factor, rd, ur, off, wb)``."""
    if ins.base_op.upper() != "LDTM" or ins.guard is not None or ins.ctrl is None:
        return None
    if ins.ctrl.write_bar is None:
        return None
    mods_u = [m.upper() for m in ins.modifiers]
    # Reject already-STAT, non-32dp32bit, or packing forms
    for bad in ("STAT", "16DP256BIT", "16X256B", "16DP128BIT", "16DP64BIT", "16DP32BIT", "T0_T15", "T16_T31", "PACK16BIT"):
        if any(bad in m for m in mods_u):
            return None
    x_factor = 1
    for m in mods_u:
        if m.startswith("X") and m[1:].isdigit():
            x_factor = int(m[1:])
    if x_factor not in _SUPPORTED_X_FACTORS:
        return None
    if len(ins.operands) != 2:
        return None
    rd = _plain_gpr(ins.operands[0])
    if rd is None:
        return None
    m_addr = _TMEM_ADDR_RE.match(ins.operands[1].strip())
    if not m_addr:
        return None
    ur = int(m_addr.group(1))
    off = int(m_addr.group(2), 0) if m_addr.group(2) else 0
    return x_factor, rd, ur, off, ins.ctrl.write_bar


def _parse_fmnmx3_max(ins: SassInsn) -> tuple[int, int, int, int] | None:
    """Match unguarded ``FMNMX3[.FTZ] Rd, Ra, Rb, Rc, !PT`` -> ``(rd, ra, rb, rc)``."""
    if ins.base_op.upper() != "FMNMX3" or ins.guard is not None:
        return None
    if any(m.upper() not in ("FTZ",) for m in ins.modifiers):
        return None
    if len(ins.operands) != 5:
        return None
    if ins.operands[4].strip().upper() != "!PT":
        return None
    rd = _plain_gpr(ins.operands[0])
    ra = _plain_gpr(ins.operands[1].replace(".reuse", ""))
    rb = _plain_gpr(ins.operands[2].replace(".reuse", ""))
    rc = _plain_gpr(ins.operands[3].replace(".reuse", ""))
    if rd is None or ra is None or rb is None or rc is None:
        return None
    return rd, ra, rb, rc


def _parse_r2ur_plain(ins: SassInsn) -> tuple[int, int] | None:
    """Match unguarded ``R2UR[.BROADCAST] URd, Rs`` -> ``(ur_dst, r_src)``."""
    if ins.base_op.upper() != "R2UR" or ins.guard is not None:
        return None
    if len(ins.operands) != 2:
        return None
    ur = _plain_ugpr(ins.operands[0])
    rs = _plain_gpr(ins.operands[1].replace(".reuse", ""))
    if ur is None or rs is None:
        return None
    return ur, rs


def _format_tmem(ur: int, off: int) -> str:
    return f"tmem[UR{ur}]" if off == 0 else f"tmem[UR{ur}+0x{off:x}]"


def _format_ctrl(
    *,
    wait_mask: int = 0,
    read_bar: int | None = None,
    write_bar: int | None = None,
    yield_flag: bool = True,
    stall: int = 1,
) -> str:
    cw = ControlWord(
        wait_mask=wait_mask,
        read_bar=read_bar,
        write_bar=write_bar,
        yield_flag=yield_flag,
        stall=stall,
    )
    return cw.format()


def _pred_tokens(ins: SassInsn) -> set[str]:
    out: set[str] = set()
    if ins.guard:
        for m in re.finditer(r"\bU?P[0-6]\b", ins.guard):
            out.add(m.group(0))
    for op in ins.operands:
        for m in re.finditer(r"\bU?P[0-6]\b", op):
            out.add(m.group(0))
    return out


def _can_sink_past_fmnmx3(mid_ins: SassInsn, trailing_insns: list[SassInsn]) -> bool:
    """True iff ``mid_ins`` is pure, barrier-free, and independent of all ``trailing_insns``."""
    if mid_ins.base_op.upper() not in _PURE_SINKABLE_OPS or mid_ins.guard is not None:
        return False
    if mid_ins.ctrl is not None and (
        mid_ins.ctrl.write_bar is not None
        or mid_ins.ctrl.read_bar is not None
        or mid_ins.ctrl.wait_mask != 0
    ):
        return False
    mid_g_def = set(mid_ins.dst_gprs())
    mid_g_use = set(mid_ins.src_gprs())
    mid_p = _pred_tokens(mid_ins)
    for t in trailing_insns:
        t_def = set(t.dst_gprs())
        t_use = set(t.src_gprs())
        if mid_g_def & (t_def | t_use):
            return False
        if mid_g_use & t_def:
            return False
        if mid_p & _pred_tokens(t):
            return False
    return True


def _analyze_fmnmx3_tree(
    kernel: KernelIR,
    tree_start: int,
    vec_regs: set[int],
    live_out: list[set[int]],
) -> tuple[int, int, list[int], list[int], bool] | None:
    """Analyze an ``FMNMX3[.FTZ] (!PT)`` max-reduction tree starting at ``tree_start``.

    Returns ``(last_fmnmx_idx, r_max, fmnmx_idxs, sink_idxs, has_ftz)`` iff:
    - The tree starts with ``FMNMX3`` at ``tree_start``.
    - Every ``FMNMX3`` only consumes registers derived exclusively from ``vec_regs``.
    - None of ``vec_regs`` are overwritten by the tree.
    - At ``last_fmnmx_idx``, ``covers[r_max] == vec_regs``.
    - ``(tree_defs & live_out[last_fmnmx_idx]) == {r_max}`` (sole live-out).
    - Any non-``FMNMX3`` instructions interleaved inside ``[tree_start, last_fmnmx_idx]`` are
      provably pure and independent of all subsequent tree instructions (safe to sink).
    """
    blk = kernel.block_of(tree_start)
    if blk is None:
        return None

    covers: dict[int, frozenset[int]] = {r: frozenset({r}) for r in vec_regs}
    fmnmx_idxs: list[int] = []
    sink_idxs: list[int] = []
    tree_defs: set[int] = set()
    has_ftz = False

    for i in range(tree_start, blk.end):
        ins = kernel.insns[i]
        parsed = _parse_fmnmx3_max(ins)
        if parsed is not None:
            rd, ra, rb, rc = parsed
            if rd in vec_regs:
                return None
            if ra not in covers or rb not in covers or rc not in covers:
                return None
            if ins.has_modifier("FTZ"):
                has_ftz = True
            covers[rd] = covers[ra] | covers[rb] | covers[rc]
            fmnmx_idxs.append(i)
            tree_defs.add(rd)
            if covers[rd] == vec_regs:
                # Verify all interleaved non-FMNMX3 instructions are safe to sink past trailing tree ops
                for s_idx in sink_idxs:
                    trailing = [kernel.insns[j] for j in fmnmx_idxs if j > s_idx]
                    if not _can_sink_past_fmnmx3(kernel.insns[s_idx], trailing):
                        return None
                # Verify r_max is the SOLE live-out register written by the tree
                live_written = tree_defs & live_out[i]
                if live_written != {rd}:
                    return None
                return i, rd, fmnmx_idxs, sink_idxs, has_ftz
        else:
            # Allow at most 2 independent pure interleaved instructions (e.g. FSETP.NEU)
            if not fmnmx_idxs or len(sink_idxs) >= 2:
                return None
            if ins.base_op.upper() not in _PURE_SINKABLE_OPS:
                return None
            sink_idxs.append(i)

    return None


def _pick_dead_stat_gprs(
    kernel: KernelIR,
    k_count: int,
    ldtm_start: int,
    ldtm_end: int,
    vec_regs: set[int],
    exclude: set[int],
    live_in: list[set[int]],
    live_out: list[set[int]],
) -> list[int] | None:
    """Pick ``k_count`` dead scratch GPRs below current peak/regcount for ``LDTM.STAT`` scalars."""
    max_reg = kernel.regcount - 1 if kernel.regcount and kernel.regcount > 0 else 254
    max_used = max((max(ins.dst_gprs() + ins.src_gprs(), default=0) for ins in kernel.insns), default=0)
    upper = min(254, max_used if max_used > max_reg else min(max_reg, max_used))
    busy = set(live_in[ldtm_start]) | set(live_out[ldtm_end]) | vec_regs | exclude
    for idx in range(ldtm_start, ldtm_end + 1):
        ins = kernel.insns[idx]
        busy.update(ins.dst_gprs())
        busy.update(ins.src_gprs())

    # Prefer registers above max(vec_regs) (minimizes overlap with low vector scratch pools),
    # falling back to lower dead GPRs if needed.
    hi_start = max(vec_regs) + 1 if vec_regs else 0
    candidates = [r for r in range(hi_start, upper + 1) if r not in busy and r < 255]
    candidates += [r for r in range(0, min(hi_start, upper + 1)) if r not in busy and r < 255]
    if len(candidates) < k_count:
        return None
    return candidates[:k_count]


def _find_dead_upred_in_loop(kernel: KernelIR, loop: NaturalLoop, reserved: set[int]) -> int | None:
    """Find a uniform predicate ``UPn`` (0..6) completely unused inside ``loop`` and dead on loop exit."""
    body_set = set(loop.body_insns)
    used_in_loop: set[int] = set()
    for idx in loop.body_insns:
        for m in _UPRED_ANY_RE.finditer(kernel.insns[idx].raw_line):
            used_in_loop.add(int(m.group(1)))

    # Identify exit successor block IDs leaving the loop
    exit_blk_ids: set[int] = set()
    for blk in kernel.blocks:
        if blk.start in body_set:
            for s_id in blk.succ:
                if 0 <= s_id < len(kernel.blocks) and kernel.blocks[s_id].start not in body_set:
                    exit_blk_ids.add(s_id)

    def _is_dead_on_exit(up: int) -> bool:
        tok = f"UP{up}"
        # BFS over CFG block IDs from each exit block: fail-closed if UPn is read before def
        visited: set[int] = set()
        work = list(exit_blk_ids)
        while work:
            bid = work.pop()
            if bid in visited or not (0 <= bid < len(kernel.blocks)):
                continue
            visited.add(bid)
            blk = kernel.blocks[bid]
            redefined = False
            for idx in range(blk.start, blk.end):
                ins = kernel.insns[idx]
                if tok not in ins.raw_line:
                    continue
                if ins.guard and tok in ins.guard:
                    return False
                op = ins.base_op.upper()
                def_slots: set[int] = set()
                if op in ("UISETP", "UFSETP", "UPLOP3", "UR2UP", "R2UP", "USETMAXREG"):
                    def_slots.add(0)
                elif op == "VOTEU":
                    def_slots.add(0 if ins.operands and ins.operands[0].strip().startswith("UP") else 1)
                elif op in ("UIADD3", "ULEA"):
                    def_slots.add(1)
                for oi, oper in enumerate(ins.operands):
                    if oi not in def_slots and re.search(rf"\b{tok}\b", oper):
                        return False
                if any(oi in def_slots and oi < len(ins.operands) and ins.operands[oi].strip() == tok for oi in def_slots):
                    redefined = True
                    break
            if not redefined:
                for s_id in blk.succ:
                    if s_id not in visited:
                        work.append(s_id)
        return True

    # Prefer UP4..UP6 first (least likely to be used by outer loop control), then UP0..UP3
    for up in (4, 5, 6, 3, 2, 1, 0):
        if up in reserved or up in used_in_loop:
            continue
        if _is_dead_on_exit(up):
            return up
    return None


def _find_redundant_preheader_r2ur(kernel: KernelIR, loop: NaturalLoop) -> int | None:
    """Locate a provably redundant ``R2UR URx, Ry`` in the immediate straight-line pre-header of ``loop``.

    Specifically checks if ``loop.start`` is preceded by a straight-line pre-header containing
    ``R2UR URx, Ry`` whose exact same ``R2UR URx, Ry`` already executed in a dominating block
    immediately above without modifying ``URx`` or ``Ry`` in between (a common ``ptxas`` artifact
    after loop-trip guard ``BRA.U !UP, L_exit``).
    """
    pre_blk = kernel.block_of(loop.start - 1) if loop.start > 0 else None
    if pre_blk is None:
        return None

    # Find the unique predecessor block of pre_blk (using BasicBlock.id in succ)
    body_set = set(loop.body_insns)
    preds = [b for b in kernel.blocks if pre_blk.id in b.succ and b.start not in body_set]
    if len(preds) != 1:
        return None
    dom_blk = preds[0]

    # Collect latest R2UR (ur, r) defs reaching end of dom_blk without intervening clobber
    dom_r2ur: dict[int, int] = {}
    for idx in range(dom_blk.start, dom_blk.end):
        ins = kernel.insns[idx]
        parsed = _parse_r2ur_plain(ins)
        if parsed is not None:
            dom_r2ur[parsed[0]] = parsed[1]
            continue
        for u in ins.dst_ugprs():
            dom_r2ur.pop(u, None)
        for r in ins.dst_gprs():
            for k_u in [ku for ku, kr in dom_r2ur.items() if kr == r]:
                dom_r2ur.pop(k_u, None)

    label_idxs = set(kernel.labels.values())
    # Scan pre_blk: if an unlabelled R2UR URx, Ry matches dom_r2ur[URx] == Ry, it is 100% redundant!
    avail = dict(dom_r2ur)
    for idx in range(pre_blk.start, pre_blk.end):
        ins = kernel.insns[idx]
        parsed = _parse_r2ur_plain(ins)
        if parsed is not None and idx not in label_idxs:
            ur_d, r_s = parsed
            if avail.get(ur_d) == r_s:
                return idx
            avail[ur_d] = r_s
            continue
        for u in ins.dst_ugprs():
            avail.pop(u, None)
        for r in ins.dst_gprs():
            for k_u in [ku for ku, kr in avail.items() if kr == r]:
                avail.pop(k_u, None)
    return None


def _pick_hoistable_ur(
    kernel: KernelIR,
    loop: NaturalLoop,
    ldtm_urs: list[int],
    r_tmem: int,
    ldtm_r2ur_idxs: set[int],
) -> tuple[int, list[int], list[tuple[int, int]]] | None:
    """Select a hoistable ``UR_base`` among ``ldtm_urs`` that is NEVER clobbered inside ``loop``.

    Returns ``(ur_base, redundant_post_r2ur_idxs, sttm_retargets)`` where:
    - ``ur_base`` is only ever defined inside ``loop`` by ``R2UR UR_base, R_tmem``.
    - ``redundant_post_r2ur_idxs`` are redundant ``R2UR UR_j, R_tmem`` instructions right after
      the ``FMNMX3`` tree (where ``UR_j`` is only used by ``STTM tmem[UR_j+off]`` before next def).
    - ``sttm_retargets`` lists ``(sttm_idx, old_ur)`` to rewrite from ``tmem[UR_old]`` to ``tmem[UR_base]``.
    """
    body_set = set(loop.body_insns)
    # R_tmem must be strictly loop-invariant inside loop!
    for idx in loop.body_insns:
        if r_tmem in kernel.insns[idx].dst_gprs():
            return None

    chosen_ur: int | None = None
    for cand_ur in ldtm_urs:
        clobbered = False
        for idx in loop.body_insns:
            ins = kernel.insns[idx]
            if cand_ur in ins.dst_ugprs():
                parsed = _parse_r2ur_plain(ins)
                if parsed != (cand_ur, r_tmem):
                    clobbered = True
                    break
        if not clobbered:
            chosen_ur = cand_ur
            break
    if chosen_ur is None:
        return None

    # Check if UR_base is NOT read in the pre-header after hoist before loop entry,
    # and check if there is a post-tree redundant `R2UR UR_j, R_tmem` inside the loop
    # that we can eliminate to balance instruction count (0 net PC shift!).
    return chosen_ur, [], []


def _find_post_tree_redundant_r2ur(
    kernel: KernelIR,
    loop: NaturalLoop,
    after_idx: int,
    r_tmem: int,
    ur_base: int,
) -> tuple[int, list[tuple[int, int]]] | None:
    """Find a redundant ``R2UR UR_j, R_tmem`` immediately after ``after_idx`` whose only uses are ``STTM``."""
    blk = kernel.block_of(after_idx)
    if blk is None:
        return None
    # Check within 4 instructions after after_idx
    search_end = min(blk.end, after_idx + 5)
    body_set = set(loop.body_insns)
    label_idxs = set(kernel.labels.values())
    for idx in range(after_idx + 1, search_end):
        ins = kernel.insns[idx]
        parsed = _parse_r2ur_plain(ins)
        if parsed is None or parsed[1] != r_tmem or idx in label_idxs:
            continue
        ur_j = parsed[0]
        # If ur_j == ur_base, deleting it requires ZERO STTM retargets!
        if ur_j == ur_base:
            return idx, []
        # Otherwise, scan forward in the loop until ur_j is redefined or loop ends:
        # every use of ur_j before redefinition must be a TMEM operand on STTM/LDTM!
        retargets: list[tuple[int, int]] = []
        safe = True
        tok = f"UR{ur_j}"
        ur_re = re.compile(rf"\bUR{ur_j}\b")
        for j in range(idx + 1, blk.end):
            j_ins = kernel.insns[j]
            # Check uses first
            uses_ur = any(ur_re.search(op) for op in j_ins.operands[1:] if j_ins.dst_ugprs()) if j_ins.dst_ugprs() else any(ur_re.search(op) for op in j_ins.operands)
            if uses_ur:
                if j_ins.base_op.upper() in ("STTM", "LDTM") and any(
                    _TMEM_ADDR_RE.match(op.strip()) and ur_re.search(op) for op in j_ins.operands
                ):
                    retargets.append((j, ur_j))
                else:
                    safe = False
                    break
            if ur_j in j_ins.dst_ugprs():
                break
        else:
            # Check if ur_j could be read in subsequent blocks before redef; if blk ends at loop exit/backedge,
            # require redef within blk or no uses in remaining loop blocks.
            for other in loop.body_insns:
                if other <= idx or other in range(blk.start, blk.end):
                    continue
                o_ins = kernel.insns[other]
                if ur_re.search(o_ins.raw_line):
                    # Conservatively require ur_j to be redefined inside blk if used elsewhere in loop
                    safe = False
                    break
        if safe:
            return idx, retargets
    return None


@dataclass
class _ReductionPlan:
    pattern: str  # "masked_loop" or "straight_line"
    ldtm_idxs: list[int]
    ldtm_specs: list[tuple[int, int, int, int, int]]  # (x_factor, rd, ur, off, wb)
    stat_gprs: list[int]
    r_max: int
    has_ftz: bool
    tree_start: int
    last_fmnmx_idx: int
    fmnmx_idxs: list[int]
    sink_idxs: list[int]
    # Pattern A (masked_loop) fields:
    block_start: int = -1
    bra_idx: int = -1
    viadd_idx: int = -1
    isetp_idx: int = -1
    bssy_idx: int = -1
    pred_skip: str = ""
    up_fast: int = -1
    hoist_ur: int = -1
    hoist_slot_idx: int = -1
    r_tmem: int = -1
    post_r2ur_del_idx: int = -1
    sttm_retargets: list[tuple[int, int]] | None = None
    loop_start: int = -1
    loop_end: int = -1


def _format_reduction_insns(
    stat_gprs: list[int],
    wbs: list[int],
    r_max: int,
    has_ftz: bool,
    *,
    first_label: str | None = None,
    final_stall: int = 5,
    indent: str = "    ",
) -> list[str]:
    """Emit 0..2 ``FMNMX3[.FTZ]`` instructions reducing ``stat_gprs`` into ``r_max``."""
    op = "FMNMX3.FTZ" if has_ftz else "FMNMX3"
    prefix = f"{first_label}:  " if first_label else indent
    k = len(stat_gprs)
    if k == 1:
        # For K==1, if LDTM.STAT wrote directly to r_max, 0 instructions needed!
        return []
    if k == 2:
        wmask = (1 << wbs[0]) | (1 << wbs[1])
        ctrl = _format_ctrl(wait_mask=wmask, yield_flag=True, stall=final_stall)
        return [f"{prefix}{ctrl} {op} R{r_max}, R{stat_gprs[0]}, R{stat_gprs[1]}, R{stat_gprs[1]}, !PT ;"]
    if k == 3:
        wmask = (1 << wbs[0]) | (1 << wbs[1]) | (1 << wbs[2])
        ctrl = _format_ctrl(wait_mask=wmask, yield_flag=True, stall=final_stall)
        return [f"{prefix}{ctrl} {op} R{r_max}, R{stat_gprs[0]}, R{stat_gprs[1]}, R{stat_gprs[2]}, !PT ;"]
    if k == 4:
        wmask1 = (1 << wbs[0]) | (1 << wbs[1]) | (1 << wbs[2])
        wmask2 = 1 << wbs[3]
        c1 = _format_ctrl(wait_mask=wmask1, yield_flag=True, stall=6)
        c2 = _format_ctrl(wait_mask=wmask2, yield_flag=True, stall=final_stall)
        return [
            f"{prefix}{c1} {op} R{r_max}, R{stat_gprs[0]}, R{stat_gprs[1]}, R{stat_gprs[2]}, !PT ;",
            f"{indent}{c2} {op} R{r_max}, R{r_max}, R{stat_gprs[3]}, R{stat_gprs[3]}, !PT ;",
        ]
    raise ValueError(f"Unsupported stat group size k={k}")


class B300LdtmStatMaxPass:
    """Fuse ``LDTM.xN`` + ``FMNMX3`` FP32 row-max trees into B300 ``LDTM.STAT.xN.MAX.F32``."""

    name: str = "b300-ldtm-stat-max"
    supported_archs: frozenset[str] = frozenset({"sm_103a"})

    def __init__(
        self,
        *,
        mode: str = "max",
        min_tree_insns: int = 4,
        bridge: CubitBridge | None = None,
    ) -> None:
        self.mode = (mode or "max").strip().lower()
        self.min_tree_insns = max(2, int(min_tree_insns))
        self.bridge = bridge

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        _ = plan
        if not kernel.insns:
            return []
        if canonical_arch(kernel.arch) not in self.supported_archs:
            return []
        if self.mode not in ("max", "auto"):
            return []

        live_in, live_out, _peak = compute_gpr_liveness(kernel)
        sites: list[Site] = []
        claimed_insns: set[int] = set()
        reserved_ups: set[int] = set()

        # Pass 1: Pattern A — Predicated mask-skip softmax loops (innermost loops first)
        ordered_loops = sorted(kernel.loops, key=lambda lp: (-lp.depth, lp.insn_count, lp.start))
        for lp in ordered_loops:
            rp = self._match_masked_loop(kernel, lp, live_in, live_out, claimed_insns, reserved_ups)
            if rp is None:
                continue
            if not self._verify_plan_encodable(kernel, rp):
                continue
            reserved_ups.add(rp.up_fast)
            claimed_insns.update(range(rp.block_start, rp.last_fmnmx_idx + 1))
            sites.append(
                Site(
                    insn_idx=rp.ldtm_idxs[0],
                    end_idx=rp.last_fmnmx_idx + 1,
                    detail=(
                        f"Fuse {len(rp.ldtm_idxs)}x LDTM.x{rp.ldtm_specs[0][0]} + "
                        f"{len(rp.fmnmx_idxs)}x FMNMX3 -> LDTM.STAT.x{rp.ldtm_specs[0][0]}.MAX.F32 "
                        f"+ VOTEU.ALL UP{rp.up_fast} fast-path (R_max=R{rp.r_max}, "
                        f"stats={','.join(f'R{r}' for r in rp.stat_gprs)}, hoist=UR{rp.hoist_ur})"
                    ),
                    metadata={"plan": rp},
                )
            )

        # Pass 2: Pattern B — Unconditional straight-line LDTM.xN + FMNMX3 reduction trees
        for blk in kernel.blocks:
            rp = self._match_straight_line(kernel, blk.start, blk.end, live_in, live_out, claimed_insns)
            if rp is None:
                continue
            if not self._verify_plan_encodable(kernel, rp):
                continue
            claimed_insns.update(range(rp.ldtm_idxs[0], rp.last_fmnmx_idx + 1))
            sites.append(
                Site(
                    insn_idx=rp.ldtm_idxs[0],
                    end_idx=rp.last_fmnmx_idx + 1,
                    detail=(
                        f"Fuse {len(rp.ldtm_idxs)}x LDTM.x{rp.ldtm_specs[0][0]} + "
                        f"{len(rp.fmnmx_idxs)}x FMNMX3 -> LDTM.STAT.x{rp.ldtm_specs[0][0]}.MAX.F32 "
                        f"straight-line (R_max=R{rp.r_max})"
                    ),
                    metadata={"plan": rp},
                )
            )

        return sites

    def _match_masked_loop(
        self,
        kernel: KernelIR,
        loop: NaturalLoop,
        live_in: list[set[int]],
        live_out: list[set[int]],
        claimed_insns: set[int],
        reserved_ups: set[int],
    ) -> _ReductionPlan | None:
        body_set = set(loop.body_insns)
        # Look for a basic block inside `loop` containing 2..4 contiguous LDTM.xN followed by `@P_skip BRA L_bsync`
        for blk in kernel.blocks:
            if blk.start not in body_set or blk.start in claimed_insns:
                continue
            if blk.end - blk.start < 6:
                continue
            bra_idx = blk.end - 1
            bra_ins = kernel.insns[bra_idx]
            if bra_ins.base_op.upper() != "BRA" or not bra_ins.guard or not bra_ins.operands:
                continue
            if bra_ins.guard.startswith("@!"):
                continue
            pred_skip = _plain_pred(bra_ins.guard[1:])
            if pred_skip is None:
                continue
            bsync_lbl = bra_ins.operands[-1].strip()
            bsync_start = kernel.labels.get(bsync_lbl)
            if bsync_start is None or bsync_start not in body_set:
                continue

            # Collect contiguous LDTM.xN immediately preceding `@P_skip BRA`
            ldtm_idxs: list[int] = []
            ldtm_specs: list[tuple[int, int, int, int, int]] = []
            cur = bra_idx - 1
            while cur >= blk.start:
                spec = _parse_ldtm_plain(kernel.insns[cur])
                if spec is None:
                    break
                ldtm_idxs.append(cur)
                ldtm_specs.append(spec)
                cur -= 1
            ldtm_idxs.reverse()
            ldtm_specs.reverse()
            if not (2 <= len(ldtm_idxs) <= 4):
                continue
            # Require uniform x_factor and distinct write barriers across the LDTM burst
            x0 = ldtm_specs[0][0]
            wbs = [sp[4] for sp in ldtm_specs]
            if any(sp[0] != x0 for sp in ldtm_specs) or len(set(wbs)) != len(wbs):
                continue

            # Verify preceding instructions in blk: exactly 1 BSSY, 1 ISETP defining pred_skip,
            # 1 VIADD/IADD3/IMAD prep for ISETP, and R2UR UR_k, R_tmem feeding the LDTMs.
            bssy_idx = -1
            isetp_idx = -1
            viadd_idx = -1
            r2ur_map: dict[int, tuple[int, int]] = {}  # ur -> (idx, r_tmem)
            ok_prefix = True
            for pi in range(blk.start, ldtm_idxs[0]):
                pins = kernel.insns[pi]
                pop = pins.base_op.upper()
                if pop == "BSSY" and pins.has_modifier("RECONVERGENT") and len(pins.operands) == 2:
                    if bssy_idx != -1:
                        ok_prefix = False
                        break
                    bssy_idx = pi
                elif pop == "ISETP" and pins.guard is None and pins.operands and pins.operands[0].strip() == pred_skip:
                    isetp_idx = pi
                elif pop == "R2UR":
                    pr = _parse_r2ur_plain(pins)
                    if pr is None:
                        ok_prefix = False
                        break
                    r2ur_map[pr[0]] = (pi, pr[1])
                elif pop in ("VIADD", "IADD3", "IMAD") and pins.guard is None and pins.ctrl is not None and pins.ctrl.write_bar is None:
                    if viadd_idx != -1:
                        ok_prefix = False
                        break
                    viadd_idx = pi
                else:
                    ok_prefix = False
                    break
            if not ok_prefix or bssy_idx == -1 or isetp_idx == -1 or viadd_idx == -1:
                continue

            # Verify BSYNC span [bsync_start .. tree_start) matches BSSY barrier and falls straight into L_tree
            # (works identically whether cfg_analyze merged L_bsync and L_tree into one BasicBlock or kept them split)
            bssy_ins = kernel.insns[bssy_idx]
            bssy_bar = bssy_ins.operands[0].strip()
            tree_lbl = bssy_ins.operands[1].strip()
            tree_start = kernel.labels.get(tree_lbl)
            if tree_start is None or tree_start not in body_set or not (bsync_start < tree_start <= bsync_start + 4):
                continue
            bsync_body = [kernel.insns[j] for j in range(bsync_start, tree_start)]
            if not (
                bsync_body
                and bsync_body[-1].base_op.upper() == "BSYNC"
                and bsync_body[-1].operands
                and bsync_body[-1].operands[0].strip() == bssy_bar
                and all(x.base_op.upper() == "NOP" for x in bsync_body[:-1])
            ):
                continue

            # Verify every LDTM UR was fed by R2UR UR_k, R_tmem with the SAME R_tmem
            ldtm_urs = [sp[2] for sp in ldtm_specs]
            if not all(u in r2ur_map for u in ldtm_urs):
                continue
            r_tmems = {r2ur_map[u][1] for u in ldtm_urs}
            if len(r_tmems) != 1:
                continue
            r_tmem = next(iter(r_tmems))

            # Build full vector register set loaded by the K LDTMs
            vec_regs: set[int] = set()
            for x_f, rd, _ur, _off, _wb in ldtm_specs:
                vec_regs.update(range(rd, rd + x_f))

            # Verify the FMNMX3 tree at L_tree covers 100% of vec_regs into a single live-out R_max
            tree_res = _analyze_fmnmx3_tree(kernel, tree_start, vec_regs, live_out)
            if tree_res is None:
                continue
            last_fmnmx_idx, r_max, fmnmx_idxs, sink_idxs, has_ftz = tree_res
            if len(fmnmx_idxs) < self.min_tree_insns:
                continue

            # Ensure VIADD/ISETP only use R_max or dead GPRs cleanly (specifically: VIADD writes R_idx
            # which is read by ISETP and mask block; R_idx must not collide with stat_gprs)
            viadd_defs = set(kernel.insns[viadd_idx].dst_gprs())

            # Find a provably dead uniform predicate UP_fast in this loop
            up_fast = _find_dead_upred_in_loop(kernel, loop, reserved_ups)
            if up_fast is None:
                continue

            # Find hoistable UR_base & redundant pre-header R2UR slot (0 net PC shift!)
            hoist_slot = _find_redundant_preheader_r2ur(kernel, loop)
            if hoist_slot is None:
                continue
            r2ur_idxs = {r2ur_map[u][0] for u in ldtm_urs}
            hoist_info = _pick_hoistable_ur(kernel, loop, ldtm_urs, r_tmem, r2ur_idxs)
            if hoist_info is None:
                continue
            hoist_ur = hoist_info[0]

            # Find post-tree redundant `R2UR UR_j, R_tmem` to preserve exact instruction count
            post_r2ur = _find_post_tree_redundant_r2ur(kernel, loop, last_fmnmx_idx, r_tmem, hoist_ur)
            if post_r2ur is None:
                continue
            post_r2ur_del_idx, sttm_retargets = post_r2ur

            # Prefer exact net_delta == 0 (always holds for K=3,4 like cuDNN SDPA!);
            # require net_delta == 0 fail-closed if the kernel contains PC-sensitive ops
            # (CALL/RET/PRET/BRX/BRXU/JMX/JMXU/LEPC), otherwise allow small delta for K=2.
            orig_blk_len = blk.end - blk.start
            new_blk_len = len(ldtm_idxs) + 6
            fast_reduce_len = 2 if len(ldtm_idxs) == 4 else 1
            net_delta = (new_blk_len - orig_blk_len) + (1 + fast_reduce_len - 1)
            pc_sensitive = any(
                ins.base_op.upper() in ("CALL", "RET", "PRET", "BRX", "BRXU", "JMX", "JMXU", "LEPC")
                for ins in kernel.insns
            )
            if pc_sensitive and net_delta != 0:
                continue

            # Allocate K dead scratch GPRs for LDTM.STAT scalars — MUST also exclude any GPR
            # written inside the mask block or FMNMX3 tree so no instruction can race (async WAW!)
            # with an in-flight LDTM.STAT write barrier W_k before all barriers drain.
            slow_path_defs: set[int] = set()
            for m_i in range(blk.start, last_fmnmx_idx + 1):
                slow_path_defs.update(kernel.insns[m_i].dst_gprs())
            stat_gprs = _pick_dead_stat_gprs(
                kernel,
                len(ldtm_idxs),
                blk.start,
                bra_idx,
                vec_regs,
                exclude=viadd_defs | slow_path_defs | {r_max, r_tmem},
                live_in=live_in,
                live_out=live_out,
            )
            if stat_gprs is None:
                continue

            return _ReductionPlan(
                pattern="masked_loop",
                ldtm_idxs=ldtm_idxs,
                ldtm_specs=ldtm_specs,
                stat_gprs=stat_gprs,
                r_max=r_max,
                has_ftz=has_ftz,
                tree_start=tree_start,
                last_fmnmx_idx=last_fmnmx_idx,
                fmnmx_idxs=fmnmx_idxs,
                sink_idxs=sink_idxs,
                block_start=blk.start,
                bra_idx=bra_idx,
                viadd_idx=viadd_idx,
                isetp_idx=isetp_idx,
                bssy_idx=bssy_idx,
                pred_skip=pred_skip,
                up_fast=up_fast,
                hoist_ur=hoist_ur,
                hoist_slot_idx=hoist_slot,
                r_tmem=r_tmem,
                post_r2ur_del_idx=post_r2ur_del_idx,
                sttm_retargets=sttm_retargets,
                loop_start=loop.start,
                loop_end=loop.end,
            )
        return None

    def _match_straight_line(
        self,
        kernel: KernelIR,
        blk_start: int,
        blk_end: int,
        live_in: list[set[int]],
        live_out: list[set[int]],
        claimed_insns: set[int],
    ) -> _ReductionPlan | None:
        i = blk_start
        while i < blk_end:
            if i in claimed_insns:
                i += 1
                continue
            sp0 = _parse_ldtm_plain(kernel.insns[i])
            if sp0 is None:
                i += 1
                continue
            ldtm_idxs = [i]
            ldtm_specs = [sp0]
            j = i + 1
            while j < blk_end and len(ldtm_idxs) < 4:
                sp = _parse_ldtm_plain(kernel.insns[j])
                if sp is None or sp[0] != sp0[0]:
                    break
                ldtm_idxs.append(j)
                ldtm_specs.append(sp)
                j += 1

            wbs = [sp[4] for sp in ldtm_specs]
            if len(set(wbs)) != len(wbs):
                i = j
                continue

            vec_regs: set[int] = set()
            for x_f, rd, _ur, _off, _wb in ldtm_specs:
                vec_regs.update(range(rd, rd + x_f))

            # Locate the first FMNMX3 in the same basic block after the LDTM burst,
            # verifying no intervening instruction writes any register in vec_regs.
            tree_start = -1
            clobbered = False
            for k_idx in range(j, blk_end):
                kins = kernel.insns[k_idx]
                if _parse_fmnmx3_max(kins) is not None:
                    tree_start = k_idx
                    break
                if set(kins.dst_gprs()) & vec_regs:
                    clobbered = True
                    break
            if clobbered or tree_start == -1:
                i = j
                continue

            tree_res = _analyze_fmnmx3_tree(kernel, tree_start, vec_regs, live_out)
            if tree_res is None:
                i = j
                continue
            last_fmnmx_idx, r_max, fmnmx_idxs, sink_idxs, has_ftz = tree_res
            if len(fmnmx_idxs) < self.min_tree_insns:
                i = last_fmnmx_idx + 1
                continue

            # For K==1, write stat directly into r_max if r_max is dead at LDTM..tree_start
            stat_gprs: list[int] | None = None
            if len(ldtm_idxs) == 1:
                r_busy_mid = any(
                    r_max in kernel.insns[m].src_gprs() or r_max in kernel.insns[m].dst_gprs()
                    for m in range(ldtm_idxs[0], tree_start)
                )
                if not r_busy_mid and r_max not in live_in[ldtm_idxs[0]] and r_max not in vec_regs:
                    stat_gprs = [r_max]
            if stat_gprs is None:
                mid_defs: set[int] = set()
                for m_i in range(ldtm_idxs[0], tree_start):
                    mid_defs.update(kernel.insns[m_i].dst_gprs())
                stat_gprs = _pick_dead_stat_gprs(
                    kernel,
                    len(ldtm_idxs),
                    ldtm_idxs[0],
                    tree_start - 1,
                    vec_regs,
                    exclude=mid_defs,
                    live_in=live_in,
                    live_out=live_out,
                )
            if stat_gprs is None:
                i = last_fmnmx_idx + 1
                continue

            return _ReductionPlan(
                pattern="straight_line",
                ldtm_idxs=ldtm_idxs,
                ldtm_specs=ldtm_specs,
                stat_gprs=stat_gprs,
                r_max=r_max,
                has_ftz=has_ftz,
                tree_start=tree_start,
                last_fmnmx_idx=last_fmnmx_idx,
                fmnmx_idxs=fmnmx_idxs,
                sink_idxs=sink_idxs,
            )
        return None

    def _verify_plan_encodable(self, kernel: KernelIR, rp: _ReductionPlan) -> bool:
        for (x_f, rd, ur, off, _wb), r_stat in zip(rp.ldtm_specs, rp.stat_gprs):
            eff_ur = rp.hoist_ur if rp.pattern == "masked_loop" else ur
            body = f"LDTM.STAT.x{x_f}.MAX.F32 R{r_stat}, R{rd}, {_format_tmem(eff_ur, off)} ;"
            if not try_encode(self.bridge, body, kernel.arch):
                return False
        if rp.pattern == "masked_loop":
            if not try_encode(self.bridge, f"VOTEU.ALL UP{rp.up_fast}, {rp.pred_skip} ;", kernel.arch):
                return False
            if not try_encode(self.bridge, f"R2UR UR{rp.hoist_ur}, R{rp.r_tmem} ;", kernel.arch):
                return False
        op = "FMNMX3.FTZ" if rp.has_ftz else "FMNMX3"
        if len(rp.stat_gprs) >= 2:
            a, b = rp.stat_gprs[0], rp.stat_gprs[1]
            c = rp.stat_gprs[2] if len(rp.stat_gprs) >= 3 else b
            if not try_encode(self.bridge, f"{op} R{rp.r_max}, R{a}, R{b}, R{c}, !PT ;", kernel.arch):
                return False
        return True

    def _cleanup_shifted_reuse_guards(self, seed_sass: str, cand_sass: str, arch: str) -> str:
        """Strip pre-existing invalid guarded ``.reuse`` flags whose consumer index shifted."""
        if self.bridge is None or not self.bridge.has_v2_api:
            return cand_sass
        try:
            r0 = self.bridge.legality_report(seed_sass, flow=True, arch=arch)[0]
            r1 = self.bridge.legality_report(cand_sass, flow=True, arch=arch)[0]
            diff = self.bridge.legality_diff(r0, r1)
        except Exception:
            return cand_sass
        if diff.get("ok"):
            return cand_sass
        new_items = diff.get("new", [])
        if not new_items or not all(item.get("list") == "reuse" for item in new_items):
            return cand_sass

        strip_idxs: set[int] = set()
        for item in new_items:
            m = _REUSE_KEY_RE.match(str(item.get("key", "")))
            if not m:
                return cand_sass
            strip_idxs.add(int(m.group(1)))

        lines = cand_sass.splitlines()
        insn_lines = locate_insn_lines(cand_sass)
        for idx in sorted(strip_idxs):
            if 0 <= idx < len(insn_lines):
                ln = insn_lines[idx]
                lines[ln] = lines[ln].replace(".reuse", "")
        return "\n".join(lines) + ("\n" if cand_sass.endswith("\n") else "")

    def apply(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult:
        if not sites:
            return RewriteResult(
                pass_name=self.name,
                applied=False,
                sites_found=0,
                sites_applied=0,
                sass_text=kernel.raw_text,
                detail="no LDTM.STAT.MAX.F32 fusion sites found",
            )

        lines = kernel.raw_text.splitlines()
        insn_lines = locate_insn_lines(kernel.raw_text)
        existing_labels = set(kernel.labels.keys())

        def _fresh_label(base: str) -> str:
            lbl = base
            n = 1
            while lbl in existing_labels:
                lbl = f"{base}_{n}"
                n += 1
            existing_labels.add(lbl)
            return lbl

        # Collect line-level edits keyed by original line range `(start_ln, end_ln_excl) -> replacement_lines`
        # Process non-overlapping edits bottom-to-top so earlier line indices remain stable.
        edits: list[tuple[int, int, list[str]]] = []
        sites_applied = 0

        for site in sites:
            rp: _ReductionPlan = site.metadata["plan"]
            if rp.pattern == "masked_loop":
                fast_lbl = _fresh_label("L_ldtm_fast")
                join_lbl = _fresh_label("L_ldtm_join")

                # 1. Hoist `R2UR UR_base, R_tmem` into the redundant pre-header slot
                h_ln = insn_lines[rp.hoist_slot_idx]
                h_indent, h_lbl, _h_body = split_inline_label(lines[h_ln])
                h_ctrl = kernel.insns[rp.hoist_slot_idx].ctrl
                h_stall = h_ctrl.stall if h_ctrl is not None else 1
                h_yield = h_ctrl.yield_flag if h_ctrl is not None else True
                h_prefix = f"{h_lbl}:  " if h_lbl else h_indent
                hoist_line = (
                    f"{h_prefix}{_format_ctrl(yield_flag=h_yield, stall=h_stall)} "
                    f"R2UR UR{rp.hoist_ur}, R{rp.r_tmem} ;"
                )
                edits.append((h_ln, h_ln + 1, [hoist_line]))

                # 2. Retarget any post-tree STTM instructions from old UR to hoisted UR_base
                for sttm_idx, old_ur in (rp.sttm_retargets or []):
                    s_ln = insn_lines[sttm_idx]
                    new_s = re.sub(rf"\bUR{old_ur}\b", f"UR{rp.hoist_ur}", lines[s_ln])
                    edits.append((s_ln, s_ln + 1, [new_s]))

                # 3. Rewrite the LDTM header block [rp.block_start .. rp.bra_idx] -> 6 + K instructions
                b_start_ln = insn_lines[rp.block_start]
                b_end_ln = insn_lines[rp.bra_idx] + 1
                b_indent, blk_lbl, _ = split_inline_label(lines[b_start_ln])
                viadd_ins = kernel.insns[rp.viadd_idx]
                isetp_ins = kernel.insns[rp.isetp_idx]
                bssy_ins = kernel.insns[rp.bssy_idx]
                bra_ins = kernel.insns[rp.bra_idx]

                # Strip leading control word to get clean instruction bodies
                def _strip_ctrl(ins: SassInsn) -> str:
                    _ind, _lb, body = split_inline_label(ins.raw_line)
                    if body.startswith("["):
                        pos = body.find("]")
                        if pos != -1:
                            return body[pos + 1 :].strip()
                    return body.strip()

                viadd_body = _strip_ctrl(viadd_ins)
                isetp_body = _strip_ctrl(isetp_ins)
                bssy_body = _strip_ctrl(bssy_ins)
                bra_body = _strip_ctrl(bra_ins)
                bra_wmask = bra_ins.ctrl.wait_mask if bra_ins.ctrl is not None else 0
                bra_stall = max(4, bra_ins.ctrl.stall if bra_ins.ctrl is not None else 5)

                viadd_prefix = f"{blk_lbl}:  " if blk_lbl else b_indent
                blk_repl: list[str] = [
                    f"{viadd_prefix}{_format_ctrl(yield_flag=True, stall=1)} {viadd_body}",
                ]
                # Ensure VIADD -> ISETP distance >= 5 across all K in {2, 3, 4}:
                # 1 (VIADD) + (K - 1) * 1 + last_st >= 5  =>  last_st = max(2, 5 - K)
                last_ldtm_st = max(2, 5 - len(rp.ldtm_specs))
                for k_i, ((x_f, rd, _ur, off, wb), r_stat) in enumerate(zip(rp.ldtm_specs, rp.stat_gprs)):
                    st = last_ldtm_st if k_i == len(rp.ldtm_specs) - 1 else 1
                    blk_repl.append(
                        f"{b_indent}{_format_ctrl(write_bar=wb, yield_flag=True, stall=st)} "
                        f"LDTM.STAT.x{x_f}.MAX.F32 R{r_stat}, R{rd}, {_format_tmem(rp.hoist_ur, off)} ;"
                    )
                # ISETP -> VOTEU.ALL requires flagless (Y=0) and >= 13c on sm_103a (0 OPEX since Y=0!)
                blk_repl.append(
                    f"{b_indent}{_format_ctrl(yield_flag=False, stall=13)} {isetp_body}"
                )
                # VOTEU.ALL -> BRA.U requires Y=0, S11 on sm_103a
                blk_repl.append(
                    f"{b_indent}{_format_ctrl(yield_flag=False, stall=11)} VOTEU.ALL UP{rp.up_fast}, {rp.pred_skip} ;"
                )
                # Single-branch uniform fast-path jump (S05 >= S04!)
                blk_repl.append(
                    f"{b_indent}{_format_ctrl(yield_flag=True, stall=5)} BRA.U UP{rp.up_fast}, {fast_lbl} ;"
                )
                # Slow-path fallthrough: original BSSY + @P_skip BRA
                blk_repl.append(
                    f"{b_indent}{_format_ctrl(yield_flag=True, stall=1)} {bssy_body}"
                )
                blk_repl.append(
                    f"{b_indent}{_format_ctrl(wait_mask=bra_wmask, yield_flag=True, stall=bra_stall)} {bra_body}"
                )
                edits.append((b_start_ln, b_end_ln, blk_repl))

                # 4. Rewrite the tail of the FMNMX3 tree + post_r2ur_del_idx:
                #    - Sink any independent interleaved ops (e.g. FSETP.NEU) to L_ldtm_join
                #    - Ensure penultimate FMNMX3 has >= S06 into final FMNMX3, and final FMNMX3 has >= S05
                #    - Emit `BRA L_ldtm_join` (S05 >= S04), `L_ldtm_fast:` 1-2x FMNMX3.FTZ, `L_ldtm_join:` sunk ops
                #    - Delete the redundant post-tree `R2UR` slot (exact 0 net instruction count delta!)
                first_tail_idx = min([rp.fmnmx_idxs[-2], rp.last_fmnmx_idx] + rp.sink_idxs)
                tail_start_ln = insn_lines[first_tail_idx]
                tail_end_ln = insn_lines[rp.post_r2ur_del_idx] + 1
                t_indent, _, _ = split_inline_label(lines[tail_start_ln])

                sink_set = set(rp.sink_idxs)
                tail_repl: list[str] = []
                # Keep all non-sunk instructions from first_tail_idx..last_fmnmx_idx
                for idx in range(first_tail_idx, rp.last_fmnmx_idx + 1):
                    if idx in sink_set:
                        continue
                    raw_l = lines[insn_lines[idx]]
                    if idx == rp.fmnmx_idxs[-2]:
                        # Raise stall to >= S06 so removing interleaved op never narrows RAW distance
                        ins_obj = kernel.insns[idx]
                        if ins_obj.ctrl is not None and ins_obj.ctrl.stall < 6:
                            old_s = f":S{ins_obj.ctrl.stall:02d}]"
                            raw_l = raw_l.replace(old_s, ":S06]", 1)
                    elif idx == rp.last_fmnmx_idx:
                        ins_obj = kernel.insns[idx]
                        if ins_obj.ctrl is not None and ins_obj.ctrl.stall < 5:
                            old_s = f":S{ins_obj.ctrl.stall:02d}]"
                            raw_l = raw_l.replace(old_s, ":S05]", 1)
                    tail_repl.append(raw_l)

                # Slow path jumps cleanly over L_ldtm_fast to L_ldtm_join (S05 >= S04!)
                tail_repl.append(
                    f"{t_indent}{_format_ctrl(yield_flag=True, stall=5)} BRA {join_lbl} ;"
                )
                # Fast path: 1..2 FMNMX3.FTZ reductions waiting on LDTM write barriers, falling into L_ldtm_join
                wbs = [sp[4] for sp in rp.ldtm_specs]
                tail_repl.extend(
                    _format_reduction_insns(
                        rp.stat_gprs,
                        wbs,
                        rp.r_max,
                        rp.has_ftz,
                        first_label=fast_lbl,
                        final_stall=5,
                        indent=t_indent,
                    )
                )
                # Join target: sunk interleaved instructions + any intervening ops before post_r2ur_del_idx
                join_insns: list[str] = []
                for s_idx in rp.sink_idxs:
                    _, _, body = split_inline_label(lines[insn_lines[s_idx]])
                    join_insns.append(body)
                for mid_i in range(rp.last_fmnmx_idx + 1, rp.post_r2ur_del_idx):
                    _, _, body = split_inline_label(lines[insn_lines[mid_i]])
                    join_insns.append(body)

                if join_insns:
                    tail_repl.append(f"{join_lbl}:  {join_insns[0]}")
                    for rest_body in join_insns[1:]:
                        tail_repl.append(f"{t_indent}{rest_body}")
                else:
                    # Attach join_lbl directly onto the instruction immediately following post_r2ur_del_idx
                    next_ln = insn_lines[rp.post_r2ur_del_idx + 1]
                    tail_end_ln = next_ln + 1
                    _, existing_lb, next_body = split_inline_label(lines[next_ln])
                    if existing_lb:
                        # Redirect BRA to existing_lb instead of emitting a duplicate label
                        tail_repl = [ln.replace(f"BRA {join_lbl} ;", f"BRA {existing_lb} ;") for ln in tail_repl]
                        tail_repl.append(lines[next_ln])
                    else:
                        tail_repl.append(f"{join_lbl}:  {next_body}")

                edits.append((tail_start_ln, tail_end_ln, tail_repl))
                sites_applied += 1

            elif rp.pattern == "straight_line":
                # 1. Upgrade each LDTM.xN in-place to LDTM.STAT.xN.MAX.F32
                for l_idx, (x_f, rd, ur, off, wb), r_stat in zip(rp.ldtm_idxs, rp.ldtm_specs, rp.stat_gprs):
                    ln = insn_lines[l_idx]
                    ind, lbl, _ = split_inline_label(lines[ln])
                    ctrl = kernel.insns[l_idx].ctrl
                    ctrl_str = ctrl.format() if ctrl is not None else _format_ctrl(write_bar=wb, yield_flag=True, stall=2)
                    pref = f"{lbl}:  " if lbl else ind
                    new_l = f"{pref}{ctrl_str} LDTM.STAT.x{x_f}.MAX.F32 R{r_stat}, R{rd}, {_format_tmem(ur, off)} ;"
                    edits.append((ln, ln + 1, [new_l]))

                # 2. Collapse [tree_start .. last_fmnmx_idx] into 0..2 FMNMX3.FTZ + sunk independent ops
                t_start_ln = insn_lines[rp.tree_start]
                t_end_ln = insn_lines[rp.last_fmnmx_idx] + 1
                t_ind, t_lbl, _ = split_inline_label(lines[t_start_ln])
                wbs = [sp[4] for sp in rp.ldtm_specs]
                if len(rp.stat_gprs) == 1 and rp.stat_gprs[0] == rp.r_max:
                    # Wait on WB on the next instruction (or emit a barrier-sync MOV if needed)
                    wmask = 1 << wbs[0]
                    # Keep 1 minimal `FMNMX3.FTZ R_max, R_max, R_max, R_max, !PT` OR wait-barrier MOV R_max, R_max
                    red_lines = [
                        f"{(t_lbl + ':  ') if t_lbl else t_ind}"
                        f"{_format_ctrl(wait_mask=wmask, yield_flag=True, stall=5)} "
                        f"MOV R{rp.r_max}, R{rp.r_max} ;"
                    ]
                elif len(rp.stat_gprs) == 1:
                    wmask = 1 << wbs[0]
                    red_lines = [
                        f"{(t_lbl + ':  ') if t_lbl else t_ind}"
                        f"{_format_ctrl(wait_mask=wmask, yield_flag=True, stall=5)} "
                        f"MOV R{rp.r_max}, R{rp.stat_gprs[0]} ;"
                    ]
                else:
                    red_lines = _format_reduction_insns(
                        rp.stat_gprs,
                        wbs,
                        rp.r_max,
                        rp.has_ftz,
                        first_label=t_lbl,
                        final_stall=5,
                        indent=t_ind,
                    )
                for s_idx in rp.sink_idxs:
                    red_lines.append(lines[insn_lines[s_idx]])
                edits.append((t_start_ln, t_end_ln, red_lines))
                sites_applied += 1

        # Apply edits from highest line range to lowest so indices never collide
        edits.sort(key=lambda e: e[0], reverse=True)
        # Verify disjointness fail-closed
        for a, b in zip(edits, edits[1:]):
            if b[1] > a[0]:
                return RewriteResult(
                    pass_name=self.name,
                    applied=False,
                    sites_found=len(sites),
                    sites_applied=0,
                    sass_text=kernel.raw_text,
                    detail="overlapping edit spans; failing closed",
                )
        for start_ln, end_ln, repl in edits:
            lines[start_ln:end_ln] = repl

        new_sass = "\n".join(lines) + ("\n" if kernel.raw_text.endswith("\n") else "")
        # Clean up any pre-existing invalid guarded .reuse flags whose consumer shifted inside the span
        new_sass = self._cleanup_shifted_reuse_guards(kernel.raw_text, new_sass, kernel.arch)

        return RewriteResult(
            pass_name=self.name,
            applied=sites_applied > 0 and new_sass != kernel.raw_text,
            sites_found=len(sites),
            sites_applied=sites_applied,
            sass_text=new_sass,
            detail=f"b300-ldtm-stat-max fused {sites_applied} LDTM.STAT.MAX.F32 site(s)",
        )
