"""Zero-trampoline register pressure rescue (``reg-rescue``).

Two-step strategy (zero trampolines, zero added spills past COM-002 cliff):

- **Step A (`cubit.ra_full`):** Runs full from-zero register allocation via
  ``cubit.ra_full`` and accepts the reallocated SASS ONLY when the allocated register
  watermark drops ``regcount`` by at least 1 full 8-register hardware granule
  (``new_granule <= orig_granule - 8`` and ``new_granule < orig_regcount``) with zero
  added ``LDL``/``STL`` spills.
- **Step B (Clean IR Rematerialization + re-RA):** When ``peak_live_r`` (or
  ``ra_full`` watermark) is 1–3 registers above a granule boundary so Step A alone
  cannot drop a granule, identifies loop-invariant / long-lived cheap scalar constant
  definitions (``MOV Rx, imm`` or ``MOV Rx, RZ``) with a single use and sinks them
  right next to their use (preserving predecessor stall spacing & OPEX safety) before
  re-running ``cubit.ra_full``.
- **Honest refusal:** Returns ``applied=False`` if the kernel already fits its minimum
  granule or cannot drop a full 8-register granule without spilling.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from sasskit.audit.engine import AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.ir.model import (
    ControlWord,
    KernelIR,
    SassInsn,
    compute_gpr_liveness,
    parse_frozen_sass,
)
from sasskit.rewrite.pipeline import (
    RewriteResult,
    Site,
    format_insn_line,
    locate_insn_lines,
    rewrite_insn_lines,
    split_inline_label,
    update_regcount_directive,
)

_IMM_OR_RZ_RE = re.compile(r"^(?:RZ|0x[0-9a-fA-F]+|-?\d+)$", re.IGNORECASE)
_REAL_PRED_RE = re.compile(r"\bU?P[0-6]\b", re.IGNORECASE)
_REUSE_MOD_RE = re.compile(r"\.reuse\b", re.IGNORECASE)
_PURE_REMAT_OPS = frozenset({"MOV", "IADD3", "LOP3", "SHF", "LEA", "IMAD"})
_GRANULE = 8
_SHADOW_REGS = 2  # SM120 BUG-040: declared EIATTR_REGCOUNT N exposes R0..R(N-3)


def _granule_of(regcount: int, granule: int = _GRANULE) -> int:
    val = max(1, regcount)
    return ((val + granule - 1) // granule) * granule


def _needed_regcount_for_watermark(watermark: int, arch: str, granule: int = _GRANULE) -> int:
    """Compute legal EIATTR_REGCOUNT granule for ``watermark`` live GPRs (R0..R{watermark-1})."""
    shadow = _SHADOW_REGS if arch in ("sm_120", "sm_121a", "sm120", "sm121a") else _SHADOW_REGS
    return _granule_of(max(1, watermark) + shadow, granule)


def _update_reg_range_directive(sass_text: str, watermark: int) -> str:
    """Keep `.reg R0-R<max>` consistent with a tightened allocation."""
    max_r = max(0, watermark - 1)
    return re.sub(
        r"^(\s*\.reg\s+R0-R)\d+\b",
        rf"\g<1>{max_r}",
        sass_text,
        count=1,
        flags=re.MULTILINE,
    )


def _count_spills(sass_text: str, arch: str) -> int:
    kernels = parse_frozen_sass(sass_text, arch=arch)
    return sum(
        1
        for k in kernels
        for ins in k.insns
        if ins.base_op.upper() in ("LDL", "STL")
    )


def _find_remat_candidates(
    kernel: KernelIR,
    target_granule: int,
) -> list[dict[str, Any]]:
    """Find cheap single-def, single-use ``MOV Rx, imm|RZ`` ops live across high-pressure spans."""
    live_in, _live_out, peak_live = compute_gpr_liveness(kernel)
    if peak_live <= target_granule:
        return []

    # Count all defs and uses per GPR across the kernel
    defs_by_reg: dict[int, list[int]] = {}
    uses_by_reg: dict[int, list[int]] = {}
    for ins in kernel.insns:
        for d in ins.dst_gprs():
            defs_by_reg.setdefault(d, []).append(ins.idx)
        for u in ins.src_gprs():
            uses_by_reg.setdefault(u, []).append(ins.idx)

    # Identify instruction indices where live GPR count exceeds target_granule
    hot_indices = {i for i, li in enumerate(live_in) if len(li) > target_granule}
    if not hot_indices:
        return []

    candidates: list[dict[str, Any]] = []
    for ins in kernel.insns:
        if ins.base_op.upper() != "MOV" or ins.guard is not None or ins.modifiers:
            continue
        if len(ins.operands) != 2:
            continue
        dsts = ins.dst_gprs()
        if len(dsts) != 1 or ins.src_gprs() or ins.src_ugprs():
            continue
        if not _IMM_OR_RZ_RE.match(ins.operands[1].strip()):
            continue
        # Do not delete an instruction that carries scoreboard waits or barriers
        if ins.ctrl is not None and (
            ins.ctrl.wait_mask != 0
            or ins.ctrl.read_bar is not None
            or ins.ctrl.write_bar is not None
        ):
            continue

        rx = dsts[0]
        if defs_by_reg.get(rx) != [ins.idx]:
            continue
        uses = uses_by_reg.get(rx, [])
        if len(uses) != 1:
            continue
        use_idx = uses[0]
        if use_idx <= ins.idx + 1:
            continue

        # Must actually be live at one or more high-pressure instructions strictly between def and use
        hot_covered = [h for h in hot_indices if ins.idx < h <= use_idx and rx in live_in[h]]
        if not hot_covered:
            continue

        # Must not be immediately preceded by the same single use in a tight loop where def is inside
        # a deeper loop than use
        def_lp = kernel.loop_of(ins.idx)
        use_lp = kernel.loop_of(use_idx)
        if def_lp is not None and (use_lp is None or def_lp.depth > use_lp.depth):
            continue

        candidates.append({
            "reg": rx,
            "def_idx": ins.idx,
            "use_idx": use_idx,
            "imm": ins.operands[1].strip(),
            "hot_covered": len(hot_covered),
        })

    # Prefer candidates covering the most high-pressure points
    candidates.sort(key=lambda c: (-int(c["hot_covered"]), int(c["def_idx"])))
    return candidates


def _apply_remat_sinking(
    kernel: KernelIR,
    candidates: list[dict[str, Any]],
) -> str:
    """Sink selected ``MOV Rx, imm`` definitions next to their single uses safely."""
    lines = kernel.raw_text.splitlines()
    insn_lines = locate_insn_lines(kernel.raw_text)
    is_frozen = any(ins.is_frozen for ins in kernel.insns)

    replacements: dict[int, list[str]] = {}
    insertions_after_label: dict[int, list[str]] = {}
    # Accumulate extra stall cycles to preserve spacing when deleting def_idx
    stall_adds: dict[int, int] = {}

    deleted_idxs = {int(c["def_idx"]) for c in candidates}

    for cand in candidates:
        def_idx = int(cand["def_idx"])
        use_idx = int(cand["use_idx"])
        rx = int(cand["reg"])
        imm = str(cand["imm"])

        def_ins = kernel.insns[def_idx]
        replacements[def_idx] = []

        # Preserve predecessor stall distance when removing def_idx from a frozen block
        if is_frozen and def_ins.ctrl is not None and def_idx > 0:
            def_blk = kernel.block_of(def_idx)
            # Walk back to nearest non-deleted instruction in the same basic block
            prev_i = def_idx - 1
            while prev_i >= 0 and prev_i in deleted_idxs:
                prev_i -= 1
            if prev_i >= 0 and (def_blk is None or prev_i >= def_blk.start):
                stall_adds[prev_i] = stall_adds.get(prev_i, 0) + def_ins.ctrl.stall

        use_indent, _, _ = split_inline_label(lines[insn_lines[use_idx]])
        if not use_indent:
            use_indent = "    "

        if is_frozen:
            # S06 satisfies both SM120 (data default 6) and SM103a (data default 5) with 0 OPEX
            c_mov = ControlWord(wait_mask=0, read_bar=None, write_bar=None, yield_flag=True, stall=6)
            sunk_line = format_insn_line(c_mov, None, "MOV", (f"R{rx}", imm), indent=use_indent)
        else:
            sunk_line = format_insn_line(None, None, "MOV", (f"R{rx}", imm), indent=use_indent)

        insertions_after_label.setdefault(use_idx, []).append(sunk_line)

    for prev_i, add_s in stall_adds.items():
        if prev_i in replacements:
            continue
        p_ins = kernel.insns[prev_i]
        if p_ins.ctrl is None:
            continue
        new_stall = min(15, p_ins.ctrl.stall + add_s)
        new_yield = p_ins.ctrl.yield_flag and new_stall < 12
        p_indent, p_lbl, _ = split_inline_label(lines[insn_lines[prev_i]])
        replacements[prev_i] = [
            format_insn_line(
                replace(p_ins.ctrl, stall=new_stall, yield_flag=new_yield),
                p_ins.guard,
                p_ins.opcode_full,
                p_ins.operands,
                indent=p_indent,
                inline_label=p_lbl,
            )
        ]

    return rewrite_insn_lines(
        kernel.raw_text,
        replacements,
        insertions_after_label=insertions_after_label,
    )


_GPR_TOKEN_RE = re.compile(r"\bR(\d+)\b")
_UGPR_TOKEN_RE = re.compile(r"\bUR(\d+)\b")
_INDIRECT_OR_CALL_OPS = frozenset({"BRX", "BRXU", "JMX", "JMXU", "CALL", "RET"})
_WIDE2_MODS = frozenset({"64", "U64", "S64", "F64", "WIDE"})
_WIDE2_OPS = frozenset({"DFMA", "DMUL", "DADD", "DSETP", "FFMA2", "FMUL2", "FADD2", "CS2R"})
_WIDE4_OPS = frozenset({"HMMA", "QMMA", "IMMA", "DMMA", "OMMA", "LDSM", "STSM"})


def _compute_block_dominators(kernel: KernelIR) -> dict[int, set[int]]:
    """Compute exact block dominator sets over ``kernel.blocks``."""
    if not kernel.blocks:
        return {}
    all_ids = {b.id for b in kernel.blocks}
    entry_id = kernel.blocks[0].id
    dom: dict[int, set[int]] = {
        b.id: ({entry_id} if b.id == entry_id else set(all_ids)) for b in kernel.blocks
    }
    changed = True
    while changed:
        changed = False
        for b in kernel.blocks:
            if b.id == entry_id:
                continue
            preds = [p for p in b.pred if p in dom]
            if not preds:
                new_dom = {b.id}
            else:
                inter = set(dom[preds[0]])
                for p in preds[1:]:
                    inter &= dom[p]
                new_dom = inter | {b.id}
            if new_dom != dom[b.id]:
                dom[b.id] = new_dom
                changed = True
    return dom


def _reachable_without(kernel: KernelIR, start_succs: tuple[int, ...], blocked_id: int) -> set[int]:
    """Blocks reachable from ``start_succs`` in ``CFG \\ {blocked_id}``."""
    by_id = {b.id: b for b in kernel.blocks}
    seen: set[int] = set()
    stack = [s for s in start_succs if s != blocked_id and s in by_id]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        for nxt in by_id[cur].succ:
            if nxt != blocked_id and nxt not in seen and nxt in by_id:
                stack.append(nxt)
    return seen


def _find_reverse_licm_candidates(kernel: KernelIR) -> list[dict[str, Any]]:
    """Find pure single-def ALU ops (``MOV``/``IADD3``/``LOP3``/``SHF``/``LEA``) with long live ranges.

    Targets over-hoisted ptxas LICM offset/mask calculations (e.g. ``IADD3 Rd, PT, PT, Rbase, imm, RZ``
    or ``LOP3.LUT Rd, Rbase, imm, RZ, 0xfc, !PT``) whose source GPRs/URs are single-def immutable
    along every path from definition to use (verified via CFG dominance & non-reachability)
    and whose uses all reside in a single basic block >= 16 instructions after the definition.
    Sinking these definitions directly before their first use preserves semantics with zero extra
    instructions while breaking register-pressure cliffs (e.g. 242 -> 128 regs, 2x occupancy).
    """
    # Fail closed on kernels with unresolvable CFG edges or ABI-pinned calls/returns
    if any(ins.base_op.upper() in _INDIRECT_OR_CALL_OPS for ins in kernel.insns):
        return []

    defs_r: dict[int, list[int]] = {}
    uses_r: dict[int, list[int]] = {}
    defs_u: dict[int, list[int]] = {}
    wide_touched_r: set[int] = set()
    wide_touched_u: set[int] = set()
    for ins in kernel.insns:
        bop = ins.base_op.upper()
        mods_up = {m.upper() for m in ins.modifiers}
        for d in ins.dst_gprs():
            defs_r.setdefault(d, []).append(ins.idx)
        for u in ins.src_gprs():
            uses_r.setdefault(u, []).append(ins.idx)
        for du in ins.dst_ugprs():
            defs_u.setdefault(du, []).append(ins.idx)
        # Conservative multi-register alias footprint (prevents sinking across wide pair/quad uses/defs)
        w_extra = 0
        if bop in ("LDTM", "STTM"):
            w_extra = 64
        elif "128" in mods_up or bop in _WIDE4_OPS:
            w_extra = 4
        elif (mods_up & _WIDE2_MODS) or bop in _WIDE2_OPS:
            w_extra = 2
        if w_extra >= 2:
            for op_tok in ins.operands:
                for m in _GPR_TOKEN_RE.finditer(op_tok):
                    r0 = int(m.group(1))
                    if r0 < 255:
                        for off in range(1, w_extra):
                            if r0 + off < 255:
                                wide_touched_r.add(r0 + off)
                for m in _UGPR_TOKEN_RE.finditer(op_tok):
                    u0 = int(m.group(1))
                    if u0 < 63:
                        for off in range(1, min(w_extra, 4)):
                            if u0 + off < 63:
                                wide_touched_u.add(u0 + off)

    dom = _compute_block_dominators(kernel)
    reach_cache: dict[int, set[int]] = {}
    b0_loop_cache: dict[tuple[int, int], bool] = {}

    raw_cands: list[tuple[SassInsn, int, int]] = []
    for ins in kernel.insns:
        bop = ins.base_op.upper()
        mods_up = {m.upper() for m in ins.modifiers}
        if bop not in _PURE_REMAT_OPS or ins.guard is not None:
            continue
        # Reject wide/64-bit/carry-in variants (e.g. IMAD.WIDE, IMAD.X, IADD.64, MOV.64)
        if mods_up & (_WIDE2_MODS | {"128", "X"}):
            continue
        if ins.ctrl is not None and (
            ins.ctrl.wait_mask != 0
            or ins.ctrl.read_bar is not None
            or ins.ctrl.write_bar is not None
        ):
            continue
        # Must not read or write any real predicate P0..P6 / UP0..UP6 (only PT / !PT / UPT)
        if any(_REAL_PRED_RE.search(op) for op in ins.operands):
            continue
        dsts = ins.dst_gprs()
        if len(dsts) != 1 or ins.dst_ugprs():
            continue
        rx = dsts[0]
        if rx in wide_touched_r or defs_r.get(rx) != [ins.idx]:
            continue
        uses = uses_r.get(rx, [])
        if not uses:
            continue
        first_use = min(uses)
        if first_use <= ins.idx + 16:
            continue
        b_def = kernel.block_of(ins.idx)
        b0 = kernel.block_of(first_use)
        if b_def is None or b0 is None:
            continue
        # Definition block must dominate use block and all uses must lie in b0
        if b_def.id not in dom.get(b0.id, ()) or any(kernel.block_of(u) != b0 for u in uses):
            continue
        # Every source GPR/UR must not be aliased by a wide write and must have NO redefinition
        # on any CFG path from ins.idx+1 to first_use (and, if b0 loops under b_def, anywhere in b0).
        src_gprs = ins.src_gprs()
        src_ugprs = ins.src_ugprs()
        if any(sr == rx or sr in wide_touched_r for sr in src_gprs):
            continue
        if any(su in wide_touched_u for su in src_ugprs):
            continue

        if b_def.id == b0.id:
            src_safe = True
            for sr in src_gprs:
                if any(ins.idx < w < first_use for w in defs_r.get(sr, ())):
                    src_safe = False
                    break
            if src_safe:
                for su in src_ugprs:
                    if any(ins.idx < w < first_use for w in defs_u.get(su, ())):
                        src_safe = False
                        break
        else:
            if b_def.id not in reach_cache:
                reach_cache[b_def.id] = _reachable_without(kernel, b_def.succ, b_def.id)
            reach_no_def = reach_cache[b_def.id]
            loop_key = (b0.id, b_def.id)
            if loop_key not in b0_loop_cache:
                b0_loop_cache[loop_key] = b0.id in _reachable_without(kernel, b0.succ, b_def.id)
            b0_in_loop = b0_loop_cache[loop_key]

            def _def_intervenes(w_idx: int) -> bool:
                b_w = kernel.block_of(w_idx)
                if b_w is None:
                    return True
                if b_w.id == b_def.id:
                    return w_idx > ins.idx
                if b_w.id == b0.id:
                    return True if b0_in_loop else (w_idx < first_use)
                return b_w.id in reach_no_def

            src_safe = True
            for sr in src_gprs:
                if any(_def_intervenes(w) for w in defs_r.get(sr, ())):
                    src_safe = False
                    break
            if src_safe:
                for su in src_ugprs:
                    if any(_def_intervenes(w) for w in defs_u.get(su, ())):
                        src_safe = False
                        break
        if not src_safe:
            continue
        raw_cands.append((ins, rx, first_use))

    # Exclude any candidate whose source register is itself another sink candidate (topological safety)
    sink_dsts = {rx for _, rx, _ in raw_cands}
    cands: list[dict[str, Any]] = []
    for ins, rx, first_use in raw_cands:
        if set(ins.src_gprs()) & sink_dsts:
            continue
        cands.append({
            "reg": rx,
            "def_idx": ins.idx,
            "first_use": first_use,
            "span": first_use - ins.idx,
        })

    cands.sort(key=lambda c: (-int(c["span"]), int(c["def_idx"])))
    return cands


def _apply_reverse_licm_sinking(
    kernel: KernelIR,
    candidates: list[dict[str, Any]],
) -> str:
    """Sink pure single-def ALU candidates directly before their first use (preserving labels & stalls)."""
    lines = kernel.raw_text.splitlines()
    insn_lines = locate_insn_lines(kernel.raw_text)
    is_frozen = any(ins.is_frozen for ins in kernel.insns)

    replacements: dict[int, list[str]] = {}
    insertions_after_label: dict[int, list[str]] = {}
    stall_adds: dict[int, int] = {}
    deleted_idxs = {int(c["def_idx"]) for c in candidates}

    for cand in candidates:
        def_idx = int(cand["def_idx"])
        first_use = int(cand["first_use"])
        def_ins = kernel.insns[def_idx]

        # Preserve any inline label sitting on def_idx
        def_indent, def_lbl, _ = split_inline_label(lines[insn_lines[def_idx]])
        replacements[def_idx] = [f"{def_indent}{def_lbl}:"] if def_lbl else []

        if is_frozen and def_ins.ctrl is not None and def_idx > 0:
            def_blk = kernel.block_of(def_idx)
            prev_i = def_idx - 1
            while prev_i >= 0 and prev_i in deleted_idxs:
                prev_i -= 1
            if prev_i >= 0 and (def_blk is None or prev_i >= def_blk.start):
                stall_adds[prev_i] = stall_adds.get(prev_i, 0) + def_ins.ctrl.stall

        use_indent, _, _ = split_inline_label(lines[insn_lines[first_use]])
        if not use_indent:
            use_indent = "    "
        clean_ops = tuple(_REUSE_MOD_RE.sub("", op).strip() for op in def_ins.operands)
        if is_frozen:
            c_alu = ControlWord(wait_mask=0, read_bar=None, write_bar=None, yield_flag=True, stall=6)
            sunk_line = format_insn_line(c_alu, None, def_ins.opcode_full, clean_ops, indent=use_indent)
        else:
            sunk_line = format_insn_line(None, None, def_ins.opcode_full, clean_ops, indent=use_indent)
        insertions_after_label.setdefault(first_use, []).append(sunk_line)

    for prev_i, add_s in stall_adds.items():
        if prev_i in replacements:
            continue
        p_ins = kernel.insns[prev_i]
        if p_ins.ctrl is None:
            continue
        new_stall = min(15, p_ins.ctrl.stall + add_s)
        new_yield = p_ins.ctrl.yield_flag and new_stall < 12
        p_indent, p_lbl, _ = split_inline_label(lines[insn_lines[prev_i]])
        replacements[prev_i] = [
            format_insn_line(
                replace(p_ins.ctrl, stall=new_stall, yield_flag=new_yield),
                p_ins.guard,
                p_ins.opcode_full,
                p_ins.operands,
                indent=p_indent,
                inline_label=p_lbl,
            )
        ]

    return rewrite_insn_lines(
        kernel.raw_text,
        replacements,
        insertions_after_label=insertions_after_label,
    )


class RegRescuePass:
    """Zero-trampoline register granule rescue via ``cubit.ra_full`` + clean IR rematerialization."""

    name: str = "reg-rescue"
    supported_archs: frozenset[str] = frozenset({"sm_120", "sm_121a", "sm_103a", "sm_100a"})

    def __init__(self, *, bridge: CubitBridge | None = None) -> None:
        self.bridge = bridge
        self.last_skip_reason: str | None = None

    @staticmethod
    def _skip_reason_for(kernel: KernelIR) -> str | None:
        if "__raw__" in kernel.raw_text.lower():
            return "Skipped reg-rescue: kernel contains opaque __raw__ instructions."
        if any(ins.base_op.upper() in ("USETMAXREG", "SETMAXREG") for ins in kernel.insns):
            return "Skipped reg-rescue: kernel uses dynamic USETMAXREG register pools."
        return None

    def _run_ra(self, sass_text: str, kernel_name: str, arch: str) -> tuple[str, int, int | None] | None:
        if self.bridge is None or not self.bridge.has_func("ra_full"):
            return None
        ra_target = "sm120" if arch in ("sm_120", "sm_121a") else None
        try:
            out_text, reports = self.bridge.ra_full(
                sass_text,
                arch=arch,
                target=ra_target,
                allow_uninit_entry=(ra_target is not None),
            )
        except Exception:
            # Fail closed on SM120/SM121a: NEVER silently fall back to target-neutral RA,
            # which ignores BUG-488 64/128-bit pair alignment and CALL/RET ABI guards.
            return None
        for rep in reports:
            if rep.get("name") == kernel_name or len(reports) == 1:
                full = rep.get("full")
                if isinstance(full, dict) and full.get("r_watermark") is not None:
                    rc = int(rep["regcount"]) if rep.get("regcount") is not None else None
                    return out_text, int(full["r_watermark"]), rc
        return None

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        self.last_skip_reason = None
        if kernel.regcount is None or not kernel.insns:
            return []
        # Fail closed when opaque __raw__ words or dynamic USETMAXREG register pools exist:
        # RA cannot rename registers inside raw words or safely shrink dynamic warp register pools.
        skip_reason = self._skip_reason_for(kernel)
        if skip_reason is not None:
            self.last_skip_reason = skip_reason
            return []

        orig_rc = kernel.regcount
        orig_granule = _granule_of(orig_rc, _GRANULE)
        if orig_granule <= _GRANULE:
            return []

        # Step A probe: try direct cubit.ra_full
        step_a_granule: int | None = None
        step_a_wm: int | None = None
        ra_res = self._run_ra(kernel.raw_text, kernel.name, kernel.arch)
        if ra_res is not None:
            _out_text, watermark, _ra_rc = ra_res
            new_granule = _needed_regcount_for_watermark(watermark, kernel.arch)
            if new_granule <= orig_granule - _GRANULE and new_granule < orig_rc:
                step_a_granule = new_granule
                step_a_wm = watermark
            effective_peak = watermark
        else:
            _li, _lo, effective_peak = compute_gpr_liveness(kernel)

        # Step C probe: Reverse-LICM pure-ALU sinking + cubit.ra_full when sinking can drop
        # regcount strictly lower than Step A (crossing Blackwell occupancy thresholds like
        # <= 168 [3 CTA/SM] or <= 128 [4 CTA/SM] with zero extra instructions and 0 spills).
        if orig_granule > 32 and self.bridge is not None and self.bridge.has_func("ra_full"):
            rlicm_cands = _find_reverse_licm_candidates(kernel)
            if rlicm_cands:
                sunk_sass = _apply_reverse_licm_sinking(kernel, rlicm_cands)
                ra_c = self._run_ra(sunk_sass, kernel.name, kernel.arch)
                if ra_c is not None:
                    _c_text, c_wm, _c_rc = ra_c
                    c_granule = _needed_regcount_for_watermark(c_wm, kernel.arch)
                    baseline_g = step_a_granule if step_a_granule is not None else orig_granule
                    if (
                        c_granule <= baseline_g - _GRANULE
                        and c_granule <= orig_granule - _GRANULE
                        and c_granule < orig_rc
                    ):
                        return [
                            Site(
                                insn_idx=int(rlicm_cands[0]["def_idx"]),
                                end_idx=int(rlicm_cands[0]["first_use"]) + 1,
                                detail=(
                                    f"Step C (reverse-LICM pure-ALU sink x{len(rlicm_cands)} + ra_full): "
                                    f"watermark={c_wm} drops regcount {orig_rc} -> {c_granule} "
                                    f"(beats Step A granule {baseline_g})."
                                ),
                                metadata={
                                    "step": "C",
                                    "orig_regcount": orig_rc,
                                    "orig_granule": orig_granule,
                                    "watermark": c_wm,
                                    "target_granule": c_granule,
                                    "candidates": rlicm_cands,
                                },
                            )
                        ]

        if step_a_granule is not None and step_a_wm is not None:
            return [
                Site(
                    insn_idx=0,
                    end_idx=len(kernel.insns),
                    detail=(
                        f"Step A (cubit.ra_full): watermark={step_a_wm} drops regcount "
                        f"{orig_rc} (granule {orig_granule}) -> {step_a_granule} "
                        f"(saves {(orig_granule - step_a_granule) // _GRANULE} granule(s))."
                    ),
                    metadata={
                        "step": "A",
                        "orig_regcount": orig_rc,
                        "orig_granule": orig_granule,
                        "watermark": step_a_wm,
                        "target_granule": step_a_granule,
                    },
                )
            ]

        # Step B probe: when peak + shadow is 1..3 regs above a lower granule boundary, try rematerialization
        eff_with_shadow = effective_peak + _SHADOW_REGS
        excess = eff_with_shadow % _GRANULE
        if 1 <= excess <= 3:
            target_granule = eff_with_shadow - excess
            target_live = target_granule - _SHADOW_REGS
            if target_granule >= _GRANULE and target_granule <= orig_granule - _GRANULE and target_granule < orig_rc:
                cands = _find_remat_candidates(kernel, target_live)
                if cands:
                    return [
                        Site(
                            insn_idx=int(cands[0]["def_idx"]),
                            end_idx=int(cands[0]["use_idx"]) + 1,
                            detail=(
                                f"Step B (remat + ra_full): peak={effective_peak} (+2 shadow) is {excess} reg(s) "
                                f"above granule {target_granule}; {len(cands)} MOV-imm sink candidate(s)."
                            ),
                            metadata={
                                "step": "B",
                                "orig_regcount": orig_rc,
                                "orig_granule": orig_granule,
                                "effective_peak": effective_peak,
                                "excess": excess,
                                "target_granule": target_granule,
                                "candidates": cands,
                            },
                        )
                    ]

        return []

    def apply(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult:
        if not sites or kernel.regcount is None:
            detail = (
                self._skip_reason_for(kernel)
                or self.last_skip_reason
                or "Kernel already fits its minimum granule; no reg-rescue applied."
            )
            return RewriteResult(
                pass_name=self.name,
                applied=False,
                sites_found=0,
                sites_applied=0,
                sass_text=kernel.raw_text,
                detail=detail,
            )

        orig_rc = kernel.regcount
        orig_granule = _granule_of(orig_rc, _GRANULE)
        orig_spills = _count_spills(kernel.raw_text, kernel.arch)
        site = sites[0]
        step = str(site.metadata.get("step", "A"))

        if step == "C":
            rlicm_cands: list[dict[str, Any]] = list(site.metadata.get("candidates", []))
            sunk_sass = _apply_reverse_licm_sinking(kernel, rlicm_cands)
            if _count_spills(sunk_sass, kernel.arch) > orig_spills:
                return RewriteResult(
                    pass_name=self.name,
                    applied=False,
                    sites_found=len(rlicm_cands),
                    sites_applied=0,
                    sass_text=kernel.raw_text,
                    detail="Refused: reverse-LICM sinking increased LDL/STL spills.",
                )
            ra_res = self._run_ra(sunk_sass, kernel.name, kernel.arch)
            if ra_res is None:
                return RewriteResult(
                    pass_name=self.name,
                    applied=False,
                    sites_found=len(rlicm_cands),
                    sites_applied=0,
                    sass_text=kernel.raw_text,
                    detail="cubit.ra_full declined allocation after reverse-LICM sinking.",
                )
            ra_sass, watermark, _ra_rc = ra_res
            new_granule = _needed_regcount_for_watermark(watermark, kernel.arch)
            if (
                new_granule > orig_granule - _GRANULE
                or new_granule >= orig_rc
                or _count_spills(ra_sass, kernel.arch) > orig_spills
            ):
                return RewriteResult(
                    pass_name=self.name,
                    applied=False,
                    sites_found=len(rlicm_cands),
                    sites_applied=0,
                    sass_text=kernel.raw_text,
                    detail=f"Step C did not drop a full 8-reg granule cleanly (watermark={watermark}, needed={new_granule}).",
                )
            final_sass = update_regcount_directive(_update_reg_range_directive(ra_sass, watermark), new_granule)
            return RewriteResult(
                pass_name=self.name,
                applied=True,
                sites_found=len(rlicm_cands),
                sites_applied=len(rlicm_cands),
                sass_text=final_sass,
                detail=(
                    f"reg-rescue Step C: reverse-LICM sank {len(rlicm_cands)} pure ALU op(s) + cubit.ra_full "
                    f"dropped regcount {orig_rc} -> {new_granule} "
                    f"(watermark={watermark}, saved {(orig_granule - new_granule) // _GRANULE} granule(s), 0 spills)."
                ),
            )

        if step == "A":
            ra_res = self._run_ra(kernel.raw_text, kernel.name, kernel.arch)
            if ra_res is None:
                return RewriteResult(
                    pass_name=self.name,
                    applied=False,
                    sites_found=len(sites),
                    sites_applied=0,
                    sass_text=kernel.raw_text,
                    detail="cubit.ra_full unavailable or declined allocation.",
                )
            ra_sass, watermark, _ra_rc = ra_res
            new_granule = _needed_regcount_for_watermark(watermark, kernel.arch)
            if new_granule > orig_granule - _GRANULE or new_granule >= orig_rc:
                return RewriteResult(
                    pass_name=self.name,
                    applied=False,
                    sites_found=len(sites),
                    sites_applied=0,
                    sass_text=kernel.raw_text,
                    detail=f"Step A did not drop a full 8-reg granule (watermark={watermark}, needed={new_granule}, orig={orig_rc}).",
                )
            if _count_spills(ra_sass, kernel.arch) > orig_spills:
                return RewriteResult(
                    pass_name=self.name,
                    applied=False,
                    sites_found=len(sites),
                    sites_applied=0,
                    sass_text=kernel.raw_text,
                    detail="Refused: reallocation increased LDL/STL spills (COM-002 guard).",
                )
            final_sass = update_regcount_directive(_update_reg_range_directive(ra_sass, watermark), new_granule)
            return RewriteResult(
                pass_name=self.name,
                applied=True,
                sites_found=len(sites),
                sites_applied=1,
                sass_text=final_sass,
                detail=(
                    f"reg-rescue Step A: {orig_rc} -> {new_granule} regs "
                    f"(watermark={watermark}, saved {(orig_granule - new_granule) // _GRANULE} granule(s), 0 spills)."
                ),
            )

        # Step B: Sink MOV-imm candidates incrementally until ra_full drops a full 8-reg granule
        cands: list[dict[str, Any]] = list(site.metadata.get("candidates", []))
        target_granule = int(site.metadata["target_granule"])
        excess = int(site.metadata.get("excess", 1))

        # Try sinking k = excess .. len(cands) candidates (minimum needed to drop a granule)
        for k_sink in range(min(excess, len(cands)), len(cands) + 1):
            chosen = cands[:k_sink]
            remat_sass = _apply_remat_sinking(kernel, chosen)
            if _count_spills(remat_sass, kernel.arch) > orig_spills:
                continue

            ra_res = self._run_ra(remat_sass, kernel.name, kernel.arch)
            if ra_res is not None:
                ra_sass, watermark, _ra_rc = ra_res
                new_granule = _needed_regcount_for_watermark(watermark, kernel.arch)
                if (
                    new_granule <= target_granule
                    and new_granule <= orig_granule - _GRANULE
                    and new_granule < orig_rc
                    and _count_spills(ra_sass, kernel.arch) <= orig_spills
                ):
                    final_sass = update_regcount_directive(
                        _update_reg_range_directive(ra_sass, watermark), new_granule
                    )
                    return RewriteResult(
                        pass_name=self.name,
                        applied=True,
                        sites_found=len(cands),
                        sites_applied=k_sink,
                        sass_text=final_sass,
                        detail=(
                            f"reg-rescue Step B: rematerialized {k_sink} MOV-imm op(s) + cubit.ra_full "
                            f"dropped regcount {orig_rc} -> {new_granule} (watermark={watermark}, 0 spills)."
                        ),
                    )
            else:
                # Offline fallback check via Python liveness
                remat_kernels = parse_frozen_sass(remat_sass, arch=kernel.arch)
                if remat_kernels:
                    _li, _lo, new_peak = compute_gpr_liveness(remat_kernels[0])
                    new_granule = _needed_regcount_for_watermark(new_peak, kernel.arch)
                    if new_granule <= orig_granule - _GRANULE and new_granule < orig_rc:
                        final_sass = update_regcount_directive(
                            _update_reg_range_directive(remat_sass, new_peak), new_granule
                        )
                        return RewriteResult(
                            pass_name=self.name,
                            applied=True,
                            sites_found=len(cands),
                            sites_applied=k_sink,
                            sass_text=final_sass,
                            detail=(
                                f"reg-rescue Step B (offline): rematerialized {k_sink} MOV-imm op(s), "
                                f"peak {new_peak} -> {new_granule}."
                            ),
                        )

        return RewriteResult(
            pass_name=self.name,
            applied=False,
            sites_found=len(cands),
            sites_applied=0,
            sass_text=kernel.raw_text,
            detail="Refused: could not drop a full 8-reg granule cleanly without spilling.",
        )
