"""Legal ``.reuse`` flag repair & injection with Blackwell ``Y=1`` & RFC safety guards (Notes #011, #024).

Three silicon-safe transformations:
0. **Zero-write-snoop RFC hazard repair (#024):** Detects pre-existing ``Y=1`` ``.reuse``
   entries overwritten without read-eviction or ``Y=0`` flush before a subsequent read at
   ``S >= 6`` (or self-overwriting ``.reuse``) and strips the poisoned ``.reuse`` flag.
1. **Dead ``.reuse`` repair:** On Blackwell, ``Y=0`` disables the operand reuse cache
   100%. For instructions carrying ``.reuse`` with ``Y=0``:
   - Guards against naive ``h0 -> h1`` (``Y=0 -> Y=1``) flipping on ``FFMA2`` inside
     ``LDS.128``-backed loops (``-3.7%`` regression per Note #024) unless ``force_ffma2_y1=True``.
   - Runs the 6-entry ``(3 slots x 2 banks)`` zero-write-snoop RFC abstract interpreter
     before enabling ``Y=1``; if ``stall < 12`` (OPEX-safe), not self-overwritten, and
     RFC-safe, enables ``Y=1``; otherwise strips the dead/unsafe ``.reuse`` flag.
2. **Short-window ``.reuse`` injection:** Within straight-line basic blocks, finds repeated
   GPR source reads within a 1..4-instruction collector window on eligible ALU/FMA/IMAD/FFMA2
   instructions where the source register is not overwritten in between (nor by the earlier
   instruction itself), respects the ``LDS.128`` ``FFMA2`` ``h0 -> h1`` guard, verifies
   the 6-entry zero-write-snoop RFC safety guard, and confirms ``cubit.encode`` acceptance.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from sasskit.audit.engine import AuditPlan
from sasskit.audit.rules_common import analyze_rfc_zero_write_snoop
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.ir.model import ControlWord, KernelIR, SassInsn, _strip_comment
from sasskit.rewrite.pipeline import (
    RewriteResult,
    Site,
    format_insn_body,
    format_insn_line,
    locate_insn_lines,
    rewrite_insn_lines,
    split_inline_label,
    try_encode,
)

_REUSE_INJECT_OPS = frozenset({
    "FFMA",
    "FFMA2",
    "FMUL",
    "FMUL2",
    "FADD",
    "FADD2",
    "HFMA2",
    "HADD2",
    "HMUL2",
    "IMAD",
    "IADD3",
    "VIADD",
    "ISETP",
    "LOP3",
    "SHF",
    "PRMT",
    "LEA",
    "FMNMX",
    "IMNMX",
})

_WINDOW_BARRIER_OPS = frozenset({
    "BRA",
    "BRX",
    "BRXU",
    "JMP",
    "JMX",
    "JMXU",
    "CALL",
    "EXIT",
    "RET",
    "TRAP",
    "BAR",
    "BSYNC",
    "BSSY",
    "WARPSYNC",
    "LDG",
    "LDSM",
    "LDL",
    "STG",
    "STS",
    "STL",
    "HMMA",
    "QMMA",
    "IMMA",
    "DMMA",
    "UTCHMMA",
    "UTCQMMA",
})

_DIRECT_GPR_RE = re.compile(r"^[+-|!~]*R(\d+)\b")
_STRIP_REUSE_RE = re.compile(r"\.reuse\b")


def _src_start_index(ins: SassInsn) -> int:
    op_up = ins.base_op.upper()
    if op_up == "IADD3" and len(ins.operands) >= 4:
        # IADD3 Rd, [P0, P1,] Ra, Rb, Rc
        src_start = 1
        while src_start < len(ins.operands) and ins.operands[src_start].strip().lstrip("!").startswith(("P", "UP")):
            src_start += 1
        return src_start
    if op_up in ("ISETP", "FSETP", "DSETP", "HSETP2"):
        # ISETP.* Pd0, Pd1, Ra, Rb, Ps -> source slot 0 starts after the 2 destination predicates
        src_start = 0
        while src_start < min(2, len(ins.operands)) and ins.operands[src_start].strip().lstrip("!").startswith(("P", "UP")):
            src_start += 1
        return src_start
    if op_up == "IMAD" and len(ins.operands) >= 2 and ins.operands[1].strip().lstrip("!").startswith(("P", "UP")):
        return 2
    if op_up == "LOP3" and len(ins.operands) >= 2 and ins.operands[0].strip().lstrip("!").startswith("P"):
        return 2
    return 1


def _is_pair_src_operand(ins: SassInsn, slot_pos: int, tok: str) -> bool:
    """True when source operand at ``slot_pos`` accesses a 64-bit register pair ``(Rn, Rn+1)``."""
    op_up = ins.base_op.upper()
    tok_up = tok.upper()
    return (
        ".64" in tok
        or ".F32X2" in tok_up
        or (
            op_up in ("FFMA2", "FMUL2", "FADD2")
            and not (".F32" in tok_up and ".F32X2" not in tok_up)
        )
        or (op_up == "IMAD" and ins.has_modifier("WIDE") and slot_pos == 2)
        or (
            op_up in ("IADD", "MOV", "SEL", "DFMA", "DADD", "DMUL", "DMNMX", "DSETP")
            and (ins.has_modifier("64") or ins.has_modifier("F64") or op_up.startswith("D"))
        )
    )


def _src_gpr_slots(ins: SassInsn) -> list[tuple[int, int, int, tuple[int, ...]]]:
    """Return ``[(slot_idx, operand_idx, base_gpr, reg_span), ...]`` for direct GPR sources.

    ``slot_idx`` indexes the instruction's source operand position (0=A, 1=B, 2=C) so
    we match Blackwell's per-slot operand collector reuse cache accurately.
    """
    op_up = ins.base_op.upper()
    if op_up not in _REUSE_INJECT_OPS or not ins.operands:
        return []

    src_start = _src_start_index(ins)

    slots: list[tuple[int, int, int, tuple[int, ...]]] = []
    slot_pos = 0
    for op_idx in range(src_start, len(ins.operands)):
        tok = ins.operands[op_idx].strip()
        if tok.startswith(("[", "desc[", "c[", "tmem[", "UR", "-UR", "|UR", "P", "!P", "UP", "!UP")):
            slot_pos += 1
            continue
        if tok.lstrip("+-|!~").startswith("RZ"):
            slot_pos += 1
            continue
        m = _DIRECT_GPR_RE.match(tok)
        if not m:
            slot_pos += 1
            continue
        r = int(m.group(1))
        if r >= 255:
            slot_pos += 1
            continue
        is_pair = _is_pair_src_operand(ins, slot_pos, tok)
        span = (r, r + 1) if (is_pair and r + 1 < 255) else (r,)
        slots.append((slot_pos, op_idx, r, span))
        slot_pos += 1

    return slots


def _append_reuse(operand: str) -> str:
    """Append ``.reuse`` cleanly to a direct GPR operand token (respecting trailing ``|``)."""
    tok = operand.strip()
    if _STRIP_REUSE_RE.search(tok):
        return tok
    if tok.endswith("|"):
        return f"{tok}.reuse"
    return f"{tok}.reuse"


def _strip_reuse(operand: str) -> str:
    return _STRIP_REUSE_RE.sub("", operand)


def _rfc_hazard_key(h: dict[str, Any]) -> tuple[str, int, int, int, int, int]:
    return (
        str(h["kind"]),
        int(h["cached_at"]),
        int(h["dirty_by"]),
        int(h["consumer_idx"]),
        int(h["slot"]),
        int(h["reg_num"]),
    )


def _lds128_loop_insns(kernel: KernelIR) -> set[int]:
    """Return all instruction indices belonging to natural loops that contain ``LDS.128``."""
    out: set[int] = set()
    for lp in kernel.loops:
        has_lds128 = any(
            kernel.insns[i].base_op.upper() == "LDS" and kernel.insns[i].has_modifier("128")
            for i in lp.body_insns
        )
        if has_lds128:
            out.update(lp.body_insns)
    return out


def _has_reused_self_clobber(ins: SassInsn) -> bool:
    dst_set = set(ins.dst_gprs())
    if not dst_set:
        return False
    src_start = _src_start_index(ins)
    for op_idx, tok in enumerate(ins.operands):
        if not _STRIP_REUSE_RE.search(tok):
            continue
        m = _DIRECT_GPR_RE.match(tok.strip())
        if not m:
            continue
        r = int(m.group(1))
        slot_pos = max(0, op_idx - src_start)
        is_pair = _is_pair_src_operand(ins, slot_pos, tok)
        if r in dst_set or (is_pair and (r + 1) in dst_set):
            return True
    return False


def _has_opaque_raw_insns(kernel: KernelIR) -> bool:
    """Fail-closed check: True if ``kernel`` contains any opaque ``__raw__`` instruction."""
    for ins in kernel.insns:
        raw_s = _strip_comment(str(getattr(ins, "raw_line", "") or getattr(ins, "raw", ""))).lower()
        op_full = str(getattr(ins, "opcode_full", "") or getattr(ins, "opcode", "")).lower()
        base_op = str(getattr(ins, "base_op", "")).lower()
        if "__raw__" in raw_s or "__raw__" in op_full or base_op.startswith("__raw__"):
            return True
    return False


class ReuseInjectPass:
    """Fix dead ``.reuse`` on ``Y=0`` words and inject legal ``.reuse`` with RFC & LDS.128 guards."""

    name: str = "reuse-inject"
    supported_archs: frozenset[str] = frozenset({"sm_120", "sm_121a", "sm_103a", "sm_100a"})

    def __init__(
        self,
        *,
        window_insns: int = 4,
        force_ffma2_y1: bool = False,
        bypass_close_cycles: int = 6,
        bridge: CubitBridge | None = None,
    ) -> None:
        self.window_insns = window_insns
        self.force_ffma2_y1 = force_ffma2_y1
        self.bypass_close_cycles = bypass_close_cycles
        self.bridge = bridge
        self.last_skip_reason: str | None = None

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        self.last_skip_reason = None
        if _has_opaque_raw_insns(kernel):
            self.last_skip_reason = "opaque_raw_insns"
            return []

        sites: list[Site] = []
        dead_handled: set[int] = set()
        lds128_insns = _lds128_loop_insns(kernel)

        committed_overrides: dict[int, tuple[ControlWord | None, tuple[str, ...]]] = {}

        # Phase 0: Repair any pre-existing zero-write-snoop RFC hazards on live Y=1 .reuse (#024)
        base_hazards = analyze_rfc_zero_write_snoop(
            kernel,
            bypass_close_cycles=self.bypass_close_cycles,
        )
        poisoned_by_insn: dict[int, set[int]] = {}
        for hz in base_hazards:
            poisoned_by_insn.setdefault(int(hz["cached_at"]), set()).add(int(hz["reg_num"]))

        for c_idx, bad_regs in sorted(poisoned_by_insn.items()):
            ins_c = kernel.insns[c_idx]
            if not ins_c.has_reuse:
                continue
            strip_ois: list[int] = []
            new_ops = list(ins_c.operands)
            src_start_c = _src_start_index(ins_c)
            for oi, tok in enumerate(new_ops):
                if not _STRIP_REUSE_RE.search(tok):
                    continue
                m = _DIRECT_GPR_RE.match(tok.strip())
                if not m:
                    continue
                rv = int(m.group(1))
                slot_pos_c = max(0, oi - src_start_c)
                is_pair = _is_pair_src_operand(ins_c, slot_pos_c, tok)
                span = {rv, rv + 1} if (is_pair and rv + 1 < 255) else {rv}
                if span & bad_regs:
                    strip_ois.append(oi)
                    new_ops[oi] = _strip_reuse(tok)
            if strip_ois:
                committed_overrides[c_idx] = (ins_c.ctrl, tuple(new_ops))
                sites.append(
                    Site(
                        insn_idx=c_idx,
                        end_idx=c_idx + 1,
                        detail=(
                            f"Strip unsafe .reuse on insn[{c_idx}] {ins_c.opcode_full} "
                            "(zero-write-snoop RFC hazard, Note #024)."
                        ),
                        metadata={
                            "action": "strip_reuse_operands",
                            "operand_indices": strip_ois,
                            "reason": "rfc_zero_write_snoop_hazard",
                        },
                    )
                )

        active_base_keys = {
            _rfc_hazard_key(h)
            for h in analyze_rfc_zero_write_snoop(
                kernel,
                bypass_close_cycles=self.bypass_close_cycles,
                overrides=committed_overrides or None,
            )
        }

        # Map each instruction index -> affected RFC block IDs ({blk.id} | set(blk.pred))
        # so trial RFC verification runs O(block_size) instead of O(kernel_size)!
        insn_affected_blks: dict[int, set[int]] = {}
        for b in kernel.blocks:
            aff = {b.id, *b.pred}
            for bi in range(b.start, b.end):
                insn_affected_blks[bi] = aff

        def introduces_rfc_hazard(
            cand_idx: int,
            cand_ctrl: ControlWord | None,
            cand_ops: tuple[str, ...],
        ) -> bool:
            trial = dict(committed_overrides)
            trial[cand_idx] = (cand_ctrl, cand_ops)
            hz_list = analyze_rfc_zero_write_snoop(
                kernel,
                bypass_close_cycles=self.bypass_close_cycles,
                overrides=trial,
                only_block_ids=insn_affected_blks.get(cand_idx),
            )
            return any(_rfc_hazard_key(h) not in active_base_keys for h in hz_list)

        # Phase 1: Dead .reuse on Y=0 instructions (with LDS.128 FFMA2 & RFC zero-write-snoop guards)
        for ins in kernel.insns:
            if not ins.has_reuse or ins.ctrl is None or ins.ctrl.yield_flag:
                continue

            # Guard (#024): refuse naive h0->h1 (Y=0->Y=1) on FFMA2 inside LDS.128-backed loops
            # (-3.7% multi-warp LDS pacing regression) unless force_ffma2_y1=True.
            if (
                ins.base_op.upper() == "FFMA2"
                and ins.idx in lds128_insns
                and not self.force_ffma2_y1
            ):
                dead_handled.add(ins.idx)
                continue

            reused_self_clobber = _has_reused_self_clobber(ins)
            can_enable = ins.ctrl.stall < 12 and not reused_self_clobber
            rfc_unsafe = False
            if can_enable:
                cand_ctrl = replace(ins.ctrl, yield_flag=True)
                if introduces_rfc_hazard(ins.idx, cand_ctrl, ins.operands):
                    can_enable = False
                    rfc_unsafe = True

            if can_enable:
                cand_ctrl = replace(ins.ctrl, yield_flag=True)
                committed_overrides[ins.idx] = (cand_ctrl, ins.operands)
                sites.append(
                    Site(
                        insn_idx=ins.idx,
                        end_idx=ins.idx + 1,
                        detail=f"Enable Y=1 on insn[{ins.idx}] {ins.opcode_full} to activate dead .reuse (stall={ins.ctrl.stall} < 12).",
                        metadata={"action": "enable_yield"},
                    )
                )
            else:
                if ins.ctrl.stall >= 12:
                    reason = "stall >= 12 (OPEX)"
                elif reused_self_clobber:
                    reason = "self-overwritten reused operand"
                else:
                    reason = "zero-write-snoop RFC overwrite hazard (#024)"
                stripped_ops = tuple(_strip_reuse(o) for o in ins.operands)
                committed_overrides[ins.idx] = (ins.ctrl, stripped_ops)
                sites.append(
                    Site(
                        insn_idx=ins.idx,
                        end_idx=ins.idx + 1,
                        detail=f"Strip dead .reuse on insn[{ins.idx}] {ins.opcode_full} ({reason}).",
                        metadata={
                            "action": "strip_reuse",
                            "rfc_blocked": rfc_unsafe,
                        },
                    )
                )
            dead_handled.add(ins.idx)

        # Phase 2: Missing .reuse on repeated same-slot GPR reads in straight-line basic blocks
        for blk in kernel.blocks:
            for i in range(blk.start, blk.end):
                ins_i = kernel.insns[i]
                if ins_i.base_op.upper() not in _REUSE_INJECT_OPS:
                    continue
                cur_ctrl, cur_ops = committed_overrides.get(i, (ins_i.ctrl, ins_i.operands))
                if cur_ctrl is not None and cur_ctrl.stall >= 12:
                    # Cannot set Y=1 without causing OPEX
                    continue
                # Guard (#024): do not flip Y=0->Y=1 on FFMA2 inside LDS.128-backed loops
                if (
                    ins_i.base_op.upper() == "FFMA2"
                    and i in lds128_insns
                    and not self.force_ffma2_y1
                    and cur_ctrl is not None
                    and not cur_ctrl.yield_flag
                ):
                    continue
                # Skip instructions with non-trivial guard to avoid divergent reuse hazards
                if ins_i.guard is not None:
                    gp = ins_i.guard_pred()
                    if gp is not None and gp[0] not in ("PT", "UPT"):
                        continue

                dst_i = set(ins_i.dst_gprs())
                slots_i = _src_gpr_slots(ins_i)
                if not slots_i:
                    continue

                inject_op_indices: list[int] = []
                inject_regs: list[str] = []
                matched_readers: list[int] = []

                for slot_pos, op_idx, r, span in slots_i:
                    if _STRIP_REUSE_RE.search(cur_ops[op_idx]):
                        continue
                    # Never mark .reuse on a register written by the same instruction!
                    if any(reg in dst_i for reg in span):
                        continue

                    found_j: int | None = None
                    max_j = min(blk.end, i + 1 + self.window_insns)
                    for j in range(i + 1, max_j):
                        ins_j = kernel.insns[j]
                        if ins_j.base_op.upper() in _WINDOW_BARRIER_OPS:
                            break
                        if ins_j.guard is not None:
                            gp_j = ins_j.guard_pred()
                            if gp_j is not None and gp_j[0] not in ("PT", "UPT"):
                                break

                        slots_j = _src_gpr_slots(ins_j)
                        same_slot_regs = [
                            (rj, span_j) for sp, _oi, rj, span_j in slots_j if sp == slot_pos
                        ]
                        if same_slot_regs:
                            rj, span_j = same_slot_regs[0]
                            if rj == r and span_j == span:
                                found_j = j
                                break
                            # Another instruction used the same collector slot for a different reg
                            break

                        # Stop if any intervening instruction overwrites our candidate register(s)
                        dst_j = set(ins_j.dst_gprs())
                        if any(reg in dst_j for reg in span):
                            break

                        # On Blackwell, any intervening Y=0 instruction flushes all 6 RFC entries
                        if ins_j.ctrl is not None and not ins_j.ctrl.yield_flag:
                            break

                    if found_j is None:
                        continue

                    # Verify candidate instruction encodes cleanly with .reuse (respects claim_forbid!)
                    cand_ops = list(cur_ops)
                    cand_ops[op_idx] = _append_reuse(cand_ops[op_idx])
                    cand_body = format_insn_body(ins_i.guard, ins_i.opcode_full, cand_ops)
                    if not try_encode(self.bridge, cand_body, kernel.arch):
                        continue

                    # Guard (#024): 6-entry zero-write-snoop RFC abstract interpreter check
                    cand_ctrl = (
                        replace(cur_ctrl, yield_flag=True)
                        if (cur_ctrl is not None and not cur_ctrl.yield_flag)
                        else cur_ctrl
                    )
                    if introduces_rfc_hazard(i, cand_ctrl, tuple(cand_ops)):
                        continue

                    cur_ctrl = cand_ctrl
                    cur_ops = tuple(cand_ops)
                    inject_op_indices.append(op_idx)
                    inject_regs.append(f"R{r}")
                    matched_readers.append(found_j)

                if inject_op_indices:
                    committed_overrides[i] = (cur_ctrl, cur_ops)
                    sites.append(
                        Site(
                            insn_idx=i,
                            end_idx=max(matched_readers) + 1,
                            detail=(
                                f"Inject .reuse on insn[{i}] {ins_i.opcode_full} "
                                f"({', '.join(inject_regs)} -> insn {matched_readers}) with Y=1."
                            ),
                            metadata={
                                "action": "inject_reuse",
                                "operand_indices": inject_op_indices,
                                "regs": inject_regs,
                                "readers": matched_readers,
                            },
                        )
                    )

        return sites

    def apply(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult:
        if _has_opaque_raw_insns(kernel):
            self.last_skip_reason = "opaque_raw_insns"
            return RewriteResult(
                pass_name=self.name,
                applied=False,
                sites_found=0,
                sites_applied=0,
                sass_text=kernel.raw_text,
                detail="opaque_raw_insns",
            )
        if not sites:
            return RewriteResult(
                pass_name=self.name,
                applied=False,
                sites_found=0,
                sites_applied=0,
                sass_text=kernel.raw_text,
                detail=self.last_skip_reason or "No reuse sites to apply.",
            )

        lines = kernel.raw_text.splitlines()
        insn_lines = locate_insn_lines(kernel.raw_text)
        replacements: dict[int, list[str]] = {}
        applied_count = 0

        # Merge multiple actions targeting the same instruction index cleanly
        by_idx: dict[int, list[Site]] = {}
        for s in sites:
            by_idx.setdefault(s.insn_idx, []).append(s)

        for idx, idx_sites in sorted(by_idx.items()):
            ins = kernel.insns[idx]
            raw_line = lines[insn_lines[idx]]
            indent, inline_lbl, _ = split_inline_label(raw_line)
            ops = list(ins.operands)
            ctrl: ControlWord | None = ins.ctrl
            changed = False

            for s in idx_sites:
                action = s.metadata.get("action")
                if action == "strip_reuse":
                    new_ops = [_strip_reuse(o) for o in ops]
                    if new_ops != ops:
                        ops = new_ops
                        changed = True
                elif action == "strip_reuse_operands":
                    op_indices = s.metadata.get("operand_indices", [])
                    new_ops = list(ops)
                    for oi in op_indices:
                        if 0 <= oi < len(new_ops):
                            new_ops[oi] = _strip_reuse(new_ops[oi])
                    if new_ops != ops:
                        ops = new_ops
                        changed = True
                elif action == "enable_yield":
                    if ctrl is not None and not ctrl.yield_flag and ctrl.stall < 12:
                        ctrl = replace(ctrl, yield_flag=True)
                        changed = True
                elif action == "inject_reuse":
                    op_indices = s.metadata.get("operand_indices", [])
                    cand_ops = list(ops)
                    for oi in op_indices:
                        if 0 <= oi < len(cand_ops):
                            cand_ops[oi] = _append_reuse(cand_ops[oi])
                    cand_body = format_insn_body(ins.guard, ins.opcode_full, cand_ops)
                    if cand_ops != ops and try_encode(self.bridge, cand_body, kernel.arch):
                        ops = cand_ops
                        if ctrl is not None and not ctrl.yield_flag and ctrl.stall < 12:
                            ctrl = replace(ctrl, yield_flag=True)
                        changed = True

            if changed:
                replacements[idx] = [
                    format_insn_line(
                        ctrl,
                        ins.guard,
                        ins.opcode_full,
                        ops,
                        indent=indent,
                        inline_label=inline_lbl,
                    )
                ]
                applied_count += 1

        if not replacements:
            return RewriteResult(
                pass_name=self.name,
                applied=False,
                sites_found=len(sites),
                sites_applied=0,
                sass_text=kernel.raw_text,
                detail="No reuse changes materialized.",
            )

        new_sass = rewrite_insn_lines(kernel.raw_text, replacements)
        return RewriteResult(
            pass_name=self.name,
            applied=True,
            sites_found=len(sites),
            sites_applied=applied_count,
            sass_text=new_sass,
            detail=f"Updated {applied_count} instruction(s) for legal .reuse + Y=1.",
        )
