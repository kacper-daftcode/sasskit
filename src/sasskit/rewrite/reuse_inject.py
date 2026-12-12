"""Legal ``.reuse`` flag repair & injection with Blackwell ``Y=1`` enforcement (Note #011).

Two silicon-safe transformations:
1. **Dead ``.reuse`` repair:** On Blackwell, ``Y=0`` disables the operand reuse cache
   100%. For instructions carrying ``.reuse`` with ``Y=0``:
   - If ``stall < 12`` (OPEX-safe) and the reused source is not overwritten by the same
     instruction, enables ``Y=1``.
   - Otherwise (``stall >= 12``, where ``Y=1`` would trigger OPEX ``BUG-036/L5-2``, or
     if self-overwritten), strips the dead/unsafe ``.reuse`` flag.
2. **Short-window ``.reuse`` injection:** Within straight-line basic blocks, finds repeated
   GPR source reads within a 1..4-instruction collector window on eligible ALU/FMA/IMAD/FFMA2
   instructions where the source register is not overwritten in between (nor by the earlier
   instruction itself) and the operand slot accepts ``.reuse`` in ``cubit.encode``. Injects
   ``.reuse`` on the earlier read operand and ensures ``Y=1`` (requiring ``stall < 12``).
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from sasskit.audit.engine import AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.ir.model import ControlWord, KernelIR, SassInsn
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
    "LDS",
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


def _src_gpr_slots(ins: SassInsn) -> list[tuple[int, int, int, tuple[int, ...]]]:
    """Return ``[(slot_idx, operand_idx, base_gpr, reg_span), ...]`` for direct GPR sources.

    ``slot_idx`` indexes the instruction's source operand position (0=A, 1=B, 2=C) so
    we match Blackwell's per-slot operand collector reuse cache accurately.
    """
    op_up = ins.base_op.upper()
    if op_up not in _REUSE_INJECT_OPS or not ins.operands:
        return []

    # Determine first source operand index (skip destination GPR / carry predicates)
    if op_up == "IADD3" and len(ins.operands) >= 4:
        # IADD3 Rd, [P0, P1,] Ra, Rb, Rc
        src_start = 1
        while src_start < len(ins.operands) and ins.operands[src_start].strip().lstrip("!").startswith(("P", "UP")):
            src_start += 1
    elif op_up == "LOP3" and len(ins.operands) >= 2 and ins.operands[0].strip().lstrip("!").startswith("P"):
        src_start = 2
    else:
        src_start = 1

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
        tok_up = tok.upper()
        is_pair = ".64" in tok or ".F32X2" in tok_up or (
            op_up in ("FFMA2", "FMUL2", "FADD2") and not (".F32" in tok_up and ".F32X2" not in tok_up)
        )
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


class ReuseInjectPass:
    """Fix dead ``.reuse`` on ``Y=0`` words and inject legal ``.reuse`` in short windows."""

    name: str = "reuse-inject"
    supported_archs: frozenset[str] = frozenset({"sm_120", "sm_121a", "sm_103a", "sm_100a"})

    def __init__(
        self,
        *,
        window_insns: int = 4,
        bridge: CubitBridge | None = None,
    ) -> None:
        self.window_insns = window_insns
        self.bridge = bridge

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        sites: list[Site] = []
        dead_handled: set[int] = set()

        # Phase 1: Dead .reuse on Y=0 instructions
        for ins in kernel.insns:
            if not ins.has_reuse or ins.ctrl is None or ins.ctrl.yield_flag:
                continue
            dst_set = set(ins.dst_gprs())
            reused_self_clobber = False
            for rop in ins.reuse_operands:
                m = _DIRECT_GPR_RE.match(rop.strip())
                if m and int(m.group(1)) in dst_set:
                    reused_self_clobber = True
                    break

            if ins.ctrl.stall < 12 and not reused_self_clobber:
                sites.append(
                    Site(
                        insn_idx=ins.idx,
                        end_idx=ins.idx + 1,
                        detail=f"Enable Y=1 on insn[{ins.idx}] {ins.opcode_full} to activate dead .reuse (stall={ins.ctrl.stall} < 12).",
                        metadata={"action": "enable_yield"},
                    )
                )
            else:
                reason = "stall >= 12 (OPEX)" if ins.ctrl.stall >= 12 else "self-overwritten reused operand"
                sites.append(
                    Site(
                        insn_idx=ins.idx,
                        end_idx=ins.idx + 1,
                        detail=f"Strip dead .reuse on insn[{ins.idx}] {ins.opcode_full} ({reason}).",
                        metadata={"action": "strip_reuse"},
                    )
                )
            dead_handled.add(ins.idx)

        # Phase 2: Missing .reuse on repeated same-slot GPR reads in straight-line basic blocks
        for blk in kernel.blocks:
            for i in range(blk.start, blk.end):
                ins_i = kernel.insns[i]
                if ins_i.base_op.upper() not in _REUSE_INJECT_OPS:
                    continue
                if ins_i.ctrl is not None and ins_i.ctrl.stall >= 12:
                    # Cannot set Y=1 without causing OPEX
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
                    if _STRIP_REUSE_RE.search(ins_i.operands[op_idx]):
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

                    if found_j is None:
                        continue

                    # Verify candidate instruction encodes cleanly with .reuse (respects claim_forbid!)
                    cand_ops = list(ins_i.operands)
                    cand_ops[op_idx] = _append_reuse(cand_ops[op_idx])
                    cand_body = format_insn_body(ins_i.guard, ins_i.opcode_full, cand_ops)
                    if not try_encode(self.bridge, cand_body, kernel.arch):
                        continue

                    inject_op_indices.append(op_idx)
                    inject_regs.append(f"R{r}")
                    matched_readers.append(found_j)

                if inject_op_indices:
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
        if not sites:
            return RewriteResult(
                pass_name=self.name,
                applied=False,
                sites_found=0,
                sites_applied=0,
                sass_text=kernel.raw_text,
                detail="No reuse sites to apply.",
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
