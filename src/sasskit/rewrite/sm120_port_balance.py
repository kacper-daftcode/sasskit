"""SM120 Port-B balancing peephole (Note #005).

In Port-B heavy regions (``LOP3 + PRMT > 33%``), offloads two silicon-proven idioms
from Port B to underutilized Class S and Class A pipes:

1. ``LOP3.LUT Rd, Ra, 0x<mask>, RZ, 0xc0, !PT ;`` (or ``PT``) where
   ``mask = (1 << k) - 1`` (``1 <= k <= 31``) -> ``SGXT.U32 Rd, Ra, 0x<k> ;`` (Port B -> Class S).
2. ``PRMT Rtmp, Rsrc, 0x5432, RZ ;`` + ``HADD2 Rd, Rsrc, Rtmp ;`` (where ``Rtmp`` is
   dead after ``HADD2``) -> ``HADD2.H1H1A Rd, Rsrc, Rsrc ;`` (Port B -> Class A,
   verified via ``cubit.encode`` as ``HADD2 Rd, Rsrc.H1_H1, Rsrc``).
"""

from __future__ import annotations

import re
from dataclasses import replace

from sasskit.audit.engine import AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.ir.model import ControlWord, KernelIR, SassInsn, compute_gpr_liveness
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

_PORT_B_OPS = frozenset({"LOP3", "PRMT"})
_IMM_RE = re.compile(r"^(?:0x[0-9a-fA-F]+|\d+)$")
_PLAIN_GPR_RE = re.compile(r"^R(\d+)$")


def _parse_imm(tok: str) -> int | None:
    s = tok.strip()
    if not _IMM_RE.match(s):
        return None
    try:
        return int(s, 0)
    except ValueError:
        return None


def _plain_gpr(tok: str) -> int | None:
    m = _PLAIN_GPR_RE.match(tok.strip())
    if not m:
        return None
    r = int(m.group(1))
    return None if r >= 255 else r


def _low_mask_bitwidth(val: int) -> int | None:
    """If ``val == (1 << k) - 1`` with ``1 <= k <= 31``, return ``k``, else None."""
    if val <= 0 or val >= 0xFFFFFFFF:
        return None
    if (val & (val + 1)) != 0:
        return None
    k = val.bit_length()
    return k if 1 <= k <= 31 else None


def _match_lop3_to_sgxt(ins: SassInsn) -> tuple[int, int, int] | None:
    """Match ``LOP3.LUT Rd, Ra, <mask>, RZ, 0xc0, !PT|PT`` -> ``(rd, ra, bitwidth_k)``."""
    if ins.base_op.upper() != "LOP3":
        return None
    if not ins.has_modifier("LUT"):
        return None
    if len(ins.operands) != 6:
        return None
    # Skip predicate-output form `LOP3.LUT P0, Rd, ...`
    rd = _plain_gpr(ins.operands[0])
    if rd is None:
        return None
    # Verify predicate tail is !PT or PT (not a dynamic predicate input)
    pred_tok = ins.operands[5].strip().upper()
    if pred_tok not in ("!PT", "PT"):
        return None
    lut = _parse_imm(ins.operands[4])
    if lut is None:
        return None

    op1 = ins.operands[1].strip()
    op2 = ins.operands[2].strip()
    op3 = ins.operands[3].strip()

    # Standard form: A & B (LUT 0xc0), C = RZ:
    #   LOP3.LUT Rd, Ra, 0x<mask>, RZ, 0xc0, !PT
    #   LOP3.LUT Rd, 0x<mask>, Ra, RZ, 0xc0, !PT
    if lut == 0xC0 and op3.upper() == "RZ":
        ra = _plain_gpr(op1)
        m2 = _parse_imm(op2)
        if ra is not None and m2 is not None:
            k = _low_mask_bitwidth(m2)
            if k is not None:
                return rd, ra, k
        m1 = _parse_imm(op1)
        ra2 = _plain_gpr(op2)
        if m1 is not None and ra2 is not None:
            k = _low_mask_bitwidth(m1)
            if k is not None:
                return rd, ra2, k

    # Alternate form: A & C (LUT 0xa0), B = RZ:
    if lut == 0xA0 and op2.upper() == "RZ":
        ra = _plain_gpr(op1)
        m3 = _parse_imm(op3)
        if ra is not None and m3 is not None:
            k = _low_mask_bitwidth(m3)
            if k is not None:
                return rd, ra, k

    return None


def _match_prmt_hadd2_fold(
    prmt_ins: SassInsn,
    hadd_ins: SassInsn,
) -> tuple[int, int, int] | None:
    """Match ``PRMT Rtmp, Rsrc, 0x5432, RZ`` + ``HADD2 Rd, Rsrc, Rtmp`` -> ``(rd, rsrc, rtmp)``."""
    if prmt_ins.base_op.upper() != "PRMT" or hadd_ins.base_op.upper() != "HADD2":
        return None
    if prmt_ins.guard != hadd_ins.guard:
        return None
    # Keep plain HADD2 (no BF16_V2/F32/FTZ/SAT mismatch)
    if prmt_ins.modifiers or hadd_ins.modifiers:
        return None
    if len(prmt_ins.operands) != 4 or len(hadd_ins.operands) != 3:
        return None

    rtmp = _plain_gpr(prmt_ins.operands[0])
    rsrc = _plain_gpr(prmt_ins.operands[1])
    sel = _parse_imm(prmt_ins.operands[2])
    op3 = prmt_ins.operands[3].strip().upper()
    if rtmp is None or rsrc is None or sel != 0x5432 or op3 != "RZ":
        return None

    rd = _plain_gpr(hadd_ins.operands[0])
    ha = _plain_gpr(hadd_ins.operands[1])
    hb = _plain_gpr(hadd_ins.operands[2])
    if rd is None or ha is None or hb is None:
        return None

    if {ha, hb} != {rsrc, rtmp}:
        return None
    return rd, rsrc, rtmp


def _port_b_heavy_indices(kernel: KernelIR, threshold: float = 0.33) -> set[int]:
    """Identify instruction indices belonging to Port-B heavy blocks or loops (> 33%)."""
    heavy: set[int] = set()

    # Check sliding windows (8..32 ops) inside loops (or whole kernel) matching S120-001
    spans: list[list[int]] = (
        [list(lp.body_insns) for lp in kernel.loops]
        if kernel.loops
        else [list(range(kernel.tail))]
    )
    for idxs in spans:
        n = len(idxs)
        if n == 0:
            continue
        is_pb = [1 if kernel.insns[i].base_op.upper() in _PORT_B_OPS else 0 for i in idxs]
        total_pb = sum(is_pb)
        if n < 8:
            if total_pb >= 2 and (total_pb / n) > threshold:
                heavy.update(idxs)
            continue

        prefix = [0] * (n + 1)
        for p in range(n):
            prefix[p + 1] = prefix[p] + is_pb[p]

        triggered = False
        for wlen in range(8, min(32, n) + 1):
            for sp in range(0, n - wlen + 1):
                cnt = prefix[sp + wlen] - prefix[sp]
                if cnt >= 4 and (cnt / wlen) > threshold:
                    triggered = True
                    break
            if triggered:
                break
        if triggered:
            heavy.update(idxs)

    # Also check individual basic blocks with > 33% Port-B ops
    for blk in kernel.blocks:
        idxs = list(range(blk.start, blk.end))
        if not idxs:
            continue
        pb = sum(1 for i in idxs if kernel.insns[i].base_op.upper() in _PORT_B_OPS)
        if pb >= 2 and (pb / len(idxs)) > threshold:
            heavy.update(idxs)

    return heavy


def _safe_stall_for_alu_replacement(
    kernel: KernelIR,
    idx: int,
    dst_reg: int,
    orig_ctrl: ControlWord | None,
    min_floor: int = 6,
) -> ControlWord | None:
    """Ensure replacement op (SGXT/HADD2) meets SM120 dep_latency floor without causing OPEX."""
    if orig_ctrl is None:
        return None
    if orig_ctrl.stall >= min_floor:
        return orig_ctrl

    blk = kernel.block_of(idx)
    end = blk.end if blk is not None else len(kernel.insns)
    acc = orig_ctrl.stall
    needs_bump = False
    for j in range(idx + 1, min(end, idx + 6)):
        cons = kernel.insns[j]
        if dst_reg in cons.src_gprs():
            if acc < min_floor:
                needs_bump = True
            break
        if dst_reg in cons.dst_gprs():
            break
        acc += cons.ctrl.stall if cons.ctrl else 1

    if not needs_bump:
        return orig_ctrl
    new_stall = min(11, max(orig_ctrl.stall, min_floor))
    return replace(orig_ctrl, stall=new_stall, yield_flag=(orig_ctrl.yield_flag and new_stall < 12))


class Sm120PortBalancePass:
    """SM120 Port-B balancing peephole: ``LOP3 -> SGXT.U32`` and ``PRMT+HADD2 -> HADD2.H1H1A``."""

    name: str = "sm120-port-balance"
    supported_archs: frozenset[str] = frozenset({"sm_120", "sm_121a"})

    def __init__(
        self,
        *,
        threshold_ratio: float = 0.33,
        bridge: CubitBridge | None = None,
    ) -> None:
        self.threshold_ratio = threshold_ratio
        self.bridge = bridge

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        if not kernel.insns:
            return []

        heavy = _port_b_heavy_indices(kernel, threshold=self.threshold_ratio)
        if not heavy:
            return []

        _live_in, live_out, _peak = compute_gpr_liveness(kernel)
        sites: list[Site] = []
        consumed: set[int] = set()

        for blk in kernel.blocks:
            for i in range(blk.start, blk.end):
                if i not in heavy or i in consumed:
                    continue
                ins = kernel.insns[i]

                # 1. LOP3.LUT contiguous low-bitmask -> SGXT.U32
                m_sgxt = _match_lop3_to_sgxt(ins)
                if m_sgxt is not None:
                    rd, ra, k = m_sgxt
                    cand_ops = (f"R{rd}", f"R{ra}", f"0x{k:x}")
                    cand_body = format_insn_body(ins.guard, "SGXT.U32", cand_ops)
                    if try_encode(self.bridge, cand_body, kernel.arch):
                        sites.append(
                            Site(
                                insn_idx=i,
                                end_idx=i + 1,
                                detail=f"Offload Port-B LOP3.LUT mask insn[{i}] -> SGXT.U32 R{rd}, R{ra}, 0x{k:x}.",
                                metadata={
                                    "kind": "lop3_to_sgxt",
                                    "rd": rd,
                                    "ra": ra,
                                    "bitwidth": k,
                                },
                            )
                        )
                        consumed.add(i)
                        continue

                # 2. PRMT 0x5432 + HADD2 -> HADD2.H1H1A (when Rtmp is dead after HADD2)
                if ins.base_op.upper() == "PRMT" and i + 1 < blk.end and (i + 1) not in consumed:
                    nxt = kernel.insns[i + 1]
                    m_fold = _match_prmt_hadd2_fold(ins, nxt)
                    if m_fold is not None:
                        rd, rsrc, rtmp = m_fold
                        # Rtmp must be dead after HADD2 (unless rd == rtmp)
                        if rtmp == rd or rtmp not in live_out[i + 1]:
                            # Ensure PRMT doesn't arm a scoreboard read/write barrier we'd drop
                            prmt_has_bar = ins.ctrl is not None and (
                                ins.ctrl.read_bar is not None or ins.ctrl.write_bar is not None
                            )
                            if not prmt_has_bar:
                                cand_ops = (f"R{rd}", f"R{rsrc}", f"R{rsrc}")
                                cand_body = format_insn_body(nxt.guard, "HADD2.H1H1A", cand_ops)
                                if try_encode(self.bridge, cand_body, kernel.arch):
                                    sites.append(
                                        Site(
                                            insn_idx=i,
                                            end_idx=i + 2,
                                            detail=(
                                                f"Fold Port-B PRMT[{i}]+HADD2[{i + 1}] -> "
                                                f"HADD2.H1H1A R{rd}, R{rsrc}, R{rsrc}."
                                            ),
                                            metadata={
                                                "kind": "prmt_hadd2_fold",
                                                "prmt_idx": i,
                                                "hadd2_idx": i + 1,
                                                "rd": rd,
                                                "rsrc": rsrc,
                                                "rtmp": rtmp,
                                            },
                                        )
                                    )
                                    consumed.update({i, i + 1})

        return sites

    def apply(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult:
        if not sites:
            return RewriteResult(
                pass_name=self.name,
                applied=False,
                sites_found=0,
                sites_applied=0,
                sass_text=kernel.raw_text,
                detail="No SM120 Port-B balance sites found.",
            )

        lines = kernel.raw_text.splitlines()
        insn_lines = locate_insn_lines(kernel.raw_text)
        replacements: dict[int, list[str]] = {}
        sgxt_cnt = 0
        hadd_cnt = 0

        for s in sites:
            kind = s.metadata.get("kind")
            if kind == "lop3_to_sgxt":
                idx = s.insn_idx
                ins = kernel.insns[idx]
                rd = int(s.metadata["rd"])
                ra = int(s.metadata["ra"])
                k = int(s.metadata["bitwidth"])
                indent, inline_lbl, _ = split_inline_label(lines[insn_lines[idx]])
                ctrl = _safe_stall_for_alu_replacement(kernel, idx, rd, ins.ctrl, min_floor=6)
                replacements[idx] = [
                    format_insn_line(
                        ctrl,
                        ins.guard,
                        "SGXT.U32",
                        (f"R{rd}", f"R{ra}", f"0x{k:x}"),
                        indent=indent,
                        inline_label=inline_lbl,
                    )
                ]
                sgxt_cnt += 1

            elif kind == "prmt_hadd2_fold":
                p_idx = int(s.metadata["prmt_idx"])
                h_idx = int(s.metadata["hadd2_idx"])
                p_ins = kernel.insns[p_idx]
                h_ins = kernel.insns[h_idx]
                rd = int(s.metadata["rd"])
                rsrc = int(s.metadata["rsrc"])
                indent, inline_lbl, _ = split_inline_label(lines[insn_lines[h_idx]])

                merged_ctrl = h_ins.ctrl
                if merged_ctrl is not None and p_ins.ctrl is not None:
                    merged_ctrl = replace(
                        merged_ctrl,
                        wait_mask=merged_ctrl.wait_mask | p_ins.ctrl.wait_mask,
                    )
                merged_ctrl = _safe_stall_for_alu_replacement(kernel, h_idx, rd, merged_ctrl, min_floor=6)

                replacements[p_idx] = []  # delete PRMT (preserves inline label if any)
                replacements[h_idx] = [
                    format_insn_line(
                        merged_ctrl,
                        h_ins.guard,
                        "HADD2.H1H1A",
                        (f"R{rd}", f"R{rsrc}", f"R{rsrc}"),
                        indent=indent,
                        inline_label=inline_lbl,
                    )
                ]
                hadd_cnt += 1

        new_sass = rewrite_insn_lines(kernel.raw_text, replacements)
        return RewriteResult(
            pass_name=self.name,
            applied=True,
            sites_found=len(sites),
            sites_applied=sgxt_cnt + hadd_cnt,
            sass_text=new_sass,
            detail=f"Offloaded {sgxt_cnt} LOP3->SGXT.U32 and {hadd_cnt} PRMT+HADD2->HADD2.H1H1A.",
        )
