"""RD12 EE-B300-3 / Note #023: B300 ``STS.128`` / ``STSM.x4`` Store-Burst Split Pass (``b300-stsm-x2-split``).

On NVIDIA Blackwell B300 (``sm_103a``), un-interleaved back-to-back 128-bit SMEM stores
(``STS.128`` / ``STSM.*.4`` across all 4 SMEM quadrants 0K..192K) fill the ``Q_hw = 14``
MIO store FIFO and throttle to ``7/8`` bank bandwidth (``112.0`` vs ``128.0 B/cy/SM``,
``33.63`` vs ``38.43 TB/s``). Meanwhile, ``1:1`` ``LDS``/``LDSM`` + ``STS`` interleaving
completely hides the ``7/8`` throttle (``127.99 B/cy``) and is exempted.

When an un-interleaved ``STS.128`` / ``STSM.x4`` burst strictly exceeds ``Q_hw = 14``,
this pass rewrites every safely-splittable ``STS.128`` in the burst:

    [@P] STS.128 [base+off], R_k ;
      ->
    [@P] STS.64  [base+off],   R_k ;
    [@P] STS.64  [base+off+8], R_{k+2} ;

Fail-closed safety invariants (Gate-0 / Gate-1 compliant):
- Refuses kernels containing PC-sensitive ops (``CALL``/``RET``/``BRX``/``JMX``/``LEPC``),
  opaque ``__raw__`` instructions, or non-symbolic numeric branch targets (since splitting
  1 instruction into 2 shifts subsequent instruction PCs).
- Exempts ``1:1`` ``LDS``/``LDSM`` + ``STS`` interleaves (breaks burst run immediately).
- Refuses indirect / dynamic-index SMEM addressing (e.g. ``[R2+UR4]``, ``[R2.64]``,
  ``[R2+R3]``, ``desc[...]``), unaligned offsets (``off % 16 != 0``), and 24-bit offset
  overflow.
- Refuses unpaired/unaligned source registers (requires plain ``R_k`` with ``k % 4 == 0``
  and ``k + 3 < 255`` and within declared ``.regcount`` when known), and skips ``STSM.x4``
  whose per-lane warp-collective matrix addresses cannot be locally offset by ``+8``.
- Refuses ordered/atomic store modifiers (``.STRONG``, ``.RELEASE``, ``.ACQUIRE``,
  ``.MMIO``, ``.E``).
- Preserves guard predicates on both stores, keeps inline labels on store #1 only, puts
  ``wait_mask`` on store #1, preserves ``read_bar`` (and ``write_bar``) on BOTH stores
  for sound WAR protection, preserves total stall distance ``>= orig_stall``, avoids
  ``Wx:Y:S01`` hazards, maintains ``Y=0`` for ``S >= 12`` (0 OPEX), and verifies both
  emitted ``STS.64`` instructions via ``cubit.encode``.
"""

from __future__ import annotations

import re

from sasskit.audit.engine import AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge, canonical_arch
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

_PC_SENSITIVE_OPS = frozenset({"CALL", "RET", "PRET", "BRX", "BRXU", "JMX", "JMXU", "LEPC"})
_BURST_BREAK_OPS = frozenset({
    "BAR", "SYNCS", "DEPBAR", "MEMBAR", "FENCE", "WARPSYNC", "BSYNC", "BSSY",
    "BRA", "JMP", "EXIT", "RET", "TRAP", "CALL", "ERRBAR", "CGAERRBAR",
})
_UNSAFE_STORE_MODS = frozenset({"STRONG", "RELEASE", "ACQUIRE", "RELAXED", "MMIO", "E", "SYS", "GPU"})
_DIRECT_SMEM_ADDR_RE = re.compile(
    r"^\[\s*(R\d+|RZ|UR\d+|URZ)(?:\s*([+-])\s*(0x[0-9a-fA-F]+|\d+))?\s*\]$"
)
_PLAIN_DATA_GPR_RE = re.compile(r"^R(\d+)(?:\.reuse)?$")
_NUMERIC_BRANCH_RE = re.compile(r"^[+-]?(?:0x[0-9a-fA-F]+|\d+)$")
_SMEM_OFF_MIN = -0x800000
_SMEM_OFF_MAX = 0x7FFFFF
_DEFAULT_Q_HW = 14


def _is_128b_smem_store(ins: SassInsn) -> bool:
    """True for live B300 128-bit SMEM stores (``STS.128`` or ``STSM.*.4`` / ``STSM.*.x4``)."""
    if ins.guard == "@!PT":
        return False
    op = ins.base_op.upper()
    if op == "STS" and ins.has_modifier("128"):
        return True
    if op == "STSM" and (ins.has_modifier("4") or ins.has_modifier("X4")):
        return True
    return False


def _has_numeric_branch_target(kernel: KernelIR) -> bool:
    """Fail-closed check: True if any BRA/JMP uses a raw numeric target instead of a label."""
    for ins in kernel.insns:
        if ins.base_op.upper() not in ("BRA", "JMP") or not ins.operands:
            continue
        tgt = ins.operands[-1].strip()
        if _NUMERIC_BRANCH_RE.match(tgt):
            return True
    return False


def _parse_direct_aligned_smem_addr(operand: str) -> tuple[str, int, str, str] | None:
    """Validate direct 16-byte-aligned SMEM address and return ``(base, off, addr1, addr2)``."""
    raw = operand.strip()
    m = _DIRECT_SMEM_ADDR_RE.match(raw)
    if not m:
        return None
    base = m.group(1)
    if base.startswith("R") and base != "RZ":
        if int(base[1:]) >= 255:
            return None
    elif base.startswith("UR") and base != "URZ":
        if int(base[2:]) >= 255:
            return None

    sign = m.group(2)
    imm_s = m.group(3)
    if imm_s is not None:
        val = int(imm_s, 0)
        off = -val if sign == "-" else val
    else:
        off = 0

    # STS.128 requires 16-byte alignment (guaranteeing both off and off+8 are 8-byte aligned)
    if off % 16 != 0:
        return None
    off2 = off + 8
    if off < _SMEM_OFF_MIN or off2 > _SMEM_OFF_MAX:
        return None

    if off == 0:
        addr1 = f"[{base}]"
    elif off > 0:
        addr1 = f"[{base}+0x{off:x}]"
    else:
        addr1 = f"[{base}-0x{-off:x}]"

    if off2 == 0:
        addr2 = f"[{base}]"
    elif off2 > 0:
        addr2 = f"[{base}+0x{off2:x}]"
    else:
        addr2 = f"[{base}-0x{-off2:x}]"

    return (base, off, addr1, addr2)


def _parse_quad_data_gpr(operand: str, *, regcount: int | None) -> int | None:
    """Validate quad-aligned 128-bit data GPR ``R_k`` (``k % 4 == 0``, ``k + 3 < 255``)."""
    m = _PLAIN_DATA_GPR_RE.match(operand.strip())
    if not m:
        return None
    k = int(m.group(1))
    if k % 4 != 0 or k + 3 >= 255:
        return None
    if regcount is not None and k + 3 >= regcount:
        return None
    return k


def _split_ctrl_words(ctrl: ControlWord | None) -> tuple[ControlWord | None, ControlWord | None]:
    """Build sound ``(ctrl_lo, ctrl_hi)`` control words for split ``2x STS.64``."""
    if ctrl is None:
        return (None, None)
    # First STS.64: drains original wait_mask, arms read_bar/write_bar, avoids Wx:Y:S01 hazard
    y1 = False if ctrl.write_bar is not None else True
    c1 = ControlWord(
        wait_mask=ctrl.wait_mask,
        read_bar=ctrl.read_bar,
        write_bar=ctrl.write_bar,
        yield_flag=y1,
        stall=1,
    )
    # Second STS.64: preserves read_bar/write_bar for sound WAR protection & preserves stall >= orig
    s2 = max(1, ctrl.stall)
    y2 = False if (s2 >= 12 or (ctrl.write_bar is not None and s2 == 1)) else ctrl.yield_flag
    c2 = ControlWord(
        wait_mask=0,
        read_bar=ctrl.read_bar,
        write_bar=ctrl.write_bar,
        yield_flag=y2,
        stall=s2,
    )
    return (c1, c2)


class B300StsmX2SplitPass:
    """Split un-interleaved B300 ``STS.128`` bursts exceeding ``Q_hw = 14`` into ``2x STS.64``."""

    name: str = "b300-stsm-x2-split"
    supported_archs: frozenset[str] = frozenset({"sm_103a", "sm_100a"})

    def __init__(
        self,
        *,
        q_hw: int = _DEFAULT_Q_HW,
        max_gap: int = 1,
        exempt_lds_interleave: bool = True,
        bridge: CubitBridge | None = None,
    ) -> None:
        self.q_hw = max(1, int(q_hw))
        self.max_gap = max(0, int(max_gap))
        self.exempt_lds_interleave = bool(exempt_lds_interleave)
        self.bridge = bridge

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        _ = plan
        if not kernel.insns:
            return []

        canon = canonical_arch(kernel.arch)
        if canon not in ("auto", "unknown") and canon not in self.supported_archs:
            return []

        # Fail closed: splitting 1 insn into 2 shifts subsequent instruction byte offsets
        if any(ins.base_op.upper() in _PC_SENSITIVE_OPS for ins in kernel.insns):
            return []
        if "__raw__" in kernel.raw_text.lower() or any(
            ins.base_op.lower().startswith("__raw__") for ins in kernel.insns
        ):
            return []
        if _has_numeric_branch_target(kernel):
            return []

        active_end = kernel.tail if kernel.tail > 0 else len(kernel.insns)
        blk_ranges = (
            [(blk.start, min(blk.end, active_end)) for blk in kernel.blocks if blk.start < active_end]
            if kernel.blocks
            else [(0, active_end)]
        )

        # 1. Detect un-interleaved STS.128 / STSM.x4 bursts strictly exceeding Q_hw
        offending_bursts: list[list[int]] = []
        for b_start, b_end in blk_ranges:
            cur_run: list[int] = []
            gap = 0
            for idx in range(b_start, b_end):
                ins = kernel.insns[idx]
                if _is_128b_smem_store(ins):
                    if not cur_run or gap <= self.max_gap:
                        cur_run.append(idx)
                    else:
                        if len(cur_run) > self.q_hw:
                            offending_bursts.append(cur_run)
                        cur_run = [idx]
                    gap = 0
                else:
                    op_up = ins.base_op.upper()
                    # RD12 EE-B300-3.2: 1:1 LDS/LDSM + STS interleave completely hides 7/8 throttle
                    is_lds_break = (
                        self.exempt_lds_interleave
                        and ins.guard != "@!PT"
                        and op_up in ("LDS", "LDSM")
                    )
                    if is_lds_break or op_up in _BURST_BREAK_OPS:
                        if len(cur_run) > self.q_hw:
                            offending_bursts.append(cur_run)
                        cur_run = []
                        gap = 0
                    elif cur_run:
                        gap += 1
                        if gap > self.max_gap:
                            if len(cur_run) > self.q_hw:
                                offending_bursts.append(cur_run)
                            cur_run = []
                            gap = 0
            if len(cur_run) > self.q_hw:
                offending_bursts.append(cur_run)

        if not offending_bursts:
            return []

        # 2. Validate every splittable STS.128 inside offending bursts (fail-closed per site)
        sites: list[Site] = []
        enc_cache: dict[tuple[str | None, str, tuple[str, ...]], bool] = {}

        for burst in offending_bursts:
            burst_len = len(burst)
            stsm4_in_burst = sum(
                1 for i in burst if kernel.insns[i].base_op.upper() == "STSM"
            )
            for idx in burst:
                ins = kernel.insns[idx]
                # Only STS.128 is locally splittable (STSM.x4 has lane-varying matrix addresses)
                if ins.base_op.upper() != "STS" or not ins.has_modifier("128"):
                    continue
                if len(ins.operands) != 2:
                    continue
                if any(ins.has_modifier(m) for m in _UNSAFE_STORE_MODS):
                    continue

                addr_parsed = _parse_direct_aligned_smem_addr(ins.operands[0])
                if addr_parsed is None:
                    continue
                base_reg, base_off, addr1, addr2 = addr_parsed

                r_k = _parse_quad_data_gpr(ins.operands[1], regcount=kernel.regcount)
                if r_k is None:
                    continue

                new_mods = ["64" if m.upper() == "128" else m for m in ins.modifiers]
                new_opcode = f"{ins.base_op}.{'.'.join(new_mods)}"
                ops1 = (addr1, f"R{r_k}")
                ops2 = (addr2, f"R{r_k + 2}")

                ok_both = True
                for cand_ops in (ops1, ops2):
                    # Cache encode check by structural shape
                    shape_key = (
                        ins.guard,
                        new_opcode,
                        (
                            "[BASE+IMM]" if ("+" in cand_ops[0] or "-" in cand_ops[0]) else "[BASE]",
                            "R",
                        ),
                    )
                    ok = enc_cache.get(shape_key)
                    if ok is None:
                        ok = try_encode(
                            self.bridge,
                            format_insn_body(ins.guard, new_opcode, cand_ops),
                            kernel.arch,
                        )
                        enc_cache[shape_key] = ok
                    if not ok:
                        ok_both = False
                        break
                if not ok_both:
                    continue

                sites.append(
                    Site(
                        insn_idx=idx,
                        end_idx=idx + 1,
                        detail=(
                            f"Split {ins.opcode_full} {ins.operands[0]}, R{r_k} -> "
                            f"{new_opcode} {addr1}, R{r_k}; {new_opcode} {addr2}, R{r_k + 2} "
                            f"(burst={burst_len} > Q_hw={self.q_hw})."
                        ),
                        metadata={
                            "burst_len": burst_len,
                            "q_hw": self.q_hw,
                            "stsm4_in_burst": stsm4_in_burst,
                            "new_opcode": new_opcode,
                            "base_reg": base_reg,
                            "base_offset": base_off,
                            "addr1": addr1,
                            "addr2": addr2,
                            "reg_lo": r_k,
                            "reg_hi": r_k + 2,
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
                detail=f"No un-interleaved STS.128/STSM.x4 bursts > Q_hw={self.q_hw} eligible for split.",
            )

        lines = kernel.raw_text.splitlines()
        insn_lines = locate_insn_lines(kernel.raw_text)
        replacements: dict[int, list[str]] = {}

        for s in sites:
            ins = kernel.insns[s.insn_idx]
            indent, inline_lbl, _ = split_inline_label(lines[insn_lines[s.insn_idx]])
            new_opcode = str(s.metadata["new_opcode"])
            addr1 = str(s.metadata["addr1"])
            addr2 = str(s.metadata["addr2"])
            reg_lo = int(s.metadata["reg_lo"])
            reg_hi = int(s.metadata["reg_hi"])

            c1, c2 = _split_ctrl_words(ins.ctrl)
            line1 = format_insn_line(
                c1,
                ins.guard,
                new_opcode,
                (addr1, f"R{reg_lo}"),
                indent=indent,
                inline_label=inline_lbl,
            )
            line2 = format_insn_line(
                c2,
                ins.guard,
                new_opcode,
                (addr2, f"R{reg_hi}"),
                indent=indent,
                inline_label=None,
            )
            replacements[s.insn_idx] = [line1, line2]

        new_sass = rewrite_insn_lines(kernel.raw_text, replacements)
        return RewriteResult(
            pass_name=self.name,
            applied=True,
            sites_found=len(sites),
            sites_applied=len(replacements),
            sass_text=new_sass,
            detail=(
                f"b300-stsm-x2-split split {len(replacements)} STS.128 store(s) into "
                f"{2 * len(replacements)} STS.64 stores (bursts > Q_hw={self.q_hw})."
            ),
        )
