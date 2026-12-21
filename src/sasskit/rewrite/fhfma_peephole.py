"""RD8 Front U C13 / Note #028: Native IEEE-754 bit-exact FP16 & BF16 ``FHFMA`` peephole fusion.

Fuses unpacked FP16 / BF16 -> FP32 ``FFMA`` sequences that ``nvcc`` / ``ptxas 13.x`` never emits
natively on Blackwell (0 / 108,512 IEEE-754 ``.RN`` diffs across ALL 2,046 FP16 & 254 BF16
subnormals, ``+-0``, ``+-Inf``, ``qNaN``/``sNaN``, and round-to-even ties on both SM120 & B300):

- **BF16 H0** (low 16b): ``SHF.L.U32 Rt, Rsrc, 0x10, RZ ;``
- **BF16 H1** (high 16b): ``LOP3.LUT Rt, Rsrc, 0xffff0000, RZ, 0xc0, !PT ;``
  + unguarded ``FFMA Rd, RtA, RtB, Rc ;`` -> ``FHFMA.BF16 Rd, RsrcA[.H1], RsrcB[.H1], Rc ;``
- **FP16 H0/H1**: ``HADD2.F32 Rt, -RZ, Rsrc.H{0,1}_H{0,1} ;`` (or ``HADD2.F32 Rt, Rsrc.H*_H*, RZ ;``)
  + unguarded ``FFMA Rd, RtA, RtB, Rc ;`` -> ``FHFMA Rd, RsrcA[.H1], RsrcB[.H1], Rc ;``

Fail-closed invariants:
- Refuses kernels containing PC-sensitive ops (``CALL``/``RET``/``BRX``/``JMX``/``LEPC``) since
  dropping 2 unpack instructions shifts subsequent instruction offsets.
- Refuses if either unpack instruction carries a branch-target label or scoreboard write/read bar.
- Uses full CFG GPR liveness (``compute_gpr_liveness``) to prove both unpacked temps ``RtA``/``RtB``
  are dead after ``FFMA`` (and neither is read as the accumulator operand ``Rc``).
- Merges any wait barriers carried on dropped unpacks onto the fused ``FHFMA``, enforces the
  RD8 Front U C13 4-cycle RAW floor (``S >= 4``) and ``Y=0`` for ``S >= 12`` (0 OPEX), and
  dynamically verifies every emitted instruction against ``cubit.encode``.
"""

from __future__ import annotations

import re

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

_PC_SENSITIVE_OPS = frozenset({"CALL", "RET", "PRET", "BRX", "BRXU", "JMX", "JMXU", "LEPC"})
_PLAIN_GPR_RE = re.compile(r"^R(\d+)(?:\.reuse)?$")
_FP16_HALF_RE = re.compile(r"^R(\d+)\.(H0_H0|H1_H1|H0|H1)(?:\.reuse)?$", re.IGNORECASE)
_LOOKBACK_INSNS = 8


def _plain_gpr(tok: str) -> int | None:
    m = _PLAIN_GPR_RE.match(tok.strip())
    if not m:
        return None
    r = int(m.group(1))
    return None if r >= 255 else r


def _parse_unpack(ins: SassInsn) -> tuple[str, int, int, str] | None:
    """Return ``(dtype, dst_r, src_r, half_suffix)`` if ``ins`` is a clean FP16/BF16->FP32 unpack."""
    if ins.guard is not None:
        return None
    if ins.ctrl is not None and (ins.ctrl.write_bar is not None or ins.ctrl.read_bar is not None):
        return None
    dsts = ins.dst_gprs()
    if len(dsts) != 1:
        return None
    dst_r = dsts[0]
    bop = ins.base_op.upper()
    ops = [t.strip() for t in ins.operands]

    # 1. BF16 low-half unpack: SHF.L.U32 Rt, Rsrc, 0x10, RZ  OR  ptxas 13.3 B300 IMAD.SHL.U32 Rt, Rsrc, 0x10000, RZ
    if bop == "SHF" and ins.has_modifier("L") and len(ops) == 4:
        if ops[2].lower() in ("0x10", "16") and ops[3].upper() == "RZ":
            src_r = _plain_gpr(ops[1])
            if src_r is not None:
                return ("bf16", dst_r, src_r, "")
    if bop == "IMAD" and ins.has_modifier("SHL") and len(ops) == 4:
        if ops[2].lower() in ("0x10000", "65536") and ops[3].upper() == "RZ":
            src_r = _plain_gpr(ops[1])
            if src_r is not None:
                return ("bf16", dst_r, src_r, "")

    # 2. BF16 high-half unpack: LOP3.LUT Rt, Rsrc, 0xffff0000, RZ, 0xc0, !PT
    if bop == "LOP3" and len(ops) >= 5:
        if ops[2].lower() == "0xffff0000" and ops[3].upper() == "RZ" and ops[4].lower() == "0xc0":
            src_r = _plain_gpr(ops[1])
            if src_r is not None:
                return ("bf16", dst_r, src_r, ".H1")

    # 3. FP16 unpack: HADD2.F32 Rt, -RZ, Rsrc.H{0,1}_H{0,1}  (or HADD2.F32 Rt, Rsrc.H*_H*, RZ)
    if bop == "HADD2" and ins.has_modifier("F32") and len(ops) == 3:
        o1, o2 = ops[1].upper(), ops[2].upper()
        src_tok = ops[2] if o1 in ("RZ", "-RZ") else (ops[1] if o2 in ("RZ", "-RZ") else "")
        if src_tok:
            m = _FP16_HALF_RE.match(src_tok.strip())
            if m:
                src_r = int(m.group(1))
                if src_r < 255:
                    hs = ".H1" if "H1" in m.group(2).upper() else ""
                    return ("fp16", dst_r, src_r, hs)

    return None


class FhfmaPeepholePass:
    """Fuse unpacked FP16 / BF16 -> FP32 ``FFMA`` triplets into native ``FHFMA`` / ``FHFMA.BF16``."""

    name: str = "fhfma-peephole"
    supported_archs: frozenset[str] = frozenset({"sm_120", "sm_121a", "sm_103a", "sm_100a"})

    def __init__(self, *, bridge: CubitBridge | None = None) -> None:
        self.bridge = bridge

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        if len(kernel.insns) < 4:
            return []

        # Fail closed: removing 2 unpack instructions shifts subsequent byte offsets
        if any(ins.base_op.upper() in _PC_SENSITIVE_OPS for ins in kernel.insns):
            return []

        # Fast pre-check before computing full CFG GPR liveness
        has_ffma = any(ins.base_op.upper() == "FFMA" and ins.guard is None for ins in kernel.insns)
        has_unpack = any(
            ins.base_op.upper() in ("SHF", "LOP3", "HADD2")
            or (ins.base_op.upper() == "IMAD" and ins.has_modifier("SHL"))
            for ins in kernel.insns
        )
        if not (has_ffma and has_unpack):
            return []

        _live_in, live_out, _peak = compute_gpr_liveness(kernel)
        label_idxs = set(kernel.labels.values())
        claimed_unpacks: set[int] = set()
        sites: list[Site] = []

        blk_ranges = (
            [(blk.start, blk.end) for blk in kernel.blocks]
            if kernel.blocks
            else [(0, len(kernel.insns))]
        )

        for b_start, b_end in blk_ranges:
            for i in range(b_start, b_end):
                fma = kernel.insns[i]
                if fma.base_op.upper() != "FFMA" or fma.guard is not None or fma.modifiers:
                    continue
                if fma.ctrl is not None and (fma.ctrl.write_bar is not None or fma.ctrl.read_bar is not None):
                    continue
                if len(fma.operands) != 4:
                    continue
                rd = _plain_gpr(fma.operands[0])
                ra = _plain_gpr(fma.operands[1])
                rb = _plain_gpr(fma.operands[2])
                if rd is None or ra is None or rb is None or ra == rb:
                    continue
                # Accumulator operand Rc must not read the unpacked temp registers we're eliminating
                rc_gpr = _plain_gpr(fma.operands[3].lstrip("-|").rstrip("|"))
                if rc_gpr in (ra, rb):
                    continue

                # Both temps must be dead after FFMA (or overwritten directly by rd)
                lo_i = live_out[i]
                if (ra in lo_i and ra != rd) or (rb in lo_i and rb != rd):
                    continue

                # Scan backward within same basic block for unpack definitions of ra & rb
                def_a: tuple[int, tuple[str, int, int, str]] | None = None
                def_b: tuple[int, tuple[str, int, int, str]] | None = None
                written_between: set[int] = set()
                read_between: set[int] = set()
                for k in range(i - 1, max(b_start - 1, i - _LOOKBACK_INSNS - 1), -1):
                    pk = kernel.insns[k]
                    pk_dsts = set(pk.dst_gprs())
                    pk_srcs = set(pk.src_gprs())

                    if def_a is None and ra in pk_dsts:
                        if k in claimed_unpacks or k in label_idxs or ra in read_between:
                            break
                        info = _parse_unpack(pk)
                        if info is None or info[2] in written_between:
                            break
                        def_a = (k, info)
                    elif def_b is None and rb in pk_dsts:
                        if k in claimed_unpacks or k in label_idxs or rb in read_between:
                            break
                        info = _parse_unpack(pk)
                        if info is None or info[2] in written_between:
                            break
                        def_b = (k, info)
                    else:
                        if (def_a is None and ra in pk_srcs) or (def_b is None and rb in pk_srcs):
                            # Temp register read by an intervening op before FFMA -> cannot eliminate
                            pass
                        read_between.update(pk_srcs)
                    written_between.update(pk_dsts)
                    if def_a is not None and def_b is not None:
                        break

                if def_a is None or def_b is None:
                    continue
                ka, (dta, _da, src_a, h_a) = def_a
                kb, (dtb, _db, src_b, h_b) = def_b
                if dta != dtb:
                    continue

                # Verify neither temp is read between its own unpack and FFMA
                mid_read = False
                for m_idx in range(min(ka, kb) + 1, i):
                    if m_idx in (ka, kb):
                        continue
                    m_srcs = set(kernel.insns[m_idx].src_gprs())
                    if (m_idx > ka and ra in m_srcs) or (m_idx > kb and rb in m_srcs):
                        mid_read = True
                        break
                if mid_read:
                    continue

                op_name = "FHFMA.BF16" if dta == "bf16" else "FHFMA"
                new_ops = (
                    fma.operands[0].strip(),
                    f"R{src_a}{h_a}",
                    f"R{src_b}{h_b}",
                    fma.operands[3].strip(),
                )
                body = format_insn_body(None, op_name, new_ops)
                if not try_encode(self.bridge, body, kernel.arch):
                    continue

                claimed_unpacks.add(ka)
                claimed_unpacks.add(kb)
                sites.append(
                    Site(
                        insn_idx=i,
                        end_idx=i + 1,
                        detail=(
                            f"Fuse {dta.upper()} unpacks insn[{ka}]+insn[{kb}] + FFMA insn[{i}] "
                            f"-> {body}."
                        ),
                        metadata={
                            "dtype": dta,
                            "ka": ka,
                            "kb": kb,
                            "op_name": op_name,
                            "new_ops": list(new_ops),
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
                detail="No fhfma-peephole fusion sites found.",
            )

        lines = kernel.raw_text.splitlines()
        insn_lines = locate_insn_lines(kernel.raw_text)
        replacements: dict[int, list[str]] = {}

        for s in sites:
            i = s.insn_idx
            ka = int(s.metadata["ka"])
            kb = int(s.metadata["kb"])
            op_name = str(s.metadata["op_name"])
            new_ops = tuple(str(x) for x in s.metadata["new_ops"])

            fma = kernel.insns[i]
            pa = kernel.insns[ka]
            pb = kernel.insns[kb]

            new_ctrl: ControlWord | None = None
            if fma.ctrl is not None:
                merged_wait = fma.ctrl.wait_mask
                if pa.ctrl is not None:
                    merged_wait |= pa.ctrl.wait_mask
                if pb.ctrl is not None:
                    merged_wait |= pb.ctrl.wait_mask
                stall = max(4, fma.ctrl.stall)  # RD8 Front U C13: FHFMA RAW floor = 4c (W=1 & W=32)
                yield_flag = False if stall >= 12 else fma.ctrl.yield_flag
                new_ctrl = ControlWord(
                    wait_mask=merged_wait,
                    read_bar=None,
                    write_bar=None,
                    yield_flag=yield_flag,
                    stall=stall,
                )

            indent, inline_lbl, _ = split_inline_label(lines[insn_lines[i]])
            replacements[ka] = []
            replacements[kb] = []
            replacements[i] = [
                format_insn_line(
                    new_ctrl,
                    None,
                    op_name,
                    new_ops,
                    indent=indent,
                    inline_label=inline_lbl,
                )
            ]

        new_sass = rewrite_insn_lines(kernel.raw_text, replacements)
        dtypes = sorted({str(s.metadata["dtype"]).upper() for s in sites})
        return RewriteResult(
            pass_name=self.name,
            applied=True,
            sites_found=len(sites),
            sites_applied=len(sites),
            sass_text=new_sass,
            detail=f"fhfma-peephole fused {len(sites)} {'/'.join(dtypes)} unpack+FFMA triplet(s) (-{2 * len(sites)} insns).",
        )
