"""B300 (SM103a) 5-stage ``SHFL.BFLY + FMNMX`` warp reduction -> ``CREDUX`` (Note #007).

Detects canonical straight-line 5-stage full-warp butterfly FP32 max/min reduction trees
(``0x10 -> 0x8 -> 0x4 -> 0x2 -> 0x1``, clamp ``0x1f``, no intervening branches/divergences):

.. code-block:: text

    SHFL.BFLY PT, Rtmp, Rval, 0x10, 0x1f ;
    FMNMX     Rval, Rval, Rtmp, !PT ;     # !PT = MAX, PT = MIN
    ... (0x8, 0x4, 0x2, 0x1) ...

and collapses the 10-instruction chain into 2 instructions (up to 4.04x faster):

.. code-block:: text

    CREDUX.MAX.F32 URk, Rval ;
    MOV            Rd, URk ;
"""

from __future__ import annotations

import re

from sasskit.audit.engine import AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.ir.model import ControlWord, KernelIR, SassInsn, compute_gpr_liveness
from sasskit.rewrite.pipeline import (
    RewriteResult,
    Site,
    find_free_ur,
    format_insn_body,
    format_insn_line,
    locate_insn_lines,
    rewrite_insn_lines,
    split_inline_label,
    try_encode,
)

_EXPECTED_MASKS = (16, 8, 4, 2, 1)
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


def _parse_shfl_bfly(ins: SassInsn) -> tuple[int, int, int, int] | None:
    """Match unguarded ``SHFL.BFLY <pred>, Rtmp, Rsrc, <mask>, <clamp>`` -> ``(rtmp, rsrc, mask, clamp)``."""
    if ins.base_op.upper() != "SHFL" or not ins.has_modifier("BFLY") or ins.guard is not None:
        return None
    if len(ins.operands) != 5:
        return None
    # Operand 0 is predicate sink (PT or dead P); op1=Rtmp, op2=Rsrc, op3=mask, op4=clamp
    rtmp = _plain_gpr(ins.operands[1])
    rsrc = _plain_gpr(ins.operands[2])
    mask = _parse_imm(ins.operands[3])
    clamp = _parse_imm(ins.operands[4])
    if rtmp is None or rsrc is None or mask is None or clamp is None:
        return None
    return rtmp, rsrc, mask, clamp


def _parse_fmnmx(ins: SassInsn) -> tuple[int, int, int, str] | None:
    """Match unguarded ``FMNMX Rd, Ra, Rb, !PT|PT`` -> ``(rd, ra, rb, 'MAX'|'MIN')``."""
    if ins.base_op.upper() != "FMNMX" or ins.guard is not None:
        return None
    if ins.modifiers:
        return None
    if len(ins.operands) != 4:
        return None
    rd = _plain_gpr(ins.operands[0])
    ra = _plain_gpr(ins.operands[1])
    rb = _plain_gpr(ins.operands[2])
    mode_tok = ins.operands[3].strip().upper()
    if rd is None or ra is None or rb is None:
        return None
    if mode_tok == "!PT":
        return rd, ra, rb, "MAX"
    if mode_tok == "PT":
        return rd, ra, rb, "MIN"
    return None


class B300CreduxPass:
    """Collapse 5-stage ``SHFL.BFLY + FMNMX`` warp reductions into ``CREDUX.{MAX,MIN}.F32 + MOV``."""

    name: str = "b300-credux"
    supported_archs: frozenset[str] = frozenset({"sm_103a", "sm_100a"})

    def __init__(self, *, bridge: CubitBridge | None = None) -> None:
        self.bridge = bridge

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        if not kernel.insns:
            return []

        _live_in, live_out, _peak = compute_gpr_liveness(kernel)
        sites: list[Site] = []
        reserved_urs: set[int] = set()

        for blk in kernel.blocks:
            i = blk.start
            while i + 10 <= blk.end:
                chain = self._match_chain(kernel, i, blk.end, live_out)
                if chain is None:
                    i += 1
                    continue

                r_in, r_out, mode, chain_idxs = chain
                free_ur = find_free_ur(kernel, self.bridge, min_ur=4, max_ur=62, exclude=reserved_urs)
                if free_ur is None:
                    break

                credux_op = f"CREDUX.{mode}.F32"
                if not (
                    try_encode(self.bridge, format_insn_body(None, credux_op, (f"UR{free_ur}", f"R{r_in}")), kernel.arch)
                    and try_encode(self.bridge, format_insn_body(None, "MOV", (f"R{r_out}", f"UR{free_ur}")), kernel.arch)
                ):
                    i += 1
                    continue

                reserved_urs.add(free_ur)
                sites.append(
                    Site(
                        insn_idx=chain_idxs[0],
                        end_idx=chain_idxs[-1] + 1,
                        detail=(
                            f"Collapse 5-stage SHFL.BFLY+FMNMX chain [{chain_idxs[0]}..{chain_idxs[-1]}] "
                            f"-> {credux_op} UR{free_ur}, R{r_in} ; MOV R{r_out}, UR{free_ur} ;"
                        ),
                        metadata={
                            "indices": chain_idxs,
                            "r_in": r_in,
                            "r_out": r_out,
                            "mode": mode,
                            "credux_op": credux_op,
                            "ur": free_ur,
                        },
                    )
                )
                i = chain_idxs[-1] + 1

        return sites

    def _match_chain(
        self,
        kernel: KernelIR,
        start: int,
        blk_end: int,
        live_out: list[set[int]],
    ) -> tuple[int, int, str, list[int]] | None:
        if start + 10 > blk_end:
            return None

        r_in: int | None = None
        r_acc: int | None = None
        mode: str | None = None
        scratch_regs: set[int] = set()
        chain_idxs: list[int] = []

        for stage_idx, expected_mask in enumerate(_EXPECTED_MASKS):
            shfl_i = start + stage_idx * 2
            fmnmx_i = shfl_i + 1
            shfl_ins = kernel.insns[shfl_i]
            fmnmx_ins = kernel.insns[fmnmx_i]

            ps = _parse_shfl_bfly(shfl_ins)
            pf = _parse_fmnmx(fmnmx_ins)
            if ps is None or pf is None:
                return None

            rtmp, rsrc, mask, clamp = ps
            rd, ra, rb, fmode = pf

            if mask != expected_mask or clamp != 0x1F:
                return None
            if stage_idx == 0:
                r_in = rsrc
                r_acc = rsrc
                mode = fmode
            else:
                if rsrc != r_acc or fmode != mode:
                    return None

            if {ra, rb} != {r_acc, rtmp}:
                return None

            scratch_regs.add(rtmp)
            r_acc = rd
            chain_idxs.extend([shfl_i, fmnmx_i])

        assert r_in is not None and r_acc is not None and mode is not None

        # Ensure no intermediate scratch register (other than r_out / r_in) is live after the chain
        last_idx = chain_idxs[-1]
        for sr in scratch_regs:
            if sr != r_acc and sr != r_in and sr in live_out[last_idx]:
                return None

        return r_in, r_acc, mode, chain_idxs

    def apply(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult:
        if not sites:
            return RewriteResult(
                pass_name=self.name,
                applied=False,
                sites_found=0,
                sites_applied=0,
                sass_text=kernel.raw_text,
                detail="No canonical 5-stage SHFL.BFLY+FMNMX reduction chains found.",
            )

        lines = kernel.raw_text.splitlines()
        insn_lines = locate_insn_lines(kernel.raw_text)
        is_frozen = any(ins.is_frozen for ins in kernel.insns)
        replacements: dict[int, list[str]] = {}

        for s in sites:
            chain_idxs: list[int] = list(s.metadata["indices"])
            r_in = int(s.metadata["r_in"])
            r_out = int(s.metadata["r_out"])
            credux_op = str(s.metadata["credux_op"])
            ur = int(s.metadata["ur"])

            first_idx = chain_idxs[0]
            last_idx = chain_idxs[-1]
            first_ins = kernel.insns[first_idx]
            last_ins = kernel.insns[last_idx]
            indent, inline_lbl, _ = split_inline_label(lines[insn_lines[first_idx]])
            if not indent:
                indent = "    "

            if is_frozen:
                in_wait = first_ins.ctrl.wait_mask if first_ins.ctrl is not None else 0
                bar = (
                    first_ins.ctrl.write_bar
                    if (first_ins.ctrl is not None and first_ins.ctrl.write_bar is not None)
                    else 0
                )
                out_rb = last_ins.ctrl.read_bar if last_ins.ctrl is not None else None
                out_wb = last_ins.ctrl.write_bar if last_ins.ctrl is not None else None
                out_wait = (last_ins.ctrl.wait_mask if last_ins.ctrl is not None else 0) | (1 << bar)
                # Ensure MOV -> downstream consumer meets SM103a data floor (>= 5) without OPEX
                base_stall = last_ins.ctrl.stall if last_ins.ctrl is not None else 5
                out_stall = max(base_stall, 5)
                out_yield = (
                    (last_ins.ctrl.yield_flag if last_ins.ctrl is not None else True)
                    and out_stall < 12
                )

                c_credux = ControlWord(
                    wait_mask=in_wait,
                    read_bar=None,
                    write_bar=bar,
                    yield_flag=True,
                    stall=2,
                )
                c_mov = ControlWord(
                    wait_mask=out_wait,
                    read_bar=out_rb,
                    write_bar=out_wb,
                    yield_flag=out_yield,
                    stall=out_stall,
                )
                emitted = [
                    format_insn_line(c_credux, None, credux_op, (f"UR{ur}", f"R{r_in}"), indent=indent, inline_label=inline_lbl),
                    format_insn_line(c_mov, None, "MOV", (f"R{r_out}", f"UR{ur}"), indent=indent),
                ]
            else:
                emitted = [
                    format_insn_line(None, None, credux_op, (f"UR{ur}", f"R{r_in}"), indent=indent, inline_label=inline_lbl),
                    format_insn_line(None, None, "MOV", (f"R{r_out}", f"UR{ur}"), indent=indent),
                ]

            replacements[first_idx] = emitted
            for del_idx in chain_idxs[1:]:
                replacements[del_idx] = []

        new_sass = rewrite_insn_lines(kernel.raw_text, replacements)
        return RewriteResult(
            pass_name=self.name,
            applied=True,
            sites_found=len(sites),
            sites_applied=len(sites),
            sass_text=new_sass,
            detail=f"Collapsed {len(sites)} 5-stage butterfly reduction chain(s) to CREDUX + MOV.",
        )
