"""Warp-specialized SM120 ``HMMA`` yield polarization (Notes #005, #028).

On GB202 (SM120), co-resident warp-specialized CTAs running ``HMMA`` loops alongside
ALU/UDP paths experience ~26% quadrant skew when ``HMMA`` carries ``Y=0``. Polarizing
``Y=1`` on ``HMMA`` instructions (only when ``stall < 12`` to preserve OPEX legality)
and ``Y=0`` on co-resident ALU instructions (stripping ``.reuse`` whenever ``Y`` is
cleared so ``without_yield == 0``) eliminates the skew down to ~0.02% and aligns with
SM120's ``Y10`` split-warp polarity (``+38.8%`` on SM120 ``HMMA || UDP``).

RD8 Front T C9 Hardware Floor Guards (Note #028):
- ``[Y=0, S01]`` enforces a universal **``2.000``-cycle per-warp re-issue floor**
  (``[Y=0, S01] == [S02]`` per warp across ALL ops):
  - Regresses **solo ``FFMA``/``FADD`` by ``-50.0%``** at ``W <= 4`` — do NOT clear ``Y=0`` on
    ``S01`` ``1 cyc/op`` FP32 streams (``FFMA``/``FADD``/``FMUL``/``HFMA2``/``HADD2``/``HMUL2``)
    outside true split-warp co-resident blocks/loops!
  - Regresses **interleaved ``FFMA || UDP`` by ``-15%`` to ``-35%``** even at ``W = 8, 16`` —
    skip clearing ``Y=0`` on ``S01`` ``FFMA``/``FADD`` inside interleaved ``FFMA || UDP`` loops!
  - Regresses **SM120 ``T5-C`` blanket ``Y00`` by ``-6.9%``** (while ``Y01`` wins ``+20.4%``) —
    never clear co-resident ALU to ``Y=0`` if ``HMMA`` remains locked at ``Y=0`` (e.g. ``stall >= 12``)!
- Strictly scoped to SM120/SM121a: B300 has **reversed** ``HMMA || UDP`` polarity
  (``Y01`` wins ``+9.8%`` while ``Y10`` regresses ``-5.9%``).
"""

from __future__ import annotations

import re
from dataclasses import replace

from sasskit.audit.engine import AuditPlan
from sasskit.audit.rules_common import analyze_rfc_zero_write_snoop
from sasskit.backend.cubit_bridge import CubitBridge, canonical_arch
from sasskit.ir.model import ControlWord, KernelIR, SassInsn
from sasskit.rewrite.pipeline import (
    RewriteResult,
    Site,
    format_insn_line,
    locate_insn_lines,
    rewrite_insn_lines,
    split_inline_label,
)

_ALU_OPS = frozenset({
    "IADD3",
    "IMAD",
    "LOP3",
    "SHF",
    "PRMT",
    "LEA",
    "SGXT",
    "SEL",
    "ISETP",
    "FFMA",
    "FMUL",
    "FADD",
    "HFMA2",
    "HADD2",
    "HMUL2",
    "MOV",
    "FSEL",
})

# 1 cyc/op FP32/FP16 vector streams hit hardest (-50% solo at W<=4, -15..-35% with UDP) by [Y=0, S01]
_ONE_CYC_FP_STREAM_OPS = frozenset({
    "FFMA",
    "FMUL",
    "FADD",
    "HFMA2",
    "HADD2",
    "HMUL2",
})

_UDP_OPS = frozenset({
    "UIADD3",
    "UIMAD",
    "ULOP3",
    "USHF",
    "ULEA",
    "UISETP",
    "UFSETP",
    "UPLOP3",
    "UMOV",
    "USEL",
    "UPRMT",
    "USGXT",
    "UFFMA",
    "UFMUL",
    "UFADD",
    "UIMNMX",
    "UVIMNMX",
    "UFMNMX",
    "UVIADD",
    "UIADD",
})

_STRIP_REUSE_RE = re.compile(r"\.reuse\b")
_REAL_VPRED_RE = re.compile(r"^!?P[0-6]\b", re.IGNORECASE)

_B300_WS_ANCHOR_OPS = frozenset({
    "HMMA",
    "QMMA",
    "UTCHMMA",
    "UTCQMMA",
    "UTCOMMA",
    "UTCMMA",
    "UTCIMMA",
    "LDTM",
    "STTM",
    "UTMALDG",
    "UTMASTG",
    "UTMAREDG",
    "SYNCS",
    "USETMAXREG",
    "SETMAXREG",
})

_B300_TIGHT_COMPUTE_OPS = frozenset({
    "FFMA2",
    "FMUL2",
    "FADD2",
    "FFMA",
    "FMUL",
    "FADD",
    "HFMA2",
    "HADD2",
    "HMUL2",
    "IADD3",
    "IMAD",
    "LOP3",
    "SHF",
    "PRMT",
    "LEA",
    "SGXT",
    "SEL",
    "FSEL",
    "VIADD",
    "MOV",
})

_B300_ASYNC_WAIT_OPS = frozenset({
    "LDTM",
    "STTM",
    "UTMALDG",
    "UTMASTG",
    "UTMAREDG",
    "UTCHMMA",
    "UTCQMMA",
    "UTCOMMA",
    "UTCMMA",
    "UTCIMMA",
    "LDG",
    "LDS",
    "LDSM",
    "LDC",
    "LDCU",
})

_B300_NO_Y1_OPS = frozenset({
    "R2UR",
    "EXIT",
    "RET",
    "PRET",
    "TRAP",
    "BRA",
    "JMP",
    "CALL",
    "BRX",
    "BRXU",
    "JMX",
    "JMXU",
    "BAR",
    "BSYNC",
    "BSSY",
    "WARPSYNC",
    "DEPBAR",
    "LDGDEPBAR",
    "SYNCS",
    "MEMBAR",
    "FENCE",
    "USETMAXREG",
    "SETMAXREG",
    "ISETP",
    "FSETP",
    "DSETP",
    "HSETP2",
    "PLOP3",
    "UISETP",
    "UFSETP",
    "UPLOP3",
})


def _writes_real_vector_pred(ins: SassInsn) -> bool:
    """True when ``ins`` writes a real vector predicate ``P0..P6`` (sm_103a carry-yield guard)."""
    op_up = ins.base_op.upper()
    if op_up in ("ISETP", "FSETP", "DSETP", "HSETP2", "PLOP3", "VOTE", "P2R"):
        return True
    if op_up in ("IADD3", "IMAD", "LOP3") and len(ins.operands) >= 2:
        for tok in ins.operands[:3]:
            if _REAL_VPRED_RE.match(tok.strip()):
                return True
    return False


def _rfc_hz_key(h: dict) -> tuple[str, int, int, int, int, int]:
    return (
        str(h["kind"]),
        int(h["cached_at"]),
        int(h["dirty_by"]),
        int(h["consumer_idx"]),
        int(h["slot"]),
        int(h["reg_num"]),
    )


class WsYieldPolarizePass:
    """Warp-specialized yield polarization for SM120/SM121a (``Y10``) and B300 SM103a (``Y01`` / RD8-RD9)."""

    name: str = "ws-yield-polarize"
    supported_archs: frozenset[str] = frozenset({"sm_120", "sm_121a", "sm_103a"})

    def __init__(
        self,
        *,
        min_hmma_ops: int = 1,
        min_co_alu_ops: int = 2,
        allow_s01_ffma_y0: bool = False,
        bridge: CubitBridge | None = None,
    ) -> None:
        self.min_hmma_ops = min_hmma_ops
        self.min_co_alu_ops = min_co_alu_ops
        self.allow_s01_ffma_y0 = bool(allow_s01_ffma_y0)
        self.bridge = bridge

    def analyze(self, kernel: KernelIR, plan: AuditPlan | None = None) -> list[Site]:
        if canonical_arch(kernel.arch) in ("sm_103a", "sm_100a"):
            return self._analyze_sm103a(kernel)
        return self._analyze_sm120(kernel)

    def _analyze_sm103a(self, kernel: KernelIR) -> list[Site]:
        """B300 (``sm_103a``) yield polarization matching RD8/RD9 silicon laws.

        - Reversed ``HMMA || UDP`` polarity vs SM120 (``Y01`` wins ``+9.8%`` on B300):
          ``HMMA -> Y=0``, co-resident ``UDP -> Y=1`` (``2 <= stall < 12``).
        - Tight non-``.reuse`` compute/ALU/``FFMA2`` producer chains & ``R2UR`` -> ``Y=0``
          (respecting RD8 C8 ``[Wx:Y:S01]``, RD8 C9 ``S01`` 2.000c floor, RD8 C11 ``R2UR`` Stage-0,
          and OPEX/RD9 ``S>=12 -> Y=0``).
        - Wait-carrying / stall-heavy / TMEM / TMA points in hot loops -> ``Y=1``
          (strictly requiring ``2 <= stall < 12``, non-carry-pred, non-pre-``__raw__``, and
          zero-write-snoop RFC safety).
        """
        if not kernel.insns:
            return []
        has_ws_anchor = any(ins.base_op.upper() in _B300_WS_ANCHOR_OPS for ins in kernel.insns)
        if not has_ws_anchor:
            return []

        has_hmma = any(ins.base_op.upper() == "HMMA" for ins in kernel.insns)
        loop_insns: set[int] = {i for lp in kernel.loops for i in lp.body_insns}
        if not loop_insns:
            loop_insns = set(range(kernel.tail))

        # Protect the 16-insn pre-__raw__ window (never alter yield/hw_stall immediately before __raw__)
        pre_raw_guarded: set[int] = set()
        for ins in kernel.insns:
            if ins.base_op.lower().startswith("__raw__") or "__raw__0x" in ins.raw_line.lower():
                r_blk = kernel.block_of(ins.idx)
                lo = max(0, ins.idx - 16)
                if r_blk is not None:
                    lo = max(lo, r_blk.start)
                pre_raw_guarded.update(range(lo, ins.idx))

        committed_overrides: dict[int, tuple[ControlWord | None, tuple[str, ...]]] = {}
        sites: list[Site] = []
        handled: set[int] = set()

        # Pass 1: Polarize tight compute / producer chains, HMMA, R2UR, OPEX, and [Wx:Y:S01] -> Y=0
        for ins in kernel.insns:
            if ins.ctrl is None or not ins.ctrl.yield_flag:
                continue
            op_up = ins.base_op.upper()
            if op_up.startswith("__RAW__") or "__raw__0x" in ins.raw_line.lower():
                continue

            clear_reason: str | None = None
            if ins.ctrl.stall >= 12:
                clear_reason = f"OPEX/RD9 S{ins.ctrl.stall:02d}>=12 requires Y=0"
            elif (
                ins.ctrl.write_bar is not None
                and ins.ctrl.stall == 1
                and op_up != "LDGDEPBAR"
                and ins.idx + 1 < len(kernel.insns)
                and kernel.insns[ins.idx + 1].ctrl is not None
                and bool(kernel.insns[ins.idx + 1].ctrl.wait_mask & (1 << ins.ctrl.write_bar))
            ):
                clear_reason = "RD8 C8 [Wx:Y:S01]->[Bx] cure"
            elif op_up == "R2UR":
                clear_reason = "RD8 C11 R2UR->Stage-0 requires Y=0"
            elif op_up == "HMMA":
                clear_reason = "B300 HMMA Y01 polarity"
            elif (
                ins.idx in loop_insns
                and ins.idx not in pre_raw_guarded
                and not ins.has_reuse
                and ins.ctrl.wait_mask == 0
                and ins.ctrl.read_bar is None
                and ins.ctrl.write_bar is None
                and 2 <= ins.ctrl.stall <= 4
                and (op_up in _B300_TIGHT_COMPUTE_OPS or (not has_hmma and op_up in _UDP_OPS))
            ):
                clear_reason = "B300 tight loop compute/producer Y=0"

            if clear_reason is None:
                continue

            new_ctrl = replace(ins.ctrl, yield_flag=False)
            new_ops = tuple(_STRIP_REUSE_RE.sub("", op) for op in ins.operands)
            committed_overrides[ins.idx] = (new_ctrl, new_ops)
            handled.add(ins.idx)
            sites.append(
                Site(
                    insn_idx=ins.idx,
                    end_idx=ins.idx + 1,
                    detail=(
                        f"Polarize sm_103a insn[{ins.idx}] {ins.opcode_full} to Y=0 "
                        f"({clear_reason}" + (", stripping .reuse" if ins.has_reuse else "") + ")."
                    ),
                    metadata={"action": "clear_yield", "arch": "sm_103a", "reason": clear_reason},
                )
            )

        # Precompute RFC baseline after Pass 1 Y=0 flushes for fast O(block_size) verification
        active_base_keys = {
            _rfc_hz_key(h)
            for h in analyze_rfc_zero_write_snoop(
                kernel,
                overrides=committed_overrides or None,
            )
        }
        insn_affected_blks: dict[int, set[int]] = {}
        for b in kernel.blocks:
            aff = {b.id, *b.pred}
            for bi in range(b.start, b.end):
                insn_affected_blks[bi] = aff

        # Pass 2: Polarize wait / stall-heavy / TMEM / TMA points & co-resident UDP -> Y=1
        for ins in kernel.insns:
            if ins.idx in handled or ins.idx in pre_raw_guarded:
                continue
            if ins.ctrl is None or ins.ctrl.yield_flag:
                continue
            # Strictly require 2 <= stall < 12: never introduce OPEX (S>=12) or drop hw_stall (S01: 2c->1c)!
            if not (2 <= ins.ctrl.stall < 12):
                continue
            op_up = ins.base_op.upper()
            if (
                op_up in _B300_NO_Y1_OPS
                or op_up.startswith("__RAW__")
                or "__raw__0x" in ins.raw_line.lower()
                or _writes_real_vector_pred(ins)
            ):
                continue

            set_reason: str | None = None
            if has_hmma and op_up in _UDP_OPS:
                set_reason = "B300 HMMA||UDP co-resident UDP Y01 polarity"
            elif ins.idx in loop_insns and (
                ins.ctrl.wait_mask != 0
                or ins.ctrl.stall >= 4
                or op_up in _B300_ASYNC_WAIT_OPS
            ):
                set_reason = "B300 hot-loop wait/stall-heavy/TMEM/TMA Y=1"

            if set_reason is None:
                continue

            cand_ctrl = replace(ins.ctrl, yield_flag=True)
            trial = dict(committed_overrides)
            trial[ins.idx] = (cand_ctrl, ins.operands)
            hz_list = analyze_rfc_zero_write_snoop(
                kernel,
                overrides=trial,
                only_block_ids=insn_affected_blks.get(ins.idx),
            )
            if any(_rfc_hz_key(h) not in active_base_keys for h in hz_list):
                continue

            committed_overrides[ins.idx] = (cand_ctrl, ins.operands)
            sites.append(
                Site(
                    insn_idx=ins.idx,
                    end_idx=ins.idx + 1,
                    detail=(
                        f"Polarize sm_103a insn[{ins.idx}] {ins.opcode_full} to Y=1 "
                        f"({set_reason}, stall={ins.ctrl.stall})."
                    ),
                    metadata={"action": "set_yield", "arch": "sm_103a", "reason": set_reason},
                )
            )

        return sites

    def _analyze_sm120(self, kernel: KernelIR) -> list[Site]:
        hmma_insns = [ins for ins in kernel.insns if ins.base_op.upper() == "HMMA"]
        if len(hmma_insns) < self.min_hmma_ops:
            return []

        # Identify HMMA blocks/loops vs co-resident ALU blocks/loops
        hmma_blocks: set[int] = set()
        for ins in hmma_insns:
            blk = kernel.block_of(ins.idx)
            if blk is not None:
                hmma_blocks.add(blk.id)
        hmma_loops = {
            id(lp)
            for lp in kernel.loops
            if any(kernel.insns[i].base_op.upper() == "HMMA" for i in lp.body_insns)
        }

        co_alu_insns = []
        for ins in kernel.insns:
            if ins.base_op.upper() not in _ALU_OPS:
                continue
            lp = kernel.loop_of(ins.idx)
            blk = kernel.block_of(ins.idx)
            # Prefer ALU ops outside HMMA loops/blocks; also include general co-resident ALU
            if (lp is not None and id(lp) not in hmma_loops) or (
                blk is not None and blk.id not in hmma_blocks
            ):
                co_alu_insns.append(ins)

        is_split_warp = len(co_alu_insns) >= self.min_co_alu_ops
        # Fallback: if kernel has single block or mixed ALU+HMMA, count all ALU ops
        if not is_split_warp:
            all_alu = [ins for ins in kernel.insns if ins.base_op.upper() in _ALU_OPS]
            if len(all_alu) < self.min_co_alu_ops:
                return []
            co_alu_insns = all_alu

        # Identify loops containing interleaved FFMA/FADD || UDP (RD8 Front T C9 -15..-35% trap)
        interleaved_udp_loops: set[int] = set()
        for lp in kernel.loops:
            udp_cnt = sum(1 for i in lp.body_insns if kernel.insns[i].base_op.upper() in _UDP_OPS)
            if udp_cnt >= 2 and any(
                kernel.insns[i].base_op.upper() in _ONE_CYC_FP_STREAM_OPS
                and kernel.insns[i].ctrl is not None
                and kernel.insns[i].ctrl.stall <= 1
                for i in lp.body_insns
            ):
                interleaved_udp_loops.add(id(lp))

        sites: list[Site] = []

        # 1. Polarize HMMA -> Y=1 (strictly requiring stall < 12 to avoid OPEX!)
        hmma_will_be_y1 = any(
            ins.ctrl is not None and (ins.ctrl.yield_flag or ins.ctrl.stall < 12)
            for ins in hmma_insns
        )
        for ins in hmma_insns:
            if ins.ctrl is not None and not ins.ctrl.yield_flag and ins.ctrl.stall < 12:
                sites.append(
                    Site(
                        insn_idx=ins.idx,
                        end_idx=ins.idx + 1,
                        detail=f"Polarize HMMA insn[{ins.idx}] to Y=1 (stall={ins.ctrl.stall} < 12).",
                        metadata={"action": "set_hmma_yield"},
                    )
                )

        # 2. Polarize co-resident ALU -> Y=0 (stripping .reuse if present)
        # RD8 Front T C9 guard: never produce blanket SM120 Y00 (-6.9% on T5-C) when HMMA stays Y=0!
        if hmma_will_be_y1:
            for ins in co_alu_insns:
                if ins.ctrl is None or not ins.ctrl.yield_flag:
                    continue
                op_up = ins.base_op.upper()
                if (
                    not self.allow_s01_ffma_y0
                    and op_up in _ONE_CYC_FP_STREAM_OPS
                    and ins.ctrl.stall <= 1
                ):
                    lp = kernel.loop_of(ins.idx)
                    # Guard against [Y=0, S01] 2.000c floor (-50% solo W<=4; -15..-35% FFMA||UDP)
                    if not is_split_warp or (lp is not None and id(lp) in interleaved_udp_loops):
                        continue
                sites.append(
                    Site(
                        insn_idx=ins.idx,
                        end_idx=ins.idx + 1,
                        detail=(
                            f"Polarize co-resident ALU insn[{ins.idx}] {ins.opcode_full} to Y=0"
                            + (" (stripping .reuse)" if ins.has_reuse else "")
                            + "."
                        ),
                        metadata={"action": "clear_alu_yield"},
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
                detail="No warp-spec HMMA/ALU yield polarization sites.",
            )

        lines = kernel.raw_text.splitlines()
        insn_lines = locate_insn_lines(kernel.raw_text)
        replacements: dict[int, list[str]] = {}
        hmma_cnt = 0
        alu_cnt = 0

        for s in sites:
            ins = kernel.insns[s.insn_idx]
            if ins.ctrl is None:
                continue
            indent, inline_lbl, _ = split_inline_label(lines[insn_lines[s.insn_idx]])
            action = s.metadata.get("action")

            if action in ("set_hmma_yield", "set_yield") and ins.ctrl.stall < 12:
                new_ctrl = replace(ins.ctrl, yield_flag=True)
                replacements[s.insn_idx] = [
                    format_insn_line(
                        new_ctrl,
                        ins.guard,
                        ins.opcode_full,
                        ins.operands,
                        indent=indent,
                        inline_label=inline_lbl,
                    )
                ]
                hmma_cnt += 1
            elif action in ("clear_alu_yield", "clear_yield"):
                new_ctrl = replace(ins.ctrl, yield_flag=False)
                new_ops = tuple(_STRIP_REUSE_RE.sub("", op) for op in ins.operands)
                replacements[s.insn_idx] = [
                    format_insn_line(
                        new_ctrl,
                        ins.guard,
                        ins.opcode_full,
                        new_ops,
                        indent=indent,
                        inline_label=inline_lbl,
                    )
                ]
                alu_cnt += 1

        if not replacements:
            return RewriteResult(
                pass_name=self.name,
                applied=False,
                sites_found=len(sites),
                sites_applied=0,
                sass_text=kernel.raw_text,
                detail="No yield polarization changes applied.",
            )

        new_sass = rewrite_insn_lines(kernel.raw_text, replacements)
        is_b300 = canonical_arch(kernel.arch) in ("sm_103a", "sm_100a")
        detail = (
            f"Polarized {hmma_cnt} wait/stall/UDP site(s) (Y=1) and {alu_cnt} compute/producer/HMMA site(s) (Y=0) on {kernel.arch}."
            if is_b300
            else f"Polarized {hmma_cnt} HMMA (Y=1) and {alu_cnt} co-resident ALU (Y=0)."
        )
        return RewriteResult(
            pass_name=self.name,
            applied=True,
            sites_found=len(sites),
            sites_applied=hmma_cnt + alu_cnt,
            sass_text=new_sass,
            detail=detail,
        )
