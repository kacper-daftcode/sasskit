"""Common silicon-law audit rules COM-001 through COM-031 (all Blackwell targets, RD1-RD14)."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any

from sasskit.audit.engine import SM103A_FAMILY, SM120_FAMILY, AuditContext, AuditFinding
from sasskit.backend.cubit_bridge import canonical_arch
from sasskit.ir.model import ControlWord, KernelIR, SassInsn, compute_gpr_liveness

# Default variable-latency / non-fixed-ALU ops skipped by COM-003 stall floor check
_DEFAULT_VAR_LAT_OPS = frozenset({
    "LDG", "LDS", "LDSM", "LDL", "LDC", "LDCU", "LD", "LDGSTS",
    "STG", "STS", "STL", "ST", "STSM", "STTM", "STAS", "UMEMSETS",
    "S2R", "S2UR", "MUFU", "SHFL", "ATOM", "ATOMG", "ATOMS",
    "RED", "REDG", "REDS", "REDUX", "CREDUX",
    "I2F", "F2I", "F2F", "FLO", "POPC", "B2R", "TEX", "TLD", "TXQ",
    "GETLMEMBASE", "LDTM", "UTCATOMSWS", "SYNCS", "ACQBULK", "PREEXIT", "GRIDDEPCONTROL",
    "HMMA", "QMMA", "IMMA", "DMMA", "OMMA",
    "UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCMMA", "UTCIMMA", "UTCCP", "UTCSHIFT", "UTCBAR",
    "UTMALDG", "UTMASTG", "UTMAREDG", "UBLKCP", "UBLKPF", "UBLKRED",
    "UGETNEXTWORKID", "UCGABAR_ARV", "UCGABAR_WAIT",
    "BAR", "BSYNC", "BSSY", "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU",
    "CALL", "EXIT", "RET", "TRAP", "NOP", "WARPSYNC", "MEMBAR", "FENCE", "ERRBAR",
    "CGAERRBAR", "DEPBAR", "CCTL", "ENDCOLLECTIVE", "NANOSLEEP",
    "USETMAXREG", "SETMAXREG",
})

# Blackwell Stage-0 uniform consumers (require >=9c from general uniform ALU/UMOV/ULEA, >=13c from R2UR)
_STAGE0_UNIFORM_CONSUMER_OPS = frozenset({
    "UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCMMA", "UTCIMMA",
    "UTMASTG", "UTMALDG", "UTMAREDG", "UTCBAR", "UTCCP", "UTCATOMSWS",
    "SYNCS", "LDTM", "STTM",
    "UGETNEXTWORKID", "UBLKPF", "UBLKRED", "UBLKCP", "UMEMSETS",
})

# Control-flow ops whose operand predicates act as branch conditions (role gc / guard / uguard)
_BRANCH_COND_OPS = frozenset({
    "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU",
    "CALL", "RET", "EXIT", "BREAK", "CONT",
})

# mio_pipe & cbu_pipe operations that force BAR.SYNC.DEFER_BLOCKING to stall (Note #017).
# Coupled-pipe ALU (FFMA/FFMA2/IADD3/IMAD/MOV/ISETP/UIADD3/CS2R/CS2UR/...) slips straight past!
_BAR_DEFER_BLOCKING_FENCE_OPS = frozenset({
    # mio_pipe fences & memory/LSU/TMEM/TMA/TMU ops
    "MEMBAR", "FENCE", "ERRBAR", "CGAERRBAR", "DEPBAR", "CCTL",
    "LDS", "STS", "LDSM", "STSM", "LDG", "STG", "LDL", "STL", "LD", "ST", "LDGSTS",
    "STAS", "UMEMSETS",
    "ATOM", "ATOMG", "ATOMS", "RED", "REDG", "REDS",
    "LDTM", "STTM", "UTMALDG", "UTMASTG", "UTMACCTL", "UTMACMDFLUSH",
    "UBLKCP", "UBLKPF", "UBLKRED", "UTCCP", "UTCSHIFT", "UTCBAR",
    "UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCMMA", "UTCIMMA", "UTCATOMSWS",
    "UCGABAR_ARV", "UCGABAR_WAIT",
    "TEX", "TLD", "TLD4", "SULD", "SUST", "TXQ",
    # cbu_pipe control-flow, sync, sleep & warp collectives
    "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL", "RET", "EXIT", "TRAP",
    "WARPSYNC", "BAR", "BSYNC", "BSSY", "SYNCS", "NANOSLEEP",
    "SHFL", "REDUX", "CREDUX", "MATCH", "VOTE", "VOTEU", "ELECT", "ACQBULK", "PREEXIT", "GRIDDEPCONTROL",
})

# RD14 KK-1 / KK-2 / KK-S2: 4-class deferred-barrier opcode classification
# Class 0 (PPPP): coupled-pipe vector/uniform ALU spacers that are NEVER blocked by BAR.SYNC.DEFER_BLOCKING
_BAR_CLASS0_COMMON_OPS = frozenset({
    "IADD3", "IADD", "IMAD", "IDP", "FFMA", "FFMA2", "FADD", "FADD2", "FMUL", "FMUL2",
    "HFMA2", "HADD2", "HMUL2", "FHFMA", "FHADD", "LOP3", "SHF", "SGXT", "BMSK", "PRMT",
    "LEA", "MOV", "SEL", "FSEL", "ISETP", "FSETP", "HSETP2", "HSET2", "FMNMX", "FMNMX3",
    "IMNMX", "IABS", "PLOP3", "F2FP", "I2FP", "F2IP", "FRND", "VIADD", "VIMNMX",
    "VIADDMNMX", "VIMNMX3", "CS2R", "R2UR", "R2P", "P2R", "CREDUX",
    "UIADD3", "UIADD", "UIMAD", "ULOP3", "USEL", "ULEA", "USHF", "UPRMT", "USGXT",
    "UISETP", "UPLOP3", "UIMNMX", "UVIMNMX", "UVIADD", "UFLO", "UPOPC", "UBREV", "UF2FP",
})
# SM120-only Class 0 (PPPP) ops (RD14 KK-S2, SM120 Explorer-measured: warp-MMA & consumer UFPU + CS2UR)
_BAR_CLASS0_SM120_EXTRA_OPS = frozenset({
    "HMMA", "OMMA", "QMMA", "IMMA", "CS2UR",
    "UFFMA", "UFADD", "UFMUL", "UFHADD", "UFHFMA", "UFSEL", "UFSETP", "UFMNMX",
    "UFSET", "UFRND", "UF2I", "UF2IP", "UI2F", "UI2FP",
})
# Class 2 (BBBP): requires EXEMPT + Y=0 (UMOV is the unique uniform exception!)
_BAR_CLASS2_OPS = frozenset({"UMOV", "DADD", "DFMA", "DMUL", "DSETP", "NOP", "DEPBAR"})

# RD14 LL-4: Unified variable-latency load ops sharing Blackwell's 6 x SBx hardware counters
_SB_UNIFIED_LOAD_OPS = frozenset({
    "LDG", "LD", "LDL", "LDS", "LDSM", "LDC", "LDTM", "LDGSTS",
    "TLD", "TLD4", "TEX", "SULD",
})

# RD14 KK-3 / KK-4: bits[124:122] (hi_word[60:58]) scheduler-mark decoding
SCHED_MARK_NAMES: dict[int, str] = {
    0: "NONE",
    1: "START",
    2: "TILE",
    3: "NOOP",
    4: "END",
    5: "EXEMPT",
    6: "NOOP",
    7: "NOOP",
}

_RAW_HEX128_COM_RE = re.compile(r"^__raw__0x([0-9a-fA-F]{32})$", re.IGNORECASE)
_INLINE_HI_WORD_RE = re.compile(r"\bhi(?:_word)?\s*=\s*0x([0-9a-fA-F]{1,16})\b", re.IGNORECASE)
_INLINE_RAW128_RE = re.compile(r"\braw(?:128)?\s*=\s*0x([0-9a-fA-F]{32})\b", re.IGNORECASE)
_NVDISASM_HEX_PAIR_RE = re.compile(
    r"/\*\s*0x([0-9a-fA-F]{16})\s*\*/\s*/\*\s*0x([0-9a-fA-F]{16})\s*\*/"
)
_INLINE_EXEMPT_TAG_RE = re.compile(
    r"(?:\[\s*(?:EXEMPT|EX)\s*\]|\b(?:sched_mark|mark|m|bits\[124:122\])\s*=\s*(?:101|0b101|5|EXEMPT|EX)\b)",
    re.IGNORECASE,
)


def decode_sched_mark(hi_word: int) -> tuple[int, str]:
    """Decode Blackwell ``bits[124:122]`` (``(hi_word >> 58) & 0x7``) scheduler mark (RD14 KK-2..KK-5)."""
    code = (int(hi_word) >> 58) & 0x7
    return (code, SCHED_MARK_NAMES.get(code, "NOOP"))

_TIMER_SR_RE = re.compile(r"\bSR_(?:CLOCK|GLOBALTIMER)(?:LO|HI)?\b", re.IGNORECASE)
_S2UR_NONUNIFORM_SR_RE = re.compile(
    r"\b(?:SR_TID(?:\.[XYZ])?|SR_LANEID|SR_VIRTID)\b", re.IGNORECASE
)
_SB_TOKEN_RE = re.compile(r"^SB([0-5])$", re.IGNORECASE)
_SMEM_DEST_RE = re.compile(
    r"\[\s*([^\]+\-]+?)\s*(?:([+-])\s*(0x[0-9a-fA-F]+|\d+))?\s*\]"
)
_DESC_PAIR_UR_RE = re.compile(
    r"(?:g|i)?desc\[\s*UR(\d+)\s*\]|tmem\[\s*UR(\d+)\s*\]", re.IGNORECASE
)
_GPR_TOKEN_RE = re.compile(r"\bR(\d+)\b")
_UGPR_TOKEN_RE = re.compile(r"\bUR(\d+)\b")
_DIRECT_GPR_RE = re.compile(r"^[+-|!~]*R(\d+)\b")
_DIRECT_UGPR_RE = re.compile(r"^[+-|!~]*UR(\d+)\b")
_BRACKET_GPR_RE = re.compile(r"\[[^\]]*\bR(\d+)\b")
_REUSE_TOKEN_RE = re.compile(r"\.reuse\b", re.IGNORECASE)

# RD8 Front U C11: 3-tier R2UR consumer classification (universal SM120 == B300)
# Tier-3 Stage-0 consumers require >= 12c AND Y=0 (Y=1 fails all stalls)
_R2UR_STAGE0_CONSUMER_OPS = frozenset({
    "LDCU", "ULDC", "LDC",
    "LDS", "LDSM", "STS", "STSM",
    "LDG", "LDGSTS", "STG", "LDL", "STL", "LD", "ST",
    "ATOMG", "REDG", "ATOMS", "REDS",
    "ARRIVES", "SYNCS",
    "UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCMMA", "UTCIMMA",
    "UTMALDG", "UTMASTG", "UTCCP", "UTCBAR",
    "LDTM", "STTM",
})
# Tier-1 UDP consumers require >= 8c (UMOV & vector ops fall into Tier-2 >= 10c)
_R2UR_UDP_CONSUMER_OPS = frozenset({
    "UIADD3", "UIMAD", "ULOP3", "USHF", "ULEA", "UISETP", "UFSETP",
    "UPLOP3", "UFLO", "UPOPC", "USEL", "UPRMT", "USGXT", "UFFMA",
    "UFMUL", "UFADD", "UIMNMX", "UVIMNMX", "UFMNMX", "UVIADD",
    "UIADD", "UBREV", "UF2FP", "UFSEL", "BRXU", "JMXU", "VOTEU",
})

# RD8 Front T C7: MIO FIFO ops that can stall a subsequent bare LDS address read post-FIFO
_SLOW_MIO_FIFO_OPS = frozenset({
    "STG", "STS", "STL", "ST", "STSM",
    "LDG", "LDL", "LD", "LDGSTS",
    "SHFL", "ATOM", "ATOMG", "ATOMS", "RED", "REDG", "REDS",
})
_MIO_FIFO_OPS = _SLOW_MIO_FIFO_OPS | frozenset({
    "LDS", "LDSM", "MUFU", "I2F", "F2I", "F2F", "FLO", "POPC",
})

# Unary 1-source scalar ops whose single source GPR is encoded in hardware slot 1 (src1)
_UNARY_SLOT1_OPS = frozenset({"MOV", "MUFU", "I2F", "F2I", "F2F", "FLO", "POPC", "IABS"})
_MEM_LOAD_SLOT_OPS = frozenset({"LDG", "LDS", "LDL", "LDSM", "LD"})
_MEM_STORE_SLOT_OPS = frozenset({"STG", "STS", "STL", "STSM", "ST"})
_ASYNC_PROXY_CONSUMER_OPS = frozenset({"UTMASTG", "UTCHMMA", "UTCQMMA", "UTCOMMA"})
_UNIFORM_ALU_QUAD_OPS = frozenset({
    "UIADD3", "UIMAD", "ULOP3", "USHF", "ULEA", "UISETP", "UFSETP",
    "USEL", "UPRMT", "UFFMA", "UFMUL", "UFADD", "UFHADD", "UFHFMA",
    "UIMNMX", "UVIMNMX", "UFMNMX", "UVIADD", "UIADD", "UMOV", "USGXT",
    "UFLO", "UPOPC", "UBREV", "UF2FP", "UFSEL", "UFSET", "UFRND",
    "UF2I", "UF2IP", "UI2F", "UI2FP", "UPLOP3",
})
_UNIFORM_64B_SRC_PAIR_OPS = frozenset({"UMOV", "USEL", "UIADD3", "UISETP", "UIMNMX"})
_NO_DST_SLOT_OPS = frozenset({
    "STG", "STS", "STL", "ST", "STSM", "STTM", "STAS", "UMEMSETS",
    "UTMASTG", "UTMALDG", "UTMACCTL", "UTMACMDFLUSH",
    "UBLKCP", "UBLKPF", "UBLKRED", "UTCCP", "UTCSHIFT", "UTCBAR",
    "UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCMMA", "UTCIMMA",
    "UCGABAR_ARV", "UCGABAR_WAIT",
    "LDGSTS", "BAR", "BSYNC", "BSSY", "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU",
    "CALL", "EXIT", "PREEXIT", "GRIDDEPCONTROL", "RET", "TRAP", "NOP", "WARPSYNC", "MEMBAR", "FENCE",
    "ERRBAR", "CGAERRBAR", "DEPBAR", "CCTL", "SYNCS", "RED", "REDG", "REDS",
    "USETMAXREG", "SETMAXREG", "ENDCOLLECTIVE", "NANOSLEEP", "ACQBULK",
})

# Ops that support `.reuse` on GPR source operands
_REUSE_ELIGIBLE_OPS = frozenset({
    "FFMA", "FFMA2", "FMUL", "FMUL2", "FADD", "FADD2",
    "HFMA2", "HADD2", "HMUL2", "DFMA", "DADD", "DMUL",
    "IMAD", "IADD3", "LOP3", "SHF", "PRMT", "LEA",
    "FMNMX", "FMNMX3", "IMNMX", "FSEL", "SEL", "ISETP", "FSETP",
    "F2FP", "I2FP", "VIADD",
})

# Variable-latency load ops checked for unbatched scoreboard waits in COM-005
_VAR_LAT_LOAD_OPS = frozenset({"LDG", "LDS", "LDSM", "LDC", "LDL", "LD", "LDTM"})


def _round_up_granule(value: int, granule: int) -> int:
    if value <= 0:
        return granule
    return ((value + granule - 1) // granule) * granule


def rule_com_001_regcount_gap(ctx: AuditContext) -> list[AuditFinding]:
    """COM-001: Granule Regcount Gap (`peak_live_r + 2` vs `EIATTR_REGCOUNT` rounded to 8)."""
    k = ctx.kernel
    if k.regcount is None or not k.insns:
        return []

    cfg = ctx.laws.get("common", {})
    granule = int(cfg.get("reg_granule", 8))
    headroom = int(cfg.get("reg_headroom", 2))

    source = "python_liveness"
    peak_live_r: int | None = None

    if ctx.ra_report and isinstance(ctx.ra_report.get("full"), dict):
        wm = ctx.ra_report["full"].get("r_watermark")
        if wm is not None:
            peak_live_r = int(wm)
            source = "cubit_ra_full"

    if peak_live_r is None and ctx.reg_liveness and isinstance(ctx.reg_liveness.get("ins"), list):
        peak = 0
        for row in ctx.reg_liveness["ins"]:
            li = len(row.get("live_in", ()))
            lo = len(set(row.get("live_out", ())) | set(row.get("defs", ())))
            peak = max(peak, li, lo)
        peak_live_r = peak
        source = "cubit_reg_liveness"

    if peak_live_r is None:
        _li, _lo, peak_live_r = compute_gpr_liveness(k)

    declared_granule = _round_up_granule(k.regcount, granule)
    needed_granule = _round_up_granule(peak_live_r + headroom, granule)
    granules_saved = (declared_granule - needed_granule) // granule
    if granules_saved < 1 or needed_granule >= k.regcount:
        return []

    regs_saved = k.regcount - needed_granule
    has_raw = any(
        ins.base_op.upper().startswith("__RAW__") or "__raw__" in ins.raw_line.lower()
        for ins in k.insns
    )
    has_setmaxreg = any(
        ins.base_op.upper() in ("USETMAXREG", "SETMAXREG")
        for ins in k.insns
    )

    detail = (
        f"Declared regcount is {k.regcount} (granule {declared_granule}), "
        f"but peak_live_r={peak_live_r} (source={source}) fits in granule {needed_granule} "
        f"((peak_live_r + {headroom}) rounded to {granule}; saves {regs_saved} regs / "
        f"{granules_saved} granule(s))."
    )
    if has_raw or has_setmaxreg:
        recommended_pass: str | None = None
        if has_setmaxreg:
            detail += (
                " Kernel uses dynamic CTA register-pool USETMAXREG/SETMAXREG — static "
                "EIATTR_REGCOUNT reflects the max pool allocation; rewrite:reg-rescue is disabled."
            )
        if has_raw:
            detail += (
                " Kernel contains opaque __raw__ instruction(s) with hidden register operands — "
                "rewrite:reg-rescue is disabled."
            )
        severity = "info" if has_setmaxreg else "low"
    else:
        recommended_pass = "rewrite:reg-rescue"
        severity = "high" if (granules_saved >= 2 or regs_saved >= 16) else "medium"

    return [
        AuditFinding(
            rule_id="COM-001",
            severity=severity,
            arch=ctx.arch,
            kernel=k.name,
            window=None,
            insn_indices=[],
            title="Granule Regcount Gap",
            detail=detail,
            estimated_impact="+15%..+50% occupancy" if recommended_pass else "Informational (reg-rescue unsafe/inapplicable)",
            recommended_pass=recommended_pass,
            metadata={
                "declared_regcount": k.regcount,
                "declared_granule": declared_granule,
                "peak_live_r": peak_live_r,
                "needed_granule": needed_granule,
                "regs_saved": regs_saved,
                "granules_saved": granules_saved,
                "liveness_source": source,
                "has_raw_insns": has_raw,
                "has_usetmaxreg": has_setmaxreg,
            },
        )
    ]


def rule_com_002_spill_cliff(ctx: AuditContext) -> list[AuditFinding]:
    """COM-002: L1/SMEM Unified Spill Cliff + ptxas 13.3 `setmaxnreg` CFG-merge trap (#014)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("common", {})
    cliff_mult = float(cfg.get("spill_cliff_multiplier", 3.25))
    cliff_smem = int(cfg.get("spill_cliff_smem_bytes", 65536))
    cliff_regs = int(cfg.get("spill_cliff_regs", 64))
    density_thresh = float(cfg.get("spill_density_threshold", 0.03))
    high_density_thresh = float(cfg.get("spill_high_density_threshold", 0.10))
    min_spills = int(cfg.get("min_spill_ops", 4))
    setmaxnreg_min_spills = int(cfg.get("setmaxnreg_min_spills", 4))

    findings: list[AuditFinding] = []
    all_spills = [ins.idx for ins in k.insns if ins.base_op in ("LDL", "STL")]

    # (a) Detect ptxas 13.3 setmaxnreg + BAR.SYNC CFG-merge spill trap (#014)
    setmax_idxs = [ins.idx for ins in k.insns if ins.base_op in ("USETMAXREG", "SETMAXREG")]
    bar_sync_idxs = [
        ins.idx for ins in k.insns if ins.base_op == "BAR" and (not ins.modifiers or ins.has_modifier("SYNC"))
    ]
    if setmax_idxs and bar_sync_idxs:
        first_smr = setmax_idxs[0]
        bars_after = [b for b in bar_sync_idxs if b >= first_smr]
        if bars_after:
            first_bar_after = bars_after[0]
            # Only fire CRITICAL when spills occur inside a loop or after the post-USETMAXREG
            # BAR.SYNC AND include active write-spills (STL) in that post-merge/loop region
            # (avoid false CRITICAL on prologue-only STLs + read-only constant LDLs).
            spills_after = [
                s
                for s in all_spills
                if s > first_bar_after or (s > first_smr and k.loop_of(s) is not None)
            ]
            stls_after = [s for s in spills_after if k.insns[s].base_op.upper() == "STL"]
            if len(spills_after) >= setmaxnreg_min_spills and stls_after:
                findings.append(
                    AuditFinding(
                        rule_id="COM-002",
                        severity="critical",
                        arch=ctx.arch,
                        kernel=k.name,
                        window=(first_smr, spills_after[-1] + 1),
                        insn_indices=setmax_idxs + bars_after[:2] + spills_after,
                        title="ptxas 13.3 setmaxnreg CFG-Merge Spill Trap",
                        detail=(
                            f"Detected USETMAXREG ({len(setmax_idxs)} site(s)) + BAR.SYNC "
                            f"followed by {len(spills_after)} post-merge/in-loop LDL/STL spill "
                            f"instruction(s) ({len(stls_after)} STL write-spill(s); "
                            "ptxas 13.3 setmaxnreg CFG-merge register-limit collapse, Note #014)."
                        ),
                        estimated_impact=f"{cliff_mult:.2f}x spill latency cliff",
                        recommended_pass="rewrite:reg-rescue",
                        metadata={
                            "kind": "setmaxnreg_cfg_merge_trap",
                            "usetmaxreg_indices": setmax_idxs,
                            "bar_sync_indices": bars_after,
                            "spill_count": len(spills_after),
                            "stl_count": len(stls_after),
                            "shared_bytes": k.shared_bytes,
                            "regcount": k.regcount,
                        },
                    )
                )

    # (b) L1/SMEM Unified Spill Cliff in hot loops (or whole kernel if no loops)
    regcount = k.regcount or 0
    in_cliff_zone = k.shared_bytes >= cliff_smem and regcount > cliff_regs

    spans: list[tuple[tuple[int, int] | None, list[int]]] = []
    if k.loops:
        for lp in k.loops:
            spans.append(((lp.start, lp.end), list(lp.body_insns)))
    else:
        spans.append((None, list(range(len(k.insns)))))

    for win, idxs in spans:
        loop_spills = [i for i in idxs if k.insns[i].base_op in ("LDL", "STL")]
        if len(loop_spills) < min_spills:
            continue
        density = len(loop_spills) / max(1, len(idxs))
        triggered = (
            in_cliff_zone
            or (k.shared_bytes >= cliff_smem and density >= density_thresh)
            or density >= high_density_thresh
        )
        if not triggered:
            continue
        severity = "critical" if in_cliff_zone else "high"
        ldl_count = sum(1 for i in loop_spills if k.insns[i].base_op.upper() == "LDL")
        stl_count = sum(1 for i in loop_spills if k.insns[i].base_op.upper() == "STL")
        is_b300 = canonical_arch(ctx.arch) in SM103A_FAMILY
        stl_wall = float(cfg.get("stl_l2_wall_tb_s", 8.71 if is_b300 else 4.11))
        carve_cliff_kb = int(cfg.get("l1d_carveout_spill_cliff_kb", 24))
        arch_spill_note = (
            f"B300: {carve_cliff_kb} KiB/SM carveout cliff (28.9x @ 227 KiB; MaxL1 holds to 195 KiB, "
            f"Default [98..113] KiB trap), STL L2 write-through wall {stl_wall:.2f} TB/s "
            "(9.12x pJ_dyn vs LDL, STG.128 > STL.128; true k*: HBM3e>16, HMMA=3, FFMA=0..1, serFFMA=4)"
            if is_b300
            else f"SM120: {carve_cliff_kb} KiB/SM carveout cliff (26.1x @ 99 KiB; MaxL1 holds to 63 KiB, "
            f"Default >=8 KiB trap), STL L2 write-through wall {stl_wall:.2f} TB/s "
            "(11.15x STL/LDL energy, STG.128 > STL.128; true k*: LDG>=12, HMMA=1, FFMA=0)"
        )
        findings.append(
            AuditFinding(
                rule_id="COM-002",
                severity=severity,
                arch=ctx.arch,
                kernel=k.name,
                window=win,
                insn_indices=loop_spills,
                title="L1/SMEM Unified Spill Cliff",
                detail=(
                    f"{len(loop_spills)} local spills (LDL={ldl_count}, STL={stl_count}) in {len(idxs)}-op region "
                    f"(density={density:.1%}, shared={k.shared_bytes // 1024} KB, "
                    f"regcount={k.regcount}); unified L1/SMEM eviction triggers "
                    f"{cliff_mult:.2f}x spill latency cliff. {arch_spill_note} (Note #014, RD10/RD11)."
                ),
                estimated_impact=f"2-{cliff_mult:.2f}x spill latency + {stl_wall:.2f} TB/s STL L2 write-through wall",
                recommended_pass="rewrite:reg-rescue",
                metadata={
                    "kind": "unified_l1_smem_spill_cliff",
                    "spill_count": len(loop_spills),
                    "ldl_count": ldl_count,
                    "stl_count": stl_count,
                    "region_insns": len(idxs),
                    "spill_density": round(density, 4),
                    "shared_bytes": k.shared_bytes,
                    "regcount": k.regcount,
                    "in_cliff_zone": in_cliff_zone,
                    "cliff_multiplier": cliff_mult,
                    "stl_l2_wall_tb_s": stl_wall,
                    "l1d_carveout_spill_cliff_kb": carve_cliff_kb,
                },
            )
        )

    return findings


def _build_dep_lookup(
    dep_table: dict[str, Any] | None,
    common_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Index `dep_latency_*.json` into fast O(1) lookup structures."""
    defaults = {
        "data": int(common_cfg.get("default_alu_floor", 4)),
        "guard": int(common_cfg.get("default_guard_floor", 13)),
        "uguard": int(common_cfg.get("default_uguard_floor", 10)),
        "pred_operand": int(common_cfg.get("default_pred_operand_floor", 4)),
        "uniform": int(common_cfg.get("default_uniform_floor", 6)),
    }
    mov_pipe_flip: dict[str, int] = {}
    if "mov_to_ffma_floor" in common_cfg:
        mv_ffma = int(common_cfg["mov_to_ffma_floor"])
        mov_pipe_flip["FFMA"] = mv_ffma
        mov_pipe_flip["FFMA2"] = mv_ffma
    if "mov_to_iadd3_floor" in common_cfg:
        mov_pipe_flip["IADD3"] = int(common_cfg["mov_to_iadd3_floor"])

    var_lat = set(_DEFAULT_VAR_LAT_OPS)
    pair_role: dict[tuple[str, str, str], int] = {}
    pair_data: dict[tuple[str, str], int] = {}
    resource_group: dict[str, tuple[str, int]] = {}
    producer_form_floors: list[dict[str, Any]] = []

    if dep_table:
        tdef = dep_table.get("defaults", {})
        for key in ("data", "guard", "uguard", "pred_operand", "uniform"):
            if key in tdef:
                defaults[key] = int(tdef[key])
        for op in dep_table.get("variable_latency", ()):
            var_lat.add(str(op).upper())
        for cell in dep_table.get("cells", ()):
            p = str(cell.get("producer", "")).upper()
            c = str(cell.get("consumer", "")).upper()
            r = str(cell.get("role", ""))
            lat = int(cell.get("L", defaults["data"]))
            pair_role[(p, c, r)] = max(pair_role.get((p, c, r), 0), lat)
            if r not in ("g", "gc", "ug", "p"):
                pair_data[(p, c)] = max(pair_data.get((p, c), 0), lat)
        for res in dep_table.get("resources", ()):
            rname = str(res.get("name", ""))
            spacing = int(res.get("spacing", 1))
            sby = res.get("spacing_by_first", {})
            for m in res.get("members", ()):
                mu = str(m).upper()
                sp = int(sby.get(m, spacing))
                resource_group[mu] = (rname, sp)
        for pf in dep_table.get("producer_forms", ()):
            producer_form_floors.append(pf)

    return {
        "defaults": defaults,
        "mov_pipe_flip": mov_pipe_flip,
        "var_lat": var_lat,
        "pair_role": pair_role,
        "pair_data": pair_data,
        "resource_group": resource_group,
        "producer_forms": producer_form_floors,
    }


def _lookup_floor(
    dep_idx: dict[str, Any],
    prod: SassInsn,
    cons: SassInsn,
    dep_kind: str,
) -> int:
    """Resolve minimum silicon latency floor for ``prod -> cons``."""
    defaults = dep_idx["defaults"]
    p = prod.base_op.upper()
    c = cons.base_op.upper()

    # Check producer_forms overrides (e.g. 64-bit CS2R -> L=6, UIMAD.WIDE -> L=7)
    pf_floor: int | None = None
    for pf in dep_idx["producer_forms"]:
        if str(pf.get("producer", "")).upper() == p:
            with_mods = pf.get("with", ())
            without = pf.get("without", ())
            if all(prod.has_modifier(w.lstrip(".")) for w in with_mods) and not any(
                prod.has_modifier(w.lstrip(".")) for w in without
            ):
                exc_list = pf.get("except", ())
                if not any(str(e.get("consumer", "")).upper() == c for e in exc_list):
                    pf_floor = max(pf_floor or 0, int(pf.get("L", defaults["data"])))

    if dep_kind == "guard":
        return dep_idx["pair_role"].get(
            (p, c, "g"),
            dep_idx["pair_role"].get((p, c, "gc"), defaults["guard"]),
        )
    if dep_kind == "uguard":
        floor = dep_idx["pair_role"].get(
            (p, c, "ug"),
            dep_idx["pair_role"].get(
                (p, c, "g"),
                dep_idx["pair_role"].get((p, c, "gc"), defaults["uguard"]),
            ),
        )
        # On Blackwell sm_103a, UISETP/UFSETP/UPLOP3 -> @UPx SYNCS requires 11c guard floor
        if c == "SYNCS" and p in ("UISETP", "UFSETP", "UPLOP3"):
            floor = max(floor, 11)
        return floor
    if dep_kind == "upred":
        if c in _BRANCH_COND_OPS:
            return dep_idx["pair_role"].get(
                (p, c, "gc"),
                dep_idx["pair_role"].get(
                    (p, c, "ug"),
                    dep_idx["pair_role"].get((p, c, "g"), defaults["uguard"]),
                ),
            )
        if c == "SYNCS" and p in ("UISETP", "UFSETP", "UPLOP3"):
            return max(dep_idx["pair_role"].get((p, c, "p"), defaults["uguard"]), 11)
        floor = dep_idx["pair_role"].get((p, c, "p"), defaults["pred_operand"])
        if c in _STAGE0_UNIFORM_CONSUMER_OPS:
            floor = max(floor, 9)
        return floor
    if dep_kind == "pred":
        if c in _BRANCH_COND_OPS:
            return dep_idx["pair_role"].get(
                (p, c, "gc"),
                dep_idx["pair_role"].get((p, c, "g"), defaults["guard"]),
            )
        return dep_idx["pair_role"].get((p, c, "p"), defaults["pred_operand"])
    if dep_kind == "uniform":
        table_vals = [
            dep_idx["pair_role"][(p, c, role)]
            for role in ("u0", "u1", "u2", "u3", "u4", "u5")
            if (p, c, role) in dep_idx["pair_role"]
        ]
        if table_vals:
            floor = max(table_vals)
        elif p == "UMOV" and c == "UMOV":
            floor = 1
        else:
            floor = dep_idx["pair_data"].get((p, c), defaults["uniform"])
        # Enforce Blackwell Stage-0 uniform consumer floor (9c general uniform / 13c R2UR)
        if c in _STAGE0_UNIFORM_CONSUMER_OPS:
            stage0_floor = 13 if p == "R2UR" else 9
            floor = max(floor, stage0_floor)
        if pf_floor is not None:
            floor = max(floor, pf_floor)
        return floor

    # RD7 #024 + RD8 Front T binding W=32 floor: Explicit MOV pipe-placement floor
    # (B300: MOV->FFMA=5c, MOV->IADD3=4c; SM120: MOV->FFMA=5c @ W=32, MOV->IADD3=5c)
    if p == "MOV" and c in dep_idx.get("mov_pipe_flip", {}):
        floor = int(dep_idx["mov_pipe_flip"][c])
        return max(floor, pf_floor) if pf_floor is not None else floor

    # Standard GPR data dependency
    if (p, c) in dep_idx["pair_data"]:
        floor = dep_idx["pair_data"][(p, c)]
    else:
        floor = defaults["data"]
    return max(floor, pf_floor) if pf_floor is not None else floor


def _dep_kind_between(prod: SassInsn, cons: SassInsn) -> str | None:
    """Return dependency kind if ``cons`` reads any register/predicate defined by ``prod``."""
    p_preds = set(prod.dst_preds())
    if p_preds:
        gp = cons.guard_pred()
        if gp and gp[0].startswith("P") and gp[0] != "PT" and int(gp[0][1:]) in p_preds:
            return "guard"
        if p_preds & set(cons.src_preds()):
            return "pred"

    p_upreds = set(prod.dst_upreds())
    if p_upreds:
        gp = cons.guard_pred()
        if gp and gp[0].startswith("UP") and gp[0] != "UPT" and int(gp[0][2:]) in p_upreds:
            return "uguard"
        if p_upreds & set(cons.src_upreds()):
            return "upred"

    p_gprs = set(prod.dst_gprs())
    if p_gprs and (p_gprs & set(cons.src_gprs())):
        return "data"

    p_ugprs = set(prod.dst_ugprs())
    if p_ugprs and (p_ugprs & set(cons.src_ugprs())):
        return "uniform"

    return None


def rule_com_003_overstalled_alu(ctx: AuditContext) -> list[AuditFinding]:
    """COM-003: Over-stalled ALU / Guard vs Silicon Floor & `MOV` Pipe-Flip RAW Floor (`#024`)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("common", {})
    excess_threshold = int(cfg.get("overstall_excess_threshold", 4))
    dep_idx = _build_dep_lookup(ctx.dep_table, cfg)
    var_lat = dep_idx["var_lat"]
    res_grp = dep_idx["resource_group"]
    mov_flip = dep_idx.get("mov_pipe_flip", {})

    findings: list[AuditFinding] = []

    # (a) RD7 #024 + RD8 W=32: MOV pipe-placement RAW under-stall hazard
    #     B300:  MOV -> FFMA/FFMA2 requires >= 5c (INT32 pipe), MOV -> IADD3 >= 4c
    #     SM120: MOV -> IADD3 requires >= 5c, MOV -> FFMA/FFMA2 >= 5c (binding W=32 floor)
    if mov_flip:
        mov_hazards: list[dict[str, Any]] = []
        mov_indices: list[int] = []
        for blk in k.blocks:
            for i in range(blk.start, blk.end):
                ins = k.insns[i]
                if ins.ctrl is None or ins.base_op.upper() != "MOV":
                    continue
                if ins.guard == "@!PT":
                    continue
                p_gprs = set(ins.dst_gprs())
                if not p_gprs:
                    continue
                acc_hw = 0
                for j in range(i + 1, min(blk.end, i + 7)):
                    prev_ins = k.insns[j - 1]
                    acc_hw += prev_ins.ctrl.hw_stall() if prev_ins.ctrl else 1
                    cons = k.insns[j]
                    if cons.guard == "@!PT":
                        continue
                    dk = _dep_kind_between(ins, cons)
                    if dk == "data":
                        c_op = cons.base_op.upper()
                        if c_op in mov_flip:
                            req = int(mov_flip[c_op])
                            if acc_hw < req:
                                mov_hazards.append({
                                    "producer_idx": i,
                                    "consumer_idx": j,
                                    "producer_op": ins.opcode_full,
                                    "consumer_op": cons.opcode_full,
                                    "have_cycles": acc_hw,
                                    "required_cycles": req,
                                })
                                mov_indices.extend([i, j])
                        break
                    # Stop if MOV dst is unconditionally overwritten before read
                    cons_guard = cons.guard_pred()
                    is_uncond = cons_guard is None or cons_guard[0] in ("PT", "UPT")
                    if is_uncond and p_gprs <= set(cons.dst_gprs()):
                        break

        if mov_hazards:
            m_idxs = sorted(set(mov_indices))
            findings.append(
                AuditFinding(
                    rule_id="COM-003",
                    severity="critical",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=(m_idxs[0], m_idxs[-1] + 1),
                    insn_indices=m_idxs,
                    title="MOV Pipe-Flip RAW Latency Floor Violation",
                    detail=(
                        f"{len(mov_hazards)} MOV -> consumer RAW edge(s) violate {ctx.arch}'s "
                        f"MOV pipe-placement latency floor "
                        f"(MOV->FFMA={mov_flip.get('FFMA', 4)}c, MOV->IADD3={mov_flip.get('IADD3', 4)}c; "
                        "MOV runs on INT32 pipe on B300 vs FP32 pipe on SM120, Note #024)."
                    ),
                    estimated_impact="Correctness / silent stale RAW read",
                    recommended_pass="tune",
                    metadata={
                        "kind": "mov_pipe_flip_raw_hazard",
                        "hazard_count": len(mov_hazards),
                        "hazards": mov_hazards[:32],
                        "mov_to_ffma_floor": mov_flip.get("FFMA"),
                        "mov_to_iadd3_floor": mov_flip.get("IADD3"),
                    },
                )
            )

    # (a.5) RD10 Y-B300-3a: B300 CREDUX over-stall check (exact silicon latency 8c UR / 10c R;
    #       ptxas 13.3 S13 over-stalls +3c..+5c)
    if canonical_arch(ctx.arch) in SM103A_FAMILY:
        credux_ur_floor = int(cfg.get("credux_ur_floor", 8))
        credux_r_floor = int(cfg.get("credux_r_floor", 10))
        credux_overstalls: list[dict[str, Any]] = []
        credux_idxs: list[int] = []
        for blk in k.blocks:
            for i in range(blk.start, blk.end):
                ins = k.insns[i]
                if ins.ctrl is None or ins.guard == "@!PT" or ins.base_op.upper() != "CREDUX":
                    continue
                if ins.ctrl.stall <= credux_ur_floor:
                    continue
                dst_u = set(ins.dst_ugprs())
                dst_r = set(ins.dst_gprs())
                if not (dst_u or dst_r):
                    continue
                acc_st = 0
                for j in range(i + 1, min(blk.end, i + 7)):
                    prev_ins = k.insns[j - 1]
                    acc_st += prev_ins.ctrl.stall if prev_ins.ctrl is not None else 1
                    cons = k.insns[j]
                    if cons.guard == "@!PT":
                        continue
                    reads_u = bool(dst_u & set(cons.src_ugprs()))
                    reads_r = bool(dst_r & set(cons.src_gprs()))
                    if reads_u or reads_r:
                        floor_c = credux_ur_floor if reads_u else credux_r_floor
                        if acc_st > floor_c and ins.ctrl.stall > floor_c:
                            credux_overstalls.append({
                                "producer_idx": i,
                                "consumer_idx": j,
                                "dst_kind": "UR" if reads_u else "R",
                                "have_cycles": acc_st,
                                "stall": ins.ctrl.stall,
                                "silicon_floor": floor_c,
                                "excess": acc_st - floor_c,
                            })
                            credux_idxs.append(i)
                        break
        if credux_overstalls:
            tot_c_ex = sum(int(x["excess"]) for x in credux_overstalls)
            findings.append(
                AuditFinding(
                    rule_id="COM-003",
                    severity="medium",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=(credux_idxs[0], credux_idxs[-1] + 1),
                    insn_indices=sorted(set(credux_idxs)),
                    title="B300 CREDUX Over-Stalled Above Exact 8c UR / 10c R Silicon Floor",
                    detail=(
                        f"{len(credux_overstalls)} CREDUX instruction(s) over-stall by +{tot_c_ex}c "
                        f"above B300's certified {credux_ur_floor}c UR / {credux_r_floor}c R silicon "
                        "floor (ptxas 13.3 S13 wastes +3..+5c; 0.491 wops/cy, zero Q_hw=4 knee, "
                        "8.13x pJ_dyn / 6.66x pJ_tot vs SHFL_FMAX5, RD10 Y-B300-3a)."
                    ),
                    estimated_impact="-3..-5 cycles per CREDUX reduction",
                    recommended_pass="tune",
                    metadata={
                        "kind": "credux_overstall",
                        "total_excess_cycles": tot_c_ex,
                        "sites": credux_overstalls[:32],
                    },
                )
            )

    spans: list[tuple[tuple[int, int] | None, set[int]]] = []
    if k.loops:
        for lp in k.loops:
            spans.append(((lp.start, lp.end), set(lp.body_insns)))
    else:
        spans.append((None, set(range(k.tail))))

    for win, span_set in spans:
        total_excess = 0
        overstalled_sites: list[dict[str, Any]] = []
        offending_indices: list[int] = []

        for blk in k.blocks:
            blk_idxs = [i for i in range(blk.start, blk.end) if i in span_set]
            if not blk_idxs:
                continue
            for pos, i in enumerate(blk_idxs):
                ins = k.insns[i]
                if ins.ctrl is None:
                    continue
                op = ins.base_op.upper()
                if op in var_lat or ins.ctrl.write_bar is not None or ins.ctrl.read_bar is not None:
                    continue
                if ins.ctrl.stall <= 1:
                    continue

                # Determine minimum resource spacing with immediately next op
                min_res_stall = 1
                if pos + 1 < len(blk_idxs):
                    nxt = k.insns[blk_idxs[pos + 1]]
                    rg_cur = res_grp.get(op)
                    rg_nxt = res_grp.get(nxt.base_op.upper())
                    if rg_cur and rg_nxt and rg_cur[0] == rg_nxt[0]:
                        min_res_stall = max(min_res_stall, rg_cur[1])

                # Look ahead within the same basic block for nearest RAW consumer
                found_consumer = False
                excess_i = 0
                matched_floor = min_res_stall
                have_cy = ins.ctrl.stall

                lookahead_limit = min(len(blk_idxs), pos + 7)
                acc_cycles = 0
                for pos2 in range(pos + 1, lookahead_limit):
                    prev_ins = k.insns[blk_idxs[pos2 - 1]]
                    acc_cycles += prev_ins.ctrl.stall if prev_ins.ctrl else 1
                    cons = k.insns[blk_idxs[pos2]]
                    dk = _dep_kind_between(ins, cons)
                    if dk is not None:
                        found_consumer = True
                        floor_l = max(min_res_stall, _lookup_floor(dep_idx, ins, cons, dk))
                        matched_floor = floor_l
                        have_cy = acc_cycles
                        if acc_cycles > floor_l:
                            excess_i = min(acc_cycles - floor_l, max(0, ins.ctrl.stall - min_res_stall))
                        break

                if not found_consumer:
                    # Also check successor block entry (avoid FP on cross-block loop-carried defs)
                    cross_block_consumed = False
                    for sbid in blk.succ:
                        if 0 <= sbid < len(k.blocks):
                            sblk = k.blocks[sbid]
                            for si in range(sblk.start, min(sblk.end, sblk.start + 3)):
                                if _dep_kind_between(ins, k.insns[si]) is not None:
                                    cross_block_consumed = True
                                    break
                        if cross_block_consumed:
                            break
                    if not cross_block_consumed:
                        # Independent instruction with excessive stall
                        # Allow S02 on Y=1 (hw_stall=2 anyway) without flagging noise
                        free_floor = max(min_res_stall, 2 if ins.ctrl.yield_flag else 1)
                        if ins.ctrl.stall > free_floor:
                            excess_i = ins.ctrl.stall - free_floor
                            matched_floor = free_floor
                            have_cy = ins.ctrl.stall

                if excess_i > 0:
                    total_excess += excess_i
                    offending_indices.append(i)
                    overstalled_sites.append({
                        "idx": i,
                        "opcode": ins.opcode_full,
                        "have": have_cy,
                        "floor": matched_floor,
                        "excess": excess_i,
                    })

        if total_excess >= excess_threshold:
            severity = "high" if total_excess >= 16 else "medium"
            findings.append(
                AuditFinding(
                    rule_id="COM-003",
                    severity=severity,
                    arch=ctx.arch,
                    kernel=k.name,
                    window=win,
                    insn_indices=offending_indices,
                    title="Over-stalled ALU / Guard vs Silicon Floor",
                    detail=(
                        f"Found {len(offending_indices)} over-stalled instruction(s) totaling "
                        f"+{total_excess} excess stall cycle(s) above {ctx.arch} silicon floors."
                    ),
                    estimated_impact="3-20% IPC",
                    recommended_pass="tune",
                    metadata={
                        "kind": "overstalled_alu",
                        "total_excess_cycles": total_excess,
                        "site_count": len(offending_indices),
                        "sites": overstalled_sites[:32],
                        "used_dep_table": ctx.dep_table is not None,
                    },
                )
            )

    return findings


# ---------------------------------------------------------------------------
# RD7 #024: 6-Entry (3 slots x 2 banks) Universal Zero-Write-Snoop RFC Model
# ---------------------------------------------------------------------------


@dataclass
class _RFCEntry:
    """Single slot in Blackwell's 6-entry ``(slot in {0,1,2} x bank in {0,1})`` RFC."""

    reg: int
    cached_at: int
    dirty_by: int | None = None
    dirty_op: str = ""
    dirty_var_lat: bool = False
    dirty_write_bar: int | None = None
    dirty_bar_waited: bool = False
    self_overwrite: bool = False


def _direct_non_rz_gpr_token(tok: str) -> int | None:
    s = tok.strip()
    if s.startswith(("[", "desc[", "c[", "tmem[", "UR", "-UR", "|UR", "RZ", "-RZ")):
        return None
    if s.lstrip("+-|!~").startswith("RZ"):
        return None
    m = _DIRECT_GPR_RE.match(s)
    if not m:
        return None
    r = int(m.group(1))
    return None if r >= 255 else r


def _is_pred_token(tok: str) -> bool:
    s = tok.strip().lstrip("!")
    return bool(re.match(r"^(?:U?P(?:[0-6]|T))\b", s))


def extract_rfc_src_slots(ins: SassInsn) -> list[tuple[int, int, bool]]:
    """Map source GPR operands of ``ins`` onto Blackwell's 3 hardware RF read slots ``(0, 1, 2)``.

    Returns ``[(slot, gpr_num, is_reuse), ...]``.
    - Unary 1-source ops (``MOV``, ``MUFU``, ``I2F``, ``F2I``, ``F2F``, ``FLO``, ``POPC``, ``IABS``)
      encode their single source GPR in hardware slot 1 (``bits[39:32]``).
    - Memory loads encode address GPR(s) in slot 0; memory stores encode address in slot 0 and
      store value in slot 1.
    - 2/3-source ALU/FMA/IMAD/FFMA2 ops map operands sequentially to slots 0, 1, 2.
    """
    if ins.guard == "@!PT" or not ins.operands:
        return []

    op_up = ins.base_op.upper()
    out: list[tuple[int, int, bool]] = []

    if op_up in _MEM_LOAD_SLOT_OPS:
        for op in ins.operands[1:]:
            if op.strip().lower().startswith(("c[", "tmem[")):
                continue
            m = _BRACKET_GPR_RE.search(op)
            if m:
                r = int(m.group(1))
                if r < 255:
                    out.append((0, r, False))
                    if ".64" in op and r + 1 < 255:
                        out.append((0, r + 1, False))
                break
        return out

    if op_up in _MEM_STORE_SLOT_OPS:
        # Store syntax: ST* [addr], Rval
        addr_tok = ins.operands[0]
        m = _BRACKET_GPR_RE.search(addr_tok)
        if m:
            r = int(m.group(1))
            if r < 255:
                out.append((0, r, False))
                if ".64" in addr_tok and r + 1 < 255:
                    out.append((0, r + 1, False))
        if len(ins.operands) >= 2:
            val_tok = ins.operands[1]
            rv = _direct_non_rz_gpr_token(val_tok)
            if rv is not None:
                is_reuse = bool(_REUSE_TOKEN_RE.search(val_tok))
                width = 4 if ins.has_modifier("128") else (2 if ins.has_modifier("64") else 1)
                for off in range(width):
                    if rv + off < 255:
                        out.append((1, rv + off, is_reuse))
        return out

    if op_up in _UNARY_SLOT1_OPS:
        if len(ins.operands) >= 2:
            tok = ins.operands[1]
            r = _direct_non_rz_gpr_token(tok)
            if r is not None:
                is_reuse = bool(_REUSE_TOKEN_RE.search(tok))
                out.append((1, r, is_reuse))
                if (".64" in tok or ins.has_modifier("64")) and r + 1 < 255:
                    out.append((1, r + 1, is_reuse))
        return out

    # Determine starting operand index for source slot 0
    if op_up in _NO_DST_SLOT_OPS:
        src_start = 0
    elif op_up == "IADD3":
        src_start = 1
        while src_start < len(ins.operands) and _is_pred_token(ins.operands[src_start]):
            src_start += 1
    elif op_up == "IMAD":
        src_start = 2 if (len(ins.operands) >= 2 and _is_pred_token(ins.operands[1])) else 1
    elif op_up == "LOP3":
        src_start = 2 if (len(ins.operands) >= 2 and _is_pred_token(ins.operands[0])) else 1
    elif op_up in ("SHFL", "ATOM", "ATOMG", "ATOMS", "MATCH"):
        src_start = 2 if (len(ins.operands) >= 2 and _is_pred_token(ins.operands[0])) else 1
    elif op_up in ("ISETP", "FSETP", "DSETP", "HSETP2"):
        src_start = 0
        while src_start < min(2, len(ins.operands)) and _is_pred_token(ins.operands[src_start]):
            src_start += 1
    elif op_up == "LDTM" and ins.has_modifier("STAT"):
        src_start = 2
    else:
        src_start = 1

    is_wide_imad = op_up == "IMAD" and ins.has_modifier("WIDE")
    slot_pos = 0
    for op_idx in range(src_start, len(ins.operands)):
        if slot_pos >= 3:
            break
        tok = ins.operands[op_idx].strip()
        r = _direct_non_rz_gpr_token(tok)
        if r is not None:
            is_reuse = bool(_REUSE_TOKEN_RE.search(tok))
            tok_up = tok.upper()
            is_pair = (
                ".64" in tok
                or ".F32X2" in tok_up
                or (
                    op_up in ("FFMA2", "FMUL2", "FADD2")
                    and not (".F32" in tok_up and ".F32X2" not in tok_up)
                )
                or (is_wide_imad and slot_pos == 2)
            )
            out.append((slot_pos, r, is_reuse))
            if is_pair and r + 1 < 255:
                out.append((slot_pos, r + 1, is_reuse))
        slot_pos += 1

    return out


def _apply_insn_override(
    ins: SassInsn,
    overrides: dict[int, tuple[ControlWord | None, tuple[str, ...]]] | None,
) -> SassInsn:
    if not overrides or ins.idx not in overrides:
        return ins
    new_ctrl, new_ops = overrides[ins.idx]
    reuse_ops = tuple(op for op in new_ops if _REUSE_TOKEN_RE.search(op))
    return replace(
        ins,
        ctrl=new_ctrl,
        operands=new_ops,
        has_reuse=bool(reuse_ops),
        reuse_operands=reuse_ops,
    )


def analyze_rfc_zero_write_snoop(
    kernel: KernelIR,
    *,
    bypass_close_cycles: int = 6,
    overrides: dict[int, tuple[ControlWord | None, tuple[str, ...]]] | None = None,
    only_block_ids: set[int] | None = None,
    include_pred_d8: bool = False,
) -> list[dict[str, Any]]:
    """Per-basic-block 6-entry ``(slot in {0,1,2} x bank in {0,1})`` zero-write-snoop RFC verifier.

    Models Note #024 + RD8 Front U C1-C4 certified Blackwell RFC silicon behavior across ALL pipes:
    - ``.reuse`` with ``Y=1`` (``hi[45]=1``) caches ``(slot, r%2) -> (r, insn_idx, dirty_by=None)``.
    - ANY instruction writing ``r`` marks matching RFC entries ``dirty_by`` (ZERO write-snooping,
      including self-overwrite ``FFMA R16, R16.reuse, ...``).
    - A subsequent read of ``r' != r`` with ``r'%2 == r%2`` on the same ``slot`` evicts ``(slot, bank)``;
      a non-reuse read of ``r`` on ``slot`` clears the valid bit after reading.
    - ANY ``Y=0`` (``hi[45]=0``) instruction unconditionally flushes ALL 6 RFC entries (even at ``W=1``
      and even on predicated-off ``@!P`` / ``@!PT`` instructions).
    - Predicated RFC state machine (RD8 Front U C1-C4, ``SM120 == B300``):
      ``0/32`` active lanes (``@!P``) do NOT allocate ``.reuse`` and evict their own ``(slot, bank)``
      even when carrying ``.reuse`` (``rt_d8_off_reuse = 0/32``); ``>= 1/32`` active lanes allocate
      all 32 lanes and still poison active lanes even at ``W=32`` via GTO stickiness across ``:Y:S01``.
      When ``include_pred_d8=True``, emits ``d8_predicated_reuse_eviction`` warnings for conditionally
      predicated ``@P``/``@!P`` instructions carrying ``.reuse``.
    - Reading a ``dirty`` entry at ``elapsed >= bypass_close_cycles`` (``S >= 6``) or after a
      variable-latency write/barrier, or self-overwriting ``.reuse``, emits a critical soundness hazard.
    """
    if not kernel.insns:
        return []

    eff_cache: dict[int, SassInsn] = {}

    def get_eff(idx: int) -> SassInsn:
        if not overrides or idx not in overrides:
            return kernel.insns[idx]
        cached = eff_cache.get(idx)
        if cached is None:
            cached = _apply_insn_override(kernel.insns[idx], overrides)
            eff_cache[idx] = cached
        return cached

    hazards: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, int, int, int, int]] = set()

    def record(item: dict[str, Any]) -> None:
        key = (
            str(item["kind"]),
            int(item["cached_at"]),
            int(item["dirty_by"]),
            int(item["consumer_idx"]),
            int(item["slot"]),
            int(item["reg_num"]),
        )
        if key not in seen_keys:
            seen_keys.add(key)
            hazards.append(item)

    if kernel.blocks:
        if only_block_ids is not None:
            blk_ranges = [
                (blk.start, blk.end, blk.succ)
                for blk in kernel.blocks
                if blk.id in only_block_ids
            ]
        else:
            blk_ranges = [(blk.start, blk.end, blk.succ) for blk in kernel.blocks]
    else:
        blk_ranges = [(0, len(kernel.insns), ())]
    blk_by_id = {blk.id: blk for blk in kernel.blocks}

    def step_insn(
        ins: SassInsn,
        rfc: dict[tuple[int, int], _RFCEntry],
        cur_cy: int,
        dirty_start_cy: dict[int, int],
        *,
        allow_populate: bool = True,
    ) -> int:
        i = ins.idx
        hw_st = ins.ctrl.hw_stall() if ins.ctrl is not None else 1

        # @!PT never executes its body, though warp-level Y=0 still flushes RFC
        if ins.guard == "@!PT":
            if ins.ctrl is not None and not ins.ctrl.yield_flag:
                rfc.clear()
            return cur_cy + hw_st

        # Track scoreboard waits satisfying variable-latency dirty writers
        if ins.ctrl is not None and ins.ctrl.wait_mask:
            wm = ins.ctrl.wait_mask
            for ent in rfc.values():
                if ent.dirty_by is not None and ent.dirty_write_bar is not None:
                    if wm & (1 << ent.dirty_write_bar):
                        ent.dirty_bar_waited = True

        gp = ins.guard_pred()
        is_cond_guard = gp is not None and gp[0] not in ("PT", "UPT")
        has_y1 = ins.ctrl is None or ins.ctrl.yield_flag

        src_slots = extract_rfc_src_slots(ins)
        dst_set = set(ins.dst_gprs())

        # Step A: Source reads (check dirty RFC hits, non-reuse clear, and read-evictions)
        for slot, reg, is_reuse in src_slots:
            key = (slot, reg % 2)
            ent = rfc.get(key)
            if ent is not None:
                if ent.reg == reg:
                    if ent.dirty_by is not None:
                        elapsed = cur_cy - dirty_start_cy.get(ent.dirty_by, cur_cy)
                        bypass_closed = (
                            elapsed >= bypass_close_cycles
                            or ent.dirty_bar_waited
                            or (ent.dirty_var_lat and (elapsed >= 2 or ins.ctrl is None))
                            or ent.self_overwrite
                            or ins.ctrl is None
                        )
                        if bypass_closed:
                            record({
                                "kind": "dirty_rfc_hit",
                                "cached_at": ent.cached_at,
                                "dirty_by": ent.dirty_by,
                                "dirty_op": ent.dirty_op,
                                "consumer_idx": i,
                                "consumer_op": ins.opcode_full,
                                "reg": f"R{reg}",
                                "reg_num": reg,
                                "slot": slot,
                                "bank": reg % 2,
                                "cycles_since_dirty": elapsed,
                                "self_overwrite": ent.self_overwrite,
                            })
                    if not is_reuse and not is_cond_guard:
                        # Non-reuse read clears RFC valid bit (Note #024)
                        rfc.pop(key, None)
                else:
                    # Different reg on same (slot, bank) -> read-eviction!
                    if not is_cond_guard:
                        rfc.pop(key, None)

        # RD8 Front U C2 (rt_d8_off_reuse): conditionally predicated @P/@!P carrying .reuse
        # clears (slot, bank) without allocating whenever 0/32 lanes are active.
        if include_pred_d8 and allow_populate and is_cond_guard:
            for slot, reg, is_reuse in src_slots:
                if not is_reuse:
                    continue
                record({
                    "kind": "d8_predicated_reuse_eviction",
                    "cached_at": i,
                    "dirty_by": i,
                    "dirty_op": ins.opcode_full,
                    "consumer_idx": i,
                    "consumer_op": ins.opcode_full,
                    "guard": ins.guard,
                    "reg": f"R{reg}",
                    "reg_num": reg,
                    "slot": slot,
                    "bank": reg % 2,
                    "cycles_since_dirty": 0,
                    "self_overwrite": False,
                })

        # Populate RFC entries for .reuse operands when Y=1 (hi[45]=1)
        if allow_populate and has_y1:
            for slot, reg, is_reuse in src_slots:
                if not is_reuse:
                    continue
                key = (slot, reg % 2)
                if reg in dst_set:
                    # Self-overwriting .reuse (e.g. FFMA R16, R16.reuse, R21, R23)
                    dirty_start_cy[i] = cur_cy
                    record({
                        "kind": "self_overwrite_reuse",
                        "cached_at": i,
                        "dirty_by": i,
                        "dirty_op": ins.opcode_full,
                        "consumer_idx": i,
                        "consumer_op": ins.opcode_full,
                        "reg": f"R{reg}",
                        "reg_num": reg,
                        "slot": slot,
                        "bank": reg % 2,
                        "cycles_since_dirty": 0,
                        "self_overwrite": True,
                    })
                    rfc[key] = _RFCEntry(
                        reg=reg,
                        cached_at=i,
                        dirty_by=i,
                        dirty_op=ins.opcode_full,
                        dirty_var_lat=False,
                        dirty_write_bar=None,
                        dirty_bar_waited=False,
                        self_overwrite=True,
                    )
                else:
                    rfc[key] = _RFCEntry(reg=reg, cached_at=i, dirty_by=None)

        # Step B: Writes (ZERO write-snooping across ALL execution pipes!)
        if dst_set:
            is_vl = (
                ins.base_op.upper() in _DEFAULT_VAR_LAT_OPS
                or (ins.ctrl is not None and ins.ctrl.write_bar is not None)
            )
            wb = ins.ctrl.write_bar if ins.ctrl is not None else None
            for ent in rfc.values():
                if ent.reg in dst_set and not (ent.self_overwrite and ent.dirty_by == i):
                    dirty_start_cy[i] = cur_cy
                    ent.dirty_by = i
                    ent.dirty_op = ins.opcode_full
                    ent.dirty_var_lat = is_vl
                    ent.dirty_write_bar = wb
                    ent.dirty_bar_waited = False

        # Step C: hi[45]=0 (Y=0) unconditionally flushes ALL 6 RFC entries (even @ W=1)
        if ins.ctrl is not None and not ins.ctrl.yield_flag:
            rfc.clear()

        return cur_cy + hw_st

    for b_start, b_end, b_succ in blk_ranges:
        rfc: dict[tuple[int, int], _RFCEntry] = {}
        dirty_start_cy: dict[int, int] = {}
        cur_cy = 0
        for i in range(b_start, b_end):
            cur_cy = step_insn(get_eff(i), rfc, cur_cy, dirty_start_cy, allow_populate=True)

        # If a dirty RFC entry survived block exit (no Y=0 flush on terminator),
        # check immediate successor block(s) for dirty hits before eviction / Y=0 flush.
        dirty_survivors = {k_sb: replace(v) for k_sb, v in rfc.items() if v.dirty_by is not None}
        if dirty_survivors and b_succ:
            for sbid in b_succ:
                sblk = blk_by_id.get(sbid)
                if sblk is None:
                    continue
                s_rfc = {k_sb: replace(v) for k_sb, v in dirty_survivors.items()}
                s_dirty_cy = dict(dirty_start_cy)
                s_cy = cur_cy
                for si in range(sblk.start, sblk.end):
                    if not any(v.dirty_by is not None for v in s_rfc.values()):
                        break
                    s_cy = step_insn(
                        get_eff(si), s_rfc, s_cy, s_dirty_cy, allow_populate=False
                    )

    return hazards


def rule_com_004_reuse(ctx: AuditContext) -> list[AuditFinding]:
    """COM-004: Zero-Write-Snoop RFC Hazards (#024), Dead `.reuse` (`Y=0`) & Missing `.reuse` (#011)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("common", {})
    reuse_window = int(cfg.get("reuse_window_insns", 6))
    min_opps = int(cfg.get("reuse_min_opportunities", 3))
    bypass_close_cy = int(cfg.get("rfc_bypass_close_cycles", 6))

    findings: list[AuditFinding] = []

    # (0) P0 Soundness (RD7 #024) + RD8 Front U C2 predicated d8 .reuse eviction warning
    all_rfc = analyze_rfc_zero_write_snoop(
        k, bypass_close_cycles=bypass_close_cy, include_pred_d8=True
    )
    rfc_hazards = [h for h in all_rfc if h["kind"] != "d8_predicated_reuse_eviction"]
    pred_d8_warnings = [h for h in all_rfc if h["kind"] == "d8_predicated_reuse_eviction"]
    if rfc_hazards:
        hz_idxs = sorted({
            idx
            for h in rfc_hazards
            for idx in (int(h["cached_at"]), int(h["dirty_by"]), int(h["consumer_idx"]))
        })
        self_ovw_cnt = sum(1 for h in rfc_hazards if h["kind"] == "self_overwrite_reuse")
        dirty_hit_cnt = sum(1 for h in rfc_hazards if h["kind"] == "dirty_rfc_hit")
        sample = rfc_hazards[0]
        findings.append(
            AuditFinding(
                rule_id="COM-004",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(hz_idxs[0], hz_idxs[-1] + 1),
                insn_indices=hz_idxs,
                title="Universal Zero-Write-Snoop .reuse RFC Hazard (Stale Read)",
                detail=(
                    f"{len(rfc_hazards)} RFC coherency hazard(s) detected "
                    f"(dirty_hit={dirty_hit_cnt}, self_overwrite={self_ovw_cnt}; e.g. "
                    f"{sample['reg']} cached at insn {sample['cached_at']} slot {sample['slot']} "
                    f"bank {sample['bank']}, overwritten by {sample['dirty_op']} at insn "
                    f"{sample['dirty_by']}, read at insn {sample['consumer_idx']} after "
                    f"{sample['cycles_since_dirty']}c). Blackwell's 6-entry RFC has ZERO "
                    "write-snooping across all pipes at S>=6; flush via Y=0 (hi[45]=0), "
                    "read-evict (slot, R%2), or strip .reuse (Note #024)."
                ),
                estimated_impact="Correctness / silent stale-register corruption",
                recommended_pass="rewrite:reuse-inject",
                metadata={
                    "kind": "rfc_zero_write_snoop_hazard",
                    "hazard_count": len(rfc_hazards),
                    "dirty_hit_count": dirty_hit_cnt,
                    "self_overwrite_count": self_ovw_cnt,
                    "bypass_close_cycles": bypass_close_cy,
                    "hazards": rfc_hazards[:32],
                },
            )
        )

    if pred_d8_warnings:
        d8_idxs = sorted({int(w["cached_at"]) for w in pred_d8_warnings})
        sample_d8 = pred_d8_warnings[0]
        findings.append(
            AuditFinding(
                rule_id="COM-004",
                severity="medium",
                arch=ctx.arch,
                kernel=k.name,
                window=(d8_idxs[0], d8_idxs[-1] + 1),
                insn_indices=d8_idxs,
                title="Predicated .reuse d8 RFC Eviction Warning (@P/@!P)",
                detail=(
                    f"{len(pred_d8_warnings)} conditionally predicated .reuse operand(s) across "
                    f"{len(d8_idxs)} instruction(s) (e.g. {sample_d8.get('guard')} "
                    f"{sample_d8['dirty_op']} {sample_d8['reg']} slot {sample_d8['slot']} "
                    f"bank {sample_d8['bank']} at insn {sample_d8['cached_at']}). On Blackwell "
                    "(SM120 == B300, RD8 Front U C2 rt_d8_off_reuse), 0/32 active lanes do NOT "
                    "allocate .reuse and clear (slot, bank) in the RFC, breaking downstream .reuse "
                    "chains, while >=1/32 lanes allocate all 32 lanes and still poison at W=32."
                ),
                estimated_impact="Broken .reuse cache chain when 0/32 lanes active",
                recommended_pass="rewrite:reuse-inject",
                metadata={
                    "kind": "d8_predicated_reuse_eviction",
                    "warning_count": len(pred_d8_warnings),
                    "warnings": pred_d8_warnings[:32],
                },
            )
        )

    # (a) Dead .reuse on Y=0 instructions
    dead_idxs = [
        ins.idx
        for ins in k.insns
        if ins.has_reuse and ins.ctrl is not None and not ins.ctrl.yield_flag
    ]
    if dead_idxs:
        in_hot_loop = any(k.loop_of(i) is not None for i in dead_idxs)
        findings.append(
            AuditFinding(
                rule_id="COM-004",
                severity="high" if in_hot_loop else "medium",
                arch=ctx.arch,
                kernel=k.name,
                window=(dead_idxs[0], dead_idxs[-1] + 1),
                insn_indices=dead_idxs,
                title="Dead .reuse Flag with Y=0",
                detail=(
                    f"{len(dead_idxs)} instruction(s) carry .reuse with yield_flag=0 (Y=- / bit 109=0). "
                    "On Blackwell silicon (Notes #011, #024, RD11 BB-SM120/B300), yield (Y=0) "
                    "unconditionally flushes the 6-entry (Slot in {Ra,Rb,Rc}, Bank in {E,O}) RFC "
                    "across S01..S05 even at W=1 (+65..+132 pJ_dyn SM120 / +98.8 pJ_dyn B300), "
                    "and for W>=2 shared-SMSP warps non-.reuse reads to (s, b) evict (s, b) while "
                    "opposite-bank / Slot-C reads preserve 100%."
                ),
                estimated_impact="+10%..+41% RF BW (-113..-115 pJ_dyn/wop for 3x .reuse)",
                recommended_pass="rewrite:reuse-inject",
                metadata={
                    "kind": "dead_reuse",
                    "dead_count": len(dead_idxs),
                    "rfc_indexing": "slot_bank",
                    "unconditional_flush_stalls": "S01..S05",
                },
            )
        )

    # (b) Missing .reuse opportunities on repeated read operands in tight windows
    spans: list[tuple[tuple[int, int] | None, set[int]]] = []
    if k.loops:
        for lp in k.loops:
            spans.append(((lp.start, lp.end), set(lp.body_insns)))
    else:
        spans.append((None, set(range(k.tail))))

    for win, span_set in spans:
        opportunities: list[dict[str, Any]] = []
        opp_indices: list[int] = []
        seen_idx: set[int] = set()

        for blk in k.blocks:
            blk_idxs = [i for i in range(blk.start, blk.end) if i in span_set]
            # Map gpr -> (last_read_idx, already_reused)
            last_read: dict[int, tuple[int, bool]] = {}
            for i in blk_idxs:
                ins = k.insns[i]
                eligible = ins.base_op.upper() in _REUSE_ELIGIBLE_OPS
                reused_regs: set[int] = set()
                if ins.has_reuse:
                    for rop in ins.reuse_operands:
                        rop_up = rop.upper()
                        is_pair = ".64" in rop or ".F32X2" in rop_up or (
                            ins.base_op.upper() in ("FFMA2", "FMUL2", "FADD2")
                            and not (".F32" in rop_up and ".F32X2" not in rop_up)
                        )
                        for m in re.finditer(r"\bR(\d+)\b", rop):
                            rv = int(m.group(1))
                            reused_regs.add(rv)
                            if is_pair and rv + 1 < 255:
                                reused_regs.add(rv + 1)

                if eligible:
                    for r in ins.src_gprs():
                        prev = last_read.get(r)
                        if prev is not None:
                            prev_idx, prev_reused = prev
                            if 0 < (i - prev_idx) <= reuse_window and not prev_reused:
                                opportunities.append({
                                    "producer_read_idx": prev_idx,
                                    "next_read_idx": i,
                                    "reg": f"R{r}",
                                })
                                if prev_idx not in seen_idx:
                                    seen_idx.add(prev_idx)
                                    opp_indices.append(prev_idx)
                        last_read[r] = (i, r in reused_regs)

                # Invalidate overwritten GPRs
                for d in ins.dst_gprs():
                    last_read.pop(d, None)

        if len(opportunities) >= min_opps:
            findings.append(
                AuditFinding(
                    rule_id="COM-004",
                    severity="medium",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=win,
                    insn_indices=sorted(opp_indices),
                    title="Missing .reuse Opportunities",
                    detail=(
                        f"{len(opportunities)} repeated GPR read(s) within {reuse_window}-insn "
                        f"windows lack .reuse flags ({len(opp_indices)} candidate site(s))."
                    ),
                    estimated_impact="+10%..+41% RF BW",
                    recommended_pass="rewrite:reuse-inject",
                    metadata={
                        "kind": "missing_reuse",
                        "opportunity_count": len(opportunities),
                        "opportunities": opportunities[:32],
                    },
                )
            )

    return findings


def rule_com_005_scoreboard_pressure(ctx: AuditContext) -> list[AuditFinding]:
    """COM-005: Scoreboard Pressure / Phantom RB (`@!PT LDS RZ`) / Barrier Starvation."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("common", {})
    phantom_thresh = int(cfg.get("sb_phantom_lds_threshold", 1))
    wait_ratio_thresh = float(cfg.get("sb_wait_ratio_threshold", 0.28))
    multiwait_bars = int(cfg.get("sb_multiwait_min_bars", 3))
    multiwait_min = int(cfg.get("sb_multiwait_min_count", 3))
    unbatched_ratio_thresh = float(cfg.get("sb_unbatched_load_ratio", 0.70))
    min_loads = int(cfg.get("sb_min_loads", 4))

    # 1. Phantom read-barrier pads: @!PT LDS RZ, [...]
    phantom_idxs = [
        ins.idx
        for ins in k.insns
        if ins.guard == "@!PT" and ins.base_op.upper() in ("LDS", "LDSM", "LDG")
    ]

    # 2 & 3. Wait-mask saturation & unbatched loads per hot loop (or kernel body)
    spans: list[tuple[tuple[int, int] | None, list[int]]] = []
    if k.loops:
        for lp in k.loops:
            spans.append(((lp.start, lp.end), list(lp.body_insns)))
    else:
        spans.append((None, list(range(k.tail))))

    findings: list[AuditFinding] = []
    reported_phantom = False

    for win, idxs in spans:
        span_set = set(idxs)
        span_phantoms = [i for i in phantom_idxs if i in span_set]
        frozen_cnt = sum(1 for i in idxs if k.insns[i].ctrl is not None)
        wait_idxs = [i for i in idxs if k.insns[i].ctrl is not None and k.insns[i].ctrl.wait_mask != 0]
        multiwait_idxs = [
            i for i in wait_idxs if bin(k.insns[i].ctrl.wait_mask).count("1") >= multiwait_bars  # type: ignore[union-attr]
        ]
        wait_ratio = len(wait_idxs) / max(1, frozen_cnt) if frozen_cnt >= 8 else 0.0

        # Unbatched load check: load setting Wb immediately followed within 1..2 insns by wait on b
        load_idxs: list[int] = []
        unbatched_idxs: list[int] = []
        for pos, i in enumerate(idxs):
            ins = k.insns[i]
            if ins.base_op.upper() in _VAR_LAT_LOAD_OPS and ins.ctrl is not None and ins.ctrl.write_bar is not None:
                load_idxs.append(i)
                wb = ins.ctrl.write_bar
                wbit = 1 << wb
                # Check if waited within next 2 instructions without batching another load on wb
                for off in (1, 2):
                    if pos + off >= len(idxs):
                        break
                    nxt = k.insns[idxs[pos + off]]
                    if nxt.ctrl is not None and nxt.ctrl.write_bar == wb:
                        break  # batched!
                    if nxt.ctrl is not None and (nxt.ctrl.wait_mask & wbit):
                        unbatched_idxs.append(i)
                        break

        unbatched_ratio = (len(unbatched_idxs) / len(load_idxs)) if len(load_idxs) >= min_loads else 0.0

        reasons: list[str] = []
        offending: list[int] = []
        if len(span_phantoms) >= phantom_thresh:
            reasons.append(f"{len(span_phantoms)} phantom @!PT LDS/LDG barrier pad(s)")
            offending.extend(span_phantoms)
            reported_phantom = True
        if frozen_cnt >= 8 and wait_ratio > wait_ratio_thresh:
            reasons.append(f"high wait-mask saturation ({len(wait_idxs)}/{frozen_cnt} = {wait_ratio:.1%})")
            offending.extend(wait_idxs)
        if len(multiwait_idxs) >= multiwait_min:
            reasons.append(f"{len(multiwait_idxs)} multi-barrier (>={multiwait_bars}) waits")
            offending.extend(multiwait_idxs)
        if len(load_idxs) >= min_loads and unbatched_ratio >= unbatched_ratio_thresh:
            reasons.append(
                f"unbatched variable-latency loads ({len(unbatched_idxs)}/{len(load_idxs)} = {unbatched_ratio:.0%})"
            )
            offending.extend(unbatched_idxs)

        if reasons:
            offending_sorted = sorted(set(offending))
            severity = "high" if (span_phantoms or unbatched_ratio >= unbatched_ratio_thresh) else "medium"
            findings.append(
                AuditFinding(
                    rule_id="COM-005",
                    severity=severity,
                    arch=ctx.arch,
                    kernel=k.name,
                    window=win,
                    insn_indices=offending_sorted,
                    title="Scoreboard Pressure / Phantom RB / Barrier Starvation",
                    detail="; ".join(reasons) + ".",
                    estimated_impact="5-60% on SB-starved loops",
                    recommended_pass="tune",
                    metadata={
                        "phantom_lds_indices": span_phantoms,
                        "wait_ratio": round(wait_ratio, 4),
                        "multiwait_indices": multiwait_idxs,
                        "load_count": len(load_idxs),
                        "unbatched_load_indices": unbatched_idxs,
                        "unbatched_ratio": round(unbatched_ratio, 4),
                    },
                )
            )

    # Catch phantom pads outside loops if none were caught above
    if not reported_phantom and len(phantom_idxs) >= phantom_thresh:
        findings.append(
            AuditFinding(
                rule_id="COM-005",
                severity="high",
                arch=ctx.arch,
                kernel=k.name,
                window=(phantom_idxs[0], phantom_idxs[-1] + 1),
                insn_indices=phantom_idxs,
                title="Phantom Read-Barrier Pad (@!PT LDS/LDG)",
                detail=f"{len(phantom_idxs)} phantom @!PT LDS/LDG barrier pad(s) detected.",
                estimated_impact="5-60% on SB-starved kernels",
                recommended_pass="tune",
                metadata={"phantom_lds_indices": phantom_idxs},
            )
        )

    return findings


def _cs2r_reaching_defs(
    k: Any,
    target_his: set[int],
) -> dict[int, set[int]]:
    """Forward reaching-definition analysis for odd ``Rd+1`` registers entering 64-bit ``CS2R``.

    Excludes 64-bit ``CS2R``'s own implicit high-register write so a value defined *by*
    ``CS2R`` (and only read afterwards, even across a loop back-edge) is never mistaken
    for a live-in definition clobbered by ``CS2R``.
    """
    num_b = len(k.blocks)
    if num_b == 0 or not target_his:
        return {}

    def _effective_defs(ins: SassInsn) -> tuple[set[int], bool]:
        d = set(ins.dst_gprs())
        if ins.base_op.upper() == "CS2R" and not ins.has_modifier("32") and d:
            d = {min(d)}
        is_guarded = False
        if ins.guard is not None:
            gp = ins.guard_pred()
            if gp is not None and gp[0] not in ("PT", "UPT"):
                is_guarded = True
        return d, is_guarded

    b_in: list[dict[int, set[int]]] = [{r: set() for r in target_his} for _ in range(num_b)]
    b_out: list[dict[int, set[int]]] = [{r: set() for r in target_his} for _ in range(num_b)]

    changed = True
    while changed:
        changed = False
        for blk in k.blocks:
            merged: dict[int, set[int]] = {r: set() for r in target_his}
            for p in blk.pred:
                if 0 <= p < num_b:
                    for r in target_his:
                        merged[r] |= b_out[p][r]
            if merged != b_in[blk.id]:
                b_in[blk.id] = merged
                changed = True
            st = {r: set(merged[r]) for r in target_his}
            for i in range(blk.start, blk.end):
                d, is_guarded = _effective_defs(k.insns[i])
                for r in d & target_his:
                    st[r] = (st[r] | {i}) if is_guarded else {i}
            if st != b_out[blk.id]:
                b_out[blk.id] = st
                changed = True

    reach_at: dict[int, set[int]] = {}
    for blk in k.blocks:
        st = {r: set(b_in[blk.id][r]) for r in target_his}
        for i in range(blk.start, blk.end):
            ins = k.insns[i]
            if ins.base_op.upper() == "CS2R" and not ins.has_modifier("32") and ins.dst_gprs():
                rd = min(ins.dst_gprs())
                if rd % 2 == 0 and (rd + 1) in target_his:
                    reach_at[i] = set(st[rd + 1])
            d, is_guarded = _effective_defs(ins)
            for r in d & target_his:
                st[r] = (st[r] | {i}) if is_guarded else {i}

    return reach_at


def rule_com_006_silent_traps(ctx: AuditContext) -> list[AuditFinding]:
    """COM-006: Silent Traps & OPEX (`stall>=12 & Y=1`, `CS2R` pair clobber, `LDCU.256` SM120, `ISETP.GE` in `QMMA`, opaque `__raw__`)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("common", {})
    opex_min = int(cfg.get("opex_stall_min", 12))
    forbid_ldcu_256 = bool(cfg.get("forbid_ldcu_256", False))
    forbid_isetp_ge_qmma = bool(cfg.get("forbid_isetp_ge_in_qmma_loop", False))

    findings: list[AuditFinding] = []

    # 1. OPEX hazard: stall >= 12 with yield_flag=True
    opex_idxs = [
        ins.idx
        for ins in k.insns
        if ins.ctrl is not None and ins.ctrl.stall >= opex_min and ins.ctrl.yield_flag
    ]
    if opex_idxs:
        findings.append(
            AuditFinding(
                rule_id="COM-006",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(opex_idxs[0], opex_idxs[-1] + 1),
                insn_indices=opex_idxs,
                title="OPEX Yield Hazard (stall >= 12 with Y=1)",
                detail=(
                    f"{len(opex_idxs)} instruction(s) combine stall>={opex_min} with Y=1. "
                    "This triggers Blackwell OPEX / multi-warp predicate yield corruption; "
                    "on B300 sm_103a (RD9 RedTeam-V), [Y=1, S12..S13] silently collapses to <=1c "
                    "(444/444 corruption even on UMOV) and [Y=1, S14..S15] collapses to <8c at W=32."
                ),
                estimated_impact="Correctness / silent corruption",
                recommended_pass="rewrite:stallfix",
                metadata={"trap": "opex_stall_yield", "count": len(opex_idxs)},
            )
        )

    # 2. CS2R 64-bit pair-write side-effect on Rd+1 when Rd is even & Rd+1 is live (#004)
    # Only flag when Rd+1 is genuinely live ENTERING the CS2R from an earlier definition
    # (clobbered across CS2R), NOT when Rd+1 is first defined BY CS2R and only read after.
    cs2r_64 = [
        ins for ins in k.insns if ins.base_op.upper() == "CS2R" and not ins.has_modifier("32")
    ]
    if cs2r_64:
        live_in, live_out, _peak = compute_gpr_liveness(k, ignore_cs2r_hi_def=True)
        target_his = {
            min(ins.dst_gprs()) + 1
            for ins in cs2r_64
            if ins.dst_gprs() and min(ins.dst_gprs()) % 2 == 0 and (min(ins.dst_gprs()) + 1) < 255
        }
        reach_at = _cs2r_reaching_defs(k, target_his) if target_his else {}
        clobber_idxs: list[int] = []
        clobber_details: list[dict[str, Any]] = []
        for ins in cs2r_64:
            dsts = ins.dst_gprs()
            if not dsts:
                continue
            rd = min(dsts)
            if rd % 2 == 0 and (rd + 1) < 255:
                hi = rd + 1
                if hi not in live_in[ins.idx] or hi not in live_out[ins.idx]:
                    continue
                rdefs = reach_at.get(ins.idx, set())
                if not rdefs:
                    # Rd+1 has no prior reaching definition before CS2R -> defined BY CS2R itself
                    continue
                sr_op = ins.operands[1].strip().upper() if len(ins.operands) > 1 else ""
                indep_defs = [d for d in rdefs if rd not in k.insns[d].dst_gprs()]
                if sr_op == "SRZ":
                    # Intentional 64-bit zero-init (CS2R Rd, SRZ writes 0 to both Rd and Rd+1).
                    # Only flag if Rd+1 is independently defined prior AND read after while Rd
                    # itself is NOT live out (meaning CS2R Rd, SRZ is not initializing a live
                    # Rd:Rd+1 pair, only clobbering Rd+1).
                    is_clobber = bool(indep_defs) and (rd not in live_out[ins.idx])
                elif indep_defs:
                    is_clobber = True
                else:
                    # Prior pair/vector def of Rd:Rd+1 reached non-SRZ CS2R; flag if Rd+1 wasn't already consumed
                    is_clobber = any(
                        not any(hi in k.insns[j].src_gprs() for j in range(d + 1, ins.idx))
                        for d in rdefs
                        if d < ins.idx
                    )
                if is_clobber:
                    clobber_idxs.append(ins.idx)
                    clobber_details.append({"idx": ins.idx, "rd": f"R{rd}", "clobbered": f"R{hi}"})
        if clobber_idxs:
            findings.append(
                AuditFinding(
                    rule_id="COM-006",
                    severity="critical",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=(clobber_idxs[0], clobber_idxs[-1] + 1),
                    insn_indices=clobber_idxs,
                    title="CS2R 64-bit Pair-Write Clobber of Live Rd+1",
                    detail=(
                        f"{len(clobber_idxs)} 64-bit CS2R instruction(s) write even Rd while "
                        "Rd+1 is live across the instruction (silently clobbering Rd+1; use CS2R.32 or reserve pair, Note #004)."
                    ),
                    estimated_impact="Correctness / silent register corruption",
                    recommended_pass=None,
                    metadata={"trap": "cs2r_pair_clobber", "sites": clobber_details},
                )
            )

    # 3. LDCU.256 on SM120 -> Xid 13
    if forbid_ldcu_256:
        ldcu256_idxs = [
            ins.idx for ins in k.insns if ins.base_op.upper() == "LDCU" and ins.has_modifier("256")
        ]
        if ldcu256_idxs:
            findings.append(
                AuditFinding(
                    rule_id="COM-006",
                    severity="critical",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=(ldcu256_idxs[0], ldcu256_idxs[-1] + 1),
                    insn_indices=ldcu256_idxs,
                    title="Illegal LDCU.256 on SM120 (Xid 13)",
                    detail=(
                        f"{len(ldcu256_idxs)} LDCU.256 instruction(s) detected on {ctx.arch}; "
                        "causes hardware Xid 13 Illegal Instruction fault on SM120."
                    ),
                    estimated_impact="Fatal Xid 13 crash",
                    recommended_pass=None,
                    metadata={"trap": "ldcu_256_xid13", "count": len(ldcu256_idxs)},
                )
            )

    # 4. ISETP.GE inside a QMMA loop on SM120
    if forbid_isetp_ge_qmma:
        for lp in k.loops:
            has_qmma = any(k.insns[i].base_op.upper() == "QMMA" for i in lp.body_insns)
            if not has_qmma:
                continue
            ge_idxs = [
                i
                for i in lp.body_insns
                if k.insns[i].base_op.upper() == "ISETP" and k.insns[i].has_modifier("GE")
            ]
            if ge_idxs:
                findings.append(
                    AuditFinding(
                        rule_id="COM-006",
                        severity="critical",
                        arch=ctx.arch,
                        kernel=k.name,
                        window=(lp.start, lp.end),
                        insn_indices=ge_idxs,
                        title="ISETP.GE Hazard Inside SM120 QMMA Loop",
                        detail=(
                            f"{len(ge_idxs)} ISETP.GE instruction(s) found inside QMMA loop "
                            f"[{lp.start}, {lp.end}) on {ctx.arch}."
                        ),
                        estimated_impact="Correctness / QMMA loop trap",
                        recommended_pass=None,
                        metadata={"trap": "isetp_ge_in_qmma_loop", "count": len(ge_idxs)},
                    )
                )

    # 5. Opaque __raw__ instruction words (carry hidden operands & baked barrier wait bits)
    raw_insns = [
        ins
        for ins in k.insns
        if ins.base_op.upper().startswith("__RAW__") or "__raw__" in ins.raw_line.lower()
    ]
    if raw_insns:
        raw_idxs = [ins.idx for ins in raw_insns]
        sample_opcodes: list[str] = []
        seen_ops: set[str] = set()
        for ins in raw_insns:
            tok = ins.opcode_full or ins.raw_line.strip()
            if tok not in seen_ops:
                seen_ops.add(tok)
                sample_opcodes.append(tok)
            if len(sample_opcodes) >= 8:
                break
        findings.append(
            AuditFinding(
                rule_id="COM-006",
                severity="high",
                arch=ctx.arch,
                kernel=k.name,
                window=(raw_idxs[0], raw_idxs[-1] + 1),
                insn_indices=raw_idxs,
                title="Opaque __raw__ Instructions Block Barrier Reallocation",
                detail=(
                    f"{len(raw_idxs)} opaque __raw__ instruction(s) detected "
                    f"(samples: {', '.join(sample_opcodes)}). "
                    "Opaque __raw__ words embed hidden register operands and baked scoreboard/barrier bits; "
                    "re-allocating scoreboards or barriers around them can cause cudaErrorIllegalAddress "
                    "(only non-barrier rewrites like reuse-inject are safe)."
                ),
                estimated_impact="Correctness / illegal address if barriers reallocated",
                recommended_pass=None,
                metadata={
                    "trap": "opaque_raw_insn",
                    "count": len(raw_idxs),
                    "sample_opcodes": sample_opcodes,
                },
            )
        )

    # 6. RD8 Front U C12: S2UR reading non-uniform special registers silently returns 0
    s2ur_bad_sites: list[dict[str, Any]] = []
    s2ur_bad_idxs: list[int] = []
    for ins in k.insns:
        if ins.base_op.upper() != "S2UR" or ins.guard == "@!PT":
            continue
        for op in ins.operands[1:]:
            m_sr = _S2UR_NONUNIFORM_SR_RE.search(op)
            if m_sr:
                s2ur_bad_idxs.append(ins.idx)
                s2ur_bad_sites.append({
                    "idx": ins.idx,
                    "opcode": ins.opcode_full,
                    "dst": ins.operands[0] if ins.operands else "",
                    "sr": m_sr.group(0).upper(),
                })
                break
    if s2ur_bad_idxs:
        srs = sorted({str(s["sr"]) for s in s2ur_bad_sites})
        findings.append(
            AuditFinding(
                rule_id="COM-006",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(s2ur_bad_idxs[0], s2ur_bad_idxs[-1] + 1),
                insn_indices=s2ur_bad_idxs,
                title="S2UR Non-Uniform Special Register Silent-Zero Trap",
                detail=(
                    f"{len(s2ur_bad_idxs)} S2UR instruction(s) read thread-varying special "
                    f"register(s) ({', '.join(srs)}). On BOTH SM120 and B300 (RD8 Front U C12), "
                    "S2UR on SR_TID.{X,Y,Z}, SR_LANEID, or SR_VIRTID silently returns 0; use S2R "
                    "for thread-varying SRs (S2UR is valid only for CTA/warp-uniform SRs such as "
                    "SR_CTAID.*, SR_WARPID, SR_SMID, SR_CLOCKLO, SR_NTID.*)."
                ),
                estimated_impact="Correctness / silent zero value read",
                recommended_pass=None,
                metadata={
                    "trap": "s2ur_nonuniform_sr_zero",
                    "count": len(s2ur_bad_idxs),
                    "special_regs": srs,
                    "sites": s2ur_bad_sites[:32],
                },
            )
        )

    return findings


def rule_com_007_pdl_ldg_constant_hoist(ctx: AuditContext) -> list[AuditFinding]:
    """COM-007: PDL `LDG.*.CONSTANT` Hoisted Above `ACQBULK` (`const __restrict__` trap, #017)."""
    k = ctx.kernel
    if not k.insns:
        return []

    acqbulk_idxs = [ins.idx for ins in k.insns if ins.base_op.upper() == "ACQBULK"]
    if not acqbulk_idxs:
        return []

    acq_set = set(acqbulk_idxs)
    hoisted: list[int] = []

    if k.blocks:
        num_b = len(k.blocks)
        blk_has_acq = [
            any(i in acq_set for i in range(blk.start, blk.end)) for blk in k.blocks
        ]

        # Forward: can entry reach start/end of block b WITHOUT executing any ACQBULK?
        no_acq_in = [False] * num_b
        no_acq_out = [False] * num_b
        no_acq_in[0] = True
        changed = True
        while changed:
            changed = False
            for blk in k.blocks:
                b = blk.id
                out_v = False if blk_has_acq[b] else no_acq_in[b]
                if out_v != no_acq_out[b]:
                    no_acq_out[b] = out_v
                    changed = True
                if out_v:
                    for s in blk.succ:
                        if 0 <= s < num_b and not no_acq_in[s]:
                            no_acq_in[s] = True
                            changed = True

        # Backward: can start/end of block b reach SOME ACQBULK?
        reaches_acq_in = list(blk_has_acq)
        reaches_acq_out = [False] * num_b
        changed = True
        while changed:
            changed = False
            for blk in reversed(k.blocks):
                b = blk.id
                out_v = any(reaches_acq_in[s] for s in blk.succ if 0 <= s < num_b)
                if out_v != reaches_acq_out[b]:
                    reaches_acq_out[b] = out_v
                    changed = True
                in_v = blk_has_acq[b] or out_v
                if in_v != reaches_acq_in[b]:
                    reaches_acq_in[b] = in_v
                    changed = True

        for blk in k.blocks:
            b = blk.id
            if not no_acq_in[b]:
                continue
            acq_in_blk = [i for i in range(blk.start, blk.end) if i in acq_set]
            first_acq_here = acq_in_blk[0] if acq_in_blk else None
            last_acq_here = acq_in_blk[-1] if acq_in_blk else None
            for i in range(blk.start, blk.end):
                if first_acq_here is not None and i >= first_acq_here:
                    break
                ins = k.insns[i]
                if ins.base_op.upper() == "LDG" and ins.has_modifier("CONSTANT"):
                    can_reach_acq = (
                        (last_acq_here is not None and i < last_acq_here)
                        or reaches_acq_out[b]
                    )
                    if can_reach_acq:
                        hoisted.append(i)
    else:
        last_acq = acqbulk_idxs[-1]
        for ins in k.insns:
            if ins.idx < last_acq and ins.base_op.upper() == "LDG" and ins.has_modifier("CONSTANT"):
                hoisted.append(ins.idx)

    if not hoisted:
        return []

    sample_ops = sorted({k.insns[i].opcode_full for i in hoisted})[:6]
    return [
        AuditFinding(
            rule_id="COM-007",
            severity="critical",
            arch=ctx.arch,
            kernel=k.name,
            window=(hoisted[0], max(hoisted[-1], acqbulk_idxs[0]) + 1),
            insn_indices=sorted(hoisted + acqbulk_idxs),
            title="PDL LDG.E.CONSTANT Hoisted Above ACQBULK (Silent Data Corruption)",
            detail=(
                f"{len(hoisted)} read-only-cache load(s) ({', '.join(sample_ops)}) execute BEFORE "
                f"ACQBULK (griddepcontrol.wait at insn {acqbulk_idxs}). On Blackwell, passing "
                "predecessor-written dynamic buffers as `const T* __restrict__` or calling `__ldg` / "
                "`ld.global.nc` lets ptxas hoist LDG.*.CONSTANT above ACQBULK, causing silent stale-data "
                "corruption (max_err 0.595..0.986; drop `const __restrict__` / `__ldg` on dynamic PDL "
                "inputs, Note #017)."
            ),
            estimated_impact="Correctness / silent PDL stale-data corruption",
            recommended_pass=None,
            metadata={
                "trap": "pdl_ldg_constant_above_acqbulk",
                "hoisted_count": len(hoisted),
                "hoisted_ldg_indices": hoisted,
                "acqbulk_indices": acqbulk_idxs,
                "sample_opcodes": sample_ops,
            },
        )
    ]


def _timer_sr_operand(ins: SassInsn) -> str | None:
    if ins.base_op.upper() not in ("CS2R", "CS2UR"):
        return None
    for op in ins.operands[1:]:
        m = _TIMER_SR_RE.search(op)
        if m:
            return m.group(0).upper()
    return None


def _classify_deferred_bar_class(ins: SassInsn, *, is_b300: bool) -> int:
    """Classify an instruction into RD14's 4-class deferred-barrier release matrix (`0=PPPP`, `1=BBPP`, `2=BBBP`, `3=BBBB`)."""
    op = ins.base_op.upper()
    if op == "MEMBAR":
        return 3
    if op in _BAR_CLASS2_OPS:
        return 2
    if op == "BRA" and not ins.is_conditional_branch():
        return 2
    if op in _BAR_CLASS0_COMMON_OPS:
        return 0
    if not is_b300 and op in _BAR_CLASS0_SM120_EXTRA_OPS:
        return 0
    return 1


def rule_com_008_bar_defer_blocking_slip_past(ctx: AuditContext) -> list[AuditFinding]:
    """COM-008: `BAR.SYNC.DEFER_BLOCKING` Cumulative `d >= 6` Arming Law (RD14 KK-1), Timer Slip-Past (#017), & B300 `>= S08` Before `MEMBAR.SC.CTA` (RD11)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("common", {})
    is_b300 = canonical_arch(ctx.arch) in SM103A_FAMILY
    arm_min_cycles = int(cfg.get("bar_defer_arm_min_cycles", 6))
    b300_membar_min = int(cfg.get("bar_defer_blocking_min_stall", 8 if is_b300 else arm_min_cycles))

    findings: list[AuditFinding] = []
    blk_by_id = {blk.id: blk for blk in k.blocks}

    # (a) RD14 KK-1 / KK-S1 & RD11 BB-B300-6 P0:
    #     Track cumulative issue distance d = S_bar + sum(S_intervening_ALU) across Class-0 spacers
    #     until the first Class 1-3 op. Requires d >= 6 across ALL Blackwell arches (0/192,400 slips;
    #     S=5 and S=1+sp=4 [d=5] still slip 99.5-99.87%!), and B300 >= S08 before MEMBAR.SC.CTA.
    #     Note: BAR.SYNC.DEFER_BLOCKING [S00, Y=0] is hardware immediate hard drain (exempt).
    b300_lt8_sites: list[dict[str, Any]] = []
    b300_lt8_idxs: list[int] = []
    arm_lt6_sites: list[dict[str, Any]] = []
    arm_lt6_idxs: list[int] = []

    walk_blocks = list(k.blocks) if k.blocks else []
    if not walk_blocks:
        # Linear fallback when CFG has no blocks
        bar_scan = [(None, 0, len(k.insns))]
    else:
        bar_scan = [(blk, blk.start, blk.end) for blk in walk_blocks]

    for blk, b_start, b_end in bar_scan:
        for i in range(b_start, b_end):
            ins = k.insns[i]
            if ins.guard == "@!PT" or ins.ctrl is None:
                continue
            if not (
                ins.base_op.upper() == "BAR"
                and ins.has_modifier("SYNC")
                and ins.has_modifier("DEFER_BLOCKING")
            ):
                continue
            # RD14 KK-1: [S00, Y=0] performs an immediate hard drain (blocks even Class-0 IADD3)
            if ins.ctrl.stall == 0 and not ins.ctrl.yield_flag:
                continue

            cum_d = ins.ctrl.stall
            spacers = 0
            cur_blk = blk
            cur_end = b_end
            j = i + 1
            visited_blocks: set[int] = {blk.id} if blk is not None else set()
            first_c13: tuple[int, SassInsn, int] | None = None

            while True:
                if j >= cur_end:
                    if cur_blk is not None:
                        if (
                            len(cur_blk.succ) == 1
                            and cur_blk.succ[0] == cur_blk.id + 1
                            and cur_blk.succ[0] in blk_by_id
                            and cur_blk.succ[0] not in visited_blocks
                        ):
                            nxt_blk = blk_by_id[cur_blk.succ[0]]
                            if nxt_blk.start == cur_blk.end:
                                cur_blk = nxt_blk
                                cur_end = nxt_blk.end
                                visited_blocks.add(cur_blk.id)
                                j = cur_blk.start
                                continue
                    break

                nj = k.insns[j]
                nj_st = nj.ctrl.stall if nj.ctrl is not None else 1
                if nj.guard == "@!PT":
                    cum_d += nj_st
                    j += 1
                    continue
                cls = _classify_deferred_bar_class(nj, is_b300=is_b300)
                if cls == 0:
                    spacers += 1
                    cum_d += nj_st
                    j += 1
                    continue
                first_c13 = (j, nj, cls)
                break

            if first_c13 is not None:
                c_idx, c_ins, c_cls = first_c13
                is_membar_sc_cta = (
                    c_ins.base_op.upper() == "MEMBAR"
                    and c_ins.has_modifier("SC")
                    and c_ins.has_modifier("CTA")
                )
                if is_b300 and is_membar_sc_cta and b300_membar_min > arm_min_cycles and cum_d < b300_membar_min:
                    b300_lt8_idxs.append(i)
                    b300_lt8_sites.append({
                        "bar_idx": i,
                        "first_class13_idx": c_idx,
                        "first_class13_op": c_ins.opcode_full,
                        "opcode": ins.opcode_full,
                        "stall": ins.ctrl.stall,
                        "yield_flag": ins.ctrl.yield_flag,
                        "cumulative_distance": cum_d,
                        "intervening_alu_spacers": spacers,
                        "required_stall": b300_membar_min,
                    })
                elif cum_d < arm_min_cycles:
                    arm_lt6_idxs.append(i)
                    arm_lt6_sites.append({
                        "bar_idx": i,
                        "first_class13_idx": c_idx,
                        "first_class13_op": c_ins.opcode_full,
                        "first_class13_class": c_cls,
                        "opcode": ins.opcode_full,
                        "stall": ins.ctrl.stall,
                        "yield_flag": ins.ctrl.yield_flag,
                        "cumulative_distance": cum_d,
                        "intervening_alu_spacers": spacers,
                        "required_distance": arm_min_cycles,
                    })
            elif is_b300 and b300_membar_min > 1 and cum_d < arm_min_cycles:
                arm_lt6_idxs.append(i)
                arm_lt6_sites.append({
                    "bar_idx": i,
                    "first_class13_idx": None,
                    "first_class13_op": None,
                    "first_class13_class": None,
                    "opcode": ins.opcode_full,
                    "stall": ins.ctrl.stall,
                    "yield_flag": ins.ctrl.yield_flag,
                    "cumulative_distance": cum_d,
                    "intervening_alu_spacers": spacers,
                    "required_distance": arm_min_cycles,
                })

    if b300_lt8_idxs:
        findings.append(
            AuditFinding(
                rule_id="COM-008",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(b300_lt8_idxs[0], b300_lt8_idxs[-1] + 1),
                insn_indices=sorted(set(b300_lt8_idxs)),
                title=f"B300 BAR.SYNC.DEFER_BLOCKING Distance Below S{b300_membar_min:02d} Before MEMBAR.SC.CTA (8,101c Bypass Trap)",
                detail=(
                    f"{len(b300_lt8_idxs)} BAR.SYNC.DEFER_BLOCKING instruction(s) on {ctx.arch} "
                    f"reach MEMBAR.SC.CTA at cumulative distance d < {b300_membar_min}. On live B300 "
                    "silicon (RD11 BB-B300-6), even `BAR.SYNC.DEFER_BLOCKING [Y:S01] + MEMBAR.SC.CTA` "
                    f"STILL bypasses the barrier by 8,101 cycles; enforce stall >= S{b300_membar_min:02d} "
                    "([Y:S08]) before MEMBAR.SC.CTA (and cumulative d >= 6 before all other Class 1-3 ops, RD14 KK-1)."
                ),
                estimated_impact="Correctness / 8,101c barrier bypass corruption on B300",
                recommended_pass="tune",
                metadata={
                    "trap": "b300_bar_defer_blocking_stall_lt8",
                    "min_required_stall": b300_membar_min,
                    "count": len(b300_lt8_idxs),
                    "bar_indices": sorted(set(b300_lt8_idxs)),
                    "sites": b300_lt8_sites[:32],
                },
            )
        )

    if arm_lt6_idxs:
        s0 = arm_lt6_sites[0]
        findings.append(
            AuditFinding(
                rule_id="COM-008",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(arm_lt6_idxs[0], arm_lt6_idxs[-1] + 1),
                insn_indices=sorted(set(arm_lt6_idxs)),
                title=f"BAR.SYNC.DEFER_BLOCKING Cumulative Arming Distance d < {arm_min_cycles} Before Class 1-3 Op (99.5-99.9% Slip Trap)",
                detail=(
                    f"{len(arm_lt6_idxs)} BAR.SYNC.DEFER_BLOCKING instruction(s) on {ctx.arch} reach a "
                    f"Class 1-3 op ({s0['first_class13_op']}) at cumulative distance "
                    f"d = S_bar + sum(S_ALU) = {s0['cumulative_distance']} < {arm_min_cycles} "
                    f"(S_bar={s0['stall']}, spacers={s0['intervening_alu_spacers']}). On Blackwell "
                    "(RD14 KK-1 / KK-S1), d = 5 (including S01 + spacer S04) STILL slips 99.5-99.87% "
                    "across all yielding companions, while d >= 6 achieves 0/192,400 slips on B300 "
                    "(0/357,200 SM120 Explorer-measured); use d >= 6 or [S00, Y=0] hard drain."
                ),
                estimated_impact="Correctness / 99.5-99.9% deferred-barrier slip-past corruption",
                recommended_pass="tune",
                metadata={
                    "trap": "bar_defer_blocking_arm_d_lt6",
                    "required_distance": arm_min_cycles,
                    "count": len(arm_lt6_idxs),
                    "bar_indices": sorted(set(arm_lt6_idxs)),
                    "sites": arm_lt6_sites[:32],
                },
            )
        )

    sites: list[dict[str, Any]] = []
    bar_indices: list[int] = []
    timer_indices: list[int] = []

    for blk in k.blocks:
        for i in range(blk.start, blk.end):
            ins = k.insns[i]
            if not (
                ins.base_op.upper() == "BAR"
                and ins.has_modifier("SYNC")
                and ins.has_modifier("DEFER_BLOCKING")
            ):
                continue

            # Walk forward across coupled-pipe ALU until hitting an mio_pipe / cbu_pipe fence op
            alu_between = 0
            cur_blk = blk
            j = i + 1
            visited_blocks: set[int] = {blk.id}
            hit_timers: list[tuple[int, str, str, int]] = []

            while True:
                if j >= cur_blk.end:
                    # Only follow pure unconditional label fall-through (no branch at block end)
                    if cur_blk.end > cur_blk.start:
                        last_op = k.insns[cur_blk.end - 1].base_op.upper()
                        if last_op in _BAR_DEFER_BLOCKING_FENCE_OPS:
                            break
                    if (
                        len(cur_blk.succ) == 1
                        and cur_blk.succ[0] == cur_blk.id + 1
                        and cur_blk.succ[0] in blk_by_id
                        and cur_blk.succ[0] not in visited_blocks
                    ):
                        nxt_blk = blk_by_id[cur_blk.succ[0]]
                        if nxt_blk.start == cur_blk.end:
                            cur_blk = nxt_blk
                            visited_blocks.add(cur_blk.id)
                            j = cur_blk.start
                            continue
                    break

                nj = k.insns[j]
                op_j = nj.base_op.upper()
                sr = _timer_sr_operand(nj)
                if sr is not None:
                    hit_timers.append((j, nj.opcode_full, sr, alu_between))
                    j += 1
                    continue
                if op_j in _BAR_DEFER_BLOCKING_FENCE_OPS:
                    break
                alu_between += 1
                j += 1

            if hit_timers:
                bar_indices.append(i)
                for tidx, top, sr, n_alu in hit_timers:
                    timer_indices.append(tidx)
                    sites.append({
                        "bar_idx": i,
                        "timer_idx": tidx,
                        "timer_op": top,
                        "special_reg": sr,
                        "intervening_alu_ops": n_alu,
                    })

    if sites:
        all_idxs = sorted(set(bar_indices + timer_indices))
        findings.append(
            AuditFinding(
                rule_id="COM-008",
                severity="high",
                arch=ctx.arch,
                kernel=k.name,
                window=(all_idxs[0], all_idxs[-1] + 1),
                insn_indices=all_idxs,
                title="BAR.SYNC.DEFER_BLOCKING Timer Slip-Past (CS2R/CS2UR Before Fence)",
                detail=(
                    f"{len(sites)} clock/timer read(s) (CS2R/CS2UR on SR_CLOCKLO/SR_GLOBALTIMERLO) follow "
                    f"BAR.SYNC.DEFER_BLOCKING with only coupled-pipe ALU in between (no MEMBAR, LDS/STS/LDG/STG, "
                    "BRA, WARPSYNC, or NANOSLEEP). On Blackwell, coupled-pipe ops slip straight past "
                    "BAR.SYNC.DEFER_BLOCKING by the full barrier skew (-50 us); insert MEMBAR.SC.CTA "
                    "(__threadfence_block(), with >= S08 on B300) or WARPSYNC (__syncwarp()) before reading timers (Note #017, RD11)."
                ),
                estimated_impact="Correctness / corrupted barrier timing (-50 us slip-past)",
                recommended_pass=None,
                metadata={
                    "trap": "bar_defer_blocking_timer_slip_past",
                    "bar_indices": sorted(set(bar_indices)),
                    "timer_indices": sorted(set(timer_indices)),
                    "sites": sites,
                },
            )
        )

    return findings


def _is_fence_view_async_s(ins: SassInsn) -> bool:
    """True iff ``ins`` is ``FENCE.VIEW.ASYNC.S`` (generic SMEM -> async proxy fence, #025)."""
    return (
        ins.base_op.upper() == "FENCE"
        and ins.has_modifier("VIEW")
        and ins.has_modifier("ASYNC")
        and ins.has_modifier("S")
    )


def rule_com_009_fence_proxy_alias(ctx: AuditContext) -> list[AuditFinding]:
    """COM-009: `fence.proxy.alias` Landmine (adjacent `MEMBAR.SC.SYS` + `CCTL.IVALL`, #025)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("common", {})
    max_gap = int(cfg.get("fence_proxy_alias_max_gap", 2))

    sites: list[dict[str, int]] = []
    offending: list[int] = []

    blk_ranges = (
        [(blk.start, blk.end) for blk in k.blocks]
        if k.blocks
        else [(0, len(k.insns))]
    )
    for b_start, b_end in blk_ranges:
        for i in range(b_start, b_end):
            ins = k.insns[i]
            if not (
                ins.base_op.upper() == "MEMBAR"
                and ins.has_modifier("SC")
                and ins.has_modifier("SYS")
            ):
                continue
            # Scan forward up to max_gap+1 instructions; ERRBAR/CGAERRBAR indicates fence.sc.sys,
            # NOT fence.proxy.alias (which lowers directly to MEMBAR.SC.SYS + CCTL.IVALL).
            for j in range(i + 1, min(b_end, i + 2 + max_gap)):
                nj = k.insns[j]
                op_j = nj.base_op.upper()
                if op_j in ("ERRBAR", "CGAERRBAR"):
                    break
                if op_j == "CCTL" and nj.has_modifier("IVALL"):
                    sites.append({"membar_idx": i, "cctl_idx": j})
                    offending.extend([i, j])
                    break

    if not sites:
        return []

    idxs = sorted(set(offending))
    in_loop = any(k.loop_of(i) is not None for i in idxs)
    return [
        AuditFinding(
            rule_id="COM-009",
            severity="high",
            arch=ctx.arch,
            kernel=k.name,
            window=(idxs[0], idxs[-1] + 1),
            insn_indices=idxs,
            title="fence.proxy.alias Landmine (MEMBAR.SC.SYS + CCTL.IVALL)",
            detail=(
                f"Detected {len(sites)} adjacent MEMBAR.SC.SYS + CCTL.IVALL pair(s) "
                "(PTX `fence.proxy.alias` lowering without ERRBAR/CGAERRBAR). On Blackwell, "
                "this stalls the SM 1,643c (B300) / 800c (SM120) and wipes the entire 64 KB "
                "L1D cache (3.75-3.81x refill penalty); replace with scoped `fence.proxy.async` "
                "(`FENCE.VIEW.ASYNC.S`) or explicit `.cg` loads (Note #025)."
            ),
            estimated_impact="1,643c B300 / 800c SM120 stall + 3.81x L1D wipe",
            recommended_pass=None,
            metadata={
                "kind": "fence_proxy_alias",
                "count": len(sites),
                "in_loop": in_loop,
                "sites": sites[:32],
            },
        )
    ]


def rule_com_010_async_proxy_fence(ctx: AuditContext) -> list[AuditFinding]:
    """COM-010: `STS`/`STSM` -> `UTMASTG`/`UTCHMMA`/`UTCQMMA`/`UTCOMMA` Missing `FENCE.VIEW.ASYNC.S` (#025)."""
    k = ctx.kernel
    if not k.insns:
        return []

    has_sts = any(ins.base_op.upper() in ("STS", "STSM") for ins in k.insns)
    has_async_cons = any(ins.base_op.upper() in _ASYNC_PROXY_CONSUMER_OPS for ins in k.insns)
    if not (has_sts and has_async_cons):
        return []

    sites: list[dict[str, Any]] = []
    offending: list[int] = []

    if k.blocks:
        num_b = len(k.blocks)
        # Forward dataflow: can a path enter/leave block b with un-fenced STS/STSM?
        dirty_in = [False] * num_b
        dirty_out = [False] * num_b
        insuff_in = [False] * num_b
        insuff_out = [False] * num_b
        src_sts_in: list[int | None] = [None] * num_b
        src_sts_out: list[int | None] = [None] * num_b

        changed = True
        while changed:
            changed = False
            for blk in k.blocks:
                b = blk.id
                d = dirty_in[b]
                insuff = insuff_in[b]
                s_idx = src_sts_in[b]
                for i in range(blk.start, blk.end):
                    ins = k.insns[i]
                    if ins.guard == "@!PT":
                        continue
                    op = ins.base_op.upper()
                    if op in ("STS", "STSM"):
                        d = True
                        s_idx = i
                        insuff = False
                    elif _is_fence_view_async_s(ins):
                        d = False
                        s_idx = None
                        insuff = False
                    elif op in ("MEMBAR", "BAR") and d:
                        insuff = True

                if d != dirty_out[b] or insuff != insuff_out[b] or (src_sts_out[b] is None and s_idx is not None):
                    dirty_out[b] = d
                    insuff_out[b] = insuff
                    if s_idx is not None:
                        src_sts_out[b] = s_idx
                    changed = True

                if d:
                    for succ in blk.succ:
                        if 0 <= succ < num_b:
                            if not dirty_in[succ]:
                                dirty_in[succ] = True
                                changed = True
                            if insuff and not insuff_in[succ]:
                                insuff_in[succ] = True
                                changed = True
                            if src_sts_in[succ] is None and src_sts_out[b] is not None:
                                src_sts_in[succ] = src_sts_out[b]
                                changed = True

        for blk in k.blocks:
            b = blk.id
            d = dirty_in[b]
            insuff = insuff_in[b]
            s_idx = src_sts_in[b]
            for i in range(blk.start, blk.end):
                ins = k.insns[i]
                if ins.guard == "@!PT":
                    continue
                op = ins.base_op.upper()
                if op in ("STS", "STSM"):
                    d = True
                    s_idx = i
                    insuff = False
                elif _is_fence_view_async_s(ins):
                    d = False
                    s_idx = None
                    insuff = False
                elif op in ("MEMBAR", "BAR") and d:
                    insuff = True
                elif op in _ASYNC_PROXY_CONSUMER_OPS and d:
                    sites.append({
                        "sts_idx": s_idx,
                        "async_idx": i,
                        "async_op": ins.opcode_full,
                        "had_insufficient_membar_or_bar": insuff,
                    })
                    if s_idx is not None:
                        offending.append(s_idx)
                    offending.append(i)
    else:
        d = False
        insuff = False
        s_idx = None
        for ins in k.insns:
            if ins.guard == "@!PT":
                continue
            op = ins.base_op.upper()
            if op in ("STS", "STSM"):
                d = True
                s_idx = ins.idx
                insuff = False
            elif _is_fence_view_async_s(ins):
                d = False
                s_idx = None
                insuff = False
            elif op in ("MEMBAR", "BAR") and d:
                insuff = True
            elif op in _ASYNC_PROXY_CONSUMER_OPS and d:
                sites.append({
                    "sts_idx": s_idx,
                    "async_idx": ins.idx,
                    "async_op": ins.opcode_full,
                    "had_insufficient_membar_or_bar": insuff,
                })
                if s_idx is not None:
                    offending.append(s_idx)
                offending.append(ins.idx)

    if not sites:
        return []

    idxs = sorted(set(offending))
    insuff_cnt = sum(1 for s in sites if s["had_insufficient_membar_or_bar"])
    ops_seen = sorted({str(s["async_op"]) for s in sites})[:6]
    return [
        AuditFinding(
            rule_id="COM-010",
            severity="critical",
            arch=ctx.arch,
            kernel=k.name,
            window=(idxs[0], idxs[-1] + 1),
            insn_indices=idxs,
            title="STS -> Async Proxy Missing FENCE.VIEW.ASYNC.S (Silent Corruption)",
            detail=(
                f"{len(sites)} async proxy consumer(s) ({', '.join(ops_seen)}) are reachable from "
                f"generic SMEM store(s) (STS/STSM) without an intervening FENCE.VIEW.ASYNC.S "
                f"({insuff_cnt} site(s) had only MEMBAR.CTA or BAR in between). On Blackwell, "
                "MEMBAR.{ALL,SC}.CTA and BAR DO NOT drain the generic SMEM MIO queue to TMA/tcgen05 "
                "(3.80-26.11% live corruption on UTMASTG, 7.27-8.59% on UTCHMMA); emit "
                "`fence.proxy.async.shared::cta` (`FENCE.VIEW.ASYNC.S`, Note #025)."
            ),
            estimated_impact="Correctness / 3.8-26.1% silent async proxy corruption",
            recommended_pass=None,
            metadata={
                "kind": "sts_to_async_missing_fence_view",
                "count": len(sites),
                "insufficient_membar_or_bar_count": insuff_cnt,
                "sites": sites[:32],
            },
        )
    ]


def rule_com_011_cctl_ivall_and_atomg_redg(ctx: AuditContext) -> list[AuditFinding]:
    """COM-011: `CCTL.IVALL` Inside Loops / Polling Loops (`LDG`-Only L1 Wipe, RD14 LL-8) & Dead-Dst `ATOMG` vs `REDG` (#025)."""
    k = ctx.kernel
    if not k.insns:
        return []

    findings: list[AuditFinding] = []

    # (a) CCTL.IVALL inside natural loops (e.g. ld.acquire.gpu spin-polling loops)
    for lp in k.loops:
        ivall_idxs = [
            i
            for i in lp.body_insns
            if k.insns[i].base_op.upper() == "CCTL" and k.insns[i].has_modifier("IVALL")
        ]
        if not ivall_idxs:
            continue
        has_load = any(k.insns[i].base_op.upper() in ("LDG", "LD", "ATOMG") for i in lp.body_insns)
        has_sleep = any(k.insns[i].base_op.upper() == "NANOSLEEP" for i in lp.body_insns)
        is_poll_loop = has_load and (len(lp.body_insns) <= 32 or has_sleep)
        findings.append(
            AuditFinding(
                rule_id="COM-011",
                severity="high",
                arch=ctx.arch,
                kernel=k.name,
                window=(lp.start, lp.end),
                insn_indices=ivall_idxs,
                title="CCTL.IVALL L1D-Wipe Inside Loop / Spin-Poll",
                detail=(
                    f"{len(ivall_idxs)} CCTL.IVALL instruction(s) execute inside natural loop "
                    f"[{lp.start}, {lp.end}) (poll_loop={is_poll_loop}). Every iteration wipes the "
                    "entire 64 KB LDG L1D cache (3.75-3.81x refill penalty). Note (RD14 LL-8): "
                    "CCTL.IVALL wipes ONLY the LDG L1 tag domain and does NOT invalidate TLD/TEX/TLD4 "
                    "or SULD L1 lines (3 mutually non-aliasing L1 domains; see COM-029). Poll using "
                    "`ld.relaxed.gpu` (0 CCTL.IVALL) and use `LDG.E.CG` (`__ldcg`) or a single "
                    "post-loop acquire fence (1.40x isolated / 3.57x with REDG, Note #025)."
                ),
                estimated_impact="1.40x..3.57x reduction/poll speedup (avoid 3.81x L1D wipe)",
                recommended_pass=None,
                metadata={
                    "kind": "cctl_ivall_in_loop",
                    "ivall_count": len(ivall_idxs),
                    "ivall_indices": ivall_idxs,
                    "is_poll_loop": is_poll_loop,
                    "invalidates_only_ldg_l1_domain": True,
                },
            )
        )

    # (b) Dead-destination ATOMG reduction vs fire-and-forget REDG
    atomg_candidates = [
        ins
        for ins in k.insns
        if ins.base_op.upper() == "ATOMG"
        and not (ins.has_modifier("CAS") or ins.has_modifier("EXCH"))
    ]
    if atomg_candidates:
        _li, live_out, _peak = compute_gpr_liveness(k)
        dead_atomg_idxs: list[int] = []
        dead_atomg_sites: list[dict[str, Any]] = []
        for ins in atomg_candidates:
            if not ins.operands:
                continue
            dst_op_idx = 1 if (len(ins.operands) >= 2 and _is_pred_token(ins.operands[0])) else 0
            dst_tok = ins.operands[dst_op_idx].strip().upper()
            dst_is_rz = dst_tok == "RZ"
            dst_gprs = ins.dst_gprs()
            dst_is_dead_gpr = bool(dst_gprs) and all(r not in live_out[ins.idx] for r in dst_gprs)
            if dst_is_rz or dst_is_dead_gpr:
                dead_atomg_idxs.append(ins.idx)
                dead_atomg_sites.append({
                    "idx": ins.idx,
                    "opcode": ins.opcode_full,
                    "dst": dst_tok,
                    "dst_is_rz": dst_is_rz,
                })

        if dead_atomg_idxs:
            in_loop = any(k.loop_of(i) is not None for i in dead_atomg_idxs)
            findings.append(
                AuditFinding(
                    rule_id="COM-011",
                    severity="high" if (in_loop or len(dead_atomg_idxs) >= 2) else "medium",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=(dead_atomg_idxs[0], dead_atomg_idxs[-1] + 1),
                    insn_indices=dead_atomg_idxs,
                    title="Dead-Destination ATOMG Reduction (Use Fire-and-Forget REDG)",
                    detail=(
                        f"{len(dead_atomg_idxs)} ATOMG reduction(s) discard their return value "
                        "(RZ or dead GPR). Replace with fire-and-forget REDG (49.61 Gops/s vs "
                        "contended ATOMG 1.54-5.37 Gops/s; 2.54x isolated / 3.57x combined with "
                        "0 CCTL.IVALL, Note #025)."
                    ),
                    estimated_impact="2.54x..3.57x atomic reduction throughput",
                    recommended_pass=None,
                    metadata={
                        "kind": "atomg_dead_dst_use_redg",
                        "count": len(dead_atomg_idxs),
                        "in_loop": in_loop,
                        "sites": dead_atomg_sites[:32],
                    },
                )
            )

    return findings


def _parse_imad_wide_srcs(ins: SassInsn) -> tuple[int | None, int | None, int | None] | None:
    """Extract direct non-RZ GPR indices ``(r0, r1, r2)`` for ``IMAD.WIDE Rd, [P,] src0, src1, src2``."""
    if ins.base_op.upper() != "IMAD" or not ins.has_modifier("WIDE"):
        return None
    src_start = 2 if (len(ins.operands) >= 2 and _is_pred_token(ins.operands[1])) else 1
    if len(ins.operands) < src_start + 3:
        return None
    r0 = _direct_non_rz_gpr_token(ins.operands[src_start])
    r1 = _direct_non_rz_gpr_token(ins.operands[src_start + 1])
    r2 = _direct_non_rz_gpr_token(ins.operands[src_start + 2])
    return (r0, r1, r2)


def rule_com_012_imad_wide_bank_conflict(ctx: AuditContext) -> list[AuditFinding]:
    """COM-012: `IMAD.WIDE` Uncached Same-Parity `src0, src1` (`EE`/`OO`) & `src2` Non-Dedup (#024)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("common", {})
    min_conflicts = int(cfg.get("imad_wide_min_conflicts", 1))

    spans: list[tuple[tuple[int, int] | None, set[int]]] = (
        [((lp.start, lp.end), set(lp.body_insns)) for lp in k.loops]
        if k.loops
        else [(None, set(range(k.tail)))]
    )

    findings: list[AuditFinding] = []
    # Pre-check which indices actually hold IMAD.WIDE so spans with zero IMAD.WIDE finish in O(1)
    imad_wide_idxs = {
        ins.idx
        for ins in k.insns
        if ins.base_op.upper() == "IMAD" and ins.has_modifier("WIDE") and ins.guard != "@!PT"
    }
    if not imad_wide_idxs:
        return []

    for win, span_set in spans:
        target_imad = span_set & imad_wide_idxs
        if not target_imad:
            continue
        ee_count = 0
        oo_count = 0
        src2_non_dedup_count = 0
        conflict_idxs: list[int] = []
        conflict_sites: list[dict[str, Any]] = []

        blk_ranges = (
            [
                (blk.start, blk.end)
                for blk in k.blocks
                if any(blk.start <= idx < blk.end for idx in target_imad)
            ]
            if k.blocks
            else [(0, len(k.insns))]
        )
        for b_start, b_end in blk_ranges:
            # Track live 6-entry RFC state (slot, bank) -> reg to distinguish uncached vs RFC-hit
            rfc_live: dict[tuple[int, int], int] = {}
            for i in range(b_start, b_end):
                ins = k.insns[i]
                if ins.guard == "@!PT":
                    if ins.ctrl is not None and not ins.ctrl.yield_flag:
                        rfc_live.clear()
                    continue

                if i in span_set and ins.base_op.upper() == "IMAD" and ins.has_modifier("WIDE"):
                    parsed = _parse_imad_wide_srcs(ins)
                    if parsed is not None:
                        r0, r1, r2 = parsed
                        if r2 is not None:
                            r0_cached = r0 is not None and rfc_live.get((0, r0 % 2)) == r0
                            r1_cached = r1 is not None and rfc_live.get((1, r1 % 2)) == r1
                            r2_lo_cached = rfc_live.get((2, r2 % 2)) == r2
                            r2_hi = r2 + 1
                            r2_hi_cached = r2_hi < 255 and rfc_live.get((2, r2_hi % 2)) == r2_hi

                            reasons: list[str] = []
                            # (1) Uncached same-parity src0, src1 (EE or OO; hardware dedups src0 == src1)
                            if r0 is not None and r1 is not None and r0 != r1 and (r0 % 2 == r1 % 2):
                                bank = r0 % 2
                                r2_bank_cached = r2_lo_cached if (r2 % 2 == bank) else r2_hi_cached
                                if not (r0_cached or r1_cached or r2_bank_cached):
                                    if bank == 0:
                                        ee_count += 1
                                        reasons.append("uncached_EE")
                                    else:
                                        oo_count += 1
                                        reasons.append("uncached_OO")

                            # (2) src0/1 in {src2, src2+1} non-dedup RF bank collision
                            src2_pair = {r2, r2_hi} if r2_hi < 255 else {r2}
                            ovl0 = (
                                r0 is not None
                                and r0 in src2_pair
                                and not r0_cached
                                and not (r2_lo_cached if r0 == r2 else r2_hi_cached)
                            )
                            ovl1 = (
                                r1 is not None
                                and r1 in src2_pair
                                and not r1_cached
                                and not (r2_lo_cached if r1 == r2 else r2_hi_cached)
                            )
                            if ovl0 or ovl1:
                                src2_non_dedup_count += 1
                                reasons.append("src2_non_dedup")

                            if reasons:
                                conflict_idxs.append(i)
                                conflict_sites.append({
                                    "idx": i,
                                    "opcode": ins.opcode_full,
                                    "src0": f"R{r0}" if r0 is not None else None,
                                    "src1": f"R{r1}" if r1 is not None else None,
                                    "src2_pair": f"R{r2}:R{r2_hi}",
                                    "reasons": reasons,
                                })

                # Advance 6-entry RFC state for ins
                gp = ins.guard_pred()
                is_cond = gp is not None and gp[0] not in ("PT", "UPT")
                has_y1 = ins.ctrl is None or ins.ctrl.yield_flag
                src_slots = extract_rfc_src_slots(ins)
                for slot, reg, is_reuse in src_slots:
                    key = (slot, reg % 2)
                    if not is_cond and not is_reuse:
                        rfc_live.pop(key, None)
                    elif not is_cond and key in rfc_live and rfc_live[key] != reg:
                        rfc_live.pop(key, None)
                if has_y1:
                    for slot, reg, is_reuse in src_slots:
                        if is_reuse:
                            rfc_live[(slot, reg % 2)] = reg
                if ins.ctrl is not None and not ins.ctrl.yield_flag:
                    rfc_live.clear()

        if len(conflict_idxs) < min_conflicts:
            continue

        same_parity_total = ee_count + oo_count
        severity = "high" if (len(conflict_idxs) >= 4 or (win is not None and len(conflict_idxs) >= 2)) else "medium"
        findings.append(
            AuditFinding(
                rule_id="COM-012",
                severity=severity,
                arch=ctx.arch,
                kernel=k.name,
                window=win or (conflict_idxs[0], conflict_idxs[-1] + 1),
                insn_indices=sorted(conflict_idxs),
                title="IMAD.WIDE Uncached Same-Parity / src2 Non-Dedup RF Bank Conflict",
                detail=(
                    f"{len(conflict_idxs)} IMAD.WIDE instruction(s) incur RF bank conflicts "
                    f"(uncached same-parity={same_parity_total} [EE={ee_count}, OO={oo_count}], "
                    f"src0/1==src2 non-dedup={src2_non_dedup_count}). Uncached EE/OO hits a "
                    "3-on-1 bank wall (+25%, 5c vs 4c) and Blackwell performs zero deduplication "
                    "of src0/1 against 64-bit src2:src2+1; pair opposite-parity EO/OE first, warm "
                    ".reuse, or use UR operands (Note #024)."
                ),
                estimated_impact="+8..25% IMAD.WIDE throughput (5c -> 4c)",
                recommended_pass="rewrite:reuse-inject",
                metadata={
                    "kind": "imad_wide_rf_bank_conflict",
                    "total_conflicts": len(conflict_idxs),
                    "same_parity_count": same_parity_total,
                    "ee_count": ee_count,
                    "oo_count": oo_count,
                    "src2_non_dedup_count": src2_non_dedup_count,
                    "sites": conflict_sites[:32],
                },
            )
        )

    return findings


def rule_com_013_urf_128b_quad_conflict(ctx: AuditContext) -> list[AuditFinding]:
    """COM-013: 128-Bit Aligned Quad URF (`UR[4k:4k+3]`, `T_SM120=max(1,#q)`, `T_B300=max(2,#q)`, `UMOV=1c`, RD10)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("common", {})
    is_b300 = canonical_arch(ctx.arch) in SM103A_FAMILY
    min_quads = int(cfg.get("urf_quad_min_quads", 3 if is_b300 else 2))

    spans: list[tuple[tuple[int, int] | None, list[int]]] = (
        [((lp.start, lp.end), list(lp.body_insns)) for lp in k.loops]
        if k.loops
        else [(None, list(range(k.tail)))]
    )

    findings: list[AuditFinding] = []
    for win, idxs in spans:
        sites: list[dict[str, Any]] = []
        offending: list[int] = []
        max_quads = 0
        two_q = 0
        three_q = 0

        for i in idxs:
            ins = k.insns[i]
            op_up = ins.base_op.upper()
            if op_up not in _UNIFORM_ALU_QUAD_OPS or ins.guard == "@!PT":
                continue

            src_urs = [u for u in ins.src_ugprs() if 0 <= u < 64]
            if not src_urs:
                continue

            # Expand 64-bit uniform source pairs (matching cubit cr19 N-URF1):
            # - `.64`/`.U64`/`.S64` on UMOV/USEL/UIADD3/UISETP/UIMNMX expands all source URs
            # - `UIMAD.WIDE` expands ONLY the trailing non-predicate 64-bit addend UR pair
            has_64 = ins.has_modifier("64") or ins.has_modifier("U64") or ins.has_modifier("S64")
            wide_addend_ur: int | None = None
            if op_up == "UIMAD" and ins.has_modifier("WIDE"):
                didx = ins._dst_ugpr_slot()
                for op_idx in range(len(ins.operands) - 1, -1, -1):
                    if didx is not None and op_idx == didx:
                        continue
                    tok = ins.operands[op_idx].strip()
                    if re.fullmatch(r"!?(?:UP|P)(?:T|\d+)", tok, re.IGNORECASE):
                        continue
                    m_add = re.search(r"\bUR(\d+)\b", tok)
                    if m_add:
                        u_add = int(m_add.group(1))
                        if 0 <= u_add < 64:
                            wide_addend_ur = u_add
                    break

            expanded_urs: list[int] = []
            for u in src_urs:
                if u not in expanded_urs:
                    expanded_urs.append(u)
                expand_pair = (has_64 and op_up in _UNIFORM_64B_SRC_PAIR_OPS) or (
                    wide_addend_ur is not None and u == wide_addend_ur
                )
                if expand_pair and u + 1 < 64 and (u + 1) not in expanded_urs:
                    expanded_urs.append(u + 1)

            if len(expanded_urs) < 2:
                continue

            quads = sorted({u >> 2 for u in expanded_urs})
            q_cnt = len(quads)
            if q_cnt >= min_quads:
                offending.append(i)
                max_quads = max(max_quads, q_cnt)
                if q_cnt == 2:
                    two_q += 1
                elif q_cnt >= 3:
                    three_q += 1
                sites.append({
                    "idx": i,
                    "opcode": ins.opcode_full,
                    "src_urs": [f"UR{u}" for u in src_urs],
                    "quads": [f"Q{q}(UR{q * 4}..UR{q * 4 + 3})" for q in quads],
                    "quad_count": q_cnt,
                })

        if not sites:
            continue

        severity = "high" if (max_quads >= 3 or (win is not None and len(sites) >= 2)) else "medium"
        if is_b300:
            law_str = (
                "B300 obeys T_B300 = max(2, #q) (<=2Q hits 0.466 wops/cy; 3Q drops to 0.320, "
                "+45.6% 2Q win; UMOV = 1.0 op/cy; RD10 Y-B300-2); pack operands into <= 2 "
                "aligned quads UR[4k:4k+3]."
            )
            impact = "+45.6% uniform ALU throughput (3c -> 2c on B300)"
        else:
            law_str = (
                "SM120 obeys T_SM120 = max(1, #q) (1Q unlocks 0.851 wops/cy = 2.66x tput, "
                "7.99x pJ_dyn, 1.86x pJ_tot & +30.3% TDP tput on UFFMA_1Q; RD10 Y-SM120-2a); "
                "co-allocate simultaneously read UR operands into the same UR[4k:4k+3] quad."
            )
            impact = "2x..2.66x uniform ALU throughput (2-3c -> 1c on SM120)"
        findings.append(
            AuditFinding(
                rule_id="COM-013",
                severity=severity,
                arch=ctx.arch,
                kernel=k.name,
                window=win or (offending[0], offending[-1] + 1),
                insn_indices=sorted(offending),
                title=f"URF 128-Bit Quad Read-Port Conflict (|{{UR >> 2}}| >= {min_quads})",
                detail=(
                    f"{len(sites)} uniform ALU instruction(s) read operands across >= {min_quads} "
                    f"distinct 128-bit aligned URF quads UR[4k:4k+3] (2-quad={two_q}, >=3-quad={three_q}, "
                    f"max={max_quads} quads). {law_str}"
                ),
                estimated_impact=impact,
                recommended_pass="forge",
                metadata={
                    "kind": "urf_128b_quad_conflict",
                    "min_quads": min_quads,
                    "urf_law": "max(2, #q)" if is_b300 else "max(1, #q)",
                    "site_count": len(sites),
                    "max_quads": max_quads,
                    "two_quad_count": two_q,
                    "three_quad_count": three_q,
                    "sites": sites[:32],
                },
            )
        )

    return findings


# ---------------------------------------------------------------------------
# RD8 (Note #028): Universal R2UR 8/10/12c(Y=0), Scoreboard Arm/DEPBAR.LE S>=4,
# LDGSTS.E.BYPASS WAW, and Post-FIFO LDS_ADDR WAR Rules (COM-014..COM-016)
# ---------------------------------------------------------------------------


def _parse_depbar_le(ins: SassInsn) -> tuple[int, int] | None:
    """Parse ``DEPBAR.LE SBx, imm`` -> ``(sb_index, imm)``."""
    if ins.base_op.upper() != "DEPBAR" or len(ins.operands) < 2:
        return None
    m_sb = _SB_TOKEN_RE.match(ins.operands[0].strip())
    if not m_sb:
        return None
    try:
        imm = int(ins.operands[1].strip(), 0)
    except ValueError:
        return None
    return (int(m_sb.group(1)), imm)


def _consumer_read_ugprs(cons: SassInsn) -> set[int]:
    """Return all UR indices read by ``cons``, expanding 64-bit ``desc[URk]``/``tmem[URk]`` pairs."""
    urs = set(cons.src_ugprs())
    for op in cons.operands:
        for m in _DESC_PAIR_UR_RE.finditer(op):
            u_str = m.group(1) or m.group(2)
            if u_str is not None:
                u = int(u_str)
                if u < 255:
                    urs.add(u)
                if u + 1 < 255:
                    urs.add(u + 1)
        if ".64" in op:
            for m in _UGPR_TOKEN_RE.finditer(op):
                u = int(m.group(1))
                if u < 255:
                    urs.add(u)
                if u + 1 < 255:
                    urs.add(u + 1)
    return urs


def analyze_r2ur_hazards(
    k: KernelIR,
    *,
    udp_floor: int = 8,
    vec_floor: int = 10,
    stage0_floor: int = 12,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Detect Blackwell fixed-latency ``R2UR`` hazards across all 3 consumer tiers (SM120 == B300).

    - Tier-1 UDP (``UIADD3``/``UIMAD``/``ULOP3``/``UISETP``/...): ``>= 8c``
    - Tier-2 Vector / ``UMOV`` (``FFMA``/``IADD3``/``UMOV``/...): ``>= 10c``
    - Tier-3 Stage-0 (``LDCU``/``LDS``/``LDG desc[UR]``/``ARRIVES``/``UTCHMMA``/...): ``>= 12c`` AND ``Y=0``
      (``Y=1`` fails ALL stalls on Stage-0 consumers; RD8 Front U C11).

    Hardware scoreboards ``W0/B0`` DO NOT interlock ``R2UR`` on Blackwell.
    """
    hazards: list[dict[str, Any]] = []
    idxs: list[int] = []
    blk_ranges = (
        [(blk.start, blk.end) for blk in k.blocks]
        if k.blocks
        else [(0, len(k.insns))]
    )

    for b_start, b_end in blk_ranges:
        for i in range(b_start, b_end):
            ins = k.insns[i]
            if ins.base_op.upper() != "R2UR" or ins.ctrl is None or ins.guard == "@!PT":
                continue
            dst_u = set(ins.dst_ugprs())
            if not dst_u:
                continue

            acc_cycles = 0
            saw_y0 = not ins.ctrl.yield_flag
            for j in range(i + 1, b_end):
                prev = k.insns[j - 1]
                acc_cycles += prev.ctrl.stall if prev.ctrl is not None else 1
                if prev.ctrl is not None and not prev.ctrl.yield_flag:
                    saw_y0 = True
                cons = k.insns[j]
                if cons.guard == "@!PT":
                    if acc_cycles >= stage0_floor and saw_y0:
                        break
                    continue

                if dst_u & _consumer_read_ugprs(cons):
                    cons_op = cons.base_op.upper()
                    if cons_op in _R2UR_STAGE0_CONSUMER_OPS:
                        tier = "stage0"
                        req = stage0_floor
                        req_y0 = True
                    elif cons_op in _R2UR_UDP_CONSUMER_OPS:
                        tier = "udp"
                        req = udp_floor
                        req_y0 = False
                    else:
                        tier = "vector"
                        req = vec_floor
                        req_y0 = False

                    violated_cycles = acc_cycles < req
                    violated_y0 = req_y0 and not saw_y0
                    if violated_cycles or violated_y0:
                        relied_sb = ins.ctrl.write_bar is not None
                        hazards.append({
                            "r2ur_idx": i,
                            "consumer_idx": j,
                            "consumer_op": cons.opcode_full,
                            "consumer_kind": tier,
                            "have_cycles": acc_cycles,
                            "required_cycles": req,
                            "require_y0": req_y0,
                            "had_y0": saw_y0,
                            "relied_on_scoreboard": relied_sb,
                            "write_bar": ins.ctrl.write_bar,
                        })
                        idxs.extend([i, j])
                    if tier == "stage0":
                        break

                # Stop if destination UR is unconditionally overwritten before read
                cons_gp = cons.guard_pred()
                is_uncond = cons_gp is None or cons_gp[0] in ("PT", "UPT")
                if is_uncond and dst_u <= set(cons.dst_ugprs()):
                    break
                if acc_cycles >= stage0_floor and saw_y0:
                    break

    return hazards, sorted(set(idxs))


def rule_com_014_scoreboard_arm_and_depbar(ctx: AuditContext) -> list[AuditFinding]:
    """COM-014: Universal `[Wx:Y:S01]->[Bx]`, `DEPBAR.LE S>=4`, `S2UR` `write_bar`, unified `53->54` / `>54` SBx (RD14 LL-4), `R2UR` Stage-0 (#028)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("common", {})
    depbar_min_stall = int(cfg.get("depbar_min_stall", 4))
    sb_max_writes = int(cfg.get("sb_max_consecutive_writes", 54))
    sb_first_n_limit = int(cfg.get("sb_max_loads_before_next_load", max(1, sb_max_writes - 1)))
    r2ur_udp_floor = int(cfg.get("r2ur_udp_floor", 8))
    r2ur_vec_floor = int(cfg.get("r2ur_vec_floor", 10))
    r2ur_stage0_floor = int(cfg.get("r2ur_stage0_floor", 12))

    findings: list[AuditFinding] = []
    blk_by_id = {blk.id: blk for blk in k.blocks}
    blk_ranges = (
        [(blk.start, blk.end, blk.succ) for blk in k.blocks]
        if k.blocks
        else [(0, len(k.insns), ())]
    )

    # (a) Universal Blackwell [Wx:Y:S01] -> [Bx] hazard (0% pass across S2UR/LDCU/S2R/LDS/LDG,
    #     exempting LDGDEPBAR[Wx:Y:S01] -> DEPBAR.LE SBx)
    arm_hazards: list[dict[str, Any]] = []
    arm_idxs: list[int] = []
    seen_arm_edges: set[tuple[int, int, str, int]] = set()
    for b_start, b_end, b_succ in blk_ranges:
        for i in range(b_start, b_end):
            ins = k.insns[i]
            if ins.guard == "@!PT" or ins.ctrl is None:
                continue
            if not (ins.ctrl.yield_flag and ins.ctrl.stall == 1):
                continue
            armed: list[tuple[str, int]] = []
            if ins.ctrl.write_bar is not None:
                armed.append(("W", ins.ctrl.write_bar))
            if ins.ctrl.read_bar is not None:
                armed.append(("R", ins.ctrl.read_bar))
            if not armed:
                continue

            next_indices: list[int] = []
            if i + 1 < b_end:
                next_indices.append(i + 1)
            else:
                for sbid in b_succ:
                    sblk = blk_by_id.get(sbid)
                    if sblk is not None and sblk.start < sblk.end:
                        next_indices.append(sblk.start)

            prod_op = ins.base_op.upper()
            for j in next_indices:
                nxt = k.insns[j]
                if nxt.ctrl is None or nxt.ctrl.wait_mask == 0:
                    continue
                # Exempt LDGDEPBAR[Wx:Y:S01] -> DEPBAR.LE SBx (async group tracking, RD8 Front T C8)
                dep_parsed = _parse_depbar_le(nxt) if prod_op == "LDGDEPBAR" else None
                for bar_kind, bar_num in armed:
                    if dep_parsed is not None and dep_parsed[0] == bar_num:
                        continue
                    if nxt.ctrl.wait_mask & (1 << bar_num):
                        edge_key = (i, j, bar_kind, bar_num)
                        if edge_key not in seen_arm_edges:
                            seen_arm_edges.add(edge_key)
                            arm_hazards.append({
                                "producer_idx": i,
                                "consumer_idx": j,
                                "producer_op": ins.opcode_full,
                                "consumer_op": nxt.opcode_full,
                                "bar_kind": bar_kind,
                                "scoreboard": bar_num,
                            })
                            arm_idxs.extend([i, j])

    if arm_hazards:
        idxs = sorted(set(arm_idxs))
        sample = arm_hazards[0]
        findings.append(
            AuditFinding(
                rule_id="COM-014",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="Universal Blackwell [Wx:Y:S01] -> [Bx] Scoreboard Arm Hazard",
                detail=(
                    f"{len(arm_hazards)} adjacent [Wx/Rx:Y:S01] -> [Bx] scoreboard hazard(s) "
                    f"(e.g. insn {sample['producer_idx']} {sample['producer_op']} "
                    f"[{sample['bar_kind']}{sample['scoreboard']}:Y:S01] -> insn "
                    f"{sample['consumer_idx']} {sample['consumer_op']} [B{sample['scoreboard']}]). "
                    "On BOTH SM120 and B300 at W=1 and W=32 (RD8 Front U C12 / Front T C8), "
                    "[Wx:Y:S01] immediately followed by [Bx] fails 0.0% (100% silent corruption) "
                    "across all variable-latency producers (S2UR/LDCU/S2R/LDS/LDG); use S01:- "
                    "(Y=0) or >= S02:Y (exempting LDGDEPBAR -> DEPBAR.LE)."
                ),
                estimated_impact="Correctness / 100% silent scoreboard-arm corruption",
                recommended_pass="tune",
                metadata={
                    "kind": "wx_y_s01_to_bx_hazard",
                    "hazard_count": len(arm_hazards),
                    "hazards": arm_hazards[:32],
                },
            )
        )

    # (b) Unconditional DEPBAR.LE S >= 4 (BOTH Y=0 AND Y=1; S03:Y corrupts 12.5-55% at W=32!)
    bad_depbar_sites: list[dict[str, Any]] = []
    bad_depbar_idxs: list[int] = []
    for ins in k.insns:
        if ins.guard == "@!PT" or ins.ctrl is None:
            continue
        if ins.base_op.upper() != "DEPBAR":
            continue
        if ins.ctrl.stall < depbar_min_stall:
            parsed = _parse_depbar_le(ins)
            bad_depbar_idxs.append(ins.idx)
            bad_depbar_sites.append({
                "idx": ins.idx,
                "opcode": ins.opcode_full,
                "stall": ins.ctrl.stall,
                "yield_flag": ins.ctrl.yield_flag,
                "required_stall": depbar_min_stall,
                "scoreboard": parsed[0] if parsed is not None else None,
                "threshold": parsed[1] if parsed is not None else None,
            })

    if bad_depbar_idxs:
        findings.append(
            AuditFinding(
                rule_id="COM-014",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(bad_depbar_idxs[0], bad_depbar_idxs[-1] + 1),
                insn_indices=bad_depbar_idxs,
                title=f"DEPBAR.LE Stall Below Unconditional Floor (S < {depbar_min_stall})",
                detail=(
                    f"{len(bad_depbar_idxs)} DEPBAR instruction(s) use stall < {depbar_min_stall}. "
                    "At max occupancy W=32 on BOTH SM120 and B300 (RD8 Front T C8), DEPBAR.LE at "
                    "S03 with Y=1 silently corrupts 12.5%-48.8% (SM120) / 38.1%-55.0% (B300) of "
                    "threads, and S01..S03 with Y=0 corrupts 100% even at W=1. Enforce stall >= 4 "
                    "unconditionally for BOTH Y=0 and Y=1."
                ),
                estimated_impact="Correctness / 12.5%-55% silent corruption at W=32",
                recommended_pass="tune",
                metadata={
                    "kind": "depbar_le_stall_below_4",
                    "count": len(bad_depbar_idxs),
                    "required_stall": depbar_min_stall,
                    "sites": bad_depbar_sites[:32],
                },
            )
        )

    # (c) S2UR missing write_bar (variable-latency uniform SR read requires Wx -> Bx)
    s2ur_no_wb_idxs: list[int] = [
        ins.idx
        for ins in k.insns
        if ins.guard != "@!PT"
        and ins.base_op.upper() == "S2UR"
        and ins.ctrl is not None
        and ins.ctrl.write_bar is None
    ]
    if s2ur_no_wb_idxs:
        findings.append(
            AuditFinding(
                rule_id="COM-014",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(s2ur_no_wb_idxs[0], s2ur_no_wb_idxs[-1] + 1),
                insn_indices=s2ur_no_wb_idxs,
                title="Unbarriered S2UR Missing Write Scoreboard (write_bar is None)",
                detail=(
                    f"{len(s2ur_no_wb_idxs)} S2UR instruction(s) omit a write barrier (W-). "
                    "On Blackwell (RD8 Front U C12), S2UR is a variable-latency read that requires "
                    "an explicit write_bar (Wx) with S01:- or >= S02:Y before a downstream [Bx] wait."
                ),
                estimated_impact="Correctness / stale UR read on variable-latency S2UR",
                recommended_pass="tune",
                metadata={
                    "kind": "s2ur_missing_write_bar",
                    "count": len(s2ur_no_wb_idxs),
                    "indices": s2ur_no_wb_idxs[:32],
                },
            )
        )

    # (d) Unified LDG + TLD/TLD4/SULD SBx saturation:
    #     - Hard overflow at > 54 (0x36) consecutive write_bar / read_bar ops to a single SBx (RD8 T C4, RD11 AA)
    #     - RD14 LL-4 / LL-S3 FIRST_N 53->54 cross-barrier freeze: reaching 54 unified variable-latency loads
    #       (LDG + TLD/TLD4/TEX/SULD + LDS/LDC/...) on SBx freezes the VERY NEXT variable-latency load even
    #       onto an EMPTY barrier SBy before draining SBx! Safe cap when ANY load follows = 53 (54 ok only if
    #       no variable-latency load follows before draining SBx).
    overflow_sites: list[dict[str, Any]] = []
    overflow_idxs: list[int] = []
    first_n_sites: list[dict[str, Any]] = []
    first_n_idxs: list[int] = []
    if k.blocks:
        num_b = len(k.blocks)
        in_pend = [[0] * 6 for _ in range(num_b)]
        out_pend = [[0] * 6 for _ in range(num_b)]
        in_lpend = [[0] * 6 for _ in range(num_b)]
        out_lpend = [[0] * 6 for _ in range(num_b)]
        cap_v = sb_max_writes + 64
        # Forward monotone dataflow over non-back-edge CFG edges (avoids FP on small bounded loops
        # while catching multi-block and diamond-in-loop >54 SBx overflows & FIRST_N 53->54 freezes!)
        back_edges: set[tuple[int, int]] = set()
        for lp in k.loops:
            hdr_blk = k.block_of(lp.header)
            if hdr_blk is None:
                continue
            for be_idx in lp.backedges:
                be_blk = k.block_of(be_idx)
                if be_blk is not None:
                    back_edges.add((be_blk.id, hdr_blk.id))

        changed_sb = True
        iters_sb = 0
        while changed_sb and iters_sb < num_b + 8:
            changed_sb = False
            iters_sb += 1
            for blk in k.blocks:
                b = blk.id
                merged = [0] * 6
                merged_l = [0] * 6
                for p_id in blk.pred:
                    if 0 <= p_id < num_b and (p_id, b) not in back_edges:
                        for sb in range(6):
                            if out_pend[p_id][sb] > merged[sb]:
                                merged[sb] = out_pend[p_id][sb]
                            if out_lpend[p_id][sb] > merged_l[sb]:
                                merged_l[sb] = out_lpend[p_id][sb]
                if merged != in_pend[b] or merged_l != in_lpend[b]:
                    in_pend[b] = merged
                    in_lpend[b] = merged_l
                    changed_sb = True
                pend = list(merged)
                lpend = list(merged_l)
                for i in range(blk.start, blk.end):
                    ins = k.insns[i]
                    if ins.ctrl is None:
                        continue
                    if ins.ctrl.wait_mask:
                        wm = ins.ctrl.wait_mask
                        for sb in range(6):
                            if wm & (1 << sb):
                                pend[sb] = 0
                                lpend[sb] = 0
                    dep_parsed = _parse_depbar_le(ins)
                    if dep_parsed is not None and ins.guard != "@!PT":
                        dsb, dk = dep_parsed
                        pend[dsb] = 0 if dk == 0 else min(pend[dsb], dk)
                        lpend[dsb] = 0 if dk == 0 else min(lpend[dsb], dk)
                    if ins.guard == "@!PT":
                        continue
                    op_u = ins.base_op.upper()
                    is_uload = op_u in _SB_UNIFIED_LOAD_OPS
                    wb = ins.ctrl.write_bar
                    rb = ins.ctrl.read_bar
                    if wb is not None and 0 <= wb < 6:
                        pend[wb] = min(cap_v, pend[wb] + 1)
                        if is_uload:
                            lpend[wb] = min(cap_v, lpend[wb] + 1)
                    if rb is not None and 0 <= rb < 6 and rb != wb:
                        pend[rb] = min(cap_v, pend[rb] + 1)
                if pend != out_pend[b] or lpend != out_lpend[b]:
                    out_pend[b] = pend
                    out_lpend[b] = lpend
                    changed_sb = True

        for blk in k.blocks:
            b = blk.id
            pend = list(in_pend[b])
            lpend = list(in_lpend[b])
            max_seen = [0] * 6
            overflow_at: list[int | None] = [None] * 6
            sb_ops_seen: list[set[str]] = [set() for _ in range(6)]
            first_n_flagged_sb: set[int] = set()
            for i in range(blk.start, blk.end):
                ins = k.insns[i]
                if ins.ctrl is None:
                    continue
                if ins.ctrl.wait_mask:
                    wm = ins.ctrl.wait_mask
                    for sb in range(6):
                        if wm & (1 << sb):
                            pend[sb] = 0
                            lpend[sb] = 0
                            sb_ops_seen[sb].clear()
                            first_n_flagged_sb.discard(sb)
                dep_parsed = _parse_depbar_le(ins)
                if dep_parsed is not None and ins.guard != "@!PT":
                    dsb, dk = dep_parsed
                    pend[dsb] = 0 if dk == 0 else min(pend[dsb], dk)
                    lpend[dsb] = 0 if dk == 0 else min(lpend[dsb], dk)
                    if dk == 0:
                        sb_ops_seen[dsb].clear()
                        first_n_flagged_sb.discard(dsb)
                if ins.guard == "@!PT":
                    continue
                op_u = ins.base_op.upper()
                is_uload = op_u in _SB_UNIFIED_LOAD_OPS
                wb = ins.ctrl.write_bar
                rb = ins.ctrl.read_bar

                # Check RD14 LL-4 FIRST_N 53->54 cross-barrier freeze BEFORE issuing this load:
                # If any SBx already holds >= 54 unified pending loads and this subsequent variable-latency
                # load targets a DIFFERENT barrier (or W-), it freezes even onto an empty SBy!
                if is_uload:
                    for sat_sb in range(6):
                        if (
                            lpend[sat_sb] >= sb_max_writes
                            and wb != sat_sb
                            and sat_sb not in first_n_flagged_sb
                        ):
                            first_n_flagged_sb.add(sat_sb)
                            first_n_idxs.append(i)
                            first_n_sites.append({
                                "saturated_sb": sat_sb,
                                "saturated_load_count": lpend[sat_sb],
                                "safe_non_stalling_limit": sb_first_n_limit,
                                "next_load_idx": i,
                                "next_load_op": ins.opcode_full,
                                "next_load_sb": wb,
                                "unified_load_ops": sorted(sb_ops_seen[sat_sb] | {op_u}),
                                "block_range": [blk.start, blk.end],
                            })

                bars_here = [sb for sb in (wb, rb) if sb is not None and 0 <= sb < 6]
                for sb in dict.fromkeys(bars_here):
                    pend[sb] += 1
                    if is_uload and sb == wb:
                        lpend[sb] += 1
                        sb_ops_seen[sb].add(op_u)
                    if pend[sb] > max_seen[sb]:
                        max_seen[sb] = pend[sb]
                    if pend[sb] > sb_max_writes and overflow_at[sb] is None:
                        overflow_at[sb] = i
            for sb in range(6):
                if max_seen[sb] > sb_max_writes:
                    ov_i = overflow_at[sb] if overflow_at[sb] is not None else blk.start
                    overflow_sites.append({
                        "scoreboard": sb,
                        "max_consecutive_writes": max_seen[sb],
                        "limit": sb_max_writes,
                        "first_overflow_idx": ov_i,
                        "unified_load_ops": sorted(sb_ops_seen[sb]),
                        "block_range": [blk.start, blk.end],
                    })
                    overflow_idxs.append(ov_i)
    else:
        for b_start, b_end, _b_succ in blk_ranges:
            pending = [0] * 6
            lpend = [0] * 6
            max_seen = [0] * 6
            overflow_at = [None] * 6
            sb_ops_seen = [set() for _ in range(6)]
            first_n_flagged_sb = set()
            for i in range(b_start, b_end):
                ins = k.insns[i]
                if ins.ctrl is None:
                    continue
                if ins.ctrl.wait_mask:
                    wm = ins.ctrl.wait_mask
                    for sb in range(6):
                        if wm & (1 << sb):
                            pending[sb] = 0
                            lpend[sb] = 0
                            sb_ops_seen[sb].clear()
                            first_n_flagged_sb.discard(sb)
                dep_parsed = _parse_depbar_le(ins)
                if dep_parsed is not None and ins.guard != "@!PT":
                    dsb, dk = dep_parsed
                    pending[dsb] = 0 if dk == 0 else min(pending[dsb], dk)
                    lpend[dsb] = 0 if dk == 0 else min(lpend[dsb], dk)
                    if dk == 0:
                        sb_ops_seen[dsb].clear()
                        first_n_flagged_sb.discard(dsb)
                if ins.guard == "@!PT":
                    continue
                op_u = ins.base_op.upper()
                is_uload = op_u in _SB_UNIFIED_LOAD_OPS
                wb = ins.ctrl.write_bar
                rb = ins.ctrl.read_bar

                if is_uload:
                    for sat_sb in range(6):
                        if (
                            lpend[sat_sb] >= sb_max_writes
                            and wb != sat_sb
                            and sat_sb not in first_n_flagged_sb
                        ):
                            first_n_flagged_sb.add(sat_sb)
                            first_n_idxs.append(i)
                            first_n_sites.append({
                                "saturated_sb": sat_sb,
                                "saturated_load_count": lpend[sat_sb],
                                "safe_non_stalling_limit": sb_first_n_limit,
                                "next_load_idx": i,
                                "next_load_op": ins.opcode_full,
                                "next_load_sb": wb,
                                "unified_load_ops": sorted(sb_ops_seen[sat_sb] | {op_u}),
                                "block_range": [b_start, b_end],
                            })

                bars_here = [sb for sb in (wb, rb) if sb is not None and 0 <= sb < 6]
                for sb in dict.fromkeys(bars_here):
                    pending[sb] += 1
                    if is_uload and sb == wb:
                        lpend[sb] += 1
                        sb_ops_seen[sb].add(op_u)
                    if pending[sb] > max_seen[sb]:
                        max_seen[sb] = pending[sb]
                    if pending[sb] > sb_max_writes and overflow_at[sb] is None:
                        overflow_at[sb] = i
            for sb in range(6):
                if max_seen[sb] > sb_max_writes:
                    ov_i = overflow_at[sb] if overflow_at[sb] is not None else b_start
                    overflow_sites.append({
                        "scoreboard": sb,
                        "max_consecutive_writes": max_seen[sb],
                        "limit": sb_max_writes,
                        "first_overflow_idx": ov_i,
                        "unified_load_ops": sorted(sb_ops_seen[sb]),
                        "block_range": [b_start, b_end],
                    })
                    overflow_idxs.append(ov_i)

    if overflow_sites:
        idxs = sorted(set(overflow_idxs))
        worst = max(overflow_sites, key=lambda s: int(s["max_consecutive_writes"]))
        findings.append(
            AuditFinding(
                rule_id="COM-014",
                severity="high",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title=f"Scoreboard Saturation (> {sb_max_writes} / 0x36 Consecutive Ops on Single SBx)",
                detail=(
                    f"{len(overflow_sites)} scoreboard saturation event(s) exceed Blackwell's "
                    f"6 x {sb_max_writes} (0x36) unified LDG+TLD/TLD4/SULD outstanding-op capacity "
                    f"(worst: SB{worst['scoreboard']} accumulated {worst['max_consecutive_writes']} "
                    "consecutive write_bar/read_bar ops without wait). Exceeding 54 ops on any SB0..SB5 "
                    "triggers a razor-sharp issue cliff on BOTH SM120 (+683..723c) and B300 (+813..853c); "
                    "stripe ops across free scoreboards (keeping <= 53 per SBx when more loads follow, "
                    "e.g. W4=32, W5=32 -> 3.68x SM120 / 4.09x B300 issue rescue, RD8/RD11 AA, RD14 LL-4)."
                ),
                estimated_impact="3.68x (SM120) / 4.09x (B300) issue-time rescue via W4/W5 striping",
                recommended_pass="rewrite:sb-balance",
                metadata={
                    "kind": "scoreboard_capacity_overflow",
                    "limit": sb_max_writes,
                    "site_count": len(overflow_sites),
                    "sites": overflow_sites[:32],
                },
            )
        )

    if first_n_sites:
        idxs = sorted(set(first_n_idxs))
        s0 = first_n_sites[0]
        next_sb_str = f"SB{s0['next_load_sb']}" if s0["next_load_sb"] is not None else "W-"
        findings.append(
            AuditFinding(
                rule_id="COM-014",
                severity="high",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title=f"Unified SBx FIRST_N {sb_first_n_limit}->{sb_max_writes} Cross-Barrier Load Freeze",
                detail=(
                    f"{len(first_n_sites)} cross-barrier saturation freeze(s) detected: after "
                    f"SB{s0['saturated_sb']} reaches {s0['saturated_load_count']} pending unified "
                    f"LDG/TLD/TLD4/SULD loads ({', '.join(s0['unified_load_ops'])}), subsequent load "
                    f"`{s0['next_load_op']}` onto {next_sb_str} (insn {s0['next_load_idx']}) freezes "
                    "before SBx is drained! On Blackwell (RD14 LL-4 / LL-S3), LDG and TLD/TLD4/SULD "
                    "share one SBx counter and issuing the 54th load freezes the VERY NEXT load even "
                    "onto an EMPTY barrier (+429..+495c cliff); cap each SBx at <= 53 pending loads "
                    "whenever any subsequent load follows before draining (54 is safe only if no load follows)."
                ),
                estimated_impact="Avoids +429..+495c cross-barrier FIRST_N 53->54 freeze",
                recommended_pass="rewrite:sb-balance",
                metadata={
                    "kind": "scoreboard_first_n_53_freeze",
                    "safe_limit": sb_first_n_limit,
                    "hard_limit": sb_max_writes,
                    "site_count": len(first_n_sites),
                    "sites": first_n_sites[:32],
                },
            )
        )

    # (e) Universal R2UR 8c(UDP) / 10c(Vec) / 12c(Y=0 Stage-0) fixed-latency hazard (SM120 & B300)
    r2ur_hazards, r2ur_idxs = analyze_r2ur_hazards(
        k,
        udp_floor=r2ur_udp_floor,
        vec_floor=r2ur_vec_floor,
        stage0_floor=r2ur_stage0_floor,
    )
    if r2ur_hazards:
        sb_cnt = sum(1 for h in r2ur_hazards if h["relied_on_scoreboard"])
        stage0_cnt = sum(1 for h in r2ur_hazards if h["consumer_kind"] == "stage0")
        findings.append(
            AuditFinding(
                rule_id="COM-014",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(r2ur_idxs[0], r2ur_idxs[-1] + 1),
                insn_indices=r2ur_idxs,
                title="R2UR Fixed-Latency Hazard (<8c UDP / <10c Vec / <12c Y=0 Stage-0)",
                detail=(
                    f"{len(r2ur_hazards)} R2UR -> consumer edge(s) violate Blackwell's universal "
                    f"fixed-latency R2UR floors ({r2ur_udp_floor}c UDP / {r2ur_vec_floor}c Vector / "
                    f"{r2ur_stage0_floor}c with Y=0 for Tier-3 Stage-0 consumers LDCU/LDS/LDG desc[UR]/"
                    f"ARRIVES/UTCHMMA; stage0_hazards={stage0_cnt}, relied_on_scoreboard={sb_cnt}). "
                    "Hardware scoreboards W0/B0 DO NOT interlock R2UR on SM120 or B300, and Y=1 fails "
                    "all stalls on Stage-0 consumers (Note #020, RD8 Front U C11)."
                ),
                estimated_impact="Correctness / silent stale UR corruption",
                recommended_pass="tune",
                metadata={
                    "kind": "r2ur_stall_hazard",
                    "hazard_count": len(r2ur_hazards),
                    "stage0_hazard_count": stage0_cnt,
                    "hazards": r2ur_hazards[:32],
                },
            )
        )

    return findings


def _parse_smem_dest_token(operand: str) -> tuple[str, int, tuple[str, ...]] | None:
    """Parse ``[base ± offset]`` -> ``(canonical_base, signed_offset, base_regs)``."""
    m = _SMEM_DEST_RE.search(operand)
    if not m:
        return None
    base = re.sub(r"\s+", "", m.group(1)).upper()
    sign = m.group(2)
    off_s = m.group(3)
    off = 0
    if off_s:
        off = int(off_s, 0)
        if sign == "-":
            off = -off
    regs: set[str] = set()
    for mr in _GPR_TOKEN_RE.finditer(base):
        rn = int(mr.group(1))
        if rn < 255:
            regs.add(f"R{rn}")
    for mu in _UGPR_TOKEN_RE.finditer(base):
        un = int(mu.group(1))
        if un < 255:
            regs.add(f"UR{un}")
    return (base, off, tuple(sorted(regs)))


def rule_com_015_ldgsts_bypass_waw(ctx: AuditContext) -> list[AuditFinding]:
    """COM-015: Single-Buffered `LDGSTS.E.BYPASS` SMEM WAW Across `LDGDEPBAR` + `DEPBAR.LE k>=1` (#028)."""
    k = ctx.kernel
    if not k.insns:
        return []

    has_bypass = any(
        ins.base_op.upper() == "LDGSTS" and ins.has_modifier("BYPASS") and ins.guard != "@!PT"
        for ins in k.insns
    )
    if not has_bypass:
        return []

    def simulate_span(
        idxs: list[int], *, is_loop: bool
    ) -> list[dict[str, Any]]:
        # Check whether this span has any DEPBAR.LE SBx, k (k >= 1)
        depbar_ge1_sbs: dict[int, list[int]] = {}
        for i in idxs:
            ins = k.insns[i]
            if ins.guard == "@!PT":
                continue
            dp = _parse_depbar_le(ins)
            if dp is not None and dp[1] >= 1:
                depbar_ge1_sbs.setdefault(dp[0], []).append(i)
        if not depbar_ge1_sbs:
            return []

        reg_ver: dict[str, int] = {}
        # cur_group holds {(base, ver_tuple, off): (first_idx, raw_operand)}
        cur_group: dict[tuple[str, tuple[int, ...], int], tuple[int, str]] = {}
        inflight: list[list[dict[tuple[str, tuple[int, ...], int], tuple[int, str]]]] = [
            [] for _ in range(6)
        ]
        found: list[dict[str, Any]] = []
        seen_keys: set[tuple[int, int, str, int, int]] = set()

        passes = 2 if is_loop else 1
        for pass_num in range(passes):
            for i in idxs:
                ins = k.insns[i]
                if ins.guard == "@!PT":
                    continue
                op = ins.base_op.upper()

                # Normal wait_mask drains SBx to 0 before instruction execution
                if ins.ctrl is not None and ins.ctrl.wait_mask:
                    wm = ins.ctrl.wait_mask
                    for sb in range(6):
                        if wm & (1 << sb):
                            inflight[sb].clear()

                if op == "LDGSTS" and ins.has_modifier("BYPASS") and ins.operands:
                    parsed = _parse_smem_dest_token(ins.operands[0])
                    if parsed is not None:
                        base, off, base_regs = parsed
                        ver_tup = tuple(reg_ver.get(r, 0) for r in base_regs)
                        tok_key = (base, ver_tup, off)
                        # Check collision against ANY still-in-flight group on an SBx using DEPBAR.LE k>=1
                        for sb, dep_idxs in depbar_ge1_sbs.items():
                            for grp in inflight[sb]:
                                if tok_key in grp:
                                    prev_idx, raw_op = grp[tok_key]
                                    sig = (prev_idx, i, base, off, sb)
                                    if sig not in seen_keys:
                                        seen_keys.add(sig)
                                        found.append({
                                            "first_ldgsts_idx": prev_idx,
                                            "second_ldgsts_idx": i,
                                            "depbar_indices": list(dep_idxs[:4]),
                                            "scoreboard": sb,
                                            "smem_base": base,
                                            "smem_offset": off,
                                            "smem_operand": raw_op,
                                            "cross_iteration": pass_num > 0,
                                        })
                        cur_group.setdefault(tok_key, (i, ins.operands[0].strip()))
                elif op == "LDGDEPBAR":
                    sb = (
                        ins.ctrl.write_bar
                        if (ins.ctrl is not None and ins.ctrl.write_bar is not None)
                        else 0
                    )
                    if 0 <= sb < 6 and cur_group:
                        inflight[sb].append(dict(cur_group))
                        cur_group.clear()
                elif op == "DEPBAR":
                    dp = _parse_depbar_le(ins)
                    if dp is not None:
                        dsb, dk = dp
                        if dk == 0:
                            inflight[dsb].clear()
                        elif dk > 0 and len(inflight[dsb]) > dk:
                            inflight[dsb] = inflight[dsb][-dk:]

                # Track updates to GPR/UR address registers (ping-pong XOR / ring stride)
                for r in ins.dst_gprs():
                    rk = f"R{r}"
                    reg_ver[rk] = reg_ver.get(rk, 0) + 1
                for u in ins.dst_ugprs():
                    uk = f"UR{u}"
                    reg_ver[uk] = reg_ver.get(uk, 0) + 1

        return found

    hazards: list[dict[str, Any]] = []
    seen_global: set[tuple[int, int, str, int, int]] = set()

    def _add_hazards(items: list[dict[str, Any]]) -> None:
        for h in items:
            sig = (
                int(h["first_ldgsts_idx"]),
                int(h["second_ldgsts_idx"]),
                str(h["smem_base"]),
                int(h["smem_offset"]),
                int(h["scoreboard"]),
            )
            if sig not in seen_global:
                seen_global.add(sig)
                hazards.append(h)

    loop_covered: set[int] = set()
    for lp in k.loops:
        loop_covered.update(lp.body_insns)
        _add_hazards(simulate_span(list(lp.body_insns), is_loop=True))

    # Also check straight-line blocks outside loops (or whole kernel blocks if no loops)
    blk_ranges = (
        [(blk.start, blk.end) for blk in k.blocks]
        if k.blocks
        else [(0, len(k.insns))]
    )
    for b_start, b_end in blk_ranges:
        non_loop = [i for i in range(b_start, b_end) if i not in loop_covered]
        if non_loop:
            _add_hazards(simulate_span(non_loop, is_loop=False))

    if not hazards:
        return []

    offending: set[int] = set()
    for h in hazards:
        offending.add(int(h["first_ldgsts_idx"]))
        offending.add(int(h["second_ldgsts_idx"]))
        offending.update(int(x) for x in h["depbar_indices"])
    idxs = sorted(offending)
    sample = hazards[0]
    return [
        AuditFinding(
            rule_id="COM-015",
            severity="critical",
            arch=ctx.arch,
            kernel=k.name,
            window=(idxs[0], idxs[-1] + 1),
            insn_indices=idxs,
            title="Single-Buffered LDGSTS.E.BYPASS SMEM WAW Across DEPBAR.LE k>=1",
            detail=(
                f"{len(hazards)} single-buffered LDGSTS.E.BYPASS SMEM WAW hazard(s) detected "
                f"(e.g. {sample['smem_operand']} reused across LDGDEPBAR + DEPBAR.LE "
                f"SB{sample['scoreboard']}, k>=1). On BOTH SM120 and B300 (RD8 Front S C8 / "
                "Note #028), overlapping LDGSTS.E.BYPASS (cp.async.cg) into the same SMEM "
                "address with wait_group >= 1 silently corrupts 100% (4,096/4,096) of SMEM words; "
                "use strictly disjoint double/ring-buffered SMEM slots, DEPBAR.LE SBx, 0, or "
                "LDGSTS.E (.ca without .BYPASS)."
            ),
            estimated_impact="Correctness / 100% (4,096/4,096) silent SMEM corruption",
            recommended_pass=None,
            metadata={
                "kind": "ldgsts_bypass_smem_waw",
                "hazard_count": len(hazards),
                "hazards": hazards[:32],
            },
        )
    ]


def _extract_lds_addr_gprs(ins: SassInsn) -> set[int]:
    """Return GPR indices used inside the SMEM address bracket ``[...]`` of ``LDS``."""
    out: set[int] = set()
    for op in ins.operands[1:]:
        s = op.strip()
        if s.lower().startswith(("c[", "tmem[", "desc[", "gdesc[", "idesc[")):
            continue
        lb = s.find("[")
        rb = s.rfind("]")
        if lb == -1 or rb == -1 or rb <= lb:
            continue
        inner = s[lb + 1 : rb]
        for m in _GPR_TOKEN_RE.finditer(inner):
            r = int(m.group(1))
            if r < 255:
                out.add(r)
    return out


# In-order MIO-LSU instructions sharing the unified MIO FIFO with LDS:
# an unconditional subsequent op in this set arming read_bar/write_bar drains
# all earlier LDS address reads from the MIO FIFO once waited on (B<x>).
_INORDER_MIO_LSU_OPS = frozenset({
    "LDS", "LDSM", "STS", "STSM", "LDG", "STG", "LDL", "STL",
})


def _is_unconditional_insn(ins: SassInsn) -> bool:
    if ins.guard is None:
        return True
    gp = ins.guard_pred()
    return gp is not None and gp[0] in ("PT", "UPT") and not gp[1]


def rule_com_016_lds_addr_post_fifo_war(ctx: AuditContext) -> list[AuditFinding]:
    """COM-016: Bare `LDS` (`read_bar is None`) Post-FIFO Address GPR WAR Hazard on SM120 & B300 (#028)."""
    k = ctx.kernel
    if not k.insns:
        return []

    if not any(ins.base_op.upper() == "LDS" for ins in k.insns):
        return []

    # Precompute MIO FIFO presence per loop (for loop-carried MIO backlog)
    loop_mio_idxs: dict[int, set[int]] = {}
    loop_slow_mio_idxs: dict[int, set[int]] = {}
    for lp in k.loops:
        m_all: set[int] = set()
        m_slow: set[int] = set()
        for i in lp.body_insns:
            ins_i = k.insns[i]
            if ins_i.guard == "@!PT":
                continue
            op_i = ins_i.base_op.upper()
            if op_i in _MIO_FIFO_OPS:
                m_all.add(i)
            if op_i in _SLOW_MIO_FIFO_OPS:
                m_slow.add(i)
        loop_mio_idxs[id(lp)] = m_all
        loop_slow_mio_idxs[id(lp)] = m_slow

    blk_ranges = (
        [(blk.start, blk.end) for blk in k.blocks]
        if k.blocks
        else [(0, len(k.insns))]
    )

    hazards: list[dict[str, Any]] = []
    offending: set[int] = set()
    any_critical = False

    for b_start, b_end in blk_ranges:
        seen_mio: list[tuple[int, str]] = []
        for i in range(b_start, b_end):
            ins = k.insns[i]
            if ins.guard == "@!PT":
                continue
            op = ins.base_op.upper()

            if op == "LDS" and ins.ctrl is not None and ins.ctrl.read_bar is None:
                lp = k.loop_of(i)
                other_loop_mio = bool(loop_mio_idxs.get(id(lp), set()) - {i}) if lp is not None else False
                has_preceding_mio = bool(seen_mio) or other_loop_mio
                if has_preceding_mio:
                    addr_gprs = _extract_lds_addr_gprs(ins)
                    if addr_gprs:
                        wb = ins.ctrl.write_bar
                        # Track own write_bar PLUS any read_bar/write_bar armed by subsequent
                        # unconditional in-order MIO-LSU ops (MIO batch coalescing).
                        tracked_bars: set[int] = {wb} if wb is not None else set()
                        elapsed_cy = 0
                        for j in range(i + 1, b_end):
                            prev = k.insns[j - 1]
                            elapsed_cy += prev.ctrl.hw_stall() if prev.ctrl is not None else 1
                            nj = k.insns[j]
                            if nj.guard == "@!PT":
                                continue
                            # Waiting on own write_bar or any coalesced later in-order MIO
                            # read_bar/write_bar proves LDS already read its address GPR -> safe
                            if nj.ctrl is not None and any(
                                nj.ctrl.wait_mask & (1 << b) for b in tracked_bars
                            ):
                                break
                            nj_op = nj.base_op.upper()
                            if nj_op == "DEPBAR":
                                dp = _parse_depbar_le(nj)
                                if dp is not None and dp[1] == 0 and dp[0] in tracked_bars:
                                    break
                            if nj_op in ("EXIT", "RET"):
                                break
                            clobbered = sorted(addr_gprs & set(nj.dst_gprs()))
                            # A later LDS/LDSM sits behind this LDS in the same in-order MIO
                            # FIFO and only writes back its destination ~20c later -> no WAR!
                            if clobbered and nj_op not in ("LDS", "LDSM"):
                                has_slow = any(
                                    mop in _SLOW_MIO_FIFO_OPS for _, mop in seen_mio
                                ) or (
                                    lp is not None and bool(loop_slow_mio_idxs.get(id(lp), set()))
                                )
                                site_sev = "critical" if (has_slow or elapsed_cy <= 12) else "high"
                                if site_sev == "critical":
                                    any_critical = True
                                hazards.append({
                                    "lds_idx": i,
                                    "overwriter_idx": j,
                                    "lds_op": ins.opcode_full,
                                    "overwriter_op": nj.opcode_full,
                                    "clobbered_regs": [f"R{r}" for r in clobbered],
                                    "elapsed_cycles": elapsed_cy,
                                    "write_bar": wb,
                                    "preceding_mio_count": len(seen_mio),
                                    "has_slow_mio": has_slow,
                                    "severity": site_sev,
                                })
                                offending.add(i)
                                offending.add(j)
                                break
                            # Subsequent unconditional in-order MIO-LSU op coalesces barrier tracking
                            if (
                                nj_op in _INORDER_MIO_LSU_OPS
                                and nj.ctrl is not None
                                and _is_unconditional_insn(nj)
                            ):
                                if nj.ctrl.read_bar is not None:
                                    tracked_bars.add(nj.ctrl.read_bar)
                                if nj.ctrl.write_bar is not None:
                                    tracked_bars.add(nj.ctrl.write_bar)

            if op in _MIO_FIFO_OPS:
                seen_mio.append((i, op))

    if not hazards:
        return []

    idxs = sorted(offending)
    sample = hazards[0]
    return [
        AuditFinding(
            rule_id="COM-016",
            severity="critical" if any_critical else "high",
            arch=ctx.arch,
            kernel=k.name,
            window=(idxs[0], idxs[-1] + 1),
            insn_indices=idxs,
            title="Bare LDS Post-FIFO Address GPR WAR Hazard (Missing read_bar Rx)",
            detail=(
                f"{len(hazards)} bare LDS instruction(s) (read_bar=None) have address GPR "
                f"overwritten before waiting on their write_bar inside block(s) with preceding "
                f"MIO ops (e.g. insn {sample['lds_idx']} {sample['lds_op']} address "
                f"{','.join(sample['clobbered_regs'])} overwritten at insn "
                f"{sample['overwriter_idx']} {sample['overwriter_op']} after "
                f"{sample['elapsed_cycles']}c). On BOTH SM120 and B300 equally (RD8 Front T C7), "
                "LDS reads its address GPR strictly post-FIFO and corrupts 320/320 (100%) through "
                "S12 behind slow MIO ops; attach read_bar Rx on LDS and wait [Bx] before "
                "overwriting the address GPR (or wait on LDS write_bar)."
            ),
            estimated_impact="Correctness / 100% (320/320) post-FIFO LDS address corruption",
            recommended_pass="tune",
            metadata={
                "kind": "lds_addr_post_fifo_war",
                "hazard_count": len(hazards),
                "hazards": hazards[:32],
            },
        )
    ]


_PREEXIT_STOP_OPS = frozenset({
    "STG", "ATOMG", "REDG", "ATOM", "RED", "UTMASTG", "UTMACMDFLUSH",
    "ST", "CALL", "PREEXIT", "GRIDDEPCONTROL", "ACQBULK",
})
_FSETP_ORDER_CMPS = frozenset({"GEU", "GE", "GTU", "GT", "LTU", "LT", "LEU", "LE"})
_PRED_NUM_RE = re.compile(r"^!?P([0-6])\b")


def _is_pdl_preexit(ins: SassInsn) -> bool:
    op = ins.base_op.upper()
    return op == "PREEXIT" or (op == "GRIDDEPCONTROL" and ins.has_modifier("PREEXIT"))


def _is_redundant_preexit_fence(ins: SassInsn) -> bool:
    op = ins.base_op.upper()
    if op == "MEMBAR":
        return (not ins.has_modifier("CTA")) and (not ins.has_modifier("SYS"))
    if op in ("ERRBAR", "CGAERRBAR"):
        return True
    if op == "CCTL" and ins.has_modifier("IVALL"):
        return True
    return False


def rule_com_017_pdl_preexit_redundant_fence(ctx: AuditContext) -> list[AuditFinding]:
    """COM-017: Redundant `MEMBAR`/`ERRBAR`/`CGAERRBAR`/`CCTL.IVALL` (`__threadfence()`) before PDL `PREEXIT` (RD9 Front Q5a)."""
    k = ctx.kernel
    if not k.insns:
        return []

    if not any(_is_pdl_preexit(ins) for ins in k.insns):
        return []

    cfg = ctx.laws.get("common", {})
    max_window = int(cfg.get("pdl_preexit_fence_window", 8))

    blk_by_id = {blk.id: blk for blk in k.blocks}
    blk_ranges = (
        [(blk.id, blk.start, blk.end) for blk in k.blocks]
        if k.blocks
        else [(0, 0, len(k.insns))]
    )

    sites: list[dict[str, Any]] = []
    offending: set[int] = set()

    for bid, b_start, b_end in blk_ranges:
        for i in range(b_start, b_end):
            ins = k.insns[i]
            if ins.guard == "@!PT" or not _is_pdl_preexit(ins):
                continue

            # Walk backward up to max_window instructions (following a single linear fall-through
            # predecessor if a label sits directly above PREEXIT), stopping at any global store/atomic.
            fences: list[tuple[int, str]] = []
            steps = 0
            cur_bid = bid
            cur_start = b_start
            j = i - 1
            visited_blks: set[int] = {bid}

            while steps < max_window:
                if j < cur_start:
                    cur_blk = blk_by_id.get(cur_bid)
                    if (
                        cur_blk is not None
                        and len(cur_blk.pred) == 1
                        and cur_blk.pred[0] in blk_by_id
                        and cur_blk.pred[0] not in visited_blks
                    ):
                        pblk = blk_by_id[cur_blk.pred[0]]
                        if pblk.succ == (cur_blk.id,) and pblk.end == cur_blk.start:
                            visited_blks.add(pblk.id)
                            cur_bid = pblk.id
                            cur_start = pblk.start
                            j = pblk.end - 1
                            continue
                    break

                prev = k.insns[j]
                j -= 1
                if prev.guard == "@!PT":
                    continue
                steps += 1
                pop = prev.base_op.upper()
                if pop in _PREEXIT_STOP_OPS:
                    break
                if _is_redundant_preexit_fence(prev):
                    fences.append((prev.idx, prev.opcode_full))

            if fences:
                fences.reverse()
                fence_idxs = [idx for idx, _ in fences]
                fence_ops = [op for _, op in fences]
                sites.append({
                    "preexit_idx": i,
                    "preexit_op": ins.opcode_full,
                    "fence_indices": fence_idxs,
                    "fence_ops": fence_ops,
                })
                offending.add(i)
                offending.update(fence_idxs)

    if not sites:
        return []

    idxs = sorted(offending)
    total_fences = sum(len(s["fence_indices"]) for s in sites)
    sample = sites[0]
    return [
        AuditFinding(
            rule_id="COM-017",
            severity="high",
            arch=ctx.arch,
            kernel=k.name,
            window=(idxs[0], idxs[-1] + 1),
            insn_indices=idxs,
            title="Redundant Global Fence Before PDL PREEXIT (+397/+502 ns/kernel)",
            detail=(
                f"{len(sites)} PDL PREEXIT site(s) are immediately preceded by {total_fences} "
                f"redundant global fence instruction(s) with no intervening STG/ATOMG/REDG "
                f"(e.g. {', '.join(sample['fence_ops'])} before {sample['preexit_op']} at insn "
                f"{sample['preexit_idx']}). Placing __threadfence() before "
                "griddepcontrol.launch_dependents (PREEXIT; EXIT;) emits "
                "MEMBAR.{SC,ALL}.GPU + ERRBAR + CGAERRBAR (+ CCTL.IVALL) and wastes "
                "+397 ns/kernel on SM120 / +502 ns/kernel on B300 (-25.4 / -32.2 us over "
                "64-kernel decode, RD9 Front Q5a). Remove the redundant fence: PTX ISA "
                "guarantees dependent ACQBULK waits for primary CTA completion and global "
                "write visibility."
            ),
            estimated_impact="-397 ns/kernel (SM120) / -502 ns/kernel (B300) PDL latency",
            recommended_pass=None,
            metadata={
                "kind": "pdl_preexit_redundant_fence",
                "site_count": len(sites),
                "fence_count": total_fences,
                "sites": sites[:32],
            },
        )
    ]


def _is_f32_lit(tok: str, target: float, hex_bits: int) -> bool:
    s = tok.strip()
    if not s:
        return False
    sl = s.lower()
    if sl.startswith("0x"):
        try:
            return int(sl, 16) == hex_bits
        except ValueError:
            return False
    if sl.endswith("f"):
        sl = sl[:-1]
    try:
        return abs(float(sl) - target) < 1e-6
    except ValueError:
        return False


def _extract_direct_gpr_num(tok: str) -> int | None:
    s = tok.strip()
    if s.startswith(("[", "desc[", "c[", "tmem[", "gdesc[", "idesc[")):
        return None
    m = _DIRECT_GPR_RE.match(s)
    if not m:
        return None
    r = int(m.group(1))
    return None if r >= 255 else r


def _extract_pred_num(tok: str) -> int | None:
    m = _PRED_NUM_RE.match(tok.strip())
    return int(m.group(1)) if m else None


def _match_fsetp_neg126(ins: SassInsn) -> tuple[int, set[tuple[str, bool]]] | None:
    """Match ``FSETP.<cmp> Pd0, Pd1, Rx, -126, ...`` -> ``(rx, expected_guards_for_x_lt_neg126)``."""
    if ins.base_op.upper() != "FSETP" or ins.guard == "@!PT" or len(ins.operands) < 4:
        return None
    cmp_mod = next((m.upper() for m in ins.modifiers if m.upper() in _FSETP_ORDER_CMPS), None)
    if cmp_mod is None:
        return None

    op2 = ins.operands[2].strip()
    op3 = ins.operands[3].strip()
    x_on_left = False
    x_reg: int | None = None
    if _is_f32_lit(op3, -126.0, 0xC2FC0000):
        x_reg = _extract_direct_gpr_num(op2)
        x_on_left = True
    elif _is_f32_lit(op2, -126.0, 0xC2FC0000):
        x_reg = _extract_direct_gpr_num(op3)
        x_on_left = False
    if x_reg is None:
        return None

    if x_on_left:
        neg_for_d0 = cmp_mod in ("GEU", "GE", "GTU", "GT")
    else:
        neg_for_d0 = cmp_mod in ("LEU", "LE", "LTU", "LT")

    guards: set[tuple[str, bool]] = set()
    p0 = _extract_pred_num(ins.operands[0])
    if p0 is not None:
        guards.add((f"P{p0}", neg_for_d0))
    p1 = _extract_pred_num(ins.operands[1])
    if p1 is not None:
        guards.add((f"P{p1}", not neg_for_d0))

    return (x_reg, guards) if guards else None


def rule_com_018_non_ftz_ex2_wrapper(ctx: AuditContext) -> list[AuditFinding]:
    """COM-018: 4-Instruction Non-FTZ `ex2.approx.f32` Wrapper (`FSETP(-126)+FMUL(0.5)+MUFU.EX2+FMUL(y,y)`, RD9 Front P)."""
    k = ctx.kernel
    if not k.insns:
        return []

    if not any(ins.base_op.upper() == "MUFU" and ins.has_modifier("EX2") for ins in k.insns):
        return []
    if not any(ins.base_op.upper() == "FSETP" for ins in k.insns):
        return []

    cfg = ctx.laws.get("common", {})
    max_window = int(cfg.get("non_ftz_ex2_wrapper_window", 48))

    blk_ranges = (
        [(blk.start, blk.end) for blk in k.blocks]
        if k.blocks
        else [(0, len(k.insns))]
    )

    wrappers: list[dict[str, Any]] = []
    offending: set[int] = set()
    matched_ex2_idxs: set[int] = set()

    for b_start, b_end in blk_ranges:
        for i in range(b_start, b_end):
            m1 = _match_fsetp_neg126(k.insns[i])
            if m1 is None:
                continue
            x_reg, expected_guards = m1
            watched_pnums = {int(pname[1:]) for pname, _ in expected_guards}
            end_scan = min(b_end, i + 1 + max_window)

            # Step 2: predicated FMUL Rx_scaled, Rx, 0.5
            step2_idx: int | None = None
            matched_guard: tuple[str, bool] | None = None
            matched_pnum: int | None = None
            x_scaled: int | None = None

            for j in range(i + 1, end_scan):
                nj = k.insns[j]
                if nj.guard == "@!PT":
                    continue
                gp_j = nj.guard_pred()
                if (
                    nj.base_op.upper() == "FMUL"
                    and gp_j in expected_guards
                    and x_reg in nj.src_gprs()
                    and any(_is_f32_lit(op, 0.5, 0x3F000000) for op in nj.operands[1:])
                    and len(nj.dst_gprs()) == 1
                ):
                    step2_idx = j
                    matched_guard = gp_j
                    matched_pnum = int(gp_j[0][1:])
                    x_scaled = nj.dst_gprs()[0]
                    break
                is_uncond = gp_j is None or gp_j[0] in ("PT", "UPT")
                if is_uncond and x_reg in nj.dst_gprs():
                    break
                redef_p = set(nj.dst_preds())
                if redef_p:
                    watched_pnums -= redef_p
                    expected_guards = {g for g in expected_guards if int(g[0][1:]) in watched_pnums}
                    if not watched_pnums:
                        break

            if step2_idx is None or matched_guard is None or matched_pnum is None or x_scaled is None:
                continue

            # Step 3: MUFU.EX2 Ry, Rx_scaled
            step3_idx: int | None = None
            y_reg: int | None = None
            for m in range(step2_idx + 1, end_scan):
                nm = k.insns[m]
                if nm.guard == "@!PT":
                    continue
                if (
                    nm.base_op.upper() == "MUFU"
                    and nm.has_modifier("EX2")
                    and x_scaled in nm.src_gprs()
                    and len(nm.dst_gprs()) == 1
                    and m not in matched_ex2_idxs
                ):
                    step3_idx = m
                    y_reg = nm.dst_gprs()[0]
                    break
                gp_m = nm.guard_pred()
                is_uncond = gp_m is None or gp_m[0] in ("PT", "UPT")
                if is_uncond and x_scaled in nm.dst_gprs():
                    break
                if matched_pnum in nm.dst_preds():
                    break

            if step3_idx is None or y_reg is None:
                continue

            # Step 4: predicated FMUL _, Ry, Ry
            step4_idx: int | None = None
            for q in range(step3_idx + 1, end_scan):
                nq = k.insns[q]
                if nq.guard == "@!PT":
                    continue
                gp_q = nq.guard_pred()
                if (
                    nq.base_op.upper() == "FMUL"
                    and gp_q == matched_guard
                    and len(nq.operands) >= 3
                ):
                    g1 = _extract_direct_gpr_num(nq.operands[1])
                    g2 = _extract_direct_gpr_num(nq.operands[2])
                    if g1 == y_reg and g2 == y_reg:
                        step4_idx = q
                        break
                is_uncond = gp_q is None or gp_q[0] in ("PT", "UPT")
                if is_uncond and y_reg in nq.dst_gprs():
                    break
                if matched_pnum in nq.dst_preds():
                    break

            if step4_idx is not None:
                matched_ex2_idxs.add(step3_idx)
                pred_str = ("!" if matched_guard[1] else "") + matched_guard[0]
                wrappers.append({
                    "fsetp_idx": i,
                    "halve_idx": step2_idx,
                    "ex2_idx": step3_idx,
                    "square_idx": step4_idx,
                    "pred": pred_str,
                    "x_reg": f"R{x_reg}",
                    "y_reg": f"R{y_reg}",
                })
                offending.update((i, step2_idx, step3_idx, step4_idx))

    if not wrappers:
        return []

    idxs = sorted(offending)
    is_b300 = canonical_arch(ctx.arch) in SM103A_FAMILY
    severity = "high" if is_b300 else "medium"
    lp = k.loop_of(idxs[0])
    win = (lp.start, lp.end) if lp is not None else (idxs[0], idxs[-1] + 1)
    sample = wrappers[0]
    return [
        AuditFinding(
            rule_id="COM-018",
            severity=severity,
            arch=ctx.arch,
            kernel=k.name,
            window=win,
            insn_indices=idxs,
            title="Non-FTZ 4-Instruction ex2.approx.f32 Wrapper (FSETP(-126)+FMUL(0.5)+MUFU.EX2+FMUL)",
            detail=(
                f"Detected {len(wrappers)} non-FTZ 4-instruction ex2.approx.f32 halving/squaring "
                f"wrapper(s) (e.g. insns [{sample['fsetp_idx']}, {sample['halve_idx']}, "
                f"{sample['ex2_idx']}, {sample['square_idx']}]: FSETP(-126) -> @{sample['pred']} "
                f"FMUL(0.5) -> MUFU.EX2 -> @{sample['pred']} FMUL({sample['y_reg']},{sample['y_reg']})). "
                "Even on true causal FlashAttention (seq=1024/2048), this 4-insn wrapper costs "
                "-4.72%..-5.33% TFLOPS / +4.96%..+5.80% J on B300 (2x MUFU.EX2) and -1.38% TFLOPS / "
                "+1.7%..+2.1% J on SM120, and opens the (-256.0, -126.0) non-FTZ LUT-bypass trap "
                "(raw MUFU.EX2 early-out triggers at biased_exp >= 0x86 / |x| >= 128.0f, RD9 Front P). "
                "Use `ex2.approx.ftz.f32` / `-ftz=true` / `--use_fast_math` (single raw MUFU.EX2), "
                "unless bit-exact subnormal 2^-127 output is explicitly required."
            ),
            estimated_impact="+4.7..5.3% TFLOPS (B300) / +1.4% TFLOPS (SM120) via single-op MUFU.EX2",
            recommended_pass="forge",
            metadata={
                "kind": "non_ftz_ex2_wrapper",
                "wrapper_count": len(wrappers),
                "wrappers": wrappers[:32],
            },
        )
    ]


_DIRTY_GLOBAL_WRITE_OPS = frozenset({
    "STG", "ATOMG", "REDG", "ATOM", "RED", "UTMASTG", "UBLKRED",
})
_UMEMSETS_CONSUMER_OPS = frozenset({
    "LDS", "LDSM", "STS", "STSM", "UTMASTG", "UBLKCP",
    "UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCMMA", "UTCIMMA",
})
_HEX_LIT_RE = re.compile(r"\b(0x[0-9a-fA-F]+|\d+)\b")


def _is_dirty_global_write(ins: SassInsn) -> bool:
    op = ins.base_op.upper()
    if op in _DIRTY_GLOBAL_WRITE_OPS:
        return True
    if op == "UBLKCP" and ".G.S" in ins.opcode_full.upper():
        return True
    return False


def rule_com_019_cctl_rml2_dirty_discard(ctx: AuditContext) -> list[AuditFinding]:
    """COM-019: P0 `CCTL.E.RML2` (`discard.global.L2`) Silent Dirty-Write Data Obliteration Guard (RD10 Z1, RD12 GG-P5)."""
    k = ctx.kernel
    if not k.insns:
        return []

    rml2_idxs = [
        ins.idx
        for ins in k.insns
        if ins.guard != "@!PT" and ins.base_op.upper() == "CCTL" and ins.has_modifier("RML2")
    ]
    if not rml2_idxs:
        return []

    # Forward CFG dataflow: can ANY dirty global write reach each CCTL.E.RML2?
    dirty_reachable_sites: list[dict[str, Any]] = []
    standalone_idxs: list[int] = []

    if k.blocks:
        num_b = len(k.blocks)
        dirty_in = [False] * num_b
        dirty_out = [False] * num_b
        src_in: list[int | None] = [None] * num_b
        src_out: list[int | None] = [None] * num_b
        changed = True
        while changed:
            changed = False
            for blk in k.blocks:
                b = blk.id
                d = dirty_in[b]
                s_idx = src_in[b]
                for i in range(blk.start, blk.end):
                    ins = k.insns[i]
                    if ins.guard == "@!PT":
                        continue
                    if _is_dirty_global_write(ins):
                        d = True
                        s_idx = i
                if d != dirty_out[b] or (src_out[b] is None and s_idx is not None):
                    dirty_out[b] = d
                    if s_idx is not None:
                        src_out[b] = s_idx
                    changed = True
                if d:
                    for succ in blk.succ:
                        if 0 <= succ < num_b:
                            if not dirty_in[succ]:
                                dirty_in[succ] = True
                                changed = True
                            if src_in[succ] is None and src_out[b] is not None:
                                src_in[succ] = src_out[b]
                                changed = True

        for blk in k.blocks:
            b = blk.id
            d = dirty_in[b]
            s_idx = src_in[b]
            for i in range(blk.start, blk.end):
                ins = k.insns[i]
                if ins.guard == "@!PT":
                    continue
                if _is_dirty_global_write(ins):
                    d = True
                    s_idx = i
                elif ins.base_op.upper() == "CCTL" and ins.has_modifier("RML2"):
                    if d:
                        dirty_reachable_sites.append({
                            "cctl_idx": i,
                            "dirty_write_idx": s_idx,
                            "opcode": ins.opcode_full,
                        })
                    else:
                        standalone_idxs.append(i)
    else:
        d = False
        s_idx = None
        for ins in k.insns:
            if ins.guard == "@!PT":
                continue
            if _is_dirty_global_write(ins):
                d = True
                s_idx = ins.idx
            elif ins.base_op.upper() == "CCTL" and ins.has_modifier("RML2"):
                if d:
                    dirty_reachable_sites.append({
                        "cctl_idx": ins.idx,
                        "dirty_write_idx": s_idx,
                        "opcode": ins.opcode_full,
                    })
                else:
                    standalone_idxs.append(ins.idx)

    findings: list[AuditFinding] = []
    if dirty_reachable_sites:
        c_idxs = sorted({
            idx
            for s in dirty_reachable_sites
            for idx in ([s["cctl_idx"]] + ([s["dirty_write_idx"]] if s["dirty_write_idx"] is not None else []))
        })
        findings.append(
            AuditFinding(
                rule_id="COM-019",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(c_idxs[0], c_idxs[-1] + 1),
                insn_indices=c_idxs,
                title="P0 CCTL.E.RML2 (discard.global.L2) Reachable From Dirty Global Writes",
                detail=(
                    f"{len(dirty_reachable_sites)} CCTL.E.RML2 instruction(s) are reachable from "
                    "global write/atomic/TMA-store ops (STG/ATOMG/REDG/UTMASTG/UBLKCP.G.S/UBLKRED). "
                    "On BOTH SM120 and B300 (RD10 Z-SM120-1B / Z-B300-1A, b8=0 & b8=1, local & remote die), "
                    "CCTL.E.RML2 silently discards 100.0% of dirty L2 cache lines without DRAM writeback "
                    "across st.wb/cg/cs/wt, st.release.sys+membar.sys, atomicAdd, partial-line writes, "
                    "and prior completed kernels, reverting silently to stale DRAM bits. Use strictly on "
                    "128 B-aligned, bounds-clamped, guaranteed-dead scratch buffers only."
                ),
                estimated_impact="Correctness / 100.0% silent dirty-write data obliteration",
                recommended_pass=None,
                metadata={
                    "kind": "cctl_rml2_dirty_discard",
                    "dirty_write_reachable": True,
                    "count": len(dirty_reachable_sites),
                    "sites": dirty_reachable_sites[:32],
                },
            )
        )

    if standalone_idxs:
        findings.append(
            AuditFinding(
                rule_id="COM-019",
                severity="high",
                arch=ctx.arch,
                kernel=k.name,
                window=(standalone_idxs[0], standalone_idxs[-1] + 1),
                insn_indices=sorted(standalone_idxs),
                title="Standalone CCTL.E.RML2 (discard.global.L2) Silent Data-Loss Warning",
                detail=(
                    f"{len(standalone_idxs)} standalone CCTL.E.RML2 instruction(s) detected. Even "
                    "without an in-kernel dirty write, CCTL.E.RML2 silently obliterates dirty L2 lines "
                    "committed by PRIOR completed kernels across cudaDeviceSynchronize() on BOTH SM120 "
                    "& B300, and unpredicated/unaligned calls corrupt up to 130,944 B past-buffer + "
                    "64 B pre-buffer (RD10 Z1, RD12 GG-P5). Verify strict 128 B ptr/size alignment and "
                    "dead-line-only bounds clamping."
                ),
                estimated_impact="Silent data loss on dirty or unaligned neighbor cache lines",
                recommended_pass=None,
                metadata={
                    "kind": "cctl_rml2_standalone_discard",
                    "dirty_write_reachable": False,
                    "count": len(standalone_idxs),
                },
            )
        )

    return findings


def _collect_static_reg_consts(k: KernelIR) -> tuple[dict[int, int], dict[int, int]]:
    """Best-effort static map of constant immediates loaded into URn / Rn via UMOV / MOV."""
    ur_const: dict[int, int] = {}
    r_const: dict[int, int] = {}
    for ins in k.insns:
        if ins.guard == "@!PT":
            continue
        op = ins.base_op.upper()
        if op == "UMOV" and len(ins.operands) >= 2:
            dsts = ins.dst_ugprs()
            if len(dsts) == 1:
                src = ins.operands[1].strip()
                if src.upper() == "URZ":
                    ur_const[dsts[0]] = 0
                else:
                    try:
                        ur_const[dsts[0]] = int(src, 0) & 0xFFFFFFFF
                    except ValueError:
                        ur_const.pop(dsts[0], None)
        elif op == "MOV" and len(ins.operands) >= 2:
            dsts = ins.dst_gprs()
            if len(dsts) == 1:
                src = ins.operands[1].strip()
                if src.upper() == "RZ":
                    r_const[dsts[0]] = 0
                else:
                    try:
                        r_const[dsts[0]] = int(src, 0) & 0xFFFFFFFF
                    except ValueError:
                        r_const.pop(dsts[0], None)
        else:
            for u in ins.dst_ugprs():
                ur_const.pop(u, None)
            for r in ins.dst_gprs():
                r_const.pop(r, None)
    return ur_const, r_const


def rule_com_020_umemsets_hazards(ctx: AuditContext) -> list[AuditFinding]:
    """COM-020: P0 `UMEMSETS.64` (`0x3cb`) `URZ`-Only Trap 715, Remote-CTA Trap 715 & Missing `FENCE.VIEW.ASYNC.S` (RD10 X7B/X2D)."""
    k = ctx.kernel
    if not k.insns:
        return []

    umemsets_insns = [
        ins for ins in k.insns if ins.guard != "@!PT" and ins.base_op.upper() == "UMEMSETS"
    ]
    if not umemsets_insns:
        return []

    findings: list[AuditFinding] = []
    ur_const, r_const = _collect_static_reg_consts(k)

    non_urz_sites: list[dict[str, Any]] = []
    remote_cta_sites: list[dict[str, Any]] = []

    for ins in umemsets_insns:
        # 1. Operand 1 (bits[39:32]) MUST be URZ (0xff); any UR0..UR63 traps 715 even when UR == 0!
        if len(ins.operands) >= 2:
            op1 = ins.operands[1].strip().upper()
            if op1 != "URZ":
                non_urz_sites.append({
                    "idx": ins.idx,
                    "opcode": ins.opcode_full,
                    "operand1": ins.operands[1].strip(),
                })

        # 2. Remote-CTA DSMEM address (>= 0x1000000 / .CLUSTER / .DSMEM) triggers Trap 715
        is_remote = ins.has_modifier("CLUSTER") or ins.has_modifier("DSMEM")
        remote_reason = "cluster/dsmem modifier" if is_remote else ""
        if not is_remote and ins.operands:
            addr_op = ins.operands[0]
            for m_lit in _HEX_LIT_RE.finditer(addr_op):
                try:
                    val = int(m_lit.group(1), 0)
                except ValueError:
                    continue
                if val >= 0x1000000:
                    is_remote = True
                    remote_reason = f"literal address 0x{val:x} >= 0x1000000"
                    break
            if not is_remote:
                for m_u in _UGPR_TOKEN_RE.finditer(addr_op):
                    u = int(m_u.group(1))
                    if u in ur_const and ur_const[u] >= 0x1000000:
                        is_remote = True
                        remote_reason = f"UR{u}=0x{ur_const[u]:x} >= 0x1000000"
                        break
            if not is_remote:
                for m_r in _GPR_TOKEN_RE.finditer(addr_op):
                    r = int(m_r.group(1))
                    if r in r_const and r_const[r] >= 0x1000000:
                        is_remote = True
                        remote_reason = f"R{r}=0x{r_const[r]:x} >= 0x1000000"
                        break
        if is_remote:
            remote_cta_sites.append({
                "idx": ins.idx,
                "opcode": ins.opcode_full,
                "addr": ins.operands[0] if ins.operands else "",
                "reason": remote_reason,
            })

    if non_urz_sites:
        idxs = [int(s["idx"]) for s in non_urz_sites]
        findings.append(
            AuditFinding(
                rule_id="COM-020",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="P0 UMEMSETS.64 Non-URZ Operand 1 Unconditional Trap 715",
                detail=(
                    f"{len(non_urz_sites)} UMEMSETS instruction(s) encode operand 1 != URZ "
                    f"(e.g. {non_urz_sites[0]['operand1']} at insn {non_urz_sites[0]['idx']}). "
                    "On BOTH SM120 and B300 (RD10 X-SM120-2D / X-B300-X7B), UMEMSETS.64 (0x3cb) "
                    "requires bits[39:32] == 0xff (URZ) unconditionally at decode time; passing ANY "
                    "UR0..UR63 (even when register value == 0x0!) triggers CUDA_ERROR_ILLEGAL_INSTRUCTION (715)."
                ),
                estimated_impact="Fatal Trap 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION)",
                recommended_pass=None,
                metadata={
                    "kind": "umemsets_non_urz_trap715",
                    "trap": "umemsets_illegal_trap715",
                    "count": len(non_urz_sites),
                    "sites": non_urz_sites[:32],
                },
            )
        )

    if remote_cta_sites:
        idxs = [int(s["idx"]) for s in remote_cta_sites]
        findings.append(
            AuditFinding(
                rule_id="COM-020",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="P0 UMEMSETS.64 Remote-CTA DSMEM Target Trap 715",
                detail=(
                    f"{len(remote_cta_sites)} UMEMSETS instruction(s) target a remote-CTA DSMEM "
                    f"address ({remote_cta_sites[0]['reason']} at insn {remote_cta_sites[0]['idx']}). "
                    "On BOTH SM120 and B300 (RD10 X-SM120-2D / X-B300-X7B), UMEMSETS.64 is CTA-local "
                    "only and triggers Trap 715 on remote-CTA DSMEM aliases."
                ),
                estimated_impact="Fatal Trap 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION)",
                recommended_pass=None,
                metadata={
                    "kind": "umemsets_remote_cta_trap715",
                    "trap": "umemsets_illegal_trap715",
                    "count": len(remote_cta_sites),
                    "sites": remote_cta_sites[:32],
                },
            )
        )

    # 3. Forward CFG dataflow: UMEMSETS -> SMEM / async consumer without FENCE.VIEW.ASYNC.S
    fence_sites: list[dict[str, Any]] = []
    offending: list[int] = []

    if k.blocks:
        num_b = len(k.blocks)
        dirty_in = [False] * num_b
        dirty_out = [False] * num_b
        insuff_in = [False] * num_b
        insuff_out = [False] * num_b
        src_in: list[int | None] = [None] * num_b
        src_out: list[int | None] = [None] * num_b

        changed = True
        while changed:
            changed = False
            for blk in k.blocks:
                b = blk.id
                d = dirty_in[b]
                insuff = insuff_in[b]
                s_idx = src_in[b]
                for i in range(blk.start, blk.end):
                    ins = k.insns[i]
                    if ins.guard == "@!PT":
                        continue
                    op = ins.base_op.upper()
                    if op == "UMEMSETS":
                        d = True
                        s_idx = i
                        insuff = False
                    elif _is_fence_view_async_s(ins):
                        d = False
                        s_idx = None
                        insuff = False
                    elif op in ("BAR", "MEMBAR") and d:
                        insuff = True
                if d != dirty_out[b] or insuff != insuff_out[b] or (src_out[b] is None and s_idx is not None):
                    dirty_out[b] = d
                    insuff_out[b] = insuff
                    if s_idx is not None:
                        src_out[b] = s_idx
                    changed = True
                if d:
                    for succ in blk.succ:
                        if 0 <= succ < num_b:
                            if not dirty_in[succ]:
                                dirty_in[succ] = True
                                changed = True
                            if insuff and not insuff_in[succ]:
                                insuff_in[succ] = True
                                changed = True
                            if src_in[succ] is None and src_out[b] is not None:
                                src_in[succ] = src_out[b]
                                changed = True

        for blk in k.blocks:
            b = blk.id
            d = dirty_in[b]
            insuff = insuff_in[b]
            s_idx = src_in[b]
            for i in range(blk.start, blk.end):
                ins = k.insns[i]
                if ins.guard == "@!PT":
                    continue
                op = ins.base_op.upper()
                if op == "UMEMSETS":
                    d = True
                    s_idx = i
                    insuff = False
                elif _is_fence_view_async_s(ins):
                    d = False
                    s_idx = None
                    insuff = False
                elif op in ("BAR", "MEMBAR") and d:
                    insuff = True
                elif op in _UMEMSETS_CONSUMER_OPS and d:
                    fence_sites.append({
                        "umemsets_idx": s_idx,
                        "consumer_idx": i,
                        "consumer_op": ins.opcode_full,
                        "had_insufficient_bar_or_membar": insuff,
                    })
                    if s_idx is not None:
                        offending.append(s_idx)
                    offending.append(i)
    else:
        d = False
        insuff = False
        s_idx = None
        for ins in k.insns:
            if ins.guard == "@!PT":
                continue
            op = ins.base_op.upper()
            if op == "UMEMSETS":
                d = True
                s_idx = ins.idx
                insuff = False
            elif _is_fence_view_async_s(ins):
                d = False
                s_idx = None
                insuff = False
            elif op in ("BAR", "MEMBAR") and d:
                insuff = True
            elif op in _UMEMSETS_CONSUMER_OPS and d:
                fence_sites.append({
                    "umemsets_idx": s_idx,
                    "consumer_idx": ins.idx,
                    "consumer_op": ins.opcode_full,
                    "had_insufficient_bar_or_membar": insuff,
                })
                if s_idx is not None:
                    offending.append(s_idx)
                offending.append(ins.idx)

    if fence_sites:
        idxs = sorted(set(offending))
        insuff_cnt = sum(1 for s in fence_sites if s["had_insufficient_bar_or_membar"])
        ops_seen = sorted({str(s["consumer_op"]) for s in fence_sites})[:6]
        findings.append(
            AuditFinding(
                rule_id="COM-020",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="P0 UMEMSETS.64 Consumer Missing FENCE.VIEW.ASYNC.S (Torn-Read Hazard)",
                detail=(
                    f"{len(fence_sites)} SMEM/async consumer(s) ({', '.join(ops_seen)}) are reachable "
                    f"from UMEMSETS without an intervening FENCE.VIEW.ASYNC.S ({insuff_cnt} site(s) "
                    "had only BAR/MEMBAR in between). On B300 (100/100 torn reads across full 1,024c "
                    "sweep, zero LDS stall) and SM120 (99/100 unsync torn reads; BAR.SYNC does NOT "
                    "drain DMA), `fence.proxy.async.shared::cta` (`FENCE.VIEW.ASYNC.S`) is mandatory "
                    "(RD10 X-SM120-2B / X-B300-X7B)."
                ),
                estimated_impact="Correctness / 99-100% deterministic torn SMEM reads",
                recommended_pass=None,
                metadata={
                    "kind": "umemsets_missing_fence_view",
                    "count": len(fence_sites),
                    "insufficient_bar_or_membar_count": insuff_cnt,
                    "sites": fence_sites[:32],
                },
            )
        )

    return findings


def rule_com_021_match_any_cliff(ctx: AuditContext) -> list[AuditFinding]:
    """COM-021: `MATCH.ANY(U)` `11c/U` (`U64: +13c/U`) Microcode Sequencer Cost & Energy Cliff (RD10 Y3b)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("common", {})
    is_b300 = canonical_arch(ctx.arch) in SM103A_FAMILY
    base_cy = float(cfg.get("match_any_base_cy", 27.38 if is_b300 else 17.75))
    per_u_cy = float(cfg.get("match_any_per_u_cy", 11.0))

    match_any_insns = [
        ins
        for ins in k.insns
        if ins.guard != "@!PT" and ins.base_op.upper() == "MATCH" and ins.has_modifier("ANY")
    ]
    if not match_any_insns:
        return []

    idxs = [ins.idx for ins in match_any_insns]
    in_loop = any(k.loop_of(i) is not None for i in idxs)
    has_u64 = any(ins.has_modifier("U64") or ins.has_modifier("64") for ins in match_any_insns)
    eff_per_u = 13.0 if has_u64 else per_u_cy
    worst_lat_u32 = base_cy + eff_per_u * 32.0
    energy_span = "22.66x (750 pJ_dyn -> 58.9 nJ_tot)" if is_b300 else "15.0x-21.25x (792 pJ_dyn -> 23.7 nJ_tot)"
    lp = next((k.loop_of(i) for i in idxs if k.loop_of(i) is not None), None)
    win = (lp.start, lp.end) if lp is not None else (idxs[0], idxs[-1] + 1)
    return [
        AuditFinding(
            rule_id="COM-021",
            severity="high" if in_loop else "medium",
            arch=ctx.arch,
            kernel=k.name,
            window=win,
            insn_indices=idxs,
            title="MATCH.ANY(U) Data-Dependent Microcode Sequencer Cliff (11c/U, 1/(8U) Rate)",
            detail=(
                f"{len(idxs)} MATCH.ANY instruction(s) detected (in_loop={in_loop}, u64={has_u64}). "
                f"On {ctx.arch} (RD10 Y-SM120-3b / Y-B300-3b), MATCH.ANY scales linearly with unique "
                f"values U in [1..32]: L_net(U) = {base_cy:.2f} + {eff_per_u:.1f}*U cycles "
                f"(up to {worst_lat_u32:.0f}c at U=32!), Tput(U) = 1/(8*U) wops/cy/SMSP (32x span), "
                f"and {energy_span} energy cliff (MATCH.ALL.U32 is constant 55.8c SM120 / 38.4c B300). "
                "For all-distinct or high-U (>8) MoE routing, prefer SMEM bitmaps or pre-sorting."
            ),
            estimated_impact=f"up to {worst_lat_u32:.0f}c stall & {energy_span} energy at U=32",
            recommended_pass=None,
            metadata={
                "kind": "match_any_microcode_cliff",
                "count": len(idxs),
                "in_loop": in_loop,
                "has_u64": has_u64,
                "base_cy": base_cy,
                "per_u_cy": eff_per_u,
                "worst_lat_u32_cy": round(worst_lat_u32, 2),
            },
        )
    ]


def _parse_atoms_dst_and_src(ins: SassInsn) -> tuple[str, bool, str | None]:
    """Parse ``ATOMS`` operands -> ``(dst_token, dst_is_rz, last_non_bracket_src_token)``."""
    if not ins.operands:
        return ("", False, None)
    op0 = ins.operands[0].strip()
    if _is_pred_token(op0) and len(ins.operands) >= 2:
        dst_tok = ins.operands[1].strip()
        rest = ins.operands[2:]
    else:
        dst_tok = op0
        rest = ins.operands[1:]
    dst_is_rz = dst_tok.upper() == "RZ"
    src_tok: str | None = None
    for tok in reversed(rest):
        t = tok.strip()
        if "[" not in t:
            src_tok = t
            break
    return (dst_tok, dst_is_rz, src_tok)


def rule_com_022_atoms_popc_cliff_and_cast_spin(ctx: AuditContext) -> list[AuditFinding]:
    """COM-022: `ATOMS.POPC.INC.32` `16x`/`32x` Trigger-Cliff & `ATOMS.CAST.SPIN` (`F32`/`U64`) Linter (RD12 EE)."""
    k = ctx.kernel
    if not k.insns:
        return []

    atoms_insns = [ins for ins in k.insns if ins.guard != "@!PT" and ins.base_op.upper() == "ATOMS"]
    if not atoms_insns:
        return []

    is_b300 = canonical_arch(ctx.arch) in SM103A_FAMILY
    findings: list[AuditFinding] = []

    # (a) ATOMS.CAST.SPIN (F32) / ATOMS.CAST.SPIN.64 (U64) software CAS spin-loop storm
    cast_spin_insns = [
        ins for ins in atoms_insns if ins.has_modifier("CAST") and ins.has_modifier("SPIN")
    ]
    if cast_spin_insns:
        cs_idxs = [ins.idx for ins in cast_spin_insns]
        in_loop = any(k.loop_of(i) is not None for i in cs_idxs)
        has_64 = any(ins.has_modifier("64") for ins in cast_spin_insns)
        lp = next((k.loop_of(i) for i in cs_idxs if k.loop_of(i) is not None), None)
        win = (lp.start, lp.end) if lp is not None else (cs_idxs[0], cs_idxs[-1] + 1)
        findings.append(
            AuditFinding(
                rule_id="COM-022",
                severity="high" if in_loop else "medium",
                arch=ctx.arch,
                kernel=k.name,
                window=win,
                insn_indices=cs_idxs,
                title="ATOMS.CAST.SPIN Software CAS Spin Storm (No Native F32/U64 SMEM Atomic ALU)",
                detail=(
                    f"{len(cs_idxs)} ATOMS.CAST.SPIN{'.64' if has_64 else ''} instruction(s) detected "
                    f"(in_loop={in_loop}, u64={has_64}). Neither SM120 nor B300 has native F32 or U64 "
                    "SMEM atomic ALUs (96c SBDA / 3,145-3,433c SA lat / 1,709-2,239c CTA spin storm, "
                    "RD12 EE). For F32 hotspots use SHFL.BFLY + ELECT + 1-lane ATOMS (10.9-18.1x warp / "
                    "35.7-46.0x CTA speedup, 9.4-16.9x lower pJ_dyn); for U64 counters that fit in 32b "
                    "narrow to uint32_t to unlock native ATOMS.POPC.INC.32 (1.0-2.0c)."
                ),
                estimated_impact="10.9-46.0x speedup / 9.4-16.9x lower pJ_dyn via SHFL+ELECT or u32",
                recommended_pass=None,
                metadata={
                    "kind": "atoms_cast_spin_smem",
                    "count": len(cs_idxs),
                    "in_loop": in_loop,
                    "has_64": has_64,
                },
            )
        )

    # (b) ATOMS.POPC.INC.32 trigger cliffs (explicitly exempting ATOMS.POPC.INC.32 RZ and
    #     ATOMS.INC RZ, [...], 0xffffffff per RD12 EE-B300-2.3!)
    _li, live_out, _peak = compute_gpr_liveness(k)
    cliff_sites: list[dict[str, Any]] = []
    cliff_idxs: list[int] = []

    for ins in atoms_insns:
        if ins.has_modifier("CAST") and ins.has_modifier("SPIN"):
            continue
        dst_tok, dst_is_rz, src_tok = _parse_atoms_dst_and_src(ins)

        if ins.has_modifier("POPC"):
            # ATOMS.POPC.INC.32 RZ is the golden 1.0c (B300) / 2.0c (SM120) coalescer!
            if not dst_is_rz:
                cliff_idxs.append(ins.idx)
                cliff_sites.append({
                    "idx": ins.idx,
                    "opcode": ins.opcode_full,
                    "reason": "live_rd_on_popc_inc",
                    "dst": dst_tok,
                })
            continue

        if ins.has_modifier("INC"):
            wrap_val: int | None = None
            if src_tok is not None:
                try:
                    wrap_val = int(src_tok, 0) & 0xFFFFFFFF
                except ValueError:
                    wrap_val = None
            # RD12 EE-B300-2.3: red.shared.inc.u32 [a], 0xffffffff lowers to ATOMS.POPC.INC.32 RZ -> NO cliff!
            if dst_is_rz and wrap_val == 0xFFFFFFFF:
                continue
            reason = (
                "live_rd_on_atoms_inc"
                if not dst_is_rz
                else (
                    f"wrap_lt_uint_max (0x{wrap_val:x})"
                    if wrap_val is not None
                    else f"runtime_wrap ({src_tok})"
                )
            )
            cliff_idxs.append(ins.idx)
            cliff_sites.append({
                "idx": ins.idx,
                "opcode": ins.opcode_full,
                "reason": reason,
                "dst": dst_tok,
                "src": src_tok,
            })
            continue

        if ins.has_modifier("ADD"):
            if dst_is_rz:
                # Discarded-return ATOMS.ADD RZ misses POPC.INC.32 coalescer (16x SM120 / 32x B300 cliff)
                cliff_idxs.append(ins.idx)
                cliff_sites.append({
                    "idx": ins.idx,
                    "opcode": ins.opcode_full,
                    "reason": f"atoms_add_rz_misses_popc ({src_tok})",
                    "dst": dst_tok,
                    "src": src_tok,
                })
            else:
                # Only flag live-Rd ATOMS.ADD when Rd is DEAD after insn (never regress live count+rank!)
                dst_gprs = ins.dst_gprs()
                if dst_gprs and all(r not in live_out[ins.idx] for r in dst_gprs):
                    cliff_idxs.append(ins.idx)
                    cliff_sites.append({
                        "idx": ins.idx,
                        "opcode": ins.opcode_full,
                        "reason": "dead_rd_prevents_popc_coalescer",
                        "dst": dst_tok,
                        "src": src_tok,
                    })

    if cliff_sites:
        in_loop = any(k.loop_of(i) is not None for i in cliff_idxs)
        speed_x = "32x" if is_b300 else "16x"
        energy_x = "11.9-33.2x" if is_b300 else "9.1-17.1x"
        lp = next((k.loop_of(i) for i in cliff_idxs if k.loop_of(i) is not None), None)
        win = (lp.start, lp.end) if lp is not None else (cliff_idxs[0], cliff_idxs[-1] + 1)
        findings.append(
            AuditFinding(
                rule_id="COM-022",
                severity="high" if in_loop else "medium",
                arch=ctx.arch,
                kernel=k.name,
                window=win,
                insn_indices=sorted(cliff_idxs),
                title=f"ATOMS.POPC.INC.32 Trigger Cliff ({speed_x} Speed / {energy_x} pJ_dyn Drop)",
                detail=(
                    f"{len(cliff_sites)} SMEM atomic(s) fall off Blackwell's ATOMS.POPC.INC.32 "
                    f"hardware coalescer (e.g. insn {cliff_sites[0]['idx']} {cliff_sites[0]['opcode']}: "
                    f"{cliff_sites[0]['reason']}), dropping {speed_x} in throughput and {energy_x} in "
                    "pJ_dyn (RD12 EE). For +1 histograms, emit compile-time `+1` with discarded return "
                    "(`red.shared.add.u32 [a], 1` or `red.shared.inc.u32 [a], 0xffffffff` -> "
                    "ATOMS.POPC.INC.32 RZ at 1.0c B300 / 2.0c SM120); for arbitrary U32 values use "
                    "REDUX.SUM + ELECT + 1-lane ATOMS (2.8x speed / 3.5-4.3x pJ_dyn)."
                ),
                estimated_impact=f"up to {speed_x} SMEM atomic throughput / {energy_x} lower pJ_dyn",
                recommended_pass=None,
                metadata={
                    "kind": "atoms_popc_cliff",
                    "count": len(cliff_sites),
                    "in_loop": in_loop,
                    "sites": cliff_sites[:32],
                },
            )
        )

    return findings


def rule_com_023_ucgabar_relaxed(ctx: AuditContext) -> list[AuditFinding]:
    """COM-023: Full `ERRBAR + CGAERRBAR + UCGABAR_ARV` Cluster Arrive -> `.relaxed` Cure (RD10 X4B/X12)."""
    k = ctx.kernel
    if not k.insns:
        return []

    if not any(ins.base_op.upper() == "UCGABAR_ARV" for ins in k.insns):
        return []

    sites: list[dict[str, Any]] = []
    offending: list[int] = []
    blk_ranges = [(blk.start, blk.end) for blk in k.blocks] if k.blocks else [(0, len(k.insns))]

    for b_start, b_end in blk_ranges:
        for i in range(b_start, b_end):
            ins = k.insns[i]
            if ins.guard == "@!PT" or ins.base_op.upper() != "UCGABAR_ARV":
                continue
            err_idxs: list[int] = []
            for p in range(max(b_start, i - 6), i):
                pop = k.insns[p].base_op.upper()
                if pop in ("ERRBAR", "CGAERRBAR"):
                    err_idxs.append(p)
                elif pop in ("UCGABAR_ARV", "UCGABAR_WAIT", "EXIT", "RET"):
                    err_idxs.clear()
            if err_idxs:
                sites.append({"ucgabar_arv_idx": i, "errbar_indices": list(err_idxs)})
                offending.extend(err_idxs)
                offending.append(i)

    if not sites:
        return []

    idxs = sorted(set(offending))
    in_loop = any(k.loop_of(i) is not None for i in idxs)
    is_b300 = canonical_arch(ctx.arch) in SM103A_FAMILY
    save_str = "-264.1c (3.08-3.67x, 363-391c -> 99-127c)" if is_b300 else "-286..-291c (3.31x, 409-418c -> 123-126c)"
    lp = next((k.loop_of(i) for i in idxs if k.loop_of(i) is not None), None)
    win = (lp.start, lp.end) if lp is not None else (idxs[0], idxs[-1] + 1)
    return [
        AuditFinding(
            rule_id="COM-023",
            severity="medium" if in_loop else "low",
            arch=ctx.arch,
            kernel=k.name,
            window=win,
            insn_indices=idxs,
            title="Full Cluster Barrier Arrive (ERRBAR+CGAERRBAR+UCGABAR_ARV -> .relaxed)",
            detail=(
                f"{len(sites)} full cluster barrier arrive sequence(s) (ERRBAR/CGAERRBAR + UCGABAR_ARV) "
                f"detected (in_loop={in_loop}). Replacing `barrier.cluster.arrive.aligned` with "
                f"`barrier.cluster.arrive.relaxed.aligned` skips ERRBAR+CGAERRBAR ONLY and saves "
                f"{save_str} while hiding ~48-68c split-phase compute (NOTE: CCTL.IVALL is STILL "
                "emitted unconditionally after UCGABAR_WAIT on both SM120 and B300, RD10 X4B/X12)."
            ),
            estimated_impact=f"{save_str} per cluster sync",
            recommended_pass=None,
            metadata={
                "kind": "ucgabar_full_arrive_use_relaxed",
                "count": len(sites),
                "in_loop": in_loop,
                "preserves_cctl_ivall": True,
                "sites": sites[:32],
            },
        )
    ]


# ---------------------------------------------------------------------------
# RD13 (Wave 9: HH/II/JJ): CS2R.64/CS2UR Stale-Read (COM-024), USETMAXREG
# Spin Leak & 3-WG 504 Cap (COM-025), BAR 0 / 20-Bit expect_tx / POPC (COM-026),
# and TMA P0 Hardware Traps & 0x080 Swizzle Alignment (COM-027)
# ---------------------------------------------------------------------------

_CS2UR_UDP_ALU_BYPASS_OPS = frozenset({
    "UIADD3", "UIMAD", "ULOP3", "USHF", "ULEA", "UISETP", "UFSETP",
    "UPLOP3", "UFLO", "UPOPC", "USEL", "UPRMT", "USGXT", "UFFMA",
    "UFMUL", "UFADD", "UFHADD", "UFHFMA", "UIMNMX", "UVIMNMX",
    "UFMNMX", "UVIADD", "UIADD", "UBREV", "UF2FP", "UFSEL",
    "UFSET", "UFRND", "UF2I", "UF2IP", "UI2F", "UI2FP",
})
_STALL_CHAIN_STOP_OPS = frozenset({
    "BAR", "BSYNC", "WARPSYNC", "CALL", "RET", "EXIT", "TRAP",
})
_NTID_DIRECTIVE_RE = re.compile(
    r"^\.(?:reqntid|maxntid|ntid|launch_bounds)\s+(.+)$", re.IGNORECASE
)
_NTID_COMMENT_RE = re.compile(
    r"(?:EIATTR_REQNTID|reqntid|maxntid|blockDim)\s*[=:(]\s*(\d+)(?:\s*[,xX]\s*(\d+))?(?:\s*[,xX]\s*(\d+))?",
    re.IGNORECASE,
)
_TMA_SWIZZLE_DIRECTIVE_RE = re.compile(
    r"(?:tma_swizzle|swizzle(?:_mode)?)\s*[=:\s]\s*(SWZ_NONE|SWZ_32B|SWZ_64B|SWZ_128B|ATOM_32B_FLIP_8B|ATOM_32B|ATOM_64B|FLIP_8B)\b",
    re.IGNORECASE,
)
_TMA_BOXDIM_RE = re.compile(
    r"(?:\.tma_boxdim\s+(\d+)\s*,\s*(\d+)|boxDim\s*\[\s*1\s*\]\s*=\s*(\d+)|bdim1\s*=\s*(\d+))",
    re.IGNORECASE,
)
_SIGNED_INT_RE = re.compile(r"^[+-]?(?:0x[0-9a-fA-F]+|\d+)$")
_TMA_SMEM_OFF_RE = re.compile(r"\[\s*([^\]]+)\s*\]")

# Certified RD13 7-mode TMA swizzle hardware involutions & minimum period alignments
TMA_SWIZZLE_MIN_ALIGN: dict[str, int] = {
    "SWZ_NONE": 128,
    "SWZ_32B": 256,
    "SWZ_64B": 512,
    "SWZ_128B": 1024,
    "ATOM_32B": 512,
    "ATOM_32B_FLIP_8B": 512,
    "FLIP_8B": 512,
    "ATOM_64B": 256,
}


def tma_swizzle_physical_addr(addr: int, swizzle_mode: str) -> int:
    """Exact RD13 closed-form physical TMA swizzle involution ``f(A)`` on absolute CTA SMEM address ``A``."""
    m = swizzle_mode.strip().upper()
    a = int(addr)
    if m == "SWZ_NONE":
        return a
    if m == "SWZ_32B":
        return a ^ ((a & 0x080) >> 3)
    if m == "SWZ_64B":
        return a ^ ((a & 0x180) >> 3)
    if m == "SWZ_128B":
        return a ^ ((a & 0x380) >> 3)
    if m == "ATOM_32B":
        return a ^ ((a & 0x180) >> 2)
    if m in ("ATOM_32B_FLIP_8B", "FLIP_8B"):
        return a ^ ((a & 0x180) >> 2) ^ ((a & 0x080) >> 4)
    if m == "ATOM_64B":
        return a ^ ((a & 0x080) >> 1)
    raise ValueError(f"Unknown TMA swizzle mode: {swizzle_mode!r}")


def validate_tma_gather4_scatter4_boxdim(box_dim_1: int) -> bool:
    """Return True iff ``boxDim[1] == 1`` (required by GATHER4 & SCATTER4; ``!= 1`` traps ``rc=715``)."""
    return int(box_dim_1) == 1


def validate_tma_swizzle_alignment(
    smem_phys_addr: int,
    swizzle_mode: str,
    *,
    direction: str = "G2S",
) -> dict[str, Any]:
    """Validate TMA SMEM alignment, direction legality, and ``0x080`` swizzle phase-shift (RD13 HH)."""
    mode = swizzle_mode.strip().upper()
    if mode == "FLIP_8B":
        mode = "ATOM_32B_FLIP_8B"
    if mode not in TMA_SWIZZLE_MIN_ALIGN:
        raise ValueError(f"Unknown TMA swizzle mode: {swizzle_mode!r}")
    dir_u = direction.strip().upper()
    addr = int(smem_phys_addr)
    req_align = TMA_SWIZZLE_MIN_ALIGN[mode]

    if addr % 128 != 0:
        return {
            "ok": False,
            "trap": "tma_smem_align_128b_trap716",
            "cuda_rc": 716,
            "swizzle_mode": mode,
            "direction": dir_u,
            "smem_addr": addr,
            "required_align_bytes": req_align,
            "detail": f"SMEM address 0x{addr:x} is not 128 B-aligned (unconditional rc=716 even under SWZ_NONE).",
        }
    if mode == "ATOM_32B_FLIP_8B" and dir_u == "S2G":
        return {
            "ok": False,
            "trap": "tma_flip8b_s2g_trap715",
            "cuda_rc": 715,
            "swizzle_mode": mode,
            "direction": dir_u,
            "smem_addr": addr,
            "required_align_bytes": req_align,
            "detail": "ATOM_32B_FLIP_8B is illegal for UTMASTG (S2G) and traps rc=715 on SM120 & B300.",
        }
    if mode == "ATOM_64B" and dir_u == "G2S":
        return {
            "ok": False,
            "trap": "tma_atom64b_g2s_trap715",
            "cuda_rc": 715,
            "swizzle_mode": mode,
            "direction": dir_u,
            "smem_addr": addr,
            "required_align_bytes": req_align,
            "detail": "ATOM_64B is illegal for UTMALDG (G2S) and traps rc=715 on SM120 & B300.",
        }
    if addr % req_align != 0:
        return {
            "ok": False,
            "trap": "tma_swizzle_0x080_phase_shift",
            "cuda_rc": 0,
            "swizzle_mode": mode,
            "direction": dir_u,
            "smem_addr": addr,
            "required_align_bytes": req_align,
            "swizzled_base": tma_swizzle_physical_addr(addr, mode),
            "detail": (
                f"SMEM base 0x{addr:x} is 128 B-aligned but violates {mode}'s {req_align} B "
                "absolute-SMEM swizzle period (0x080 phase-shift trap: 0 trap, 100% silent corruption!)."
            ),
        }
    return {
        "ok": True,
        "trap": None,
        "cuda_rc": 0,
        "swizzle_mode": mode,
        "direction": dir_u,
        "smem_addr": addr,
        "required_align_bytes": req_align,
        "swizzled_base": tma_swizzle_physical_addr(addr, mode),
        "detail": "OK",
    }


def _parse_signed_int_tok(tok: str) -> int | None:
    s = tok.strip()
    if not _SIGNED_INT_RE.match(s):
        return None
    try:
        return int(s, 0)
    except ValueError:
        return None


def _extract_kernel_thread_count(k: KernelIR) -> int | None:
    """Extract CTA thread count from `.reqntid` / `.maxntid` / `.launch_bounds` directives or comments."""
    for d in k.directives:
        m = _NTID_DIRECTIVE_RE.match(d.strip().rstrip(";"))
        if m:
            nums = [int(x, 0) for x in re.findall(r"0x[0-9a-fA-F]+|\d+", m.group(1))]
            if nums:
                prod = 1
                for v in nums[:3]:
                    prod *= max(1, v)
                return prod
    m_c = _NTID_COMMENT_RE.search(k.raw_text or "")
    if m_c:
        prod = int(m_c.group(1))
        if m_c.group(2):
            prod *= int(m_c.group(2))
        if m_c.group(3):
            prod *= int(m_c.group(3))
        return prod
    return None


def _parse_bar_insn(
    ins: SassInsn,
    r_const: dict[int, int],
    ur_const: dict[int, int],
) -> dict[str, Any] | None:
    """Parse `BAR.{SYNC,ARV,ARRIVE,RED.POPC,RED.AND,RED.OR}` operands into structured fields."""
    if ins.guard == "@!PT" or ins.base_op.upper() != "BAR":
        return None
    if ins.has_modifier("RED"):
        if ins.has_modifier("POPC"):
            kind = "RED_POPC"
        elif ins.has_modifier("AND"):
            kind = "RED_AND"
        elif ins.has_modifier("OR"):
            kind = "RED_OR"
        else:
            kind = "RED"
        ops = list(ins.operands)
        # Trailing operand on BAR.RED.* is predicate [!]P0..P6 / PT
        if ops and _is_pred_token(ops[-1]):
            ops = ops[:-1]
        if len(ops) == 1:
            id_tok, cnt_tok = ops[0].strip(), None
        elif len(ops) == 2:
            id_tok, cnt_tok = ops[0].strip(), ops[1].strip()
        elif len(ops) >= 3:
            id_tok, cnt_tok = ops[1].strip(), ops[2].strip()
        else:
            return None
    elif ins.has_modifier("ARV") or ins.has_modifier("ARRIVE"):
        kind = "ARV"
        if not ins.operands:
            return None
        id_tok = ins.operands[0].strip()
        cnt_tok = ins.operands[1].strip() if len(ins.operands) >= 2 else None
    else:
        kind = "SYNC"
        if not ins.operands:
            return None
        id_tok = ins.operands[0].strip()
        cnt_tok = ins.operands[1].strip() if len(ins.operands) >= 2 else None

    def _resolve_val(tok: str | None) -> tuple[int | None, bool]:
        if tok is None:
            return None, False
        t = tok.strip()
        v = _parse_signed_int_tok(t)
        if v is not None:
            return v, False
        tu = t.upper()
        if tu in ("RZ", "URZ"):
            return 0, True
        m_u = re.fullmatch(r"UR(\d+)", tu)
        if m_u:
            return ur_const.get(int(m_u.group(1))), True
        m_r = re.fullmatch(r"R(\d+)", tu)
        if m_r:
            return r_const.get(int(m_r.group(1))), True
        return None, False

    bar_id, id_is_reg = _resolve_val(id_tok)
    cnt_val, cnt_is_reg = _resolve_val(cnt_tok)
    return {
        "kind": kind,
        "bar_id": bar_id,
        "bar_id_tok": id_tok,
        "id_is_reg": id_is_reg,
        "count": cnt_val,
        "count_tok": cnt_tok,
        "count_is_reg": cnt_is_reg,
    }


def rule_com_024_cs2r64_and_cs2ur_stale_read(ctx: AuditContext) -> list[AuditFinding]:
    """COM-024: P0 `CS2R.64` Symmetric `lo=6/hi=6` (`S<=5`) & SM120 `CS2UR.32/64` (`S=4..5` into `UMOV`/`MOV R,UR`) Stale-Read Guard (RD13 JJ-14, II-13)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("common", {})
    cs2r_32_floor = int(cfg.get("cs2r_32_floor", 4))
    cs2r_64_floor = int(cfg.get("cs2r_64_floor", 6))
    cs2ur_udp_floor = int(cfg.get("cs2ur_udp_alu_floor", 4))
    cs2ur_non_alu_floor = int(cfg.get("cs2ur_non_alu_floor", 6))
    is_b300 = canonical_arch(ctx.arch) in SM103A_FAMILY

    blk_ranges = [(blk.start, blk.end) for blk in k.blocks] if k.blocks else [(0, len(k.insns))]

    cs2r64_hazards: list[dict[str, Any]] = []
    cs2r32_hazards: list[dict[str, Any]] = []
    cs2ur_hazards: list[dict[str, Any]] = []

    for b_start, b_end in blk_ranges:
        for i in range(b_start, b_end):
            ins = k.insns[i]
            if ins.guard == "@!PT" or ins.ctrl is None:
                continue
            op = ins.base_op.upper()

            if op == "CS2R":
                is_32 = ins.has_modifier("32")
                dsts = ins.dst_gprs()
                if not dsts:
                    continue
                rd_lo = min(dsts)
                live_regs = {rd_lo} if is_32 else set(dsts)
                req = cs2r_32_floor if is_32 else cs2r_64_floor

                acc_cy = 0
                for j in range(i + 1, b_end):
                    prev = k.insns[j - 1]
                    acc_cy += prev.ctrl.stall if prev.ctrl is not None else 1
                    if acc_cy >= req:
                        break
                    cons = k.insns[j]
                    if cons.guard == "@!PT":
                        continue
                    c_op = cons.base_op.upper()
                    if c_op in _STALL_CHAIN_STOP_OPS:
                        break
                    hits = live_regs & set(cons.src_gprs())
                    if hits:
                        if is_32:
                            half = "lo"
                        else:
                            has_lo = rd_lo in hits
                            has_hi = (rd_lo + 1) in hits
                            half = "both" if (has_lo and has_hi) else ("lo" if has_lo else "hi")
                        rec = {
                            "producer_idx": i,
                            "consumer_idx": j,
                            "producer_op": ins.opcode_full,
                            "consumer_op": cons.opcode_full,
                            "regs": [f"R{r}" for r in sorted(hits)],
                            "half": half,
                            "have_cycles": acc_cy,
                            "required_cycles": req,
                        }
                        if is_32:
                            cs2r32_hazards.append(rec)
                        else:
                            cs2r64_hazards.append(rec)
                    gp = cons.guard_pred()
                    is_uncond = gp is None or gp[0] in ("PT", "UPT")
                    if is_uncond:
                        live_regs -= set(cons.dst_gprs())
                        if not live_regs:
                            break

            elif op == "CS2UR" and not is_b300:
                is_32 = ins.has_modifier("32")
                dsts = ins.dst_ugprs()
                if not dsts:
                    continue
                urd_lo = min(dsts)
                live_urs = {urd_lo} if is_32 else set(dsts)

                acc_cy = 0
                for j in range(i + 1, b_end):
                    prev = k.insns[j - 1]
                    acc_cy += prev.ctrl.stall if prev.ctrl is not None else 1
                    if acc_cy >= cs2ur_non_alu_floor:
                        break
                    cons = k.insns[j]
                    if cons.guard == "@!PT":
                        continue
                    c_op = cons.base_op.upper()
                    if c_op in _STALL_CHAIN_STOP_OPS:
                        break
                    hits = live_urs & _consumer_read_ugprs(cons)
                    if hits:
                        is_udp_alu = c_op in _CS2UR_UDP_ALU_BYPASS_OPS
                        req = cs2ur_udp_floor if is_udp_alu else cs2ur_non_alu_floor
                        if acc_cy < req:
                            if is_32:
                                half = "lo"
                            else:
                                has_lo = urd_lo in hits
                                has_hi = (urd_lo + 1) in hits
                                half = "both" if (has_lo and has_hi) else ("lo" if has_lo else "hi")
                            cs2ur_hazards.append({
                                "producer_idx": i,
                                "consumer_idx": j,
                                "producer_op": ins.opcode_full,
                                "consumer_op": cons.opcode_full,
                                "consumer_pipe": "udp_alu_bypass" if is_udp_alu else "non_alu_umov_or_mov_r_ur",
                                "regs": [f"UR{u}" for u in sorted(hits)],
                                "half": half,
                                "have_cycles": acc_cy,
                                "required_cycles": req,
                            })
                    gp = cons.guard_pred()
                    is_uncond = gp is None or gp[0] in ("PT", "UPT")
                    if is_uncond:
                        live_urs -= set(cons.dst_ugprs())
                        if not live_urs:
                            break

    findings: list[AuditFinding] = []
    if cs2r64_hazards:
        idxs = sorted({idx for h in cs2r64_hazards for idx in (int(h["producer_idx"]), int(h["consumer_idx"]))})
        s0 = cs2r64_hazards[0]
        findings.append(
            AuditFinding(
                rule_id="COM-024",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="P0 CS2R.64 Symmetric lo=6/hi=6 Stale-Read Hazard (S <= 5)",
                detail=(
                    f"{len(cs2r64_hazards)} 64-bit CS2R -> consumer edge(s) violate Blackwell's symmetric "
                    f"lo={cs2r_64_floor}c / hi={cs2r_64_floor}c latency floor (e.g. insn {s0['producer_idx']} "
                    f"{s0['producer_op']} -> insn {s0['consumer_idx']} {s0['consumer_op']} on "
                    f"{','.join(s0['regs'])} [{s0['half']}]: have={s0['have_cycles']}c < {cs2r_64_floor}c). "
                    "On BOTH SM120 and B300 (RD13 JJ-14, II-13), BOTH R_lo (Rd) and R_hi (Rd+1) read "
                    "STALE at S=1..5 across MOV, IADD3, and LOP3 (Y=0/1); enforce stall >= 6c (or use CS2R.32 at 4c)."
                ),
                estimated_impact="Correctness / silent stale 64-bit CS2R timer/sysreg read",
                recommended_pass="tune",
                metadata={
                    "kind": "cs2r64_stale_read",
                    "hazard_count": len(cs2r64_hazards),
                    "required_cycles": cs2r_64_floor,
                    "hazards": cs2r64_hazards[:32],
                },
            )
        )

    if cs2r32_hazards:
        idxs = sorted({idx for h in cs2r32_hazards for idx in (int(h["producer_idx"]), int(h["consumer_idx"]))})
        s0 = cs2r32_hazards[0]
        findings.append(
            AuditFinding(
                rule_id="COM-024",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title=f"P0 CS2R.32 Stale-Read Hazard (S < {cs2r_32_floor})",
                detail=(
                    f"{len(cs2r32_hazards)} CS2R.32 -> consumer edge(s) violate Blackwell's {cs2r_32_floor}c "
                    f"latency floor (e.g. insn {s0['producer_idx']} -> insn {s0['consumer_idx']}: "
                    f"have={s0['have_cycles']}c < {cs2r_32_floor}c; RD13 JJ-14, II-13)."
                ),
                estimated_impact="Correctness / silent stale CS2R.32 read",
                recommended_pass="tune",
                metadata={
                    "kind": "cs2r32_stale_read",
                    "hazard_count": len(cs2r32_hazards),
                    "required_cycles": cs2r_32_floor,
                    "hazards": cs2r32_hazards[:32],
                },
            )
        )

    if cs2ur_hazards:
        idxs = sorted({idx for h in cs2ur_hazards for idx in (int(h["producer_idx"]), int(h["consumer_idx"]))})
        s0 = cs2ur_hazards[0]
        findings.append(
            AuditFinding(
                rule_id="COM-024",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="P0 SM120 CS2UR.32/64 Consumer-Pipe Stale-Read Hazard (S=4..5 into UMOV/MOV R,UR)",
                detail=(
                    f"{len(cs2ur_hazards)} CS2UR -> consumer edge(s) violate SM120's consumer-pipe-dependent "
                    f"stall floor (e.g. insn {s0['producer_idx']} {s0['producer_op']} -> insn "
                    f"{s0['consumer_idx']} {s0['consumer_op']} on {','.join(s0['regs'])} [{s0['half']}, "
                    f"{s0['consumer_pipe']}]: have={s0['have_cycles']}c < {s0['required_cycles']}c). "
                    "On SM120 (RD13 JJ-14), CS2UR.32/64 is 100% symmetric (UR_lo == UR_hi): 4c into UDP "
                    "ALU bypass (UIADD3), but STALE at S=4,5 -> requires >= 6c into non-bypass UMOV UR,UR "
                    "and cross-domain MOV R,UR (note: CS2UR is SM120-only and absent on B300)."
                ),
                estimated_impact="Correctness / silent stale uniform sysreg read",
                recommended_pass="tune",
                metadata={
                    "kind": "cs2ur_stale_read",
                    "hazard_count": len(cs2ur_hazards),
                    "udp_alu_floor": cs2ur_udp_floor,
                    "non_alu_floor": cs2ur_non_alu_floor,
                    "hazards": cs2ur_hazards[:32],
                },
            )
        )

    return findings


def _parse_usetmaxreg_target(ins: SassInsn) -> tuple[str, int | None]:
    """Parse ``USETMAXREG.{DEALLOC,DEC,TRY_ALLOC,INC}`` -> ``(kind, target_regs_or_None)``."""
    if ins.has_modifier("TRY_ALLOC") or ins.has_modifier("INC"):
        kind = "try_alloc"
    elif ins.has_modifier("DEALLOC") or ins.has_modifier("DEC"):
        kind = "dealloc"
    else:
        kind = "other"
    target: int | None = None
    for tok in reversed(ins.operands):
        v = _parse_signed_int_tok(tok)
        if v is not None and v >= 0:
            target = v
            break
    return kind, target


def rule_com_025_usetmaxreg_spin_and_3wg_cap(ctx: AuditContext) -> list[AuditFinding]:
    """COM-025: P0 Ungated `USETMAXREG.TRY_ALLOC` Spin-Wait Leak (`+21-44 W`) & `3-WG CTAPOOL = 504` Cap (RD13 JJ-8..12, II-6..8)."""
    k = ctx.kernel
    if not k.insns:
        return []

    smr_insns = [
        ins
        for ins in k.insns
        if ins.guard != "@!PT" and ins.base_op.upper() in ("USETMAXREG", "SETMAXREG")
    ]
    if not smr_insns:
        return []

    cfg = ctx.laws.get("common", {})
    cap_3wg = int(cfg.get("usetmaxreg_3wg_ctapool_cap", 504))
    granule = int(cfg.get("usetmaxreg_granule", 8))
    is_b300 = canonical_arch(ctx.arch) in SM103A_FAMILY
    ur_const, r_const = _collect_static_reg_consts(k)

    def _is_full_cta_bar0(ins: SassInsn) -> bool:
        b = _parse_bar_insn(ins, r_const, ur_const)
        return b is not None and b["kind"] == "SYNC" and b["bar_id"] == 0 and b["count_tok"] is None

    def _is_producer_consumer_gate(ins: SassInsn) -> bool:
        op = ins.base_op.upper()
        if op == "BAR":
            b = _parse_bar_insn(ins, r_const, ur_const)
            if b is None:
                return False
            if b["kind"] == "ARV":
                return True
            if b["bar_id"] is not None and b["bar_id"] != 0:
                return True
            if b["bar_id"] is None and b["bar_id_tok"]:
                # Dynamic named barrier register
                return True
            return False
        if op == "SYNCS":
            # Non-ARRIVE SYNCS wait (PHASECHK / WAIT / TRYWAIT) gates consumer warpgroup
            return not (ins.has_modifier("ARRIVE") and not ins.has_modifier("PHASECHK") and not ins.has_modifier("TRYWAIT"))
        return False

    def _in_spin_loop(idx: int) -> bool:
        if k.loop_of(idx) is not None:
            return True
        blk = k.block_of(idx)
        end = min(blk.end if blk is not None else len(k.insns), idx + 6)
        for j in range(idx + 1, end):
            nj = k.insns[j]
            if nj.base_op.upper() == "BRA":
                tgt = nj.branch_target_label()
                if tgt and tgt in k.labels and k.labels[tgt] <= idx:
                    return True
                if nj.has_modifier("U"):
                    return True
        return False

    # (a) Forward CFG dataflow: is USETMAXREG.TRY_ALLOC / INC reachable from entry or full-CTA BAR.SYNC 0
    #     WITHOUT passing through a producer-consumer named BAR / SYNCS gate?
    ungated_sites: list[dict[str, Any]] = []
    if k.blocks:
        num_b = len(k.blocks)
        ung_in = [False] * num_b
        ung_out = [False] * num_b
        ung_in[0] = True
        changed = True
        while changed:
            changed = False
            for blk in k.blocks:
                b = blk.id
                u = ung_in[b]
                for i in range(blk.start, blk.end):
                    ins = k.insns[i]
                    if ins.guard == "@!PT":
                        continue
                    if _is_full_cta_bar0(ins):
                        u = True
                    elif _is_producer_consumer_gate(ins):
                        u = False
                if u != ung_out[b]:
                    ung_out[b] = u
                    changed = True
                if u:
                    for succ in blk.succ:
                        if 0 <= succ < num_b and not ung_in[succ]:
                            ung_in[succ] = True
                            changed = True

        for blk in k.blocks:
            u = ung_in[blk.id]
            for i in range(blk.start, blk.end):
                ins = k.insns[i]
                if ins.guard == "@!PT":
                    continue
                if _is_full_cta_bar0(ins):
                    u = True
                elif _is_producer_consumer_gate(ins):
                    u = False
                elif ins.base_op.upper() in ("USETMAXREG", "SETMAXREG"):
                    kind, tgt_r = _parse_usetmaxreg_target(ins)
                    if kind == "try_alloc" and u:
                        ungated_sites.append({
                            "idx": i,
                            "opcode": ins.opcode_full,
                            "target_regs": tgt_r,
                            "in_spin_loop": _in_spin_loop(i),
                        })
    else:
        u = True
        for ins in k.insns:
            if ins.guard == "@!PT":
                continue
            if _is_full_cta_bar0(ins):
                u = True
            elif _is_producer_consumer_gate(ins):
                u = False
            elif ins.base_op.upper() in ("USETMAXREG", "SETMAXREG"):
                kind, tgt_r = _parse_usetmaxreg_target(ins)
                if kind == "try_alloc" and u:
                    ungated_sites.append({
                        "idx": ins.idx,
                        "opcode": ins.opcode_full,
                        "target_regs": tgt_r,
                        "in_spin_loop": _in_spin_loop(ins.idx),
                    })

    findings: list[AuditFinding] = []
    if ungated_sites:
        idxs = [int(s["idx"]) for s in ungated_sites]
        any_spin = any(bool(s["in_spin_loop"]) for s in ungated_sites)
        leak_str = (
            "+21.12 W (1 CTA) / +29.63 W (2 CTAs) / +13.76 W active FFMA (failed TRY_ALLOC ~12-13c)"
            if is_b300
            else "+44.07 W sleep / +32.48 W + +3.02% compute slowdown under active FFMA (failed TRY_ALLOC ~13.5-14c)"
        )
        findings.append(
            AuditFinding(
                rule_id="COM-025",
                severity="critical" if any_spin else "high",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="P0 Ungated USETMAXREG.TRY_ALLOC Spin-Wait Power Leak (+21-44 W)",
                detail=(
                    f"{len(ungated_sites)} USETMAXREG.TRY_ALLOC/INC site(s) are reachable from kernel "
                    "entry or a full-CTA BAR.SYNC 0 (__syncthreads()) without a preceding named "
                    "BAR.ARRIVE/BAR.SYNC (BAR 1..15) or SYNCS mbarrier gate after producer DEALLOC. "
                    f"ptxas lowers setmaxnreg.inc to a tight BRA.U !UP0 loop with ZERO NANOSLEEP "
                    f"({leak_str}; RD13 JJ-11/12, II-8). Gate consumer setmaxnreg.inc behind a single "
                    "named BAR.ARRIVE (post-DEALLOC) + BAR.SYNC (non-0 barrier ID)."
                ),
                estimated_impact=f"Eliminates {leak_str}",
                recommended_pass=None,
                metadata={
                    "kind": "usetmaxreg_ungated_spin_leak",
                    "count": len(ungated_sites),
                    "in_spin_loop": any_spin,
                    "sites": ungated_sites[:32],
                },
            )
        )

    # (b) P0 3-WG (384-thread) CTAPOOL = 504 hard cap (4-WG 512/512 fits cleanly!)
    threads = _extract_kernel_thread_count(k)
    if threads == 384:
        deallocs: list[tuple[int, int]] = []
        inc_allocs: list[tuple[int, int]] = []
        all_targets: list[tuple[int, str, int]] = []
        for ins in smr_insns:
            kind, tgt = _parse_usetmaxreg_target(ins)
            if tgt is None:
                continue
            rounded = _round_up_granule(tgt, granule)
            all_targets.append((ins.idx, kind, rounded))
            if kind == "dealloc":
                deallocs.append((ins.idx, rounded))
            elif kind == "try_alloc":
                inc_allocs.append((ins.idx, rounded))

        regcount_g = _round_up_granule(k.regcount, granule) if (k.regcount is not None and k.regcount > 0) else None
        pool_sum: int | None = None
        cap_reason = ""
        cap_idxs: list[int] = [ins.idx for ins in smr_insns]

        if len(all_targets) >= 3:
            # 3+ explicit WG register target directives (e.g. 160 + 176 + 176 = 512 > 504)
            chosen = all_targets[:3]
            if deallocs and len(inc_allocs) >= 2:
                chosen = [(deallocs[0][0], "dealloc", deallocs[0][1]), (inc_allocs[0][0], "try_alloc", inc_allocs[0][1]), (inc_allocs[1][0], "try_alloc", inc_allocs[1][1])]
            s_val = sum(r for _, _, r in chosen)
            if s_val > cap_3wg:
                pool_sum = s_val
                cap_idxs = [idx for idx, _, _ in chosen]
                cap_reason = f"3-WG target sum {'+'.join(str(r) for _, _, r in chosen)} = {s_val} > {cap_3wg}"
        elif len(deallocs) == 1 and len(inc_allocs) == 1:
            d_idx, d_r = deallocs[0]
            a_idx, a_r = inc_allocs[0]
            if regcount_g is not None and (d_r + a_r + regcount_g) > cap_3wg:
                pool_sum = d_r + a_r + regcount_g
                cap_idxs = [d_idx, a_idx]
                cap_reason = f"3-WG sum dec({d_r}) + inc({a_r}) + launch({regcount_g}) = {pool_sum} > {cap_3wg}"
            elif (d_r + 2 * a_r) > cap_3wg and (regcount_g is None or a_r > regcount_g):
                pool_sum = d_r + 2 * a_r
                cap_idxs = [d_idx, a_idx]
                cap_reason = f"3-WG 1-producer+2-consumer sum dec({d_r}) + 2*inc({a_r}) = {pool_sum} > {cap_3wg}"
        elif regcount_g is not None and (3 * regcount_g) > cap_3wg:
            pool_sum = 3 * regcount_g
            cap_reason = f"3-WG launch regcount 3 * {regcount_g} = {pool_sum} > {cap_3wg}"

        if pool_sum is not None:
            findings.append(
                AuditFinding(
                    rule_id="COM-025",
                    severity="critical",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=(min(cap_idxs), max(cap_idxs) + 1),
                    insn_indices=sorted(set(cap_idxs)),
                    title=f"P0 3-WG CTAPOOL = {cap_3wg} Hard Cap Exceeded ({pool_sum} > {cap_3wg} Deadlock)",
                    detail=(
                        f"384-thread (3-warpgroup) USETMAXREG kernel exceeds hardware CTAPOOL cap "
                        f"({cap_reason}). On Blackwell (RD13 II-6), 3-WG CTAs cap total allocated "
                        f"regs/thread-sum strictly at {cap_3wg} (3x168, 8-reg granule, stranding 8 regs/thd; "
                        "e.g. (160,176,176)=512 silently deadlocks forever in TRY_ALLOC, while 4-WG 512/512 fits!). "
                        f"Keep 3-WG 8-reg-rounded sums <= {cap_3wg} (e.g. 40 + 232 + 232 = 504)."
                    ),
                    estimated_impact="Fatal infinite TRY_ALLOC hardware deadlock",
                    recommended_pass=None,
                    metadata={
                        "kind": "usetmaxreg_3wg_ctapool_504_deadlock",
                        "threads": threads,
                        "pool_sum": pool_sum,
                        "cap": cap_3wg,
                        "reason": cap_reason,
                        "count": 1,
                    },
                )
            )

    return findings


def rule_com_026_bar0_partial_mbar_tx_and_popc(ctx: AuditContext) -> list[AuditFinding]:
    """COM-026: P0 `BAR 0` Partial-Count Trap 715, 20-Bit `mbarrier.expect_tx` (`rc=719`), SM120 `mbarrier` Traps, & `BAR.RED.POPC` 4-Warp Staircase (RD13 JJ-2..6, HH-B300-2b, II-9..10)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("common", {})
    max_single_tx = int(cfg.get("mbar_expect_tx_max_single_bytes", (1 << 20) - 1))
    max_cum_tx = int(cfg.get("mbar_expect_tx_max_cum_bytes", 1 << 20))
    is_b300 = canonical_arch(ctx.arch) in SM103A_FAMILY
    is_sm120 = canonical_arch(ctx.arch) in SM120_FAMILY

    ur_const, r_const = _collect_static_reg_consts(k)
    threads = _extract_kernel_thread_count(k)
    findings: list[AuditFinding] = []

    # (a) BAR 0 partial-count Trap 715, BAR.RED.POPC 4-warp SMSP staircase, & B300 reg-count BAR.SYNC
    full_cta_bar0_idxs: list[int] = []
    counted_bar0_sites: list[dict[str, Any]] = []
    popc_cliff_sites: list[dict[str, Any]] = []
    b300_reg_bar_idxs: list[int] = []

    for ins in k.insns:
        b = _parse_bar_insn(ins, r_const, ur_const)
        if b is None:
            continue
        if b["kind"] == "SYNC" and b["bar_id"] == 0 and b["count_tok"] is None:
            full_cta_bar0_idxs.append(ins.idx)
        elif b["bar_id"] == 0 and b["count_tok"] is not None:
            is_partial = (threads is None) or (b["count"] is None) or (b["count"] < threads)
            if is_partial:
                counted_bar0_sites.append({
                    "idx": ins.idx,
                    "opcode": ins.opcode_full,
                    "kind": b["kind"],
                    "count": b["count"],
                    "count_tok": b["count_tok"],
                })

        if b["kind"] == "RED_POPC" and b["count"] is not None and b["count"] > 0:
            warps = (b["count"] + 31) // 32
            if warps > 4 and (warps % 4) != 0:
                tier = (warps + 3) // 4
                popc_cliff_sites.append({
                    "idx": ins.idx,
                    "opcode": ins.opcode_full,
                    "threads": b["count"],
                    "warps": warps,
                    "smsp_tier": tier,
                })

        if is_b300 and b["kind"] == "SYNC" and b["count_is_reg"]:
            b300_reg_bar_idxs.append(ins.idx)

    if counted_bar0_sites and (
        full_cta_bar0_idxs
        or (threads is not None and any(s["count"] is not None and s["count"] < threads for s in counted_bar0_sites))
    ):
        all_idxs = sorted(full_cta_bar0_idxs + [int(s["idx"]) for s in counted_bar0_sites])
        findings.append(
            AuditFinding(
                rule_id="COM-026",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(all_idxs[0], all_idxs[-1] + 1),
                insn_indices=all_idxs,
                title="P0 BAR 0 Partial-Count Collision With __syncthreads() (Trap 715)",
                detail=(
                    f"{len(counted_bar0_sites)} partial-count BAR 0 instruction(s) collide with "
                    f"Barrier 0 ({len(full_cta_bar0_idxs)} full-CTA BAR.SYNC 0 site(s), threads={threads}). "
                    "On BOTH SM120 and B300 (RD13 JJ-2, II-9), using partial-count BAR.{SYNC,RED,ARV} on "
                    "Barrier 0 alongside __syncthreads() throws CUDA_ERROR_ILLEGAL_INSTRUCTION (715) "
                    "whenever subgroups exit asynchronously; reserve BAR 0 strictly for full-CTA "
                    "__syncthreads() and assign subgroup barriers to BAR 1..15."
                ),
                estimated_impact="Fatal Trap 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION)",
                recommended_pass=None,
                metadata={
                    "kind": "bar0_partial_count_trap715",
                    "count": len(counted_bar0_sites),
                    "full_cta_bar0_indices": full_cta_bar0_idxs,
                    "sites": counted_bar0_sites[:32],
                },
            )
        )

    # (b) 20-bit mbarrier.expect_tx overflow Trap 719 (single >= 2^20 or cumulative > 2^20)
    def _extract_syncs_tx_bytes(ins: SassInsn) -> int | None:
        if ins.guard == "@!PT" or ins.base_op.upper() != "SYNCS":
            return None
        if not (ins.has_modifier("TRANS64") or ins.has_modifier("EXPECT_TX")):
            return None
        if ins.has_modifier("PHASECHK") or ins.has_modifier("TRYWAIT") or ins.has_modifier("WAIT"):
            return None
        if not (ins.has_modifier("ARRIVE") or ins.has_modifier("EXPECT_TX")):
            return None
        for tok in reversed(ins.operands):
            t = tok.strip()
            if "[" in t or _is_pred_token(t):
                continue
            v = _parse_signed_int_tok(t)
            if v is not None:
                return v
            tu = t.upper()
            m_u = re.fullmatch(r"UR(\d+)", tu)
            if m_u:
                return ur_const.get(int(m_u.group(1)))
            m_r = re.fullmatch(r"R(\d+)", tu)
            if m_r:
                return r_const.get(int(m_r.group(1)))
            break
        return None

    single_tx_sites: list[dict[str, Any]] = []
    cum_tx_sites: list[dict[str, Any]] = []
    blk_ranges = [(blk.start, blk.end) for blk in k.blocks] if k.blocks else [(0, len(k.insns))]

    for b_start, b_end in blk_ranges:
        cum_bytes = 0
        cum_idxs: list[int] = []
        reported_cum = False
        for i in range(b_start, b_end):
            ins = k.insns[i]
            if ins.guard == "@!PT":
                continue
            op = ins.base_op.upper()
            if op == "SYNCS" and (ins.has_modifier("PHASECHK") or ins.has_modifier("TRYWAIT") or ins.has_modifier("WAIT")):
                cum_bytes = 0
                cum_idxs = []
                reported_cum = False
                continue
            if op == "BAR" and ins.has_modifier("SYNC"):
                cum_bytes = 0
                cum_idxs = []
                reported_cum = False
                continue
            tx = _extract_syncs_tx_bytes(ins)
            if tx is not None and tx > 0:
                if tx > max_single_tx:
                    single_tx_sites.append({"idx": i, "opcode": ins.opcode_full, "tx_bytes": tx})
                cum_bytes += tx
                cum_idxs.append(i)
                if cum_bytes > max_cum_tx and not reported_cum:
                    cum_tx_sites.append({
                        "indices": list(cum_idxs),
                        "cumulative_bytes": cum_bytes,
                        "call_count": len(cum_idxs),
                    })
                    reported_cum = True

    if single_tx_sites:
        idxs = [int(s["idx"]) for s in single_tx_sites]
        findings.append(
            AuditFinding(
                rule_id="COM-026",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="P0 20-Bit mbarrier.expect_tx Overflow (>= 2^20 B -> Trap 719)",
                detail=(
                    f"{len(single_tx_sites)} SYNCS.ARRIVE.TRANS64 expect_tx call(s) request >= 2^20 B "
                    f"(e.g. {single_tx_sites[0]['tx_bytes']:,} B at insn {single_tx_sites[0]['idx']}). "
                    "Blackwell mbarrier.expect_tx uses a 20-bit single-call byte counter (max 1,048,575 B); "
                    "tx_bytes >= 1,048,576 (0x100000) deterministically traps CUDA_ERROR_LAUNCH_FAILED (719, RD13 HH-B300-2b)."
                ),
                estimated_impact="Fatal Trap 719 (CUDA_ERROR_LAUNCH_FAILED)",
                recommended_pass=None,
                metadata={
                    "kind": "mbar_expect_tx_20bit_trap719",
                    "count": len(single_tx_sites),
                    "max_single_bytes": max_single_tx,
                    "sites": single_tx_sites[:32],
                },
            )
        )

    if cum_tx_sites and not single_tx_sites:
        all_c = sorted({idx for s in cum_tx_sites for idx in s["indices"]})
        findings.append(
            AuditFinding(
                rule_id="COM-026",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(all_c[0], all_c[-1] + 1),
                insn_indices=all_c,
                title="P0 Cumulative mbarrier.expect_tx Exceeds Signed 21-Bit Limit (> 2^20 B -> Trap 719)",
                detail=(
                    f"{len(cum_tx_sites)} unwaited expect_tx burst(s) accumulate > 2^20 B "
                    f"(e.g. {cum_tx_sites[0]['cumulative_bytes']:,} B across {cum_tx_sites[0]['call_count']} calls). "
                    "Blackwell's internal signed 21-bit tx-count [-2^20, 2^20-1] traps rc=719 above 1,048,576 B "
                    "(e.g. N=129 x 8,192 B; RD13 HH-B300-2b). Keep cumulative outstanding tx_bytes <= 1,048,576 B."
                ),
                estimated_impact="Fatal Trap 719 (CUDA_ERROR_LAUNCH_FAILED)",
                recommended_pass=None,
                metadata={
                    "kind": "mbar_expect_tx_20bit_cumulative_trap719",
                    "count": len(cum_tx_sites),
                    "max_cum_bytes": max_cum_tx,
                    "sites": cum_tx_sites[:16],
                },
            )
        )

    # (c) SM120 NANOSLEEP.SYNCS (+25.1 W) & mbarrier.test_wait livelock (W=32, 5,038c)
    if is_sm120:
        ns_syncs = [
            ins.idx
            for ins in k.insns
            if ins.guard != "@!PT" and ins.base_op.upper() == "NANOSLEEP" and ins.has_modifier("SYNCS")
        ]
        if ns_syncs:
            findings.append(
                AuditFinding(
                    rule_id="COM-026",
                    severity="high",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=(ns_syncs[0], ns_syncs[-1] + 1),
                    insn_indices=ns_syncs,
                    title="SM120 NANOSLEEP.SYNCS mbarrier Timeout Hint Power Trap (+25.1 W)",
                    detail=(
                        f"{len(ns_syncs)} NANOSLEEP.SYNCS instruction(s) detected on SM120. On SM120 "
                        "(RD13 JJ-4), adding a timeout hint to mbarrier.try_wait worsens power by +25.1 W "
                        "(252.4 W, 7.66x pJ_tot / 18.11x pJ_dyn worse than BAR.SYNC); drop the timeout hint "
                        "or use hardware BAR.SYNC."
                    ),
                    estimated_impact="-25.1 W / up to 7.66x lower pJ_tot",
                    recommended_pass=None,
                    metadata={"kind": "sm120_nanosleep_syncs_power_trap", "count": len(ns_syncs)},
                )
            )

        test_wait_loop = [
            ins.idx
            for ins in k.insns
            if ins.guard != "@!PT"
            and ins.base_op.upper() == "SYNCS"
            and ins.has_modifier("PHASECHK")
            and not ins.has_modifier("TRYWAIT")
            and k.loop_of(ins.idx) is not None
        ]
        if test_wait_loop:
            findings.append(
                AuditFinding(
                    rule_id="COM-026",
                    severity="medium",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=(test_wait_loop[0], test_wait_loop[-1] + 1),
                    insn_indices=test_wait_loop,
                    title="SM120 mbarrier.test_wait.parity Spin-Loop Livelock Risk at W=32 (5,038c)",
                    detail=(
                        f"{len(test_wait_loop)} SYNCS.PHASECHK (non-TRYWAIT test_wait) polling loop(s) "
                        "detected on SM120. At W=32 on SM120 (RD13 JJ-4), mbarrier.test_wait spin livelocks "
                        "at 5,038 cy; use hardware BAR.SYNC or mbarrier.try_wait without timeout."
                    ),
                    estimated_impact="Avoids 5,038c W=32 livelock on SM120",
                    recommended_pass=None,
                    metadata={"kind": "sm120_mbar_test_wait_livelock", "count": len(test_wait_loop)},
                )
            )

    # (d) BAR.RED.POPC 4-warp SMSP staircase, pure-warp mbarrier energy advisory, & B300 reg-count BAR.SYNC
    if popc_cliff_sites:
        idxs = [int(s["idx"]) for s in popc_cliff_sites]
        s0 = popc_cliff_sites[0]
        findings.append(
            AuditFinding(
                rule_id="COM-026",
                severity="medium",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="BAR.RED.POPC 4-Warp SMSP-Occupancy Staircase Crossing (ceil(W/4))",
                detail=(
                    f"{len(popc_cliff_sites)} BAR.RED.POPC site(s) synchronize a non-multiple-of-4 warp count "
                    f"(e.g. {s0['threads']} threads = W={s0['warps']} warps -> SMSP tier {s0['smsp_tier']}). "
                    "On BOTH SM120 and B300 (RD13 JJ-6, II-10), BAR.RED.POPC follows a discrete 4-warp "
                    "SMSP-occupancy staircase (+9.13/+9.31c at W=4->5, +16.22/+14.81c at W=8->9, "
                    "+10.98..12.30c at 12->13/16->17/24->25; flat +2.0c/W inside each tier). Align "
                    "warpgroups to multiples of 4 warps (128 threads); note BAR.RED.POPC beats optimal "
                    "VOTE+ATOMS/VOTE+STS+REDUX by 4.86-5.33x pJ_dyn (-152..-158 W SM120 / -107.6 W B300)."
                ),
                estimated_impact="Avoids +9..16c discrete SMSP staircase jumps",
                recommended_pass=None,
                metadata={"kind": "bar_red_popc_4warp_staircase", "count": len(popc_cliff_sites), "sites": popc_cliff_sites[:16]},
            )
        )

    syncs_arr = [
        ins.idx
        for ins in k.insns
        if ins.guard != "@!PT" and ins.base_op.upper() == "SYNCS" and ins.has_modifier("ARRIVE") and not ins.has_modifier("TRANS64")
    ]
    syncs_wait = [
        ins.idx
        for ins in k.insns
        if ins.guard != "@!PT" and ins.base_op.upper() == "SYNCS" and (ins.has_modifier("PHASECHK") or ins.has_modifier("TRYWAIT") or ins.has_modifier("WAIT"))
    ]
    has_async_engine = any(
        ins.base_op.upper() in ("UTMALDG", "UTMASTG", "UBLKCP", "UBLKRED", "UTCBAR", "UTCCP", "UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCMMA", "UTCIMMA")
        for ins in k.insns
    )
    if syncs_arr and syncs_wait and not has_async_engine:
        all_m = sorted(set(syncs_arr + syncs_wait))
        ratio_str = "3.99x pJ_tot (-10.95 W)" if is_b300 else "3.61-5.75x pJ_tot / 4.97-11.57x pJ_dyn (-10..-51 W)"
        findings.append(
            AuditFinding(
                rule_id="COM-026",
                severity="medium",
                arch=ctx.arch,
                kernel=k.name,
                window=(all_m[0], all_m[-1] + 1),
                insn_indices=all_m,
                title="Pure Warp-to-Warp mbarrier Sync (Prefer Hardware BAR.SYNC: 4-12x Energy Win)",
                detail=(
                    f"Detected {len(syncs_arr)} SYNCS.ARRIVE + {len(syncs_wait)} SYNCS wait site(s) "
                    "without TMA/tcgen05 async transactions. For pure warp-to-warp CTA synchronization, "
                    f"hardware BAR.SYNC saves {ratio_str} over mbarrier and clock-gates -24.6..-25.9 W "
                    "below active NOP/NANOSLEEP(0) (0.50 warp arr/cy/SM controller across 16 IDs, RD13 JJ-4, II-9)."
                ),
                estimated_impact=f"{ratio_str} energy savings via hardware BAR.SYNC",
                recommended_pass=None,
                metadata={"kind": "mbar_pure_warp_energy_advisory", "arrive_count": len(syncs_arr), "wait_count": len(syncs_wait)},
            )
        )

    if b300_reg_bar_idxs:
        findings.append(
            AuditFinding(
                rule_id="COM-026",
                severity="low",
                arch=ctx.arch,
                kernel=k.name,
                window=(b300_reg_bar_idxs[0], b300_reg_bar_idxs[-1] + 1),
                insn_indices=b300_reg_bar_idxs,
                title="B300 Register-Count BAR.SYNC (+12.0c Penalty vs Immediate Count)",
                detail=(
                    f"{len(b300_reg_bar_idxs)} B300 BAR.SYNC instruction(s) pass a register thread count "
                    "(24.7 + 2*W cy) instead of an immediate thread count (12.66 + 2*W cy). Switching to "
                    "compile-time immediate count saves exact -12.00 cycles per barrier (RD13 II-9)."
                ),
                estimated_impact="-12.00 cycles per B300 BAR.SYNC",
                recommended_pass=None,
                metadata={"kind": "b300_bar_sync_reg_count_tax", "count": len(b300_reg_bar_idxs)},
            )
        )

    return findings


def _detect_tma_swizzle_mode(ins: SassInsn, kernel_swizzle: str | None) -> str | None:
    """Detect TMA swizzle mode from instruction modifiers or kernel-level annotation."""
    for mod_name in ("ATOM_32B_FLIP_8B", "FLIP_8B", "ATOM_64B", "ATOM_32B", "SWZ_128B", "SWZ_64B", "SWZ_32B", "SWZ_NONE"):
        if ins.has_modifier(mod_name) or ins.has_modifier_substr(mod_name):
            return "ATOM_32B_FLIP_8B" if mod_name == "FLIP_8B" else mod_name
    return kernel_swizzle


def _resolve_tma_smem_addrs(
    ins: SassInsn,
    r_const: dict[int, int],
    ur_const: dict[int, int],
) -> list[int]:
    """Resolve static SMEM addresses (< 256 KiB) referenced by bracketed operands of a TMA op."""
    addrs: list[int] = []
    for tok in ins.operands:
        s = tok.strip()
        if "[" not in s or s.lower().startswith(("c[", "desc[", "gdesc[", "idesc[", "tmem[")):
            continue
        m_br = _TMA_SMEM_OFF_RE.search(s)
        if not m_br:
            continue
        inner = m_br.group(1).strip()
        # Case 1: pure literal [0x480]
        lit = _parse_signed_int_tok(inner)
        if lit is not None and 0 <= lit < 0x40000:
            addrs.append(lit)
            continue
        # Case 2: [reg +/- imm] or [reg]
        m_off = re.search(r"([+-])\s*(0x[0-9a-fA-F]+|\d+)\s*$", inner)
        imm = 0
        reg_part = inner
        if m_off:
            v = int(m_off.group(2), 0)
            imm = -v if m_off.group(1) == "-" else v
            reg_part = inner[: m_off.start()].strip()
        regs = re.findall(r"\b(U?R\d+|U?RZ)\b", reg_part.upper())
        if regs:
            all_known = True
            base_v = 0
            for rt in regs:
                if rt in ("RZ", "URZ"):
                    continue
                if rt.startswith("UR"):
                    u = int(rt[2:])
                    if u in ur_const:
                        base_v += ur_const[u]
                    else:
                        all_known = False
                else:
                    r = int(rt[1:])
                    if r in r_const:
                        base_v += r_const[r]
                    else:
                        all_known = False
            if all_known:
                eff = base_v + imm
                if 0 <= eff < 0x40000:
                    addrs.append(eff)
            elif m_off and 0 <= imm < 0x40000:
                addrs.append(imm)
    return addrs


def rule_com_027_tma_p0_traps_and_swizzle_align(ctx: AuditContext) -> list[AuditFinding]:
    """COM-027: P0 TMA Traps (`boxDim[1]!=1`, `UTMASTG`/`SCATTER4` `r<0`, `128 B` SMEM Align, `0x080` Swizzle Phase-Shift, Illegal Swizzle Dir, RD13 HH)."""
    k = ctx.kernel
    if not k.insns:
        return []

    tma_insns = [
        ins
        for ins in k.insns
        if ins.guard != "@!PT" and ins.base_op.upper() in ("UTMALDG", "UTMASTG", "UTMAPF")
    ]
    if not tma_insns:
        return []

    ur_const, r_const = _collect_static_reg_consts(k)
    has_ldsm_stsm = any(
        ins.guard != "@!PT" and ins.base_op.upper() in ("LDSM", "STSM") for ins in k.insns
    )

    kernel_swizzle: str | None = None
    m_swz = _TMA_SWIZZLE_DIRECTIVE_RE.search(k.raw_text or "")
    if m_swz:
        swz_tok = m_swz.group(1).upper()
        kernel_swizzle = "ATOM_32B_FLIP_8B" if swz_tok == "FLIP_8B" else swz_tok

    findings: list[AuditFinding] = []
    align128_sites: list[dict[str, Any]] = []
    phase080_crit_sites: list[dict[str, Any]] = []
    phase080_adv_sites: list[dict[str, Any]] = []
    flip8b_s2g_idxs: list[int] = []
    atom64b_g2s_idxs: list[int] = []
    neg_store_sites: list[dict[str, Any]] = []

    has_g4_s4 = any(
        ins.has_modifier("GATHER4") or ins.has_modifier("SCATTER4") for ins in tma_insns
    )

    # 1. GATHER4 / SCATTER4 boxDim[1] != 1 Trap 715
    if has_g4_s4:
        bad_bdim1: list[int] = []
        for m_b in _TMA_BOXDIM_RE.finditer(k.raw_text or ""):
            val_s = m_b.group(2) or m_b.group(3) or m_b.group(4)
            if val_s is not None:
                v = int(val_s, 0)
                if not validate_tma_gather4_scatter4_boxdim(v):
                    bad_bdim1.append(v)
        if bad_bdim1:
            g4s4_idxs = [
                ins.idx for ins in tma_insns if ins.has_modifier("GATHER4") or ins.has_modifier("SCATTER4")
            ]
            findings.append(
                AuditFinding(
                    rule_id="COM-027",
                    severity="critical",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=(g4s4_idxs[0], g4s4_idxs[-1] + 1),
                    insn_indices=g4s4_idxs,
                    title="P0 TMA GATHER4/SCATTER4 boxDim[1] != 1 Unconditional Trap 715",
                    detail=(
                        f"GATHER4/SCATTER4 kernel specifies boxDim[1]={bad_bdim1[0]} (must be strictly 1). "
                        "cuTensorMapEncodeTiled silently returns CUDA_SUCCESS for boxDim[1] > 1, but "
                        "hardware UTMALDG.2D.GATHER4 & UTMASTG.2D.SCATTER4 unconditionally trap "
                        "CUDA_ERROR_ILLEGAL_INSTRUCTION (715) on BOTH SM120 and B300 (RD13 HH-SM120-2f, HH-B300-1g)."
                    ),
                    estimated_impact="Fatal Trap 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION)",
                    recommended_pass=None,
                    metadata={
                        "kind": "tma_gather4_scatter4_boxdim1_trap715",
                        "count": len(g4s4_idxs),
                        "box_dim_1_values": bad_bdim1,
                    },
                )
            )

    for ins in tma_insns:
        op = ins.base_op.upper()
        if op == "UTMAPF":
            continue
        direction = "S2G" if op == "UTMASTG" else "G2S"
        swz_mode = _detect_tma_swizzle_mode(ins, kernel_swizzle)

        # 2. Illegal swizzle directions (FLIP_8B S2G -> 715, ATOM_64B G2S -> 715)
        if direction == "S2G" and swz_mode == "ATOM_32B_FLIP_8B":
            flip8b_s2g_idxs.append(ins.idx)
        elif direction == "G2S" and swz_mode == "ATOM_64B":
            atom64b_g2s_idxs.append(ins.idx)

        # 3 & 4. 128 B SMEM align Trap 716 & 0x080 absolute-SMEM swizzle phase-shift
        for addr in _resolve_tma_smem_addrs(ins, r_const, ur_const):
            if addr % 128 != 0:
                align128_sites.append({
                    "idx": ins.idx,
                    "opcode": ins.opcode_full,
                    "smem_addr": addr,
                    "mod_128": addr % 128,
                })
            elif swz_mode is not None:
                req = TMA_SWIZZLE_MIN_ALIGN.get(swz_mode, 128)
                if addr % req != 0:
                    phase080_crit_sites.append({
                        "idx": ins.idx,
                        "opcode": ins.opcode_full,
                        "smem_addr": addr,
                        "swizzle_mode": swz_mode,
                        "required_align_bytes": req,
                    })
            elif (addr & 0x80) != 0 and has_ldsm_stsm:
                phase080_adv_sites.append({
                    "idx": ins.idx,
                    "opcode": ins.opcode_full,
                    "smem_addr": addr,
                })

        # 5. UTMASTG / UTMASTG.2D.SCATTER4 negative coordinate (r < 0 / x < 0 -> Trap 715)
        if op == "UTMASTG":
            for tok in ins.operands:
                t = tok.strip()
                if t.lower().startswith(("desc[", "gdesc[", "c[", "tmem[")):
                    continue
                if "[" in t:
                    continue
                lit = _parse_signed_int_tok(t)
                if lit is not None and (lit < 0 or lit >= 0x80000000):
                    neg_store_sites.append({
                        "idx": ins.idx,
                        "opcode": ins.opcode_full,
                        "operand": t,
                        "coord_val": lit - 0x100000000 if lit >= 0x80000000 else lit,
                    })
                    break
                tu = t.upper()
                m_u = re.fullmatch(r"UR(\d+)", tu)
                if m_u:
                    v = ur_const.get(int(m_u.group(1)))
                    if v is not None and v >= 0x80000000:
                        neg_store_sites.append({
                            "idx": ins.idx,
                            "opcode": ins.opcode_full,
                            "operand": t,
                            "coord_val": v - 0x100000000,
                        })
                        break
                m_r = re.fullmatch(r"R(\d+)", tu)
                if m_r:
                    v = r_const.get(int(m_r.group(1)))
                    if v is not None and v >= 0x80000000:
                        neg_store_sites.append({
                            "idx": ins.idx,
                            "opcode": ins.opcode_full,
                            "operand": t,
                            "coord_val": v - 0x100000000,
                        })
                        break

    if align128_sites:
        idxs = sorted({int(s["idx"]) for s in align128_sites})
        findings.append(
            AuditFinding(
                rule_id="COM-027",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="P0 TMA SMEM Address Not 128 B-Aligned (Trap 716 Even Under SWZ_NONE)",
                detail=(
                    f"{len(align128_sites)} TMA instruction(s) target a non-128 B-aligned SMEM address "
                    f"(e.g. 0x{align128_sites[0]['smem_addr']:x} at insn {align128_sites[0]['idx']}). "
                    "All 4 TMA engines (UTMALDG.2D, GATHER4, UTMASTG.2D, SCATTER4) require strict "
                    "smem_addr % 128 == 0 even under SWZ_NONE, throwing Trap 716 (+16/+32/+64 B) on BOTH "
                    "SM120 and B300 (RD13 HH-SM120-2f, HH-B300-1g)."
                ),
                estimated_impact="Fatal Trap 716 (CUDA_ERROR_MISALIGNED_ADDRESS)",
                recommended_pass=None,
                metadata={"kind": "tma_smem_align_128b_trap716", "count": len(align128_sites), "sites": align128_sites[:32]},
            )
        )

    if phase080_crit_sites:
        idxs = sorted({int(s["idx"]) for s in phase080_crit_sites})
        s0 = phase080_crit_sites[0]
        findings.append(
            AuditFinding(
                rule_id="COM-027",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="P0 TMA 0x080 Absolute-SMEM Swizzle Phase-Shift Corruption Trap",
                detail=(
                    f"{len(phase080_crit_sites)} swizzled TMA site(s) use a 128 B-aligned SMEM base that "
                    f"misses full swizzle-period alignment (e.g. 0x{s0['smem_addr']:x} under {s0['swizzle_mode']} "
                    f"requires {s0['required_align_bytes']} B alignment at insn {s0['idx']}). Hardware TMA "
                    "swizzles on ABSOLUTE CTA SMEM address A (0x080 shift throws NO trap 716 yet causes "
                    "100% silent data corruption across all 6 non-NONE modes; align bases to 256 B "
                    "[SWZ_32B/ATOM_64B], 512 B [SWZ_64B/ATOM_32B/FLIP_8B], or 1,024 B [SWZ_128B], RD13 HH)."
                ),
                estimated_impact="Correctness / 100% silent swizzle corruption (no hardware trap)",
                recommended_pass=None,
                metadata={"kind": "tma_swizzle_0x080_phase_shift", "count": len(phase080_crit_sites), "sites": phase080_crit_sites[:32]},
            )
        )
    elif phase080_adv_sites:
        idxs = sorted({int(s["idx"]) for s in phase080_adv_sites})
        findings.append(
            AuditFinding(
                rule_id="COM-027",
                severity="high",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="TMA Odd-128 B (0x080) SMEM Base Phase-Shift Risk Under Swizzled LDSM/STSM",
                detail=(
                    f"{len(phase080_adv_sites)} TMA site(s) land on an odd 128 B SMEM offset "
                    f"(e.g. 0x{phase080_adv_sites[0]['smem_addr']:x}) alongside LDSM/STSM. A single 8 B "
                    "mbarrier placed before __align__(128) SMEM shifts the tile to 0x080 and causes "
                    "100% silent corruption under any swizzle mode (align to 256/512/1,024 B, RD13 HH)."
                ),
                estimated_impact="100% silent swizzle corruption if descriptor is non-NONE",
                recommended_pass=None,
                metadata={"kind": "tma_swizzle_0x080_phase_shift_advisory", "count": len(phase080_adv_sites), "sites": phase080_adv_sites[:32]},
            )
        )

    if neg_store_sites:
        idxs = sorted({int(s["idx"]) for s in neg_store_sites})
        s0 = neg_store_sites[0]
        findings.append(
            AuditFinding(
                rule_id="COM-027",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="P0 UTMASTG / SCATTER4 Negative Coordinate (r < 0 / x < 0) Trap 715",
                detail=(
                    f"{len(neg_store_sites)} UTMASTG/SCATTER4 store(s) pass a negative coordinate "
                    f"({s0['operand']}={s0['coord_val']} at insn {s0['idx']}). While positive OOB rows "
                    "r >= NROWS silently drop (rc=0), ANY negative store coordinate (r < 0 or x < 0) "
                    "unconditionally throws CUDA_ERROR_ILLEGAL_INSTRUCTION (715) on BOTH SM120 and B300 "
                    "(RD13 HH-SM120-2f, HH-B300-1g). Clamp/predicate all TMA store coordinates >= 0."
                ),
                estimated_impact="Fatal Trap 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION)",
                recommended_pass=None,
                metadata={"kind": "tma_store_neg_coord_trap715", "count": len(neg_store_sites), "sites": neg_store_sites[:32]},
            )
        )

    if flip8b_s2g_idxs:
        findings.append(
            AuditFinding(
                rule_id="COM-027",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(flip8b_s2g_idxs[0], flip8b_s2g_idxs[-1] + 1),
                insn_indices=flip8b_s2g_idxs,
                title="P0 TMA ATOM_32B_FLIP_8B Illegal on UTMASTG (S2G Trap 715)",
                detail=(
                    f"{len(flip8b_s2g_idxs)} UTMASTG instruction(s) use ATOM_32B_FLIP_8B swizzle, "
                    "which is legal for G2S (UTMALDG) ONLY and traps rc=715 on S2G on SM120 & B300 (RD13 HH)."
                ),
                estimated_impact="Fatal Trap 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION)",
                recommended_pass=None,
                metadata={"kind": "tma_flip8b_s2g_trap715", "count": len(flip8b_s2g_idxs)},
            )
        )

    if atom64b_g2s_idxs:
        findings.append(
            AuditFinding(
                rule_id="COM-027",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(atom64b_g2s_idxs[0], atom64b_g2s_idxs[-1] + 1),
                insn_indices=atom64b_g2s_idxs,
                title="P0 TMA ATOM_64B Illegal on UTMALDG (G2S Trap 715)",
                detail=(
                    f"{len(atom64b_g2s_idxs)} UTMALDG instruction(s) use ATOM_64B swizzle, "
                    "which is legal for S2G (UTMASTG) ONLY and traps rc=715 on G2S on SM120 & B300 (RD13 HH)."
                ),
                estimated_impact="Fatal Trap 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION)",
                recommended_pass=None,
                metadata={"kind": "tma_atom64b_g2s_trap715", "count": len(atom64b_g2s_idxs)},
            )
        )

    return findings


# ===========================================================================
# RD14 (Wave 10: Fronts KK, LL) Certified P0 Silicon Laws (COM-028 .. COM-031)
# ===========================================================================

_IMAD_WIDE_RDHI_ALU_CONSUMERS = frozenset({
    "IMAD", "IADD3", "IADD", "LOP3", "SHF", "SGXT", "BMSK", "PRMT", "LEA",
    "MOV", "SEL", "ISETP", "IMNMX", "IABS", "IDP", "VIADD", "VIMNMX",
    "VIADDMNMX", "VIMNMX3", "FFMA", "FFMA2", "FADD", "FADD2", "FMUL", "FMUL2",
    "HFMA2", "HADD2", "HMUL2", "FHFMA", "FHADD", "F2FP", "I2FP", "F2IP",
    "FSEL", "FSETP", "FMNMX", "FMNMX3", "FRND",
})


def _extract_raw128_words(ins: SassInsn) -> tuple[int, int] | None:
    """Return ``(lo_word, hi_word)`` for ``__raw__0x<32hex>`` or inline raw/nvdisasm hex annotations."""
    m_raw = _RAW_HEX128_COM_RE.match(ins.opcode_full.strip())
    if m_raw:
        w = int(m_raw.group(1), 16)
        return (w & ((1 << 64) - 1), w >> 64)
    line = ins.raw_line or ""
    m_r128 = _INLINE_RAW128_RE.search(line)
    if m_r128:
        w = int(m_r128.group(1), 16)
        return (w & ((1 << 64) - 1), w >> 64)
    m_pair = _NVDISASM_HEX_PAIR_RE.search(line)
    if m_pair:
        return (int(m_pair.group(1), 16), int(m_pair.group(2), 16))
    return None


def _extract_insn_sched_mark(ins: SassInsn) -> tuple[int, str | None]:
    """Extract Blackwell ``bits[124:122]`` (``(hi_word >> 58) & 0x7``) scheduler mark from IR or raw control words."""
    if ins.ctrl is not None and ins.ctrl.sched_mark != 0:
        return (ins.ctrl.sched_mark & 0x7, "ctrl")
    words = _extract_raw128_words(ins)
    if words is not None:
        code, _ = decode_sched_mark(words[1])
        return (code, "raw128")
    line = ins.raw_line or ""
    m_hi = _INLINE_HI_WORD_RE.search(line)
    if m_hi:
        code, _ = decode_sched_mark(int(m_hi.group(1), 16))
        return (code, "hi_word")
    if ins.has_modifier("EXEMPT"):
        return (0b101, "modifier")
    if _INLINE_EXEMPT_TAG_RE.search(line):
        return (0b101, "annotation")
    return (0, None)


def _is_bar_op_or_raw(ins: SassInsn) -> bool:
    if ins.base_op.upper() == "BAR":
        return True
    words = _extract_raw128_words(ins)
    if words is not None:
        lo12 = words[0] & 0xFFF
        return (lo12 & 0x1FF) == 0x11D
    return False


def _is_syncs_op_or_raw(ins: SassInsn) -> bool:
    if ins.base_op.upper() == "SYNCS":
        return True
    words = _extract_raw128_words(ins)
    if words is not None:
        return (words[0] & 0xFFF) == 0x9A7
    return False


def _is_fence_view_async_s_or_raw(ins: SassInsn) -> bool:
    if _is_fence_view_async_s(ins):
        return True
    words = _extract_raw128_words(ins)
    if words is not None:
        return (words[0] & 0xFFF) == 0x3C6
    return False


def _is_ublkcp_op_or_raw(ins: SassInsn) -> bool:
    if ins.base_op.upper() == "UBLKCP":
        return True
    words = _extract_raw128_words(ins)
    if words is not None:
        return (words[0] & 0x1FF) == 0x1BA
    return False


def _is_membar_all_cta_or_raw(ins: SassInsn) -> bool:
    if ins.base_op.upper() == "MEMBAR" and ins.has_modifier("ALL") and (
        ins.has_modifier("CTA") or ins.has_modifier("GPU") or ins.has_modifier("SYS")
    ):
        return True
    words = _extract_raw128_words(ins)
    if words is not None:
        return (words[0] & 0xFFF) == 0x992 and bool(words[1] & 0x8000)
    return False


def rule_com_028_bar_exempt_and_dual_exempt_async_proxy(ctx: AuditContext) -> list[AuditFinding]:
    """COM-028: P0 `BAR.* [EXEMPT]` 1-Bit `pending_bar` Clobber Ban & Dual-`EXEMPT` `FENCE.VIEW.ASYNC.S + UBLKCP` Without `MEMBAR.ALL.CTA` (RD14 KK-3, KK-4)."""
    k = ctx.kernel
    if not k.insns:
        return []

    findings: list[AuditFinding] = []

    # (a) RD14 KK-3 / KK-S3: ANY BAR.* carrying bits[124:122] == 0b101 (EXEMPT) clobbers
    #     the 1-bit pending_bar latch (444/444 stale; BAR.ARV [EX] clobbers exact N-1 non-completing
    #     warps!). SYNCS.ARRIVE [EX] is 100% hardware-disjoint (0/444) and explicitly allowed!
    bar_exempt_sites: list[dict[str, Any]] = []
    bar_exempt_idxs: list[int] = []
    for ins in k.insns:
        if ins.guard == "@!PT" or _is_syncs_op_or_raw(ins):
            continue
        if not _is_bar_op_or_raw(ins):
            continue
        mark, src = _extract_insn_sched_mark(ins)
        if mark == 0b101:
            bar_exempt_idxs.append(ins.idx)
            bar_exempt_sites.append({
                "idx": ins.idx,
                "opcode": ins.opcode_full,
                "sched_mark": mark,
                "sched_mark_name": SCHED_MARK_NAMES.get(mark, "EXEMPT"),
                "mark_source": src,
            })

    if bar_exempt_idxs:
        s0 = bar_exempt_sites[0]
        findings.append(
            AuditFinding(
                rule_id="COM-028",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(bar_exempt_idxs[0], bar_exempt_idxs[-1] + 1),
                insn_indices=bar_exempt_idxs,
                title="P0 BAR.* [EXEMPT] (bits[124:122]=101) 1-Bit pending_bar Latch Clobber",
                detail=(
                    f"{len(bar_exempt_idxs)} BAR.* instruction(s) (e.g. `{s0['opcode']}` at insn "
                    f"{s0['idx']}, source={s0['mark_source']}) carry bits[124:122] == 0b101 (EXEMPT). "
                    "On Blackwell (RD14 KK-3 / KK-S3), marking ANY BAR.SYNC/BAR.ARV/BAR.RED with "
                    "EXEMPT while a barrier is pending clobbers the SM's 1-bit pending_bar latch "
                    "(444/444 [100%] stale on B300 & 564/564 on SM120; BAR.ARV [EX] clobbers exact "
                    "N-1 non-completing warps!). Clear bits[124:122] to 000 on all BAR.* ops "
                    "(note: SYNCS.ARRIVE [EXEMPT] is 100% hardware-disjoint [0/444] and legal)."
                ),
                estimated_impact="Correctness / 100% silent barrier latch clobbering",
                recommended_pass=None,
                metadata={
                    "kind": "bar_exempt_pending_bar_clobber",
                    "count": len(bar_exempt_idxs),
                    "sites": bar_exempt_sites[:32],
                },
            )
        )

    # (b) RD14 KK-4 / KK-S3: FENCE.VIEW.ASYNC.S [EXEMPT] -> UBLKCP* [EXEMPT] without intervening
    #     MEMBAR.ALL.CTA (Class 3 BBBB unreleasable safety wall) yields 444/444 (100%) stale reads!
    has_fence_ex = any(
        ins.guard != "@!PT" and _is_fence_view_async_s_or_raw(ins) and _extract_insn_sched_mark(ins)[0] == 0b101
        for ins in k.insns
    )
    has_ublkcp_ex = any(
        ins.guard != "@!PT" and _is_ublkcp_op_or_raw(ins) and _extract_insn_sched_mark(ins)[0] == 0b101
        for ins in k.insns
    )
    if has_fence_ex and has_ublkcp_ex:
        dual_sites: list[dict[str, Any]] = []
        dual_idxs: list[int] = []

        if k.blocks:
            num_b = len(k.blocks)
            ex_in = [False] * num_b
            ex_out = [False] * num_b
            src_in: list[int | None] = [None] * num_b
            src_out: list[int | None] = [None] * num_b

            changed = True
            while changed:
                changed = False
                for blk in k.blocks:
                    b = blk.id
                    active = ex_in[b]
                    f_idx = src_in[b]
                    for i in range(blk.start, blk.end):
                        ins = k.insns[i]
                        if ins.guard == "@!PT":
                            continue
                        if _is_membar_all_cta_or_raw(ins):
                            active = False
                            f_idx = None
                        elif _is_fence_view_async_s_or_raw(ins):
                            if _extract_insn_sched_mark(ins)[0] == 0b101:
                                active = True
                                f_idx = i
                            else:
                                active = False
                                f_idx = None
                    if active != ex_out[b] or (src_out[b] is None and f_idx is not None):
                        ex_out[b] = active
                        if f_idx is not None:
                            src_out[b] = f_idx
                        changed = True
                    if active:
                        for succ in blk.succ:
                            if 0 <= succ < num_b:
                                if not ex_in[succ]:
                                    ex_in[succ] = True
                                    changed = True
                                if src_in[succ] is None and src_out[b] is not None:
                                    src_in[succ] = src_out[b]
                                    changed = True

            for blk in k.blocks:
                b = blk.id
                active = ex_in[b]
                f_idx = src_in[b]
                for i in range(blk.start, blk.end):
                    ins = k.insns[i]
                    if ins.guard == "@!PT":
                        continue
                    if _is_membar_all_cta_or_raw(ins):
                        active = False
                        f_idx = None
                    elif _is_fence_view_async_s_or_raw(ins):
                        if _extract_insn_sched_mark(ins)[0] == 0b101:
                            active = True
                            f_idx = i
                        else:
                            active = False
                            f_idx = None
                    elif active and _is_ublkcp_op_or_raw(ins) and _extract_insn_sched_mark(ins)[0] == 0b101:
                        dual_sites.append({
                            "fence_idx": f_idx,
                            "ublkcp_idx": i,
                            "ublkcp_op": ins.opcode_full,
                        })
                        if f_idx is not None:
                            dual_idxs.append(f_idx)
                        dual_idxs.append(i)
        else:
            active = False
            f_idx = None
            for ins in k.insns:
                if ins.guard == "@!PT":
                    continue
                if _is_membar_all_cta_or_raw(ins):
                    active = False
                    f_idx = None
                elif _is_fence_view_async_s_or_raw(ins):
                    if _extract_insn_sched_mark(ins)[0] == 0b101:
                        active = True
                        f_idx = ins.idx
                    else:
                        active = False
                        f_idx = None
                elif active and _is_ublkcp_op_or_raw(ins) and _extract_insn_sched_mark(ins)[0] == 0b101:
                    dual_sites.append({
                        "fence_idx": f_idx,
                        "ublkcp_idx": ins.idx,
                        "ublkcp_op": ins.opcode_full,
                    })
                    if f_idx is not None:
                        dual_idxs.append(f_idx)
                    dual_idxs.append(ins.idx)

        if dual_sites:
            idxs = sorted(set(dual_idxs))
            s0 = dual_sites[0]
            findings.append(
                AuditFinding(
                    rule_id="COM-028",
                    severity="critical",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=(idxs[0], idxs[-1] + 1),
                    insn_indices=idxs,
                    title="P0 Dual-EXEMPT Async-Proxy Hazard (FENCE.VIEW.ASYNC.S [EX] + UBLKCP [EX] Without MEMBAR.ALL.CTA)",
                    detail=(
                        f"{len(dual_sites)} dual-EXEMPT async-proxy path(s) (e.g. FENCE.VIEW.ASYNC.S [EX] "
                        f"at insn {s0['fence_idx']} -> `{s0['ublkcp_op']}` [EX] at insn {s0['ublkcp_idx']}) "
                        "omit an intervening MEMBAR.ALL.CTA (Class 3 BBBB unreleasable safety wall). On "
                        "Blackwell (RD14 KK-4 / KK-S3), marking BOTH FENCE.VIEW.ASYNC.S and UBLKCP with "
                        "EXEMPT without MEMBAR.ALL.CTA causes 444/444 (100%) stale async-proxy reads "
                        "(-5,630 cy B300 / 564/564 SM120); insert MEMBAR.ALL.CTA or drop EXEMPT on one op."
                    ),
                    estimated_impact="Correctness / 100% stale async-proxy corruption",
                    recommended_pass=None,
                    metadata={
                        "kind": "async_proxy_dual_exempt_without_membar_all_cta",
                        "count": len(dual_sites),
                        "sites": dual_sites[:32],
                    },
                )
            )

    return findings


def rule_com_029_sust_to_tld_stale_l1(ctx: AuditContext) -> list[AuditFinding]:
    """COM-029: P0 Same-Kernel `SUST` -> `TLD`/`TEX`/`TLD4` Stale-L1 Hazard (`CCTL.IVALL`-Immune, RD14 LL-8 / LL-S5)."""
    k = ctx.kernel
    if not k.insns:
        return []

    has_sust = any(ins.guard != "@!PT" and ins.base_op.upper() == "SUST" for ins in k.insns)
    has_tex = any(
        ins.guard != "@!PT" and ins.base_op.upper() in ("TLD", "TLD4", "TEX")
        for ins in k.insns
    )
    if not (has_sust and has_tex):
        return []

    sites: list[dict[str, Any]] = []
    offending: list[int] = []

    if k.blocks:
        num_b = len(k.blocks)
        sust_in = [False] * num_b
        sust_out = [False] * num_b
        fence_in = [False] * num_b
        fence_out = [False] * num_b
        src_in: list[int | None] = [None] * num_b
        src_out: list[int | None] = [None] * num_b

        changed = True
        while changed:
            changed = False
            for blk in k.blocks:
                b = blk.id
                s_seen = sust_in[b]
                f_seen = fence_in[b]
                s_idx = src_in[b]
                for i in range(blk.start, blk.end):
                    ins = k.insns[i]
                    if ins.guard == "@!PT":
                        continue
                    op = ins.base_op.upper()
                    if op == "SUST":
                        s_seen = True
                        s_idx = i
                        f_seen = False
                    elif s_seen and op in ("MEMBAR", "FENCE", "CCTL", "BAR", "ERRBAR"):
                        # RD14 LL-8: NONE of MEMBAR/FENCE/CCTL.IVALL*/BAR invalidate the TLD/TEX/TLD4 L1 domain!
                        f_seen = True
                if s_seen != sust_out[b] or f_seen != fence_out[b] or (src_out[b] is None and s_idx is not None):
                    sust_out[b] = s_seen
                    fence_out[b] = f_seen
                    if s_idx is not None:
                        src_out[b] = s_idx
                    changed = True
                if s_seen:
                    for succ in blk.succ:
                        if 0 <= succ < num_b:
                            if not sust_in[succ]:
                                sust_in[succ] = True
                                changed = True
                            if f_seen and not fence_in[succ]:
                                fence_in[succ] = True
                                changed = True
                            if src_in[succ] is None and src_out[b] is not None:
                                src_in[succ] = src_out[b]
                                changed = True

        for blk in k.blocks:
            b = blk.id
            s_seen = sust_in[b]
            f_seen = fence_in[b]
            s_idx = src_in[b]
            for i in range(blk.start, blk.end):
                ins = k.insns[i]
                if ins.guard == "@!PT":
                    continue
                op = ins.base_op.upper()
                if op == "SUST":
                    s_seen = True
                    s_idx = i
                    f_seen = False
                elif s_seen and op in ("MEMBAR", "FENCE", "CCTL", "BAR", "ERRBAR"):
                    f_seen = True
                elif s_seen and op in ("TLD", "TLD4", "TEX"):
                    sites.append({
                        "sust_idx": s_idx,
                        "tex_idx": i,
                        "tex_op": ins.opcode_full,
                        "had_ineffective_fence_or_cctl": f_seen,
                    })
                    if s_idx is not None:
                        offending.append(s_idx)
                    offending.append(i)
    else:
        s_seen = False
        f_seen = False
        s_idx = None
        for ins in k.insns:
            if ins.guard == "@!PT":
                continue
            op = ins.base_op.upper()
            if op == "SUST":
                s_seen = True
                s_idx = ins.idx
                f_seen = False
            elif s_seen and op in ("MEMBAR", "FENCE", "CCTL", "BAR", "ERRBAR"):
                f_seen = True
            elif s_seen and op in ("TLD", "TLD4", "TEX"):
                sites.append({
                    "sust_idx": s_idx,
                    "tex_idx": ins.idx,
                    "tex_op": ins.opcode_full,
                    "had_ineffective_fence_or_cctl": f_seen,
                })
                if s_idx is not None:
                    offending.append(s_idx)
                offending.append(ins.idx)

    if not sites:
        return []

    idxs = sorted(set(offending))
    ineff_cnt = sum(1 for s in sites if s["had_ineffective_fence_or_cctl"])
    ops_seen = sorted({str(s["tex_op"]) for s in sites})[:6]
    return [
        AuditFinding(
            rule_id="COM-029",
            severity="critical",
            arch=ctx.arch,
            kernel=k.name,
            window=(idxs[0], idxs[-1] + 1),
            insn_indices=idxs,
            title="P0 Same-Kernel SUST -> TLD/TEX/TLD4 Stale-L1 Hazard (CCTL.IVALL-Immune)",
            detail=(
                f"{len(sites)} texture load(s) ({', '.join(ops_seen)}) are reachable from a same-kernel "
                f"SUST surface store ({ineff_cnt} site(s) had intervening MEMBAR/FENCE/CCTL.IVALL that "
                "DO NOT cure this hazard!). On Blackwell (RD14 LL-2 / LL-8 / LL-S5), LDG, TLD, and SULD "
                "occupy 3 mutually non-aliasing L1 tag domains and CCTL.IVALL* wipes ONLY the LDG L1 "
                "domain: every in-kernel fence (membar.cta/gl/sys, fence.proxy.alias, CCTL.IVALL*) "
                "still returns 16/16 OLD stale texture lines. Use SULD for coherent same-kernel surface "
                "reads (132 c, 16/16 NEW) or split across a kernel launch boundary."
            ),
            estimated_impact="Correctness / 100% silent stale texture L1 reads (16/16 OLD)",
            recommended_pass=None,
            metadata={
                "kind": "sust_to_tld_stale_l1_hazard",
                "count": len(sites),
                "ineffective_fence_or_cctl_count": ineff_cnt,
                "sites": sites[:32],
            },
        )
    ]


def _carry_out_preds(ins: SassInsn) -> set[int]:
    """Extract carry-out destination predicate(s) ``P0..P6`` immediately following ``Rd`` on ``IADD3``/``IADD``/``IMAD``."""
    op = ins.base_op.upper()
    if op not in ("IADD3", "IADD", "IMAD") or len(ins.operands) < 2:
        return set()
    out: set[int] = set()
    for tok in ins.operands[1:3]:
        if not _is_pred_token(tok):
            break
        t = tok.strip().lstrip("!").upper()
        if len(t) == 2 and t[0] == "P" and t[1].isdigit() and int(t[1]) <= 6:
            out.add(int(t[1]))
    return out


def _carry_in_preds(ins: SassInsn) -> set[int]:
    """Extract carry-in source predicate(s) ``P0..P6`` on ``.X`` extended-precision ops (``IADD3.X``, ``IADD.X``, ``IMAD.X``)."""
    op = ins.base_op.upper()
    if op not in ("IADD3", "IADD", "IMAD") or not ins.has_modifier("X") or len(ins.operands) < 3:
        return set()
    # Skip Rd (idx 0) and any leading carry-out predicates (idx 1..2)
    idx = 1
    while idx < min(3, len(ins.operands)) and _is_pred_token(ins.operands[idx]):
        idx += 1
    # Carry-in predicate(s) appear in trailing operand positions after the register/imm sources
    preds: set[int] = set()
    for tok in ins.operands[idx:]:
        if _is_pred_token(tok):
            t = tok.strip().lstrip("!").upper()
            if len(t) == 2 and t[0] == "P" and t[1].isdigit() and int(t[1]) <= 6:
                preds.add(int(t[1]))
    return preds


def rule_com_030_p0_carry_raw_stall_floor(ctx: AuditContext) -> list[AuditFinding]:
    """COM-030: P0 `P0`-Carry RAW Stall Floor (`IADD3/IADD3.X -> IADD3.X >= 4`, B300 `IADD3 -> IMAD.X >= 5`, SM120 `IADD/IADD.X -> IADD.X/IADD3.X >= 5`, RD14 LL-9 / LL-S6)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("common", {})
    is_b300 = canonical_arch(ctx.arch) in SM103A_FAMILY
    iadd3_to_iadd3x_floor = int(cfg.get("carry_iadd3_to_iadd3x_floor", 4))
    b300_iadd3_to_imadx_floor = int(cfg.get("carry_iadd3_to_imadx_floor", 5))
    sm120_iadd_to_iaddx_floor = int(cfg.get("carry_iadd_to_iaddx_floor", 5))
    sm120_iadd_to_imadx_floor = int(cfg.get("carry_iadd_to_imadx_floor", 4))
    max_floor = max(
        iadd3_to_iadd3x_floor,
        b300_iadd3_to_imadx_floor if is_b300 else max(sm120_iadd_to_iaddx_floor, sm120_iadd_to_imadx_floor),
    )

    blk_ranges = [(blk.start, blk.end) for blk in k.blocks] if k.blocks else [(0, len(k.insns))]
    hazards: list[dict[str, Any]] = []

    for b_start, b_end in blk_ranges:
        for i in range(b_start, b_end):
            ins = k.insns[i]
            if ins.guard == "@!PT" or ins.ctrl is None:
                continue
            op_p = ins.base_op.upper()
            if op_p not in ("IADD3", "IADD"):
                continue
            live_preds = _carry_out_preds(ins)
            if not live_preds:
                continue

            acc_cy = 0
            for j in range(i + 1, b_end):
                prev = k.insns[j - 1]
                acc_cy += prev.ctrl.stall if prev.ctrl is not None else 1
                if acc_cy >= max_floor:
                    break
                cons = k.insns[j]
                if cons.guard == "@!PT":
                    continue
                op_c = cons.base_op.upper()
                if op_c in _STALL_CHAIN_STOP_OPS:
                    break

                cin = _carry_in_preds(cons)
                hits = live_preds & cin
                if hits:
                    if is_b300:
                        if op_c == "IMAD":
                            req = b300_iadd3_to_imadx_floor
                            pair_kind = "b300_cross_pipe_iadd3_to_imad_x"
                            prov = "blind_certified_b300"
                        else:
                            req = iadd3_to_iadd3x_floor
                            pair_kind = "intra_port_b_iadd3_to_iadd3_x"
                            prov = "blind_certified_b300"
                    else:
                        if op_p == "IADD" and op_c in ("IADD", "IADD3"):
                            req = sm120_iadd_to_iaddx_floor
                            pair_kind = "sm120_iadd_to_iadd_x_or_iadd3_x"
                            prov = "explorer_only_sm120"
                        elif op_c == "IMAD":
                            req = sm120_iadd_to_imadx_floor
                            pair_kind = "sm120_carry_to_imad_x"
                            prov = "explorer_only_sm120"
                        else:
                            req = iadd3_to_iadd3x_floor
                            pair_kind = "intra_port_b_iadd3_to_iadd3_x"
                            prov = "blind_certified_b300"

                    if acc_cy < req:
                        hazards.append({
                            "producer_idx": i,
                            "consumer_idx": j,
                            "producer_op": ins.opcode_full,
                            "consumer_op": cons.opcode_full,
                            "carry_preds": [f"P{p}" for p in sorted(hits)],
                            "have_cycles": acc_cy,
                            "required_cycles": req,
                            "pair_kind": pair_kind,
                            "provenance": prov,
                        })

                gp = cons.guard_pred()
                is_uncond = gp is None or gp[0] in ("PT", "UPT")
                if is_uncond:
                    killed = set(cons.dst_preds()) | _carry_out_preds(cons)
                    live_preds -= killed
                    if not live_preds:
                        break

    if not hazards:
        return []

    idxs = sorted({idx for h in hazards for idx in (int(h["producer_idx"]), int(h["consumer_idx"]))})
    s0 = hazards[0]
    arch_note = (
        f"On B300 (RD14 LL-9, blind-certified, zero hardware interlock at Y=0/1 W=1/4), intra-Port-B "
        f"IADD3/IADD3.X -> IADD3.X requires >= S{iadd3_to_iadd3x_floor:02d}, whereas cross-pipe "
        f"Port-B -> Class-A IADD3 -> IMAD.X FAILS 32/32 at S04 and requires >= S{b300_iadd3_to_imadx_floor:02d}."
        if is_b300
        else (
            f"On SM120 (RD14 LL-S6, Explorer-measured), native IADD/IADD.X -> IADD.X/IADD3.X requires "
            f">= S{sm120_iadd_to_iaddx_floor:02d}, while IADD3/IADD3.X -> IADD3.X & IADD -> IMAD.X require "
            f">= S{iadd3_to_iadd3x_floor:02d} (zero hardware interlock)."
        )
    )
    return [
        AuditFinding(
            rule_id="COM-030",
            severity="critical",
            arch=ctx.arch,
            kernel=k.name,
            window=(idxs[0], idxs[-1] + 1),
            insn_indices=idxs,
            title="P0 Carry-Predicate (P0) RAW Stall Floor Violation (Zero Hardware Interlock)",
            detail=(
                f"{len(hazards)} carry-predicate RAW edge(s) violate {ctx.arch}'s pipe-pair carry stall floor "
                f"(e.g. insn {s0['producer_idx']} `{s0['producer_op']}` -> insn {s0['consumer_idx']} "
                f"`{s0['consumer_op']}` on {','.join(s0['carry_preds'])}: have={s0['have_cycles']}c < "
                f"{s0['required_cycles']}c [{s0['pair_kind']}, {s0['provenance']}]). {arch_note}"
            ),
            estimated_impact="Correctness / 32/32 lane silent carry corruption",
            recommended_pass="tune",
            metadata={
                "kind": "p0_carry_raw_stall_hazard",
                "hazard_count": len(hazards),
                "hazards": hazards[:32],
            },
        )
    ]


def _extract_imad_hi_rc_gpr(ins: SassInsn) -> int | None:
    """Return direct non-RZ GPR index of ``Rc`` on ``IMAD.HI* Rd, [P,] Ra, Rb, Rc`` (None if RZ/non-GPR)."""
    if ins.base_op.upper() != "IMAD" or not ins.has_modifier("HI"):
        return None
    src_start = 2 if (len(ins.operands) >= 2 and _is_pred_token(ins.operands[1])) else 1
    if len(ins.operands) < src_start + 3:
        return None
    return _direct_non_rz_gpr_token(ins.operands[src_start + 2])


def _consumer_ra_rb_direct_gprs(ins: SassInsn) -> tuple[tuple[str, int], ...]:
    """Return ``((slot_name, gpr), ...)`` for direct non-bracket ``Ra``/``Rb`` GPR operands (excluding ``IMAD`` ``Rc``!)."""
    op = ins.base_op.upper()
    if op not in _IMAD_WIDE_RDHI_ALU_CONSUMERS or not ins.operands:
        return ()
    if op == "IMAD":
        src_start = 2 if (len(ins.operands) >= 2 and _is_pred_token(ins.operands[1])) else 1
        out: list[tuple[str, int]] = []
        if len(ins.operands) > src_start:
            ra = _direct_non_rz_gpr_token(ins.operands[src_start])
            if ra is not None:
                out.append(("Ra", ra))
        if len(ins.operands) > src_start + 1:
            rb = _direct_non_rz_gpr_token(ins.operands[src_start + 1])
            if rb is not None:
                out.append(("Rb", rb))
        return tuple(out)

    # Non-IMAD coupled-pipe ALU: skip destination operand(s) and check direct source GPR tokens Ra/Rb
    if op in ("ISETP", "FSETP", "HSETP2"):
        src_start = 2 if (len(ins.operands) >= 2 and _is_pred_token(ins.operands[1])) else 1
    elif op == "LOP3" and len(ins.operands) >= 2 and _is_pred_token(ins.operands[0]):
        src_start = 2
    elif op in ("IADD3", "IADD"):
        src_start = 1
        while src_start < min(3, len(ins.operands)) and _is_pred_token(ins.operands[src_start]):
            src_start += 1
    else:
        src_start = 1

    out = []
    slot_names = ("Ra", "Rb", "Rc")
    for k_pos, tok in enumerate(ins.operands[src_start : src_start + 2]):
        r = _direct_non_rz_gpr_token(tok)
        if r is not None:
            out.append((slot_names[k_pos], r))
    return tuple(out)


def rule_com_031_imad_hi_odd_rc_and_wide_rdhi_hole(ctx: AuditContext) -> list[AuditFinding]:
    """COM-031: P0 `IMAD.HI*` Odd Non-`RZ` `Rc` Trap `715` & `IMAD.WIDE*` `Rd+1` (`Rd_hi`) -> `Ra`/`Rb` `< 4c` Silent Corruption Hole (RD14 LL-11 / LL-S7)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("common", {})
    rd_hi_min_stall = int(cfg.get("imad_wide_rd_hi_min_stall", 4))
    findings: list[AuditFinding] = []

    # (a) RD14 LL-11: IMAD.HI* with odd non-RZ Rc (Rc % 2 == 1) hard-traps CUresult = 715!
    odd_rc_sites: list[dict[str, Any]] = []
    odd_rc_idxs: list[int] = []
    for ins in k.insns:
        if ins.guard == "@!PT":
            continue
        rc = _extract_imad_hi_rc_gpr(ins)
        if rc is not None and (rc % 2 == 1):
            odd_rc_idxs.append(ins.idx)
            odd_rc_sites.append({
                "idx": ins.idx,
                "opcode": ins.opcode_full,
                "rc_reg": f"R{rc}",
            })

    if odd_rc_idxs:
        s0 = odd_rc_sites[0]
        findings.append(
            AuditFinding(
                rule_id="COM-031",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(odd_rc_idxs[0], odd_rc_idxs[-1] + 1),
                insn_indices=odd_rc_idxs,
                title="P0 IMAD.HI* Odd Non-RZ Rc Unconditional Trap 715",
                detail=(
                    f"{len(odd_rc_idxs)} IMAD.HI* instruction(s) pass an odd non-RZ accumulator "
                    f"register Rc (e.g. `{s0['opcode']}` with Rc={s0['rc_reg']} at insn {s0['idx']}). "
                    "On Blackwell (RD14 LL-11), IMAD.HI.U32 consumes the 64-bit aligned pair R[c+1:c] "
                    "computing ((a*b + R[c+1:c]) >> 32) and unconditionally throws "
                    "CUDA_ERROR_ILLEGAL_INSTRUCTION (715) on any odd non-RZ Rc; use an even Rc or RZ."
                ),
                estimated_impact="Fatal Trap 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION)",
                recommended_pass=None,
                metadata={
                    "kind": "imad_hi_odd_rc_trap715",
                    "count": len(odd_rc_idxs),
                    "sites": odd_rc_sites[:32],
                },
            )
        )

    # (b) RD14 LL-11 / LL-S7: Fused IMAD.WIDE 3-tier asymmetric bypass (Rd->Rc = 4.24c [S>=1],
    #     Rd_lo->Ra = 7.14c [S>=1], Rd_hi->Ra/Rb = 9.14c [S>=4] with 26/32 SILENT CORRUPTION at S01..S03!)
    rdhi_hazards: list[dict[str, Any]] = []
    blk_ranges = [(blk.start, blk.end) for blk in k.blocks] if k.blocks else [(0, len(k.insns))]
    for b_start, b_end in blk_ranges:
        for i in range(b_start, b_end):
            ins = k.insns[i]
            if ins.guard == "@!PT" or ins.ctrl is None:
                continue
            if ins.base_op.upper() != "IMAD" or not ins.has_modifier("WIDE"):
                continue
            dsts = ins.dst_gprs()
            if len(dsts) < 2:
                continue
            rd_lo, rd_hi = dsts[0], dsts[1]

            acc_cy = 0
            for j in range(i + 1, b_end):
                prev = k.insns[j - 1]
                acc_cy += prev.ctrl.stall if prev.ctrl is not None else 1
                if acc_cy >= rd_hi_min_stall:
                    break
                cons = k.insns[j]
                if cons.guard == "@!PT":
                    continue
                if cons.base_op.upper() in _STALL_CHAIN_STOP_OPS:
                    break

                slot_hits = [slot for slot, r in _consumer_ra_rb_direct_gprs(cons) if r == rd_hi]
                if slot_hits:
                    rdhi_hazards.append({
                        "producer_idx": i,
                        "consumer_idx": j,
                        "producer_op": ins.opcode_full,
                        "consumer_op": cons.opcode_full,
                        "rd_lo": f"R{rd_lo}",
                        "rd_hi": f"R{rd_hi}",
                        "consumed_slots": slot_hits,
                        "have_cycles": acc_cy,
                        "required_cycles": rd_hi_min_stall,
                    })

                gp = cons.guard_pred()
                is_uncond = gp is None or gp[0] in ("PT", "UPT")
                if is_uncond and rd_hi in cons.dst_gprs():
                    break

    if rdhi_hazards:
        idxs = sorted({idx for h in rdhi_hazards for idx in (int(h["producer_idx"]), int(h["consumer_idx"]))})
        s0 = rdhi_hazards[0]
        findings.append(
            AuditFinding(
                rule_id="COM-031",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title=f"P0 IMAD.WIDE Rd+1 (Rd_hi) -> Ra/Rb Interlock Hole (S01..S{rd_hi_min_stall - 1:02d} Silent Corruption)",
                detail=(
                    f"{len(rdhi_hazards)} IMAD.WIDE Rd_hi -> Ra/Rb RAW edge(s) violate Blackwell's "
                    f"S >= {rd_hi_min_stall} interlock floor (e.g. insn {s0['producer_idx']} "
                    f"`{s0['producer_op']}` writing {s0['rd_lo']}:{s0['rd_hi']} -> insn "
                    f"{s0['consumer_idx']} `{s0['consumer_op']}` reading {s0['rd_hi']} on "
                    f"{'/'.join(s0['consumed_slots'])} at {s0['have_cycles']}c < {rd_hi_min_stall}c). "
                    "On Blackwell (RD14 LL-11 / LL-S7), IMAD.WIDE has a 3-tier asymmetric bypass: "
                    "Rd->Rc = 4.24c (safe S>=1), Rd_lo->Ra = 7.14c (safe S>=1), and Rd_hi->Ra/Rb = "
                    "9.14c with 26/32 SILENT CORRUPTION at S01..S03; enforce stall >= S04 before "
                    "consuming Rd+1 in Ra/Rb."
                ),
                estimated_impact="Correctness / 26/32 lane silent corruption at S01..S03",
                recommended_pass="tune",
                metadata={
                    "kind": "imad_wide_rdhi_s01_s03_corruption",
                    "hazard_count": len(rdhi_hazards),
                    "required_cycles": rd_hi_min_stall,
                    "hazards": rdhi_hazards[:32],
                },
            )
        )

    return findings


def count_rd8_p0_soundness_violations(kernel: KernelIR, arch: str) -> dict[str, int]:
    """Count critical RD8-RD14 P0 silicon soundness violations on ``kernel``.

    Used fail-closed by Gate 1 (`CertificationFunnel._check_gate1` & `RewritePipeline`)
    to block any schedule or rewrite that introduces a new P0 hardware corruption bug or Trap 715/716/719:
      - ``COM-014`` critical: ``[Wx:Y:S01] -> [Bx]`` (0% pass), ``DEPBAR.LE S<4`` (12.5-55% fail),
        ``S2UR`` missing ``write_bar``, ``R2UR`` Tier-3 Stage-0 ``12c(Y=0)``.
      - ``COM-015`` critical: single-buffered ``LDGSTS.E.BYPASS`` SMEM WAW across ``DEPBAR.LE k>=1``.
      - ``COM-006`` critical: ``S2UR`` non-uniform SR silent-zero trap & ``opex_stall_yield`` (``[Y=1, S12..S15]``).
      - ``COM-008`` critical: cumulative ``BAR.SYNC.DEFER_BLOCKING`` arming ``d < 6`` across ALL arches
        (RD14 KK-1/KK-S1) & B300 ``d < 8`` before ``MEMBAR.SC.CTA`` (RD11).
      - ``COM-019`` critical: ``CCTL.E.RML2`` reachable from dirty global writes (100% silent data loss).
      - ``COM-020`` critical: ``UMEMSETS.64`` non-``URZ`` / remote-CTA Trap 715 & missing ``FENCE.VIEW.ASYNC.S``.
      - ``COM-024`` critical (RD13): ``CS2R.64`` symmetric ``lo=6/hi=6`` ``S<=5`` stale read (both chips) &
        SM120 ``CS2UR.32/64`` ``S<6`` into ``UMOV``/``MOV R,UR`` (``S<4`` into ``UIADD3``).
      - ``COM-025`` critical (RD13): ungated ``USETMAXREG.TRY_ALLOC`` spin-wait leak (``+21-44 W``) & ``3-WG CTAPOOL > 504`` deadlock.
      - ``COM-026`` critical (RD13): ``BAR 0`` partial-count Trap 715 & 20-bit ``mbarrier.expect_tx`` (``>= 2^20``) Trap 719.
      - ``COM-027`` critical (RD13): TMA ``boxDim[1]!=1`` Trap 715, ``UTMASTG``/``SCATTER4`` ``r<0`` Trap 715,
        ``128 B`` SMEM align Trap 716, ``0x080`` swizzle phase-shift, & ``FLIP_8B`` S2G / ``ATOM_64B`` G2S Trap 715.
      - ``COM-028`` critical (RD14): ``BAR.* [EXEMPT]`` 1-bit ``pending_bar`` latch clobber & dual-``EXEMPT``
        ``FENCE.VIEW.ASYNC.S [EX] + UBLKCP [EX]`` without ``MEMBAR.ALL.CTA``.
      - ``COM-029`` critical (RD14): same-kernel ``SUST -> TLD/TEX/TLD4`` stale-L1 hazard (``CCTL.IVALL``-immune).
      - ``COM-030`` critical (RD14): ``P0``-carry RAW stall floor (``IADD3/IADD3.X -> IADD3.X >= 4``,
        B300 ``IADD3 -> IMAD.X >= 5``, SM120 Explorer-measured ``IADD/IADD.X -> IADD.X/IADD3.X >= 5``).
      - ``COM-031`` critical (RD14): ``IMAD.HI*`` odd non-``RZ`` ``Rc`` Trap 715 & ``IMAD.WIDE*`` ``Rd+1``
        (``Rd_hi``) -> ``Ra``/``Rb`` ``< 4c`` silent corruption hole.
      - ``S120-008`` critical (SM120): SM120 ISA Trap 715 guards (incl. RD13 ``UTMALDG.3D.W128`` & RD14 ``IMAD.HI`` odd-``Rc``).
      - ``S103-013`` critical (B300): ``tcgen05`` 5-tier UR/UP latency floor + strict ``Y=0`` at ``S>=12``.
      - ``S103-014`` critical (B300): ``UTCCP -> LDTM`` RAW without ``UTCBAR``.
      - ``S103-015`` critical (B300): ``cta_group::2`` ``sB`` WAR & multi-warp ``UTCATOMSWS.2CTA`` Trap 719.
      - ``S103-016`` critical (B300): 17 SM120 UFPU/SIMD opcodes + 14 non-``EX2`` packed ``MUFU`` + ``UF2FP`` non-``URZ`` +
        RD13 ``CS2UR`` absent/illegal + RD14 ``IMAD.HI`` odd-``Rc`` Trap 715.
      - ``S103-017`` critical (B300): NVFP4 ``cvt.rs.e2m1x4`` ``0x00ff00ff`` dup-16 PRNG bias bug.
      - ``S103-018`` critical (B300): ``BRA`` / ``BRA.U`` ``stall < 4`` wrong-path speculative fetch hazard.
    """
    canon = canonical_arch(arch)
    ctx = AuditContext(kernel=kernel, arch=canon, laws={})
    counts: dict[str, int] = {}

    def _add(key: str, f: AuditFinding) -> None:
        n = int(f.metadata.get("hazard_count", f.metadata.get("count", len(f.insn_indices) or 1)))
        counts[key] = counts.get(key, 0) + max(1, n)

    for f in rule_com_014_scoreboard_arm_and_depbar(ctx):
        if f.severity == "critical":
            _add(f"COM-014:{f.metadata.get('kind', 'com014')}", f)
    for f in rule_com_015_ldgsts_bypass_waw(ctx):
        if f.severity == "critical":
            _add("COM-015:ldgsts_bypass_waw", f)
    for f in rule_com_006_silent_traps(ctx):
        trap = f.metadata.get("trap")
        if f.severity == "critical" and trap in ("s2ur_nonuniform_sr_zero", "opex_stall_yield"):
            _add(f"COM-006:{trap}", f)
    for f in rule_com_008_bar_defer_blocking_slip_past(ctx):
        trap = f.metadata.get("trap")
        if f.severity == "critical" and trap in (
            "b300_bar_defer_blocking_stall_lt8",
            "bar_defer_blocking_arm_d_lt6",
        ):
            _add(f"COM-008:{trap}", f)
    for f in rule_com_019_cctl_rml2_dirty_discard(ctx):
        if f.severity == "critical":
            _add(f"COM-019:{f.metadata.get('kind', 'cctl_rml2_dirty_discard')}", f)
    for f in rule_com_020_umemsets_hazards(ctx):
        if f.severity == "critical":
            _add(f"COM-020:{f.metadata.get('kind', 'umemsets')}", f)
    for f in rule_com_024_cs2r64_and_cs2ur_stale_read(ctx):
        if f.severity == "critical":
            _add(f"COM-024:{f.metadata.get('kind', 'cs2r_stale_read')}", f)
    for f in rule_com_025_usetmaxreg_spin_and_3wg_cap(ctx):
        if f.severity == "critical" or f.metadata.get("kind") == "usetmaxreg_ungated_spin_leak":
            _add(f"COM-025:{f.metadata.get('kind', 'usetmaxreg')}", f)
    for f in rule_com_026_bar0_partial_mbar_tx_and_popc(ctx):
        if f.severity == "critical":
            _add(f"COM-026:{f.metadata.get('kind', 'bar_mbar')}", f)
    for f in rule_com_027_tma_p0_traps_and_swizzle_align(ctx):
        if f.severity == "critical":
            _add(f"COM-027:{f.metadata.get('kind', 'tma_p0')}", f)
    for f in rule_com_028_bar_exempt_and_dual_exempt_async_proxy(ctx):
        if f.severity == "critical":
            _add(f"COM-028:{f.metadata.get('kind', 'bar_exempt')}", f)
    for f in rule_com_029_sust_to_tld_stale_l1(ctx):
        if f.severity == "critical":
            _add(f"COM-029:{f.metadata.get('kind', 'sust_to_tld_stale_l1')}", f)
    for f in rule_com_030_p0_carry_raw_stall_floor(ctx):
        if f.severity == "critical":
            _add(f"COM-030:{f.metadata.get('kind', 'p0_carry_raw_stall_hazard')}", f)
    for f in rule_com_031_imad_hi_odd_rc_and_wide_rdhi_hole(ctx):
        if f.severity == "critical":
            _add(f"COM-031:{f.metadata.get('kind', 'imad_hi_wide')}", f)

    if canon in SM120_FAMILY:
        from sasskit.audit.rules_sm120 import rule_s120_008_isa_trap715_guards

        for f in rule_s120_008_isa_trap715_guards(ctx):
            if f.severity == "critical":
                _add(f"S120-008:{f.metadata.get('kind', 'trap715')}", f)

    if canon in SM103A_FAMILY:
        from sasskit.audit.rules_sm103a import (
            rule_s103_013_tcgen05_ur_up_latency,
            rule_s103_014_utccp_ldtm_raw,
            rule_s103_015_2cta_sb_war_and_alloc,
            rule_s103_016_sm103a_trap715_guards,
            rule_s103_017_cvt_rs_rbits_and_rn_fusion,
            rule_s103_018_b300_bra_stall_floor,
        )

        for rule_fn, default_key in (
            (rule_s103_013_tcgen05_ur_up_latency, "S103-013:tcgen05_ur_up_latency"),
            (rule_s103_014_utccp_ldtm_raw, "S103-014:utccp_ldtm_raw"),
            (rule_s103_015_2cta_sb_war_and_alloc, "S103-015"),
            (rule_s103_016_sm103a_trap715_guards, "S103-016"),
            (rule_s103_017_cvt_rs_rbits_and_rn_fusion, "S103-017"),
            (rule_s103_018_b300_bra_stall_floor, "S103-018:b300_bra_stall_below_4"),
        ):
            for f in rule_fn(ctx):
                if f.severity == "critical":
                    kname = (
                        default_key
                        if ":" in default_key
                        else f"{default_key}:{f.metadata.get('kind', 'p0')}"
                    )
                    _add(kname, f)
    return counts


def diff_rd8_p0_soundness(
    seed_counts: dict[str, int],
    cand_counts: dict[str, int],
) -> list[str]:
    """Return human-readable regression strings whenever ``cand_counts`` exceeds ``seed_counts``."""
    regressions: list[str] = []
    for k, cand_n in sorted(cand_counts.items()):
        seed_n = seed_counts.get(k, 0)
        if cand_n > seed_n:
            regressions.append(f"{k} ({seed_n}->{cand_n})")
    return regressions


COMMON_RULES = (
    ("COM-001", rule_com_001_regcount_gap),
    ("COM-002", rule_com_002_spill_cliff),
    ("COM-003", rule_com_003_overstalled_alu),
    ("COM-004", rule_com_004_reuse),
    ("COM-005", rule_com_005_scoreboard_pressure),
    ("COM-006", rule_com_006_silent_traps),
    ("COM-007", rule_com_007_pdl_ldg_constant_hoist),
    ("COM-008", rule_com_008_bar_defer_blocking_slip_past),
    ("COM-009", rule_com_009_fence_proxy_alias),
    ("COM-010", rule_com_010_async_proxy_fence),
    ("COM-011", rule_com_011_cctl_ivall_and_atomg_redg),
    ("COM-012", rule_com_012_imad_wide_bank_conflict),
    ("COM-013", rule_com_013_urf_128b_quad_conflict),
    ("COM-014", rule_com_014_scoreboard_arm_and_depbar),
    ("COM-015", rule_com_015_ldgsts_bypass_waw),
    ("COM-016", rule_com_016_lds_addr_post_fifo_war),
    ("COM-017", rule_com_017_pdl_preexit_redundant_fence),
    ("COM-018", rule_com_018_non_ftz_ex2_wrapper),
    ("COM-019", rule_com_019_cctl_rml2_dirty_discard),
    ("COM-020", rule_com_020_umemsets_hazards),
    ("COM-021", rule_com_021_match_any_cliff),
    ("COM-022", rule_com_022_atoms_popc_cliff_and_cast_spin),
    ("COM-023", rule_com_023_ucgabar_relaxed),
    ("COM-024", rule_com_024_cs2r64_and_cs2ur_stale_read),
    ("COM-025", rule_com_025_usetmaxreg_spin_and_3wg_cap),
    ("COM-026", rule_com_026_bar0_partial_mbar_tx_and_popc),
    ("COM-027", rule_com_027_tma_p0_traps_and_swizzle_align),
    ("COM-028", rule_com_028_bar_exempt_and_dual_exempt_async_proxy),
    ("COM-029", rule_com_029_sust_to_tld_stale_l1),
    ("COM-030", rule_com_030_p0_carry_raw_stall_floor),
    ("COM-031", rule_com_031_imad_hi_odd_rc_and_wide_rdhi_hole),
)
