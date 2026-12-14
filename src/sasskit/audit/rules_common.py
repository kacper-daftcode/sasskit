"""Common silicon-law audit rules COM-001 through COM-013 (all Blackwell targets)."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any

from sasskit.audit.engine import AuditContext, AuditFinding
from sasskit.ir.model import ControlWord, KernelIR, SassInsn, compute_gpr_liveness

# Default variable-latency / non-fixed-ALU ops skipped by COM-003 stall floor check
_DEFAULT_VAR_LAT_OPS = frozenset({
    "LDG", "LDS", "LDSM", "LDL", "LDC", "LDCU", "LD", "LDGSTS",
    "STG", "STS", "STL", "ST", "STSM", "STTM",
    "S2R", "S2UR", "MUFU", "SHFL", "ATOM", "ATOMG", "ATOMS",
    "RED", "REDG", "REDS", "REDUX", "CREDUX",
    "I2F", "F2I", "F2F", "FLO", "POPC", "B2R", "TEX", "TLD", "TXQ",
    "GETLMEMBASE", "LDTM", "UTCATOMSWS", "SYNCS", "ACQBULK",
    "HMMA", "QMMA", "IMMA", "DMMA", "OMMA",
    "UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCCP", "UTCBAR", "UTMALDG", "UTMASTG", "UBLKCP",
    "BAR", "BSYNC", "BSSY", "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU",
    "CALL", "EXIT", "RET", "TRAP", "NOP", "WARPSYNC", "MEMBAR", "FENCE", "ERRBAR",
    "CGAERRBAR", "DEPBAR", "CCTL", "ENDCOLLECTIVE", "NANOSLEEP",
    "USETMAXREG", "SETMAXREG",
})

# mio_pipe & cbu_pipe operations that force BAR.SYNC.DEFER_BLOCKING to stall (Note #017).
# Coupled-pipe ALU (FFMA/FFMA2/IADD3/IMAD/MOV/ISETP/UIADD3/CS2R/CS2UR/...) slips straight past!
_BAR_DEFER_BLOCKING_FENCE_OPS = frozenset({
    # mio_pipe fences & memory/LSU/TMEM/TMA/TMU ops
    "MEMBAR", "FENCE", "ERRBAR", "CGAERRBAR", "DEPBAR", "CCTL",
    "LDS", "STS", "LDSM", "STSM", "LDG", "STG", "LDL", "STL", "LD", "ST", "LDGSTS",
    "ATOM", "ATOMG", "ATOMS", "RED", "REDG", "REDS",
    "LDTM", "STTM", "UTMALDG", "UTMASTG", "UTMACCTL", "UTMACMDFLUSH",
    "UBLKCP", "UTCCP", "UTCBAR", "UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCATOMSWS",
    "TEX", "TLD", "TLD4", "TXQ",
    # cbu_pipe control-flow, sync, sleep & warp collectives
    "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL", "RET", "EXIT", "TRAP",
    "WARPSYNC", "BAR", "BSYNC", "BSSY", "SYNCS", "NANOSLEEP",
    "SHFL", "REDUX", "CREDUX", "MATCH", "VOTE", "VOTEU", "ELECT", "ACQBULK",
})

_TIMER_SR_RE = re.compile(r"\bSR_(?:CLOCK|GLOBALTIMER)(?:LO|HI)?\b", re.IGNORECASE)
_DIRECT_GPR_RE = re.compile(r"^[+-|!~]*R(\d+)\b")
_DIRECT_UGPR_RE = re.compile(r"^[+-|!~]*UR(\d+)\b")
_BRACKET_GPR_RE = re.compile(r"\[[^\]]*\bR(\d+)\b")
_REUSE_TOKEN_RE = re.compile(r"\.reuse\b", re.IGNORECASE)

# Unary 1-source scalar ops whose single source GPR is encoded in hardware slot 1 (src1)
_UNARY_SLOT1_OPS = frozenset({"MOV", "MUFU", "I2F", "F2I", "F2F", "FLO", "POPC", "IABS"})
_MEM_LOAD_SLOT_OPS = frozenset({"LDG", "LDS", "LDL", "LDSM", "LD"})
_MEM_STORE_SLOT_OPS = frozenset({"STG", "STS", "STL", "STSM", "ST"})
_ASYNC_PROXY_CONSUMER_OPS = frozenset({"UTMASTG", "UTCHMMA", "UTCQMMA", "UTCOMMA"})
_UNIFORM_ALU_QUAD_OPS = frozenset({
    "UIADD3", "UIMAD", "ULOP3", "USHF", "ULEA", "UISETP", "UFSETP",
    "USEL", "UPRMT", "UFFMA", "UFMUL", "UFADD", "UIMNMX", "UVIMNMX",
    "UFMNMX", "UVIADD", "UIADD", "UMOV", "USGXT", "UFLO", "UPOPC",
    "UBREV", "UF2FP", "UFSEL", "UPLOP3",
})
_UNIFORM_64B_SRC_PAIR_OPS = frozenset({"UMOV", "USEL", "UIADD3", "UISETP", "UIMNMX"})
_NO_DST_SLOT_OPS = frozenset({
    "STG", "STS", "STL", "ST", "STSM", "STTM",
    "UTMASTG", "UTMALDG", "UTMACCTL", "UTMACMDFLUSH",
    "UBLKCP", "UTCCP", "UTCBAR", "UTCHMMA", "UTCQMMA", "UTCOMMA",
    "LDGSTS", "BAR", "BSYNC", "BSSY", "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU",
    "CALL", "EXIT", "RET", "TRAP", "NOP", "WARPSYNC", "MEMBAR", "FENCE",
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
            detail=(
                f"Declared regcount is {k.regcount} (granule {declared_granule}), "
                f"but peak_live_r={peak_live_r} (source={source}) fits in granule {needed_granule} "
                f"((peak_live_r + {headroom}) rounded to {granule}; saves {regs_saved} regs / "
                f"{granules_saved} granule(s))."
            ),
            estimated_impact="+15%..+50% occupancy",
            recommended_pass="rewrite:reg-rescue",
            metadata={
                "declared_regcount": k.regcount,
                "declared_granule": declared_granule,
                "peak_live_r": peak_live_r,
                "needed_granule": needed_granule,
                "regs_saved": regs_saved,
                "granules_saved": granules_saved,
                "liveness_source": source,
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
        spills_after = [s for s in all_spills if s > first_smr]
        if bars_after and len(spills_after) >= setmaxnreg_min_spills:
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
                        f"followed by {len(spills_after)} LDL/STL spill instruction(s) "
                        f"(ptxas 13.3 setmaxnreg CFG-merge register-limit collapse, Note #014)."
                    ),
                    estimated_impact=f"{cliff_mult:.2f}x spill latency cliff",
                    recommended_pass="rewrite:reg-rescue",
                    metadata={
                        "kind": "setmaxnreg_cfg_merge_trap",
                        "usetmaxreg_indices": setmax_idxs,
                        "bar_sync_indices": bars_after,
                        "spill_count": len(spills_after),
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
                    f"{len(loop_spills)} LDL/STL spills in {len(idxs)}-op region "
                    f"(density={density:.1%}, shared={k.shared_bytes // 1024} KB, "
                    f"regcount={k.regcount}); unified L1/SMEM eviction triggers "
                    f"{cliff_mult:.2f}x spill latency cliff (Note #014)."
                ),
                estimated_impact=f"2-{cliff_mult:.2f}x spill latency",
                recommended_pass="rewrite:reg-rescue",
                metadata={
                    "kind": "unified_l1_smem_spill_cliff",
                    "spill_count": len(loop_spills),
                    "region_insns": len(idxs),
                    "spill_density": round(density, 4),
                    "shared_bytes": k.shared_bytes,
                    "regcount": k.regcount,
                    "in_cliff_zone": in_cliff_zone,
                    "cliff_multiplier": cliff_mult,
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

    # Check producer_forms overrides (e.g. 64-bit CS2R -> L=6)
    for pf in dep_idx["producer_forms"]:
        if str(pf.get("producer", "")).upper() == p:
            without = pf.get("without", ())
            if not any(prod.has_modifier(w.lstrip(".")) for w in without):
                return int(pf.get("L", defaults["data"]))

    if dep_kind == "guard":
        return dep_idx["pair_role"].get(
            (p, c, "g"),
            dep_idx["pair_role"].get((p, c, "gc"), defaults["guard"]),
        )
    if dep_kind == "uguard":
        return dep_idx["pair_role"].get((p, c, "ug"), defaults["uguard"])
    if dep_kind == "pred":
        return dep_idx["pair_role"].get((p, c, "p"), defaults["pred_operand"])
    if dep_kind == "uniform":
        for role in ("u1", "u2", "u0"):
            if (p, c, role) in dep_idx["pair_role"]:
                return dep_idx["pair_role"][(p, c, role)]
        if p == "UMOV" and c == "UMOV":
            return 1
        return dep_idx["pair_data"].get((p, c), defaults["uniform"])

    # RD7 #024: Explicit MOV pipe-placement flip (B300: MOV->FFMA=5c, MOV->IADD3=4c;
    # SM120: MOV->FFMA=4c, MOV->IADD3=5c) overrides missing dep_latency cells.
    if p == "MOV" and c in dep_idx.get("mov_pipe_flip", {}):
        return int(dep_idx["mov_pipe_flip"][c])

    # Standard GPR data dependency
    if (p, c) in dep_idx["pair_data"]:
        return dep_idx["pair_data"][(p, c)]
    return defaults["data"]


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

    # (a) RD7 #024: MOV pipe-placement flip RAW under-stall hazard
    #     B300:  MOV -> FFMA/FFMA2 requires >= 5c (INT32 pipe), MOV -> IADD3 >= 4c
    #     SM120: MOV -> IADD3 requires >= 5c (FP32 pipe), MOV -> FFMA/FFMA2 >= 4c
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
) -> list[dict[str, Any]]:
    """Per-basic-block 6-entry ``(slot in {0,1,2} x bank in {0,1})`` zero-write-snoop RFC verifier.

    Models Note #024 certified Blackwell RFC silicon behavior across ALL execution pipes:
    - ``.reuse`` with ``Y=1`` (``hi[45]=1``) caches ``(slot, r%2) -> (r, insn_idx, dirty_by=None)``.
    - ANY instruction writing ``r`` marks matching RFC entries ``dirty_by`` (ZERO write-snooping,
      including self-overwrite ``FFMA R16, R16.reuse, ...``).
    - A subsequent read of ``r' != r`` with ``r'%2 == r%2`` on the same ``slot`` evicts ``(slot, bank)``;
      a non-reuse read of ``r`` on ``slot`` clears the valid bit after reading.
    - ANY ``Y=0`` (``hi[45]=0``) instruction unconditionally flushes ALL 6 RFC entries (even at ``W=1``).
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

    # (0) P0 Soundness (RD7 #024): Universal Zero-Write-Snoop 6-entry RFC Hazard
    rfc_hazards = analyze_rfc_zero_write_snoop(k, bypass_close_cycles=bypass_close_cy)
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
                    f"{len(dead_idxs)} instruction(s) carry .reuse with yield_flag=0 (Y=-). "
                    "On Blackwell silicon, Y=0 disables the operand reuse cache 100% (Note #011)."
                ),
                estimated_impact="+10%..+41% RF BW",
                recommended_pass="rewrite:reuse-inject",
                metadata={
                    "kind": "dead_reuse",
                    "dead_count": len(dead_idxs),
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
                    "This triggers Blackwell OPEX / multi-warp predicate yield corruption."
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
                if indep_defs:
                    is_clobber = True
                elif sr_op == "SRZ":
                    # Intentional 64-bit pair zero-init (CS2R Rd, SRZ) reusing a prior pair/vector
                    is_clobber = False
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


def rule_com_008_bar_defer_blocking_slip_past(ctx: AuditContext) -> list[AuditFinding]:
    """COM-008: `BAR.SYNC.DEFER_BLOCKING` Timer Slip-Past (`CS2R`/`CS2UR` without `mio`/`cbu` fence, #017)."""
    k = ctx.kernel
    if not k.insns:
        return []

    sites: list[dict[str, Any]] = []
    bar_indices: list[int] = []
    timer_indices: list[int] = []

    blk_by_id = {blk.id: blk for blk in k.blocks}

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

    if not sites:
        return []

    all_idxs = sorted(set(bar_indices + timer_indices))
    return [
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
                "(__threadfence_block()) or WARPSYNC (__syncwarp()) before reading timers (Note #017)."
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
    ]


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
    """COM-011: `CCTL.IVALL` Inside Loops / Polling Loops & Dead-Dst `ATOMG` vs `REDG` (#025)."""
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
                    "entire 64 KB L1D cache (3.75-3.81x refill penalty). Poll using `ld.relaxed.gpu` "
                    "(0 CCTL.IVALL) and use `LDG.E.CG` (`__ldcg`) or a single post-loop acquire fence "
                    "(1.40x isolated / 3.57x with REDG, Note #025)."
                ),
                estimated_impact="1.40x..3.57x reduction/poll speedup (avoid 3.81x L1D wipe)",
                recommended_pass=None,
                metadata={
                    "kind": "cctl_ivall_in_loop",
                    "ivall_count": len(ivall_idxs),
                    "ivall_indices": ivall_idxs,
                    "is_poll_loop": is_poll_loop,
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
    """COM-013: 128-Bit Aligned Quad URF (`UR[4k:4k+3]`, `UR >> 2`) Multi-Quad Uniform Reads (#024)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("common", {})
    min_quads = int(cfg.get("urf_quad_min_quads", 2))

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
        findings.append(
            AuditFinding(
                rule_id="COM-013",
                severity=severity,
                arch=ctx.arch,
                kernel=k.name,
                window=win or (offending[0], offending[-1] + 1),
                insn_indices=sorted(offending),
                title="URF 128-Bit Quad Read-Port Conflict (|{UR >> 2}| >= 2)",
                detail=(
                    f"{len(sites)} uniform ALU instruction(s) read operands across >= {min_quads} "
                    f"distinct 128-bit aligned URF quads UR[4k:4k+3] (2-quad={two_q}, >=3-quad={three_q}, "
                    f"max={max_quads} quads). Blackwell has a single 128-bit quad URF read port "
                    "with cyc = max(II_ALU, |{UR_i >> 2}|) (no banking, no .reuse); co-allocate "
                    "simultaneously read UR operands into the same UR[4k:4k+3] quad (Note #024)."
                ),
                estimated_impact="2x..3x uniform ALU throughput (2-3c -> 1c)",
                recommended_pass="forge",
                metadata={
                    "kind": "urf_128b_quad_conflict",
                    "site_count": len(sites),
                    "max_quads": max_quads,
                    "two_quad_count": two_q,
                    "three_quad_count": three_q,
                    "sites": sites[:32],
                },
            )
        )

    return findings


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
)
