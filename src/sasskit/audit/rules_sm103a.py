"""B300 (SM103a / SM100a) silicon-law audit rules S103-001 through S103-019 (RD1-RD14)."""

from __future__ import annotations

import re
from typing import Any

from sasskit.audit.engine import AuditContext, AuditFinding
from sasskit.audit.rules_common import _extract_imad_hi_rc_gpr, analyze_r2ur_hazards
from sasskit.ir.model import SassInsn, analyze_desc_ur_policies

_DIRECT_GPR_RE = re.compile(r"^[+-|!]*R(\d+)\b")
_DESC_UR_RE = re.compile(r"desc\[\s*UR(\d+)\s*\]", re.IGNORECASE)
_IMM_RE = re.compile(r"^(?:0x[0-9a-fA-F]+|\d+)$")
_FP32_ACCUM_OPS = frozenset({"FADD", "FADD2", "FFMA", "FFMA2"})
_EX2_TAINT_PROP_OPS = frozenset({
    "FADD", "FADD2", "FFMA", "FFMA2", "FMUL", "FMUL2", "MOV", "FSEL", "FMNMX",
})
_EX2_TAINT_BARRIER_OPS = frozenset({
    "SHFL", "REDUX", "CREDUX", "BAR", "BSYNC", "WARPSYNC",
    "LDS", "STS", "LDG", "STG", "LDTM", "STTM",
})


def _direct_non_rz_gpr(operand: str) -> int | None:
    tok = operand.strip()
    if tok.startswith(("[", "desc[", "c[", "tmem[", "UR", "-UR", "RZ", "-RZ")):
        return None
    m = _DIRECT_GPR_RE.match(tok)
    if not m:
        return None
    r = int(m.group(1))
    return None if r >= 255 else r


def _parse_int(tok: str) -> int | None:
    s = tok.strip()
    if not _IMM_RE.match(s):
        return None
    try:
        return int(s, 0)
    except ValueError:
        return None


def _is_stsm_transpose(ins: SassInsn) -> bool:
    """True if ``ins`` is a transposed ``STSM`` (e.g. ``STSM.16.M88.4.MT88``, ``STSM.16.MT88.4``, ``STSM.T``)."""
    if ins.base_op.upper() != "STSM":
        return False
    for m in ins.modifiers:
        mu = m.upper()
        if mu.startswith("MT") or mu in ("T", "TRANS") or "MT" in mu:
            return True
    return False


def _ldtm_x_factor(ins: SassInsn) -> int:
    """Extract `.xN` widening factor from `LDTM`/`STTM` modifiers (defaults to 1)."""
    for m in ins.modifiers:
        ml = m.lower()
        if ml.startswith("x") and ml[1:].isdigit():
            return int(ml[1:])
    return 1


def rule_s103_001_ffma2_anti_pairing(ctx: AuditContext) -> list[AuditFinding]:
    """S103-001: `FFMA2`/`FMUL2`/`FADD2` x `{IMAD, HFMA2, HADD2, HMUL2}` d=1 Anti-Pairing (#007)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("s103_001", {})
    group_a = {op.upper() for op in cfg.get("group_a", ["FFMA2", "FMUL2", "FADD2"])}
    group_b = {op.upper() for op in cfg.get("group_b", ["IMAD", "HFMA2", "HADD2", "HMUL2"])}
    min_collisions = int(cfg.get("min_collisions", 1))

    spans: list[tuple[tuple[int, int] | None, set[int]]] = []
    if k.loops:
        for lp in k.loops:
            spans.append(((lp.start, lp.end), set(lp.body_insns)))
    else:
        spans.append((None, set(range(k.tail))))

    findings: list[AuditFinding] = []
    for win, span_set in spans:
        imad_arith = 0
        imad_mov = 0
        hfma2_fam = 0
        pairs: list[dict[str, Any]] = []
        offending: list[int] = []

        for blk in k.blocks:
            blk_idxs = [i for i in range(blk.start, blk.end) if i in span_set]
            for pos in range(len(blk_idxs) - 1):
                i, j = blk_idxs[pos], blk_idxs[pos + 1]
                ins_i, ins_j = k.insns[i], k.insns[j]
                op_i, op_j = ins_i.base_op.upper(), ins_j.base_op.upper()

                b_ins: SassInsn | None = None
                if op_i in group_a and op_j in group_b:
                    b_ins = ins_j
                elif op_i in group_b and op_j in group_a:
                    b_ins = ins_i

                if b_ins is None:
                    continue

                if b_ins.base_op.upper() == "IMAD":
                    if b_ins.has_modifier("MOV"):
                        imad_mov += 1
                    else:
                        imad_arith += 1
                else:
                    hfma2_fam += 1

                offending.extend([i, j])
                pairs.append({
                    "i": i,
                    "j": j,
                    "op_i": ins_i.opcode_full,
                    "op_j": ins_j.opcode_full,
                })

        total = imad_arith + imad_mov + hfma2_fam
        if total < min_collisions:
            continue

        severity = "high" if total >= 8 else "medium"
        findings.append(
            AuditFinding(
                rule_id="S103-001",
                severity=severity,
                arch=ctx.arch,
                kernel=k.name,
                window=win,
                insn_indices=sorted(set(offending)),
                title="B300 FFMA2 x {IMAD, HFMA2} d=1 Anti-Pairing (0% Overlap)",
                detail=(
                    f"{total} adjacent d=1 anti-pairing collision(s) with 0% pipe overlap "
                    f"(IMAD arith={imad_arith}, IMAD.MOV={imad_mov}, HFMA2/HADD2/HMUL2={hfma2_fam}; Note #007)."
                ),
                estimated_impact="+3..15% softmax/rescale",
                recommended_pass="tune",
                metadata={
                    "total_collisions": total,
                    "imad_arith_count": imad_arith,
                    "imad_mov_count": imad_mov,
                    "hfma2_family_count": hfma2_fam,
                    "collision_pairs": pairs[:32],
                },
            )
        )

    return findings


def rule_s103_002_ffma2_rf_wall(ctx: AuditContext) -> list[AuditFinding]:
    """S103-002: `FFMA2_R_R_R_R` 6-Read RF Port Wall + Loop-Invariant `UR` Hoisting (#011)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("s103_002", {})
    min_sites = int(cfg.get("min_sites", 1))

    # Precompute registers written inside each natural loop
    loop_written_gprs: dict[int, set[int]] = {}
    for lp in k.loops:
        written: set[int] = set()
        for i in lp.body_insns:
            written.update(k.insns[i].dst_gprs())
        loop_written_gprs[id(lp)] = written

    spans: list[tuple[tuple[int, int] | None, list[int], set[int] | None]] = []
    if k.loops:
        for lp in k.loops:
            spans.append(((lp.start, lp.end), list(lp.body_insns), loop_written_gprs[id(lp)]))
    else:
        spans.append((None, list(range(k.tail)), None))

    findings: list[AuditFinding] = []
    for win, idxs, written_in_loop in spans:
        wall_idxs: list[int] = []
        dead_reuse_idxs: list[int] = []
        ur_hoist_candidates: dict[int, list[str]] = {}

        for i in idxs:
            ins = k.insns[i]
            if ins.base_op.upper() != "FFMA2" or len(ins.operands) < 4:
                continue

            srcs = [_direct_non_rz_gpr(op) for op in ins.operands[1:4]]
            if any(r is None for r in srcs):
                continue
            src_ints = [r for r in srcs if r is not None]
            if len(set(src_ints)) != 3:
                continue

            # Hits 6-read RF wall when no .reuse OR .reuse killed by Y=0
            reuse_effective = ins.has_reuse and (ins.ctrl is None or ins.ctrl.yield_flag)
            if reuse_effective:
                continue

            wall_idxs.append(i)
            if ins.has_reuse and ins.ctrl is not None and not ins.ctrl.yield_flag:
                dead_reuse_idxs.append(i)

            if written_in_loop is not None:
                invariants = [
                    f"R{r}"
                    for r in src_ints
                    if r not in written_in_loop and (r + 1) not in written_in_loop
                ]
                if invariants:
                    ur_hoist_candidates[i] = invariants

        if len(wall_idxs) < min_sites:
            continue

        has_lds128 = any(
            k.insns[i].base_op.upper() == "LDS" and k.insns[i].has_modifier("128")
            for i in idxs
        )
        all_dead_y0 = bool(dead_reuse_idxs) and len(dead_reuse_idxs) == len(wall_idxs)
        lds128_caveat = ""
        if has_lds128:
            lds128_caveat = (
                " CAVEAT (#024): loop contains LDS.128 — do NOT blindly flip h0->h1 "
                "(Y=0->Y=1) on FFMA2 (-3.7% multi-warp LDS pacing regression); prefer "
                "rewrite:b300-ffma2-ur UR hoisting."
            )

        if ur_hoist_candidates:
            rec_pass: str | None = "rewrite:b300-ffma2-ur"
        elif has_lds128 and all_dead_y0:
            # Avoid recommending naive h0->h1 flipping inside LDS.128 loops (-3.7% regression, #024)
            rec_pass = None
        else:
            rec_pass = "rewrite:reuse-inject"

        findings.append(
            AuditFinding(
                rule_id="S103-002",
                severity="high",
                arch=ctx.arch,
                kernel=k.name,
                window=win,
                insn_indices=wall_idxs,
                title="B300 FFMA2_R_R_R_R 6-Read RF Port .reuse-Miss Wall",
                detail=(
                    f"{len(wall_idxs)} FFMA2_R_R_R_R site(s) read 3 distinct non-RZ GPR pairs "
                    f"without effective .reuse ({len(dead_reuse_idxs)} have dead Y=0 .reuse; "
                    f"{len(ur_hoist_candidates)} site(s) have loop-invariant operands eligible "
                    "for R2UR -> FFMA2_R_R_UR_R). On B300 (Note #011, RD11 CC-B300-3a), the "
                    "6-read-port .reuse-miss wall is bank-alignment-independent: 0%-.reuse hits "
                    "3.002c (+54.5% pJ_dyn, +8.8 W hotter at -33.3% FLOP/s) vs FFMA2_UR at "
                    f"2.001c (-22.9% pJ_dyn, -80.6 W).{lds128_caveat}"
                ),
                estimated_impact="+41%..+50.5% FFMA2 throughput (-22.9% pJ_dyn via UR / -80.6 W)",
                recommended_pass=rec_pass,
                metadata={
                    "rf_wall_count": len(wall_idxs),
                    "dead_reuse_sites": dead_reuse_idxs,
                    "ur_hoist_candidates": ur_hoist_candidates,
                    "has_lds128_context": has_lds128,
                    "lds128_h0_h1_caveat": has_lds128,
                },
            )
        )

    return findings


def rule_s103_003_ex2_pacing(ctx: AuditContext) -> list[AuditFinding]:
    """S103-003: Softmax `MUFU.EX2` Pacing (`hw_cy / EX2` vs gold `5.46`, `S>=6` clusters, `BF16x2` trap, #007)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("s103_003", {})
    gold = float(cfg.get("gold_hw_cy_per_ex2", 5.46))
    warn_thresh = float(cfg.get("warn_hw_cy_per_ex2", 6.20))
    b2b_stall_min = int(cfg.get("back_to_back_stall_min", 6))
    min_ex2 = int(cfg.get("min_ex2_ops", 4))

    findings: list[AuditFinding] = []

    # 1. RD11 CC-B300-2e Recalibration: On B300, MUFU.EX2.BF16x2 / F16x2 runs at 8.00c/wop
    #    (9,600 Gelem/s, 18c lat), cuts pJ_dyn/elem by -40.5% (signed) to -55.5% ([1,2)) with
    #    exact symmetric per-half clock-gating, and FLIPS SM120's -3.81% regression into
    #    +11.12% FA Serial throughput & -7.62% total energy! Downgrade to precision/latency advisory.
    half2_ex2 = [
        ins.idx
        for ins in k.insns
        if ins.base_op.upper() == "MUFU"
        and ins.has_modifier("EX2")
        and (ins.has_modifier("BF16X2") or ins.has_modifier("F16X2"))
    ]
    if half2_ex2:
        fa_gain = float(cfg.get("bf16x2_fa_serial_gain_pct", 11.12))
        pj_red = float(cfg.get("bf16x2_pj_dyn_reduction_pct", -40.5))
        findings.append(
            AuditFinding(
                rule_id="S103-003",
                severity="info",
                arch=ctx.arch,
                kernel=k.name,
                window=(half2_ex2[0], half2_ex2[-1] + 1),
                insn_indices=half2_ex2,
                title="B300 MUFU.EX2.BF16x2 / F16x2 Precision & Latency Advisory (+11.12% FA Serial Win)",
                detail=(
                    f"{len(half2_ex2)} packed MUFU.EX2.{{BF16x2,F16x2}} instruction(s) detected on B300. "
                    f"Unlike SM120 (-3.81% regression / BF16x2 FP32 alias), B300 runs packed EX2 at "
                    f"8.00c/wop (18c lat vs 14c scalar FP32), cuts pJ_dyn/elem by {pj_red:.1f}%..-55.5% "
                    f"(symmetric per-half clock-gating), and delivers +{fa_gain:.2f}% FA Serial throughput "
                    "& -7.62% total energy (RD11 CC-B300-2c/2e). Verify BF16/FP16 numerical tolerance "
                    "and latency hiding (18c vs 14c) vs scalar FP32 MUFU.EX2."
                ),
                estimated_impact=f"+{fa_gain:.2f}% FA Serial throughput / {pj_red:.1f}%..-55.5% pJ_dyn/elem",
                recommended_pass=None,
                metadata={
                    "kind": "mufu_ex2_bf16x2",
                    "count": len(half2_ex2),
                    "fa_serial_gain_pct": fa_gain,
                    "pj_dyn_reduction_pct": pj_red,
                    "packed_rate_cy": float(cfg.get("ex2_packed_rate_cy", 8.0)),
                    "packed_lat_cy": float(cfg.get("ex2_packed_lat_cy", 18.0)),
                },
            )
        )

    # 2. Check hw_cy / EX2 pacing & back-to-back S>=6 EX2 clusters in softmax loops
    spans: list[tuple[tuple[int, int] | None, list[int]]] = []
    if k.loops:
        # Innermost loops first so nested loops don't duplicate findings
        ordered_loops = sorted(k.loops, key=lambda lp: (-lp.depth, lp.insn_count, lp.start))
        for lp in ordered_loops:
            spans.append(((lp.start, lp.end), list(lp.body_insns)))
    else:
        spans.append((None, list(range(k.tail))))

    seen_ex2_sites: set[int] = set()
    for win, idxs in spans:
        ex2_idxs = [
            i for i in idxs if k.insns[i].base_op.upper() == "MUFU" and k.insns[i].has_modifier("EX2")
        ]
        if len(ex2_idxs) < min_ex2:
            continue
        if set(ex2_idxs) <= seen_ex2_sites:
            continue

        frozen_in_span = [k.insns[i] for i in idxs if k.insns[i].ctrl is not None]
        if not frozen_in_span:
            continue

        hw_cy = sum(ins.ctrl.hw_stall() for ins in frozen_in_span if ins.ctrl is not None)
        hw_cy_per_ex2 = hw_cy / len(ex2_idxs)
        ffma2_count = sum(1 for i in idxs if k.insns[i].base_op.upper() == "FFMA2")

        # Softmax-loop gate: avoid false positives on HBM-bound gate/activation kernels with
        # only 4-12 scattered MUFU.EX2 ops in a large loop (high hw_cy/EX2, low EX2 density,
        # no softmax reduction ops).
        ex2_density = len(ex2_idxs) / max(1, len(idxs))
        has_row_max = any(
            k.insns[i].base_op.upper() in ("FMNMX", "FMNMX3", "CREDUX") for i in idxs
        )
        has_rcp = any(
            k.insns[i].base_op.upper() == "MUFU" and k.insns[i].has_modifier("RCP") for i in idxs
        )
        is_softmax_loop = (
            len(ex2_idxs) >= 16
            or ex2_density >= 0.03
            or has_row_max
            or (has_rcp and ffma2_count > 0)
        )
        if not is_softmax_loop:
            continue

        # Count back-to-back S>=6 EX2 clusters
        b2b_s6_idxs: list[int] = []
        for pos in range(len(idxs) - 1):
            i, j = idxs[pos], idxs[pos + 1]
            ii, ij = k.insns[i], k.insns[j]
            if (
                ii.base_op.upper() == "MUFU"
                and ii.has_modifier("EX2")
                and ij.base_op.upper() == "MUFU"
                and ij.has_modifier("EX2")
                and ii.ctrl is not None
                and ii.ctrl.stall >= b2b_stall_min
            ):
                b2b_s6_idxs.extend([i, j])

        b2b_s6_unique = sorted(set(b2b_s6_idxs))
        if hw_cy_per_ex2 > warn_thresh or b2b_s6_unique:
            seen_ex2_sites.update(ex2_idxs)
            severity = "high" if (hw_cy_per_ex2 > warn_thresh + 2.0 or len(b2b_s6_unique) >= 4) else "medium"
            findings.append(
                AuditFinding(
                    rule_id="S103-003",
                    severity=severity,
                    arch=ctx.arch,
                    kernel=k.name,
                    window=win,
                    insn_indices=b2b_s6_unique or ex2_idxs,
                    title="Suboptimal Softmax MUFU.EX2 Pacing",
                    detail=(
                        f"Softmax region achieves {hw_cy_per_ex2:.2f} hw_cy/EX2 "
                        f"({hw_cy} hw_cy / {len(ex2_idxs)} EX2; gold standard is {gold:.2f} cy/EX2 "
                        f"at 1x FFMA2 : 2x EX2; observed FFMA2={ffma2_count}, "
                        f"back-to-back S>={b2b_stall_min} EX2 sites={len(b2b_s6_unique)})."
                    ),
                    estimated_impact="+5..30% softmax throughput",
                    recommended_pass="tune",
                    metadata={
                        "kind": "ex2_pacing",
                        "hw_cycles": hw_cy,
                        "ex2_count": len(ex2_idxs),
                        "ffma2_count": ffma2_count,
                        "hw_cy_per_ex2": round(hw_cy_per_ex2, 3),
                        "gold_hw_cy_per_ex2": gold,
                        "b2b_s6_indices": b2b_s6_unique,
                    },
                )
            )

    return findings


def rule_s103_004_tmem_cliffs(ctx: AuditContext) -> list[AuditFinding]:
    """S103-004: TMEM Cliffs (`16x256b` with `STSM_T` awareness, split `16x32b`, `UTCCP`+MMA, `LDTM.MAX.STAT`)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("s103_004", {})
    ldtm_cliff = float(cfg.get("ldtm_16x256b_cliff", 2.78))
    sttm_cliff = float(cfg.get("sttm_16x256b_cliff", 3.24))
    utccp_overhead = float(cfg.get("utccp_mma_overhead_pct", 37.2))
    fmnmx3_min = int(cfg.get("fmnmx3_min_without_max_stat", 6))
    widened_min_x = int(cfg.get("stsm_transpose_widened_min_x", 4))

    findings: list[AuditFinding] = []

    def has_stsm_t_context(idx: int) -> bool:
        lp = k.loop_of(idx)
        if lp is not None:
            return any(_is_stsm_transpose(k.insns[i]) for i in lp.body_insns)
        blk = k.block_of(idx)
        if blk is not None:
            return any(_is_stsm_transpose(k.insns[i]) for i in range(blk.start, blk.end))
        return False

    # 1. LDTM/STTM 16x256b / 16dp256bit cliff (context-aware of STSM_T!)
    cliff_no_stsm: list[SassInsn] = []
    cliff_with_stsm_narrow: list[SassInsn] = []

    for ins in k.insns:
        op = ins.base_op.upper()
        if op not in ("LDTM", "STTM"):
            continue
        if ins.has_modifier_substr("16DP256BIT") or ins.has_modifier_substr("16X256B"):
            if has_stsm_t_context(ins.idx):
                if _ldtm_x_factor(ins) < widened_min_x:
                    cliff_with_stsm_narrow.append(ins)
                # If already widened (>= x4) under STSM_T transpose, keep clean (0 FP!)
            else:
                cliff_no_stsm.append(ins)

    if cliff_no_stsm:
        idxs = [ins.idx for ins in cliff_no_stsm]
        has_sttm = any(ins.base_op.upper() == "STTM" for ins in cliff_no_stsm)
        has_ldtm = any(ins.base_op.upper() == "LDTM" for ins in cliff_no_stsm)
        mult_desc = (
            f"{ldtm_cliff:.2f}x LDTM / {sttm_cliff:.2f}x STTM"
            if (has_ldtm and has_sttm)
            else (f"{sttm_cliff:.2f}x STTM" if has_sttm else f"{ldtm_cliff:.2f}x LDTM")
        )
        findings.append(
            AuditFinding(
                rule_id="S103-004",
                severity="high",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="TMEM 16x256b / 16dp256bit Bandwidth Cliff",
                detail=(
                    f"{len(idxs)} LDTM/STTM 16x256b/16dp256bit instruction(s) without STSM_T "
                    f"transpose context ({mult_desc} cliff; switch to 32x32b.{{x16,x32,x64}} "
                    "for 435.6 vs 187.7 B/cy/SM, Note #007/#011)."
                ),
                estimated_impact="+7%..+29% epilogue / attention",
                recommended_pass="forge",
                metadata={
                    "kind": "tmem_16x256b_cliff",
                    "stsm_transpose_context": False,
                    "recommendation": "switch_to_32x32b",
                    "count": len(idxs),
                },
            )
        )

    if cliff_with_stsm_narrow:
        idxs = [ins.idx for ins in cliff_with_stsm_narrow]
        findings.append(
            AuditFinding(
                rule_id="S103-004",
                severity="medium",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="Narrow TMEM 16x256b Under STSM_T Transpose Context",
                detail=(
                    f"{len(idxs)} narrow LDTM/STTM 16x256b instruction(s) co-occur with transposed "
                    "STSM (.MT). Do NOT blindly switch to 32x32b (incompatible with swap_ab STSM_T "
                    "layout); widen 1x -> 2x/4x instead (Note #007)."
                ),
                estimated_impact="+7%..+18% transposed epilogue",
                recommended_pass="forge",
                metadata={
                    "kind": "tmem_16x256b_stsm_transpose",
                    "stsm_transpose_context": True,
                    "recommendation": "widen_1x_to_2x_4x",
                    "count": len(idxs),
                },
            )
        )

    # 2. Split 16dp32bit_t0_t15 / t16_t31
    split_idxs = [
        ins.idx
        for ins in k.insns
        if ins.base_op.upper() in ("LDTM", "STTM")
        and (ins.has_modifier_substr("T0_T15") or ins.has_modifier_substr("T16_T31"))
    ]
    if split_idxs:
        findings.append(
            AuditFinding(
                rule_id="S103-004",
                severity="medium",
                arch=ctx.arch,
                kernel=k.name,
                window=(split_idxs[0], split_idxs[-1] + 1),
                insn_indices=split_idxs,
                title="Split TMEM 16dp32bit_t0_t15 / t16_t31 Issue Doubling",
                detail=(
                    f"{len(split_idxs)} split half-warp TMEM instruction(s) double LDTM/STTM "
                    "issue overhead; consolidate to full-warp 32x32b."
                ),
                estimated_impact="+7%..+15% TMEM readback",
                recommended_pass="forge",
                metadata={"kind": "tmem_split_16x32b", "count": len(split_idxs)},
            )
        )

    # 3. UTCCP / tcgen05.cp concurrent with UTCHMMA / UTCQMMA
    # Iterate innermost loops first and deduplicate nested loop findings by site indices.
    ordered_loops = sorted(k.loops, key=lambda lp: (-lp.depth, lp.insn_count, lp.start))
    spans: list[tuple[tuple[int, int] | None, list[int]]] = (
        [((lp.start, lp.end), list(lp.body_insns)) for lp in ordered_loops]
        if ordered_loops
        else [(None, list(range(k.tail)))]
    )
    seen_utccp_sites: set[int] = set()
    for win, idxs in spans:
        utccp_idxs = [i for i in idxs if k.insns[i].base_op.upper() == "UTCCP"]
        mma_idxs = [i for i in idxs if k.insns[i].base_op.upper() in ("UTCHMMA", "UTCQMMA")]
        if utccp_idxs and mma_idxs:
            if set(utccp_idxs) <= seen_utccp_sites:
                continue
            seen_utccp_sites.update(utccp_idxs)
            findings.append(
                AuditFinding(
                    rule_id="S103-004",
                    severity="high",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=win,
                    insn_indices=sorted(utccp_idxs + mma_idxs[:4]),
                    title="UTCCP Concurrent with tcgen05 MMA (0% Overlap N<=128, 50% @ N=256)",
                    detail=(
                        f"{len(utccp_idxs)} UTCCP instruction(s) share loop/block with "
                        f"{len(mma_idxs)} UTCHMMA/UTCQMMA op(s), causing +{utccp_overhead:.1f}% "
                        "TMEM contention at N=64/128 (0.0% overlap; RD10 X9 proved 50.0% overlap "
                        "[-32.0c] at N=256). Prefer UTCCP.32x128b.wx4 (8.01c / 76.87 TB/s / 6.00 pJ/B "
                        "= 2.84x cheaper than 128x256b @ 64.02c / 17.01 pJ/B), UTCSHIFT.DOWN (11.96c / "
                        "0.950 pJ_dyn/B), or 4w STTM (200.78 TB/s / 2.53 pJ/B, Note #007/#011, RD10 X9)."
                    ),
                    estimated_impact=f"-{utccp_overhead:.1f}% TMEM contention (N<=128; 50% overlap @ N=256)",
                    recommended_pass="forge",
                    metadata={
                        "kind": "utccp_mma_concurrent",
                        "utccp_count": len(utccp_idxs),
                        "mma_count": len(mma_idxs),
                        "overlap_n256_pct": float(cfg.get("utccp_mma_overlap_n256_pct", 50.0)),
                    },
                )
            )

    # 4. Missing LDTM.MAX.STAT beside heavy FMNMX3
    seen_ldtm_max_sites: set[int] = set()
    for win, idxs in spans:
        ldtm_idxs = [i for i in idxs if k.insns[i].base_op.upper() == "LDTM"]
        if not ldtm_idxs:
            continue
        has_max_stat = any(
            k.insns[i].has_modifier("MAX") and k.insns[i].has_modifier("STAT")
            for i in ldtm_idxs
        )
        fmnmx3_idxs = [i for i in idxs if k.insns[i].base_op.upper() == "FMNMX3"]
        if not has_max_stat and len(fmnmx3_idxs) >= fmnmx3_min:
            if set(ldtm_idxs) <= seen_ldtm_max_sites:
                continue
            seen_ldtm_max_sites.update(ldtm_idxs)
            findings.append(
                AuditFinding(
                    rule_id="S103-004",
                    severity="medium",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=win,
                    insn_indices=ldtm_idxs[:4] + fmnmx3_idxs[:6],
                    title="Missing Fused LDTM.MAX.STAT Beside Heavy FMNMX3",
                    detail=(
                        f"{len(ldtm_idxs)} plain LDTM op(s) paired with {len(fmnmx3_idxs)} FMNMX3 "
                        "reductions; fuse row-max into LDTM.F32.MAX.STAT (Note #007)."
                    ),
                    estimated_impact="+5%..+12% softmax row-max",
                    recommended_pass="forge",
                    metadata={
                        "kind": "missing_ldtm_max_stat",
                        "ldtm_count": len(ldtm_idxs),
                        "fmnmx3_count": len(fmnmx3_idxs),
                    },
                )
            )

    return findings


def rule_s103_005_credux(ctx: AuditContext) -> list[AuditFinding]:
    """S103-005: Warp Reduction Tree (`SHFL.BFLY + {FMNMX, IMNMX}`) -> `CREDUX` (#007, #023)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("s103_005", {})
    expected_masks = {int(m) for m in cfg.get("expected_bfly_masks", [16, 8, 4, 2, 1])}
    min_stages = int(cfg.get("min_stages", 4))

    findings: list[AuditFinding] = []
    # Analyze per basic block (and per loop) so multi-block trees don't leak across unrelated regions
    for blk in k.blocks:
        stages_found: dict[int, tuple[int, int, str]] = {}
        for i in range(blk.start, blk.end):
            ins = k.insns[i]
            if ins.base_op.upper() != "SHFL" or not ins.has_modifier("BFLY"):
                continue
            # Extract butterfly lane mask (operand 3 in 5-op form, or operand 2 in 4-op form)
            mask_val: int | None = None
            for op_pos in (3, 2):
                if op_pos < len(ins.operands):
                    v = _parse_int(ins.operands[op_pos])
                    if v in expected_masks:
                        mask_val = v
                        break
            if mask_val is None:
                continue
            shfl_dsts = set(ins.dst_gprs())
            if not shfl_dsts:
                continue
            # Look ahead within the block for FMNMX/FMNMX3 (FP32) or IMNMX (S32) consuming the shuffled value
            for j in range(i + 1, min(blk.end, i + 8)):
                c_ins = k.insns[j]
                c_op = c_ins.base_op.upper()
                if c_op in ("FMNMX", "FMNMX3", "IMNMX") and (shfl_dsts & set(c_ins.src_gprs())):
                    stages_found[mask_val] = (i, j, c_op)
                    break

        if len(stages_found) >= min_stages:
            site_idxs = sorted({idx for triple in stages_found.values() for idx in triple[:2]})
            is_int = all(triple[2] == "IMNMX" for triple in stages_found.values())
            lp = k.loop_of(site_idxs[0])
            win = (lp.start, lp.end) if lp is not None else (site_idxs[0], site_idxs[-1] + 1)
            if is_int:
                detail = (
                    f"Detected {len(stages_found)}-stage SHFL.BFLY + IMNMX integer butterfly reduction "
                    f"tree (masks={sorted(stages_found.keys(), reverse=True)}); collapse to "
                    "single CREDUX.{MAX,MIN}.S32 (exact 8c UR / 10c R, 0.491 wops/cy, zero Q_hw=4 knee, "
                    "8.13x pJ_dyn / 6.66x pJ_tot vs SHFL5, Note #023, RD10 Y-B300-3a)."
                )
                impact = "up to 3.05x integer warp reduction speedup (8c UR / 10c R, 8.13x pJ_dyn)"
                rec_pass = "forge"
                dtype = "s32"
            else:
                detail = (
                    f"Detected {len(stages_found)}-stage SHFL.BFLY + FMNMX butterfly reduction "
                    f"tree (masks={sorted(stages_found.keys(), reverse=True)}); collapse to "
                    "single CREDUX.{MAX,MIN,MAXABS}.F32 (exact 8c UR / 10c R, 0.491 wops/cy, "
                    "8.13x pJ_dyn / 6.66x pJ_tot vs SHFL_FMAX5, Note #007, RD10 Y-B300-3a)."
                )
                impact = "up to 4.04x reduction speedup (8c UR / 10c R, 8.13x pJ_dyn)"
                rec_pass = "rewrite:b300-credux"
                dtype = "f32"
            findings.append(
                AuditFinding(
                    rule_id="S103-005",
                    severity="high",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=win,
                    insn_indices=site_idxs,
                    title="Warp Reduction Tree Eligible for CREDUX",
                    detail=detail,
                    estimated_impact=impact,
                    recommended_pass=rec_pass,
                    metadata={
                        "stages_count": len(stages_found),
                        "masks": sorted(stages_found.keys(), reverse=True),
                        "dtype": dtype,
                    },
                )
            )

    return findings


def rule_s103_006_hopper_k128_promotion(ctx: AuditContext) -> list[AuditFinding]:
    """S103-006: Hopper-Legacy `K=128` FP32 Promotion Inside FP8 `UTCQMMA` Loop (#007)."""
    k = ctx.kernel
    if not k.loops:
        return []

    cfg = ctx.laws.get("s103_006", {})
    min_fp32_accum = int(cfg.get("min_fp32_accum_ops", 4))
    high_reg_thresh = int(cfg.get("high_regcount_threshold", 128))

    findings: list[AuditFinding] = []
    for lp in k.loops:
        utcqmma_idxs = [i for i in lp.body_insns if k.insns[i].base_op.upper() == "UTCQMMA"]
        if not utcqmma_idxs:
            continue
        ldtm_idxs = [i for i in lp.body_insns if k.insns[i].base_op.upper() == "LDTM"]
        if not ldtm_idxs:
            continue
        fp32_idxs = [i for i in lp.body_insns if k.insns[i].base_op.upper() in _FP32_ACCUM_OPS]
        if len(fp32_idxs) < min_fp32_accum:
            continue

        spill_idxs = [i for i in lp.body_insns if k.insns[i].base_op.upper() in ("LDL", "STL")]
        high_regs = (k.regcount or 0) >= high_reg_thresh
        severity = "high" if (spill_idxs or high_regs) else "medium"
        findings.append(
            AuditFinding(
                rule_id="S103-006",
                severity=severity,
                arch=ctx.arch,
                kernel=k.name,
                window=(lp.start, lp.end),
                insn_indices=sorted(utcqmma_idxs[:4] + ldtm_idxs[:4] + fp32_idxs[:6]),
                title="Hopper-Legacy K=128 FP32 Promotion Inside UTCQMMA Loop",
                detail=(
                    f"UTCQMMA K-loop [{lp.start}, {lp.end}) drains TMEM via {len(ldtm_idxs)} LDTM "
                    f"into {len(fp32_idxs)} FP32 FADD/FFMA accumulation ops (regcount={k.regcount}, "
                    f"spills={len(spill_idxs)}). Keep accumulation in TMEM on Blackwell (up to 1.78x, Note #007)."
                ),
                estimated_impact="up to 1.78x FP8 GEMM speedup",
                recommended_pass="forge",
                metadata={
                    "utcqmma_count": len(utcqmma_idxs),
                    "ldtm_count": len(ldtm_idxs),
                    "fp32_accum_count": len(fp32_idxs),
                    "spill_count": len(spill_idxs),
                    "regcount": k.regcount,
                    "high_regcount": high_regs,
                },
            )
        )

    return findings


def _extract_desc_ur(ins: SassInsn) -> int | None:
    for op in ins.operands:
        m = _DESC_UR_RE.search(op)
        if m:
            return int(m.group(1))
    return None


def _is_b300_128b_smem_store(ins: SassInsn) -> bool:
    op = ins.base_op.upper()
    if op == "STS" and ins.has_modifier("128"):
        return True
    if op == "STSM" and (ins.has_modifier("4") or ins.has_modifier("X4")):
        return True
    return False


def rule_s103_007_sts128_throttle(ctx: AuditContext) -> list[AuditFinding]:
    """S103-007: Pure back-to-back `STS.128` / `STSM.*.4` B300 `7/8` (`112 B/cy`, `Q_hw=14`) vs `STSM.x2`/`STS.64` & `1:1` `LDS+STS` exemption (#023, RD12 EE-3)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("s103_007", {})
    min_run = int(cfg.get("min_consecutive_stores", 3))
    max_gap = int(cfg.get("max_intervening_insns", 1))
    throttled_bw = float(cfg.get("throttled_bw_b_per_cy", 112.0))
    full_bw = float(cfg.get("full_bw_b_per_cy", 128.0))
    mio_q_hw = int(cfg.get("mio_store_q_hw", 14))
    stsm_x2_pj_pct = float(cfg.get("stsm_x2_pj_tot_savings_pct", -5.63))
    sts64_pj_pct = float(cfg.get("sts64_pj_tot_savings_pct", -4.68))
    exempt_lds_interleave = bool(cfg.get("exempt_lds_sts_interleave", True))

    ordered_loops = sorted(k.loops, key=lambda lp: (-lp.depth, lp.insn_count, lp.start))
    spans: list[tuple[tuple[int, int] | None, set[int]]] = (
        [((lp.start, lp.end), set(lp.body_insns)) for lp in ordered_loops]
        if ordered_loops
        else [(None, set(range(k.tail)))]
    )

    findings: list[AuditFinding] = []
    seen_burst_sites: set[int] = set()
    for win, span_set in spans:
        burst_idxs: list[int] = []
        max_run_len = 0

        for blk in k.blocks:
            blk_idxs = [i for i in range(blk.start, blk.end) if i in span_set]
            cur_run: list[int] = []
            gap = 0
            for i in blk_idxs:
                ins_i = k.insns[i]
                if _is_b300_128b_smem_store(ins_i):
                    if not cur_run or gap <= max_gap:
                        cur_run.append(i)
                    else:
                        if len(cur_run) >= min_run:
                            burst_idxs.extend(cur_run)
                            max_run_len = max(max_run_len, len(cur_run))
                        cur_run = [i]
                    gap = 0
                else:
                    # RD12 EE-B300-3.2: 1:1 LDS/LDSM + STS.128/STSM.x4 interleave completely hides
                    # B300's 7/8 store throttle (127.99 B/cy) -> break burst run immediately!
                    if exempt_lds_interleave and ins_i.base_op.upper() in ("LDS", "LDSM"):
                        if len(cur_run) >= min_run:
                            burst_idxs.extend(cur_run)
                            max_run_len = max(max_run_len, len(cur_run))
                        cur_run = []
                        gap = 0
                    elif cur_run:
                        gap += 1
                        if gap > max_gap:
                            if len(cur_run) >= min_run:
                                burst_idxs.extend(cur_run)
                                max_run_len = max(max_run_len, len(cur_run))
                            cur_run = []
                            gap = 0
            if len(cur_run) >= min_run:
                burst_idxs.extend(cur_run)
                max_run_len = max(max_run_len, len(cur_run))

        if not burst_idxs:
            continue

        burst_sorted = sorted(set(burst_idxs))
        if set(burst_sorted) <= seen_burst_sites:
            continue
        seen_burst_sites.update(burst_sorted)
        sts128_cnt = sum(1 for i in burst_sorted if k.insns[i].base_op.upper() == "STS")
        stsm4_cnt = sum(1 for i in burst_sorted if k.insns[i].base_op.upper() == "STSM")
        severity = "high" if (len(burst_sorted) >= 6 or max_run_len >= 4) else "medium"
        findings.append(
            AuditFinding(
                rule_id="S103-007",
                severity=severity,
                arch=ctx.arch,
                kernel=k.name,
                window=win or (burst_sorted[0], burst_sorted[-1] + 1),
                insn_indices=burst_sorted,
                title="B300 7/8 STS.128 / STSM.x4 SMEM Store Throttle (112 B/cy, Q_hw=14)",
                detail=(
                    f"Detected {len(burst_sorted)} back-to-back 128-bit SMEM store(s) "
                    f"(STS.128={sts128_cnt}, STSM.*.4={stsm4_cnt}, max_run={max_run_len}). "
                    f"On B300 silicon, back-to-back 128-bit SMEM stores (both .M88.4 & .MT88.4 across "
                    f"all 4 SMEM quadrants 0K..192K, MIO FIFO Q_hw={mio_q_hw}) throttle to 7/8 bank BW "
                    f"({throttled_bw:.1f} vs {full_bw:.1f} B/cy/SM). Split into 8 B-strided st.volatile 2x STS.64 "
                    f"({sts64_pj_pct:.2f}% pJ_tot/B, +9.67% solo / +80.51% bit-17 combo; avoid non-volatile "
                    "ptxas 13.3 coalescing & 16 B-stride 63.1 B/cy bank conflict!) or 2x STSM.*.2 "
                    f"({stsm_x2_pj_pct:.2f}% pJ_tot/B, +17.79% solo FP32 = 127.79 B/cy @ 2w/SMSP, +65.15% "
                    "bit-17 combo) or interleave 1:1 with LDS.128 (hides throttle to 127.99 B/cy, Note #023, RD12/RD13)."
                ),
                estimated_impact=f"+14.28% SMEM epilogue BW & {sts64_pj_pct:.1f}%..{stsm_x2_pj_pct:.1f}% pJ_tot/B",
                recommended_pass="forge",
                metadata={
                    "store_count": len(burst_sorted),
                    "sts128_count": sts128_cnt,
                    "stsm4_count": stsm4_cnt,
                    "max_run_len": max_run_len,
                    "throttled_bw_b_per_cy": throttled_bw,
                    "full_bw_b_per_cy": full_bw,
                    "mio_store_q_hw": mio_q_hw,
                    "stsm_x2_pj_tot_savings_pct": stsm_x2_pj_pct,
                    "sts64_pj_tot_savings_pct": sts64_pj_pct,
                    "lds_sts_interleave_exempted": exempt_lds_interleave,
                    "recommendation": "split_to_2x_sts64_or_2x_stsm2",
                },
            )
        )

    return findings


def rule_s103_008_icache_32kb(ctx: AuditContext) -> list[AuditFinding]:
    """S103-008: B300 `6 KiB L0 I$` (`5,888 - PC%128`), `PC % 128` Crossing & Halved `32 KB/TPC` L1 I-Cache (#020, RD11 BB)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("s103_008", {})
    l0_base_bytes = int(cfg.get("icache_l0_bytes", 5888))
    l1_bytes = int(cfg.get("icache_l1_bytes", 32768))
    insn_bytes = int(cfg.get("insn_size_bytes", 16))
    high_cliff_bytes = int(cfg.get("icache_high_cliff_bytes", 49152))
    crossing_offsets = {int(x) for x in cfg.get("pc128_crossing_offsets", [0x60, 0x70])}

    findings: list[AuditFinding] = []
    flagged_l1_loop = False

    for lp in k.loops:
        body_bytes = len(lp.body_insns) * insn_bytes
        header_pc = k.insns[lp.header].addr if 0 <= lp.header < len(k.insns) else lp.header * insn_bytes
        pc_mod = header_pc % 128
        l0_limit = max(128, l0_base_bytes - pc_mod)

        if body_bytes > l1_bytes:
            flagged_l1_loop = True
            branchy_or_multi = len(k.blocks) >= 16 or len(k.loops) >= 2
            severity = "high" if (body_bytes >= high_cliff_bytes or branchy_or_multi) else "medium"
            findings.append(
                AuditFinding(
                    rule_id="S103-008",
                    severity=severity,
                    arch=ctx.arch,
                    kernel=k.name,
                    window=(lp.start, lp.end),
                    insn_indices=[lp.header],
                    title="B300 Halved 32 KB/TPC L1 I-Cache Threshold Exceeded (Loop)",
                    detail=(
                        f"Hot loop [{lp.start}, {lp.end}) spans {len(lp.body_insns)} instructions "
                        f"({body_bytes:,} bytes > B300's halved {l1_bytes:,}-byte / TPC L1 I$ "
                        "capacity; SM120 is 64 KB/TPC). B300 halves L1.5 streaming to 6.0 B/cy "
                        "(2.46x W=1 cliff at 48 KB; +196c @ 32 KB, +2,394c @ 36 KB, Note #020, RD11 BB-2)."
                    ),
                    estimated_impact="+7..64% I$ miss risk on low-occ/branchy loops",
                    recommended_pass=None,
                    metadata={
                        "kind": "l1_icache_cliff",
                        "scope": "loop",
                        "insn_count": len(lp.body_insns),
                        "footprint_bytes": body_bytes,
                        "threshold_bytes": l1_bytes,
                        "block_count": len(k.blocks),
                        "loop_count": len(k.loops),
                    },
                )
            )
        elif body_bytes > l0_limit:
            findings.append(
                AuditFinding(
                    rule_id="S103-008",
                    severity="low",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=(lp.start, lp.end),
                    insn_indices=[lp.header],
                    title="B300 6 KiB L0 I-Cache Spill Boundary Exceeded",
                    detail=(
                        f"Hot loop [{lp.start}, {lp.end}) spans {len(lp.body_insns)} instructions "
                        f"({body_bytes:,} B > B300 L0 I$ boundary {l0_limit:,} B = {l0_base_bytes} - "
                        f"(PC%128={pc_mod:#x}) under legal BRA [>=S04]; flat +11.02 c/it streaming "
                        "L0<-L1 fill through 30 KiB before B300's 32 KiB L1 cliff, RD11 BB-B300-2)."
                    ),
                    estimated_impact="+11.02 c/it streaming L0->L1 fill",
                    recommended_pass=None,
                    metadata={
                        "kind": "l0_icache_spill",
                        "scope": "loop",
                        "insn_count": len(lp.body_insns),
                        "footprint_bytes": body_bytes,
                        "l0_limit_bytes": l0_limit,
                        "header_pc_mod_128": pc_mod,
                    },
                )
            )

        # RD11 BB-B300-4 + RD12 GG-P3A: PC % 128 in {0x60, 0x70} crossing loop header (high-IPC only)
        if pc_mod in crossing_offsets and (pc_mod + body_bytes) > 128 and len(lp.body_insns) >= 2:
            r_head = (128 - pc_mod) // insn_bytes
            head_insns = [k.insns[lp.body_insns[j]] for j in range(min(r_head, len(lp.body_insns)))]
            frozen_body = [
                k.insns[i]
                for i in lp.body_insns
                if k.insns[i].ctrl is not None and k.insns[i].base_op.upper() not in ("BRA", "ISETP")
            ]
            if frozen_body and all(x.ctrl is not None for x in head_insns):
                mean_st = sum(x.ctrl.stall for x in frozen_body if x.ctrl is not None) / len(frozen_body)
                head_st_sum = sum(x.ctrl.stall for x in head_insns if x.ctrl is not None)
                w1_pen = max(0, 3 - head_st_sum)
                if mean_st <= 2.5 and (w1_pen > 0 or len(lp.body_insns) <= 16):
                    findings.append(
                        AuditFinding(
                            rule_id="S103-008",
                            severity="medium",
                            arch=ctx.arch,
                            kernel=k.name,
                            window=(lp.start, lp.end),
                            insn_indices=[lp.header],
                            title=f"B300 High-IPC Loop Header Crossing at PC % 128 == {pc_mod:#x}",
                            detail=(
                                f"High-IPC loop [{lp.start}, {lp.end}) (mean_stall={mean_st:.2f}) starts at "
                                f"PC % 128 == {pc_mod:#x} and crosses a 128 B fetch line after {r_head} insn(s) "
                                f"(W=1 penalty max(0, 3 - sum(S_i)) = +{w1_pen}c/it; W=4 +13%..+40% even under "
                                "legal BRA [Y:S05]). Align high-IPC headers to PC % 128 == 0 or <= 0x50; NEVER "
                                "pad RAW-stalled loops (-5.96% regression, RD11 BB-B300-4, RD12 GG-P3A)."
                            ),
                            estimated_impact=f"+{w1_pen}c/it (W=1) / +13..40% (W=4 short loops)",
                            recommended_pass=None,
                            metadata={
                                "kind": "pc128_loop_header_crossing",
                                "scope": "loop",
                                "header_pc_mod_128": pc_mod,
                                "head_insns_before_cross": r_head,
                                "w1_penalty_cy": w1_pen,
                                "mean_body_stall": round(mean_st, 3),
                            },
                        )
                    )

    kernel_bytes = k.tail * insn_bytes
    if not flagged_l1_loop and kernel_bytes > l1_bytes:
        branchy_or_ws = len(k.blocks) >= 16 or len(k.loops) >= 2
        severity = "high" if (kernel_bytes >= high_cliff_bytes or branchy_or_ws) else "medium"
        findings.append(
            AuditFinding(
                rule_id="S103-008",
                severity=severity,
                arch=ctx.arch,
                kernel=k.name,
                window=(0, k.tail),
                insn_indices=[0],
                title="B300 Halved 32 KB/TPC L1 I-Cache Threshold Exceeded (Kernel .text)",
                detail=(
                    f"Kernel active .text spans {k.tail} instructions ({kernel_bytes:,} bytes > "
                    f"B300's halved {l1_bytes:,}-byte / TPC L1 I$ capacity; {len(k.loops)} loop(s), "
                    f"{len(k.blocks)} basic block(s)). Keep warp-specialized roles and branchy "
                    "megakernel state machines <= 32 KB/TPC on B300 to avoid L1.5 port saturation "
                    "(+7..64% slowdown, Note #020)."
                ),
                estimated_impact="+7..64% I$ miss risk on warp-spec/branchy megakernels",
                recommended_pass=None,
                metadata={
                    "kind": "l1_icache_cliff",
                    "scope": "kernel",
                    "insn_count": k.tail,
                    "footprint_bytes": kernel_bytes,
                    "threshold_bytes": l1_bytes,
                    "block_count": len(k.blocks),
                    "loop_count": len(k.loops),
                },
            )
        )

    return findings


def rule_s103_009_l2_policy_and_ltc256b(ctx: AuditContext) -> list[AuditFinding]:
    """S103-009: B300 `LDG.*.LTC256B` over-fetch & bare `LDG.E.{NA,LU,CS}` HBM3e spill cliffs (#021, #028)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("s103_009", {})
    widths = {str(w).upper() for w in cfg.get("bare_widths", ["64", "128"])}
    na_energy_mult = float(cfg.get("na_energy_multiplier", 3.44))
    na_memutil_pct = float(cfg.get("na_memutil_pct", 63.7))
    cs_energy_mult = float(cfg.get("cs_energy_multiplier", 2.28))
    cs_memutil_pct = float(cfg.get("cs_memutil_pct", 41.1))
    desc_rescue_pct = float(cfg.get("desc_16f_energy_reduction_pct", -68.1))

    valid_policies, swapped_policies = analyze_desc_ur_policies(k)
    rescued_desc_urs = {
        k_even
        for k_even, (pname, _val, _idx) in valid_policies.items()
        if pname in ("evict-normal", "evict-last", "evict-unchanged")
    }

    findings: list[AuditFinding] = []

    # 1. Swapped HI/LO desc[UR] register pair bug on B300
    swapped_loads: list[int] = []
    swapped_urs: set[int] = set()
    if swapped_policies:
        for ins in k.insns:
            if ins.base_op.upper() not in ("LDG", "LDGSTS", "STG"):
                continue
            d_ur = _extract_desc_ur(ins)
            if d_ur is not None and d_ur in swapped_policies:
                swapped_loads.append(ins.idx)
                swapped_urs.add(d_ur)
    if swapped_loads:
        umov_idxs = sorted({swapped_policies[u][2] for u in swapped_urs})
        all_sw = sorted(set(umov_idxs + swapped_loads))
        findings.append(
            AuditFinding(
                rule_id="S103-009",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(all_sw[0], all_sw[-1] + 1),
                insn_indices=all_sw,
                title="Swapped HI/LO desc[UR] L2 Policy Register Pair (Inert No-Op Bug)",
                detail=(
                    f"{len(swapped_loads)} B300 memory op(s) reference swapped desc[UR] base(s) "
                    f"{sorted(swapped_urs)} where the policy word was written to even URk instead "
                    "of odd UR{k+1} (bits[63:32]). Emit `UMOV URk, URZ ; UMOV UR{k+1}, 0x16f00000 ;` "
                    "(Notes #008, #021)."
                ),
                estimated_impact="Silent L2 policy no-op",
                recommended_pass="rewrite:l2-policy --evict-normal",
                metadata={
                    "kind": "swapped_desc_ur_hi_lo",
                    "swapped_urs": sorted(swapped_urs),
                    "swapped_load_indices": swapped_loads,
                },
            )
        )

    # 2. LDG.*.LTC256B over-fetch warning (-33..-37% sparse BW, 2.64x HBM3e mJ/GB, 0% seq gain)
    ltc256_idxs = [
        ins.idx
        for ins in k.insns
        if ins.base_op.upper() == "LDG" and ins.has_modifier("LTC256B")
    ]
    if ltc256_idxs:
        in_loop = any(k.loop_of(i) is not None for i in ltc256_idxs)
        findings.append(
            AuditFinding(
                rule_id="S103-009",
                severity="high" if (in_loop or len(ltc256_idxs) >= 4) else "medium",
                arch=ctx.arch,
                kernel=k.name,
                window=(ltc256_idxs[0], ltc256_idxs[-1] + 1),
                insn_indices=ltc256_idxs,
                title="B300 LDG.*.LTC256B Over-Fetch Saturation Warning",
                detail=(
                    f"{len(ltc256_idxs)} LDG.*.LTC256B load(s) promote 256 B on 256 B-aligned bases "
                    "on B300 HBM3e (default B300 LDG/TMA L2::NONE ALREADY fetches 128 B and LTC128B "
                    "is a 1.00x NULL no-op, RD11 AA-B300-1/2). On sparse/strided gathers LTC256B "
                    "collapses BW by -33..-37% (2.64x HBM3e mJ/GB). Prefer explicit LDG.*.LTC64B "
                    "(shrinks to 64 B: +47.39% BW / -33.27% pJ/B on open-row strided Priv_Str128B "
                    "& -13.3..-17.3% pJ/B / -89..-163 W on sparse gathers, Note #021, RD11 AA-B300-3/4)."
                ),
                estimated_impact="-33..-37% sparse BW / prefer LTC64B (+47.4% open-row / -17.3% pJ/B sparse)",
                recommended_pass="rewrite:l2-policy --ltc64b",
                metadata={
                    "kind": "ltc256b_overfetch",
                    "count": len(ltc256_idxs),
                    "default_l2_fetch_bytes": int(cfg.get("default_l2_fetch_bytes", 128)),
                },
            )
        )

    # 3. Bare LDG.E.{NA,LU}.{64,128} silent 1-way .EF demotion (3.44x, 63.7% MemUtil)
    #    and bare LDG.E.CS (2.28x, 41.1% MemUtil) HBM3e spill cliffs without desc[UR] / .ENL2
    bare_na_lu_idxs: list[int] = []
    bare_cs_idxs: list[int] = []
    for ins in k.insns:
        if ins.guard == "@!PT" or ins.base_op.upper() != "LDG" or not ins.has_modifier("E"):
            continue
        if ins.has_modifier("ENL2"):
            continue
        d_ur = _extract_desc_ur(ins)
        if d_ur is not None and d_ur in rescued_desc_urs:
            continue
        if ins.has_modifier("CS"):
            bare_cs_idxs.append(ins.idx)
            continue
        if not (ins.has_modifier("NA") or ins.has_modifier("LU")):
            continue
        if not any(ins.has_modifier(w) for w in widths):
            continue
        bare_na_lu_idxs.append(ins.idx)

    if bare_na_lu_idxs:
        findings.append(
            AuditFinding(
                rule_id="S103-009",
                severity="high",
                arch=ctx.arch,
                kernel=k.name,
                window=(bare_na_lu_idxs[0], bare_na_lu_idxs[-1] + 1),
                insn_indices=bare_na_lu_idxs,
                title="Bare LDG.E.{NA,LU}.{64,128} Silent 1-Way .EF L2 Demotion (3.44x Energy Cliff)",
                detail=(
                    f"{len(bare_na_lu_idxs)} bare LDG.E.{{NA,LU}}.{{64,128}} load(s) omit .ENL2 "
                    "and lack an explicit desc[UR] L2 policy (URk=URZ, URk+1=0x16f00000/0x14f00000). "
                    f"On B300, bare .v4 .NA/.LU silently confines L2 fills to a 1/16-way .EF "
                    f"partition ({na_memutil_pct:.1f}% HBM3e MemUtil, {na_energy_mult:.2f}x energy); "
                    f"rescuing with desc[0x16f00000] restores 0.0% MemUtil ({desc_rescue_pct:.1f}% "
                    "energy, 2.72x BW, 100% L2 retention; Notes #021, #028)."
                ),
                estimated_impact=f"{desc_rescue_pct:.1f}% energy / 2.72x BW via desc[0x16f00000]",
                recommended_pass="rewrite:l2-policy --evict-normal",
                metadata={
                    "kind": "bare_ldg_na_lu_1way_ef",
                    "count": len(bare_na_lu_idxs),
                    "energy_multiplier": na_energy_mult,
                    "hbm3e_memutil_pct": na_memutil_pct,
                    "rescued_desc_urs": sorted(rescued_desc_urs),
                },
            )
        )

    if bare_cs_idxs:
        findings.append(
            AuditFinding(
                rule_id="S103-009",
                severity="high",
                arch=ctx.arch,
                kernel=k.name,
                window=(bare_cs_idxs[0], bare_cs_idxs[-1] + 1),
                insn_indices=bare_cs_idxs,
                title="Bare LDG.E.CS HBM3e Energy Spill Cliff (2.28x pJ/B, 41.1% MemUtil)",
                detail=(
                    f"{len(bare_cs_idxs)} bare LDG.E.CS load(s) omit .ENL2 and lack an explicit "
                    "rescue desc[UR] L2 policy (URk=URZ, URk+1=0x16f00000). On B300 (RD8 Front S "
                    f"C10 / Note #028), bare LDG.E.CS spills to HBM3e ({cs_memutil_pct:.1f}% "
                    f"MemUtil, {cs_energy_mult:.2f}x dynamic energy vs L2-resident loads); attach "
                    "desc[0x16f00000] (evict-normal) for L2-reused tensors."
                ),
                estimated_impact=f"{cs_energy_mult:.2f}x HBM3e energy spill ({cs_memutil_pct:.1f}% MemUtil)",
                recommended_pass="rewrite:l2-policy --evict-normal",
                metadata={
                    "kind": "bare_ldg_cs_hbm3e_spill",
                    "count": len(bare_cs_idxs),
                    "energy_multiplier": cs_energy_mult,
                    "hbm3e_memutil_pct": cs_memutil_pct,
                    "rescued_desc_urs": sorted(rescued_desc_urs),
                },
            )
        )

    # 4. RD10 Z-B300-5A & RD11 AA-B300-10: Sub-32 B / Sub-4 B global stores (STG.E.{U8,S8,U16,S16})
    #    hit BOTH B300's 4 B word-mask L1D write-allocate bypass AND the 32 B HBM3e ECC RMW cliff!
    narrow_stg_idxs = [
        ins.idx
        for ins in k.insns
        if ins.guard != "@!PT"
        and ins.base_op.upper() == "STG"
        and any(ins.has_modifier(m) for m in ("U8", "S8", "U16", "S16"))
    ]
    if narrow_stg_idxs:
        in_loop = any(k.loop_of(i) is not None for i in narrow_stg_idxs)
        findings.append(
            AuditFinding(
                rule_id="S103-009",
                severity="high" if in_loop else "medium",
                arch=ctx.arch,
                kernel=k.name,
                window=(narrow_stg_idxs[0], narrow_stg_idxs[-1] + 1),
                insn_indices=sorted(narrow_stg_idxs),
                title="B300 Sub-32 B Global Store (4 B L1D WA Bypass & 32 B HBM3e ECC RMW Cliff)",
                detail=(
                    f"{len(narrow_stg_idxs)} narrow STG.E.{{U8,S8,U16,S16}} store(s) detected on B300. "
                    "Sub-4 B stores bypass L1D write-allocate across all 6 modes (RD11 AA-B300-10), and "
                    "uncoalesced sub-32 B writes hit B300's 32 B HBM3e ECC codeword RMW cliff (2x-33.15x "
                    "BW collapse, 20.52x pJ/B, while NVML MemUtil jumps upward 37%->45%, RD10 Z-B300-5A). "
                    "Coalesce/pack writes to >= 32 B sectors (STG.E.128/64/32)."
                ),
                estimated_impact="2x-33.15x BW collapse / 20.52x pJ/B if uncoalesced (<32 B)",
                recommended_pass=None,
                metadata={
                    "kind": "b300_narrow_stg_ecc_rmw_cliff",
                    "count": len(narrow_stg_idxs),
                    "in_loop": in_loop,
                    "ecc_rmw_cliff_bytes": int(cfg.get("ecc_rmw_cliff_bytes", 32)),
                },
            )
        )

    # 5. RD13 HH-B300-1a: B300 GATHER4 L2::256B -24.07% BW / +26.2..30.9% pJ/B cliff!
    #    (Use GATHER4_L2_64B for 32 B [-178.9 W / -22.36% pJ/B] & 64 B [3,178.8 GB/s, 237.63 pJ/B, #1 on B300!],
    #    and GATHER4_NONE/L2_128B for 128 B [6,236 GB/s] & 512 B [7,081 GB/s]!)
    g4_l256_idxs = [
        ins.idx
        for ins in k.insns
        if ins.guard != "@!PT"
        and ins.base_op.upper() == "UTMALDG"
        and ins.has_modifier("GATHER4")
        and (ins.has_modifier("LTC256B") or ins.has_modifier("L2_256B"))
    ]
    if g4_l256_idxs:
        in_loop = any(k.loop_of(i) is not None for i in g4_l256_idxs)
        findings.append(
            AuditFinding(
                rule_id="S103-009",
                severity="high" if in_loop else "medium",
                arch=ctx.arch,
                kernel=k.name,
                window=(g4_l256_idxs[0], g4_l256_idxs[-1] + 1),
                insn_indices=sorted(g4_l256_idxs),
                title="B300 TMA GATHER4 L2::256B Over-Fetch Cliff (-24.1% BW / +26-31% pJ/B)",
                detail=(
                    f"{len(g4_l256_idxs)} B300 UTMALDG.2D.GATHER4 op(s) request L2::256B promotion. "
                    "On B300 Cold-HBM3e (RD13 HH-B300-1a), L2::256B collapses <=128 B GATHER4 by -24.07% BW "
                    "& +26.24..+30.89% pJ/B. Switch to GATHER4_L2_64B for 32 B (-178.9 W / -22.36% pJ/B) & "
                    "64 B (3,178.8 GB/s, 237.63 pJ/B, #1 on B300!), or GATHER4_NONE for 128 B (6,236 GB/s) "
                    "& 512 B (7,081 GB/s); keep L2::256B strictly gated to >= 256 B dense rows."
                ),
                estimated_impact="+24.1% BW / -22..-31% pJ/B via GATHER4_L2_64B (32/64B) or NONE (128B+)",
                recommended_pass=None,
                metadata={
                    "kind": "b300_gather4_l2_256b_cliff",
                    "count": len(g4_l256_idxs),
                    "in_loop": in_loop,
                },
            )
        )

    return findings


def rule_s103_010_ex2_rcp_to_tanh(ctx: AuditContext) -> list[AuditFinding]:
    """S103-010: `MUFU.EX2 + MUFU.RCP` 2-MUFU SiLU/GELU anti-pattern -> single-op `MUFU.TANH` (#019)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("s103_010", {})
    max_window = int(cfg.get("max_ex2_to_rcp_insns", 12))

    pairs: list[dict[str, int]] = []
    offending: list[int] = []

    for blk in k.blocks:
        # Map tainted GPR -> originating MUFU.EX2 instruction index
        ex2_taint: dict[int, int] = {}
        for i in range(blk.start, blk.end):
            ins = k.insns[i]
            op = ins.base_op.upper()

            if op in _EX2_TAINT_BARRIER_OPS:
                # Reduction / barrier separates Softmax EX2 from final 1/sum RCP -> clear taint
                ex2_taint.clear()
                continue

            if op == "MUFU" and ins.has_modifier("EX2"):
                for d in ins.dst_gprs():
                    ex2_taint[d] = i
                continue

            if op == "MUFU" and ins.has_modifier("RCP"):
                matched_ex2: int | None = None
                for s in ins.src_gprs():
                    origin = ex2_taint.get(s)
                    if origin is not None and 0 < (i - origin) <= max_window:
                        matched_ex2 = origin
                        break
                if matched_ex2 is not None:
                    pairs.append({"ex2_idx": matched_ex2, "rcp_idx": i})
                    offending.extend([matched_ex2, i])
                for d in ins.dst_gprs():
                    ex2_taint.pop(d, None)
                continue

            # Propagate EX2 taint through simple FP ALU (e.g. FADD R28, R20, 1.0)
            src_origin: int | None = None
            if op in _EX2_TAINT_PROP_OPS:
                for s in ins.src_gprs():
                    origin = ex2_taint.get(s)
                    if origin is not None and (i - origin) <= max_window:
                        src_origin = origin
                        break

            for d in ins.dst_gprs():
                if src_origin is not None:
                    ex2_taint[d] = src_origin
                else:
                    ex2_taint.pop(d, None)

    if not pairs:
        return []

    idxs = sorted(set(offending))
    lp = k.loop_of(idxs[0])
    win = (lp.start, lp.end) if lp is not None else (idxs[0], idxs[-1] + 1)
    return [
        AuditFinding(
            rule_id="S103-010",
            severity="high" if len(pairs) >= 2 else "medium",
            arch=ctx.arch,
            kernel=k.name,
            window=win,
            insn_indices=idxs,
            title="2-MUFU SiLU/GELU Anti-Pattern (MUFU.EX2 + MUFU.RCP -> MUFU.TANH)",
            detail=(
                f"Detected {len(pairs)} MUFU.EX2 -> MUFU.RCP pair(s) (naive 1/(1+exp2(-c*x))). "
                "On B300, MUFU.EX2 is 31.95 op/cy while MUFU.RCP remains undoubled at 15.99 op/cy, "
                "capping EX2+RCP at 10.67 el/cy. Rewrite SiLU/GELU with single-op MUFU.TANH "
                "(tanh.approx.f32, 15.99 op/cy: SiLU(x)=fma(0.5x, tanh(0.5x), 0.5x)) for "
                "1.33-1.73x faster activation throughput (Note #019)."
            ),
            estimated_impact="1.33-1.73x activation throughput",
            recommended_pass="forge",
            metadata={
                "pair_count": len(pairs),
                "pairs": pairs[:32],
            },
        )
    ]


def rule_s103_011_redux_and_r2ur_hazard(ctx: AuditContext) -> list[AuditFinding]:
    """S103-011: B300 `R2UR` `<8c/10c/12c(Y=0)` stall hazard (ignores `W0/B0`, #020/#028) & `REDUX` vs `CREDUX` (#023)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("s103_011", {})
    r2ur_udp_floor = int(cfg.get("r2ur_udp_floor", 8))
    r2ur_vec_floor = int(cfg.get("r2ur_vec_floor", 10))
    r2ur_stage0_floor = int(cfg.get("r2ur_stage0_floor", 12))

    findings: list[AuditFinding] = []

    # 1. R2UR fixed-latency hazard across all 3 tiers (ignores W0/B0! Note #020 + RD8 Front U C11)
    r2ur_hazards, idxs = analyze_r2ur_hazards(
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
                rule_id="S103-011",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="B300 R2UR <8c/10c/12c(Y=0) Fixed-Latency Hazard (Ignores W0/B0 Scoreboard)",
                detail=(
                    f"{len(r2ur_hazards)} R2UR -> consumer edge(s) violate Blackwell's fixed-latency "
                    f"R2UR floor ({r2ur_udp_floor}c UDP / {r2ur_vec_floor}c Vector / "
                    f"{r2ur_stage0_floor}c with Y=0 for Tier-3 Stage-0 LDCU/LDS/LDG desc[UR]/"
                    f"ARRIVES/UTCHMMA; stage0={stage0_cnt}, {sb_cnt} site(s) set W-barrier expecting "
                    "interlock). Hardware scoreboards W0/B0 DO NOT interlock R2UR on B300/SM120, "
                    "and Y=1 fails all stalls on Stage-0 consumers (Notes #020, #028)."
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

    # 2. Legacy REDUX.{MAX,MIN} on B300 -> should be fast CREDUX.{MAX,MIN}.S32 (0x2cc, 17.98 cy)
    redux_maxmin = [
        ins.idx
        for ins in k.insns
        if ins.base_op.upper() == "REDUX"
        and (ins.has_modifier("MAX") or ins.has_modifier("MIN"))
    ]
    if redux_maxmin:
        findings.append(
            AuditFinding(
                rule_id="S103-011",
                severity="high",
                arch=ctx.arch,
                kernel=k.name,
                window=(redux_maxmin[0], redux_maxmin[-1] + 1),
                insn_indices=redux_maxmin,
                title="Legacy REDUX.{MAX,MIN} Used Instead of Fast B300 CREDUX",
                detail=(
                    f"{len(redux_maxmin)} legacy REDUX.{{MAX,MIN}} op(s) (0x3c4, 44.20 cy / "
                    "1/8 rate, Q_hw=4) detected on B300. Use fast CREDUX.{MAX,MIN}.S32 (0x2cc, "
                    "exact 8c UR / 10c R, 0.491 wops/cy, zero Q_hw=4 knee, 8.13x pJ_dyn / "
                    "6.66x pJ_tot vs SHFL5, Note #023, RD10 Y-B300-3a)."
                ),
                estimated_impact="3.05x integer warp max/min speedup",
                recommended_pass="forge",
                metadata={
                    "kind": "redux_max_min_use_credux",
                    "count": len(redux_maxmin),
                },
            )
        )

    # 3. REDUX.SUM.S32 stranded on slow 0x3c4 (44.10 cy) vs fast CREDUX.MAX.S32 (17.98 cy, Note #023)
    redux_sum = [
        ins.idx
        for ins in k.insns
        if ins.base_op.upper() == "REDUX" and ins.has_modifier("SUM")
    ]
    if redux_sum:
        in_loop = any(k.loop_of(i) is not None for i in redux_sum)
        findings.append(
            AuditFinding(
                rule_id="S103-011",
                severity="medium" if in_loop else "low",
                arch=ctx.arch,
                kernel=k.name,
                window=(redux_sum[0], redux_sum[-1] + 1),
                insn_indices=redux_sum,
                title="B300 REDUX.SUM Stranded on Slow Legacy 0x3c4 Path (44.1 cy)",
                detail=(
                    f"{len(redux_sum)} REDUX.SUM op(s) execute on legacy 0x3c4 (44.20 cy, "
                    "1/8 rate, Q_hw=4, 8.39x pJ_dyn vs SHFL5) on B300 — unlike CREDUX.{MAX,MIN}.S32 "
                    "(0x2cc, exact 8c UR / 10c R, 0.491 wops/cy, zero Q_hw=4 knee). Prefer CREDUX "
                    "where max/min reductions suffice, or keep REDUX.SUM off the inner critical path "
                    "(Note #023, RD10 Y-B300-3a)."
                ),
                estimated_impact="2.45x higher latency / 3.05x lower TP vs CREDUX.MAX.S32",
                recommended_pass=None,
                metadata={
                    "kind": "redux_sum_legacy_latency",
                    "count": len(redux_sum),
                    "in_loop": in_loop,
                },
            )
        )

    return findings


_STTM_PHASE_BOUNDARY_OPS = frozenset({
    "UTCHMMA", "UTCQMMA", "UTCOMMA", "LDTM", "UTCBAR", "UTCCP",
})


def _is_sttm_release_sync(ins: SassInsn) -> tuple[bool, bool]:
    """Return ``(is_syncs_arrive, is_bar_sync)`` for thread-sync release ops."""
    op = ins.base_op.upper()
    if op == "SYNCS" and ins.has_modifier("ARRIVE"):
        return True, False
    if op == "BAR" and (not ins.modifiers or ins.has_modifier("SYNC")):
        return False, True
    return False, False


def rule_s103_012_sttm_hoisted_sync(ctx: AuditContext) -> list[AuditFinding]:
    """S103-012: `SYNCS.ARRIVE` / `BAR.SYNC` Hoisted Above Trailing `STTM` Stores (`ptxas 13.3`, #025)."""
    k = ctx.kernel
    if not k.insns:
        return []

    if not any(ins.base_op.upper() == "STTM" for ins in k.insns):
        return []

    cfg = ctx.laws.get("s103_012", {})
    max_window = int(cfg.get("sttm_hoist_max_window", 16))

    sites: list[dict[str, Any]] = []
    offending: list[int] = []

    blk_ranges = (
        [(blk.start, blk.end, blk.succ) for blk in k.blocks]
        if k.blocks
        else [(0, len(k.insns), ())]
    )

    for b_start, b_end, b_succ in blk_ranges:
        sttm_before: list[int] = []
        for i in range(b_start, b_end):
            ins = k.insns[i]
            if ins.guard == "@!PT":
                continue
            op = ins.base_op.upper()

            if op == "STTM":
                sttm_before.append(i)
                continue

            if (
                op in _STTM_PHASE_BOUNDARY_OPS
                or (op == "FENCE" and ins.has_modifier("T"))
                or (op == "SYNCS" and not ins.has_modifier("ARRIVE"))
            ):
                sttm_before.clear()
                continue

            is_syncs_arrive, is_bar_sync = _is_sttm_release_sync(ins)
            if not (is_syncs_arrive or is_bar_sync):
                continue

            trailing_sttms: list[int] = []
            closed_by_later_sync = False
            hit_exit = False
            for j in range(i + 1, min(b_end, i + 1 + max_window)):
                nj = k.insns[j]
                if nj.guard == "@!PT":
                    continue
                op_j = nj.base_op.upper()
                if op_j == "STTM":
                    trailing_sttms.append(j)
                elif (
                    op_j in _STTM_PHASE_BOUNDARY_OPS
                    or (op_j == "FENCE" and nj.has_modifier("T"))
                    or (op_j == "SYNCS" and not nj.has_modifier("ARRIVE"))
                ):
                    break
                elif op_j in ("EXIT", "RET"):
                    hit_exit = True
                    break
                else:
                    later_arr, later_bar = _is_sttm_release_sync(nj)
                    if later_arr or later_bar:
                        if trailing_sttms:
                            closed_by_later_sync = True
                        break

            is_hoist_bug = False
            if trailing_sttms and not closed_by_later_sync:
                if is_syncs_arrive:
                    is_hoist_bug = True
                elif is_bar_sync and (bool(sttm_before) or (hit_exit and not b_succ)):
                    is_hoist_bug = True

            if is_hoist_bug:
                sites.append({
                    "sync_idx": i,
                    "sync_op": ins.opcode_full,
                    "sttm_before_indices": list(sttm_before),
                    "trailing_sttm_indices": list(trailing_sttms),
                })
                offending.append(i)
                offending.extend(sttm_before[-2:])
                offending.extend(trailing_sttms)

            sttm_before.clear()

    if not sites:
        return []

    idxs = sorted(set(offending))
    sync_ops = sorted({str(s["sync_op"]) for s in sites})[:4]
    total_trailing = sum(len(s["trailing_sttm_indices"]) for s in sites)
    return [
        AuditFinding(
            rule_id="S103-012",
            severity="critical",
            arch=ctx.arch,
            kernel=k.name,
            window=(idxs[0], idxs[-1] + 1),
            insn_indices=idxs,
            title="ptxas 13.3 Hoisted SYNCS.ARRIVE / BAR.SYNC Above Trailing STTM",
            detail=(
                f"{len(sites)} thread-sync release(s) ({', '.join(sync_ops)}) are scheduled "
                f"ABOVE {total_trailing} trailing STTM store(s) in the same sync window. "
                "Omitting `tcgen05.fence::before_thread_sync` (which lowers to a 1c NOP) "
                "lets ptxas 13.3 hoist SYNCS.ARRIVE/BAR.SYNC above trailing STTM stores, "
                "releasing consumer warps before TMEM writes issue; emit "
                "`tcgen05.fence::before_thread_sync` with a `\"memory\"` clobber (Note #025)."
            ),
            estimated_impact="Correctness / cross-warp TMEM race condition",
            recommended_pass=None,
            metadata={
                "kind": "sttm_hoisted_syncs_arrive",
                "site_count": len(sites),
                "trailing_sttm_count": total_trailing,
                "sites": sites[:32],
            },
        )
    ]


_TCGEN05_UR_UP_CONSUMER_OPS = frozenset({
    "UTCQMMA", "UTCHMMA", "UTCOMMA", "UTCMMA", "UTCIMMA", "UTCBAR",
})
_TCGEN05_UDP_ALU_OPS = frozenset({
    "UIADD3", "ULOP3", "ULEA", "UIMAD", "USHF", "USEL", "UPRMT",
    "UIMNMX", "USGXT", "UFLO", "UPOPC", "UBREV", "UIADD", "UVIADD",
    "UVIMNMX", "UFFMA", "UFMUL", "UFADD", "UFSEL", "UF2FP", "UFMNMX",
})
_TCGEN05_UP_PRODUCER_OPS = frozenset({
    "UISETP", "UFSETP", "UPLOP3", "VOTEU", "UIADD3", "UIMAD", "ULOP3", "ULEA", "R2UP",
})
_TCGEN05_BARRIER_STOP_OPS = frozenset({
    "BAR", "BSYNC", "WARPSYNC", "CALL", "RET", "EXIT", "TRAP",
})
_GDESC_UR_RE = re.compile(r"gdesc\[\s*UR(\d+)\s*\]", re.IGNORECASE)
_TMEM_UR_RE = re.compile(r"tmem\[\s*UR(\d+)\s*\]", re.IGNORECASE)
_IDESC_UR_RE = re.compile(r"idesc\[\s*UR(\d+)\s*\]", re.IGNORECASE)
_ANY_UR_RE = re.compile(r"\bUR(\d+)\b")
_ANY_UP_RE = re.compile(r"\bUP([0-6])\b")
_LEADING_UP_RE = re.compile(r"^!?UP([0-6])\b")


def _producer_dst_upreds(ins: SassInsn) -> tuple[int, ...]:
    """Return uniform predicate (``UP0..UP6``) destination indices written by ``ins``."""
    if not ins.operands:
        return ()
    op = ins.base_op.upper()
    if op in ("UISETP", "UFSETP", "UPLOP3", "VOTEU", "R2UP"):
        cand_ops = ins.operands[:2]
    elif op in ("ULOP3", "UIMNMX"):
        cand_ops = ins.operands[:1]
    elif op in ("UIADD3", "UIMAD", "ULEA"):
        cand_ops = ins.operands[1:3]
    else:
        return ()
    out: list[int] = []
    for tok in cand_ops:
        m = _LEADING_UP_RE.match(tok.strip())
        if m:
            p = int(m.group(1))
            if p not in out:
                out.append(p)
    return tuple(out)


def _tcgen05_consumer_reads(ins: SassInsn) -> list[tuple[str, int, str]]:
    """Extract ``(reg_kind, reg_num, tier)`` reads for a ``tcgen05`` consumer.

    Covers BOTH ``ins.guard`` (``@UPx`` / ``@!UPx`` -> tier ``"guard"``, 10c) AND
    ``ins.operands`` (``gdesc[UR_k]`` expanded to ``{k, k+1}`` -> tier ``"gdesc"``,
    ``tmem[UR_k]`` -> tier ``"tmem"`` with 7-op block-scale index-5 pair expansion,
    ``idesc[UR_k]``/bare ``UR_k`` -> tier ``"tmem"``, and ``UPx`` -> tier ``"acc"``, 9c).
    """
    reads: dict[tuple[str, int], str] = {}

    # 1. Predicate guard (@UPx / @!UPx -> highest priority "guard" tier = 10c)
    gp = ins.guard_pred()
    if gp is not None:
        pname, _neg = gp
        pu = pname.upper()
        if pu.startswith("UP") and pu != "UPT" and pu[2:].isdigit():
            pnum = int(pu[2:])
            if 0 <= pnum <= 6:
                reads[("UP", pnum)] = "guard"

    # 2. Explicit operand reads
    is_block_scaled_7op = len(ins.operands) >= 7
    for op_idx, operand in enumerate(ins.operands):
        for m in _GDESC_UR_RE.finditer(operand):
            u = int(m.group(1))
            if u < 255:
                reads[("UR", u)] = "gdesc"
            if u + 1 < 255:
                reads[("UR", u + 1)] = "gdesc"

        for m in _TMEM_UR_RE.finditer(operand):
            u = int(m.group(1))
            if u < 255 and ("UR", u) not in reads:
                reads[("UR", u)] = "tmem"
            # Block-scaled 7-operand UTC*MMA (e.g. UTCOMMA.4X) operand index 5 is paired tmem[UR_k:UR_{k+1}]
            if is_block_scaled_7op and op_idx == 5 and u + 1 < 255 and ("UR", u + 1) not in reads:
                reads[("UR", u + 1)] = "tmem"

        for m in _IDESC_UR_RE.finditer(operand):
            u = int(m.group(1))
            if u < 255 and ("UR", u) not in reads:
                reads[("UR", u)] = "tmem"

        for m in _ANY_UR_RE.finditer(operand):
            u = int(m.group(1))
            if u < 255 and ("UR", u) not in reads:
                reads[("UR", u)] = "tmem"

        for m in _ANY_UP_RE.finditer(operand):
            pnum = int(m.group(1))
            if ("UP", pnum) not in reads:
                reads[("UP", pnum)] = "acc"

    return [(rk, rn, tier) for (rk, rn), tier in reads.items()]


def rule_s103_013_tcgen05_ur_up_latency(ctx: AuditContext) -> list[AuditFinding]:
    """S103-013: B300 `sm_103a` `tcgen05` (`UTC*MMA`/`UTCBAR`) 5-tier UR/UP latency floor & strict `Y=0` at `S>=12` (RD9 RedTeam-V)."""
    k = ctx.kernel
    if not k.insns:
        return []

    if not any(ins.base_op.upper() in _TCGEN05_UR_UP_CONSUMER_OPS for ins in k.insns):
        return []

    cfg = ctx.laws.get("s103_013", {})
    umov_tmem_floor = int(cfg.get("umov_to_tmem_floor", 1))
    umov_gdesc_floor = int(cfg.get("umov_to_gdesc_floor", 2))
    udp_alu_floor = int(cfg.get("udp_alu_to_gdesc_floor", 8))
    uisetp_acc_floor = int(cfg.get("uisetp_to_acc_floor", 9))
    uisetp_guard_floor = int(cfg.get("uisetp_to_guard_floor", 10))
    y0_stall_min = int(cfg.get("y0_required_stall_min", 12))

    blk_ranges = (
        [(blk.start, blk.end) for blk in k.blocks]
        if k.blocks
        else [(0, len(k.insns))]
    )

    hazards: list[dict[str, Any]] = []
    offending: set[int] = set()

    for b_start, b_end in blk_ranges:
        for i in range(b_start, b_end):
            cons = k.insns[i]
            if cons.guard == "@!PT" or cons.base_op.upper() not in _TCGEN05_UR_UP_CONSUMER_OPS:
                continue

            reads = _tcgen05_consumer_reads(cons)
            if not reads:
                continue

            for reg_kind, reg_num, cons_tier in reads:
                stall_sum = 0
                any_y1_s12 = False
                y1_s12_idxs: list[int] = []
                had_s01_y0 = False

                for p in range(i - 1, b_start - 1, -1):
                    prev = k.insns[p]
                    if prev.ctrl is not None:
                        st = prev.ctrl.stall
                        stall_sum += st
                        if st >= y0_stall_min and prev.ctrl.yield_flag:
                            any_y1_s12 = True
                            y1_s12_idxs.append(p)
                        if st == 1 and not prev.ctrl.yield_flag:
                            had_s01_y0 = True
                    else:
                        stall_sum += 1

                    if prev.guard == "@!PT":
                        if stall_sum >= y0_stall_min and not any_y1_s12:
                            break
                        continue

                    pop = prev.base_op.upper()
                    if pop in _TCGEN05_BARRIER_STOP_OPS:
                        break

                    if reg_kind == "UR":
                        writes_reg = reg_num in prev.dst_ugprs()
                    else:
                        writes_reg = reg_num in _producer_dst_upreds(prev)

                    if not writes_reg:
                        if stall_sum >= y0_stall_min and not any_y1_s12:
                            break
                        continue

                    gp = prev.guard_pred()
                    is_uncond = gp is None or gp[0] in ("PT", "UPT")

                    if prev.ctrl is None:
                        if is_uncond:
                            break
                        continue

                    tier_name: str | None = None
                    req_cycles = 0
                    violated = False

                    if reg_kind == "UR":
                        if pop == "UMOV":
                            if cons_tier == "tmem":
                                tier_name = "umov_to_tmem"
                                req_cycles = umov_tmem_floor
                                violated = (stall_sum < req_cycles) or any_y1_s12
                            else:
                                tier_name = "umov_to_gdesc"
                                req_cycles = umov_gdesc_floor
                                # Blackwell [Y=0, S01] executes as 2c and passes; [Y=1, S01] fails 444/444
                                s01_y0_pass = (
                                    req_cycles == 2
                                    and stall_sum == 1
                                    and had_s01_y0
                                    and not any_y1_s12
                                )
                                violated = ((stall_sum < req_cycles) and not s01_y0_pass) or any_y1_s12
                        elif pop in _TCGEN05_UDP_ALU_OPS:
                            tier_name = "udp_alu_to_gdesc" if cons_tier == "gdesc" else "udp_alu_to_tmem"
                            req_cycles = udp_alu_floor
                            violated = (stall_sum < req_cycles) or any_y1_s12
                    else:
                        if pop in _TCGEN05_UP_PRODUCER_OPS:
                            if cons_tier == "guard":
                                tier_name = "uisetp_to_guard"
                                req_cycles = uisetp_guard_floor
                            else:
                                tier_name = "uisetp_to_acc"
                                req_cycles = uisetp_acc_floor
                            violated = (stall_sum < req_cycles) or any_y1_s12

                    if tier_name is not None and violated:
                        hazards.append({
                            "producer_idx": p,
                            "consumer_idx": i,
                            "producer_op": prev.opcode_full,
                            "consumer_op": cons.opcode_full,
                            "reg": f"{reg_kind}{reg_num}",
                            "consumer_tier": cons_tier,
                            "tier": tier_name,
                            "have_cycles": stall_sum,
                            "required_cycles": req_cycles,
                            "y1_stall_ge12": any_y1_s12,
                            "y1_stall_ge12_indices": list(reversed(y1_s12_idxs)),
                        })
                        offending.add(p)
                        offending.add(i)
                        offending.update(y1_s12_idxs)

                    if is_uncond:
                        break
                    if stall_sum >= y0_stall_min and not any_y1_s12:
                        break

    if not hazards:
        return []

    idxs = sorted(offending)
    tiers_hit = sorted({str(h["tier"]) for h in hazards})
    sample = hazards[0]
    y1_cnt = sum(1 for h in hazards if h["y1_stall_ge12"])
    return [
        AuditFinding(
            rule_id="S103-013",
            severity="critical",
            arch=ctx.arch,
            kernel=k.name,
            window=(idxs[0], idxs[-1] + 1),
            insn_indices=idxs,
            title="B300 tcgen05 UR/UP Latency Floor Violation (5-Tier 1/2/8/9/10c & Y=0 at S>=12)",
            detail=(
                f"{len(hazards)} tcgen05 UR/UP producer->consumer edge(s) violate B300 sm_103a's "
                f"5-tier silicon floor (tiers={','.join(tiers_hit)}; e.g. insn {sample['producer_idx']} "
                f"{sample['producer_op']} -> insn {sample['consumer_idx']} {sample['consumer_op']} "
                f"on {sample['reg']} [{sample['tier']}]: have={sample['have_cycles']}c, "
                f"required>={sample['required_cycles']}c, y1_stall_ge12={sample['y1_stall_ge12']}; "
                f"total Y=1 S>={y0_stall_min} violations={y1_cnt}). Certified RedTeam-V B300 cliffs "
                f"across UTCQMMA/UTCHMMA/UTCOMMA (+ .SP): UMOV->tmem={umov_tmem_floor}c, "
                f"UMOV->gdesc{{k,k+1}}={umov_gdesc_floor}c (S01:- or S02:Y), "
                f"UIADD3/ULOP3/ULEA->gdesc={udp_alu_floor}c, UISETP->acc(UPx)={uisetp_acc_floor}c, "
                f"UISETP->@UPx guard={uisetp_guard_floor}c, with strict Y=0 for all S>={y0_stall_min} "
                "(RD9 RedTeam-V)."
            ),
            estimated_impact="Correctness / silent tcgen05 MMA corruption (up to 444/444 CTAs)",
            recommended_pass="tune",
            metadata={
                "kind": "tcgen05_ur_up_latency",
                "hazard_count": len(hazards),
                "tiers_hit": tiers_hit,
                "y1_stall_ge12_count": y1_cnt,
                "hazards": hazards[:32],
            },
        )
    ]


_SM103A_SM120_CONSUMER_UFPU_OPS = frozenset({
    "UFADD", "UFMUL", "UFFMA", "UFHADD", "UFHFMA",
    "UFSEL", "UFSETP", "UFMNMX", "UFSET", "UFRND",
    "UF2I", "UF2IP", "UI2F", "UI2FP",
    "UVIADD", "UVIMNMX", "MOV64IUR",
})
_SM103A_NON_EX2_MUFU_MODS = frozenset({
    "COS", "SIN", "LG2", "RCP", "RSQ", "SQRT", "TANH",
})
_SM103A_UF2FP_NON_F16_MODS = frozenset({
    "BF16", "E4M3", "E5M2", "E3M2", "E2M3", "E2M1", "TF32",
})
_SM103A_CVT_FPX_MODS = frozenset({"E4M3", "E5M2", "E3M2", "E2M3", "E2M1"})
_SM103A_2CTA_MMA_OPS = frozenset({
    "UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCMMA", "UTCIMMA", "UTCDMMA",
})
_SM103A_SMEM_WRITE_OPS = frozenset({"STS", "STSM", "UTMALDG", "UMEMSETS"})


def _is_syncs_wait(ins: SassInsn) -> bool:
    """True for non-ARRIVE mbarrier wait `SYNCS` ops (`SYNCS.PHASECHK`, `SYNCS.WAIT`, `SYNCS.TRYWAIT`, etc.)."""
    if ins.base_op.upper() != "SYNCS":
        return False
    return not (ins.has_modifier("ARRIVE") and not ins.has_modifier("PHASECHK") and not ins.has_modifier("TRYWAIT"))


def _is_2cta_multicast_utcbar(ins: SassInsn) -> bool:
    if ins.base_op.upper() != "UTCBAR":
        return False
    if ins.has_modifier("2CTA") or ins.has_modifier("MULTICAST") or ins.has_modifier("CLUSTER"):
        return True
    return any("multicast" in op.lower() or "2cta" in op.lower() for op in ins.operands)


def _is_smem_write_2cta(ins: SassInsn) -> bool:
    op = ins.base_op.upper()
    if op in _SM103A_SMEM_WRITE_OPS:
        return True
    if op == "UBLKCP" and ".S.G" in ins.opcode_full.upper():
        return True
    return False


def rule_s103_014_utccp_ldtm_raw(ctx: AuditContext) -> list[AuditFinding]:
    """S103-014: P0 B300 `UTCCP -> LDTM` RAW Hazard Without `UTCBAR` + `SYNCS` Wait (RD10 X-B300-X9: 200/200 corrupt)."""
    k = ctx.kernel
    if not k.insns:
        return []

    has_utccp = any(ins.base_op.upper() == "UTCCP" and ins.guard != "@!PT" for ins in k.insns)
    has_ldtm = any(ins.base_op.upper() == "LDTM" and ins.guard != "@!PT" for ins in k.insns)
    if not (has_utccp and has_ldtm):
        return []

    # 2-bit forward CFG state: bit0 = un-committed UTCCP (no UTCBAR); bit1 = UTCBAR issued, awaiting SYNCS wait
    sites: list[dict[str, Any]] = []
    offending: set[int] = set()

    if k.blocks:
        num_b = len(k.blocks)
        st_in = [0] * num_b
        st_out = [0] * num_b
        src_in: list[int | None] = [None] * num_b
        src_out: list[int | None] = [None] * num_b

        changed = True
        while changed:
            changed = False
            for blk in k.blocks:
                b = blk.id
                st = st_in[b]
                s_idx = src_in[b]
                for i in range(blk.start, blk.end):
                    ins = k.insns[i]
                    if ins.guard == "@!PT":
                        continue
                    op = ins.base_op.upper()
                    if op == "UTCCP":
                        st |= 1
                        s_idx = i
                    elif op == "UTCBAR":
                        if st & 1:
                            st = (st & ~1) | 2
                    elif _is_syncs_wait(ins):
                        st &= ~2
                        if st == 0:
                            s_idx = None
                if st != st_out[b] or (src_out[b] is None and s_idx is not None):
                    st_out[b] = st
                    if s_idx is not None:
                        src_out[b] = s_idx
                    changed = True
                if st:
                    for succ in blk.succ:
                        if 0 <= succ < num_b:
                            if (st_in[succ] | st) != st_in[succ]:
                                st_in[succ] |= st
                                changed = True
                            if src_in[succ] is None and src_out[b] is not None:
                                src_in[succ] = src_out[b]
                                changed = True

        for blk in k.blocks:
            b = blk.id
            st = st_in[b]
            s_idx = src_in[b]
            for i in range(blk.start, blk.end):
                ins = k.insns[i]
                if ins.guard == "@!PT":
                    continue
                op = ins.base_op.upper()
                if op == "UTCCP":
                    st |= 1
                    s_idx = i
                elif op == "UTCBAR":
                    if st & 1:
                        st = (st & ~1) | 2
                elif _is_syncs_wait(ins):
                    st &= ~2
                    if st == 0:
                        s_idx = None
                elif op == "LDTM" and st:
                    reason = "missing_utcbar" if (st & 1) else "missing_syncs_wait_after_utcbar"
                    sites.append({
                        "utccp_idx": s_idx,
                        "ldtm_idx": i,
                        "ldtm_op": ins.opcode_full,
                        "reason": reason,
                    })
                    if s_idx is not None:
                        offending.add(s_idx)
                    offending.add(i)
    else:
        st = 0
        s_idx = None
        for ins in k.insns:
            if ins.guard == "@!PT":
                continue
            op = ins.base_op.upper()
            if op == "UTCCP":
                st |= 1
                s_idx = ins.idx
            elif op == "UTCBAR":
                if st & 1:
                    st = (st & ~1) | 2
            elif _is_syncs_wait(ins):
                st &= ~2
                if st == 0:
                    s_idx = None
            elif op == "LDTM" and st:
                reason = "missing_utcbar" if (st & 1) else "missing_syncs_wait_after_utcbar"
                sites.append({
                    "utccp_idx": s_idx,
                    "ldtm_idx": ins.idx,
                    "ldtm_op": ins.opcode_full,
                    "reason": reason,
                })
                if s_idx is not None:
                    offending.add(s_idx)
                offending.add(ins.idx)

    if not sites:
        return []

    idxs = sorted(offending)
    return [
        AuditFinding(
            rule_id="S103-014",
            severity="critical",
            arch=ctx.arch,
            kernel=k.name,
            window=(idxs[0], idxs[-1] + 1),
            insn_indices=idxs,
            title="P0 B300 UTCCP -> LDTM RAW Hazard Missing UTCBAR + SYNCS Wait",
            detail=(
                f"{len(sites)} LDTM readback(s) are reachable from UTCCP without an intervening "
                f"UTCBAR (tcgen05.commit) + SYNCS mbarrier wait ({sites[0]['reason']} at insn "
                f"{sites[0]['ldtm_idx']}). On B300 (RD10 X-B300-X9), BAR.SYNC / __syncthreads() "
                "alone produces 200/200 silent TMEM RAW corruption; emit tcgen05.commit (UTCBAR) "
                "+ mbarrier wait (SYNCS) before LDTM."
            ),
            estimated_impact="Correctness / 200/200 silent TMEM RAW corruption",
            recommended_pass=None,
            metadata={
                "kind": "utccp_ldtm_raw",
                "hazard_count": len(sites),
                "sites": sites[:32],
            },
        )
    ]


def rule_s103_015_2cta_sb_war_and_alloc(ctx: AuditContext) -> list[AuditFinding]:
    """S103-015: P0 B300 `cta_group::2` `sB` WAR Heisenbug & Multi-Warp `UTCATOMSWS.2CTA` Trap 719 (RD10 X6/X10)."""
    k = ctx.kernel
    if not k.insns:
        return []

    findings: list[AuditFinding] = []

    # (a) cta_group::2 sB WAR: UTC*MMA.2CTA -> SMEM write (including loop back-edge!) without multicast UTCBAR + SYNCS
    has_2cta_mma = any(
        ins.guard != "@!PT"
        and ins.base_op.upper() in _SM103A_2CTA_MMA_OPS
        and ins.has_modifier("2CTA")
        for ins in k.insns
    )
    if has_2cta_mma:
        war_sites: list[dict[str, Any]] = []
        war_offending: set[int] = set()
        if k.blocks:
            num_b = len(k.blocks)
            st_in = [0] * num_b
            st_out = [0] * num_b
            src_in: list[int | None] = [None] * num_b
            src_out: list[int | None] = [None] * num_b
            changed = True
            while changed:
                changed = False
                for blk in k.blocks:
                    b = blk.id
                    st = st_in[b]
                    s_idx = src_in[b]
                    for i in range(blk.start, blk.end):
                        ins = k.insns[i]
                        if ins.guard == "@!PT":
                            continue
                        op = ins.base_op.upper()
                        if op in _SM103A_2CTA_MMA_OPS and ins.has_modifier("2CTA"):
                            st |= 1
                            s_idx = i
                        elif _is_2cta_multicast_utcbar(ins):
                            if st & 1:
                                st = (st & ~1) | 2
                        elif _is_syncs_wait(ins):
                            st &= ~2
                            if st == 0:
                                s_idx = None
                    if st != st_out[b] or (src_out[b] is None and s_idx is not None):
                        st_out[b] = st
                        if s_idx is not None:
                            src_out[b] = s_idx
                        changed = True
                    if st:
                        for succ in blk.succ:
                            if 0 <= succ < num_b:
                                if (st_in[succ] | st) != st_in[succ]:
                                    st_in[succ] |= st
                                    changed = True
                                if src_in[succ] is None and src_out[b] is not None:
                                    src_in[succ] = src_out[b]
                                    changed = True

            for blk in k.blocks:
                b = blk.id
                st = st_in[b]
                s_idx = src_in[b]
                for i in range(blk.start, blk.end):
                    ins = k.insns[i]
                    if ins.guard == "@!PT":
                        continue
                    op = ins.base_op.upper()
                    if op in _SM103A_2CTA_MMA_OPS and ins.has_modifier("2CTA"):
                        st |= 1
                        s_idx = i
                    elif _is_2cta_multicast_utcbar(ins):
                        if st & 1:
                            st = (st & ~1) | 2
                    elif _is_syncs_wait(ins):
                        st &= ~2
                        if st == 0:
                            s_idx = None
                    elif _is_smem_write_2cta(ins) and st:
                        reason = (
                            "missing_multicast_utcbar_2cta"
                            if (st & 1)
                            else "missing_syncs_wait_after_utcbar_2cta"
                        )
                        war_sites.append({
                            "mma_idx": s_idx,
                            "smem_write_idx": i,
                            "smem_write_op": ins.opcode_full,
                            "reason": reason,
                        })
                        if s_idx is not None:
                            war_offending.add(s_idx)
                        war_offending.add(i)
        else:
            st = 0
            s_idx = None
            for ins in k.insns:
                if ins.guard == "@!PT":
                    continue
                op = ins.base_op.upper()
                if op in _SM103A_2CTA_MMA_OPS and ins.has_modifier("2CTA"):
                    st |= 1
                    s_idx = ins.idx
                elif _is_2cta_multicast_utcbar(ins):
                    if st & 1:
                        st = (st & ~1) | 2
                elif _is_syncs_wait(ins):
                    st &= ~2
                    if st == 0:
                        s_idx = None
                elif _is_smem_write_2cta(ins) and st:
                    reason = (
                        "missing_multicast_utcbar_2cta"
                        if (st & 1)
                        else "missing_syncs_wait_after_utcbar_2cta"
                    )
                    war_sites.append({
                        "mma_idx": s_idx,
                        "smem_write_idx": ins.idx,
                        "smem_write_op": ins.opcode_full,
                        "reason": reason,
                    })
                    if s_idx is not None:
                        war_offending.add(s_idx)
                    war_offending.add(ins.idx)

        if war_sites:
            idxs = sorted(war_offending)
            findings.append(
                AuditFinding(
                    rule_id="S103-015",
                    severity="critical",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=(idxs[0], idxs[-1] + 1),
                    insn_indices=idxs,
                    title="P0 B300 cta_group::2 Follower sB WAR Heisenbug (Missing Multicast UTCBAR.2CTA)",
                    detail=(
                        f"{len(war_sites)} SMEM write(s) overwrite CTA-pair SMEM reachable from "
                        f"UTC*MMA.2CTA without a multicast UTCBAR.2CTA + SYNCS wait ({war_sites[0]['reason']} "
                        f"at insn {war_sites[0]['smem_write_idx']}). On B300 (RD10 X-B300-X6), this "
                        "causes 200/200 silent Follower sB zeroing on bare metal while showing 0/200 "
                        "errors under compute-sanitizer --tool memcheck! Emit "
                        "`tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64` "
                        "(UTCBAR.2CTA) + SYNCS wait before refilling sB."
                    ),
                    estimated_impact="Correctness / 200/200 silent Follower sB zeroing (invisible to memcheck)",
                    recommended_pass=None,
                    metadata={
                        "kind": "2cta_sb_war",
                        "hazard_count": len(war_sites),
                        "sites": war_sites[:32],
                    },
                )
            )

    # (b) Multi-warp UTCATOMSWS.2CTA without single-warp election / warp-0 guard -> Trap 719!
    unguarded_alloc_idxs: list[int] = []
    blk_by_id = {blk.id: blk for blk in k.blocks}
    for ins in k.insns:
        if ins.guard == "@!PT":
            continue
        if ins.base_op.upper() != "UTCATOMSWS" or not ins.has_modifier("2CTA"):
            continue
        gp = ins.guard_pred()
        if gp is not None and gp[0] not in ("PT", "UPT"):
            continue
        # Check whether ins resides in a non-entry block dominated by an ELECT / warp-0 branch
        blk = k.block_of(ins.idx)
        guarded_by_cfg = False
        if blk is not None and blk.id > 0 and blk.pred:
            for pid in blk.pred:
                pblk = blk_by_id.get(pid)
                if pblk is None or pblk.end <= pblk.start:
                    continue
                term = k.insns[pblk.end - 1]
                if term.base_op.upper() == "BRA" and term.is_conditional_branch():
                    has_warp_check = any(
                        k.insns[j].base_op.upper() == "ELECT"
                        or any(
                            sr in op.upper()
                            for op in k.insns[j].operands
                            for sr in ("SR_WARPID", "SR_TID", "WARP")
                        )
                        or (term.guard_pred() is not None and term.guard_pred()[0].startswith("UP"))
                        for j in range(pblk.start, pblk.end)
                    )
                    if has_warp_check:
                        guarded_by_cfg = True
                        break
        if not guarded_by_cfg:
            unguarded_alloc_idxs.append(ins.idx)

    if unguarded_alloc_idxs:
        findings.append(
            AuditFinding(
                rule_id="S103-015",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(unguarded_alloc_idxs[0], unguarded_alloc_idxs[-1] + 1),
                insn_indices=unguarded_alloc_idxs,
                title="P0 B300 Unguarded Multi-Warp UTCATOMSWS.2CTA Allocation (Trap 719)",
                detail=(
                    f"{len(unguarded_alloc_idxs)} UTCATOMSWS.2CTA instruction(s) lack a single-warp "
                    "election / warp-0 predicate guard (@UPx from ELECT or warp-0 check). Executing "
                    "2CTA TMEM allocation across multiple warps unconditionally traps with "
                    "CUDA_ERROR_LAUNCH_FAILED (719, RD10 X-B300-X10)."
                ),
                estimated_impact="Fatal Trap 719 (CUDA_ERROR_LAUNCH_FAILED)",
                recommended_pass=None,
                metadata={
                    "kind": "2cta_multiwarp_alloc_trap719",
                    "count": len(unguarded_alloc_idxs),
                },
            )
        )

    # (c) RD13 II-1/II-2: Real tcgen05 kernel (UTCATOMSWS + UTC*MMA) missing relinquish_alloc_permit
    #     (UVIRTCOUNT.DEALLOC.SMPOOL 0x80) caps residency at 1 CTA/SM instead of 2-4 CTAs/SM!
    alloc_idxs = [
        ins.idx for ins in k.insns if ins.guard != "@!PT" and ins.base_op.upper() == "UTCATOMSWS"
    ]
    has_tcgen05_mma = any(
        ins.guard != "@!PT" and ins.base_op.upper() in _SM103A_2CTA_MMA_OPS for ins in k.insns
    )
    has_relinquish = any(
        ins.guard != "@!PT" and ins.base_op.upper() == "UVIRTCOUNT" for ins in k.insns
    )
    if alloc_idxs and has_tcgen05_mma and not has_relinquish:
        findings.append(
            AuditFinding(
                rule_id="S103-015",
                severity="medium",
                arch=ctx.arch,
                kernel=k.name,
                window=(alloc_idxs[0], alloc_idxs[-1] + 1),
                insn_indices=alloc_idxs,
                title="B300 tcgen05.alloc Missing relinquish_alloc_permit (UVIRTCOUNT.DEALLOC.SMPOOL)",
                detail=(
                    f"{len(alloc_idxs)} UTCATOMSWS TMEM allocation(s) in a tcgen05 MMA kernel omit "
                    "tcgen05.relinquish_alloc_permit (UVIRTCOUNT.DEALLOC.SMPOOL 0x80). Without "
                    "relinquish_alloc_permit, hardware caps residency at 1 CTA/SM even when TMEM "
                    "columns <= 256; emitting it unlocks 1->4 CTAs/SM (128 cols) / 1->2 CTAs/SM "
                    "(256 cols) for +32.0..+47.6% lean (+32..+89% across baselines, 617 TF BF16 / "
                    "1,029-1,057 TF FP8, -2.8..-34.2% pJ/FLOP, 0 overhead at G=148, RD13 II-1/II-2)."
                ),
                estimated_impact="+32..48% real tcgen05 GEMM throughput (1->2/4 CTAs/SM)",
                recommended_pass=None,
                metadata={
                    "kind": "tcgen05_missing_relinquish_alloc_permit",
                    "count": len(alloc_idxs),
                },
            )
        )

    return findings


_RAW_HEX128_B300_RE = re.compile(r"^__raw__0x([0-9a-fA-F]{32})$", re.IGNORECASE)


def _is_raw_cs2ur_word(ins: SassInsn) -> bool:
    m = _RAW_HEX128_B300_RE.match(ins.opcode_full.strip())
    if not m:
        return False
    return (int(m.group(1), 16) & 0xFFF) == 0x8CB


def rule_s103_016_sm103a_trap715_guards(ctx: AuditContext) -> list[AuditFinding]:
    """S103-016: P0 B300 Cross-Arch Trap 715 Guards (17 SM120 UFPU/SIMD + 14 Non-EX2 Packed MUFU + `UF2FP` + `CS2UR` Absent + `IMAD.HI` Odd `Rc`, RD10-RD14)."""
    k = ctx.kernel
    if not k.insns:
        return []

    ufpu_sites: list[dict[str, Any]] = []
    mufu_packed_sites: list[dict[str, Any]] = []
    uf2fp_trap_sites: list[dict[str, Any]] = []
    uf2fp_fmt_sites: list[dict[str, Any]] = []
    cs2ur_sites: list[dict[str, Any]] = []
    imad_hi_odd_rc_sites: list[dict[str, Any]] = []

    for ins in k.insns:
        if ins.guard == "@!PT":
            continue
        op = ins.base_op.upper()

        # 1. All 17 SM120 consumer UFPU/SIMD opcodes (20/20 Trap 715 on B300, RD10 Y-B300-1a)
        if op in _SM103A_SM120_CONSUMER_UFPU_OPS:
            ufpu_sites.append({"idx": ins.idx, "opcode": ins.opcode_full})

        # 2. All 14 non-EX2 packed MUFU.{COS,SIN,LG2,RCP,RSQ,SQRT,TANH}.{F16x2,BF16x2} (Trap 715, RD11 CC-B300-2b)
        elif op == "MUFU" and (ins.has_modifier("F16X2") or ins.has_modifier("BF16X2")):
            if not ins.has_modifier("EX2") and any(ins.has_modifier(m) for m in _SM103A_NON_EX2_MUFU_MODS):
                mufu_packed_sites.append({"idx": ins.idx, "opcode": ins.opcode_full})

        # 3. UF2FP (0x2ba/0x8ba): unused operand != URZ -> Trap 715; hardwired FP16-only on B300!
        elif op == "UF2FP":
            if ins.has_modifier("PACK_AB") and len(ins.operands) >= 4:
                if ins.operands[3].strip().upper() != "URZ":
                    uf2fp_trap_sites.append({
                        "idx": ins.idx,
                        "opcode": ins.opcode_full,
                        "reason": f"pack_ab_urc_non_urz ({ins.operands[3].strip()})",
                    })
            elif ins.has_modifier("MERGE_C") and len(ins.operands) >= 2:
                if ins.operands[1].strip().upper() != "URZ":
                    uf2fp_trap_sites.append({
                        "idx": ins.idx,
                        "opcode": ins.opcode_full,
                        "reason": f"merge_c_ura_non_urz ({ins.operands[1].strip()})",
                    })
            if any(ins.has_modifier(m) for m in _SM103A_UF2FP_NON_F16_MODS):
                uf2fp_fmt_sites.append({"idx": ins.idx, "opcode": ins.opcode_full})

        # 4. RD13 II-11: CS2UR (0x8cb) is SM120-only and ABSENT/ILLEGAL on B300 sm_103a!
        elif op == "CS2UR" or _is_raw_cs2ur_word(ins):
            cs2ur_sites.append({"idx": ins.idx, "opcode": ins.opcode_full})

        # 5. RD14 LL-11: IMAD.HI* with odd non-RZ Rc throws unconditional Trap 715!
        elif op == "IMAD" and ins.has_modifier("HI"):
            rc = _extract_imad_hi_rc_gpr(ins)
            if rc is not None and (rc % 2 == 1):
                imad_hi_odd_rc_sites.append({"idx": ins.idx, "opcode": ins.opcode_full, "rc_reg": f"R{rc}"})

    findings: list[AuditFinding] = []
    if ufpu_sites:
        idxs = [int(s["idx"]) for s in ufpu_sites]
        ops = sorted({str(s["opcode"]) for s in ufpu_sites})[:8]
        findings.append(
            AuditFinding(
                rule_id="S103-016",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="P0 B300 SM120-Consumer UFPU/SIMD Opcode Unconditional Trap 715",
                detail=(
                    f"{len(idxs)} SM120-only consumer UFPU/SIMD instruction(s) ({', '.join(ops)}) "
                    "detected on B300 sm_103a. All 17 consumer UFPU/SIMD opcodes (UFADD, UFMUL, "
                    "UFFMA, UFHADD, UFHFMA, UFSEL, UFSETP, UFMNMX, UFSET, UFRND, UF2I, UF2IP, "
                    "UI2F, UI2FP, UVIADD, UVIMNMX, MOV64IUR) unconditionally throw Trap 715 on B300 "
                    "(20/20 verified, RD10 Y-B300-1a; UF2FP 0x2ba/0x8ba FP16-only is the sole live UFPU overlap)."
                ),
                estimated_impact="Fatal Trap 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION)",
                recommended_pass=None,
                metadata={"kind": "sm120_consumer_ufpu_trap715", "count": len(idxs), "opcodes": ops},
            )
        )

    if mufu_packed_sites:
        idxs = [int(s["idx"]) for s in mufu_packed_sites]
        ops = sorted({str(s["opcode"]) for s in mufu_packed_sites})[:8]
        findings.append(
            AuditFinding(
                rule_id="S103-016",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="P0 B300 Non-EX2 Packed MUFU.{F16x2,BF16x2} Unconditional Trap 715",
                detail=(
                    f"{len(idxs)} non-EX2 packed MUFU instruction(s) ({', '.join(ops)}) detected on B300. "
                    "All 14 non-EX2 packed MUFU.{COS,SIN,LG2,RCP,RSQ,SQRT,TANH}.{F16x2,BF16x2} opcodes "
                    "decode as INVALID and unconditionally throw Trap 715 on B300 (ONLY EX2.F16x2 and "
                    "EX2.BF16x2 are live packed MUFUs, plus 12 scalar half MUFUs, RD11 CC-B300-2b)."
                ),
                estimated_impact="Fatal Trap 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION)",
                recommended_pass=None,
                metadata={"kind": "mufu_non_ex2_packed_trap715", "count": len(idxs), "opcodes": ops},
            )
        )

    if uf2fp_trap_sites:
        idxs = [int(s["idx"]) for s in uf2fp_trap_sites]
        findings.append(
            AuditFinding(
                rule_id="S103-016",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="P0 B300 UF2FP Unused-Operand Non-URZ Unconditional Trap 715",
                detail=(
                    f"{len(idxs)} UF2FP instruction(s) encode a non-URZ unused operand "
                    f"({uf2fp_trap_sites[0]['reason']}). B300 UF2FP (0x2ba/0x8ba) requires URc==URZ on "
                    "PACK_AB and URa==URZ on MERGE_C, throwing Trap 715 otherwise (RD10 Y-B300-1b)."
                ),
                estimated_impact="Fatal Trap 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION)",
                recommended_pass=None,
                metadata={"kind": "uf2fp_unused_non_urz_trap715", "count": len(idxs), "sites": uf2fp_trap_sites[:32]},
            )
        )

    if uf2fp_fmt_sites:
        idxs = [int(s["idx"]) for s in uf2fp_fmt_sites]
        ops = sorted({str(s["opcode"]) for s in uf2fp_fmt_sites})[:6]
        findings.append(
            AuditFinding(
                rule_id="S103-016",
                severity="high",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="B300 UF2FP Non-FP16 Modifier Warning (Hardwired FP16-Only)",
                detail=(
                    f"{len(idxs)} UF2FP instruction(s) specify non-FP16 format ({', '.join(ops)}). "
                    "Exhaustive bit-sweep proved B300 UF2FP (0x2ba/0x8ba) is hardwired FP16-only "
                    "with ZERO hidden BF16/FP8/TF32 bit (RD10 Y-B300-1b)."
                ),
                estimated_impact="Silent wrong format (executes as FP16) or illegal encoding",
                recommended_pass=None,
                metadata={"kind": "uf2fp_non_f16_warning", "count": len(idxs), "opcodes": ops},
            )
        )

    if cs2ur_sites:
        idxs = [int(s["idx"]) for s in cs2ur_sites]
        ops = sorted({str(s["opcode"]) for s in cs2ur_sites})[:6]
        findings.append(
            AuditFinding(
                rule_id="S103-016",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="P0 B300 CS2UR Absent/Illegal Opcode (SM120-Only 0x8cb)",
                detail=(
                    f"{len(idxs)} CS2UR instruction(s) ({', '.join(ops)}) detected on B300 sm_103a. "
                    "CS2UR (lo12=0x8cb) is SM120-only and DOES NOT EXIST in the sm_103a ISA (RD13 II-11); "
                    "use CS2R.32 (4c, 2.000/SM) or CS2R.64 (symmetric lo=6/hi=6, 2.000/SM with 0 2-reg tax) "
                    "or S2UR (34-35c, 0.500/SM) on B300."
                ),
                estimated_impact="Fatal Trap 715 (absent opcode on sm_103a)",
                recommended_pass=None,
                metadata={"kind": "b300_cs2ur_absent_trap715", "count": len(idxs), "opcodes": ops},
            )
        )

    if imad_hi_odd_rc_sites:
        idxs = [int(s["idx"]) for s in imad_hi_odd_rc_sites]
        s0 = imad_hi_odd_rc_sites[0]
        findings.append(
            AuditFinding(
                rule_id="S103-016",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="P0 B300 IMAD.HI* Odd Non-RZ Rc Unconditional Trap 715",
                detail=(
                    f"{len(idxs)} IMAD.HI* instruction(s) on B300 sm_103a pass an odd non-RZ Rc "
                    f"(e.g. `{s0['opcode']}` with Rc={s0['rc_reg']} at insn {s0['idx']}). IMAD.HI.U32 "
                    "requires an even Rc register pair R[c+1:c] or RZ and unconditionally throws "
                    "CUDA_ERROR_ILLEGAL_INSTRUCTION (715) on odd non-RZ Rc (RD14 LL-11; mirrors COM-031)."
                ),
                estimated_impact="Fatal Trap 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION)",
                recommended_pass=None,
                metadata={"kind": "imad_hi_odd_rc_trap715", "count": len(idxs), "sites": imad_hi_odd_rc_sites[:32]},
            )
        )

    return findings


def rule_s103_017_cvt_rs_rbits_and_rn_fusion(ctx: AuditContext) -> list[AuditFinding]:
    """S103-017: P0 B300 NVFP4 `cvt.rs.e2m1x4` `0x00ff00ff` PRNG Bias, `rho(k)` & Zero-`PRMT` `.RN` Fusion (RD11 CC1)."""
    k = ctx.kernel
    if not k.insns:
        return []

    if not any(ins.base_op.upper() == "F2FP" for ins in k.insns):
        return []

    cfg = ctx.laws.get("s103_017", {})
    rn_lookahead = int(cfg.get("rn_fusion_lookahead", 12))

    bias_sites: list[dict[str, Any]] = []
    rs_corr_idxs: list[int] = []
    rn_unfused_sites: list[dict[str, Any]] = []

    blk_ranges = [(blk.start, blk.end) for blk in k.blocks] if k.blocks else [(0, len(k.insns))]
    for b_start, b_end in blk_ranges:
        dup16_gprs: dict[int, int] = {}  # reg -> producer insn idx of (r16 << 16) | r16
        shl16_from: dict[int, int] = {}  # reg -> source reg shifted left by 16

        for i in range(b_start, b_end):
            ins = k.insns[i]
            if ins.guard == "@!PT":
                continue
            op = ins.base_op.upper()

            if op == "F2FP":
                is_rs = ins.has_modifier("RS")
                has_fpx = any(ins.has_modifier(m) for m in _SM103A_CVT_FPX_MODS)
                if is_rs:
                    if has_fpx and ins.has_modifier("PACK_AB_MERGE_C"):
                        rs_corr_idxs.append(i)
                    # Check NVFP4 E2M1 .RS rbits operand (operand 3) against dup-16 pattern!
                    if ins.has_modifier("E2M1") and len(ins.operands) >= 4:
                        rc = _direct_non_rz_gpr(ins.operands[3])
                        if rc is not None and rc in dup16_gprs:
                            bias_sites.append({
                                "f2fp_idx": i,
                                "dup16_idx": dup16_gprs[rc],
                                "rbits_reg": f"R{rc}",
                                "opcode": ins.opcode_full,
                            })
                elif has_fpx and ins.has_modifier("SATFINITE") and not ins.has_modifier("PACK_AB_MERGE_C"):
                    dsts = set(ins.dst_gprs())
                    if dsts:
                        for j in range(i + 1, min(b_end, i + 1 + rn_lookahead)):
                            nj = k.insns[j]
                            if nj.guard == "@!PT":
                                continue
                            nop = nj.base_op.upper()
                            if nop == "PRMT" and (dsts & set(nj.src_gprs())):
                                rn_unfused_sites.append({
                                    "f2fp_idx": i,
                                    "pack_idx": j,
                                    "pack_op": nj.opcode_full,
                                })
                                break
                            if (
                                nop == "LOP3"
                                and (dsts & set(nj.src_gprs()))
                                and any(_parse_int(t) == 0xFFFF for t in nj.operands)
                            ):
                                rn_unfused_sites.append({
                                    "f2fp_idx": i,
                                    "pack_idx": j,
                                    "pack_op": nj.opcode_full,
                                })
                                break
                            if dsts <= set(nj.dst_gprs()):
                                break

            # Track (r16 << 16) | r16 producers
            dst_list = ins.dst_gprs()
            for d in dst_list:
                dup16_gprs.pop(d, None)
                shl16_from.pop(d, None)

            if op == "PRMT" and len(dst_list) == 1 and len(ins.operands) >= 4:
                # PRMT Rd, Ra, sel, Rb  (or PRMT Rd, Ra, Rb, sel)
                sel = None
                for tok in ins.operands[2:]:
                    v = _parse_int(tok)
                    if v is not None:
                        sel = v & 0xFFFF
                        break
                if sel in (0x1010, 0x3232, 0x5410):
                    # 0x1010 / 0x3232 duplicates 16-bit halfword; 0x5410 duplicates when Ra == Rb
                    ra = _direct_non_rz_gpr(ins.operands[1])
                    rb = next(
                        (_direct_non_rz_gpr(t) for t in ins.operands[2:] if _direct_non_rz_gpr(t) is not None),
                        None,
                    )
                    if sel in (0x1010, 0x3232) or (sel == 0x5410 and ra is not None and ra == rb):
                        dup16_gprs[dst_list[0]] = i
            elif op == "SHF" and ins.has_modifier("L") and len(dst_list) == 1:
                if any(_parse_int(t) == 16 for t in ins.operands[1:]):
                    srcs = ins.src_gprs()
                    if srcs:
                        shl16_from[dst_list[0]] = srcs[0]
            elif op in ("LOP3", "IADD3") and len(dst_list) == 1:
                srcs = set(ins.src_gprs())
                for sh_reg, orig_reg in shl16_from.items():
                    if sh_reg in srcs and orig_reg in srcs:
                        dup16_gprs[dst_list[0]] = i
                        break

    findings: list[AuditFinding] = []
    if bias_sites:
        idxs = sorted({idx for s in bias_sites for idx in (int(s["f2fp_idx"]), int(s["dup16_idx"]))})
        findings.append(
            AuditFinding(
                rule_id="S103-017",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="P0 B300 NVFP4 cvt.rs.e2m1x4 0x00ff00ff Duplicated-16b PRNG Bias Bug (+1.938e-3)",
                detail=(
                    f"{len(bias_sites)} F2FP.SATFINITE.E2M1.*.RS instruction(s) consume an rbits "
                    f"register duplicated as (r16<<16)|r16 (e.g. {bias_sites[0]['rbits_reg']} at insn "
                    f"{bias_sites[0]['f2fp_idx']}). B300 hardware wires E2M1 lanes (0,1) to non-contiguous "
                    "0x00ff00ff and lanes (2,3) to 0xff00ff00; duplicating 16 bits injects a +1.938e-3 "
                    "systematic bias bug (RD11 CC-B300-1b). Supply 32 full independent PRNG bits!"
                ),
                estimated_impact="Correctness / +1.938e-3 systematic NVFP4 stochastic rounding bias",
                recommended_pass=None,
                metadata={"kind": "cvt_rs_e2m1_rbits_bias", "count": len(bias_sites), "sites": bias_sites[:32]},
            )
        )

    if rn_unfused_sites:
        idxs = sorted({idx for s in rn_unfused_sites for idx in (int(s["f2fp_idx"]), int(s["pack_idx"]))})
        findings.append(
            AuditFinding(
                rule_id="S103-017",
                severity="medium",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="Suboptimal .RN FP8/FP6/FP4 Packing (PRMT/LOP3 Instead of Zero-PRMT PACK_AB_MERGE_C)",
                detail=(
                    f"{len(rn_unfused_sites)} .RN F2FP.SATFINITE.* op(s) feed PRMT or LOP3(0xffff) "
                    "instead of native 2x F2FP.SATFINITE.*.F32.PACK_AB_MERGE_C (0 PRMT, 0 LOP3). "
                    "Fused zero-PRMT .RN achieves 4.002c (FP8/FP6, tying cvt.rs at -15..-18% pJ_dyn) "
                    "and 4.044c on E2M1 (1.48x faster & -41.4% pJ_dyn than cvt.rs.e2m1x4, RD11 CC-B300-1c)."
                ),
                estimated_impact="up to 1.48x faster / -41.4% pJ_dyn vs unfused .RN / cvt.rs on E2M1",
                recommended_pass="forge",
                metadata={"kind": "cvt_rn_prmt_fusion", "count": len(rn_unfused_sites), "sites": rn_unfused_sites[:32]},
            )
        )

    if rs_corr_idxs:
        findings.append(
            AuditFinding(
                rule_id="S103-017",
                severity="info",
                arch=ctx.arch,
                kernel=k.name,
                window=(rs_corr_idxs[0], rs_corr_idxs[-1] + 1),
                insn_indices=sorted(rs_corr_idxs),
                title="B300 4-Lane cvt.rs Odd-Lane 16-Bit Bit-Reversal Correlation Advisory",
                detail=(
                    f"{len(rs_corr_idxs)} 4-lane F2FP.*.PACK_AB_MERGE_C.RS op(s) detected. On B300 "
                    "(RD11 CC-B300-1a/1b), odd lanes (1,3) bit-reverse their 16-bit rbits slice, "
                    "creating adjacent-lane correlation rho(k) = (2^(k-16) - 2^-k) / (1 - 2^-k) "
                    "(hitting +1.000000 at k=16); rotate/decorrelate PRNG streams if exact gradient "
                    "variance matters (and note hardware cvt.rs beats SW_SR by 2.67-4.55x / -67.8..-78.5% pJ_dyn)."
                ),
                estimated_impact="Exact variance control on odd-lane stochastic rounding",
                recommended_pass=None,
                metadata={"kind": "cvt_rs_odd_lane_correlation", "count": len(rs_corr_idxs)},
            )
        )

    return findings


def rule_s103_018_b300_bra_stall_floor(ctx: AuditContext) -> list[AuditFinding]:
    """S103-018: P0 B300 `BRA` / `@P BRA` / `BRA.U` Stall `>= S04` Wrong-Path Speculative Fetch Guard (RD11 BB-3/9)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("s103_018", {})
    min_stall = int(cfg.get("bra_min_stall", 4))

    bad_sites: list[dict[str, Any]] = []
    bad_idxs: list[int] = []
    active_end = k.tail if k.tail > 0 else len(k.insns)
    for ins in k.insns[:active_end]:
        if ins.guard == "@!PT" or ins.ctrl is None:
            continue
        if ins.base_op.upper() != "BRA":
            continue
        if ins.ctrl.stall < min_stall:
            bad_idxs.append(ins.idx)
            bad_sites.append({
                "idx": ins.idx,
                "opcode": ins.opcode_full,
                "stall": ins.ctrl.stall,
                "pc_mod_128": ins.addr % 128,
                "required_stall": min_stall,
            })

    if not bad_idxs:
        return []

    return [
        AuditFinding(
            rule_id="S103-018",
            severity="critical",
            arch=ctx.arch,
            kernel=k.name,
            window=(bad_idxs[0], bad_idxs[-1] + 1),
            insn_indices=bad_idxs,
            title=f"P0 B300 BRA Stall Below S{min_stall:02d} (Wrong-Path Speculative Fetch Cliff & +141% pJ_dyn)",
            detail=(
                f"{len(bad_idxs)} taken-capable BRA/BRA.U instruction(s) on B300 carry stall < S{min_stall:02d} "
                f"(e.g. insn {bad_sites[0]['idx']} {bad_sites[0]['opcode']} S{bad_sites[0]['stall']:02d}). "
                "Under-scheduled B300 branches (S01..S03) trigger 4-cycle wrong-path speculative fetch: "
                "diagonal +3.00c cliff across PC%128 == 0x40(S01)/0x50(S02)/0x60(S03), -16 B premature "
                "L0 I$ spill, -14.3% Gwop/s, and +141.3% branch pJ_dyn (24.0 -> 57.9 pJ, RD11 BB-B300-3/9). "
                "Enforce BRA stall >= S04 (prefer S05) and NEVER pad around 0x40."
            ),
            estimated_impact="+14.3% branch IPC / -58.5% branch pJ_dyn (57.9 -> 24.0 pJ) via BRA >= S04",
            recommended_pass="tune",
            metadata={
                "kind": "b300_bra_stall_below_4",
                "count": len(bad_idxs),
                "min_required_stall": min_stall,
                "sites": bad_sites[:32],
            },
        )
    ]


def rule_s103_019_tma_smem_128k_partition(ctx: AuditContext) -> list[AuditFinding]:
    """S103-019: B300 Dual-Half Async TMA SMEM Partition (`bit 17 / 128 KiB`, `0x20000`, RD12 EE-B300-1.1..1.4)."""
    k = ctx.kernel
    if not k.insns:
        return []

    from sasskit.audit.rules_sm120 import _extract_static_smem_offsets, _has_async_smem_overlap

    cfg = ctx.laws.get("s103_019", {})
    part_bytes = int(cfg.get("smem_partition_bytes", 131072))  # 0x20000 (bit 17)
    sm120_half_bytes = 65536  # 0x10000 (bit 16 — FAILS on B300!)

    # A kernel whose known SMEM footprint is strictly below 128 KiB cannot split across bit 17
    if 0 < k.shared_bytes < part_bytes:
        return []

    async_w = [
        ins
        for ins in k.insns
        if ins.guard != "@!PT"
        and (
            ins.base_op.upper() in ("UTMALDG", "LDGSTS")
            or (ins.base_op.upper() == "UBLKCP" and ".S.G" in ins.opcode_full.upper())
        )
    ]
    async_r = [
        ins
        for ins in k.insns
        if ins.guard != "@!PT"
        and (
            ins.base_op.upper() == "UTMASTG"
            or (ins.base_op.upper() == "UBLKCP" and ".G.S" in ins.opcode_full.upper())
        )
    ]
    warp_w = [ins for ins in k.insns if ins.guard != "@!PT" and ins.base_op.upper() in ("STS", "STSM")]
    warp_r = [ins for ins in k.insns if ins.guard != "@!PT" and ins.base_op.upper() in ("LDS", "LDSM")]

    findings: list[AuditFinding] = []
    for direction, a_ops, w_ops, gain_str in (
        ("W+W", async_w, warp_w, "191.6 (G=1) / 174.6 B/cy (G=148) with 2x16K mbar-batching (vs 111 B/cy)"),
        ("R+R", async_r, warp_r, "157.7 (G=1) / 154.8 B/cy (G=148) cross-128K (vs 102.6 B/cy)"),
    ):
        if not _has_async_smem_overlap(k, a_ops, w_ops):
            continue
        a_offs = _extract_static_smem_offsets(k, a_ops)
        w_offs = _extract_static_smem_offsets(k, w_ops)
        same_part_conflict = False
        sm120_64k_attempted = False
        if a_offs and w_offs:
            a_parts = {(o // part_bytes) & 1 for o in a_offs}
            w_parts = {(o // part_bytes) & 1 for o in w_offs}
            same_part_conflict = bool(a_parts & w_parts)
            if same_part_conflict:
                a_64 = {(o // sm120_half_bytes) & 1 for o in a_offs}
                w_64 = {(o // sm120_half_bytes) & 1 for o in w_offs}
                sm120_64k_attempted = not bool(a_64 & w_64)
        elif k.shared_bytes > part_bytes:
            same_part_conflict = True

        if same_part_conflict:
            idxs = sorted({x.idx for x in a_ops[:4]} | {x.idx for x in w_ops[:4]})
            has_g4_s4 = any(x.has_modifier("GATHER4") or x.has_modifier("SCATTER4") for x in a_ops)
            sm120_note = (
                " DETECTED SM120 64 KiB (0x10000) split — SM120's 64 KiB cure FAILS COMPLETELY on B300 (delta=0.00 B/cy)!"
                if sm120_64k_attempted
                else " NOTE: SM120's 64 KiB (bit 16) cure FAILS COMPLETELY on B300 (delta=0.00 B/cy)!"
            )
            rd13_note = (
                " RD13 verified: GATHER4+STS.128 (+149.9% Warp / +54.3% TOT), SCATTER4+LDSM.x4 (+99.2% Warp / +66.1% TOT), "
                "real tcgen05 epilogues (+47.9% pure bit-17, +65.2% + 2x STSM.x2, +56.3% R+R, +80.5% LDTM32 + 8 B 2x STS.64); "
                "align swizzled bases to 256/512/1024 B (0x080 trap)."
            )
            findings.append(
                AuditFinding(
                    rule_id="S103-019",
                    severity="high" if (direction == "W+W" or sm120_64k_attempted) else "medium",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=(idxs[0], idxs[-1] + 1),
                    insn_indices=idxs,
                    title=f"B300 Same-Partition Async TMA+Warp {direction} SMEM Contention (Split at bit 17 / 128 KiB)",
                    detail=(
                        f"Detected async {direction} overlap ({len(a_ops)} TMA/LDGSTS + {len(w_ops)} "
                        "warp SMEM op(s)) colliding in the same 128 KiB SMEM partition on B300. B300 "
                        "splits SMEM physically at bit 17 / 128 KiB (0x20000: P0=[0..128K), P1=[128..224K))."
                        f"{sm120_note} Stage TMA and warp tiles across 0x20000 (accounting for static "
                        f"dyn_base) + 2x16 KiB mbar-batching to unlock {gain_str} (OPP G2S+LDS hits "
                        f"217.4/194.1 B/cy = 58.4 TB/s; async warp-spec required, RD12/RD13).{rd13_note}"
                    ),
                    estimated_impact=gain_str,
                    recommended_pass=None,
                    metadata={
                        "kind": "b300_tma_smem_128k_same_partition",
                        "direction": direction,
                        "partition_bit": 17,
                        "partition_bytes": part_bytes,
                        "sm120_64k_cure_fails_on_b300": sm120_64k_attempted,
                        "has_gather4_or_scatter4": has_g4_s4,
                        "async_offsets": a_offs[:16],
                        "warp_offsets": w_offs[:16],
                    },
                )
            )

    return findings


SM103A_RULES = (
    ("S103-001", rule_s103_001_ffma2_anti_pairing),
    ("S103-002", rule_s103_002_ffma2_rf_wall),
    ("S103-003", rule_s103_003_ex2_pacing),
    ("S103-004", rule_s103_004_tmem_cliffs),
    ("S103-005", rule_s103_005_credux),
    ("S103-006", rule_s103_006_hopper_k128_promotion),
    ("S103-007", rule_s103_007_sts128_throttle),
    ("S103-008", rule_s103_008_icache_32kb),
    ("S103-009", rule_s103_009_l2_policy_and_ltc256b),
    ("S103-010", rule_s103_010_ex2_rcp_to_tanh),
    ("S103-011", rule_s103_011_redux_and_r2ur_hazard),
    ("S103-012", rule_s103_012_sttm_hoisted_sync),
    ("S103-013", rule_s103_013_tcgen05_ur_up_latency),
    ("S103-014", rule_s103_014_utccp_ldtm_raw),
    ("S103-015", rule_s103_015_2cta_sb_war_and_alloc),
    ("S103-016", rule_s103_016_sm103a_trap715_guards),
    ("S103-017", rule_s103_017_cvt_rs_rbits_and_rn_fusion),
    ("S103-018", rule_s103_018_b300_bra_stall_floor),
    ("S103-019", rule_s103_019_tma_smem_128k_partition),
)
