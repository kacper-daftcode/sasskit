"""B300 (SM103a / SM100a) silicon-law audit rules S103-001 through S103-006."""

from __future__ import annotations

import re
from typing import Any

from sasskit.audit.engine import AuditContext, AuditFinding
from sasskit.ir.model import SassInsn

_DIRECT_GPR_RE = re.compile(r"^[+-|!]*R(\d+)\b")
_IMM_RE = re.compile(r"^(?:0x[0-9a-fA-F]+|\d+)$")
_FP32_ACCUM_OPS = frozenset({"FADD", "FADD2", "FFMA", "FFMA2"})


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

        rec_pass = "rewrite:b300-ffma2-ur" if ur_hoist_candidates else "rewrite:reuse-inject"
        findings.append(
            AuditFinding(
                rule_id="S103-002",
                severity="high",
                arch=ctx.arch,
                kernel=k.name,
                window=win,
                insn_indices=wall_idxs,
                title="B300 FFMA2_R_R_R_R 6-Read RF Port Wall",
                detail=(
                    f"{len(wall_idxs)} FFMA2_R_R_R_R site(s) read 3 distinct non-RZ GPR pairs "
                    f"without effective .reuse ({len(dead_reuse_idxs)} have dead Y=0 .reuse; "
                    f"{len(ur_hoist_candidates)} site(s) have loop-invariant operands eligible "
                    "for R2UR -> FFMA2_R_R_UR_R, Note #011)."
                ),
                estimated_impact="+41%..+50.5% FFMA2 throughput",
                recommended_pass=rec_pass,
                metadata={
                    "rf_wall_count": len(wall_idxs),
                    "dead_reuse_sites": dead_reuse_idxs,
                    "ur_hoist_candidates": ur_hoist_candidates,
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

    # 1. Flag ANY MUFU.EX2.BF16x2 / F16x2 (-9.86% E2E FA4 regression, +30% latency, 10,870x divergence)
    half2_ex2 = [
        ins.idx
        for ins in k.insns
        if ins.base_op.upper() == "MUFU"
        and ins.has_modifier("EX2")
        and (ins.has_modifier("BF16X2") or ins.has_modifier("F16X2"))
    ]
    if half2_ex2:
        findings.append(
            AuditFinding(
                rule_id="S103-003",
                severity="high",
                arch=ctx.arch,
                kernel=k.name,
                window=(half2_ex2[0], half2_ex2[-1] + 1),
                insn_indices=half2_ex2,
                title="MUFU.EX2.BF16x2 / F16x2 Regression Trap (-9.86%)",
                detail=(
                    f"{len(half2_ex2)} MUFU.EX2.BF16x2/F16x2 instruction(s) detected. "
                    "On B300 silicon this suffers -9.86% E2E FA4 regression, +30% latency "
                    "(18.69 vs 14.38 cy), and 10,870x worse numerical divergence vs FP32 MUFU.EX2 (Note #007)."
                ),
                estimated_impact="-9.86% E2E regression (switch to FP32 MUFU.EX2)",
                recommended_pass="tune",
                metadata={
                    "kind": "mufu_ex2_bf16x2",
                    "count": len(half2_ex2),
                    "regression_pct": -9.86,
                },
            )
        )

    # 2. Check hw_cy / EX2 pacing & back-to-back S>=6 EX2 clusters in softmax loops
    spans: list[tuple[tuple[int, int] | None, list[int]]] = []
    if k.loops:
        for lp in k.loops:
            spans.append(((lp.start, lp.end), list(lp.body_insns)))
    else:
        spans.append((None, list(range(k.tail))))

    for win, idxs in spans:
        ex2_idxs = [
            i for i in idxs if k.insns[i].base_op.upper() == "MUFU" and k.insns[i].has_modifier("EX2")
        ]
        if len(ex2_idxs) < min_ex2:
            continue

        frozen_in_span = [k.insns[i] for i in idxs if k.insns[i].ctrl is not None]
        if not frozen_in_span:
            continue

        hw_cy = sum(ins.ctrl.hw_stall() for ins in frozen_in_span if ins.ctrl is not None)
        hw_cy_per_ex2 = hw_cy / len(ex2_idxs)
        ffma2_count = sum(1 for i in idxs if k.insns[i].base_op.upper() == "FFMA2")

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
    ldtm_cliff = float(cfg.get("ldtm_16x256b_cliff", 2.25))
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
    spans: list[tuple[tuple[int, int] | None, list[int]]] = (
        [((lp.start, lp.end), list(lp.body_insns)) for lp in k.loops]
        if k.loops
        else [(None, list(range(k.tail)))]
    )
    for win, idxs in spans:
        utccp_idxs = [i for i in idxs if k.insns[i].base_op.upper() == "UTCCP"]
        mma_idxs = [i for i in idxs if k.insns[i].base_op.upper() in ("UTCHMMA", "UTCQMMA")]
        if utccp_idxs and mma_idxs:
            findings.append(
                AuditFinding(
                    rule_id="S103-004",
                    severity="high",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=win,
                    insn_indices=sorted(utccp_idxs + mma_idxs[:4]),
                    title="UTCCP Concurrent with tcgen05 MMA (+37.2% Contention)",
                    detail=(
                        f"{len(utccp_idxs)} UTCCP instruction(s) share loop/block with "
                        f"{len(mma_idxs)} UTCHMMA/UTCQMMA op(s), causing +{utccp_overhead:.1f}% "
                        "TMEM port contention (Note #007/#011)."
                    ),
                    estimated_impact=f"-{utccp_overhead:.1f}% TMEM contention overhead",
                    recommended_pass="forge",
                    metadata={
                        "kind": "utccp_mma_concurrent",
                        "utccp_count": len(utccp_idxs),
                        "mma_count": len(mma_idxs),
                    },
                )
            )

    # 4. Missing LDTM.MAX.STAT beside heavy FMNMX3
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
    """S103-005: Warp Reduction Tree (`SHFL.BFLY + FMNMX`) -> `CREDUX` (4.04x faster, #007)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("s103_005", {})
    expected_masks = {int(m) for m in cfg.get("expected_bfly_masks", [16, 8, 4, 2, 1])}
    min_stages = int(cfg.get("min_stages", 4))

    findings: list[AuditFinding] = []
    # Analyze per basic block (and per loop) so multi-block trees don't leak across unrelated regions
    for blk in k.blocks:
        stages_found: dict[int, tuple[int, int]] = {}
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
            # Look ahead within the block for an FMNMX / FMNMX3 consuming the shuffled value
            for j in range(i + 1, min(blk.end, i + 8)):
                c_ins = k.insns[j]
                if c_ins.base_op.upper() in ("FMNMX", "FMNMX3") and (shfl_dsts & set(c_ins.src_gprs())):
                    stages_found[mask_val] = (i, j)
                    break

        if len(stages_found) >= min_stages:
            site_idxs = sorted({idx for pair in stages_found.values() for idx in pair})
            lp = k.loop_of(site_idxs[0])
            win = (lp.start, lp.end) if lp is not None else (site_idxs[0], site_idxs[-1] + 1)
            findings.append(
                AuditFinding(
                    rule_id="S103-005",
                    severity="high",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=win,
                    insn_indices=site_idxs,
                    title="Warp Reduction Tree Eligible for CREDUX",
                    detail=(
                        f"Detected {len(stages_found)}-stage SHFL.BFLY + FMNMX butterfly reduction "
                        f"tree (masks={sorted(stages_found.keys(), reverse=True)}); collapse to "
                        "single CREDUX.{MAX,MIN,MAXABS}.F32 (4.04x faster reduction, Note #007)."
                    ),
                    estimated_impact="up to 4.04x reduction speedup",
                    recommended_pass="rewrite:b300-credux",
                    metadata={
                        "stages_count": len(stages_found),
                        "masks": sorted(stages_found.keys(), reverse=True),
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


SM103A_RULES = (
    ("S103-001", rule_s103_001_ffma2_anti_pairing),
    ("S103-002", rule_s103_002_ffma2_rf_wall),
    ("S103-003", rule_s103_003_ex2_pacing),
    ("S103-004", rule_s103_004_tmem_cliffs),
    ("S103-005", rule_s103_005_credux),
    ("S103-006", rule_s103_006_hopper_k128_promotion),
)
