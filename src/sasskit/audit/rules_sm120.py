"""SM120 (GB202 / RTX 5090 / PRO 6000) silicon-law audit rules S120-001 through S120-007."""

from __future__ import annotations

import re
from typing import Any

from sasskit.audit.engine import AuditContext, AuditFinding
from sasskit.ir.model import SassInsn, analyze_desc_ur_policies

_DESC_UR_RE = re.compile(r"desc\[\s*UR(\d+)\s*\]", re.IGNORECASE)
_HEX_OR_INT_RE = re.compile(r"^(?:0x[0-9a-fA-F]+|\d+)$")

# PRMT selector immediates commonly used for 16-bit halfword extraction / folding
_PRMT_16B_SELECTORS = frozenset({
    0x5410, 0x3210, 0x7632, 0x3232, 0x1010, 0x5432, 0x7654, 0x3254, 0x0032, 0x0010,
})
# LOP3 truth tables representing binary AND (A & B = 0xc0, A & C = 0xa0, B & C = 0x88, A & B & C = 0x80)
_LOP3_AND_LUTS = frozenset({0xC0, 0xA0, 0x88, 0x80})

_ALU_OPS = frozenset({
    "IADD3", "IMAD", "LOP3", "SHF", "PRMT", "LEA", "SGXT", "SEL", "ISETP",
    "FFMA", "FMUL", "FADD", "HFMA2", "HADD2", "HMUL2", "MOV", "FSEL",
})


def _parse_imm(tok: str) -> int | None:
    s = tok.strip()
    if not _HEX_OR_INT_RE.match(s):
        return None
    try:
        return int(s, 0)
    except ValueError:
        return None


def _is_contiguous_low_bitmask(val: int) -> bool:
    """True for contiguous low bitmasks like 0xff, 0xffff, 0x1f, 0x3ff (eligible for SGXT.U32)."""
    return val > 0 and val < 0xFFFFFFFF and (val & (val + 1)) == 0


def _is_lop3_sgxt_candidate(ins: SassInsn) -> bool:
    """Detect ``LOP3.LUT Rd, Ra, <contiguous_mask>, RZ, <AND_LUT>`` -> ``SGXT.U32``."""
    if ins.base_op.upper() != "LOP3" or len(ins.operands) < 5:
        return False
    imms = [v for op in ins.operands[1:] if (v := _parse_imm(op)) is not None]
    if len(imms) < 2:
        return False
    has_and_lut = any(v in _LOP3_AND_LUTS for v in imms)
    has_mask = any(_is_contiguous_low_bitmask(v) for v in imms[:-1]) or any(
        _is_contiguous_low_bitmask(v) and v not in _LOP3_AND_LUTS for v in imms
    )
    return has_and_lut and has_mask


def _is_prmt_hadd2_candidate(ins: SassInsn, next_ins: SassInsn | None) -> bool:
    """Detect 16-bit halfword ``PRMT`` fold -> ``HADD2.H1H1A``."""
    if ins.base_op.upper() != "PRMT":
        return False
    for op in ins.operands[1:]:
        v = _parse_imm(op)
        if v is not None and v in _PRMT_16B_SELECTORS:
            return True
    if next_ins is not None and next_ins.base_op.upper() in ("HADD2", "HFMA2", "IADD3"):
        dsts = set(ins.dst_gprs())
        if dsts and (dsts & set(next_ins.src_gprs())):
            return True
    return False


def rule_s120_001_port_b_overload(ctx: AuditContext) -> list[AuditFinding]:
    """S120-001: Port B Overload (`LOP3 + PRMT > 33%` in 8-32 op sliding windows, #005)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("s120_001", {})
    port_b_ops = {op.upper() for op in cfg.get("port_b_ops", ["LOP3", "PRMT"])}
    threshold = float(cfg.get("threshold_ratio", 0.33))
    w_min = int(cfg.get("window_min", 8))
    w_max = int(cfg.get("window_max", 32))
    min_port_b = int(cfg.get("min_port_b_ops", 4))

    spans: list[tuple[tuple[int, int] | None, list[int]]] = []
    if k.loops:
        for lp in k.loops:
            spans.append(((lp.start, lp.end), list(lp.body_insns)))
    elif k.tail >= w_min:
        spans.append((None, list(range(k.tail))))

    findings: list[AuditFinding] = []
    for win, idxs in spans:
        n = len(idxs)
        if n < w_min:
            continue
        is_pb = [1 if k.insns[i].base_op.upper() in port_b_ops else 0 for i in idxs]
        prefix = [0] * (n + 1)
        for p in range(n):
            prefix[p + 1] = prefix[p] + is_pb[p]

        best_ratio = 0.0
        best_count = 0
        best_win_bounds: tuple[int, int] | None = None

        # Evaluate every sliding window length in [w_min, min(w_max, n)]
        for wlen in range(w_min, min(w_max, n) + 1):
            for start_p in range(0, n - wlen + 1):
                cnt = prefix[start_p + wlen] - prefix[start_p]
                ratio = cnt / wlen
                if cnt >= min_port_b and ratio > threshold:
                    if ratio > best_ratio or (ratio == best_ratio and cnt > best_count):
                        best_ratio = ratio
                        best_count = cnt
                        best_win_bounds = (idxs[start_p], idxs[start_p + wlen - 1] + 1)

        if best_win_bounds is None:
            continue

        all_pb_idxs = [i for i, flag in zip(idxs, is_pb) if flag]
        lop3_candidates: list[int] = []
        prmt_candidates: list[int] = []
        for pos, i in enumerate(idxs):
            ins = k.insns[i]
            nxt = k.insns[idxs[pos + 1]] if pos + 1 < n else None
            if _is_lop3_sgxt_candidate(ins):
                lop3_candidates.append(i)
            elif _is_prmt_hadd2_candidate(ins, nxt):
                prmt_candidates.append(i)

        severity = "high" if best_ratio >= 0.45 else "medium"
        findings.append(
            AuditFinding(
                rule_id="S120-001",
                severity=severity,
                arch=ctx.arch,
                kernel=k.name,
                window=win or best_win_bounds,
                insn_indices=all_pb_idxs,
                title="SM120 Port B Overload (LOP3 + PRMT > 33%)",
                detail=(
                    f"Port B share reaches {best_ratio:.1%} ({best_count} ops) in sliding window "
                    f"[{best_win_bounds[0]}, {best_win_bounds[1]}), exceeding 33% SMSP ceiling "
                    f"(Note #005). Candidates: {len(lop3_candidates)} LOP3->SGXT.U32, "
                    f"{len(prmt_candidates)} PRMT->HADD2.H1H1A."
                ),
                estimated_impact="up to +20% ALU rate",
                recommended_pass="rewrite:sm120-port-balance",
                metadata={
                    "max_port_b_ratio": round(best_ratio, 4),
                    "worst_window": list(best_win_bounds),
                    "port_b_total": len(all_pb_idxs),
                    "lop3_mask_candidates": lop3_candidates,
                    "prmt_hadd2_candidates": prmt_candidates,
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


def rule_s120_002_missing_enl2(ctx: AuditContext) -> list[AuditFinding]:
    """S120-002: Missing `.ENL2` / `desc[UR]` on `LDG.E.{EF,NA,LU}.{64,128}` (#014, #021)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("s120_002", {})
    widths = {str(w).upper() for w in cfg.get("widths", ["64", "128"])}

    # Explicit L2 rescue descriptors (UR{k+1} = 0x16f00000 / 0x14f00000 / 0x10f00000, Note #021)
    valid_policies, _swapped = analyze_desc_ur_policies(k)
    rescued_desc_urs = {
        k_even
        for k_even, (pname, _val, _idx) in valid_policies.items()
        if pname in ("evict-normal", "evict-last", "evict-unchanged")
    }

    bad_ef_idxs: list[int] = []
    bad_na_lu_idxs: list[int] = []
    for ins in k.insns:
        if ins.base_op.upper() != "LDG" or not ins.has_modifier("E"):
            continue
        if ins.has_modifier("ENL2"):
            continue
        if not any(ins.has_modifier(w) for w in widths):
            continue
        desc_ur = _extract_desc_ur(ins)
        if desc_ur is not None and desc_ur in rescued_desc_urs:
            continue

        if ins.has_modifier("EF"):
            bad_ef_idxs.append(ins.idx)
        elif ins.has_modifier("NA") or ins.has_modifier("LU"):
            bad_na_lu_idxs.append(ins.idx)

    findings: list[AuditFinding] = []
    if bad_ef_idxs:
        findings.append(
            AuditFinding(
                rule_id="S120-002",
                severity="high",
                arch=ctx.arch,
                kernel=k.name,
                window=(bad_ef_idxs[0], bad_ef_idxs[-1] + 1),
                insn_indices=bad_ef_idxs,
                title="Missing .ENL2 on LDG.E.EF.{64,128} (ptxas 13.3 Bug)",
                detail=(
                    f"{len(bad_ef_idxs)} LDG.E.EF.{{64,128}} load(s) omit .ENL2 and lack an explicit "
                    "rescue desc[UR] policy (0x16f00000/0x14f00000). This ptxas 13.3 bug evicts "
                    "compressed lines from GB202's 2.5x L2 under COMP_GENERIC=1 and demotes L2 fills "
                    "to 1/16-way .EF (Notes #014, #021)."
                ),
                estimated_impact="up to 2.04x GEMV speedup",
                recommended_pass="rewrite:l2-policy --fix-enl2",
                metadata={
                    "kind": "missing_enl2_ef",
                    "missing_enl2_count": len(bad_ef_idxs),
                    "widths": sorted(widths),
                    "rescued_desc_urs": sorted(rescued_desc_urs),
                },
            )
        )

    if bad_na_lu_idxs:
        findings.append(
            AuditFinding(
                rule_id="S120-002",
                severity="high",
                arch=ctx.arch,
                kernel=k.name,
                window=(bad_na_lu_idxs[0], bad_na_lu_idxs[-1] + 1),
                insn_indices=bad_na_lu_idxs,
                title="Bare LDG.E.{NA,LU}.{64,128} Silent 1-Way .EF L2 Demotion",
                detail=(
                    f"{len(bad_na_lu_idxs)} bare LDG.E.{{NA,LU}}.{{64,128}} load(s) omit .ENL2 and "
                    "lack an explicit desc[UR] L2 policy (URk=URZ, URk+1=0x16f00000/0x14f00000). "
                    "On SM120 silicon, bare .v4/.v2 .NA/.LU silently confines L2 fills to a single "
                    "1/16-way .EF partition (49.4% retention); attach desc[0x16f00000/0x14f00000] "
                    "or widen to .v8 (LDG.E.NA.ENL2.256) for 100% L2 rescue (Note #021)."
                ),
                estimated_impact="49.4% -> 100% L2 retention on reused gathers",
                recommended_pass="rewrite:l2-policy --evict-normal",
                metadata={
                    "kind": "bare_ldg_na_lu_1way_ef",
                    "missing_enl2_count": len(bad_na_lu_idxs),
                    "widths": sorted(widths),
                    "rescued_desc_urs": sorted(rescued_desc_urs),
                },
            )
        )

    return findings


def rule_s120_003_streaming_evict_first(ctx: AuditContext) -> list[AuditFinding]:
    """S120-003: Streaming `LDGSTS`/`LDG` weight loops without `L2::evict_first` & swapped HI/LO `desc[UR]` (#004, #008, #021)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("s120_003", {})
    ef_desc_val = int(str(cfg.get("evict_first_desc", "0x12f00000")), 0)
    min_loads = int(cfg.get("min_streaming_loads", 4))

    # Decode 64-bit little-endian desc[URk] pairs:
    #   VALID:   UR{k}   (even, bits[31:0])  = URZ (0x0)
    #            UR{k+1} (odd,  bits[63:32]) = 0x12f00000 (evict_first)
    #   SWAPPED: UR{k}   (even, bits[31:0])  = 0x12f00000 -> bits[63:52] == 0 (inert no-op bug!)
    valid_policies, swapped_policies = analyze_desc_ur_policies(k)
    ef_desc_urs = {
        k_even
        for k_even, (pname, hi_word, _idx) in valid_policies.items()
        if pname == "evict-first" or hi_word == ef_desc_val
    }

    findings: list[AuditFinding] = []

    # 1. Flag swapped HI/LO desc[UR] register pairs as a critical silent no-op bug!
    swapped_load_idxs: list[int] = []
    swapped_urs_used: set[int] = set()
    if swapped_policies:
        for ins in k.insns:
            if ins.base_op.upper() not in ("LDG", "LDGSTS", "STG"):
                continue
            d_ur = _extract_desc_ur(ins)
            if d_ur is not None and d_ur in swapped_policies:
                swapped_load_idxs.append(ins.idx)
                swapped_urs_used.add(d_ur)

    if swapped_load_idxs:
        swapped_umov_idxs = sorted(
            {swapped_policies[u][2] for u in swapped_urs_used}
        )
        pair_descs = [
            f"desc[UR{u}] (UR{u}=0x{swapped_policies[u][1]:08x} should be in odd UR{u + 1})"
            for u in sorted(swapped_urs_used)
        ]
        all_swapped = sorted(set(swapped_umov_idxs + swapped_load_idxs))
        findings.append(
            AuditFinding(
                rule_id="S120-003",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(all_swapped[0], all_swapped[-1] + 1),
                insn_indices=all_swapped,
                title="Swapped HI/LO desc[UR] L2 Policy Register Pair (Inert No-Op Bug)",
                detail=(
                    f"{len(swapped_load_idxs)} memory op(s) reference swapped little-endian "
                    f"64-bit descriptor(s): {', '.join(pair_descs)}. On Blackwell, bits[63:52] "
                    "reside in the ODD register UR{k+1}; writing the policy constant to EVEN "
                    "UR{k} leaves bits[63:52]==0 (100% inert no-op!). Emit `UMOV URk, URZ ; "
                    "UMOV UR{k+1}, 0x12f00000 ;` instead (Notes #008, #021)."
                ),
                estimated_impact="Silent L2 policy no-op (-6..8% decode latency lost)",
                recommended_pass="rewrite:l2-policy --evict-first",
                metadata={
                    "kind": "swapped_desc_ur_hi_lo",
                    "swapped_urs": sorted(swapped_urs_used),
                    "swapped_umov_indices": swapped_umov_idxs,
                    "swapped_load_indices": swapped_load_idxs,
                    "known_evict_first_urs": sorted(ef_desc_urs),
                    "target_descriptor": f"0x{ef_desc_val:08x}",
                },
            )
        )

    swapped_load_set = set(swapped_load_idxs)

    # 2. Check streaming LDG/LDGSTS loops lacking valid L2::evict_first
    spans: list[tuple[tuple[int, int] | None, list[int]]] = []
    if k.loops:
        for lp in k.loops:
            spans.append(((lp.start, lp.end), list(lp.body_insns)))
    else:
        spans.append((None, list(range(k.tail))))

    for win, idxs in spans:
        streaming_without_ef: list[int] = []
        total_stream_loads = 0
        for i in idxs:
            ins = k.insns[i]
            if ins.base_op.upper() not in ("LDG", "LDGSTS"):
                continue
            total_stream_loads += 1
            if i in swapped_load_set:
                continue
            # Explicit cache eviction modifiers already present?
            if ins.has_modifier("EF") or ins.has_modifier("CS") or ins.has_modifier("LU"):
                continue
            # Check desc[URk] against valid even bases whose odd UR{k+1} holds 0x12f00000
            d_ur = _extract_desc_ur(ins)
            if d_ur is not None and d_ur in ef_desc_urs:
                continue
            streaming_without_ef.append(i)

        if len(streaming_without_ef) >= min_loads:
            findings.append(
                AuditFinding(
                    rule_id="S120-003",
                    severity="medium",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=win,
                    insn_indices=streaming_without_ef,
                    title="Streaming LDG/LDGSTS Loop Without L2::evict_first",
                    detail=(
                        f"{len(streaming_without_ef)}/{total_stream_loads} streaming LDG/LDGSTS "
                        f"load(s) lack L2::evict_first descriptor (URk=URZ, URk+1=0x{ef_desc_val:08x}) "
                        "or .EF/.CS/.LU policy, polluting L2 KV cache (Notes #004, #008)."
                    ),
                    estimated_impact="-6..8% E2E decode latency",
                    recommended_pass="rewrite:l2-policy --evict-first",
                    metadata={
                        "kind": "missing_evict_first",
                        "missing_ef_count": len(streaming_without_ef),
                        "total_streaming_loads": total_stream_loads,
                        "known_evict_first_urs": sorted(ef_desc_urs),
                        "target_descriptor": f"0x{ef_desc_val:08x}",
                    },
                )
            )

    return findings


def rule_s120_004_hmma_yield_polarization(ctx: AuditContext) -> list[AuditFinding]:
    """S120-004: Warp-Specialized `HMMA` Yield Polarization (`Y=0` beside ALU -> 26% skew, #005)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("s120_004", {})
    min_hmma_y0 = int(cfg.get("min_hmma_y0", 2))
    min_co_alu = int(cfg.get("min_co_alu_ops", 4))

    hmma_y0 = [
        ins.idx
        for ins in k.insns
        if ins.base_op.upper() == "HMMA" and ins.ctrl is not None and not ins.ctrl.yield_flag
    ]
    if len(hmma_y0) < min_hmma_y0:
        return []

    # Check for co-resident ALU activity (either separate ALU loop or sufficient ALU ops in kernel)
    hmma_loops = {
        id(lp)
        for lp in k.loops
        if any(k.insns[i].base_op.upper() == "HMMA" for i in lp.body_insns)
    }
    co_alu_loops = [
        lp
        for lp in k.loops
        if id(lp) not in hmma_loops
        and sum(1 for i in lp.body_insns if k.insns[i].base_op.upper() in _ALU_OPS) >= min_co_alu
    ]
    total_alu_ops = sum(1 for ins in k.insns if ins.base_op.upper() in _ALU_OPS)

    if not co_alu_loops and total_alu_ops < min_co_alu:
        return []

    return [
        AuditFinding(
            rule_id="S120-004",
            severity="high" if co_alu_loops else "medium",
            arch=ctx.arch,
            kernel=k.name,
            window=(hmma_y0[0], hmma_y0[-1] + 1),
            insn_indices=hmma_y0,
            title="Warp-Spec HMMA Yield Polarization Missing (Y=0 on HMMA)",
            detail=(
                f"{len(hmma_y0)} HMMA instruction(s) have Y=0 alongside co-resident ALU "
                f"({len(co_alu_loops)} separate ALU loop(s), {total_alu_ops} ALU ops). "
                "Setting Y=1 on HMMA and Y=0 on ALU eliminates 26% quadrant skew (-> 0.02%, Note #005)."
            ),
            estimated_impact="-26% -> 0.02% quadrant skew",
            recommended_pass="rewrite:ws-yield-polarize",
            metadata={
                "hmma_y0_count": len(hmma_y0),
                "co_alu_loop_count": len(co_alu_loops),
                "total_alu_ops": total_alu_ops,
            },
        )
    ]


def rule_s120_005_icache_cliff(ctx: AuditContext) -> list[AuditFinding]:
    """S120-005: L1 I-Cache Cliff (hot loop body > 128 KB / 8,192 instructions, #003)."""
    k = ctx.kernel
    if not k.loops:
        return []

    cfg = ctx.laws.get("s120_005", {})
    cliff_bytes = int(cfg.get("icache_cliff_bytes", 131072))
    insn_bytes = int(cfg.get("insn_size_bytes", 16))

    findings: list[AuditFinding] = []
    for lp in k.loops:
        body_bytes = len(lp.body_insns) * insn_bytes
        if body_bytes > cliff_bytes:
            findings.append(
                AuditFinding(
                    rule_id="S120-005",
                    severity="high",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=(lp.start, lp.end),
                    insn_indices=[lp.header],
                    title="SM120 L1 I-Cache Cliff (Loop > 128 KB)",
                    detail=(
                        f"Hot loop [{lp.start}, {lp.end}) spans {len(lp.body_insns)} instructions "
                        f"({body_bytes:,} bytes > {cliff_bytes:,} byte L1 I-cache cliff, Note #003)."
                    ),
                    estimated_impact="-4%..+10% fetch throughput",
                    recommended_pass=None,
                    metadata={
                        "loop_insns": len(lp.body_insns),
                        "loop_bytes": body_bytes,
                        "cliff_bytes": cliff_bytes,
                    },
                )
            )
    return findings


def rule_s120_006_shfl_ffma_yield_lockin(ctx: AuditContext) -> list[AuditFinding]:
    """S120-006: Split-warp `SHFL || FFMA` greedy SMSP lock-in (`FFMA` `hi[45]=1` `Y=1`, #023)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("s120_006", {})
    min_ffma_y1 = int(cfg.get("min_ffma_y1", 4))
    min_shfl_ops = int(cfg.get("min_shfl_ops", 1))

    shfl_idxs = [ins.idx for ins in k.insns if ins.base_op.upper() == "SHFL"]
    if len(shfl_idxs) < min_shfl_ops:
        return []

    shfl_loops = {
        id(lp)
        for lp in k.loops
        if any(k.insns[i].base_op.upper() == "SHFL" for i in lp.body_insns)
    }

    findings: list[AuditFinding] = []
    if k.loops:
        for lp in k.loops:
            # Target vector FFMA ONLY (never UFFMA or FFMA2) carrying hi[45]=1 (yield_flag=True)
            ffma_y1 = [
                i
                for i in lp.body_insns
                if k.insns[i].base_op.upper() == "FFMA"
                and k.insns[i].ctrl is not None
                and k.insns[i].ctrl.yield_flag
            ]
            if len(ffma_y1) < min_ffma_y1:
                continue
            lp_shfl = [i for i in lp.body_insns if k.insns[i].base_op.upper() == "SHFL"]
            other_shfl = len(shfl_idxs) - len(lp_shfl)
            split_warp = other_shfl > 0 or bool(shfl_loops - {id(lp)})
            if not split_warp and len(lp_shfl) < max(2, min_shfl_ops):
                continue

            s1_cnt = sum(
                1 for i in ffma_y1 if k.insns[i].ctrl is not None and k.insns[i].ctrl.stall <= 2
            )
            findings.append(
                AuditFinding(
                    rule_id="S120-006",
                    severity="high" if split_warp else "medium",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=(lp.start, lp.end),
                    insn_indices=ffma_y1,
                    title="SM120 SHFL || FFMA Greedy Lock-In (FFMA hi[45]=1 NO-YIELD)",
                    detail=(
                        f"{len(ffma_y1)} vector FFMA instruction(s) ({s1_cnt} at stall<=2) in loop "
                        f"[{lp.start}, {lp.end}) carry hi[45]=1 (Y=1 / NO-YIELD) alongside "
                        f"{len(shfl_idxs)} co-resident SHFL collective op(s). On SM120, greedy "
                        "NO-YIELD FFMA warps monopolize the SMSP issue slot and starve SHFL warps "
                        "(16w eta=1.00); clearing bit 45 (yield=0) recovers eta=1.86-1.92 "
                        "(-45.9%..-47.8% wall time in W>=8 split-warp context; note RD8 Front T C9 "
                        "[Y=0, S01] enforces a 2.000c per-warp floor that regresses solo FFMA -50% "
                        "at W<=4 and interleaved FFMA||UDP -15..-35%, Notes #023, #028)."
                    ),
                    estimated_impact="-45.9%..-47.8% wall time (eta 1.00 -> 1.86-1.92)",
                    recommended_pass="rewrite:sm120-shfl-ffma-y0",
                    metadata={
                        "ffma_y1_count": len(ffma_y1),
                        "ffma_y1_low_stall_count": s1_cnt,
                        "shfl_count": len(shfl_idxs),
                        "split_warp": split_warp,
                    },
                )
            )
    else:
        # Loop-free split-warp CTA with separate SHFL and FFMA blocks
        ffma_y1 = [
            ins.idx
            for ins in k.insns
            if ins.base_op.upper() == "FFMA"
            and ins.ctrl is not None
            and ins.ctrl.yield_flag
        ]
        if len(ffma_y1) >= min_ffma_y1:
            shfl_blks = {b.id for i in shfl_idxs if (b := k.block_of(i)) is not None}
            ffma_blks = {b.id for i in ffma_y1 if (b := k.block_of(i)) is not None}
            split_warp = bool(shfl_blks - ffma_blks) or bool(ffma_blks - shfl_blks)
            if split_warp:
                findings.append(
                    AuditFinding(
                        rule_id="S120-006",
                        severity="medium",
                        arch=ctx.arch,
                        kernel=k.name,
                        window=(ffma_y1[0], ffma_y1[-1] + 1),
                        insn_indices=ffma_y1,
                        title="SM120 SHFL || FFMA Greedy Lock-In (FFMA hi[45]=1 NO-YIELD)",
                        detail=(
                            f"{len(ffma_y1)} vector FFMA instruction(s) carry hi[45]=1 (Y=1 / NO-YIELD) "
                            f"alongside {len(shfl_idxs)} co-resident SHFL op(s) in separate block(s). "
                            "Clearing bit 45 (yield=0) eliminates SM120 SMSP lock-in (-45.9% wall, Note #023)."
                        ),
                        estimated_impact="-45.9%..-47.8% wall time (eta 1.00 -> 1.86-1.92)",
                        recommended_pass="rewrite:sm120-shfl-ffma-y0",
                        metadata={
                            "ffma_y1_count": len(ffma_y1),
                            "shfl_count": len(shfl_idxs),
                            "split_warp": True,
                        },
                    )
                )

    return findings


def rule_s120_007_stg_cs_ef_gddr7_spill(ctx: AuditContext) -> list[AuditFinding]:
    """S120-007: SM120 `STG.E.{CS,EF}` GDDR7 Writeback Spill Cliff (`2.35x` `pJ/B`, `39.0%` MemUtil, #028)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("s120_007", {})
    energy_mult = float(cfg.get("energy_multiplier", 2.35))
    memutil_pct = float(cfg.get("gddr7_memutil_pct", 39.0))
    min_stores = int(cfg.get("min_stores", 1))

    cs_idxs: list[int] = []
    ef_idxs: list[int] = []
    for ins in k.insns:
        if ins.guard == "@!PT" or ins.base_op.upper() != "STG":
            continue
        if ins.has_modifier("CS"):
            cs_idxs.append(ins.idx)
        elif ins.has_modifier("EF"):
            ef_idxs.append(ins.idx)

    bad_idxs = sorted(set(cs_idxs + ef_idxs))
    if len(bad_idxs) < min_stores:
        return []

    in_loop = any(k.loop_of(i) is not None for i in bad_idxs)
    severity = "high" if (in_loop or len(bad_idxs) >= 4) else "medium"
    return [
        AuditFinding(
            rule_id="S120-007",
            severity=severity,
            arch=ctx.arch,
            kernel=k.name,
            window=(bad_idxs[0], bad_idxs[-1] + 1),
            insn_indices=bad_idxs,
            title="SM120 STG.E.{CS,EF} GDDR7 Writeback Spill Cliff (2.35x Dynamic pJ/B)",
            detail=(
                f"{len(bad_idxs)} SM120 STG.E.{{CS,EF}} store(s) detected (EF={len(ef_idxs)}, "
                f"CS={len(cs_idxs)}). On SM120 (RD8 Front S C10 / Note #028), STG.E.CS / "
                f"STG.E.EF forces immediate GDDR7 writeback ({memutil_pct:.1f}% GDDR7 MemUtil) "
                f"at {energy_mult:.2f}x dynamic pJ/B (70,557 vs 30,012 pJ for plain STG.E or "
                "STG.E.WT at <= 0.9% MemUtil). Use plain STG.E or STG.E.WT for L2-hot/reused "
                "outputs."
            ),
            estimated_impact=f"{energy_mult:.2f}x dynamic store energy ({memutil_pct:.1f}% GDDR7 MemUtil spill)",
            recommended_pass=None,
            metadata={
                "kind": "stg_cs_ef_gddr7_spill",
                "count": len(bad_idxs),
                "ef_count": len(ef_idxs),
                "cs_count": len(cs_idxs),
                "in_loop": in_loop,
                "energy_multiplier": energy_mult,
                "gddr7_memutil_pct": memutil_pct,
            },
        )
    ]


SM120_RULES = (
    ("S120-001", rule_s120_001_port_b_overload),
    ("S120-002", rule_s120_002_missing_enl2),
    ("S120-003", rule_s120_003_streaming_evict_first),
    ("S120-004", rule_s120_004_hmma_yield_polarization),
    ("S120-005", rule_s120_005_icache_cliff),
    ("S120-006", rule_s120_006_shfl_ffma_yield_lockin),
    ("S120-007", rule_s120_007_stg_cs_ef_gddr7_spill),
)
