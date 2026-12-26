"""SM120 (GB202 / RTX 5090 / PRO 6000) silicon-law audit rules S120-001 through S120-010 (RD1-RD14)."""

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
    """S120-005: `L0 I$` (`4,336 B - PC%128`), `PC % 128` (`0x60/0x70`) Crossing & `L1/L1.5` I-Cache Cliff (#003, RD11, RD12)."""
    k = ctx.kernel
    if not k.loops:
        return []

    cfg = ctx.laws.get("s120_005", {})
    cliff_bytes = int(cfg.get("icache_cliff_bytes", 131072))
    l0_base_bytes = int(cfg.get("icache_l0_bytes", 4336))
    insn_bytes = int(cfg.get("insn_size_bytes", 16))
    crossing_offsets = {int(x) for x in cfg.get("pc128_crossing_offsets", [0x60, 0x70])}

    findings: list[AuditFinding] = []
    for lp in k.loops:
        body_bytes = len(lp.body_insns) * insn_bytes
        header_pc = k.insns[lp.header].addr if 0 <= lp.header < len(k.insns) else lp.header * insn_bytes
        pc_mod = header_pc % 128
        l0_limit = max(128, l0_base_bytes - pc_mod)

        if body_bytes > cliff_bytes:
            findings.append(
                AuditFinding(
                    rule_id="S120-005",
                    severity="high",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=(lp.start, lp.end),
                    insn_indices=[lp.header],
                    title="SM120 L1/L1.5 I-Cache Cliff (Loop > 128 KB)",
                    detail=(
                        f"Hot loop [{lp.start}, {lp.end}) spans {len(lp.body_insns)} instructions "
                        f"({body_bytes:,} bytes > {cliff_bytes:,} byte L1.5 I-cache cliff, Note #003)."
                    ),
                    estimated_impact="-4%..+10% fetch throughput",
                    recommended_pass=None,
                    metadata={
                        "kind": "l15_icache_cliff",
                        "loop_insns": len(lp.body_insns),
                        "loop_bytes": body_bytes,
                        "cliff_bytes": cliff_bytes,
                    },
                )
            )
        elif body_bytes > l0_limit:
            l1_tpc = int(cfg.get("icache_l1_tpc_bytes", 65536))
            over_l1 = body_bytes > l1_tpc
            findings.append(
                AuditFinding(
                    rule_id="S120-005",
                    severity="medium" if over_l1 else "low",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=(lp.start, lp.end),
                    insn_indices=[lp.header],
                    title=(
                        "SM120 64 KB/TPC L1 I-Cache Exceeded"
                        if over_l1
                        else "SM120 4 KiB L0 I-Cache Spill Boundary Exceeded"
                    ),
                    detail=(
                        f"Hot loop [{lp.start}, {lp.end}) spans {len(lp.body_insns)} instructions "
                        f"({body_bytes:,} B > SM120 L0+I-Buffer limit {l0_limit:,} B = "
                        f"{l0_base_bytes} - (PC%128={pc_mod:#x}), RD11 BB-SM120-2.1b; 64 KB/TPC L1)."
                    ),
                    estimated_impact="L0 -> L1 I-cache refill overhead",
                    recommended_pass=None,
                    metadata={
                        "kind": "l1_tpc_icache_exceeded" if over_l1 else "l0_icache_spill",
                        "loop_insns": len(lp.body_insns),
                        "loop_bytes": body_bytes,
                        "l0_limit_bytes": l0_limit,
                        "header_pc_mod_128": pc_mod,
                    },
                )
            )

        # RD11 BB-SM120-2.2 + RD12 GG-P3A: PC % 128 in {0x60, 0x70} crossing loop header
        # Only flag high-IPC non-RAW-stalled loops (blindly aligning RAW-stalled loops regresses -5.96%!)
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
                # Skip RAW-stalled loops (mean_st > 2.5 -> -5.96% regression if blindly padded, RD12 P3A)
                if mean_st <= 2.5 and (w1_pen > 0 or len(lp.body_insns) <= 16):
                    findings.append(
                        AuditFinding(
                            rule_id="S120-005",
                            severity="medium",
                            arch=ctx.arch,
                            kernel=k.name,
                            window=(lp.start, lp.end),
                            insn_indices=[lp.header],
                            title=f"SM120 High-IPC Loop Header Crossing at PC % 128 == {pc_mod:#x}",
                            detail=(
                                f"High-IPC loop [{lp.start}, {lp.end}) (mean_stall={mean_st:.2f}) starts at "
                                f"PC % 128 == {pc_mod:#x} and crosses a 128 B fetch line after {r_head} insn(s) "
                                f"(W=1 penalty max(0, 3 - sum(S_i)) = +{w1_pen}c/it; W=4 +13%..+50% on short "
                                "crossing loops). Align high-IPC headers to PC % 128 == 0 or <= 0x50; NEVER "
                                "pad RAW-stalled loops (-5.96% regression, RD11 BB-2.2, RD12 GG-P3A)."
                            ),
                            estimated_impact=f"+{w1_pen}c/it (W=1, up to +9.5%) / +13..50% (W=4 short loops)",
                            recommended_pass=None,
                            metadata={
                                "kind": "pc128_loop_header_crossing",
                                "header_pc_mod_128": pc_mod,
                                "head_insns_before_cross": r_head,
                                "w1_penalty_cy": w1_pen,
                                "mean_body_stall": round(mean_st, 3),
                            },
                        )
                    )
    return findings


_SM120_CGGTY_VICTIM_OPS = frozenset({"SHFL", "MUFU", "HMMA", "LDS"})


def rule_s120_006_shfl_ffma_yield_lockin(ctx: AuditContext) -> list[AuditFinding]:
    """S120-006: Split-warp `{SHFL, MUFU, HMMA, LDS} || FFMA` greedy CGGTY lock-in (`FFMA` `hi[45]=1` `Y=1`, #023, RD11 CC-3b)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("s120_006", {})
    min_ffma_y1 = int(cfg.get("min_ffma_y1", 4))
    min_shfl_ops = int(cfg.get("min_shfl_ops", 1))

    shfl_idxs = [ins.idx for ins in k.insns if ins.base_op.upper() == "SHFL"]
    victim_idxs = shfl_idxs or [
        ins.idx for ins in k.insns if ins.base_op.upper() in _SM120_CGGTY_VICTIM_OPS
    ]
    if len(victim_idxs) < min_shfl_ops:
        return []
    is_shfl_primary = bool(shfl_idxs)
    victim_ops_present = sorted({k.insns[i].base_op.upper() for i in victim_idxs})

    victim_loops = {
        id(lp)
        for lp in k.loops
        if any(
            k.insns[i].base_op.upper() in ({"SHFL"} if is_shfl_primary else _SM120_CGGTY_VICTIM_OPS)
            for i in lp.body_insns
        )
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
            target_set = {"SHFL"} if is_shfl_primary else _SM120_CGGTY_VICTIM_OPS
            lp_victims = [i for i in lp.body_insns if k.insns[i].base_op.upper() in target_set]
            other_victims = len(victim_idxs) - len(lp_victims)
            split_warp = other_victims > 0 or bool(victim_loops - {id(lp)})
            s1_cnt = sum(
                1 for i in ffma_y1 if k.insns[i].ctrl is not None and k.insns[i].ctrl.stall <= 2
            )
            if is_shfl_primary:
                if not split_warp and len(lp_victims) < max(2, min_shfl_ops):
                    continue
            else:
                # For generalized MUFU/HMMA/LDS co-resident CGGTY starvation (RD11 CC-SM120-3b),
                # require genuine split-warp greedy S<=2 FFMA loops to avoid false positives on fused loops.
                if not split_warp or s1_cnt < min_ffma_y1:
                    continue

            co_label = "SHFL" if is_shfl_primary else "/".join(victim_ops_present)
            findings.append(
                AuditFinding(
                    rule_id="S120-006",
                    severity="high" if split_warp else "medium",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=(lp.start, lp.end),
                    insn_indices=ffma_y1,
                    title=f"SM120 {co_label} || FFMA Greedy CGGTY Lock-In (FFMA hi[45]=1 NO-YIELD)",
                    detail=(
                        f"{len(ffma_y1)} vector FFMA instruction(s) ({s1_cnt} at stall<=2) in loop "
                        f"[{lp.start}, {lp.end}) carry hi[45]=1 (Y=1 / NO-YIELD) alongside "
                        f"{len(victim_idxs)} co-resident {co_label} op(s). On SM120 (Notes #023, #028, "
                        "RD11 CC-SM120-3b), greedy NO-YIELD FFMA warps (CGGTY bit 109=1, stall=1) "
                        "monopolize the SMSP issue slot and 100%-starve co-resident SHFL/MUFU/HMMA/LDS "
                        "warps; clearing bit 45 (yield=0) recovers eta=1.86-1.92 / 96.1% MUFU rate "
                        "(-45.9%..-47.8% wall time in W>=8 split-warp context; note [Y=0, S01] enforces "
                        "a 2.000c floor that regresses solo FFMA -50% at W<=4 and FFMA||UDP -15..-35%)."
                    ),
                    estimated_impact="-45.9%..-47.8% wall time (eta 1.00 -> 1.86-1.92; 96.1% MUFU rate)",
                    recommended_pass="rewrite:sm120-shfl-ffma-y0",
                    metadata={
                        "ffma_y1_count": len(ffma_y1),
                        "ffma_y1_low_stall_count": s1_cnt,
                        "shfl_count": len(shfl_idxs),
                        "victim_ops": victim_ops_present,
                        "victim_count": len(victim_idxs),
                        "split_warp": split_warp,
                    },
                )
            )
    else:
        # Loop-free split-warp CTA with separate SHFL and FFMA blocks
        if is_shfl_primary:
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


_SM120_TRAP715_OPS = frozenset({
    "UTCATOMSWS", "CREDUX", "VIADDMNMX", "FMNMX3", "FFMA2",
})
_SMEM_IMM_OFFSET_RE = re.compile(r"\[\s*[^\]]*?(?:([+-])\s*(0x[0-9a-fA-F]+|\d+))\s*\]")
_SMEM_ABS_OFFSET_RE = re.compile(r"\[\s*(0x[0-9a-fA-F]+|\d+)\s*\]")
_SMEM_REG_RE = re.compile(r"\b(U?R\d+)\b")


def _extract_static_smem_offsets(
    k: Any,
    insns_list: list[SassInsn],
) -> list[int]:
    """Resolve static byte offsets for SMEM operands (from `[base+imm]`, `[imm]`, or `MOV`/`UMOV` consts)."""
    consts: dict[str, int] = {}
    for ins in k.insns:
        if ins.guard == "@!PT":
            continue
        op = ins.base_op.upper()
        if op in ("MOV", "UMOV") and len(ins.operands) >= 2:
            dst = ins.operands[0].strip().upper()
            src = ins.operands[1].strip()
            if src.upper() in ("RZ", "URZ"):
                consts[dst] = 0
            else:
                try:
                    consts[dst] = int(src, 0) & 0xFFFFFFFF
                except ValueError:
                    consts.pop(dst, None)
        else:
            for r in ins.dst_gprs():
                consts.pop(f"R{r}", None)
            for u in ins.dst_ugprs():
                consts.pop(f"UR{u}", None)

    offsets: list[int] = []
    for ins in insns_list:
        for op in ins.operands:
            s = op.strip()
            if "[" not in s or s.lower().startswith(("c[", "desc[", "gdesc[", "idesc[", "tmem[")):
                continue
            m_abs = _SMEM_ABS_OFFSET_RE.search(s)
            if m_abs:
                offsets.append(int(m_abs.group(1), 0))
                break
            imm = 0
            m_off = _SMEM_IMM_OFFSET_RE.search(s)
            if m_off:
                v = int(m_off.group(2), 0)
                imm = -v if m_off.group(1) == "-" else v
            regs = _SMEM_REG_RE.findall(s)
            if regs and all(r.upper() in consts for r in regs):
                base_v = sum(consts[r.upper()] for r in regs)
                offsets.append(max(0, base_v + imm))
                break
            if m_off and imm >= 0:
                offsets.append(imm)
                break
    return offsets


_RAW_HEX128_RE = re.compile(r"^__raw__0x([0-9a-fA-F]{32})$", re.IGNORECASE)


def _is_raw_sm120_w128_word(ins: SassInsn) -> bool:
    """True for raw 128-bit ``UTMALDG.3D.W128`` word (``lo12=0x3b4, dims[81:79]=2, bit 83=1, bit 82=0``)."""
    m = _RAW_HEX128_RE.match(ins.opcode_full.strip())
    if not m:
        return False
    word = int(m.group(1), 16)
    lo = word & ((1 << 64) - 1)
    hi = word >> 64
    return (
        (lo & 0xFFF) == 0x3B4
        and ((hi >> 15) & 0x7) == 2
        and ((hi >> 19) & 1) == 1
        and ((hi >> 18) & 1) == 0
    )


def rule_s120_008_isa_trap715_guards(ctx: AuditContext) -> list[AuditFinding]:
    """S120-008: P0 SM120 ISA Trap 715 & `MUFU.*.BF16x2` Silent-Alias Guards (RD10 Y1/X5, RD11 CC2b, RD13 HH-1d, RD14 LL-11)."""
    from sasskit.audit.rules_common import _extract_imad_hi_rc_gpr

    k = ctx.kernel
    if not k.insns:
        return []

    ufh_ftz_idxs: list[int] = []
    uf2fp_bad_sites: list[dict[str, Any]] = []
    ufmul_inv0_idxs: list[int] = []
    unsupported_op_sites: list[dict[str, Any]] = []
    mufu_f16x2_idxs: list[int] = []
    mufu_bf16x2_idxs: list[int] = []
    w128_trap_idxs: list[int] = []
    imad_hi_odd_rc_sites: list[dict[str, Any]] = []

    for ins in k.insns:
        if ins.guard == "@!PT":
            continue
        op = ins.base_op.upper()

        # 1. UFHADD / UFHFMA with .FTZ (bit 80) or .FMZ (bit 76) -> live Trap 715!
        if op in ("UFHADD", "UFHFMA") and (ins.has_modifier("FTZ") or ins.has_modifier("FMZ")):
            ufh_ftz_idxs.append(ins.idx)

        # 2. UF2FP unused operand non-URZ or .TF32 -> Trap 715 (F16/BF16/E4M3/E5M2 with URZ are LIVE!)
        elif op == "UF2FP":
            if ins.has_modifier("TF32"):
                uf2fp_bad_sites.append({"idx": ins.idx, "opcode": ins.opcode_full, "reason": "tf32_trap715"})
            elif ins.has_modifier("PACK_AB") and len(ins.operands) >= 4:
                if ins.operands[3].strip().upper() != "URZ":
                    uf2fp_bad_sites.append({
                        "idx": ins.idx,
                        "opcode": ins.opcode_full,
                        "reason": f"pack_ab_urc_non_urz ({ins.operands[3].strip()})",
                    })
            elif ins.has_modifier("MERGE_C") and len(ins.operands) >= 2:
                if ins.operands[1].strip().upper() != "URZ":
                    uf2fp_bad_sites.append({
                        "idx": ins.idx,
                        "opcode": ins.opcode_full,
                        "reason": f"merge_c_ura_non_urz ({ins.operands[1].strip()})",
                    })

        # 3. UFMUL with scale=0 (.INVALID0) -> Trap 715
        elif op == "UFMUL" and (ins.has_modifier("INVALID0") or ins.has_modifier("SCALE0")):
            ufmul_inv0_idxs.append(ins.idx)

        # 4. Cross-arch unsupported opcodes on SM120 -> Trap 715 (UVIMNMX & MOV64IUR are LIVE!)
        elif op in _SM120_TRAP715_OPS:
            unsupported_op_sites.append({"idx": ins.idx, "opcode": ins.opcode_full})

        # 5 & 6. Packed MUFU.*.F16x2 -> Trap 715; packed MUFU.*.BF16x2 -> silent FP32-scalar alias!
        elif op == "MUFU":
            if ins.has_modifier("F16X2"):
                mufu_f16x2_idxs.append(ins.idx)
            elif ins.has_modifier("BF16X2"):
                mufu_bf16x2_idxs.append(ins.idx)

        # 7. RD13 HH-SM120-1d: UTMALDG.3D.W128 (0x3b4, bit 82=0, decodes INVALID2) -> Trap 715 on SM120!
        #    (Note: UTMASTG.2D.SCATTER4 [bit 83=1], UTMAPF.L2.2D.GATHER4 [bit 84=1], & UTMALDG.3D.W [bit 82=1] ARE LIVE!)
        elif (
            op == "UTMALDG"
            and (ins.has_modifier("W128") or (ins.has_modifier("3D") and ins.has_modifier("INVALID2")))
        ) or _is_raw_sm120_w128_word(ins):
            w128_trap_idxs.append(ins.idx)

        # 8. RD14 LL-11: IMAD.HI* with odd non-RZ Rc throws unconditional Trap 715!
        elif op == "IMAD" and ins.has_modifier("HI"):
            rc = _extract_imad_hi_rc_gpr(ins)
            if rc is not None and (rc % 2 == 1):
                imad_hi_odd_rc_sites.append({"idx": ins.idx, "opcode": ins.opcode_full, "rc_reg": f"R{rc}"})

    findings: list[AuditFinding] = []
    if ufh_ftz_idxs:
        findings.append(
            AuditFinding(
                rule_id="S120-008",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(ufh_ftz_idxs[0], ufh_ftz_idxs[-1] + 1),
                insn_indices=ufh_ftz_idxs,
                title="P0 SM120 UFHADD/UFHFMA .FTZ/.FMZ Unconditional Trap 715",
                detail=(
                    f"{len(ufh_ftz_idxs)} UFHADD/UFHFMA instruction(s) set .FTZ (bit 80) or .FMZ "
                    "(bit 76). Even though nvdisasm 13.4 decodes them, live SM120 silicon throws "
                    "CUDA_ERROR_ILLEGAL_INSTRUCTION (715); clear both bits (RD10 Y-SM120-1a)."
                ),
                estimated_impact="Fatal Trap 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION)",
                recommended_pass=None,
                metadata={"kind": "ufh_ftz_fmz_trap715", "count": len(ufh_ftz_idxs)},
            )
        )

    if uf2fp_bad_sites:
        idxs = [int(s["idx"]) for s in uf2fp_bad_sites]
        findings.append(
            AuditFinding(
                rule_id="S120-008",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="P0 SM120 UF2FP Unused-Operand Non-URZ or .TF32 Trap 715",
                detail=(
                    f"{len(uf2fp_bad_sites)} UF2FP instruction(s) violate SM120 decode legality "
                    f"({uf2fp_bad_sites[0]['reason']}). On SM120, UF2FP.{{F16,BF16,E4M3,E5M2}} are live "
                    "and bit-exact ONLY when URc==URZ on PACK_AB and URa==URZ on MERGE_C; .TF32 and "
                    "non-URZ unused operands throw Trap 715 (RD10 Y-SM120-1c)."
                ),
                estimated_impact="Fatal Trap 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION)",
                recommended_pass=None,
                metadata={"kind": "uf2fp_illegal_trap715", "count": len(idxs), "sites": uf2fp_bad_sites[:32]},
            )
        )

    if ufmul_inv0_idxs:
        findings.append(
            AuditFinding(
                rule_id="S120-008",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(ufmul_inv0_idxs[0], ufmul_inv0_idxs[-1] + 1),
                insn_indices=ufmul_inv0_idxs,
                title="P0 SM120 UFMUL scale=0 (.INVALID0) Trap 715",
                detail=(
                    f"{len(ufmul_inv0_idxs)} UFMUL instruction(s) encode scale=0 (.INVALID0), "
                    "which triggers Trap 715 on SM120 (valid scales are sc=1..7: .D8..M8, RD10 Y-SM120-1b)."
                ),
                estimated_impact="Fatal Trap 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION)",
                recommended_pass=None,
                metadata={"kind": "ufmul_invalid0_trap715", "count": len(ufmul_inv0_idxs)},
            )
        )

    if unsupported_op_sites:
        idxs = [int(s["idx"]) for s in unsupported_op_sites]
        ops = sorted({str(s["opcode"]) for s in unsupported_op_sites})[:6]
        findings.append(
            AuditFinding(
                rule_id="S120-008",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="P0 SM120 Unsupported B300/Data-Center Opcode Trap 715",
                detail=(
                    f"{len(idxs)} instruction(s) ({', '.join(ops)}) are unsupported on SM120 "
                    "(UTCATOMSWS, CREDUX, VIADDMNMX, FMNMX3, FFMA2 [0x249]) and unconditionally "
                    "trigger Trap 715 (RD10 X5/Y1c, RD11 CC2b; note UVIMNMX & MOV64IUR ARE live)."
                ),
                estimated_impact="Fatal Trap 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION)",
                recommended_pass=None,
                metadata={
                    "kind": "sm120_unsupported_opcode_trap715",
                    "count": len(idxs),
                    "opcodes": ops,
                },
            )
        )

    if mufu_f16x2_idxs:
        findings.append(
            AuditFinding(
                rule_id="S120-008",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(mufu_f16x2_idxs[0], mufu_f16x2_idxs[-1] + 1),
                insn_indices=mufu_f16x2_idxs,
                title="P0 SM120 Packed MUFU.*.F16x2 Unconditional Trap 715",
                detail=(
                    f"{len(mufu_f16x2_idxs)} packed MUFU.*.F16x2 instruction(s) detected on SM120. "
                    "All 8 packed MUFU.*.F16x2 encodings trap rc=715 on SM120 silicon (use scalar "
                    "MUFU.*.F32 or live scalar MUFU.*.F16, RD11 CC-SM120-2b)."
                ),
                estimated_impact="Fatal Trap 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION)",
                recommended_pass=None,
                metadata={"kind": "mufu_f16x2_trap715", "count": len(mufu_f16x2_idxs)},
            )
        )

    if mufu_bf16x2_idxs:
        findings.append(
            AuditFinding(
                rule_id="S120-008",
                severity="high",
                arch=ctx.arch,
                kernel=k.name,
                window=(mufu_bf16x2_idxs[0], mufu_bf16x2_idxs[-1] + 1),
                insn_indices=mufu_bf16x2_idxs,
                title="SM120 Packed MUFU.*.BF16x2 Silent FP32-Scalar Alias Hazard",
                detail=(
                    f"{len(mufu_bf16x2_idxs)} packed MUFU.*.BF16x2 instruction(s) detected on SM120. "
                    "All 8 MUFU.*.BF16x2 encodings silently alias FP32 scalar execution on SM120 "
                    "(and FlashAttention EX2.BF16x2 regresses -3.81% TDP / +7.11% energy; use "
                    "FP32 MUFU.EX2 or live scalar MUFU.*.BF16, RD11 CC-SM120-2b/3d)."
                ),
                estimated_impact="Silent numerical corruption (FP32 alias) / -3.81% FA TDP regression",
                recommended_pass=None,
                metadata={"kind": "mufu_bf16x2_fp32_alias", "count": len(mufu_bf16x2_idxs)},
            )
        )

    if w128_trap_idxs:
        findings.append(
            AuditFinding(
                rule_id="S120-008",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(w128_trap_idxs[0], w128_trap_idxs[-1] + 1),
                insn_indices=w128_trap_idxs,
                title="P0 SM120 UTMALDG.3D.W128 Unconditional Trap 715 (B300-Exclusive Engine)",
                detail=(
                    f"{len(w128_trap_idxs)} UTMALDG.3D.W128 (0x3b4, bit 82=0 / INVALID2) instruction(s) "
                    "detected on SM120. UTMALDG.3D.W128 is B300/SM100-exclusive and unconditionally "
                    "throws CUDA_ERROR_ILLEGAL_INSTRUCTION (715) on SM120 under both MODE_W & MODE_W128 "
                    "(RD13 HH-SM120-1d; use legal UTMALDG.3D.W [bit 82=1]. Note: UTMASTG.2D.SCATTER4 "
                    "[bit 83=1] & UTMAPF.L2.2D.GATHER4 [bit 84=1] ARE 100% LIVE on SM120!)."
                ),
                estimated_impact="Fatal Trap 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION)",
                recommended_pass=None,
                metadata={"kind": "sm120_utmaldg_w128_trap715", "count": len(w128_trap_idxs)},
            )
        )

    if imad_hi_odd_rc_sites:
        idxs = [int(s["idx"]) for s in imad_hi_odd_rc_sites]
        s0 = imad_hi_odd_rc_sites[0]
        findings.append(
            AuditFinding(
                rule_id="S120-008",
                severity="critical",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="P0 SM120 IMAD.HI* Odd Non-RZ Rc Unconditional Trap 715",
                detail=(
                    f"{len(idxs)} IMAD.HI* instruction(s) on SM120 pass an odd non-RZ Rc "
                    f"(e.g. `{s0['opcode']}` with Rc={s0['rc_reg']} at insn {s0['idx']}). IMAD.HI.U32 "
                    "requires an even Rc register pair R[c+1:c] or RZ and throws "
                    "CUDA_ERROR_ILLEGAL_INSTRUCTION (715) on odd non-RZ Rc (RD14 LL-11; mirrors COM-031)."
                ),
                estimated_impact="Fatal Trap 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION)",
                recommended_pass=None,
                metadata={"kind": "imad_hi_odd_rc_trap715", "count": len(idxs), "sites": imad_hi_odd_rc_sites[:32]},
            )
        )

    return findings


def rule_s120_009_bifurcated_l2_128b(ctx: AuditContext) -> list[AuditFinding]:
    """S120-009: SM120 Bifurcated `L2::128B` Policy (`32 B` Default, Sparse Gather Trap, & `GATHER4` `L2::64B`/`128B` Traps, RD11-RD13)."""
    k = ctx.kernel
    if not k.insns:
        return []

    findings: list[AuditFinding] = []

    ltc128_loads = [
        ins
        for ins in k.insns
        if ins.guard != "@!PT"
        and ins.base_op.upper() == "LDG"
        and ins.has_modifier("LTC128B")
    ]
    # Detect indirect/sparse gather pattern: address GPR of LDG.*.LTC128B is fed by a prior LDG/LDS/ATOM
    # in the same block or loop (MoE / sparse KV gather where L2::128B loses -17.3..-24.0% BW & +20.7..+32.5% pJ/B!)
    indirect_idxs: list[int] = []
    for ins in ltc128_loads:
        addr_gprs = set(ins.src_gprs())
        if not addr_gprs:
            continue
        blk = k.block_of(ins.idx)
        lo = blk.start if blk is not None else max(0, ins.idx - 16)
        tainted: set[int] = set()
        for p in range(lo, ins.idx):
            pi = k.insns[p]
            pop = pi.base_op.upper()
            if pop in ("LDG", "LDS", "LDSM", "LDL", "ATOMG", "ATOMS"):
                tainted.update(pi.dst_gprs())
            elif set(pi.src_gprs()) & tainted:
                tainted.update(pi.dst_gprs())
            else:
                tainted.difference_update(pi.dst_gprs())
        if addr_gprs & tainted:
            indirect_idxs.append(ins.idx)

    if indirect_idxs:
        in_loop = any(k.loop_of(i) is not None for i in indirect_idxs)
        findings.append(
            AuditFinding(
                rule_id="S120-009",
                severity="high" if in_loop else "medium",
                arch=ctx.arch,
                kernel=k.name,
                window=(indirect_idxs[0], indirect_idxs[-1] + 1),
                insn_indices=sorted(indirect_idxs),
                title="SM120 LDG.*.LTC128B on Sparse/Indirect Gather (-17.3..-24.0% BW Trap)",
                detail=(
                    f"{len(indirect_idxs)} indirect/sparse LDG.*.LTC128B gather(s) detected on SM120. "
                    "SM120 defaults to 32 B L2 fetches: while LTC128B accelerates regular strided/transposed "
                    "cold streams 2.10-3.00x (+180.7%), on sparse zero-reuse random MoE/KV gathers "
                    "(TrueRand32) it over-fetches 4x sectors, regressing -17.3%..-24.0% BW and "
                    "+20.7%..+32.5% pJ/B (MemU 33% -> 97.6%, RD11 AA-SM120-4B, RD12 GG-P4). Drop .LTC128B "
                    "on sparse gathers (and prefer LDG.E.NA over LDG.E.STRONG.GPU for +12.7% BW)."
                ),
                estimated_impact="+17.3..24.0% BW / -20.7..32.5% pJ/B by dropping LTC128B on sparse gathers",
                recommended_pass=None,
                metadata={
                    "kind": "sm120_sparse_ltc128b_trap",
                    "count": len(indirect_idxs),
                    "in_loop": in_loop,
                },
            )
        )

    # RD13 HH-SM120-2e: SM120 GATHER4 L2::64B (+5.77% pJ/B, MemU 48.2%->95.9%) & L2::128B (-7.74% BW, +21.71% pJ/B) traps
    g4_promo_sites: list[dict[str, Any]] = []
    for ins in k.insns:
        if ins.guard == "@!PT" or ins.base_op.upper() != "UTMALDG" or not ins.has_modifier("GATHER4"):
            continue
        if ins.has_modifier("LTC128B") or ins.has_modifier("L2_128B"):
            g4_promo_sites.append({"idx": ins.idx, "opcode": ins.opcode_full, "promo": "L2::128B", "pj_pct": 21.71})
        elif ins.has_modifier("LTC64B") or ins.has_modifier("L2_64B"):
            g4_promo_sites.append({"idx": ins.idx, "opcode": ins.opcode_full, "promo": "L2::64B", "pj_pct": 5.77})

    if g4_promo_sites:
        idxs = [int(s["idx"]) for s in g4_promo_sites]
        has_128 = any(s["promo"] == "L2::128B" for s in g4_promo_sites)
        findings.append(
            AuditFinding(
                rule_id="S120-009",
                severity="high" if has_128 else "medium",
                arch=ctx.arch,
                kernel=k.name,
                window=(idxs[0], idxs[-1] + 1),
                insn_indices=idxs,
                title="SM120 TMA GATHER4 L2::{64B,128B} Promotion Energy/BW Trap",
                detail=(
                    f"{len(g4_promo_sites)} SM120 UTMALDG.2D.GATHER4 op(s) request L2::64B or L2::128B "
                    "promotion. Unlike B300's GATHER4_L2_64B shrink win (-22.4% pJ/B), SM120 defaults to "
                    "32 B fetches: on random 32 B Cold-GDDR7 GATHER4 (482.8 GB/s NONE), L2::64B doubles "
                    "MemU (48.2%->95.9%) and inflates pJ/B +5.77%, while L2::128B degrades -7.74% BW and "
                    "+21.71% pJ/B (MemU->99.6%, RD13 HH-SM120-2e). Use L2::NONE on SM120 GATHER4 (or "
                    "LDGSTS/LDG_CG at 32 B [618.7 GB/s]; use GATHER4 at >= 128 B [1,776-1,961 GB/s])."
                ),
                estimated_impact="-5.77%..-21.71% pJ/B by switching SM120 GATHER4 to L2::NONE",
                recommended_pass=None,
                metadata={
                    "kind": "sm120_gather4_l2_promo_trap",
                    "count": len(g4_promo_sites),
                    "sites": g4_promo_sites[:16],
                },
            )
        )

    return findings


def _is_bar_sync_insn(ins: SassInsn) -> bool:
    return ins.guard != "@!PT" and ins.base_op.upper() == "BAR" and ins.has_modifier("SYNC")


def _has_async_smem_overlap(k: Any, a_ops: list[SassInsn], w_ops: list[SassInsn]) -> bool:
    """True iff async SMEM ops ``a_ops`` and warp SMEM ops ``w_ops`` can execute in the same barrier epoch.

    Prologue ``LDGSTS`` and epilogue ``STS`` separated by ``BAR.SYNC`` across different
    epochs are NOT treated as concurrent overlap. Overlap requires:
    1. Same basic block & same intra-block ``BAR.SYNC`` epoch, OR
    2. A barrier-free CFG path from ``a_op`` to ``w_op`` (or ``w_op`` to ``a_op``), OR
    3. Mutually unreachable warp-specialized branches entering ``a_op`` and ``w_op``
       barrier-free from a common divergence block (same barrier epoch).
    """
    if not (a_ops and w_ops):
        return False

    if not k.blocks:
        # Fallback when CFG blocks are unavailable: check single straight-line span
        epoch = 0
        a_epochs: set[int] = set()
        w_epochs: set[int] = set()
        a_set = {x.idx for x in a_ops}
        w_set = {x.idx for x in w_ops}
        for ins in k.insns:
            if _is_bar_sync_insn(ins):
                epoch += 1
                continue
            if ins.idx in a_set:
                a_epochs.add(epoch)
            if ins.idx in w_set:
                w_epochs.add(epoch)
        return bool(a_epochs & w_epochs)

    blk_by_id = {b.id: b for b in k.blocks}
    blk_bars: dict[int, list[int]] = {}
    for b in k.blocks:
        blk_bars[b.id] = [
            idx for idx in range(b.start, b.end) if _is_bar_sync_insn(k.insns[idx])
        ]

    def _op_epoch(ins: SassInsn) -> tuple[int, int, int] | None:
        b = k.block_of(ins.idx)
        if b is None:
            return None
        bars = blk_bars[b.id]
        ep = sum(1 for bi in bars if bi < ins.idx)
        return (b.id, ep, len(bars))

    a_locs = [loc for x in a_ops if (loc := _op_epoch(x)) is not None]
    w_locs = [loc for x in w_ops if (loc := _op_epoch(x)) is not None]
    if not (a_locs and w_locs):
        return False

    # 1. Same basic block, same barrier epoch (no BAR.SYNC between them)
    a_blk_ep = {(bid, ep) for bid, ep, _ in a_locs}
    w_blk_ep = {(bid, ep) for bid, ep, _ in w_locs}
    if a_blk_ep & w_blk_ep:
        return True

    # Helper: blocks reachable at entry (epoch 0) from exit of `start_bids` without crossing BAR.SYNC
    def _bar_free_entry_reach(start_bids: set[int]) -> set[int]:
        visited: set[int] = set()
        stack: list[int] = []
        for sbid in start_bids:
            blk = blk_by_id.get(sbid)
            if blk is None:
                continue
            for succ_id in blk.succ:
                if succ_id not in visited:
                    visited.add(succ_id)
                    stack.append(succ_id)
        while stack:
            u = stack.pop()
            if blk_bars.get(u):
                # u has a BAR.SYNC inside it, so barrier-free flow stops inside u
                continue
            ublk = blk_by_id.get(u)
            if ublk is None:
                continue
            for succ_id in ublk.succ:
                if succ_id not in visited:
                    visited.add(succ_id)
                    stack.append(succ_id)
        return visited

    # 2. Direct barrier-free CFG reachability a -> w or w -> a (same loop or same non-loop epoch)
    a_exit_blks = {bid for bid, ep, nb in a_locs if ep == nb}
    w_entry_blks = {bid for bid, ep, _ in w_locs if ep == 0}
    if a_exit_blks and w_entry_blks and (_bar_free_entry_reach(a_exit_blks) & w_entry_blks):
        return True

    w_exit_blks = {bid for bid, ep, nb in w_locs if ep == nb}
    a_entry_blks = {bid for bid, ep, _ in a_locs if ep == 0}
    if w_exit_blks and a_entry_blks and (_bar_free_entry_reach(w_exit_blks) & a_entry_blks):
        return True

    # 3. Mutually unreachable warp-specialized branches entering a_op & w_op in the same barrier epoch
    if not (a_entry_blks and w_entry_blks):
        return False

    full_reach_cache: dict[int, set[int]] = {}

    def _full_reach(start_bid: int) -> set[int]:
        cached = full_reach_cache.get(start_bid)
        if cached is not None:
            return cached
        vis: set[int] = set()
        st = [start_bid]
        while st:
            u = st.pop()
            ublk = blk_by_id.get(u)
            if ublk is None:
                continue
            for succ_id in ublk.succ:
                if succ_id not in vis:
                    vis.add(succ_id)
                    st.append(succ_id)
        full_reach_cache[start_bid] = vis
        return vis

    # Precompute for each divergence block u the set of blocks reachable barrier-free from u's exit
    div_reach: dict[int, set[int]] = {}
    for b in k.blocks:
        if len(b.succ) >= 2:
            div_reach[b.id] = _bar_free_entry_reach({b.id})

    for ab in a_entry_blks:
        reach_a = _full_reach(ab)
        for wb in w_entry_blks:
            if ab == wb:
                continue
            # Sequentially ordered blocks (e.g. prologue -> BAR.SYNC -> epilogue) are NOT concurrent!
            if wb in reach_a or ab in _full_reach(wb):
                continue
            if any(ab in rset and wb in rset for rset in div_reach.values()):
                return True

    return False


def rule_s120_010_tma_smem_64k_partition(ctx: AuditContext) -> list[AuditFinding]:
    """S120-010: SM120 Dual-Half Async TMA SMEM Partition (`bit 16 / 64 KiB`, `0x10000`, RD12 EE-SM120-3A, GG-P1)."""
    k = ctx.kernel
    if not k.insns:
        return []

    cfg = ctx.laws.get("s120_010", {})
    part_bytes = int(cfg.get("smem_partition_bytes", 65536))  # 0x10000 (bit 16)

    # A kernel whose known SMEM footprint is strictly below 64 KiB cannot split across bit 16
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
        ("W+W", async_w, warp_w, "+47.1% BW / -31.6% pJ/B (146.7 B/cy cross-half)"),
        ("R+R", async_r, warp_r, "+7.9..11.1% BW / -5.2..-6.3% fJ/FLOP (156.6 B/cy cross-half)"),
    ):
        if not _has_async_smem_overlap(k, a_ops, w_ops):
            continue
        a_offs = _extract_static_smem_offsets(k, a_ops)
        w_offs = _extract_static_smem_offsets(k, w_ops)
        same_half_conflict = False
        if a_offs and w_offs:
            a_halves = {(o // part_bytes) & 1 for o in a_offs}
            w_halves = {(o // part_bytes) & 1 for o in w_offs}
            same_half_conflict = bool(a_halves & w_halves)
        elif k.shared_bytes > part_bytes:
            # > 64 KiB warp-specialized kernel with same-direction overlap and no static cross-half proof
            same_half_conflict = True

        if same_half_conflict:
            idxs = sorted({x.idx for x in a_ops[:4]} | {x.idx for x in w_ops[:4]})
            has_g4_s4 = any(x.has_modifier("GATHER4") or x.has_modifier("SCATTER4") for x in a_ops)
            g4_note = (
                " Holds identically for GATHER4+STS.128 (+96.0% Warp / +63.4% TOT) & "
                "LIVE_SCATTER4+LDSM.x4 (+92.9% Warp / +62.1% TOT); align swizzled bases to 256/512/1024 B "
                "to prevent 0x080 phase-shift corruption (RD13 HH-SM120-2c/4b)."
                if has_g4_s4
                else " Also applies to GATHER4/SCATTER4 (+62-63% TOT); align swizzled bases to 256/512/1024 B (0x080 trap)."
            )
            findings.append(
                AuditFinding(
                    rule_id="S120-010",
                    severity="high" if direction == "W+W" else "medium",
                    arch=ctx.arch,
                    kernel=k.name,
                    window=(idxs[0], idxs[-1] + 1),
                    insn_indices=idxs,
                    title=f"SM120 Same-Half Async TMA+Warp {direction} SMEM Arbiter Contention (Split at bit 16 / 64 KiB)",
                    detail=(
                        f"Detected async {direction} overlap ({len(a_ops)} TMA/LDGSTS + {len(w_ops)} "
                        "warp SMEM op(s)) colliding in the same 64 KiB SMEM half on SM120. SM120 "
                        "splits SMEM physically at bit 16 / 64 KiB (0x10000) into two independent "
                        f"TMA/LDGSTS arbiters: stage TMA and warp tiles on opposite sides of 0x10000 "
                        f"for {gain_str} (opposite-direction W+R needs no split; async warp-spec "
                        f"required — sync __syncthreads() is -0.01% NULL, RD12 EE-SM120-3A / GG-P1).{g4_note}"
                    ),
                    estimated_impact=gain_str,
                    recommended_pass=None,
                    metadata={
                        "kind": "sm120_tma_smem_64k_same_half",
                        "direction": direction,
                        "partition_bit": 16,
                        "partition_bytes": part_bytes,
                        "has_gather4_or_scatter4": has_g4_s4,
                        "async_offsets": a_offs[:16],
                        "warp_offsets": w_offs[:16],
                    },
                )
            )

    return findings


SM120_RULES = (
    ("S120-001", rule_s120_001_port_b_overload),
    ("S120-002", rule_s120_002_missing_enl2),
    ("S120-003", rule_s120_003_streaming_evict_first),
    ("S120-004", rule_s120_004_hmma_yield_polarization),
    ("S120-005", rule_s120_005_icache_cliff),
    ("S120-006", rule_s120_006_shfl_ffma_yield_lockin),
    ("S120-007", rule_s120_007_stg_cs_ef_gddr7_spill),
    ("S120-008", rule_s120_008_isa_trap715_guards),
    ("S120-009", rule_s120_009_bifurcated_l2_128b),
    ("S120-010", rule_s120_010_tma_smem_64k_partition),
)
