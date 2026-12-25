"""Comprehensive unit tests for RD13 (Wave 9: Fronts HH, II, JJ) Blackwell silicon laws in `sasskit`.

Covers every Gate-3 Red-Team certified P0/P1/P2 audit rule, Gate-1 fail-closed soundness check,
physics constant, TOML threshold, and analytical model with positive triggers, boundary cliffs,
clean negative controls, and explicit anti-KILLED checks (strictly excluding KILLED claim II-12:
B300 per-lane S2R >= 2/SM!):
  - Registry & TOML sanity (56 rules: 27 COM + 10 S120 + 19 S103A) + anti-KILLED invariants.
  - P0 COM-024: CS2R.64 symmetric lo=6/hi=6 S<=5 stale-read guard (SM120 & B300) +
    SM120 CS2UR.32/64 consumer-pipe stale-read guard (4c UIADD3 vs 6c UMOV / MOV R,UR).
  - P0 S103-016 B300 CS2UR absent/illegal guard + P0 S120-008 SM120 UTMALDG.3D.W128 Trap 715
    (while whitelisting live SM120 UTMASTG.2D.SCATTER4 & UTMAPF.L2.2D.GATHER4!).
  - P0 COM-025: Ungated USETMAXREG.TRY_ALLOC spin-wait power leak (+21-44 W) &
    3-WG CTAPOOL = 504 cap (while allowing 4-WG 512/512).
  - P0 COM-026: BAR 0 partial-count Trap 715, 20-bit mbarrier.expect_tx (>= 2^20 -> rc=719),
    SM120 NANOSLEEP.SYNCS (+25.1 W) & test_wait livelock, BAR.RED.POPC 4-warp SMSP staircase,
    pure-warp mbarrier energy advisory, & B300 reg-count BAR.SYNC (-12c imm win).
  - P0 COM-027: TMA boxDim[1]!=1 Trap 715, UTMASTG/SCATTER4 negative coord r<0 Trap 715,
    128 B SMEM align Trap 716, 0x080 absolute-SMEM swizzle phase-shift guard, & illegal
    swizzle directions (FLIP_8B S2G / ATOM_64B G2S -> Trap 715) + 7-mode involution checks.
  - P1 S120-009 / S103-009 GATHER4 L2 promotion inversion, S120-010 / S103-019 GATHER4/SCATTER4
    cross-half contention, & S103-015 tcgen05.relinquish_alloc_permit advisory.
  - P1/P2 Physics (`sasskit.physics`): SPECIAL_REG_PHYSICS, BARRIER_PHYSICS, USETMAXREG_PHYSICS,
    TMA_ADVANCED_PHYSICS, TMA_SWIZZLE_MODES, B300_TCGEN05_PRODUCTION_PAYOFFS, and closed-form
    latency / energy / occupancy / DVFS models.
"""

from __future__ import annotations

import pytest

from sasskit.audit.engine import AuditEngine, load_laws
from sasskit.audit.rules_common import (
    COMMON_RULES,
    TMA_SWIZZLE_MIN_ALIGN,
    count_rd8_p0_soundness_violations,
    tma_swizzle_physical_addr,
    validate_tma_gather4_scatter4_boxdim,
    validate_tma_swizzle_alignment,
)
from sasskit.audit.rules_sm103a import SM103A_RULES
from sasskit.audit.rules_sm120 import SM120_RULES
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.ir.model import parse_frozen_sass
from sasskit.physics import (
    B300_PJ_DYN_WARP,
    B300_TCGEN05_PRODUCTION_PAYOFFS,
    BARRIER_PHYSICS,
    L2_PROMOTION_LAWS,
    SM120_PJ_DYN_WARP,
    SPECIAL_REG_PHYSICS,
    TMA_ADVANCED_PHYSICS,
    TMA_SWIZZLE_MODES,
    USETMAXREG_PHYSICS,
    HistoryContext,
    PhysicsDVFSParams,
    PhysicsDVFSPredictor,
    bar_red_popc_latency_cycles,
    bar_red_popc_staircase_tier,
    bar_sync_latency_cycles,
    estimate_insn_pj_dyn,
    extract_features,
    predict_b300_bit17_epilogue_payoff,
    predict_b300_ltc64b_payoff,
    predict_b300_tcgen05_relinquish_payoff,
    tma_g2s_port_b_per_cy,
    usetmaxreg_dec_latency_cycles,
    usetmaxreg_inc_latency_cycles,
    usetmaxreg_round_granule,
)


def _offline_engine(*, rules: set[str] | None = None) -> AuditEngine:
    bridge = CubitBridge(module=None, allow_cli_fallback=False)
    bridge._explicit_module = True
    bridge._mod = None
    return AuditEngine(bridge=bridge, enabled_rules=rules)


# ===========================================================================
# 1. Registry, TOML Sanity (56 Rules RD1-RD13) & Strict Anti-KILLED Invariants
# ===========================================================================


def test_rd13_rule_registry_toml_laws_and_anti_killed_invariants() -> None:
    assert len(COMMON_RULES) == 27
    assert len(SM120_RULES) == 10
    assert len(SM103A_RULES) == 19
    assert len(COMMON_RULES) + len(SM120_RULES) + len(SM103A_RULES) == 56

    common_ids = {rid for rid, _ in COMMON_RULES}
    assert {"COM-024", "COM-025", "COM-026", "COM-027"} <= common_ids

    l120 = load_laws("sm_120")
    assert l120["common"]["cs2r_32_floor"] == 4
    assert l120["common"]["cs2r_64_floor"] == 6
    assert l120["common"]["cs2ur_present"] is True
    assert l120["common"]["cs2ur_udp_alu_floor"] == 4
    assert l120["common"]["cs2ur_non_alu_floor"] == 6
    assert l120["common"]["s2r_uni_lat_cy"] == pytest.approx(25.0)
    assert l120["common"]["s2r_lane_lat_cy"] == pytest.approx(27.0)
    assert l120["common"]["s2ur_lat_cy"] == pytest.approx(35.0)
    assert l120["common"]["usetmaxreg_dec_cy"] == pytest.approx(60.0)
    assert l120["common"]["usetmaxreg_inc_base_cy"] == pytest.approx(37.0)
    assert l120["common"]["usetmaxreg_3wg_ctapool_cap"] == 504
    assert l120["common"]["bar_controller_arrivals_per_cy_sm"] == pytest.approx(0.50)
    assert l120["s120_008"]["forbid_utmaldg_w128"] is True
    assert l120["s120_008"]["allow_live_scatter4"] is True
    assert l120["s120_008"]["allow_live_utmapf_gather4"] is True
    assert l120["tma"]["syncs_arrive_trans64_tma_slots"] == 0
    assert l120["tma"]["queue_physical_entries"] == 14
    assert l120["tma"]["issue_skid_latch"] == 1
    assert l120["tma"]["gather4_slot_drop_min_row_bytes"] == 256
    assert l120["tma"]["g2s_port_b_per_cy_sm"] == pytest.approx(31.8)
    assert l120["tma"]["swizzle_cost_pct"] == pytest.approx(0.0)

    l103 = load_laws("sm_103a")
    assert l103["common"]["cs2r_32_floor"] == 4
    assert l103["common"]["cs2r_64_floor"] == 6
    assert l103["common"]["cs2ur_present"] is False
    assert l103["common"]["s2r_uni_lat_cy"] == pytest.approx(25.0)
    assert l103["common"]["s2r_lane_lat_cy"] == pytest.approx(32.0)
    assert l103["common"]["s2ur_lat_cy"] == pytest.approx(35.0)
    assert l103["common"]["s2r_pipe_wops_per_cy_sm"] == pytest.approx(0.50)
    assert l103["common"]["usetmaxreg_dec_cy"] == pytest.approx(53.0)
    assert l103["common"]["usetmaxreg_inc_base_cy"] == pytest.approx(22.0)
    assert l103["common"]["usetmaxreg_3wg_ctapool_cap"] == 504
    assert l103["s103_016"]["forbid_cs2ur"] is True
    assert l103["s103_016"]["allow_live_w128"] is True
    assert l103["tma"]["syncs_arrive_trans64_tma_slots"] == 0
    assert l103["tma"]["tma2d_queue_slots"] == 128
    assert l103["tma"]["gather4_queue_slots_min"] == 120
    assert l103["tma"]["gather4_queue_slots_max"] == 122
    assert l103["tma"]["g2s_port_b_per_cy_sm"] == pytest.approx(125.9)
    assert l103["tma"]["oob100_c128_gbs"] == pytest.approx(23904.7)
    assert l103["tma"]["swizzle_cost_pct"] == pytest.approx(0.0)

    # ANTI-KILLED INVARIANT (II-12 KILLED!):
    # B300 per-lane S2R MUST NEVER be >= 2.0/SM or faster than uniform S2R!
    b300_sr = SPECIAL_REG_PHYSICS["b300"]
    assert b300_sr["s2r_lane_wops_per_cy_sm"] == pytest.approx(0.500)
    assert b300_sr["s2r_uni_wops_per_cy_sm"] == pytest.approx(0.500)
    assert b300_sr["s2r_lane_lat_cy"] == pytest.approx(32.0)
    assert b300_sr["s2r_lane_lat_cy"] > b300_sr["s2r_uni_lat_cy"]
    assert b300_sr["s2r_lane_serializes_with_lds"] is True
    assert b300_sr["cs2ur_present"] is False
    assert "CS2UR" not in B300_PJ_DYN_WARP


# ===========================================================================
# 2. P0 COM-024: CS2R.64 Symmetric lo=6/hi=6 & SM120 CS2UR Consumer-Pipe Split
# ===========================================================================


@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_024_cs2r64_symmetric_lo6_hi6_and_cs2r32_gate1(arch: str) -> None:
    eng = _offline_engine(rules={"COM-024"})

    # Positive 1: CS2R.64 S=5 into R_lo -> CRITICAL + Gate-1
    bad_lo = """
.entry cs2r64_lo_s5
    [B------:R-:W-:-:S05] CS2R R6, SR_GLOBALTIMERLO ;
    [B------:R-:W-:Y:S04] MOV R8, R6 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_lo = eng.audit_sass(bad_lo, arch=arch)
    assert len(rep_lo.findings) == 1
    assert rep_lo.findings[0].severity == "critical"
    assert rep_lo.findings[0].metadata["kind"] == "cs2r64_stale_read"
    assert rep_lo.findings[0].metadata["hazards"][0]["half"] == "lo"
    k_lo = parse_frozen_sass(bad_lo, arch=arch)[0]
    assert "COM-024:cs2r64_stale_read" in count_rd8_p0_soundness_violations(k_lo, arch)

    # Positive 2: CS2R.64 S=5 into R_hi (Rd+1 = R7!) -> CRITICAL (100% symmetric lo=6/hi=6!)
    bad_hi = """
.entry cs2r64_hi_s5
    [B------:R-:W-:Y:S05] CS2R R6, SR_GLOBALTIMERLO ;
    [B------:R-:W-:Y:S04] IADD3 R8, PT, PT, R7, RZ, RZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_hi = eng.audit_sass(bad_hi, arch=arch)
    assert len(rep_hi.findings) == 1
    assert rep_hi.findings[0].severity == "critical"
    assert rep_hi.findings[0].metadata["hazards"][0]["half"] == "hi"
    k_hi = parse_frozen_sass(bad_hi, arch=arch)[0]
    assert "COM-024:cs2r64_stale_read" in count_rd8_p0_soundness_violations(k_hi, arch)

    # Clean negative 1: CS2R.64 at S=6 reading BOTH R_lo and R_hi -> 0 findings!
    clean_64 = """
.entry cs2r64_s6_clean
    [B------:R-:W-:-:S06] CS2R R6, SR_GLOBALTIMERLO ;
    [B------:R-:W-:Y:S04] MOV R8, R6 ;
    [B------:R-:W-:Y:S04] LOP3.LUT R9, R7, R8, RZ, 0xc0, !PT ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_64, arch=arch).findings == []

    # Positive 3 & Clean negative 2: CS2R.32 at S=3 -> CRITICAL; at S=4 -> CLEAN!
    bad_32 = """
.entry cs2r32_s3
    [B------:R-:W-:-:S03] CS2R.32 R6, SR_CLOCKLO ;
    [B------:R-:W-:Y:S04] MOV R8, R6 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_32 = eng.audit_sass(bad_32, arch=arch)
    assert len(rep_32.findings) == 1 and rep_32.findings[0].metadata["kind"] == "cs2r32_stale_read"
    assert eng.audit_sass(bad_32.replace(":S03]", ":S04]"), arch=arch).findings == []


def test_com_024_sm120_cs2ur_consumer_pipe_split_4c_uiadd3_vs_6c_umov_mov() -> None:
    eng = _offline_engine(rules={"COM-024"})

    # Clean negative 1: SM120 CS2UR.32/64 -> UIADD3 at S=4 (UDP ALU bypass!) -> 0 findings!
    clean_uiadd3 = """
.entry cs2ur_uiadd3_s4
    [B------:R-:W-:-:S04] CS2UR UR4, SR_GLOBALTIMERLO ;
    [B------:R-:W-:Y:S04] UIADD3 UR6, UPT, UPT, UR4, UR5, URZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_uiadd3, arch="sm_120").findings == []

    # Positive 1: SM120 CS2UR -> UIADD3 at S=3 (< 4c) -> CRITICAL
    rep_u3 = eng.audit_sass(clean_uiadd3.replace(":S04] CS2UR", ":S03] CS2UR"), arch="sm_120")
    assert len(rep_u3.findings) == 1 and rep_u3.findings[0].severity == "critical"

    # Positive 2: SM120 CS2UR.32 -> UMOV UR, UR at S=5 (STALE at S=4,5!) -> CRITICAL + Gate-1
    bad_umov = """
.entry cs2ur_umov_s5
    [B------:R-:W-:-:S05] CS2UR.32 UR4, SR_CLOCKLO ;
    [B------:R-:W-:Y:S04] UMOV UR6, UR4 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_um = eng.audit_sass(bad_umov, arch="sm_120")
    assert len(rep_um.findings) == 1
    assert rep_um.findings[0].severity == "critical"
    assert rep_um.findings[0].metadata["kind"] == "cs2ur_stale_read"
    assert rep_um.findings[0].metadata["hazards"][0]["required_cycles"] == 6
    k_um = parse_frozen_sass(bad_umov, arch="sm_120")[0]
    assert "COM-024:cs2ur_stale_read" in count_rd8_p0_soundness_violations(k_um, "sm_120")

    # Positive 3: SM120 CS2UR.64 -> cross-domain MOV R, UR_hi (UR5!) at S=4 and S=5 -> CRITICAL!
    for st in (4, 5):
        bad_mov = f"""
.entry cs2ur64_mov_hi_s{st}
    [B------:R-:W-:-:S{st:02d}] CS2UR UR4, SR_GLOBALTIMERLO ;
    [B------:R-:W-:Y:S04] MOV R2, UR5 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
        rep_m = eng.audit_sass(bad_mov, arch="sm_120")
        assert len(rep_m.findings) == 1
        assert rep_m.findings[0].metadata["hazards"][0]["half"] == "hi"
        assert rep_m.findings[0].metadata["hazards"][0]["required_cycles"] == 6

    # Clean negative 2: SM120 CS2UR.64 -> UMOV / MOV R, UR at S=6 -> 0 findings!
    clean_s6 = """
.entry cs2ur64_s6_clean
    [B------:R-:W-:-:S06] CS2UR UR4, SR_GLOBALTIMERLO ;
    [B------:R-:W-:Y:S04] UMOV UR6, UR4 ;
    [B------:R-:W-:Y:S04] MOV R2, UR5 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_s6, arch="sm_120").findings == []


# ===========================================================================
# 3. P0 S103-016 (B300 CS2UR Absent) & S120-008 (SM120 W128 Trap 715 vs Live SCATTER4/UTMAPF)
# ===========================================================================


def test_s103_016_b300_cs2ur_absent_and_s120_008_w128_trap715_vs_live_engines() -> None:
    eng103 = _offline_engine(rules={"S103-016"})
    eng120 = _offline_engine(rules={"S120-008"})

    # 1. B300 CS2UR mnemonic + raw 0x8cb word -> CRITICAL Trap 715 + Gate-1!
    b300_cs2ur = """
.entry b300_illegal_cs2ur
    [B------:R-:W-:-:S06] CS2UR.32 UR4, SR_CLOCKLO ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_b = eng103.audit_sass(b300_cs2ur, arch="sm_103a")
    assert len(rep_b.findings) == 1
    assert rep_b.findings[0].severity == "critical"
    assert rep_b.findings[0].metadata["kind"] == "b300_cs2ur_absent_trap715"
    kb = parse_frozen_sass(b300_cs2ur, arch="sm_103a")[0]
    assert "S103-016:b300_cs2ur_absent_trap715" in count_rd8_p0_soundness_violations(kb, "sm_103a")

    # Raw 128-bit lo12=0x8cb word also caught on B300
    b300_raw_cs2ur = """
.entry b300_raw_cs2ur
    [B------:R-:W-:-:S06] __raw__0x000000000000500000000000000478cb ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert any(
        f.metadata.get("kind") == "b300_cs2ur_absent_trap715"
        for f in eng103.audit_sass(b300_raw_cs2ur, arch="sm_103a").findings
    )

    # 2. SM120 UTMALDG.3D.W128 mnemonic + raw word (0x3b4, dims=2, bit 83=1, bit 82=0) -> CRITICAL Trap 715 + Gate-1!
    sm120_w128 = """
.entry sm120_illegal_w128
    [B------:R-:W-:Y:S04] UTMALDG.3D.W128 [UR4], [UR8], UR10 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_w = eng120.audit_sass(sm120_w128, arch="sm_120")
    assert len(rep_w.findings) == 1
    assert rep_w.findings[0].severity == "critical"
    assert rep_w.findings[0].metadata["kind"] == "sm120_utmaldg_w128_trap715"
    kw = parse_frozen_sass(sm120_w128, arch="sm_120")[0]
    assert "S120-008:sm120_utmaldg_w128_trap715" in count_rd8_p0_soundness_violations(kw, "sm_120")

    # Raw 128-bit UTMALDG.3D.W128 (hi_mod=0x08090004 -> dims=2, bit83=1, bit82=0; lo12=0x3b4)
    sm120_raw_w128 = """
.entry sm120_raw_w128
    [B------:R-:W-:Y:S04] __raw__0x000000000809000400000000000073b4 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert any(
        f.metadata.get("kind") == "sm120_utmaldg_w128_trap715"
        for f in eng120.audit_sass(sm120_raw_w128, arch="sm_120").findings
    )

    # 3. Clean negatives: Live SM120 UTMASTG.2D.SCATTER4, UTMAPF.L2.2D.GATHER4, UTMALDG.3D.W, & B300 W128!
    live_sm120_tma = """
.entry sm120_live_tma_engines
    [B------:R-:W-:Y:S04] UTMASTG.2D.SCATTER4 [UR4], [UR8] ;
    [B------:R-:W-:Y:S04] UTMAPF.L2.2D.GATHER4 [UR4], [UR8] ;
    [B------:R-:W-:Y:S04] UTMALDG.3D.W [UR4], [UR8], UR10 ;
    [B------:R-:W-:Y:S04] UTMALDG.2D.GATHER4 [UR4], [UR8] ;
    [B------:R-:W-:Y:S04] UTMASTG.4D.IM2COL [UR4], [UR8] ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng120.audit_sass(live_sm120_tma, arch="sm_120").findings == []
    # B300 natively supports UTMALDG.3D.W128 + all live TMA engines -> 0 findings!
    assert eng103.audit_sass(sm120_w128, arch="sm_103a").findings == []
    assert eng103.audit_sass(live_sm120_tma, arch="sm_103a").findings == []


# ===========================================================================
# 4. P0 COM-025: Ungated USETMAXREG.TRY_ALLOC Spin Leak & 3-WG CTAPOOL = 504 Cap
# ===========================================================================


@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_025_usetmaxreg_ungated_spin_and_3wg_504_cap(arch: str) -> None:
    eng = _offline_engine(rules={"COM-025"})

    # Positive 1: Ungated TRY_ALLOC spin loop right after BAR.SYNC 0 (__syncthreads()) -> CRITICAL + Gate-1!
    ungated_spin = """
.entry ungated_setmaxnreg
    .reqntid 384
    .regcount 128
    [B------:R-:W-:-:S08] BAR.SYNC.DEFER_BLOCKING 0x0 ;
L_spin:
    [B------:R-:W-:-:S04] WARPSYNC.ALL ;
    [B------:R-:W-:-:S04] USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0x68 ;
    [B------:R-:W-:-:S05] @!UP0 BRA.U L_spin ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_u = eng.audit_sass(ungated_spin, arch=arch)
    assert len(rep_u.findings) == 1
    assert rep_u.findings[0].severity == "critical"
    assert rep_u.findings[0].metadata["kind"] == "usetmaxreg_ungated_spin_leak"
    ku = parse_frozen_sass(ungated_spin, arch=arch)[0]
    assert "COM-025:usetmaxreg_ungated_spin_leak" in count_rd8_p0_soundness_violations(ku, arch)

    # Clean negative 1: Gated behind named BAR.SYNC 0x1, 0x100 -> 0 findings!
    gated_spin = ungated_spin.replace(
        "BAR.SYNC.DEFER_BLOCKING 0x0 ;",
        "BAR.SYNC.DEFER_BLOCKING 0x1, 0x100 ;",
    )
    assert eng.audit_sass(gated_spin, arch=arch).findings == []

    # Positive 2: 3-WG (384-thread) CTAPOOL = 504 cap exceeded ((160, 176, 176) = 512 > 504) -> CRITICAL + Gate-1!
    cap_deadlock = """
.entry three_wg_512_deadlock
    .reqntid 384
    .regcount 168
    [B------:R-:W-:-:S05] @UP1 BRA L_c1 ;
    [B------:R-:W-:-:S04] USETMAXREG.DEALLOC.CTAPOOL 0xa0 ;
    [B------:R-:W-:-:S06] BAR.ARV 0x1, 0x180 ;
    [B------:R-:W-:-:S05] EXIT ;
L_c1:
    [B------:R-:W-:-:S08] BAR.SYNC.DEFER_BLOCKING 0x1, 0x180 ;
    [B------:R-:W-:-:S05] @UP2 BRA L_c2 ;
L_s1:
    [B------:R-:W-:-:S04] USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0xb0 ;
    [B------:R-:W-:-:S05] @!UP0 BRA.U L_s1 ;
    [B------:R-:W-:-:S05] EXIT ;
L_c2:
    [B------:R-:W-:-:S04] USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0xb0 ;
    [B------:R-:W-:-:S05] @!UP0 BRA.U L_c2 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_cap = eng.audit_sass(cap_deadlock, arch=arch)
    assert any(
        f.severity == "critical"
        and f.metadata["kind"] == "usetmaxreg_3wg_ctapool_504_deadlock"
        and f.metadata["pool_sum"] == 512
        for f in rep_cap.findings
    )
    kc = parse_frozen_sass(cap_deadlock, arch=arch)[0]
    assert "COM-025:usetmaxreg_3wg_ctapool_504_deadlock" in count_rd8_p0_soundness_violations(kc, arch)

    # Clean negative 2: Exact 3-WG 504 legal cap (40 + 232 + 232 = 504) -> 0 findings!
    legal_504 = cap_deadlock.replace("0xa0", "0x28").replace("0xb0", "0xe8")
    assert eng.audit_sass(legal_504, arch=arch).findings == []

    # Clean negative 3: 4-WG (512-thread) 512/512 fits cleanly (NO 504 cap on 4-WG)!
    four_wg_512 = cap_deadlock.replace(".reqntid 384", ".reqntid 512")
    assert eng.audit_sass(four_wg_512, arch=arch).findings == []


# ===========================================================================
# 5. P0 COM-026: BAR 0 Partial-Count, 20-Bit expect_tx, SM120 mbarrier & POPC Staircase
# ===========================================================================


def test_com_026_bar0_partial_mbar_expect_tx_and_popc_staircase() -> None:
    eng = _offline_engine(rules={"COM-026"})

    # 1. Mixed partial-count BAR 0 + full-CTA BAR 0 -> CRITICAL Trap 715 + Gate-1 (both chips)!
    bad_bar0 = """
.entry bar0_collision
    [B------:R-:W-:-:S08] BAR.SYNC.DEFER_BLOCKING 0x0, 0x80 ;
    [B------:R-:W-:-:S08] BAR.SYNC.DEFER_BLOCKING 0x0 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    for arch in ("sm_120", "sm_103a"):
        rep = eng.audit_sass(bad_bar0, arch=arch)
        assert any(f.severity == "critical" and f.metadata["kind"] == "bar0_partial_count_trap715" for f in rep.findings)
        k = parse_frozen_sass(bad_bar0, arch=arch)[0]
        assert "COM-026:bar0_partial_count_trap715" in count_rd8_p0_soundness_violations(k, arch)

    # Clean negative 1: Subgroup on BAR 1, full-CTA on BAR 0 -> 0 findings!
    clean_bar1 = bad_bar0.replace("0x0, 0x80", "0x1, 0x80")
    assert eng.audit_sass(clean_bar1, arch="sm_120").findings == []
    assert eng.audit_sass(clean_bar1, arch="sm_103a").findings == []

    # 2. 20-bit mbarrier.expect_tx single-call >= 2^20 (0x100000) -> CRITICAL Trap 719 + Gate-1!
    bad_tx = """
.entry mbar_tx_overflow
    [B------:R-:W-:-:S04] SYNCS.ARRIVE.TRANS64 [R20], 0x100000 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_tx = eng.audit_sass(bad_tx, arch="sm_103a")
    assert any(f.severity == "critical" and f.metadata["kind"] == "mbar_expect_tx_20bit_trap719" for f in rep_tx.findings)
    ktx = parse_frozen_sass(bad_tx, arch="sm_103a")[0]
    assert "COM-026:mbar_expect_tx_20bit_trap719" in count_rd8_p0_soundness_violations(ktx, "sm_103a")

    # Single-call 0xfffff (1,048,575 B) passes cleanly!
    assert eng.audit_sass(bad_tx.replace("0x100000", "0xfffff"), arch="sm_103a").findings == []

    # Cumulative 129 x 8,192 B (> 2^20) traps 719; 128 x 8,192 B (== 2^20) passes!
    tx_lines_128 = "\n".join("    [B------:R-:W-:-:S04] SYNCS.ARRIVE.TRANS64 [R20], 0x2000 ;" for _ in range(128))
    tx_lines_129 = "\n".join("    [B------:R-:W-:-:S04] SYNCS.ARRIVE.TRANS64 [R20], 0x2000 ;" for _ in range(129))
    assert eng.audit_sass(f".entry tx128\n{tx_lines_128}\n    [B------:R-:W-:-:S05] EXIT ;\n.endentry\n", arch="sm_103a").findings == []
    rep_129 = eng.audit_sass(f".entry tx129\n{tx_lines_129}\n    [B------:R-:W-:-:S05] EXIT ;\n.endentry\n", arch="sm_103a")
    assert any(f.severity == "critical" and f.metadata["kind"] == "mbar_expect_tx_20bit_cumulative_trap719" for f in rep_129.findings)

    # 3. BAR.RED.POPC discrete 4-warp SMSP staircase: W=5 (0xa0=160) flagged, W=4 (0x80=128) & W=8 (0x100=256) clean!
    popc_w5 = """
.entry popc_staircase
    [B------:R-:W-:-:S08] BAR.RED.POPC.DEFER_BLOCKING 0x1, 0xa0, P1 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_p5 = eng.audit_sass(popc_w5, arch="sm_120")
    assert any(f.metadata["kind"] == "bar_red_popc_4warp_staircase" and f.metadata["sites"][0]["warps"] == 5 for f in rep_p5.findings)
    assert eng.audit_sass(popc_w5.replace("0xa0", "0x80"), arch="sm_120").findings == []
    assert eng.audit_sass(popc_w5.replace("0xa0", "0x100"), arch="sm_103a").findings == []

    # 4. SM120 NANOSLEEP.SYNCS (+25.1 W) & pure-warp mbarrier energy advisory vs B300 reg-count BAR.SYNC
    sm120_mbar_trap = """
.entry sm120_mbar_bad
    [B------:R-:W-:-:S04] SYNCS.ARRIVE [R20], R21 ;
L_wait:
    [B------:R-:W-:-:S04] SYNCS.PHASECHK P0, [R20], R22 ;
    [B------:R-:W-:-:S04] NANOSLEEP.SYNCS 0x20 ;
    [B------:R-:W-:-:S05] @!P0 BRA L_wait ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    kinds_120 = {f.metadata["kind"] for f in eng.audit_sass(sm120_mbar_trap, arch="sm_120").findings}
    assert {"sm120_nanosleep_syncs_power_trap", "sm120_mbar_test_wait_livelock", "mbar_pure_warp_energy_advisory"} <= kinds_120

    # B300 register-count BAR.SYNC (+12.0c penalty vs immediate count)
    b300_reg_bar = """
.entry b300_reg_bar
    [B------:R-:W-:-:S08] BAR.SYNC 0x1, R4 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert any(
        f.metadata["kind"] == "b300_bar_sync_reg_count_tax"
        for f in eng.audit_sass(b300_reg_bar, arch="sm_103a").findings
    )


# ===========================================================================
# 6. P0 COM-027: TMA Hardware Traps & 7-Mode Swizzle Involution Validators
# ===========================================================================


def test_com_027_tma_p0_traps_0x080_phase_shift_and_7swizzle_involutions() -> None:
    eng = _offline_engine(rules={"COM-027"})

    # 1. GATHER4/SCATTER4 boxDim[1] != 1 Trap 715 + Gate-1
    bad_bdim = """
.entry g4_bdim_trap
    // boxDim[1]=2
    [B------:R-:W-:Y:S04] UTMALDG.2D.GATHER4 [UR4], desc[UR8] ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_bd = eng.audit_sass(bad_bdim, arch="sm_120")
    assert any(f.severity == "critical" and f.metadata["kind"] == "tma_gather4_scatter4_boxdim1_trap715" for f in rep_bd.findings)
    assert "COM-027:tma_gather4_scatter4_boxdim1_trap715" in count_rd8_p0_soundness_violations(
        parse_frozen_sass(bad_bdim, arch="sm_120")[0], "sm_120"
    )
    assert eng.audit_sass(bad_bdim.replace("boxDim[1]=2", "boxDim[1]=1"), arch="sm_120").findings == []

    # 2. UTMASTG / SCATTER4 negative coordinate (r < 0 -> Trap 715), while UTMALDG/UTMAPF r < 0 is CLEAN!
    bad_neg_store = """
.entry scatter4_neg_coord
    [B------:R-:W-:Y:S04] UMOV UR10, 0xffffffff ;
    [B------:R-:W-:Y:S04] UTMASTG.2D.SCATTER4 desc[UR8], [UR4], UR10 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_neg = eng.audit_sass(bad_neg_store, arch="sm_103a")
    assert any(f.severity == "critical" and f.metadata["kind"] == "tma_store_neg_coord_trap715" for f in rep_neg.findings)
    assert "COM-027:tma_store_neg_coord_trap715" in count_rd8_p0_soundness_violations(
        parse_frozen_sass(bad_neg_store, arch="sm_103a")[0], "sm_103a"
    )
    # Positive OOB row (e.g. 300) and negative-coord UTMALDG/UTMAPF are legal (rc=0)!
    assert eng.audit_sass(bad_neg_store.replace("0xffffffff", "0x12c"), arch="sm_103a").findings == []
    assert eng.audit_sass(bad_neg_store.replace("UTMASTG.2D.SCATTER4", "UTMALDG.2D.GATHER4"), arch="sm_103a").findings == []
    assert eng.audit_sass(bad_neg_store.replace("UTMASTG.2D.SCATTER4", "UTMAPF.L2.2D.GATHER4"), arch="sm_103a").findings == []

    # 3. 128 B SMEM align Trap 716 (+64 B) & 0x080 absolute-SMEM swizzle phase-shift (0x480 under SWZ_128B)
    bad_align = """
.entry tma_misalign64
    [B------:R-:W-:Y:S04] UMOV UR4, 0x440 ;
    [B------:R-:W-:Y:S04] UTMALDG.2D [UR4], desc[UR8] ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_al = eng.audit_sass(bad_align, arch="sm_120")
    assert any(f.severity == "critical" and f.metadata["kind"] == "tma_smem_align_128b_trap716" for f in rep_al.findings)

    bad_080 = """
.entry tma_0x080_phase
    // tma_swizzle=SWZ_128B
    [B------:R-:W-:Y:S04] UMOV UR4, 0x480 ;
    [B------:R-:W-:Y:S04] UTMALDG.2D [UR4], desc[UR8] ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_080 = eng.audit_sass(bad_080, arch="sm_103a")
    assert any(f.severity == "critical" and f.metadata["kind"] == "tma_swizzle_0x080_phase_shift" for f in rep_080.findings)
    # Full 1,024 B alignment (0x400) -> CLEAN!
    assert eng.audit_sass(bad_080.replace("0x480", "0x400"), arch="sm_103a").findings == []

    # 4. Illegal swizzle directions: FLIP_8B on UTMASTG (S2G Trap 715) & ATOM_64B on UTMALDG (G2S Trap 715)
    bad_dirs = """
.entry tma_bad_swz_dir
    [B------:R-:W-:Y:S04] UTMASTG.2D.ATOM_32B_FLIP_8B [UR4], desc[UR8] ;
    [B------:R-:W-:Y:S04] UTMALDG.2D.ATOM_64B [UR4], desc[UR8] ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    dir_kinds = {f.metadata["kind"] for f in eng.audit_sass(bad_dirs, arch="sm_120").findings}
    assert {"tma_flip8b_s2g_trap715", "tma_atom64b_g2s_trap715"} == dir_kinds

    # 5. Standalone validator & all 7 closed-form involutions f(f(A)) == A
    assert validate_tma_gather4_scatter4_boxdim(1) is True
    assert validate_tma_gather4_scatter4_boxdim(2) is False
    assert validate_tma_swizzle_alignment(0x440, "SWZ_NONE")["cuda_rc"] == 716
    assert validate_tma_swizzle_alignment(0x480, "SWZ_128B")["trap"] == "tma_swizzle_0x080_phase_shift"
    assert validate_tma_swizzle_alignment(0x400, "SWZ_128B")["ok"] is True
    assert validate_tma_swizzle_alignment(0x400, "ATOM_32B_FLIP_8B", direction="S2G")["cuda_rc"] == 715
    assert validate_tma_swizzle_alignment(0x400, "ATOM_64B", direction="G2S")["cuda_rc"] == 715

    for mode in TMA_SWIZZLE_MODES:
        assert TMA_SWIZZLE_MODES[mode]["swz_cost_pct"] == pytest.approx(0.0)
        assert TMA_SWIZZLE_MIN_ALIGN[mode] == TMA_SWIZZLE_MODES[mode]["min_align_bytes"]
        for base in range(0x400, 0x800, 16):
            swz = tma_swizzle_physical_addr(base, mode)
            assert tma_swizzle_physical_addr(swz, mode) == base


# ===========================================================================
# 7. P1 Updates: S120-009/S103-009 GATHER4 L2 Inversion, S120-010/S103-019, S103-015
# ===========================================================================


def test_rd13_gather4_l2_inversion_cross_half_and_relinquish_advisory() -> None:
    # 1. SM120 S120-009 flags GATHER4 L2::64B (+5.77% pJ/B) & L2::128B (+21.71% pJ/B); NONE clean!
    eng120_9 = _offline_engine(rules={"S120-009"})
    g4_sm120_bad = """
.entry g4_sm120_promo
    [B------:R-:W-:Y:S04] UTMALDG.2D.GATHER4.LTC64B [UR4], desc[UR8] ;
    [B------:R-:W-:Y:S04] UTMALDG.2D.GATHER4.LTC128B [UR4], desc[UR8] ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep120_9 = eng120_9.audit_sass(g4_sm120_bad, arch="sm_120")
    assert any(f.metadata["kind"] == "sm120_gather4_l2_promo_trap" for f in rep120_9.findings)
    assert eng120_9.audit_sass(
        ".entry g4_none\n    [B------:R-:W-:Y:S04] UTMALDG.2D.GATHER4 [UR4], desc[UR8] ;\n    [B------:R-:W-:-:S05] EXIT ;\n.endentry\n",
        arch="sm_120",
    ).findings == []

    # 2. B300 S103-009 flags GATHER4 L2::256B (-24.1% cliff!), keeps GATHER4_L2_64B (-22.4% pJ/B!) clean!
    eng103_9 = _offline_engine(rules={"S103-009"})
    g4_b300_l256 = """
.entry g4_b300_l256
    [B------:R-:W-:Y:S04] UTMALDG.2D.GATHER4.LTC256B [UR4], desc[UR8] ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert any(
        f.metadata["kind"] == "b300_gather4_l2_256b_cliff"
        for f in eng103_9.audit_sass(g4_b300_l256, arch="sm_103a").findings
    )
    assert eng103_9.audit_sass(g4_b300_l256.replace(".LTC256B", ".LTC64B"), arch="sm_103a").findings == []

    # 3. GATHER4/SCATTER4 cross-half SMEM partition on SM120 (bit 16) & B300 (bit 17)
    g4_ww_same = """
.entry g4_sts_same_half
    [B------:R-:W-:Y:S04] UTMALDG.2D.GATHER4 [R2+0x0], desc[UR8] ;
    [B------:R-:W-:Y:S04] STS.128 [R3+0x10000], R4 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    # Cross-64K (0x10000) is CLEAN on SM120, but CONFLICTS on B300 (bit 17 = 0x20000)!
    assert _offline_engine(rules={"S120-010"}).audit_sass(g4_ww_same, arch="sm_120").findings == []
    rep_b300_19 = _offline_engine(rules={"S103-019"}).audit_sass(g4_ww_same, arch="sm_103a")
    assert len(rep_b300_19.findings) == 1
    assert rep_b300_19.findings[0].metadata["has_gather4_or_scatter4"] is True
    assert rep_b300_19.findings[0].metadata["sm120_64k_cure_fails_on_b300"] is True
    assert _offline_engine(rules={"S103-019"}).audit_sass(g4_ww_same.replace("0x10000", "0x20000"), arch="sm_103a").findings == []

    # 4. S103-015 tcgen05.relinquish_alloc_permit advisory on real tcgen05 MMA kernel
    eng103_15 = _offline_engine(rules={"S103-015"})
    tc5_no_rel = """
.entry tc5_gemm_no_relinquish
    [B------:R-:W-:Y:S04] @UP0 UTCATOMSWS.FIND_AND_SET.ALIGN UP1, UR4, UR5 ;
    [B------:R-:W-:Y:S04] UTCHMMA.16816.F32.BF16 tmem[UR4], gdesc[UR8], gdesc[UR10], idesc[UR12] ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert any(
        f.metadata["kind"] == "tcgen05_missing_relinquish_alloc_permit"
        for f in eng103_15.audit_sass(tc5_no_rel, arch="sm_103a").findings
    )
    tc5_with_rel = tc5_no_rel.replace(
        "UTCHMMA.16816",
        "UVIRTCOUNT.DEALLOC.SMPOOL 0x80 ;\n    [B------:R-:W-:Y:S04] UTCHMMA.16816",
    )
    assert eng103_15.audit_sass(tc5_with_rel, arch="sm_103a").findings == []


# ===========================================================================
# 8. P1/P2 Physics (`sasskit.physics`) & Real B300 tcgen05 / USETMAXREG Models
# ===========================================================================


def test_rd13_physics_tables_helpers_and_dvfs_spin_leak_model() -> None:
    # 1. Special-register energy ordering & latencies (SM120 & B300)
    assert SM120_PJ_DYN_WARP["CS2R_32"] / SM120_PJ_DYN_WARP["CS2UR_32"] == pytest.approx(3.064, rel=0.01)
    assert SM120_PJ_DYN_WARP["CS2R_64"] / SM120_PJ_DYN_WARP["CS2UR_64"] == pytest.approx(3.089, rel=0.01)
    assert SPECIAL_REG_PHYSICS["b300"]["cs2r_32_wops_per_cy_sm"] == pytest.approx(2.000)
    assert SPECIAL_REG_PHYSICS["b300"]["cs2r_64_wops_per_cy_sm"] == pytest.approx(2.000)
    assert SPECIAL_REG_PHYSICS["sm120"]["cs2ur_wops_per_cy_sm"] == pytest.approx(3.784)

    sr_k = parse_frozen_sass(
        """
.entry sr_energy
    [B------:R-:W-:-:S06] CS2UR.32 UR4, SR_CLOCKLO ;
    [B------:R-:W0:Y:S04] S2UR UR6, SR_CTAID.X ;
    [B------:R-:W-:-:S06] CS2R.32 R4, SR_CLOCKLO ;
    [B------:R-:W1:Y:S04] S2R R6, SR_CTAID.X ;
    [B------:R-:W2:Y:S04] S2R R8, SR_LANEID ;
    [B------:R-:W3:Y:S04] S2R R10, SR_TID.X ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
""",
        arch="sm_120",
    )[0]
    energies = [estimate_insn_pj_dyn(sr_k.insns[i], arch="sm_120") for i in range(6)]
    assert energies == pytest.approx([31.4, 77.2, 96.2, 112.5, 297.4, 336.3])
    assert energies[0] < energies[1] < energies[2] < energies[3] < energies[4] < energies[5]

    # 2. Centralized barrier controller (0.50 arr/cy/SM) & discrete 4-warp BAR.RED.POPC staircase
    assert BARRIER_PHYSICS["sm120"]["controller_arrivals_per_cy_sm"] == pytest.approx(0.50)
    assert BARRIER_PHYSICS["b300"]["controller_arrivals_per_cy_sm"] == pytest.approx(0.50)
    assert bar_sync_latency_cycles(8, arch="sm_120") == pytest.approx(12.16 + 16.0)
    assert bar_sync_latency_cycles(8, arch="sm_103a", reg_count=False) == pytest.approx(12.66 + 16.0)
    assert bar_sync_latency_cycles(8, arch="sm_103a", reg_count=True) == pytest.approx(24.70 + 16.0)
    assert bar_red_popc_staircase_tier(4) == 1
    assert bar_red_popc_staircase_tier(5) == 2
    assert bar_red_popc_staircase_tier(8) == 2
    assert bar_red_popc_staircase_tier(9) == 3
    # Verify exact discrete +9.13c / +9.31c jump at W=4->5 (beyond linear +2.0c/W)
    assert (bar_red_popc_latency_cycles(5, arch="sm_120") - bar_red_popc_latency_cycles(4, arch="sm_120")) == pytest.approx(2.0 + 9.13)
    assert (bar_red_popc_latency_cycles(5, arch="sm_103a") - bar_red_popc_latency_cycles(4, arch="sm_103a")) == pytest.approx(2.0 + 9.31)
    assert (bar_red_popc_latency_cycles(8, arch="sm_120") - bar_red_popc_latency_cycles(7, arch="sm_120")) == pytest.approx(2.0)

    # 3. USETMAXREG 8-reg zero-fragmentation tile-table law & PhysicsDVFS spin-leak speedup prediction
    assert usetmaxreg_round_granule(100) == 104
    assert usetmaxreg_round_granule(168) == 168
    assert usetmaxreg_dec_latency_cycles(arch="sm_120") == pytest.approx(60.0)
    assert usetmaxreg_dec_latency_cycles(arch="sm_103a") == pytest.approx(53.0)
    assert usetmaxreg_inc_latency_cycles(0, arch="sm_120") == pytest.approx(37.0)
    assert usetmaxreg_inc_latency_cycles(64, arch="sm_120") == pytest.approx(39.0)
    assert usetmaxreg_inc_latency_cycles(232, arch="sm_103a") == pytest.approx(22.0 + 8.0)  # 0 residual through N=256!
    assert USETMAXREG_PHYSICS["sm120"]["fail_try_alloc_resolve_cy"] == pytest.approx(14.0)
    assert USETMAXREG_PHYSICS["b300"]["fail_try_alloc_resolve_cy"] == pytest.approx(12.5)
    assert USETMAXREG_PHYSICS["sm120"]["external_fragmentation"] is False

    # PhysicsDVFSPredictor must predict gating an ungated USETMAXREG spin loop is faster & cooler!
    sass_ungated = """
.entry spin_dvfs
    [B------:R-:W-:-:S08] BAR.SYNC.DEFER_BLOCKING 0x0 ;
L_s:
    [B------:R-:W-:-:S04] USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0x68 ;
    [B------:R-:W-:-:S05] @!UP0 BRA.U L_s ;
    [B------:R-:W-:Y:S01] FFMA R4, R4, R5, R6 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    sass_gated = sass_ungated.replace("BAR.SYNC.DEFER_BLOCKING 0x0 ;", "BAR.SYNC.DEFER_BLOCKING 0x1, 0x100 ;")
    hist = HistoryContext(regime_steady_state=1.0, governor_state_fast=0.8, power_cap_w=400.0)
    f_ung = extract_features(sass_ungated, history=hist, arch="sm_120", use_loop_body=False)
    f_gat = extract_features(sass_gated, history=hist, arch="sm_120", use_loop_body=False)
    assert f_ung["c_usetmaxreg_ungated_spin_count"] == 1.0
    assert f_ung["t_usetmaxreg_spin_leak_w"] == pytest.approx(44.07)
    assert f_gat["c_usetmaxreg_ungated_spin_count"] == 0.0
    pr = PhysicsDVFSPredictor(PhysicsDVFSParams()).predict_pair(f_gat, f_ung)
    assert pr.pred_log_ratio < 0.0
    assert pr.components["p_dyn_cand_w"] < pr.components["p_dyn_base_w"]

    # 4. Advanced TMA physics: SYNCS=0 slots, 4x B300 G2S port (125.9 B/cy), G4_L2_64B, im2col, & real B300 tcgen05 models
    assert TMA_ADVANCED_PHYSICS["sm120"]["syncs_arrive_trans64_slots"] == 0
    assert TMA_ADVANCED_PHYSICS["b300"]["syncs_arrive_trans64_slots"] == 0
    assert TMA_ADVANCED_PHYSICS["b300"]["g2s_port_b_per_cy_sm"] == pytest.approx(125.9)
    assert tma_g2s_port_b_per_cy(128, arch="sm_103a") == pytest.approx(125.9)
    assert tma_g2s_port_b_per_cy(64, arch="sm_103a") == pytest.approx(62.95)
    assert tma_g2s_port_b_per_cy(128, arch="sm_120") == pytest.approx(31.8)
    assert tma_g2s_port_b_per_cy(128, arch="sm_103a") / tma_g2s_port_b_per_cy(128, arch="sm_120") == pytest.approx(3.96, rel=0.02)
    assert L2_PROMOTION_LAWS["b300"]["gather4_l2_64b_32b_pj_delta_pct"] == pytest.approx(-22.36)
    assert TMA_ADVANCED_PHYSICS["sm120"]["im2col_cy_per_pixel"] == pytest.approx(1.0)
    assert TMA_ADVANCED_PHYSICS["b300"]["im2col_cy_per_pixel"] == pytest.approx(1.0)

    rel_128 = predict_b300_tcgen05_relinquish_payoff(128, grid_ctas=592)
    assert rel_128["ctas_per_sm_base"] == 1
    assert rel_128["ctas_per_sm_relinquish"] == 4
    assert rel_128["predicted_gain_pct"] == pytest.approx(47.6)
    assert rel_128["bf16_tdp_ceiling_tflops"] == pytest.approx(617.4)
    rel_256 = predict_b300_tcgen05_relinquish_payoff(256, grid_ctas=296)
    assert rel_256["ctas_per_sm_relinquish"] == 2
    assert rel_256["predicted_gain_pct"] == pytest.approx(32.0)
    assert predict_b300_tcgen05_relinquish_payoff(128, grid_ctas=148)["predicted_gain_pct"] == pytest.approx(0.0)

    ep_stsm = predict_b300_bit17_epilogue_payoff(cross_128k=True, use_stsm_x2=True, direction="W+W")
    assert ep_stsm["bw_gain_pct"] == pytest.approx(65.15)
    ep_sts64 = predict_b300_bit17_epilogue_payoff(cross_128k=True, use_sts64_8b=True, direction="W+W")
    assert ep_sts64["bw_gain_pct"] == pytest.approx(80.51)
    assert predict_b300_bit17_epilogue_payoff(cross_128k=True, direction="R+R")["bw_gain_pct"] == pytest.approx(56.30)

    ltc_kv = predict_b300_ltc64b_payoff("open_row_pagedkv")
    assert ltc_kv["bw_gain_pct"] == pytest.approx(49.73)
    assert ltc_kv["pj_b_pct"] == pytest.approx(-29.20)
    assert ltc_kv["ltc128b_is_null"] is True
    assert predict_b300_ltc64b_payoff("cross_row_fp8_moe")["power_delta_w"] == pytest.approx(-142.6)
    assert B300_TCGEN05_PRODUCTION_PAYOFFS["relinquish_alloc_permit"]["fp8_tdp_tflops_burst"] == pytest.approx(1057.4)


def test_rd13_gate1_diff_soundness_blocks_all_new_p0_regressions() -> None:
    from sasskit.audit.rules_common import diff_rd8_p0_soundness

    clean_k = parse_frozen_sass(
        """
.entry rd13_clean_seed
    [B------:R-:W-:-:S06] CS2R R6, SR_GLOBALTIMERLO ;
    [B------:R-:W-:Y:S04] MOV R8, R7 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
""",
        arch="sm_120",
    )[0]
    seed_counts = count_rd8_p0_soundness_violations(clean_k, "sm_120")
    assert seed_counts == {}

    bad_s5 = parse_frozen_sass(clean_k.raw_text.replace(":S06]", ":S05]"), arch="sm_120")[0]
    regs = diff_rd8_p0_soundness(seed_counts, count_rd8_p0_soundness_violations(bad_s5, "sm_120"))
    assert any("COM-024:cs2r64_stale_read" in r for r in regs)
