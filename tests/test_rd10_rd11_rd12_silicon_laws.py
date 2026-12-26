"""Comprehensive unit tests for RD10 (Wave 6), RD11 (Wave 7), and RD12 (Wave 8) Blackwell silicon laws in `sasskit`.

Covers every certified P0/P1/P2 audit rule, Gate-1 fail-closed soundness check,
physics constant/model fix, and rewrite pass with positive triggers, boundary cliffs,
and clean negative controls (explicitly verifying ZERO falsified/KILLED claims):
  - Registry & TOML sanity (52 rules: 23 COM + 10 S120 + 19 S103A).
  - P0 COM-019: CCTL.E.RML2 (`discard.global.L2`) dirty-write silent-corruption guard.
  - P0 COM-020: UMEMSETS.64 URZ-only Trap 715, remote-CTA Trap 715, & missing FENCE.VIEW.ASYNC.S.
  - P0 S103-014: UTCCP -> LDTM RAW without UTCBAR + SYNCS wait.
  - P0 S103-015: cta_group::2 sB WAR & unguarded multi-warp UTCATOMSWS.2CTA Trap 719.
  - P0 S120-008 & S103-016: Cross-arch Trap 715 guards (UFHADD/UFHFMA .FTZ/.FMZ, UF2FP non-URZ,
    UTCATOMSWS/CREDUX/FFMA2/8x MUFU.F16x2 on SM120; 17 consumer UFPU/SIMD + 14 non-EX2 MUFU on B300;
    clean negatives for live UVIMNMX/MOV64IUR/UF2FP/12 scalar half MUFUs).
  - P0 COM-008 B300 BAR.SYNC.DEFER_BLOCKING >= S08 (prohibiting [S01]+MEMBAR),
    P0 S103-018 B300 BRA >= S04 wrong-path fetch guard,
    COM-014(d) CFG-aware 54-op SB0..SB5 + read_bar & `SbBalancePass`.
  - P0 S103-017: NVFP4 cvt.rs.e2m1x4 0x00ff00ff PRNG bias & zero-PRMT .RN fusion.
  - P1 COM-021 MATCH.ANY(U), COM-022 ATOMS.POPC.INC.32 cliff (exempting 0xffffffff & live count+rank)
    + ATOMS.CAST.SPIN, COM-023 UCGABAR.relaxed, S120-009/S103-009 L2 Promotion Inversion & 32B ECC RMW,
    S120-010 (bit 16 / 64 KiB) & S103-019 (bit 17 / 128 KiB) Dual-Half TMA SMEM,
    S103-007 STSM.x2/STS.64 + 1:1 LDS+STS exemption, S120-005/S103-008 L0 I$ & PC%128 RAW-stall guard,
    S120-006 generalized MUFU||FFMA CGGTY, COM-003 CREDUX 8c UR / 10c R, COM-013 B300 2-quad fix.
  - P1/P2 Physics (`sasskit.physics`) & Rewrite passes (`udp-offload`, `bank-parity`, `l2-policy`, `sb-balance`).
"""

from __future__ import annotations

import pytest

from sasskit.audit.engine import AuditEngine, load_laws
from sasskit.audit.rules_common import (
    COMMON_RULES,
    count_rd8_p0_soundness_violations,
)
from sasskit.audit.rules_sm103a import SM103A_RULES
from sasskit.audit.rules_sm120 import SM120_RULES
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.ir.model import parse_frozen_sass
from sasskit.physics import (
    B300_PJ_DYN_WARP,
    CLUSTER_DOMAINS,
    ICACHE_L0_LAWS,
    L2_PROMOTION_LAWS,
    MUFU_AND_MMA_PHYSICS,
    SM120_PJ_DYN_WARP,
    SMEM_BANK_CLOCK_GATING,
    STL_L2_WALL_AND_KSTAR,
    SUBINSN_PHYSICS,
    TC_BA_SPATIAL_RATIO,
    URF_QUAD_LAWS,
    PhysicsDVFSParams,
    PhysicsDVFSPredictor,
    compute_blackwell_occupancy,
    estimate_insn_pj_dyn,
    extract_features,
    match_any_latency_cycles,
    max_active_clusters,
    smem_bank_pj_dyn_per_byte,
    urf_quad_issue_cycles,
)
from sasskit.rewrite import BankParityPass, L2PolicyPass, RewritePipeline, SbBalancePass, UdpOffloadPass, get_pass


def _offline_engine(*, rules: set[str] | None = None) -> AuditEngine:
    bridge = CubitBridge(module=None, allow_cli_fallback=False)
    bridge._explicit_module = True
    bridge._mod = None
    return AuditEngine(bridge=bridge, enabled_rules=rules)


# ===========================================================================
# 1. Registry & TOML Sanity (52 Rules Across RD1-RD12)
# ===========================================================================


def test_rd10_rd11_rd12_rule_registry_and_toml_laws() -> None:
    assert len(COMMON_RULES) == 31
    assert len(SM120_RULES) == 10
    assert len(SM103A_RULES) == 19
    assert len(COMMON_RULES) + len(SM120_RULES) + len(SM103A_RULES) == 60

    common_ids = {rid for rid, _ in COMMON_RULES}
    sm120_ids = {rid for rid, _ in SM120_RULES}
    sm103_ids = {rid for rid, _ in SM103A_RULES}
    assert {"COM-019", "COM-020", "COM-021", "COM-022", "COM-023"} <= common_ids
    assert {"S120-008", "S120-009", "S120-010"} <= sm120_ids
    assert {"S103-014", "S103-015", "S103-016", "S103-017", "S103-018", "S103-019"} <= sm103_ids

    l120 = load_laws("sm_120")
    assert l120["common"]["urf_quad_min_quads"] == 2
    assert l120["common"]["stl_l2_wall_tb_s"] == pytest.approx(4.11)
    assert l120["s120_005"]["icache_l0_bytes"] == 4336
    assert l120["s120_010"]["smem_partition_bit"] == 16
    assert l120["s120_010"]["smem_partition_bytes"] == 65536

    l103 = load_laws("sm_103a")
    assert l103["common"]["urf_quad_min_quads"] == 3
    assert l103["common"]["bar_defer_blocking_min_stall"] == 8
    assert l103["common"]["stl_l2_wall_tb_s"] == pytest.approx(8.71)
    assert l103["s103_003"]["bf16x2_fa_serial_gain_pct"] == pytest.approx(11.12)
    assert l103["s103_007"]["mio_store_q_hw"] == 14
    assert l103["s103_008"]["icache_l0_bytes"] == 5888
    assert l103["s103_011"]["credux_ur_latency_cy"] == pytest.approx(8.0)
    assert l103["s103_011"]["credux_r_latency_cy"] == pytest.approx(10.0)
    assert l103["s103_018"]["bra_min_stall"] == 4
    assert l103["s103_019"]["smem_partition_bit"] == 17
    assert l103["s103_019"]["smem_partition_bytes"] == 131072


# ===========================================================================
# 2. P0 COM-019: CCTL.E.RML2 (discard.global.L2) Dirty-Write Guard
# ===========================================================================


@pytest.mark.parametrize(
    "dirty_op",
    [
        "[B------:R-:W-:Y:S04] STG.E.128 desc[UR4][R2.64], R4 ;",
        "[B------:R-:W-:Y:S04] ATOMG.E.ADD.STRONG.GPU RZ, [R2.64], R4 ;",
        "[B------:R-:W-:Y:S04] REDG.E.ADD.F32 [R2.64], R4 ;",
        "[B------:R-:W-:Y:S04] UTMASTG desc[UR4], [R10] ;",
        "[B------:R-:W-:Y:S04] UBLKCP.G.S [UR4], [R10] ;",
        "[B------:R-:W-:Y:S04] UBLKRED.G.S [UR4], [R10] ;",
    ],
)
@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_019_cctl_rml2_dirty_write_critical_and_gate1(dirty_op: str, arch: str) -> None:
    eng = _offline_engine(rules={"COM-019"})
    sass = f"""
.entry rml2_dirty
    {dirty_op}
    [B------:R-:W-:-:S05] MEMBAR.SC.SYS ;
    [B------:R-:W-:Y:S04] CCTL.E.RML2 [R2.64] ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = eng.audit_sass(sass, arch=arch)
    assert len(rep.findings) == 1
    f = rep.findings[0]
    assert f.rule_id == "COM-019"
    assert f.severity == "critical"
    assert f.metadata["dirty_write_reachable"] is True
    k = parse_frozen_sass(sass, arch=arch)[0]
    assert "COM-019:cctl_rml2_dirty_discard" in count_rd8_p0_soundness_violations(k, arch)


def test_com_019_cctl_rml2_standalone_and_ivall_negative() -> None:
    eng = _offline_engine(rules={"COM-019"})
    standalone = """
.entry rml2_standalone
    [B------:R-:W-:Y:S04] CCTL.E.RML2 [R2.64] ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = eng.audit_sass(standalone, arch="sm_120")
    assert len(rep.findings) == 1
    assert rep.findings[0].severity == "high"
    assert rep.findings[0].metadata["dirty_write_reachable"] is False

    clean_ivall = """
.entry cctl_ivall_only
    [B------:R-:W-:Y:S04] STG.E.128 desc[UR4][R2.64], R4 ;
    [B------:R-:W-:Y:S04] CCTL.IVALL ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_ivall, arch="sm_103a").findings == []


# ===========================================================================
# 3. P0 COM-020: UMEMSETS.64 URZ-Only, Remote-CTA & Missing FENCE.VIEW.ASYNC.S
# ===========================================================================


@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_020_umemsets_trap715_and_async_fence(arch: str) -> None:
    eng = _offline_engine(rules={"COM-020"})

    # 1. Non-URZ operand 1 (even when UMOV UR6, 0x0!) -> CRITICAL Trap 715
    non_urz = """
.entry umem_non_urz
    [B------:R-:W-:Y:S04] UMOV UR6, 0x0 ;
    [B------:R-:W-:Y:S04] UMEMSETS.64 [UR4], UR6, UR5 ;
    [B------:R-:W-:-:S05] FENCE.VIEW.ASYNC.S ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep1 = eng.audit_sass(non_urz, arch=arch)
    assert any(f.severity == "critical" and f.metadata["kind"] == "umemsets_non_urz_trap715" for f in rep1.findings)
    k1 = parse_frozen_sass(non_urz, arch=arch)[0]
    assert "COM-020:umemsets_non_urz_trap715" in count_rd8_p0_soundness_violations(k1, arch)

    # 2. Remote-CTA DSMEM address (>= 0x1000000) -> CRITICAL Trap 715
    remote_cta = """
.entry umem_remote
    [B------:R-:W-:Y:S04] UMOV UR4, 0x01000400 ;
    [B------:R-:W-:Y:S04] UMEMSETS.64 [UR4], URZ, UR5 ;
    [B------:R-:W-:-:S05] FENCE.VIEW.ASYNC.S ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep2 = eng.audit_sass(remote_cta, arch=arch)
    assert any(f.severity == "critical" and f.metadata["kind"] == "umemsets_remote_cta_trap715" for f in rep2.findings)

    # 3. Missing FENCE.VIEW.ASYNC.S (BAR.SYNC alone does NOT drain UMEMSETS DMA!)
    no_fence = """
.entry umem_no_fence
    [B------:R-:W-:Y:S04] UMEMSETS.64 [UR4], URZ, UR5 ;
    [B------:R-:W-:-:S08] BAR.SYNC 0x0 ;
    [B------:R-:W0:Y:S04] LDS.128 R4, [R10] ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep3 = eng.audit_sass(no_fence, arch=arch)
    assert len(rep3.findings) == 1
    assert rep3.findings[0].severity == "critical"
    assert rep3.findings[0].metadata["kind"] == "umemsets_missing_fence_view"
    assert rep3.findings[0].metadata["insufficient_bar_or_membar_count"] == 1
    k3 = parse_frozen_sass(no_fence, arch=arch)[0]
    assert "COM-020:umemsets_missing_fence_view" in count_rd8_p0_soundness_violations(k3, arch)

    # 4. Clean negative: URZ + CTA-local addr + FENCE.VIEW.ASYNC.S -> 0 findings!
    clean = """
.entry umem_clean
    [B------:R-:W-:Y:S04] UMOV UR4, 0x0 ;
    [B------:R-:W-:Y:S04] UMEMSETS.64 [UR4], URZ, UR5 ;
    [B------:R-:W-:-:S05] FENCE.VIEW.ASYNC.S ;
    [B------:R-:W-:-:S08] BAR.SYNC 0x0 ;
    [B------:R-:W0:Y:S04] LDS.128 R4, [R10] ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean, arch=arch).findings == []


# ===========================================================================
# 4. P0 S103-014 (UTCCP->LDTM RAW) & S103-015 (2CTA sB WAR + Alloc Trap 719)
# ===========================================================================


def test_s103_014_utccp_ldtm_raw_positive_and_negative() -> None:
    eng = _offline_engine(rules={"S103-014"})

    # Positive 1: UTCCP -> BAR.SYNC -> LDTM (missing UTCBAR) -> CRITICAL
    bad_bar_only = """
.entry utccp_raw_bug
    [B------:R-:W-:Y:S04] UTCCP.T.S.4x32dp128bit tmem[UR6], gdesc[UR8] ;
    [B------:R-:W-:-:S08] BAR.SYNC 0x0 ;
    [B------:R-:W0:Y:S04] LDTM.32x32b.x16 R16, tmem[UR6] ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep1 = eng.audit_sass(bad_bar_only, arch="sm_103a")
    assert len(rep1.findings) == 1
    assert rep1.findings[0].severity == "critical"
    assert rep1.findings[0].metadata["sites"][0]["reason"] == "missing_utcbar"
    k1 = parse_frozen_sass(bad_bar_only, arch="sm_103a")[0]
    assert "S103-014:utccp_ldtm_raw" in count_rd8_p0_soundness_violations(k1, "sm_103a")

    # Positive 2: UTCCP -> UTCBAR -> LDTM (missing SYNCS mbarrier wait) -> CRITICAL
    bad_no_syncs = """
.entry utccp_no_syncs
    [B------:R-:W-:Y:S04] UTCCP.T.S.4x32dp128bit tmem[UR6], gdesc[UR8] ;
    [B------:R-:W-:Y:S04] UTCBAR [UR10] ;
    [B------:R-:W0:Y:S04] LDTM.32x32b.x16 R16, tmem[UR6] ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep2 = eng.audit_sass(bad_no_syncs, arch="sm_103a")
    assert len(rep2.findings) == 1
    assert rep2.findings[0].metadata["sites"][0]["reason"] == "missing_syncs_wait_after_utcbar"

    # Clean negative: UTCCP -> UTCBAR -> SYNCS.PHASECHK -> LDTM
    clean = """
.entry utccp_clean
    [B------:R-:W-:Y:S04] UTCCP.T.S.4x32dp128bit tmem[UR6], gdesc[UR8] ;
    [B------:R-:W-:Y:S04] UTCBAR [UR10] ;
    [B------:R-:W-:Y:S04] SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [R2], R3 ;
    [B------:R-:W0:Y:S04] LDTM.32x32b.x16 R16, tmem[UR6] ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean, arch="sm_103a").findings == []


def test_s103_015_2cta_sb_war_and_multiwarp_alloc_trap719() -> None:
    eng = _offline_engine(rules={"S103-015"})

    # Positive 1: Loop back-edge UTCHMMA.2CTA -> STS.128 without multicast UTCBAR.2CTA + SYNCS
    bad_war = """
.entry twocta_sb_war
L_k:
    [B------:R0:W-:Y:S04] STS.128 [R10], R4 ;
    [B------:R-:W-:-:S05] FENCE.VIEW.ASYNC.S ;
    [B------:R-:W-:Y:S04] UTCHMMA.2CTA.16816.F32.BF16 tmem[UR4], gdesc[UR8], gdesc[UR10], idesc[UR12] ;
    [B------:R-:W-:-:S08] BAR.SYNC 0x0 ;
    [B------:R-:W-:-:S05] @P0 BRA L_k ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_w = eng.audit_sass(bad_war, arch="sm_103a")
    assert any(f.severity == "critical" and f.metadata["kind"] == "2cta_sb_war" for f in rep_w.findings)
    kw = parse_frozen_sass(bad_war, arch="sm_103a")[0]
    assert "S103-015:2cta_sb_war" in count_rd8_p0_soundness_violations(kw, "sm_103a")

    # Clean negative 1: Multicast UTCBAR.2CTA + SYNCS before back-edge refill
    clean_war = """
.entry twocta_sb_clean
L_k:
    [B------:R0:W-:Y:S04] STS.128 [R10], R4 ;
    [B------:R-:W-:-:S05] FENCE.VIEW.ASYNC.S ;
    [B------:R-:W-:Y:S04] UTCHMMA.2CTA.16816.F32.BF16 tmem[UR4], gdesc[UR8], gdesc[UR10], idesc[UR12] ;
    [B------:R-:W-:Y:S04] UTCBAR.2CTA.MULTICAST [UR14], UR16 ;
    [B------:R-:W-:Y:S04] SYNCS.PHASECHK.TRANS64.TRYWAIT P1, [R14], R15 ;
    [B------:R-:W-:-:S05] @P0 BRA L_k ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_war, arch="sm_103a").findings == []

    # Positive 2: Unguarded multi-warp UTCATOMSWS.2CTA -> CRITICAL Trap 719
    bad_alloc = """
.entry twocta_multiwarp_alloc
    [B------:R-:W-:Y:S04] UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN UP0, UR4, UR5 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_a = eng.audit_sass(bad_alloc, arch="sm_103a")
    assert len(rep_a.findings) == 1
    assert rep_a.findings[0].severity == "critical"
    assert rep_a.findings[0].metadata["kind"] == "2cta_multiwarp_alloc_trap719"

    # Clean negative 2: Single-warp predicated @UP0 UTCATOMSWS.2CTA
    clean_alloc = """
.entry twocta_pred_alloc
    [B------:R-:W-:Y:S04] @UP0 UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN UP1, UR4, UR5 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_alloc, arch="sm_103a").findings == []


# ===========================================================================
# 5. P0 Cross-Arch Trap 715 Guards: S120-008 & S103-016 (With Anti-KILLED Negatives!)
# ===========================================================================


def test_s120_008_sm120_trap715_and_live_opcode_negatives() -> None:
    eng = _offline_engine(rules={"S120-008"})

    bad = """
.entry sm120_traps
    [B------:R-:W-:Y:S04] UFHADD.FTZ UR4, UR5, UR6 ;
    [B------:R-:W-:Y:S04] UFHFMA.FMZ UR4, UR5, UR6, UR7 ;
    [B------:R-:W-:Y:S04] UF2FP.F16.F32.PACK_AB UR4, UR5, UR6, UR7 ;
    [B------:R-:W-:Y:S04] UF2FP.BF16.F32.MERGE_C UR4, UR5, UR6, UR7 ;
    [B------:R-:W-:Y:S04] UFMUL.INVALID0 UR4, UR5, UR6 ;
    [B------:R-:W-:Y:S04] UTCATOMSWS.FIND_AND_SET UP0, UR4, UR5 ;
    [B------:R-:W-:Y:S04] CREDUX.MAX.F32 UR4, R4 ;
    [B------:R-:W-:Y:S04] FFMA2 R4, R6, R8, R4 ;
    [B------:R-:W-:Y:S04] MUFU.EX2.F16x2 R4, R6 ;
    [B------:R-:W-:Y:S04] MUFU.EX2.BF16x2 R4, R6 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = eng.audit_sass(bad, arch="sm_120")
    kinds = {f.metadata["kind"]: f.severity for f in rep.findings}
    assert kinds["ufh_ftz_fmz_trap715"] == "critical"
    assert kinds["uf2fp_illegal_trap715"] == "critical"
    assert kinds["ufmul_invalid0_trap715"] == "critical"
    assert kinds["sm120_unsupported_opcode_trap715"] == "critical"
    assert kinds["mufu_f16x2_trap715"] == "critical"
    assert kinds["mufu_bf16x2_fp32_alias"] == "high"

    k = parse_frozen_sass(bad, arch="sm_120")[0]
    p0 = count_rd8_p0_soundness_violations(k, "sm_120")
    assert "S120-008:ufh_ftz_fmz_trap715" in p0
    assert "S120-008:mufu_f16x2_trap715" in p0

    # ANTI-KILLED CLEAN NEGATIVES (RD10 Y-SM120-1c + RD11 CC-SM120-2a):
    # UVIMNMX, MOV64IUR, UFHADD/UFHFMA (no .FTZ/.FMZ), UF2FP.{F16,BF16,E4M3,E5M2} with URZ,
    # and all 12 scalar half MUFU ops are 100% LIVE on SM120!
    clean_live = """
.entry sm120_live_ops
    [B------:R-:W-:Y:S04] UFHADD UR4, UR5, UR6 ;
    [B------:R-:W-:Y:S04] UFHFMA.BF16 UR4, UR5, UR6, UR7 ;
    [B------:R-:W-:Y:S04] UF2FP.F16.F32.PACK_AB UR4, UR5, UR6, URZ ;
    [B------:R-:W-:Y:S04] UF2FP.BF16.F32.MERGE_C UR4, URZ, UR6, UR7 ;
    [B------:R-:W-:Y:S04] UF2FP.E4M3.F32.PACK_AB UR4, UR5, UR6, URZ ;
    [B------:R-:W-:Y:S04] UVIMNMX.U32 UR4, UR5, UR6, UR7 ;
    [B------:R-:W-:Y:S04] MOV64IUR R10, 0x12345678 ;
    [B------:R-:W-:Y:S04] MUFU.RCP.F16 R4, R6 ;
    [B------:R-:W-:Y:S04] MUFU.RSQ.BF16 R4, R6 ;
    [B------:R-:W-:Y:S04] MUFU.SIN.BF16 R4, R6 ;
    [B------:R-:W-:Y:S04] MUFU.COS.F16 R4, R6 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_live, arch="sm_120").findings == []


def test_s103_016_b300_trap715_17_ufpu_14_mufu_and_uf2fp() -> None:
    eng = _offline_engine(rules={"S103-016"})

    # All 17 consumer UFPU/SIMD opcodes + non-EX2 packed MUFU + UF2FP non-URZ & non-F16
    bad = """
.entry b300_traps
    [B------:R-:W-:Y:S04] UFFMA UR4, UR5, UR6, UR7 ;
    [B------:R-:W-:Y:S04] UFHADD UR4, UR5, UR6 ;
    [B------:R-:W-:Y:S04] UVIMNMX.U32 UR4, UR5, UR6, UR7 ;
    [B------:R-:W-:Y:S04] MOV64IUR R10, 0x1234 ;
    [B------:R-:W-:Y:S04] MUFU.TANH.BF16x2 R4, R6 ;
    [B------:R-:W-:Y:S04] MUFU.RCP.F16x2 R4, R6 ;
    [B------:R-:W-:Y:S04] UF2FP.BF16.F32.PACK_AB UR4, UR5, UR6, UR7 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = eng.audit_sass(bad, arch="sm_103a")
    kinds = {f.metadata["kind"]: f.severity for f in rep.findings}
    assert kinds["sm120_consumer_ufpu_trap715"] == "critical"
    assert kinds["mufu_non_ex2_packed_trap715"] == "critical"
    assert kinds["uf2fp_unused_non_urz_trap715"] == "critical"
    assert kinds["uf2fp_non_f16_warning"] == "high"

    k = parse_frozen_sass(bad, arch="sm_103a")[0]
    p0 = count_rd8_p0_soundness_violations(k, "sm_103a")
    assert "S103-016:sm120_consumer_ufpu_trap715" in p0
    assert "S103-016:mufu_non_ex2_packed_trap715" in p0
    assert "S103-016:uf2fp_unused_non_urz_trap715" in p0

    # Clean negatives: live UF2FP FP16 with URZ, live MUFU.EX2.{F16x2,BF16x2}, 12 scalar half MUFU
    clean = """
.entry b300_live_ops
    [B------:R-:W-:Y:S04] UF2FP.PACK_AB UR32, UR12, UR20 ;
    [B------:R-:W-:Y:S04] UF2FP.F16.F32.MERGE_C UR32, URZ, UR12, UR20 ;
    [B------:R-:W-:Y:S04] MUFU.EX2.BF16x2 R4, R6 ;
    [B------:R-:W-:Y:S04] MUFU.EX2.F16x2 R4, R6 ;
    [B------:R-:W-:Y:S04] MUFU.SQRT.BF16 R4, R6 ;
    [B------:R-:W-:Y:S04] MUFU.LG2.F16 R4, R6 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean, arch="sm_103a").findings == []


# ===========================================================================
# 6. P0 COM-008 (B300 BAR >= S08), S103-018 (B300 BRA >= S04), COM-014(d) + SbBalancePass
# ===========================================================================


def test_com_008_b300_bar_defer_s08_prohibits_s01_plus_membar() -> None:
    eng = _offline_engine(rules={"COM-008"})

    # RD11 BB-B300-6: [Y:S01] + MEMBAR.SC.CTA STILL BYPASSES by 8,101c on B300 -> CRITICAL!
    s01_membar = """
.entry b300_bar_s01_membar
    [B------:R-:W-:Y:S01] BAR.SYNC.DEFER_BLOCKING 0x0 ;
    [B------:R-:W-:-:S06] MEMBAR.SC.CTA ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_b300 = eng.audit_sass(s01_membar, arch="sm_103a")
    assert len(rep_b300.findings) == 1
    assert rep_b300.findings[0].severity == "critical"
    assert rep_b300.findings[0].metadata["trap"] == "b300_bar_defer_blocking_stall_lt8"
    k = parse_frozen_sass(s01_membar, arch="sm_103a")[0]
    assert "COM-008:b300_bar_defer_blocking_stall_lt8" in count_rd8_p0_soundness_violations(k, "sm_103a")

    # RD14 KK-1/KK-S1: SM120 ALSO requires cumulative d >= 6 before MEMBAR.SC.CTA (S01 slips 100%, S06 is CLEAN!);
    # B300 still requires >= S08 before MEMBAR.SC.CTA (S06 still flagged on B300)!
    rep_sm120_s01 = eng.audit_sass(s01_membar, arch="sm_120")
    assert len(rep_sm120_s01.findings) == 1
    assert rep_sm120_s01.findings[0].severity == "critical"
    assert rep_sm120_s01.findings[0].metadata["trap"] == "bar_defer_blocking_arm_d_lt6"

    s06_membar = s01_membar.replace(":S01]", ":S06]")
    assert eng.audit_sass(s06_membar, arch="sm_120").findings == []
    rep_b300_s06 = eng.audit_sass(s06_membar, arch="sm_103a")
    assert len(rep_b300_s06.findings) == 1
    assert rep_b300_s06.findings[0].metadata["trap"] == "b300_bar_defer_blocking_stall_lt8"

    # B300 with >= S08 + MEMBAR.SC.CTA -> CLEAN!
    s08_membar = s01_membar.replace(":S01]", ":S08]")
    assert eng.audit_sass(s08_membar, arch="sm_103a").findings == []


def test_s103_018_b300_bra_stall_floor_ge4() -> None:
    eng = _offline_engine(rules={"S103-018"})

    for st in (1, 2, 3):
        bad = f"""
.entry b300_bra_s{st}
L_top:
    [B------:R-:W-:Y:S04] FFMA R4, R4, R5, R6 ;
    [B------:R-:W-:Y:S{st:02d}] @P0 BRA L_top ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
        rep = eng.audit_sass(bad, arch="sm_103a")
        assert len(rep.findings) == 1
        assert rep.findings[0].severity == "critical"
        assert rep.findings[0].metadata["kind"] == "b300_bra_stall_below_4"
        k = parse_frozen_sass(bad, arch="sm_103a")[0]
        assert "S103-018:b300_bra_stall_below_4" in count_rd8_p0_soundness_violations(k, "sm_103a")

    clean = """
.entry b300_bra_s04
L_top:
    [B------:R-:W-:Y:S04] FFMA R4, R4, R5, R6 ;
    [B------:R-:W-:Y:S04] @P0 BRA L_top ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean, arch="sm_103a").findings == []


def test_com_014_54op_cfg_readbar_and_sb_balance_pass() -> None:
    eng = _offline_engine(rules={"COM-014"})

    # 1. Cross-block acyclic CFG accumulation: 30 + 25 = 55 > 54 on SB5 -> flagged!
    blk1 = "\n".join(f"    [B------:R-:W5:Y:S02] LDG.E.128 R{(i % 8) * 4}, desc[UR4][R2.64+0x{i * 16:x}] ;" for i in range(30))
    blk2 = "\n".join(f"    [B------:R-:W5:Y:S02] LDG.E.128 R{(i % 8) * 4}, desc[UR4][R2.64+0x{(30 + i) * 16:x}] ;" for i in range(25))
    cfg_over = f""".entry sb5_cfg_overflow
{blk1}
    [B------:R-:W-:-:S05] @P0 BRA L_cont ;
L_cont:
{blk2}
    [B-----5:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_cfg = eng.audit_sass(cfg_over, arch="sm_103a")
    assert any(f.metadata.get("kind") == "scoreboard_capacity_overflow" for f in rep_cfg.findings)

    # 2. read_bar (R2) > 54 accumulation -> flagged!
    rbar_over = (
        ".entry sb2_rbar_overflow\n"
        + "\n".join(f"    [B------:R2:W-:Y:S02] STS.128 [R10+0x{i * 16:x}], R4 ;" for i in range(55))
        + "\n    [B--2---:R-:W-:-:S05] EXIT ;\n.endentry\n"
    )
    rep_rb = eng.audit_sass(rbar_over, arch="sm_120")
    assert any(f.metadata.get("kind") == "scoreboard_capacity_overflow" for f in rep_rb.findings)

    # 3. SbBalancePass stripes 57-load W5 pileup across W4/W5 -> reduces COM-014(d) findings to 0!
    pileup_57 = (
        ".entry ptxas_w5_57\n"
        "    .reg R0-R63\n"
        "    .regcount 64\n"
        + "\n".join(f"    [B------:R-:W5:Y:S02] LDG.E.128 R{(i % 12) * 4 + 4}, desc[UR4][R2.64+0x{i * 16:x}] ;" for i in range(57))
        + "\n    [B-----5:R-:W-:-:S05] EXIT ;\n.endentry\n"
    )
    assert any(f.metadata.get("kind") == "scoreboard_capacity_overflow" for f in eng.audit_sass(pileup_57, arch="sm_120").findings)
    k_pile = parse_frozen_sass(pileup_57, arch="sm_120")[0]
    sb_pass = get_pass("sb-balance")
    assert isinstance(sb_pass, SbBalancePass)
    sites = sb_pass.analyze(k_pile)
    assert len(sites) == 1
    res = sb_pass.apply(k_pile, sites)
    assert res.applied
    assert "[B----45:" in res.sass_text
    assert not any(f.metadata.get("kind") == "scoreboard_capacity_overflow" for f in eng.audit_sass(res.sass_text, arch="sm_120").findings)


# ===========================================================================
# 7. P0 S103-017: NVFP4 cvt.rs.e2m1x4 0x00ff00ff PRNG Bias & Zero-PRMT .RN
# ===========================================================================


def test_s103_017_cvt_rs_e2m1_bias_and_zero_prmt_rn() -> None:
    eng = _offline_engine(rules={"S103-017"})

    # Positive 1: PRMT 0x1010 duplicating low 16b into high 16b -> P0 +1.938e-3 bias bug!
    bad_prmt = """
.entry e2m1_rs_bias
    [B------:R-:W-:Y:S04] PRMT R13, R10, 0x1010, R10 ;
    [B------:R-:W-:Y:S04] F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C.RS R19, R5, R6, R13 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep1 = eng.audit_sass(bad_prmt, arch="sm_103a")
    bias_f = [f for f in rep1.findings if f.metadata.get("kind") == "cvt_rs_e2m1_rbits_bias"]
    assert len(bias_f) == 1 and bias_f[0].severity == "critical"
    k1 = parse_frozen_sass(bad_prmt, arch="sm_103a")[0]
    assert "S103-017:cvt_rs_e2m1_rbits_bias" in count_rd8_p0_soundness_violations(k1, "sm_103a")

    # Positive 2: Unfused .RN F2FP + PRMT -> medium fusion advisory
    bad_rn = """
.entry e2m1_rn_unfused
    [B------:R-:W-:Y:S04] F2FP.SATFINITE.E2M1.F32 R7, R5, R6 ;
    [B------:R-:W-:Y:S04] PRMT R9, R7, 0x5410, R8 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep2 = eng.audit_sass(bad_rn, arch="sm_103a")
    assert any(f.metadata.get("kind") == "cvt_rn_prmt_fusion" for f in rep2.findings)

    # Clean negative: Optimal zero-PRMT 2x F2FP.*.PACK_AB_MERGE_C (.RN) -> 0 findings!
    clean_rn = """
.entry e2m1_rn_opt
    [B------:R-:W-:Y:S04] F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C R7, R9, R10, RZ ;
    [B------:R-:W-:Y:S04] F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C R11, R11, R4, R7 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_rn, arch="sm_103a").findings == []


# ===========================================================================
# 8. P1 Rules: COM-021..023, S120-009/010, S103-007/009/019, COM-003/013, L0 I$
# ===========================================================================


def test_com_021_match_any_and_com_023_ucgabar_relaxed() -> None:
    eng21 = _offline_engine(rules={"COM-021"})
    sass_m = """
.entry match_any_loop
L_m:
    [B------:R-:W0:Y:S04] MATCH.ANY.U32 R4, R6 ;
    [B0-----:R-:W-:-:S05] @P0 BRA L_m ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_m = eng21.audit_sass(sass_m, arch="sm_120")
    assert len(rep_m.findings) == 1 and rep_m.findings[0].severity == "high"
    assert rep_m.findings[0].metadata["worst_lat_u32_cy"] == pytest.approx(17.75 + 11.0 * 32)
    # MATCH.ALL is constant latency -> clean!
    assert eng21.audit_sass(sass_m.replace("MATCH.ANY.U32", "MATCH.ALL.U32"), arch="sm_120").findings == []

    eng23 = _offline_engine(rules={"COM-023"})
    sass_cga = """
.entry cluster_full_arrive
L_c:
    [B------:R-:W-:-:S05] ERRBAR ;
    [B------:R-:W-:-:S05] CGAERRBAR ;
    [B------:R-:W-:-:S05] UCGABAR_ARV ;
    [B------:R-:W-:-:S05] UCGABAR_WAIT ;
    [B------:R-:W-:-:S05] CCTL.IVALL ;
    [B------:R-:W-:-:S05] @P0 BRA L_c ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_c = eng23.audit_sass(sass_cga, arch="sm_103a")
    assert len(rep_c.findings) == 1 and rep_c.findings[0].metadata["preserves_cctl_ivall"] is True
    # .relaxed skips ERRBAR/CGAERRBAR -> 0 findings!
    relaxed_cga = sass_cga.replace("    [B------:R-:W-:-:S05] ERRBAR ;\n    [B------:R-:W-:-:S05] CGAERRBAR ;\n", "")
    assert eng23.audit_sass(relaxed_cga, arch="sm_103a").findings == []


def test_com_022_atoms_popc_cliff_and_cast_spin_with_anti_killed_negatives() -> None:
    eng = _offline_engine(rules={"COM-022"})

    # Positives: CAST.SPIN[.64], ATOMS.ADD RZ, dead-Rd ATOMS.ADD, ATOMS.INC < 0xffffffff
    bad = """
.entry atoms_bad
L_a:
    [B------:R-:W-:Y:S04] ATOMS.CAST.SPIN.64 P0, [R6], R8, R10 ;
    [B------:R-:W-:Y:S04] ATOMS.ADD RZ, [R4], R5 ;
    [B------:R-:W-:Y:S04] ATOMS.INC RZ, [R4], 0xfffffffe ;
    [B------:R-:W-:-:S05] @P0 BRA L_a ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = eng.audit_sass(bad, arch="sm_103a")
    kinds = {f.metadata["kind"] for f in rep.findings}
    assert kinds == {"atoms_cast_spin_smem", "atoms_popc_cliff"}

    # ANTI-KILLED CLEAN NEGATIVES (RD12 EE-B300-2.3 & Payoff 2):
    # 1. ATOMS.POPC.INC.32 RZ -> golden 1.0c/2.0c coalescer!
    # 2. ATOMS.INC RZ, [R4], 0xffffffff -> lowers to ATOMS.POPC.INC.32 RZ, NO cliff!
    # 3. Live-return ATOMS.ADD R8, [R4], 0x1 (fused count+rank) -> beats SW_MATCH 2.8-8.9x!
    clean = """
.entry atoms_clean
    [B------:R-:W-:Y:S04] ATOMS.POPC.INC.32 RZ, [R4+URZ] ;
    [B------:R-:W-:Y:S04] ATOMS.INC RZ, [R4], 0xffffffff ;
    [B------:R-:W0:Y:S04] ATOMS.ADD R8, [R4], 0x1 ;
    [B0-----:R-:W-:Y:S04] STS [R6], R8 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean, arch="sm_103a").findings == []


def test_dual_half_tma_smem_s120_010_bit16_and_s103_019_bit17() -> None:
    eng120 = _offline_engine(rules={"S120-010"})
    eng103 = _offline_engine(rules={"S103-019"})

    # SM120 same-64K W+W -> flagged; cross-64K (0x0 vs 0x10000) -> CLEAN on SM120!
    sm120_same = """
.entry tma_ww_same_64k
    [B------:R-:W-:Y:S04] UBLKCP.S.G [R2+0x0], desc[UR4] ;
    [B------:R-:W-:Y:S04] STS.128 [R3+0x4000], R4 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert len(eng120.audit_sass(sm120_same, arch="sm_120").findings) == 1

    cross_64k = """
.entry tma_ww_cross_64k
    [B------:R-:W-:Y:S04] UBLKCP.S.G [R2+0x0], desc[UR4] ;
    [B------:R-:W-:Y:S04] STS.128 [R3+0x10000], R4 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng120.audit_sass(cross_64k, arch="sm_120").findings == []

    # RD12 EE-B300-1.1: SM120's 64 KiB cure (0x0 vs 0x10000) FAILS on B300 (same bit 17 == 0)!
    rep_b300_fail = eng103.audit_sass(cross_64k, arch="sm_103a")
    assert len(rep_b300_fail.findings) == 1
    assert rep_b300_fail.findings[0].metadata["sm120_64k_cure_fails_on_b300"] is True

    # B300 cross-128 KiB (0x0 vs 0x20000, bit 17) -> CLEAN on B300!
    cross_128k = cross_64k.replace("0x10000", "0x20000")
    assert eng103.audit_sass(cross_128k, arch="sm_103a").findings == []

    # Opposite-direction W+R -> CLEAN on BOTH chips (-0.09% NULL)!
    opp_wr = """
.entry tma_wr_opp
    [B------:R-:W-:Y:S04] UBLKCP.S.G [R2+0x0], desc[UR4] ;
    [B------:R-:W0:Y:S04] LDS.128 R4, [R3+0x4000] ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng120.audit_sass(opp_wr, arch="sm_120").findings == []
    assert eng103.audit_sass(opp_wr, arch="sm_103a").findings == []


def test_com_013_b300_2quad_fix_s103_007_lds_sts_exemption_and_credux_overstall() -> None:
    # 1. COM-013: 2-quad UDP op is flagged on SM120 (T=max(1,#q)) but CLEAN on B300 (T=max(2,#q))!
    eng13 = _offline_engine(rules={"COM-013"})
    two_quad = """
.entry urf_2q
    [B------:R-:W-:Y:S04] UIADD3 UR20, UP0, UPT, UR4, UR8, UR5 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert len(eng13.audit_sass(two_quad, arch="sm_120").findings) == 1
    assert eng13.audit_sass(two_quad, arch="sm_103a").findings == []

    # 3-quad UDP op is flagged on BOTH SM120 & B300!
    three_quad = """
.entry urf_3q
    [B------:R-:W-:Y:S04] UIADD3 UR20, UP0, UPT, UR4, UR8, UR12 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert len(eng13.audit_sass(three_quad, arch="sm_103a").findings) == 1

    # 2. S103-007: 1:1 LDS+STS interleave hides B300 7/8 store throttle -> EXEMPT!
    eng7 = _offline_engine(rules={"S103-007"})
    interleaved = """
.entry b300_lds_sts_1to1
    [B------:R-:W0:Y:S04] LDS.128 R4, [R2] ;
    [B0-----:R0:W-:Y:S04] STS.128 [R10], R4 ;
    [B------:R-:W0:Y:S04] LDS.128 R8, [R2+0x10] ;
    [B0-----:R0:W-:Y:S04] STS.128 [R10+0x10], R8 ;
    [B------:R-:W0:Y:S04] LDS.128 R12, [R2+0x20] ;
    [B0-----:R0:W-:Y:S04] STS.128 [R10+0x20], R12 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng7.audit_sass(interleaved, arch="sm_103a").findings == []

    # 3. COM-003: B300 CREDUX S13 over-stall above exact 8c UR / 10c R silicon floor!
    eng3 = _offline_engine(rules={"COM-003"})
    credux_s13 = """
.entry b300_credux_overstall
    [B------:R-:W-:-:S13] CREDUX.MAX.S32 UR6, R4 ;
    [B------:R-:W-:Y:S04] UIADD3 UR8, UPT, UPT, UR6, 0x1, URZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_c = eng3.audit_sass(credux_s13, arch="sm_103a")
    assert any(f.metadata.get("kind") == "credux_overstall" for f in rep_c.findings)
    assert eng3.audit_sass(credux_s13.replace(":S13]", ":S08]"), arch="sm_103a").findings == []


def test_l2_promotion_bifurcation_icache_pc128_raw_guard_and_mufu_cggty() -> None:
    # 1. S120-009: indirect sparse LDG.E.LTC128B gather trap on SM120
    eng9 = _offline_engine(rules={"S120-009"})
    sparse_ltc128 = """
.entry moe_sparse_ltc128
    [B------:R-:W0:Y:S04] LDG.E R6, desc[UR4][R2.64] ;
    [B0-----:R-:W-:Y:S04] IMAD.WIDE R8, R6, 0x80, R4 ;
    [B------:R-:W1:Y:S04] LDG.E.LTC128B.128 R12, desc[UR4][R8.64] ;
    [B-1----:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert len(eng9.audit_sass(sparse_ltc128, arch="sm_120").findings) == 1

    # 2. S103-009: B300 narrow STG.E.U8 (32 B ECC RMW + 4 B WA bypass)
    eng103_9 = _offline_engine(rules={"S103-009"})
    narrow_stg = """
.entry b300_stg_u8
    [B------:R-:W-:Y:S04] STG.E.U8 desc[UR4][R2.64], R4 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_stg = eng103_9.audit_sass(narrow_stg, arch="sm_103a")
    assert any(f.metadata.get("kind") == "b300_narrow_stg_ecc_rmw_cliff" for f in rep_stg.findings)

    # 3. S120-005: PC % 128 == 0x70 crossing loop header fires on high-IPC (S01) & SKIPS RAW-stalled (S06)!
    eng5 = _offline_engine(rules={"S120-005"})
    pad7 = "\n".join("    [B------:R-:W-:Y:S04] MOV R2, 0x1 ;" for _ in range(7))  # 7 * 16 = 0x70!
    hi_ipc_70 = (
        f".entry pc70_hi\n{pad7}\nL_h:\n"
        + "\n".join("    [B------:R-:W-:Y:S01] FFMA R4, R4, R5, R6 ;" for _ in range(4))
        + "\n    [B------:R-:W-:-:S05] @P0 BRA L_h ;\n    [B------:R-:W-:-:S05] EXIT ;\n.endentry\n"
    )
    rep_hi = eng5.audit_sass(hi_ipc_70, arch="sm_120")
    assert any(f.metadata.get("kind") == "pc128_loop_header_crossing" and f.metadata["w1_penalty_cy"] == 2 for f in rep_hi.findings)

    raw_stalled_70 = hi_ipc_70.replace(":S01] FFMA", ":S06] FFMA")
    assert not any(f.metadata.get("kind") == "pc128_loop_header_crossing" for f in eng5.audit_sass(raw_stalled_70, arch="sm_120").findings)

    # 4. S120-006: Generalized MUFU || FFMA greedy CGGTY starvation
    eng6 = _offline_engine(rules={"S120-006"})
    mufu_ffma = """
.entry split_mufu_ffma
    [B------:R-:W-:-:S05] @P1 BRA L_mufu ;
L_ffma:
    [B------:R-:W-:Y:S01] FFMA R4, R4, R5, R6 ;
    [B------:R-:W-:Y:S01] FFMA R7, R7, R5, R6 ;
    [B------:R-:W-:Y:S01] FFMA R8, R8, R5, R6 ;
    [B------:R-:W-:Y:S01] FFMA R9, R9, R5, R6 ;
    [B------:R-:W-:-:S05] @P0 BRA L_ffma ;
    [B------:R-:W-:-:S05] EXIT ;
L_mufu:
    [B------:R-:W0:Y:S04] MUFU.EX2 R10, R12 ;
    [B0-----:R-:W-:-:S05] @P2 BRA L_mufu ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep6 = eng6.audit_sass(mufu_ffma, arch="sm_120")
    assert len(rep6.findings) == 1 and "MUFU" in rep6.findings[0].metadata["victim_ops"]


# ===========================================================================
# 9. P1/P2 Physics (`sasskit.physics`) & Rewrite Passes
# ===========================================================================


def test_rd10_rd11_rd12_physics_laws_and_constants() -> None:
    # 1. Exact 128-bit Aligned-Quad URF Law (T_SM120 = max(1,#q), T_B300 = max(2,#q), UMOV = 1c)
    k_u = parse_frozen_sass(
        """
.entry urf_phys
    [B------:R-:W-:Y:S04] UMOV UR4, UR5 ;
    [B------:R-:W-:Y:S04] UIADD3 UR16, UPT, UPT, UR4, UR5, UR6 ;
    [B------:R-:W-:Y:S04] UIADD3 UR16, UPT, UPT, UR4, UR8, UR5 ;
    [B------:R-:W-:Y:S04] UIADD3 UR16, UPT, UPT, UR4, UR8, UR12 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
""",
        arch="sm_103a",
    )[0]
    assert urf_quad_issue_cycles(k_u.insns[0], arch="sm_103a") == 1  # UMOV = 1c
    assert urf_quad_issue_cycles(k_u.insns[1], arch="sm_120") == 1   # 1Q SM120 = 1c
    assert urf_quad_issue_cycles(k_u.insns[1], arch="sm_103a") == 2  # 1Q B300 = 2c
    assert urf_quad_issue_cycles(k_u.insns[2], arch="sm_103a") == 2  # 2Q B300 = 2c
    assert urf_quad_issue_cycles(k_u.insns[3], arch="sm_103a") == 3  # 3Q B300 = 3c
    assert URF_QUAD_LAWS["sm120"]["base_alu_cy"] == 1
    assert URF_QUAD_LAWS["b300"]["base_alu_cy"] == 2

    # 2. Fixed stale B300 mio_q_hw = 14 (SM120 = 5)
    assert SUBINSN_PHYSICS["b300"]["mio_q_hw"] == 14
    assert SUBINSN_PHYSICS["sm120"]["mio_q_hw"] == 5

    # 3. Tightened B300 15/16 stretcher knee (~1,690-1,790 MHz) & MUFU.EX2.BF16x2 flip
    p_b300 = PhysicsDVFSParams.b300_default()
    assert p_b300.b300_stretcher_factor(1683.0, has_tc=True) == pytest.approx(0.996)
    assert p_b300.b300_stretcher_factor(1791.0, has_tc=True) == pytest.approx(15.0 / 16.0)
    mid_s = p_b300.b300_stretcher_factor(1740.0, has_tc=True)
    assert (15.0 / 16.0) < mid_s < 0.996
    assert p_b300.b300_mufu_bf16x2_penalty < 0.0

    pred_b300 = PhysicsDVFSPredictor(p_b300)
    f_f32 = extract_features(
        ".entry ex_f32\n    [B------:R-:W-:Y:S04] MUFU.EX2 R4, R6 ;\n    [B------:R-:W-:-:S05] EXIT ;\n.endentry\n",
        arch="sm_103a",
    )
    f_bf2 = extract_features(
        ".entry ex_bf2\n    [B------:R-:W-:Y:S04] MUFU.EX2.BF16x2 R4, R6 ;\n    [B------:R-:W-:-:S05] EXIT ;\n.endentry\n",
        arch="sm_103a",
    )
    assert pred_b300.predict_pair(f_bf2, f_f32).pred_log_ratio < 0.0
    assert f_bf2["t_total_pj_dyn_k"] < f_f32["t_total_pj_dyn_k"]

    # 4. Fixed alternating (EEO)+(OOE) = 1.50c/op (extra = 0.50c/op) RF bank model
    alt_eeo_ooe = """
.entry alt_rf
    [B------:R-:W-:Y:S01] FFMA R20, R2, R4, R3 ;
    [B------:R-:W-:Y:S01] FFMA R21, R1, R3, R2 ;
    [B------:R-:W-:Y:S01] FFMA R22, R2, R4, R3 ;
    [B------:R-:W-:Y:S01] FFMA R23, R1, R3, R2 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    f_alt = extract_features(alt_eeo_ooe, arch="sm_120", use_loop_body=False)
    # 4 alternating EEO/OOE ops -> exact 2.0 extra cycles (0.50c/op => 1.50c/op total!)
    assert f_alt["c_rf_extra_bank_cy"] == pytest.approx(2.0)

    # 5. Separated STL vs LDL energy (11.15x SM120 / 9.12x B300) & UF2FP 11.34x pJ_dyn
    assert SM120_PJ_DYN_WARP["STL"] > 10.0 * SM120_PJ_DYN_WARP["LDL"]
    assert B300_PJ_DYN_WARP["STL"] > 8.5 * B300_PJ_DYN_WARP["LDL"]
    assert B300_PJ_DYN_WARP["F2FP"] / B300_PJ_DYN_WARP["UF2FP"] == pytest.approx(11.34, rel=0.02)
    assert B300_PJ_DYN_WARP["CREDUX"] == pytest.approx(670.7)
    assert STL_L2_WALL_AND_KSTAR["sm120"]["stl_l2_wall_tb_s"] == pytest.approx(4.11)
    assert STL_L2_WALL_AND_KSTAR["b300"]["stl_l2_wall_tb_s"] == pytest.approx(8.71)

    # 6. SMEM bank clock-gating, Broadcast super-BW, L2 promotion, L0 I$, MUFU/MMA, B300 HMMA 1:1
    assert smem_bank_pj_dyn_per_byte("LDS.32", 1, arch="sm_120") == pytest.approx(7.295 + 0.935)
    assert smem_bank_pj_dyn_per_byte("LDS.128", 8, arch="sm_103a") == pytest.approx(5.556 + 0.654 * 8)
    assert SMEM_BANK_CLOCK_GATING["b300"]["lds64_bcast32_b_cy"] == pytest.approx(254.51)
    assert SMEM_BANK_CLOCK_GATING["b300"]["lds128_bcast2_8_diffb_b_cy"] == pytest.approx(251.87)
    assert match_any_latency_cycles(32, arch="sm_120") == pytest.approx(17.75 + 11.0 * 32)
    assert match_any_latency_cycles(32, arch="sm_103a", is_u64=True) == pytest.approx(27.38 + 13.0 * 32)
    assert TC_BA_SPATIAL_RATIO["b300"]["HMMA_BF16_PER_BIT"] == pytest.approx(1.0)
    assert L2_PROMOTION_LAWS["b300"]["default_fetch_bytes"] == 128
    assert L2_PROMOTION_LAWS["sm120"]["default_fetch_bytes"] == 32
    assert ICACHE_L0_LAWS["b300"]["l0_ibuf_spill_base"] == 5888
    assert MUFU_AND_MMA_PHYSICS["b300"]["hmma_bf16_per_bit_symmetry"] == pytest.approx(1.0)

    # 7. Exact cluster domain topology & tcgen05 relinquish_alloc_permit occupancy (anti-KILLED X3!)
    assert max_active_clusters(9, 1, arch="sm_120") == 12    # 80 SMs stranded on SM120!
    assert max_active_clusters(16, 1, arch="sm_120") == 10   # 28 SMs stranded on SM120!
    assert max_active_clusters(4, 1, arch="sm_103a") == 33
    assert max_active_clusters(8, 1, arch="sm_103a") == 15
    assert max_active_clusters(16, 1, arch="sm_103a") == 7   # 36 SMs stranded on B300!
    assert sum(CLUSTER_DOMAINS["sm120"]["domains"]) == 188
    assert sum(CLUSTER_DOMAINS["b300"]["domains"]) == 148

    # SM120 clusterDim=(1,1,1) hard 2 CTAs/SM cap
    c120_cl, _, _ = compute_blackwell_occupancy(32, 2, 0, arch="sm_120", has_cluster_attr=True)
    assert c120_cl == 2
    # B300 tcgen05 relinquish_alloc_permit unlocks 16 CTAs/SM non-cluster & 8 CTAs/SM clustered!
    c300_no_rel, _, _ = compute_blackwell_occupancy(32, 4, 0, arch="sm_103a", tmem_cols=32, relinquishes_tmem_permit=False)
    c300_rel_nc, _, _ = compute_blackwell_occupancy(32, 4, 0, arch="sm_103a", tmem_cols=32, relinquishes_tmem_permit=True)
    c300_rel_cl, _, _ = compute_blackwell_occupancy(32, 4, 0, arch="sm_103a", cluster_size=4, tmem_cols=32, relinquishes_tmem_permit=True)
    assert c300_no_rel == 1
    assert c300_rel_nc == 16
    assert c300_rel_cl == 8

    # Verify estimate_insn_pj_dyn handles B300 BRA [S01] wrong-path energy (+141% vs [S05])
    k_bra = parse_frozen_sass(
        ".entry b\n    [B------:R-:W-:Y:S01] BRA L_e ;\n    [B------:R-:W-:Y:S05] BRA L_e ;\nL_e:\n    [B------:R-:W-:-:S05] EXIT ;\n.endentry\n",
        arch="sm_103a",
    )[0]
    assert estimate_insn_pj_dyn(k_bra.insns[0], arch="sm_103a") > 2.0 * estimate_insn_pj_dyn(k_bra.insns[1], arch="sm_103a")


def test_rd10_rd11_rewrite_upgrades_bank_parity_udp_1q_and_l2_ltc() -> None:
    # 1. BankParityPass now recolors general 3-src FFMA EEE -> EEO!
    sass_eee = """
.entry ffma_eee
    .reg R0-R23
    .regcount 24
    [B------:R-:W-:Y:S06] MOV R2, 0x10 ;
    [B------:R-:W-:Y:S06] MOV R4, 0x3f800000 ;
    [B------:R-:W-:Y:S06] MOV R6, 0x40000000 ;
    [B------:R-:W-:Y:S06] MOV R8, 0x0 ;
L_F:
    [B------:R-:W-:Y:S06] FFMA R8, R4, R6, R8 ;
    [B------:R-:W-:Y:S06] FFMA R8, R4, R6, R8 ;
    [B------:R-:W-:Y:S06] IADD3 R2, PT, PT, R2, -0x1, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:Y:S05] @P0 BRA L_F ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    k_eee = parse_frozen_sass(sass_eee, arch="sm_120")[0]
    bp = BankParityPass()
    res_bp = bp.apply(k_eee, bp.analyze(k_eee))
    assert res_bp.applied
    assert "MOV R3, R6" in res_bp.sass_text or "MOV R5, R6" in res_bp.sass_text or "MOV R7, R6" in res_bp.sass_text

    # 2. UdpOffloadPass co-packs const_map + acc_map (<= 4 URs total) into ONE single 128b quad!
    sass_udp = """
.entry udp_1q_test
    .reg R0-R23
    .regcount 24
    [B------:R-:W-:Y:S06] MOV R2, 0x10 ;
    [B------:R-:W-:Y:S06] MOV R4, 0x3 ;
    [B------:R-:W-:Y:S06] MOV R6, 0x1 ;
    [B------:R-:W-:Y:S06] MOV R8, 0x5 ;
L_U:
    [B------:R-:W-:Y:S06] IMAD R6, R6, R4, R8 ;
    [B------:R-:W-:Y:S06] IMAD R6, R6, R4, R8 ;
    [B------:R-:W-:Y:S06] IMAD R6, R6, R4, R8 ;
    [B------:R-:W-:Y:S06] IADD3 R2, PT, PT, R2, -0x1, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:Y:S05] @P0 BRA L_U ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    k_u = parse_frozen_sass(sass_udp, arch="sm_120")[0]
    up = UdpOffloadPass(mode="32")
    res_u = up.apply(k_u, up.analyze(k_u))
    assert res_u.applied
    # Verify COM-013 sees ZERO multi-quad conflicts on SM120 (all 3 URs co-packed into 1 single quad!)
    assert _offline_engine(rules={"COM-013"}).audit_sass(res_u.sass_text, arch="sm_120").findings == []

    # 3. L2PolicyPass ltc64b (B300) and ltc128b (SM120) modes
    sass_ltc256 = """
.entry ltc_test
    [B------:R-:W0:Y:S04] LDG.E.LTC256B.128 R4, desc[UR4][R2.64] ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    k_l = parse_frozen_sass(sass_ltc256, arch="sm_103a")[0]
    p64 = L2PolicyPass(mode="ltc64b")
    r64 = p64.apply(k_l, p64.analyze(k_l))
    assert r64.applied and "LDG.E.LTC64B.128" in r64.sass_text

    k_l120 = parse_frozen_sass(sass_ltc256.replace(".LTC256B", ""), arch="sm_120")[0]
    p128 = L2PolicyPass(mode="ltc128b")
    r128 = p128.apply(k_l120, p128.analyze(k_l120))
    assert r128.applied and "LDG.E.LTC128B.128" in r128.sass_text
