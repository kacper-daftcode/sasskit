"""Comprehensive unit tests for RD14 (Wave 10: Fronts KK, LL, MM, NN) Blackwell silicon laws in `sasskit`.

Covers every Gate-3 Red-Team certified P0/P1/P2 audit rule upgrade, new rule (`COM-028..COM-031`),
Gate-1 fail-closed soundness check, TOML threshold, physics constant block, explicit provenance
tagging (`blind_certified_b300`, `clean_room_gpu6_sm120`, `explorer_only_sm120`), and strict
RD14 Exclusion List anti-regression invariants:
  1. Registry & TOML sanity (60 rules: 31 COM + 10 S120 + 19 S103A, RD1-RD14).
  2. COM-008 upgrade: cumulative `d = S_bar + sum(S_ALU)` across intervening ALU spacers
     (`d=5` [S=1+sp=4] critical slip vs `d=6` [S=1+sp=5] clean, `[S00, Y=0]` hard drain clean,
     `UMOV` Class-2 blocker, B300 `>= S08` before `MEMBAR.SC.CTA` preserved).
  3. COM-014(d) upgrade: unified `LDG + TLD/TLD4/SULD` per-`SBx` counter & `FIRST_N 53 -> 54`
     cross-barrier freeze (54 loads on SB5 + 1 load on empty SB4 flagged; 53+11 clean; 54+EXIT clean;
     55 on single SB5 hard overflow).
  4. COM-011 update: `CCTL.IVALL` documents `LDG`-only L1 wipe (`invalidates_only_ldg_l1_domain=True`).
  5. P0 COM-028: `BAR.* [EXEMPT]` (`bits[124:122] == 0b101` via ctrl, raw 128-bit word, hi_word, or tag)
     1-bit `pending_bar` clobber ban + `FENCE.VIEW.ASYNC.S [EX] + UBLKCP [EX]` without `MEMBAR.ALL.CTA`
     dual-EXEMPT async-proxy hazard, while explicitly allowing `SYNCS.ARRIVE [EX]`.
  6. P0 COM-029: `SUST -> TLD/TEX/TLD4` same-kernel stale-L1 hazard (`CCTL.IVALL`/`MEMBAR`-immune),
     advising `SULD` or kernel boundary, with `SUST -> SULD` clean negative control.
  7. P0 COM-030: `P0`-carry RAW stall floor (`IADD3/IADD3.X -> IADD3.X >= 4`, B300 cross-pipe
     `IADD3 -> IMAD.X >= 5`, SM120 Explorer-measured `IADD/IADD.X -> IADD.X/IADD3.X >= 5`).
  8. P0 COM-031 (+ S103-016 / S120-008 mirror): `IMAD.HI*` odd non-`RZ` `Rc` Trap 715 AND
     `IMAD.WIDE*` `Rd+1` (`Rd_hi`) consumed by `Ra`/`Rb` within `< 4` stall cycles (`S01..S03`
     silent corruption hole), while keeping `Rd -> Rc` (`4.24c`) and `Rd_lo -> Ra` (`7.14c`) clean!
  9. P1/P2 Physics (`sasskit.physics`): `B300_PJ_DYN_WARP`, `SM120_PJ_DYN_WARP`, `SUBINSN_PHYSICS`,
     `SPECIAL_VALUE_MULT_CERTIFIED`, `SCHED_MARK_PHYSICS`, `INT_SUBPIPE_PHYSICS`, `DFMA_PHYSICS`,
     `FP4_MMA_GEN2_LAW`, helpers, provenance tags, and strict anti-falsified-claim assertions!
"""

from __future__ import annotations

import pytest

from sasskit.audit.engine import AuditEngine, load_laws
from sasskit.audit.rules_common import (
    COMMON_RULES,
    SCHED_MARK_NAMES,
    count_rd8_p0_soundness_violations,
    decode_sched_mark,
)
from sasskit.audit.rules_sm103a import SM103A_RULES
from sasskit.audit.rules_sm120 import SM120_RULES
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.ir.model import parse_control_word, parse_frozen_sass
from sasskit.physics import (
    B300_PJ_DYN_WARP,
    DFMA_PHYSICS,
    FP4_MMA_GEN2_LAW,
    INT_SUBPIPE_PHYSICS,
    SCHED_MARK_PHYSICS,
    SM120_PJ_DYN_WARP,
    SPECIAL_VALUE_MULT_CERTIFIED,
    SUBINSN_PHYSICS,
    classify_pipe,
    estimate_insn_pj_dyn,
    fp4_mma_gen2_trunc_exp,
    tile_quantized_stall_cycles,
)


def _offline_engine(*, rules: set[str] | None = None) -> AuditEngine:
    bridge = CubitBridge(module=None, allow_cli_fallback=False)
    bridge._explicit_module = True
    bridge._mod = None
    return AuditEngine(bridge=bridge, enabled_rules=rules)


# ===========================================================================
# 1. Registry & TOML Sanity (60 Rules RD1-RD14)
# ===========================================================================


def test_rd14_rule_registry_and_toml_laws() -> None:
    assert len(COMMON_RULES) == 31
    assert len(SM120_RULES) == 10
    assert len(SM103A_RULES) == 19
    assert len(COMMON_RULES) + len(SM120_RULES) + len(SM103A_RULES) == 60

    common_ids = {rid for rid, _ in COMMON_RULES}
    assert {"COM-028", "COM-029", "COM-030", "COM-031"} <= common_ids

    l103 = load_laws("sm_103a")
    assert l103["common"]["bar_defer_blocking_min_stall"] == 8
    assert l103["common"]["bar_defer_arm_min_cycles"] == 6
    assert l103["common"]["sb_max_loads_before_next_load"] == 53
    assert l103["common"]["carry_iadd3_to_iadd3x_floor"] == 4
    assert l103["common"]["carry_iadd3_to_imadx_floor"] == 5
    assert l103["common"]["imad_wide_rd_hi_min_stall"] == 4
    assert l103["common"]["forbid_imad_hi_odd_rc"] is True
    assert l103["common"]["forbid_bar_exempt"] is True
    assert l103["common"]["forbid_sust_to_tld_same_kernel"] is True
    assert l103["common"]["dfma_unpadded_lat_cy"] == pytest.approx(54.008)

    l120 = load_laws("sm_120")
    assert l120["common"]["bar_defer_blocking_min_stall"] == 6
    assert l120["common"]["bar_defer_arm_min_cycles"] == 6
    assert l120["common"]["sb_max_loads_before_next_load"] == 53
    assert l120["common"]["carry_iadd_to_iaddx_floor"] == 5
    assert l120["common"]["carry_iadd_to_imadx_floor"] == 4
    assert l120["common"]["imad_wide_rd_hi_min_stall"] == 4
    assert l120["common"]["dfma_unpadded_lat_cy"] == pytest.approx(55.011)


# ===========================================================================
# 2. COM-008 Upgrade: Cumulative d = S_bar + sum(S_ALU) >= 6 Across Spacers
# ===========================================================================


@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_008_cumulative_spacer_d5_vs_d6_and_s00_y0_hard_drain(arch: str) -> None:
    eng = _offline_engine(rules={"COM-008"})

    # Positive 1: S_bar=1 + ALU spacer S=4 -> cumulative d=5 < 6 before LDS (slips 99.87%!)
    bad_d5 = """
.entry bar_spacer_d5
    [B------:R-:W-:Y:S01] BAR.SYNC.DEFER_BLOCKING 0x0 ;
    [B------:R-:W-:Y:S04] IADD3 R4, R4, 0x1, RZ ;
    [B------:R-:W0:Y:S04] LDS R8, [R4] ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep5 = eng.audit_sass(bad_d5, arch=arch)
    assert len(rep5.findings) == 1
    assert rep5.findings[0].severity == "critical"
    assert rep5.findings[0].metadata["trap"] == "bar_defer_blocking_arm_d_lt6"
    assert rep5.findings[0].metadata["sites"][0]["cumulative_distance"] == 5
    assert rep5.findings[0].metadata["sites"][0]["intervening_alu_spacers"] == 1
    k5 = parse_frozen_sass(bad_d5, arch=arch)[0]
    assert "COM-008:bar_defer_blocking_arm_d_lt6" in count_rd8_p0_soundness_violations(k5, arch)

    # Positive 2: UMOV is Class-2 (BBBP, NOT Class-0 spacer!) -> S_bar=5 before UMOV slips!
    bad_umov = """
.entry bar_before_umov_d5
    [B------:R-:W-:Y:S05] BAR.SYNC.DEFER_BLOCKING 0x0 ;
    [B------:R-:W-:Y:S04] UMOV UR4, 0x42 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_umov = eng.audit_sass(bad_umov, arch=arch)
    assert len(rep_umov.findings) == 1
    assert rep_umov.findings[0].metadata["trap"] == "bar_defer_blocking_arm_d_lt6"
    assert rep_umov.findings[0].metadata["sites"][0]["first_class13_class"] == 2

    # Clean negative 1: S_bar=1 + ALU spacer S=5 -> cumulative d=6 >= 6 before LDS (0/192,400 slips!)
    clean_d6 = bad_d5.replace("IADD3 R4, R4, 0x1, RZ", "IADD3 R4, R4, 0x1, RZ").replace(":Y:S04] IADD3", ":Y:S05] IADD3")
    assert eng.audit_sass(clean_d6, arch=arch).findings == []

    # Clean negative 2: Multi-spacer S_bar=1 + MOV S02 + UIADD3 S03 -> d = 1+2+3 = 6 before LDS -> CLEAN!
    clean_multi = """
.entry bar_multi_spacer_d6
    [B------:R-:W-:Y:S01] BAR.SYNC.DEFER_BLOCKING 0x0 ;
    [B------:R-:W-:Y:S02] MOV R5, R4 ;
    [B------:R-:W-:Y:S03] UIADD3 UR4, UR4, 0x1, URZ ;
    [B------:R-:W0:Y:S04] LDS R8, [R5] ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_multi, arch=arch).findings == []

    # Clean negative 3: [S00, Y=0] hard immediate drain overrides EXEMPT & blocks even Class-0 IADD3 -> CLEAN!
    clean_s00_y0 = """
.entry bar_s00_y0_hard_drain
    [B------:R-:W-:-:S00] BAR.SYNC.DEFER_BLOCKING 0x0 ;
    [B------:R-:W0:Y:S04] LDS R8, [R4] ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_s00_y0, arch=arch).findings == []


def test_com_008_b300_membar_sc_cta_keeps_s08_floor_even_at_d6() -> None:
    eng = _offline_engine(rules={"COM-008"})
    # d = 1 + 5 = 6 before MEMBAR.SC.CTA is clean on SM120, but STILL CRITICAL (< 8) on B300!
    sass_d6_membar = """
.entry bar_d6_membar
    [B------:R-:W-:Y:S01] BAR.SYNC.DEFER_BLOCKING 0x0 ;
    [B------:R-:W-:Y:S05] IADD3 R4, R4, 0x1, RZ ;
    [B------:R-:W-:-:S06] MEMBAR.SC.CTA ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(sass_d6_membar, arch="sm_120").findings == []
    rep_b300 = eng.audit_sass(sass_d6_membar, arch="sm_103a")
    assert len(rep_b300.findings) == 1
    assert rep_b300.findings[0].severity == "critical"
    assert rep_b300.findings[0].metadata["trap"] == "b300_bar_defer_blocking_stall_lt8"

    # d = 8 (S08) before MEMBAR.SC.CTA on B300 -> CLEAN!
    sass_s08 = """
.entry bar_s08_membar
    [B------:R-:W-:-:S08] BAR.SYNC.DEFER_BLOCKING 0x0 ;
    [B------:R-:W-:-:S06] MEMBAR.SC.CTA ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(sass_s08, arch="sm_103a").findings == []


# ===========================================================================
# 3. COM-014(d) Upgrade: Unified LDG + TLD/TLD4/SULD & FIRST_N 53 -> 54 Freeze
# ===========================================================================


@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_014d_unified_ldg_tld_suld_first_n_53_to_54_freeze(arch: str) -> None:
    eng = _offline_engine(rules={"COM-014"})

    # Positive 1: FIRST_N 54 unified loads (27 LDG + 17 TLD + 10 SULD) on SB5, followed by 1 TLD4 on EMPTY SB4!
    loads_54_sb5 = (
        [f"    [B------:R-:W5:Y:S02] LDG.E R4, desc[UR4][R2.64+0x{i * 4:x}] ;" for i in range(27)]
        + [f"    [B------:R-:W5:Y:S02] TLD.LZ.P R8, R2, R3, 0x0, 2D, 0xf ;" for _ in range(17)]
        + [f"    [B------:R-:W5:Y:S02] SULD.P.2D.V4.B32.TRAP R12, R2, R3, 0x0 ;" for _ in range(10)]
    )
    first_54 = (
        ".entry first_n_54_cross_sb\n"
        + "\n".join(loads_54_sb5)
        + "\n    [B------:R-:W4:Y:S02] TLD4.R.P R16, R2, R3, 0x0, 2D, 0xf ;\n"
        + "    [B----45:R-:W-:-:S05] EXIT ;\n.endentry\n"
    )
    rep_fn = eng.audit_sass(first_54, arch=arch)
    fn_findings = [f for f in rep_fn.findings if f.metadata.get("kind") == "scoreboard_first_n_53_freeze"]
    assert len(fn_findings) == 1
    assert fn_findings[0].severity == "high"
    assert fn_findings[0].metadata["safe_limit"] == 53
    assert fn_findings[0].metadata["hard_limit"] == 54
    site = fn_findings[0].metadata["sites"][0]
    assert site["saturated_sb"] == 5
    assert site["saturated_load_count"] == 54
    assert site["next_load_sb"] == 4
    assert {"LDG", "TLD", "SULD", "TLD4"} <= set(site["unified_load_ops"])
    # Does NOT falsely trigger > 54 hard overflow (SB5 == 54, SB4 == 1)
    assert not any(f.metadata.get("kind") == "scoreboard_capacity_overflow" for f in rep_fn.findings)

    # Clean negative 1: FIRST_N 53 unified loads on SB5 + 11 loads on SB4 -> CLEAN!
    first_53 = (
        ".entry first_n_53_ok\n"
        + "\n".join(loads_54_sb5[:53])
        + "\n"
        + "\n".join(f"    [B------:R-:W4:Y:S02] LDG.E R16, desc[UR4][R2.64+0x{i * 4:x}] ;" for i in range(11))
        + "\n    [B----45:R-:W-:-:S05] EXIT ;\n.endentry\n"
    )
    assert eng.audit_sass(first_53, arch=arch).findings == []

    # Clean negative 2: LAST_N 54 unified loads on SB5 followed by drain [B-----5] BEFORE SB4 load -> CLEAN!
    drained_54 = (
        ".entry drained_54_ok\n"
        + "\n".join(loads_54_sb5)
        + "\n    [B-----5:R-:W-:Y:S04] IADD3 R20, R4, R8, RZ ;\n"
        + "    [B------:R-:W4:Y:S02] LDG.E R16, desc[UR4][R2.64] ;\n"
        + "    [B----4-:R-:W-:-:S05] EXIT ;\n.endentry\n"
    )
    assert eng.audit_sass(drained_54, arch=arch).findings == []

    # Positive 2: 55 unified loads (30 LDG + 25 TLD) on SB5 -> hard > 54 overflow!
    over_55 = (
        ".entry unified_55_overflow\n"
        + "\n".join(f"    [B------:R-:W5:Y:S02] LDG.E R4, desc[UR4][R2.64+0x{i * 4:x}] ;" for i in range(30))
        + "\n"
        + "\n".join("    [B------:R-:W5:Y:S02] TLD.LZ.P R8, R2, R3, 0x0, 2D, 0xf ;" for _ in range(25))
        + "\n    [B-----5:R-:W-:-:S05] EXIT ;\n.endentry\n"
    )
    rep_ov = eng.audit_sass(over_55, arch=arch)
    assert any(f.metadata.get("kind") == "scoreboard_capacity_overflow" for f in rep_ov.findings)

    # Positive 3: Cross-block acyclic CFG FIRST_N 54 (30 LDG in blk0 + 24 TLD in blk1 = 54 on SB5 -> SULD on SB4)!
    cfg_first_54 = (
        ".entry cfg_first_n_54\n"
        + "\n".join(f"    [B------:R-:W5:Y:S02] LDG.E R4, desc[UR4][R2.64+0x{i * 4:x}] ;" for i in range(30))
        + "\n    [B------:R-:W-:-:S05] @P0 BRA L_b1 ;\nL_b1:\n"
        + "\n".join("    [B------:R-:W5:Y:S02] TLD.LZ.P R8, R2, R3, 0x0, 2D, 0xf ;" for _ in range(24))
        + "\n    [B------:R-:W4:Y:S02] SULD.P.2D.V4.B32.TRAP R12, R2, R3, 0x0 ;\n"
        + "    [B----45:R-:W-:-:S05] EXIT ;\n.endentry\n"
    )
    rep_cfg_fn = eng.audit_sass(cfg_first_54, arch=arch)
    assert any(f.metadata.get("kind") == "scoreboard_first_n_53_freeze" for f in rep_cfg_fn.findings)


# ===========================================================================
# 4. COM-011 Update: CCTL.IVALL LDG-Only L1 Wipe Documentation
# ===========================================================================


def test_com_011_documents_cctl_ivall_ldg_only_l1_domain() -> None:
    eng = _offline_engine(rules={"COM-011"})
    sass = """
.entry poll_cctl
L_poll:
    [B------:R-:W0:Y:S02] LDG.E.STRONG.GPU R4, desc[UR4][R2.64] ;
    [B0-----:R-:W-:-:S06] CCTL.IVALL ;
    [B------:R-:W-:-:S13] ISETP.EQ.AND P0, PT, R4, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_poll ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = eng.audit_sass(sass, arch="sm_103a")
    f = next(x for x in rep.findings if x.metadata.get("kind") == "cctl_ivall_in_loop")
    assert f.metadata["invalidates_only_ldg_l1_domain"] is True
    assert "ONLY the LDG L1" in f.detail
    assert "TLD" in f.detail and "SULD" in f.detail


# ===========================================================================
# 5. P0 COM-028: BAR.* [EXEMPT] Clobber Ban & Dual-EXEMPT Async-Proxy Hazard
# ===========================================================================


@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_028_bar_exempt_clobber_and_dual_exempt_async_proxy(arch: str) -> None:
    eng = _offline_engine(rules={"COM-028"})

    # Verify decode_sched_mark helper on bits[124:122] == (hi_word >> 58) & 0x7
    assert decode_sched_mark(0x140FC20000010000) == (0b101, "EXEMPT")
    assert decode_sched_mark(0x040FC20000010000) == (0b001, "START")
    assert decode_sched_mark(0x080FC20000010000) == (0b010, "TILE")
    assert decode_sched_mark(0x100FC20000010000) == (0b100, "END")
    assert decode_sched_mark(0x000FC20000010000) == (0b000, "NONE")
    assert SCHED_MARK_NAMES[5] == "EXEMPT"
    cw_ex = parse_control_word("[B------:R-:W-:-:S06:EXEMPT]")
    assert cw_ex is not None and cw_ex.sched_mark == 0b101
    assert cw_ex.format() == "[B------:R-:W-:-:S06:M101]"

    # Positive 1: BAR.ARV with :EXEMPT ctrl mark + raw 128-bit BAR.SYNC word with bits[124:122]=101 (hi=0x140f...)
    bad_bar_ex = """
.entry bar_exempt_clobber
    [B------:R-:W-:-:S06:EXEMPT] BAR.ARV 0x1, 0x40 ;
    [B------:R-:W-:-:S06] BAR.RED.POPC.DEFER_BLOCKING 0x2, PT ; // hi=0x140fc20000010000
    [B------:R-:W-:-:S06] __raw__0x140fc20000010000000000ff0000791d ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_bar = eng.audit_sass(bad_bar_ex, arch=arch)
    f_bar = [f for f in rep_bar.findings if f.metadata.get("kind") == "bar_exempt_pending_bar_clobber"]
    assert len(f_bar) == 1
    assert f_bar[0].severity == "critical"
    assert f_bar[0].metadata["count"] == 3
    k_bar = parse_frozen_sass(bad_bar_ex, arch=arch)[0]
    assert "COM-028:bar_exempt_pending_bar_clobber" in count_rd8_p0_soundness_violations(k_bar, arch)

    # Clean negative 1: SYNCS.ARRIVE [EXEMPT] is 100% hardware-disjoint (0/444) and MUST BE ALLOWED!
    clean_syncs_ex = """
.entry syncs_arrive_exempt_allowed
    [B------:R-:W-:-:S06] BAR.SYNC.DEFER_BLOCKING 0x0 ;
    [B------:R-:W-:-:S01:EXEMPT] SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR4], RZ ;
    [B------:R-:W-:-:S01] __raw__0x140fc20008100004000000ffffff79a7 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_syncs_ex, arch=arch).findings == []

    # Positive 2: Dual-EXEMPT FENCE.VIEW.ASYNC.S [EX] + UBLKCP.G.S [EX] WITHOUT MEMBAR.ALL.CTA -> CRITICAL!
    bad_dual_ex = """
.entry dual_exempt_async_proxy
    [B------:R-:W-:-:S01:EXEMPT] FENCE.VIEW.ASYNC.S ;
    [B------:R-:W-:-:S01:EXEMPT] NOP ;
    [B------:R-:W-:-:S01:EXEMPT] UBLKCP.G.S [UR4], [UR6], UR8 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_dual = eng.audit_sass(bad_dual_ex, arch=arch)
    f_dual = [f for f in rep_dual.findings if f.metadata.get("kind") == "async_proxy_dual_exempt_without_membar_all_cta"]
    assert len(f_dual) == 1
    assert f_dual[0].severity == "critical"
    k_dual = parse_frozen_sass(bad_dual_ex, arch=arch)[0]
    assert "COM-028:async_proxy_dual_exempt_without_membar_all_cta" in count_rd8_p0_soundness_violations(k_dual, arch)

    # Clean negative 2: Intervening MEMBAR.ALL.CTA (Class 3 BBBB) cures dual-EXEMPT async proxy (0/444)!
    clean_with_membar = """
.entry dual_exempt_with_membar_all_cta
    [B------:R-:W-:-:S01:EXEMPT] FENCE.VIEW.ASYNC.S ;
    [B------:R-:W-:-:S01:EXEMPT] MEMBAR.ALL.CTA ;
    [B------:R-:W-:-:S01:EXEMPT] UBLKCP.G.S [UR4], [UR6], UR8 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_with_membar, arch=arch).findings == []

    # Clean negative 3: Single-EXEMPT (f0_uEX or fEX_u0) -> 0/444 stale -> CLEAN!
    clean_fex_u0 = bad_dual_ex.replace("[B------:R-:W-:-:S01:EXEMPT] UBLKCP", "[B------:R-:W-:-:S01] UBLKCP")
    clean_f0_uex = bad_dual_ex.replace("[B------:R-:W-:-:S01:EXEMPT] FENCE", "[B------:R-:W-:-:S01] FENCE")
    assert eng.audit_sass(clean_fex_u0, arch=arch).findings == []
    assert eng.audit_sass(clean_f0_uex, arch=arch).findings == []

    # Clean negative 4: Prose comment mentioning EXEMPT on unmarked BAR.SYNC MUST NOT false-positive!
    clean_comment = """
.entry bar_prose_comment
    [B------:R-:W-:-:S06] BAR.SYNC.DEFER_BLOCKING 0x0 ; // never set EXEMPT on BAR
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_comment, arch=arch).findings == []

    # Positive 3: nvdisasm -hex pair comment with hi_word bits[60:58] = 101 & cross-block dual-EXEMPT
    bad_nvdisasm_cfg = """
.entry bar_nvdisasm_and_cfg_dual_ex
    [B------:R-:W-:-:S06] BAR.SYNC.DEFER_BLOCKING 0x0 ; /* 0x000000ff0000791d */ /* 0x140fc20000010000 */
    [B------:R-:W-:-:S01] FENCE.VIEW.ASYNC.S ; // [EX]
    [B------:R-:W-:-:S05] @P0 BRA L_copy ;
L_copy:
    [B------:R-:W-:-:S01] UBLKCP.G.S [UR4], [UR6], UR8 ; // sched_mark=101
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_nv = eng.audit_sass(bad_nvdisasm_cfg, arch=arch)
    assert {f.metadata["kind"] for f in rep_nv.findings} == {
        "bar_exempt_pending_bar_clobber",
        "async_proxy_dual_exempt_without_membar_all_cta",
    }


# ===========================================================================
# 6. P0 COM-029: SUST -> TLD/TEX/TLD4 Stale-L1 Hazard (CCTL.IVALL-Immune!)
# ===========================================================================


@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_029_sust_to_tld_stale_l1_immune_to_cctl_ivall(arch: str) -> None:
    eng = _offline_engine(rules={"COM-029"})

    # Positive: SUST -> MEMBAR.SC.GPU + CCTL.IVALL -> TLD 2D STILL returns 16/16 OLD -> CRITICAL!
    bad = """
.entry sust_cctl_tld_stale
    [B------:R-:W-:Y:S04] SUST.D.BA.2D.STRONG.SM.IGN R4, R2, R3, 0x0 ;
    [B------:R-:W-:-:S06] MEMBAR.SC.GPU ;
    [B------:R-:W-:-:S06] CCTL.IVALL ;
    [B------:R-:W0:Y:S02] TLD.LZ.P R8, R2, R3, 0x0, 2D, 0xf ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = eng.audit_sass(bad, arch=arch)
    assert len(rep.findings) == 1
    f = rep.findings[0]
    assert f.severity == "critical"
    assert f.metadata["kind"] == "sust_to_tld_stale_l1_hazard"
    assert f.metadata["ineffective_fence_or_cctl_count"] == 1
    assert "SULD" in f.detail and "CCTL.IVALL" in f.detail
    k_bad = parse_frozen_sass(bad, arch=arch)[0]
    assert "COM-029:sust_to_tld_stale_l1_hazard" in count_rd8_p0_soundness_violations(k_bad, arch)

    # Clean negative 1: SULD is the coherent same-kernel read cure (132 c, 16/16 NEW)!
    clean_suld = bad.replace("TLD.LZ.P R8, R2, R3, 0x0, 2D, 0xf", "SULD.P.2D.V4.B32.TRAP R8, R2, R3, 0x0")
    assert eng.audit_sass(clean_suld, arch=arch).findings == []

    # Clean negative 2: Acyclic TLD before SUST (no loop back-edge) -> CLEAN!
    clean_order = """
.entry tld_then_sust_acyclic
    [B------:R-:W0:Y:S02] TLD.LZ.P R8, R2, R3, 0x0, 2D, 0xf ;
    [B0-----:R-:W-:Y:S04] SUST.D.BA.2D.STRONG.SM.IGN R8, R2, R3, 0x0 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_order, arch=arch).findings == []

    # Positive 2: Loop-carried SUST -> back-edge -> TLD (even with CCTL.IVALL) -> CRITICAL!
    loop_sust_tld = """
.entry loop_sust_to_tld
L_iter:
    [B------:R-:W0:Y:S02] TLD.LZ.P R8, R2, R3, 0x0, 2D, 0xf ;
    [B0-----:R-:W-:Y:S04] SUST.D.BA.2D.STRONG.SM.IGN R8, R2, R3, 0x0 ;
    [B------:R-:W-:-:S06] CCTL.IVALL ;
    [B------:R-:W-:-:S05] @P0 BRA L_iter ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_lp = eng.audit_sass(loop_sust_tld, arch=arch)
    assert len(rep_lp.findings) == 1
    assert rep_lp.findings[0].severity == "critical"
    assert rep_lp.findings[0].metadata["kind"] == "sust_to_tld_stale_l1_hazard"


# ===========================================================================
# 7. P0 COM-030: P0-Carry RAW Stall Floor (IADD3->IADD3.X S04, B300 IADD3->IMAD.X S05)
# ===========================================================================


def test_com_030_p0_carry_raw_stall_floors_b300_and_sm120() -> None:
    eng = _offline_engine(rules={"COM-030"})

    # 1. B300 cross-pipe IADD3 -> IMAD.X FAILS 32/32 at S04, PASSES at S05!
    b300_imadx_s04 = """
.entry b300_carry_imadx_s04
    [B------:R-:W-:Y:S04] IADD3 R4, P0, R2, R3, RZ ;
    [B------:R-:W-:Y:S04] IMAD.X R5, R6, 0x1, R7, P0 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_b300_s04 = eng.audit_sass(b300_imadx_s04, arch="sm_103a")
    assert len(rep_b300_s04.findings) == 1
    assert rep_b300_s04.findings[0].severity == "critical"
    assert rep_b300_s04.findings[0].metadata["kind"] == "p0_carry_raw_stall_hazard"
    h0 = rep_b300_s04.findings[0].metadata["hazards"][0]
    assert h0["have_cycles"] == 4 and h0["required_cycles"] == 5
    assert h0["pair_kind"] == "b300_cross_pipe_iadd3_to_imad_x"
    assert h0["provenance"] == "blind_certified_b300"
    k_b300 = parse_frozen_sass(b300_imadx_s04, arch="sm_103a")[0]
    assert "COM-030:p0_carry_raw_stall_hazard" in count_rd8_p0_soundness_violations(k_b300, "sm_103a")

    # S05 passes on B300!
    assert eng.audit_sass(b300_imadx_s04.replace(":S04] IADD3", ":S05] IADD3"), arch="sm_103a").findings == []

    # Multi-instruction spacer sum: S02 + S02 = 4 < 5 FAILS on B300; S02 + S03 = 5 >= 5 PASSES!
    b300_imadx_spacer_4 = """
.entry b300_carry_spacer
    [B------:R-:W-:Y:S02] IADD3 R4, P0, R2, R3, RZ ;
    [B------:R-:W-:Y:S02] MOV R9, R8 ;
    [B------:R-:W-:Y:S04] IMAD.X R5, R6, 0x1, R7, P0 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert len(eng.audit_sass(b300_imadx_spacer_4, arch="sm_103a").findings) == 1
    assert eng.audit_sass(b300_imadx_spacer_4.replace(":S02] MOV", ":S03] MOV"), arch="sm_103a").findings == []

    # 2. Intra-Port-B IADD3/IADD3.X -> IADD3.X: S03 FAILS, S04 PASSES on BOTH arches!
    intra_s03 = """
.entry carry_iadd3x_s03
    [B------:R-:W-:Y:S03] IADD3 R4, P0, R2, R3, RZ ;
    [B------:R-:W-:Y:S04] IADD3.X R5, P0, R6, R7, RZ, P0, !PT ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    for arch in ("sm_103a", "sm_120"):
        rep = eng.audit_sass(intra_s03, arch=arch)
        assert len(rep.findings) == 1 and rep.findings[0].severity == "critical"
        assert eng.audit_sass(intra_s03.replace(":S03]", ":S04]"), arch=arch).findings == []

    # 3. SM120 Explorer-measured (LL-S6): native IADD/IADD.X -> IADD.X/IADD3.X requires S05 (S04 fails!),
    #    while IADD -> IMAD.X passes at S04!
    sm120_iadd_s04 = """
.entry sm120_iadd_carry_s04
    [B------:R-:W-:Y:S04] IADD R4, P0, R2, R3 ;
    [B------:R-:W-:Y:S04] IADD.X R5, R6, R7, P0 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_120 = eng.audit_sass(sm120_iadd_s04, arch="sm_120")
    assert len(rep_120.findings) == 1
    assert rep_120.findings[0].metadata["hazards"][0]["required_cycles"] == 5
    assert rep_120.findings[0].metadata["hazards"][0]["provenance"] == "explorer_only_sm120"
    assert eng.audit_sass(sm120_iadd_s04.replace(":S04] IADD ", ":S05] IADD "), arch="sm_120").findings == []

    sm120_iadd_imadx_s04 = """
.entry sm120_iadd_imadx_s04
    [B------:R-:W-:Y:S04] IADD R4, P0, R2, R3 ;
    [B------:R-:W-:Y:S04] IMAD.X R5, R6, 0x1, R7, P0 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(sm120_iadd_imadx_s04, arch="sm_120").findings == []


# ===========================================================================
# 8. P0 COM-031 (+ S103-016 / S120-008): IMAD.HI Odd-Rc Trap 715 & IMAD.WIDE Rd_hi Hole
# ===========================================================================


@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_031_imad_hi_odd_rc_trap715_and_wide_rdhi_s01_s03_hole(arch: str) -> None:
    eng = _offline_engine(rules={"COM-031"})

    # 1. IMAD.HI* with odd non-RZ Rc -> Trap 715 (COM-031 + mirrored in S103-016 / S120-008!)
    bad_hi = """
.entry imad_hi_odd_rc
    [B------:R-:W-:Y:S04] IMAD.HI.U32 R8, R4, R5, R7 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_hi = eng.audit_sass(bad_hi, arch=arch)
    assert len(rep_hi.findings) == 1
    assert rep_hi.findings[0].severity == "critical"
    assert rep_hi.findings[0].metadata["kind"] == "imad_hi_odd_rc_trap715"
    assert rep_hi.findings[0].metadata["sites"][0]["rc_reg"] == "R7"
    k_hi = parse_frozen_sass(bad_hi, arch=arch)[0]
    p0_hi = count_rd8_p0_soundness_violations(k_hi, arch)
    assert "COM-031:imad_hi_odd_rc_trap715" in p0_hi
    mirror_rule = "S103-016" if arch == "sm_103a" else "S120-008"
    assert f"{mirror_rule}:imad_hi_odd_rc_trap715" in p0_hi

    # Clean negative: even Rc (R6) and RZ are legal!
    clean_hi = """
.entry imad_hi_even_and_rz
    [B------:R-:W-:Y:S04] IMAD.HI.U32 R8, R4, R5, R6 ;
    [B------:R-:W-:Y:S04] IMAD.HI.U32 R9, R4, R5, RZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_hi, arch=arch).findings == []
    assert _offline_engine(rules={mirror_rule}).audit_sass(clean_hi, arch=arch).findings == []

    # 2. IMAD.WIDE Rd+1 (Rd_hi) -> Ra/Rb at S01..S03 -> 26/32 SILENT CORRUPTION (CRITICAL!)
    for st in (1, 2, 3):
        bad_rdhi = f"""
.entry imad_wide_rdhi_s{st}
    [B------:R-:W-:Y:S{st:02d}] IMAD.WIDE.U32 R4, R10, R11, R4 ;
    [B------:R-:W-:Y:S04] IMAD.WIDE.U32 R8, R5, R12, R8 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
        rep_w = eng.audit_sass(bad_rdhi, arch=arch)
        assert len(rep_w.findings) == 1
        assert rep_w.findings[0].severity == "critical"
        assert rep_w.findings[0].metadata["kind"] == "imad_wide_rdhi_s01_s03_corruption"
        assert rep_w.findings[0].metadata["hazards"][0]["rd_hi"] == "R5"
        assert rep_w.findings[0].metadata["hazards"][0]["consumed_slots"] == ["Ra"]
        k_w = parse_frozen_sass(bad_rdhi, arch=arch)[0]
        assert "COM-031:imad_wide_rdhi_s01_s03_corruption" in count_rd8_p0_soundness_violations(k_w, arch)

    # Rb slot also caught, plus predicated IMAD.HI with odd Rc and spacer sum < 4 vs == 4!
    bad_rb = """
.entry imad_wide_rdhi_rb
    [B------:R-:W-:Y:S01] IMAD.WIDE.U32 R4, R10, R11, R4 ;
    [B------:R-:W-:Y:S02] MOV R20, R21 ;
    [B------:R-:W-:Y:S04] IMAD.WIDE.U32 R8, R12, R5, R8 ;
    [B------:R-:W-:Y:S04] IMAD.HI.U32 R16, P0, R10, R11, R9 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_rb = eng.audit_sass(bad_rb, arch=arch)
    by_kind = {f.metadata["kind"]: f for f in rep_rb.findings}
    assert set(by_kind) == {"imad_hi_odd_rc_trap715", "imad_wide_rdhi_s01_s03_corruption"}
    assert by_kind["imad_wide_rdhi_s01_s03_corruption"].metadata["hazards"][0]["consumed_slots"] == ["Rb"]
    assert by_kind["imad_wide_rdhi_s01_s03_corruption"].metadata["hazards"][0]["have_cycles"] == 3
    assert by_kind["imad_hi_odd_rc_trap715"].metadata["sites"][0]["rc_reg"] == "R9"

    # Clean negatives for IMAD.WIDE 3-tier bypass:
    #   (a) Rd_hi -> Ra at S04 (>= 4) -> CLEAN!
    #   (b) Rd -> Rc accumulator chain at S01 (4.24c, 0/32 PASS!) -> CLEAN!
    #   (c) Rd_lo -> Ra at S01 (7.14c, hardware-interlocked!) -> CLEAN!
    #   (d) 64-bit memory address [R4.64] on LDG at S02 -> CLEAN!
    clean_wide = """
.entry imad_wide_clean_3tier
    [B------:R-:W-:Y:S01] IMAD.WIDE.U32 R4, R10, R11, R4 ;
    [B------:R-:W-:Y:S01] IMAD.WIDE.U32 R4, R10, R11, R4 ;
    [B------:R-:W-:Y:S04] IMAD.WIDE.U32 R8, R4, R12, R8 ;
    [B------:R-:W-:Y:S04] IMAD.WIDE.U32 R14, R5, R12, R14 ;
    [B------:R-:W-:Y:S02] IMAD.WIDE.U32 R20, R10, 0x4, R22 ;
    [B------:R-:W0:Y:S02] LDG.E R24, desc[UR4][R20.64] ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_wide, arch=arch).findings == []


# ===========================================================================
# 9. Certified RD14 Physics Atlas, Provenance Tags & Strict Exclusion Checks
# ===========================================================================


def test_rd14_physics_atlas_provenance_and_anti_falsified_invariants() -> None:
    # 1. Explicit provenance tags on every RD14 physics block
    assert SCHED_MARK_PHYSICS["b300"]["provenance"] == "blind_certified_b300"
    assert SCHED_MARK_PHYSICS["sm120"]["provenance"] == "explorer_only_sm120"
    assert INT_SUBPIPE_PHYSICS["b300"]["provenance"] == "blind_certified_b300"
    assert INT_SUBPIPE_PHYSICS["sm120"]["provenance"] == "explorer_only_sm120"
    assert DFMA_PHYSICS["b300"]["provenance"] == "blind_certified_b300"
    assert DFMA_PHYSICS["sm120"]["provenance"] == "clean_room_gpu6_sm120"
    assert DFMA_PHYSICS["sm120"]["dfma_norm50_pj_dyn_provenance"] == "explorer_only_sm120"
    assert FP4_MMA_GEN2_LAW["b300"]["provenance"] == "blind_certified_b300"
    assert FP4_MMA_GEN2_LAW["sm120"]["provenance"] == "clean_room_gpu6_sm120"

    # 2. Red-Team-corrected Y=0 RFC-flush RF-SRAM split (25-37%, NEVER ~98% serialization!)
    assert SCHED_MARK_PHYSICS["b300"]["y0_rfc_flush_total_pj"] == pytest.approx(303.31)
    assert SCHED_MARK_PHYSICS["b300"]["y0_rfc_flush_rf_sram_share_range"] == (0.25, 0.37)
    assert SUBINSN_PHYSICS["b300"]["y0_rfc_flush_rf_sram_share_range"] == (0.25, 0.37)
    assert SCHED_MARK_PHYSICS["b300"]["tile_every8_ffma_energy_tax_pct"] == pytest.approx(8.77)
    assert SCHED_MARK_PHYSICS["b300"]["nanosleep_syncs_embag_power_save_w"] == pytest.approx(-16.1)
    assert SCHED_MARK_PHYSICS["b300"]["balanced_tcgen05_gemm_exempt_time_pct"] == (0.18, 0.26)
    assert tile_quantized_stall_cycles(1) == pytest.approx(4.44)
    assert tile_quantized_stall_cycles(5) == pytest.approx(8.44)
    assert tile_quantized_stall_cycles(9) == pytest.approx(12.44)

    # 3. Integer / SFU vs UDP physics (BREV moved to XU; 23-56x lower pJ_dyn on B300 UDP!)
    assert classify_pipe("POPC") == "XU"
    assert classify_pipe("FLO") == "XU"
    assert classify_pipe("BREV") == "XU"
    assert B300_PJ_DYN_WARP["POPC"] / B300_PJ_DYN_WARP["UPOPC"] == pytest.approx(56.36, rel=0.01)
    assert B300_PJ_DYN_WARP["FLO"] / B300_PJ_DYN_WARP["UFLO"] == pytest.approx(33.29, rel=0.01)
    assert B300_PJ_DYN_WARP["BREV"] / B300_PJ_DYN_WARP["UBREV"] == pytest.approx(23.17, rel=0.01)
    assert INT_SUBPIPE_PHYSICS["b300"]["p0_carry_iadd3_to_imad_x_floor"] == 5
    assert INT_SUBPIPE_PHYSICS["b300"]["unified_sb_first_n_safe_limit"] == 53
    assert SM120_PJ_DYN_WARP["UPOPC"] == pytest.approx(31.8)

    k_udp = parse_frozen_sass(
        ".entry u\n    [B------:R-:W-:Y:S04] UPOPC UR4, UR6 ;\n    [B------:R-:W-:Y:S04] UIMAD.WIDE UR8, UR4, UR6, UR8 ;\n.endentry\n",
        arch="sm_103a",
    )[0]
    assert estimate_insn_pj_dyn(k_udp.insns[0], arch="sm_103a") == pytest.approx(2.53)
    assert estimate_insn_pj_dyn(k_udp.insns[1], arch="sm_103a") == pytest.approx(14.57)

    # 4. Red-Team-corrected unpadded DFMA & .FTZ / Special-Value numbers (ZERO 8-bit-b bug numbers!)
    assert DFMA_PHYSICS["b300"]["unpadded_lat_cy"] == pytest.approx(54.008)
    assert DFMA_PHYSICS["sm120"]["unpadded_lat_cy"] == pytest.approx(55.011)
    assert DFMA_PHYSICS["b300"]["ffma_ftz_sub_in_pct"] == pytest.approx(-37.07)
    assert DFMA_PHYSICS["b300"]["dfma_sub_in_pct"] == pytest.approx(-4.11)
    assert DFMA_PHYSICS["b300"]["ffma_fltmax_over_inf_pct"] == pytest.approx(1.81)
    assert DFMA_PHYSICS["b300"]["bf16x2_vs_fp16x2_norm50_pct"] == pytest.approx(-4.76)
    assert DFMA_PHYSICS["b300"]["dfma_to_ffma_pj_dyn_x"] == pytest.approx(5.57)
    assert B300_PJ_DYN_WARP["DFMA"] == pytest.approx(2103.8)
    assert SPECIAL_VALUE_MULT_CERTIFIED["b300"]["FFMA"]["ftz_sub_in_vs_rn_sub_in"] == pytest.approx(0.6293)
    assert SPECIAL_VALUE_MULT_CERTIFIED["b300"]["DFMA"]["sub_in_vs_norm50"] == pytest.approx(0.9589)
    assert SPECIAL_VALUE_MULT_CERTIFIED["b300"]["FFMA"]["ovf_fltmax_vs_inf"] == pytest.approx(1.0181)
    assert SPECIAL_VALUE_MULT_CERTIFIED["b300"]["HFMA2_BF16"]["vs_fp16x2_norm50"] == pytest.approx(0.9524)

    # 5. Blackwell Gen-2 FP4 MMA Law: SM120 == B300 != B200 (0 / 38,426 diffs, q = max(S, raw_exp(C)) - 35, K=16)
    assert FP4_MMA_GEN2_LAW["sm120_equals_b300"] is True
    assert FP4_MMA_GEN2_LAW["b200_diverges_from_gen2"] is True
    assert FP4_MMA_GEN2_LAW["sm120_vs_b300_live_diffs"] == 0
    assert FP4_MMA_GEN2_LAW["sm120_vs_b300_live_vectors"] == 38426
    assert FP4_MMA_GEN2_LAW["identical_divergences_vs_b200"] == 206
    assert FP4_MMA_GEN2_LAW["merge_group_k"] == 16
    assert FP4_MMA_GEN2_LAW["max_physical_r_minus_s"] == 12
    assert FP4_MMA_GEN2_LAW["min_accumulator_span_bits"] == 48
    assert FP4_MMA_GEN2_LAW["b300"]["cta_group_2_equals_1"] is True
    assert fp4_mma_gen2_trunc_exp(16, 12) == -19
    assert fp4_mma_gen2_trunc_exp(-130, -126) == -161
