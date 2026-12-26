"""Tests for canonical RD10-RD13 unification (56 rules), GLM-5.4 rewrite passes, and portfolios.

Covers:
1. Canonical unification invariants (all 56 RD1-RD13 rules, 18 built-in passes, co-existence of
   `bcb0e31`+`987d11d` and `c750e99`+`4f6294b`, anti-KILLED II-12 invariant).
2. `B300StsmX2SplitPass` (`b300-stsm-x2-split`): Q_hw=14 burst split, 1:1 LDS+STS exemption,
   STSM.x4 burst counting, predicate/label/control-word soundness, and fail-closed guards.
3. `B300BraS04Pass` (`b300-bra-s04`): B300 BRA >= S04 enforcement, S103-018 clearance,
   OPEX discipline, and fail-closed guards on unfrozen/pinned/barrier-constrained/__raw__ edges.
4. `Pc128LoopAlignPass` (`pc128-loop-align`): SM120a (4 KiB) & SM103a (6 KiB) L0 I$ overflow,
   PC%128 in {0x60, 0x70} penalty `max(0, 3 - sum(S_i))`, pre-header NOP alignment, numeric
   branch target adjustment, RAW-stall guard, safe/advisory mode, and budget/fail-closed checks.
5. `glm54_profile` & GLM-5.4 portfolios (`glm54-sm120-decode` phase-aware L2 policy &
   `glm54-sm103a` with `keep_barriers=True`), TOML presets, and end-to-end `RewritePipeline.run_profile`.
"""

from __future__ import annotations

import pytest

from sasskit.audit.engine import AuditEngine, load_profile
from sasskit.audit.rules_common import COMMON_RULES, count_rd8_p0_soundness_violations
from sasskit.audit.rules_sm103a import SM103A_RULES
from sasskit.audit.rules_sm120 import SM120_RULES
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.ir.model import parse_frozen_sass
from sasskit.physics import B300_PJ_DYN_WARP, SPECIAL_REG_PHYSICS
from sasskit.rewrite import (
    B300BraS04Pass,
    B300StsmX2SplitPass,
    GLM54_PROFILE_PASSES,
    L2PolicyPass,
    PASS_REGISTRY,
    Pc128LoopAlignPass,
    RewritePipeline,
    get_pass,
    glm54_profile_passes,
)
from sasskit.rewrite.pipeline import (
    _ensure_builtin_passes_registered,
    compute_sound_reg_liveness,
    diff_entry_liveness,
)
from sasskit.tune import GLM54_PROFILES, Glm54Profile, build_portfolio, glm54_profile
from sasskit.tune.portfolio import _VALID_SCHED_CONFIG_KEYS


def _offline_bridge() -> CubitBridge:
    bridge = CubitBridge()
    bridge._mod = None
    bridge._loaded = True
    return bridge


def _offline_engine(*, rules: set[str] | None = None) -> AuditEngine:
    return AuditEngine(bridge=_offline_bridge(), enabled_rules=rules)


# ===========================================================================
# 1. Canonical Unification Verification (56 Rules, 18 Passes, Dual-Branch Co-Existence)
# ===========================================================================


def test_canonical_unification_56_rules_18_passes_and_dual_branch_invariants() -> None:
    # Exact 56 RD1-RD13 audit rules (27 common + 10 SM120 + 19 SM103a)
    assert len(COMMON_RULES) == 27
    assert len(SM120_RULES) == 10
    assert len(SM103A_RULES) == 19
    assert len(COMMON_RULES) + len(SM120_RULES) + len(SM103A_RULES) == 56

    common_ids = {r for r, _ in COMMON_RULES}
    sm120_ids = {r for r, _ in SM120_RULES}
    sm103_ids = {r for r, _ in SM103A_RULES}
    assert {f"COM-{i:03d}" for i in range(19, 28)} <= common_ids
    assert {"S120-008", "S120-009", "S120-010"} <= sm120_ids
    assert {f"S103-{i:03d}" for i in range(14, 20)} <= sm103_ids

    # All 20 built-in passes registered (18 GLM-5.4 canonical + b300-ldtm-stat-max + b300-lds-addr-war)
    _ensure_builtin_passes_registered()
    assert len(PASS_REGISTRY) == 20
    for expected in (
        "sb-balance",
        "b300-stsm-x2-split",
        "b300-bra-s04",
        "b300-ldtm-stat-max",
        "b300-lds-addr-war",
        "pc128-loop-align",
        "l2-policy",
        "fhfma-peephole",
        "sm120-port-balance",
        "sm120-shfl-ffma-y0",
        "b300-ffma2-ur",
    ):
        assert expected in PASS_REGISTRY

    # L2PolicyPass unifies ltc64b/ltc128b (Host B) + TMA & fractional desc policies (origin/main)
    p_ltc64 = get_pass("l2-policy:ltc64b", bridge=_offline_bridge())
    assert isinstance(p_ltc64, L2PolicyPass)
    assert p_ltc64.mode == "ltc64b"
    assert "sm_103a" in p_ltc64.supported_archs

    p_ltc128 = get_pass("l2-policy:ltc128b", bridge=_offline_bridge())
    assert p_ltc128.mode == "ltc128b"
    assert "sm_120" in p_ltc128.supported_archs

    p_frac = get_pass("l2-policy:evict-first:0.5", bridge=_offline_bridge())
    assert p_frac.mode == "evict-first"
    assert p_frac.frac_nibble == 0x7

    with pytest.raises(ValueError):
        L2PolicyPass(mode="ltc64b:0.5")

    # Unified ir/model.py preserves USETMAXREG UP dst/src via _dst_upred_slots() AND RD10-RD13 ops
    ir_k = parse_frozen_sass(
        """
.entry unify_ir_check
    [B------:R-:W1:Y:S02] USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0x90 ;
    [B------:R-:W-:Y:S04] @UP0 UMEMSETS.64 [UR4], URZ, 0x10 ;
    [B------:R-:W-:Y:S04] UTMALDG.2D [UR6], [UR8] ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
""",
        arch="sm_103a",
    )[0]
    assert ir_k.insns[0].dst_upreds() == (0,)
    assert ir_k.insns[0].src_upreds() == ()
    assert ir_k.insns[1].src_upreds() == (0,)
    assert ir_k.insns[1].dst_gprs() == ()
    assert ir_k.insns[2].dst_gprs() == ()

    # Anti-KILLED II-12 invariant strictly preserved
    b300_sr = SPECIAL_REG_PHYSICS["b300"]
    assert b300_sr["s2r_lane_wops_per_cy_sm"] == pytest.approx(0.500)
    assert b300_sr["s2r_lane_lat_cy"] > b300_sr["s2r_uni_lat_cy"]
    assert "CS2UR" not in B300_PJ_DYN_WARP


# ===========================================================================
# 2. B300StsmX2SplitPass (`b300-stsm-x2-split`)
# ===========================================================================


def _make_sts128_burst(n: int, *, guard: str = "", ctrl: str = "[B------:R0:W-:Y:S04]") -> str:
    prefix = f"{guard} " if guard else ""
    lines = [".entry b300_sts_burst", "    .regcount 64"]
    # Define R4..R19 cleanly so entry liveness is empty
    for r in (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 2):
        lines.append(f"    [B------:R-:W-:Y:S01] MOV R{r}, 0x1 ;")
    lines.append("    [B------:R-:W-:Y:S04] ISETP.NE.AND P0, PT, R2, RZ, PT ;")
    for i in range(n):
        reg = 4 + (i % 4) * 4
        off_str = f"[R2+0x{i * 16:x}]" if i > 0 else "[R2]"
        lbl = "L_burst: " if i == 0 else ""
        lines.append(f"    {lbl}{ctrl} {prefix}STS.128 {off_str}, R{reg} ;")
    lines.append("    [B0-----:R-:W-:-:S05] EXIT ;")
    lines.append(".endentry")
    return "\n".join(lines) + "\n"


def test_b300_stsm_x2_split_splits_burst_over_q_hw_and_preserves_soundness() -> None:
    sass = _make_sts128_burst(16, guard="@P0", ctrl="[B0-----:R1:W-:Y:S04]")
    k = parse_frozen_sass(sass, arch="sm_103a")[0]
    p = B300StsmX2SplitPass(bridge=_offline_bridge())

    sites = p.analyze(k)
    assert len(sites) == 16
    assert all(s.metadata["burst_len"] == 16 and s.metadata["q_hw"] == 14 for s in sites)

    res = p.apply(k, sites)
    assert res.applied is True
    assert res.sites_applied == 16

    k_out = parse_frozen_sass(res.sass_text, arch="sm_103a")[0]
    sts64 = [ins for ins in k_out.insns if ins.base_op == "STS" and ins.has_modifier("64")]
    sts128 = [ins for ins in k_out.insns if ins.base_op == "STS" and ins.has_modifier("128")]
    assert len(sts64) == 32
    assert len(sts128) == 0

    # Verify first split pair: [R2], R4 & [R2+0x8], R6, predicate preserved, label on #1 only
    s0, s1 = sts64[0], sts64[1]
    assert s0.guard == "@P0" and s1.guard == "@P0"
    assert s0.operands == ("[R2]", "R4")
    assert s1.operands == ("[R2+0x8]", "R6")
    assert "L_burst" in s0.label_before and not s1.label_before
    # Control-word soundness (RT3A-04): wait_mask on #1 ONLY, read_bar/write_bar on #2 ONLY
    # (in-order MIO preserves exact 1x scoreboard count), stall sum >= orig (1 + 4 >= 4)
    assert s0.ctrl is not None and s1.ctrl is not None
    assert s0.ctrl.wait_mask == 1 and s1.ctrl.wait_mask == 0
    assert s0.ctrl.read_bar is None and s0.ctrl.write_bar is None
    assert s1.ctrl.read_bar == 1 and s1.ctrl.write_bar is None
    assert s0.ctrl.stall == 1 and s1.ctrl.stall == 4

    # Second split pair: [R2+0x10], R8 & [R2+0x18], R10
    assert sts64[2].operands == ("[R2+0x10]", "R8")
    assert sts64[3].operands == ("[R2+0x18]", "R10")

    # Gate 1 liveness & RD8-RD13 P0 soundness: zero regressions!
    pre_live = compute_sound_reg_liveness(k, _offline_bridge())
    post_live = compute_sound_reg_liveness(k_out, _offline_bridge())
    assert diff_entry_liveness(pre_live, post_live) == ([], [])
    assert count_rd8_p0_soundness_violations(k_out, "sm_103a") == {}

    # Idempotent on re-run
    assert p.analyze(k_out) == []


def test_b300_stsm_x2_split_control_word_wx_y_s01_and_opex_guards() -> None:
    # S12 with W2: Store 1 has no read_bar/write_bar; Store 2 keeps R0/W2 with Y=0 (0 OPEX)
    sass = _make_sts128_burst(15, ctrl="[B------:R0:W2:-:S12]")
    k = parse_frozen_sass(sass, arch="sm_103a")[0]
    p = B300StsmX2SplitPass(bridge=_offline_bridge())
    res = p.apply(k, p.analyze(k))
    assert res.applied is True
    k_out = parse_frozen_sass(res.sass_text, arch="sm_103a")[0]
    sts64 = [ins for ins in k_out.insns if ins.base_op == "STS" and ins.has_modifier("64")]
    assert len(sts64) == 30
    assert sts64[0].ctrl is not None and sts64[0].ctrl.read_bar is None and sts64[0].ctrl.write_bar is None
    assert (
        sts64[1].ctrl is not None
        and sts64[1].ctrl.read_bar == 0
        and sts64[1].ctrl.write_bar == 2
        and sts64[1].ctrl.stall == 12
        and sts64[1].ctrl.yield_flag is False
    )
    assert count_rd8_p0_soundness_violations(k_out, "sm_103a") == {}

    # S01 with W2:Y must clear Y=0 on Store 2 to avoid W2:Y:S01 hazard
    sass_s01 = _make_sts128_burst(15, ctrl="[B------:R0:W2:Y:S01]")
    k_s01 = parse_frozen_sass(sass_s01, arch="sm_103a")[0]
    res_s01 = p.apply(k_s01, p.analyze(k_s01))
    assert res_s01.applied is True
    k_s01_out = parse_frozen_sass(res_s01.sass_text, arch="sm_103a")[0]
    sts64_s01 = [ins for ins in k_s01_out.insns if ins.base_op == "STS" and ins.has_modifier("64")]
    assert sts64_s01[0].ctrl is not None and sts64_s01[0].ctrl.write_bar is None
    assert sts64_s01[1].ctrl is not None and sts64_s01[1].ctrl.write_bar == 2 and sts64_s01[1].ctrl.yield_flag is False
    assert count_rd8_p0_soundness_violations(k_s01_out, "sm_103a") == {}


def test_b300_stsm_x2_split_threshold_1to1_lds_exemption_and_mixed_stsm4() -> None:
    p = B300StsmX2SplitPass(bridge=_offline_bridge())

    # 1. Exactly Q_hw == 14 does NOT exceed Q_hw -> untouched
    k14 = parse_frozen_sass(_make_sts128_burst(14), arch="sm_103a")[0]
    assert p.analyze(k14) == []

    # 2. 1:1 LDS + STS.128 interleave (20 pairs) is EXEMPT (RD12 EE-B300-3.2: 127.99 B/cy)
    inter_lines = [".entry lds_sts_exempt"]
    for i in range(20):
        inter_lines.append(f"    [B------:R-:W0:Y:S04] LDS.128 R4, [R2+0x{i * 16:x}] ;")
        inter_lines.append(f"    [B0-----:R0:W-:Y:S04] STS.128 [R10+0x{i * 16:x}], R4 ;")
    inter_lines.extend(["    [B0-----:R-:W-:-:S05] EXIT ;", ".endentry"])
    k_inter = parse_frozen_sass("\n".join(inter_lines) + "\n", arch="sm_103a")[0]
    assert p.analyze(k_inter) == []

    # 3. Mixed burst: 10x STSM.16.MT88.4 + 6x STS.128 = 16 > 14 -> splits only the 6 STS.128 safely!
    mix_lines = [".entry mixed_stsm4_sts128"]
    for i in range(10):
        mix_lines.append(f"    [B------:R0:W-:Y:S02] STSM.16.MT88.4 [R8+0x{i * 16:x}], R4 ;")
    for i in range(6):
        mix_lines.append(f"    [B------:R0:W-:Y:S02] STS.128 [R10+0x{i * 16:x}], R8 ;")
    mix_lines.extend(["    [B0-----:R-:W-:-:S05] EXIT ;", ".endentry"])
    k_mix = parse_frozen_sass("\n".join(mix_lines) + "\n", arch="sm_103a")[0]
    mix_sites = p.analyze(k_mix)
    assert len(mix_sites) == 6
    assert all(s.metadata["burst_len"] == 16 and s.metadata["stsm4_in_burst"] == 10 for s in mix_sites)
    res_mix = p.apply(k_mix, mix_sites)
    assert res_mix.applied is True
    assert res_mix.sass_text.count("STSM.16.MT88.4") == 10
    assert res_mix.sass_text.count("STS.64") == 12


def test_b300_stsm_x2_split_fail_closed_guards() -> None:
    p = B300StsmX2SplitPass(q_hw=2, bridge=_offline_bridge())

    # 1. Indirect, unaligned, unpaired, RZ, strong/ordered stores -> all skipped fail-closed
    unsafe_cases = [
        "[B------:R0:W-:Y:S04] STS.128 [R10+UR4], R4 ;",           # indirect +UR
        "[B------:R0:W-:Y:S04] STS.128 [R10.64], R4 ;",            # 64-bit generic ptr
        "[B------:R0:W-:Y:S04] STS.128 [R10+0x8], R4 ;",           # unaligned (8 % 16 != 0)
        "[B------:R0:W-:Y:S04] STS.128 [R10+0x4], R4 ;",           # unaligned (4 % 16 != 0)
        "[B------:R0:W-:Y:S04] STS.128 [R10+0x10], R2 ;",          # non-quad-aligned R2
        "[B------:R0:W-:Y:S04] STS.128 [R10+0x20], R5 ;",          # odd unpaired R5
        "[B------:R0:W-:Y:S04] STS.128 [R10+0x30], RZ ;",          # RZ
        "[B------:R0:W-:Y:S04] STS.STRONG.CTA.128 [R10+0x40], R4 ;",  # ordered atomic
    ]
    k_bad = parse_frozen_sass(
        ".entry unsafe_sts\n    " + "\n    ".join(unsafe_cases) + "\n    [B0-----:R-:W-:-:S05] EXIT ;\n.endentry\n",
        arch="sm_103a",
    )[0]
    assert p.analyze(k_bad) == []

    # 2. PC-sensitive CALL or opaque __raw__ refuses entire kernel
    with_call = _make_sts128_burst(15).replace("EXIT ;", "CALL.ABS.NOINC 0x100 ;\n    [B------:R-:W-:-:S05] EXIT ;")
    assert p.analyze(parse_frozen_sass(with_call, arch="sm_103a")[0]) == []

    with_raw = _make_sts128_burst(15).replace("EXIT ;", "__raw__0x00000000000000000000000000007918 ;\n    [B------:R-:W-:-:S05] EXIT ;")
    assert p.analyze(parse_frozen_sass(with_raw, arch="sm_103a")[0]) == []

    # 3. Wrong architecture (sm_120) -> skipped
    k_120 = parse_frozen_sass(_make_sts128_burst(16), arch="sm_120")[0]
    assert p.analyze(k_120) == []


# ===========================================================================
# 3. B300BraS04Pass (`b300-bra-s04`)
# ===========================================================================


def test_b300_bra_s04_enforces_floor_and_clears_s103_018() -> None:
    sass = """
.entry b300_understalled_bras
L_top:
    [B------:R-:W0:Y:S04] FFMA R4, R4, R5, R6 ;
    [B0-----:R-:W-:Y:S01] @P0 BRA L_top ;
L_mid: [B------:R-:W-:Y:S02] BRA.U UP0, L_done ;
    [B------:R-:W-:-:S03] BRA L_done ;
    [B------:R-:W-:Y:S04] @P1 BRA L_done ;
    [B------:R-:W-:Y:S01] @!PT BRA L_done ;
L_done:
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    eng = _offline_engine(rules={"S103-018"})
    assert len(eng.audit_sass(sass, arch="sm_103a").findings) == 1
    k_pre = parse_frozen_sass(sass, arch="sm_103a")[0]
    assert "S103-018:b300_bra_stall_below_4" in count_rd8_p0_soundness_violations(k_pre, "sm_103a")

    p = B300BraS04Pass(bridge=_offline_bridge())
    sites = p.analyze(k_pre)
    assert len(sites) == 3  # S01, S02, S03 (S04 and @!PT skipped)

    res = p.apply(k_pre, sites)
    assert res.applied is True
    assert res.sites_applied == 3

    k_post = parse_frozen_sass(res.sass_text, arch="sm_103a")[0]
    # Zero offset shift: identical instruction count and labels
    assert len(k_post.insns) == len(k_pre.insns)
    assert k_post.insns[1].ctrl is not None and k_post.insns[1].ctrl.stall == 4 and k_post.insns[1].ctrl.wait_mask == 1
    assert k_post.insns[2].ctrl is not None and k_post.insns[2].ctrl.stall == 4 and "L_mid" in k_post.insns[2].label_before
    assert k_post.insns[3].ctrl is not None and k_post.insns[3].ctrl.stall == 4 and k_post.insns[3].ctrl.yield_flag is False

    # S103-018 & Gate-1 P0 soundness now 100% CLEAN + idempotent!
    assert eng.audit_sass(res.sass_text, arch="sm_103a").findings == []
    assert "S103-018:b300_bra_stall_below_4" not in count_rd8_p0_soundness_violations(k_post, "sm_103a")
    assert p.analyze(k_post) == []

    # Parameterized target stall via registry (b300-bra-s04:5 & OPEX S12 -> Y=0)
    p5 = get_pass("b300-bra-s04:5", bridge=_offline_bridge())
    res5 = p5.apply(k_pre, p5.analyze(k_pre))
    k5 = parse_frozen_sass(res5.sass_text, arch="sm_103a")[0]
    assert k5.insns[1].ctrl is not None and k5.insns[1].ctrl.stall == 5

    p12 = B300BraS04Pass(target_stall=12, bridge=_offline_bridge())
    res12 = p12.apply(k_pre, p12.analyze(k_pre))
    k12 = parse_frozen_sass(res12.sass_text, arch="sm_103a")[0]
    assert k12.insns[1].ctrl is not None and k12.insns[1].ctrl.stall == 12 and k12.insns[1].ctrl.yield_flag is False


def test_b300_bra_s04_fail_closed_on_unfrozen_pinned_barrier_and_raw_edges() -> None:
    p = B300BraS04Pass(bridge=_offline_bridge())

    # 1. Unfrozen BRA -> fail-closed
    unfrozen = ".entry unf\nL_t:\n    FFMA R4, R4, R5, R6 ;\n    @P0 BRA L_t ;\n    EXIT ;\n.endentry\n"
    assert p.analyze(parse_frozen_sass(unfrozen, arch="sm_103a")[0]) == []

    # 2. Barrier-arming BRA (R0 / W1) -> fail-closed
    bar_bra = """
.entry bar_arm_bra
L_t:
    [B------:R-:W-:Y:S04] FFMA R4, R4, R5, R6 ;
    [B------:R0:W-:Y:S02] @P0 BRA L_t ;
    [B------:R-:W1:Y:S02] @P1 BRA L_t ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert p.analyze(parse_frozen_sass(bar_bra, arch="sm_103a")[0]) == []

    # 3. Pre-__raw__ window & __raw__ branch target -> fail-closed
    raw_bra = """
.entry raw_edge_bra
L_t:
    [B------:R-:W-:Y:S02] @P0 BRA L_raw ;
    __raw__0x00000000000000000000000000007918 ;
L_raw:
    __raw__0x00000000000000000000000000007918 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert p.analyze(parse_frozen_sass(raw_bra, arch="sm_103a")[0]) == []

    # 4. Immediately after fragile BAR.SYNC.DEFER_BLOCKING (S01) or DEPBAR (S02) -> fail-closed
    fragile = """
.entry fragile_bar_bra
L_t:
    [B------:R-:W-:Y:S01] BAR.SYNC.DEFER_BLOCKING 0x0 ;
    [B------:R-:W-:Y:S02] @P0 BRA L_t ;
    [B------:R-:W-:Y:S02] DEPBAR.LE SB0, 0x0 ;
    [B------:R-:W-:Y:S01] @P1 BRA L_t ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert p.analyze(parse_frozen_sass(fragile, arch="sm_103a")[0]) == []

    # 5. Explicitly pinned instruction index -> fail-closed
    pin_sass = """
.entry pinned_bra
L_t:
    [B------:R-:W-:Y:S04] FFMA R4, R4, R5, R6 ;
    [B------:R-:W-:Y:S01] @P0 BRA L_t ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    p_pin = B300BraS04Pass(pinned_indices={1}, bridge=_offline_bridge())
    assert p_pin.analyze(parse_frozen_sass(pin_sass, arch="sm_103a")[0]) == []

    # 6. Wrong arch (sm_120) -> skipped
    assert p.analyze(parse_frozen_sass(pin_sass, arch="sm_120")[0]) == []


# ===========================================================================
# 4. Pc128LoopAlignPass (`pc128-loop-align`)
# ===========================================================================


def _make_loop_at_insn_offset(
    prologue_n: int,
    body_n: int,
    *,
    body_stall: int = 1,
    inline_label: bool = False,
    numeric_target: bool = False,
) -> str:
    lines = [".entry pc128_test"]
    for _ in range(prologue_n):
        lines.append("    [B------:R-:W-:Y:S04] MOV R2, 0x1 ;")
    if inline_label:
        lines.append(f"L_h: [B------:R-:W-:Y:S{body_stall:02d}] FFMA R4, R4, R5, R6 ;")
        rem = body_n - 1
    else:
        if not numeric_target:
            lines.append("L_h:")
        rem = body_n
    for _ in range(rem):
        lines.append(f"    [B------:R-:W-:Y:S{body_stall:02d}] FFMA R4, R4, R5, R6 ;")
    tgt = f"0x{prologue_n * 16:x}" if numeric_target else "L_h"
    lines.append(f"    [B------:R-:W-:-:S05] @P0 BRA {tgt} ;")
    lines.append("    [B------:R-:W-:-:S05] EXIT ;")
    lines.append(".endentry")
    return "\n".join(lines) + "\n"


def test_pc128_loop_align_sm120_0x70_and_sm103a_0x60_pad_and_clear_audit() -> None:
    p = Pc128LoopAlignPass(bridge=_offline_bridge())

    # 1. SM120a: 7 prologue insns -> header at 0x70 (1 insn before cross, S01 -> w1_pen = max(0, 3-1) = 2)
    sass_70 = _make_loop_at_insn_offset(7, 4, body_stall=1)
    k70 = parse_frozen_sass(sass_70, arch="sm_120a")[0]
    sites70 = p.analyze(k70)
    assert len(sites70) == 1
    assert sites70[0].metadata["action"] == "pad_nop"
    assert sites70[0].metadata["header_pc_mod_128"] == 0x70
    assert sites70[0].metadata["w1_penalty_cy"] == 2
    assert sites70[0].metadata["pad_nops"] == 1
    assert sites70[0].metadata["target_pc_mod_128"] == 0x00

    res70 = p.apply(k70, sites70)
    assert res70.applied is True
    k70_out = parse_frozen_sass(res70.sass_text, arch="sm_120a")[0]
    assert k70_out.loops[0].header == 8
    assert k70_out.insns[k70_out.loops[0].header].addr % 128 == 0x00
    assert _offline_engine(rules={"S120-005"}).audit_sass(res70.sass_text, arch="sm_120").findings == []
    assert diff_entry_liveness(
        compute_sound_reg_liveness(k70, _offline_bridge()),
        compute_sound_reg_liveness(k70_out, _offline_bridge()),
    ) == ([], [])
    assert p.analyze(k70_out) == []  # idempotent!

    # 2. Inline label at 0x70: NOP inserted strictly BEFORE L_h:
    sass_inline = _make_loop_at_insn_offset(7, 4, body_stall=1, inline_label=True)
    k_in = parse_frozen_sass(sass_inline, arch="sm_120")[0]
    res_in = p.apply(k_in, p.analyze(k_in))
    assert res_in.applied is True
    k_in_out = parse_frozen_sass(res_in.sass_text, arch="sm_120")[0]
    assert k_in_out.labels["L_h"] == 8
    assert k_in_out.insns[7].base_op == "NOP"
    assert k_in_out.insns[8].base_op == "FFMA"

    # 3. SM103a: 6 prologue insns -> header at 0x60 (2 insns before cross, 2x S01 -> w1_pen = max(0, 3-2) = 1, +2 NOPs)
    sass_60 = _make_loop_at_insn_offset(6, 6, body_stall=1)
    k60 = parse_frozen_sass(sass_60, arch="sm_103a")[0]
    sites60 = p.analyze(k60)
    assert len(sites60) == 1
    assert sites60[0].metadata["action"] == "pad_nop"
    assert sites60[0].metadata["header_pc_mod_128"] == 0x60
    assert sites60[0].metadata["w1_penalty_cy"] == 1
    assert sites60[0].metadata["pad_nops"] == 2
    assert sites60[0].metadata["l0_base_bytes"] == 5888

    res60 = p.apply(k60, sites60)
    assert res60.applied is True
    k60_out = parse_frozen_sass(res60.sass_text, arch="sm_103a")[0]
    assert k60_out.loops[0].header == 8
    assert k60_out.insns[8].addr % 128 == 0x00
    assert _offline_engine(rules={"S103-008"}).audit_sass(res60.sass_text, arch="sm_103a").findings == []


def test_pc128_loop_align_l0_overflow_raw_guard_safe_mode_and_numeric_branch() -> None:
    # 1. L0 I$ overflow advisories on SM120 (4 KiB = 4,336 B) and SM103a (6 KiB = 5,888 B)
    p = Pc128LoopAlignPass(bridge=_offline_bridge())
    k120_big = parse_frozen_sass(_make_loop_at_insn_offset(0, 280, body_stall=1), arch="sm_120")[0]
    s120 = p.analyze(k120_big)
    assert len(s120) == 1
    assert s120[0].metadata["l0_overflow"] is True
    assert s120[0].metadata["action"] == "advisory"
    r120 = p.apply(k120_big, s120)
    assert r120.applied is False and r120.sass_text == k120_big.raw_text

    # 300 insns = 4,800 B fits B300's 6 KiB (5,888 B) L0 I$, whereas 380 insns = 6,080 B overflows!
    k103_fit = parse_frozen_sass(_make_loop_at_insn_offset(0, 300, body_stall=1), arch="sm_103a")[0]
    assert p.analyze(k103_fit) == []
    k103_big = parse_frozen_sass(_make_loop_at_insn_offset(0, 380, body_stall=1), arch="sm_103a")[0]
    s103 = p.analyze(k103_big)
    assert len(s103) == 1 and s103[0].metadata["l0_overflow"] is True and s103[0].metadata["action"] == "advisory"

    # 2. RD12 GG-P3A RAW-stall guard: NEVER pad S06 loops (-5.96% regression trap!)
    k_raw = parse_frozen_sass(_make_loop_at_insn_offset(7, 4, body_stall=6), arch="sm_120")[0]
    s_raw = p.analyze(k_raw)
    assert len(s_raw) == 1
    assert s_raw[0].metadata["raw_stalled"] is True
    assert s_raw[0].metadata["action"] == "advisory"
    assert s_raw[0].metadata["reason"] == "raw_stalled_skip"
    assert p.apply(k_raw, s_raw).applied is False

    # 3. Safe / advisory mode emits advisory without mutating SASS
    p_safe = get_pass("pc128-loop-align:safe", bridge=_offline_bridge())
    k70 = parse_frozen_sass(_make_loop_at_insn_offset(7, 4, body_stall=1), arch="sm_120")[0]
    s_safe = p_safe.analyze(k70)
    assert len(s_safe) == 1 and s_safe[0].metadata["action"] == "advisory" and s_safe[0].metadata["reason"] == "safe_mode"
    r_safe = p_safe.apply(k70, s_safe)
    assert r_safe.applied is False and r_safe.sass_text == k70.raw_text

    # 4. Numeric hex branch target (BRA 0x70) adjusted to 0x80 when 1 pre-header NOP inserted
    k_num = parse_frozen_sass(_make_loop_at_insn_offset(7, 4, body_stall=1, numeric_target=True), arch="sm_120")[0]
    s_num = p.analyze(k_num)
    assert len(s_num) == 1 and s_num[0].metadata["action"] == "pad_nop"
    r_num = p.apply(k_num, s_num)
    assert r_num.applied is True
    assert "@P0 BRA 0x80 ;" in r_num.sass_text

    # 5. Budget cap & PC-sensitive / __raw__ fail-closed to advisory-only
    p_tight = Pc128LoopAlignPass(max_pad_nops=1, bridge=_offline_bridge())
    k60 = parse_frozen_sass(_make_loop_at_insn_offset(6, 6, body_stall=1), arch="sm_103a")[0]
    s_tight = p_tight.analyze(k60)
    assert s_tight[0].metadata["action"] == "advisory" and s_tight[0].metadata["reason"] == "nop_budget_exceeded"

    k_call = parse_frozen_sass(
        _make_loop_at_insn_offset(7, 4, body_stall=1).replace("EXIT ;", "CALL.ABS.NOINC 0x100 ;\n    [B------:R-:W-:-:S05] EXIT ;"),
        arch="sm_120",
    )[0]
    assert p.analyze(k_call)[0].metadata["action"] == "advisory"
    assert p.analyze(k_call)[0].metadata["reason"] == "pc_sensitive_or_raw"


def test_pc128_loop_align_cumulative_multi_loop_shift() -> None:
    # Loop 1 starts at insn 6 (0x60 -> +2 NOPs -> 0x80).
    # Loop 2 originally starts at insn 13 (0xd0), which after +2 NOPs shifts to insn 15 (0xf0 == 0x70 % 128)!
    # Sequential cumulative tracking must detect Loop 2's shifted 0x70 crossing and pad it by +1 NOP too!
    lines = [".entry multi_loop_align"]
    for _ in range(6):
        lines.append("    [B------:R-:W-:Y:S04] MOV R2, 0x1 ;")
    lines.append("L_one:")
    for _ in range(6):
        lines.append("    [B------:R-:W-:Y:S01] FFMA R4, R4, R5, R6 ;")
    lines.append("    [B------:R-:W-:-:S05] @P0 BRA L_one ;")  # insn 12 -> next is insn 13 (0xd0)
    lines.append("L_two:")
    for _ in range(4):
        lines.append("    [B------:R-:W-:Y:S01] FFMA R7, R7, R8, R9 ;")
    lines.append("    [B------:R-:W-:-:S05] @P1 BRA L_two ;")
    lines.append("    [B------:R-:W-:-:S05] EXIT ;")
    lines.append(".endentry")
    k = parse_frozen_sass("\n".join(lines) + "\n", arch="sm_120")[0]

    p = Pc128LoopAlignPass(bridge=_offline_bridge())
    sites = p.analyze(k)
    assert len(sites) == 2
    assert sites[0].metadata["header_pc_mod_128"] == 0x60 and sites[0].metadata["pad_nops"] == 2
    assert sites[1].metadata["header_pc_mod_128"] == 0x70 and sites[1].metadata["pad_nops"] == 1

    res = p.apply(k, sites)
    assert res.applied is True
    k_out = parse_frozen_sass(res.sass_text, arch="sm_120")[0]
    assert k_out.labels["L_one"] * 16 % 128 == 0x00
    assert k_out.labels["L_two"] * 16 % 128 == 0x00
    assert p.analyze(k_out) == []


# ===========================================================================
# 5. GLM-5.4 Profiles & Portfolios (`tune/portfolio.py`, `pipeline.py`, TOML)
# ===========================================================================


def test_glm54_profiles_phase_l2_policies_and_portfolios() -> None:
    assert GLM54_PROFILES == ("glm54-sm120-decode", "glm54-sm103a")
    assert "glm54-sm120-decode" in GLM54_PROFILE_PASSES
    assert "glm54-sm103a" in GLM54_PROFILE_PASSES

    # 1. SM120a decode: prelude / coda / cycle-0 / cycle-1 / streaming / routed-moe -> l2-policy:evict-first
    #    (Swarm-6B live silicon: >128 MiB routed MoE across 28 loop layers uses l2ef on BOTH Cycle-0 & Cycle-1!)
    for phase in (None, "prelude", "coda", "cycle-0", "cycle0", "cycle-1", "cycle1", "streaming", "routed-moe"):
        gp = glm54_profile("glm54-sm120-decode", phase=phase)
        assert isinstance(gp, Glm54Profile)
        assert gp.arch == "sm_120"
        assert gp.passes == (
            "sm120-port-balance",
            "reuse-inject",
            "sb-balance",
            "sm120-shfl-ffma-y0",
            "l2-policy:evict-first",
            "fhfma-peephole",
            "pc128-loop-align",
        )
        assert gp.l2_policy == "l2-policy:evict-first"

    # 2. SM120a decode: compact looped weights <= 128 MiB ONLY -> l2-policy:evict-normal
    for spec, ph in (
        ("glm54-sm120-decode", "compact-loop"),
        ("glm54-sm120-decode", "compact-weights"),
        ("glm54-sm120-decode", "hot-experts"),
        ("glm54-sm120-decode:compact-loop", None),
        ("glm54-sm120-decode:hot-experts", None),
    ):
        gp0 = glm54_profile(spec, phase=ph)
        assert gp0.l2_policy == "l2-policy:evict-normal"
        assert "l2-policy:evict-normal" in gp0.passes
        assert "l2-policy:evict-first" not in gp0.passes
        assert "sm120-port-balance" in gp0.passes
        assert glm54_profile_passes(spec, phase=ph) == gp0.passes

    # 2b. Swarm-6A workload separation: multi-pass/shared-L2 (l2-policy OFF) &
    #     serial single-CTA latency chains (l2-policy OFF AND sm120-port-balance OFF)
    for spec, ph in (
        ("glm54-sm120-decode", "multi-pass"),
        ("glm54-sm120-decode:shared-l2", None),
    ):
        gp_mp = glm54_profile(spec, phase=ph)
        assert gp_mp.l2_policy == ""
        assert not any(ps.startswith("l2-policy") for ps in gp_mp.passes)
        assert "sm120-port-balance" in gp_mp.passes

    for spec, ph in (
        ("glm54-sm120-decode", "serial-latency"),
        ("glm54-sm120-decode:single-cta-latency", None),
    ):
        gp_sl = glm54_profile(spec, phase=ph)
        assert gp_sl.l2_policy == ""
        assert not any(ps.startswith("l2-policy") for ps in gp_sl.passes)
        assert "sm120-port-balance" not in gp_sl.passes

    # 3. SM103a (B300): exact passes + strict keep_barriers=True
    gp103 = glm54_profile("glm54-sm103a")
    assert gp103.arch == "sm_103a"
    assert gp103.keep_barriers is True
    assert gp103.cubit_config["keep_barriers"] is True
    assert gp103.passes == (
        "b300-stsm-x2-split",
        "b300-bra-s04",
        "l2-policy:ltc64b",
        "sb-balance",
        "b300-ffma2-ur",
    )

    # 4. Every pass in both profiles resolves cleanly via get_pass()
    bridge = _offline_bridge()
    for pspec in (*gp.passes, *gp0.passes, *gp103.passes):
        inst = get_pass(pspec, bridge=bridge)
        assert inst.name

    # 5. build_portfolio integration + valid SchedConfig keys
    port_120 = build_portfolio("sm_120a", profile="glm54-sm120-decode")
    assert port_120[0].name.startswith("glm54_sm120_decode_")
    assert "glm54" in port_120[0].tags
    for e in port_120:
        assert set(e.config.keys()) <= _VALID_SCHED_CONFIG_KEYS

    port_103 = build_portfolio("sm_103a", profile="glm54-sm103a")
    assert port_103[0].name.startswith("glm54_sm103a_")
    assert all(e.config.get("keep_barriers") is True for e in port_103)
    for e in port_103:
        assert set(e.config.keys()) <= _VALID_SCHED_CONFIG_KEYS

    # 6. Declarative TOML presets load cleanly with both hyphen and underscore names
    toml_120 = load_profile("glm54-sm120-decode")
    assert toml_120["profile"]["arch"] == "sm_120"
    assert "pc128-loop-align" in toml_120["passes"]["enabled"]
    assert toml_120["passes"]["phase_l2_policy"]["cycle_0"] == "l2-policy:evict-first"
    assert toml_120["passes"]["phase_l2_policy"]["cycle_1"] == "l2-policy:evict-first"
    assert toml_120["passes"]["phase_l2_policy"]["compact_loop"] == "l2-policy:evict-normal"
    assert "l2-policy:evict-first" not in toml_120["passes"]["workloads"]["multi_pass"]
    assert "sm120-port-balance" not in toml_120["passes"]["workloads"]["serial_latency"]
    toml_103 = load_profile("glm54-sm103a")
    assert toml_103["profile"]["arch"] == "sm_103a"
    assert toml_103["cubit_config"]["keep_barriers"] is True
    assert "b300-stsm-x2-split" in toml_103["passes"]["enabled"]
    assert "b300-bra-s04" in toml_103["passes"]["enabled"]

    # 7. Error handling on unknown profile / phase
    with pytest.raises(KeyError):
        glm54_profile("glm54-nonexistent")
    with pytest.raises(ValueError):
        glm54_profile("glm54-sm120-decode", phase="invalid-phase")


def test_rewrite_pipeline_run_profile_end_to_end_sm120_and_sm103a() -> None:
    pipe = RewritePipeline(bridge=_offline_bridge())

    # 1. SM120a decode kernel: crossing loop at 0x70 + streaming LDG desc[UR4]
    sm120_sass = """
.entry glm54_decode_k
    [B------:R-:W-:Y:S04] MOV R2, 0x1 ;
    [B------:R-:W-:Y:S04] MOV R3, 0x0 ;
    [B------:R-:W-:Y:S04] MOV R4, 0x1 ;
    [B------:R-:W-:Y:S04] MOV R5, 0x1 ;
    [B------:R-:W-:Y:S04] MOV R6, 0x1 ;
    [B------:R-:W-:Y:S04] MOV R8, 0x1 ;
    [B------:R-:W-:Y:S04] ISETP.NE.AND P0, PT, R2, RZ, PT ;
L_dec:
    [B------:R-:W-:Y:S01] FFMA R4, R4, R5, R6 ;
    [B------:R-:W-:Y:S01] FFMA R4, R4, R5, R6 ;
    [B------:R-:W0:Y:S02] LDG.E.128 R12, desc[UR4][R2.64] ;
    [B0-----:R-:W-:Y:S01] FFMA R4, R12, R5, R6 ;
    [B------:R-:W-:-:S05] @P0 BRA L_dec ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    res_pre = pipe.run_profile(sm120_sass, "glm54-sm120-decode", phase="prelude")
    assert "0x12f00000" in res_pre.final_sass  # evict-first!
    res_c0 = pipe.run_profile(sm120_sass, "glm54-sm120-decode", phase="cycle-0")
    assert "0x12f00000" in res_c0.final_sass   # Swarm-6B: routed MoE >128 MiB uses l2ef on BOTH Cycle-0 & Cycle-1!
    res_cmp = pipe.run_profile(sm120_sass, "glm54-sm120-decode", phase="compact-loop")
    assert "0x16f00000" in res_cmp.final_sass  # l2norm strictly for compact looped weights <=128 MiB!
    res_mp = pipe.run_profile(sm120_sass, "glm54-sm120-decode", phase="multi-pass")
    assert "0x12f00000" not in res_mp.final_sass and "0x16f00000" not in res_mp.final_sass
    # Loop header aligned to 0x00 (after prologue + UMOV pair + NOPs)
    k_c0 = parse_frozen_sass(res_c0.final_sass, arch="sm_120")[0]
    assert k_c0.insns[k_c0.loops[0].header].addr % 128 not in (0x60, 0x70)

    # 2. SM103a B300 kernel: 16x STS.128 burst + BRA S02 + LDG.E.128 (without LTC64B)
    b300_lines = [
        ".entry glm54_b300_k",
        "    .regcount 64",
        "    [B------:R-:W-:Y:S01] MOV R2, 0x1 ;",
        "    [B------:R-:W-:Y:S01] MOV R3, 0x0 ;",
        "    [B------:R-:W-:Y:S01] MOV R4, 0x1 ;",
        "    [B------:R-:W-:Y:S01] MOV R5, 0x1 ;",
        "    [B------:R-:W-:Y:S01] MOV R6, 0x1 ;",
        "    [B------:R-:W-:Y:S01] MOV R7, 0x1 ;",
        "    [B------:R-:W-:Y:S04] ISETP.NE.AND P0, PT, R2, RZ, PT ;",
        "L_ep:",
        "    [B------:R-:W0:Y:S04] LDG.E.128 R8, desc[UR4][R2.64] ;",
    ]
    for i in range(16):
        b300_lines.append(f"    [B0-----:R1:W-:Y:S02] STS.128 [R2+0x{i * 16:x}], R4 ;")
    b300_lines.extend([
        "    [B-1----:R-:W-:Y:S02] @P0 BRA L_ep ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
        ".endentry",
    ])
    res_103 = pipe.run_profile("\n".join(b300_lines) + "\n", "glm54-sm103a")
    assert res_103.final_sass.count("STS.64") == 32
    assert "STS.128" not in res_103.final_sass
    assert "LDG.E.LTC64B.128" in res_103.final_sass
    assert ":S04] @P0 BRA L_ep ;" in res_103.final_sass
    assert _offline_engine(rules={"S103-018"}).audit_sass(res_103.final_sass, arch="sm_103a").findings == []


def test_cli_rewrite_glm54_profiles_end_to_end(tmp_path) -> None:
    from sasskit.cli import main as cli_main

    in_sm120 = tmp_path / "dec.frozen.sass"
    out_sm120 = tmp_path / "dec.out.sass"
    in_sm120.write_text(
        """
.entry cli_dec
    [B------:R-:W-:Y:S04] MOV R2, 0x1 ;
    [B------:R-:W-:Y:S04] MOV R3, 0x0 ;
    [B------:R-:W-:Y:S04] MOV R4, 0x1 ;
    [B------:R-:W-:Y:S04] MOV R5, 0x1 ;
    [B------:R-:W-:Y:S04] MOV R6, 0x1 ;
    [B------:R-:W-:Y:S04] MOV R8, 0x1 ;
    [B------:R-:W-:Y:S04] ISETP.NE.AND P0, PT, R2, RZ, PT ;
L_loop:
    [B------:R-:W0:Y:S02] LDG.E.128 R12, desc[UR4][R2.64] ;
    [B0-----:R-:W-:Y:S01] FFMA R4, R12, R5, R6 ;
    [B------:R-:W-:-:S05] @P0 BRA L_loop ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
""",
        encoding="utf-8",
    )
    rc = cli_main([
        "rewrite",
        str(in_sm120),
        "--profile",
        "glm54-sm120-decode:cycle-0",
        "-o",
        str(out_sm120),
    ])
    assert rc == 0
    out_txt = out_sm120.read_text(encoding="utf-8")
    assert "0x12f00000" in out_txt  # Swarm-6B: Cycle-0 routed MoE uses l2ef!

    out_cmp = tmp_path / "dec.compact.sass"
    rc_cmp = cli_main([
        "rewrite",
        str(in_sm120),
        "--profile",
        "glm54-sm120-decode:compact-loop",
        "-o",
        str(out_cmp),
    ])
    assert rc_cmp == 0
    assert "0x16f00000" in out_cmp.read_text(encoding="utf-8")  # <=128 MiB compact loop -> l2norm!

    in_b300 = tmp_path / "b300.frozen.sass"
    out_b300 = tmp_path / "b300.out.sass"
    in_b300.write_text(
        """
.entry cli_b300
L_top:
    [B------:R-:W0:Y:S04] LDG.E.128 R4, desc[UR4][R2.64] ;
    [B0-----:R-:W-:Y:S02] @P0 BRA L_top ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
""",
        encoding="utf-8",
    )
    rc2 = cli_main([
        "rewrite",
        str(in_b300),
        "--profile",
        "glm54-sm103a",
        "-o",
        str(out_b300),
    ])
    assert rc2 == 0
    out_b300_txt = out_b300.read_text(encoding="utf-8")
    assert "LDG.E.LTC64B.128" in out_b300_txt
    assert ":S04] @P0 BRA L_top ;" in out_b300_txt


# ===========================================================================
# 6. Red-Team-3A P0/P1 Regression Tests (RT3A-04, 05, 06, 09, 10, 11, 12, 13)
# ===========================================================================


def test_rt3a_04_b300_stsm_x2_split_barriers_depbar_54_reconv_enc_cache_and_arch() -> None:
    import types

    from sasskit.rewrite.b300_stsm_x2_split import (
        _PC_SENSITIVE_OPS,
        _has_numeric_branch_target,
        _split_ctrl_words,
    )
    from sasskit.ir.model import ControlWord

    # 1. _split_ctrl_words: wait_mask on Store 1 only, read_bar/write_bar on Store 2 only (1x SB count)
    c1, c2 = _split_ctrl_words(ControlWord(wait_mask=0b101, read_bar=1, write_bar=2, yield_flag=True, stall=4))
    assert c1 is not None and c2 is not None
    assert c1.wait_mask == 0b101 and c1.read_bar is None and c1.write_bar is None
    assert c2.wait_mask == 0 and c2.read_bar == 1 and c2.write_bar == 2 and c2.stall == 4

    # 2. Fail-closed if read_bar/write_bar referenced by DEPBAR.LE with tight count (imm > 0)
    p = B300StsmX2SplitPass(bridge=_offline_bridge())
    tight_depbar_sass = _make_sts128_burst(16, ctrl="[B------:R1:W-:Y:S04]").replace(
        "EXIT ;",
        "DEPBAR.LE SB1, 0x1 ;\n    [B-1----:R-:W-:-:S05] EXIT ;",
    )
    assert p.analyze(parse_frozen_sass(tight_depbar_sass, arch="sm_103a")[0]) == []

    # DEPBAR.LE with imm == 0 (full drain) is NOT tight -> still splits cleanly
    drain_depbar_sass = _make_sts128_burst(16, ctrl="[B------:R1:W-:Y:S04]").replace(
        "EXIT ;",
        "DEPBAR.LE SB1, 0x0 ;\n    [B-1----:R-:W-:-:S05] EXIT ;",
    )
    assert len(p.analyze(parse_frozen_sass(drain_depbar_sass, arch="sm_103a")[0])) == 16

    # 3. Fail-closed if burst risks exceeding 54-op hardware capacity (e.g. 28 STS.128 -> 56 > 54)
    k_28 = parse_frozen_sass(_make_sts128_burst(28, ctrl="[B------:R0:W-:Y:S04]"), arch="sm_103a")[0]
    assert p.analyze(k_28) == []

    # Also fail-closed if prior unwaited SB0 ops + burst exceed 54 in the same segment
    lines_sb = [".entry prior_sb_overflow", "    .regcount 64"]
    for i in range(40):
        lines_sb.append(f"    [B------:R-:W0:Y:S01] LDG.E R4, [R2+0x{i * 4:x}] ;")
    for i in range(16):
        lines_sb.append(f"    [B------:R0:W-:Y:S02] STS.128 [R2+0x{i * 16:x}], R4 ;")
    lines_sb.extend(["    [B0-----:R-:W-:-:S05] EXIT ;", ".endentry"])
    assert p.analyze(parse_frozen_sass("\n".join(lines_sb) + "\n", arch="sm_103a")[0]) == []

    # 4. BSSY, PBK, PCNT in _PC_SENSITIVE_OPS and _has_numeric_branch_target
    assert {"BSSY", "PBK", "PCNT"} <= _PC_SENSITIVE_OPS
    for reconv_insn in ("BSSY B0, 0x100 ;", "PBK 0x100 ;", "PCNT 0x100 ;"):
        k_num = parse_frozen_sass(
            f".entry reconv_num\n    [B------:R-:W-:Y:S04] {reconv_insn}\n    [B------:R-:W-:-:S05] EXIT ;\n.endentry\n",
            arch="sm_103a",
        )[0]
        assert _has_numeric_branch_target(k_num) is True
        sass_reconv = _make_sts128_burst(16).replace("EXIT ;", f"{reconv_insn}\n    [B------:R-:W-:-:S05] EXIT ;")
        assert p.analyze(parse_frozen_sass(sass_reconv, arch="sm_103a")[0]) == []

    # 5. enc_cache key distinguishes R vs UR base class (UR stores never skip cubit.encode!)
    encoded_calls: list[str] = []

    def fake_encode(sass_body: str, addr: int = 0) -> tuple[int, int]:
        encoded_calls.append(sass_body)
        if "[UR" in sass_body:
            raise ValueError("UR base not encodable for STS.64")
        return (0, 0)

    mock_mod = types.SimpleNamespace(
        encode=fake_encode,
        select_table=lambda spec: (10, 1),
        current_table=lambda: "sm103a",
    )
    mock_bridge = CubitBridge(module=mock_mod)
    p_enc = B300StsmX2SplitPass(q_hw=2, bridge=mock_bridge)
    mixed_base_lines = [
        ".entry r_and_ur_sts",
        "    .regcount 64",
        "    [B------:R-:W-:Y:S04] STS.128 [R2+0x10], R4 ;",
        "    [B------:R-:W-:Y:S04] STS.128 [R2+0x20], R8 ;",
        "    [B------:R-:W-:Y:S04] STS.128 [UR4+0x10], R4 ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
        ".endentry",
    ]
    k_mix_base = parse_frozen_sass("\n".join(mixed_base_lines) + "\n", arch="sm_103a")[0]
    sites_mix = p_enc.analyze(k_mix_base)
    assert len(sites_mix) == 2  # R2 sites accepted, UR4 site rejected via cubit.encode!
    assert any("[UR4+0x10]" in call for call in encoded_calls)

    # 6. Fail-closed on ANY arch not in ("sm_103a", "sm_100a") — including "auto", "unknown", "sm_120", "sm_120a"
    burst_sass = _make_sts128_burst(16)
    for bad_arch in ("auto", "unknown", "sm_120", "sm_120a", "sm_121a"):
        k_bad_arch = parse_frozen_sass(burst_sass, arch=bad_arch)[0]
        assert p.analyze(k_bad_arch) == [], f"must fail closed for arch={bad_arch}"
    for good_arch in ("sm_103a", "sm_100a"):
        k_good_arch = parse_frozen_sass(burst_sass, arch=good_arch)[0]
        assert len(p.analyze(k_good_arch)) == 16


def test_rt3a_05_pc128_loop_align_reconv_ops_and_rotated_loop_header_indexing() -> None:
    from sasskit.rewrite.pc128_loop_align import _PC_SENSITIVE_OPS, _scan_branch_targets

    p = Pc128LoopAlignPass(bridge=_offline_bridge())

    # 1. BSSY, PBK, PCNT in _PC_SENSITIVE_OPS and _scan_branch_targets fail closed
    assert {"BSSY", "PBK", "PCNT"} <= _PC_SENSITIVE_OPS
    for reconv_insn in ("BSSY B0, 0x100 ;", "PBK 0x100 ;", "PCNT 0x100 ;"):
        sass_r = _make_loop_at_insn_offset(7, 4, body_stall=1).replace(
            "EXIT ;",
            f"{reconv_insn}\n    [B------:R-:W-:-:S05] EXIT ;",
        )
        kr = parse_frozen_sass(sass_r, arch="sm_120")[0]
        ok, _abs_b = _scan_branch_targets(kr)
        assert ok is False
        sr = p.analyze(kr)
        assert len(sr) == 1
        assert sr[0].metadata["action"] == "advisory"
        assert sr[0].metadata["reason"] == "pc_sensitive_or_raw"

    # 2. Rotated loop where lp.start < lp.header:
    #    insn 0: BRA L_hdr (jumps to insn 7 at PC 0x70)
    #    insns 1..6 (L_body): 6x FFMA with S03 (high stall in body start!)
    #    insn 7 (L_hdr, PC%128 == 0x70): FFMA with S01 -> exact head_stall_sum == 1, w1_penalty == 2!
    #    insn 8: @P0 BRA L_body
    #    insn 9: EXIT
    rotated_lines = [
        ".entry rotated_loop_hdr",
        "    [B------:R-:W-:-:S05] BRA L_hdr ;",
        "L_body:",
    ]
    for _ in range(6):
        rotated_lines.append("    [B------:R-:W-:Y:S02] FFMA R4, R4, R5, R6 ;")
    rotated_lines.extend([
        "L_hdr:",
        "    [B------:R-:W-:Y:S01] FFMA R4, R4, R5, R6 ;",
        "    [B------:R-:W-:-:S05] @P0 BRA L_body ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
        ".endentry",
    ])
    k_rot = parse_frozen_sass("\n".join(rotated_lines) + "\n", arch="sm_120")[0]
    assert len(k_rot.loops) == 1
    lp = k_rot.loops[0]
    assert lp.start == 1 and lp.header == 7 and lp.start < lp.header

    s_rot = p.analyze(k_rot)
    assert len(s_rot) == 1
    # Must read stall from insn[lp.header] == insn[7] (S01), NEVER insn[lp.body_insns[0]] == insn[1] (S02)!
    assert s_rot[0].metadata["header_idx"] == 7
    assert s_rot[0].metadata["head_stall_sum"] == 1
    assert s_rot[0].metadata["w1_penalty_cy"] == 2
    assert s_rot[0].metadata["action"] == "pad_nop"


def test_rt3a_06_reuse_inject_fail_closed_on_opaque_raw_insns() -> None:
    from sasskit.rewrite import ReuseInjectPass

    sass_with_raw = """
.entry raw_reuse_kernel
    [B------:R-:W-:Y:S02] FFMA R4, R8, R9, R4 ;
    [B------:R-:W-:Y:S02] FFMA R5, R8, R10, R5 ;
    [B------:R-:W-:-:S02] FFMA R6, R8.reuse, R11, R6 ;
    __raw__0x00000000000000000000000000007918 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    k = parse_frozen_sass(sass_with_raw, arch="sm_120")[0]
    p = ReuseInjectPass(bridge=_offline_bridge())
    assert p.analyze(k) == []
    assert p.last_skip_reason == "opaque_raw_insns"

    res_direct = p.apply(k, [])
    assert res_direct.applied is False
    assert res_direct.detail == "opaque_raw_insns"
    assert res_direct.sass_text == k.raw_text

    # Pipeline surfaces clear skip reason and never mutates SASS
    pipe = RewritePipeline(bridge=_offline_bridge())
    pres = pipe.run(sass_with_raw, ["reuse-inject"], arch="sm_120")
    assert pres.final_sass == pres.original_sass
    assert pres.pass_results[0].applied is False
    assert pres.pass_results[0].detail == "opaque_raw_insns"


@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_rt3a_09_com_016_mio_batch_coalescing_and_real_hazards(arch: str) -> None:
    eng = _offline_engine(rules={"COM-016"})

    # 1. Subsequent unconditional LDS arms R1, waited via B1 before R84 overwrite -> CLEAN (coalesced)
    coalesced_lds_r = """
.entry com016_coalesced_lds_r
    [B------:R-:W-:Y:S04] STG.E.128 desc[UR4][R10.64], R12 ;
    [B------:R-:W0:Y:S01] LDS.U16 R58, [R84+0x9c00] ;
    [B------:R1:W3:Y:S01] LDS.U16 R59, [R82] ;
    [B-1----:R-:W-:Y:S02] LOP3.LUT R82, R81, 0x1ffe, RZ, 0xc0, !PT ;
    [B------:R-:W-:-:S02] LOP3.LUT R84, R83, 0x1ffe, RZ, 0xc0, !PT ;
    [B0--3--:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(coalesced_lds_r, arch=arch).findings == []

    # 2. Bare LDS (R-, W-) followed by LDS (R-, W0), waited via B0 before R53 overwrite -> CLEAN
    coalesced_lds_w = """
.entry com016_coalesced_lds_w
    [B------:R-:W-:Y:S04] STG.E.128 desc[UR4][R10.64], R12 ;
    [B------:R-:W-:Y:S04] LDS R54, [R53+0x8800] ;
    [B------:R-:W0:Y:S04] LDS R55, [R53+0x8c00] ;
    [B0-----:R-:W-:Y:S01] FADD.FTZ R54, R54, R55 ;
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R53, R56, 0x4, 0x1f ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(coalesced_lds_w, arch=arch).findings == []

    # 3. Bare LDS followed by unconditional STG.E (R0), waited via B0 before R2 overwrite -> CLEAN
    coalesced_stg_r = """
.entry com016_coalesced_stg_r
    [B------:R-:W-:Y:S04] STG.E.128 desc[UR4][R10.64], R12 ;
    [B------:R-:W4:Y:S01] LDS.64 R40, [R2+0x6800] ;
    [B------:R0:W-:Y:S01] STG.E desc[UR12][R6.64], R15 ;
    [B0-----:R-:W-:Y:S01] F2FP.BF16.F32.PACK_AB R35, R35, R34 ;
    [B------:R-:W-:Y:S02] IADD.64 R2, R16, UR4 ;
    [B----4-:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(coalesced_stg_r, arch=arch).findings == []

    # 4. Subsequent in-order LDS overwriting earlier LDS's address GPR -> CLEAN (in-order MIO FIFO)
    inorder_lds_dst = """
.entry com016_inorder_lds_dst
    [B------:R-:W-:Y:S04] STG.E.128 desc[UR4][R10.64], R12 ;
    [B------:R-:W1:Y:S01] LDS.U16 R53, [R103+0x9c00] ;
    [B------:R3:W3:Y:S01] LDS.U16 R103, [R85+0x9c00] ;
    [B-1-3--:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(inorder_lds_dst, arch=arch).findings == []

    # 5. Real unwaited LDS overwrite STILL caught as CRITICAL (including waiting on a PRIOR op's barrier!)
    real_prior_bar = """
.entry com016_prior_bar_not_coalesced
    [B------:R0:W-:Y:S04] STG.E.128 desc[UR4][R10.64], R12 ;
    [B------:R-:W1:Y:S02] LDS.128 R4, [R2+0x10] ;
    [B0-----:R-:W-:Y:S04] IADD3 R2, PT, PT, R2, 0x20, RZ ;
    [B-1----:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_prior = eng.audit_sass(real_prior_bar, arch=arch)
    assert len(rep_prior.findings) == 1 and rep_prior.findings[0].severity == "critical"

    # 6. Conditional @P0 subsequent LDS cannot guarantee coalescing -> STILL caught as CRITICAL!
    real_cond_lds = """
.entry com016_cond_lds_not_coalesced
    [B------:R-:W-:Y:S04] STG.E.128 desc[UR4][R10.64], R12 ;
    [B------:R-:W1:Y:S02] LDS.128 R4, [R2+0x10] ;
    [B------:R2:W3:Y:S01] @P0 LDS.U16 R8, [R6] ;
    [B--2---:R-:W-:Y:S04] IADD3 R2, PT, PT, R2, 0x20, RZ ;
    [B-1-3--:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_cond = eng.audit_sass(real_cond_lds, arch=arch)
    assert len(rep_cond.findings) == 1 and rep_cond.findings[0].severity == "critical"


def test_rt3a_10_s120_010_and_s103_019_shared_bytes_and_barrier_epoch_overlap() -> None:
    eng120 = _offline_engine(rules={"S120-010"})
    eng103 = _offline_engine(rules={"S103-019"})

    # 1. Known shared_bytes < part_bytes (48 KiB < 64 KiB on SM120; 64 KiB < 128 KiB on SM103a) -> CLEAN!
    smem_48k = """
.entry smem_48k_sm120
    .shared smem[49152]
    [B------:R-:W-:Y:S04] LDGSTS.E.128 [R2+0x0], [R4.64] ;
    [B------:R-:W-:Y:S04] STS.128 [R3+0x4000], R8 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng120.audit_sass(smem_48k, arch="sm_120").findings == []
    assert eng103.audit_sass(smem_48k, arch="sm_103a").findings == []

    smem_64k_b300 = smem_48k.replace("49152", "65536")
    # 64 KiB == part_bytes on SM120 (not < 65536) -> fires; 64 KiB < 128 KiB on SM103a -> CLEAN!
    assert len(eng120.audit_sass(smem_64k_b300, arch="sm_120").findings) == 1
    assert eng103.audit_sass(smem_64k_b300, arch="sm_103a").findings == []

    smem_192k = smem_48k.replace("49152", "196608")
    assert len(eng103.audit_sass(smem_192k, arch="sm_103a").findings) == 1

    # 2. Prologue LDGSTS and epilogue STS separated by BAR.SYNC across loop epochs -> CLEAN!
    pro_epi_sep = """
.entry pro_epi_bar_separated
    .shared smem[196608]
    [B------:R-:W-:Y:S04] @P0 BRA L_skip_pro ;
    [B------:R-:W-:Y:S04] LDGSTS.E.128 [R2+0x0], [R4.64] ;
L_skip_pro:
    [B------:R-:W-:Y:S04] BAR.SYNC 0x0 ;
L_loop:
    [B------:R-:W-:Y:S04] FFMA R8, R8, R9, R10 ;
    [B------:R-:W-:Y:S04] @P1 BRA L_loop ;
    [B------:R-:W-:Y:S04] BAR.SYNC 0x0 ;
    [B------:R-:W-:Y:S04] @P2 BRA L_done ;
    [B------:R-:W-:Y:S04] STS.128 [R3+0x4000], R8 ;
L_done:
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng120.audit_sass(pro_epi_sep, arch="sm_120").findings == []
    assert eng103.audit_sass(pro_epi_sep, arch="sm_103a").findings == []

    # 3. Inside a loop with full BAR.SYNC before AND after STS -> CLEAN!
    sync_loop = """
.entry sync_loop_no_overlap
    .shared smem[196608]
L_k:
    [B------:R-:W-:Y:S04] LDGSTS.E.128 [R2+0x0], [R4.64] ;
    [B------:R-:W-:Y:S04] BAR.SYNC 0x0 ;
    [B------:R-:W-:Y:S04] STS.128 [R3+0x4000], R8 ;
    [B------:R-:W-:Y:S04] BAR.SYNC 0x0 ;
    [B------:R-:W-:Y:S04] @P0 BRA L_k ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng120.audit_sass(sync_loop, arch="sm_120").findings == []
    assert eng103.audit_sass(sync_loop, arch="sm_103a").findings == []

    # 4. Same-epoch overlap inside warp-specialized disjoint producer/consumer loops -> STILL CAUGHT!
    ws_overlap = """
.entry ws_concurrent_loops
    .shared smem[196608]
    [B------:R-:W-:Y:S04] BAR.SYNC 0x0 ;
    [B------:R-:W-:Y:S04] @P0 BRA L_prod ;
L_cons:
    [B------:R-:W-:Y:S04] STS.128 [R3+0x4000], R8 ;
    [B------:R-:W-:Y:S04] @P1 BRA L_cons ;
    [B------:R-:W-:Y:S04] BRA L_exit ;
L_prod:
    [B------:R-:W-:Y:S04] UTMALDG.2D [R2+0x0], desc[UR4] ;
    [B------:R-:W-:Y:S04] @P2 BRA L_prod ;
L_exit:
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert len(eng120.audit_sass(ws_overlap, arch="sm_120").findings) == 1
    assert len(eng103.audit_sass(ws_overlap, arch="sm_103a").findings) == 1


def test_rt3a_11_cubit_bridge_table_dir_walk_and_cli_minus_t(tmp_path, monkeypatch) -> None:
    import subprocess
    from sasskit.backend.cubit_bridge import _candidate_table_dirs, _resolve_table_path

    # Build fake cubit/target/release/cubit + cubit/tables/sm120.json.gz layout
    cubit_root = tmp_path / "custom_ws" / "cubit"
    bin_dir = cubit_root / "target" / "release"
    tables_dir = cubit_root / "tables"
    bin_dir.mkdir(parents=True)
    tables_dir.mkdir(parents=True)
    fake_bin = bin_dir / "cubit"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    gz_table = tables_dir / "sm120.json.gz"
    gz_table.write_bytes(b"")

    monkeypatch.delenv("CUBIT_TABLES_DIR", raising=False)
    monkeypatch.delenv("CUBIT_TABLE", raising=False)
    monkeypatch.setattr("sasskit.backend.cubit_bridge.shutil.which", lambda name: str(fake_bin))

    # 1. _candidate_table_dirs walks up to 4 parents from cubit_bin and finds cubit/tables/
    cands = _candidate_table_dirs(module=None)
    assert tables_dir in cands

    # 2. _resolve_table_path finds sm120.json.gz, and prefers plain sm120.json if present
    assert _resolve_table_path("sm_120", module=None, cli_bin=fake_bin) == gz_table
    plain_table = tables_dir / "sm120.json"
    plain_table.write_text("{}", encoding="utf-8")
    assert _resolve_table_path("sm_120", module=None, cli_bin=fake_bin) == plain_table

    # 3. _cli_disassemble_frozen passes -t <resolved_table_path> instead of CUBIT_TABLE="sm120"
    captured: dict[str, object] = {}

    def fake_run(cmd, *, capture_output, text, env, check):
        captured["cmd"] = list(cmd)
        captured["env"] = dict(env)
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=".entry k_cli\n    [B------:R-:W-:-:S05] EXIT ;\n.endentry\n",
            stderr="",
        )

    monkeypatch.setenv("CUBIT_TABLE", "sm120")
    monkeypatch.setattr("sasskit.backend.cubit_bridge.subprocess.run", fake_run)
    bridge = _offline_bridge()
    out = bridge._cli_disassemble_frozen(
        str(fake_bin),
        b"\x7fELF",
        "sm_120",
        kernel=None,
        allow_arch_mismatch=False,
    )
    assert "k_cli" in out
    cmd_list = captured["cmd"]
    assert isinstance(cmd_list, list)
    assert "-t" in cmd_list
    assert cmd_list[cmd_list.index("-t") + 1] == str(plain_table)
    assert "CUBIT_TABLE" not in captured["env"]  # type: ignore[operator]


def test_rt3a_12_cli_load_sass_or_cubin_substring_kernel_match(tmp_path, monkeypatch) -> None:
    from sasskit.cli import _load_sass_or_cubin

    fake_cubin = tmp_path / "multi_kernel.cubin"
    fake_cubin.write_bytes(b"\x7fELF_FAKE_CUBIN")

    seen_kernel_args: list[str | None] = []
    kmap_all = {
        "_Z25flash_mqa_32x128_extendedv": ".entry _Z25flash_mqa_32x128_extendedv\n    [B------:R-:W-:-:S05] EXIT ;\n.endentry\n",
        "_Z16flash_mqa_32x128v": ".entry _Z16flash_mqa_32x128v\n    [B------:R-:W-:-:S05] EXIT ;\n.endentry\n",
        "mqa_32x128_exact": ".entry mqa_32x128_exact\n    [B------:R-:W-:-:S05] EXIT ;\n.endentry\n",
    }

    class FakeBridge:
        def disassemble_frozen(self, cubin_bytes: bytes, *, kernel: str | None = None, arch: str | None = None) -> dict[str, str]:
            seen_kernel_args.append(kernel)
            if kernel is not None:
                return {kernel: kmap_all[kernel]} if kernel in kmap_all else {}
            return dict(kmap_all)

    monkeypatch.setattr("sasskit.cli._select_cubin", lambda path, arch: (b"\x7fELF_FAKE_CUBIN", "sm_120"))

    # 1. Substring match disassembles all kernels (kernel=None) and picks shortest matching symbol
    sass_sub, raw_b, arch_out, sel_name = _load_sass_or_cubin(
        fake_cubin,
        arch="sm_120",
        kernel="mqa_32x128",
        bridge=FakeBridge(),  # type: ignore[arg-type]
    )
    assert seen_kernel_args[-1] is None
    assert sel_name == "mqa_32x128_exact"  # shortest match (len 16 < 19 < 28)
    assert raw_b == b"\x7fELF_FAKE_CUBIN" and arch_out == "sm_120" and "mqa_32x128_exact" in sass_sub

    # 2. Exact match always wins over shorter/other matches
    _, _, _, sel_exact = _load_sass_or_cubin(
        fake_cubin,
        arch="sm_120",
        kernel="_Z25flash_mqa_32x128_extendedv",
        bridge=FakeBridge(),  # type: ignore[arg-type]
    )
    assert sel_exact == "_Z25flash_mqa_32x128_extendedv"

    # 3. Missing substring raises ValueError listing available kernels
    with pytest.raises(ValueError, match="not found"):
        _load_sass_or_cubin(
            fake_cubin,
            arch="sm_120",
            kernel="nonexistent_sym",
            bridge=FakeBridge(),  # type: ignore[arg-type]
        )


def test_rt3a_13_b300_bra_s04_fail_closed_on_non_b300_arch() -> None:
    p = B300BraS04Pass(bridge=_offline_bridge())
    sass = """
.entry bra_arch_guard
L_top:
    [B------:R-:W-:Y:S04] FFMA R4, R4, R5, R6 ;
    [B------:R-:W-:Y:S01] @P0 BRA L_top ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    for bad_arch in ("auto", "unknown", "sm_120", "sm_120a", "sm_121a"):
        k_bad = parse_frozen_sass(sass, arch=bad_arch)[0]
        assert p.analyze(k_bad) == [], f"b300-bra-s04 must fail closed on arch={bad_arch}"

    for good_arch in ("sm_103a", "sm_100a"):
        k_good = parse_frozen_sass(sass, arch=good_arch)[0]
        assert len(p.analyze(k_good)) == 1


# ===========================================================================
# 7. Swarm-7A Live SM120 P0 Remediation: WARPSYNC.COLLECTIVE Target Relocation
# ===========================================================================


def test_swarm7a_warpsync_collective_relocation_and_fail_closed_in_l2_policy() -> None:
    p = L2PolicyPass(mode="evict-first", bridge=_offline_bridge())

    # 1. Raw numeric WARPSYNC.COLLECTIVE targets relocate by +0x20 when 2 prologue UMOVs inserted
    sass_num = """.entry ws_l2_num
    .regcount 96
    [B------:R-:W-:Y:S01] MOV R81, 0xffffffff ;
    [B------:R-:W0:Y:S04] LDG.E.128 R12, desc[UR4][R2.64] ;
    [B0-----:R-:W-:-:S05] WARPSYNC.COLLECTIVE R81, 0x50 ;
    [B------:R-:W1:Y:S02] SHFL.IDX P5, R53, R66, R67, R80 ;
    [B-1----:R-:W-:-:S05] ENDCOLLECTIVE ;
    [B------:R-:W-:Y:S01] MOV R66, R57 ;
    [B------:R-:W-:-:S05] WARPSYNC.ALL.COLLECTIVE 0x80 ;
    [B------:R-:W-:-:S05] ENDCOLLECTIVE ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    k_num = parse_frozen_sass(sass_num, arch="sm_120")[0]
    sites = p.analyze(k_num)
    assert len(sites) == 1
    res = p.apply(k_num, sites)
    assert res.applied is True
    assert "0x12f00000" in res.sass_text
    assert "WARPSYNC.COLLECTIVE R81, 0x70 ;" in res.sass_text
    assert "WARPSYNC.ALL.COLLECTIVE 0xa0 ;" in res.sass_text
    assert "WARPSYNC.COLLECTIVE R81, 0x50 ;" not in res.sass_text

    # 2. Symbolic WARPSYNC.COLLECTIVE labels stay symbolic and auto-relocate cleanly
    sass_sym = """.entry ws_l2_sym
    .regcount 96
    [B------:R-:W-:Y:S01] MOV R81, 0xffffffff ;
    [B------:R-:W0:Y:S04] LDG.E.128 R12, desc[UR4][R2.64] ;
    [B0-----:R-:W-:-:S05] WARPSYNC.COLLECTIVE R81, L_after ;
    [B------:R-:W1:Y:S02] SHFL.IDX P5, R53, R66, R67, R80 ;
    [B-1----:R-:W-:-:S05] ENDCOLLECTIVE ;
L_after:  [B------:R-:W-:Y:S01] MOV R66, R57 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    k_sym = parse_frozen_sass(sass_sym, arch="sm_120")[0]
    res_sym = p.apply(k_sym, p.analyze(k_sym))
    assert res_sym.applied is True
    assert "WARPSYNC.COLLECTIVE R81, L_after ;" in res_sym.sass_text
    k_sym_out = parse_frozen_sass(res_sym.sass_text, arch="sm_120")[0]
    assert k_sym_out.labels["L_after"] == k_sym.labels["L_after"] + 2

    # 3. Unresolvable / misaligned / signed WARPSYNC.COLLECTIVE targets fail closed (unless 2 NOPs scavenged)
    for bad_tgt in ("L_missing", "0x54", "-0x10"):
        bad_sass = sass_num.replace("0x50", bad_tgt)
        k_bad = parse_frozen_sass(bad_sass, arch="sm_120")[0]
        assert p.analyze(k_bad) == [], f"must fail closed for unresolvable target {bad_tgt}"

    # 4. With 2 scavengeable prologue NOPs (0 offset shift), even unresolved target is untouched & safe
    sass_scav = (
        sass_num.replace("0x50", "L_missing")
        .replace("0x80", "0xa0")
        .replace(
            "    [B------:R-:W-:Y:S01] MOV R81",
            "    [B------:R-:W-:Y:S01] NOP ;\n    [B------:R-:W-:Y:S01] NOP ;\n    [B------:R-:W-:Y:S01] MOV R81",
        )
    )
    k_scav = parse_frozen_sass(sass_scav, arch="sm_120")[0]
    res_scav = p.apply(k_scav, p.analyze(k_scav))
    assert res_scav.applied is True
    assert "NOP scavenging" in res_scav.detail


def test_swarm7a_warpsync_collective_relocation_and_fail_closed_in_pc128_loop_align() -> None:
    p = Pc128LoopAlignPass(bridge=_offline_bridge())

    # Loop header at PC 0x70 (+1 pre-header NOP = +0x10 B):
    # - pre-header WARPSYNC.COLLECTIVE at 0x00 targeting 0x30 (< 0x70) stays 0x30
    # - inside-loop WARPSYNC.COLLECTIVE at 0x80 targeting 0xb0 (>= 0x70) relocates to 0xc0
    lines = [
        ".entry ws_pc128_num",
        "    [B------:R-:W-:-:S05] WARPSYNC.COLLECTIVE R81, 0x30 ;",  # 0x00
        "    [B------:R-:W0:Y:S02] SHFL.IDX P5, R53, R66, R67, R80 ;",  # 0x10
        "    [B0-----:R-:W-:-:S05] ENDCOLLECTIVE ;",  # 0x20
        "    [B------:R-:W-:Y:S04] MOV R2, 0x1 ;",  # 0x30
        "    [B------:R-:W-:Y:S04] MOV R3, 0x1 ;",  # 0x40
        "    [B------:R-:W-:Y:S04] MOV R4, 0x1 ;",  # 0x50
        "    [B------:R-:W-:Y:S04] MOV R5, 0x1 ;",  # 0x60
        "L_hdr:",  # 0x70 -> crossing! +1 NOP -> 0x80
        "    [B------:R-:W-:Y:S01] FFMA R4, R4, R5, R6 ;",  # 0x70 -> 0x80
        "    [B------:R-:W-:Y:S01] WARPSYNC.COLLECTIVE R81, 0xb0 ;",  # 0x80 -> 0x90 (target 0xb0 -> 0xc0)
        "    [B------:R-:W0:Y:S01] SHFL.IDX P5, R53, R66, R67, R80 ;",  # 0x90 -> 0xa0
        "    [B0-----:R-:W-:Y:S01] ENDCOLLECTIVE ;",  # 0xa0 -> 0xb0
        "    [B------:R-:W-:Y:S01] FFMA R4, R4, R5, R6 ;",  # 0xb0 -> 0xc0
        "    [B------:R-:W-:-:S05] @P0 BRA L_hdr ;",  # 0xc0 -> 0xd0
        "    [B------:R-:W-:-:S05] EXIT ;",  # 0xd0 -> 0xe0
        ".endentry",
    ]
    k = parse_frozen_sass("\n".join(lines) + "\n", arch="sm_120")[0]
    sites = p.analyze(k)
    assert len(sites) == 1 and sites[0].metadata["action"] == "pad_nop"
    res = p.apply(k, sites)
    assert res.applied is True
    assert "WARPSYNC.COLLECTIVE R81, 0x30 ;" in res.sass_text
    assert "WARPSYNC.COLLECTIVE R81, 0xc0 ;" in res.sass_text
    assert "WARPSYNC.COLLECTIVE R81, 0xb0 ;" not in res.sass_text

    # Unresolvable / misaligned / signed WARPSYNC.COLLECTIVE fails closed to advisory mode
    for bad_tgt in ("L_missing", "0xb4", "-0x10"):
        k_bad = parse_frozen_sass(
            ("\n".join(lines) + "\n").replace("0xb0", bad_tgt),
            arch="sm_120",
        )[0]
        sb = p.analyze(k_bad)
        assert len(sb) == 1
        assert sb[0].metadata["action"] == "advisory"
        assert sb[0].metadata["reason"] == "unadjustable_branch_or_nop"


def test_swarm7a_warpsync_collective_relocation_and_fail_closed_in_b300_stsm_x2_split() -> None:
    from sasskit.rewrite.b300_stsm_x2_split import _has_numeric_branch_target

    p = B300StsmX2SplitPass(bridge=_offline_bridge())

    # Build a 16-store STS.128 burst with:
    # - a pre-burst WARPSYNC.COLLECTIVE at 0x00 targeting 0x30 (before burst -> stays 0x30)
    # - a post-burst WARPSYNC.COLLECTIVE targeting old PC right after its ENDCOLLECTIVE (+0x100 B shift!)
    lines = [".entry ws_b300_split", "    .regcount 64"]
    lines.append("    [B------:R-:W-:-:S05] WARPSYNC.COLLECTIVE R81, 0x30 ;")   # idx 0 (0x00)
    lines.append("    [B------:R-:W0:Y:S02] SHFL.IDX P5, R53, R66, R67, R80 ;")  # idx 1 (0x10)
    lines.append("    [B0-----:R-:W-:-:S05] ENDCOLLECTIVE ;")                     # idx 2 (0x20)
    for r in (2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19):
        lines.append(f"    [B------:R-:W-:Y:S01] MOV R{r}, 0x1 ;")
    # 3 + 17 = 20 insns so far (burst starts at idx 20 = 0x140, 16 stores -> idx 20..35 = 0x140..0x230)
    for i in range(16):
        reg = 4 + (i % 4) * 4
        off_str = f"[R2+0x{i * 16:x}]" if i > 0 else "[R2]"
        lines.append(f"    [B------:R0:W-:Y:S04] STS.128 {off_str}, R{reg} ;")
    # Post-burst WARPSYNC.COLLECTIVE at idx 36 (0x240), SHFL at 0x250, ENDCOLLECTIVE at 0x260, EXIT at 0x270
    lines.append("    [B------:R-:W-:-:S05] WARPSYNC.COLLECTIVE R81, 0x270 ;")  # idx 36 (0x240)
    lines.append("    [B------:R-:W1:Y:S02] SHFL.IDX P5, R53, R66, R67, R80 ;")
    lines.append("    [B-1----:R-:W-:-:S05] ENDCOLLECTIVE ;")
    lines.append("    [B0-----:R-:W-:-:S05] EXIT ;")  # idx 39 (0x270 -> shifts +16*16 = +0x100 -> 0x370!)
    lines.append(".endentry")
    sass = "\n".join(lines) + "\n"

    k = parse_frozen_sass(sass, arch="sm_103a")[0]
    assert _has_numeric_branch_target(k) is True
    sites = p.analyze(k)
    assert len(sites) == 16
    res = p.apply(k, sites)
    assert res.applied is True
    assert "WARPSYNC.COLLECTIVE R81, 0x30 ;" in res.sass_text
    assert "WARPSYNC.COLLECTIVE R81, 0x370 ;" in res.sass_text
    assert "WARPSYNC.COLLECTIVE R81, 0x270 ;" not in res.sass_text

    # Unresolvable / misaligned / signed WARPSYNC.COLLECTIVE fails closed
    for bad_tgt in ("L_missing", "0x274", "-0x10"):
        k_bad = parse_frozen_sass(sass.replace("0x270", bad_tgt), arch="sm_103a")[0]
        assert p.analyze(k_bad) == [], f"must fail closed for unresolvable target {bad_tgt}"


def test_swarm7a_length_changed_legality_rejects_warpsync_collective_target_errors() -> None:
    from sasskit.rewrite.pipeline import _validate_length_changed_legality

    base_rep = {
        "scoreboard": {"findings": []},
        "flow": {"findings": []},
        "store_paths": {"findings": []},
        "reuse": {"findings": [], "flags_rewritten": 0, "without_yield": 0, "undecoded": 0},
        "dep": {"findings": []},
    }
    bad_rep = {
        **base_rep,
        "warpsync_collective_targets": [
            {
                "severity": "error",
                "at": 10,
                "reason": "warpsync_collective_target_before_endcollective",
            }
        ],
    }
    ok, reason = _validate_length_changed_legality(base_rep, bad_rep)
    assert ok is False
    assert "warpsync_collective_targets" in reason



