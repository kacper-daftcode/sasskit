"""Comprehensive unit tests for RD9 Wave 5 Blackwell silicon laws in `sasskit`.

Covers every certified RD9 P0/P1 rule, fail-closed Gate-1 enforcer, and portfolio fix
with positive triggers, boundary cliffs, and clean negative controls across `sm_120` & `sm_103a`:
1. Registry & TOML law sanity (`COM-017`, `COM-018`, `S103-013`, 38-rule engine).
2. Gate-1 P0 soundness omission closed (`COM-006:opex_stall_yield` for `[Y=1, S12..S15]`):
   - Verified `"critical"` in `COM-006` and counted in `count_rd8_p0_soundness_violations`,
   - Fail-closed rejection in `CertificationFunnel` and atomic rollback in `RewritePipeline`.
3. P0 `S103-013` (`rule_s103_013_tcgen05_ur_up_latency`):
   - All 5 RedTeam-V B300 `sm_103a` `tcgen05` (`UTCQMMA`/`UTCHMMA`/`UTCOMMA` + `.SP`) tiers:
     - `UMOV -> tmem`: `1c`
     - `UMOV -> gdesc` (`{k, k+1}` lo & hi): `2c` (`S01:-` or `S02:Y`; `S01:Y` fails)
     - `UIADD3/ULOP3/ULEA -> gdesc` (`{k, k+1}` lo & hi) + 7-op block-scale `tmem`: `8c`
     - `UISETP -> acc (UPx)`: `9c`
     - `UISETP -> @UPx / @!UPx guard`: `10c`
   - Strict `Y=0` enforcement at `>= 12c` (`S12..S15` with `Y=1` fail; `S12:-` passes),
   - Fail-closed Gate-1 rejection in `CertificationFunnel` and atomic rollback in `RewritePipeline`.
4. P1 `COM-017` (`rule_com_017_pdl_preexit_redundant_fence`):
   - Flags redundant `MEMBAR.{SC,ALL}.GPU`/`ERRBAR`/`CGAERRBAR`/`CCTL.IVALL` before
     `PREEXIT` / `GRIDDEPCONTROL.PREEXIT`, with clean negatives for release fences
     before `STG`/`ATOMG`, non-PDL kernels, `.CTA`/`.SYS` fences, and clean PDL exit.
5. P1 `COM-018` (`rule_com_018_non_ftz_ex2_wrapper`):
   - Flags 4-instruction non-FTZ `ex2.approx.f32` wrapper (`FSETP(-126)` + `@!P FMUL(0.5)`
     + `MUFU.EX2` + `@!P FMUL(y,y)`), including interleaved unrolled FlashAttention softmax,
     hex float literals, and `LT` predicate polarity (`high` on `sm_103a`, `medium` on `sm_120`).
6. Portfolio fix (`sm103a_wide_tensor_auto`):
   - Removes conflicting `"flag_rule": "1"` alongside `"tensor_yield": "auto"`, verifies
     zero conflicts across all SM120 & SM103a entries, and validates live `cubit` assembly.
"""

from __future__ import annotations

import pytest

from sasskit.audit.engine import AuditEngine, load_laws
from sasskit.audit.rules_common import (
    COMMON_RULES,
    count_rd8_p0_soundness_violations,
    diff_rd8_p0_soundness,
)
from sasskit.audit.rules_sm103a import SM103A_RULES
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.ir.model import parse_frozen_sass
from sasskit.tune.portfolio import build_portfolio


def _offline_engine(*, rules: set[str] | None = None) -> AuditEngine:
    bridge = CubitBridge(module=None, allow_cli_fallback=False)
    bridge._explicit_module = True
    bridge._mod = None
    return AuditEngine(bridge=bridge, enabled_rules=rules)


# ===========================================================================
# 1. Registry Sanity & TOML Law Thresholds
# ===========================================================================


def test_rd9_rules_registered_and_toml_laws_loaded() -> None:
    common_ids = {rid for rid, _ in COMMON_RULES}
    sm103_ids = {rid for rid, _ in SM103A_RULES}
    assert {"COM-017", "COM-018"} <= common_ids
    assert "S103-013" in sm103_ids

    l103 = load_laws("sm_103a")
    assert l103["common"]["pdl_preexit_fence_window"] == 8
    assert l103["common"]["non_ftz_ex2_wrapper_window"] == 48
    assert l103["s103_013"]["umov_to_tmem_floor"] == 1
    assert l103["s103_013"]["umov_to_gdesc_floor"] == 2
    assert l103["s103_013"]["udp_alu_to_gdesc_floor"] == 8
    assert l103["s103_013"]["uisetp_to_acc_floor"] == 9
    assert l103["s103_013"]["uisetp_to_guard_floor"] == 10
    assert l103["s103_013"]["y0_required_stall_min"] == 12

    l120 = load_laws("sm_120")
    assert l120["common"]["pdl_preexit_fence_window"] == 8
    assert l120["common"]["non_ftz_ex2_wrapper_window"] == 48


# ===========================================================================
# 2. P0 Gate-1 Soundness Omission Closed: COM-006 opex_stall_yield ([Y=1, S12..S15])
# ===========================================================================


@pytest.mark.parametrize("stall", [12, 13, 14, 15])
@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_006_opex_stall_yield_critical_and_counted_in_gate1(stall: int, arch: str) -> None:
    eng = _offline_engine(rules={"COM-006"})
    bad = f"""
.entry opex_y1_s{stall}
    [B------:R-:W-:Y:S{stall:02d}] IADD3 R4, PT, PT, R4, 0x1, RZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = eng.audit_sass(bad, arch=arch)
    hits = [f for f in rep.findings if f.metadata.get("trap") == "opex_stall_yield"]
    assert len(hits) == 1
    assert hits[0].rule_id == "COM-006"
    assert hits[0].severity == "critical"

    k = parse_frozen_sass(bad, arch=arch)[0]
    counts = count_rd8_p0_soundness_violations(k, arch)
    assert counts.get("COM-006:opex_stall_yield") == 1

    # Y=0 at S12..S15 and Y=1 at S11 are clean
    clean = f"""
.entry opex_clean_s{stall}
    [B------:R-:W-:-:S{stall:02d}] IADD3 R4, PT, PT, R4, 0x1, RZ ;
    [B------:R-:W-:Y:S11] IADD3 R5, PT, PT, R5, 0x1, RZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean, arch=arch).findings == []
    k_clean = parse_frozen_sass(clean, arch=arch)[0]
    assert count_rd8_p0_soundness_violations(k_clean, arch).get("COM-006:opex_stall_yield", 0) == 0


@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_gate1_funnel_and_pipeline_reject_opex_stall_yield(arch: str) -> None:
    from sasskit.certify.funnel import CertificationFunnel
    from sasskit.rewrite.pipeline import RewritePipeline, RewriteResult, Site

    bridge = CubitBridge()
    if not bridge.has_v2_api:
        pytest.skip("Requires live cubit v2 API")

    clean_seed = """.entry rd9_opex_gate1
    .reg R0-R7
    .regcount 32
    [B------:R-:W-:-:S12] IADD3 R4, PT, PT, R4, 0x1, RZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    seed_cubin, _ = bridge.asm_standalone(clean_seed, arch=arch)
    funnel = CertificationFunnel(bridge, seed_cubin, clean_seed, "rd9_opex_gate1", arch)

    # Introducing [Y=1, S12] or [Y=1, S14] MUST be rejected fail-closed!
    # On sm_103a, cubit assembles [Y=1, S12..S15] at Gate 0 so Gate 1 COM-006:opex_stall_yield is
    # the binding fail-closed blocker; on sm_120, cubit rejects at Gate 0 AND direct gate1_legality
    # ALSO rejects fail-closed via COM-006:opex_stall_yield (defense-in-depth).
    for bad_stall in (12, 14):
        bad_cand = clean_seed.replace(
            "[B------:R-:W-:-:S12] IADD3",
            f"[B------:R-:W-:Y:S{bad_stall:02d}] IADD3",
        )
        cert, _ = funnel.evaluate_cpu_gates(
            bad_cand, candidate_id=f"bad_opex_s{bad_stall}", standalone=True
        )
        assert cert.accepted is False
        if arch == "sm_103a":
            g1 = next(g for g in cert.gates if g.gate == "gate1_legality")
            assert g1.ok is False
            assert "COM-006:opex_stall_yield" in g1.detail
        else:
            assert any(not g.ok for g in cert.gates)
            g1_direct = funnel.gate1_legality(bad_cand, None)
            assert g1_direct.ok is False
            assert "COM-006:opex_stall_yield" in g1_direct.detail

    # RewritePipeline atomically rolls back a faulty pass introducing [Y=1, S13]
    class _FaultyOpexPass:
        name = "faulty-rd9-opex-s13-y1"
        supported_archs = frozenset({"sm_120", "sm_103a"})

        def analyze(self, kernel, plan=None):
            return [Site(insn_idx=0, end_idx=1, detail="set S13:Y")]

        def apply(self, kernel, sites):
            return RewriteResult(
                pass_name=self.name,
                applied=True,
                sites_found=1,
                sites_applied=1,
                sass_text=kernel.raw_text.replace(
                    "[B------:R-:W-:-:S12] IADD3",
                    "[B------:R-:W-:Y:S13] IADD3",
                ),
                detail="Injected [Y=1, S13] OPEX trap",
            )

    pipe = RewritePipeline(bridge=bridge)
    pres = pipe.run(clean_seed, [_FaultyOpexPass()], arch=arch, verify=True)
    assert pres.final_sass == clean_seed
    assert pres.pass_results[0].applied is False
    assert pres.pass_results[0].rolled_back is True
    assert "OPEX" in pres.pass_results[0].rollback_reason or "COM-006:opex_stall_yield" in pres.pass_results[0].rollback_reason


# ===========================================================================
# 3. P0 S103-013: B300 tcgen05 5-Tier UR/UP Latency Floor + Strict Y=0 at S>=12
# ===========================================================================


def test_s103_013_tier1_umov_to_tmem_1c() -> None:
    eng = _offline_engine(rules={"S103-013"})

    # S01:Y and S01:- PASS for UMOV -> tmem (1c floor)
    for ctrl in ("[B------:R-:W-:Y:S01]", "[B------:R-:W-:-:S01]", "[B------:R-:W-:-:S12]"):
        ok_sass = f"""
.entry t1_ok
    {ctrl} UMOV UR8, 0x0 ;
    [B------:R0:W-:Y:S01] UTCQMMA gdesc[UR4], gdesc[UR6], tmem[UR8], tmem[UR14], idesc[UR15], UPT ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
        assert eng.audit_sass(ok_sass, arch="sm_103a").findings == []

    # S00 FAILS (< 1c) and S12:Y FAILS (strict Y=0 at >= 12c)
    for bad_ctrl in ("[B------:R-:W-:Y:S00]", "[B------:R-:W-:Y:S12]"):
        bad_sass = f"""
.entry t1_bad
    {bad_ctrl} UMOV UR8, 0x0 ;
    [B------:R0:W-:Y:S01] UTCQMMA gdesc[UR4], gdesc[UR6], tmem[UR8], tmem[UR14], idesc[UR15], UPT ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
        rep = eng.audit_sass(bad_sass, arch="sm_103a")
        assert len(rep.findings) == 1
        assert rep.findings[0].rule_id == "S103-013"
        assert rep.findings[0].severity == "critical"
        assert rep.findings[0].metadata["hazards"][0]["tier"] == "umov_to_tmem"


@pytest.mark.parametrize("ur_reg", ["UR4", "UR5"])  # lo=UR4 and hi=UR5 (k+1 expansion of gdesc[UR4]!)
@pytest.mark.parametrize(
    "utc_op",
    [
        "UTCQMMA",
        "UTCHMMA",
        "UTCOMMA.4X",
        "UTCQMMA.SP",
        "UTCHMMA.SP",
        "UTCOMMA.SP",
    ],
)
def test_s103_013_tier2_umov_to_gdesc_2c_and_k_plus_1_expansion(ur_reg: str, utc_op: str) -> None:
    eng = _offline_engine(rules={"S103-013"})

    # [Y=1, S01] FAILS 444/444 on BOTH lo (UR4) and hi (UR5 = k+1) of gdesc[UR4]!
    bad_s01_y1 = f"""
.entry t2_bad_s01_y1
    [B------:R-:W-:Y:S01] UMOV {ur_reg}, 0x1000 ;
    [B------:R0:W-:Y:S01] {utc_op} gdesc[UR4], gdesc[UR6], tmem[UR8], tmem[UR14], idesc[UR15], UPT ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_bad = eng.audit_sass(bad_s01_y1, arch="sm_103a")
    assert len(rep_bad.findings) == 1
    assert rep_bad.findings[0].severity == "critical"
    h = rep_bad.findings[0].metadata["hazards"][0]
    assert h["tier"] == "umov_to_gdesc"
    assert h["reg"] == ur_reg
    assert h["required_cycles"] == 2

    # [Y=1, S12] and [Y=1, S13] collapse to <= 1c -> CRITICAL!
    bad_s12_y1 = bad_s01_y1.replace("[B------:R-:W-:Y:S01]", "[B------:R-:W-:Y:S12]")
    rep_y12 = eng.audit_sass(bad_s12_y1, arch="sm_103a")
    assert len(rep_y12.findings) == 1
    assert rep_y12.findings[0].metadata["hazards"][0]["y1_stall_ge12"] is True

    # S01:- (Y=0) and S02:Y (2c) and S12:- PASS cleanly!
    for ok_ctrl in ("[B------:R-:W-:-:S01]", "[B------:R-:W-:Y:S02]", "[B------:R-:W-:-:S12]"):
        ok_sass = bad_s01_y1.replace("[B------:R-:W-:Y:S01]", ok_ctrl)
        assert eng.audit_sass(ok_sass, arch="sm_103a").findings == []


@pytest.mark.parametrize(
    "prod_line,reg_name",
    [
        ("UIADD3 UR4, UPT, UPT, UR4, 0x10, URZ ;", "UR4"),
        ("UIADD3 UR5, UPT, UPT, UR5, 0x10, URZ ;", "UR5"),  # k+1 high word of gdesc[UR4]
        ("ULOP3.LUT UR4, UR4, 0xff, URZ, 0xc0, !UPT ;", "UR4"),
        ("ULOP3.LUT UPT, UR5, UR5, 0xff, URZ, 0xc0, !UPT ;", "UR5"),
        ("ULEA UR4, UR4, UR10, 0x2 ;", "UR4"),
        ("ULEA UR5, UR5, UR10, 0x2 ;", "UR5"),
    ],
)
def test_s103_013_tier3_udp_alu_to_gdesc_8c(prod_line: str, reg_name: str) -> None:
    eng = _offline_engine(rules={"S103-013"})

    # 7c (S07:- and S07:Y) FAIL; 14c with Y=1 FAILS!
    for bad_ctrl in ("[B------:R-:W-:-:S07]", "[B------:R-:W-:Y:S07]", "[B------:R-:W-:Y:S14]"):
        bad = f"""
.entry t3_bad
    {bad_ctrl} {prod_line}
    [B------:R0:W-:Y:S01] UTCHMMA gdesc[UR4], gdesc[UR6], tmem[UR8], tmem[UR14], idesc[UR15], UPT ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
        rep = eng.audit_sass(bad, arch="sm_103a")
        assert len(rep.findings) == 1
        assert rep.findings[0].severity == "critical"
        h = rep.findings[0].metadata["hazards"][0]
        assert h["tier"] == "udp_alu_to_gdesc"
        assert h["reg"] == reg_name
        assert h["required_cycles"] == 8

    # 8c (S08:- and S08:Y) and 12c with Y=0 (S12:-) PASS!
    for ok_ctrl in ("[B------:R-:W-:-:S08]", "[B------:R-:W-:Y:S08]", "[B------:R-:W-:-:S12]"):
        ok = f"""
.entry t3_ok
    {ok_ctrl} {prod_line}
    [B------:R0:W-:Y:S01] UTCHMMA gdesc[UR4], gdesc[UR6], tmem[UR8], tmem[UR14], idesc[UR15], UPT ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
        assert eng.audit_sass(ok, arch="sm_103a").findings == []

    # Block-scaled 7-operand UTCOMMA.4X expands tmem[UR14] at op_idx=5 to {UR14, UR15}!
    bad_fp4_scale = """
.entry t3_fp4_scale_hi
    [B------:R-:W-:-:S07] UIADD3 UR15, UPT, UPT, UR8, 0xa0, URZ ;
    [B------:R0:W-:Y:S01] UTCOMMA.4X gdesc[UR4], gdesc[UR6], tmem[UR8], tmem[UR16], idesc[UR17], tmem[UR14], UPT ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_fp4 = eng.audit_sass(bad_fp4_scale, arch="sm_103a")
    assert len(rep_fp4.findings) == 1
    assert rep_fp4.findings[0].metadata["hazards"][0]["reg"] == "UR15"


def test_s103_013_tier4_uisetp_to_acc_9c_and_tier5_uisetp_to_guard_10c() -> None:
    eng = _offline_engine(rules={"S103-013"})

    # Tier 4: UISETP -> acc (UP0) requires 9c (8c fails, 9c passes, S12:Y/S15:Y fail)
    for bad_ctrl in ("[B------:R-:W-:-:S08]", "[B------:R-:W-:Y:S08]", "[B------:R-:W-:Y:S15]"):
        bad_acc = f"""
.entry t4_bad
    {bad_ctrl} UISETP.EQ.U32.AND UP0, UPT, URZ, URZ, UPT ;
    [B------:R0:W-:Y:S01] UTCQMMA gdesc[UR4], gdesc[UR6], tmem[UR8], tmem[UR14], idesc[UR15], UP0 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
        rep = eng.audit_sass(bad_acc, arch="sm_103a")
        assert len(rep.findings) == 1
        assert rep.findings[0].severity == "critical"
        h = rep.findings[0].metadata["hazards"][0]
        assert h["tier"] == "uisetp_to_acc"
        assert h["reg"] == "UP0"
        assert h["required_cycles"] == 9

    for ok_ctrl in ("[B------:R-:W-:-:S09]", "[B------:R-:W-:Y:S09]", "[B------:R-:W-:-:S12]"):
        ok_acc = f"""
.entry t4_ok
    {ok_ctrl} UISETP.EQ.U32.AND UP0, UPT, URZ, URZ, UPT ;
    [B------:R0:W-:Y:S01] UTCQMMA gdesc[UR4], gdesc[UR6], tmem[UR8], tmem[UR14], idesc[UR15], UP0 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
        assert eng.audit_sass(ok_acc, arch="sm_103a").findings == []

    # Tier 5: UISETP -> @UP0 / @!UP0 guard requires 10c (9c FAILS guard even though 9c passes acc!)
    for guard in ("@UP0", "@!UP0"):
        for bad_ctrl in ("[B------:R-:W-:-:S09]", "[B------:R-:W-:Y:S09]", "[B------:R-:W-:Y:S12]"):
            bad_guard = f"""
.entry t5_bad
    {bad_ctrl} UISETP.EQ.U32.AND UP0, UPT, URZ, URZ, UPT ;
    [B------:R0:W-:Y:S01] {guard} UTCQMMA.SP gdesc[UR4], gdesc[UR6], tmem[UR8], tmem[UR14], idesc[UR15], UPT ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
            rep = eng.audit_sass(bad_guard, arch="sm_103a")
            assert len(rep.findings) == 1
            assert rep.findings[0].severity == "critical"
            h = rep.findings[0].metadata["hazards"][0]
            assert h["tier"] == "uisetp_to_guard"
            assert h["reg"] == "UP0"
            assert h["required_cycles"] == 10

        for ok_ctrl in ("[B------:R-:W-:-:S10]", "[B------:R-:W-:Y:S10]", "[B------:R-:W-:-:S12]"):
            ok_guard = f"""
.entry t5_ok
    {ok_ctrl} UISETP.EQ.U32.AND UP0, UPT, URZ, URZ, UPT ;
    [B------:R0:W-:Y:S01] {guard} UTCQMMA.SP gdesc[UR4], gdesc[UR6], tmem[UR8], tmem[UR14], idesc[UR15], UPT ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
            assert eng.audit_sass(ok_guard, arch="sm_103a").findings == []

    # Multi-instruction path: UISETP [S04:Y] + ELECT [S05:Y] = 9c -> PASSES acc, FAILS @UP0 guard!
    multi_guard_bad = """
.entry t5_multi_bad
    [B------:R-:W-:Y:S04] UISETP.EQ.U32.AND UP0, UPT, URZ, URZ, UPT ;
    [B------:R-:W-:Y:S05] ELECT P0, RZ, PT ;
    [B------:R0:W-:Y:S01] @UP0 UTCHMMA gdesc[UR4], gdesc[UR6], tmem[UR8], tmem[UR14], idesc[UR15], UPT ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_mg = eng.audit_sass(multi_guard_bad, arch="sm_103a")
    assert len(rep_mg.findings) == 1
    assert rep_mg.findings[0].metadata["hazards"][0]["have_cycles"] == 9
    assert rep_mg.findings[0].metadata["hazards"][0]["tier"] == "uisetp_to_guard"

    # Arch scoping: S103-013 must NOT run on sm_120
    assert eng.audit_sass(multi_guard_bad, arch="sm_120").findings == []


def test_gate1_funnel_and_pipeline_reject_s103_013_tcgen05_regressions() -> None:
    from sasskit.certify.funnel import CertificationFunnel
    from sasskit.rewrite.pipeline import RewritePipeline, RewriteResult, Site

    bridge = CubitBridge()
    if not bridge.has_v2_api:
        pytest.skip("Requires live cubit v2 API")

    clean_seed = """.entry rd9_tcgen05_gate1
    .reg R0-R7
    .regcount 32
    [B------:R-:W-:-:S12] UISETP.EQ.U32.AND UP0, UPT, URZ, URZ, UPT ;
    [B------:R-:W-:-:S12] UISETP.EQ.U32.AND UP1, UPT, URZ, URZ, UPT ;
    [B------:R-:W-:-:S12] UIADD3 UR5, UPT, UPT, UR5, 0x10, URZ ;
    [B------:R-:W-:-:S01] UMOV UR7, 0x0 ;
    [B------:R0:W-:Y:S01] @UP0 UTCQMMA gdesc[UR4], gdesc[UR6], tmem[UR8], tmem[UR14], idesc[UR15], UP1 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    # Sanity: clean seed has 0 S103-013 violations
    k_seed = parse_frozen_sass(clean_seed, arch="sm_103a")[0]
    assert count_rd8_p0_soundness_violations(k_seed, "sm_103a") == {}

    seed_cubin, _ = bridge.asm_standalone(clean_seed, arch="sm_103a")
    funnel = CertificationFunnel(bridge, seed_cubin, clean_seed, "rd9_tcgen05_gate1", "sm_103a")

    # 1. Lowering UISETP UP1 (acc) -> 8c total (S07 on UP1, S01 on UR5? Use clean isolated lowering!)
    # Check isolated single-tier regressions where cubit's own dep_latency_sm103a.json does NOT catch them!
    clean_guard_seed = """.entry rd9_guard_gate1
    .reg R0-R7
    .regcount 32
    [B------:R-:W-:-:S10] UISETP.EQ.U32.AND UP0, UPT, URZ, URZ, UPT ;
    [B------:R0:W-:Y:S01] @UP0 UTCQMMA gdesc[UR4], gdesc[UR6], tmem[UR8], tmem[UR14], idesc[UR15], UPT ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    g_cubin, _ = bridge.asm_standalone(clean_guard_seed, arch="sm_103a")
    g_funnel = CertificationFunnel(bridge, g_cubin, clean_guard_seed, "rd9_guard_gate1", "sm_103a")

    # S09:- violates Tier-5 @UP0 10c floor -> rejected fail-closed in Gate 1!
    # With dep_latency_sm103a.json auto-loaded in cubit.legality_report, legality_diff catches
    # the raw UP0 distance 9 < 10 violation first, and S103-013 also catches it as defense-in-depth.
    bad_guard = clean_guard_seed.replace("[B------:R-:W-:-:S10]", "[B------:R-:W-:-:S09]")
    cert_bg, _ = g_funnel.evaluate_cpu_gates(bad_guard, candidate_id="bad_guard_s09", standalone=True)
    assert cert_bg.accepted is False
    g1_bg = next(g for g in cert_bg.gates if g.gate == "gate1_legality")
    assert g1_bg.ok is False and (
        ("legality_diff REJECTED" in g1_bg.detail and "raw UP0" in g1_bg.detail)
        or "S103-013:tcgen05_ur_up_latency" in g1_bg.detail
    )
    assert count_rd8_p0_soundness_violations(parse_frozen_sass(bad_guard, arch="sm_103a")[0], "sm_103a") == {
        "S103-013:tcgen05_ur_up_latency": 1
    }

    # S12:- complies -> passes Gate 1 cleanly!
    ok_guard = clean_guard_seed.replace("[B------:R-:W-:-:S10]", "[B------:R-:W-:-:S12]")
    cert_ok, _ = g_funnel.evaluate_cpu_gates(ok_guard, candidate_id="ok_guard_s12", standalone=True)
    g1_ok = next(g for g in cert_ok.gates if g.gate == "gate1_legality")
    assert g1_ok.ok is True, g1_ok.detail

    # 2. UMOV UR7 -> gdesc[UR6] (k+1 hi word): S01:Y rejected fail-closed in Gate 1!
    bad_umov_hi = clean_seed.replace("[B------:R-:W-:-:S01] UMOV UR7", "[B------:R-:W-:Y:S01] UMOV UR7")
    cert_umov, _ = funnel.evaluate_cpu_gates(bad_umov_hi, candidate_id="bad_umov_hi_s01_y1", standalone=True)
    assert cert_umov.accepted is False
    g1_umov = next(g for g in cert_umov.gates if g.gate == "gate1_legality")
    assert g1_umov.ok is False and "S103-013:tcgen05_ur_up_latency" in g1_umov.detail

    # 3. Direct diff_rd8_p0_soundness check for UIADD3 UR5 (S07) + UISETP UP1 acc (S08)
    bad_acc_k = parse_frozen_sass(
        """
.entry acc_s08
    [B------:R-:W-:-:S08] UISETP.EQ.U32.AND UP1, UPT, URZ, URZ, UPT ;
    [B------:R0:W-:Y:S01] UTCQMMA gdesc[UR4], gdesc[UR6], tmem[UR8], tmem[UR14], idesc[UR15], UP1 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
""",
        arch="sm_103a",
    )[0]
    regs = diff_rd8_p0_soundness({}, count_rd8_p0_soundness_violations(bad_acc_k, "sm_103a"))
    assert regs == ["S103-013:tcgen05_ur_up_latency (0->1)"]

    # 4. RewritePipeline atomically rolls back faulty sm_103a pass introducing @UP0 S09
    class _FaultyS103Pass:
        name = "faulty-s103-013-guard-s09"
        supported_archs = frozenset({"sm_103a"})

        def analyze(self, kernel, plan=None):
            return [Site(insn_idx=0, end_idx=1, detail="lower UISETP S10 -> S09")]

        def apply(self, kernel, sites):
            return RewriteResult(
                pass_name=self.name,
                applied=True,
                sites_found=1,
                sites_applied=1,
                sass_text=kernel.raw_text.replace("[B------:R-:W-:-:S10]", "[B------:R-:W-:-:S09]"),
                detail="Injected S103-013 @UP0 S09 hazard",
            )

    pipe = RewritePipeline(bridge=bridge)
    pres = pipe.run(clean_guard_seed, [_FaultyS103Pass()], arch="sm_103a", verify=True)
    assert pres.final_sass == clean_guard_seed
    assert pres.pass_results[0].applied is False
    assert pres.pass_results[0].rolled_back is True
    assert (
        ("legality_diff" in pres.pass_results[0].rollback_reason and "raw UP0" in pres.pass_results[0].rollback_reason)
        or "S103-013:tcgen05_ur_up_latency" in pres.pass_results[0].rollback_reason
    )

    # 5. RewritePipeline atomically rolls back S103-013 UMOV hi-word Y=1 hazard (beyond dep_latency_sm103a.json)
    class _FaultyS103UmovPass:
        name = "faulty-s103-013-umov-s01-y1"
        supported_archs = frozenset({"sm_103a"})

        def analyze(self, kernel, plan=None):
            return [Site(insn_idx=3, end_idx=4, detail="enable Y=1 on UMOV UR7 S01")]

        def apply(self, kernel, sites):
            return RewriteResult(
                pass_name=self.name,
                applied=True,
                sites_found=1,
                sites_applied=1,
                sass_text=kernel.raw_text.replace("[B------:R-:W-:-:S01] UMOV UR7", "[B------:R-:W-:Y:S01] UMOV UR7"),
                detail="Injected S103-013 UMOV UR7 S01:Y hazard",
            )

    pres_umov = pipe.run(clean_seed, [_FaultyS103UmovPass()], arch="sm_103a", verify=True)
    assert pres_umov.final_sass == clean_seed
    assert pres_umov.pass_results[0].applied is False
    assert pres_umov.pass_results[0].rolled_back is True
    assert "S103-013:tcgen05_ur_up_latency" in pres_umov.pass_results[0].rollback_reason


# ===========================================================================
# 4. P1 COM-017: Redundant Fence Before PDL PREEXIT / EXIT (+397/+502 ns/k)
# ===========================================================================


@pytest.mark.parametrize("preexit_op", ["PREEXIT", "GRIDDEPCONTROL.PREEXIT"])
@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_017_pdl_preexit_redundant_fence_positive(preexit_op: str, arch: str) -> None:
    eng = _offline_engine(rules={"COM-017"})

    # Exact RD9 Front Q5a sequence: BAR.SYNC + MEMBAR.SC.GPU + ERRBAR + CGAERRBAR + CCTL.IVALL + PREEXIT + EXIT
    bad = f"""
.entry pdl_redundant_fence
    [B------:R-:W-:Y:S04] STG.E desc[UR4][R2.64], R7 ;
    [B------:R-:W-:-:S05] BAR.SYNC.DEFER_BLOCKING 0x0 ;
    [B------:R-:W-:-:S05] MEMBAR.SC.GPU ;
    [B------:R-:W-:-:S01] ERRBAR ;
    [B------:R-:W-:-:S05] CGAERRBAR ;
    [B------:R-:W-:-:S05] CCTL.IVALL ;
    [B------:R-:W-:-:S02] {preexit_op} ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = eng.audit_sass(bad, arch=arch)
    assert len(rep.findings) == 1
    f = rep.findings[0]
    assert f.rule_id == "COM-017"
    assert f.severity == "high"
    assert f.metadata["kind"] == "pdl_preexit_redundant_fence"
    assert f.metadata["site_count"] == 1
    assert f.metadata["fence_count"] == 4
    assert f.metadata["sites"][0]["fence_ops"] == [
        "MEMBAR.SC.GPU",
        "ERRBAR",
        "CGAERRBAR",
        "CCTL.IVALL",
    ]

    # Also catches across a single-predecessor fall-through label right above PREEXIT
    bad_lbl = f"""
.entry pdl_redundant_lbl
    [B------:R-:W-:Y:S04] STG.E desc[UR4][R2.64], R7 ;
    [B------:R-:W-:-:S05] MEMBAR.ALL.GPU ;
    [B------:R-:W-:-:S01] ERRBAR ;
L_preexit:
    [B------:R-:W-:-:S02] {preexit_op} ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_lbl = eng.audit_sass(bad_lbl, arch=arch)
    assert len(rep_lbl.findings) == 1
    assert rep_lbl.findings[0].metadata["fence_count"] == 2


@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_017_pdl_preexit_clean_negatives(arch: str) -> None:
    eng = _offline_engine(rules={"COM-017"})

    # 1. Clean PDL exit (STG -> BSYNC -> PREEXIT -> EXIT)
    clean_pdl = """
.entry pdl_clean
    [B------:R-:W-:Y:S04] STG.E desc[UR4][R2.64], R7 ;
    [B------:R-:W-:-:S05] BSYNC B0 ;
    [B------:R-:W-:-:S02] PREEXIT ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_pdl, arch=arch).findings == []

    # 2. Release fence ordering a subsequent STG / ATOMG / REDG before PREEXIT -> legitimate!
    release_stg = """
.entry pdl_release_stg
    [B------:R-:W-:-:S05] MEMBAR.SC.GPU ;
    [B------:R-:W-:Y:S04] STG.E desc[UR4][R2.64], R7 ;
    [B------:R-:W-:-:S02] PREEXIT ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(release_stg, arch=arch).findings == []

    release_atomg = """
.entry pdl_release_atomg
    [B------:R-:W-:-:S05] MEMBAR.SC.GPU ;
    [B------:R-:W-:Y:S04] ATOMG.E.ADD.U32 R8, desc[UR4][R2.64], R7 ;
    [B------:R-:W-:-:S02] PREEXIT ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(release_atomg, arch=arch).findings == []

    # 3. Non-PDL kernel (no PREEXIT) -> 0 findings!
    non_pdl = """
.entry non_pdl_fence
    [B------:R-:W-:Y:S04] STG.E desc[UR4][R2.64], R7 ;
    [B------:R-:W-:-:S05] MEMBAR.SC.GPU ;
    [B------:R-:W-:-:S01] ERRBAR ;
    [B------:R-:W-:-:S05] CGAERRBAR ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(non_pdl, arch=arch).findings == []

    # 4. CTA-scope or system-scope MEMBAR before PREEXIT -> 0 findings!
    cta_sys = """
.entry pdl_cta_sys
    [B------:R-:W-:-:S05] MEMBAR.SC.CTA ;
    [B------:R-:W-:-:S05] MEMBAR.SC.SYS ;
    [B------:R-:W-:-:S02] PREEXIT ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(cta_sys, arch=arch).findings == []


# ===========================================================================
# 5. P1 COM-018: 4-Insn Non-FTZ ex2.approx.f32 Wrapper (RD9 Front P)
# ===========================================================================


@pytest.mark.parametrize("arch,expected_sev", [("sm_103a", "high"), ("sm_120", "medium")])
def test_com_018_non_ftz_ex2_wrapper_positive_adjacent_and_interleaved(
    arch: str, expected_sev: str
) -> None:
    eng = _offline_engine(rules={"COM-018"})

    # 1. Canonical 4-instruction adjacent wrapper
    adj = """
.entry ex2_nonftz_adj
    [B------:R-:W-:-:S13] FSETP.GEU.AND P0, PT, R0, -126, PT ;
    [B------:R-:W-:Y:S04] @!P0 FMUL R0, R0, 0.5 ;
    [B------:R-:W0:Y:S02] MUFU.EX2 R7, R0 ;
    [B0-----:R-:W-:Y:S04] @!P0 FMUL R7, R7, R7 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep1 = eng.audit_sass(adj, arch=arch)
    assert len(rep1.findings) == 1
    f1 = rep1.findings[0]
    assert f1.rule_id == "COM-018"
    assert f1.severity == expected_sev
    assert f1.metadata["kind"] == "non_ftz_ex2_wrapper"
    assert f1.metadata["wrapper_count"] == 1
    assert "ex2.approx.ftz.f32" in f1.detail

    # 2. Hex literals (0xc2fc0000 / 0x3f000000), .reuse, and LT polarity (@P2)
    hex_lt = """
.entry ex2_nonftz_hex_lt
    [B------:R-:W-:-:S13] FSETP.LT.AND P2, PT, R10.reuse, 0xc2fc0000, PT ;
    [B------:R-:W-:Y:S04] @P2 FMUL R10, R10, 0x3f000000 ;
    [B------:R-:W0:Y:S02] MUFU.EX2 R11, R10 ;
    [B0-----:R-:W-:Y:S04] @P2 FMUL R11, R11.reuse, R11 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep2 = eng.audit_sass(hex_lt, arch=arch)
    assert len(rep2.findings) == 1
    assert rep2.findings[0].metadata["wrapper_count"] == 1

    # 3. Interleaved unrolled FlashAttention softmax (real ptxas scheduling pattern!)
    interleaved = """
.entry fa_softmax_interleaved
L_kv:
    [B------:R-:W-:Y:S04] FSETP.GEU.AND P0, PT, R87, -126, PT ;
    [B------:R-:W-:Y:S04] FSETP.GEU.AND P1, PT, R90, -126, PT ;
    [B------:R-:W0:Y:S02] LDS.U16 R40, [R2+0x10] ;
    [B------:R-:W-:Y:S04] FADD R50, -R22, R51 ;
    [B------:R-:W-:Y:S04] @!P0 FMUL R87, R87, 0.5 ;
    [B------:R-:W-:Y:S04] @!P1 FMUL R90, R90, 0.5 ;
    [B------:R-:W1:Y:S02] MUFU.EX2 R89, R87 ;
    [B------:R-:W2:Y:S02] MUFU.EX2 R88, R90 ;
    [B-1----:R-:W-:Y:S04] @!P0 FMUL R89, R89, R89 ;
    [B--2---:R-:W-:Y:S04] @!P1 FMUL R88, R88, R88 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P3, PT, R3, RZ, PT ;
    [B------:R-:W-:-:S05] @P3 BRA L_kv ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep3 = eng.audit_sass(interleaved, arch=arch)
    assert len(rep3.findings) == 1
    assert rep3.findings[0].metadata["wrapper_count"] == 2
    assert rep3.findings[0].window is not None


@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_018_non_ftz_ex2_wrapper_clean_negatives(arch: str) -> None:
    eng = _offline_engine(rules={"COM-018"})

    # 1. Clean FTZ single-insn MUFU.EX2
    clean_ftz = """
.entry ex2_ftz_clean
    [B------:R-:W0:Y:S02] MUFU.EX2 R7, R0 ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_ftz, arch=arch).findings == []

    # 2. Unrelated FSETP(-126) + unpredicated FMUL squaring MUFU.EX2 output (no wrapper)
    clean_unrelated = """
.entry ex2_unrelated_sq
    [B------:R-:W-:-:S13] FSETP.GEU.AND P0, PT, R0, -126, PT ;
    [B------:R-:W0:Y:S02] MUFU.EX2 R7, R0 ;
    [B0-----:R-:W-:Y:S04] FMUL R7, R7, R7 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_unrelated, arch=arch).findings == []


# ===========================================================================
# 6. Portfolio Fix: sm103a_wide_tensor_auto (No tensor_yield + flag_rule Conflict)
# ===========================================================================


def test_portfolio_sm103a_wide_tensor_auto_no_flag_rule_conflict() -> None:
    # Check ALL built-in entries across both sm_103a and sm_120 have zero tensor_yield+flag_rule conflicts
    for arch in ("sm_103a", "sm_120"):
        entries = build_portfolio(arch)
        for entry in entries:
            assert not (
                "tensor_yield" in entry.config and "flag_rule" in entry.config
            ), f"Conflicting tensor_yield + flag_rule in {entry.name}: {entry.config}"

    p103 = {e.name: e for e in build_portfolio("sm_103a")}
    assert "sm103a_wide_tensor_auto" in p103
    cfg = p103["sm103a_wide_tensor_auto"].config
    assert cfg["sb_kind"] == "wide"
    assert cfg["sched2_pace"] == "tensor"
    assert cfg["tensor_yield"] == "auto"
    assert "flag_rule" not in cfg

    # Live cubit assembly check: sm103a_wide_tensor_auto config must assemble cleanly without bailing!
    bridge = CubitBridge()
    if not bridge.has_v2_api:
        pytest.skip("Requires live cubit v2 API")

    unfrozen = """.entry sm103a_wide_tensor_auto_test
    .reg R0-R7
    .regcount 32
    IADD3 R4, PT, PT, R4, 0x1, RZ ;
    EXIT ;
.endentry
"""
    cubin, _ = bridge.asm_standalone(unfrozen, config=dict(cfg), arch="sm_103a")
    assert len(cubin) > 0
