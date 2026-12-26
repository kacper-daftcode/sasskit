"""Comprehensive unit tests for RD7 (#024-#027) Blackwell silicon laws in `sasskit`.

Covers every P0, P1, and P2 requirement with both positive triggers and clean negative cases:
1. SK-P0-1: COM-004 6-entry zero-write-snoop `.reuse` RFC verifier (all pipes, commutative
   FADD read-eviction A/B proof, S=4/5 bypass vs S>=6 stale, Y=0 flush, self-overwrite,
   variable-latency LDS/SHFL/MUFU, FFMA2 half-pair overwrite, cross-block back-edge) AND
   `ReuseInjectPass` RFC + `LDS.128` `FFMA2` `h0->h1` guards (offline + live `cubit` pipeline).
2. SK-P0-2: `"FENCE"` in `_DEFAULT_VAR_LAT_OPS` & `_BAR_DEFER_BLOCKING_FENCE_OPS`,
   COM-010 (`STS`/`STSM` -> `UTMASTG`/`UTCHMMA`/`UTCQMMA`/`UTCOMMA` missing `FENCE.VIEW.ASYNC.S`,
   explicitly rejecting `MEMBAR.CTA`/`BAR`/`FENCE.VIEW.ASYNC.T`), and
   S103-012 (`ptxas 13.3` hoisted `SYNCS.ARRIVE`/`BAR.SYNC` above trailing `STTM` stores).
3. SK-P0-3: `MOV` pipe-flip latency floor (`sm103a`: `MOV->FFMA=5c`, `MOV->IADD3=4c`;
   `sm120`: `MOV->FFMA=4c`, `MOV->IADD3=5c`) in TOML, `_lookup_floor`, and COM-003.
4. SK-P1-1..5: COM-009 (`fence.proxy.alias`), COM-011 (`CCTL.IVALL` in loops + dead-dst `ATOMG`
   vs `REDG`), COM-012 (`IMAD.WIDE` uncached `EE`/`OO` & `src0/1 in {src2, src2+1}` non-dedup),
   COM-013 (`128-bit aligned quad UR[4k:4k+3]` `UR >> 2` multi-quad reads + quad allocators),
   S103-002 `LDS.128` `h0->h1` caveat, and `cubit_bridge.py` `/workspace/cubit` priority.
5. SK-P2-1: `ldtm_16x256b_cliff = 2.78` in `sm103a_laws.toml` & 31-rule engine docstrings.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sasskit.audit.engine import AuditEngine, load_laws
from sasskit.audit.rules_common import (
    _BAR_DEFER_BLOCKING_FENCE_OPS,
    _DEFAULT_VAR_LAT_OPS,
    _build_dep_lookup,
    _lookup_floor,
    analyze_rfc_zero_write_snoop,
)
from sasskit.backend.cubit_bridge import CubitBridge, _candidate_table_dirs
from sasskit.forge.symbolic import SymbolicRegs
from sasskit.ir.model import parse_frozen_sass
from sasskit.rewrite import ReuseInjectPass, RewritePipeline, get_pass
from sasskit.rewrite.pipeline import find_free_ur, find_free_ur_pair, find_free_ur_quad


def _offline_engine(*, rules: set[str] | None = None) -> AuditEngine:
    bridge = CubitBridge(module=None, allow_cli_fallback=False)
    bridge._explicit_module = True
    bridge._mod = None
    return AuditEngine(bridge=bridge, enabled_rules=rules)


def _live_bridge() -> CubitBridge:
    bridge = CubitBridge()
    if not bridge.has_v2_api:
        pytest.skip("Requires live `cubit` PyO3 v2 wheel")
    return bridge


# ===========================================================================
# 1. SK-P0-1: COM-004 Universal Zero-Write-Snoop 6-Entry RFC Verifier (#024)
# ===========================================================================


@pytest.mark.parametrize(
    "overwriter_insn",
    [
        "[B------:R-:W-:Y:S06] MOV R16, 0x41200000 ;",
        "[B------:R-:W-:Y:S06] MOV R16, R21 ;",
        "[B------:R-:W-:Y:S06] MOV R16, R18 ;",  # unary MOV uses slot 1, does NOT evict (slot 0, Bank 0)!
        "[B------:R-:W-:Y:S06] FADD R16, R21, R23 ;",
        "[B------:R-:W-:Y:S08] FADD R16, R21, R18 ;",  # commutative A/B flip: R18 on slot 1 does NOT evict (0,0)!
        "[B------:R-:W-:Y:S06] FFMA R16, R21, R23, RZ ;",
        "[B------:R-:W-:Y:S06] FFMA R16, R21, R23, R25 ;",
        "[B------:R-:W-:Y:S06] IADD3 R16, PT, PT, R21, 0x800000, RZ ;",
        "[B------:R-:W-:Y:S06] IMAD R16, R21, 0x1, R29 ;",
    ],
)
@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_004_rfc_zero_write_snoop_all_alu_pipes_positive(
    overwriter_insn: str, arch: str
) -> None:
    engine = _offline_engine(rules={"COM-004"})
    sass = f"""
.entry rfc_stale_alu
    [B------:R-:W-:Y:S06] FFMA R22, R16.reuse, R18, R20 ;
    {overwriter_insn}
    [B------:R-:W-:Y:S06] FFMA R26, R16, R18, R20 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(sass, arch=arch)
    rfc_findings = [
        f for f in rep.findings if f.metadata.get("kind") == "rfc_zero_write_snoop_hazard"
    ]
    assert len(rfc_findings) == 1
    f = rfc_findings[0]
    assert f.rule_id == "COM-004"
    assert f.severity == "critical"
    assert f.metadata["dirty_hit_count"] == 1
    assert f.metadata["hazards"][0]["reg"] == "R16"
    assert f.metadata["hazards"][0]["slot"] == 0
    assert f.metadata["hazards"][0]["bank"] == 0


@pytest.mark.parametrize(
    "var_lat_overwriter",
    [
        "[B------:R-:W0:Y:S02] LDS R16, [RZ] ;",
        "[B------:R-:W0:Y:S02] SHFL.IDX PT, R16, R21, R23, 0x1f ;",
        "[B------:R-:W0:Y:S02] MUFU.RCP R16, R21 ;",
    ],
)
def test_com_004_rfc_zero_write_snoop_var_lat_pipes_positive(var_lat_overwriter: str) -> None:
    engine = _offline_engine(rules={"COM-004"})
    sass = f"""
.entry rfc_stale_varlat
    [B------:R-:W-:Y:S06] FFMA R22, R16.reuse, R18, R20 ;
    {var_lat_overwriter}
    [B0-----:R-:W-:Y:S06] FFMA R26, R16, R18, R20 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(sass, arch="sm_103a")
    rfc = [f for f in rep.findings if f.metadata.get("kind") == "rfc_zero_write_snoop_hazard"]
    assert len(rfc) == 1
    assert rfc[0].severity == "critical"


def test_com_004_rfc_self_overwrite_src1_src2_multi_insn_and_ffma2_pair() -> None:
    engine = _offline_engine(rules={"COM-004"})

    # 1. Self-overwriting .reuse (FFMA R16, R16.reuse, R21, R23) -> CRITICAL!
    self_ovw = """
.entry rfc_self_ovw
    [B------:R-:W-:Y:S06] FFMA R16, R16.reuse, R21, R23 ;
    [B------:R-:W-:Y:S06] FFMA R26, R16, R18, R20 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_self = engine.audit_sass(self_ovw, arch="sm_120")
    rfc_self = [f for f in rep_self.findings if f.metadata.get("kind") == "rfc_zero_write_snoop_hazard"]
    assert len(rfc_self) == 1
    assert rfc_self[0].severity == "critical"
    assert rfc_self[0].metadata["self_overwrite_count"] == 1
    assert rfc_self[0].metadata["dirty_hit_count"] == 1

    # 2. src1 and src2 slot stale corruption
    src1_src2 = """
.entry rfc_src1_src2
    [B------:R-:W-:Y:S06] FFMA R22, R18, R16.reuse, R20.reuse ;
    [B------:R-:W-:Y:S06] FADD R16, R21, R23 ;
    [B------:R-:W-:Y:S06] FADD R20, R21, R23 ;
    [B------:R-:W-:Y:S06] FFMA R26, R18, R16, R20 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_s12 = engine.audit_sass(src1_src2, arch="sm_120")
    rfc_s12 = [f for f in rep_s12.findings if f.metadata.get("kind") == "rfc_zero_write_snoop_hazard"]
    assert len(rfc_s12) == 1
    slots_hit = {h["slot"] for h in rfc_s12[0].metadata["hazards"]}
    assert slots_hit == {1, 2}

    # 3. Cumulative S04 + S02 = 6c closes bypass -> CRITICAL!
    cum6 = """
.entry rfc_cum6
    [B------:R-:W-:Y:S06] FFMA R22, R16.reuse, R18, R20 ;
    [B------:R-:W-:Y:S04] FADD R16, R21, R18 ;
    [B------:R-:W-:Y:S02] NOP ;
    [B------:R-:W-:Y:S06] FFMA R26, R16, R18, R20 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_c6 = engine.audit_sass(cum6, arch="sm_103a")
    assert any(f.metadata.get("kind") == "rfc_zero_write_snoop_hazard" for f in rep_c6.findings)

    # 4. B300 FFMA2 pair half-register overwrite (R17 of R16:R17) -> CRITICAL!
    ffma2_half = """
.entry rfc_ffma2_half
    [B------:R-:W-:Y:S06] FFMA2 R22, R16.F32x2.HI_LO.reuse, R18.F32x2.HI_LO, R20.F32x2.HI_LO ;
    [B------:R-:W-:Y:S06] MOV R17, 0x41200000 ;
    [B------:R-:W-:Y:S06] FFMA2 R26, R16.F32x2.HI_LO, R18.F32x2.HI_LO, R20.F32x2.HI_LO ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_f2 = engine.audit_sass(ffma2_half, arch="sm_103a")
    rfc_f2 = [f for f in rep_f2.findings if f.metadata.get("kind") == "rfc_zero_write_snoop_hazard"]
    assert len(rfc_f2) == 1
    assert rfc_f2[0].metadata["hazards"][0]["reg"] == "R17"


def test_com_004_rfc_clean_negatives_eviction_y0_flush_bypass_and_nonreuse_clear() -> None:
    engine = _offline_engine(rules={"COM-004"})

    # Clean 1: Commutative A/B control — FADD R16, R18(E), R21(O) read-evicts (slot 0, Bank 0)!
    read_evict_clean = """
.entry rfc_evict_clean
    [B------:R-:W-:Y:S06] FFMA R22, R16.reuse, R18, R20 ;
    [B------:R-:W-:Y:S08] FADD R16, R18, R21 ;
    [B------:R-:W-:Y:S06] FFMA R26, R16, R18, R20 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert not any(
        f.metadata.get("kind") == "rfc_zero_write_snoop_hazard"
        for f in engine.audit_sass(read_evict_clean, arch="sm_120").findings
    )

    # Clean 2: Y=0 (hi[45]=0) unconditionally flushes all 6 RFC entries (even at W=1)!
    y0_flush_clean = """
.entry rfc_y0_flush_clean
    [B------:R-:W-:Y:S06] FFMA R22, R16.reuse, R18, R20 ;
    [B------:R-:W-:-:S08] FADD R16, R21, R18 ;
    [B------:R-:W-:Y:S06] FFMA R26, R16, R18, R20 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert not any(
        f.metadata.get("kind") == "rfc_zero_write_snoop_hazard"
        for f in engine.audit_sass(y0_flush_clean, arch="sm_103a").findings
    )

    # Clean 3: S=4 / S=5 ALU bypass still open -> fresh!
    bypass_clean = """
.entry rfc_bypass_s5
    [B------:R-:W-:Y:S06] FFMA R22, R16.reuse, R18, R20 ;
    [B------:R-:W-:Y:S05] FADD R16, R21, R18 ;
    [B------:R-:W-:Y:S06] FFMA R26, R16, R18, R20 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert not any(
        f.metadata.get("kind") == "rfc_zero_write_snoop_hazard"
        for f in engine.audit_sass(bypass_clean, arch="sm_120").findings
    )

    # Clean 4: Non-reuse read of R16 clears RFC valid bit BEFORE overwrite!
    nonreuse_clear = """
.entry rfc_nonreuse_clear
    [B------:R-:W-:Y:S06] FFMA R22, R16.reuse, R18, R20 ;
    [B------:R-:W-:Y:S06] FFMA R24, R16, R19, R24 ;
    [B------:R-:W-:Y:S06] MOV R16, 0x41200000 ;
    [B------:R-:W-:Y:S06] FFMA R26, R16, R18, R20 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert not any(
        f.metadata.get("kind") == "rfc_zero_write_snoop_hazard"
        for f in engine.audit_sass(nonreuse_clear, arch="sm_120").findings
    )


# ===========================================================================
# 1b. SK-P0-1: ReuseInjectPass RFC Safety Guard & LDS.128 FFMA2 Guard (#024)
# ===========================================================================


def test_reuse_inject_refuses_phase1_enable_yield_on_rfc_overwrite_hazard() -> None:
    """Phase 1 must NOT flip Y=0->Y=1 when cached R16 is overwritten before S>=6 consumer."""
    # Case A: Pure Phase 1 refusal (distinct non-repeated slot1/slot2 operands) -> keeps Y=0, strips R16.reuse
    sass_pure = """.entry phase1_rfc_guard
    .regcount 32
    [B------:R-:W-:-:S06] FFMA R22, R16.reuse, R18, R20 ;
    [B------:R-:W-:Y:S08] FADD R16, R21, R23 ;
    [B------:R-:W-:Y:S06] FFMA R26, R16, R24, R25 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    k = parse_frozen_sass(sass_pure, arch="sm_120")[0]
    p = ReuseInjectPass(bridge=None)
    sites = p.analyze(k)
    assert len(sites) == 1
    assert sites[0].metadata["action"] == "strip_reuse"
    assert sites[0].metadata["rfc_blocked"] is True

    res = p.apply(k, sites)
    assert res.applied is True
    k_out = parse_frozen_sass(res.sass_text, arch="sm_120")[0]
    assert k_out.insns[0].ctrl is not None and k_out.insns[0].ctrl.yield_flag is False
    assert k_out.insns[0].has_reuse is False
    assert analyze_rfc_zero_write_snoop(k_out) == []

    # Case B: R16.reuse blocked by RFC guard while un-overwritten R18/R20 remain safe for Phase 2!
    sass_mixed = """.entry phase1_phase2_mixed_guard
    .regcount 32
    [B------:R-:W-:-:S06] FFMA R22, R16.reuse, R18, R20 ;
    [B------:R-:W-:Y:S08] FADD R16, R21, R18 ;
    [B------:R-:W-:Y:S06] FFMA R26, R16, R18, R20 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    k_m = parse_frozen_sass(sass_mixed, arch="sm_120")[0]
    sites_m = p.analyze(k_m)
    assert any(
        s.insn_idx == 0 and s.metadata["action"] == "strip_reuse" and s.metadata["rfc_blocked"]
        for s in sites_m
    )
    res_m = p.apply(k_m, sites_m)
    assert res_m.applied is True
    assert "R16.reuse" not in res_m.sass_text
    assert "R18.reuse" in res_m.sass_text
    assert analyze_rfc_zero_write_snoop(parse_frozen_sass(res_m.sass_text, arch="sm_120")[0]) == []


def test_reuse_inject_refuses_phase2_y0_flip_that_removes_rfc_flush() -> None:
    """Phase 2 must NOT flip insn[1] from Y=0->Y=1 when that Y=0 flushes dirty R16 from insn[0]."""
    sass = """.entry phase2_rfc_flush_guard
    .regcount 32
    [B------:R-:W-:Y:S06] FFMA R22, R16.reuse, R18, R20 ;
    [B------:R-:W-:-:S06] FFMA R24, R21, R18, R23 ;
    [B------:R-:W-:Y:S06] FADD R16, R21, R18 ;
    [B------:R-:W-:Y:S06] FFMA R26, R16, R18, R20 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    k = parse_frozen_sass(sass, arch="sm_120")[0]
    assert analyze_rfc_zero_write_snoop(k) == []

    p = ReuseInjectPass(bridge=None)
    sites = p.analyze(k)
    # Must NOT inject R18.reuse + Y=1 on insn[1] because dropping Y=0 exposes R16 stale read at insn[3]!
    assert not any(s.insn_idx == 1 for s in sites)


def test_reuse_inject_repairs_preexisting_rfc_hazard_and_passes_live_cubit_pipeline() -> None:
    """Phase 0 strips pre-existing poisoned Y=1 .reuse and passes live cubit Gate 0 + Gate 1."""
    bridge = _live_bridge()
    pipe = RewritePipeline(bridge=bridge)

    broken = """.entry rfc_repair_live
    .regcount 32
    [B------:R-:W-:Y:S06] FFMA R22, R16.reuse, R18, R20 ;
    [B------:R-:W-:Y:S08] FADD R16, R21, R18 ;
    [B------:R-:W-:Y:S06] FFMA R26, R16, R18, R20 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    eng = AuditEngine(bridge=bridge, enabled_rules={"COM-004"})
    assert any(
        f.metadata.get("kind") == "rfc_zero_write_snoop_hazard"
        for f in eng.audit_sass(broken, arch="sm_120").findings
    )

    res = pipe.run(broken, ["reuse-inject"], arch="sm_120")
    assert res.pass_results[0].applied is True
    assert res.pass_results[0].rolled_back is False
    assert "R16.reuse" not in res.final_sass
    assert not any(
        f.metadata.get("kind") == "rfc_zero_write_snoop_hazard"
        for f in eng.audit_sass(res.final_sass, arch="sm_120").findings
    )


def test_reuse_inject_guards_ffma2_h0_to_h1_inside_lds128_loop_unless_forced() -> None:
    """Guard against -3.7% h0->h1 regression on FFMA2 inside LDS.128-backed loops (#024)."""
    sass = """.entry ffma2_lds128_loop
    .regcount 64
L_k:
    [B------:R-:W0:Y:S02] LDS.128 R4, [R2] ;
    [B0-----:R-:W-:-:S02] FFMA2 R16, R4.F32x2.HI_LO.reuse, R8.F32x2.HI_LO, R16.F32x2.HI_LO ;
    [B------:R-:W-:-:S02] FFMA2 R18, R4.F32x2.HI_LO, R10.F32x2.HI_LO, R18.F32x2.HI_LO ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_k ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    k = parse_frozen_sass(sass, arch="sm_103a")[0]

    # Default ReuseInjectPass: refuses h0 -> h1 flip on FFMA2 inside LDS.128 loop!
    p_default = ReuseInjectPass(bridge=None)
    assert p_default.analyze(k) == []

    # Explicitly forced (`reuse-inject:force-ffma2-y1` or `--force-ffma2-y1`): permits enable_yield!
    p_forced = get_pass("rewrite:reuse-inject --force-ffma2-y1")
    assert isinstance(p_forced, ReuseInjectPass) and p_forced.force_ffma2_y1 is True
    p_forced.bridge = None
    sites_forced = p_forced.analyze(k)
    assert any(s.insn_idx == 1 and s.metadata["action"] == "enable_yield" for s in sites_forced)

    # Non-LDS.128 loop (register-only FFMA2): default ReuseInjectPass STILL enables Y=1!
    reg_only = sass.replace("LDS.128 R4, [R2]", "IADD3 R2, PT, PT, R2, 0x10, RZ")
    k_reg = parse_frozen_sass(reg_only, arch="sm_103a")[0]
    sites_reg = p_default.analyze(k_reg)
    assert any(s.insn_idx == 1 and s.metadata["action"] == "enable_yield" for s in sites_reg)


# ===========================================================================
# 2. SK-P0-2: FENCE sets, COM-010 (Async Proxy Fence), S103-012 (STTM Hoist)
# ===========================================================================


def test_fence_in_var_lat_and_bar_defer_blocking_sets() -> None:
    assert "FENCE" in _DEFAULT_VAR_LAT_OPS
    assert "FENCE" in _BAR_DEFER_BLOCKING_FENCE_OPS

    # Verify COM-008 recognizes FENCE.VIEW.ASYNC.S as stopping BAR.SYNC.DEFER_BLOCKING timer slip-past
    # (B300 requires >= S08 per RD11 BB-B300-6!)
    engine = _offline_engine(rules={"COM-008"})
    fenced = """
.entry bar_fenced_with_fence_view
    [B------:R-:W-:-:S08] BAR.SYNC.DEFER_BLOCKING 0x1, 0x40 ;
    [B------:R-:W-:-:S06] FENCE.VIEW.ASYNC.S ;
    [B------:R-:W-:-:S06] CS2R R2, SR_CLOCKLO ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(fenced, arch="sm_103a").findings == []


def test_com_010_async_proxy_fence_positive_and_negative() -> None:
    engine = _offline_engine(rules={"COM-010"})

    # Positive 1: STS -> MEMBAR.ALL.CTA + BAR.SYNC -> UTMASTG (MEMBAR.CTA & BAR do NOT cure!)
    bad_tma = """
.entry tma_missing_fence_view
    [B------:R0:W-:Y:S04] STS.128 [R10], R4 ;
    [B------:R-:W-:-:S06] MEMBAR.ALL.CTA ;
    [B------:R-:W-:-:S06] BAR.SYNC 0x0 ;
    [B------:R-:W-:-:S05] @!P0 BRA L_skip ;
    [B------:R-:W-:Y:S02] UTMASTG desc[UR4], [R10] ;
L_skip:
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_tma = engine.audit_sass(bad_tma, arch="sm_103a")
    assert len(rep_tma.findings) == 1
    f = rep_tma.findings[0]
    assert f.rule_id == "COM-010"
    assert f.severity == "critical"
    assert f.metadata["kind"] == "sts_to_async_missing_fence_view"
    assert f.metadata["insufficient_membar_or_bar_count"] == 1

    # Positive 2: STS -> MEMBAR.SC.CTA -> UTCHMMA / UTCQMMA / UTCOMMA
    for async_op in (
        "UTCHMMA.16816.F32.BF16 tmem[UR4], gdesc[UR8], gdesc[UR10], idesc[UR12]",
        "UTCQMMA.16832.F8F8.F32 tmem[UR4], gdesc[UR8], gdesc[UR10], idesc[UR12]",
        "UTCOMMA.16832.F8F8.F32 tmem[UR4], gdesc[UR8], gdesc[UR10], idesc[UR12]",
    ):
        bad_tc = f"""
.entry tc_missing_fence_view
    [B------:R0:W-:Y:S04] STS.128 [R10], R4 ;
    [B------:R-:W-:-:S06] MEMBAR.SC.CTA ;
    [B------:R-:W-:Y:S02] {async_op} ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
        rep_tc = engine.audit_sass(bad_tc, arch="sm_103a")
        assert len(rep_tc.findings) == 1, f"Expected COM-010 for {async_op}"
        assert rep_tc.findings[0].severity == "critical"

    # Positive 3: FENCE.VIEW.ASYNC.T (TMEM fence, NOT .S) does NOT cure STS -> UTMASTG!
    wrong_proxy = """
.entry wrong_proxy_t
    [B------:R0:W-:Y:S04] STS.128 [R10], R4 ;
    [B------:R-:W-:-:S06] FENCE.VIEW.ASYNC.T ;
    [B------:R-:W-:Y:S02] UTMASTG desc[UR4], [R10] ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert len(engine.audit_sass(wrong_proxy, arch="sm_103a").findings) == 1

    # Clean negative 1: STS -> FENCE.VIEW.ASYNC.S -> BAR.SYNC -> UTMASTG / UTCHMMA
    clean_fenced = """
.entry tma_and_tc_clean
    [B------:R0:W-:Y:S04] STS.128 [R10], R4 ;
    [B------:R-:W-:-:S06] FENCE.VIEW.ASYNC.S ;
    [B------:R-:W-:-:S06] BAR.SYNC 0x0 ;
    [B------:R-:W-:-:S05] @!P0 BRA L_skip ;
    [B------:R-:W-:Y:S02] UTMASTG desc[UR4], [R10] ;
    [B------:R-:W-:Y:S02] UTCHMMA.16816.F32.BF16 tmem[UR4], gdesc[UR8], gdesc[UR10], idesc[UR12] ;
L_skip:
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean_fenced, arch="sm_103a").findings == []

    # Clean negative 2: Disjoint warp-specialized CFG branches (no path from STS to UTCHMMA)
    clean_disjoint = """
.entry ws_disjoint_clean
    [B------:R-:W-:-:S05] @P1 BRA L_mma ;
    [B------:R0:W-:Y:S04] STS.128 [R10], R4 ;
    [B------:R-:W-:-:S05] EXIT ;
L_mma:
    [B------:R-:W-:Y:S02] UTCHMMA.16816.F32.BF16 tmem[UR4], gdesc[UR8], gdesc[UR10], idesc[UR12] ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean_disjoint, arch="sm_103a").findings == []


def test_s103_012_sttm_hoisted_sync_positive_and_negative() -> None:
    engine = _offline_engine(rules={"S103-012"})

    # Positive 1: Exact ptxas 13.3 bug — SYNCS.ARRIVE hoisted above trailing STTM.x4 stores!
    hoisted_syncs = """
.entry ptxas133_sttm_hoist
    [B------:R-:W-:Y:S02] STTM.32x32b.x4 tmem[UR4], R16 ;
    [B------:R-:W-:-:S04] SYNCS.ARRIVE.TRANS64 [R20], R21 ;
    [B------:R-:W-:Y:S02] STTM.32x32b.x4 tmem[UR6], R20 ;
    [B------:R-:W-:Y:S02] STTM.32x32b.x4 tmem[UR8], R24 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep1 = engine.audit_sass(hoisted_syncs, arch="sm_103a")
    assert len(rep1.findings) == 1
    f1 = rep1.findings[0]
    assert f1.rule_id == "S103-012"
    assert f1.severity == "critical"
    assert f1.metadata["kind"] == "sttm_hoisted_syncs_arrive"
    assert f1.metadata["trailing_sttm_count"] == 2

    # Positive 2: BAR.SYNC split across STTM burst with trailing STTM un-released
    hoisted_bar = """
.entry ptxas133_bar_hoist
    [B------:R-:W-:Y:S02] STTM.32x32b.x4 tmem[UR4], R16 ;
    [B------:R-:W-:-:S06] BAR.SYNC 0x0 ;
    [B------:R-:W-:Y:S02] STTM.32x32b.x4 tmem[UR6], R20 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep2 = engine.audit_sass(hoisted_bar, arch="sm_103a")
    assert len(rep2.findings) == 1
    assert rep2.findings[0].severity == "critical"

    # Clean negative 1: tcgen05.fence::before_thread_sync (NOP) keeps SYNCS.ARRIVE strictly AFTER all STTM
    clean_ordered = """
.entry ptxas133_sttm_clean
    [B------:R-:W-:Y:S02] STTM.32x32b.x4 tmem[UR4], R16 ;
    [B------:R-:W-:Y:S02] STTM.32x32b.x4 tmem[UR6], R20 ;
    [B------:R-:W-:Y:S02] STTM.32x32b.x4 tmem[UR8], R24 ;
    [B------:R-:W-:-:S01] NOP ;
    [B------:R-:W-:-:S04] SYNCS.ARRIVE.TRANS64 [R20], R21 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean_ordered, arch="sm_103a").findings == []

    # Clean negative 2: Double-buffered loop (BAR.SYNC waits at loop top, STTM closed by SYNCS.ARRIVE)
    clean_double_buf = """
.entry sttm_double_buf_clean
L_k:
    [B------:R-:W-:-:S06] BAR.SYNC 0x0 ;
    [B------:R-:W-:Y:S02] STTM.32x32b.x16 tmem[UR4], R16 ;
    [B------:R-:W-:Y:S02] STTM.32x32b.x16 tmem[UR6], R32 ;
    [B------:R-:W-:-:S01] NOP ;
    [B------:R-:W-:-:S04] SYNCS.ARRIVE.TRANS64 [R20], R21 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_k ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean_double_buf, arch="sm_103a").findings == []

    # Clean negative 3: Multi-phase same block separated by SYNCS.PHASECHK boundary
    clean_multiphase = """
.entry sttm_multiphase_clean
    [B------:R-:W-:Y:S02] STTM.32x32b.x4 tmem[UR4], R16 ;
    [B------:R-:W-:-:S04] SYNCS.ARRIVE.TRANS64 [R20], R21 ;
    [B------:R-:W-:-:S04] SYNCS.PHASECHK.TRANS64 P0, [R20], R22 ;
    [B------:R-:W-:Y:S02] STTM.32x32b.x4 tmem[UR6], R20 ;
    [B------:R-:W-:-:S04] SYNCS.ARRIVE.TRANS64 [R20], R21 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean_multiphase, arch="sm_103a").findings == []


# ===========================================================================
# 3. SK-P0-3: MOV Pipe-Flip Latency Floor (#024)
# ===========================================================================


def test_mov_pipe_flip_floors_toml_lookup_and_com_003() -> None:
    l103 = load_laws("sm_103a")
    l120 = load_laws("sm_120")
    assert l103["common"]["mov_to_ffma_floor"] == 5
    assert l103["common"]["mov_to_iadd3_floor"] == 4
    # RD8 (Front T binding W=32 SM120 floor): MOV -> FFMA rises 4c (W=1) -> 5c (W=32) on SM120!
    assert l120["common"]["mov_to_ffma_floor"] == 5
    assert l120["common"]["mov_to_iadd3_floor"] == 5

    # Direct _lookup_floor check (offline dep_table=None)
    k_pair = parse_frozen_sass(
        """
.entry pair_k
    [B------:R-:W-:Y:S05] MOV R4, 0x3f800000 ;
    [B------:R-:W-:Y:S04] FFMA R8, R4, R5, R6 ;
    [B------:R-:W-:Y:S04] IADD3 R9, PT, PT, R4, 0x1, RZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    )[0]
    idx103 = _build_dep_lookup(None, l103["common"])
    idx120 = _build_dep_lookup(None, l120["common"])
    assert _lookup_floor(idx103, k_pair.insns[0], k_pair.insns[1], "data") == 5
    assert _lookup_floor(idx103, k_pair.insns[0], k_pair.insns[2], "data") == 4
    # RD8: SM120 binding W=32 MOV -> FFMA floor is 5c (was 4c at W=1 in RD7)
    assert _lookup_floor(idx120, k_pair.insns[0], k_pair.insns[1], "data") == 5
    assert _lookup_floor(idx120, k_pair.insns[0], k_pair.insns[2], "data") == 5

    engine = _offline_engine(rules={"COM-003"})

    # B300 positive: MOV -> FFMA at S04 violates 5c floor -> CRITICAL COM-003!
    b300_bad_s04 = """
.entry b300_mov_ffma_s04
    [B------:R-:W-:Y:S04] MOV R4, 0x3f800000 ;
    [B------:R-:W-:Y:S04] FFMA R8, R4, R5, R6 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_b300_bad = engine.audit_sass(b300_bad_s04, arch="sm_103a")
    assert len(rep_b300_bad.findings) == 1
    assert rep_b300_bad.findings[0].severity == "critical"
    assert rep_b300_bad.findings[0].metadata["kind"] == "mov_pipe_flip_raw_hazard"
    assert rep_b300_bad.findings[0].metadata["hazards"][0]["required_cycles"] == 5

    # RD8 (Front T W=32 binding floor): Same MOV -> FFMA S04 on SM120 ALSO violates 5c -> CRITICAL!
    rep_s120_ffma_bad = engine.audit_sass(b300_bad_s04, arch="sm_120")
    assert len(rep_s120_ffma_bad.findings) == 1
    assert rep_s120_ffma_bad.findings[0].severity == "critical"
    assert rep_s120_ffma_bad.findings[0].metadata["kind"] == "mov_pipe_flip_raw_hazard"
    assert rep_s120_ffma_bad.findings[0].metadata["hazards"][0]["required_cycles"] == 5

    # B300 clean: 5x MOV -> FFMA at S05 must NOT be false-flagged as over-stalled (floor=5c)!
    b300_legal_s05 = """
.entry b300_mov_ffma_s05_clean
    [B------:R-:W-:Y:S05] MOV R4, 0x3f800000 ;
    [B------:R-:W-:Y:S01] FFMA R8, R4, R5, R6 ;
    [B------:R-:W-:Y:S05] MOV R10, 0x40000000 ;
    [B------:R-:W-:Y:S01] FFMA R11, R10, R5, R6 ;
    [B------:R-:W-:Y:S05] MOV R12, 0x40400000 ;
    [B------:R-:W-:Y:S01] FFMA R13, R12, R5, R6 ;
    [B------:R-:W-:Y:S05] MOV R14, 0x40800000 ;
    [B------:R-:W-:Y:S01] FFMA R15, R14, R5, R6 ;
    [B------:R-:W-:Y:S04] MOV R16, 0x1 ;
    [B------:R-:W-:Y:S01] IADD3 R17, PT, PT, R16, 0x2, RZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(b300_legal_s05, arch="sm_103a").findings == []

    # SM120 positive: MOV -> IADD3 at S04 violates 5c floor -> CRITICAL!
    sm120_bad_iadd = """
.entry sm120_mov_iadd3_s04
    [B------:R-:W-:Y:S04] MOV R4, 0x1 ;
    [B------:R-:W-:Y:S04] IADD3 R8, PT, PT, R4, 0x2, RZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_s120_bad = engine.audit_sass(sm120_bad_iadd, arch="sm_120")
    assert len(rep_s120_bad.findings) == 1
    assert rep_s120_bad.findings[0].severity == "critical"
    assert rep_s120_bad.findings[0].metadata["kind"] == "mov_pipe_flip_raw_hazard"

    # Same MOV -> IADD3 S04 on B300: LEGAL (4c floor) -> 0 findings!
    assert engine.audit_sass(sm120_bad_iadd, arch="sm_103a").findings == []


# ===========================================================================
# 4. SK-P1-1: COM-009 (fence.proxy.alias: MEMBAR.SC.SYS + CCTL.IVALL)
# ===========================================================================


def test_com_009_fence_proxy_alias_positive_and_negative() -> None:
    engine = _offline_engine(rules={"COM-009"})

    # Positive: adjacent MEMBAR.SC.SYS + CCTL.IVALL (fence.proxy.alias lowering)
    bad = """
.entry alias_landmine
    [B------:R-:W-:-:S06] @P0 MEMBAR.SC.SYS ;
    [B------:R-:W-:-:S06] @P0 CCTL.IVALL ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(bad, arch="sm_103a")
    assert len(rep.findings) == 1
    assert rep.findings[0].rule_id == "COM-009"
    assert rep.findings[0].severity == "high"
    assert rep.findings[0].metadata["kind"] == "fence_proxy_alias"
    assert rep.findings[0].insn_indices == [0, 1]

    # Clean negative 1: intentional fence.sc.sys includes ERRBAR + CGAERRBAR in between
    clean_sc_sys = """
.entry sc_sys_clean
    [B------:R-:W-:-:S06] MEMBAR.SC.SYS ;
    [B------:R-:W-:-:S06] ERRBAR ;
    [B------:R-:W-:-:S06] CGAERRBAR ;
    [B------:R-:W-:-:S06] CCTL.IVALL ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean_sc_sys, arch="sm_103a").findings == []

    # Clean negative 2: scoped FENCE.VIEW.ASYNC.S + MEMBAR.ALL.GPU (no MEMBAR.SC.SYS + CCTL.IVALL)
    clean_scoped = """
.entry scoped_fence_clean
    [B------:R-:W-:-:S06] FENCE.VIEW.ASYNC.S ;
    [B------:R-:W-:-:S06] MEMBAR.ALL.GPU ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean_scoped, arch="sm_120").findings == []


# ===========================================================================
# 5. SK-P1-2: COM-011 (CCTL.IVALL in Loops + Dead-Dst ATOMG vs REDG)
# ===========================================================================


def test_com_011_cctl_ivall_in_loop_and_dead_atomg_positive_and_negative() -> None:
    engine = _offline_engine(rules={"COM-011"})

    # Positive 1: ld.acquire.gpu spin-poll loop (LDG + CCTL.IVALL inside loop) + dead-dst ATOMG
    bad = """
.entry poll_and_atomg
L_poll:
    [B------:R-:W0:Y:S02] LDG.E.STRONG.GPU R4, desc[UR4][R2.64] ;
    [B0-----:R-:W-:-:S06] CCTL.IVALL ;
    [B------:R-:W-:-:S13] ISETP.EQ.AND P0, PT, R4, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_poll ;
    [B------:R-:W1:Y:S02] ATOMG.E.ADD.STRONG.GPU PT, RZ, desc[UR4][R6.64], R8 ;
    [B------:R-:W2:Y:S02] ATOMG.E.ADD.STRONG.GPU PT, R12, desc[UR4][R6.64+0x4], R8 ;
    [B-12---:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(bad, arch="sm_120")
    kinds = {f.metadata["kind"] for f in rep.findings}
    assert kinds == {"cctl_ivall_in_loop", "atomg_dead_dst_use_redg"}
    f_iv = next(f for f in rep.findings if f.metadata["kind"] == "cctl_ivall_in_loop")
    assert f_iv.severity == "high"
    assert f_iv.metadata["is_poll_loop"] is True
    f_at = next(f for f in rep.findings if f.metadata["kind"] == "atomg_dead_dst_use_redg")
    assert f_at.metadata["count"] == 2  # both RZ and unused R12!

    # Clean negative: relaxed poll inside loop, single post-loop CCTL.IVALL, REDG, live ATOMG & CAS
    clean = """
.entry relaxed_poll_and_redg_clean
L_poll:
    [B------:R-:W0:Y:S02] LDG.E.STRONG.GPU R4, desc[UR4][R2.64] ;
    [B0-----:R-:W-:-:S13] ISETP.EQ.AND P0, PT, R4, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_poll ;
    [B------:R-:W-:-:S06] CCTL.IVALL ;
    [B------:R-:W1:Y:S02] REDG.E.ADD.STRONG.GPU desc[UR4][R6.64], R8 ;
    [B------:R-:W2:Y:S02] ATOMG.E.ADD.STRONG.GPU PT, R12, desc[UR4][R6.64+0x4], R8 ;
    [B--2---:R-:W-:Y:S04] IADD3 R13, PT, PT, R12, 0x1, RZ ;
    [B------:R-:W3:Y:S02] ATOMG.E.CAS.STRONG.GPU PT, RZ, desc[UR4][R6.64+0x8], R8, R9 ;
    [B-1-3--:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean, arch="sm_120").findings == []


# ===========================================================================
# 6. SK-P1-3: COM-012 (IMAD.WIDE Same-Parity EE/OO & src2 Non-Dedup)
# ===========================================================================


def test_com_012_imad_wide_bank_conflict_positive_and_negative() -> None:
    engine = _offline_engine(rules={"COM-012"})

    # Positive: uncached OO (R13, R29), uncached EE (R16, R20), and src0 == src2_hi non-dedup (R89 in R88:R89)
    bad = """
.entry imad_wide_clashes
L_k:
    [B------:R-:W-:Y:S04] IMAD.WIDE.U32 R38, P0, R13.reuse, R29, R38 ;
    [B------:R-:W-:Y:S04] IMAD.WIDE.U32 R40, P1, R13, R31, R40 ;
    [B------:R-:W-:Y:S04] IMAD.WIDE.U32 R42, R16, R20, R42 ;
    [B------:R-:W-:Y:S04] IMAD.WIDE.U32 R76, P1, R89, 0x3d1, R88 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P2, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P2 BRA L_k ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(bad, arch="sm_120")
    assert len(rep.findings) == 1
    f = rep.findings[0]
    assert f.rule_id == "COM-012"
    assert f.metadata["kind"] == "imad_wide_rf_bank_conflict"
    # insn 0: uncached OO; insn 1: R13 hits RFC -> clean!; insn 2: uncached EE; insn 3: src2 non-dedup!
    assert f.insn_indices == [0, 2, 3]
    assert f.metadata["oo_count"] == 1
    assert f.metadata["ee_count"] == 1
    assert f.metadata["src2_non_dedup_count"] == 1

    # Clean negative: EO/OE opposite parity warms .reuse for second op, dup(src0==src1), and UR operand!
    clean = """
.entry imad_wide_clean
L_k:
    [B------:R-:W-:Y:S04] IMAD.WIDE.U32 R38, P0, R13.reuse, R28, R38 ;
    [B------:R-:W-:Y:S04] IMAD.WIDE.U32 R40, P1, R13, R29, R40 ;
    [B------:R-:W-:Y:S04] IMAD.WIDE.U32 R42, R16, R16, R42 ;
    [B------:R-:W-:Y:S04] IMAD.WIDE.U32 R44, R16, UR10, R44 ;
    [B------:R-:W-:Y:S04] IMAD.WIDE.U32 R46, R16, R18, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P2, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P2 BRA L_k ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean, arch="sm_120").findings == []


# ===========================================================================
# 7. SK-P1-4: COM-013 (128-Bit Quad URF UR[4k:4k+3], UR >> 2) & Allocators
# ===========================================================================


def test_com_013_urf_128b_quad_conflict_and_quad_allocators() -> None:
    engine = _offline_engine(rules={"COM-013"})

    # Positive: 2-quad UIADD3 (Q2+Q3) and 3-quad UIMAD.WIDE (Q10+Q12+Q14)
    bad = """
.entry urf_multi_quad
    [B------:R-:W-:Y:S04] UIADD3 UR20, UP0, UPT, UR10, UR12, UR10 ;
    [B------:R-:W-:Y:S04] UIMAD.WIDE UR42, UR50, UR56, UR42 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(bad, arch="sm_120")
    assert len(rep.findings) == 1
    f = rep.findings[0]
    assert f.rule_id == "COM-013"
    assert f.severity == "high"  # 3-quad op present!
    assert f.metadata["kind"] == "urf_128b_quad_conflict"
    assert f.metadata["two_quad_count"] == 1
    assert f.metadata["three_quad_count"] == 1
    assert f.metadata["max_quads"] == 3

    # Clean negative: all sources co-located inside a SINGLE 128-bit quad (UR4, UR6, UR7 -> Q1 = {4..7}!)
    # (Crucial #024 vs #020 discriminator: UR4 and UR6 span two 64-bit pairs, yet sit in 1 single 128-bit quad!)
    clean = """
.entry urf_single_quad_clean
    [B------:R-:W-:Y:S04] UIADD3 UR20, UP0, UPT, UR4, UR6, UR7 ;
    [B------:R-:W-:Y:S04] UIMAD.WIDE.U32 UR16, UR37, UR36, UR38 ;
    [B------:R-:W-:Y:S04] ULOP3.LUT UR24, UR8, UR11, URZ, 0x96, !UPT ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean, arch="sm_120").findings == []

    # Verify SymbolicRegs.ur_quad & pipeline.py quad co-allocation helpers
    regs = SymbolicRegs()
    regs.ur(name="pad")  # UR0
    q_regs = regs.ur_quad("a", "b", "c", "d")
    assert [r.index for r in q_regs] == [4, 5, 6, 7]
    assert len({r.index >> 2 for r in q_regs}) == 1

    k_alloc = parse_frozen_sass(
        """
.entry alloc_k
    [B------:R-:W-:Y:S04] UMOV UR8, 0x1 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    )[0]
    # Q2 = {8, 9, 10, 11}; UR8 is used, so prefer_quad=2 should return UR9 (scalar) and UR10 (pair)!
    assert find_free_ur(k_alloc, prefer_quad=2) == 9
    assert find_free_ur_pair(k_alloc, prefer_quad=2) == 10
    assert find_free_ur_quad(k_alloc, min_ur=8) == 12


# ===========================================================================
# 8. SK-P1-3 (S103-002 LDS.128 Caveat), SK-P1-5 (cubit path), SK-P2-1 (2.78x)
# ===========================================================================


def test_s103_002_lds128_caveat_cubit_bridge_priority_and_p2_updates() -> None:
    engine = _offline_engine(rules={"S103-002"})

    # S103-002 with LDS.128 + only dead Y=0 FFMA2 (no loop-invariant UR hoist):
    # must warn about -3.7% h0->h1 regression and NOT recommend naive reuse-inject!
    lds128_dead_y0 = """
.entry ffma2_lds128_y0
L_k:
    [B------:R-:W0:Y:S02] LDS.128 R4, [R2] ;
    [B------:R-:W0:Y:S02] LDS.128 R8, [R2+0x10] ;
    [B0-----:R-:W-:-:S02] FFMA2 R16, R4.F32x2.HI_LO.reuse, R8.F32x2.HI_LO, R16.F32x2.HI_LO ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_k ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(lds128_dead_y0, arch="sm_103a")
    assert len(rep.findings) == 1
    f = rep.findings[0]
    assert f.metadata["has_lds128_context"] is True
    assert f.metadata["lds128_h0_h1_caveat"] is True
    assert "-3.7%" in f.detail
    assert f.recommended_pass is None

    # SK-P1-5: /workspace/cubit/tables precedes /root/workspace/cubit/tables in fallback list
    cand_dirs = _candidate_table_dirs(module=None)
    ws_path = Path("/workspace/cubit/tables")
    root_ws_path = Path("/root/workspace/cubit/tables")
    assert ws_path in cand_dirs and root_ws_path in cand_dirs
    assert cand_dirs.index(ws_path) < cand_dirs.index(root_ws_path)

    # SK-P2-1: ldtm_16x256b_cliff updated to 2.78x & 60-rule RD1-RD14 engine docstring
    # (RD8 +4, RD9 +3, RD10+RD11+RD12 +14, RD13 +4: COM-024..027, RD14 +4: COM-028..031)
    l103 = load_laws("sm_103a")
    assert l103["s103_004"]["ldtm_16x256b_cliff"] == pytest.approx(2.78)
    assert "60 Blackwell" in (AuditEngine.__doc__ or "")
    assert "RD1-RD14" in (AuditEngine.__doc__ or "")
