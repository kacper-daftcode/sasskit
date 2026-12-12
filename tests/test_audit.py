"""Comprehensive offline unit tests for all 17 audit rules (positive + clean negative),
TOML laws/profiles, report formatters, AuditPlan, and end-to-end CLI.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from sasskit.audit.engine import AuditEngine, load_laws, load_profile
from sasskit.audit.report import format_json, format_markdown, format_terminal
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.cli import main as cli_main


def _offline_engine(*, rules: set[str] | None = None) -> AuditEngine:
    """Create an AuditEngine deterministic & offline (no cubit subprocesses)."""
    bridge = CubitBridge(module=None, allow_cli_fallback=False)
    bridge._explicit_module = True
    bridge._mod = None
    return AuditEngine(bridge=bridge, enabled_rules=rules)


# ---------------------------------------------------------------------------
# TOML Rules & Profiles Sanity
# ---------------------------------------------------------------------------

def test_toml_laws_and_profiles_load() -> None:
    l120 = load_laws("sm_120")
    assert l120["s120_001"]["threshold_ratio"] == pytest.approx(0.33)
    assert l120["s120_005"]["icache_cliff_bytes"] == 131072
    assert l120["common"]["spill_cliff_multiplier"] == pytest.approx(3.25)

    l103 = load_laws("sm_103a")
    assert l103["common"]["spill_cliff_multiplier"] == pytest.approx(5.04)
    assert l103["common"]["spill_cliff_smem_bytes"] == 229376
    assert l103["common"]["spill_cliff_regs"] == 56
    assert l103["s103_003"]["gold_hw_cy_per_ex2"] == pytest.approx(5.46)
    assert l103["s103_004"]["ldtm_16x256b_cliff"] == pytest.approx(2.25)
    assert l103["s103_004"]["sttm_16x256b_cliff"] == pytest.approx(3.24)

    for prof_name in (
        "sm120_llm_decode",
        "sm120_crypto_int",
        "b300_attn_tcgen05",
        "b300_coexec_polite",
        "b300_megavm_nvlop",
    ):
        prof = load_profile(prof_name)
        assert prof["profile"]["name"] == prof_name
        assert len(prof["passes"]["enabled"]) >= 2


# ---------------------------------------------------------------------------
# COM-001: Granule Regcount Gap
# ---------------------------------------------------------------------------

def test_com_001_regcount_gap_positive_and_negative() -> None:
    engine = _offline_engine(rules={"COM-001"})

    # Positive: regcount=64, only ~4 live GPRs -> fits in granule 8 (saves 56 regs)
    bad = """
.entry reg_gap
    .regcount 64
    [B------:R-:W-:-:S01] MOV R0, 0x1 ;
    [B------:R-:W-:-:S01] MOV R1, 0x2 ;
    [B------:R-:W-:-:S04] IADD3 R2, PT, PT, R0, R1, RZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(bad, arch="sm_120")
    assert len(rep.findings) == 1
    f = rep.findings[0]
    assert f.rule_id == "COM-001"
    assert f.recommended_pass == "rewrite:reg-rescue"
    assert f.metadata["declared_regcount"] == 64
    assert f.metadata["needed_granule"] < 64

    # Also verify cubit.ra_full watermark takes precedence when supplied
    rep_ra = engine.audit_sass(
        bad,
        arch="sm_120",
        ra_reports={"reg_gap": {"name": "reg_gap", "full": {"r_watermark": 30}}},
    )
    assert rep_ra.findings[0].metadata["liveness_source"] == "cubit_ra_full"
    assert rep_ra.findings[0].metadata["needed_granule"] == 32  # (30 + 2) rounded to 8 == 32

    # Clean negative: regcount=16, peak_live=14 -> (14+2)=16 == regcount -> 0 findings
    clean = """
.entry reg_tight
    .regcount 16
    [B------:R-:W-:-:S01] MOV R0, 0x1 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_clean = engine.audit_sass(
        clean,
        arch="sm_120",
        ra_reports={"reg_tight": {"name": "reg_tight", "full": {"r_watermark": 14}}},
    )
    assert rep_clean.findings == []

    # Calibration fix: regcount=255 (hardware ceiling for 256 granule) must never emit 0 granule(s)
    ceiling_255 = """
.entry reg_ceiling_255
    .regcount 255
    [B------:R-:W-:-:S01] MOV R0, 0x1 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    # peak_live_r=247 -> needed_granule=256 == declared_granule=256 -> 0 granules saved -> 0 findings
    rep_255_same = engine.audit_sass(
        ceiling_255,
        arch="sm_120",
        ra_reports={"reg_ceiling_255": {"name": "reg_ceiling_255", "full": {"r_watermark": 247}}},
    )
    assert rep_255_same.findings == []

    # peak_live_r=246 -> needed_granule=248 vs declared_granule=256 -> granules_saved == 1 (never 0!)
    rep_255_one = engine.audit_sass(
        ceiling_255,
        arch="sm_120",
        ra_reports={"reg_ceiling_255": {"name": "reg_ceiling_255", "full": {"r_watermark": 246}}},
    )
    assert len(rep_255_one.findings) == 1
    assert rep_255_one.findings[0].metadata["declared_granule"] == 256
    assert rep_255_one.findings[0].metadata["granules_saved"] == 1
    assert "0 granule(s)" not in rep_255_one.findings[0].detail


# ---------------------------------------------------------------------------
# COM-002: L1/SMEM Unified Spill Cliff + setmaxnreg CFG-merge Trap
# ---------------------------------------------------------------------------

def test_com_002_spill_cliff_and_setmaxnreg_positive_and_negative() -> None:
    engine = _offline_engine(rules={"COM-002"})

    # Positive 1: B300 5.04x unified L1/SMEM spill cliff (>= 224 KB SMEM & > 56 regs)
    b300_cliff = """
.entry b300_spill
    .regcount 72
    .shared .align 16 smem[233472]
L_loop:
    [B------:R-:W0:Y:S02] LDL R10, [R1+0x0] ;
    [B------:R-:W0:Y:S02] LDL R11, [R1+0x4] ;
    [B0-----:R-:W-:Y:S04] IADD3 R12, PT, PT, R10, R11, RZ ;
    [B------:R0:W-:Y:S02] STL [R1+0x8], R12 ;
    [B------:R0:W-:Y:S02] STL [R1+0xc], R10 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R12, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_loop ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(b300_cliff, arch="sm_103a")
    assert len(rep.findings) == 1
    assert rep.findings[0].rule_id == "COM-002"
    assert rep.findings[0].severity == "critical"
    assert rep.findings[0].metadata["in_cliff_zone"] is True
    assert rep.findings[0].metadata["cliff_multiplier"] == pytest.approx(5.04)

    # Positive 2: ptxas 13.3 USETMAXREG + BAR.SYNC CFG-merge trap (#014)
    setmax_trap = """
.entry setmax_spill
    .regcount 168
    .shared smem[16384]
    [B------:R-:W-:-:S01] USETMAXREG.DEC 0x28 ;
    [B------:R-:W-:-:S06] BAR.SYNC 0x0 ;
    [B------:R-:W0:Y:S02] STL [R1+0x0], R4 ;
    [B------:R-:W0:Y:S02] STL [R1+0x4], R5 ;
    [B------:R-:W0:Y:S02] LDL R4, [R1+0x0] ;
    [B------:R-:W0:Y:S02] LDL R5, [R1+0x4] ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_smr = engine.audit_sass(setmax_trap, arch="sm_103a")
    kinds = {f.metadata["kind"] for f in rep_smr.findings}
    assert "setmaxnreg_cfg_merge_trap" in kinds

    # Clean negative: high SMEM, high regs, ZERO spills
    clean = """
.entry b300_no_spill
    .regcount 72
    .shared .align 16 smem[233472]
L_loop:
    [B------:R-:W-:Y:S04] IADD3 R10, PT, PT, R10, 0x1, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R10, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_loop ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean, arch="sm_103a").findings == []


# ---------------------------------------------------------------------------
# COM-003: Over-stalled ALU / Guard vs Silicon Floor
# ---------------------------------------------------------------------------

def test_com_003_overstalled_alu_positive_and_negative() -> None:
    engine = _offline_engine(rules={"COM-003"})

    # Positive: dependent IADD3 stalled at S09 (floor 4 -> +5 excess each)
    overstalled = """
.entry overstall_k
L_loop:
    [B------:R-:W-:-:S09] IADD3 R4, PT, PT, R4, 0x1, RZ ;
    [B------:R-:W-:-:S09] IADD3 R5, PT, PT, R4, 0x2, RZ ;
    [B------:R-:W-:-:S09] IADD3 R6, PT, PT, R5, 0x3, RZ ;
    [B------:R-:W-:-:S13] ISETP.LT.AND P0, PT, R6, 0x100, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_loop ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(overstalled, arch="sm_103a")
    assert len(rep.findings) == 1
    assert rep.findings[0].rule_id == "COM-003"
    assert rep.findings[0].metadata["total_excess_cycles"] >= 10

    # Clean negative: stalls right at silicon floors (IADD3->IADD3 S04, ISETP->@P S13)
    tight = """
.entry tight_k
L_loop:
    [B------:R-:W-:-:S04] IADD3 R4, PT, PT, R4, 0x1, RZ ;
    [B------:R-:W-:-:S04] IADD3 R5, PT, PT, R4, 0x2, RZ ;
    [B------:R-:W-:-:S04] IADD3 R6, PT, PT, R5, 0x3, RZ ;
    [B------:R-:W-:-:S13] ISETP.LT.AND P0, PT, R6, 0x100, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_loop ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(tight, arch="sm_103a").findings == []


# ---------------------------------------------------------------------------
# COM-004: Dead .reuse (Y=0) & Missing .reuse
# ---------------------------------------------------------------------------

def test_com_004_dead_and_missing_reuse_positive_and_negative() -> None:
    engine = _offline_engine(rules={"COM-004"})

    # Positive 1: Dead .reuse (Y=0)
    dead_reuse = """
.entry dead_reuse_k
L_loop:
    [B------:R-:W-:-:S01] FFMA R10, R4.reuse, R5, R10 ;
    [B------:R-:W-:-:S01] FFMA R11, R4.reuse, R6, R11 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R8, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_loop ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_dead = engine.audit_sass(dead_reuse, arch="sm_120")
    assert any(f.metadata.get("kind") == "dead_reuse" and f.metadata["dead_count"] == 2 for f in rep_dead.findings)

    # Positive 2: Missing .reuse on repeated reads of R4
    missing_reuse = """
.entry missing_reuse_k
L_loop:
    [B------:R-:W-:Y:S01] FFMA R10, R4, R5, R10 ;
    [B------:R-:W-:Y:S01] FFMA R11, R4, R6, R11 ;
    [B------:R-:W-:Y:S01] FFMA R12, R4, R7, R12 ;
    [B------:R-:W-:Y:S01] FFMA R13, R4, R8, R13 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R9, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_loop ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_miss = engine.audit_sass(missing_reuse, arch="sm_120")
    assert any(f.metadata.get("kind") == "missing_reuse" and f.metadata["opportunity_count"] >= 3 for f in rep_miss.findings)

    # Clean negative: Y=1 on every .reuse and every repeated source marked .reuse
    clean = """
.entry clean_reuse_k
L_loop:
    [B------:R-:W-:Y:S01] FFMA R10, R4.reuse, R5, R10 ;
    [B------:R-:W-:Y:S01] FFMA R11, R4.reuse, R6, R11 ;
    [B------:R-:W-:Y:S01] FFMA R12, R4.reuse, R7, R12 ;
    [B------:R-:W-:Y:S01] FFMA R13, R4, R8, R13 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R9, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_loop ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean, arch="sm_120").findings == []


# ---------------------------------------------------------------------------
# COM-005: Scoreboard Pressure / Phantom RB / Barrier Starvation
# ---------------------------------------------------------------------------

def test_com_005_scoreboard_pressure_positive_and_negative() -> None:
    engine = _offline_engine(rules={"COM-005"})

    # Positive: phantom @!PT LDS RZ pad + unbatched loads
    bad = """
.entry sb_starved
L_loop:
    [B------:R-:W0:Y:S02] LDG.E R4, desc[UR4][R2.64] ;
    [B0-----:R-:W-:Y:S01] IADD3 R10, PT, PT, R10, R4, RZ ;
    [B------:R-:W1:Y:S02] LDG.E R5, desc[UR4][R2.64+0x4] ;
    [B-1----:R-:W-:Y:S01] IADD3 R10, PT, PT, R10, R5, RZ ;
    [B------:R-:W2:Y:S02] LDG.E R6, desc[UR4][R2.64+0x8] ;
    [B--2---:R-:W-:Y:S01] IADD3 R10, PT, PT, R10, R6, RZ ;
    [B------:R-:W3:Y:S02] LDG.E R7, desc[UR4][R2.64+0xc] ;
    [B---3--:R-:W-:Y:S01] IADD3 R10, PT, PT, R10, R7, RZ ;
    [B------:R4:W-:Y:S01] @!PT LDS RZ, [R0] ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R10, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_loop ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(bad, arch="sm_120")
    assert len(rep.findings) == 1
    f = rep.findings[0]
    assert f.rule_id == "COM-005"
    assert len(f.metadata["phantom_lds_indices"]) == 1
    assert f.metadata["unbatched_ratio"] == pytest.approx(1.0)

    # Clean negative: batched loads sharing W0, single wait, no phantom pads
    clean = """
.entry sb_batched
L_loop:
    [B------:R-:W0:Y:S01] LDG.E R4, desc[UR4][R2.64] ;
    [B------:R-:W0:Y:S01] LDG.E R5, desc[UR4][R2.64+0x4] ;
    [B------:R-:W0:Y:S01] LDG.E R6, desc[UR4][R2.64+0x8] ;
    [B------:R-:W0:Y:S02] LDG.E R7, desc[UR4][R2.64+0xc] ;
    [B------:R-:W-:Y:S01] IADD3 R2, PT, PT, R2, 0x10, RZ ;
    [B------:R-:W-:Y:S01] IADD3 R9, PT, PT, R9, 0x1, RZ ;
    [B0-----:R-:W-:Y:S04] IADD3 R10, PT, PT, R4, R5, R10 ;
    [B------:R-:W-:Y:S04] IADD3 R10, PT, PT, R6, R7, R10 ;
    [B------:R-:W-:-:S13] ISETP.LT.AND P0, PT, R9, 0x40, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_loop ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean, arch="sm_120").findings == []


# ---------------------------------------------------------------------------
# COM-006: Silent Traps & OPEX (all 4 sub-traps + clean negative)
# ---------------------------------------------------------------------------

def test_com_006_silent_traps_positive_and_negative() -> None:
    engine = _offline_engine(rules={"COM-006"})

    # Positive: OPEX + CS2R pair clobber + LDCU.256 + ISETP.GE in QMMA loop on SM120
    traps = """
.entry trap_house
    [B------:R-:W-:-:S01] MOV R21, 0x42 ;
    [B------:R-:W-:-:S06] CS2R R20, SR_CLOCKLO ;
    [B------:R-:W-:-:S01] IADD3 R22, PT, PT, R20, R21, RZ ;
    [B------:R-:W0:Y:S02] LDCU.256 UR8, c[0x0][0x100] ;
L_qmma:
    [B------:R-:W-:-:S15] QMMA.SF.16832.F32.E4M3.E4M3.E8 R28, R16, R12, R28, R14, R14, URZ ;
    [B------:R-:W-:Y:S13] ISETP.GE.AND P0, PT, R22, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_qmma ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(traps, arch="sm_120")
    found_traps = {f.metadata["trap"] for f in rep.findings}
    assert found_traps == {
        "opex_stall_yield",
        "cs2r_pair_clobber",
        "ldcu_256_xid13",
        "isetp_ge_in_qmma_loop",
    }
    assert all(f.severity == "critical" for f in rep.findings)

    # Clean negative: CS2R.32 (no pair clobber), dead R21, S13 without Y, LDCU.64, ISETP.LT in QMMA
    clean = """
.entry trap_free
    [B------:R-:W-:-:S01] MOV R21, 0x42 ;
    [B------:R-:W-:-:S06] CS2R.32 R20, SR_CLOCKLO ;
    [B------:R-:W-:-:S01] IADD3 R22, PT, PT, R20, R21, RZ ;
    [B------:R-:W0:Y:S02] LDCU.64 UR8, c[0x0][0x100] ;
L_qmma:
    [B------:R-:W-:-:S15] QMMA.SF.16832.F32.E4M3.E4M3.E8 R28, R16, R12, R28, R14, R14, URZ ;
    [B------:R-:W-:-:S13] ISETP.LT.AND P0, PT, R22, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_qmma ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean, arch="sm_120").findings == []

    # Calibration fix: CS2R R6, SR_CLOCKLO where R7 is defined BY CS2R and read AFTER (including across a loop)
    # must produce 0 COM-006 false positives!
    cs2r_read_after = """
.entry cs2r_clock_clean
L_loop:
    [B------:R-:W-:-:S06] CS2R R6, SR_CLOCKLO ;
    [B------:R-:W-:-:S06] IADD3 R8, PT, PT, R6, R7, RZ ;
    [B------:R-:W-:-:S06] CS2R R32, SRZ ;
    [B------:R-:W-:-:S06] IADD3 R9, PT, PT, R32, R33, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R8, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_loop ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(cs2r_read_after, arch="sm_120").findings == []

    # Opaque __raw__ instruction words (e.g. Triton 3.7.0 BF16 __raw__0x...7223)
    raw_kernel = """
.entry triton_bf16_raw
    [B------:R-:W3:Y:S02] LDG.E R4, desc[UR4][R2.64] ;
    __raw__0x008fc8000006000b0000000c0c0b7223 ;
    __raw__0x008fc8000006000b0000000c0c0b7223 ;
    [B---3--:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_raw = engine.audit_sass(raw_kernel, arch="sm_120")
    assert len(rep_raw.findings) == 1
    f_raw = rep_raw.findings[0]
    assert f_raw.rule_id == "COM-006"
    assert f_raw.severity == "high"
    assert f_raw.title == "Opaque __raw__ Instructions Block Barrier Reallocation"
    assert f_raw.insn_indices == [1, 2]
    assert f_raw.metadata["trap"] == "opaque_raw_insn"
    assert f_raw.metadata["count"] == 2
    assert "__raw__0x008fc8000006000b0000000c0c0b7223" in f_raw.metadata["sample_opcodes"]


# ---------------------------------------------------------------------------
# S120-001: Port B Overload (LOP3 + PRMT > 33% in 8..32 op window)
# ---------------------------------------------------------------------------

def test_s120_001_port_b_overload_positive_and_negative() -> None:
    engine = _offline_engine(rules={"S120-001"})

    # Positive: 6/10 = 60% Port B with LOP3 mask (SGXT candidate) + PRMT 16b (HADD2 candidate)
    bad = """
.entry port_b_hot
L_loop:
    [B------:R-:W-:Y:S01] LOP3.LUT R4, R10, 0xff, RZ, 0xc0, !PT ;
    [B------:R-:W-:Y:S01] LOP3.LUT R5, R11, 0xffff, RZ, 0xc0, !PT ;
    [B------:R-:W-:Y:S01] PRMT R6, R12, 0x5410, R13 ;
    [B------:R-:W-:Y:S01] LOP3.LUT R7, R14, R15, RZ, 0x96, !PT ;
    [B------:R-:W-:Y:S01] PRMT R8, R16, 0x7632, R17 ;
    [B------:R-:W-:Y:S01] LOP3.LUT R9, R18, 0x1f, RZ, 0xc0, !PT ;
    [B------:R-:W-:Y:S01] IADD3 R20, PT, PT, R4, R5, R6 ;
    [B------:R-:W-:Y:S01] IADD3 R21, PT, PT, R7, R8, R9 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R20, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_loop ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(bad, arch="sm_120")
    assert len(rep.findings) == 1
    f = rep.findings[0]
    assert f.rule_id == "S120-001"
    assert f.recommended_pass == "rewrite:sm120-port-balance"
    assert f.metadata["max_port_b_ratio"] > 0.33
    assert len(f.metadata["lop3_mask_candidates"]) == 3
    assert len(f.metadata["prmt_hadd2_candidates"]) == 2

    # Clean negative: 2/10 = 20% Port B (<= 33%)
    clean = """
.entry port_b_balanced
L_loop:
    [B------:R-:W-:Y:S01] SGXT.U32 R4, R10, 0x8 ;
    [B------:R-:W-:Y:S01] IADD3 R5, PT, PT, R4, R11, RZ ;
    [B------:R-:W-:Y:S01] LOP3.LUT R6, R5, R12, RZ, 0x96, !PT ;
    [B------:R-:W-:Y:S01] IMAD R7, R6, 0x3, R13 ;
    [B------:R-:W-:Y:S01] SHF.R.U32.HI R8, RZ, 0x4, R7 ;
    [B------:R-:W-:Y:S01] HADD2.H1H1A R9, R14, R15 ;
    [B------:R-:W-:Y:S01] LOP3.LUT R10, R8, R9, RZ, 0x3c, !PT ;
    [B------:R-:W-:Y:S01] IADD3 R20, PT, PT, R10, R20, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R20, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_loop ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean, arch="sm_120").findings == []


# ---------------------------------------------------------------------------
# S120-002: Missing .ENL2 on LDG.E.EF.{64,128}
# ---------------------------------------------------------------------------

def test_s120_002_missing_enl2_positive_and_negative() -> None:
    engine = _offline_engine(rules={"S120-002"})

    bad = """
.entry gemv_bug
    [B------:R-:W0:Y:S02] LDG.E.EF.128 R4, desc[UR4][R2.64] ;
    [B------:R-:W0:Y:S02] LDG.E.EF.64 R8, desc[UR4][R2.64+0x10] ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(bad, arch="sm_120")
    assert len(rep.findings) == 1
    assert rep.findings[0].rule_id == "S120-002"
    assert rep.findings[0].insn_indices == [0, 1]
    assert rep.findings[0].recommended_pass == "rewrite:l2-policy --fix-enl2"

    clean = """
.entry gemv_fixed
    [B------:R-:W0:Y:S02] LDG.E.EF.ENL2.128 R4, desc[UR4][R2.64] ;
    [B------:R-:W0:Y:S02] LDG.E.EF.ENL2.64 R8, desc[UR4][R2.64+0x10] ;
    [B------:R-:W0:Y:S02] LDG.E.128 R12, desc[UR4][R2.64+0x20] ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean, arch="sm_120").findings == []


# ---------------------------------------------------------------------------
# S120-003: Streaming LDG/LDGSTS without L2::evict_first (0x12f00000)
# ---------------------------------------------------------------------------

def test_s120_003_streaming_evict_first_positive_and_negative() -> None:
    engine = _offline_engine(rules={"S120-003"})

    bad = """
.entry decode_stream
L_w:
    [B------:R-:W0:Y:S01] LDG.E.128 R4, desc[UR4][R2.64] ;
    [B------:R-:W0:Y:S01] LDG.E.128 R8, desc[UR4][R2.64+0x10] ;
    [B------:R-:W0:Y:S01] LDGSTS.E.BYPASS.128 [R20], desc[UR4][R2.64+0x20], PT ;
    [B------:R-:W0:Y:S02] LDG.E.128 R12, desc[UR4][R2.64+0x30] ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_w ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(bad, arch="sm_120")
    assert len(rep.findings) == 1
    assert rep.findings[0].rule_id == "S120-003"
    assert rep.findings[0].metadata["missing_ef_count"] == 4

    clean = """
.entry decode_stream_ef
    [B------:R-:W-:-:S01] UMOV UR6, 0x12f00000 ;
    [B------:R-:W-:-:S01] UMOV UR7, URZ ;
L_w:
    [B------:R-:W0:Y:S01] LDG.E.128 R4, desc[UR6][R2.64] ;
    [B------:R-:W0:Y:S01] LDG.E.128 R8, desc[UR6][R2.64+0x10] ;
    [B------:R-:W0:Y:S01] LDGSTS.E.BYPASS.128 [R20], desc[UR6][R2.64+0x20], PT ;
    [B------:R-:W0:Y:S02] LDG.E.EF.ENL2.128 R12, desc[UR4][R2.64+0x30] ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_w ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean, arch="sm_120").findings == []


# ---------------------------------------------------------------------------
# S120-004: Warp-Spec HMMA Yield Polarization
# ---------------------------------------------------------------------------

def test_s120_004_hmma_yield_polarization_positive_and_negative() -> None:
    engine = _offline_engine(rules={"S120-004"})

    bad = """
.entry ws_cta
    [B------:R-:W-:-:S05] @P1 BRA L_alu ;
L_mma:
    [B------:R-:W-:-:S15] HMMA.16816.F32 R16, R4, R8, R16 ;
    [B------:R-:W-:-:S15] HMMA.16816.F32 R20, R4, R10, R20 ;
    [B------:R-:W-:-:S05] @P0 BRA L_mma ;
    [B------:R-:W-:-:S05] EXIT ;
L_alu:
    [B------:R-:W-:-:S01] IADD3 R4, PT, PT, R4, 0x1, RZ ;
    [B------:R-:W-:-:S01] IADD3 R5, PT, PT, R5, 0x1, RZ ;
    [B------:R-:W-:-:S01] IADD3 R6, PT, PT, R6, 0x1, RZ ;
    [B------:R-:W-:-:S01] IADD3 R7, PT, PT, R7, 0x1, RZ ;
    [B------:R-:W-:-:S05] @P2 BRA L_alu ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(bad, arch="sm_120")
    assert len(rep.findings) == 1
    assert rep.findings[0].rule_id == "S120-004"
    assert rep.findings[0].metadata["hmma_y0_count"] == 2
    assert rep.findings[0].recommended_pass == "rewrite:ws-yield-polarize"

    clean = bad.replace("[B------:R-:W-:-:S15] HMMA", "[B------:R-:W-:Y:S08] HMMA")
    assert engine.audit_sass(clean, arch="sm_120").findings == []


# ---------------------------------------------------------------------------
# S120-005: L1 I-Cache Cliff (> 128 KB / 8,192 insns)
# ---------------------------------------------------------------------------

def test_s120_005_icache_cliff_positive_and_negative() -> None:
    engine = _offline_engine(rules={"S120-005"})

    # Positive: 8,200 insn loop = 131,200 bytes > 131,072 bytes
    body_big = "\n".join("    [B------:R-:W-:Y:S01] IADD3 R4, PT, PT, R4, 0x1, RZ ;" for _ in range(8198))
    big = f".entry huge_loop\nL_top:\n{body_big}\n    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R4, RZ, PT ;\n    [B------:R-:W-:-:S05] @P0 BRA L_top ;\n    [B------:R-:W-:-:S05] EXIT ;\n.endentry\n"
    rep = engine.audit_sass(big, arch="sm_120")
    assert len(rep.findings) == 1
    assert rep.findings[0].rule_id == "S120-005"
    assert rep.findings[0].metadata["loop_bytes"] == 8200 * 16

    # Clean negative: 100 insn loop = 1,600 bytes <= 131,072 bytes
    body_small = "\n".join("    [B------:R-:W-:Y:S01] IADD3 R4, PT, PT, R4, 0x1, RZ ;" for _ in range(98))
    small = f".entry small_loop\nL_top:\n{body_small}\n    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R4, RZ, PT ;\n    [B------:R-:W-:-:S05] @P0 BRA L_top ;\n    [B------:R-:W-:-:S05] EXIT ;\n.endentry\n"
    assert engine.audit_sass(small, arch="sm_120").findings == []


# ---------------------------------------------------------------------------
# S103-001: FFMA2 x {IMAD, IMAD.MOV.U32, HFMA2/HADD2/HMUL2} d=1 Anti-Pairing
# ---------------------------------------------------------------------------

def test_s103_001_ffma2_anti_pairing_positive_and_negative() -> None:
    engine = _offline_engine(rules={"S103-001"})

    bad = """
.entry flashmla_rescale
L_o:
    [B------:R-:W-:Y:S02] FFMA2 R16, R4.F32x2.HI_LO, R8.F32x2.HI_LO, R16.F32x2.HI_LO ;
    [B------:R-:W-:Y:S02] IMAD R30, R31, 0x10, R32 ;
    [B------:R-:W-:Y:S02] FMUL2 R18, R6.F32x2.HI_LO, R10.F32 ;
    [B------:R-:W-:Y:S02] IMAD.MOV.U32 R33, RZ, RZ, R34 ;
    [B------:R-:W-:Y:S02] FADD2 R20, R12.F32x2.HI_LO, R14.F32x2.HI_LO ;
    [B------:R-:W-:Y:S02] HFMA2 R36, R38, R40, R36 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R30, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_o ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(bad, arch="sm_103a")
    assert len(rep.findings) == 1
    m = rep.findings[0].metadata
    # Pairs: (0,1) FFMA2->IMAD arith, (1,2) IMAD arith->FMUL2, (2,3) FMUL2->IMAD.MOV,
    #        (3,4) IMAD.MOV->FADD2, (4,5) FADD2->HFMA2 => 5 total!
    assert m["imad_arith_count"] == 2
    assert m["imad_mov_count"] == 2
    assert m["hfma2_family_count"] == 1
    assert m["total_collisions"] == 5

    # Clean negative: FFMA2 separated from IMAD by LOP3 / MUFU.EX2 / SHF
    clean = """
.entry flashmla_clean
L_o:
    [B------:R-:W-:Y:S02] FFMA2 R16, R4.F32x2.HI_LO, R8.F32x2.HI_LO, R16.F32x2.HI_LO ;
    [B------:R-:W0:Y:S04] MUFU.EX2 R20, R16 ;
    [B------:R-:W-:Y:S02] IMAD R30, R31, 0x10, R32 ;
    [B------:R-:W-:Y:S01] LOP3.LUT R35, R30, 0xff, RZ, 0xc0, !PT ;
    [B------:R-:W-:Y:S02] FMUL2 R18, R6.F32x2.HI_LO, R10.F32 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R30, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_o ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean, arch="sm_103a").findings == []


# ---------------------------------------------------------------------------
# S103-002: FFMA2_R_R_R_R 6-Read RF Port Wall + Loop-Invariant UR Hoist
# ---------------------------------------------------------------------------

def test_s103_002_ffma2_rf_wall_positive_and_negative() -> None:
    engine = _offline_engine(rules={"S103-002"})

    # Positive: 3 distinct non-RZ GPR sources, R8 is loop-invariant -> UR hoist candidate;
    # second site has dead Y=0 .reuse!
    bad = """
.entry rf_wall_k
L_k:
    [B------:R-:W-:Y:S02] FFMA2 R16, R4.F32x2.HI_LO, R8.F32x2.HI_LO, R16.F32x2.HI_LO ;
    [B------:R-:W-:-:S02] FFMA2 R18, R6.F32x2.HI_LO.reuse, R8.F32x2.HI_LO, R18.F32x2.HI_LO ;
    [B------:R-:W-:Y:S02] LDG.E.64 R4, desc[UR4][R2.64] ;
    [B------:R-:W-:Y:S02] LDG.E.64 R6, desc[UR4][R2.64+0x8] ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_k ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(bad, arch="sm_103a")
    assert len(rep.findings) == 1
    f = rep.findings[0]
    assert f.rule_id == "S103-002"
    assert f.metadata["rf_wall_count"] == 2
    assert f.metadata["dead_reuse_sites"] == [1]
    assert "R8" in f.metadata["ur_hoist_candidates"][0]
    assert f.recommended_pass == "rewrite:b300-ffma2-ur"

    # Clean negative: FFMA2_R_R_UR_R + FFMA2 with effective Y=1 .reuse
    clean = """
.entry rf_clean_k
L_k:
    [B------:R-:W-:Y:S02] FFMA2 R16, R4.F32x2.HI_LO, UR8, R16.F32x2.HI_LO ;
    [B------:R-:W-:Y:S02] FFMA2 R18, R6.F32x2.HI_LO.reuse, R10.F32x2.HI_LO, R18.F32x2.HI_LO ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_k ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean, arch="sm_103a").findings == []


# ---------------------------------------------------------------------------
# S103-003: Softmax MUFU.EX2 Pacing (+ Golden FA4 5.46 cy/EX2 Clean Check!)
# ---------------------------------------------------------------------------

def test_s103_003_ex2_pacing_and_bf16x2_and_golden_fa4_clean() -> None:
    engine = _offline_engine(rules={"S103-003"})

    # Positive 1: back-to-back S>=6 EX2 clusters & high cy/EX2
    bad_pacing = """
.entry bad_softmax
L_sm:
    [B------:R-:W0:Y:S08] MUFU.EX2 R10, R4 ;
    [B------:R-:W0:Y:S08] MUFU.EX2 R11, R5 ;
    [B------:R-:W0:Y:S08] MUFU.EX2 R12, R6 ;
    [B------:R-:W0:Y:S08] MUFU.EX2 R13, R7 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_sm ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_bad = engine.audit_sass(bad_pacing, arch="sm_103a")
    assert len(rep_bad.findings) == 1
    assert rep_bad.findings[0].rule_id == "S103-003"
    assert rep_bad.findings[0].metadata["hw_cy_per_ex2"] > 6.2
    assert len(rep_bad.findings[0].metadata["b2b_s6_indices"]) == 4

    # Positive 2: MUFU.EX2.BF16x2 (-9.86% regression trap)
    bad_bf16 = """
.entry bf16_softmax
    [B------:R-:W0:Y:S04] MUFU.EX2.BF16x2 R10, R4 ;
    [B------:R-:W0:Y:S04] MUFU.EX2.F16x2 R11, R5 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_bf16 = engine.audit_sass(bad_bf16, arch="sm_103a")
    assert len(rep_bf16.findings) == 1
    assert rep_bf16.findings[0].metadata["kind"] == "mufu_ex2_bf16x2"
    assert rep_bf16.findings[0].metadata["regression_pct"] == pytest.approx(-9.86)

    # Golden FA4 CLEAN NEGATIVE: 1x FFMA2 (Y:S01 -> hw=2) : 2x MUFU.EX2 (Y:S04, Y:S04 -> hw=8)
    # repeated 13 times + 12-cy loop tail -> (13*10 + 12) / 26 = 142 / 26 = 5.4615 hw_cy/EX2!
    triples = []
    for i in range(13):
        r_dst = 20 + (i % 4) * 2
        triples.append(f"    [B------:R-:W-:Y:S01] FFMA2 R{r_dst}, R4.F32x2.HI_LO, UR8, R{r_dst}.F32x2.HI_LO ;")
        triples.append(f"    [B------:R-:W0:Y:S04] MUFU.EX2 R{r_dst}, R{r_dst} ;")
        triples.append(f"    [B------:R-:W0:Y:S04] MUFU.EX2 R{r_dst + 1}, R{r_dst + 1} ;")
    golden_fa4 = (
        ".entry fa4_fwd_hdim64_golden\n"
        "L_sm:\n"
        + "\n".join(triples)
        + "\n    [B------:R-:W-:-:S07] ISETP.NE.AND P0, PT, R2, RZ, PT ;\n"
        "    [B------:R-:W-:-:S05] @P0 BRA L_sm ;\n"
        "    [B------:R-:W-:-:S05] EXIT ;\n"
        ".endentry\n"
    )
    rep_gold = engine.audit_sass(golden_fa4, arch="sm_103a")
    assert rep_gold.findings == []


# ---------------------------------------------------------------------------
# S103-004: TMEM Cliffs WITH STSM_T Transpose Context Awareness
# ---------------------------------------------------------------------------

def test_s103_004_tmem_cliffs_and_stsm_transpose_context() -> None:
    engine = _offline_engine(rules={"S103-004"})

    # Positive 1: LDTM/STTM 16x256b WITHOUT STSM_T -> recommend switch_to_32x32b
    no_stsm = """
.entry tmem_cliff
    [B------:R-:W0:Y:S02] LDTM.16dp256bit.x8 R16, tmem[UR4] ;
    [B------:R-:W1:Y:S02] STTM.16x256b.x4 tmem[UR6], R16 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep1 = engine.audit_sass(no_stsm, arch="sm_103a")
    assert len(rep1.findings) == 1
    assert rep1.findings[0].metadata["stsm_transpose_context"] is False
    assert rep1.findings[0].metadata["recommendation"] == "switch_to_32x32b"

    # Positive 2 (STSM_T nuance!): narrow LDTM.16dp256bit.x1 WITH STSM.MT88 -> recommend widen 1x->2x/4x!
    with_stsm_narrow = """
.entry tmem_swap_ab_narrow
L_ep:
    [B------:R-:W0:Y:S02] LDTM.16dp256bit.x1 R16, tmem[UR4] ;
    [B0-----:R-:W-:Y:S02] STSM.16.M88.4.MT88 [R20], R16 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_ep ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep2 = engine.audit_sass(with_stsm_narrow, arch="sm_103a")
    assert len(rep2.findings) == 1
    assert rep2.findings[0].metadata["stsm_transpose_context"] is True
    assert rep2.findings[0].metadata["recommendation"] == "widen_1x_to_2x_4x"
    assert "Do NOT blindly switch to 32x32b" in rep2.findings[0].detail

    # Clean negative (STSM_T nuance!): already-widened LDTM.16dp256bit.x4 WITH STSM.MT88 -> 0 findings!
    with_stsm_wide = with_stsm_narrow.replace("LDTM.16dp256bit.x1", "LDTM.16dp256bit.x4")
    assert engine.audit_sass(with_stsm_wide, arch="sm_103a").findings == []

    # Positive 3: split 16dp32bit_t0_t15 + UTCCP concurrent with UTCQMMA + missing LDTM.MAX.STAT beside FMNMX3
    multi_tmem = """
.entry tmem_multi
L_k:
    [B------:R-:W0:Y:S02] LDTM.16dp32bit_t0_t15.x4 R16, tmem[UR4] ;
    [B------:R-:W-:Y:S02] UTCCP.T.S.4x32dp128bit tmem[UR6], gdesc[UR8] ;
    [B------:R-:W-:Y:S02] UTCQMMA.16832.F8F8.F32 tmem[UR4], gdesc[UR8], gdesc[UR10], idesc[UR12] ;
    [B0-----:R-:W-:Y:S02] FMNMX3 R20, R16, R17, R18, !PT ;
    [B------:R-:W-:Y:S02] FMNMX3 R21, R16, R17, R19, !PT ;
    [B------:R-:W-:Y:S02] FMNMX3 R22, R20, R21, R18, !PT ;
    [B------:R-:W-:Y:S02] FMNMX3 R23, R22, R17, R19, !PT ;
    [B------:R-:W-:Y:S02] FMNMX3 R24, R23, R16, R18, !PT ;
    [B------:R-:W-:Y:S02] FMNMX3 R25, R24, R17, R19, !PT ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_k ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep3 = engine.audit_sass(multi_tmem, arch="sm_103a")
    kinds = {f.metadata["kind"] for f in rep3.findings}
    assert kinds == {"tmem_split_16x32b", "utccp_mma_concurrent", "missing_ldtm_max_stat"}

    # Clean negative: LDTM.32x32b.x32.MAX.STAT, no UTCCP in MMA loop
    clean_tmem = """
.entry tmem_clean
L_k:
    [B------:R-:W-:Y:S02] UTCQMMA.16832.F8F8.F32 tmem[UR4], gdesc[UR8], gdesc[UR10], idesc[UR12] ;
    [B------:R-:W0:Y:S02] LDTM.32x32b.x32.MAX.STAT R16, R50, tmem[UR4] ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_k ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean_tmem, arch="sm_103a").findings == []


# ---------------------------------------------------------------------------
# S103-005: Warp Reduction Tree -> CREDUX
# ---------------------------------------------------------------------------

def test_s103_005_credux_positive_and_negative() -> None:
    engine = _offline_engine(rules={"S103-005"})

    bad = """
.entry warp_max_tree
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R5, R4, 0x10, 0x1f ;
    [B0-----:R-:W-:Y:S04] FMNMX R4, R4, R5, !PT ;
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R5, R4, 0x8, 0x1f ;
    [B0-----:R-:W-:Y:S04] FMNMX R4, R4, R5, !PT ;
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R5, R4, 0x4, 0x1f ;
    [B0-----:R-:W-:Y:S04] FMNMX R4, R4, R5, !PT ;
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R5, R4, 0x2, 0x1f ;
    [B0-----:R-:W-:Y:S04] FMNMX R4, R4, R5, !PT ;
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R5, R4, 0x1, 0x1f ;
    [B0-----:R-:W-:Y:S04] FMNMX R4, R4, R5, !PT ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(bad, arch="sm_103a")
    assert len(rep.findings) == 1
    assert rep.findings[0].rule_id == "S103-005"
    assert rep.findings[0].metadata["stages_count"] == 5
    assert rep.findings[0].metadata["masks"] == [16, 8, 4, 2, 1]
    assert rep.findings[0].recommended_pass == "rewrite:b300-credux"

    # Clean negative: already uses CREDUX
    clean = """
.entry warp_max_credux
    [B------:R-:W0:Y:S02] CREDUX.MAX.F32 R4, R4 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean, arch="sm_103a").findings == []


# ---------------------------------------------------------------------------
# S103-006: Hopper-Legacy K=128 FP32 Promotion Inside FP8 UTCQMMA Loop
# ---------------------------------------------------------------------------

def test_s103_006_hopper_k128_promotion_positive_and_negative() -> None:
    engine = _offline_engine(rules={"S103-006"})

    bad = """
.entry fp8_gemm_hopper_legacy
    .regcount 168
L_k:
    [B------:R-:W-:Y:S02] UTCQMMA.16832.F8F8.F32 tmem[UR4], gdesc[UR8], gdesc[UR10], idesc[UR12] ;
    [B------:R-:W0:Y:S02] LDTM.32x32b.x16 R16, tmem[UR4] ;
    [B0-----:R-:W-:Y:S04] FADD R40, R40, R16 ;
    [B------:R-:W-:Y:S04] FADD R41, R41, R17 ;
    [B------:R-:W-:Y:S04] FFMA R42, R18, R30, R42 ;
    [B------:R-:W-:Y:S04] FFMA R43, R19, R30, R43 ;
    [B------:R0:W-:Y:S02] STL [R1+0x0], R40 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_k ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(bad, arch="sm_103a")
    assert len(rep.findings) == 1
    f = rep.findings[0]
    assert f.rule_id == "S103-006"
    assert f.severity == "high"
    assert f.metadata["fp32_accum_count"] == 4
    assert f.metadata["spill_count"] == 1

    # Clean negative: LDTM + FP32 epilogue happens AFTER the UTCQMMA K-loop!
    clean = """
.entry fp8_gemm_blackwell_native
    .regcount 128
L_k:
    [B------:R-:W-:Y:S02] UTCQMMA.16832.F8F8.F32 tmem[UR4], gdesc[UR8], gdesc[UR10], idesc[UR12] ;
    [B------:R-:W-:Y:S02] UTCQMMA.16832.F8F8.F32 tmem[UR4], gdesc[UR8], gdesc[UR10], idesc[UR12] ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_k ;
    [B------:R-:W0:Y:S02] LDTM.32x32b.x16 R16, tmem[UR4] ;
    [B0-----:R-:W-:Y:S04] FADD R40, R40, R16 ;
    [B------:R-:W-:Y:S04] FADD R41, R41, R17 ;
    [B------:R-:W-:Y:S04] FFMA R42, R18, R30, R42 ;
    [B------:R-:W-:Y:S04] FFMA R43, R19, R30, R43 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean, arch="sm_103a").findings == []


# ---------------------------------------------------------------------------
# Report Formatters + End-to-End CLI (`sasskit audit --json`)
# ---------------------------------------------------------------------------

def test_reports_and_cli_audit_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sample = tmp_path / "sample_b300.frozen.sass"
    sample.write_text(
        """
.target sm_103a
.entry fwd_k512
    .regcount 64
L_loop:
    [B------:R-:W-:Y:S02] FFMA2 R16, R4.F32x2.HI_LO, R8.F32x2.HI_LO, R16.F32x2.HI_LO ;
    [B------:R-:W-:Y:S02] IMAD.MOV.U32 R30, RZ, RZ, R31 ;
    [B------:R-:W0:Y:S04] MUFU.EX2.BF16x2 R20, R16 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R30, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_loop ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
""",
        encoding="utf-8",
    )

    # 1. Direct CLI invocation with bare --json (stdout)
    rc = cli_main(["audit", str(sample), "--arch", "sm_103a", "--json"])
    assert rc == 0
    captured = capsys.readouterr().out
    data = json.loads(captured)
    assert data["schema_version"] == "sasskit-audit-1"
    assert data["arch"] == "sm_103a"
    assert data["kernels_audited"] == ["fwd_k512"]
    rule_ids = {f["rule_id"] for f in data["findings"]}
    assert {"COM-001", "S103-001", "S103-002", "S103-003"} <= rule_ids
    assert "fwd_k512" in data["plans"]
    assert data["plans"]["fwd_k512"]["target_windows"]

    # 2. CLI writing --json file + --markdown file + --fail-on high exit code
    out_json = tmp_path / "audit.json"
    out_md = tmp_path / "audit.md"
    rc_fail = cli_main([
        "audit",
        str(sample),
        "--arch",
        "sm_103a",
        "--json",
        str(out_json),
        "--markdown",
        str(out_md),
        "--fail-on",
        "high",
        "--no-color",
    ])
    assert rc_fail == 1
    assert json.loads(out_json.read_text(encoding="utf-8"))["summary"]["total_findings"] >= 4
    md_text = out_md.read_text(encoding="utf-8")
    assert "# sasskit Audit Report" in md_text
    assert "`S103-001`" in md_text

    # 3. Formatters directly
    engine = _offline_engine()
    rep = engine.audit_file(sample, arch="sm_103a")
    term = format_terminal(rep, color=False)
    assert "sasskit audit" in term and "AuditPlan:" in term
    assert json.loads(format_json(rep))["arch"] == "sm_103a"
    assert "## Audit Plan" in format_markdown(rep)

    # 4. Installed console script / python -m sasskit subprocess check
    proc = subprocess.run(
        [sys.executable, "-m", "sasskit", "audit", str(sample), "--arch", "sm_103a", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    sub_data = json.loads(proc.stdout)
    assert sub_data["kernels_audited"] == ["fwd_k512"]

    # 5. Wave 2 stub subcommand returns clean exit code 2
    rc_stub = cli_main(["rewrite", "dummy.cubin"])
    assert rc_stub == 2


def test_additional_edge_cases_and_binary_so_nvlop_audit_with_mock_cubit(tmp_path: Path) -> None:
    import types

    from conftest import (
        FATBIN_KIND_ELF,
        make_fatbin_container,
        make_host_elf_with_fatbin,
        make_minimal_cubin,
        make_nvlop_json,
    )

    # 1. SM120 3.25x spill cliff
    engine_com2 = _offline_engine(rules={"COM-002"})
    sm120_spill = """
.entry sm120_spill_k
    .regcount 72
    .shared .align 16 smem[81920]
L_loop:
    [B------:R-:W0:Y:S02] LDL R10, [R1+0x0] ;
    [B------:R-:W0:Y:S02] LDL R11, [R1+0x4] ;
    [B0-----:R-:W-:Y:S04] IADD3 R12, PT, PT, R10, R11, RZ ;
    [B------:R0:W-:Y:S02] STL [R1+0x8], R12 ;
    [B------:R0:W-:Y:S02] STL [R1+0xc], R10 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R12, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_loop ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_s120_spill = engine_com2.audit_sass(sm120_spill, arch="sm_120")
    assert len(rep_s120_spill.findings) == 1
    assert rep_s120_spill.findings[0].metadata["cliff_multiplier"] == pytest.approx(3.25)
    assert rep_s120_spill.findings[0].severity == "critical"

    # 2. S120-001 localized 10-op Port B burst inside a 40-op loop (global share = 5/40 = 12.5% <= 33%,
    #    but 10-op sliding window has 5/10 = 50% > 33%!)
    engine_pb = _offline_engine(rules={"S120-001"})
    prefix_alu = ["    [B------:R-:W-:Y:S01] IADD3 R4, PT, PT, R4, 0x1, RZ ;"] * 15
    burst_pb = [
        "    [B------:R-:W-:Y:S01] LOP3.LUT R5, R4, 0xff, RZ, 0xc0, !PT ;",
        "    [B------:R-:W-:Y:S01] IADD3 R6, PT, PT, R5, 0x1, RZ ;",
        "    [B------:R-:W-:Y:S01] LOP3.LUT R7, R6, 0x3f, RZ, 0xc0, !PT ;",
        "    [B------:R-:W-:Y:S01] IADD3 R8, PT, PT, R7, 0x1, RZ ;",
        "    [B------:R-:W-:Y:S01] PRMT R9, R8, 0x5410, R4 ;",
        "    [B------:R-:W-:Y:S01] IADD3 R10, PT, PT, R9, 0x1, RZ ;",
        "    [B------:R-:W-:Y:S01] LOP3.LUT R11, R10, 0x1f, RZ, 0xc0, !PT ;",
        "    [B------:R-:W-:Y:S01] IADD3 R12, PT, PT, R11, 0x1, RZ ;",
        "    [B------:R-:W-:Y:S01] PRMT R13, R12, 0x7632, R10 ;",
        "    [B------:R-:W-:Y:S01] IADD3 R14, PT, PT, R13, 0x1, RZ ;",
    ]
    suffix_alu = ["    [B------:R-:W-:Y:S01] IADD3 R4, PT, PT, R4, 0x1, RZ ;"] * 13
    localized = (
        ".entry local_port_b\nL_top:\n"
        + "\n".join(prefix_alu + burst_pb + suffix_alu)
        + "\n    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R4, RZ, PT ;\n"
        "    [B------:R-:W-:-:S05] @P0 BRA L_top ;\n"
        "    [B------:R-:W-:-:S05] EXIT ;\n.endentry\n"
    )
    rep_local = engine_pb.audit_sass(localized, arch="sm_120")
    assert len(rep_local.findings) == 1
    assert rep_local.findings[0].metadata["max_port_b_ratio"] >= 0.50

    # 3. COM-005 multi-barrier wait saturation (B012---)
    engine_sb = _offline_engine(rules={"COM-005"})
    multi_wait = """
.entry mw_k
L_top:
    [B012---:R-:W-:Y:S01] IADD3 R4, PT, PT, R4, 0x1, RZ ;
    [B-123--:R-:W-:Y:S01] IADD3 R5, PT, PT, R5, 0x1, RZ ;
    [B--234-:R-:W-:Y:S01] IADD3 R6, PT, PT, R6, 0x1, RZ ;
    [B------:R-:W-:Y:S01] IADD3 R7, PT, PT, R7, 0x1, RZ ;
    [B------:R-:W-:Y:S01] IADD3 R8, PT, PT, R8, 0x1, RZ ;
    [B------:R-:W-:Y:S01] IADD3 R9, PT, PT, R9, 0x1, RZ ;
    [B------:R-:W-:Y:S01] IADD3 R10, PT, PT, R10, 0x1, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R4, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_top ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_mw = engine_sb.audit_sass(multi_wait, arch="sm_103a")
    assert len(rep_mw.findings) == 1
    assert len(rep_mw.findings[0].metadata["multiwait_indices"]) == 3

    # 4. End-to-end audit_file on multi-arch .so fatbin + .nvlop using mock PyO3 v2 cubit
    cubin_120 = make_minimal_cubin(0x0600_7802, b"\x01" * 32)
    cubin_103 = make_minimal_cubin(0x0600_6702, b"\x02" * 32)
    fb = make_fatbin_container([
        (FATBIN_KIND_ELF, 120, cubin_120, 0, 0),
        (FATBIN_KIND_ELF, 103, cubin_103, 0, 0),
    ])
    so_path = tmp_path / "libmulti.so"
    so_path.write_bytes(make_host_elf_with_fatbin(fb))

    nvlop_path = tmp_path / "tasklet.nvlop"
    nvlop_path.write_bytes(make_nvlop_json(b"\x00" * 32, name="op_demo", arch="sm_103a", max_regs=64))

    selected: list[str] = []
    mock_cubit = types.SimpleNamespace()
    mock_cubit.select_table = lambda spec: (selected.append(spec), (10, 1))[1]
    mock_cubit.current_table = lambda: selected[-1] if selected else "sm120"
    mock_cubit.cubin_arch = lambda data: "sm_103a" if data == cubin_103 else "sm_120"
    mock_cubit.disassemble_frozen = lambda data, kernel=None, allow_arch_mismatch=False: (
        {
            "k_b300": (
                ".entry k_b300\n"
                "    [B------:R-:W0:Y:S02] LDTM.16dp256bit.x8 R16, tmem[UR4] ;\n"
                "    [B------:R-:W-:-:S05] EXIT ;\n"
                ".endentry\n"
            )
        }
        if data == cubin_103
        else {
            "k_s120": (
                ".entry k_s120\n"
                "    [B------:R-:W0:Y:S02] LDG.E.EF.128 R4, desc[UR4][R2.64] ;\n"
                "    [B------:R-:W-:-:S05] EXIT ;\n"
                ".endentry\n"
            )
        }
    )
    mock_cubit.decode = lambda lo, hi, addr=0: {
        "opcode": "EXIT" if addr >= 16 else "MUFU.EX2.BF16x2",
        "scheduling": {"stall": 13 if addr == 0 else 5, "yield_flag": addr == 0, "write_bar": 6, "read_bar": 6, "wait_mask": 0},
    }
    mock_cubit.to_sass = lambda lo, hi, addr=0: (
        "MUFU.EX2.BF16x2 R4, R6" if addr == 0 else "EXIT"
    )

    eng_mock = AuditEngine(bridge=CubitBridge(module=mock_cubit))

    # Multi-arch .so with --arch sm_103a filters strictly to the B300 cubin!
    rep_so_103 = eng_mock.audit_file(so_path, arch="sm_103a")
    assert rep_so_103.kernels_audited == ["k_b300"]
    assert any(f.rule_id == "S103-004" for f in rep_so_103.findings)
    assert not any(f.rule_id == "S120-002" for f in rep_so_103.findings)

    # Multi-arch .so with --arch auto audits BOTH SM120 and SM103a cubins!
    rep_so_auto = eng_mock.audit_file(so_path, arch="auto")
    assert set(rep_so_auto.kernels_audited) == {"k_s120", "k_b300"}
    assert {"S120-002", "S103-004"} <= {f.rule_id for f in rep_so_auto.findings}

    # .nvlop tasklet decoded via cubit.decode catches OPEX (COM-006) + BF16x2 EX2 (S103-003)!
    rep_nvlop = eng_mock.audit_file(nvlop_path, arch="auto")
    assert rep_nvlop.kernels_audited == ["op_demo"]
    assert {"COM-006", "S103-003"} <= {f.rule_id for f in rep_nvlop.findings}

