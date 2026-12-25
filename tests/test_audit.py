"""Comprehensive offline unit tests for all 25 audit rules (RD1-RD6, positive + clean negative),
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
    assert l103["s103_004"]["ldtm_16x256b_cliff"] == pytest.approx(2.78)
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
# S120-002: Missing .ENL2 / desc[UR] on LDG.E.{EF,NA,LU}.{64,128} (#014, #021)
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

    # RD6 #021: bare LDG.E.NA.128 / LDG.E.LU.128 missing .ENL2 / desc[UR] -> silent 1-way .EF demotion!
    bad_na_lu = """
.entry gather_na_bug
    [B------:R-:W0:Y:S02] LDG.E.NA.128 R4, desc[UR4][R2.64] ;
    [B------:R-:W0:Y:S02] LDG.E.LU.128 R8, desc[UR4][R2.64+0x10] ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_na = engine.audit_sass(bad_na_lu, arch="sm_120")
    assert len(rep_na.findings) == 1
    assert rep_na.findings[0].rule_id == "S120-002"
    assert rep_na.findings[0].metadata["kind"] == "bare_ldg_na_lu_1way_ef"
    assert rep_na.findings[0].insn_indices == [0, 1]
    assert rep_na.findings[0].recommended_pass == "rewrite:l2-policy --evict-normal"

    # Swapped desc[UR] (0x16f00000 in EVEN UR6 instead of ODD UR7) must NOT rescue LDG.E.NA.128!
    swapped_na = """
.entry gather_na_swapped
    [B------:R-:W-:Y:S01] UMOV UR6, 0x16f00000 ;
    [B------:R-:W-:-:S13] UMOV UR7, URZ ;
    [B------:R-:W0:Y:S02] LDG.E.NA.128 R4, desc[UR6][R2.64] ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert len(engine.audit_sass(swapped_na, arch="sm_120").findings) == 1

    # Clean negative: explicit .ENL2, plain LDG.E.128, .v8 LDG.E.NA.ENL2.256,
    # OR valid little-endian desc[UR6] rescue (UR6=URZ, UR7=0x16f00000) / ptxas createpolicy shift!
    clean = """
.entry gemv_fixed
    [B------:R-:W-:Y:S01] UMOV UR6, URZ ;
    [B------:R-:W-:-:S13] UMOV UR7, 0x16f00000 ;
    [B------:R-:W-:Y:S01] UMOV UR9, 0x140 ;
    [B------:R-:W-:Y:S01] ULOP3.LUT UR9, UR9, 0xf, UR8, 0xf8, !UPT ;
    [B------:R-:W-:Y:S01] USHF.L.U32 UR9, UR9, 0x14, URZ ;
    [B------:R-:W-:-:S13] UMOV UR8, URZ ;
    [B------:R-:W0:Y:S02] LDG.E.EF.ENL2.128 R4, desc[UR4][R2.64] ;
    [B------:R-:W0:Y:S02] LDG.E.EF.ENL2.64 R8, desc[UR4][R2.64+0x10] ;
    [B------:R-:W0:Y:S02] LDG.E.128 R12, desc[UR4][R2.64+0x20] ;
    [B------:R-:W0:Y:S02] LDG.E.NA.128 R16, desc[UR6][R2.64+0x30] ;
    [B------:R-:W0:Y:S02] LDG.E.LU.128 R20, desc[UR8][R2.64+0x40] ;
    [B------:R-:W0:Y:S02] LDG.E.NA.ENL2.256 R24, R28, desc[UR4][R2.64+0x50] ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean, arch="sm_120").findings == []


# ---------------------------------------------------------------------------
# S120-003: Streaming LDG/LDGSTS without L2::evict_first & Swapped HI/LO desc[UR]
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

    # P0 BUG CATCH: Swapped HI/LO desc[UR] (UMOV UR6, 0x12f00000 ; UMOV UR7, URZ ; + desc[UR6])
    # places 0x12f00000 into bits[31:0] and 0 into bits[63:52] -> silent no-op!
    swapped_bug = """
.entry decode_stream_swapped_bug
    [B------:R-:W-:Y:S01] UMOV UR6, 0x12f00000 ;
    [B------:R-:W-:-:S13] UMOV UR7, URZ ;
L_w:
    [B------:R-:W0:Y:S01] LDG.E.128 R4, desc[UR6][R2.64] ;
    [B------:R-:W0:Y:S01] LDG.E.128 R8, desc[UR6][R2.64+0x10] ;
    [B------:R-:W0:Y:S01] LDGSTS.E.BYPASS.128 [R20], desc[UR6][R2.64+0x20], PT ;
    [B------:R-:W0:Y:S02] LDG.E.128 R12, desc[UR6][R2.64+0x30] ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_w ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_swap = engine.audit_sass(swapped_bug, arch="sm_120")
    assert len(rep_swap.findings) == 1
    f_swap = rep_swap.findings[0]
    assert f_swap.rule_id == "S120-003"
    assert f_swap.severity == "critical"
    assert f_swap.metadata["kind"] == "swapped_desc_ur_hi_lo"
    assert f_swap.metadata["swapped_urs"] == [6]
    assert f_swap.metadata["known_evict_first_urs"] == []

    # Clean negative 1: Canonical little-endian Blackwell pair (UR6=URZ, UR7=0x12f00000) + desc[UR6]
    clean = """
.entry decode_stream_ef
    [B------:R-:W-:Y:S01] UMOV UR6, URZ ;
    [B------:R-:W-:-:S13] UMOV UR7, 0x12f00000 ;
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

    # Clean negative 2: Valid vllm-moet-style UMOV UR7, 0x12f00000 + desc[UR6] (even UR6 zeroed earlier)
    clean_vllm_moet = """
.entry decode_stream_vllm_moet
    [B------:R-:W-:-:S13] UMOV UR7, 0x12f00000 ;
L_w:
    [B------:R-:W0:Y:S01] LDG.E.128 R4, desc[UR6][R2.64] ;
    [B------:R-:W0:Y:S01] LDG.E.128 R8, desc[UR6][R2.64+0x10] ;
    [B------:R-:W0:Y:S01] LDG.E.128 R12, desc[UR6][R2.64+0x20] ;
    [B------:R-:W0:Y:S02] LDG.E.128 R16, desc[UR6][R2.64+0x30] ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_w ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean_vllm_moet, arch="sm_120").findings == []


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

    # Positive 2: MUFU.EX2.BF16x2 (RD11 CC-B300-2e: flipped to +11.12% FA Serial / -40.5..-55.5% pJ_dyn advisory!)
    bad_bf16 = """
.entry bf16_softmax
    [B------:R-:W0:Y:S04] MUFU.EX2.BF16x2 R10, R4 ;
    [B------:R-:W0:Y:S04] MUFU.EX2.F16x2 R11, R5 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_bf16 = engine.audit_sass(bad_bf16, arch="sm_103a")
    assert len(rep_bf16.findings) == 1
    assert rep_bf16.findings[0].severity == "info"
    assert rep_bf16.findings[0].metadata["kind"] == "mufu_ex2_bf16x2"
    assert rep_bf16.findings[0].metadata["fa_serial_gain_pct"] == pytest.approx(11.12)
    assert rep_bf16.findings[0].metadata["pj_dyn_reduction_pct"] == pytest.approx(-40.5)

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


# ---------------------------------------------------------------------------
# COM-007: PDL LDG.*.CONSTANT Hoisted Above ACQBULK (Note #017)
# ---------------------------------------------------------------------------

def test_com_007_pdl_ldg_constant_hoist_positive_and_negative() -> None:
    engine = _offline_engine(rules={"COM-007"})

    # Positive 1: Exact Note #017 live B300 bug (LDG.E.U16.CONSTANT hoisted above @!P0 BRA + ACQBULK!)
    hoisted_branch = """
.entry rmsnorm_pdl_bug
    [B------:R-:W0:Y:S02] LDG.E.U16.CONSTANT R0, desc[UR8][R6.64] ;
    [B------:R-:W0:Y:S02] LDG.E.U16.CONSTANT R3, desc[UR8][R6.64+0x200] ;
    [B0-----:R-:W-:Y:S04] FFMA R8, R0, R0, RZ ;
    [B------:R-:W-:-:S05] @!P0 BRA L_skip ;
    [B------:R-:W-:-:S01] ACQBULK ;
L_skip:
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_b = engine.audit_sass(hoisted_branch, arch="sm_103a")
    assert len(rep_b.findings) == 1
    f = rep_b.findings[0]
    assert f.rule_id == "COM-007"
    assert f.severity == "critical"
    assert f.metadata["trap"] == "pdl_ldg_constant_above_acqbulk"
    assert f.metadata["hoisted_ldg_indices"] == [0, 1]
    assert f.metadata["acqbulk_indices"] == [4]

    # Positive 2: Straight-line LDG.E.CONSTANT.128 before ACQBULK on SM120
    hoisted_linear = """
.entry decode_pdl_bug_sm120
    [B------:R-:W0:Y:S02] LDG.E.CONSTANT.128 R4, desc[UR4][R2.64] ;
    [B------:R-:W-:-:S01] ACQBULK ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_l = engine.audit_sass(hoisted_linear, arch="sm_120")
    assert len(rep_l.findings) == 1
    assert rep_l.findings[0].metadata["hoisted_count"] == 1

    # Clean negative 1: ACQBULK executes strictly BEFORE LDG.E.U16 and even LDG.E.CONSTANT
    clean_after = """
.entry rmsnorm_pdl_fixed
    [B------:R-:W-:-:S01] ACQBULK ;
    [B------:R-:W0:Y:S02] LDG.E.U16 R0, desc[UR8][R6.64] ;
    [B------:R-:W0:Y:S02] LDG.E.CONSTANT.128 R4, desc[UR8][R10.64] ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean_after, arch="sm_103a").findings == []

    # Clean negative 2: Non-PDL kernel (no ACQBULK) using LDG.E.CONSTANT
    clean_no_pdl = """
.entry non_pdl_const
    [B------:R-:W0:Y:S02] LDG.E.CONSTANT.128 R4, desc[UR4][R2.64] ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean_no_pdl, arch="sm_120").findings == []


# ---------------------------------------------------------------------------
# COM-008: BAR.SYNC.DEFER_BLOCKING Timer Slip-Past (Note #017)
# ---------------------------------------------------------------------------

def test_com_008_bar_defer_blocking_slip_past_positive_and_negative() -> None:
    engine = _offline_engine(rules={"COM-008"})

    # Positive 1: Vector CS2R + coupled-pipe ALU (ISETP/FFMA) after BAR.SYNC.DEFER_BLOCKING
    bad_cs2r = """
.entry bar_slip_vec
    [B------:R-:W-:-:S01] BAR.SYNC.DEFER_BLOCKING 0x1, 0x40 ;
    [B------:R-:W-:-:S04] ISETP.NE.U32.AND P0, PT, R0, RZ, PT ;
    [B------:R-:W-:Y:S04] FFMA R8, R9, R10, R8 ;
    [B------:R-:W-:-:S06] @!P0 CS2R R2, SR_CLOCKLO ;
    [B------:R-:W-:-:S06] @!P0 CS2R R4, SR_GLOBALTIMERLO ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_v = engine.audit_sass(bad_cs2r, arch="sm_120")
    assert len(rep_v.findings) == 1
    assert rep_v.findings[0].rule_id == "COM-008"
    assert rep_v.findings[0].severity == "high"
    assert rep_v.findings[0].metadata["timer_indices"] == [3, 4]
    assert rep_v.findings[0].metadata["bar_indices"] == [0]

    # Positive 2: Uniform CS2UR immediately after BAR.SYNC.DEFER_BLOCKING (with legal S08 on B300)
    bad_cs2ur = """
.entry bar_slip_uniform
    [B------:R-:W-:-:S08] BAR.SYNC.DEFER_BLOCKING 0x1, 0x40 ;
    [B------:R-:W-:-:S06] CS2UR UR6, SR_CLOCKLO ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_u = engine.audit_sass(bad_cs2ur, arch="sm_103a")
    assert len(rep_u.findings) == 1
    assert rep_u.findings[0].metadata["timer_indices"] == [1]

    # Clean negatives: every verified mio_pipe / cbu_pipe fence stops slip-past (Note #017; B300 requires >= S08 per RD11!)
    for fence_insn in (
        "MEMBAR.SC.CTA",
        "WARPSYNC 0xffffffff",
        "LDS R10, [R0]",
        "STS [R0], R10",
        "LDG.E R10, desc[UR4][R2.64]",
        "STG.E desc[UR4][R2.64], R10",
        "NANOSLEEP 0x0",
        "@P0 BRA L_after",
    ):
        clean_fenced = f"""
.entry bar_safe
    [B------:R-:W-:-:S08] BAR.SYNC.DEFER_BLOCKING 0x1, 0x40 ;
    [B------:R-:W-:-:S06] {fence_insn} ;
L_after:
    [B------:R-:W-:-:S06] CS2R R2, SR_CLOCKLO ;
    [B------:R-:W-:-:S06] CS2UR UR6, SR_GLOBALTIMERLO ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
        assert engine.audit_sass(clean_fenced, arch="sm_103a").findings == [], f"Unexpected FP for fence `{fence_insn}`"

    # Clean negative: CS2R Rd, SRZ is 64-bit zero-init, NOT a timer read
    clean_srz = """
.entry bar_srz
    [B------:R-:W-:-:S01] BAR.SYNC.DEFER_BLOCKING 0x0 ;
    [B------:R-:W-:-:S06] CS2R R4, SRZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean_srz, arch="sm_120").findings == []


# ---------------------------------------------------------------------------
# S120-006: Split-Warp SHFL || FFMA Greedy Lock-In (Note #023)
# ---------------------------------------------------------------------------

def test_s120_006_shfl_ffma_yield_lockin_positive_and_negative() -> None:
    engine = _offline_engine(rules={"S120-006"})

    bad = """
.entry split_shfl_ffma
    [B------:R-:W-:-:S05] @P1 BRA L_shfl ;
L_ffma:
    [B------:R-:W-:Y:S01] FFMA R10, R4, R5, R10 ;
    [B------:R-:W-:Y:S01] FFMA R11, R4, R6, R11 ;
    [B------:R-:W-:Y:S01] FFMA R12, R4, R7, R12 ;
    [B------:R-:W-:Y:S01] FFMA R13, R4, R8, R13 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_ffma ;
    [B------:R-:W-:-:S05] EXIT ;
L_shfl:
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R21, R20, 0x10, 0x1f ;
    [B0-----:R-:W-:-:S05] @P2 BRA L_shfl ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(bad, arch="sm_120")
    assert len(rep.findings) == 1
    f = rep.findings[0]
    assert f.rule_id == "S120-006"
    assert f.severity == "high"
    assert f.metadata["ffma_y1_count"] == 4
    assert f.metadata["split_warp"] is True
    assert f.recommended_pass == "rewrite:sm120-shfl-ffma-y0"

    # Clean negative 1: FFMA loop already has hi[45]=0 (Y=-)
    clean_y0 = bad.replace("[B------:R-:W-:Y:S01] FFMA", "[B------:R-:W-:-:S01] FFMA")
    assert engine.audit_sass(clean_y0, arch="sm_120").findings == []

    # Clean negative 2: Pure FFMA kernel without any SHFL collectives
    clean_no_shfl = """
.entry pure_ffma
L_ffma:
    [B------:R-:W-:Y:S01] FFMA R10, R4, R5, R10 ;
    [B------:R-:W-:Y:S01] FFMA R11, R4, R6, R11 ;
    [B------:R-:W-:Y:S01] FFMA R12, R4, R7, R12 ;
    [B------:R-:W-:Y:S01] FFMA R13, R4, R8, R13 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_ffma ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean_no_shfl, arch="sm_120").findings == []


# ---------------------------------------------------------------------------
# S103-005 (RD6 extension): Integer SHFL.BFLY + IMNMX -> CREDUX.MAX.S32
# ---------------------------------------------------------------------------

def test_s103_005_integer_imnmx_credux_s32() -> None:
    engine = _offline_engine(rules={"S103-005"})

    bad_int = """
.entry warp_imax_tree
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R5, R4, 0x10, 0x1f ;
    [B0-----:R-:W-:Y:S04] IMNMX R4, R4, R5, !PT ;
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R5, R4, 0x8, 0x1f ;
    [B0-----:R-:W-:Y:S04] IMNMX R4, R4, R5, !PT ;
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R5, R4, 0x4, 0x1f ;
    [B0-----:R-:W-:Y:S04] IMNMX R4, R4, R5, !PT ;
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R5, R4, 0x2, 0x1f ;
    [B0-----:R-:W-:Y:S04] IMNMX R4, R4, R5, !PT ;
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R5, R4, 0x1, 0x1f ;
    [B0-----:R-:W-:Y:S04] IMNMX R4, R4, R5, !PT ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(bad_int, arch="sm_103a")
    assert len(rep.findings) == 1
    assert rep.findings[0].metadata["dtype"] == "s32"
    assert "CREDUX.{MAX,MIN}.S32" in rep.findings[0].detail


# ---------------------------------------------------------------------------
# S103-007: B300 7/8 STS.128 / STSM.*.4 SMEM Store Throttle (Note #023)
# ---------------------------------------------------------------------------

def test_s103_007_sts128_throttle_positive_and_negative() -> None:
    engine = _offline_engine(rules={"S103-007"})

    # Positive 1: 4x back-to-back STS.128 epilogue burst
    bad_sts = """
.entry b300_epilogue_sts128
L_ep:
    [B------:R0:W-:Y:S04] STS.128 [R10], R4 ;
    [B------:R0:W-:Y:S04] STS.128 [R10+0x10], R8 ;
    [B------:R0:W-:Y:S04] STS.128 [R10+0x20], R12 ;
    [B------:R0:W-:Y:S04] STS.128 [R10+0x30], R16 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_ep ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_sts = engine.audit_sass(bad_sts, arch="sm_103a")
    assert len(rep_sts.findings) == 1
    f = rep_sts.findings[0]
    assert f.rule_id == "S103-007"
    assert f.severity == "high"
    assert f.metadata["sts128_count"] == 4
    assert f.metadata["throttled_bw_b_per_cy"] == pytest.approx(112.0)

    # Positive 2: back-to-back STSM.16.M88.4 / STSM.16.MT88.4
    bad_stsm = """
.entry b300_epilogue_stsm4
    [B------:R0:W-:Y:S04] STSM.16.M88.4 [R10], R4 ;
    [B------:R0:W-:Y:S04] STSM.16.M88.4 [R10+0x10], R8 ;
    [B------:R0:W-:Y:S04] STSM.16.MT88.4 [R10+0x20], R12 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_stsm = engine.audit_sass(bad_stsm, arch="sm_103a")
    assert len(rep_stsm.findings) == 1
    assert rep_stsm.findings[0].metadata["stsm4_count"] == 3

    # Clean negative: split 2x STS.64 and 2x STSM.16.M88.2
    clean = """
.entry b300_epilogue_sts64_cure
    [B------:R0:W-:Y:S02] STS.64 [R10], R4 ;
    [B------:R0:W-:Y:S02] STS.64 [R10+0x8], R6 ;
    [B------:R0:W-:Y:S02] STSM.16.M88.2 [R10+0x10], R8 ;
    [B------:R0:W-:Y:S02] STSM.16.M88.2 [R10+0x18], R10 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean, arch="sm_103a").findings == []


# ---------------------------------------------------------------------------
# S103-008: B300 Halved 32 KB/TPC L1 I-Cache Threshold (Note #020)
# ---------------------------------------------------------------------------

def test_s103_008_icache_32kb_positive_and_negative() -> None:
    engine = _offline_engine(rules={"S103-008"})

    # Positive 1: Single hot loop > 32 KB (2,100 insns = 33,600 bytes > 32,768)
    body_big = "\n".join("    [B------:R-:W-:Y:S01] FFMA R4, R4, R5, R6 ;" for _ in range(2098))
    big_loop = (
        f".entry b300_big_loop\nL_top:\n{body_big}\n"
        "    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;\n"
        "    [B------:R-:W-:-:S05] @P0 BRA L_top ;\n"
        "    [B------:R-:W-:-:S05] EXIT ;\n.endentry\n"
    )
    rep1 = engine.audit_sass(big_loop, arch="sm_103a")
    assert len(rep1.findings) == 1
    assert rep1.findings[0].rule_id == "S103-008"
    assert rep1.findings[0].metadata["scope"] == "loop"
    assert rep1.findings[0].metadata["footprint_bytes"] == 2100 * 16

    # Positive 2: Multi-role warp-specialized kernel with 2 loops of 1,100 insns each (total 35.2 KB > 32 KB!)
    half_body = "\n".join("    [B------:R-:W-:Y:S01] FFMA R4, R4, R5, R6 ;" for _ in range(1098))
    ws_mega = (
        ".entry b300_ws_mega\n"
        "    [B------:R-:W-:-:S05] @P1 BRA L_b ;\n"
        f"L_a:\n{half_body}\n"
        "    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;\n"
        "    [B------:R-:W-:-:S05] @P0 BRA L_a ;\n"
        "    [B------:R-:W-:-:S05] EXIT ;\n"
        f"L_b:\n{half_body}\n"
        "    [B------:R-:W-:-:S13] ISETP.NE.AND P2, PT, R3, RZ, PT ;\n"
        "    [B------:R-:W-:-:S05] @P2 BRA L_b ;\n"
        "    [B------:R-:W-:-:S05] EXIT ;\n.endentry\n"
    )
    rep2 = engine.audit_sass(ws_mega, arch="sm_103a")
    kernel_l1 = [f for f in rep2.findings if f.metadata.get("scope") == "kernel"]
    assert len(kernel_l1) == 1
    assert kernel_l1[0].severity == "high"
    # RD11: Each 17.6 KiB loop also exceeds B300's 6 KiB L0 I$ boundary (and L_b at 0x60 crosses 128 B)
    assert any(f.metadata.get("kind") == "l0_icache_spill" for f in rep2.findings)

    # Clean negative: 300-insn loop (4,800 bytes <= 5,888 B L0 I$ and <= 32,768 B L1 I$)
    body_ok = "\n".join("    [B------:R-:W-:Y:S01] FFMA R4, R4, R5, R6 ;" for _ in range(298))
    small = (
        f".entry b300_small_loop\nL_top:\n{body_ok}\n"
        "    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;\n"
        "    [B------:R-:W-:-:S05] @P0 BRA L_top ;\n"
        "    [B------:R-:W-:-:S05] EXIT ;\n.endentry\n"
    )
    assert engine.audit_sass(small, arch="sm_103a").findings == []

    # L0 spill advisory (24,000 B: > 5,888 B L0 I$, still <= 32,768 B L1 I$)
    body_mid = "\n".join("    [B------:R-:W-:Y:S01] FFMA R4, R4, R5, R6 ;" for _ in range(1498))
    mid = (
        f".entry b300_mid_loop\nL_top:\n{body_mid}\n"
        "    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;\n"
        "    [B------:R-:W-:-:S05] @P0 BRA L_top ;\n"
        "    [B------:R-:W-:-:S05] EXIT ;\n.endentry\n"
    )
    rep_mid = engine.audit_sass(mid, arch="sm_103a")
    assert len(rep_mid.findings) == 1
    assert rep_mid.findings[0].severity == "low"
    assert rep_mid.findings[0].metadata["kind"] == "l0_icache_spill"


# ---------------------------------------------------------------------------
# S103-009: B300 LDG.*.LTC256B Over-Fetch & Bare LDG.E.{NA,LU}.128 (Note #021)
# ---------------------------------------------------------------------------

def test_s103_009_ltc256b_and_bare_na_lu_positive_and_negative() -> None:
    engine = _offline_engine(rules={"S103-009"})

    bad = """
.entry b300_cache_traps
    [B------:R-:W0:Y:S02] LDG.E.LTC256B.128 R4, desc[UR4][R2.64] ;
    [B------:R-:W0:Y:S02] LDG.E.NA.128 R8, desc[UR4][R2.64+0x10] ;
    [B------:R-:W0:Y:S02] LDG.E.LU.128 R12, desc[UR4][R2.64+0x20] ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(bad, arch="sm_103a")
    kinds = {f.metadata["kind"] for f in rep.findings}
    assert kinds == {"ltc256b_overfetch", "bare_ldg_na_lu_1way_ef"}

    # Clean negative: explicit LTC64B + rescued desc[UR6] (UR6=URZ, UR7=0x16f00000) + .v8 .ENL2.256
    clean = """
.entry b300_cache_clean
    [B------:R-:W-:Y:S01] UMOV UR6, URZ ;
    [B------:R-:W-:-:S13] UMOV UR7, 0x16f00000 ;
    [B------:R-:W0:Y:S02] LDG.E.LTC64B.128 R4, desc[UR4][R2.64] ;
    [B------:R-:W0:Y:S02] LDG.E.NA.128 R8, desc[UR6][R2.64+0x10] ;
    [B------:R-:W0:Y:S02] LDG.E.NA.ENL2.256 R12, R16, desc[UR4][R2.64+0x20] ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean, arch="sm_103a").findings == []


# ---------------------------------------------------------------------------
# S103-010: MUFU.EX2 + MUFU.RCP -> Single-Op MUFU.TANH (Note #019)
# ---------------------------------------------------------------------------

def test_s103_010_ex2_rcp_to_tanh_positive_and_negative() -> None:
    engine = _offline_engine(rules={"S103-010"})

    # Positive: 2-MUFU SiLU/GELU (EX2 -> FADD +1 -> RCP)
    bad_silu = """
.entry silu_2mufu
    [B------:R-:W0:Y:S04] MUFU.EX2 R20, R29 ;
    [B0-----:R-:W-:Y:S04] FADD R28, R20, 1.0 ;
    [B------:R-:W1:Y:S04] MUFU.RCP R21, R28 ;
    [B-1----:R-:W-:Y:S04] FMUL R22, R29, R21 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(bad_silu, arch="sm_103a")
    assert len(rep.findings) == 1
    assert rep.findings[0].rule_id == "S103-010"
    assert rep.findings[0].metadata["pair_count"] == 1

    # Clean negative 1: Softmax separates EX2 from final RCP via SHFL/CREDUX reduction -> 0 FP!
    clean_softmax = """
.entry softmax_clean
    [B------:R-:W0:Y:S04] MUFU.EX2 R20, R29 ;
    [B0-----:R-:W-:Y:S04] FADD R28, R28, R20 ;
    [B------:R-:W1:Y:S02] SHFL.BFLY PT, R21, R28, 0x10, 0x1f ;
    [B-1----:R-:W-:Y:S04] FADD R28, R28, R21 ;
    [B------:R-:W2:Y:S04] MUFU.RCP R22, R28 ;
    [B--2---:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean_softmax, arch="sm_103a").findings == []

    # Clean negative 2: Single-op MUFU.TANH SiLU
    clean_tanh = """
.entry silu_tanh_opt
    [B------:R-:W0:Y:S04] MUFU.TANH R21, R28 ;
    [B0-----:R-:W-:Y:S04] FFMA R22, R28, R21, R28 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean_tanh, arch="sm_103a").findings == []


# ---------------------------------------------------------------------------
# S103-011: B300 R2UR <8c/10c Stall Hazard (Ignores W0/B0) & REDUX vs CREDUX
# ---------------------------------------------------------------------------

def test_s103_011_redux_and_r2ur_hazard_positive_and_negative() -> None:
    engine = _offline_engine(rules={"S103-011"})

    # Positive 1: Exact Note #020 landmine — R2UR with W0/B0 at S06 (< 8c UDP floor) + vector S08 (< 10c)
    bad_r2ur = """
.entry r2ur_stale_bug
    [B------:R-:W0:Y:S06] R2UR UR10, R23 ;
    [B0-----:R-:W-:Y:S06] UIMAD UR8, UR10, UR5, URZ ;
    [B------:R-:W1:Y:S08] R2UR UR12, R24 ;
    [B-1----:R-:W-:Y:S04] FFMA R4, R5, UR12, R6 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_r2ur = engine.audit_sass(bad_r2ur, arch="sm_103a")
    assert len(rep_r2ur.findings) == 1
    f = rep_r2ur.findings[0]
    assert f.rule_id == "S103-011"
    assert f.severity == "critical"
    assert f.metadata["kind"] == "r2ur_stall_hazard"
    assert f.metadata["hazard_count"] == 2
    assert f.metadata["hazards"][0]["required_cycles"] == 8
    assert f.metadata["hazards"][0]["relied_on_scoreboard"] is True
    assert f.metadata["hazards"][1]["required_cycles"] == 10

    # Positive 2: Legacy REDUX.SUM.S32 and REDUX.MAX.S32 on B300 (Note #023)
    bad_redux = """
.entry redux_legacy_b300
    [B------:R-:W0:Y:S02] REDUX.SUM.S32 UR4, R4 ;
    [B------:R-:W1:Y:S02] REDUX.MAX.S32 UR5, R5 ;
    [B01----:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_rx = engine.audit_sass(bad_redux, arch="sm_103a")
    kinds = {x.metadata["kind"] for x in rep_rx.findings}
    assert kinds == {"redux_sum_legacy_latency", "redux_max_min_use_credux"}

    # Clean negative: explicit S08 (UDP) and S10 (Vector) after R2UR + fast CREDUX.MAX.S32
    clean = """
.entry r2ur_and_credux_clean
    [B------:R-:W-:Y:S08] R2UR UR10, R23 ;
    [B------:R-:W-:Y:S06] UIMAD UR8, UR10, UR5, URZ ;
    [B------:R-:W-:Y:S10] R2UR UR12, R24 ;
    [B------:R-:W-:Y:S04] FFMA R4, R5, UR12, R6 ;
    [B------:R-:W0:Y:S02] CREDUX.MAX.S32 UR6, R4 ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean, arch="sm_103a").findings == []


# ---------------------------------------------------------------------------
# Wave 1 P0/P1 Regression Tests: Dep Floors, CS2R SRZ, Dedups, S103-003 Gate,
# COM-001 __raw__/USETMAXREG, COM-002 Prologue STLs, and AuditEngine str dir
# ---------------------------------------------------------------------------

def test_dep_kind_between_and_stage0_and_branch_floors() -> None:
    from sasskit.audit.rules_common import _build_dep_lookup, _dep_kind_between, _lookup_floor
    from sasskit.ir.model import parse_frozen_sass

    sass = """
.target sm_103a
.entry dep_floor_k
    [B0-----:R-:W-:Y:S11] LOP3.LUT P0, R8, R8, 0x1, RZ, 0xc0, !PT ;
    [B------:R-:W-:Y:S02] NOP ;
    [B------:R-:W-:Y:S05] BRA !P0, L_end ;
    [B0-----:R-:W-:Y:S09] UISETP.LT.U32.AND UP2, UPT, UR9, UR25, UPT ;
    [B------:R-:W-:Y:S05] BRA.U UP2, L_end ;
    [B------:R-:W-:Y:S09] UIADD3 UR8, UPT, UPT, UR9, 0x10, URZ ;
    [B------:R-:W-:Y:S01] UTMASTG.2D [UR8], [UR26] ;
    [B------:R-:W-:-:S13] R2UR UR12, R4 ;
    [B------:R-:W-:Y:S02] UTCHMMA.16816 tmem[UR12], gdesc[UR16], gdesc[UR18], idesc[UR20] ;
    [B------:R-:W-:Y:S11] UISETP.LT.AND UP0, UPT, UR6, 0x6, UPT ;
    [B------:R-:W2:Y:S01] @UP0 SYNCS.EXCH.64 URZ, [UR7+0x34400], UR10 ;
    [B------:R-:W-:Y:S05] F2FP.BF16.F32.PACK_AB R27, R31, R30 ;
    [B------:R0:W-:Y:S01] STSM.16.MT88.4 [R8+UR32], R24 ;
L_end:
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    k = parse_frozen_sass(sass, arch="sm_103a")[0]
    dep_idx = _build_dep_lookup(
        None,
        {
            "default_alu_floor": 4,
            "default_guard_floor": 13,
            "default_uguard_floor": 10,
            "default_pred_operand_floor": 5,
            "default_uniform_floor": 6,
        },
    )

    # LOP3.LUT P0 -> BRA !P0: pred dep with 13c branch guard floor
    assert _dep_kind_between(k.insns[0], k.insns[2]) == "pred"
    assert _lookup_floor(dep_idx, k.insns[0], k.insns[2], "pred") == 13

    # UISETP UP2 -> BRA.U UP2: upred dep with 10c uguard branch floor
    assert _dep_kind_between(k.insns[3], k.insns[4]) == "upred"
    assert _lookup_floor(dep_idx, k.insns[3], k.insns[4], "upred") == 10

    # Stage-0 uniform consumer floors: 9c for general uniform ALU/UMOV/ULEA, 13c for R2UR
    assert _dep_kind_between(k.insns[5], k.insns[6]) == "uniform"
    assert _lookup_floor(dep_idx, k.insns[5], k.insns[6], "uniform") == 9
    assert _dep_kind_between(k.insns[7], k.insns[8]) == "uniform"
    assert _lookup_floor(dep_idx, k.insns[7], k.insns[8], "uniform") == 13

    # UISETP -> @UP0 SYNCS guard floor = 11c on sm_103a
    assert _dep_kind_between(k.insns[9], k.insns[10]) == "uguard"
    assert _lookup_floor(dep_idx, k.insns[9], k.insns[10], "uguard") == 11

    # F2FP R27 -> STSM.16.MT88.4 [R8+UR32], R24 (reads R24..R27!)
    assert _dep_kind_between(k.insns[11], k.insns[12]) == "data"

    # Whole kernel has ZERO false COM-003 over-stall findings!
    engine = _offline_engine(rules={"COM-003"})
    assert engine.audit_sass(sass, arch="sm_103a").findings == []


def test_com_006_cs2r_srz_zero_init_clean_vs_real_clobber() -> None:
    engine = _offline_engine(rules={"COM-006"})

    # Clean: R5 was independently defined earlier, then CS2R R4, SRZ intentionally zero-inits
    # BOTH R4 and R5, and BOTH R4 and R5 are live after -> NOT a clobber (0 FP!).
    clean_srz = """
.entry cs2r_srz_clean
    [B------:R-:W-:-:S01] MOV R5, 0x42 ;
    [B------:R-:W-:-:S04] IADD3 R8, PT, PT, R5, 0x1, RZ ;
    [B------:R-:W-:-:S06] CS2R R4, SRZ ;
    [B------:R-:W-:-:S04] IADD3 R9, PT, PT, R4, R5, RZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert engine.audit_sass(clean_srz, arch="sm_103a").findings == []

    # Real clobber: CS2R R4, SRZ where R5 is live across it and R4 is NOT read after!
    bad_srz = """
.entry cs2r_srz_clobber
    [B------:R-:W-:-:S01] MOV R5, 0x42 ;
    [B------:R-:W-:-:S06] CS2R R4, SRZ ;
    [B------:R-:W-:-:S04] IADD3 R9, PT, PT, R5, 0x1, RZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_bad_srz = engine.audit_sass(bad_srz, arch="sm_103a")
    assert any(f.metadata.get("trap") == "cs2r_pair_clobber" for f in rep_bad_srz.findings)

    # Real clobber: non-SRZ CS2R (SR_CLOCKLO) still flags when R5 is live across CS2R even if R4 is read!
    bad_clock = """
.entry cs2r_clock_clobber
    [B------:R-:W-:-:S01] MOV R5, 0x42 ;
    [B------:R-:W-:-:S06] CS2R R4, SR_CLOCKLO ;
    [B------:R-:W-:-:S04] IADD3 R9, PT, PT, R4, R5, RZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_bad_clk = engine.audit_sass(bad_clock, arch="sm_103a")
    assert any(f.metadata.get("trap") == "cs2r_pair_clobber" for f in rep_bad_clk.findings)


def test_s103_004_and_s103_007_nested_loop_dedup_and_engine_dedup() -> None:
    engine = _offline_engine(rules={"S103-004", "S103-007"})

    # Nested outer + inner loop containing one UTCCP+UTCQMMA, one LDTM+6xFMNMX3, and one 4x STS.128 burst
    nested = """
.entry nested_tmem_sts
L_outer:
    [B------:R-:W-:Y:S01] IADD3 R30, PT, PT, R30, 0x1, RZ ;
L_inner:
    [B------:R-:W-:Y:S02] UTCCP.T.S.4x32dp128bit tmem[UR6], gdesc[UR8] ;
    [B------:R-:W-:Y:S02] UTCQMMA.16832.F8F8.F32 tmem[UR4], gdesc[UR8], gdesc[UR10], idesc[UR12] ;
    [B------:R-:W0:Y:S02] LDTM.32x32b.x16 R16, tmem[UR4] ;
    [B0-----:R-:W-:Y:S02] FMNMX3 R20, R16, R17, R18, !PT ;
    [B------:R-:W-:Y:S02] FMNMX3 R21, R16, R17, R19, !PT ;
    [B------:R-:W-:Y:S02] FMNMX3 R22, R20, R21, R18, !PT ;
    [B------:R-:W-:Y:S02] FMNMX3 R23, R22, R17, R19, !PT ;
    [B------:R-:W-:Y:S02] FMNMX3 R24, R23, R16, R18, !PT ;
    [B------:R-:W-:Y:S02] FMNMX3 R25, R24, R17, R19, !PT ;
    [B------:R0:W-:Y:S04] STS.128 [R10], R4 ;
    [B------:R0:W-:Y:S04] STS.128 [R10+0x10], R8 ;
    [B------:R0:W-:Y:S04] STS.128 [R10+0x20], R12 ;
    [B------:R0:W-:Y:S04] STS.128 [R10+0x30], R16 ;
    [B------:R-:W-:-:S13] ISETP.LT.AND P0, PT, R2, 0x8, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_inner ;
    [B------:R-:W-:-:S13] ISETP.LT.AND P1, PT, R30, 0x4, PT ;
    [B------:R-:W-:-:S05] @P1 BRA L_outer ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(nested, arch="sm_103a")
    kinds = [f.metadata.get("kind", f.rule_id) for f in rep.findings]
    assert kinds.count("utccp_mma_concurrent") == 1
    assert kinds.count("missing_ldtm_max_stat") == 1
    assert sum(1 for f in rep.findings if f.rule_id == "S103-007") == 1


def test_s103_003_non_softmax_gate_kernel_clean() -> None:
    engine = _offline_engine(rules={"S103-003"})

    # HBM-bound gate kernel: 400 ALU/LDG ops with only 6 scattered MUFU.EX2 ops (1.5% density,
    # ~200+ hw_cy/EX2, zero FMNMX/FMNMX3, zero FFMA2) -> must NOT be flagged as Softmax pacing!
    lines = [".entry hbm_gate_kernel", "L_gate:"]
    for idx in range(6):
        lines.append(f"    [B------:R-:W0:Y:S04] MUFU.EX2 R{10 + idx}, R{4 + idx} ;")
        for _ in range(66):
            lines.append("    [B------:R-:W-:Y:S03] IADD3 R20, PT, PT, R20, 0x1, RZ ;")
    lines.extend([
        "    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R20, RZ, PT ;",
        "    [B------:R-:W-:-:S05] @P0 BRA L_gate ;",
        "    [B------:R-:W-:-:S05] EXIT ;",
        ".endentry",
    ])
    assert engine.audit_sass("\n".join(lines) + "\n", arch="sm_103a").findings == []


def test_com_001_disables_reg_rescue_on_raw_and_usetmaxreg() -> None:
    engine = _offline_engine(rules={"COM-001"})

    raw_k = """
.entry reg_gap_with_raw
    .regcount 128
    [B------:R-:W-:-:S01] MOV R0, 0x1 ;
    __raw__0x008fc8000006000b0000000c0c0b7223 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_raw = engine.audit_sass(raw_k, arch="sm_103a")
    assert len(rep_raw.findings) == 1
    assert rep_raw.findings[0].recommended_pass is None
    assert rep_raw.findings[0].metadata["has_raw_insns"] is True
    assert "__raw__" in rep_raw.findings[0].detail

    smr_k = """
.entry reg_gap_with_usetmaxreg
    .regcount 168
    [B------:R-:W1:Y:S02] USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0x90 ;
    [B------:R-:W-:-:S01] MOV R0, 0x1 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_smr = engine.audit_sass(smr_k, arch="sm_103a")
    assert len(rep_smr.findings) == 1
    assert rep_smr.findings[0].recommended_pass is None
    assert rep_smr.findings[0].severity in ("info", "low")
    assert rep_smr.findings[0].metadata["has_usetmaxreg"] is True
    assert "USETMAXREG" in rep_smr.findings[0].detail


def test_com_002_setmaxnreg_prologue_only_stl_not_false_critical() -> None:
    engine = _offline_engine(rules={"COM-002"})

    # Prologue STLs before USETMAXREG + only read-only LDLs after BAR.SYNC -> NOT CFG-merge trap!
    clean_prologue_only = """
.entry ws_const_reload
    .regcount 128
    .shared smem[16384]
    [B------:R0:W-:Y:S02] STL [R1+0x0], R4 ;
    [B------:R0:W-:Y:S02] STL [R1+0x4], R5 ;
    [B------:R-:W-:-:S01] USETMAXREG.DEC 0x28 ;
    [B------:R-:W-:-:S06] BAR.SYNC 0x0 ;
L_outer:
    [B------:R-:W0:Y:S02] LDL R4, [R1+0x0] ;
    [B------:R-:W0:Y:S02] LDL R5, [R1+0x4] ;
    [B------:R-:W0:Y:S02] LDL R6, [R1+0x0] ;
    [B------:R-:W0:Y:S02] LDL R7, [R1+0x4] ;
    [B0-----:R-:W-:Y:S04] IADD3 R8, PT, PT, R4, R5, R6 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R8, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_outer ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = engine.audit_sass(clean_prologue_only, arch="sm_103a")
    assert not any(f.metadata.get("kind") == "setmaxnreg_cfg_merge_trap" for f in rep.findings)


def test_audit_engine_accepts_str_rules_dir_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from sasskit.audit.engine import default_rules_dir

    # Passing str rules_dir never throws TypeError on Path / str operations
    rules_path = str(Path(__file__).resolve().parents[1] / "rules")
    eng = AuditEngine(rules_dir=rules_path, enabled_rules={"COM-006"})
    assert isinstance(eng.rules_dir, Path)
    rep = eng.audit_sass(".entry t\n    [B------:R-:W-:-:S05] EXIT ;\n.endentry\n", arch="sm_103a")
    assert rep.findings == []

    # SASSKIT_RULES_DIR env var takes priority in default_rules_dir()
    monkeypatch.setenv("SASSKIT_RULES_DIR", str(tmp_path))
    assert default_rules_dir() == tmp_path


