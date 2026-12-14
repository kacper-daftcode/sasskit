"""Comprehensive unit tests for RD8 Wave 4 (#028) Blackwell silicon laws in `sasskit`.

Covers every RD8 P0 soundness rule, P1 energy/cache rule, and rewrite guard with
both positive triggers and clean negative cases across `sm_120` and `sm_103a`:
1. `rules/sm120_laws.toml` binding `W=32` SM120 `mov_to_ffma_floor = 5`.
2. `COM-014`:
   - Universal Blackwell `[Wx:Y:S01] -> [Bx]` hazard (all 5 producers + `Rx`,
     exempting `LDGDEPBAR[W0:Y:S01] -> DEPBAR.LE SB0`),
   - Unconditional `DEPBAR.LE S >= 4` (BOTH `Y=0` and `Y=1`; `S03:Y` critical!),
   - `S2UR` missing `write_bar` (`"critical"`),
   - `> 54` (`0x36`) consecutive writes to a single `SBx` without wait (`"high"`),
   - Universal `R2UR` Tier-3 Stage-0 `12c(Y=0)` (`LDCU`, `LDS`, `LDG desc[UR]`,
     `ARRIVES`, `UTCHMMA`) on BOTH `sm_120` and `sm_103a`.
3. `COM-015`: Single-buffered `LDGSTS.E.BYPASS` SMEM WAW across `LDGDEPBAR` +
   `DEPBAR.LE SBx, k` (`k >= 1`) (`100%` `4,096/4,096` silent SMEM corruption).
4. `COM-016`: Bare `LDS` (`read_bar is None`) post-FIFO address GPR WAR hazard
   equally strict on BOTH `sm_120` AND `sm_103a`.
5. `COM-006`: `S2UR` non-uniform SR (`SR_TID.X/Y/Z`, `SR_LANEID`, `SR_VIRTID`)
   silent-zero check (`"critical"`).
6. `COM-004`: `"medium"` `d8_predicated_reuse_eviction` warning when `@P`/`@!P`
   carries `.reuse`.
7. `S103-011`: Extended with Tier-3 Stage-0 `12c(Y=0)` `R2UR` checking on `sm_103a`.
8. `S120-007`: SM120 `STG.E.{CS,EF}` GDDR7 writeback spill cliff (`2.35x` `pJ/B`, `39.0%` MemUtil).
9. `S103-009`: B300 bare `LDG.E.CS` (`2.28x`, `41.1%` MemUtil) alongside `.NA`/`.LU` (`3.44x`, `-68.1%` via `desc[0x16f00000]`).
10. Rewrite guards: `Sm120ShflFfmaY0Pass` & `WsYieldPolarizePass` RD8 Front T C9
    `[Y=0, S01] == 2.000c` guards (solo `W<=4`, interleaved `FFMA||UDP`, blanket SM120 `Y00`).
"""

from __future__ import annotations

import pytest

from sasskit.audit.engine import AuditEngine, load_laws
from sasskit.audit.rules_common import COMMON_RULES, analyze_rfc_zero_write_snoop
from sasskit.audit.rules_sm120 import SM120_RULES
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.ir.model import parse_frozen_sass
from sasskit.rewrite.sm120_shfl_ffma_y0 import Sm120ShflFfmaY0Pass
from sasskit.rewrite.ws_yield_polarize import WsYieldPolarizePass


def _offline_engine(*, rules: set[str] | None = None) -> AuditEngine:
    bridge = CubitBridge(module=None, allow_cli_fallback=False)
    bridge._explicit_module = True
    bridge._mod = None
    return AuditEngine(bridge=bridge, enabled_rules=rules)


# ===========================================================================
# 1. Registry Sanity & Binding W=32 SM120 mov_to_ffma_floor = 5
# ===========================================================================


def test_rd8_rules_registered_and_sm120_mov_floor_5() -> None:
    common_ids = {rid for rid, _ in COMMON_RULES}
    sm120_ids = {rid for rid, _ in SM120_RULES}
    assert {"COM-014", "COM-015", "COM-016"} <= common_ids
    assert "S120-007" in sm120_ids

    l120 = load_laws("sm_120")
    assert l120["common"]["mov_to_ffma_floor"] == 5
    assert l120["common"]["depbar_min_stall"] == 4
    assert l120["common"]["sb_max_consecutive_writes"] == 54
    assert l120["s120_007"]["energy_multiplier"] == pytest.approx(2.35)
    assert l120["s120_007"]["gddr7_memutil_pct"] == pytest.approx(39.0)

    # S05 MOV -> FFMA is clean on SM120; S04 is critical!
    eng = _offline_engine(rules={"COM-003"})
    ok_s05 = """
.entry sm120_mov_ffma_s05
    [B------:R-:W-:Y:S05] MOV R4, 0x3f800000 ;
    [B------:R-:W-:Y:S04] FFMA R8, R4, R5, R6 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(ok_s05, arch="sm_120").findings == []


# ===========================================================================
# 2. COM-014: [Wx:Y:S01]->[Bx], DEPBAR.LE S>=4, S2UR write_bar, >54 SBx
# ===========================================================================


@pytest.mark.parametrize(
    "producer_insn,consumer_insn",
    [
        ("[B------:R-:W0:Y:S01] S2UR UR4, SR_CTAID.X ;", "[B0-----:R-:W-:Y:S04] UIADD3 UR5, UR4, 0x1, URZ ;"),
        ("[B------:R-:W0:Y:S01] LDCU.64 UR4, c[0x0][0x100] ;", "[B0-----:R-:W-:Y:S04] UIADD3 UR6, UR4, 0x1, URZ ;"),
        ("[B------:R-:W0:Y:S01] S2R R4, SR_TID.X ;", "[B0-----:R-:W-:Y:S04] IADD3 R5, PT, PT, R4, 0x1, RZ ;"),
        ("[B------:R-:W0:Y:S01] LDS.128 R4, [R2] ;", "[B0-----:R-:W-:Y:S04] FFMA R8, R4, R5, R6 ;"),
        ("[B------:R-:W0:Y:S01] LDG.E.128 R4, desc[UR4][R2.64] ;", "[B0-----:R-:W-:Y:S04] FFMA R8, R4, R5, R6 ;"),
        ("[B------:R3:W-:Y:S01] STG.E.128 desc[UR4][R2.64], R4 ;", "[B---3--:R-:W-:Y:S04] MOV R4, 0x1 ;"),
    ],
)
@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_014_wx_y_s01_to_bx_positive(
    producer_insn: str, consumer_insn: str, arch: str
) -> None:
    eng = _offline_engine(rules={"COM-014"})
    sass = f"""
.entry wx_y_s01_bug
    {producer_insn}
    {consumer_insn}
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = eng.audit_sass(sass, arch=arch)
    arm_f = [f for f in rep.findings if f.metadata.get("kind") == "wx_y_s01_to_bx_hazard"]
    assert len(arm_f) == 1
    assert arm_f[0].rule_id == "COM-014"
    assert arm_f[0].severity == "critical"
    assert arm_f[0].metadata["hazard_count"] == 1


@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_014_wx_y_s01_to_bx_clean_negatives_and_ldgdepbar_exemption(arch: str) -> None:
    eng = _offline_engine(rules={"COM-014"})
    clean = """
.entry wx_s01_clean
    [B------:R-:W0:-:S01] S2UR UR4, SR_CTAID.X ;
    [B0-----:R-:W-:Y:S04] UIADD3 UR5, UR4, 0x1, URZ ;
    [B------:R-:W1:Y:S02] LDG.E.128 R4, desc[UR4][R2.64] ;
    [B-1----:R-:W-:Y:S04] FFMA R8, R4, R5, R6 ;
    [B------:R-:W2:Y:S01] LDS R10, [R2] ;
    [B---3--:R-:W-:Y:S04] MOV R11, 0x1 ;
    [B--2---:R-:W-:Y:S04] IADD3 R12, PT, PT, R10, R11, RZ ;
    [B------:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R20], desc[UR4][R2.64], PT ;
    [B------:R-:W0:Y:S01] LDGDEPBAR ;
    [B0-----:R-:W-:-:S04] DEPBAR.LE SB0, 0x0 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean, arch=arch).findings == []

    # Mismatched SB on LDGDEPBAR[W0:Y:S01] -> [B0] DEPBAR.LE SB1 IS caught!
    bad_mismatch = """
.entry ldgdepbar_sb_mismatch
    [B------:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R20], desc[UR4][R2.64], PT ;
    [B------:R-:W0:Y:S01] LDGDEPBAR ;
    [B0-----:R-:W-:-:S04] DEPBAR.LE SB1, 0x0 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_mm = eng.audit_sass(bad_mismatch, arch=arch)
    assert any(f.metadata.get("kind") == "wx_y_s01_to_bx_hazard" for f in rep_mm.findings)


@pytest.mark.parametrize("ctrl", ["[B------:R-:W-:-:S01]", "[B------:R-:W-:-:S02]", "[B------:R-:W-:-:S03]", "[B------:R-:W-:Y:S03]"])
@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_014_depbar_le_unconditional_s4_positive(ctrl: str, arch: str) -> None:
    """DEPBAR.LE requires S>=4 unconditionally for BOTH Y=0 and Y=1 (S03:Y corrupts 12.5-55% at W=32)."""
    eng = _offline_engine(rules={"COM-014"})
    sass = f"""
.entry depbar_bug
    [B------:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R10], desc[UR4][R2.64], PT ;
    [B------:R-:W0:Y:S01] LDGDEPBAR ;
    {ctrl} DEPBAR.LE SB0, 0x0 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = eng.audit_sass(sass, arch=arch)
    dep_f = [f for f in rep.findings if f.metadata.get("kind") == "depbar_le_stall_below_4"]
    assert len(dep_f) == 1
    assert dep_f[0].severity == "critical"


@pytest.mark.parametrize("ctrl", ["[B------:R-:W-:-:S04]", "[B------:R-:W-:Y:S04]", "[B------:R-:W-:-:S06]"])
@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_014_depbar_le_s4_clean_negative(ctrl: str, arch: str) -> None:
    eng = _offline_engine(rules={"COM-014"})
    sass = f"""
.entry depbar_ok
    [B------:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R10], desc[UR4][R2.64], PT ;
    [B------:R-:W0:Y:S01] LDGDEPBAR ;
    {ctrl} DEPBAR.LE SB0, 0x0 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(sass, arch=arch).findings == []


@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_014_s2ur_missing_write_bar_positive_and_negative(arch: str) -> None:
    eng = _offline_engine(rules={"COM-014"})
    bad = """
.entry s2ur_no_wb
    [B------:R-:W-:Y:S06] S2UR UR4, SR_CTAID.X ;
    [B------:R-:W-:Y:S04] UIADD3 UR5, UR4, 0x1, URZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = eng.audit_sass(bad, arch=arch)
    f = [x for x in rep.findings if x.metadata.get("kind") == "s2ur_missing_write_bar"]
    assert len(f) == 1
    assert f[0].severity == "critical"

    clean = """
.entry s2ur_ok
    [B------:R-:W0:Y:S02] S2UR UR4, SR_CTAID.X ;
    [B0-----:R-:W-:Y:S04] UIADD3 UR5, UR4, 0x1, URZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean, arch=arch).findings == []


@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_014_scoreboard_54_overflow_positive_and_negative(arch: str) -> None:
    eng = _offline_engine(rules={"COM-014"})

    # Positive: 55 consecutive writes to SB0 without wait -> HIGH!
    writes_55 = "\n".join(
        f"    [B------:R-:W0:Y:S02] LDG.E R4, desc[UR4][R2.64+0x{i * 4:x}] ;" for i in range(55)
    )
    bad_55 = f".entry sb_ovf_55\n{writes_55}\n    [B0-----:R-:W-:-:S05] EXIT ;\n.endentry\n"
    rep_55 = eng.audit_sass(bad_55, arch=arch)
    ovf = [f for f in rep_55.findings if f.metadata.get("kind") == "scoreboard_capacity_overflow"]
    assert len(ovf) == 1
    assert ovf[0].severity == "high"
    assert ovf[0].metadata["sites"][0]["max_consecutive_writes"] == 55
    assert ovf[0].metadata["limit"] == 54

    # Clean negative 1: exactly 54 writes to SB0 -> clean!
    writes_54 = "\n".join(
        f"    [B------:R-:W0:Y:S02] LDG.E R4, desc[UR4][R2.64+0x{i * 4:x}] ;" for i in range(54)
    )
    ok_54 = f".entry sb_ok_54\n{writes_54}\n    [B0-----:R-:W-:-:S05] EXIT ;\n.endentry\n"
    assert eng.audit_sass(ok_54, arch=arch).findings == []

    # Clean negative 2: 30 writes + wait B0 + 30 writes -> clean!
    writes_30 = "\n".join(
        f"    [B------:R-:W0:Y:S02] LDG.E R4, desc[UR4][R2.64+0x{i * 4:x}] ;" for i in range(30)
    )
    ok_split = (
        f".entry sb_ok_split\n{writes_30}\n"
        "    [B0-----:R-:W-:Y:S04] IADD3 R5, PT, PT, R4, 0x1, RZ ;\n"
        f"{writes_30}\n    [B0-----:R-:W-:-:S05] EXIT ;\n.endentry\n"
    )
    assert eng.audit_sass(ok_split, arch=arch).findings == []

    # Clean negative 3: 60 writes striped across W0..W5 (10 each) -> clean!
    writes_striped = "\n".join(
        f"    [B------:R-:W{i % 6}:Y:S02] LDG.E R4, desc[UR4][R2.64+0x{i * 4:x}] ;"
        for i in range(60)
    )
    ok_striped = f".entry sb_ok_striped\n{writes_striped}\n    [B012345:R-:W-:-:S05] EXIT ;\n.endentry\n"
    assert eng.audit_sass(ok_striped, arch=arch).findings == []


# ===========================================================================
# 3. COM-015: Single-Buffered LDGSTS.E.BYPASS SMEM WAW Across DEPBAR.LE k>=1
# ===========================================================================


@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_015_ldgsts_bypass_waw_positive_and_negative(arch: str) -> None:
    eng = _offline_engine(rules={"COM-015"})

    # Positive 1: Single-buffered loop with DEPBAR.LE SB0, 0x1 -> CRITICAL!
    bad_loop = """
.entry bypass_waw_loop
L_k:
    [B------:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R10], desc[UR4][R2.64], PT ;
    [B------:R-:W0:Y:S01] LDGDEPBAR ;
    [B------:R-:W-:-:S04] DEPBAR.LE SB0, 0x1 ;
    [B------:R-:W-:Y:S04] IADD3 R2, PT, PT, R2, 0x10, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, R6, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_k ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep1 = eng.audit_sass(bad_loop, arch=arch)
    assert len(rep1.findings) == 1
    assert rep1.findings[0].rule_id == "COM-015"
    assert rep1.findings[0].severity == "critical"
    assert rep1.findings[0].metadata["kind"] == "ldgsts_bypass_smem_waw"

    # Positive 2: Straight-line unrolled reuse of [R10+0x0] / [R10] across LDGDEPBAR + DEPBAR.LE SB1, 1
    bad_unrolled = """
.entry bypass_waw_unrolled
    [B------:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R10+0x0], desc[UR4][R2.64], PT ;
    [B------:R-:W1:Y:S01] LDGDEPBAR ;
    [B------:R-:W-:-:S04] DEPBAR.LE SB1, 0x1 ;
    [B------:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R10], desc[UR4][R2.64+0x10], PT ;
    [B------:R-:W1:Y:S01] LDGDEPBAR ;
    [B------:R-:W-:-:S04] DEPBAR.LE SB1, 0x0 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep2 = eng.audit_sass(bad_unrolled, arch=arch)
    assert len(rep2.findings) == 1
    assert rep2.findings[0].severity == "critical"

    # Clean negative 1: Double-buffered ping-pong XOR on R10 inside loop -> 0 findings!
    clean_pingpong = """
.entry bypass_dbuf_pingpong
L_k:
    [B------:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R10], desc[UR4][R2.64], PT ;
    [B------:R-:W0:Y:S01] LDGDEPBAR ;
    [B------:R-:W-:-:S04] DEPBAR.LE SB0, 0x1 ;
    [B------:R-:W-:Y:S04] LOP3.LUT R10, R10, 0x1000, RZ, 0x66, !PT ;
    [B------:R-:W-:Y:S04] IADD3 R2, PT, PT, R2, 0x10, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, R6, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_k ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_pingpong, arch=arch).findings == []

    # Clean negative 2: Unrolled 2-stage disjoint SMEM offsets [R10+0x0] & [R10+0x1000] -> 0 findings!
    clean_2stage = """
.entry bypass_dbuf_offsets
L_k:
    [B------:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R10+0x0], desc[UR4][R2.64], PT ;
    [B------:R-:W0:Y:S01] LDGDEPBAR ;
    [B------:R-:W-:-:S04] DEPBAR.LE SB0, 0x1 ;
    [B------:R-:W-:Y:S04] LDGSTS.E.BYPASS.128 [R10+0x1000], desc[UR4][R2.64+0x10], PT ;
    [B------:R-:W0:Y:S01] LDGDEPBAR ;
    [B------:R-:W-:-:S04] DEPBAR.LE SB0, 0x1 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, R6, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_k ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_2stage, arch=arch).findings == []

    # Clean negative 3: Full drain DEPBAR.LE SB0, 0x0 -> 0 findings!
    clean_drain0 = bad_loop.replace("DEPBAR.LE SB0, 0x1", "DEPBAR.LE SB0, 0x0")
    assert eng.audit_sass(clean_drain0, arch=arch).findings == []

    # Clean negative 4: LDGSTS.E.128 (.ca without .BYPASS) -> 0 findings!
    clean_ca = bad_loop.replace("LDGSTS.E.BYPASS.128", "LDGSTS.E.128")
    assert eng.audit_sass(clean_ca, arch=arch).findings == []


# ===========================================================================
# 4. COM-016: Bare LDS Post-FIFO Address GPR WAR (Equally Strict SM120 & B300)
# ===========================================================================


@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_016_lds_addr_post_fifo_war_positive_and_negative(arch: str) -> None:
    eng = _offline_engine(rules={"COM-016"})

    # Positive 1: Slow MIO STG.128 precedes bare LDS (read_bar=None, W1), R2 overwritten before B1 -> CRITICAL!
    bad_stg_lds = """
.entry lds_addr_war_bug
    [B------:R-:W-:Y:S04] STG.E.128 desc[UR4][R10.64], R12 ;
    [B------:R-:W-:Y:S04] STG.E.128 desc[UR4][R10.64+0x10], R16 ;
    [B------:R-:W1:Y:S06] LDS.128 R4, [R2+0x10] ;
    [B------:R-:W-:Y:S04] IADD3 R2, PT, PT, R2, 0x20, RZ ;
    [B-1----:R-:W-:Y:S04] FFMA R8, R4, R5, R8 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = eng.audit_sass(bad_stg_lds, arch=arch)
    assert len(rep.findings) == 1
    f = rep.findings[0]
    assert f.rule_id == "COM-016"
    assert f.severity == "critical"
    assert f.metadata["kind"] == "lds_addr_post_fifo_war"
    assert f.metadata["hazards"][0]["clobbered_regs"] == ["R2"]

    # Clean negative 1: Explicit read_bar R0 on LDS + B0 wait before overwriting R2 -> 0 findings!
    clean_r0 = """
.entry lds_addr_war_r0_safe
    [B------:R-:W-:Y:S04] STG.E.128 desc[UR4][R10.64], R12 ;
    [B------:R0:W1:Y:S02] LDS.128 R4, [R2+0x10] ;
    [B0-----:R-:W-:Y:S04] IADD3 R2, PT, PT, R2, 0x20, RZ ;
    [B-1----:R-:W-:Y:S04] FFMA R8, R4, R5, R8 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_r0, arch=arch).findings == []

    # Clean negative 2: Bare LDS whose write_bar W1 is waited BEFORE overwriting R2 -> 0 findings!
    clean_wb_wait = """
.entry lds_addr_war_wb_safe
    [B------:R-:W-:Y:S04] STG.E.128 desc[UR4][R10.64], R12 ;
    [B------:R-:W1:Y:S02] LDS.128 R4, [R2+0x10] ;
    [B-1----:R-:W-:Y:S04] IADD3 R2, PT, PT, R2, 0x20, RZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_wb_wait, arch=arch).findings == []

    # Clean negative 3: Solitary bare LDS with NO preceding MIO ops in block -> 0 findings!
    clean_no_mio = """
.entry lds_solo_no_mio
    [B------:R-:W1:Y:S04] LDS.128 R4, [R2] ;
    [B------:R-:W-:Y:S04] IADD3 R2, PT, PT, R2, 0x10, RZ ;
    [B-1----:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean_no_mio, arch=arch).findings == []


# ===========================================================================
# 5. COM-006: S2UR Non-Uniform Special Register Silent-Zero Trap
# ===========================================================================


@pytest.mark.parametrize("sr_name", ["SR_TID.X", "SR_TID.Y", "SR_TID.Z", "SR_LANEID", "SR_VIRTID"])
@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_006_s2ur_nonuniform_sr_positive(sr_name: str, arch: str) -> None:
    eng = _offline_engine(rules={"COM-006"})
    sass = f"""
.entry s2ur_bad_sr
    [B------:R-:W0:Y:S02] S2UR UR4, {sr_name} ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = eng.audit_sass(sass, arch=arch)
    hits = [f for f in rep.findings if f.metadata.get("trap") == "s2ur_nonuniform_sr_zero"]
    assert len(hits) == 1
    assert hits[0].severity == "critical"
    assert sr_name in hits[0].metadata["special_regs"]


@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_006_s2ur_uniform_sr_and_s2r_clean_negative(arch: str) -> None:
    eng = _offline_engine(rules={"COM-006"})
    clean = """
.entry s2ur_uniform_ok
    [B------:R-:W0:Y:S02] S2UR UR4, SR_CTAID.X ;
    [B------:R-:W0:Y:S02] S2UR UR5, SR_WARPID ;
    [B------:R-:W0:Y:S02] S2UR UR6, SR_SMID ;
    [B------:R-:W0:Y:S02] S2UR UR7, SR_CLOCKLO ;
    [B------:R-:W0:Y:S02] S2UR UR8, SR_NTID.X ;
    [B------:R-:W1:Y:S02] S2R R4, SR_TID.X ;
    [B------:R-:W1:Y:S02] S2R R5, SR_LANEID ;
    [B01----:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean, arch=arch).findings == []


# ===========================================================================
# 6. COM-004: Predicated @P/@!P .reuse d8 RFC Eviction Warning
# ===========================================================================


@pytest.mark.parametrize("guard", ["@P0", "@!P1", "@UP0", "@!UP2"])
@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_004_d8_predicated_reuse_eviction_positive(guard: str, arch: str) -> None:
    eng = _offline_engine(rules={"COM-004"})
    sass = f"""
.entry pred_d8_reuse
    [B------:R-:W-:Y:S04] {guard} FFMA R22, R16.reuse, R18, R20 ;
    [B------:R-:W-:Y:S04] FFMA R24, R16, R19, R21 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = eng.audit_sass(sass, arch=arch)
    d8 = [f for f in rep.findings if f.metadata.get("kind") == "d8_predicated_reuse_eviction"]
    assert len(d8) == 1
    assert d8[0].rule_id == "COM-004"
    assert d8[0].severity == "medium"
    assert d8[0].metadata["warning_count"] == 1

    # Default analyze_rfc_zero_write_snoop(k) keeps include_pred_d8=False for ReuseInjectPass compatibility
    k = parse_frozen_sass(sass, arch=arch)[0]
    assert analyze_rfc_zero_write_snoop(k) == []
    assert len(analyze_rfc_zero_write_snoop(k, include_pred_d8=True)) == 1


@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_com_004_d8_predicated_reuse_clean_negative(arch: str) -> None:
    eng = _offline_engine(rules={"COM-004"})
    clean = """
.entry pred_d8_clean
    [B------:R-:W-:Y:S04] FFMA R22, R16.reuse, R18, R20 ;
    [B------:R-:W-:Y:S04] @PT FFMA R24, R16.reuse, R19, R21 ;
    [B------:R-:W-:Y:S04] @P0 FFMA R26, R16, R23, R25 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = eng.audit_sass(clean, arch=arch)
    assert not any(f.metadata.get("kind") == "d8_predicated_reuse_eviction" for f in rep.findings)


# ===========================================================================
# 7. R2UR Tier-3 Stage-0 12c(Y=0) Check (COM-014 & S103-011 on SM120 + B300)
# ===========================================================================


@pytest.mark.parametrize(
    "stage0_consumer",
    [
        "LDCU.64 UR8, c[0x0][UR10] ;",
        "LDS.128 R4, [UR10] ;",
        "LDG.E.128 R4, desc[UR10][R2.64] ;",
        "LDG.E.128 R4, desc[UR9][R2.64] ;",  # R2UR writes odd UR10 of desc[UR9:UR10] (actually test even pair UR10:UR11 below)
        "ARRIVES [UR10] ;",
        "UTCHMMA.16816.F32.BF16 tmem[UR10], gdesc[UR4], gdesc[UR6], idesc[UR8] ;",
    ],
)
@pytest.mark.parametrize(
    "r2ur_ctrl",
    [
        "[B------:R-:W-:-:S11]",  # 11c < 12c even with Y=0 -> FAIL!
        "[B------:R-:W-:Y:S12]",  # 12c with Y=1 -> Y=1 fails ALL stalls on Stage-0!
    ],
)
@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_r2ur_stage0_12c_y0_positive(
    stage0_consumer: str, r2ur_ctrl: str, arch: str
) -> None:
    if "desc[UR9]" in stage0_consumer:
        # Test odd high-word R2UR UR11 feeding desc[UR10] (even:odd pair UR10:UR11)
        r2ur_line = f"    {r2ur_ctrl} R2UR UR11, R23 ;"
        cons_line = "    [B------:R-:W0:Y:S02] LDG.E.128 R4, desc[UR10][R2.64] ;"
    else:
        r2ur_line = f"    {r2ur_ctrl} R2UR UR10, R23 ;"
        cons_line = f"    [B------:R-:W0:Y:S02] {stage0_consumer}"

    sass = f"""
.entry r2ur_stage0_bug
{r2ur_line}
{cons_line}
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    # Check COM-014 on BOTH sm_120 and sm_103a
    eng_com = _offline_engine(rules={"COM-014"})
    rep_com = eng_com.audit_sass(sass, arch=arch)
    hits_com = [f for f in rep_com.findings if f.metadata.get("kind") == "r2ur_stall_hazard"]
    assert len(hits_com) == 1
    assert hits_com[0].severity == "critical"
    assert hits_com[0].metadata["hazards"][0]["consumer_kind"] == "stage0"
    assert hits_com[0].metadata["hazards"][0]["required_cycles"] == 12
    assert hits_com[0].metadata["hazards"][0]["require_y0"] is True

    # Also verify S103-011 catches it on sm_103a
    if arch == "sm_103a":
        eng_103 = _offline_engine(rules={"S103-011"})
        rep_103 = eng_103.audit_sass(sass, arch="sm_103a")
        hits_103 = [f for f in rep_103.findings if f.metadata.get("kind") == "r2ur_stall_hazard"]
        assert len(hits_103) == 1
        assert hits_103[0].severity == "critical"
        assert hits_103[0].metadata["stage0_hazard_count"] == 1


@pytest.mark.parametrize("arch", ["sm_120", "sm_103a"])
def test_r2ur_stage0_12c_y0_split_y1_positive_and_clean_negative(arch: str) -> None:
    # Positive: 12c split as S06:Y + S06:Y (0 Y=0 insns -> fails Stage-0 Y=0 requirement!)
    split_y1 = """
.entry r2ur_split_y1
    [B------:R-:W-:Y:S06] R2UR UR10, R23 ;
    [B------:R-:W-:Y:S06] NOP ;
    [B------:R-:W0:Y:S02] LDCU.64 UR8, c[0x0][UR10] ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    eng = _offline_engine(rules={"COM-014"})
    rep_bad = eng.audit_sass(split_y1, arch=arch)
    assert any(f.metadata.get("kind") == "r2ur_stall_hazard" for f in rep_bad.findings)

    # Positive 2: UDP consumer passes at 8c, followed by Stage-0 consumer at 10c (< 12c -> caught!)
    udp_then_stage0 = """
.entry r2ur_udp_then_stage0
    [B------:R-:W-:Y:S08] R2UR UR10, R23 ;
    [B------:R-:W-:Y:S02] UIMAD UR8, UR10, UR5, URZ ;
    [B------:R-:W0:Y:S02] LDG.E.128 R4, desc[UR10][R2.64] ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep_u_s0 = eng.audit_sass(udp_then_stage0, arch=arch)
    hits_u_s0 = [f for f in rep_u_s0.findings if f.metadata.get("kind") == "r2ur_stall_hazard"]
    assert len(hits_u_s0) == 1
    assert hits_u_s0[0].metadata["hazards"][0]["consumer_kind"] == "stage0"

    # Clean negative: S12:- (12c with Y=0) before every Tier-3 Stage-0 consumer
    clean = """
.entry r2ur_stage0_clean
    [B------:R-:W-:-:S12] R2UR UR10, R23 ;
    [B------:R-:W0:Y:S02] LDCU.64 UR8, c[0x0][UR10] ;
    [B------:R-:W-:-:S12] R2UR UR12, R24 ;
    [B------:R-:W1:Y:S02] LDS.128 R4, [UR12] ;
    [B------:R-:W-:Y:S01] R2UR UR14, R25 ;
    [B------:R-:W-:-:S13] R2UR UR15, R26 ;
    [B------:R-:W2:Y:S02] LDG.E.128 R8, desc[UR14][R2.64] ;
    [B------:R-:W-:-:S12] R2UR UR16, R27 ;
    [B------:R-:W-:Y:S02] ARRIVES [UR16] ;
    [B------:R-:W-:-:S12] R2UR UR18, R28 ;
    [B------:R-:W-:Y:S02] UTCHMMA.16816.F32.BF16 tmem[UR18], gdesc[UR4], gdesc[UR6], idesc[UR8] ;
    [B012---:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean, arch=arch).findings == []
    if arch == "sm_103a":
        assert _offline_engine(rules={"S103-011"}).audit_sass(clean, arch="sm_103a").findings == []


# ===========================================================================
# 8. S120-007: SM120 STG.E.{CS,EF} GDDR7 Writeback Spill Cliff (2.35x pJ/B)
# ===========================================================================


def test_s120_007_stg_cs_ef_gddr7_spill_positive_and_negative() -> None:
    eng = _offline_engine(rules={"S120-007"})

    bad = """
.entry sm120_stg_spill
L_k:
    [B------:R-:W-:Y:S04] STG.E.EF.128 desc[UR4][R2.64], R4 ;
    [B------:R-:W-:Y:S04] STG.E.CS.128 desc[UR4][R2.64+0x10], R8 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_k ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = eng.audit_sass(bad, arch="sm_120")
    assert len(rep.findings) == 1
    f = rep.findings[0]
    assert f.rule_id == "S120-007"
    assert f.severity == "high"
    assert f.metadata["kind"] == "stg_cs_ef_gddr7_spill"
    assert f.metadata["ef_count"] == 1
    assert f.metadata["cs_count"] == 1
    assert f.metadata["energy_multiplier"] == pytest.approx(2.35)
    assert f.metadata["gddr7_memutil_pct"] == pytest.approx(39.0)

    # Arch scoping: S120-007 must NOT fire on B300 (sm_103a)
    assert eng.audit_sass(bad, arch="sm_103a").findings == []

    # Clean negative: plain STG.E and STG.E.WT stay L2-resident (<= 0.9% MemUtil)
    clean = """
.entry sm120_stg_clean
L_k:
    [B------:R-:W-:Y:S04] STG.E.128 desc[UR4][R2.64], R4 ;
    [B------:R-:W-:Y:S04] STG.E.WT.128 desc[UR4][R2.64+0x10], R8 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_k ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean, arch="sm_120").findings == []


# ===========================================================================
# 9. S103-009 Extension: B300 Bare LDG.E.CS (2.28x, 41.1% MemUtil) + .NA/.LU
# ===========================================================================


def test_s103_009_bare_ldg_cs_hbm3e_spill_positive_and_negative() -> None:
    eng = _offline_engine(rules={"S103-009"})

    bad = """
.entry b300_ldg_cs_and_na
    [B------:R-:W0:Y:S02] LDG.E.CS.128 R4, desc[UR4][R2.64] ;
    [B------:R-:W0:Y:S02] LDG.E.NA.128 R8, desc[UR4][R2.64+0x10] ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    rep = eng.audit_sass(bad, arch="sm_103a")
    by_kind = {f.metadata["kind"]: f for f in rep.findings}
    assert set(by_kind.keys()) == {"bare_ldg_cs_hbm3e_spill", "bare_ldg_na_lu_1way_ef"}
    f_cs = by_kind["bare_ldg_cs_hbm3e_spill"]
    assert f_cs.severity == "high"
    assert f_cs.metadata["energy_multiplier"] == pytest.approx(2.28)
    assert f_cs.metadata["hbm3e_memutil_pct"] == pytest.approx(41.1)
    f_na = by_kind["bare_ldg_na_lu_1way_ef"]
    assert f_na.metadata["energy_multiplier"] == pytest.approx(3.44)
    assert "-68.1%" in f_na.detail

    # Clean negative: rescued by desc[0x16f00000] (UR6=URZ, UR7=0x16f00000) or .ENL2
    clean = """
.entry b300_ldg_cs_rescued
    [B------:R-:W-:Y:S01] UMOV UR6, URZ ;
    [B------:R-:W-:-:S13] UMOV UR7, 0x16f00000 ;
    [B------:R-:W0:Y:S02] LDG.E.CS.128 R4, desc[UR6][R2.64] ;
    [B------:R-:W0:Y:S02] LDG.E.CS.ENL2.128 R8, desc[UR4][R2.64+0x10] ;
    [B0-----:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert eng.audit_sass(clean, arch="sm_103a").findings == []


# ===========================================================================
# 10. Rewrite Guards: RD8 Front T C9 [Y=0, S01] == 2.000c Per-Warp Floor
# ===========================================================================


def test_sm120_shfl_ffma_y0_rd8_c9_guards() -> None:
    p = Sm120ShflFfmaY0Pass(bridge=None)

    # Guard 1: Non-split-warp loop (SHFL + FFMA in same loop -> solo W<=4 -50% trap) -> SKIP!
    solo_mixed = """.entry solo_shfl_ffma
L_one:
    [B------:R-:W-:Y:S01] FFMA R10, R4, R5, R10 ;
    [B------:R-:W-:Y:S01] FFMA R11, R4, R6, R11 ;
    [B------:R-:W-:Y:S01] FFMA R12, R7, R8, R12 ;
    [B------:R-:W-:Y:S01] FFMA R13, R7, R9, R13 ;
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R21, R20, 0x10, 0x1f ;
    [B0-----:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_one ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert p.analyze(parse_frozen_sass(solo_mixed, arch="sm_120")[0]) == []

    # Guard 2: Interleaved FFMA || UDP loop (-15..-35% even at W=8, 16) -> SKIP!
    ffma_udp = """.entry split_ffma_udp
    [B------:R-:W-:-:S05] @P1 BRA L_shfl ;
L_ffma:
    [B------:R-:W-:Y:S01] FFMA R10, R4, R5, R10 ;
    [B------:R-:W-:Y:S01] UIADD3 UR4, UR4, 0x1, URZ ;
    [B------:R-:W-:Y:S01] FFMA R11, R4, R6, R11 ;
    [B------:R-:W-:Y:S01] UIADD3 UR5, UR5, 0x1, URZ ;
    [B------:R-:W-:Y:S01] FFMA R12, R7, R8, R12 ;
    [B------:R-:W-:Y:S01] FFMA R13, R7, R9, R13 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_ffma ;
    [B------:R-:W-:-:S05] EXIT ;
L_shfl:
    [B------:R-:W0:Y:S02] SHFL.BFLY PT, R21, R20, 0x10, 0x1f ;
    [B0-----:R-:W-:-:S05] @P2 BRA L_shfl ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert p.analyze(parse_frozen_sass(ffma_udp, arch="sm_120")[0]) == []


def test_ws_yield_polarize_rd8_c9_guards() -> None:
    p = WsYieldPolarizePass(bridge=None)

    # Guard 1: All HMMA locked at Y=0 due to stall >= 12 (OPEX) -> refuse blanket SM120 Y00 (-6.9% T5-C)!
    opex_locked_hmma = """.entry ws_y00_guard
    [B------:R-:W-:-:S05] @P1 BRA L_alu ;
L_mma:
    [B------:R-:W-:-:S13] HMMA.16816.F32 R16, R4, R8, R16 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_mma ;
    [B------:R-:W-:-:S05] EXIT ;
L_alu:
    [B------:R-:W-:Y:S06] IADD3 R25, PT, PT, R24, 0x1, RZ ;
    [B------:R-:W-:Y:S06] IADD3 R26, PT, PT, R24, 0x2, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P2, PT, R26, RZ, PT ;
    [B------:R-:W-:-:S05] @P2 BRA L_alu ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    assert p.analyze(parse_frozen_sass(opex_locked_hmma, arch="sm_120")[0]) == []

    # Guard 2: Non-split-warp single block with S01 FFMA -> do NOT clear Y=0 on S01 FFMA (-50% solo W<=4)!
    single_blk_s01 = """.entry single_blk_s01_ffma
    [B------:R-:W-:-:S08] HMMA.16816.F32 R16, R4, R8, R16 ;
    [B------:R-:W-:Y:S01] FFMA R10, R4, R5, R10 ;
    [B------:R-:W-:Y:S01] FFMA R11, R4, R6, R11 ;
    [B------:R-:W-:Y:S06] IADD3 R25, PT, PT, R24, 0x1, RZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    sites = p.analyze(parse_frozen_sass(single_blk_s01, arch="sm_120")[0])
    cleared_idxs = [s.insn_idx for s in sites if s.metadata["action"] == "clear_alu_yield"]
    # S01 FFMA (idx 1, 2) must be skipped; S06 IADD3 (idx 3) may be polarized
    assert 1 not in cleared_idxs and 2 not in cleared_idxs
    assert 3 in cleared_idxs

    # Guard 3: Split-warp co-resident ALU loop interleaving S01 FFMA || UDP -> skip S01 FFMA (-15..-35%)!
    split_ffma_udp = """.entry ws_split_ffma_udp
    [B------:R-:W-:-:S05] @P1 BRA L_alu ;
L_mma:
    [B------:R-:W-:-:S08] HMMA.16816.F32 R16, R4, R8, R16 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:-:S05] @P0 BRA L_mma ;
    [B------:R-:W-:-:S05] EXIT ;
L_alu:
    [B------:R-:W-:Y:S01] FFMA R10, R4, R5, R10 ;
    [B------:R-:W-:Y:S01] UIADD3 UR4, UR4, 0x1, URZ ;
    [B------:R-:W-:Y:S01] FFMA R11, R4, R6, R11 ;
    [B------:R-:W-:Y:S01] UIADD3 UR5, UR5, 0x1, URZ ;
    [B------:R-:W-:Y:S06] IADD3 R25, PT, PT, R24, 0x1, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P2, PT, R25, RZ, PT ;
    [B------:R-:W-:-:S05] @P2 BRA L_alu ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    sites_udp = p.analyze(parse_frozen_sass(split_ffma_udp, arch="sm_120")[0])
    cleared_udp = [s.insn_idx for s in sites_udp if s.metadata["action"] == "clear_alu_yield"]
    # idx 5 and 7 are S01 FFMA inside interleaved FFMA||UDP loop -> skipped!
    assert 5 not in cleared_udp and 7 not in cleared_udp
    assert 9 in cleared_udp


# ---------------------------------------------------------------------------
# 8. RD8 Front U C13: Native IEEE-754 FHFMA FP16/BF16 Peephole Fusion Pass
# ---------------------------------------------------------------------------


def test_fhfma_peephole_bf16_fp16_guards_and_orchestrator() -> None:
    from sasskit.backend.cubit_bridge import CubitBridge
    from sasskit.rewrite import FhfmaPeepholePass, RewritePipeline, get_pass
    from sasskit.tune.orchestrator import TuneConfig, TuneOrchestrator

    bridge = CubitBridge()
    if not bridge.has_v2_api:
        pytest.skip("Requires live cubit v2 API")

    assert isinstance(get_pass("fhfma-peephole", bridge=bridge), FhfmaPeepholePass)
    pipe = RewritePipeline(bridge=bridge)

    # 1. BF16 H0 (SHF.L.U32) + H1 (LOP3.LUT 0xffff0000) -> FHFMA.BF16 (with wait-mask preservation)
    bf16_sass = """.entry fhfma_bf16_k
    .reg R0-R15
    .regcount 32
    [B------:R-:W0:Y:S02] LDC.64 R4, c[0x0][0x380] ;
    [B0-----:R-:W-:Y:S06] SHF.L.U32 R8, R4, 0x10, RZ ;
    [B------:R-:W-:Y:S06] LOP3.LUT R9, R5, 0xffff0000, RZ, 0xc0, !PT ;
    [B------:R-:W-:Y:S04] FFMA R6, R8, R9, R6 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    res_bf = pipe.run(bf16_sass, ["fhfma-peephole"], arch="sm_120", verify=True)
    assert res_bf.pass_results[0].applied is True
    assert res_bf.pass_results[0].rolled_back is False
    assert "[B0-----:R-:W-:Y:S04] FHFMA.BF16 R6, R4, R5.H1, R6 ;" in res_bf.final_sass
    assert "SHF.L.U32" not in res_bf.final_sass and "LOP3.LUT" not in res_bf.final_sass

    # 2. FP16 H1/H0 (HADD2.F32) -> FHFMA on SM120
    fp16_sass = """.entry fhfma_fp16_k
    .reg R0-R15
    .regcount 32
    [B------:R-:W-:Y:S06] HADD2.F32 R8, -RZ, R4.H1_H1 ;
    [B------:R-:W-:Y:S06] HADD2.F32 R9, -RZ, R5.H0_H0 ;
    [B------:R-:W-:Y:S04] FFMA R6, R8, R9, R6 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    res_fp = pipe.run(fp16_sass, ["fhfma-peephole"], arch="sm_120", verify=True)
    assert res_fp.pass_results[0].applied is True
    assert res_fp.pass_results[0].rolled_back is False
    assert "FHFMA R6, R4.H1, R5, R6 ;" in res_fp.final_sass
    assert "HADD2.F32" not in res_fp.final_sass

    # 3. Negative guard: live unpacked temp R8 after FFMA -> refused!
    live_temp = bf16_sass.replace(
        "[B------:R-:W-:-:S05] EXIT ;",
        "[B------:R-:W-:Y:S06] FADD R10, R6, R8 ;\n    [B------:R-:W-:-:S05] EXIT ;",
    )
    res_live = pipe.run(live_temp, ["fhfma-peephole"], arch="sm_120", verify=True)
    assert res_live.pass_results[0].applied is False

    # 4. Negative guard: accumulator Rc == unpacked temp -> refused!
    acc_temp = bf16_sass.replace("FFMA R6, R8, R9, R6 ;", "FFMA R6, R8, R9, R8 ;")
    res_acc = pipe.run(acc_temp, ["fhfma-peephole"], arch="sm_120", verify=True)
    assert res_acc.pass_results[0].applied is False

    # 5. Negative guard: PC-sensitive CALL/RET kernel -> refused fail-closed!
    call_k = bf16_sass.replace(
        "[B------:R-:W-:-:S05] EXIT ;",
        "[B------:R-:W-:Y:S05] CALL.REL.NOINC L_sub ;\n    [B------:R-:W-:-:S05] EXIT ;\nL_sub:\n    [B------:R-:W-:-:S05] RET.REL.NODEC R14 0x0 ;",
    )
    res_call = pipe.run(call_k, ["fhfma-peephole"], arch="sm_120", verify=False)
    assert res_call.pass_results[0].applied is False

    # 6. TuneOrchestrator emits rw_fhfma_peephole automatically on eligible kernels
    seed_cubin, _ = bridge.asm_standalone(fp16_sass, arch="sm_120")
    orch = TuneOrchestrator(bridge=bridge)
    tres = orch.tune(
        seed_cubin,
        config=TuneConfig(
            arch="sm_120",
            stage2_enabled=False,
            run_silicon=False,
            skip_stage1_portfolio=True,
            max_workers=2,
            max_regression_pct=25.0,
        ),
    )
    assert any(c.candidate_id == "rw_fhfma_peephole" for c in tres.candidates), [c.candidate_id for c in tres.candidates]


# ---------------------------------------------------------------------------
# 9. Gate 1 Fail-Closed RD8 P0 Silicon Soundness Enforcement (Funnel + Pipeline)
# ---------------------------------------------------------------------------


def test_gate1_funnel_and_pipeline_reject_rd8_p0_soundness_regressions() -> None:
    from sasskit.backend.cubit_bridge import CubitBridge
    from sasskit.certify.funnel import CertificationFunnel
    from sasskit.rewrite.pipeline import RewritePipeline, RewriteResult, Site

    bridge = CubitBridge()
    if not bridge.has_v2_api:
        pytest.skip("Requires live cubit v2 API")

    clean_seed = """.entry rd8_gate1_k
    .reg R0-R15
    .regcount 32
    [B------:R-:W2:Y:S02] S2R R4, SR_CTAID.X ;
    [B--2---:R-:W-:Y:S06] IADD3 R6, PT, PT, R4, 0x1, RZ ;
    [B------:R-:W-:Y:S02] LDGSTS.E.BYPASS.128 [R8], desc[UR4][R10.64], PT ;
    [B------:R-:W0:Y:S01] LDGDEPBAR ;
    [B------:R-:W-:Y:S02] LDGSTS.E.BYPASS.128 [R8+0x400], desc[UR4][R12.64], PT ;
    [B------:R-:W0:Y:S01] LDGDEPBAR ;
    [B------:R-:W-:-:S04] DEPBAR.LE SB0, 0x1 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    seed_cubin, _ = bridge.asm_standalone(clean_seed, arch="sm_120")
    funnel = CertificationFunnel(bridge, seed_cubin, clean_seed, "rd8_gate1_k", "sm_120")

    # 1. Introducing [W2:Y:S01] -> [B2] MUST be rejected at Gate 1 (by cubit barrier-arm or RD8 P0)
    bad_wx = clean_seed.replace("[B------:R-:W2:Y:S02] S2R R4", "[B------:R-:W2:Y:S01] S2R R4")
    cert_wx, _ = funnel.evaluate_cpu_gates(bad_wx, candidate_id="bad_wx_s01", standalone=True)
    assert cert_wx.accepted is False
    g1_wx = next(g for g in cert_wx.gates if g.gate == "gate1_legality")
    assert g1_wx.ok is False

    # 2. Introducing DEPBAR.LE S03 (< 4) MUST be rejected specifically by RD8 P0 Gate 1 guard!
    bad_dep = clean_seed.replace(
        "[B------:R-:W-:-:S04] DEPBAR.LE SB0, 0x1 ;",
        "[B------:R-:W-:Y:S03] DEPBAR.LE SB0, 0x1 ;",
    )
    cert_dep, _ = funnel.evaluate_cpu_gates(bad_dep, candidate_id="bad_dep_s03", standalone=True)
    assert cert_dep.accepted is False
    g1_dep = next(g for g in cert_dep.gates if g.gate == "gate1_legality")
    assert g1_dep.ok is False and "RD8 P0 silicon soundness" in g1_dep.detail and "COM-014" in g1_dep.detail

    # 3. Introducing single-buffered LDGSTS.E.BYPASS SMEM-WAW ([R8+0x400] -> [R8]) MUST be rejected by COM-015!
    bad_waw = clean_seed.replace("[R8+0x400]", "[R8]")
    cert_waw, _ = funnel.evaluate_cpu_gates(bad_waw, candidate_id="bad_ldgsts_waw", standalone=True)
    assert cert_waw.accepted is False
    g1_waw = next(g for g in cert_waw.gates if g.gate == "gate1_legality")
    assert g1_waw.ok is False and "RD8 P0 silicon soundness" in g1_waw.detail and "COM-015" in g1_waw.detail

    # 4. Introducing S2UR on non-uniform SR_TID.X MUST be rejected by COM-006!
    bad_s2ur = clean_seed.replace(
        "[B------:R-:W-:-:S05] EXIT ;",
        "[B------:R-:W3:Y:S02] S2UR UR6, SR_TID.X ;\n    [B---3--:R-:W-:-:S05] EXIT ;",
    )
    cert_s2ur, _ = funnel.evaluate_cpu_gates(bad_s2ur, candidate_id="bad_s2ur_tid", standalone=True)
    assert cert_s2ur.accepted is False
    g1_s2ur = next(g for g in cert_s2ur.gates if g.gate == "gate1_legality")
    assert g1_s2ur.ok is False and "RD8 P0 silicon soundness" in g1_s2ur.detail and "COM-006" in g1_s2ur.detail

    # 5. Clean DEPBAR.LE S04:Y fix (S >= 4 is legal for both Y=0 and Y=1) passes Gate 1 cleanly
    good_fix = clean_seed.replace(
        "[B------:R-:W-:-:S04] DEPBAR.LE SB0, 0x1 ;",
        "[B------:R-:W-:Y:S04] DEPBAR.LE SB0, 0x1 ;",
    )
    cert_ok, _ = funnel.evaluate_cpu_gates(good_fix, candidate_id="good_dep_s04_y1", standalone=True)
    g1_ok = next(g for g in cert_ok.gates if g.gate == "gate1_legality")
    assert g1_ok.ok is True, g1_ok.detail

    # 6. RewritePipeline atomically rolls back a faulty pass introducing DEPBAR.LE S03 (< 4)
    class _FaultyRd8DepbarPass:
        name = "faulty-rd8-depbar-s03"
        supported_archs = frozenset({"sm_120"})

        def analyze(self, kernel, plan=None):
            return [Site(insn_idx=6, end_idx=7, detail="lower DEPBAR.LE S04 -> S03")]

        def apply(self, kernel, sites):
            return RewriteResult(
                pass_name=self.name,
                applied=True,
                sites_found=1,
                sites_applied=1,
                sass_text=kernel.raw_text.replace(
                    "[B------:R-:W-:-:S04] DEPBAR.LE SB0, 0x1 ;",
                    "[B------:R-:W-:Y:S03] DEPBAR.LE SB0, 0x1 ;",
                ),
                detail="Injected RD8 DEPBAR.LE S03 hazard",
            )

    pipe = RewritePipeline(bridge=bridge)
    pres = pipe.run(clean_seed, [_FaultyRd8DepbarPass()], arch="sm_120", verify=True)
    assert pres.final_sass == clean_seed
    assert pres.pass_results[0].applied is False
    assert pres.pass_results[0].rolled_back is True
    assert "RD8 P0 silicon soundness" in pres.pass_results[0].rollback_reason

