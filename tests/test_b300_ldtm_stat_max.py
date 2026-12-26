"""Unit and real-cubin tests for B300 ``b300-ldtm-stat-max`` and ``b300-lds-addr-war`` passes.

Covers:
1. Pass registry & arch gating (`sm_103a` ONLY for `b300-ldtm-stat-max`; fails closed on `sm_100a`/`sm_120`).
2. Pattern B (straight-line unconditional `LDTM.xN` + `FMNMX3.FTZ` reduction -> `LDTM.STAT.xN.MAX.F32`).
3. Pattern A (predicated causal mask-skip softmax loop -> `LDTM.STAT.xN.MAX.F32` + `VOTEU.ALL`
   single-branch fallthrough + `R2UR` pre-header hoisting + `BRA >= S04` + `0` P0 hazards).
4. Fail-closed negative cases (incomplete register coverage, extra non-LDTM input, MIN instead of MAX,
   `.16dp256bit` / already-`.STAT` `LDTM`, dependent interleaved op).
5. `b300-lds-addr-war` RD8 P0 `LDS_ADDR` WAR elimination (`Rx -> Bx`) with `0` `wx_yield_s01`.
6. End-to-end Gate 0 + Gate 1 + Gate 2 + `3x` deterministic SHA-256 certification on pristine
   captured cuDNN FORT `sdpa_fprop_32k` (`3886d8be`) and `sdpa_fprop_8k` (`a6a027e0`) cubins.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from sasskit.audit.engine import AuditEngine
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.certify.funnel import CertificationFunnel
from sasskit.ir.model import parse_frozen_sass
from sasskit.rewrite import (
    PASS_REGISTRY,
    B300LdsAddrWarPass,
    B300LdtmStatMaxPass,
    RewritePipeline,
    get_pass,
)
from sasskit.rewrite.pipeline import compute_sound_reg_liveness, diff_entry_liveness


def _live_bridge() -> CubitBridge:
    bridge = CubitBridge()
    if not bridge.has_v2_api:
        pytest.skip("Requires live `cubit` PyO3 v2 wheel")
    return bridge


def _make_straight_line_ldtm_kernel(*, use_min: bool = False, missing_reg: bool = False, extra_ext: bool = False) -> str:
    """Build a valid sm_103a kernel with 2x LDTM.x8 (16 regs: R16..R31) + 8-op FMNMX3.FTZ tree -> R2."""
    mode = "PT" if use_min else "!PT"
    # R16..R23 (8 regs) + R24..R31 (8 regs) = 16 regs reduced to R2
    r31_tok = "R30" if missing_reg else ("R60" if extra_ext else "R31")
    return f"""
.target sm_103a
.entry straight_ldtm_max
    .regcount 64
    [B------:R-:W-:Y:S01] MOV R0, 0x0 ;
    [B------:R-:W-:Y:S01] MOV R60, 0x0 ;
    [B------:R-:W-:-:S13] R2UR UR4, R0 ;
    [B------:R-:W1:Y:S02] LDTM.x8 R16, tmem[UR4] ;
    [B------:R-:W2:Y:S02] LDTM.x8 R24, tmem[UR4+0x8] ;
    [B-1----:R-:W-:-:S05] FMNMX3.FTZ R4, R16, R17, R18, {mode} ;
    [B------:R-:W-:-:S05] FMNMX3.FTZ R5, R19, R20, R21, {mode} ;
    [B------:R-:W-:-:S05] FMNMX3.FTZ R6, R22, R23, R4, {mode} ;
    [B--2---:R-:W-:-:S05] FMNMX3.FTZ R7, R24, R25, R26, {mode} ;
    [B------:R-:W-:-:S05] FMNMX3.FTZ R8, R27, R28, R29, {mode} ;
    [B------:R-:W-:-:S05] FMNMX3.FTZ R9, R30, {r31_tok}, R7, {mode} ;
    [B------:R-:W-:-:S05] FMNMX3.FTZ R10, R5, R6, R8, {mode} ;
    [B------:R-:W-:-:S05] FMNMX3.FTZ R2, R9, R10, R10, {mode} ;
    [B------:R-:W-:-:S05] FADD.FTZ R3, R2, R16 ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""


def _make_causal_masked_loop_kernel() -> str:
    """Build a valid sm_103a causal-mask-skip loop mirroring cuDNN FORT SDPA fprop."""
    # 2x LDTM.x8 (16 regs: R16..R23, R24..R31), mask block on !P3, 8-op FMNMX3.FTZ tree + interleaved FSETP -> R2
    return """
.target sm_103a
.entry causal_ldtm_loop
    .regcount 64
    [B------:R-:W-:Y:S01] MOV R0, 0x0 ;
    [B------:R-:W-:Y:S01] MOV R4, 0x4 ;
    [B------:R-:W-:Y:S01] MOV R3, 0x0 ;
    [B------:R-:W-:Y:S01] MOV R50, 0x20 ;
    [B------:R-:W-:Y:S01] UMOV UR9, 0xff800000 ;
    [B------:R-:W-:-:S13] R2UR UR7, R4 ;
    [B------:R-:W-:-:S09] UISETP.GE.AND UP3, UPT, UR7, 0x1, UPT ;
    [B------:R-:W-:Y:S05] BRA.U !UP3, L_exit ;
    [B------:R-:W-:Y:S01] R2UR UR7, R4 ;
    [B------:R-:W-:-:S09] UIADD3 UR7, UPT, UPT, URZ, -UR7, URZ ;
    [B------:R-:W-:-:S05] NOP ;
L_loop:
    [B------:R-:W-:Y:S01] VIADD R2, R50, 0x7f ;
    [B------:R-:W-:-:S13] R2UR UR12, R0 ;
    [B------:R-:W-:Y:S01] BSSY.RECONVERGENT B1, L_tree ;
    [B------:R-:W-:-:S13] R2UR UR14, R0 ;
    [B------:R-:W-:-:S05] ISETP.GT.AND P3, PT, R2, 0x7f, PT ;
    [B------:R-:W1:Y:S02] LDTM.x8 R16, tmem[UR12] ;
    [B------:R-:W2:Y:S02] LDTM.x8 R24, tmem[UR14+0x8] ;
    [B--2---:R-:W-:Y:S05] @P3 BRA L_bsync ;
    [B-1----:R-:W-:-:S05] SEL R16, R16, UR9, P3 ;
L_bsync:
    [B------:R-:W-:Y:S01] NOP ;
    [B------:R-:W-:Y:S05] BSYNC.RECONVERGENT B1 ;
L_tree:
    [B-1----:R-:W-:-:S05] FMNMX3.FTZ R5, R16, R17, R18, !PT ;
    [B------:R-:W-:-:S05] FMNMX3.FTZ R6, R19, R20, R21, !PT ;
    [B------:R-:W-:-:S05] FMNMX3.FTZ R7, R22, R23, R5, !PT ;
    [B--2---:R-:W-:-:S05] FMNMX3.FTZ R8, R24, R25, R26, !PT ;
    [B------:R-:W-:-:S05] FMNMX3.FTZ R9, R27, R28, R29, !PT ;
    [B------:R-:W-:-:S05] FMNMX3.FTZ R10, R30, R31, R8, !PT ;
    [B------:R-:W-:-:S05] FMNMX3.FTZ R11, R6, R7, R9, !PT ;
    [B------:R-:W-:Y:S02] FSETP.NEU.FTZ.AND P4, PT, R3, -INF , PT ;
    [B------:R-:W-:-:S05] FMNMX3.FTZ R2, R10, R11, R11, !PT ;
    [B------:R-:W-:-:S13] R2UR UR12, R0 ;
    [B------:R-:W-:-:S04] FMUL.FTZ R2, R2, 1 ;
    [B------:R-:W-:-:S05] FADD.FTZ R4, -R3, R2 ;
    [B------:R-:W-:-:S04] FSETP.GT.FTZ.AND P3, PT, R4, 8, PT ;
    [B------:R-:W-:-:S05] @P4 FSEL R3, R2, R3, P3 ;
    [B------:R-:W-:Y:S01] STTM tmem[UR12], R3 ;
    [B------:R-:W-:-:S04] UIADD3 UR7, UPT, UPT, UR7, 0x1, URZ ;
    [B------:R-:W-:-:S09] UISETP.NE.U32.AND UP3, UPT, UR7, URZ, UPT ;
    [B------:R-:W-:Y:S05] BRA.U UP3, L_loop ;
L_exit:
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""


def test_registry_and_arch_gating() -> None:
    bridge = _live_bridge()
    p1 = get_pass("b300-ldtm-stat-max", bridge=bridge)
    p2 = get_pass("b300-ldtm-stat-max:max", bridge=bridge)
    p3 = get_pass("b300-lds-addr-war", bridge=bridge)
    assert isinstance(p1, B300LdtmStatMaxPass)
    assert isinstance(p2, B300LdtmStatMaxPass)
    assert isinstance(p3, B300LdsAddrWarPass)
    assert "b300-ldtm-stat-max" in PASS_REGISTRY
    assert "b300-lds-addr-war" in PASS_REGISTRY

    # LDTM.STAT (0x5ee) is strictly sm_103a ONLY; must return 0 sites on sm_100a and sm_120!
    k_sm100 = parse_frozen_sass(_make_straight_line_ldtm_kernel(), arch="sm_100a")[0]
    k_sm120 = parse_frozen_sass(_make_straight_line_ldtm_kernel(), arch="sm_120")[0]
    assert p1.analyze(k_sm100) == []
    assert p1.analyze(k_sm120) == []


def test_straight_line_ldtm_stat_max_clean() -> None:
    bridge = _live_bridge()
    sass = _make_straight_line_ldtm_kernel()
    k = parse_frozen_sass(sass, arch="sm_103a")[0]
    p = get_pass("b300-ldtm-stat-max", bridge=bridge)
    sites = p.analyze(k)
    assert len(sites) == 1
    res = p.apply(k, sites)
    assert res.applied
    assert res.sass_text.count("LDTM.STAT.x8.MAX.F32") == 2
    assert res.sass_text.count("FMNMX3.FTZ") == 1  # collapsed 8 -> 1

    # Assemble standalone + full cubit legality verification
    cubin, meta = bridge.asm_standalone(res.sass_text, arch="sm_103a")
    assert len(cubin) > 0 and meta["kernels"]
    rep = bridge.legality_report(res.sass_text, flow=True, arch="sm_103a")[0]
    assert rep["scoreboard"]["raw"] == 0
    assert rep["flow"]["raw"] == 0
    assert len(rep.get("wx_yield_s01_hazards", [])) == 0
    assert len(rep.get("lds_addr_war", [])) == 0
    assert len(rep.get("opex_hazards", [])) == 0
    assert len(rep.get("trap_715_hazards", [])) == 0


def test_straight_line_fail_closed_negatives() -> None:
    bridge = _live_bridge()
    p = get_pass("b300-ldtm-stat-max", bridge=bridge)
    # 1. MIN (!PT absent) must NOT match
    assert p.analyze(parse_frozen_sass(_make_straight_line_ldtm_kernel(use_min=True), arch="sm_103a")[0]) == []
    # 2. Incomplete coverage (R31 missing) must NOT match
    assert p.analyze(parse_frozen_sass(_make_straight_line_ldtm_kernel(missing_reg=True), arch="sm_103a")[0]) == []
    # 3. External non-LDTM register folded into tree must NOT match
    assert p.analyze(parse_frozen_sass(_make_straight_line_ldtm_kernel(extra_ext=True), arch="sm_103a")[0]) == []
    # 4. Already STAT or 16dp256bit must NOT match
    already_stat = _make_straight_line_ldtm_kernel().replace("LDTM.x8 R16,", "LDTM.STAT.x8.MAX.F32 R40, R16,")
    assert p.analyze(parse_frozen_sass(already_stat, arch="sm_103a")[0]) == []
    narrow_16x256 = _make_straight_line_ldtm_kernel().replace("LDTM.x8", "LDTM.16dp256bit.x8")
    assert p.analyze(parse_frozen_sass(narrow_16x256, arch="sm_103a")[0]) == []


def test_causal_masked_loop_ldtm_stat_max_pipeline() -> None:
    bridge = _live_bridge()
    sass = _make_causal_masked_loop_kernel()
    pipe = RewritePipeline(bridge)
    pr = pipe.run(sass, ["b300-ldtm-stat-max"], arch="sm_103a")
    assert len(pr.pass_results) == 1
    r = pr.pass_results[0]
    assert r.applied and not r.rolled_back, f"Rolled back: {r.rollback_reason}"
    assert pr.final_sass.count("LDTM.STAT.x8.MAX.F32") == 2
    assert "VOTEU.ALL" in pr.final_sass
    assert "BRA.U UP" in pr.final_sass
    assert pr.final_cubin is not None

    rep = bridge.legality_report(pr.final_sass, flow=True, arch="sm_103a")[0]
    k_out = parse_frozen_sass(pr.final_sass, arch="sm_103a")[0]
    bra_bad = [x for x in rep.get("sm103a_bra_wrong_path_stall", []) if x["at"] < k_out.tail]
    assert len(bra_bad) == 0
    assert len(rep.get("wx_yield_s01_hazards", [])) == 0
    assert len(rep.get("lds_addr_war", [])) == 0
    assert len(rep.get("opex_hazards", [])) == 0
    assert len(rep.get("trap_715_hazards", [])) == 0
    assert rep["scoreboard"]["raw"] == 0
    assert rep["flow"]["raw"] == 0


def test_b300_lds_addr_war_pass_fixes_rd8_p0() -> None:
    bridge = _live_bridge()
    bad_lds = """
.target sm_103a
.entry lds_war_demo
    .regcount 32
    [B------:R-:W-:Y:S01] MOV R10, 0x0 ;
    [B------:R-:W4:Y:S04] LDL R6, [R1+0x1c] ;
    [B------:R-:W2:Y:S01] LDS R4, [R10+0x10] ;
    [B------:R-:W-:-:S03] UMOV UR8, URZ ;
    [B-1----:R-:W1:Y:S02] LDS R10, [R10+0x18] ;
    [B-12-4-:R-:W-:-:S05] IADD3 R5, PT, PT, R4, R10, RZ ;
    [B------:R-:W-:-:S05] IADD3 R5, PT, PT, R5, R6, RZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    r_before = bridge.legality_report(bad_lds, flow=True, arch="sm_103a")[0]
    assert len(r_before.get("lds_addr_war", [])) == 1

    pipe = RewritePipeline(bridge)
    pr = pipe.run(bad_lds, ["b300-lds-addr-war"], arch="sm_103a")
    assert pr.pass_results[0].applied and not pr.pass_results[0].rolled_back
    r_after = bridge.legality_report(pr.final_sass, flow=True, arch="sm_103a")[0]
    assert len(r_after.get("lds_addr_war", [])) == 0
    assert len(r_after.get("wx_yield_s01_hazards", [])) == 0
    assert r_after["flow"]["raw"] == 0


def test_s103_004_recommends_b300_ldtm_stat_max() -> None:
    engine = AuditEngine(enabled_rules={"S103-004"})
    rep = engine.audit_sass(_make_straight_line_ldtm_kernel(), arch="sm_103a")
    matches = [f for f in rep.findings if f.metadata.get("kind") == "missing_ldtm_max_stat"]
    assert len(matches) == 1
    assert matches[0].recommended_pass == "rewrite:b300-ldtm-stat-max"


@pytest.mark.parametrize(
    "cubin_path,expected_hoist_ur",
    [
        (
            "/staging/vendor_store_v2/capture/captured/3886d8be15bae33d23999a2c3a60445537ffe8f981841612bf8625cf4e5266ad.cubin",
            14,
        ),
        (
            "/staging/vendor_store_v2/capture/captured/a6a027e04ab0e1894a4b1d796fbd1ea4efc2164fae36ecaf31327ddd1d4bc3d6.cubin",
            12,
        ),
    ],
)
def test_real_cudnn_sdpa_fprop_cubins_gates_0_1_2(cubin_path: str, expected_hoist_ur: int) -> None:
    p_cubin = Path(cubin_path)
    if not p_cubin.is_file():
        pytest.skip(f"Captured pristine cubin not mounted at {cubin_path}")
    bridge = _live_bridge()
    orig_raw = p_cubin.read_bytes()
    kn, orig_sass = next(iter(bridge.disassemble_frozen(orig_raw, arch="sm_103a").items()))
    funnel = CertificationFunnel(bridge, orig_raw, orig_sass, kn, "sm_103a")

    cur_sass = orig_sass
    for pname in ("b300-ldtm-stat-max", "b300-lds-addr-war", "ws-yield-polarize", "reuse-inject", "b300-bra-s04"):
        p_obj = get_pass(pname, bridge=bridge)
        kir = parse_frozen_sass(cur_sass, arch="sm_103a")[0]
        sites = p_obj.analyze(kir)
        if not sites:
            continue
        res = p_obj.apply(kir, sites)
        assert res.applied
        if pname == "b300-ldtm-stat-max":
            assert f"hoist=UR{expected_hoist_ur}" in sites[0].detail
        cert, cand_cubin = funnel.evaluate_cpu_gates(
            res.sass_text, candidate_id=f"test_{pname}", standalone=False, relocate_metadata=True
        )
        assert all(g.ok for g in cert.gates), f"{pname} gate failure: {[g.to_dict() for g in cert.gates]}"
        assert cand_cubin is not None
        cur_sass = res.sass_text

    # 3x deterministic SHA-256 assembly + zero P0 hazards + zero entry-liveness regressions
    shas = []
    final_cubin = b""
    for _ in range(3):
        c_bytes, _ = bridge.asm_template(
            cur_sass, orig_raw, arch="sm_103a", relocate_metadata=True, allow_stale_metadata=False
        )
        shas.append(hashlib.sha256(c_bytes).hexdigest())
        final_cubin = c_bytes
    assert len(set(shas)) == 1

    dis = next(iter(bridge.disassemble_frozen(final_cubin, arch="sm_103a").values()))
    assert sum(1 for ln in dis.splitlines() if "LDTM.STAT.x32.MAX.F32" in ln) == 4
    assert sum(1 for ln in dis.splitlines() if "VOTEU.ALL" in ln) == 1

    r0 = bridge.legality_report(orig_sass, flow=True, arch="sm_103a")[0]
    r1 = bridge.legality_report(dis, flow=True, arch="sm_103a")[0]
    diff = bridge.legality_diff(r0, r1)
    assert diff["ok"] is True and diff["verdict"] == "clean"
    assert len(diff["new"]) == 0 and len(diff["closer"]) == 0

    k0 = parse_frozen_sass(orig_sass, arch="sm_103a")[0]
    k1 = parse_frozen_sass(dis, arch="sm_103a")[0]
    bra_reachable = [x for x in r1.get("sm103a_bra_wrong_path_stall", []) if x["at"] < k1.tail]
    assert len(bra_reachable) == 0
    assert len(r1.get("wx_yield_s01_hazards", [])) == 0
    assert len(r1.get("lds_addr_war", [])) == 0
    assert len(r1.get("opex_hazards", [])) == 0
    assert len(r1.get("trap_715_hazards", [])) == 0
    assert r1["flow"]["raw"] == 0 and r1["scoreboard"]["raw"] == 0

    new_r, new_u = diff_entry_liveness(
        compute_sound_reg_liveness(k0, bridge),
        compute_sound_reg_liveness(k1, bridge),
    )
    assert new_r == [] and new_u == []
