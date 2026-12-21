"""Tests for built-in sasskit.physics (pure stdlib), Track I passes, Track G CLI, and Gate 2 arch routing."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.certify.bench_local import evaluate_abba_pairs
from sasskit.certify.funnel import CertificationFunnel
from sasskit.cli import main as cli_main
from sasskit.physics import (
    DataStats,
    FittedStateModel,
    GovernorStateModelV2,
    GraphOpOption,
    HistoryContext,
    PairwiseLearnedPredictor,
    PhysicsDVFSParams,
    PhysicsDVFSPredictor,
    analyze_paired_log_contrast,
    compute_blackwell_occupancy,
    extract_features,
    holm_bonferroni,
    load_default_predictor,
    pdl_boundary_penalty_and_advice,
    search_graph_composition,
    should_transpose_b300_tc,
    student_t_two_sided_p,
    t_graph_update_ms,
    t_launch_ms,
)
from sasskit.rewrite.pipeline import RewritePipeline


def test_physics_pure_stdlib_and_arch_calibrated_models() -> None:
    """Loading SM120 & B300 calibrated hybrid models works with zero numpy imports."""
    m_sm120 = load_default_predictor(kind="hybrid", arch="sm_120")
    m_b300 = load_default_predictor(kind="hybrid", arch="sm_103a")
    assert isinstance(m_sm120, PairwiseLearnedPredictor) and m_sm120.fitted
    assert isinstance(m_b300, PairwiseLearnedPredictor) and m_b300.fitted
    assert m_sm120.prior.p.arch == "sm120" and m_sm120.prior.p.p_cap_w == 400.0
    assert m_b300.prior.p.arch == "sm103a" and m_b300.prior.p.p_cap_w == 1100.0
    assert m_b300.prior.p.has_tc_stretcher is True

    # Antisymmetry: f(a, a) == 0.0 strictly!
    sample = """
.entry dummy
    .reg R0-R15
    .regcount 16
    [B------:R-:W-:Y:S04] FFMA R4, R2, R3, R4 ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    f120 = extract_features(sample, arch="sm_120")
    fb300 = extract_features(sample, arch="sm_103a")
    assert abs(m_sm120.predict_pair(f120, f120).pred_log_ratio) < 1e-12
    assert abs(m_b300.predict_pair(fb300, fb300).pred_log_ratio) < 1e-12


def test_b300_transpose_gate_and_governor_v2() -> None:
    assert should_transpose_b300_tc(row_sparsity=0.25) is True
    assert should_transpose_b300_tc(row_sparsity=0.10, elem_sparsity=0.50) is False
    assert should_transpose_b300_tc(row_sparsity=0.0, elem_sparsity=0.75) is True

    g120 = GovernorStateModelV2.sm120_default()
    gb300 = GovernorStateModelV2.b300_default()
    slow_cool, _, _ = g120.simulate_trajectory([120.0], [50.0])
    slow_hot, h_hot, _ = g120.simulate_trajectory([430.0], [120.0])
    assert slow_cool == 0.0 and slow_hot > 0.10 and h_hot > 0.5
    # Universal 10 ms zero-recovery dead-zone:
    _, h_dead5, _ = gb300.simulate_trajectory([1150.0, 200.0], [60.0, 5.0])
    _, h_hot_b, _ = gb300.simulate_trajectory([1150.0], [60.0])
    assert abs(h_dead5 - h_hot_b) < 1e-6


def test_occupancy_and_metrology_student_t() -> None:
    ctas120, w120, _ = compute_blackwell_occupancy(64, 8, 0, arch="sm_120")
    ctas300, w300, _ = compute_blackwell_occupancy(64, 8, 0, arch="sm_103a")
    assert ctas120 == 4 and w120 == 32
    assert ctas300 == 4 and w300 == 32

    # Exact Student's t df=1 -> 1 - (2/pi)*atan(1) = 0.5
    assert abs(student_t_two_sided_p(1.0, 1) - 0.5) < 1e-9
    st = analyze_paired_log_contrast("test", [-0.05, -0.048, -0.052, -0.049, -0.051])
    assert st.significant_95 and st.pct_change < -4.0 and st.p_two_sided < 1e-4
    adj = holm_bonferroni([0.01, 0.04, 0.03])
    assert abs(adj[0] - 0.03) < 1e-9 and abs(adj[2] - 0.06) < 1e-9

    # evaluate_abba_pairs populates Student's t statistics cleanly
    pairs = [(100.0, 95.0) for _ in range(15)]
    abba = evaluate_abba_pairs(pairs, min_wins=13, min_gain_pct=1.0)
    assert abba.accepted
    assert abba.p_two_sided is not None and abba.p_two_sided < 0.001
    assert abba.ci95_high_pct is not None and abba.ci95_high_pct < 0.0
    d = abba.to_dict()
    assert "p_two_sided" in d and "ci95_low_pct" in d


def test_track_g_dispatch_and_cli_graph(tmp_path: Path) -> None:
    assert t_launch_ms("sm_103a", "pdl_launchord", 0, 148) < t_launch_ms("sm_103a", "eager", 0, 148)
    assert t_graph_update_ms("sm_103a", "execupdate_prebuilt_1ptr", 10) < t_graph_update_ms(
        "sm_103a", "topofail_reinst", 10
    )

    prev = GraphOpOption("gemm", "v1", 0.2, 900.0, 0.2, launch_mode="pdl_launchord", grid_ctas=148, smem_bytes=64 * 1024, carveout_pct=32)
    cur_bad = GraphOpOption("norm", "v2", 0.1, 400.0, 0.1, launch_mode="pdl_launchord", grid_ctas=148, smem_bytes=8 * 1024, carveout_pct=8)
    pen, adv = pdl_boundary_penalty_and_advice(prev, cur_bad, arch="sm_103a")
    assert abs(pen - 0.375) < 1e-6 and any("Q4_CARVEOUT_MISMATCH" in a for a in adv)

    spec = {
        "arch": "sm_103a",
        "stages": [
            [
                {"op_name": "attn", "variant_id": "eager_v", "base_time_ms": 0.10, "power_w": 950.0, "tdp_sensitivity": 0.2, "launch_mode": "eager", "grid_ctas": 148},
                {"op_name": "attn", "variant_id": "pdl_v", "base_time_ms": 0.10, "power_w": 950.0, "tdp_sensitivity": 0.2, "launch_mode": "pdl_launchord", "grid_ctas": 148},
            ],
            [
                {"op_name": "mlp", "variant_id": "mlp_pdl", "base_time_ms": 0.08, "power_w": 700.0, "tdp_sensitivity": 0.1, "launch_mode": "pdl_launchord", "grid_ctas": 148},
            ],
        ],
    }
    sp_path = tmp_path / "graph_spec.json"
    out_path = tmp_path / "graph_out.json"
    sp_path.write_text(json.dumps(spec), encoding="utf-8")
    rc = cli_main(["graph", str(sp_path), "--json", str(out_path)])
    assert rc == 0
    out = json.loads(out_path.read_text(encoding="utf-8"))
    assert out["best_sequence"] == ["pdl_v", "mlp_pdl"]


def test_funnel_physics_arch_routing_b300() -> None:
    """Regression test: CertificationFunnel MUST route arch=sm_103a to B300 hybrid model (1100 W)."""
    sass = """
.entry b300_dummy
    .reg R0-R15
    .regcount 16
    [B------:R-:W-:Y:S04] FFMA R4, R2, R3, R4 ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    bridge = CubitBridge()
    if not bridge.has_v2_api:
        pytest.skip("cubit v2 PyO3 unavailable")
    cub, _ = bridge.asm_standalone(sass, arch="sm_103a")
    funnel = CertificationFunnel(
        bridge,
        cub,
        sass,
        "b300_dummy",
        "sm_103a",
        physics_model="hybrid",
        power_mode="power-cap",
    )
    assert funnel._phys_predictor is not None
    assert funnel._phys_predictor.prior.p.arch == "sm103a"
    assert funnel._phys_history.power_cap_w == 1100.0


def test_track_i_passes_gate0_and_gate1() -> None:
    """All 4 newly ported Track I passes pass Gate 0 + Gate 1 on SM120 via RewritePipeline."""
    bridge = CubitBridge()
    if not bridge.has_v2_api:
        pytest.skip("cubit v2 PyO3 unavailable")
    pipe = RewritePipeline(bridge=bridge)

    # 1. udp-offload (32b + ustride)
    sass_udp = """
.entry test_udp32
    .reg R0-R23
    .regcount 24
    [B------:R-:W-:Y:S06] MOV R2, 0x10 ;
    [B------:R-:W-:Y:S06] MOV R4, 0x3 ;
    [B------:R-:W-:Y:S06] MOV R6, 0x1 ;
    [B------:R-:W-:Y:S06] MOV R8, 0x5 ;
L_LOOP:
    [B------:R-:W-:Y:S06] IMAD R6, R6, R4, R8 ;
    [B------:R-:W-:Y:S06] IMAD R6, R6, R4, R8 ;
    [B------:R-:W-:Y:S06] IMAD R6, R6, R4, R8 ;
    [B------:R-:W-:Y:S06] IADD3 R2, PT, PT, R2, -0x1, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:Y:S05] @P0 BRA L_LOOP ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    r_udp = pipe.run(sass_udp, ["udp-offload"], arch="sm_120")
    assert r_udp.pass_results[0].applied and not r_udp.pass_results[0].rolled_back
    assert "UIMAD" in r_udp.final_sass

    r_us = pipe.run(sass_udp, ["udp-offload:ustride"], arch="sm_120")
    assert r_us.pass_results[0].applied and not r_us.pass_results[0].rolled_back
    assert "IMAD R6, R6, UR" in r_us.final_sass

    # 2. ldcu-offload (32b, 0 offset shift)
    sass_ldcu = """
.entry test_ldcu
    .reg R0-R15
    .regcount 16
    .param u64 out_ptr
    .param u32 k_val
    [B------:R-:W0:Y:S05] LDC R4, c[0x0][0x168] ;
    [B------:R-:W-:Y:S05] MOV R6, 0x3 ;
    [B0-----:R-:W-:Y:S06] IADD3 R8, PT, PT, R6, R4, RZ ;
    [B------:R-:W-:Y:S05] MOV R4, 0x0 ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    r_ldcu = pipe.run(sass_ldcu, ["ldcu-offload"], arch="sm_120")
    assert r_ldcu.pass_results[0].applied and not r_ldcu.pass_results[0].rolled_back
    assert "LDCU UR" in r_ldcu.final_sass

    # 3. bank-parity (IMAD.WIDE EE -> EO)
    sass_bp = """
.entry test_bp
    .reg R0-R23
    .regcount 24
    [B------:R-:W-:Y:S06] MOV R2, 0x10 ;
    [B------:R-:W-:Y:S06] MOV R4, 0x5 ;
    [B------:R-:W-:Y:S06] MOV R6, 0x7 ;
    [B------:R-:W-:Y:S06] MOV R8, 0x0 ;
    [B------:R-:W-:Y:S06] MOV R9, 0x0 ;
L_BP:
    [B------:R-:W-:Y:S06] IMAD.WIDE R8, R4, R6, R8 ;
    [B------:R-:W-:Y:S06] IMAD.WIDE R8, R4, R6, R8 ;
    [B------:R-:W-:Y:S06] IADD3 R2, PT, PT, R2, -0x1, RZ ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:Y:S05] @P0 BRA L_BP ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    r_bp = pipe.run(sass_bp, ["bank-parity"], arch="sm_120")
    assert r_bp.pass_results[0].applied and not r_bp.pass_results[0].rolled_back
    assert "MOV R3, R6" in r_bp.final_sass or "MOV R5, R6" in r_bp.final_sass or "MOV R7, R6" in r_bp.final_sass

    # 4. pred-to-bra (L >= 4)
    sass_p2b = """
.entry test_p2b
    .reg R0-R15
    .regcount 16
    [B------:R-:W-:Y:S06] MOV R2, 0x1 ;
    [B------:R-:W-:-:S13] ISETP.NE.AND P0, PT, R2, RZ, PT ;
    [B------:R-:W-:Y:S06] @P0 IADD3 R4, PT, PT, R2, 0x1, RZ ;
    [B------:R-:W-:Y:S06] @P0 IADD3 R5, PT, PT, R4, 0x2, RZ ;
    [B------:R-:W-:Y:S06] @P0 IADD3 R6, PT, PT, R5, 0x3, RZ ;
    [B------:R-:W-:Y:S06] @P0 IADD3 R7, PT, PT, R6, 0x4, RZ ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    r_p2b = pipe.run(sass_p2b, ["pred-to-bra"], arch="sm_120")
    assert r_p2b.pass_results[0].applied and not r_p2b.pass_results[0].rolled_back
    assert "@!P0 BRA L_RD8_SKIP_0" in r_p2b.final_sass


def test_native_ldg_e_na_128_feature_parity_with_legacy_raw() -> None:
    """Native cubit-decoded LDG.E.NA.128 must produce identical physics features to legacy __raw__0c5e."""
    from sasskit.physics.features import extract_features

    sass_native = """
.entry ldg_na_test
    .reg R0-R15
    .regcount 16
    [B------:R-:W0:Y:S02] LDG.E.NA.128 R4, desc[UR4][R8.64] ;
    [B0-----:R-:W-:Y:S05] IADD3 R2, PT, PT, R4, R5, RZ ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    # Exact 128-bit encoding of [B------:R-:W0:Y:S02] LDG.E.NA.128 R4, desc[UR4][R8.64]
    lo = 0x0981 | (7 << 12) | (4 << 16) | (8 << 24) | (4 << 32)
    hi = 0x0C5E1D00 | (2 << 41) | (1 << 45) | (0 << 46) | (7 << 49)
    raw_hex = f"{(hi << 64) | lo:032x}"
    sass_raw = f"""
.entry ldg_na_test
    .reg R0-R15
    .regcount 16
    __raw__0x{raw_hex} ;
    [B0-----:R-:W-:Y:S05] IADD3 R2, PT, PT, R4, R5, RZ ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
    f_nat = extract_features(sass_native, arch="sm_103a")
    f_raw = extract_features(sass_raw, arch="sm_103a")
    assert f_nat["t_ldg_na_bare_frac"] == 1.0
    assert f_nat["t_ldg_na_bare_frac"] == f_raw["t_ldg_na_bare_frac"]
    for k in f_nat:
        if isinstance(f_nat[k], (int, float)) and isinstance(f_raw.get(k), (int, float)):
            assert abs(f_nat[k] - f_raw[k]) < 1e-9, f"mismatch on {k}: {f_nat[k]} vs {f_raw[k]}"


def test_dual_process_so_bench_executor_and_compose_multi_kernel(tmp_path) -> None:
    """Verify DualProcessSoBenchExecutor protocol & compose_multi_kernel_cubin end-to-end."""
    import hashlib
    import sys

    from conftest import make_minimal_cubin
    from sasskit.backend.cubit_bridge import CubitBridge
    from sasskit.backend.patcher import compose_multi_kernel_cubin
    from sasskit.certify.bench_local import DualProcessSoBenchExecutor

    br = CubitBridge()
    if br.has_v2_api:
        sass_two = """
.entry kern_a
    .reg R0-R7
    .regcount 8
    [B------:R-:W-:Y:S05] MOV R2, 0x1 ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry

.entry kern_b
    .reg R0-R7
    .regcount 8
    [B------:R-:W-:Y:S05] MOV R2, 0x2 ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
        base_cubin, _ = br.asm_standalone(sass_two, arch="sm_120")
        opt_a = """
.entry kern_a
    .reg R0-R7
    .regcount 8
    [B------:R-:W-:Y:S04] MOV R2, 0x1 ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
        opt_b = """
.entry kern_b
    .reg R0-R7
    .regcount 8
    [B------:R-:W-:Y:S04] MOV R2, 0x2 ;
    [B------:R-:W-:Y:S05] EXIT ;
.endentry
"""
        comp_cubin, summary = compose_multi_kernel_cubin(
            base_cubin,
            {"kern_a": opt_a, "kern_b": opt_b},
            arch="sm_120",
            bridge=br,
            verify_legality=True,
        )
        assert summary["kernels_composed"] == 2
        assert summary["total_symbols"] == 2
        fmap = br.disassemble_frozen(comp_cubin)
        assert "S04" in fmap["kern_a"] and "S04" in fmap["kern_b"]
    else:
        base_cubin = make_minimal_cubin(0x0600_7802, b"\x11" * 32)
        comp_cubin = make_minimal_cubin(0x0600_7802, b"\x22" * 32)

    # Test DualProcessSoBenchExecutor on a standalone cubin + tiny mock daemon
    orig_path = tmp_path / "mock_ext.cubin"
    orig_path.write_bytes(base_cubin)
    orig_sha = hashlib.sha256(base_cubin).hexdigest()
    daemon = tmp_path / "mock_daemon.py"
    daemon.write_text(
        "import hashlib, sys\n"
        "from pathlib import Path\n"
        "from sasskit.certify.bench_local import run_so_bench_daemon_loop\n"
        "p = Path(sys.argv[1])\n"
        "is_opt = '__cand_' in p.name\n"
        "run_so_bench_daemon_loop(\n"
        "    hash_fn=lambda: 'deadbeef' * 8,\n"
        "    time_fn=lambda: 90.0 if is_opt else 100.0,\n"
        ")\n",
        encoding="utf-8",
    )
    with DualProcessSoBenchExecutor(
        orig_so=orig_path,
        orig_cubin_sha=orig_sha,
        daemon_cmd=[sys.executable, str(daemon), "{so}"],
    ) as ex:
        res = ex.run_abba(base_cubin, comp_cubin, "kern_a", reps=15, min_wins=13, min_gain_pct=1.0)
        assert res.accepted
        assert res.wins == 15
        assert res.correctness is not None and res.correctness.bit_exact
        assert abs(res.gain_pct - 10.0) < 1e-6
        assert res.p_two_sided is not None and res.p_two_sided < 1e-6

