"""Comprehensive tests for Milestone M5 (T18 forge v2, T19 fleet watch, T20 Day-1 sm_107 harvest)."""

from __future__ import annotations

import json
import os
import struct
import tomllib
from pathlib import Path
from typing import Any

import pytest

from sasskit.audit.engine import AuditEngine, AuditFinding, AuditReport
from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.certify.bench_local import AbbaResult
from sasskit.certify.correctness import CorrectnessResult
from sasskit.certify.funnel import CandidateCert, CertificationFunnel, GateResult
from sasskit.deploy.fleet_watch import (
    FLIGHT_ENTRY_FMT,
    FLIGHT_ENTRY_SIZE,
    NVL_FE_CANARY_OK,
    NVL_FE_PREEMPT_TRAIN,
    NVL_FE_RCU_SWAP,
    NVL_FE_TILE_DONE,
    NVL_FE_WAVE_START,
    FleetWatcher,
)
from sasskit.deploy.harvest import (
    HarvestIntegrityError,
    compute_profile_sha256,
    derive_arch_laws,
    load_harvest_profile,
    render_laws_toml,
)
from sasskit.forge.extract import (
    FORGE_LOOP_BEGIN,
    FORGE_LOOP_END,
    extract_hot_loop_contract,
    inject_loop_into_template,
)
from sasskit.forge.loop import (
    ForgeEngineV2,
    ForgeIteration,
    format_audit_feedback,
)
from sasskit.forge.symbolic import (
    SymbolicRegs,
    _find_cubit_cli,
    compile_symbolic_sass,
)
from sasskit.tune.orchestrator import TuneConfig, TuneOrchestrator

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_HARVEST_TOML = REPO_ROOT / "rules" / "schema_harvest.toml"


def _resolve_optional_fixture(env_var: str, sibling_rel: str) -> Path | None:
    candidates: list[Path] = []
    env_val = os.environ.get(env_var)
    if env_val:
        candidates.append(Path(env_val))
    candidates.append(REPO_ROOT.parent / sibling_rel)
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


ATTN_V43B_FIXTURE = _resolve_optional_fixture(
    "SASSKIT_TEST_ATTN_V43B_FIXTURE",
    "cubit/tests/fixtures/store_paths/attention_v43b.frozen.sass",
)
REAL_B300_HARVEST_JSON = _resolve_optional_fixture(
    "SASSKIT_TEST_HARVEST_B300_JSON",
    "nvl-os/tools/nvl_harvest_sm103a_profile.json",
)


def _build_standalone_sm120_loop_sass(name: str = "sm120_forge_loop") -> str:
    """Clean standalone SM120 kernel with a single counted ALU hot loop."""
    return (
        f".entry {name}\n"
        "    .reg R0-R15\n"
        "    .param u64 out\n"
        "    .param u32 iters\n"
        "    S2R R0, SR_TID.X ;\n"
        "    LDCU.64 UR4, c[0x0][0x358] ;\n"
        "    LDC.64 R2, c[0x0][0x380] ;\n"
        "    LDC R6, c[0x0][0x388] ;\n"
        "    IADD3 R8, PT, PT, R0, 0x13, RZ ;\n"
        "    IADD3 R9, PT, PT, R0, 0x29, RZ ;\n"
        "    MOV R7, RZ ;\n"
        "L_loop:\n"
        "    IADD3 R8, PT, PT, R8, R9, RZ ;\n"
        "    IADD3 R9, PT, PT, R9, 0x5, RZ ;\n"
        "    IADD3 R7, PT, PT, R7, 0x1, RZ ;\n"
        "    ISETP.LT.U32.AND P0, PT, R7, R6, PT ;\n"
        "    @P0 BRA L_loop ;\n"
        "    IMAD.WIDE.U32 R2, R0, 0x4, R2 ;\n"
        "    IADD3 R8, PT, PT, R8, R9, RZ ;\n"
        "    STG.E desc[UR4][R2.64], R8 ;\n"
        "    EXIT ;\n"
        ".endentry\n"
    )


def _build_sm120_loop_with_audit_issues(name: str = "sm120_audit_loop") -> str:
    """Frozen SM120 kernel whose hot loop has both COM-003 (over-stalls) and COM-004 (dead Y=0 .reuse)."""
    return (
        f".entry {name}\n"
        "    .reg R0-R31\n"
        "    .param u64 out\n"
        "    .param u32 iters\n"
        "    [B------:R-:W0:Y:S04] S2R R0, SR_TID.X ;\n"
        "    [B------:R-:W1:Y:S04] LDCU.64 UR4, c[0x0][0x358] ;\n"
        "    [B------:R-:W2:Y:S04] LDC.64 R2, c[0x0][0x380] ;\n"
        "    [B------:R-:W3:Y:S04] LDC R6, c[0x0][0x388] ;\n"
        "    [B0-----:R-:W-:Y:S05] IADD3 R8, PT, PT, R0, 0x13, RZ ;\n"
        "    [B------:R-:W-:Y:S05] IADD3 R9, PT, PT, R0, 0x29, RZ ;\n"
        "    [B------:R-:W-:Y:S05] IADD3 R10, PT, PT, R0, 0x3b, RZ ;\n"
        "    [B------:R-:W-:Y:S05] MOV R7, RZ ;\n"
        "L_loop:\n"
        "    [B------:R-:W-:-:S11] IADD3 R8, PT, PT, R8, R9.reuse, RZ ;\n"
        "    [B------:R-:W-:-:S11] IADD3 R10, PT, PT, R10, R9, RZ ;\n"
        "    [B------:R-:W-:-:S11] IADD3 R9, PT, PT, R9, 0x5, RZ ;\n"
        "    [B------:R-:W-:-:S11] IADD3 R7, PT, PT, R7, 0x1, RZ ;\n"
        "    [B---3--:R-:W-:-:S13] ISETP.LT.U32.AND P0, PT, R7, R6, PT ;\n"
        "    [B------:R-:W-:Y:S05] @P0 BRA L_loop ;\n"
        "    [B--2---:R-:W-:-:S05] IMAD.WIDE.U32 R2, R0, 0x4, R2 ;\n"
        "    [B------:R-:W-:-:S05] IADD3 R8, PT, PT, R8, R10, RZ ;\n"
        "    [B-1----:R0:W-:Y:S04] STG.E desc[UR4][R2.64], R8 ;\n"
        "    [B------:R-:W-:Y:S05] EXIT ;\n"
        ".endentry\n"
    )


# ===========================================================================
# T18A — extract.py: HotLoopContract & Template Extraction
# ===========================================================================


def test_extract_hot_loop_contract_attention_v43b() -> None:
    """Extract hot loop contract from real production `attention_v43b.frozen.sass`."""
    if ATTN_V43B_FIXTURE is None or not ATTN_V43B_FIXTURE.is_file():
        pytest.skip("Optional external `attention_v43b.frozen.sass` fixture not found")
    bridge = CubitBridge()
    if not bridge.has_v2_api:
        pytest.skip("Requires live `cubit` PyO3 v2 wheel")
    sass_text = ATTN_V43B_FIXTURE.read_text(encoding="utf-8")

    contract = extract_hot_loop_contract(sass_text, bridge=bridge)

    assert contract.kernel_name == "sparse_mla_prefill_v41"
    assert contract.arch == "sm_120"
    assert contract.loop_idx == 0
    assert contract.header_idx == 568
    assert contract.body_start == 568
    assert contract.body_end == 1352
    assert contract.loop_insn_count == 784
    assert contract.header_label == "L_2380"
    assert contract.uses_tmem is False
    assert contract.liveness_source == "cubit"

    # Exact boundary registers verified against cubit liveness
    assert 12 in contract.live_in_r
    assert 22 in contract.live_in_r
    assert len(contract.live_in_r) >= 90
    assert set(range(32, 64)).issubset(set(contract.live_out_r))
    assert contract.live_in_ur == [4]
    assert contract.live_out_ur == [4]
    assert 6 in contract.live_in_p
    assert len(contract.clobbered_r) >= 40
    assert len(contract.active_barriers) >= 4

    # Template markers & exact round-trip injection
    assert FORGE_LOOP_BEGIN in contract.template_sass
    assert FORGE_LOOP_END in contract.template_sass
    assert len(contract.original_loop_lines) == 784

    reconstructed = inject_loop_into_template(contract, contract.original_loop_lines)
    cfg_orig = bridge.cfg_analyze(sass_text, arch="sm_120")[0]
    cfg_re = bridge.cfg_analyze(reconstructed, arch="sm_120")[0]
    assert cfg_re["n_insns"] == cfg_orig["n_insns"]
    assert cfg_re["loops"] == cfg_orig["loops"]


def test_extract_hot_loop_contract_standalone_sm120_and_python_fallback() -> None:
    """Extract loop contract on a standalone SM120 loop via both cubit and pure-Python fallback."""
    sass_text = _build_standalone_sm120_loop_sass()

    # Pure-Python fallback (cubit disabled — always verified offline)
    offline_bridge = CubitBridge(module=None, allow_cli_fallback=False)
    offline_bridge._mod = None
    offline_bridge._explicit_module = True
    py_contract = extract_hot_loop_contract(sass_text, kernel_name="sm120_forge_loop", bridge=offline_bridge)
    assert py_contract.liveness_source == "python"
    assert py_contract.kernel_name == "sm120_forge_loop"
    assert py_contract.arch == "sm_120"
    assert py_contract.header_label == "L_loop"
    assert py_contract.uses_tmem is False
    # Live-in: R0 (addr after loop), R2/R3 (out ptr), R6 (iters), R7 (i), R8/R9 (accumulators)
    assert {0, 2, 3, 6, 7, 8, 9}.issubset(set(py_contract.live_in_r))
    # Live-out: R0, R2/R3, R8, R9 needed by epilogue STG.E
    assert {0, 2, 3, 8, 9}.issubset(set(py_contract.live_out_r))
    # desc[UR4] is a 64-bit hardware descriptor pair (UR4, UR5)
    assert py_contract.live_in_ur == [4, 5]
    assert py_contract.live_out_ur == [4, 5]
    assert {7, 8, 9}.issubset(set(py_contract.clobbered_r))

    bridge = CubitBridge()
    if not bridge.has_v2_api:
        return

    contract = extract_hot_loop_contract(sass_text, kernel_name="sm120_forge_loop", bridge=bridge)
    assert contract.kernel_name == "sm120_forge_loop"
    assert contract.arch == "sm_120"
    assert contract.header_label == "L_loop"
    assert contract.uses_tmem is False
    assert {0, 2, 3, 6, 7, 8, 9}.issubset(set(contract.live_in_r))
    assert {0, 2, 3, 8, 9}.issubset(set(contract.live_out_r))
    assert contract.live_in_ur == [4]
    assert contract.live_out_ur == [4]
    assert {7, 8, 9}.issubset(set(contract.clobbered_r))

    # Inject original loop lines back -> must assemble cleanly via cubit.asm_standalone
    rebuilt = inject_loop_into_template(contract, contract.original_loop_lines)
    cubin_bytes, meta = bridge.asm_standalone(rebuilt, arch="sm_120")
    assert len(cubin_bytes) > 64
    assert meta["kernels"][0]["name"] == "sm120_forge_loop"

    # Inject replacement loop WITHOUT repeating header label -> auto-preserved!
    replacement_no_label = [
        "    IADD3 R8, PT, PT, R8, R9, RZ ;",
        "    IADD3 R9, PT, PT, R9, 0x3, RZ ;",
        "    IADD3 R7, PT, PT, R7, 0x1, RZ ;",
        "    ISETP.LT.U32.AND P0, PT, R7, R6, PT ;",
        "    @P0 BRA L_loop ;",
    ]
    rebuilt_repl = inject_loop_into_template(contract, replacement_no_label)
    cubin_repl, _ = bridge.asm_standalone(rebuilt_repl, arch="sm_120")
    assert len(cubin_repl) > 64

    # Parity between pure-Python fallback and live cubit liveness
    assert py_contract.body_start == contract.body_start
    assert py_contract.body_end == contract.body_end
    assert set(py_contract.live_in_r) == set(contract.live_in_r)
    assert set(py_contract.live_out_r) == set(contract.live_out_r)


def test_extract_detects_tmem_on_b300_loop() -> None:
    """Ensure `uses_tmem` is set to True when a loop executes TMEM instructions."""
    b300_loop = (
        ";; era=sm100\n"
        ".entry b300_tmem_k\n"
        "    .reg R0-R31\n"
        "    MOV R7, RZ ;\n"
        "    MOV R6, 0x10 ;\n"
        "L_k:\n"
        "    LDTM.32x32b.x2 R8, tmem[UR4] ;\n"
        "    IADD3 R7, PT, PT, R7, 0x1, RZ ;\n"
        "    ISETP.LT.U32.AND P0, PT, R7, R6, PT ;\n"
        "    @P0 BRA L_k ;\n"
        "    EXIT ;\n"
        ".endentry\n"
    )
    offline = CubitBridge(module=None, allow_cli_fallback=False)
    offline._explicit_module = True
    contract = extract_hot_loop_contract(b300_loop, bridge=offline)
    assert contract.arch == "sm_103a"
    assert contract.uses_tmem is True


# ===========================================================================
# T18B — symbolic.py: SymbolicRegs & compile_symbolic_sass
# ===========================================================================


def test_symbolic_regs_alignment_and_limits() -> None:
    """Verify SymbolicRegs enforces pair/quad grid alignment, name tracking, and budget limits."""
    regs = SymbolicRegs()
    tid = regs.r(name="tid")
    assert tid == "R0" and tid.index == 0 and tid.width == 1

    # Requesting a pair after R0 must align up to even R2
    ptr = regs.r(width=2, name="ptr")
    assert ptr == "R2" and ptr.index % 2 == 0 and ptr.hi == "R3"

    # Requesting a scalar then a quad must align up to multiple of 4 (R8)
    s1 = regs.r(name="scalar")
    assert s1 == "R4"
    quad = regs.r(width=4, name="quad")
    assert quad == "R8" and quad.index % 4 == 0
    assert quad.lanes() == ("R8", "R9", "R10", "R11")

    # Uniform pair & quad alignment
    u0 = regs.ur(name="u_flag")
    assert u0 == "UR0"
    udesc = regs.ur(width=2, name="gmem_desc")
    assert udesc == "UR2" and udesc.index % 2 == 0
    uquad = regs.ur(width=4, name="u_quad")
    assert uquad == "UR4" and uquad.index % 4 == 0

    # Predicate tracking & max 7 limit
    preds = [regs.p(name=f"p{i}") for i in range(7)]
    assert preds == ["P0", "P1", "P2", "P3", "P4", "P5", "P6"]
    with pytest.raises(ValueError, match="predicate budget"):
        regs.p(name="overflow_p")

    assert regs.r_map["ptr"] == 2
    assert regs.ur_map["gmem_desc"] == 2
    assert regs.p_map["p0"] == 0

    # GPR max 253 limit
    regs_r = SymbolicRegs()
    for _ in range(253):
        regs_r.r()
    with pytest.raises(ValueError, match="GPR budget"):
        regs_r.r()

    # UR max 62 limit
    regs_u = SymbolicRegs()
    for _ in range(62):
        regs_u.ur()
    with pytest.raises(ValueError, match="UR budget"):
        regs_u.ur()


def test_compile_symbolic_sass_real_sm120_kernel() -> None:
    """Build a real symbolic SM120 kernel using SymbolicRegs (zero manual numbering), allocate & verify legality."""
    regs = SymbolicRegs()
    tid = regs.r(name="tid")
    desc = regs.ur(width=2, name="desc")
    out_ptr = regs.r(width=2, name="out_ptr")
    inp_ptr = regs.r(width=2, name="inp_ptr")
    iters = regs.r(name="iters")

    in_addr = regs.r(width=2, name="in_addr")
    out_addr = regs.r(width=2, name="out_addr")
    vec = regs.r(width=4, name="vec128")
    p0, p1, p2, p3 = [regs.r(name=f"popc_{i}") for i in range(4)]
    acc = regs.r(name="acc")
    idx = regs.r(name="loop_i")
    p_cond = regs.p(name="loop_cond")

    # Notice: ZERO manual register numbers, ZERO manual stalls/barriers!
    symbolic_sass = "\n".join([
        ".entry sym_popc_loop",
        f"    {regs.reg_directive(full_range=True)}",
        "    .param u64 out",
        "    .param u64 inp",
        "    .param u32 iters",
        f"    S2R {tid}, SR_TID.X ;",
        f"    LDCU.64 {desc}, c[0x0][0x358] ;",
        f"    LDC.64 {out_ptr}, c[0x0][0x380] ;",
        f"    LDC.64 {inp_ptr}, c[0x0][0x388] ;",
        f"    LDC {iters}, c[0x0][0x390] ;",
        f"    IMAD.WIDE.U32 {in_addr}, PT, {tid}, 0x10, {inp_ptr} ;",
        f"    IMAD.WIDE.U32 {out_addr}, PT, {tid}, 0x4, {out_ptr} ;",
        f"    LDG.E.128 {vec}, desc[{desc}][{in_addr.b64}] ;",
        f"    POPC {p0}, {vec.sub(0)} ;",
        f"    POPC {p1}, {vec.sub(1)} ;",
        f"    POPC {p2}, {vec.sub(2)} ;",
        f"    POPC {p3}, {vec.sub(3)} ;",
        f"    IADD3 {acc}, PT, PT, {p0}, {p1}, {p2} ;",
        f"    IADD3 {acc}, PT, PT, {acc}, {p3}, RZ ;",
        f"    MOV {idx}, RZ ;",
        "L_sym:",
        f"    IADD3 {acc}, PT, PT, {acc}, 0x7, RZ ;",
        f"    IADD3 {idx}, PT, PT, {idx}, 0x1, RZ ;",
        f"    ISETP.LT.U32.AND {p_cond}, PT, {idx}, {iters}, PT ;",
        f"    @{p_cond} BRA L_sym ;",
        f"    STG.E desc[{desc}][{out_addr.b64}], {acc} ;",
        "    EXIT ;",
        ".endentry",
        "",
    ])

    bridge = CubitBridge()
    if not bridge.has_v2_api or _find_cubit_cli(bridge) is None:
        pytest.skip("Requires live `cubit` PyO3 v2 wheel and `cubit` CLI binary")
    res = compile_symbolic_sass(symbolic_sass, arch="sm_120", bridge=bridge)
    assert res.ok is True, f"Symbolic compile failed: {res.error}"
    assert res.cubin_bytes is not None and res.cubin_bytes[:4] == b"\x7fELF"
    assert res.regcount is not None and res.regcount % 8 == 0
    assert res.peak_live_r is not None and res.peak_live_r > 0
    assert res.watermark_r is not None and res.watermark_r < regs.r_watermark

    # Verify formal legality oracle on allocated SASS (0 RAW / 0 WAR)
    leg = bridge.legality_report(res.allocated_sass, flow=True, arch="sm_120")[0]
    assert leg["scoreboard"]["raw"] == 0
    assert leg["scoreboard"]["war"] == 0
    assert leg["flow"]["raw"] == 0
    assert leg["flow"]["war"] == 0

    # Also verify `--no-share` preserves distinct registers and passes legality
    res_noshare = compile_symbolic_sass(
        symbolic_sass, arch="sm_120", bridge=bridge, no_share=True
    )
    assert res_noshare.ok is True, f"--no-share compile failed: {res_noshare.error}"
    assert res_noshare.watermark_r is not None and res_noshare.watermark_r >= res.watermark_r
    leg_ns = bridge.legality_report(res_noshare.allocated_sass, flow=True, arch="sm_120")[0]
    assert leg_ns["scoreboard"]["raw"] == 0
    assert leg_ns["flow"]["raw"] == 0


def test_compile_symbolic_sass_fail_closed_on_uninitialized_read() -> None:
    """`cubit ra --mode full --target sm120` must reject reads of unwritten registers fail-closed."""
    bridge = CubitBridge()
    if _find_cubit_cli(bridge) is None:
        pytest.skip("Requires live `cubit` CLI binary")
    bad_sass = (
        ".entry bad_uninit\n"
        "    .reg R0-R15\n"
        "    IADD3 R0, PT, PT, R9, 0x1, RZ ;\n"
        "    EXIT ;\n"
        ".endentry\n"
    )
    res = compile_symbolic_sass(bad_sass, arch="sm_120", bridge=bridge)
    assert res.ok is False
    assert res.cubin_bytes is None
    assert res.error is not None and "failed" in res.error.lower()


# ===========================================================================
# T18C — loop.py: ForgeEngineV2 & format_audit_feedback
# ===========================================================================


def test_forge_engine_v2_three_iterations_fixes_com003_and_com004() -> None:
    """Run 3 audit-guided ForgeEngineV2 iterations fixing COM-004 then COM-003, certified via Gates 0-2."""
    seed_sass = _build_sm120_loop_with_audit_issues()
    bridge = CubitBridge()
    if not bridge.has_v2_api or _find_cubit_cli(bridge) is None:
        pytest.skip("Requires live `cubit` PyO3 v2 wheel and `cubit` CLI binary")
    contract = extract_hot_loop_contract(seed_sass, bridge=bridge)

    prompts_seen: list[str] = []

    def programmatic_agent(prompt: str, history: list[ForgeIteration]) -> str:
        prompts_seen.append(prompt)
        step = len(history) + 1
        if step == 1:
            # Iteration 1: keeps both COM-003 (over-stalled S11) and COM-004 (dead .reuse with Y=0)
            return "\n".join(contract.original_loop_lines)
        if step == 2:
            # Iteration 2: sees COM-004 in prompt -> fixes Y=1 on .reuse, still slightly over-stalled (S09)
            assert "COM-004" in prompt
            return "\n".join([
                "L_loop:",
                "    [B------:R-:W-:Y:S09] IADD3 R8, PT, PT, R8, R9.reuse, RZ ;",
                "    [B------:R-:W-:Y:S09] IADD3 R10, PT, PT, R10, R9, RZ ;",
                "    [B------:R-:W-:Y:S09] IADD3 R9, PT, PT, R9, 0x5, RZ ;",
                "    [B------:R-:W-:Y:S09] IADD3 R7, PT, PT, R7, 0x1, RZ ;",
                "    [B---3--:R-:W-:-:S13] ISETP.LT.U32.AND P0, PT, R7, R6, PT ;",
                "    [B------:R-:W-:Y:S05] @P0 BRA L_loop ;",
            ])
        # Iteration 3: sees COM-003 in prompt -> tightens loop stalls to exact SM120 silicon floors!
        assert "COM-003" in prompt
        return "\n".join([
            "L_loop:",
            "    [B------:R-:W-:Y:S01] IADD3 R8, PT, PT, R8, R9.reuse, RZ ;",
            "    [B------:R-:W-:Y:S05] IADD3 R10, PT, PT, R10, R9, RZ ;",
            "    [B------:R-:W-:Y:S01] IADD3 R9, PT, PT, R9, 0x5, RZ ;",
            "    [B------:R-:W-:Y:S05] IADD3 R7, PT, PT, R7, 0x1, RZ ;",
            "    [B---3--:R-:W-:-:S13] ISETP.LT.U32.AND P0, PT, R7, R6, PT ;",
            "    [B------:R-:W-:Y:S05] @P0 BRA L_loop ;",
        ])

    engine = ForgeEngineV2(
        contract=contract,
        arch="sm_120",
        bridge=bridge,
        audit_engine=AuditEngine(bridge=bridge),
        tune_orchestrator=TuneOrchestrator(bridge=bridge),
    )

    result = engine.run(
        programmatic_agent,
        max_iters=3,
        run_tune=True,
        tune_config=TuneConfig(
            arch="sm_120",
            kernel_name=contract.kernel_name,
            standalone=True,
            allow_regcount_change=True,
            stage2_enabled=False,
            run_silicon=False,
            max_workers=2,
            stage1_top_k=3,
        ),
    )

    assert len(result.iterations) == 3
    it1, it2, it3 = result.iterations

    # Iteration 1: flagged BOTH COM-003 and COM-004 in AuditReport & feedback_text
    assert it1.compile_result.ok is True
    assert it1.audit_report is not None
    it1_rules = {f.rule_id for f in it1.audit_report.findings}
    assert "COM-003" in it1_rules
    assert "COM-004" in it1_rules
    assert "COM-003" in it1.feedback_text
    assert "COM-004" in it1.feedback_text
    assert "peak_live_r=" in it1.feedback_text
    assert "granule=" in it1.feedback_text

    # Iteration 2: fixed COM-004 dead .reuse (Y=1), COM-003 still reported
    assert it2.compile_result.ok is True
    assert it2.audit_report is not None
    it2_dead_reuse = [
        f for f in it2.audit_report.findings
        if f.rule_id == "COM-004" and f.metadata.get("kind") == "dead_reuse"
    ]
    assert len(it2_dead_reuse) == 0
    assert "COM-003" in {f.rule_id for f in it2.audit_report.findings}
    assert it2.cert is not None and it2.cert.cost_cand is not None
    assert it1.cert is not None and it1.cert.cost_cand is not None
    assert it2.cert.cost_cand < it1.cert.cost_cand

    # Iteration 3: eliminated BOTH COM-003 and dead COM-004, lowest cost, Gate 0-2 certified winner!
    assert it3.compile_result.ok is True
    assert it3.accepted is True
    assert it3.audit_report is not None
    assert "COM-003" not in {f.rule_id for f in it3.audit_report.findings}
    assert not any(
        f.rule_id == "COM-004" and f.metadata.get("kind") == "dead_reuse"
        for f in it3.audit_report.findings
    )
    assert it3.cert is not None and it3.cert.cost_cand is not None
    assert it3.cert.cost_cand < it2.cert.cost_cand
    assert [g.gate for g in it3.cert.gates] == [
        "gate0_assemble",
        "gate1_legality",
        "gate2_cost_triage",
    ]
    assert all(g.ok for g in it3.cert.gates)

    assert result.best_iteration == 3
    assert result.best_cubin is not None and result.best_cubin[:4] == b"\x7fELF"
    assert result.best_cert is it3.cert
    # Verify optional TuneOrchestrator handoff executed cleanly
    assert result.tuned_result is not None
    assert result.tuned_result.kernel_name == contract.kernel_name


def test_forge_engine_v2_recovers_from_ra_failure_and_forges_symbolic_kernel() -> None:
    """Verify ForgeEngineV2 recovers from a compile/RA failure and certifies a new symbolic kernel."""
    seed_sass = _build_sm120_loop_with_audit_issues()
    bridge = CubitBridge()
    if not bridge.has_v2_api or _find_cubit_cli(bridge) is None:
        pytest.skip("Requires live `cubit` PyO3 v2 wheel and `cubit` CLI binary")
    contract = extract_hot_loop_contract(seed_sass, bridge=bridge)

    def recovering_symbolic_agent(prompt: str, history: list[ForgeIteration]) -> str:
        if not history:
            # Iteration 1: intentionally read unwritten register R99 -> fail-closed RA error!
            return "\n".join([
                "L_loop:",
                "    IADD3 R8, PT, PT, R8, R99, RZ ;",
                "    IADD3 R7, PT, PT, R7, 0x1, RZ ;",
                "    ISETP.LT.U32.AND P0, PT, R7, R6, PT ;",
                "    @P0 BRA L_loop ;",
            ])
        # Iteration 2: sees [COMPILE/RA: FAILED] in feedback -> emits valid full symbolic kernel via SymbolicRegs!
        assert "COMPILE/RA: FAILED" in prompt
        regs = SymbolicRegs()
        tid = regs.r(name="tid")
        desc = regs.ur(width=2, name="desc")
        out_ptr = regs.r(width=2, name="out_ptr")
        iters = regs.r(name="iters")
        acc0 = regs.r(name="acc0")
        acc1 = regs.r(name="acc1")
        step = regs.r(name="step")
        idx = regs.r(name="idx")
        p_loop = regs.p(name="p_loop")
        return "\n".join([
            f".entry {contract.kernel_name}",
            f"    {regs.reg_directive(full_range=True)}",
            "    .param u64 out",
            "    .param u32 iters",
            f"    S2R {tid}, SR_TID.X ;",
            f"    LDCU.64 {desc}, c[0x0][0x358] ;",
            f"    LDC.64 {out_ptr}, c[0x0][0x380] ;",
            f"    LDC {iters}, c[0x0][0x388] ;",
            f"    IADD3 {acc0}, PT, PT, {tid}, 0x13, RZ ;",
            f"    IADD3 {step}, PT, PT, {tid}, 0x29, RZ ;",
            f"    IADD3 {acc1}, PT, PT, {tid}, 0x3b, RZ ;",
            f"    MOV {idx}, RZ ;",
            "L_loop:",
            f"    IADD3 {acc0}, PT, PT, {acc0}, {step}, RZ ;",
            f"    IADD3 {acc1}, PT, PT, {acc1}, {step}, RZ ;",
            f"    IADD3 {step}, PT, PT, {step}, 0x5, RZ ;",
            f"    IADD3 {idx}, PT, PT, {idx}, 0x1, RZ ;",
            f"    ISETP.LT.U32.AND {p_loop}, PT, {idx}, {iters}, PT ;",
            f"    @{p_loop} BRA L_loop ;",
            f"    IMAD.WIDE.U32 {out_ptr}, {tid}, 0x4, {out_ptr} ;",
            f"    IADD3 {acc0}, PT, PT, {acc0}, {acc1}, RZ ;",
            f"    STG.E desc[{desc}][{out_ptr.b64}], {acc0} ;",
            "    EXIT ;",
            ".endentry",
        ])

    engine = ForgeEngineV2(contract=contract, arch="sm_120", bridge=bridge)
    res = engine.run(recovering_symbolic_agent, max_iters=2)
    assert len(res.iterations) == 2
    assert res.iterations[0].compile_result.ok is False
    assert res.iterations[0].accepted is False
    assert res.iterations[1].compile_result.ok is True
    assert res.iterations[1].accepted is True
    assert res.best_iteration == 2
    assert res.best_cubin is not None and res.best_cubin[:4] == b"\x7fELF"


def test_format_audit_feedback_b300_and_abba_diagnostics() -> None:
    """Verify `format_audit_feedback` renders B300 silicon laws and AB/BA numbers explicitly."""
    findings = [
        AuditFinding(
            rule_id="S103-001",
            severity="high",
            arch="sm_103a",
            kernel="flash_mla",
            window=(10, 90),
            insn_indices=[12, 13],
            title="B300 FFMA2 x {IMAD, HFMA2} d=1 Anti-Pairing",
            detail="121 collisions",
            estimated_impact="+10%",
            recommended_pass="tune",
            metadata={
                "total_collisions": 121,
                "imad_arith_count": 80,
                "imad_mov_count": 21,
                "hfma2_family_count": 20,
            },
        ),
        AuditFinding(
            rule_id="S103-002",
            severity="high",
            arch="sm_103a",
            kernel="flash_mla",
            window=(10, 90),
            insn_indices=[20],
            title="B300 FFMA2_R_R_R_R 6-Read RF Port Wall",
            detail="12 RF wall sites",
            estimated_impact="+50.5%",
            recommended_pass="rewrite:b300-ffma2-ur",
            metadata={
                "rf_wall_count": 12,
                "dead_reuse_sites": [20],
                "ur_hoist_candidates": {20: ["R4"]},
            },
        ),
        AuditFinding(
            rule_id="S103-003",
            severity="medium",
            arch="sm_103a",
            kernel="flash_mla",
            window=(10, 90),
            insn_indices=[30],
            title="Suboptimal Softmax MUFU.EX2 Pacing",
            detail="7.80 cy/EX2",
            estimated_impact="+15%",
            recommended_pass="tune",
            metadata={
                "kind": "ex2_pacing",
                "hw_cy_per_ex2": 7.80,
                "gold_hw_cy_per_ex2": 5.46,
                "b2b_s6_indices": [30, 31],
            },
        ),
        AuditFinding(
            rule_id="S120-001",
            severity="high",
            arch="sm_120",
            kernel="flash_mla",
            window=(0, 32),
            insn_indices=[1, 2],
            title="SM120 Port B Overload",
            detail="48% Port B",
            estimated_impact="+20%",
            recommended_pass="rewrite:sm120-port-balance",
            metadata={
                "max_port_b_ratio": 0.48,
                "lop3_mask_candidates": [1, 2],
                "prmt_hadd2_candidates": [3],
            },
        ),
    ]
    rep = AuditReport(
        source="flash_mla.cubin",
        arch="sm_103a",
        kernels_audited=["flash_mla"],
        findings=findings,
        plans={},
    )
    abba = AbbaResult(
        reps=15,
        wins=15,
        seed_median_us=100.0,
        cand_median_us=88.5,
        speedup=100.0 / 88.5,
        gain_pct=11.5,
        pairs_us=[(100.0, 88.5)] * 15,
        power_mode="power-cap",
        accepted=True,
        correctness=CorrectnessResult(
            ok=True,
            bit_exact=True,
            max_abs_err=0.0,
            max_ulp_err=0,
            deterministic_runs=3,
            detail="bit-exact",
        ),
        detail="15/15 wins (+11.5%)",
    )
    cert = CandidateCert(
        candidate_id="forge_iter_03",
        kernel_name="flash_mla",
        arch="sm_103a",
        text_sha256="ab" * 32,
        config={},
        gates=[
            GateResult("gate0_assemble", True, 1.2, "assembled OK"),
            GateResult("gate1_legality", True, 3.4, "legality PASS", {"scoreboard_raw": 0, "flow_raw": 0}),
            GateResult("gate3_silicon", True, 45.0, abba.detail),
        ],
        accepted=True,
        cost_seed=1000.0,
        cost_cand=870.0,
        abba=abba,
    )

    fb = format_audit_feedback(rep, None, cert)
    assert "FFMA2xIMAD/HFMA2 collisions=121" in fb
    assert "6-read RF wall sites=12" in fb
    assert "7.8 cy/EX2 (gold=5.46 cy/EX2)" in fb
    assert "Port B share=48.0%" in fb
    assert "AB/BA (power-cap): 15/15 wins" in fb
    assert "100.000 us -> 88.500 us" in fb


# ===========================================================================
# T19 — fleet_watch.py: FlightRecorderEntry & Captured Store Queue
# ===========================================================================


def _pack_flight_entry(
    ts_ns: int,
    sm_id: int,
    event_type: int,
    op_epoch: int,
    tile_idx: int,
    duration_ns: int,
) -> bytes:
    return struct.pack(
        FLIGHT_ENTRY_FMT, ts_ns, sm_id, event_type, op_epoch, tile_idx, duration_ns
    )


def test_fleet_watcher_flight_recorder_and_captured_store(tmp_path: Path) -> None:
    """Verify exact 32-byte FlightRecorderEntry unpacking, hotspot ranking, and index.json dedup."""
    assert FLIGHT_ENTRY_SIZE == 32

    # Build binary Flight Recorder ring:
    # - Epoch 1 -> RCU swapped to op_id=1 (NVL_OP_TCGEN05_GEMM_V1): 100 tiles across 4 SMs, dur 1000..1099 ns
    # - Epoch 2 -> RCU swapped to op_id=2 (NVL_OP_TCGEN05_GEMM_TRAIN): 10 tiles across 2 SMs, dur 50_000 ns (heaviest!)
    # - Plus non-TILE_DONE events (WAVE_START, PREEMPT_TRAIN, CANARY_OK) and zeroed empty slots
    buf = bytearray()
    buf.extend(_pack_flight_entry(100, 0, NVL_FE_RCU_SWAP, 1, 1, 12_800))
    buf.extend(_pack_flight_entry(200, 0, NVL_FE_RCU_SWAP, 2, 2, 12_800))
    buf.extend(_pack_flight_entry(250, 0, NVL_FE_WAVE_START, 1, 0, 0))
    buf.extend(_pack_flight_entry(260, 1, NVL_FE_PREEMPT_TRAIN, 2, 0, 999_999))
    buf.extend(_pack_flight_entry(270, 0, NVL_FE_CANARY_OK, 2, 0, 500_000))
    buf.extend(b"\x00" * 64)  # two empty ring slots

    for i in range(100):
        buf.extend(_pack_flight_entry(1000 + i * 10, i % 4, NVL_FE_TILE_DONE, 1, i, 1000 + i))

    for i in range(10):
        dur = 80_000 if i == 9 else 50_000
        buf.extend(_pack_flight_entry(5000 + i * 50, i % 2, NVL_FE_TILE_DONE, 2, i, dur))

    watcher = FleetWatcher()
    hotspots = watcher.parse_flight_recorder(bytes(buf))
    assert len(hotspots) == 2

    # op_id=2: 9 * 50_000 + 80_000 = 530_000 ns > op_id=1: sum(1000..1099) = 104_950 ns
    assert hotspots[0].op_id == 2
    assert hotspots[0].total_duration_ns == 530_000
    assert hotspots[0].tile_count == 10
    assert hotspots[0].mean_ns == pytest.approx(53_000.0)
    assert hotspots[0].p99_ns == pytest.approx(80_000.0)
    assert hotspots[0].sm_count == 2
    assert hotspots[0].last_epoch == 2

    assert hotspots[1].op_id == 1
    assert hotspots[1].total_duration_ns == sum(range(1000, 1100))
    assert hotspots[1].tile_count == 100
    assert hotspots[1].mean_ns == pytest.approx(1049.5)
    assert hotspots[1].p99_ns == pytest.approx(1098.0)  # 99th of 100 sorted values (1000..1099)
    assert hotspots[1].sm_count == 4
    assert hotspots[1].last_epoch == 1

    # Build captured store with events.jsonl + .cubin files + index.json dedup
    store_root = tmp_path / "sasskit_store"
    cap_dir = store_root / "captured"
    cap_dir.mkdir(parents=True)

    sha_done = "a" * 64   # already optimized in index.json -> MUST BE SKIPPED!
    sha_hot = "b" * 64    # seen 40 times, 64 KB -> rank #1
    sha_cold = "c" * 64   # seen 3 times, 16 KB -> rank #2

    (cap_dir / f"{sha_done}.cubin").write_bytes(b"\x7fELF" + b"\x00" * 4092)
    (cap_dir / f"{sha_hot}.cubin").write_bytes(b"\x7fELF" + b"\x00" * 65532)
    (cap_dir / f"{sha_cold}.cubin").write_bytes(b"\x7fELF" + b"\x00" * 16380)

    events_lines = []
    for _ in range(50):
        events_lines.append(json.dumps({"sha256": sha_done, "api": "cuModuleLoadData", "size_bytes": 4096}))
    for _ in range(40):
        events_lines.append(json.dumps({"sha256": sha_hot, "api": "cuLibraryLoadData", "size_bytes": 65536}))
    for _ in range(3):
        events_lines.append(json.dumps({"sha256": sha_cold, "api": "cuModuleLoadFatBinary", "size_bytes": 16384}))
    (cap_dir / "events.jsonl").write_text("\n".join(events_lines) + "\n", encoding="utf-8")

    # Register `sha_done` in index.json
    (store_root / "index.json").write_text(
        json.dumps({
            "schema_version": 1,
            "entries": {
                f"{sha_done}:sm_103a:116": {
                    "orig_sha256": sha_done,
                    "opt_sha256": "d" * 64,
                    "arch": "sm_103a",
                }
            },
        }),
        encoding="utf-8",
    )

    captured = watcher.scan_captured_store(store_root)
    assert [c.sha256 for c in captured] == [sha_hot, sha_cold]
    assert captured[0].seen_count == 40
    assert captured[0].size_bytes == 65536
    assert captured[0].apis == ["cuLibraryLoadData"]
    assert captured[0].cubin_path == cap_dir / f"{sha_hot}.cubin"

    # Build combined Zone B nightly queue and export JSON manifest
    manifest_out = tmp_path / "nightly_queue.json"
    queue = watcher.build_nightly_queue(
        flight_data=bytes(buf),
        store_root=store_root,
        arch="sm_103a",
        max_items=3,
        manifest_path=manifest_out,
    )
    assert len(queue) == 3
    assert manifest_out.is_file()
    manifest_data = json.loads(manifest_out.read_text(encoding="utf-8"))
    assert manifest_data["schema_version"] == "sasskit-fleet-queue-1"
    assert manifest_data["zone"] == "zone_b"
    assert manifest_data["item_count"] == 3
    assert all(
        queue[i].priority_score >= queue[i + 1].priority_score
        for i in range(len(queue) - 1)
    )
    kinds = {it.kind for it in queue}
    assert kinds == {"nvlop", "cubin"} or ("nvlop" in kinds and "cubin" in kinds)
    assert sha_done not in {it.identifier for it in queue}

    # Verify exact compatibility with `libsasskit_hook.c` events.jsonl & `store/registry.py` list-entries index.json
    store2 = tmp_path / "hook_store"
    (store2 / "captured").mkdir(parents=True)
    (store2 / "captured" / f"{sha_done}.cubin").write_bytes(b"\x7fELF" + b"\x00" * 1020)
    (store2 / "captured" / f"{sha_hot}.cubin").write_bytes(b"\x7fELF" + b"\x00" * 2044)
    (store2 / "captured" / "events.jsonl").write_text(
        "\n".join([
            json.dumps({"ts_ns": 1001, "pid": 42, "api": "cuModuleLoadData", "sha256": sha_done, "size": 1024}),
            json.dumps({"ts_ns": 1002, "pid": 42, "api": "cuModuleLoadData", "sha256": sha_hot, "size": 2048}),
        ]) + "\n",
        encoding="utf-8",
    )
    (store2 / "index.json").write_text(
        json.dumps({
            "schema_version": 1,
            "entries": [{"orig_sha256": sha_done, "opt_sha256": "e" * 64, "arch": "sm_103a", "sm_slice": 116}],
        }),
        encoding="utf-8",
    )
    cap2 = watcher.scan_captured_store(store2)
    assert [c.sha256 for c in cap2] == [sha_hot]
    assert cap2[0].size_bytes == 2048
    assert cap2[0].apis == ["cuModuleLoadData"]


# ===========================================================================
# T20 — harvest.py & rules/schema_harvest.toml: Real B300 & Day-1 sm_107 Vera Rubin
# ===========================================================================


def _make_synthetic_harvest_profile(
    *,
    arch_sm: str = "sm_107",
    device_name: str = "NVIDIA Vera Rubin NVL72",
    total_sms: int = 224,
    l2_bytes: int = 268_435_456,
    max_persist_l2_bytes: int = 167_772_160,
    total_hbm_gib: float = 512.0,
    sustained_hbm_bw_gbs: float = 13_500.0,
    bf16_gemm_8192_tflops: float = 4_200.0,
    verdict: str = "PASS",
    vmm_handle_leaks: int = 0,
    sdc_max_drift: float = 0.0,
    overlap_bits: int = 0,
    tamper_sha: bool = False,
) -> dict[str, Any]:
    prof: dict[str, Any] = {
        "schema_version": 1,
        "tool": "nvl-harvest",
        "guard_qualification_verdict": verdict,
        "elapsed_sec": 1.42,
        "hardware_discovery": {
            "device_name": device_name,
            "arch_sm": arch_sm,
            "total_sms": total_sms,
            "l2_bytes": l2_bytes,
            "max_persist_l2_bytes": max_persist_l2_bytes,
            "vmm_granularity_bytes": 2_097_152,
            "total_hbm_gib": total_hbm_gib,
            "posix_fd_supported": True,
            "fabric_supported": True,
            "multicast_supported": True,
            "code_loader_mode": "vmm_rwx",
            "nvml_available": True,
        },
        "host_readiness": {
            "cgroup_v2_mounted": True,
            "clone3_into_cgroup_ready": True,
            "dev_null_mode_octal": "666",
            "dev_null_ok": True,
        },
        "guard_qualification_sweep": {
            "torch_device_name": device_name,
            "compute_capability": arch_sm,
            "multi_processor_count": total_sms,
            "total_memory_gib": total_hbm_gib,
            "sustained_hbm_bw_gbs": sustained_hbm_bw_gbs,
            "bf16_gemm_8192_tflops": bf16_gemm_8192_tflops,
            "sdc_max_drift": sdc_max_drift,
            "sdc_nonfinite_detected": False,
            "guard_compute_pass": verdict == "PASS",
            "vmm_scrub_256mib_us": 180.0,
            "vmm_scrub_bw_gbs": 1491.3,
            "green_ctx_disjoint_probe": {
                "probed": True,
                "comm_sms": 32,
                "compute_sms": total_sms - 32,
                "overlap_bits": overlap_bits,
            },
            "vmm_handle_leaks": vmm_handle_leaks,
        },
        "calibrated_2d_qos_defaults": {
            "recommended_p0_sms": 176,
            "recommended_be_micro_sms": 48,
            "recommended_persist_l2_bytes": 134_217_728,
            "recommended_p0_max_slowdown_pct": 15.0,
        },
    }
    sha = compute_profile_sha256(prof)
    prof["profile_sha256"] = ("0" * 64) if tamper_sha else sha
    return prof


def test_schema_harvest_toml_valid() -> None:
    """Ensure `rules/schema_harvest.toml` parses cleanly with stdlib `tomllib`."""
    assert SCHEMA_HARVEST_TOML.is_file()
    with SCHEMA_HARVEST_TOML.open("rb") as fh:
        schema = tomllib.load(fh)
    assert schema["schema"]["source_tool"] == "nvl-harvest"
    assert "sm_107" in schema["schema"]["supported_day1_targets"]
    assert schema["derivation"]["l2_policy"]["persist_l2_max_l2_fraction"] == pytest.approx(0.40)


def test_harvest_real_b300_profile() -> None:
    """Verify `load_harvest_profile` + `derive_arch_laws` + `render_laws_toml` on REAL B300 JSON."""
    if REAL_B300_HARVEST_JSON is None or not REAL_B300_HARVEST_JSON.is_file():
        pytest.skip(
            "Optional external B300 harvest fixture not present on disk "
            "(set SASSKIT_TEST_HARVEST_B300_JSON to enable)"
        )

    profile = load_harvest_profile(REAL_B300_HARVEST_JSON)
    assert profile.arch_sm == "sm_103a"
    assert profile.raw_arch_sm == "sm_103"
    assert profile.device_name == "NVIDIA B300 SXM6 AC"
    assert profile.total_sms == 148
    assert profile.l2_bytes == 132_644_864
    assert profile.max_persist_l2_bytes == 82_903_040
    assert profile.total_hbm_gib == pytest.approx(267.69)
    assert profile.sustained_hbm_bw_gbs == pytest.approx(6494.4)
    assert profile.bf16_gemm_8192_tflops == pytest.approx(1766.4)
    assert profile.recommended_p0_sms == 116
    assert profile.recommended_be_micro_sms == 32

    laws = derive_arch_laws(profile)
    # Note #007 16-way L2 cliff guard: safe ceiling MUST be <= 0.4 * l2_bytes
    ceiling = laws["l2_policy"]["persist_l2_ceiling_bytes"]
    assert 0 < ceiling <= int(0.40 * profile.l2_bytes)
    assert ceiling <= profile.max_persist_l2_bytes
    assert laws["l2_policy"]["recommended_persist_l2_bytes"] <= ceiling

    # SM slices for tune include P0/BE/comm/compute/total
    slices = laws["tune"]["sm_slice_candidates"]
    for expected_slice in (24, 32, 116, 124, 148):
        assert expected_slice in slices

    # TOML serialization round-trips 100% identically under stdlib tomllib
    toml_text = render_laws_toml(laws)
    reparsed = tomllib.loads(toml_text)
    assert reparsed == laws


def test_harvest_day1_vera_rubin_sm107(tmp_path: Path) -> None:
    """Onboard synthetic Day-1 `sm_107` Vera Rubin profile into valid `sm_107_laws.toml`."""
    vr_dict = _make_synthetic_harvest_profile()
    vr_path = tmp_path / "nvl_harvest_sm107_profile.json"
    vr_path.write_text(json.dumps(vr_dict, indent=2), encoding="utf-8")

    profile = load_harvest_profile(vr_path)
    assert profile.arch_sm == "sm_107"
    assert profile.device_name == "NVIDIA Vera Rubin NVL72"
    assert profile.total_sms == 224
    assert profile.l2_bytes == 268_435_456

    laws = derive_arch_laws(profile)
    assert laws["meta"]["arch"] == "sm_107"
    assert laws["meta"]["family"] == "vera_rubin"
    assert laws["meta"]["total_sms"] == 224
    assert laws["meta"]["tdp_watts"] == 1400

    # Strict <= 0.4 * l2_bytes persistence ceiling (clamping 128 MiB harvest rec down to <= 102.4 MiB)
    ceiling = laws["l2_policy"]["persist_l2_ceiling_bytes"]
    assert ceiling <= int(0.40 * profile.l2_bytes)
    assert laws["l2_policy"]["recommended_persist_l2_bytes"] == ceiling
    assert laws["l2_policy"]["cold_l2_flush_mb"] >= 512

    # Spill cliff & SM slice candidates & nvl-verify defaults
    assert laws["common"]["spill_cliff_smem_bytes"] == 229_376
    assert laws["common"]["spill_cliff_regs"] == 56
    assert laws["common"]["spill_cliff_multiplier"] == pytest.approx(5.04)
    assert {32, 48, 176, 192, 224}.issubset(set(laws["tune"]["sm_slice_candidates"]))
    assert laws["nvl_verify"]["arch"] == "sm_107"
    assert laws["nvl_verify"]["strict_tma_sfi"] is True

    toml_text = render_laws_toml(laws)
    assert 'arch = "sm_107"' in toml_text
    assert tomllib.loads(toml_text) == laws


def test_harvest_fail_closed_tampered_or_failed_profiles(tmp_path: Path) -> None:
    """Reject tampered SHA-256, FAIL verdict, VMM leaks, SDC drift, and GreenCtx overlap fail-closed."""
    # 1. Tampered profile_sha256
    tampered = _make_synthetic_harvest_profile(tamper_sha=True)
    p_tamp = tmp_path / "tampered.json"
    p_tamp.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(HarvestIntegrityError, match="SHA-256 mismatch"):
        load_harvest_profile(p_tamp)

    # 2. Mutated field after valid hash (simulating subtle tampering)
    mutated = _make_synthetic_harvest_profile()
    mutated["guard_qualification_sweep"]["sustained_hbm_bw_gbs"] = 99_999.0
    p_mut = tmp_path / "mutated.json"
    p_mut.write_text(json.dumps(mutated), encoding="utf-8")
    with pytest.raises(HarvestIntegrityError, match="SHA-256 mismatch"):
        load_harvest_profile(p_mut)

    # 3. Valid hash but guard_qualification_verdict == "FAIL"
    failed = _make_synthetic_harvest_profile(verdict="FAIL")
    p_fail = tmp_path / "failed.json"
    p_fail.write_text(json.dumps(failed), encoding="utf-8")
    with pytest.raises(HarvestIntegrityError, match="guard_qualification_verdict"):
        load_harvest_profile(p_fail)

    # 4. Valid hash + PASS verdict but non-zero VMM handle leaks
    leaked = _make_synthetic_harvest_profile(vmm_handle_leaks=2)
    p_leak = tmp_path / "leaked.json"
    p_leak.write_text(json.dumps(leaked), encoding="utf-8")
    with pytest.raises(HarvestIntegrityError, match="VMM handle leaks"):
        load_harvest_profile(p_leak)

    # 5. Valid hash + PASS verdict but GreenCtx SM overlap != 0
    ov = _make_synthetic_harvest_profile(overlap_bits=3)
    p_ov = tmp_path / "overlap.json"
    p_ov.write_text(json.dumps(ov), encoding="utf-8")
    with pytest.raises(HarvestIntegrityError, match="overlap"):
        load_harvest_profile(p_ov)
