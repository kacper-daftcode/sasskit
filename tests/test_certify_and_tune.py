"""Comprehensive tests for M2 (T07, T08, T09): certify funnel, portfolio, M4.7 window search, and live SM120 silicon AB/BA."""

from __future__ import annotations

import json
import os
import re
import struct
import sys
from pathlib import Path

import pytest

from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.backend.mercury_bridge import MercuryBridge
from sasskit.certify.bench_local import (
    CudaDriverBenchExecutor,
    KernelArg,
    SubprocessBenchExecutor,
    evaluate_abba_pairs,
    parse_bench_stdout,
)
from sasskit.certify.correctness import (
    CorrectnessResult,
    run_memcheck,
    verify_buffers,
    verify_determinism,
)
from sasskit.certify.funnel import CertificationFunnel
from sasskit.tune.orchestrator import TuneConfig, TuneOrchestrator
from sasskit.tune.portfolio import (
    build_portfolio,
    run_portfolio_search,
    strip_control_codes,
)
from sasskit.tune.window_search import (
    run_window_search,
    validate_replay_order,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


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


def _require_cubit_v2() -> CubitBridge:
    bridge = CubitBridge()
    if not bridge.has_v2_api:
        pytest.skip("Requires live `cubit` PyO3 v2 wheel")
    return bridge


SM120_REAL_CUBIN = _resolve_optional_fixture(
    "SASSKIT_TEST_SM120_REAL_CUBIN",
    "btcpuzzle-cubit/trackA_5090/kernel_sm120_stage10_5090.cubin",
)
SM103A_FROZEN_FIXTURE = _resolve_optional_fixture(
    "SASSKIT_TEST_SM103A_FROZEN_FIXTURE",
    "cubit/tests/fixtures/sched/alloc_c1_n128.sm103a.frozen.sass",
)
SM120_MOE_FIXTURE = _resolve_optional_fixture(
    "SASSKIT_TEST_SM120_MOE_FIXTURE",
    "cubit/tests/fixtures/dep_latency_corpus/moe_kstep.sass",
)


def _build_sm120_alu_loop_unfrozen(name: str = "sm120_alu_loop") -> str:
    return (
        f".entry {name}\n"
        "    .reg R0-R15\n"
        "    .param ptr out offset=0x0\n"
        "    .param u32 iters offset=0x8\n"
        "    S2R R0, SR_TID.X ;\n"
        "    S2R R1, SR_CTAID.X ;\n"
        "    IMAD R0, R1, 0x100, R0 ;\n"
        "    LDC R6, c[0x0][0x388] ;\n"
        "    LDCU.64 UR4, c[0x0][0x358] ;\n"
        "    LDC.64 R2, c[0x0][0x380] ;\n"
        "    IADD3 R8, PT, PT, R0, 0x13, RZ ;\n"
        "    IADD3 R9, PT, PT, R0, 0x29, RZ ;\n"
        "    IADD3 R10, PT, PT, R0, 0x3b, RZ ;\n"
        "    IADD3 R11, PT, PT, R0, 0x4d, RZ ;\n"
        "    MOV R7, RZ ;\n"
        "L_loop:\n"
        "    IADD3 R8, PT, PT, R8, 0x7, RZ ;\n"
        "    IADD3 R9, PT, PT, R9, 0xb, RZ ;\n"
        "    IADD3 R10, PT, PT, R10, 0xd, RZ ;\n"
        "    IADD3 R11, PT, PT, R11, 0x11, RZ ;\n"
        "    LOP3.LUT R8, R8, 0x5a5a, R9, 0x96, !PT ;\n"
        "    LOP3.LUT R9, R9, 0x3c3c, R10, 0x96, !PT ;\n"
        "    LOP3.LUT R10, R10, 0x6969, R11, 0x96, !PT ;\n"
        "    LOP3.LUT R11, R11, 0x1e1e, R8, 0x96, !PT ;\n"
        "    IADD3 R7, PT, PT, R7, 0x1, RZ ;\n"
        "    ISETP.LT.U32.AND P0, PT, R7, R6, PT ;\n"
        "    @P0 BRA L_loop ;\n"
        "    IADD3 R8, PT, PT, R8, R9, R10 ;\n"
        "    IADD3 R8, PT, PT, R8, R11, RZ ;\n"
        "    IMAD.WIDE.U32 R2, R0, 0x4, R2 ;\n"
        "    STG.E desc[UR4][R2.64], R8 ;\n"
        "    EXIT ;\n"
        ".endentry\n"
    )


def _overstall_loop_alu(frozen_sass: str, stall: int = 11) -> str:
    """Raise stalls on loop ALU ops to create a strictly legal over-stalled baseline seed."""
    lines: list[str] = []
    in_loop = False
    for ln in frozen_sass.splitlines():
        if "L_" in ln and "IADD3 R8" in ln:
            in_loop = True
        if in_loop and ("IADD3" in ln or "LOP3" in ln):
            ln = re.sub(r":S\d{2}\]", f":S{stall:02d}]", ln)
        if "BRA" in ln and in_loop:
            in_loop = False
        lines.append(ln)
    return "\n".join(lines) + "\n"


def _expected_sm120_alu_loop_u32(tid: int, iters: int) -> int:
    """Pure Python reference model for ``_build_sm120_alu_loop_unfrozen`` (bit-exact uint32)."""
    mask = 0xFFFFFFFF
    r8 = (tid + 0x13) & mask
    r9 = (tid + 0x29) & mask
    r10 = (tid + 0x3B) & mask
    r11 = (tid + 0x4D) & mask
    for _ in range(iters):
        r8 = (r8 + 0x7) & mask
        r9 = (r9 + 0xB) & mask
        r10 = (r10 + 0xD) & mask
        r11 = (r11 + 0x11) & mask
        # LUT 0x96 = A ^ B ^ C
        r8 = (r8 ^ 0x5A5A ^ r9) & mask
        r9 = (r9 ^ 0x3C3C ^ r10) & mask
        r10 = (r10 ^ 0x6969 ^ r11) & mask
        r11 = (r11 ^ 0x1E1E ^ r8) & mask
    r8 = (r8 + r9 + r10) & mask
    r8 = (r8 + r11) & mask
    return r8


# ─────────────────────── 1. Correctness Oracle Tests ───────────────────────


def test_verify_determinism_3x_parity_and_failures() -> None:
    payload = b"\x01\x02\x03\x04" * 64
    res = verify_determinism([payload, payload, payload], min_runs=3)
    assert res.ok is True
    assert res.bit_exact is True
    assert res.deterministic_runs == 3
    assert len(res.sha256_digests) == 3
    assert len(set(res.sha256_digests)) == 1

    bad = verify_determinism([payload, payload, payload[:-1] + b"\xff"], min_runs=3)
    assert bad.ok is False
    assert bad.bit_exact is False

    short = verify_determinism([payload, payload], min_runs=3)
    assert short.ok is False

    empty = verify_determinism([])
    assert empty.ok is False


def test_verify_buffers_u8_u32_f32_bf16() -> None:
    # u8 exact & mismatch
    b1 = bytes(range(32))
    b2 = bytes([0] + list(range(1, 32)))
    assert verify_buffers(b1, b2, dtype="u8").ok is True
    b3 = bytes([1] + list(range(1, 32)))
    r_u8 = verify_buffers(b1, b3, dtype="u8")
    assert r_u8.ok is False
    assert r_u8.max_abs_err == 1.0
    assert r_u8.max_ulp_err == 1

    # u32 exact & tolerance
    u1 = struct.pack("<4I", 10, 20, 30, 40)
    u2 = struct.pack("<4I", 10, 20, 31, 40)
    assert verify_buffers(u1, u1, dtype="u32").bit_exact is True
    assert verify_buffers(u1, u2, dtype="u32").ok is False
    assert verify_buffers(u1, u2, dtype="u32", max_abs_tol=1.0).ok is True

    # f32 ULP distance (adjacent representable float32 -> 1 ULP)
    f_bits_a = struct.unpack("<I", struct.pack("<f", 1.5))[0]
    f_bits_b = f_bits_a + 1  # exactly 1 ULP apart
    fa = struct.pack("<2I", f_bits_a, f_bits_a)
    fb = struct.pack("<2I", f_bits_a, f_bits_b)
    assert verify_buffers(fa, fb, dtype="f32").ok is False
    r_1ulp = verify_buffers(fa, fb, dtype="f32", max_ulp=1)
    assert r_1ulp.ok is True
    assert r_1ulp.bit_exact is False
    assert r_1ulp.max_ulp_err == 1
    assert verify_buffers(fa, struct.pack("<2I", f_bits_a, f_bits_a + 3), dtype="f32", max_ulp=1).ok is False

    # bf16 (upper 16 bits of float32)
    bf_a = (f_bits_a >> 16) & 0xFFFF
    bf_b = bf_a + 1
    ba = struct.pack("<2H", bf_a, bf_a)
    bb = struct.pack("<2H", bf_a, bf_b)
    assert verify_buffers(ba, ba, dtype="bf16").bit_exact is True
    assert verify_buffers(ba, bb, dtype="bf16").ok is False
    r_bf = verify_buffers(ba, bb, dtype="bf16", max_ulp=1)
    assert r_bf.ok is True
    assert r_bf.max_ulp_err == 1

    # Length mismatch
    assert verify_buffers(b"\x00\x00", b"\x00", dtype="u8").ok is False


def test_run_memcheck_graceful_when_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sasskit.certify.correctness.find_compute_sanitizer", lambda: None)
    ok, detail = run_memcheck(["echo", "hello"])
    assert ok is None
    assert "not installed" in detail


# ─────────────────────── 2. AB/BA Judge & SubprocessBenchExecutor Tests ───────────────────────


def test_evaluate_abba_pairs_acceptance_and_rejection() -> None:
    # 15/15 win with ~20% speedup -> ACCEPTED
    win15 = [(100.0 + (i % 3), 80.0 + (i % 2)) for i in range(15)]
    res = evaluate_abba_pairs(win15, min_wins=13, min_gain_pct=1.0, power_mode="iso-clock")
    assert res.accepted is True
    assert res.wins == 15
    assert res.reps == 15
    assert res.gain_pct > 15.0
    assert res.speedup > 1.2

    # 10/15 wins -> REJECTED (below 13/15 threshold)
    win10 = [(100.0, 80.0)] * 10 + [(100.0, 105.0)] * 5
    res10 = evaluate_abba_pairs(win10, min_wins=13, min_gain_pct=1.0)
    assert res10.accepted is False
    assert res10.wins == 10
    assert "10/15" in res10.detail

    # 15/15 wins but <1% gain (0.4% noise) -> REJECTED
    noise = [(100.0, 99.6)] * 15
    res_noise = evaluate_abba_pairs(noise, min_wins=13, min_gain_pct=1.0)
    assert res_noise.accepted is False
    assert res_noise.wins == 15
    assert res_noise.gain_pct < 1.0
    assert "noise floor" in res_noise.detail

    # 15/15 win but failed correctness -> REJECTED
    bad_corr = CorrectnessResult(
        ok=False, bit_exact=False, max_abs_err=1.0, max_ulp_err=1,
        deterministic_runs=3, sha256_digests=[], memcheck_ok=None, detail="mismatch"
    )
    res_bad = evaluate_abba_pairs(win15, correctness=bad_corr)
    assert res_bad.accepted is False


def test_subprocess_bench_executor_counter_ordered_abba(tmp_path: Path) -> None:
    order_log = tmp_path / "order.log"
    bench_script = tmp_path / "fake_bench.py"
    bench_script.write_text(
        "import json, sys, pathlib\n"
        "cubin_path = sys.argv[1]\n"
        "tag = 'A' if cubin_path.endswith('seed.cubin') else 'B'\n"
        f"with open({str(order_log)!r}, 'a') as fh: fh.write(tag + '\\n')\n"
        "elapsed = 120.0 if tag == 'A' else 80.0\n"
        "print(json.dumps({'elapsed_us': elapsed, 'output_sha256': 'a' * 64}))\n",
        encoding="utf-8",
    )

    ex = SubprocessBenchExecutor(
        [sys.executable, str(bench_script), "{cubin}", "{kernel}"],
        device=0,
    )
    res = ex.run_abba(b"SEED", b"CAND", "k_test", reps=6, min_wins=5, min_gain_pct=1.0, determinism_runs=3)
    assert res.accepted is True
    assert res.wins == 6
    assert res.correctness is not None and res.correctness.ok is True

    # Verify warmup (A + 3x B) followed by strict counter-ordered A-B-B-A-A-B-B-A-A-B-B-A
    tags = order_log.read_text().splitlines()
    assert tags[:4] == ["A", "B", "B", "B"]
    abba_seq = tags[4:]
    assert abba_seq == ["A", "B", "B", "A", "A", "B", "B", "A", "A", "B", "B", "A"]

    # Also verify plain-text stdout parsing
    t_us, sha, _ = parse_bench_stdout("kernel=k ms=1.25 sha256=" + "b" * 64)
    assert abs(t_us - 1250.0) < 1e-6
    assert sha == "b" * 64


def test_cuda_driver_executor_refuses_busy_device_5(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr("sasskit.certify.bench_local._query_gpu_utilization_pct", lambda phys: 100)
    ex = CudaDriverBenchExecutor(device=5)
    with pytest.raises(RuntimeError, match="GPU safety guard"):
        ex.run_abba(b"", b"", "k")


# ─────────────────────── 3. 4-Gate Certification Funnel Tests (SM120 & SM103a) ───────────────────────


def test_funnel_gates_0_1_2_real_sm120_cubin_and_dedup() -> None:
    if SM120_REAL_CUBIN is None or not SM120_REAL_CUBIN.is_file():
        pytest.skip("Optional external SM120 cubin fixture not found (set SASSKIT_TEST_SM120_REAL_CUBIN)")
    bridge = _require_cubit_v2()

    orig_cubin = SM120_REAL_CUBIN.read_bytes()
    kmap = bridge.disassemble_frozen(orig_cubin, kernel="KernelB", arch="sm_120")
    seed_sass = kmap["KernelB"]

    funnel = CertificationFunnel(bridge, orig_cubin, seed_sass, "KernelB", "sm_120")
    assert funnel.seed_cost > 0.0
    assert funnel.seed_legality["kernel"] == "KernelB"

    # First evaluation of frozen seed passes Gates 0, 1, 2
    cert, cubin_out = funnel.evaluate_cpu_gates(seed_sass, config=None)
    assert cert.accepted is True
    assert cubin_out is not None
    assert [g.gate for g in cert.gates] == ["gate0_assemble", "gate1_legality", "gate2_cost_triage"]
    assert all(g.ok for g in cert.gates)
    assert cert.gates[1].metrics["roundtrip_strict"] is True
    assert cert.gates[1].metrics["verdict"] == "clean"
    assert cert.text_sha256

    # Second identical candidate is deduplicated in Gate 2
    cert_dup, cubin_dup = funnel.evaluate_cpu_gates(seed_sass, config=None)
    assert cert_dup.accepted is False
    assert cubin_dup is None
    assert cert_dup.gates[2].gate == "gate2_cost_triage"
    assert cert_dup.gates[2].metrics["duplicate"] is True


def test_funnel_gates_0_1_2_real_sm103a_fixture() -> None:
    if SM103A_FROZEN_FIXTURE is None or not SM103A_FROZEN_FIXTURE.is_file():
        pytest.skip("Optional external SM103a frozen fixture not found (set SASSKIT_TEST_SM103A_FROZEN_FIXTURE)")
    bridge = _require_cubit_v2()
    seed_sass = SM103A_FROZEN_FIXTURE.read_text(encoding="utf-8")
    seed_cubin, _ = bridge.asm_standalone(seed_sass, arch="sm_103a")

    funnel = CertificationFunnel(bridge, seed_cubin, seed_sass, "_Z14kalloc_c1_n128Py", "sm_103a")
    assert funnel.seed_cost > 0.0

    # Re-schedule unfrozen SM103a under Mode A -> passes Gates 0, 1, 2 cleanly!
    unfrozen = strip_control_codes(seed_sass)
    mode_a_cfg = {
        "sync_classes": True,
        "wait_policy": True,
        "sched2": True,
        "sched2_lat": "sm103a",
        "sched2_memstall": "table",
        "sched2_lower": True,
    }
    cert, out_cubin = funnel.evaluate_cpu_gates(unfrozen, config=mode_a_cfg, standalone=True)
    assert cert.accepted is True, [g.detail for g in cert.gates]
    assert out_cubin is not None
    assert cert.gates[1].metrics["verdict"] == "clean"
    assert cert.gates[1].metrics["roundtrip_strict"] is True


def test_funnel_gate1_rejects_injected_hazards() -> None:
    bridge = _require_cubit_v2()
    seed_sass = (
        ".entry hazard_gate1\n"
        "    .reg R0-R15\n"
        "    .param ptr out offset=0x0\n"
        "    [B------:R-:W0:Y:S02] S2R R0, SR_TID.X ;\n"
        "    [B0-----:R-:W-:-:S13] ISETP.NE.U32.AND P0, PT, R0, RZ, PT ;\n"
        "    [B------:R-:W-:Y:S05] @P0 BRA L_end ;\n"
        "    [B------:R-:W-:Y:S04] IADD3 R2, PT, PT, R0, 0x1, RZ ;\n"
        "L_end:\n"
        "    [B------:R-:W-:Y:S05] EXIT ;\n"
        ".endentry\n"
    )
    seed_cubin, _ = bridge.asm_standalone(seed_sass, arch="sm_120")
    funnel = CertificationFunnel(bridge, seed_cubin, seed_sass, "hazard_gate1", "sm_120")

    # 1. Inject fixed-latency dependency hazard: lower ISETP -> @P0 BRA stall S13 -> S01
    bad_dep_sass = seed_sass.replace("[B0-----:R-:W-:-:S13] ISETP", "[B0-----:R-:W-:-:S01] ISETP")
    cert_dep, out_dep = funnel.evaluate_cpu_gates(bad_dep_sass, standalone=True)
    assert cert_dep.accepted is False
    assert out_dep is None
    assert cert_dep.gates[0].ok is True
    assert cert_dep.gates[1].gate == "gate1_legality"
    assert cert_dep.gates[1].ok is False
    assert cert_dep.gates[1].metrics["verdict"] == "worse"

    # 2. Inject scoreboard RAW hazard: drop B0 wait on ISETP consuming S2R R0
    bad_sb_sass = seed_sass.replace("[B0-----:R-:W-:-:S13] ISETP", "[B------:R-:W-:-:S13] ISETP")
    cert_sb, out_sb = funnel.evaluate_cpu_gates(bad_sb_sass, standalone=True)
    assert cert_sb.accepted is False
    assert out_sb is None
    assert cert_sb.gates[1].ok is False
    assert cert_sb.gates[1].metrics["flow_raw"] >= 1

    # 3. Inject unknown SchedConfig key -> rejected fail-closed at Gate 0
    cert_cfg, out_cfg = funnel.evaluate_cpu_gates(seed_sass, config={"nonexistent_knob": True}, standalone=True)
    assert cert_cfg.accepted is False
    assert out_cfg is None
    assert cert_cfg.gates[0].ok is False


def test_funnel_gate1_opaque_raw_fail_closed_and_portfolio_guard(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Gate 1 MUST fail closed on barrier/order changes when opaque __raw__ words are present,
    while still permitting non-barrier rewrites (e.g. .reuse or stall-only tweaks).
    """
    import logging

    bridge = _require_cubit_v2()
    bridge.select_table("sm_120")

    seed_sass = (
        ".entry raw_guard_kernel\n"
        "    .reg R0-R15\n"
        "    .param ptr out offset=0x0\n"
        "    [B------:R-:W3:Y:S02] S2R R0, SR_TID.X ;\n"
        "    [B---3--:R-:W-:Y:S01] FFMA R4, R0, R1, R4 ;\n"
        "    [B------:R-:W-:Y:S01] FFMA R5, R0, R2, R5 ;\n"
        "    __raw__0x000fe200000000000000000000007fff ;\n"
        "    [B------:R-:W-:Y:S05] EXIT ;\n"
        ".endentry\n"
    )
    seed_cubin, _ = bridge.asm_standalone(seed_sass, arch="sm_120")
    seed_frozen = bridge.disassemble_frozen(seed_cubin, kernel="raw_guard_kernel", arch="sm_120")[
        "raw_guard_kernel"
    ]
    funnel = CertificationFunnel(bridge, seed_cubin, seed_frozen, "raw_guard_kernel", "sm_120")

    expected_detail = (
        "opaque __raw__ instructions present: scoreboard/barrier reallocation "
        "forbidden (only non-barrier rewrites like reuse-inject are safe)"
    )

    # 1. Barrier reallocation (W3 -> W0, B3 -> B0): cubit legality_diff thinks clean,
    #    but Gate 1 MUST FAIL CLOSED!
    bad_bar_sass = seed_frozen.replace("[B------:R-:W3:Y:S02]", "[B------:R-:W0:Y:S02]").replace(
        "[B---3--:R-:W-:Y:S01]", "[B0-----:R-:W-:Y:S01]"
    )
    g1_direct = funnel.gate1_legality(bad_bar_sass, None)
    assert g1_direct.ok is False
    assert g1_direct.detail == expected_detail
    assert g1_direct.metrics["opaque_raw_barrier_change"] is True

    cert_bar, cubin_bar = funnel.evaluate_cpu_gates(bad_bar_sass, standalone=True)
    assert cert_bar.accepted is False
    assert cubin_bar is None
    assert cert_bar.gates[0].ok is True
    assert cert_bar.gates[1].gate == "gate1_legality"
    assert cert_bar.gates[1].ok is False
    assert cert_bar.gates[1].detail == expected_detail
    assert cert_bar.gates[1].metrics["opaque_raw_barrier_change"] is True

    # 2. Reordering two instructions (even with identical barriers) MUST FAIL CLOSED
    reordered_sass = seed_frozen.replace(
        "    [B---3--:R-:W-:Y:S01] FFMA R4, R0, R1, R4 ;\n"
        "    [B------:R-:W-:Y:S01] FFMA R5, R0, R2, R5 ;\n",
        "    [B---3--:R-:W-:Y:S01] FFMA R5, R0, R2, R5 ;\n"
        "    [B------:R-:W-:Y:S01] FFMA R4, R0, R1, R4 ;\n",
    )
    assert reordered_sass != seed_frozen
    g1_reorder = funnel.gate1_legality(reordered_sass, None)
    assert g1_reorder.ok is False
    assert g1_reorder.metrics["opaque_raw_barrier_change"] is True

    # 3. Non-barrier .reuse tweak ONLY -> PASSES Gate 1 and CPU gates!
    reuse_sass = seed_frozen.replace("FFMA R4, R0, R1, R4", "FFMA R4, R0.reuse, R1, R4")
    assert reuse_sass != seed_frozen
    g1_reuse_direct = funnel.gate1_legality(reuse_sass, None)
    assert g1_reuse_direct.ok is True, g1_reuse_direct.detail
    assert g1_reuse_direct.metrics["opaque_raw_barrier_change"] is False

    cert_reuse, cubin_reuse = funnel.evaluate_cpu_gates(reuse_sass, standalone=True)
    assert cert_reuse.accepted is True, [g.detail for g in cert_reuse.gates]
    assert cubin_reuse is not None
    assert cert_reuse.gates[1].ok is True
    assert cert_reuse.gates[1].metrics["opaque_raw_barrier_change"] is False
    assert cert_reuse.gates[1].metrics["verdict"] == "clean"

    # 4. Stall-only raise tweak (same barriers) -> PASSES Gate 1!
    stall_sass = seed_frozen.replace("[B------:R-:W3:Y:S02] S2R", "[B------:R-:W3:Y:S03] S2R")
    g1_stall = funnel.gate1_legality(stall_sass, None)
    assert g1_stall.ok is True, g1_stall.detail
    assert g1_stall.metrics["opaque_raw_barrier_change"] is False

    # 4b. Stall LOWERING before an opaque __raw__ word -> FAILS CLOSED (proven on RCKangaroo KernelB L52->L53 misaligned address)!
    lower_before_raw = seed_frozen.replace("[B------:R-:W3:Y:S02] S2R", "[B------:R-:W3:Y:S01] S2R")
    g1_lower = funnel.gate1_legality(lower_before_raw, None)
    assert g1_lower.ok is False, "lowering stall before opaque __raw__ must fail closed"
    assert g1_lower.metrics["opaque_raw_violation_reason"] == "stall_lowered_before_opaque_raw"

    # 5. Portfolio search on kernel containing __raw__: every entry runs through funnel,
    #    barrier-reallocating configs are rejected fail-closed & logged cleanly!
    from sasskit.tune.portfolio import PortfolioEntry

    funnel.reset_seen()
    entries = [
        PortfolioEntry(
            name="raw_sm120_sc_lower",
            arch="sm_120",
            config={
                "sync_classes": True,
                "wait_policy": True,
                "sched2": True,
                "sched2_lat": "sm120",
                "sched2_memstall": "table",
                "sched2_lower": True,
            },
            ra_mode="orig",
        ),
        PortfolioEntry(
            name="raw_sm120_v5",
            arch="sm_120",
            config={
                "sync_classes": True,
                "wait_policy": True,
                "sched2": True,
                "sched2_lat": "sm120",
                "sched2_memstall": "table",
                "sched2_lower": True,
                "sb_sm120": "v5",
            },
            ra_mode="orig",
        ),
    ]
    with caplog.at_level(logging.INFO, logger="sasskit.tune.portfolio"):
        cands = run_portfolio_search(
            funnel,
            seed_frozen,
            "sm_120",
            entries=entries,
            max_workers=2,
            standalone=True,
        )
    assert cands == []
    assert any("Opaque __raw__" in rec.message for rec in caplog.records)
    assert any("rejected at gate1_legality" in rec.message for rec in caplog.records)


# ─────────────────────── 4. MercuryBridge Tests ───────────────────────


def test_mercury_bridge_graceful_fallback_and_ini() -> None:
    mb = MercuryBridge(mercury_so="/nonexistent/mercury.so")
    assert mb.available is False
    res = mb.compile_ptx(".version 8.0\n", arch="sm_120", knobs={"OriSchedMode": 1}, require_mercury=True)
    assert res.ok is False
    assert res.cubin_bytes is None
    assert "mercury.so not found" in res.detail
    assert mb.generate_seeds(".version 8.0\n", arch="sm_120") == []

    ini = mb.format_knobs_ini({"OriSchedMode": 2, "OriRegPressure": 1})
    assert "OriRegPressure=1\n" in ini
    assert "OriSchedMode=2\n" in ini
    assert len(mb.default_knob_sets("sm_120")) >= 5
    assert len(mb.default_knob_sets("sm_103a")) >= 5


# ─────────────────────── 5. Stage 1 Portfolio Search Tests ───────────────────────


def test_portfolio_builders_and_strip_control_codes() -> None:
    p120 = build_portfolio("sm_120", profile="sm120_crypto_int")
    assert len(p120) >= 24
    names120 = {e.name for e in p120}
    assert any("v5" in n for n in names120)
    assert any("dealias" in n for n in names120)
    assert any("tier2" in n for n in names120)
    assert any(e.ra_mode == "ra_full" for e in p120)
    assert any(e.ra_mode == "ra_no_share" for e in p120)

    p103 = build_portfolio("sm_103a", profile="b300_attn_tcgen05")
    assert len(p103) >= 20
    cfgs103 = [e.config for e in p103]
    assert any(c.get("sb_no_early_alias") is True for c in cfgs103)
    assert any(c.get("bsync_settle") == 13 for c in cfgs103)
    assert any(c.get("elide_membar_fence_rb") is True for c in cfgs103)
    assert any(c.get("sched2_pace") == "tensor" for c in cfgs103)
    assert any(c.get("sb_kind") == "wide" for c in cfgs103)
    assert any(c.get("wait_drained") == "paths" for c in cfgs103)
    assert any(c.get("sb_apart") is True for c in cfgs103)

    sample = (
        ".entry k\n"
        "    .reg R0-R7\n"
        "    // comment stays\n"
        "    [B------:R-:W0:Y:S02] S2R R0, SR_TID.X ;\n"
        "L_0:  [B0-----:R-:W-:-:S05] IADD3 R1, PT, PT, R0, 0x1, RZ ;\n"
        "    [B------:R-:W-:Y:S05] EXIT ;\n"
        ".endentry\n"
    )
    stripped = strip_control_codes(sample)
    assert "[B" not in stripped
    assert "L_0:  IADD3 R1" in stripped
    assert "// comment stays" in stripped
    assert ".reg R0-R7" in stripped

    # Selective anchor preservation
    kept = strip_control_codes(sample, keep_opcodes={"EXIT"})
    assert "[B------:R-:W-:Y:S05] EXIT ;" in kept
    assert "[B------:R-:W0:Y:S02]" not in kept


def test_multithreaded_portfolio_search_sm103a_and_sm120() -> None:
    if SM103A_FROZEN_FIXTURE is None or not SM103A_FROZEN_FIXTURE.is_file():
        pytest.skip("Optional external SM103a frozen fixture not found (set SASSKIT_TEST_SM103A_FROZEN_FIXTURE)")
    bridge = _require_cubit_v2()

    # SM103a fixture: parallel portfolio search across 8 threads
    s103 = SM103A_FROZEN_FIXTURE.read_text(encoding="utf-8")
    c103, _ = bridge.asm_standalone(s103, arch="sm_103a")
    f103 = CertificationFunnel(bridge, c103, s103, "_Z14kalloc_c1_n128Py", "sm_103a")
    cands_103 = run_portfolio_search(
        f103, s103, "sm_103a", max_workers=8, top_k=8, standalone=True
    )
    assert len(cands_103) >= 1
    shas_103 = [c.cert.text_sha256 for c in cands_103]
    assert len(shas_103) == len(set(shas_103)), "portfolio results must be deduplicated by text_sha256"
    assert all(c.cert.accepted for c in cands_103)
    assert all(c.cert.gates[1].metrics["verdict"] == "clean" for c in cands_103)
    costs_103 = [c.cert.cost_cand for c in cands_103]
    assert costs_103 == sorted(costs_103)

    # SM120 fixture (`moe_kstep.sass` if present, else skipped)
    if SM120_MOE_FIXTURE is not None and SM120_MOE_FIXTURE.is_file():
        moe_src = SM120_MOE_FIXTURE.read_text(encoding="utf-8")
        seed_c, seed_m = bridge.asm_standalone(
            moe_src,
            config={"sync_classes": True, "wait_policy": True, "sched2": True, "sched2_lat": "sm120", "sched2_memstall": "table"},
            arch="sm_120",
        )
        kname = seed_m["kernels"][0]["name"]
        seed_f = bridge.disassemble_frozen(seed_c, kernel=kname, arch="sm_120")[kname]
        f120 = CertificationFunnel(bridge, seed_c, seed_f, kname, "sm_120")
        cands_120 = run_portfolio_search(
            f120, seed_f, "sm_120", max_workers=8, top_k=8, standalone=True, include_ra_variants=False
        )
        assert len(cands_120) >= 1
        shas_120 = [c.cert.text_sha256 for c in cands_120]
        assert len(shas_120) == len(set(shas_120))
        assert all(c.cert.gates[1].metrics["verdict"] == "clean" for c in cands_120)


# ─────────────────────── 6. Stage 2 M4.7 Replay Window Search Tests ───────────────────────


def test_stage2_m47_replay_validation_and_b300_anti_pairing() -> None:
    bridge = _require_cubit_v2()
    bridge.select_table("sm_103a")

    # 6-op window with 3 adjacent FFMA2 x IMAD anti-pairs (0% overlap on B300) + 2 LOP3 fillers
    b300_anti_sass = (
        ".entry b300_anti_pair_win\n"
        "    .reg R0-R23\n"
        "    [B------:R-:W-:-:S05] FFMA2 R2, R4.F32x2.HI_LO, R6.F32, R2.F32x2.HI_LO ;\n"
        "    [B------:R-:W-:-:S05] IMAD.MOV.U32 R10, RZ, RZ, R12 ;\n"
        "    [B------:R-:W-:-:S05] FFMA2 R14, R16.F32x2.HI_LO, R18.F32, R14.F32x2.HI_LO ;\n"
        "    [B------:R-:W-:-:S05] IMAD.MOV.U32 R20, RZ, RZ, R22 ;\n"
        "    [B------:R-:W-:-:S05] LOP3.LUT R8, R8, 0xff, RZ, 0xc0, !PT ;\n"
        "    [B------:R-:W-:-:S05] LOP3.LUT R9, R9, 0xff, RZ, 0xc0, !PT ;\n"
        "    [B------:R-:W-:-:S05] EXIT ;\n"
        ".endentry\n"
    )
    cost_json = json.dumps(bridge.load_cost_table("sm_103a"))

    # Direct M4.7 replay validation: legal order accepted with replay=True
    ok, out_txt, rep = validate_replay_order(
        bridge, b300_anti_sass, "b300_anti_pair_win", (0, 6), [0, 2, 4, 3, 1, 5], cost_json, arch="sm_103a"
    )
    assert ok is True and out_txt is not None
    assert rep["replay"] is True
    assert rep["cost_after"] < rep["cost_before"]

    # Illegal RAW inversion MUST be refused fail-closed by cubit.sched_apply
    dep_sass = (
        ".entry raw_check\n"
        "    .reg R0-R15\n"
        "    [B------:R-:W-:-:S05] IADD3 R2, PT, PT, R0, R1, RZ ;\n"
        "    [B------:R-:W-:-:S05] IADD3 R3, PT, PT, R2, 0x1, RZ ;\n"
        "    [B------:R-:W-:-:S05] IADD3 R4, PT, PT, R5, 0x1, RZ ;\n"
        "    [B------:R-:W-:-:S05] EXIT ;\n"
        ".endentry\n"
    )
    ok_bad, out_bad, err_rep = validate_replay_order(
        bridge, dep_sass, "raw_check", (0, 3), [1, 0, 2], cost_json, arch="sm_103a"
    )
    assert ok_bad is False and out_bad is None
    assert "illegal permutation" in err_rep.get("error", "")

    # Full Stage 2 Beam Search eliminates all FFMA2 x IMAD anti-pairs & passes Gates 0-2
    seed_cubin, _ = bridge.asm_standalone(b300_anti_sass, arch="sm_103a")
    funnel = CertificationFunnel(bridge, seed_cubin, b300_anti_sass, "b300_anti_pair_win", "sm_103a")
    res = run_window_search(
        funnel,
        b300_anti_sass,
        "sm_103a",
        raw_windows=[(0, 6)],
        strategy="beam",
        beam_width=6,
        max_steps=8,
        standalone=True,
    )
    assert res.proposals_legal >= 5
    assert len(res.candidates) >= 1
    best = res.candidates[0]
    assert best.cost_after < best.cost_before
    assert best.cert.cost_cand is not None and best.cert.cost_cand < funnel.seed_cost
    assert best.cert.gates[1].metrics["verdict"] == "clean"


def test_stage2_simulated_annealing_sm120_window() -> None:
    bridge = _require_cubit_v2()
    bridge.select_table("sm_120")

    # SM120 window with RAW chain + Port B burst + independent fillers
    sm120_win_sass = (
        ".entry sm120_sa_win\n"
        "    .reg R0-R15\n"
        "    [B------:R-:W-:-:S05] IADD3 R2, PT, PT, R0, R1, RZ ;\n"
        "    [B------:R-:W-:-:S05] IADD3 R3, PT, PT, R2, 0x1, RZ ;\n"
        "    [B------:R-:W-:-:S05] IADD3 R4, PT, PT, R3, 0x2, RZ ;\n"
        "    [B------:R-:W-:-:S05] LOP3.LUT R8, R8, 0xff, R9, 0x96, !PT ;\n"
        "    [B------:R-:W-:-:S05] LOP3.LUT R10, R10, 0xff, R11, 0x96, !PT ;\n"
        "    [B------:R-:W-:-:S05] IADD3 R12, PT, PT, R12, 0x3, RZ ;\n"
        "    [B------:R-:W-:-:S05] IADD3 R13, PT, PT, R13, 0x4, RZ ;\n"
        "    [B------:R-:W-:-:S05] EXIT ;\n"
        ".endentry\n"
    )
    seed_cubin, _ = bridge.asm_standalone(sm120_win_sass, arch="sm_120")
    funnel = CertificationFunnel(bridge, seed_cubin, sm120_win_sass, "sm120_sa_win", "sm_120")
    res = run_window_search(
        funnel,
        sm120_win_sass,
        "sm_120",
        raw_windows=[(0, 7)],
        strategy="sa",
        beam_width=4,
        max_steps=6,
        standalone=True,
    )
    assert res.strategy == "sa"
    assert res.proposals_legal >= 3
    assert len(res.candidates) >= 1
    assert all(c.cert.accepted for c in res.candidates)


# ─────────────────────── 7. LIVE SM120 SILICON PROOF (Idle GPU 0 ONLY!) ───────────────────────


def test_live_sm120_silicon_4gate_and_tune_orchestrator(tmp_path: Path) -> None:
    """Live RTX PRO 6000 Blackwell (SM120) proof on idle GPU 0 (device=0).

    Assembles a baseline over-stalled SM120 ALU loop vs an automatically tuned low-stall
    schedule via ``cubit.asm_standalone`` and ``TuneOrchestrator``, certifies all 4 gates
    (Gates 0, 1, 2, 3), and verifies:
    - 0 bit diffs across 16,384 uint32 outputs (matching pure-Python reference arithmetic),
    - 3x bit-exact SHA-256 determinism,
    - 15/15 counter-ordered AB/BA speedup on live SM120 silicon.
    """
    # Strict GPU safety: honor CPU-only mode and never touch busy GPU 5!
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        pytest.skip("Skipping live SM120 silicon test in CPU-only mode (CUDA_VISIBLE_DEVICES='')")
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "5":
        pytest.skip("Refusing to run silicon test on GPU 5")

    bridge = _require_cubit_v2()
    bridge.select_table("sm_120")

    unfrozen = _build_sm120_alu_loop_unfrozen("sm120_alu_loop")
    tuned_cfg = {
        "sync_classes": True,
        "wait_policy": True,
        "sched2": True,
        "sched2_lat": "sm120",
        "sched2_memstall": "table",
        "sched2_lower": True,
    }
    ref_tuned_cubin, _ = bridge.asm_standalone(unfrozen, config=tuned_cfg, arch="sm_120")
    ref_tuned_frozen = bridge.disassemble_frozen(ref_tuned_cubin, arch="sm_120")["sm120_alu_loop"]

    # Create strictly legal over-stalled baseline seed (S11 on loop ALU ops, 0 OPEX, 0 hazards)
    seed_sass = _overstall_loop_alu(ref_tuned_frozen, stall=11)
    seed_cubin, _ = bridge.asm_standalone(seed_sass, arch="sm_120")

    n_blocks = 64
    block_size = 256
    n_elems = n_blocks * block_size
    iters = 4096

    executor = CudaDriverBenchExecutor(
        device=0,
        grid=(n_blocks, 1, 1),
        block=(block_size, 1, 1),
        arg_specs=[
            KernelArg.output(n_elems * 4, dtype="u32"),
            KernelArg.scalar_u32(iters),
        ],
    )

    # Part A: Direct 4-Gate CertificationFunnel proof
    funnel = CertificationFunnel(
        bridge, seed_cubin, seed_sass, "sm120_alu_loop", "sm_120", executor=executor
    )
    cert, win_cubin = funnel.certify(
        strip_control_codes(seed_sass),
        config=tuned_cfg,
        standalone=True,
        reps=15,
        min_wins=13,
        min_gain_pct=1.0,
        power_mode="iso-clock",
        warmup_us=250.0,
        l2_flush_mb=128,
        determinism_runs=3,
    )

    assert cert.accepted is True, [g.detail for g in cert.gates]
    assert win_cubin is not None
    assert [g.gate for g in cert.gates] == [
        "gate0_assemble",
        "gate1_legality",
        "gate2_cost_triage",
        "gate3_silicon",
    ]
    assert all(g.ok for g in cert.gates)
    assert cert.gates[1].metrics["roundtrip_strict"] is True
    assert cert.gates[1].metrics["verdict"] == "clean"
    assert cert.cost_cand is not None and cert.cost_cand < funnel.seed_cost

    assert cert.abba is not None
    assert cert.abba.accepted is True
    assert cert.abba.wins == 15
    assert cert.abba.reps == 15
    assert cert.abba.speedup > 1.5
    assert cert.abba.gain_pct > 30.0
    assert cert.abba.correctness is not None
    assert cert.abba.correctness.ok is True
    assert cert.abba.correctness.bit_exact is True
    assert cert.abba.correctness.max_abs_err == 0.0
    assert cert.abba.correctness.max_ulp_err == 0
    assert cert.abba.correctness.deterministic_runs == 3
    assert len(set(cert.abba.correctness.sha256_digests)) == 1

    # Cross-check the exact SHA-256 produced by real SM120 silicon against Python reference arithmetic!
    ref_bytes = struct.pack(
        f"<{n_elems}I",
        *(_expected_sm120_alu_loop_u32(tid, iters) for tid in range(n_elems)),
    )
    import hashlib
    expected_sha = hashlib.sha256(ref_bytes).hexdigest()
    assert cert.abba.correctness.sha256_digests[0] == expected_sha, (
        "GPU output must match exact Python arithmetic bit-for-bit across all 16,384 threads!"
    )

    # Part B: Full TuneOrchestrator end-to-end (Stage 1 -> Stage 2 -> Gate 3 + checkpoint + cert.json)
    ckpt_path = tmp_path / "tune_ckpt.json"
    out_cubin_path = tmp_path / "winner.cubin"
    out_cert_path = tmp_path / "cert.json"

    orch = TuneOrchestrator(bridge=bridge, executor=executor)
    tune_res = orch.tune(
        seed_cubin,
        seed_sass,
        config=TuneConfig(
            arch="sm_120",
            kernel_name="sm120_alu_loop",
            max_workers=4,
            stage1_top_k=3,
            stage2_enabled=True,
            stage2_max_steps=4,
            stage2_top_k=2,
            standalone=True,
            include_ra_variants=False,
            run_silicon=True,
            max_silicon_evals=2,
            abba_reps=15,
            abba_min_wins=13,
            abba_min_gain_pct=1.0,
            checkpoint_path=str(ckpt_path),
            output_cubin_path=str(out_cubin_path),
            output_cert_path=str(out_cert_path),
        ),
    )

    assert tune_res.accepted is True
    assert tune_res.stage1_passed >= 1
    assert tune_res.silicon_evaluated >= 1
    assert tune_res.best_cert is not None and tune_res.best_cert.abba is not None
    assert tune_res.best_cert.abba.wins >= 13
    assert tune_res.best_cert.abba.gain_pct > 30.0
    assert ckpt_path.is_file()
    assert out_cubin_path.is_file()
    assert out_cert_path.is_file()
    saved_cert = json.loads(out_cert_path.read_text(encoding="utf-8"))
    assert saved_cert["accepted"] is True
    assert saved_cert["best_cert"]["abba"]["wins"] >= 13


def test_persistent_subprocess_bench_daemon_and_triton_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sasskit.certify.bench_local import (
        PersistentSubprocessBenchExecutor,
        load_triton_kernel_spec,
    )

    # 1. Persistent JSON-RPC bench daemon spawns ONCE across multiple run_abba() calls
    pid_log = tmp_path / "pids.log"
    order_log = tmp_path / "order.log"
    daemon_script = tmp_path / "daemon.py"
    daemon_script.write_text(
        "import json, os, sys\n"
        f"with open({str(pid_log)!r}, 'a') as f: f.write(str(os.getpid()) + '\\n')\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    if req.get('op') == 'quit':\n"
        "        print(json.dumps({'ok': True}), flush=True)\n"
        "        break\n"
        "    tag = 'A' if req['cubin'].endswith('seed.cubin') else 'B'\n"
        f"    with open({str(order_log)!r}, 'a') as f: f.write(tag + '\\n')\n"
        "    us = 100.0 if tag == 'A' else 92.0\n"
        "    print(json.dumps({'elapsed_us': us, 'output_sha256': 'c' * 64}), flush=True)\n",
        encoding="utf-8",
    )
    with PersistentSubprocessBenchExecutor([sys.executable, str(daemon_script)], device=None) as ex:
        r1 = ex.run_abba(b"seed", b"cand1", "k", reps=6, min_wins=5, min_gain_pct=1.0)
        r2 = ex.run_abba(b"seed", b"cand2", "k", reps=6, min_wins=5, min_gain_pct=1.0)
    assert r1.accepted and r2.accepted
    assert r1.wins == 6 and r2.wins == 6
    assert len(pid_log.read_text().splitlines()) == 1, "Daemon must spawn exactly once!"
    tags = order_log.read_text().splitlines()
    # First run: A, B, B, B + A, B, B, A, A, B, B, A, A, B, B, A
    assert tags[:4] == ["A", "B", "B", "B"]
    assert tags[4:16] == ["A", "B", "B", "A", "A", "B", "B", "A", "A", "B", "B", "A"]

    # 2. Triton companion .json + .ttir signature loader
    cubin_p = tmp_path / "dummy_triton_k.cubin"
    cubin_p.write_bytes(b"\x7fELF")
    (tmp_path / "dummy_triton_k.json").write_text(
        json.dumps({"name": "dummy_triton_k", "num_warps": 8, "shared": 64, "global_scratch_size": 0, "profile_scratch_size": 0}),
        encoding="utf-8",
    )
    (tmp_path / "dummy_triton_k.ttir").write_text(
        "module {\n"
        "  tt.func public @dummy_triton_k(%in_ptr0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, "
        "%in_out_ptr0: !tt.ptr<bf16>, %out_ptr0: !tt.ptr<bf16>, %xnumel: i32, %ks0: i64) attributes {noinline = false} {\n"
        "    %0 = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32>\n"
        "    tt.return\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    spec = load_triton_kernel_spec(cubin_p, xnumel=4096, buffer_bytes=8192)
    assert spec.kernel_name == "dummy_triton_k"
    assert spec.block == (256, 1, 1)
    assert spec.grid == (8, 1, 1)
    assert spec.shared_mem_bytes == 64
    assert [p.role for p in spec.params] == ["input", "inout", "output", "scalar", "scalar"]
    assert [a.kind for a in spec.arg_specs[:5]] == ["input", "inout", "output", "i32", "i64"]
    assert len(spec.arg_specs) == 7  # 5 ttir params + 2 trailing u64 scratch ptrs

    # 3. Foreign compute process guard refuses ANY physical GPU with foreign PIDs
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr("sasskit.certify.bench_local._query_gpu_compute_pids", lambda phys: [99999])
    ex_guard = CudaDriverBenchExecutor(device=0)
    with pytest.raises(RuntimeError, match="foreign compute processes"):
        ex_guard.run_abba(b"", b"", "k")


def test_pc_sensitive_call_ret_offset_shift_guard() -> None:
    """Kernels with CALL/RET hardcoded return-PC immediates must fail closed on instruction shifts."""
    from sasskit.backend.cubit_bridge import CubitBridge
    from sasskit.certify.funnel import CertificationFunnel
    from sasskit.rewrite.pipeline import RewritePipeline

    bridge = CubitBridge()
    if not bridge.has_v2_api:
        pytest.skip("cubit v2 unavailable")

    call_sass = """.entry call_pc_guard
    .regcount 32
    [B------:R-:W0:Y:S02] LDCU.64 UR4, c[0x0][0x358] ;
    [B------:R-:W1:Y:S02] LDC.64 R2, c[0x0][0x380] ;
    [B01----:R-:W2:Y:S02] LDG.E R6, desc[UR4][R2.64] ;
    [B------:R-:W-:-:S07] MOV R8, 0x50 ;
    [B------:R-:W-:Y:S05] CALL.REL.NOINC L_sub ;
    [B--2---:R-:W-:-:S05] EXIT ;
L_sub:
    [B------:R-:W-:Y:S01] MOV R10, 0x1 ;
    [B------:R-:W-:Y:S06] RET.REL.NODEC R8 0x0 ;
.endentry
"""
    # 1. L2PolicyPass refuses prologue UMOV insertion on CALL/RET kernels
    rpipe = RewritePipeline(bridge=bridge)
    rres = rpipe.run(call_sass, ["l2-policy:evict-first"], arch="sm_120", verify=False)
    assert all(not r.applied for r in rres.pass_results)

    # 2. Gate 1 Step A.6 independently refuses any length-shifted candidate on CALL/RET kernels
    seed_cubin, _ = bridge.asm_standalone(call_sass, arch="sm_120")
    funnel = CertificationFunnel(bridge, seed_cubin, call_sass, "call_pc_guard", "sm_120")
    shifted_sass = call_sass.replace(
        "    [B------:R-:W0:Y:S02] LDCU.64 UR4, c[0x0][0x358] ;",
        "    [B------:R-:W-:Y:S01] NOP ;\n    [B------:R-:W0:Y:S02] LDCU.64 UR4, c[0x0][0x358] ;",
    )
    g1 = funnel.gate1_legality(shifted_sass, cand_cubin=None)
    assert not g1.ok
    assert g1.metrics.get("pc_sensitive_offset_shift") is True


def test_opaque_raw_allows_surgical_barrier_invariant_rewrites_and_rejects_hazards() -> None:
    """Fix 1: _verify_opaque_raw_barrier_invariance unblocks barrier-invariant in-place surgical
    rewrites disjoint from __raw__ while still rejecting barrier changes, reordering, __raw__
    mutation, count shifts, and pre-__raw__ edits/stall drops.
    """
    from sasskit.certify.funnel import _verify_opaque_raw_barrier_invariance

    bridge = _require_cubit_v2()
    bridge.select_table("sm_103a")

    seed_sass = """.entry raw_surgical_b300
    .reg R0-R15
    .regcount 32
    [B------:R-:W3:Y:S02] S2R R0, SR_TID.X ;
    __raw__0x000fe200000000000000000000007fff ;
L_body:
    [B------:R-:W-:Y:S01] NOP ;
    [B------:R-:W-:Y:S01] UMOV UR16, 0x0 ;
    [B------:R-:W-:Y:S02] UMOV UR17, 0x10000000 ;
    [B------:R2:W-:Y:S01] UTMALDG.4D [UR32], [UR14], desc[UR16] ;
    [B---3--:R-:W-:Y:S02] FFMA R4, R0, R1, R4 ;
    [B------:R-:W-:Y:S02] FFMA R5, R0, R2, R5 ;
    [B------:R-:W-:Y:S06] NOP ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    seed_cubin, _ = bridge.asm_standalone(seed_sass, arch="sm_103a")
    seed_frozen = bridge.disassemble_frozen(seed_cubin, kernel="raw_surgical_b300", arch="sm_103a")[
        "raw_surgical_b300"
    ]
    assert "__raw__0x000fe200000000000000000000007fff" in seed_frozen
    funnel = CertificationFunnel(bridge, seed_cubin, seed_frozen, "raw_surgical_b300", "sm_103a")

    # 1. ALLOWED: in-place UMOV L2 policy rewrite (disjoint from __raw__, 0 barrier/count change)
    umov_sass = seed_frozen.replace("UMOV UR17, 0x10000000 ;", "UMOV UR17, 0x12f00000 ;")
    assert umov_sass != seed_frozen
    ok, reason, diffs = _verify_opaque_raw_barrier_invariance(
        seed_frozen, umov_sass, kernel_name="raw_surgical_b300", arch="sm_103a"
    )
    assert ok is True and reason == "ok" and diffs == []
    cert_u, cub_u = funnel.evaluate_cpu_gates(umov_sass, standalone=True, max_regression_pct=15.0)
    assert cert_u.accepted is True, [g.detail for g in cert_u.gates]
    assert cub_u is not None

    # 2. ALLOWED: yield polarization outside pre-__raw__ window (Y=1 -> Y=0 on S02 FFMA)
    yield_sass = seed_frozen.replace(
        "[B------:R-:W-:Y:S02] FFMA R5, R0, R2, R5 ;",
        "[B------:R-:W-:-:S02] FFMA R5, R0, R2, R5 ;",
    )
    assert yield_sass != seed_frozen
    cert_y, cub_y = funnel.evaluate_cpu_gates(yield_sass, standalone=True, max_regression_pct=15.0)
    assert cert_y.accepted is True, [g.detail for g in cert_y.gates]
    assert cub_y is not None

    # 3. ALLOWED: in-place NOP scavenging (NOP -> UMOV UR6, URZ) outside pre-__raw__ window
    scav_sass = seed_frozen.replace(
        "L_20:  [B------:R-:W-:Y:S01] NOP ;",
        "L_20:  [B------:R-:W-:Y:S01] UMOV UR6, URZ ;",
    )
    if scav_sass == seed_frozen:
        scav_sass = seed_frozen.replace("] NOP ;", "] UMOV UR6, URZ ;", 1)
    ok_s, reason_s, _ = _verify_opaque_raw_barrier_invariance(
        seed_frozen, scav_sass, kernel_name="raw_surgical_b300", arch="sm_103a"
    )
    assert ok_s is True and reason_s == "ok"

    # 4. REJECTED: reordering two instructions OUTSIDE pre-__raw__ window (even with same barriers!)
    reordered = seed_frozen.replace(
        "[B---3--:R-:W-:Y:S02] FFMA R4, R0, R1, R4 ;\n    [B------:R-:W-:Y:S02] FFMA R5, R0, R2, R5 ;",
        "[B---3--:R-:W-:Y:S02] FFMA R5, R0, R2, R5 ;\n    [B------:R-:W-:Y:S02] FFMA R4, R0, R1, R4 ;",
    )
    assert reordered != seed_frozen
    ok_r, reason_r, _ = _verify_opaque_raw_barrier_invariance(
        seed_frozen, reordered, kernel_name="raw_surgical_b300", arch="sm_103a"
    )
    assert ok_r is False and reason_r == "insn_reordered_or_modified"

    # 5. REJECTED: barrier change anywhere in kernel
    bad_bar = seed_frozen.replace("[B------:R-:W3:Y:S02]", "[B------:R-:W0:Y:S02]").replace(
        "[B---3--:R-:W-:Y:S02]", "[B0-----:R-:W-:Y:S02]"
    )
    ok_b, reason_b, _ = _verify_opaque_raw_barrier_invariance(
        seed_frozen, bad_bar, kernel_name="raw_surgical_b300", arch="sm_103a"
    )
    assert ok_b is False and reason_b == "barrier_changed"

    # 6. REJECTED: pre-__raw__ stall lowering
    bad_stall = seed_frozen.replace("[B------:R-:W3:Y:S02] S2R", "[B------:R-:W3:Y:S01] S2R")
    ok_st, reason_st, _ = _verify_opaque_raw_barrier_invariance(
        seed_frozen, bad_stall, kernel_name="raw_surgical_b300", arch="sm_103a"
    )
    assert ok_st is False and reason_st == "stall_lowered_before_opaque_raw"

    # 7. REJECTED: modifying the __raw__ word itself
    bad_raw = seed_frozen.replace(
        "__raw__0x000fe200000000000000000000007fff",
        "__raw__0x000fe200000000000000000000007ffe",
    )
    ok_rw, reason_rw, _ = _verify_opaque_raw_barrier_invariance(
        seed_frozen, bad_raw, kernel_name="raw_surgical_b300", arch="sm_103a"
    )
    assert ok_rw is False and reason_rw == "opaque_raw_modified"


def test_sm103a_keep_barriers_portfolio_and_warp_spec_routing() -> None:
    """Fix 2: _sm103a_portfolio exposes keep_barriers=True arms and routes warp-spec kernels safely."""
    from sasskit.tune.portfolio import is_sm103a_warp_specialized

    p103 = build_portfolio("sm_103a")
    by_name = {e.name: e for e in p103}
    for req_arm in (
        "sm103a_keep_sb_mode_a",
        "sm103a_keep_sb_lower",
        "sm103a_keep_sb_yield_tight",
        "sm103a_keep_sb_no_lower",
        "sm103a_keep_sb_yh_1n_nodiv",
        "sm103a_keep_sb_pace_tensor",
    ):
        assert req_arm in by_name, f"Missing keep_barriers arm {req_arm}"
        cfg = by_name[req_arm].config
        assert cfg.get("keep_barriers") is True
        assert not ("tensor_yield" in cfg and "flag_rule" in cfg)
        assert not ("yield_hold" in cfg and "flag_rule" in cfg)

    # Warp-spec detector checks
    for token in ("SYNCS.ARRIVE", "UTCHMMA", "UTCQMMA", "USETMAXREG", "LDTM.32x32b", "STTM", "__raw__0x0"):
        assert is_sm103a_warp_specialized(f"[B------:R-:W-:Y:S01] {token} ;") is True
    assert is_sm103a_warp_specialized("[B------:R-:W-:Y:S05] IADD3 R1, PT, PT, R0, 0x1, RZ ;") is False

    # Live cubit verification: warp-spec sm_103a kernel routes exclusively to keep_barriers=True arms
    # and preserves every [B:R:W] barrier bit verbatim!
    bridge = _require_cubit_v2()
    bridge.select_table("sm_103a")
    ws_sass = """.entry ws_sm103a_keep_sb
    .reg R0-R15
    .regcount 32
    [B------:R-:W1:Y:S05] USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0x20 ;
    [B-1----:R-:W3:Y:S02] S2R R0, SR_TID.X ;
    [B---3--:R-:W-:Y:S10] IADD3 R4, PT, PT, R0, 0x1, RZ ;
    [B------:R-:W-:Y:S10] IADD3 R5, PT, PT, R4, 0x2, RZ ;
    [B------:R-:W-:-:S05] EXIT ;
.endentry
"""
    seed_cubin, _ = bridge.asm_standalone(ws_sass, arch="sm_103a")
    seed_frozen = bridge.disassemble_frozen(seed_cubin, kernel="ws_sm103a_keep_sb", arch="sm_103a")[
        "ws_sm103a_keep_sb"
    ]
    funnel = CertificationFunnel(bridge, seed_cubin, seed_frozen, "ws_sm103a_keep_sb", "sm_103a")
    cands = run_portfolio_search(
        funnel,
        seed_frozen,
        "sm_103a",
        max_workers=2,
        top_k=8,
        standalone=True,
        max_regression_pct=15.0,
    )
    assert len(cands) >= 1
    assert all(c.entry.config.get("keep_barriers") is True for c in cands)
    # Original W3 / B3 barrier assignment MUST be preserved verbatim across all passing candidates
    for c in cands:
        frz = c.frozen_sass or ""
        assert ":W3:" in frz and "[B---3--:" in frz, f"Barrier mutated in {c.entry.name}:\n{frz}"


def test_bench_local_cooldown_ms_and_env_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 4: AB/BA executors support cooldown_ms and SASSKIT_BENCH_COOLDOWN_MS env fallback."""
    from sasskit.certify.bench_local import (
        DualProcessSoBenchExecutor,
        PersistentSubprocessBenchExecutor,
    )

    monkeypatch.delenv("SASSKIT_BENCH_COOLDOWN_MS", raising=False)
    sleep_calls: list[float] = []
    monkeypatch.setattr("sasskit.certify.bench_local._sleep_cooldown", lambda ms: sleep_calls.append(float(ms)))

    bench_script = tmp_path / "fast_bench.py"
    bench_script.write_text(
        "import json, sys\n"
        "tag = 'A' if sys.argv[1].endswith('seed.cubin') else 'B'\n"
        "print(json.dumps({'elapsed_us': 100.0 if tag == 'A' else 80.0, 'output_sha256': 'd' * 64}))\n",
        encoding="utf-8",
    )

    # 1. Default cooldown_ms=0.0 -> zero sleeps
    ex0 = SubprocessBenchExecutor([sys.executable, str(bench_script), "{cubin}"], device=None)
    assert ex0.cooldown_ms == 0.0
    res0 = ex0.run_abba(b"S", b"C", "k", reps=4, min_wins=3, determinism_runs=1)
    assert res0.accepted is True
    assert sleep_calls == []

    # 2. Explicit cooldown_ms=15.0 -> sleeps reps-1 == 3 times between timed reps
    ex15 = SubprocessBenchExecutor(
        [sys.executable, str(bench_script), "{cubin}"], device=None, cooldown_ms=15.0
    )
    assert ex15.cooldown_ms == 15.0
    res15 = ex15.run_abba(b"S", b"C", "k", reps=4, min_wins=3, determinism_runs=1)
    assert res15.accepted is True
    assert sleep_calls == [15.0, 15.0, 15.0]

    # 3. PersistentSubprocessBenchExecutor + SASSKIT_BENCH_COOLDOWN_MS env fallback
    sleep_calls.clear()
    monkeypatch.setenv("SASSKIT_BENCH_COOLDOWN_MS", "25")
    daemon_script = tmp_path / "cool_daemon.py"
    daemon_script.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    if req.get('op') == 'quit':\n"
        "        print(json.dumps({'ok': True}), flush=True)\n"
        "        break\n"
        "    us = 100.0 if req['cubin'].endswith('seed.cubin') else 80.0\n"
        "    print(json.dumps({'elapsed_us': us, 'output_sha256': 'e' * 64}), flush=True)\n",
        encoding="utf-8",
    )
    with PersistentSubprocessBenchExecutor([sys.executable, str(daemon_script)], device=None) as pex:
        assert pex.cooldown_ms == 25.0
        pres = pex.run_abba(b"S", b"C", "k", reps=4, min_wins=3, determinism_runs=1)
        assert pres.accepted is True
    assert sleep_calls == [25.0, 25.0, 25.0]

    # 4. CudaDriverBenchExecutor & DualProcessSoBenchExecutor accept cooldown_ms / env fallback
    cex_env = CudaDriverBenchExecutor(device=0)
    assert cex_env.cooldown_ms == 25.0
    cex_explicit = CudaDriverBenchExecutor(device=0, cooldown_ms=40.0)
    assert cex_explicit.cooldown_ms == 40.0
    assert "cooldown_ms" in DualProcessSoBenchExecutor.__init__.__code__.co_varnames

