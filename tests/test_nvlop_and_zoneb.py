"""Live end-to-end tests for T14 (`.nvlop` factory + `nvl-verify`) and T15 (`Zone B` AB/BA executor)."""

from __future__ import annotations

import hashlib
import json
import socket
import struct
import threading
from pathlib import Path
from typing import Any

import pytest

from sasskit.backend.cubit_bridge import CubitBridge
from sasskit.backend.nvl_bridge import (
    FLIGHT_RECORDER_ENTRY_BYTES,
    FLIGHT_RECORDER_STRUCT,
    NVL_FE_CANARY_OK,
    NVL_FE_PREEMPT_TRAIN,
    NVL_FE_RCU_SWAP,
    NVL_FE_TILE_DONE,
    NVL_FE_WAVE_START,
    FlightRecorderEntry,
    NvlTraydClient,
    NvlVerifyDaemon,
    NvlVerifyError,
    default_verify_tables,
    encode_ipc_frame,
    find_nvl_verify_bin,
    read_flight_recorder,
    recv_ipc_frame,
)
from sasskit.certify.bench_local import BenchExecutor
from sasskit.certify.bench_zoneb import ZoneBBenchExecutor
from sasskit.ir.model import ControlWord
from sasskit.nvlop import (
    ConstBankViolationError,
    NvlopBuildConfig,
    NvlopFixer,
    build_tasklet_sass,
    pack_ctrl_hi,
    pack_word_u64,
    sign_and_certify_nvlop,
    unpack_ctrl_hi,
    unpack_word_u64,
    verify_nvlop_package,
)

# ---------------------------------------------------------------------------
# Threaded Mock AF_UNIX `nvl-trayd` Server (Exact `<IB` 5-Byte Wire Framing)
# ---------------------------------------------------------------------------


class MockNvlTraydServer:
    """In-process AF_UNIX `nvl-trayd` server speaking exact `<IB` + JSON IPC frames."""

    def __init__(
        self,
        socket_path: Path,
        *,
        mode: str = "pass",
        seed_us: float = 120.0,
        cand_us: float = 95.0,
        baseline_itl_ms: float = 10.0,
        cand_itl_ms: float = 10.4,
        itl_budget_ms: float = 15.0,
        async_polls_before_done: int = 1,
    ) -> None:
        self.socket_path = socket_path
        self.mode = mode  # "pass" | "xid31_rc70" | "xid31_rc700" | "xid31_reason" | "timeout"
        self.seed_us = seed_us
        self.cand_us = cand_us
        self.baseline_itl_ms = baseline_itl_ms
        self.cand_itl_ms = cand_itl_ms
        self.itl_budget_ms = itl_budget_ms
        self.async_polls_before_done = async_polls_before_done

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None

        self._next_job_id = 1
        self._jobs: dict[int, dict[str, Any]] = {}
        self._polls_seen: dict[int, int] = {}
        self._current_itl_ms = baseline_itl_ms

        self.spawn_requests: list[dict[str, Any]] = []
        self.verify_package_requests: list[dict[str, Any]] = []
        self.status_calls = 0

    def __enter__(self) -> MockNvlTraydServer:
        if self.socket_path.exists():
            self.socket_path.unlink()
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.bind(str(self.socket_path))
        self._sock.listen(32)
        self._sock.settimeout(0.1)
        self._thread = threading.Thread(target=self._serve_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        if self.socket_path.exists():
            try:
                self.socket_path.unlink()
            except OSError:
                pass

    def _serve_loop(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(5.0)
                try:
                    req = recv_ipc_frame(conn)
                    resp = self._handle(req)
                    conn.sendall(encode_ipc_frame(resp, fd_flag=0))
                except Exception as exc:
                    err = {"status": "error", "code": "MOCK_ERR", "message": str(exc)}
                    try:
                        conn.sendall(encode_ipc_frame(err, fd_flag=0))
                    except OSError:
                        pass

    def _handle(self, req: dict[str, Any]) -> dict[str, Any]:
        op = req.get("op")
        if op == "ping":
            return {"status": "pong", "unix_ms": 1765555555000}

        if op == "status":
            with self._lock:
                self.status_calls += 1
                cur_itl = self._current_itl_ms
                budget = self.itl_budget_ms
            return {
                "status": "status",
                "version": "0.1.0-mock",
                "hal_backend": "mock",
                "uptime_sec": 42.0,
                "verifier_loaded": True,
                "berth": {
                    "last_p99_itl_ms": cur_itl,
                    "itl_budget_ms": budget,
                    "be_feed_delay_us": 0,
                    "consecutive_violations": 0,
                    "auto_yields_triggered": 0,
                    "samples_received": self.status_calls,
                },
                "berth_per_gpu": {
                    "0": {
                        "last_p99_itl_ms": cur_itl,
                        "itl_budget_ms": budget,
                        "be_feed_delay_us": 0,
                        "consecutive_violations": 0,
                        "auto_yields_triggered": 0,
                        "samples_received": self.status_calls,
                    }
                },
                "qos_gpus": [
                    {
                        "device_id": 0,
                        "total_sms": 148,
                        "allocated_sms": 148,
                        "free_sms": 0,
                        "mode": "micro_coexec",
                        "p0_active": True,
                        "predicted_p0_slowdown_pct": max(
                            0.0, (cur_itl - self.baseline_itl_ms) / max(self.baseline_itl_ms, 1e-6) * 100.0
                        ),
                    }
                ],
            }

        if op == "verify_package":
            with self._lock:
                self.verify_package_requests.append(dict(req))
            rep = verify_nvlop_package(
                req["path"],
                trusted_pubkey_hex=req.get("trusted_pubkey_hex"),
            )
            return {"status": "verify_result", "verdict": rep}

        if op == "job_spawn":
            with self._lock:
                self.spawn_requests.append(dict(req))
                jid = self._next_job_id
                self._next_job_id += 1

                env_map = {k: v for k, v in req.get("env", [])}
                role = env_map.get("NVL_BENCH_ROLE", "seed")
                mode = self.mode
                if role == "cand":
                    self._current_itl_ms = self.cand_itl_ms
                else:
                    self._current_itl_ms = self.baseline_itl_ms

                stdout_path = req.get("stdout_path")
                out_sha = hashlib.sha256(b"deterministic-kernel-output-v1").hexdigest()

                final_state = "exited_clean"
                final_exit_code = 0
                final_reason = "clean"
                stdout_txt = ""
                stderr_txt = ""

                if role == "cand" and mode == "xid31_rc70":
                    final_state = "crashed"
                    final_exit_code = 70
                    final_reason = "nonzero_exit"
                    stderr_txt = "GPU fault in Zone B worker"
                elif role == "cand" and mode == "xid31_rc700":
                    final_state = "crashed"
                    final_exit_code = 700
                    final_reason = "nonzero_exit"
                    stderr_txt = "CUDA_ERROR_ILLEGAL_ADDRESS (rc=700)"
                elif role == "cand" and mode == "xid31_reason":
                    final_state = "crashed"
                    final_exit_code = 1
                    final_reason = "xid31"
                    stderr_txt = "Xid 31 MMU Fault isolated in Zone B"
                elif role == "cand" and mode == "timeout":
                    final_state = "killed_hard"
                    final_exit_code = 124
                    final_reason = "timeout"
                    stderr_txt = "max_runtime_sec exceeded"
                else:
                    elapsed = self.seed_us if role == "seed" else self.cand_us
                    # Add tiny deterministic jitter across reps so median stays exact
                    jitter = ((jid % 3) - 1) * 0.25
                    stdout_txt = json.dumps({
                        "elapsed_us": round(elapsed + jitter, 3),
                        "output_sha256": out_sha,
                    }) + "\n"

                if stdout_path and stdout_txt:
                    Path(stdout_path).write_text(stdout_txt, encoding="utf-8")

                job_record = {
                    "job_id": jid,
                    "name": req["name"],
                    "zone": req["zone"],
                    "priority": req["priority"],
                    "tenant_id": req["tenant_id"],
                    "device_id": req["device_id"],
                    "sm_budget": req["sm_budget"],
                    "spatial_mode": req["spatial_mode"],
                    "stdout_path": stdout_path,
                    "state": "running" if self.async_polls_before_done > 0 else final_state,
                    "exit_code": None if self.async_polls_before_done > 0 else final_exit_code,
                    "exit_reason": None if self.async_polls_before_done > 0 else final_reason,
                    "_final_state": final_state,
                    "_final_exit_code": final_exit_code,
                    "_final_reason": final_reason,
                    "_stdout": stdout_txt,
                    "_stderr": stderr_txt,
                }
                self._jobs[jid] = job_record
                self._polls_seen[jid] = 0

                public_job = {k: v for k, v in job_record.items() if not k.startswith("_")}
            return {
                "status": "job_spawned",
                "job": public_job,
                "prealloc_slab": None,
                "auto_preempted_jobs": [],
                "predicted_p0_slowdown_pct": 0.0,
            }

        if op == "job_get":
            jid = int(req["job_id"])
            with self._lock:
                rec = self._jobs[jid]
                self._polls_seen[jid] += 1
                if self._polls_seen[jid] >= self.async_polls_before_done:
                    rec["state"] = rec["_final_state"]
                    rec["exit_code"] = rec["_final_exit_code"]
                    rec["exit_reason"] = rec["_final_reason"]
                public_job = {k: v for k, v in rec.items() if not k.startswith("_")}
            return {"status": "job_info", **public_job}

        if op == "job_logs":
            jid = int(req["job_id"])
            is_err = bool(req.get("stderr", False))
            with self._lock:
                rec = self._jobs[jid]
                content = rec["_stderr"] if is_err else rec["_stdout"]
                state = rec["state"]
                exit_code = rec["exit_code"]
            return {
                "status": "job_logs",
                "job_id": jid,
                "path": rec.get("stdout_path"),
                "content": content,
                "state": state,
                "exit_code": exit_code,
            }

        if op == "job_cancel":
            jid = int(req["job_id"])
            with self._lock:
                rec = self._jobs[jid]
                rec["state"] = "killed_hard"
                rec["exit_code"] = 137
                rec["exit_reason"] = "killed"
                public_job = {k: v for k, v in rec.items() if not k.startswith("_")}
            return {"status": "job_info", **public_job}

        return {"status": "error", "code": "UNKNOWN_OP", "message": f"Unknown op: {op}"}


# ---------------------------------------------------------------------------
# 1. LIVE END-TO-END `nvl-verify` Tests (T14: Builder, Fixer, Signing, Canary)
# ---------------------------------------------------------------------------


def _require_nvl_verify(*, require_cubit: bool = False) -> Path:
    try:
        exe = find_nvl_verify_bin()
        default_verify_tables()
    except NvlVerifyError as exc:
        pytest.skip(f"Requires live `nvl-verify` binary and tables: {exc}")
    if require_cubit and not CubitBridge().has_v2_api:
        pytest.skip("Requires live `cubit` PyO3 v2 wheel")
    return exe


def test_nvl_verify_binary_exists_and_daemon_starts() -> None:
    exe = _require_nvl_verify()
    assert exe.is_file()
    with NvlVerifyDaemon() as daemon:
        assert daemon.is_running
        assert daemon.load_ms is not None and daemon.load_ms >= 0.0
    assert not daemon.is_running


def test_live_e2e_3_violations_rejected_then_repaired_to_v1_v6_pass() -> None:
    """LIVE E2E against real `nvl-verify`:
    1. Build real sm_103a tasklet (lowering EXIT -> RET.ABS.NODEC, stripping trailing NOPs).
    2. Inject 3 real violations:
       - V3_RET_WAIT_MASK (wait_mask=0x00 on RET)
       - V4_OPEX_STALL_YIELD (S13:Y on IADD3)
       - V4_GUARDED_ATOMIC_FLOOR (S12 before guarded @P0 ATOMS)
    3. Confirm NvlVerifyDaemon REJECTS with all 3 rules.
    4. Run NvlopFixer -> confirm repaired bytes PASS nvl-verify V1-V6 (ok=True, 0 errors)!
    """
    _require_nvl_verify(require_cubit=True)
    src_sass = (
        ".entry tasklet_3viol\n"
        "    .reg R0-R31\n"
        "    [B------:R-:W-:-:S05] IADD3 R8, PT, PT, R4, R5, RZ ;\n"
        "    [B------:R-:W-:-:S13] ISETP.LT.U32.AND P0, PT, R8, R5, PT ;\n"
        "    [B------:R-:W-:-:S04] @P0 ATOMS.ADD RZ, [R6], R7 ;\n"
        "    [B------:R-:W-:-:S05] EXIT ;\n"
        "    [B------:R-:W-:-:S01] NOP ;\n"
        "    [B------:R-:W-:-:S01] NOP ;\n"
        ".endentry\n"
    )
    cfg = NvlopBuildConfig(
        name="tasklet_3viol",
        version="1.0.0",
        arch="sm_103a",
        max_regs=128,
        max_uregs=255,
        ret_mode="abs",
    )
    built = build_tasklet_sass(src_sass, cfg)
    assert built.lowered_exits == 1
    assert built.stripped_trailing_nops == 2
    assert built.n_insns == 4
    assert built.code_bytes == 64

    with NvlVerifyDaemon() as daemon:
        # Clean built tasklet passes V1-V6 right away
        clean_v = daemon.verify_bytes(built.raw_sass, max_regs=128, ret_mode="abs")
        assert clean_v["ok"] is True, f"Clean build should pass, got {clean_v}"
        assert clean_v["error_count"] == 0
        assert clean_v["has_ret"] is True

        # Now intentionally inject ALL 3 violations into the 128-bit binary words:
        corrupted = bytearray(built.raw_sass)

        # Violation 1: V4_OPEX_STALL_YIELD on insn 0 (IADD3 -> S13:Y)
        lo0, hi0 = unpack_word_u64(corrupted, 0)
        hi0 = pack_ctrl_hi(hi0, ControlWord(wait_mask=0, stall=13, yield_flag=True))
        pack_word_u64(corrupted, 0, lo0, hi0)

        # Violation 2: V4_GUARDED_ATOMIC_FLOOR on insn 1 (ISETP -> S12:- before @P0 ATOMS)
        lo1, hi1 = unpack_word_u64(corrupted, 1)
        hi1 = pack_ctrl_hi(hi1, ControlWord(wait_mask=0, stall=12, yield_flag=False))
        pack_word_u64(corrupted, 1, lo1, hi1)

        # Violation 3: V3_RET_WAIT_MASK on insn 3 (RET.ABS.NODEC -> wait_mask=0x00)
        lo3, hi3 = unpack_word_u64(corrupted, 3)
        hi3 = pack_ctrl_hi(hi3, ControlWord(wait_mask=0x00, stall=5, yield_flag=False))
        pack_word_u64(corrupted, 3, lo3, hi3)

        bad_v = daemon.verify_bytes(bytes(corrupted), max_regs=128, ret_mode="abs")
        assert bad_v["ok"] is False
        bad_rules = {e["rule"] for e in bad_v["errors"]}
        assert {
            "V3_RET_WAIT_MASK",
            "V4_OPEX_STALL_YIELD",
            "V4_GUARDED_ATOMIC_FLOOR",
        }.issubset(bad_rules), f"Expected all 3 rules in {bad_v['errors']}"

        # Run NvlopFixer iterative repair loop
        fixer = NvlopFixer(daemon=daemon, max_rounds=5)
        fix_res = fixer.fix(bytes(corrupted), max_regs=128, ret_mode="abs")
        assert fix_res.ok is True, f"NvlopFixer failed: {fix_res.detail} / {fix_res.final_verdict}"
        assert fix_res.aborted_fail_closed is False
        assert fix_res.rounds >= 1
        assert fix_res.final_verdict["ok"] is True
        assert fix_res.final_verdict["error_count"] == 0

        repaired_rules_fixed = {s.rule for s in fix_res.steps}
        assert "V3_RET_WAIT_MASK" in repaired_rules_fixed
        assert "V4_OPEX_STALL_YIELD" in repaired_rules_fixed
        assert "V4_GUARDED_ATOMIC_FLOOR" in repaired_rules_fixed

        # Independent direct verification against live nvl-verify daemon
        final_check = daemon.verify_bytes(fix_res.raw_sass, max_regs=128, ret_mode="abs")
        assert final_check["ok"] is True
        assert final_check["error_count"] == 0
        assert final_check["has_ret"] is True

        # Verify bit-level invariants of repaired words
        c0 = unpack_ctrl_hi(unpack_word_u64(fix_res.raw_sass, 0)[1])
        c1 = unpack_ctrl_hi(unpack_word_u64(fix_res.raw_sass, 1)[1])
        c3 = unpack_ctrl_hi(unpack_word_u64(fix_res.raw_sass, 3)[1])
        assert c0.yield_flag is False and c0.stall == 13
        assert c1.stall == 13 and c1.yield_flag is False
        assert c3.wait_mask == 0x3F


def test_live_sign_certify_ed25519_and_tamper_fails_closed(tmp_path: Path) -> None:
    """Sign real verified sm_103a tasklet with fresh Ed25519 key, verify with --trusted-pubkey,
    run 3x Shadow Canary + mock trayd VerifyPackage, and confirm 1-byte sass_hex tamper fails closed!
    """
    _require_nvl_verify(require_cubit=True)
    src_sass = (
        ".entry tasklet_sign_test\n"
        "    .reg R0-R31\n"
        "    [B------:R-:W-:-:S13] ISETP.LT.U32.AND P0, PT, R4, R5, PT ;\n"
        "    [B------:R-:W-:-:S04] @P0 ATOMS.ADD RZ, [R6], R7 ;\n"
        "    [B------:R-:W-:-:S05] EXIT ;\n"
        ".endentry\n"
    )
    cfg = NvlopBuildConfig(name="op_tcgen05_gemm_v1", arch="sm_103a", max_regs=128, ret_mode="abs")
    built = build_tasklet_sass(src_sass, cfg)

    nvlop_path = tmp_path / "op_tcgen05_gemm_v1.nvlop"
    sock_path = tmp_path / "trayd.sock"

    canary_calls: list[int] = []

    def shadow_canary(raw_sass: bytes, run_idx: int) -> bytes:
        canary_calls.append(run_idx)
        return hashlib.sha256(b"sm0-tile-output:" + raw_sass).digest()

    with MockNvlTraydServer(sock_path) as srv:
        client = NvlTraydClient(sock_path)
        verdict = sign_and_certify_nvlop(
            built.raw_sass,
            nvlop_path,
            name="op_tcgen05_gemm_v1",
            arch="sm_103a",
            max_regs=128,
            ret_mode="abs",
            trayd_client=client,
            canary_runner=shadow_canary,
            canary_runs=3,
        )
        assert verdict.ok is True, verdict.detail
        assert verdict.verify_pkg_ok is True
        assert verdict.trayd_verify_ok is True
        assert verdict.canary_ok is True
        assert verdict.canary_runs == 3
        assert len(set(verdict.canary_sha256_digests)) == 1
        assert canary_calls == [0, 1, 2]
        assert len(srv.verify_package_requests) == 1

    # Direct --verify-pkg with pinned --trusted-pubkey passes
    pinned_rep = verify_nvlop_package(nvlop_path, trusted_pubkey_hex=verdict.pubkey_hex)
    assert pinned_rep["ok"] is True
    assert pinned_rep["signature_valid"] is True
    assert pinned_rep["pubkey_trusted"] is True
    assert pinned_rep["sha256_valid"] is True
    assert pinned_rep["verifier"]["ok"] is True

    # Wrong trusted pubkey MUST fail closed!
    wrong_pk_rep = verify_nvlop_package(nvlop_path, trusted_pubkey_hex="00" * 32)
    assert wrong_pk_rep["ok"] is False
    assert wrong_pk_rep["pubkey_trusted"] is False

    # Tampering 1 byte of sass_hex MUST fail closed!
    pkg = json.loads(nvlop_path.read_text(encoding="utf-8"))
    orig_bytes = bytearray.fromhex(pkg["sass_hex"])
    orig_bytes[0] ^= 0x01  # flip 1 bit in byte 0
    pkg["sass_hex"] = orig_bytes.hex()
    tampered_path = tmp_path / "tampered.nvlop"
    tampered_path.write_text(json.dumps(pkg, indent=2), encoding="utf-8")

    tampered_rep = verify_nvlop_package(tampered_path, trusted_pubkey_hex=verdict.pubkey_hex)
    assert tampered_rep["ok"] is False
    assert tampered_rep["signature_valid"] is True
    assert tampered_rep["sha256_valid"] is False

    # Non-deterministic 1-SM Shadow Canary MUST fail closed!
    def flaky_canary(_raw_sass: bytes, run_idx: int) -> bytes:
        return f"drift-run-{run_idx}".encode("utf-8")

    flaky_verdict = sign_and_certify_nvlop(
        built.raw_sass,
        tmp_path / "flaky.nvlop",
        name="flaky_op",
        max_regs=128,
        canary_runner=flaky_canary,
        canary_runs=3,
    )
    assert flaky_verdict.ok is False
    assert flaky_verdict.verify_pkg_ok is True
    assert flaky_verdict.canary_ok is False


def test_live_v6_tma_sfi_raw_global_store_fails_closed_without_deleting_stg() -> None:
    """Confirm `V6_TMA_SFI_RAW_GLOBAL_STORE` (`STG`) fails closed in NvlopFixer
    and NEVER silently deletes the `STG` instruction!
    """
    _require_nvl_verify(require_cubit=True)
    src_sass = (
        ".entry tasklet_stg_sfi\n"
        "    .reg R0-R31\n"
        "    [B------:R-:W-:-:S05] IADD3 R8, PT, PT, R4, 0x1, RZ ;\n"
        "    [B------:R-:W-:-:S05] STG.E [R4.64], R8 ;\n"
        "    [B------:R-:W-:-:S05] EXIT ;\n"
        ".endentry\n"
    )
    cfg = NvlopBuildConfig(
        name="tasklet_stg_sfi",
        arch="sm_103a",
        max_regs=128,
        ret_mode="abs",
        strict_tma_sfi=True,
    )
    built = build_tasklet_sass(src_sass, cfg)
    assert built.n_insns == 3

    with NvlVerifyDaemon() as daemon:
        fixer = NvlopFixer(daemon=daemon, max_rounds=5)
        res = fixer.fix(built.raw_sass, max_regs=128, ret_mode="abs", strict_tma_sfi=True)

        assert res.ok is False
        assert res.aborted_fail_closed is True
        # MUST NOT silently delete or mutate STG!
        assert res.raw_sass == built.raw_sass
        assert len(res.raw_sass) == built.code_bytes
        assert len(res.steps) == 0

        fc_rules = {f["rule"] for f in res.fail_closed_findings}
        assert "V6_TMA_SFI_RAW_GLOBAL_STORE" in fc_rules
        stg_finding = next(
            f for f in res.fail_closed_findings if f["rule"] == "V6_TMA_SFI_RAW_GLOBAL_STORE"
        )
        assert stg_finding["pc"] == "0x10"
        assert stg_finding["insn_idx"] == 1


def test_live_v3_forbidden_op_and_v5_tmem_leak_fail_closed() -> None:
    """Confirm `V3_FORBIDDEN_OP` (`BPT.TRAP`) and `V5_TMEM_LEAK` (`UTCATOMSWS` without dealloc)
    both fail closed immediately in NvlopFixer without deleting semantic instructions!
    """
    _require_nvl_verify(require_cubit=True)
    trap_sass = (
        ".entry tasklet_trap\n"
        "    .reg R0-R15\n"
        "    [B------:R-:W-:-:S05] BPT.TRAP 0x1 ;\n"
        "    [B012345:R-:W-:-:S05] RET.ABS.NODEC R20 0x0 ;\n"
        ".endentry\n"
    )
    tmem_leak_sass = (
        ".entry tasklet_tmem_leak\n"
        "    .reg R0-R15\n"
        "    [B------:R-:W-:-:S05] UTCATOMSWS.FIND_AND_SET UP0, UR4, UR5 ;\n"
        "    [B012345:R-:W-:-:S05] RET.ABS.NODEC R20 0x0 ;\n"
        ".endentry\n"
    )
    built_trap = build_tasklet_sass(trap_sass, NvlopBuildConfig(name="tasklet_trap", max_regs=128))
    built_tmem = build_tasklet_sass(
        tmem_leak_sass, NvlopBuildConfig(name="tasklet_tmem_leak", max_regs=128)
    )

    with NvlVerifyDaemon() as daemon:
        fixer = NvlopFixer(daemon=daemon, max_rounds=5)

        res_trap = fixer.fix(built_trap.raw_sass, max_regs=128, ret_mode="abs")
        assert res_trap.ok is False
        assert res_trap.aborted_fail_closed is True
        assert res_trap.raw_sass == built_trap.raw_sass
        assert any(f["rule"] == "V3_FORBIDDEN_OP" and f["pc"] == "0x0" for f in res_trap.fail_closed_findings)

        res_tmem = fixer.fix(built_tmem.raw_sass, max_regs=128, ret_mode="abs")
        assert res_tmem.ok is False
        assert res_tmem.aborted_fail_closed is True
        assert res_tmem.raw_sass == built_tmem.raw_sass
        assert any(f["rule"] == "V5_TMEM_LEAK" for f in res_tmem.fail_closed_findings)


def test_live_fixer_repairs_silicon_stall_floor_and_guard_hold_yield() -> None:
    """Confirm NvlopFixer repairs `V4_SILICON_STALL_FLOOR` (IADD3->IMAD S02 < S05)
    and A88 intermediate guard-hold `Y=1` (`S06:Y + S07:-` before `@P0 ATOMS`) to PASS!
    """
    _require_nvl_verify(require_cubit=True)
    src_sass = (
        ".entry tasklet_floor_and_holdy\n"
        "    .reg R0-R31\n"
        "    [B------:R-:W-:-:S02] IADD3 R8, PT, PT, R4, R5, RZ ;\n"
        "    [B------:R-:W-:-:S05] IMAD R9, R8, 0x3, R5 ;\n"
        "    [B------:R-:W-:Y:S06] ISETP.LT.U32.AND P0, PT, R9, R5, PT ;\n"
        "    [B------:R-:W-:-:S07] NOP ;\n"
        "    [B------:R-:W-:-:S04] @P0 ATOMS.ADD RZ, [R6], R7 ;\n"
        "    [B012345:R-:W-:-:S05] RET.ABS.NODEC R20 0x0 ;\n"
        ".endentry\n"
    )
    built = build_tasklet_sass(
        src_sass, NvlopBuildConfig(name="tasklet_floor_and_holdy", max_regs=128)
    )

    with NvlVerifyDaemon() as daemon:
        bad = daemon.verify_bytes(built.raw_sass, max_regs=128, ret_mode="abs")
        assert bad["ok"] is False
        bad_rules = {e["rule"] for e in bad["errors"]}
        assert "V4_SILICON_STALL_FLOOR" in bad_rules
        assert "V4_GUARDED_ATOMIC_FLOOR" in bad_rules

        res = NvlopFixer(daemon=daemon, max_rounds=5).fix(
            built.raw_sass, max_regs=128, ret_mode="abs"
        )
        assert res.ok is True, res.detail
        assert res.final_verdict["ok"] is True
        assert res.final_verdict["error_count"] == 0
        c0 = unpack_ctrl_hi(unpack_word_u64(res.raw_sass, 0)[1])
        c2 = unpack_ctrl_hi(unpack_word_u64(res.raw_sass, 2)[1])
        assert c0.stall >= 5
        assert c2.yield_flag is False


def test_live_builder_cubin_input_rel_mode_and_const_bank_whitelist() -> None:
    """Verify `.cubin` symbol extraction via `cubit.disassemble_frozen`, `ret_mode='rel'`,
    and `V2_CONST_BANK_VIOLATION` whitelist enforcement in `build_tasklet_sass`.
    """
    _require_nvl_verify(require_cubit=True)
    bridge = CubitBridge()
    bridge.select_table("sm_103a")

    cubin_sass = (
        ".entry my_device_tasklet\n"
        "    .reg R0-R15\n"
        "    [B------:R-:W-:-:S05] IADD3 R8, PT, PT, R4, R5, RZ ;\n"
        "    [B------:R-:W-:-:S05] EXIT ;\n"
        ".endentry\n"
    )
    cubin_bytes, _ = bridge.asm_standalone(cubin_sass, arch="sm_103a")

    cfg_rel = NvlopBuildConfig(
        name="my_device_tasklet",
        arch="sm_103a",
        max_regs=128,
        ret_mode="rel",
        symbol="my_device_tasklet",
    )
    built_rel = build_tasklet_sass(cubin_bytes, cfg_rel, bridge=bridge)
    assert built_rel.lowered_exits == 1
    assert built_rel.n_insns == 2

    with NvlVerifyDaemon() as daemon:
        v = daemon.verify_bytes(built_rel.raw_sass, max_regs=128, ret_mode="rel")
        assert v["ok"] is True, v

    # Constant-bank whitelist: c[0x0][0x358] allowed; c[0x0][0x380] and c[0x2][0x0] rejected!
    bad_const_sass = (
        ".entry bad_const\n"
        "    .reg R0-R15\n"
        "    [B------:R-:W-:-:S05] LDC R4, c[0x0][0x380] ;\n"
        "    [B------:R-:W-:-:S05] EXIT ;\n"
        ".endentry\n"
    )
    with pytest.raises(ConstBankViolationError) as exc_info:
        build_tasklet_sass(bad_const_sass, NvlopBuildConfig(name="bad_const", arch="sm_103a"))
    assert len(exc_info.value.violations) == 1
    assert exc_info.value.violations[0]["operand"] == "c[0x0][0x380]"


def test_live_fixer_repairs_unbarriered_var_lat_and_v2_reg_envelope() -> None:
    """Confirm NvlopFixer repairs `V4_UNBARRIERED_VAR_LAT` via cubit rescheduling
    and `V2_REG_ENVELOPE` via `RegRescuePass` against live `nvl-verify`.
    """
    _require_nvl_verify(require_cubit=True)
    # 1. V4_UNBARRIERED_VAR_LAT: LDG without write barrier -> IADD3 consumer
    varlat_sass = (
        ".entry varlat_bug\n"
        "    .reg R0-R31\n"
        "    [B------:R-:W-:-:S04] LDG.E R8, [R4.64] ;\n"
        "    [B------:R-:W-:-:S04] IADD3 R9, PT, PT, R8, R5, RZ ;\n"
        "    [B012345:R-:W-:-:S05] RET.ABS.NODEC R20 0x0 ;\n"
        ".endentry\n"
    )
    built_vl = build_tasklet_sass(varlat_sass, NvlopBuildConfig(name="varlat_bug", max_regs=128))

    # 2. V2_REG_ENVELOPE: sparse R40 exceeding max_regs=32 (live peak is tiny -> RegRescuePass compacts!)
    regenv_sass = (
        ".entry regenv_bug\n"
        "    .reg R0-R47\n"
        "    [B------:R-:W-:-:S05] IADD3 R40, PT, PT, R4, R5, RZ ;\n"
        "    [B------:R-:W-:-:S05] IADD3 R6, PT, PT, R40, R5, RZ ;\n"
        "    [B012345:R-:W-:-:S05] RET.ABS.NODEC R20 0x0 ;\n"
        ".endentry\n"
    )
    built_re = build_tasklet_sass(regenv_sass, NvlopBuildConfig(name="regenv_bug", max_regs=48))

    with NvlVerifyDaemon() as daemon:
        fixer = NvlopFixer(daemon=daemon, max_rounds=5)

        # Verify varlat_bug initially fails with V4_UNBARRIERED_VAR_LAT, then passes after fix
        v_vl_bad = daemon.verify_bytes(built_vl.raw_sass, max_regs=128, ret_mode="abs")
        assert v_vl_bad["ok"] is False
        assert any(e["rule"] == "V4_UNBARRIERED_VAR_LAT" for e in v_vl_bad["errors"])

        res_vl = fixer.fix(built_vl.raw_sass, max_regs=128, ret_mode="abs")
        assert res_vl.ok is True, res_vl.detail
        assert res_vl.final_verdict["error_count"] == 0

        # Verify regenv_bug initially fails with V2_REG_ENVELOPE under max_regs=32, then passes!
        v_re_bad = daemon.verify_bytes(built_re.raw_sass, max_regs=32, ret_mode="abs")
        assert v_re_bad["ok"] is False
        assert any(e["rule"] == "V2_REG_ENVELOPE" for e in v_re_bad["errors"])

        res_re = fixer.fix(built_re.raw_sass, max_regs=32, ret_mode="abs")
        assert res_re.ok is True, res_re.detail
        assert res_re.final_verdict["error_count"] == 0
        assert res_re.final_verdict["max_reg_used"] < 32


# ---------------------------------------------------------------------------
# 2. Mock AF_UNIX `nvl-trayd` Tests for `ZoneBBenchExecutor` (T15)
# ---------------------------------------------------------------------------


def test_zoneb_executor_protocol_and_15_rep_abba_pass(tmp_path: Path) -> None:
    """Normal counter-ordered 15-rep AB/BA pass through AF_UNIX `<IB` IPC (15/15 wins -> accepted=True)."""
    sock = tmp_path / "trayd_pass.sock"
    with MockNvlTraydServer(sock, mode="pass", seed_us=120.0, cand_us=92.0) as srv:
        client = NvlTraydClient(sock)
        assert client.ping()["status"] == "pong"

        executor = ZoneBBenchExecutor(
            socket_path=sock,
            cmd_template=["./bench_kernel", "{cubin}", "--kernel", "{kernel}"],
            device=0,
            sm_slice=32,
            timeout_sec=15.0,
            poll_interval_sec=0.002,
        )
        assert isinstance(executor, BenchExecutor)
        assert issubclass(ZoneBBenchExecutor, BenchExecutor)

        res = executor.run_abba(
            b"SEED_CUBIN_BYTES",
            b"CAND_CUBIN_BYTES",
            "op_gemm",
            reps=15,
            min_wins=13,
            min_gain_pct=1.0,
            determinism_runs=3,
        )
        assert res.accepted is True, res.detail
        assert res.reps == 15
        assert res.wins == 15
        assert res.gain_pct > 20.0
        assert res.correctness is not None and res.correctness.ok is True
        assert res.correctness.deterministic_runs == 3

        # 1 seed warmup + 3 cand determinism + 15*2 AB/BA = 34 Zone B job spawns
        assert len(srv.spawn_requests) == 34
        for req in srv.spawn_requests:
            assert req["zone"] == "zone_b"
            assert req["priority"] == "p3_standalone_train"
            assert req["spatial_mode"] == "hard_isolated_greenctx"
            assert req["sm_budget"] == 32
            assert req["max_runtime_sec"] == 15

        # Verify strict counter-ordered A-B / B-A sequence in the 30 timed jobs (index 4..34)
        timed_roles = [
            dict(r["env"])["NVL_BENCH_ROLE"] for r in srv.spawn_requests[4:]
        ]
        for rep in range(15):
            pair_roles = (timed_roles[2 * rep], timed_roles[2 * rep + 1])
            expected = ("seed", "cand") if rep % 2 == 0 else ("cand", "seed")
            assert pair_roles == expected, f"Rep {rep} broke AB/BA ordering: {pair_roles}"


@pytest.mark.parametrize("fault_mode", ["xid31_rc70", "xid31_rc700", "xid31_reason"])
def test_zoneb_executor_isolates_xid31_without_crashing_campaign(
    tmp_path: Path, fault_mode: str
) -> None:
    """Simulated Zone B Xid 31 (`exit_code=70`, CUDA rc `700`, or `exit_reason='xid31'`)
    is cleanly rejected WITHOUT crashing the tuning campaign!
    """
    sock = tmp_path / f"trayd_{fault_mode}.sock"
    with MockNvlTraydServer(sock, mode=fault_mode, seed_us=100.0, cand_us=80.0) as srv:
        executor = ZoneBBenchExecutor(
            socket_path=sock,
            cmd_template=["./bench_kernel", "{cubin}"],
            sm_slice=24,
            timeout_sec=10.0,
            poll_interval_sec=0.002,
        )

        # Bad candidate triggers Xid 31 in Zone B -> cleanly rejected, NO exception!
        bad_res = executor.run_abba(
            b"SEED_CUBIN",
            b"BAD_XID31_CAND_CUBIN",
            "faulty_kernel",
            reps=15,
            determinism_runs=3,
        )
        assert bad_res.accepted is False
        assert bad_res.detail == "Zone B isolated Xid 31 fault — Zone A unaffected"

        # Tuning campaign continues smoothly on the next healthy candidate!
        srv.mode = "pass"
        good_res = executor.run_abba(
            b"SEED_CUBIN",
            b"GOOD_CAND_CUBIN",
            "healthy_kernel",
            reps=15,
            determinism_runs=3,
        )
        assert good_res.accepted is True
        assert good_res.wins == 15


def test_zoneb_executor_isolates_timeout_without_crashing(tmp_path: Path) -> None:
    """Simulated Zone B timeout is cleanly rejected without crashing."""
    sock = tmp_path / "trayd_timeout.sock"
    with MockNvlTraydServer(sock, mode="timeout") as _srv:
        executor = ZoneBBenchExecutor(
            socket_path=sock,
            cmd_template=["./bench_kernel", "{cubin}"],
            sm_slice=32,
            timeout_sec=5.0,
            poll_interval_sec=0.002,
        )
        res = executor.run_abba(b"SEED", b"HUNG_CAND", "hung_kernel", reps=15)
        assert res.accepted is False
        assert "timeout" in res.detail.lower()
        assert "Zone A unaffected" in res.detail


def test_zoneb_executor_coexec_p0_rejects_zone_a_p99_itl_regression(tmp_path: Path) -> None:
    """Simulated `coexec_p0` Zone A p99 ITL regression above `p99_itl_budget_pct`
    rejects the candidate cleanly EVEN THOUGH Zone B itself won 15/15 faster!
    """
    sock = tmp_path / "trayd_coexec.sock"
    # Zone B candidate is 25% faster (120 -> 90 us), BUT causes Zone A p99 ITL to jump
    # from 10.0 ms -> 13.0 ms (+30.0% > 15.0% budget)!
    with MockNvlTraydServer(
        sock,
        mode="pass",
        seed_us=120.0,
        cand_us=90.0,
        baseline_itl_ms=10.0,
        cand_itl_ms=13.0,
        itl_budget_ms=15.0,
    ) as srv:
        executor = ZoneBBenchExecutor(
            socket_path=sock,
            cmd_template=["./bench_kernel", "{cubin}"],
            sm_slice=32,
            coexec_p0=True,
            p99_itl_budget_pct=15.0,
            poll_interval_sec=0.002,
        )
        res_bad = executor.run_abba(b"SEED", b"NOISY_CAND", "noisy_kernel", reps=15)
        assert res_bad.wins == 15
        assert res_bad.gain_pct > 20.0
        assert res_bad.accepted is False
        assert "p99 ITL" in res_bad.detail
        assert executor.last_coexec_metrics["coexec_rejected"] is True
        assert executor.last_coexec_metrics["p99_itl_delta_pct"] == pytest.approx(30.0, abs=0.1)
        assert srv.status_calls >= 2

        # Polite candidate keeps Zone A p99 ITL delta at +5.0% <= 15.0% budget -> ACCEPTED!
        srv.cand_itl_ms = 10.5
        res_polite = executor.run_abba(b"SEED", b"POLITE_CAND", "polite_kernel", reps=15)
        assert res_polite.wins == 15
        assert res_polite.accepted is True, res_polite.detail
        assert executor.last_coexec_metrics["coexec_rejected"] is False
        assert executor.last_coexec_metrics["p99_itl_delta_pct"] == pytest.approx(5.0, abs=0.1)


# ---------------------------------------------------------------------------
# 3. MegaVM Lock-Free Flight Recorder 32-Byte Binary Decoder Tests
# ---------------------------------------------------------------------------


def test_read_flight_recorder_exact_32b_records_and_validation(tmp_path: Path) -> None:
    """Verify exact `<QIIIIQ` 32-byte unpacking matching `nvl_megavm_abi.h`."""
    assert FLIGHT_RECORDER_ENTRY_BYTES == 32
    assert FLIGHT_RECORDER_STRUCT.size == 32

    expected = [
        FlightRecorderEntry(1_000_000_100, 0, NVL_FE_WAVE_START, 1, 0, 0),
        FlightRecorderEntry(1_000_015_250, 0, NVL_FE_TILE_DONE, 1, 42, 15_150),
        FlightRecorderEntry(1_000_028_050, 14, NVL_FE_RCU_SWAP, 2, 0, 12_800),
        FlightRecorderEntry(1_000_050_000, 14, NVL_FE_PREEMPT_TRAIN, 2, 99, 4_200),
        FlightRecorderEntry(1_000_090_000, 1, NVL_FE_CANARY_OK, 2, 0, 8_500),
    ]
    zero_slot = b"\x00" * 32
    blob = b"".join(
        struct.pack(
            "<QIIIIQ",
            e.globaltimer_ns,
            e.sm_id,
            e.event_type,
            e.op_epoch,
            e.tile_idx,
            e.duration_ns,
        )
        for e in expected
    ) + zero_slot

    # Unpack directly from bytes (preserving zero slot when skip_empty=False)
    all_entries = read_flight_recorder(blob, skip_empty=False)
    assert len(all_entries) == 6
    assert all_entries[:5] == expected
    assert all_entries[0].event_name == "WAVE_START"
    assert all_entries[1].event_name == "TILE_DONE"
    assert all_entries[2].event_name == "RCU_SWAP"
    assert all_entries[3].event_name == "PREEMPT_TRAIN"
    assert all_entries[4].event_name == "CANARY_OK"
    assert all_entries[2].to_bytes() == blob[64:96]

    # Unpack from disk file with skip_empty=True
    dump_path = tmp_path / "flight_ring.bin"
    dump_path.write_bytes(blob)
    non_empty = read_flight_recorder(dump_path, skip_empty=True)
    assert non_empty == expected

    # Misaligned binary buffer MUST raise ValueError
    with pytest.raises(ValueError, match="multiple of 32"):
        read_flight_recorder(b"\x00" * 31)
