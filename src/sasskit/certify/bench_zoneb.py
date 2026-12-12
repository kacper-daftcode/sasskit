"""NVL-OS `Zone B` Isolated AB/BA Benchmark Executor (`T15`).

Implements :class:`ZoneBBenchExecutor` conforming 100% to the :class:`BenchExecutor`
protocol from :mod:`sasskit.certify.bench_local`:

- Dispatches every seed (`A`) and candidate (`B`) benchmark invocation as an isolated
  `Zone B` job through :class:`NvlTraydClient` (`zone="zone_b"`,
  `priority="p3_standalone_train"`, `spatial_mode="hard_isolated_greenctx"`,
  `sm_budget=sm_slice`, `timeout_sec=...`).
- Cleanly detects `Xid 31` (`exit_code == 70` or CUDA rc `700` or `exit_reason == "xid31"`)
  and wall-clock timeouts in `Zone B`, rejecting the candidate (`accepted=False`,
  `detail="Zone B isolated Xid 31 fault — Zone A unaffected"`) WITHOUT crashing the
  surrounding tuning campaign.
- Supports optional `coexec_p0=True` mode querying `nvl-trayd` `status` metrics for
  neighbor `Zone A p99 ITL` delta and rejecting candidates that breach
  `p99_itl_budget_pct` even when `Zone B` itself runs faster.
"""

from __future__ import annotations

import os
import re
import shlex
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

from sasskit.backend.nvl_bridge import NvlTraydClient, NvlTraydError
from sasskit.certify.bench_local import (
    AbbaResult,
    BenchExecutor,
    evaluate_abba_pairs,
    parse_bench_stdout,
)
from sasskit.certify.correctness import (
    CorrectnessResult,
    verify_buffers,
    verify_determinism,
)

_TERMINAL_JOB_STATES = frozenset({
    "exited_clean",
    "crashed",
    "killed_hard",
    "preempted_soft",
    "exited_during_restart",
})

_XID31_TEXT_RE = re.compile(
    r"xid\s*31|illegal\s+memory\s+access|cuda_error_illegal_address|"
    r"cuda\s*(?:rc|err(?:or)?)\s*[=:]?\s*700\b|\brc\s*[=:]\s*700\b",
    re.IGNORECASE,
)


class _ZoneBJobFault(Exception):
    """Internal control-flow exception converting Zone B faults into clean rejected AbbaResults."""

    def __init__(
        self,
        kind: str,
        detail: str,
        *,
        exit_code: int | None = None,
        job_id: int | None = None,
    ) -> None:
        super().__init__(detail)
        self.kind = kind
        self.detail = detail
        self.exit_code = exit_code
        self.job_id = job_id


def extract_zone_a_p99_itl_ms(
    status_resp: dict[str, Any],
    device_id: int = 0,
) -> tuple[float | None, float | None, float | None]:
    """Extract ``(p99_itl_ms, itl_budget_ms, predicted_p0_slowdown_pct)`` from `nvl-trayd` status."""
    p99_itl_ms: float | None = None
    itl_budget_ms: float | None = None
    predicted_slowdown: float | None = None

    # 1. Per-GPU Berth ITL state (`berth_per_gpu[str(device_id)]`)
    berth_map = status_resp.get("berth_per_gpu")
    if isinstance(berth_map, dict):
        gpu_berth = berth_map.get(str(device_id)) or berth_map.get(device_id)
        if isinstance(gpu_berth, dict):
            val = gpu_berth.get("last_p99_itl_ms")
            if val is not None and float(val) > 0.0:
                p99_itl_ms = float(val)
            bval = gpu_berth.get("itl_budget_ms")
            if bval is not None and float(bval) > 0.0:
                itl_budget_ms = float(bval)

    # 2. Global Berth ITL state (`berth.last_p99_itl_ms`)
    if p99_itl_ms is None:
        berth = status_resp.get("berth")
        if isinstance(berth, dict):
            val = berth.get("last_p99_itl_ms")
            if val is not None and float(val) > 0.0:
                p99_itl_ms = float(val)
            bval = berth.get("itl_budget_ms")
            if itl_budget_ms is None and bval is not None and float(bval) > 0.0:
                itl_budget_ms = float(bval)

    # 3. Direct top-level shorthand keys (for lightweight status telemetry / mocks)
    if p99_itl_ms is None:
        for key in ("zone_a_p99_itl_ms", "p99_itl_ms"):
            val = status_resp.get(key)
            if val is not None and float(val) > 0.0:
                p99_itl_ms = float(val)
                break

    # 4. 2D QoS predicted slowdown on target GPU (`qos_gpus[*].predicted_p0_slowdown_pct`)
    qos_gpus = status_resp.get("qos_gpus")
    if isinstance(qos_gpus, list):
        for g in qos_gpus:
            if isinstance(g, dict) and int(g.get("device_id", -1)) == int(device_id):
                pv = g.get("predicted_p0_slowdown_pct")
                if pv is not None:
                    predicted_slowdown = float(pv)
                break

    return p99_itl_ms, itl_budget_ms, predicted_slowdown


def _is_xid31_fault(
    exit_code: int | None,
    exit_reason: str | None,
    text_blob: str,
) -> bool:
    """Return True if exit metadata or output indicates a GPU Xid 31 / illegal address fault."""
    if exit_reason and str(exit_reason).strip().lower() == "xid31":
        return True
    if exit_code in (70, 700):
        return True
    if text_blob and _XID31_TEXT_RE.search(text_blob):
        return True
    return False


class ZoneBBenchExecutor(BenchExecutor):
    """Isolated NVL-OS ``Zone B`` AB/BA benchmark executor over ``nvl-trayd`` Unix-socket IPC."""

    def __init__(
        self,
        socket_path: str | Path | None = None,
        cmd_template: str | list[str] = (),
        *,
        client: NvlTraydClient | None = None,
        device: int = 0,
        sm_slice: int = 32,
        timeout_sec: float = 60.0,
        tenant_id: str = "sasskit",
        zone: str = "zone_b",
        priority: str = "p3_standalone_train",
        spatial_mode: str = "hard_isolated_greenctx",
        profile: str | None = None,
        coexec_p0: bool = False,
        p99_itl_budget_pct: float = 15.0,
        poll_interval_sec: float = 0.02,
        env: dict[str, str] | None = None,
        cwd: str | Path | None = None,
        dtype: str = "u8",
        max_abs_tol: float = 0.0,
        max_ulp: int = 0,
    ) -> None:
        if client is None and socket_path is None:
            raise ValueError("ZoneBBenchExecutor requires either `socket_path` or `client`")
        self.client = client or NvlTraydClient(socket_path, timeout=max(15.0, float(timeout_sec)))
        self.cmd_template = cmd_template
        self.device = int(device)
        self.sm_slice = int(sm_slice)
        self.timeout_sec = float(timeout_sec)
        self.tenant_id = str(tenant_id)
        self.zone = str(zone)
        self.priority = str(priority)
        self.spatial_mode = str(spatial_mode)
        self.profile = profile
        self.coexec_p0 = bool(coexec_p0)
        self.p99_itl_budget_pct = float(p99_itl_budget_pct)
        self.poll_interval_sec = max(0.001, float(poll_interval_sec))
        self.extra_env = dict(env) if env else {}
        self.cwd = str(cwd) if cwd is not None else None
        self.dtype = dtype
        self.max_abs_tol = float(max_abs_tol)
        self.max_ulp = int(max_ulp)
        self.last_coexec_metrics: dict[str, Any] = {}

    def _build_cmd(
        self,
        cubin_path: str,
        kernel_name: str,
        power_mode: str,
        *,
        role: str,
        rep_tag: str,
    ) -> list[str]:
        if isinstance(self.cmd_template, str):
            raw_tokens = shlex.split(self.cmd_template)
        else:
            raw_tokens = list(self.cmd_template)
        if not raw_tokens:
            raw_tokens = ["sasskit-bench", "{cubin}", "--kernel", "{kernel}"]
        return [
            tok.format(
                cubin=cubin_path,
                kernel=kernel_name,
                device=self.device,
                power_mode=power_mode,
                sm_slice=self.sm_slice,
                role=role,
                rep=rep_tag,
            )
            for tok in raw_tokens
        ]

    def _fetch_job_output(
        self,
        job_id: int | None,
        job: dict[str, Any],
        inline_stdout: str | None,
        *,
        fetch_stderr: bool = False,
    ) -> tuple[str, str]:
        stdout = inline_stdout if inline_stdout is not None else ""
        stderr = str(job.get("stderr") or "")

        if not stdout:
            sp = job.get("stdout_path")
            if sp and os.path.isfile(str(sp)):
                try:
                    stdout = Path(str(sp)).read_text(encoding="utf-8", errors="replace")
                except OSError:
                    stdout = ""
            if not stdout and job_id is not None:
                try:
                    log_resp = self.client.job_logs(int(job_id), tail_lines=200, stderr=False)
                    if log_resp.get("status") == "job_logs":
                        stdout = str(log_resp.get("content", ""))
                except NvlTraydError:
                    pass

        if fetch_stderr and not stderr:
            ep = job.get("stderr_path")
            if ep and os.path.isfile(str(ep)):
                try:
                    stderr = Path(str(ep)).read_text(encoding="utf-8", errors="replace")
                except OSError:
                    stderr = ""
            if not stderr and job_id is not None:
                try:
                    log_resp = self.client.job_logs(int(job_id), tail_lines=200, stderr=True)
                    if log_resp.get("status") == "job_logs":
                        stderr = str(log_resp.get("content", ""))
                except NvlTraydError:
                    pass

        return stdout, stderr

    def _invoke_zoneb(
        self,
        cubin_path: str,
        kernel_name: str,
        power_mode: str,
        *,
        role: str,
        rep_tag: str,
        stdout_log_path: str,
    ) -> tuple[float, str | None, bytes | None]:
        cmd = self._build_cmd(
            cubin_path,
            kernel_name,
            power_mode,
            role=role,
            rep_tag=rep_tag,
        )
        job_env = dict(self.extra_env)
        job_env.setdefault("NVL_BENCH_ROLE", role)
        job_env.setdefault("NVL_BENCH_KERNEL", kernel_name)
        job_env.setdefault("NVL_SM_SLICE", str(self.sm_slice))
        job_name = f"sasskit-zoneb-{role}-{rep_tag}"

        try:
            spawn_resp = self.client.job_spawn(
                name=job_name,
                cmd=cmd,
                zone=self.zone,
                priority=self.priority,
                spatial_mode=self.spatial_mode,
                sm_budget=self.sm_slice,
                tenant_id=self.tenant_id,
                device_id=self.device,
                profile=self.profile,
                timeout_sec=self.timeout_sec,
                env=job_env,
                cwd=self.cwd,
                stdout_path=stdout_log_path,
            )
        except NvlTraydError as exc:
            msg = str(exc)
            if _is_xid31_fault(None, None, msg):
                raise _ZoneBJobFault(
                    "xid31",
                    "Zone B isolated Xid 31 fault — Zone A unaffected",
                ) from exc
            raise _ZoneBJobFault(
                "ipc_error",
                f"Zone B IPC spawn error — Zone A unaffected ({msg})",
            ) from exc

        if spawn_resp.get("status") == "error":
            err_msg = f"{spawn_resp.get('code', '')}: {spawn_resp.get('message', '')}".strip(": ")
            if _is_xid31_fault(None, None, err_msg):
                raise _ZoneBJobFault(
                    "xid31",
                    "Zone B isolated Xid 31 fault — Zone A unaffected",
                )
            raise _ZoneBJobFault(
                "spawn_rejected",
                f"Zone B spawn rejected ({err_msg}) — Zone A unaffected",
            )

        job = spawn_resp.get("job") if isinstance(spawn_resp.get("job"), dict) else spawn_resp
        job_id = job.get("job_id")
        inline_stdout = (
            spawn_resp.get("stdout")
            if isinstance(spawn_resp.get("stdout"), str)
            else job.get("stdout")
            if isinstance(job.get("stdout"), str)
            else None
        )

        # Wait for terminal state when the job runs asynchronously
        state = str(job.get("state") or "").lower()
        deadline = time.monotonic() + self.timeout_sec
        while state not in _TERMINAL_JOB_STATES and job.get("exit_code") is None:
            if job_id is None:
                break
            if time.monotonic() >= deadline:
                try:
                    self.client.job_cancel(int(job_id), hard_immediate=True)
                except NvlTraydError:
                    pass
                raise _ZoneBJobFault(
                    "timeout",
                    f"Zone B isolated timeout after {self.timeout_sec:.1f}s — Zone A unaffected",
                    exit_code=124,
                    job_id=int(job_id),
                )
            time.sleep(self.poll_interval_sec)
            try:
                poll_resp = self.client.job_get(int(job_id))
            except NvlTraydError as exc:
                raise _ZoneBJobFault(
                    "ipc_error",
                    f"Zone B status poll error — Zone A unaffected ({exc})",
                    job_id=int(job_id),
                ) from exc
            if poll_resp.get("status") == "error":
                raise _ZoneBJobFault(
                    "poll_error",
                    f"Zone B job_get error ({poll_resp.get('message', '')}) — Zone A unaffected",
                    job_id=int(job_id),
                )
            job = poll_resp.get("job") if isinstance(poll_resp.get("job"), dict) else poll_resp
            if isinstance(poll_resp.get("stdout"), str):
                inline_stdout = poll_resp["stdout"]
            elif isinstance(job.get("stdout"), str):
                inline_stdout = job["stdout"]
            state = str(job.get("state") or "").lower()

        exit_code_raw = job.get("exit_code")
        exit_code = int(exit_code_raw) if exit_code_raw is not None else None
        exit_reason = str(job.get("exit_reason") or "").lower() or None

        failed_exit = (
            (exit_code is not None and exit_code != 0)
            or state in ("crashed", "killed_hard", "preempted_soft", "exited_during_restart")
            or exit_reason in ("xid31", "timeout", "oom_host", "oom_hbm", "nonzero_exit", "killed")
        )

        stdout, stderr = self._fetch_job_output(
            int(job_id) if job_id is not None else None,
            job,
            inline_stdout,
            fetch_stderr=failed_exit,
        )

        if failed_exit:
            combined_text = f"{stderr}\n{stdout}"
            if _is_xid31_fault(exit_code, exit_reason, combined_text):
                raise _ZoneBJobFault(
                    "xid31",
                    "Zone B isolated Xid 31 fault — Zone A unaffected",
                    exit_code=exit_code,
                    job_id=int(job_id) if job_id is not None else None,
                )
            if exit_reason == "timeout" or (state == "killed_hard" and exit_code == 124):
                raise _ZoneBJobFault(
                    "timeout",
                    f"Zone B isolated timeout after {self.timeout_sec:.1f}s — Zone A unaffected",
                    exit_code=exit_code,
                    job_id=int(job_id) if job_id is not None else None,
                )
            raise _ZoneBJobFault(
                "fault",
                (
                    f"Zone B isolated job fault (state={state or 'unknown'}, "
                    f"exit_code={exit_code}, reason={exit_reason or 'nonzero_exit'}) — Zone A unaffected"
                ),
                exit_code=exit_code,
                job_id=int(job_id) if job_id is not None else None,
            )

        # Parse benchmark timing & optional output checksum / raw buffer
        if stdout.strip():
            return parse_bench_stdout(stdout)

        # Allow structured inline metrics when mock server omits stdout text
        for container in (job, spawn_resp):
            if isinstance(container, dict) and "elapsed_us" in container:
                out_hex = container.get("output_hex")
                out_bytes = bytes.fromhex(out_hex) if isinstance(out_hex, str) else None
                out_sha = container.get("output_sha256")
                return (
                    float(container["elapsed_us"]),
                    str(out_sha) if out_sha else None,
                    out_bytes,
                )

        raise _ZoneBJobFault(
            "parse_error",
            "Zone B job exited cleanly but produced no parseable benchmark timing",
            exit_code=exit_code,
            job_id=int(job_id) if job_id is not None else None,
        )

    def _sample_zone_a_itl(self) -> tuple[float | None, float | None, float | None]:
        """Query `nvl-trayd` `status` for neighbor `Zone A p99 ITL` telemetry."""
        try:
            st = self.client.status()
        except NvlTraydError:
            return None, None, None
        return extract_zone_a_p99_itl_ms(st, device_id=self.device)

    def run_abba(
        self,
        seed_cubin: bytes,
        cand_cubin: bytes,
        kernel_name: str,
        *,
        reps: int = 15,
        min_wins: int = 13,
        min_gain_pct: float = 1.0,
        power_mode: str = "iso-clock",
        warmup_us: float = 250.0,
        l2_flush_mb: int = 128,
        determinism_runs: int = 3,
    ) -> AbbaResult:
        """Run isolated Zone B counter-ordered AB/BA evaluation via `nvl-trayd`."""
        del warmup_us, l2_flush_mb  # Enforced inside the Zone B benchmark binary / harness
        self.last_coexec_metrics = {}
        eff_power_mode = "coexec-p0" if self.coexec_p0 else power_mode

        baseline_itl_ms: float | None = None
        itl_budget_ms: float | None = None
        predicted_slowdowns: list[float] = []
        cand_itls: list[float] = []

        if self.coexec_p0:
            baseline_itl_ms, itl_budget_ms, _ = self._sample_zone_a_itl()

        try:
            with tempfile.TemporaryDirectory(prefix="sasskit_zoneb_") as tmpdir:
                tmp = Path(tmpdir)
                seed_path = str(tmp / "seed.cubin")
                cand_path = str(tmp / "cand.cubin")
                Path(seed_path).write_bytes(seed_cubin)
                Path(cand_path).write_bytes(cand_cubin)

                # 1. Seed baseline run (warmup + reference output digest)
                _seed_t0, seed_sha0, seed_bytes0 = self._invoke_zoneb(
                    seed_path,
                    kernel_name,
                    eff_power_mode,
                    role="seed",
                    rep_tag="warmup",
                    stdout_log_path=str(tmp / "seed_warmup.log"),
                )

                # Refresh Zone A p99 ITL baseline right after seed warmup so stale ITL
                # spikes from previously rejected candidates do not skew this candidate.
                if self.coexec_p0:
                    seed_itl, seed_budget, _ = self._sample_zone_a_itl()
                    if seed_itl is not None:
                        baseline_itl_ms = seed_itl
                    if seed_budget is not None:
                        itl_budget_ms = seed_budget

                # 2. Candidate determinism runs (3x by default)
                cand_shas: list[str] = []
                cand_bytes_list: list[bytes] = []
                n_det = max(1, int(determinism_runs))
                for det_idx in range(n_det):
                    _, c_sha, c_bytes = self._invoke_zoneb(
                        cand_path,
                        kernel_name,
                        eff_power_mode,
                        role="cand",
                        rep_tag=f"det{det_idx}",
                        stdout_log_path=str(tmp / f"cand_det{det_idx}.log"),
                    )
                    if c_sha is not None:
                        cand_shas.append(c_sha)
                    if c_bytes is not None:
                        cand_bytes_list.append(c_bytes)
                    if self.coexec_p0:
                        itl, b_ms, pred = self._sample_zone_a_itl()
                        if itl is not None:
                            cand_itls.append(itl)
                        if b_ms is not None and itl_budget_ms is None:
                            itl_budget_ms = b_ms
                        if pred is not None:
                            predicted_slowdowns.append(pred)

                correctness: CorrectnessResult | None = None
                if cand_bytes_list and seed_bytes0 is not None:
                    det = verify_determinism(cand_bytes_list, min_runs=n_det)
                    buf = verify_buffers(
                        seed_bytes0,
                        cand_bytes_list[0],
                        dtype=self.dtype,
                        max_abs_tol=self.max_abs_tol,
                        max_ulp=self.max_ulp,
                    )
                    correctness = CorrectnessResult(
                        ok=det.ok and buf.ok,
                        bit_exact=det.bit_exact and buf.bit_exact,
                        max_abs_err=buf.max_abs_err,
                        max_ulp_err=buf.max_ulp_err,
                        deterministic_runs=det.deterministic_runs,
                        sha256_digests=det.sha256_digests,
                        memcheck_ok=None,
                        detail=f"{buf.detail}; {det.detail}",
                    )
                elif cand_shas:
                    all_det = len(set(cand_shas)) == 1
                    matches_seed = (seed_sha0 is None) or (cand_shas[0] == seed_sha0)
                    ok = all_det and matches_seed
                    correctness = CorrectnessResult(
                        ok=ok,
                        bit_exact=ok,
                        max_abs_err=0.0 if ok else float("inf"),
                        max_ulp_err=0 if ok else 1,
                        deterministic_runs=len(cand_shas),
                        sha256_digests=cand_shas,
                        memcheck_ok=None,
                        detail=(
                            f"sha256 parity PASS ({len(cand_shas)} runs, sha={cand_shas[0][:16]}...)"
                            if ok
                            else f"sha256 mismatch (seed={seed_sha0}, cand={cand_shas})"
                        ),
                    )

                if correctness is not None and not correctness.ok:
                    return AbbaResult(
                        reps=0,
                        wins=0,
                        seed_median_us=0.0,
                        cand_median_us=0.0,
                        speedup=0.0,
                        gain_pct=0.0,
                        pairs_us=[],
                        power_mode=eff_power_mode,
                        accepted=False,
                        correctness=correctness,
                        detail=f"REJECTED before Zone B AB/BA timing: {correctness.detail}",
                    )

                # 3. Strict counter-ordered A-B / B-A reps inside isolated Zone B jobs
                pairs: list[tuple[float, float]] = []
                for rep in range(reps):
                    if rep % 2 == 0:
                        t_a, _, _ = self._invoke_zoneb(
                            seed_path,
                            kernel_name,
                            eff_power_mode,
                            role="seed",
                            rep_tag=f"r{rep:02d}a",
                            stdout_log_path=str(tmp / f"r{rep:02d}_seed.log"),
                        )
                        t_b, _, _ = self._invoke_zoneb(
                            cand_path,
                            kernel_name,
                            eff_power_mode,
                            role="cand",
                            rep_tag=f"r{rep:02d}b",
                            stdout_log_path=str(tmp / f"r{rep:02d}_cand.log"),
                        )
                        if self.coexec_p0:
                            itl, b_ms, pred = self._sample_zone_a_itl()
                            if itl is not None:
                                cand_itls.append(itl)
                            if b_ms is not None and itl_budget_ms is None:
                                itl_budget_ms = b_ms
                            if pred is not None:
                                predicted_slowdowns.append(pred)
                    else:
                        t_b, _, _ = self._invoke_zoneb(
                            cand_path,
                            kernel_name,
                            eff_power_mode,
                            role="cand",
                            rep_tag=f"r{rep:02d}b",
                            stdout_log_path=str(tmp / f"r{rep:02d}_cand.log"),
                        )
                        if self.coexec_p0:
                            itl, b_ms, pred = self._sample_zone_a_itl()
                            if itl is not None:
                                cand_itls.append(itl)
                            if b_ms is not None and itl_budget_ms is None:
                                itl_budget_ms = b_ms
                            if pred is not None:
                                predicted_slowdowns.append(pred)
                        t_a, _, _ = self._invoke_zoneb(
                            seed_path,
                            kernel_name,
                            eff_power_mode,
                            role="seed",
                            rep_tag=f"r{rep:02d}a",
                            stdout_log_path=str(tmp / f"r{rep:02d}_seed.log"),
                        )
                    pairs.append((t_a, t_b))

        except _ZoneBJobFault as fault:
            return AbbaResult(
                reps=0,
                wins=0,
                seed_median_us=0.0,
                cand_median_us=0.0,
                speedup=0.0,
                gain_pct=0.0,
                pairs_us=[],
                power_mode=eff_power_mode,
                accepted=False,
                correctness=None,
                detail=fault.detail,
            )

        res = evaluate_abba_pairs(
            pairs,
            min_wins=min_wins,
            min_gain_pct=min_gain_pct,
            power_mode=eff_power_mode,
            correctness=correctness,
        )

        # 4. Optional `coexec_p0` neighbor Zone A p99 ITL SLA gate
        if self.coexec_p0:
            cand_itl_med = float(statistics.median(cand_itls)) if cand_itls else None
            cand_itl_peak = float(max(cand_itls)) if cand_itls else None
            delta_pct: float | None = None
            if (
                baseline_itl_ms is not None
                and baseline_itl_ms > 0.0
                and cand_itl_med is not None
            ):
                delta_pct = (cand_itl_med - baseline_itl_ms) / baseline_itl_ms * 100.0
            elif predicted_slowdowns:
                delta_pct = float(statistics.median(predicted_slowdowns))

            breached_delta = (
                delta_pct is not None and delta_pct > self.p99_itl_budget_pct
            )
            breached_abs_budget = (
                itl_budget_ms is not None
                and itl_budget_ms > 0.0
                and cand_itl_med is not None
                and cand_itl_med > itl_budget_ms
                and (baseline_itl_ms is None or baseline_itl_ms <= itl_budget_ms)
            )
            coexec_rejected = breached_delta or breached_abs_budget

            self.last_coexec_metrics = {
                "baseline_p99_itl_ms": baseline_itl_ms,
                "cand_p99_itl_median_ms": cand_itl_med,
                "cand_p99_itl_peak_ms": cand_itl_peak,
                "itl_budget_ms": itl_budget_ms,
                "p99_itl_delta_pct": round(delta_pct, 3) if delta_pct is not None else None,
                "p99_itl_budget_pct": self.p99_itl_budget_pct,
                "coexec_rejected": coexec_rejected,
            }

            if coexec_rejected:
                res.accepted = False
                if delta_pct is not None and baseline_itl_ms is not None and cand_itl_med is not None:
                    res.detail = (
                        f"REJECTED (coexec-P0 Zone A p99 ITL regression): "
                        f"Zone A p99 ITL {baseline_itl_ms:.2f} -> {cand_itl_med:.2f} ms "
                        f"({delta_pct:+.2f}% > {self.p99_itl_budget_pct:.2f}% budget) "
                        f"[Zone B {res.wins}/{res.reps} wins, {res.gain_pct:+.2f}%]"
                    )
                else:
                    res.detail = (
                        f"REJECTED (coexec-P0 Zone A p99 ITL regression): "
                        f"slowdown {delta_pct}% > {self.p99_itl_budget_pct:.2f}% budget "
                        f"[Zone B {res.wins}/{res.reps} wins, {res.gain_pct:+.2f}%]"
                    )
            elif res.accepted and delta_pct is not None:
                res.detail += (
                    f" [coexec-P0 Zone A p99 ITL delta {delta_pct:+.2f}% "
                    f"<= {self.p99_itl_budget_pct:.2f}% budget]"
                )

        return res


__all__ = [
    "ZoneBBenchExecutor",
    "extract_zone_a_p99_itl_ms",
]
