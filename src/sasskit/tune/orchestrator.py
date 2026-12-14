"""End-to-end TuneOrchestrator tying Stage 1 portfolio -> Stage 2 M4.7 search -> Gate 3 AB/BA."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sasskit.audit.engine import AuditPlan
from sasskit.backend.cubit_bridge import CubitBridge, canonical_arch
from sasskit.backend.mercury_bridge import MercuryBridge
from sasskit.certify.bench_local import BenchExecutor
from sasskit.certify.funnel import CandidateCert, CertificationFunnel
from sasskit.tune.portfolio import PortfolioCandidate, PortfolioEntry, run_portfolio_search
from sasskit.tune.window_search import WindowSearchCandidate, run_window_search


@dataclass
class TuneConfig:
    """Configuration for two-stage certified tuning (`sasskit tune`)."""

    arch: str = "auto"
    kernel_name: str | None = None
    profile: str | None = None
    max_workers: int = 8
    stage1_top_k: int = 8
    stage2_enabled: bool = True
    stage2_strategy: str = "beam"  # "beam" | "sa"
    stage2_beam_width: int = 6
    stage2_max_steps: int = 12
    stage2_max_windows: int = 5
    stage2_top_k: int = 4
    stage2_seed: int = 42
    time_budget_s: float = 180.0
    stage1_budget_s: float = 30.0
    standalone: bool = False
    allow_regcount_change: bool = False
    allow_stale_metadata: bool = False
    relocate_metadata: bool = True
    max_regression_pct: float = 5.0
    include_ra_variants: bool = True
    include_rewrite_variants: bool = True
    skip_stage1_portfolio: bool = False
    stage1_large_insn_limit: int = 5000
    # Gate 3 silicon AB/BA settings
    run_silicon: bool = True
    max_silicon_evals: int = 8
    abba_reps: int = 15
    abba_min_wins: int = 13
    abba_min_gain_pct: float = 1.0
    power_mode: str = "iso-clock"
    physics_model: str | None = None  # None | "physics" | "hybrid" (physopt TDP/DVFS triage)
    power_cap_w: float = 400.0
    warmup_us: float = 250.0
    l2_flush_mb: int = 128
    determinism_runs: int = 3
    sm_slice: int | None = None
    cell_rows_path: str | None = None
    checkpoint_path: str | None = None
    output_cubin_path: str | None = None
    output_cert_path: str | None = None


@dataclass
class TuneResult:
    """Final output of ``TuneOrchestrator.tune``."""

    kernel_name: str
    arch: str
    seed_cost: float
    best_cost: float
    best_cubin: bytes | None
    best_sass: str | None
    best_cert: CandidateCert | None
    accepted: bool
    stage1_passed: int
    stage2_passed: int
    silicon_evaluated: int
    elapsed_s: float
    sm_slice: int | None = None
    candidates: list[CandidateCert] = field(default_factory=list)
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "sasskit-tune-1",
            "kernel_name": self.kernel_name,
            "arch": self.arch,
            "seed_cost": round(self.seed_cost, 3),
            "best_cost": round(self.best_cost, 3),
            "accepted": self.accepted,
            "stage1_passed": self.stage1_passed,
            "stage2_passed": self.stage2_passed,
            "silicon_evaluated": self.silicon_evaluated,
            "elapsed_s": round(self.elapsed_s, 3),
            "sm_slice": self.sm_slice,
            "detail": self.detail,
            "best_cert": self.best_cert.to_dict() if self.best_cert is not None else None,
            "candidates": [c.to_dict() for c in self.candidates],
        }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


class TuneOrchestrator:
    """Coordinates Stage 1 Portfolio -> Stage 2 M4.7 Window Search -> Gate 3 Silicon AB/BA."""

    def __init__(
        self,
        *,
        bridge: CubitBridge | None = None,
        executor: BenchExecutor | None = None,
        mercury: MercuryBridge | None = None,
    ) -> None:
        self.bridge = bridge or CubitBridge()
        self.executor = executor
        self.mercury = mercury or MercuryBridge()

    def _save_checkpoint(
        self,
        checkpoint_path: str | None,
        *,
        phase: str,
        kernel_name: str,
        arch: str,
        seed_cost: float,
        certs: list[CandidateCert],
        elapsed_s: float,
    ) -> None:
        if not checkpoint_path:
            return
        payload = {
            "schema_version": "sasskit-tune-checkpoint-1",
            "phase": phase,
            "kernel_name": kernel_name,
            "arch": arch,
            "seed_cost": round(seed_cost, 3),
            "elapsed_s": round(elapsed_s, 3),
            "candidates": [c.to_dict() for c in certs],
        }
        _write_json_atomic(Path(checkpoint_path), payload)

    def tune(
        self,
        seed_cubin: bytes,
        seed_sass: str | None = None,
        *,
        config: TuneConfig | None = None,
        audit_plan: AuditPlan | None = None,
        portfolio_entries: list[PortfolioEntry] | None = None,
        ptx_source: str | Path | None = None,
    ) -> TuneResult:
        """Run full certified tuning pipeline within time budget, writing optional checkpoints/artifacts."""
        t0 = time.perf_counter()
        cfg = config or TuneConfig()

        # 1. Resolve target arch, kernel_name, and seed_sass
        arch = canonical_arch(cfg.arch)
        if arch in ("auto", "unknown"):
            arch = self.bridge.cubin_arch(seed_cubin) if seed_cubin else "sm_120"
        self.bridge.select_table(arch)

        if seed_sass is None:
            kmap = self.bridge.disassemble_frozen(
                seed_cubin, kernel=cfg.kernel_name, arch=arch
            )
            if not kmap:
                raise ValueError("No kernels found in seed_cubin")
            kernel_name = cfg.kernel_name if (cfg.kernel_name and cfg.kernel_name in kmap) else next(iter(kmap))
            seed_sass = kmap[kernel_name]
        else:
            if cfg.kernel_name:
                kernel_name = cfg.kernel_name
            else:
                from sasskit.ir.model import parse_frozen_sass

                parsed = parse_frozen_sass(seed_sass, arch=arch)
                kernel_name = parsed[0].name if parsed else "kernel"

        funnel = CertificationFunnel(
            self.bridge,
            seed_cubin,
            seed_sass,
            kernel_name,
            arch,
            executor=self.executor,
            physics_model=cfg.physics_model,
            power_mode=cfg.power_mode,
            power_cap_w=cfg.power_cap_w,
        )

        # Pool of Gate 0-2 passing candidates: (cert, cubin_bytes, sass_text)
        pool: list[tuple[CandidateCert, bytes, str]] = []

        # 1b. Optional Mercury PTX seeds (fails gracefully if mercury.so / ptxas unavailable)
        if ptx_source is not None and self.mercury.available:
            m_seeds = self.mercury.generate_seeds(ptx_source, arch=arch)
            for ms in m_seeds:
                if ms.cubin_bytes is None:
                    continue
                try:
                    mkmap = self.bridge.disassemble_frozen(ms.cubin_bytes, kernel=kernel_name, arch=arch)
                    msass = mkmap.get(kernel_name) or next(iter(mkmap.values()), None)
                    if msass:
                        cert, cbytes = funnel.evaluate_cpu_gates(
                            msass,
                            candidate_id=ms.name,
                            standalone=cfg.standalone,
                            allow_regcount_change=cfg.allow_regcount_change,
                            allow_stale_metadata=cfg.allow_stale_metadata,
                            max_regression_pct=cfg.max_regression_pct,
                        )
                        if cert.accepted and cbytes is not None:
                            pool.append((cert, cbytes, msass))
                except Exception:
                    continue

        # 2. Stage 1 — Portfolio Search (skipped when skip_stage1_portfolio=True or on huge kernels > limit)
        n_seed_insns = sum(
            1
            for ln in seed_sass.splitlines()
            if ln.strip().endswith(";") and not ln.lstrip().startswith((".", "//", "#", ";;"))
        )
        auto_skip_s1 = (
            portfolio_entries is None
            and cfg.stage1_large_insn_limit > 0
            and n_seed_insns > cfg.stage1_large_insn_limit
        )
        skip_s1 = bool(cfg.skip_stage1_portfolio or auto_skip_s1)
        if skip_s1:
            s1_cands: list[PortfolioCandidate] = []
        else:
            s1_cands = run_portfolio_search(
                funnel,
                seed_sass,
                arch,
                entries=portfolio_entries,
                profile=cfg.profile,
                max_workers=cfg.max_workers,
                top_k=cfg.stage1_top_k,
                standalone=cfg.standalone,
                allow_regcount_change=cfg.allow_regcount_change,
                allow_stale_metadata=cfg.allow_stale_metadata,
                max_regression_pct=cfg.max_regression_pct,
                include_ra_variants=cfg.include_ra_variants,
                cell_rows_path=cfg.cell_rows_path,
            )
            for pc in s1_cands:
                pool.append((pc.cert, pc.cubin_bytes, pc.frozen_sass or pc.sass_text))

        # 2b. Stage 1b — Deterministic Blackwell Rewrite Passes (Track I/S1: L2 policy, RFC reuse,
        #     SHFL||FFMA Y=0, reg-rescue) using fail-closed .nv.info offset relocation & NOP scavenging.
        if cfg.include_rewrite_variants:
            try:
                from concurrent.futures import ThreadPoolExecutor
                from sasskit.rewrite.pipeline import RewritePipeline
                from sasskit.tune.portfolio import strip_control_codes

                # Pipeline Stage 1b: launch seed-only bundles concurrently with ReuseInjectPass
                # (1x 25k-insn RFC analysis instead of 3x), then immediately fan out reuse+L2 combos
                # into the same pool once reuse_base_sass completes!
                rw_workers = max(1, min(6, int(cfg.max_workers)))
                rpipe_reuse = RewritePipeline(bridge=self.bridge)
                seed_parsed_k = None
                try:
                    seed_parsed_k = rpipe_reuse._parse_kernel(seed_sass, arch, kernel_name)
                except Exception:
                    seed_parsed_k = None

                def _compute_reuse_base() -> str | None:
                    try:
                        rr_reuse = rpipe_reuse.run(
                            seed_sass,
                            ["reuse-inject"],
                            arch=arch,
                            kernel_name=kernel_name,
                            plan=audit_plan,
                            verify=False,
                            parsed_kernel=seed_parsed_k,
                        )
                        if rr_reuse.final_sass != seed_sass and any(r.applied for r in rr_reuse.pass_results):
                            return rr_reuse.final_sass
                    except Exception:
                        pass
                    return None

                immediate_bundles: list[tuple[str, str, list[str], bool]] = [
                    ("rw_l2_evict_first", seed_sass, ["l2-policy:evict-first"], False),
                    ("rw_l2_evict_first_wide", seed_sass, ["l2-policy:evict-first-wide"], False),
                    ("rw_shfl_ffma_y0", seed_sass, ["sm120-shfl-ffma-y0"], False),
                ]
                has_fhfma_cand = bool(
                    seed_parsed_k is not None
                    and any(
                        ins.base_op.upper() == "FFMA" and ins.guard is None
                        for ins in seed_parsed_k.insns[: seed_parsed_k.tail]
                    )
                    and any(
                        ins.base_op.upper() in ("SHF", "LOP3", "HADD2")
                        for ins in seed_parsed_k.insns[: seed_parsed_k.tail]
                    )
                )
                if has_fhfma_cand:
                    immediate_bundles.append(("rw_fhfma_peephole", seed_sass, ["fhfma-peephole"], False))
                has_tc_ldgsts = bool(
                    seed_parsed_k is not None
                    and any(
                        ins.base_op.upper() in ("HMMA", "QMMA", "OMMA", "IMMA", "DMMA")
                        for ins in seed_parsed_k.insns[: seed_parsed_k.tail]
                    )
                    and sum(
                        1
                        for ins in seed_parsed_k.insns[: seed_parsed_k.tail]
                        if ins.base_op.upper() == "LDGSTS"
                    )
                    >= 2
                )
                if has_tc_ldgsts:
                    immediate_bundles.extend([
                        ("rw_l2_sel_stream0_ef", seed_sass, ["l2-policy:selective-stream0"], False),
                        ("rw_l2_sel_stream1_ef", seed_sass, ["l2-policy:selective-stream1"], False),
                    ])
                    if arch in ("sm_120", "sm_121a"):
                        immediate_bundles.extend([
                            ("rw_l2_sel_stream0_ef_i2", seed_sass, ["l2-policy:selective-stream0"], False),
                            ("rw_l2_sel_stream1_ef_i2", seed_sass, ["l2-policy:selective-stream1"], False),
                        ])
                if not auto_skip_s1 and cfg.include_ra_variants:
                    immediate_bundles.append(("rw_reg_rescue", seed_sass, ["reg-rescue"], True))

                def _eval_rw_bundle(
                    item: tuple[str, str, list[str], bool],
                ) -> list[tuple[CandidateCert, bytes, str]]:
                    rw_id, in_sass, plist, allow_rc = item
                    out_items: list[tuple[CandidateCert, bytes, str]] = []
                    rpipe_local = RewritePipeline(bridge=self.bridge)
                    try:
                        if plist:
                            rres = rpipe_local.run(
                                in_sass,
                                plist,
                                arch=arch,
                                kernel_name=kernel_name,
                                plan=audit_plan,
                                verify=False,
                                parsed_kernel=(seed_parsed_k if in_sass is seed_sass else None),
                            )
                            if rres.final_sass == in_sass or not any(r.applied for r in rres.pass_results):
                                return out_items
                            rw_sass = rres.final_sass
                        else:
                            rw_sass = in_sass
                        rw_cfg: dict[str, Any] | None = None
                        if rw_id in ("rw_l2_sel_stream0_ef_i2", "rw_l2_sel_stream1_ef_i2"):
                            # Preserve original ptxas [B:R:W] scoreboards (0 recycle_stale delta) while
                            # composing selective stream L2::evict_first with SM120 TC interlock2 + flag_rule=alu.
                            rw_cfg = {
                                "keep_barriers": True,
                                "sync_classes": True,
                                "sched2": True,
                                "sched2_lat": "sm120",
                                "sched2_memstall": "table",
                                "sched2_lower": True,
                                "mma_spacing": 2,
                                "mma_acc_latency": 2,
                                "flag_rule": "alu",
                            }
                        elif rw_id == "rw_reg_rescue":
                            # Compacted registers invalidate old frozen SB assignments; re-schedule cleanly!
                            rw_sass = strip_control_codes(rw_sass)
                            rw_cfg = (
                                {
                                    "sync_classes": True,
                                    "wait_policy": True,
                                    "sched2": True,
                                    "sched2_lat": "sm120",
                                    "sched2_memstall": "table",
                                    "sched2_lower": True,
                                    "sb_sm120": "v5",
                                    "sm120_preset": "1",
                                }
                                if arch in ("sm_120", "sm_121a")
                                else {
                                    "sync_classes": True,
                                    "wait_policy": True,
                                    "sched2": True,
                                    "sched2_lat": "sm103a",
                                    "sched2_memstall": "table",
                                    "sched2_lower": True,
                                }
                            )
                        eff_max_reg = (
                            max(cfg.max_regression_pct, 25.0)
                            if rw_id in ("rw_reg_rescue", "rw_l2_sel_stream0_ef_i2", "rw_l2_sel_stream1_ef_i2")
                            else cfg.max_regression_pct
                        )
                        cert_rw, cub_rw = funnel.evaluate_cpu_gates(
                            rw_sass,
                            config=rw_cfg,
                            candidate_id=rw_id,
                            standalone=cfg.standalone,
                            allow_regcount_change=cfg.allow_regcount_change or allow_rc,
                            allow_stale_metadata=cfg.allow_stale_metadata,
                            relocate_metadata=cfg.relocate_metadata,
                            max_regression_pct=eff_max_reg,
                        )
                        if cert_rw.accepted and cub_rw is not None:
                            frozen_rw = funnel.get_cached_frozen_sass(cert_rw.text_sha256) or rw_sass
                            out_items.append((cert_rw, cub_rw, frozen_rw))
                            # Compose reg-rescue (occupancy jump) + L2::evict_first cleanly against cub_rw
                            if rw_id == "rw_reg_rescue" and frozen_rw:
                                try:
                                    l2_res = rpipe_local.run(
                                        frozen_rw,
                                        ["l2-policy:evict-first"],
                                        arch=arch,
                                        kernel_name=kernel_name,
                                        plan=audit_plan,
                                        verify=False,
                                    )
                                    if l2_res.final_sass != frozen_rw and any(r.applied for r in l2_res.pass_results):
                                        cert_rl2, cub_rl2 = funnel.evaluate_cpu_gates(
                                            l2_res.final_sass,
                                            config=None,
                                            candidate_id="rw_reg_rescue_l2_ef",
                                            standalone=cfg.standalone,
                                            allow_regcount_change=False,
                                            allow_stale_metadata=cfg.allow_stale_metadata,
                                            relocate_metadata=cfg.relocate_metadata,
                                            max_regression_pct=eff_max_reg,
                                            template_override=cub_rw,
                                        )
                                        if cert_rl2.accepted and cub_rl2 is not None:
                                            out_items.append((cert_rl2, cub_rl2, funnel.get_cached_frozen_sass(cert_rl2.text_sha256) or l2_res.final_sass))
                                except Exception:
                                    pass
                    except Exception:
                        pass
                    return out_items

                if rw_workers > 1:
                    with ThreadPoolExecutor(max_workers=rw_workers) as pool_exec:
                        f_reuse = pool_exec.submit(_compute_reuse_base)
                        futs = [pool_exec.submit(_eval_rw_bundle, it) for it in immediate_bundles]
                        reuse_base_sass = f_reuse.result()
                        if reuse_base_sass is not None:
                            for it in (
                                ("rw_reuse_inject", reuse_base_sass, [], False),
                                ("rw_l2_ef_reuse", reuse_base_sass, ["l2-policy:evict-first"], False),
                                ("rw_l2_ef_wide_reuse", reuse_base_sass, ["l2-policy:evict-first-wide"], False),
                            ):
                                futs.append(pool_exec.submit(_eval_rw_bundle, it))
                        for f in futs:
                            pool.extend(f.result())
                else:
                    reuse_base_sass = _compute_reuse_base()
                    all_bundles = list(immediate_bundles)
                    if reuse_base_sass is not None:
                        all_bundles.extend([
                            ("rw_reuse_inject", reuse_base_sass, [], False),
                            ("rw_l2_ef_reuse", reuse_base_sass, ["l2-policy:evict-first"], False),
                            ("rw_l2_ef_wide_reuse", reuse_base_sass, ["l2-policy:evict-first-wide"], False),
                        ])
                    for item in all_bundles:
                        pool.extend(_eval_rw_bundle(item))
            except Exception:
                pass

        self._save_checkpoint(
            cfg.checkpoint_path,
            phase="stage1_complete",
            kernel_name=kernel_name,
            arch=arch,
            seed_cost=funnel.seed_cost,
            certs=[c for c, _, _ in pool],
            elapsed_s=time.perf_counter() - t0,
        )

        # 3. Stage 2 — Windowed Micro-Search (M4.7 replay)
        s2_cands: list[WindowSearchCandidate] = []
        remaining = cfg.time_budget_s - (time.perf_counter() - t0)
        if cfg.stage2_enabled and remaining > 1.0:
            # Start Stage 2 from best Stage 1 frozen SASS if available, else seed_sass
            if s1_cands and s1_cands[0].frozen_sass:
                s2_base = s1_cands[0].frozen_sass
                s2_resched_cfg = s1_cands[0].entry.config
            else:
                s2_base = funnel._seed_cubin_frozen_sass or seed_sass
                s2_resched_cfg = None

            s2_res = run_window_search(
                funnel,
                s2_base,
                arch,
                audit_plan=audit_plan,
                strategy=cfg.stage2_strategy,
                beam_width=cfg.stage2_beam_width,
                max_steps=cfg.stage2_max_steps,
                max_windows=cfg.stage2_max_windows,
                top_k=cfg.stage2_top_k,
                time_budget_s=min(remaining * 0.7, max(5.0, remaining - 2.0)),
                seed=cfg.stage2_seed,
                reschedule_config=s2_resched_cfg,
                standalone=cfg.standalone,
                allow_regcount_change=cfg.allow_regcount_change,
                allow_stale_metadata=cfg.allow_stale_metadata,
                max_regression_pct=cfg.max_regression_pct,
                cell_rows_path=cfg.cell_rows_path,
            )
            s2_cands = s2_res.candidates
            for wc in s2_cands:
                pool.append((wc.cert, wc.cubin_bytes, wc.sass_text))

            self._save_checkpoint(
                cfg.checkpoint_path,
                phase="stage2_complete",
                kernel_name=kernel_name,
                arch=arch,
                seed_cost=funnel.seed_cost,
                certs=[c for c, _, _ in pool],
                elapsed_s=time.perf_counter() - t0,
            )

        # Rank all Gate 0-2 passing candidates by lowest cost_cand
        pool.sort(
            key=lambda item: (
                item[0].cost_cand if item[0].cost_cand is not None else float("inf"),
                item[0].candidate_id,
            )
        )

        # 4. Stage 3 — Silicon AB/BA Certification (Gate 3)
        silicon_evals = 0
        best_cert: CandidateCert | None = None
        best_cubin: bytes | None = None
        best_sass: str | None = None
        accepted = False

        if cfg.run_silicon and self.executor is not None and pool:
            best_gain = -1e9
            for cert, cbytes, csass in pool[: max(1, int(cfg.max_silicon_evals))]:
                if (time.perf_counter() - t0) >= cfg.time_budget_s and silicon_evals > 0:
                    break
                g3, abba = funnel.gate3_silicon(
                    cbytes,
                    reps=cfg.abba_reps,
                    min_wins=cfg.abba_min_wins,
                    min_gain_pct=cfg.abba_min_gain_pct,
                    power_mode=cfg.power_mode,
                    warmup_us=cfg.warmup_us,
                    l2_flush_mb=cfg.l2_flush_mb,
                    determinism_runs=cfg.determinism_runs,
                )
                silicon_evals += 1
                cert.gates.append(g3)
                cert.abba = abba
                cert.accepted = g3.ok
                if g3.ok and abba is not None and abba.gain_pct > best_gain:
                    best_gain = abba.gain_pct
                    best_cert = cert
                    best_cubin = cbytes
                    best_sass = csass
                    accepted = True
        elif pool:
            # CPU-only mode (no silicon executor): pick lowest cost-model certified candidate
            best_cert, best_cubin, best_sass = pool[0]
            accepted = best_cert.accepted

        elapsed_s = time.perf_counter() - t0
        best_cost = (
            best_cert.cost_cand
            if (best_cert is not None and best_cert.cost_cand is not None)
            else funnel.seed_cost
        )

        if best_cert is not None and best_cert.abba is not None:
            detail = (
                f"winner={best_cert.candidate_id} ({best_cert.abba.detail}), "
                f"cost {funnel.seed_cost:.1f} -> {best_cost:.1f}"
            )
        elif best_cert is not None:
            detail = (
                f"cpu-best={best_cert.candidate_id}, "
                f"cost {funnel.seed_cost:.1f} -> {best_cost:.1f} (no silicon run)"
            )
        else:
            detail = (
                f"no candidate beat acceptance gates "
                f"(stage1={len(s1_cands)}, stage2={len(s2_cands)}, silicon={silicon_evals})"
            )

        result = TuneResult(
            kernel_name=kernel_name,
            arch=arch,
            seed_cost=funnel.seed_cost,
            best_cost=best_cost,
            best_cubin=best_cubin,
            best_sass=best_sass,
            best_cert=best_cert,
            accepted=accepted,
            stage1_passed=len(s1_cands),
            stage2_passed=len(s2_cands),
            silicon_evaluated=silicon_evals,
            elapsed_s=elapsed_s,
            sm_slice=cfg.sm_slice,
            candidates=[c for c, _, _ in pool],
            detail=detail,
        )

        self._save_checkpoint(
            cfg.checkpoint_path,
            phase="complete",
            kernel_name=kernel_name,
            arch=arch,
            seed_cost=funnel.seed_cost,
            certs=result.candidates,
            elapsed_s=elapsed_s,
        )

        if cfg.output_cubin_path and best_cubin is not None:
            _write_bytes_atomic(Path(cfg.output_cubin_path), best_cubin)
        if cfg.output_cert_path:
            _write_json_atomic(Path(cfg.output_cert_path), result.to_dict())

        return result
