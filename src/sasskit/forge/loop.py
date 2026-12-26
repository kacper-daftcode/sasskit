"""Audit-guided agentic symbolic SASS evolution loop (`ForgeEngineV2`).

Replaces blind `ncu` utilization percentages with crisp silicon-law diagnostics
(`format_audit_feedback`), compiles every candidate deterministically through
`cubit ra --mode full -> cubit asm`, certifies via `CertificationFunnel` Gates 0-3,
and optionally hands off the winning kernel to `TuneOrchestrator`.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sasskit.audit.engine import AuditEngine, AuditReport
from sasskit.backend.cubit_bridge import CubitBridge, canonical_arch
from sasskit.certify.funnel import CandidateCert, CertificationFunnel, GateResult
from sasskit.forge.extract import HotLoopContract, inject_loop_into_template
from sasskit.forge.symbolic import SymbolicCompileResult, compile_symbolic_sass
from sasskit.tune.orchestrator import TuneConfig, TuneOrchestrator, TuneResult

_CODE_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n(.*?)\n```\s*$", re.DOTALL)


@dataclass
class ForgeIteration:
    """Single candidate evaluation within a `ForgeEngineV2` run."""

    iteration: int
    candidate_sass: str
    compile_result: SymbolicCompileResult
    audit_report: AuditReport | None
    cert: CandidateCert | None
    accepted: bool
    feedback_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "iteration": self.iteration,
            "accepted": self.accepted,
            "compile_result": self.compile_result.to_dict(),
            "audit_findings": len(self.audit_report.findings) if self.audit_report else 0,
            "cert": self.cert.to_dict() if self.cert is not None else None,
            "feedback_text": self.feedback_text,
        }


@dataclass
class ForgeResult:
    """Aggregate output from `ForgeEngineV2.run`."""

    best_iteration: int | None
    best_sass: str | None
    best_cubin: bytes | None
    best_cert: CandidateCert | None
    iterations: list[ForgeIteration]
    tuned_result: TuneResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "sasskit-forge-result-1",
            "best_iteration": self.best_iteration,
            "best_cert": self.best_cert.to_dict() if self.best_cert is not None else None,
            "iterations": [it.to_dict() for it in self.iterations],
            "tuned_result": self.tuned_result.to_dict() if self.tuned_result is not None else None,
        }


def _round_up_granule(val: int, granule: int = 8) -> int:
    if val <= 0:
        return granule
    return ((val + granule - 1) // granule) * granule


def _strip_code_fences(text: str) -> str:
    s = text.strip()
    m = _CODE_FENCE_RE.match(s)
    if m:
        return m.group(1)
    return text


def format_audit_feedback(
    audit_report: AuditReport | None,
    compile_result: SymbolicCompileResult | None,
    cert: CandidateCert | None,
) -> str:
    """Produce crisp silicon-level diagnostics for an LLM/agent (replacing blind `ncu` metrics).

    Explicitly surfaces:
    - ``peak_live_r`` vs 8-register hardware granule & RA watermark
    - Gate 0 assembly/OPEX/grid errors & Gate 1 formal legality oracle findings
    - Exact ``FFMA2xIMAD`` collisions, ``cy/EX2``, SM120 Port B share, 6-read RF wall,
      ``COM-003`` over-stalls, ``COM-004`` dead/missing ``.reuse``, TMEM cliffs
    - Cost-model delta and Gate 3 AB/BA silicon numbers
    """
    lines: list[str] = ["=== SILICON DIAGNOSTIC FEEDBACK ==="]

    # 1. Register allocation & compile status
    if compile_result is not None:
        if not compile_result.ok:
            lines.append(f"[COMPILE/RA: FAILED] {compile_result.error}")
            lines.append(
                "  Action: Fix syntax, ensure every read has a dominating write on all paths, "
                "respect pair/quad alignment, and stay <= 253 GPR / 62 UR / 7 P."
            )
        else:
            rc = compile_result.regcount
            pk = compile_result.peak_live_r
            wm = compile_result.watermark_r
            gran_msg = ""
            if rc is not None and pk is not None:
                cur_g = _round_up_granule(rc, 8)
                min_g = _round_up_granule(pk + 2, 8)
                gap = max(0, cur_g - min_g)
                gran_msg = (
                    f" | granule={cur_g}, min_granule(peak+2)={min_g}"
                    + (f" (gap={gap} regs -> opportunity to drop granule)" if gap >= 8 else " (tight fit)")
                )
            lines.append(
                f"[COMPILE/RA: OK] regcount={rc}, watermark_r={wm}, peak_live_r={pk}{gran_msg}"
            )

    # 2. Certification Funnel Gates 0-3 & AB/BA
    if cert is not None:
        status = "ACCEPTED" if cert.accepted else "REJECTED"
        cost_part = ""
        if cert.cost_seed is not None and cert.cost_cand is not None:
            delta_pct = (
                (cert.cost_cand - cert.cost_seed) / cert.cost_seed * 100.0
                if cert.cost_seed > 0.0
                else 0.0
            )
            cost_part = f" | cost: {cert.cost_seed:.1f} -> {cert.cost_cand:.1f} ({delta_pct:+.2f}%)"
        lines.append(f"[CERTIFICATION: {status}] candidate={cert.candidate_id}{cost_part}")
        for g in cert.gates:
            tag = "PASS" if g.ok else "FAIL"
            extra = ""
            if g.gate == "gate1_legality":
                raw = g.metrics.get("scoreboard_raw", 0)
                fraw = g.metrics.get("flow_raw", 0)
                bcell = g.metrics.get("dep_below_cell", 0)
                rflags = g.metrics.get("reuse_flags", 0)
                extra = f" [sb_raw={raw}, flow_raw={fraw}, dep_below_cell={bcell}, reuse_flags={rflags}]"
            lines.append(f"  - {g.gate}: {tag} — {g.detail}{extra}")
        if cert.abba is not None:
            ab = cert.abba
            bit_ok = ab.correctness.bit_exact if ab.correctness else None
            lines.append(
                f"  - AB/BA ({ab.power_mode}): {ab.wins}/{ab.reps} wins, "
                f"{ab.seed_median_us:.3f} us -> {ab.cand_median_us:.3f} us "
                f"({ab.speedup:.4f}x, {ab.gain_pct:+.2f}%), bit_exact={bit_ok}"
            )

    # 3. Silicon-law audit findings (explicit metrics per rule)
    if audit_report is not None:
        if not audit_report.findings:
            lines.append("[AUDIT: CLEAN] 0 silicon-law violations detected.")
        else:
            by_sev = audit_report.summary.get("by_severity", {})
            sev_str = ", ".join(f"{k}={v}" for k, v in by_sev.items())
            lines.append(
                f"[AUDIT: {len(audit_report.findings)} FINDING(S)] ({sev_str}) arch={audit_report.arch}"
            )
            for f in audit_report.findings:
                win_str = f"[{f.window[0]},{f.window[1]})" if f.window else "whole-kernel"
                md = f.metadata
                metric_bits: list[str] = []

                if f.rule_id == "COM-001":
                    metric_bits.append(
                        f"peak_live_r={md.get('peak_live_r')} vs granule={md.get('declared_granule')} "
                        f"-> needed={md.get('needed_granule')} (save {md.get('regs_saved')} regs)"
                    )
                elif f.rule_id == "COM-002":
                    metric_bits.append(
                        f"spills={md.get('spill_count')}, shared={md.get('shared_bytes', 0) // 1024}KB, "
                        f"cliff={md.get('cliff_multiplier')}x"
                    )
                elif f.rule_id == "COM-003":
                    if md.get("kind") == "mov_pipe_flip_raw_hazard":
                        metric_bits.append(
                            f"mov_pipe_flip_raw_hazards={md.get('hazard_count')} "
                            f"(MOV->FFMA={md.get('mov_to_ffma_floor')}c, MOV->IADD3={md.get('mov_to_iadd3_floor')}c)"
                        )
                    else:
                        metric_bits.append(
                            f"excess_stalls=+{md.get('total_excess_cycles')}cy across {md.get('site_count')} site(s)"
                        )
                elif f.rule_id == "COM-004":
                    if md.get("kind") == "rfc_zero_write_snoop_hazard":
                        metric_bits.append(
                            f"rfc_zero_write_snoop={md.get('hazard_count')} hazard(s) "
                            f"(dirty_hit={md.get('dirty_hit_count')}, self_overwrite={md.get('self_overwrite_count')})"
                        )
                    elif md.get("kind") == "d8_predicated_reuse_eviction":
                        metric_bits.append(
                            f"d8_predicated_reuse={md.get('warning_count')} site(s) (@P/@!P clears RFC at 0/32)"
                        )
                    elif md.get("kind") == "dead_reuse":
                        metric_bits.append(
                            f"dead_reuse_Y0={md.get('dead_count')} site(s) (Y=0 kills .reuse 100%)"
                        )
                    else:
                        metric_bits.append(
                            f"missing_reuse={md.get('opportunity_count')} repeated GPR read(s)"
                        )
                elif f.rule_id == "COM-009":
                    metric_bits.append(f"fence.proxy.alias={md.get('count')} site(s) (MEMBAR.SC.SYS+CCTL.IVALL)")
                elif f.rule_id == "COM-010":
                    metric_bits.append(
                        f"sts_to_async_missing_fence_view={md.get('count')} site(s) "
                        f"(insuff_membar_or_bar={md.get('insufficient_membar_or_bar_count')})"
                    )
                elif f.rule_id == "COM-011":
                    if md.get("kind") == "cctl_ivall_in_loop":
                        metric_bits.append(f"cctl_ivall_in_loop={md.get('ivall_count')} (poll={md.get('is_poll_loop')})")
                    else:
                        metric_bits.append(f"dead_dst_atomg={md.get('count')} -> use REDG")
                elif f.rule_id == "COM-012":
                    metric_bits.append(
                        f"imad_wide_conflicts={md.get('total_conflicts')} "
                        f"(EE={md.get('ee_count')}, OO={md.get('oo_count')}, src2_non_dedup={md.get('src2_non_dedup_count')})"
                    )
                elif f.rule_id == "COM-013":
                    metric_bits.append(
                        f"urf_multi_quad={md.get('site_count')} site(s) (max={md.get('max_quads')} quads)"
                    )
                elif f.rule_id == "COM-014":
                    metric_bits.append(
                        f"scoreboard_depbar_kind={md.get('kind')} "
                        f"(count={md.get('hazard_count', md.get('count', md.get('site_count')))})"
                    )
                elif f.rule_id == "COM-015":
                    metric_bits.append(
                        f"ldgsts_bypass_waw={md.get('hazard_count')} hazard(s) (100% SMEM corruption)"
                    )
                elif f.rule_id == "COM-016":
                    metric_bits.append(
                        f"lds_addr_post_fifo_war={md.get('hazard_count')} hazard(s) (missing read_bar Rx)"
                    )
                elif f.rule_id == "COM-017":
                    metric_bits.append(
                        f"pdl_preexit_redundant_fence={md.get('site_count')} site(s) "
                        f"({md.get('fence_count')} fence op(s) before PREEXIT; +397/+502 ns/k)"
                    )
                elif f.rule_id == "COM-018":
                    metric_bits.append(
                        f"non_ftz_ex2_wrapper={md.get('wrapper_count')} site(s) "
                        f"(4-insn FSETP(-126)+FMUL(0.5)+EX2+FMUL -> use ex2.approx.ftz.f32)"
                    )
                elif f.rule_id == "COM-019":
                    metric_bits.append(
                        f"cctl_rml2={md.get('count')} site(s) (dirty_reachable={md.get('dirty_write_reachable')})"
                    )
                elif f.rule_id == "COM-020":
                    metric_bits.append(
                        f"umemsets_{md.get('kind')}={md.get('count')} site(s)"
                    )
                elif f.rule_id == "COM-021":
                    metric_bits.append(
                        f"match_any={md.get('count')} site(s) (worst_u32={md.get('worst_lat_u32_cy')}c)"
                    )
                elif f.rule_id == "COM-022":
                    metric_bits.append(
                        f"atoms_{md.get('kind')}={md.get('count')} site(s)"
                    )
                elif f.rule_id == "COM-023":
                    metric_bits.append(
                        f"ucgabar_full_arrive={md.get('count')} site(s) -> use .relaxed"
                    )
                elif f.rule_id in (
                    "COM-024", "COM-025", "COM-026", "COM-027",
                    "COM-028", "COM-029", "COM-030", "COM-031",
                ):
                    metric_bits.append(
                        f"{md.get('kind')}={md.get('hazard_count', md.get('count', md.get('pool_sum', 1)))}"
                    )
                elif f.rule_id == "S120-007":
                    metric_bits.append(
                        f"stg_cs_ef={md.get('count')} store(s) ({md.get('energy_multiplier')}x pJ/B, "
                        f"{md.get('gddr7_memutil_pct')}% GDDR7 MemUtil)"
                    )
                elif f.rule_id in ("S120-008", "S120-009", "S120-010"):
                    metric_bits.append(
                        f"{md.get('kind')}={md.get('count', md.get('direction'))}"
                    )
                elif f.rule_id == "S103-012":
                    metric_bits.append(
                        f"hoisted_sync_above_sttm={md.get('site_count')} site(s) "
                        f"(trailing_sttm={md.get('trailing_sttm_count')})"
                    )
                elif f.rule_id == "S103-013":
                    metric_bits.append(
                        f"tcgen05_ur_up_latency={md.get('hazard_count')} hazard(s) "
                        f"(5-tier 1/2/8/9/10c + Y=0 at S>=12)"
                    )
                elif f.rule_id in ("S103-014", "S103-015", "S103-016", "S103-017", "S103-018", "S103-019"):
                    metric_bits.append(
                        f"{md.get('kind')}={md.get('hazard_count', md.get('count', md.get('direction')))}"
                    )
                elif f.rule_id == "S120-001":
                    ratio = float(md.get("max_port_b_ratio", 0.0)) * 100.0
                    metric_bits.append(
                        f"Port B share={ratio:.1f}% (>33% wall), "
                        f"LOP3->SGXT={len(md.get('lop3_mask_candidates', ()))}, "
                        f"PRMT->HADD2={len(md.get('prmt_hadd2_candidates', ()))}"
                    )
                elif f.rule_id == "S103-001":
                    metric_bits.append(
                        f"FFMA2xIMAD/HFMA2 collisions={md.get('total_collisions')} "
                        f"(IMAD={md.get('imad_arith_count')}, IMAD.MOV={md.get('imad_mov_count')}, "
                        f"HFMA2={md.get('hfma2_family_count')})"
                    )
                elif f.rule_id == "S103-002":
                    metric_bits.append(
                        f"6-read RF wall sites={md.get('rf_wall_count')}, "
                        f"dead_reuse={len(md.get('dead_reuse_sites', ()))}, "
                        f"UR_hoist={len(md.get('ur_hoist_candidates', {}))}"
                    )
                elif f.rule_id == "S103-003":
                    if md.get("kind") == "ex2_pacing":
                        metric_bits.append(
                            f"pacing={md.get('hw_cy_per_ex2')} cy/EX2 (gold={md.get('gold_hw_cy_per_ex2')} cy/EX2), "
                            f"b2b_S>=6={len(md.get('b2b_s6_indices', ()))}"
                        )
                    else:
                        metric_bits.append(
                            f"MUFU.EX2.BF16x2 count={md.get('count')} "
                            f"(B300 +{md.get('fa_serial_gain_pct', 11.12)}% FA Serial / {md.get('pj_dyn_reduction_pct', -40.5)}% pJ_dyn advisory)"
                        )
                elif f.rule_id == "S103-004":
                    metric_bits.append(
                        f"TMEM kind={md.get('kind')}, stsm_transpose={md.get('stsm_transpose_context')}, "
                        f"rec={md.get('recommendation')}"
                    )

                extra_m = f" [{'; '.join(metric_bits)}]" if metric_bits else ""
                pass_hint = f" (hint: {f.recommended_pass})" if f.recommended_pass else ""
                lines.append(
                    f"  - [{f.rule_id}/{f.severity.upper()}] {win_str} {f.title}{extra_m}: {f.detail}{pass_hint}"
                )

    return "\n".join(lines) + "\n"


def _merge_frozen_ctrl_with_allocated(
    allocated_sass: str,
    frozen_sass: str,
    arch: str,
) -> str:
    """Combine assembled `[B...:S..]` control words from `frozen_sass` with `.reuse` tokens from `allocated_sass`."""
    if ".reuse" not in allocated_sass or ".reuse" in frozen_sass:
        return frozen_sass

    from sasskit.ir.model import _CTRL_RE, _INLINE_LABEL_RE, parse_frozen_sass

    alloc_ks = parse_frozen_sass(allocated_sass, arch=arch)
    frozen_ks = parse_frozen_sass(frozen_sass, arch=arch)
    if not alloc_ks or not frozen_ks:
        return frozen_sass
    ak, fk = alloc_ks[0], frozen_ks[0]
    if not ak.insns or len(fk.insns) < len(ak.insns):
        return frozen_sass

    out_lines: list[str] = [f".entry {ak.name}"]
    for d in fk.directives:
        out_lines.append(f"    {d}")
    for i, a_ins in enumerate(ak.insns):
        f_ins = fk.insns[i]
        for lbl in a_ins.label_before:
            out_lines.append(f"{lbl}:")
        ctrl_str = f_ins.ctrl.format() if f_ins.ctrl is not None else ""
        # Peel any inline label or existing control bracket off a_ins.raw_line
        body = a_ins.raw_line.strip()
        if not body.startswith("["):
            m_inl = _INLINE_LABEL_RE.match(body)
            if m_inl:
                body = m_inl.group(2).strip()
        m_ctrl = _CTRL_RE.match(body)
        if m_ctrl:
            body = m_ctrl.group(6).strip()
        out_lines.append(f"    {ctrl_str} {body}" if ctrl_str else f"    {body}")
    out_lines.append(".endentry")
    return "\n".join(out_lines) + "\n"


def _normalize_ra_for_audit(ra_report: dict[str, Any] | None) -> dict[str, Any] | None:
    """Adapt CLI `ra` report (`full.r.watermark`) to `AuditEngine`'s expected `full.r_watermark` key."""
    if not ra_report:
        return None
    full = ra_report.get("full")
    if isinstance(full, dict) and "r_watermark" not in full and isinstance(full.get("r"), dict):
        wm = full["r"].get("watermark")
        if wm is not None:
            patched = dict(ra_report)
            patched_full = dict(full)
            patched_full["r_watermark"] = int(wm)
            patched["full"] = patched_full
            return patched
    return ra_report


class ForgeEngineV2:
    """Audit-guided symbolic SASS evolution engine over a :class:`HotLoopContract`."""

    def __init__(
        self,
        contract: HotLoopContract,
        arch: str = "sm_120",
        bridge: CubitBridge | None = None,
        funnel: CertificationFunnel | None = None,
        audit_engine: AuditEngine | None = None,
        tune_orchestrator: TuneOrchestrator | None = None,
        *,
        template_bytes: bytes | None = None,
        no_share: bool = False,
        sched_config: dict[str, Any] | None = None,
        allow_regcount_change: bool = True,
        standalone: bool | None = None,
    ) -> None:
        self.contract = contract
        self.arch = canonical_arch(arch or contract.arch)
        if self.arch in ("auto", "unknown"):
            self.arch = "sm_120"
        self.bridge = bridge or CubitBridge()
        self.audit_engine = audit_engine or AuditEngine(bridge=self.bridge)
        self.tune_orchestrator = tune_orchestrator
        self.template_bytes = template_bytes
        self.no_share = no_share
        self.sched_config = dict(sched_config) if sched_config is not None else None
        self.allow_regcount_change = allow_regcount_change
        self.standalone = (template_bytes is None) if standalone is None else standalone

        self._seed_sass = inject_loop_into_template(contract, contract.original_loop_lines)
        self.funnel = funnel

    def _ensure_funnel(self) -> CertificationFunnel:
        if self.funnel is not None:
            return self.funnel
        seed_cubin = self.template_bytes
        if seed_cubin is None:
            seed_cubin, _meta = self.bridge.asm_standalone(
                self._seed_sass,
                arch=self.arch,
            )
        self.funnel = CertificationFunnel(
            self.bridge,
            seed_cubin,
            self._seed_sass,
            self.contract.kernel_name,
            self.arch,
        )
        return self.funnel

    def build_prompt(
        self,
        iteration: int,
        history: list[ForgeIteration],
        *,
        baseline_feedback: str = "",
    ) -> str:
        """Construct structured prompt with `HotLoopContract` and latest silicon audit feedback."""
        c = self.contract
        lines = [
            f"Forge Iteration {iteration} — Kernel `{c.kernel_name}` ({self.arch})",
            f"Target Hot Loop #{c.loop_idx}: insns [{c.body_start}, {c.body_end}), header={c.header_idx} ({c.header_label or 'unnamed'})",
            "Loop Register & Barrier Contract:",
            f"  live_in_r  = {c.live_in_r}",
            f"  live_out_r = {c.live_out_r}",
            f"  live_in_ur = {c.live_in_ur}",
            f"  live_out_ur= {c.live_out_ur}",
            f"  live_in_p  = {c.live_in_p}",
            f"  live_out_p = {c.live_out_p}",
            f"  clobbered_r= {c.clobbered_r}",
            f"  uses_tmem={c.uses_tmem}, active_barriers={c.active_barriers}",
            "Rules: Emit symbolic SASS (never hand-number physical registers or hand-code illegal stalls). "
            "`cubit ra --mode full` allocates registers and `cubit asm` verifies legality.",
        ]
        if not history:
            if baseline_feedback:
                lines.append("")
                lines.append("Baseline Silicon Diagnostics:")
                lines.append(baseline_feedback.strip())
        else:
            lines.append("")
            lines.append(f"Previous Iteration ({history[-1].iteration}) Feedback:")
            lines.append(history[-1].feedback_text.strip())
        return "\n".join(lines) + "\n"

    def _resolve_candidate_sass(self, raw_output: str) -> str:
        cleaned = _strip_code_fences(raw_output)
        # Accept either a complete kernel `.entry ...` or loop-body lines to inject into template
        if re.search(r"^\s*\.(?:entry|func)\s+", cleaned, re.MULTILINE):
            return cleaned if cleaned.endswith("\n") else cleaned + "\n"
        return inject_loop_into_template(self.contract, cleaned.splitlines())

    def _verify_absolute_legality(
        self,
        allocated_sass: str,
        cubin_bytes: bytes | None,
        prior_g1: GateResult,
    ) -> tuple[bool, GateResult]:
        """Fail-closed formal legality check for forged loops whose instruction count changed vs seed."""
        report_src = allocated_sass
        if cubin_bytes is not None and self.bridge.has_func("disassemble_frozen"):
            try:
                kmap = self.bridge.disassemble_frozen(
                    cubin_bytes, kernel=self.contract.kernel_name, arch=self.arch
                )
                report_src = (
                    kmap.get(self.contract.kernel_name)
                    or next(iter(kmap.values()), allocated_sass)
                )
            except Exception:
                report_src = allocated_sass

        try:
            reps = self.bridge.legality_report(
                report_src, config=self.sched_config, flow=True, arch=self.arch
            )
            rep = next((r for r in reps if r.get("kernel") == self.contract.kernel_name), reps[0])
        except Exception:
            return False, prior_g1

        sb = rep.get("scoreboard", {})
        fl = rep.get("flow", {})
        dep = rep.get("dep", {})
        reuse = rep.get("reuse", {})

        sb_raw = int(sb.get("raw", 0))
        sb_war = int(sb.get("war", 0))
        fl_raw = int(fl.get("raw", 0))
        fl_war = int(fl.get("war", 0))
        below_cell = int(dep.get("below_cell", 0))
        reuse_flags = int(reuse.get("flags", 0))
        rt_ok = bool(prior_g1.metrics.get("roundtrip_strict", False))

        clean = (
            rt_ok
            and sb_raw == 0
            and sb_war == 0
            and fl_raw == 0
            and fl_war == 0
            and below_cell == 0
        )
        metrics = dict(prior_g1.metrics)
        metrics.update({
            "legality_ok": clean,
            "verdict": "clean_absolute" if clean else "hazard",
            "scoreboard_raw": sb_raw,
            "scoreboard_war": sb_war,
            "flow_raw": fl_raw,
            "flow_war": fl_war,
            "dep_below_cell": below_cell,
            "reuse_flags": reuse_flags,
        })
        if not clean:
            return False, prior_g1

        return True, GateResult(
            gate="gate1_legality",
            ok=True,
            elapsed_ms=prior_g1.elapsed_ms,
            detail=(
                "legality PASS (forged insn-count change: absolute formal oracle "
                f"sb_raw=0, sb_war=0, flow_raw=0, flow_war=0, dep_below_cell=0, roundtrip_strict={rt_ok})"
            ),
            metrics=metrics,
        )

    def _select_winner(self, iterations: list[ForgeIteration]) -> ForgeIteration | None:
        accepted = [it for it in iterations if it.accepted and it.cert is not None and it.compile_result.cubin_bytes]
        if not accepted:
            return None

        # Prefer silicon AB/BA gain when available
        silicon_wins = [it for it in accepted if it.cert and it.cert.abba is not None]
        if silicon_wins:
            return max(
                silicon_wins,
                key=lambda it: (
                    it.cert.abba.gain_pct if (it.cert and it.cert.abba) else -1e9,
                    -(len(it.audit_report.findings) if it.audit_report else 0),
                    -(it.cert.cost_cand if (it.cert and it.cert.cost_cand is not None) else 1e9),
                ),
            )

        # CPU-only mode: lowest cost_cand, then fewest audit findings, then lowest regcount
        return min(
            accepted,
            key=lambda it: (
                it.cert.cost_cand if (it.cert and it.cert.cost_cand is not None) else float("inf"),
                len(it.audit_report.findings) if it.audit_report else 0,
                it.compile_result.regcount if it.compile_result.regcount is not None else 999,
                it.iteration,
            ),
        )

    def run(
        self,
        candidate_fn: Callable[[str, list[ForgeIteration]], str],
        *,
        max_iters: int = 5,
        run_tune: bool = False,
        tune_config: TuneConfig | None = None,
        max_regression_pct: float = 5.0,
        deduplicate: bool = False,
        run_silicon: bool = True,
    ) -> ForgeResult:
        """Execute up to ``max_iters`` audit-guided symbolic SASS iterations."""
        funnel = self._ensure_funnel()

        # Baseline audit for Iteration 1 prompt
        baseline_sass = funnel._seed_cubin_frozen_sass or self._seed_sass
        baseline_audit = self.audit_engine.audit_sass(
            baseline_sass,
            arch=self.arch,
            source=f"{self.contract.kernel_name}:baseline",
            kernel=self.contract.kernel_name,
        )
        baseline_feedback = format_audit_feedback(baseline_audit, None, None)

        iterations: list[ForgeIteration] = []
        for it_num in range(1, max(1, int(max_iters)) + 1):
            prompt = self.build_prompt(it_num, iterations, baseline_feedback=baseline_feedback)
            raw_candidate = candidate_fn(prompt, list(iterations))
            candidate_sass = self._resolve_candidate_sass(raw_candidate)

            # Step 1: Symbolic RA (`cubit ra --mode full`) + assembly (`cubit asm`)
            compile_res = compile_symbolic_sass(
                candidate_sass,
                arch=self.arch,
                bridge=self.bridge,
                template_bytes=self.template_bytes,
                no_share=self.no_share,
                sched_config=self.sched_config,
            )

            # Step 2: Static silicon-law audit on assembled frozen SASS (or raw SASS on failure)
            audit_report: AuditReport | None = None
            audit_sass_src = candidate_sass
            if compile_res.ok and compile_res.cubin_bytes is not None:
                try:
                    kmap = self.bridge.disassemble_frozen(
                        compile_res.cubin_bytes,
                        kernel=self.contract.kernel_name,
                        arch=self.arch,
                    )
                    frozen_src = (
                        kmap.get(self.contract.kernel_name)
                        or next(iter(kmap.values()), compile_res.allocated_sass)
                    )
                    audit_sass_src = _merge_frozen_ctrl_with_allocated(
                        compile_res.allocated_sass,
                        frozen_src,
                        self.arch,
                    )
                except Exception:
                    audit_sass_src = compile_res.allocated_sass
            elif compile_res.allocated_sass:
                audit_sass_src = compile_res.allocated_sass

            try:
                norm_ra = _normalize_ra_for_audit(compile_res.ra_report)
                ra_map = {self.contract.kernel_name: norm_ra} if norm_ra else None
                audit_report = self.audit_engine.audit_sass(
                    audit_sass_src,
                    arch=self.arch,
                    source=f"{self.contract.kernel_name}:forge_iter_{it_num:02d}",
                    kernel=self.contract.kernel_name,
                    ra_reports=ra_map,
                )
            except Exception:
                audit_report = None

            # Step 3: Certification Funnel Gates 0-2 (and Gate 3 when executor is attached)
            cert: CandidateCert | None = None
            accepted = False
            if compile_res.ok:
                cid = f"forge_iter_{it_num:02d}"
                if funnel.executor is not None and run_silicon:
                    cert, _cubin = funnel.certify(
                        compile_res.allocated_sass,
                        config=self.sched_config,
                        candidate_id=cid,
                        allow_regcount_change=self.allow_regcount_change,
                        standalone=self.standalone,
                        max_regression_pct=max_regression_pct,
                        deduplicate=deduplicate,
                    )
                else:
                    cert, _cubin = funnel.evaluate_cpu_gates(
                        compile_res.allocated_sass,
                        config=self.sched_config,
                        candidate_id=cid,
                        allow_regcount_change=self.allow_regcount_change,
                        standalone=self.standalone,
                        max_regression_pct=max_regression_pct,
                        deduplicate=deduplicate,
                    )

                # When a forged algorithm changes instruction count vs seed, `legality_diff`
                # returns `not_comparable`; certify fail-closed via the absolute formal oracle
                # (0 RAW, 0 WAR, 0 flow RAW/WAR, 0 dep_below_cell, roundtrip_strict=True).
                if not cert.accepted and len(cert.gates) == 2 and cert.gates[1].gate == "gate1_legality":
                    g1 = cert.gates[1]
                    if g1.metrics.get("not_comparable") and g1.metrics.get("roundtrip_strict", False):
                        abs_ok, abs_gate = self._verify_absolute_legality(
                            compile_res.allocated_sass,
                            compile_res.cubin_bytes,
                            g1,
                        )
                        if abs_ok:
                            cert.gates[1] = abs_gate
                            g2 = funnel.gate2_cost_triage(
                                compile_res.allocated_sass,
                                compile_res.cubin_bytes,
                                cert.text_sha256,
                                max_regression_pct=max_regression_pct,
                                deduplicate=deduplicate,
                            )
                            cert.gates.append(g2)
                            c_cand = g2.metrics.get("cost_cand")
                            cert.cost_cand = float(c_cand) if c_cand is not None else None
                            cert.accepted = g2.ok
                            if cert.accepted and funnel.executor is not None and run_silicon and compile_res.cubin_bytes:
                                g3, abba = funnel.gate3_silicon(compile_res.cubin_bytes)
                                cert.gates.append(g3)
                                cert.abba = abba
                                cert.accepted = g3.ok

                accepted = bool(cert.accepted)

            feedback = format_audit_feedback(audit_report, compile_res, cert)
            iterations.append(
                ForgeIteration(
                    iteration=it_num,
                    candidate_sass=compile_res.allocated_sass if compile_res.ok else candidate_sass,
                    compile_result=compile_res,
                    audit_report=audit_report,
                    cert=cert,
                    accepted=accepted,
                    feedback_text=feedback,
                )
            )

        winner = self._select_winner(iterations)
        best_iter = winner.iteration if winner is not None else None
        best_sass = winner.candidate_sass if winner is not None else None
        best_cubin = winner.compile_result.cubin_bytes if winner is not None else None
        best_cert = winner.cert if winner is not None else None

        # Step 4: Optional handoff of best winner to `TuneOrchestrator`
        tuned_result: TuneResult | None = None
        if run_tune and self.tune_orchestrator is not None and best_cubin is not None:
            t_cfg = tune_config or TuneConfig(
                arch=self.arch,
                kernel_name=self.contract.kernel_name,
                standalone=self.standalone,
                allow_regcount_change=self.allow_regcount_change,
                run_silicon=self.tune_orchestrator.executor is not None,
            )
            win_plan = (
                winner.audit_report.plans.get(self.contract.kernel_name)
                if (winner and winner.audit_report)
                else None
            )
            tuned_result = self.tune_orchestrator.tune(
                best_cubin,
                best_sass,
                config=t_cfg,
                audit_plan=win_plan,
            )

        return ForgeResult(
            best_iteration=best_iter,
            best_sass=best_sass,
            best_cubin=best_cubin,
            best_cert=best_cert,
            iterations=iterations,
            tuned_result=tuned_result,
        )
