"""Predictive Performance Models & Empirical State-Space Dynamics for Blackwell SASS.

Zero heavy dependencies for ALL inference and model loading (100% pure Python 3.11+ stdlib).
``numpy`` is imported lazily ONLY inside training routines (``PairwiseLearnedPredictor.fit``
and ``fit_empirical_state_models``), keeping ``sasskit``'s core strictly stdlib-only.

Implements:
1. ``CycleOnlyPredictor``        — classical cycle-minimization baseline.
2. ``InsnCountPredictor``        — instruction-count baseline.
3. ``AdditiveEnergyPredictor``   — naive additive pJ/op baseline.
4. ``PhysicsDVFSPredictor``      — calibrated nonlinear V^2(f) TDP-wall + 2-bank RF + 128b URF
                                   + Michaelis-Menten occupancy + B300 15/16 TC stretcher.
5. ``PairwiseLearnedPredictor``  — PhysicsDVFS prior + antisymmetric Ridge + shallow GBDT
                                   residual with bootstrap ensemble uncertainty & OOD abstention.
6. ``FittedStateModel`` & ``GovernorStateModelV2`` — empirical & continuous-excess-power DVFS
                                   governor dynamics (SM120 2nd-order PID / B300 2-stage droop).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from sasskit.audit.engine import default_rules_dir
from sasskit.physics.features import feature_diff


@dataclass
class PredictionResult:
    pred_log_ratio: float  # predicted log(T_cand / T_base); <0 means cand is faster!
    pred_pct_change: float
    uncertainty_log: float
    abstain_to_base: bool
    model_name: str
    components: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BasePredictor:
    name: str = "base"

    def predict_pair(self, cand_feats: dict[str, float], base_feats: dict[str, float]) -> PredictionResult:
        raise NotImplementedError


class CycleOnlyPredictor(BasePredictor):
    """Baseline 1: Minimizing estimated SM cycles."""

    name = "cycle_only"

    def predict_pair(self, cand_feats: dict[str, float], base_feats: dict[str, float]) -> PredictionResult:
        d = cand_feats["c_log_est_cycles"] - base_feats["c_log_est_cycles"]
        return PredictionResult(
            pred_log_ratio=d,
            pred_pct_change=(math.exp(d) - 1.0) * 100.0,
            uncertainty_log=0.05,
            abstain_to_base=False,
            model_name=self.name,
            components={"d_log_est_cycles": d},
        )


class InsnCountPredictor(BasePredictor):
    """Baseline 2: Minimizing loop instruction count."""

    name = "insn_count"

    def predict_pair(self, cand_feats: dict[str, float], base_feats: dict[str, float]) -> PredictionResult:
        d = math.log(max(cand_feats["c_n_insns_loop"], 1.0)) - math.log(max(base_feats["c_n_insns_loop"], 1.0))
        return PredictionResult(
            pred_log_ratio=d,
            pred_pct_change=(math.exp(d) - 1.0) * 100.0,
            uncertainty_log=0.10,
            abstain_to_base=False,
            model_name=self.name,
            components={"d_log_insns": d},
        )


class AdditiveEnergyPredictor(BasePredictor):
    """Baseline 3: Pure additive dynamic energy difference delta log(pJ_dyn)."""

    name = "additive_pj"

    def predict_pair(self, cand_feats: dict[str, float], base_feats: dict[str, float]) -> PredictionResult:
        d = cand_feats["t_log_total_pj_dyn"] - base_feats["t_log_total_pj_dyn"]
        return PredictionResult(
            pred_log_ratio=d,
            pred_pct_change=(math.exp(d) - 1.0) * 100.0,
            uncertainty_log=0.08,
            abstain_to_base=False,
            model_name=self.name,
            components={"d_log_pj": d},
        )


@dataclass
class PhysicsDVFSParams:
    """Calibrated physical parameters for SM120 RTX PRO 6000 (400 W) & B300 sm_103a (1,100 W)."""

    arch: str = "sm120"
    p_cap_w: float = 400.0
    p_static_w: float = 115.0
    p_ctx_0_w: float = 76.0
    p_clk_boost_w: float = 39.0
    p_leak_w_per_c: float = 0.65
    t_ref_c: float = 32.0
    tdp_mhz_per_c: float = -4.5
    f_boost_mhz: float = 2880.0
    dvfs_gamma: float = 0.52
    use_v2f_curve: bool = True
    v2_min: float = 0.605
    f_floor_mhz: float = 1200.0
    v2_exp_p: float = 6.0
    has_tc_stretcher: bool = False
    occ_w_half_compute: float = 2.80
    occ_w_half_attn: float = 5.10
    pj_to_watts_scale: float = 1.95
    mem_rail_scale: float = 0.12
    rf_bank_weight: float = 0.85
    pipe_serial_weight: float = 0.35
    mio_queue_weight: float = 0.25
    yield_shfl_bonus: float = -0.09
    deferred_drain_penalty: float = 0.12
    hmma_y1_bonus: float = -0.05
    tc_hw_cadence_cy: float = 16.0
    tcgen05_cadence_cy: float = 64.0
    b300_ldg_na_bypass_penalty: float = 0.0
    b300_mufu_bf16x2_penalty: float = 0.0
    tc_interlock_s02_alu_bonus: float = -0.020
    qmma_tdp_interlock_penalty: float = 0.056
    tc_mid_stall_s11_penalty: float = 0.008
    occ_sat_warps_per_smsp: float = 4.0
    occ_latency_alpha: float = 0.72
    l2_ef_stream_bonus: float = -0.015
    l2_ef_tc_selective_bonus: float = -0.018
    l2_ef_tc_thrash_penalty: float = 0.45
    shadow_theft_alpha: float = 0.14
    gov_tdp_blend: float = 0.35
    # RD13 Wave 9 certified parameters (backwards-compatible defaults for calibrated JSON models)
    usetmaxreg_spin_leak_w: float = 44.07
    usetmaxreg_spin_slowdown_frac: float = 0.0302
    tma_g2s_port_b_per_cy: float = 31.8

    @classmethod
    def b300_default(cls) -> "PhysicsDVFSParams":
        """RedTeam-R + RD13 certified B300 SXM6 AC (``sm_103a``, 148 SMs, 1,100 W TDP) parameters."""
        return cls(
            arch="sm103a",
            p_cap_w=1100.0,
            p_static_w=240.0,
            p_ctx_0_w=240.0,
            p_clk_boost_w=0.0,
            p_leak_w_per_c=0.85,
            t_ref_c=29.0,
            tdp_mhz_per_c=-0.22,
            f_boost_mhz=2032.0,
            v2_min=0.675,
            f_floor_mhz=914.0,
            v2_exp_p=4.5,
            has_tc_stretcher=True,
            occ_w_half_compute=1.70,
            occ_w_half_attn=6.20,
            pj_to_watts_scale=1.10,
            tc_hw_cadence_cy=8.0,
            tcgen05_cadence_cy=64.0,
            b300_ldg_na_bypass_penalty=0.055,
            b300_mufu_bf16x2_penalty=-0.105,  # RD11 CC-B300-2e: +11.12% FA Serial throughput flip (-40.5..-55.5% pJ_dyn)
            usetmaxreg_spin_leak_w=21.12,     # RD13 II-8: +21.12 W (1 CTA) / +29.63 W (2 CTAs) / +13.76 W active FFMA
            usetmaxreg_spin_slowdown_frac=0.015,
            tma_g2s_port_b_per_cy=125.9,      # RD13 HH-B300-3c: 4x SM120 (4:1 G2S:S2G), 1 row/cy * min(box_w, 128 B)
        )

    def p_base_w(self, temp_c: float, f_mhz: float) -> float:
        dt = max(-10.0, float(temp_c) - self.t_ref_c)
        f_ratio = max(0.30, min(1.05, float(f_mhz) / max(self.f_boost_mhz, 1.0)))
        return self.p_ctx_0_w + self.p_leak_w_per_c * dt + self.p_clk_boost_w * (f_ratio ** 1.8)

    def v2_rel(self, f_mhz: float) -> float:
        denom = max(1.0, self.f_boost_mhz - self.f_floor_mhz)
        u = max(0.0, (float(f_mhz) - self.f_floor_mhz) / denom)
        return self.v2_min + (1.0 - self.v2_min) * (u ** self.v2_exp_p)

    def occ_power_scale(self, warps_sm: float, *, w_ref: float = 16.0, high_latency: bool = False) -> float:
        wh = self.occ_w_half_attn if high_latency else self.occ_w_half_compute
        w = max(1.0, float(warps_sm))
        return (w / (w + wh)) / (w_ref / (w_ref + wh))

    def b300_stretcher_factor(self, f_nvml_mhz: float, *, has_tc: bool = False) -> float:
        """B300 15/16 TC clock-stretcher with RD10 X5 tightened ~1,690-1,790 MHz disengagement knee."""
        if not (self.has_tc_stretcher and has_tc):
            return 1.0
        if f_nvml_mhz >= 1790.0:
            return 15.0 / 16.0
        if f_nvml_mhz <= 1690.0:
            return 0.996
        frac = (f_nvml_mhz - 1690.0) / (1790.0 - 1690.0)
        return 0.996 - frac * (0.996 - (15.0 / 16.0))

    def solve_steady_clock_mhz(
        self,
        p_dyn_boost_w: float,
        *,
        p_cap_w: float | None = None,
        temp_c: float = 55.0,
        tdp_enforcement: float = 1.0,
        has_tc: bool = False,
    ) -> float:
        cap = float(self.p_cap_w if p_cap_w is None else p_cap_w)
        p_avail_boost = max(40.0, cap - self.p_base_w(temp_c, self.f_boost_mhz))
        if p_dyn_boost_w <= p_avail_boost or tdp_enforcement <= 0.0:
            f_nvml = self.f_boost_mhz
        elif not self.use_v2f_curve:
            ratio = (p_avail_boost / max(p_dyn_boost_w, 1e-6)) ** self.dvfs_gamma
            eff_r = 1.0 - tdp_enforcement * (1.0 - ratio)
            f_nvml = self.f_boost_mhz * max(0.35, min(1.0, eff_r))
        else:
            lo, hi = 0.35 * self.f_boost_mhz, self.f_boost_mhz
            for _ in range(32):
                mid = 0.5 * (lo + hi)
                p_avail = max(40.0, cap - self.p_base_w(temp_c, mid))
                if (mid / self.f_boost_mhz) * self.v2_rel(mid) < (p_avail / max(p_dyn_boost_w, 1e-6)):
                    lo = mid
                else:
                    hi = mid
            f_steady = 0.5 * (lo + hi)
            f_nvml = self.f_boost_mhz - tdp_enforcement * (self.f_boost_mhz - f_steady)
        return f_nvml * self.b300_stretcher_factor(f_nvml, has_tc=has_tc)


class PhysicsDVFSPredictor(BasePredictor):
    """Analytical Coupled Physics Model: Wall-Clock Time = Cycles(RF, URF, Pipe) / f_DVFS(P_dyn, TDP, h_t)."""

    name = "physics_dvfs"

    def __init__(self, params: PhysicsDVFSParams | None = None):
        self.p = params or PhysicsDVFSParams()

    def _effective_cycles_and_clock(self, feats: dict[str, float]) -> tuple[float, float, float]:
        p = self.p
        raw_stall_sum = max(1.0, feats["c_stall_sum"])
        hmma_cnt = feats.get("c_hmma_count", 0.0)
        hmma_st = feats.get("c_hmma_stall_sum", 0.0)
        tc5_cnt = feats.get("c_tcgen05_count", 0.0)
        warp_tc_cnt = max(0.0, hmma_cnt - tc5_cnt)
        warp_tc_st = max(0.0, hmma_st - feats.get("c_tcgen05_stall_sum", 0.0))
        if warp_tc_cnt >= 4.0:
            base_cy = max(raw_stall_sum, p.tc_hw_cadence_cy * warp_tc_cnt)
        elif warp_tc_cnt > 0.0 and warp_tc_st < p.tc_hw_cadence_cy * warp_tc_cnt:
            base_cy = max(1.0, raw_stall_sum - warp_tc_st + p.tc_hw_cadence_cy * warp_tc_cnt)
        else:
            base_cy = raw_stall_sum
        rf_cy = p.rf_bank_weight * feats["c_rf_extra_bank_cy"] + 0.85 * feats.get("c_imad_wide_same_parity", 0.0)
        urf_cy = feats["c_urf_quad_excess_cy"]
        pipe_cy = p.pipe_serial_weight * feats["c_same_pipe_serial_rate"] * feats["c_n_insns_loop"]
        mio_cy = p.mio_queue_weight * feats.get("c_mio_queue_excess_cy", 0.0)
        y0_s01_cy = feats.get("c_y0_s01_floor_excess_cy", 0.0)
        sts128_cy = feats.get("c_sts128_throttle_run_cy", 0.0)
        ldtm16_cy = feats.get("c_ldtm_16x256b_excess_cy", 0.0)
        eff_cy = max(1.0, base_cy + rf_cy + urf_cy + pipe_cy + mio_cy + y0_s01_cy + sts128_cy + ldtm16_cy)

        shfl_y0_factor = 1.0
        if feats["w_shfl_ffma_coexist"] > 0.5:
            shfl_y0_factor = math.exp(p.yield_shfl_bonus * feats["w_ffma_y0_frac"])
        drain_factor = math.exp(p.deferred_drain_penalty * feats.get("w_bar_before_drain", 0.0))
        has_tc = feats.get("w_has_tc", 0.0)
        has_warp_tc = 1.0 if warp_tc_cnt > 0.5 else 0.0
        hmma_y1_factor = math.exp(p.hmma_y1_bonus * feats["w_hmma_y1_frac"] * has_warp_tc)

        eff_warps_sm = feats.get(
            "w_eff_warps_per_sm",
            max(1.0, feats["w_ctas_per_sm"] * feats["w_active_warps"]),
        )
        warps_per_smsp = max(0.25, eff_warps_sm / 4.0)
        smsp_multiwarp = min(1.0, max(0.0, warps_per_smsp - 1.0))

        interlock_s02 = feats.get("w_hmma_interlock_s02_frac", 0.0)
        mid_stall_s11 = feats.get("w_hmma_mid_stall_frac", 0.0)
        alu_y0 = feats.get("w_alu_y0_frac", 0.0)
        qmma_frac = feats.get("w_qmma_frac", 0.0)
        steady_reg = feats.get("h_regime_steady", 0.0)
        tc_interlock_log = has_warp_tc * (
            p.tc_interlock_s02_alu_bonus * interlock_s02 * (0.20 + 0.80 * alu_y0) * smsp_multiwarp
            + p.qmma_tdp_interlock_penalty * interlock_s02 * (0.20 + 0.80 * alu_y0) * qmma_frac * steady_reg * smsp_multiwarp
            + p.tc_mid_stall_s11_penalty * mid_stall_s11
        )
        tc_interlock_factor = math.exp(tc_interlock_log)

        ef_frac = feats.get("t_ldg_ef_frac", 0.0)
        ldg_na_bare_frac = feats.get("t_ldg_na_bare_frac", 0.0)
        mem_share = feats.get("t_mem_pj_share", 0.0)
        l2_ef_share = ef_frac * mem_share
        if has_tc > 0.5:
            if ef_frac > 0.75:
                l2_ef_log = p.l2_ef_tc_thrash_penalty * l2_ef_share
            else:
                l2_ef_log = p.l2_ef_tc_selective_bonus * l2_ef_share
        else:
            eff_ef = max(0.0, ef_frac - ldg_na_bare_frac) if p.b300_ldg_na_bypass_penalty > 0.0 else ef_frac
            l2_ef_log = p.l2_ef_stream_bonus * eff_ef * mem_share
        l2_ef_factor = math.exp(l2_ef_log)

        ldg_na_factor = (
            math.exp(p.b300_ldg_na_bypass_penalty * ldg_na_bare_frac * (1.0 - 0.5 * has_tc))
            if (p.b300_ldg_na_bypass_penalty > 0.0 and ldg_na_bare_frac > 0.0)
            else 1.0
        )
        mufu_bf16x2_frac = feats.get("c_mufu_ex2_bf16x2_frac", 0.0)
        mufu_bf16x2_factor = (
            math.exp(p.b300_mufu_bf16x2_penalty * mufu_bf16x2_frac)
            if (p.b300_mufu_bf16x2_penalty != 0.0 and mufu_bf16x2_frac > 0.0)
            else 1.0
        )

        hide_eff = 1.0 - math.exp(-warps_per_smsp / max(0.5, p.occ_sat_warps_per_smsp))
        mem_pressure = min(
            1.0,
            0.40 + 0.60 * mem_share + 0.30 * feats.get("c_wait_frac", 0.0),
        )
        occ_exp = p.occ_latency_alpha * mem_pressure * (1.0 - 0.55 * has_tc)
        occ_factor = (1.0 / max(0.05, hide_eff)) ** occ_exp

        core_cy = eff_cy * shfl_y0_factor * hmma_y1_factor * drain_factor * occ_factor
        spin_cnt = feats.get("c_usetmaxreg_ungated_spin_count", 0.0)
        spin_slow_factor = (1.0 + p.usetmaxreg_spin_slowdown_frac) if spin_cnt > 0.5 else 1.0
        eff_cy = core_cy * tc_interlock_factor * l2_ef_factor * ldg_na_factor * mufu_bf16x2_factor * spin_slow_factor

        raw_total_pj = max(1.0, feats["t_total_pj_dyn_k"] * 1000.0)
        core_pj = raw_total_pj * max(0.0, 1.0 - mem_share)
        mem_pj = raw_total_pj * mem_share * p.mem_rail_scale
        if has_tc > 0.5 and ef_frac > 0.75:
            mem_pj *= 1.0 + 0.5 * max(0.0, l2_ef_log)
        elif has_tc <= 0.5:
            mem_pj *= 1.0 - 0.15 * ef_frac
        raw_shadow_pj = feats["w_shadow_theft_pj_k"] * 1000.0 * has_tc
        mem_in_shadow = raw_total_pj * mem_share * 1.40
        shadow_pj = max(0.0, raw_shadow_pj - mem_in_shadow) + min(raw_shadow_pj, mem_in_shadow) * p.mem_rail_scale
        high_lat_dep = (mem_share > 0.30) or (feats.get("c_pipe_xu_frac", 0.0) > 0.08)
        occ_pwr = p.occ_power_scale(eff_warps_sm, w_ref=16.0, high_latency=high_lat_dep)
        if tc5_cnt > 0.0:
            tc_pj_raw = raw_total_pj * feats.get("t_tc_pj_share", 0.0)
            warp_core_pj = max(0.0, core_pj - tc_pj_raw)
            utch_c = feats.get("c_utchmma_count", 0.0)
            utcq_c = feats.get("c_utcqmma_count", 0.0)
            other_tc5 = max(0.0, tc5_cnt - utch_c - utcq_c)
            tc5_hw_cy = max(
                1.0,
                p.tcgen05_cadence_cy * utch_c
                + (2.0 * p.tcgen05_cadence_cy) * utcq_c
                + p.tcgen05_cadence_cy * other_tc5,
            )
            p_tc_boost = (tc_pj_raw / max(core_cy, tc5_hw_cy)) * p.pj_to_watts_scale
            p_warp_boost = ((warp_core_pj + mem_pj + p.shadow_theft_alpha * shadow_pj) / core_cy) * p.pj_to_watts_scale * occ_pwr
            p_dyn_boost = p_tc_boost + p_warp_boost
        else:
            pj_per_cy = (core_pj + mem_pj + p.shadow_theft_alpha * shadow_pj) / core_cy
            p_dyn_boost = pj_per_cy * p.pj_to_watts_scale * occ_pwr
        if spin_cnt > 0.5:
            p_dyn_boost += float(feats.get("t_usetmaxreg_spin_leak_w", p.usetmaxreg_spin_leak_w))

        steady = feats["h_regime_steady"]
        gov = feats["h_gov_fast"]
        tdp_enforcement = min(1.0, max(0.0, 0.85 * steady + 0.55 * gov))
        temp_c = feats.get("h_temp_start_c", 35.0) + 25.0 * max(steady, feats.get("h_gov_slow", 0.0))
        eff_clock = p.solve_steady_clock_mhz(
            p_dyn_boost,
            p_cap_w=feats.get("h_power_cap_w", p.p_cap_w),
            temp_c=temp_c,
            tdp_enforcement=tdp_enforcement,
            has_tc=(has_tc > 0.5),
        )
        return eff_cy, eff_clock, p_dyn_boost

    def predict_pair(self, cand_feats: dict[str, float], base_feats: dict[str, float]) -> PredictionResult:
        c_v, f_v, p_v = self._effective_cycles_and_clock(cand_feats)
        c_b, f_b, p_b = self._effective_cycles_and_clock(base_feats)
        d_log_c = math.log(c_v / c_b)
        d_log_f = math.log(f_v / f_b)
        d_log_t = d_log_c - d_log_f
        return PredictionResult(
            pred_log_ratio=d_log_t,
            pred_pct_change=(math.exp(d_log_t) - 1.0) * 100.0,
            uncertainty_log=0.04,
            abstain_to_base=False,
            model_name=self.name,
            components={
                "d_log_cycles": d_log_c,
                "d_log_clock": d_log_f,
                "p_dyn_cand_w": p_v,
                "p_dyn_base_w": p_b,
                "f_cand_mhz": f_v,
                "f_base_mhz": f_b,
            },
        )


# ---------------- Shallow Regression Tree & GBDT (Pure-Python Inference, Lazy NumPy Fit) ----------------


@dataclass
class _TreeNode:
    is_leaf: bool
    value: float = 0.0
    feat_idx: int = -1
    thresh: float = 0.0
    left: "_TreeNode | None" = None
    right: "_TreeNode | None" = None


class _ShallowRegTree:
    """Depth-limited L2-regularized regression tree (pure-Python inference, numpy fit)."""

    def __init__(self, max_depth: int = 2, min_samples_leaf: int = 3, reg_lambda: float = 2.0):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.reg_lambda = reg_lambda
        self.root: _TreeNode | None = None

    def _leaf_val(self, y: Any) -> float:
        return float(y.sum() / (len(y) + self.reg_lambda))

    def _gain(self, y: Any) -> float:
        s = float(y.sum())
        return (s * s) / (len(y) + self.reg_lambda)

    def _build(self, X: Any, y: Any, depth: int) -> _TreeNode:
        import numpy as np

        n = len(y)
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf or float(np.std(y)) < 1e-8:
            return _TreeNode(is_leaf=True, value=self._leaf_val(y))

        base_gain = self._gain(y)
        best_score = 0.0
        best_feat = -1
        best_thresh = 0.0
        n_feats = X.shape[1]

        for j in range(n_feats):
            col = X[:, j]
            uniq = np.unique(col)
            if len(uniq) < 2:
                continue
            if len(uniq) > 12:
                thresholds = np.quantile(uniq, np.linspace(0.1, 0.9, 9))
            else:
                thresholds = 0.5 * (uniq[:-1] + uniq[1:])
            for th in thresholds:
                left_m = col <= th
                n_l = int(np.sum(left_m))
                n_r = n - n_l
                if n_l < self.min_samples_leaf or n_r < self.min_samples_leaf:
                    continue
                score = self._gain(y[left_m]) + self._gain(y[~left_m]) - base_gain
                if score > best_score + 1e-10:
                    best_score = score
                    best_feat = j
                    best_thresh = float(th)

        if best_feat < 0:
            return _TreeNode(is_leaf=True, value=self._leaf_val(y))
        left_m = X[:, best_feat] <= best_thresh
        return _TreeNode(
            is_leaf=False,
            feat_idx=best_feat,
            thresh=best_thresh,
            left=self._build(X[left_m], y[left_m], depth + 1),
            right=self._build(X[~left_m], y[~left_m], depth + 1),
        )

    def fit(self, X: Any, y: Any) -> "_ShallowRegTree":
        self.root = self._build(X, y, 0)
        return self

    def predict_one(self, row: Sequence[float]) -> float:
        node = self.root
        assert node is not None
        while not node.is_leaf:
            node = node.left if row[node.feat_idx] <= node.thresh else node.right  # type: ignore[assignment]
        return node.value

    def predict(self, X: Any) -> Any:
        import numpy as np

        assert self.root is not None
        return np.array([self.predict_one(X[i]) for i in range(len(X))], dtype=np.float64)


class PairwiseLearnedPredictor(BasePredictor):
    """Hybrid Physics-Prior + Learned Pairwise Residual Model (pure-Python inference, lazy numpy fit)."""

    name = "physics_learned_hybrid"

    def __init__(
        self,
        *,
        physics_prior: PhysicsDVFSPredictor | None = None,
        ridge_alpha: float = 15.0,
        gbdt_trees: int = 18,
        gbdt_lr: float = 0.12,
        n_boot_ensemble: int = 8,
        abstain_sigma: float = 0.12,
        seed: int = 20261213,
    ):
        self.prior = physics_prior or PhysicsDVFSPredictor()
        self.ridge_alpha = ridge_alpha
        self.gbdt_trees = gbdt_trees
        self.gbdt_lr = gbdt_lr
        self.n_boot_ensemble = n_boot_ensemble
        self.abstain_sigma = abstain_sigma
        self.seed = seed

        self.feature_names: list[str] = []
        self.mu: list[float] | None = None
        self.sigma: list[float] | None = None
        self.ridge_models: list[tuple[list[float], float]] = []
        self.gbdt_ensembles: list[list[_ShallowRegTree]] = []
        self.prior_weight: float = 1.0
        self.fitted: bool = False

    COMPACT_BASIS: tuple[str, ...] = (
        "d_c_log_est_cycles",
        "d_c_rf_extra_bank_cy_per_insn",
        "d_c_imad_wide_same_parity",
        "d_c_urf_quad_excess_cy",
        "d_c_same_pipe_serial_rate",
        "d_c_good_as_overlap_rate",
        "d_t_log_total_pj_dyn",
        "d_t_pj_per_cycle",
        "d_t_rfc_flushes_y0",
        "d_t_udp_to_vec_ratio",
        "d_t_ldg_ef_frac",
        "d_w_ffma_y0_frac",
        "d_w_log_occ_warps",
        "d_w_bar_before_drain",
        "d_w_shadow_theft_per_cy",
        "inter_d_log_pj_x_tdp",
        "inter_d_log_cyc_x_tdp",
        "inter_d_shadow_x_tdp",
        "inter_d_tc_s02_alu",
        "inter_d_qmma_s02_x_steady",
        "inter_d_l2_ef_x_tc_full",
    )

    def _vectorize(self, pairs: Sequence[tuple[dict[str, float], dict[str, float]]]) -> tuple[Any, Any]:
        import numpy as np

        diffs = [feature_diff(c, b) for c, b in pairs]
        if not self.feature_names:
            self.feature_names = [k for k in self.COMPACT_BASIS if k in diffs[0]]
        X = np.array([[d.get(k, 0.0) for k in self.feature_names] for d in diffs], dtype=np.float64)
        priors = np.array([self.prior.predict_pair(c, b).pred_log_ratio for c, b in pairs], dtype=np.float64)
        return X, priors

    def _fit_ridge(self, X: Any, y: Any, alpha: float) -> tuple[Any, float]:
        import numpy as np

        p = X.shape[1]
        A = X.T @ X + alpha * np.eye(p, dtype=np.float64)
        w = np.linalg.solve(A, X.T @ y)
        return w, 0.0

    def fit(
        self,
        pairs: Sequence[tuple[dict[str, float], dict[str, float]]],
        y_log_ratios: Sequence[float],
        *,
        use_physics_prior: bool = True,
    ) -> "PairwiseLearnedPredictor":
        import numpy as np

        self.feature_names = []
        aug_pairs: list[tuple[dict[str, float], dict[str, float]]] = []
        aug_y: list[float] = []
        for (c, b), yv in zip(pairs, y_log_ratios):
            aug_pairs.append((c, b))
            aug_y.append(float(yv))
            aug_pairs.append((b, c))
            aug_y.append(-float(yv))

        X_raw, priors = self._vectorize(aug_pairs)
        y = np.asarray(aug_y, dtype=np.float64)
        mu_arr = np.zeros(X_raw.shape[1], dtype=np.float64)
        sigma_arr = np.sqrt(np.mean(np.square(X_raw), axis=0))
        sigma_arr = np.where(sigma_arr < 1e-6, 1.0, sigma_arr)
        self.mu = [float(v) for v in mu_arr]
        self.sigma = [float(v) for v in sigma_arr]
        X = np.clip(X_raw / sigma_arr, -6.0, 6.0)

        if use_physics_prior and float(np.dot(priors, priors)) > 1e-8:
            lam_p = 2.0
            pw = float((np.dot(priors, y) + lam_p * 1.0) / (np.dot(priors, priors) + lam_p))
            self.prior_weight = float(np.clip(pw, 0.70, 1.20))
        else:
            self.prior_weight = 0.0

        resid = y - self.prior_weight * priors

        rng = np.random.default_rng(self.seed)
        self.ridge_models = []
        self.gbdt_ensembles = []
        n_orig = len(pairs)
        for m in range(self.n_boot_ensemble):
            if m == 0:
                base_idx = np.arange(n_orig)
            else:
                base_idx = rng.integers(0, n_orig, size=n_orig)
            idx = np.empty(2 * n_orig, dtype=np.int64)
            idx[0::2] = 2 * base_idx
            idx[1::2] = 2 * base_idx + 1
            Xm, rm = X[idx], resid[idx]
            w, b0 = self._fit_ridge(Xm, rm, self.ridge_alpha)
            self.ridge_models.append(([float(v) for v in w], float(b0)))

            r2 = rm - (Xm @ w + b0)
            trees: list[_ShallowRegTree] = []
            pred_t = np.zeros_like(r2)
            for _ in range(self.gbdt_trees):
                t = _ShallowRegTree(max_depth=2, min_samples_leaf=max(4, len(idx) // 10), reg_lambda=6.0)
                t.fit(Xm, r2 - pred_t)
                pred_t += self.gbdt_lr * t.predict(Xm)
                trees.append(t)
            self.gbdt_ensembles.append(trees)

        self.fitted = True
        return self

    def _raw_ensemble_preds(
        self, cand_feats: dict[str, float], base_feats: dict[str, float]
    ) -> tuple[list[float], float, float]:
        assert self.mu is not None and self.sigma is not None
        prior_res = self.prior.predict_pair(cand_feats, base_feats)
        d = feature_diff(cand_feats, base_feats)
        n_f = len(self.feature_names)
        z = [
            (float(d.get(k, 0.0)) - self.mu[i]) / self.sigma[i]
            for i, k in enumerate(self.feature_names)
        ]
        ood_sq = sum(max(-10.0, min(10.0, zi)) ** 2 for zi in z)
        ood_norm = math.sqrt(ood_sq / max(1, n_f))
        x = [max(-6.0, min(6.0, zi)) for zi in z]
        preds: list[float] = []
        prior_term = self.prior_weight * prior_res.pred_log_ratio
        for (w, b0), trees in zip(self.ridge_models, self.gbdt_ensembles):
            r_pred = sum(xi * wi for xi, wi in zip(x, w)) + b0
            g_pred = sum(self.gbdt_lr * t.predict_one(x) for t in trees)
            preds.append(prior_term + r_pred + g_pred)
        return preds, prior_res.pred_log_ratio, ood_norm

    def predict_pair(self, cand_feats: dict[str, float], base_feats: dict[str, float]) -> PredictionResult:
        prior_res = self.prior.predict_pair(cand_feats, base_feats)
        if not self.fitted or self.mu is None or self.sigma is None:
            return prior_res

        # Exact antisymmetric evaluation: 0.5 * (f(c, b) - f(b, c)) => f(a, a) == 0.0 ALWAYS!
        fwd_preds, p_fwd, ood_fwd = self._raw_ensemble_preds(cand_feats, base_feats)
        rev_preds, _p_rev, ood_rev = self._raw_ensemble_preds(base_feats, cand_feats)
        preds = [0.5 * (a - b) for a, b in zip(fwd_preds, rev_preds)]
        ood_norm = max(ood_fwd, ood_rev)

        n_p = len(preds)
        mean_pred = sum(preds) / n_p if n_p > 0 else 0.0
        if n_p > 1:
            var_p = sum((pv - mean_pred) ** 2 for pv in preds) / (n_p - 1)
            ens_sd = math.sqrt(max(0.0, var_p))
        else:
            ens_sd = 0.03

        if ood_norm > 2.5:
            blend = math.exp(-0.5 * (ood_norm - 2.5))
            prior_val = self.prior_weight * p_fwd
            mean_pred = prior_val + blend * (mean_pred - prior_val)
        unc = ens_sd * (1.0 + 0.35 * max(0.0, ood_norm - 2.0))
        abstain = (unc > self.abstain_sigma) and (abs(mean_pred) < 1.5 * unc)
        return PredictionResult(
            pred_log_ratio=mean_pred,
            pred_pct_change=(math.exp(mean_pred) - 1.0) * 100.0,
            uncertainty_log=unc,
            abstain_to_base=abstain,
            model_name=self.name,
            components={
                "prior_log": self.prior_weight * p_fwd,
                "learned_resid_log": mean_pred - self.prior_weight * p_fwd,
                "ensemble_sd": ens_sd,
                "ood_z_rms": ood_norm,
            },
        )

    def top_feature_weights(self, k: int = 12) -> list[tuple[str, float]]:
        if not self.ridge_models:
            return []
        w0 = self.ridge_models[0][0]
        pairs = list(zip(self.feature_names, [float(v) for v in w0]))
        pairs.sort(key=lambda kv: abs(kv[1]), reverse=True)
        return pairs[:k]

    @staticmethod
    def _node_to_dict(node: _TreeNode) -> dict[str, Any]:
        if node.is_leaf:
            return {"leaf": True, "v": node.value}
        return {
            "leaf": False,
            "f": node.feat_idx,
            "t": node.thresh,
            "l": PairwiseLearnedPredictor._node_to_dict(node.left),  # type: ignore[arg-type]
            "r": PairwiseLearnedPredictor._node_to_dict(node.right),  # type: ignore[arg-type]
        }

    @staticmethod
    def _node_from_dict(d: dict[str, Any]) -> _TreeNode:
        if d.get("leaf"):
            return _TreeNode(is_leaf=True, value=float(d["v"]))
        return _TreeNode(
            is_leaf=False,
            feat_idx=int(d["f"]),
            thresh=float(d["t"]),
            left=PairwiseLearnedPredictor._node_from_dict(d["l"]),
            right=PairwiseLearnedPredictor._node_from_dict(d["r"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "physopt-hybrid-model-1",
            "prior_params": asdict(self.prior.p),
            "ridge_alpha": self.ridge_alpha,
            "gbdt_trees": self.gbdt_trees,
            "gbdt_lr": self.gbdt_lr,
            "n_boot_ensemble": self.n_boot_ensemble,
            "abstain_sigma": self.abstain_sigma,
            "seed": self.seed,
            "prior_weight": self.prior_weight,
            "feature_names": list(self.feature_names),
            "mu": list(self.mu) if self.mu is not None else None,
            "sigma": list(self.sigma) if self.sigma is not None else None,
            "ridge_models": [([float(v) for v in w], float(b)) for w, b in self.ridge_models],
            "gbdt_ensembles": [
                [self._node_to_dict(t.root) for t in trees if t.root is not None]
                for trees in self.gbdt_ensembles
            ],
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return p

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PairwiseLearnedPredictor":
        pp_raw = dict(data.get("prior_params", {}))
        valid_fields = set(PhysicsDVFSParams.__dataclass_fields__.keys())
        pp = PhysicsDVFSParams(**{k: v for k, v in pp_raw.items() if k in valid_fields})
        mdl = cls(
            physics_prior=PhysicsDVFSPredictor(pp),
            ridge_alpha=float(data.get("ridge_alpha", 15.0)),
            gbdt_trees=int(data.get("gbdt_trees", 18)),
            gbdt_lr=float(data.get("gbdt_lr", 0.12)),
            n_boot_ensemble=int(data.get("n_boot_ensemble", 8)),
            abstain_sigma=float(data.get("abstain_sigma", 0.12)),
            seed=int(data.get("seed", 20261213)),
        )
        mdl.prior_weight = float(data.get("prior_weight", 1.0))
        mdl.feature_names = list(data.get("feature_names", []))
        mdl.mu = [float(v) for v in data["mu"]] if data.get("mu") is not None else None
        mdl.sigma = [float(v) for v in data["sigma"]] if data.get("sigma") is not None else None
        mdl.ridge_models = [
            ([float(v) for v in w], float(b)) for w, b in data.get("ridge_models", [])
        ]
        mdl.gbdt_ensembles = []
        for raw_trees in data.get("gbdt_ensembles", []):
            trees: list[_ShallowRegTree] = []
            for rd in raw_trees:
                t = _ShallowRegTree()
                t.root = cls._node_from_dict(rd)
                trees.append(t)
            mdl.gbdt_ensembles.append(trees)
        mdl.fitted = bool(mdl.ridge_models and mdl.mu is not None and mdl.sigma is not None)
        return mdl

    @classmethod
    def load(cls, path: str | Path) -> "PairwiseLearnedPredictor":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def default_calibrated_model_path(arch: str = "sm120") -> Path:
    a = arch.lower()
    is_b300 = "103" in a or "100" in a or "b300" in a
    fname = "calibrated_hybrid_b300.json" if is_b300 else "calibrated_hybrid_sm120.json"
    return default_rules_dir() / "models" / fname


def load_default_predictor(*, kind: str = "hybrid", arch: str = "sm120") -> BasePredictor:
    """Load calibrated SM120 or B300 predictor (``hybrid`` | ``physics`` | ``cycle``)."""
    k = kind.strip().lower()
    a = arch.lower()
    is_b300 = "103" in a or "100" in a or "b300" in a
    if k == "cycle":
        return CycleOnlyPredictor()
    if k == "physics":
        return PhysicsDVFSPredictor(PhysicsDVFSParams.b300_default() if is_b300 else PhysicsDVFSParams())
    p = default_calibrated_model_path(arch=arch)
    if p.is_file():
        try:
            return PairwiseLearnedPredictor.load(p)
        except Exception:
            pass
    return PhysicsDVFSPredictor(PhysicsDVFSParams.b300_default() if is_b300 else PhysicsDVFSParams())


# ---------------- Empirical Dynamical State-Space Model ----------------


@dataclass
class StateTrajectoryObs:
    segment_powers_w: list[float]
    segment_durations_ms: list[float]
    probe_time_ms: float
    probe_energy_j: float
    probe_clock_mhz: float


@dataclass
class FittedStateModel:
    order: int
    tau_fast_ms: float
    tau_slow_ms: float
    weights: list[float]
    train_rmse_pct: float
    val_rmse_pct: float

    def predict_probe_log_time(self, powers_w: Sequence[float], durs_ms: Sequence[float]) -> tuple[float, float, float]:
        h_fast = 0.0
        h_slow = 0.0
        for pw, dt in zip(powers_w, durs_ms):
            u = max(0.0, (pw - 40.0) / 360.0)
            if self.order >= 1 and self.tau_fast_ms > 0:
                a1 = math.exp(-dt / self.tau_fast_ms)
                h_fast = a1 * h_fast + (1.0 - a1) * u
            if self.order >= 2 and self.tau_slow_ms > 0:
                a2 = math.exp(-dt / self.tau_slow_ms)
                h_slow = a2 * h_slow + (1.0 - a2) * u
        pred = self.weights[0]
        if self.order >= 1:
            pred += self.weights[1] * h_fast
        if self.order >= 2:
            pred += self.weights[2] * h_slow
        return pred, h_fast, h_slow


def fit_empirical_state_models(
    train_obs: Sequence[StateTrajectoryObs],
    val_obs: Sequence[StateTrajectoryObs],
) -> dict[int, FittedStateModel]:
    """Fit and compare 0-state, 1-state, and 2-state governor/thermal models (requires numpy)."""
    import numpy as np

    y_tr = np.array([math.log(max(o.probe_time_ms, 1e-6)) for o in train_obs], dtype=np.float64)
    y_va = np.array([math.log(max(o.probe_time_ms, 1e-6)) for o in val_obs], dtype=np.float64)

    def sim_state(obs_list: Sequence[StateTrajectoryObs], tau_ms: float) -> Any:
        vals = []
        for o in obs_list:
            h = 0.0
            for pw, dt in zip(o.segment_powers_w, o.segment_durations_ms):
                u = max(0.0, (pw - 40.0) / 360.0)
                a = math.exp(-dt / tau_ms)
                h = a * h + (1.0 - a) * u
            vals.append(h)
        return np.array(vals, dtype=np.float64)

    results: dict[int, FittedStateModel] = {}

    b0 = float(np.mean(y_tr))
    tr_err0 = float(np.sqrt(np.mean((y_tr - b0) ** 2))) * 100.0
    va_err0 = float(np.sqrt(np.mean((y_va - b0) ** 2))) * 100.0
    results[0] = FittedStateModel(0, 0.0, 0.0, [b0], tr_err0, va_err0)

    tau_grid = [0.05, 0.15, 0.5, 1.5, 4.0, 10.0, 25.0, 60.0, 150.0, 400.0, 1000.0, 3000.0]
    best1: FittedStateModel | None = None
    for tau1 in tau_grid:
        h_tr = sim_state(train_obs, tau1)
        h_va = sim_state(val_obs, tau1)
        X_tr = np.column_stack([np.ones_like(h_tr), h_tr])
        X_va = np.column_stack([np.ones_like(h_va), h_va])
        w = np.linalg.solve(X_tr.T @ X_tr + np.diag([1e-6, 1e-3]), X_tr.T @ y_tr)
        tr_e = float(np.sqrt(np.mean((y_tr - X_tr @ w) ** 2))) * 100.0
        va_e = float(np.sqrt(np.mean((y_va - X_va @ w) ** 2))) * 100.0
        if best1 is None or tr_e < best1.train_rmse_pct:
            best1 = FittedStateModel(1, tau1, 0.0, [float(v) for v in w], tr_e, va_e)
    assert best1 is not None
    results[1] = best1

    best2: FittedStateModel | None = None
    for tau1 in tau_grid[:8]:
        h1_tr = sim_state(train_obs, tau1)
        h1_va = sim_state(val_obs, tau1)
        for tau2 in tau_grid:
            if tau2 < 4.0 * tau1:
                continue
            h2_tr = sim_state(train_obs, tau2)
            h2_va = sim_state(val_obs, tau2)
            X_tr = np.column_stack([np.ones_like(h1_tr), h1_tr, h2_tr])
            X_va = np.column_stack([np.ones_like(h1_va), h1_va, h2_va])
            w = np.linalg.solve(X_tr.T @ X_tr + np.diag([1e-6, 1e-3, 1e-3]), X_tr.T @ y_tr)
            tr_e = float(np.sqrt(np.mean((y_tr - X_tr @ w) ** 2))) * 100.0
            va_e = float(np.sqrt(np.mean((y_va - X_va @ w) ** 2))) * 100.0
            if best2 is None or tr_e < best2.train_rmse_pct:
                best2 = FittedStateModel(2, tau1, tau2, [float(v) for v in w], tr_e, va_e)
    assert best2 is not None
    results[2] = best2
    return results


@dataclass
class GovernorStateModelV2:
    """RD8 Front R RedTeam-R certified continuous-excess-power DVFS governor dynamics."""

    arch: str = "sm120"
    p_cap_w: float = 400.0
    t_exc_ms: float = 60.0
    fast_shelf_frac: float = 0.0
    tau_fast_ms: float = 1.5
    omega_n: float = 0.038
    zeta: float = 0.28
    t_dead_ms: float = 10.0
    tau_rec_ms: float = 25.0
    max_throttle_log_time: float = 0.28

    @classmethod
    def sm120_default(cls) -> "GovernorStateModelV2":
        return cls(
            arch="sm120",
            p_cap_w=400.0,
            t_exc_ms=60.0,
            fast_shelf_frac=0.0,
            tau_fast_ms=2.0,
            omega_n=0.038,
            zeta=0.28,
            t_dead_ms=10.0,
            tau_rec_ms=25.0,
            max_throttle_log_time=0.28,
        )

    @classmethod
    def b300_default(cls) -> "GovernorStateModelV2":
        return cls(
            arch="sm103a",
            p_cap_w=1100.0,
            t_exc_ms=32.0,
            fast_shelf_frac=0.45,
            tau_fast_ms=1.5,
            omega_n=0.110,
            zeta=0.42,
            t_dead_ms=10.0,
            tau_rec_ms=38.0,
            max_throttle_log_time=0.32,
        )

    def simulate_trajectory(
        self,
        powers_w: Sequence[float],
        durs_ms: Sequence[float],
        *,
        dt_step_ms: float = 1.0,
    ) -> tuple[float, float, float]:
        """Simulate ``(predicted_probe_log_slowdown, h_throttle, exc_debt_ms)`` across a prefix."""
        h_fast = 0.0
        x = 0.0
        v = 0.0
        exc_debt_ms = 0.0
        dead_elapsed_ms = 0.0

        for pw, dur in zip(powers_w, durs_ms):
            rem = max(0.0, float(dur))
            p_norm = max(0.0, (float(pw) - 0.85 * self.p_cap_w) / max(0.15 * self.p_cap_w, 1.0))
            drive = min(1.5, p_norm)
            is_hot = float(pw) >= 0.92 * self.p_cap_w
            while rem > 1e-9:
                dt = min(dt_step_ms, rem)
                rem -= dt
                if is_hot:
                    dead_elapsed_ms = 0.0
                    if self.fast_shelf_frac > 0.0 and self.tau_fast_ms > 0.0:
                        a_f = math.exp(-dt / self.tau_fast_ms)
                        h_fast = a_f * h_fast + (1.0 - a_f) * min(1.0, drive)
                    exc_debt_ms += dt * min(1.5, max(0.25, drive))
                    if exc_debt_ms > self.t_exc_ms:
                        u_pid = min(1.0, drive)
                        acc = (self.omega_n ** 2) * (u_pid - x) - 2.0 * self.zeta * self.omega_n * v
                        v += acc * dt
                        x = max(0.0, min(1.45, x + v * dt))
                else:
                    dead_elapsed_ms += dt
                    if dead_elapsed_ms > self.t_dead_ms:
                        a_r = math.exp(-dt / max(self.tau_rec_ms, 1e-3))
                        x *= a_r
                        h_fast *= a_r
                        v *= a_r
                        exc_debt_ms *= a_r

        h_eff = max(0.0, min(1.45, self.fast_shelf_frac * h_fast + (1.0 - self.fast_shelf_frac) * x))
        return self.max_throttle_log_time * h_eff, h_eff, exc_debt_ms


def allow_s1_sched_occupancy_boost(
    w0_warps: float,
    w1_warps: float,
    p_dyn_boost_w0: float,
    est_cycle_gain_frac: float,
    params: PhysicsDVFSParams | None = None,
    *,
    temp_c: float = 65.0,
    is_dram_stream: bool = False,
    high_latency_dep: bool = False,
) -> bool:
    """RD8 Front R C9-C10 Occupancy-vs-TDP gate for ``ra_full`` / ``reg-rescue``.

    Accepts a ``.regcount``-lowering occupancy jump ``w0_warps -> w1_warps`` ONLY when latency-hiding
    cycle gain exceeds the steady-state TDP clock-drop tax.
    """
    if w1_warps <= w0_warps:
        return True
    p = params or PhysicsDVFSParams()
    is_b300 = "103" in p.arch.lower() or "100" in p.arch.lower() or "b300" in p.arch.lower()
    if is_dram_stream:
        return (w0_warps < 48.0) if is_b300 else (w0_warps < 24.0)
    scale = p.occ_power_scale(w1_warps, w_ref=max(1.0, w0_warps), high_latency=high_latency_dep)
    f0 = p.solve_steady_clock_mhz(p_dyn_boost_w0, temp_c=temp_c)
    f1 = p.solve_steady_clock_mhz(p_dyn_boost_w0 * scale, temp_c=temp_c)
    clock_tax_log = math.log(max(f0, 1.0) / max(f1, 1.0))
    cycle_gain_log = -math.log(max(1.0 - float(est_cycle_gain_frac), 0.25))
    return (cycle_gain_log - clock_tax_log) > 0.005


def predict_b300_tcgen05_relinquish_payoff(
    tmem_cols: int,
    *,
    regcount: int = 128,
    warps_per_cta: int = 4,
    shared_bytes: int = 49152,
    cluster_size: int = 1,
    grid_ctas: int = 592,
) -> dict[str, Any]:
    """RD13 Front II-1/II-2 real B300 ``tcgen05.relinquish_alloc_permit`` occupancy & throughput model.

    Models ``UVIRTCOUNT.DEALLOC.SMPOOL 0x80`` unlocking ``1 -> 4 CTAs/SM`` (128 cols) and
    ``1 -> 2 CTAs/SM`` (256 cols) across B300's 148 SMs (+32.0..+47.6% lean / +32.3..+88.7% full,
    617.4 TF BF16 / 1,028.5-1,057.4 TF FP8 TDP ceiling, 0 overhead at G=148).
    """
    from sasskit.physics.features import B300_TCGEN05_PRODUCTION_PAYOFFS, compute_blackwell_occupancy

    c_base, w_base, _ = compute_blackwell_occupancy(
        regcount, warps_per_cta, shared_bytes, arch="sm_103a", cluster_size=cluster_size,
        tmem_cols=tmem_cols, relinquishes_tmem_permit=False,
    )
    c_rel, w_rel, _ = compute_blackwell_occupancy(
        regcount, warps_per_cta, shared_bytes, arch="sm_103a", cluster_size=cluster_size,
        tmem_cols=tmem_cols, relinquishes_tmem_permit=True,
    )
    eff_ctas_rel = min(c_rel, max(1, int(grid_ctas) // 148))
    if eff_ctas_rel <= c_base:
        gain_pct = 0.0
        pj_delta_pct = 0.0
    elif eff_ctas_rel >= 4:
        gain_pct = 47.6
        pj_delta_pct = -25.71
    else:
        gain_pct = 32.0
        pj_delta_pct = -12.5
    pay = B300_TCGEN05_PRODUCTION_PAYOFFS["relinquish_alloc_permit"]
    return {
        "ctas_per_sm_base": c_base,
        "ctas_per_sm_relinquish": c_rel,
        "effective_ctas_per_sm": eff_ctas_rel,
        "warps_per_sm_base": w_base,
        "warps_per_sm_relinquish": w_rel,
        "predicted_gain_pct": gain_pct,
        "predicted_pj_flop_pct": pj_delta_pct,
        "bf16_tdp_ceiling_tflops": pay["bf16_tdp_tflops"],
        "fp8_tdp_ceiling_tflops": pay["fp8_tdp_tflops_sustained"],
    }


def predict_b300_bit17_epilogue_payoff(
    *,
    cross_128k: bool,
    use_stsm_x2: bool = False,
    use_sts64_8b: bool = False,
    direction: str = "W+W",
    warps_per_smsp: int = 2,
) -> dict[str, Any]:
    """RD13 Front II-3/II-4 certified B300 ``bit-17 / 128 KiB`` + ``2x STSM.x2`` / ``8 B 2x STS.64`` model."""
    from sasskit.physics.features import B300_TCGEN05_PRODUCTION_PAYOFFS

    ep = B300_TCGEN05_PRODUCTION_PAYOFFS["bit17_cross_half_epilogue"]
    dir_u = direction.strip().upper()
    if not cross_128k:
        if use_stsm_x2 and warps_per_smsp >= ep["solo_stsm_x2_min_warps_per_smsp"]:
            return {"bw_gain_pct": ep["solo_stsm_x2_gain_pct"], "pj_b_pct": -7.43, "peak_b_cy_sm": ep["solo_stsm_x2_b_cy"]}
        if use_sts64_8b:
            return {"bw_gain_pct": ep["solo_sts64_8b_gain_pct"], "pj_b_pct": -4.11, "peak_b_cy_sm": 118.9}
        return {"bw_gain_pct": 0.0, "pj_b_pct": 0.0, "peak_b_cy_sm": 108.5}

    if dir_u == "R+R":
        return {"bw_gain_pct": ep["rr_gain_pct"], "pj_b_pct": ep["rr_pj_b_pct"], "partition_bit": 17}
    if use_sts64_8b:
        return {"bw_gain_pct": ep["ldtm32_sts64_combo_gain_pct"], "pj_b_pct": ep["ldtm32_sts64_combo_pj_b_pct"], "partition_bit": 17}
    if use_stsm_x2 and warps_per_smsp >= ep["solo_stsm_x2_min_warps_per_smsp"]:
        return {"bw_gain_pct": ep["ww_stsm_x2_combo_gain_pct"], "pj_b_pct": ep["ww_stsm_x2_combo_pj_b_pct"], "partition_bit": 17}
    return {"bw_gain_pct": ep["ww_pure_gain_pct"], "pj_b_pct": ep["ww_pure_pj_b_pct"], "partition_bit": 17}


def predict_b300_ltc64b_payoff(pattern: str = "open_row_pagedkv") -> dict[str, Any]:
    """RD13 Front II-5 certified real 8.000 GiB Cold-HBM3e ``LDG.E.LTC64B`` vs ``LTC128B`` (NULL) model."""
    from sasskit.physics.features import B300_TCGEN05_PRODUCTION_PAYOFFS

    lt = B300_TCGEN05_PRODUCTION_PAYOFFS["ldg_ltc64b_cold_hbm3e"]
    p = pattern.strip().lower()
    if p == "open_row_pagedkv":
        return {"bw_gain_pct": lt["pagedkv_open_row_gain_pct"], "pj_b_pct": lt["pagedkv_open_row_pj_b_pct"], "power_delta_w": 0.0, "ltc128b_is_null": True}
    if p == "open_row_fp8_moe":
        return {"bw_gain_pct": lt["fp8_moe_open_row_gain_pct"], "pj_b_pct": lt["fp8_moe_open_row_pj_b_pct"], "power_delta_w": 0.0, "ltc128b_is_null": True}
    if p == "cross_row_pagedkv":
        return {"bw_gain_pct": 0.0, "pj_b_pct": lt["cross_row_pagedkv_pj_b_pct"], "power_delta_w": lt["cross_row_pagedkv_power_save_w"], "ltc128b_is_null": True}
    if p == "cross_row_fp8_moe":
        return {"bw_gain_pct": 0.0, "pj_b_pct": lt["cross_row_fp8_moe_pj_b_pct"], "power_delta_w": lt["cross_row_fp8_moe_power_save_w"], "ltc128b_is_null": True}
    raise ValueError(f"Unknown LTC64B access pattern: {pattern!r}")
