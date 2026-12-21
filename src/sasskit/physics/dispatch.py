"""Track G: History-Aware Graph Sequence Beam Search & Blackwell Dispatch Physics (RD9 Front Q).

Pure Python 3.11+ stdlib implementation of RedTeam-Q certified Blackwell dispatch overhead
models (`t_launch_ms`, `t_graph_update_ms`), Q4 PDL L1/SMEM carveout-mismatch & RF
co-residency CTA-piling advisories (`pdl_boundary_penalty_and_advice`), and history-aware
multi-kernel composition beam search (`search_graph_composition`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from sasskit.physics.model import FittedStateModel


def _is_b300_track_g(arch: str) -> bool:
    a = arch.lower()
    return "103" in a or "100" in a or "b300" in a


def t_launch_ms(
    arch: str,
    mode: str,
    param_bytes: int,
    grid_ctas: int,
    *,
    sm120_host_eager_ns: float = 1407.0,
    b300_barrier_local_die: bool = False,
) -> float:
    """RedTeam-Q certified Blackwell dispatch overhead (ms) for Track G.

    Validated on 100 fresh OOD shapes/arch:
      - B300 (sm_103a, 148 SMs 76+72 dual-die, driver 580.126.09): RMSE = 50.4 ns (2.45% MAPE)
      - SM120 (sm_120a, 188 SMs single-die, driver 610.43.02):     RMSE = 38.2 ns (3.02% MAPE)
    Captures B300 ``G > 1152`` 2048->4096 ns eager ramp, smooth MegaVM knees, B300 1.92x home-die
    barrier bimodality, first-class ``pdl_launchord`` (#1 on B300 64-kernel decode, never inverts
    at G=2048), ``switch`` (8.21/12.24 us), and ``host_zerocopy`` (4.474/8.524 us).
    """
    m = mode.strip().lower()
    p_kb = max(0.0, float(param_bytes)) / 1024.0
    g = max(1.0, float(grid_ctas))
    g1 = 1.0 if grid_ctas > 1 else 0.0
    p0 = 1.0 if param_bytes > 0 else 0.0

    if _is_b300_track_g(arch):
        if m == "eager":
            base = 2048.9 + 14.0 * max(0.0, p_kb - 16.0)
            grid_cap = (
                4096.0 if (grid_ctas >= 1536 and p_kb >= 4.0) else min(4096.0, 2.00 * g)
            ) if grid_ctas > 1152 else 2048.9
            ns = max(base, grid_cap)
        elif m == "eager_ex":
            grid_cap = (
                4096.0 if (grid_ctas >= 1536 and p_kb >= 4.0) else min(4096.0, 2.00 * g)
            ) if grid_ctas > 1152 else 2048.9
            ns = max(2048.9, grid_cap)
        elif m == "graph":
            ns = 489.0 + 2.9 * g1 + 0.4529 * max(0.0, g - 1.0) + 41.2 * p0 + 8.01 * max(0.0, p_kb - 8.0)
        elif m == "pdl_prog":
            ns = 348.2 + 0.9936 * max(0.0, g - 1.0) + 109.1 * p0 + 8.90 * p_kb
        elif m == "pdl_launchord":
            ns = 352.0 + 0.483 * max(0.0, g - 1.0) + 14.0 * p0 + 3.86 * max(0.0, p_kb - 4.0)
        elif m == "megavm":
            if b300_barrier_local_die:
                fl = 450.8 + 550.0 * g1 + 0.25 * max(0.0, g - 1.0)
                sat = 1.936 * max(0.0, g - 280.0) + 520.0
            else:
                fl = 867.1 + 188.6 * g1 + 0.25 * max(0.0, g - 1.0)
                sat = 2.081 * max(0.0, g - 280.0) + 560.0
            ns = max(fl, sat) if grid_ctas > 512 else fl
        elif m == "switch":
            ns = 12240.0
        elif m == "host_zerocopy":
            ns = 8524.0
        else:
            raise ValueError(f"Unknown Track G launch mode: {mode!r}")
    else:
        if m == "eager":
            ns = (sm120_host_eager_ns + 25.0) + 13.80 * p_kb + 9.50 * max(0.0, p_kb - 8.0)
        elif m == "eager_ex":
            ns = sm120_host_eager_ns + 5.84 * p_kb + 5.29 * max(0.0, p_kb - 8.0)
        elif m == "graph":
            ns = 368.7 + 0.3769 * max(0.0, g - 1.0) + 21.1 * p0 + 1.07 * max(0.0, p_kb - 16.0)
        elif m == "pdl_prog":
            ns = 253.5 + 0.7698 * max(0.0, g - 1.0) + 73.6 * p0 + 2.06 * p_kb
        elif m == "pdl_launchord":
            ns = 207.5 + 0.387 * max(0.0, g - 1.0)
        elif m == "megavm":
            fl = 345.6 + 141.8 * g1 + 0.33 * max(0.0, g - 1.0)
            sat = 2.080 * max(0.0, g - 140.0) + 290.0
            ns = max(fl, sat) if grid_ctas > 384 else fl
        elif m == "switch":
            ns = 8210.0
        elif m == "host_zerocopy":
            ns = 4474.0
        else:
            raise ValueError(f"Unknown Track G launch mode: {mode!r}")
    return ns * 1e-6


def t_graph_update_ms(arch: str, update_kind: str, n_nodes: int) -> float:
    """RedTeam-Q certified isolated-handle CUDA Graph update overhead (ms) per launch step.

    Includes BOTH CPU update/launch-API overhead AND GPU-side QMD re-upload penalty.
    """
    k = update_kind.strip().lower()
    n = max(0.0, float(n_nodes))
    if _is_b300_track_g(arch):
        table = {
            "execupdate_prebuilt_1ptr": 52.1 + 12.8 + 51.8,    # 116.7 ns/n (FASTEST E2E!)
            "setparams_1ptr": 80.3 + 12.8 + 51.5,              # 144.6 ns/n
            "setparams_16args": 90.4 + 17.4 + 55.0,            # 162.8 ns/n
            "execupdate_prebuilt_grid": 176.9 + 48.0 + 267.0,  # 491.9 ns/n
            "setparams_grid_or_smem": 228.7 + 49.3 + 258.5,    # 536.5 ns/n
            "setparams_funcswap": 272.4 + 71.7 + 259.8,        # 603.9 ns/n
            "topofail_reinst": 625.0 + 0.5 + 80.0,             # 705.5 ns/n
        }
    else:
        table = {
            "execupdate_prebuilt_1ptr": 57.3 + 13.1 + 5.1,     #  75.5 ns/n (FASTEST E2E!)
            "setparams_1ptr": 84.9 + 13.3 + 5.2,               # 103.4 ns/n
            "setparams_16args": 98.2 + 16.5 + 38.9,            # 153.6 ns/n
            "execupdate_prebuilt_grid": 196.1 + 48.5 + 57.7,   # 302.3 ns/n
            "setparams_grid_or_smem": 240.8 + 48.5 + 58.1,     # 347.4 ns/n
            "setparams_funcswap": 289.9 + 67.0 + 57.5,         # 414.4 ns/n
            "topofail_reinst": 668.5 + 0.5 + 1.4,              # 670.4 ns/n
        }
    if k not in table:
        raise ValueError(f"Unknown Track G graph update kind: {update_kind!r}")
    return (table[k] * n) * 1e-6


@dataclass
class GraphOpOption:
    """One candidate operator implementation at a stage in a multi-kernel CUDA graph."""

    op_name: str
    variant_id: str
    base_time_ms: float
    power_w: float
    tdp_sensitivity: float  # fractional slowdown per unit h_fast
    # Optional RD9 Front Q dispatch, PDL carveout, conditional SWITCH, and update fields:
    launch_mode: str | None = None
    param_bytes: int = 0
    grid_ctas: int = 148
    smem_bytes: int = 0
    carveout_pct: int | None = None
    rf_occ_pct: float = 0.0
    uses_cond_switch: bool = False
    update_kind: str | None = None
    update_n_nodes: int = 1


_SM120_SMEM_BINS_KB = (0, 8, 16, 32, 64, 100)
_B300_SMEM_BINS_KB = (0, 8, 16, 32, 64, 100, 132, 164, 196, 228)


def _smem_carveout_bin_kb(smem_bytes: int, carveout_pct: int | None, is_b300: bool) -> int:
    """Map ``(smem_bytes, carveout_pct)`` to Blackwell hardware L1/SMEM carveout bin (KB)."""
    bins = _B300_SMEM_BINS_KB if is_b300 else _SM120_SMEM_BINS_KB
    total_kb = 256.0 if is_b300 else 128.0
    need_kb = max(0.0, float(smem_bytes)) / 1024.0
    pref_kb = 0.0 if carveout_pct is None else (max(0.0, min(100.0, float(carveout_pct))) / 100.0) * total_kb
    target = max(need_kb, pref_kb)
    if target <= 0.0:
        return 0
    for b in bins:
        if float(b) >= target - 1e-6:
            return b
    return bins[-1]


def pdl_boundary_penalty_and_advice(
    prev_opt: GraphOpOption | None,
    cur_opt: GraphOpOption,
    *,
    arch: str = "sm120",
) -> tuple[float, list[str]]:
    """Evaluate RD9 Front Q Q4 PDL carveout-mismatch & RF co-residency CTA-piling penalty.

    Returns ``(fractional_slowdown, advisories)`` where ``fractional_slowdown`` is ``0.118``
    (SM120) or ``0.375`` (B300) when a full-chip PDL boundary triggers CTA-piling serialization.
    """
    advisories: list[str] = []
    mode = (cur_opt.launch_mode or "").strip().lower()
    is_b300 = _is_b300_track_g(arch)
    n_sms = 148 if is_b300 else 188

    if mode == "pdl_prog" and cur_opt.grid_ctas >= 1024:
        advisories.append(
            f"Q1c: pdl_prog at G={cur_opt.grid_ctas} (>=1024) inverts (+65.3% SM120 / +71.5% B300); prefer pdl_launchord"
        )

    if mode not in ("pdl_prog", "pdl_launchord") or prev_opt is None:
        return 0.0, advisories

    # Q4 full-chip boundary CTA-piling checks (G >= n_sms)
    if prev_opt.grid_ctas < n_sms and cur_opt.grid_ctas < n_sms:
        return 0.0, advisories

    penalty_frac = 0.375 if is_b300 else 0.118
    # 1. Hard RF co-residency limit (RF_prod + RF_cons > 100%)
    if prev_opt.rf_occ_pct > 0.0 and cur_opt.rf_occ_pct > 0.0 and (prev_opt.rf_occ_pct + cur_opt.rf_occ_pct) > 100.0:
        advisories.append(
            f"Q4_RF_BLOCKED: {prev_opt.variant_id}({prev_opt.rf_occ_pct:.0f}%) + "
            f"{cur_opt.variant_id}({cur_opt.rf_occ_pct:.0f}%) > 100% RF blocks PDL overlap"
        )
        return penalty_frac, advisories

    # 2. L1/SMEM carveout bin matching & sum-of-SMEM capacity check
    prev_kb = max(0.0, float(prev_opt.smem_bytes)) / 1024.0
    cur_kb = max(0.0, float(cur_opt.smem_bytes)) / 1024.0
    if prev_kb > 0.0 or cur_kb > 0.0:
        prev_bin = _smem_carveout_bin_kb(prev_opt.smem_bytes, prev_opt.carveout_pct, is_b300)
        cur_bin = _smem_carveout_bin_kb(cur_opt.smem_bytes, cur_opt.carveout_pct, is_b300)
        if prev_bin != cur_bin or (prev_kb + cur_kb) > float(cur_bin) + 1e-6:
            cure = "16% (or matched 10%)" if is_b300 else "33%-50%"
            advisories.append(
                f"Q4_CARVEOUT_MISMATCH: {prev_opt.variant_id}(bin={prev_bin}KB) -> "
                f"{cur_opt.variant_id}(bin={cur_bin}KB, sum={prev_kb + cur_kb:.1f}KB) triggers CTA-piling "
                f"(+{penalty_frac * 100:.1f}%); match cudaFuncAttributePreferredSharedMemoryCarveout to {cure}"
            )
            return penalty_frac, advisories

    return 0.0, advisories


def search_graph_composition(
    op_stages: Sequence[Sequence[GraphOpOption]],
    state_model: FittedStateModel,
    *,
    init_h_fast: float = 0.0,
    init_h_slow: float = 0.0,
    beam_width: int = 16,
    terminal_weight: float = 0.0,
    arch: str = "sm120",
    sm120_host_eager_ns: float = 1407.0,
    b300_barrier_local_die: bool = False,
) -> dict[str, Any]:
    """Beam search over sequences ``(v_1, ..., v_K)`` minimizing ``sum_i t_i + V(h_end)``.

    Incorporates RD9 Front Q certified ``t_launch_ms``, ``t_graph_update_ms``, Q4 PDL
    carveout-mismatch & RF CTA-piling penalties, and Q2 Cond_SWITCH (``8.21/12.24 us``) cost.
    """
    is_b300 = _is_b300_track_g(arch)
    p_idle = 240.0 if is_b300 else 40.0
    p_span = (1100.0 - p_idle) if is_b300 else 360.0

    # State: (cost_ms, hf, hs, seq, times_ms, prev_opt, launch_tot_ms, advisories)
    beam: list[tuple[float, float, float, list[str], list[float], GraphOpOption | None, float, list[str]]] = [
        (0.0, init_h_fast, init_h_slow, [], [], None, 0.0, [])
    ]

    for stage in op_stages:
        nxt: list[tuple[float, float, float, list[str], list[float], GraphOpOption | None, float, list[str]]] = []
        for cost, hf, hs, seq, times, prev_opt, launch_tot, advs in beam:
            for opt in stage:
                slowdown = math.exp(opt.tdp_sensitivity * hf + 0.3 * opt.tdp_sensitivity * hs)
                pdl_pen, step_advs = pdl_boundary_penalty_and_advice(prev_opt, opt, arch=arch)
                exec_ms = opt.base_time_ms * slowdown * (1.0 + pdl_pen)

                dispatch_ms = 0.0
                if opt.launch_mode is not None:
                    dispatch_ms += t_launch_ms(
                        arch,
                        opt.launch_mode,
                        opt.param_bytes,
                        opt.grid_ctas,
                        sm120_host_eager_ns=sm120_host_eager_ns,
                        b300_barrier_local_die=b300_barrier_local_die,
                    )
                if opt.uses_cond_switch and (opt.launch_mode or "").strip().lower() != "switch":
                    dispatch_ms += t_launch_ms(arch, "switch", 0, opt.grid_ctas)
                if opt.update_kind is not None:
                    dispatch_ms += t_graph_update_ms(arch, opt.update_kind, opt.update_n_nodes)

                t_i = exec_ms + dispatch_ms
                u = max(0.0, (opt.power_w - p_idle) / max(p_span, 1.0))
                if state_model.order >= 1 and state_model.tau_fast_ms > 0:
                    a1 = math.exp(-t_i / state_model.tau_fast_ms)
                    hf_next = a1 * hf + (1.0 - a1) * u
                else:
                    hf_next = hf
                if state_model.order >= 2 and state_model.tau_slow_ms > 0:
                    a2 = math.exp(-t_i / state_model.tau_slow_ms)
                    hs_next = a2 * hs + (1.0 - a2) * u
                else:
                    hs_next = hs
                nxt.append(
                    (
                        cost + t_i,
                        hf_next,
                        hs_next,
                        seq + [opt.variant_id],
                        times + [t_i],
                        opt,
                        launch_tot + dispatch_ms,
                        advs + step_advs,
                    )
                )
        nxt.sort(key=lambda x: x[0] + terminal_weight * x[1])
        beam = nxt[:beam_width]

    best = min(beam, key=lambda x: x[0] + terminal_weight * x[1])
    return {
        "best_sequence": best[3],
        "predicted_total_ms": best[0],
        "terminal_penalty_ms": terminal_weight * best[1],
        "stage_times_ms": best[4],
        "launch_overhead_ms": best[6],
        "advisories": best[7],
        "end_h_fast": best[1],
        "end_h_slow": best[2],
    }
