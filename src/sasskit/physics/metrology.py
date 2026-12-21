"""Pure-Python exact small-sample metrology & statistical inference (zero numpy/scipy deps).

Provides:
- Exact two-sided Student's t distribution (`_regularized_betainc`, `student_t_two_sided_p`,
  `student_t_crit`) for paired block-level log-time contrasts (`df = n - 1`).
- Block-bootstrap confidence intervals (`block_bootstrap_ci`).
- Paired log-contrast analyzer (`analyze_paired_log_contrast`) & sample-size estimator
  `n ~ (2.8 * sd / log(1 + delta))^2`.
- Holm-Bonferroni multiple-comparison adjustment (`holm_bonferroni`).
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any, Sequence


@dataclass
class ContrastStats:
    """Paired log-contrast summary with exact Student's t p-value and 95% CI."""

    name: str
    n_blocks: int
    mean_log_diff: float
    pct_change: float
    ci95_low_pct: float
    ci95_high_pct: float
    sd_log_diff: float
    t_stat: float
    p_two_sided: float
    required_n_for_1pct: int
    significant_95: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for regularized incomplete beta I_x(a, b) via modified Lentz."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_betainc(a: float, b: float, x: float) -> float:
    """Exact regularized incomplete beta function I_x(a, b) in pure Python (zero scipy dep)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_stat: float, df: int) -> float:
    """Exact two-sided Student's t p-value for ``df = n - 1 >= 1`` (replaces Gaussian erfc)."""
    if df < 1 or not math.isfinite(t_stat):
        return 1.0
    t_abs = abs(float(t_stat))
    if t_abs == 0.0:
        return 1.0
    if df == 1:
        return max(0.0, min(1.0, 1.0 - (2.0 / math.pi) * math.atan(t_abs)))
    x = float(df) / (float(df) + t_abs * t_abs)
    return max(0.0, min(1.0, _regularized_betainc(0.5 * df, 0.5, x)))


def student_t_crit(df: int, alpha: float = 0.05) -> float:
    """Exact two-sided Student's t critical value ``t_{1 - alpha/2, df}`` via monotone bisection."""
    if df < 1:
        return float("inf")
    a = max(1e-12, min(1.0 - 1e-12, float(alpha)))
    if df == 1:
        return math.tan(0.5 * math.pi * (1.0 - a))
    lo = 0.0
    hi = 4.0
    while student_t_two_sided_p(hi, df) > a and hi < 1e9:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_p(mid, df) > a:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _quantile_sorted(sorted_vals: list[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = max(0.0, min(float(n - 1), q * (n - 1)))
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def block_bootstrap_ci(
    vals: Sequence[float],
    *,
    n_boot: int = 4000,
    seed: int = 20261213,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Nonparametric bootstrap confidence interval for sample mean (pure Python stdlib)."""
    arr = [float(v) for v in vals]
    n = len(arr)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        return (arr[0], arr[0])
    rng = random.Random(seed)
    inv_n = 1.0 / n
    means = sorted(sum(arr[rng.randrange(n)] for _ in range(n)) * inv_n for _ in range(n_boot))
    lo = _quantile_sorted(means, alpha / 2.0)
    hi = _quantile_sorted(means, 1.0 - alpha / 2.0)
    return lo, hi


def analyze_paired_log_contrast(
    name: str,
    log_diffs: Sequence[float],
    *,
    target_delta: float = 0.01,
    n_boot: int = 4000,
    seed: int = 20261213,
) -> ContrastStats:
    """Analyze paired block-level log contrasts ``y_cand - y_base`` (negative = faster/less).

    Uses exact small-sample Student's t distribution (``df = n - 1``) for both two-sided p-value
    and 95% confidence interval (RD9 RedTeam-V Attack #3 fix; replaces invalid Gaussian erfc).
    """
    _ = (n_boot, seed)  # retained in signature for caller compatibility
    arr = [float(v) for v in log_diffs]
    n = len(arr)
    mean = (sum(arr) / n) if n > 0 else 0.0
    if n > 1:
        var = sum((v - mean) ** 2 for v in arr) / (n - 1)
        sd = math.sqrt(max(0.0, var))
        se = sd / math.sqrt(n)
    else:
        sd = 0.0
        se = 0.0
    t_stat = (mean / se) if se > 1e-15 else (0.0 if abs(mean) < 1e-15 else math.copysign(1e6, mean))
    if n >= 2:
        df = n - 1
        p_val = student_t_two_sided_p(t_stat, df)
        t_crit = student_t_crit(df, alpha=0.05)
        lo = mean - t_crit * se
        hi = mean + t_crit * se
    elif n == 1:
        p_val = 1.0
        lo = hi = mean
    else:
        p_val = 1.0
        lo = hi = 0.0
    denom = math.log(1.0 + target_delta)
    req_n = int(math.ceil((2.8 * sd / denom) ** 2)) if denom > 0 and sd > 0 else 1
    pct = (math.exp(mean) - 1.0) * 100.0
    lo_pct = (math.exp(lo) - 1.0) * 100.0
    hi_pct = (math.exp(hi) - 1.0) * 100.0
    sig = (n >= 2) and (p_val < 0.05) and ((lo > 0.0) or (hi < 0.0))
    return ContrastStats(
        name=name,
        n_blocks=n,
        mean_log_diff=mean,
        pct_change=pct,
        ci95_low_pct=lo_pct,
        ci95_high_pct=hi_pct,
        sd_log_diff=sd,
        t_stat=t_stat,
        p_two_sided=p_val,
        required_n_for_1pct=req_n,
        significant_95=sig,
    )


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Return Holm-Bonferroni adjusted p-values in original order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj
