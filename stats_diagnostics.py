"""
A股多因子模型 — 统计诊断工具集
Statistical Diagnostics Toolkit for A-Share Multi-Factor Models

Methods:
  - Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014)
  - Benjamini-Hochberg FDR Correction
  - Walk-Forward Window Analysis
  - Factor IC Decay Monitor
  - ICIR Bootstrap Confidence Interval
  - Haircut Sharpe Ratio

Author: Hermes AI Quant Team
License: MIT
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Tuple, List, Dict, Optional
import warnings

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════
# 1. Deflated Sharpe Ratio (DSR)
# ══════════════════════════════════════════════════════════

def deflated_sharpe_ratio(
    returns: np.ndarray,
    sharpe_observed: float,
    num_trials: int = 100,
    variance_observed: Optional[float] = None,
) -> Dict:
    """
    Compute Deflated Sharpe Ratio per Bailey & Lopez de Prado (2014).

    H0: The observed Sharpe Ratio is zero (strategy has no skill),
        after accounting for multiple testing (num_trials).

    Returns dict with dsr, p_value, sharpe_observed, sharpe_deflated,
    expected_max_from_trials, is_significant_0.05, num_trials, n_periods.
    """
    n = len(returns)
    if variance_observed is None:
        variance_observed = np.var(returns, ddof=1)

    sharpe_var = (1 + 0.5 * sharpe_observed ** 2) / n
    expected_max_sr = np.sqrt(2 * np.log(max(num_trials, 1)))
    sharpe_deflated = sharpe_observed - expected_max_sr

    dsr_stat = sharpe_deflated / np.sqrt(sharpe_var)
    dsr_p_value = 1 - stats.norm.cdf(dsr_stat)

    return {
        "dsr": round(dsr_stat, 4),
        "p_value": round(dsr_p_value, 4),
        "sharpe_observed": round(sharpe_observed, 4),
        "sharpe_deflated": round(sharpe_deflated, 4),
        "expected_max_from_trials": round(expected_max_sr, 4),
        "is_significant_0.05": dsr_p_value < 0.05,
        "num_trials": num_trials,
        "n_periods": n,
    }


def haircut_sharpe(
    returns: np.ndarray,
    num_trials: int = 38,
    skewness: Optional[float] = None,
    kurtosis: Optional[float] = None,
) -> float:
    """
    Haircut Sharpe Ratio accounting for non-normality and multiple testing.

    SR_haircut = SR / (haircut_factor)
    haircut_factor accounts for negative skewness, excess kurtosis, multiple trials.
    """
    sr = np.mean(returns) / np.std(returns, ddof=1) * np.sqrt(252)
    if skewness is None:
        skewness = stats.skew(returns)
    if kurtosis is None:
        kurtosis = stats.kurtosis(returns)

    non_normality_penalty = 1.0
    if skewness < 0:
        non_normality_penalty += abs(skewness) * 0.25
    if kurtosis > 0:
        non_normality_penalty += kurtosis * 0.10

    multiple_testing_haircut = np.sqrt(2 * np.log(max(num_trials, 1)))
    haircut_factor = non_normality_penalty + multiple_testing_haircut * 0.5

    return round(sr / haircut_factor, 4)


# ══════════════════════════════════════════════════════════
# 2. Benjamini-Hochberg FDR Correction
# ══════════════════════════════════════════════════════════

def benjamini_hochberg(
    p_values: np.ndarray,
    q: float = 0.05,
) -> Tuple[np.ndarray, float]:
    """
    Apply Benjamini-Hochberg False Discovery Rate correction.

    In factor discovery with 49 factors x 252 days ~ 12348 tests,
    uncorrected p-values produce massive false positives.

    Returns (significant_mask, bh_threshold).
    """
    n = len(p_values)
    if n == 0:
        return np.array([], dtype=bool), 0.0

    sorted_idx = np.argsort(p_values)
    sorted_p = p_values[sorted_idx]
    ranks = np.arange(1, n + 1)
    bh_critical = (ranks / n) * q

    below = sorted_p <= bh_critical
    if not np.any(below):
        return np.zeros(n, dtype=bool), 0.0

    max_rank_idx = np.max(np.where(below)[0])
    threshold = sorted_p[max_rank_idx]
    return p_values <= threshold, round(threshold, 6)


def fdr_filter_factors(
    factor_names: List[str],
    p_values: np.ndarray,
    q: float = 0.05,
) -> Dict:
    """Filter factors using BH FDR correction."""
    mask, threshold = benjamini_hochberg(p_values, q)
    return {
        "passed": [f for f, m in zip(factor_names, mask) if m],
        "rejected": [f for f, m in zip(factor_names, mask) if not m],
        "threshold": threshold,
        "n_passed": int(mask.sum()),
        "n_total": len(factor_names),
    }


# ══════════════════════════════════════════════════════════
# 3. Walk-Forward Window Analysis
# ══════════════════════════════════════════════════════════

def walk_forward_analysis(window_results: List[Dict]) -> Dict:
    """
    Analyze Walk-Forward backtest results.

    Args:
        window_results: List of per-window {start, end, sharpe, return_pct,
                        max_dd_pct, n_trades, icir}.

    Returns dict with aggregate statistics across all WF windows.
    """
    sharpes = [w["sharpe"] for w in window_results]
    returns = [w["return_pct"] for w in window_results]
    dds = [w["max_dd_pct"] for w in window_results]
    icirs = [w.get("icir", 0) for w in window_results]
    n_windows = len(window_results)

    return {
        "n_windows": n_windows,
        "n_windows_profitable": sum(1 for r in returns if r > 0),
        "profitable_ratio": round(sum(1 for r in returns if r > 0) / n_windows, 3) if n_windows else 0,
        "sharpe_mean": round(np.mean(sharpes), 3),
        "sharpe_std": round(np.std(sharpes, ddof=1), 3),
        "sharpe_min": round(np.min(sharpes), 3),
        "sharpe_max": round(np.max(sharpes), 3),
        "sharpe_robustness": round(np.mean(sharpes) / np.std(sharpes, ddof=1), 3) if np.std(sharpes, ddof=1) > 0 else 0.0,
        "return_mean_pct": round(np.mean(returns), 1),
        "max_dd_worst_pct": round(np.min(dds), 1),
        "max_dd_mean_pct": round(np.mean(dds), 1),
        "icir_mean": round(np.mean(icirs), 4),
        "icir_std": round(np.std(icirs, ddof=1), 4),
    }


# ══════════════════════════════════════════════════════════
# 4. Factor IC Decay Monitor
# ══════════════════════════════════════════════════════════

def factor_ic_decay(
    ic_series: np.ndarray,
    window_days: int = 252,
    step_days: int = 21,
) -> pd.DataFrame:
    """Monitor factor IC decay over time with rolling window analysis."""
    results = []
    for start in range(0, len(ic_series) - window_days, step_days):
        end = start + window_days
        window = ic_series[start:end]
        window_valid = window[~np.isnan(window)]
        if len(window_valid) < 20:
            continue
        results.append({
            "start_idx": int(start), "end_idx": int(end),
            "ic_mean": round(float(np.mean(window_valid)), 4),
            "ic_std": round(float(np.std(window_valid, ddof=1)), 4),
            "icir": round(float(np.mean(window_valid) / np.std(window_valid, ddof=1)), 4) if np.std(window_valid, ddof=1) > 0 else 0.0,
            "ic_pos_pct": round(float(np.mean(window_valid > 0)), 4),
            "n_obs": len(window_valid),
        })
    return pd.DataFrame(results)


# ══════════════════════════════════════════════════════════
# 5. ICIR Bootstrap Confidence Interval
# ══════════════════════════════════════════════════════════

def icir_bootstrap_ci(
    ic_series: np.ndarray,
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> Dict:
    """Bootstrap CI for ICIR — ratio estimator, no normality assumption."""
    rng = np.random.default_rng(seed)
    n = len(ic_series)
    icir_boot = []
    for _ in range(n_bootstrap):
        sample = rng.choice(ic_series, size=n, replace=True)
        sample = sample[~np.isnan(sample)]
        if np.std(sample, ddof=1) == 0:
            continue
        icir_boot.append(np.mean(sample) / np.std(sample, ddof=1))
    icir_boot = np.array(icir_boot)
    alpha = (1 - ci_level) / 2
    return {
        "icir_point": round(np.mean(ic_series) / np.std(ic_series, ddof=1), 4),
        "ci_lower": round(np.percentile(icir_boot, alpha * 100), 4),
        "ci_upper": round(np.percentile(icir_boot, (1 - alpha) * 100), 4),
        "ci_level": ci_level, "n_bootstrap": n_bootstrap,
    }


# ══════════════════════════════════════════════════════════
# 6. Model Version Evolution Analysis
# ══════════════════════════════════════════════════════════

def analyze_version_evolution(versions: List[Dict]) -> pd.DataFrame:
    """Analyze model version evolution — detect trends and plateaus."""
    df = pd.DataFrame(versions).sort_values("version")
    if "icir" in df.columns:
        df["icir_delta"] = df["icir"].diff()
        df["icir_cummax"] = df["icir"].cummax()
        df["is_new_best"] = df["icir"] >= df["icir_cummax"]
        df["icir_rolling3_mean"] = df["icir"].rolling(3).mean()
    if "ic_pos_ratio" in df.columns:
        df["ic_pos_delta"] = df["ic_pos_ratio"].diff()
    return df


# ══════════════════════════════════════════════════════════
# Example Usage
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  A-Share Multi-Factor Model — Statistical Diagnostics")
    print("=" * 60)

    # ── DSR ────────────────────────────────────────
    print("\n1. Deflated Sharpe Ratio")
    np.random.seed(42)
    monthly_ret = np.random.normal(0.01, 0.04, 120)
    sr_obs = np.mean(monthly_ret) / np.std(monthly_ret, ddof=1) * np.sqrt(12)
    result = deflated_sharpe_ratio(monthly_ret, sr_obs, num_trials=38)
    for k, v in result.items():
        print(f"   {k}: {v}")

    # ── BH FDR ─────────────────────────────────────
    print("\n2. Benjamini-Hochberg FDR")
    p_vals = np.random.beta(0.5, 5, 49)
    sig_mask, threshold = benjamini_hochberg(p_vals, q=0.05)
    print(f"   Factors tested: {len(p_vals)}")
    print(f"   BH threshold: {threshold:.6f}")
    print(f"   Significant (FDR 5%): {sig_mask.sum()}/{len(p_vals)}")

    # ── WF Analysis ────────────────────────────────
    print("\n3. Walk-Forward Analysis")
    wf_windows = [
        {"start": "2022-Q1", "end": "2023-Q1", "sharpe": 1.45, "return_pct": 28.3, "max_dd_pct": -12.1, "n_trades": 88, "icir": 1.05},
        {"start": "2022-Q2", "end": "2023-Q2", "sharpe": 0.92, "return_pct": 15.7, "max_dd_pct": -18.3, "n_trades": 72, "icir": 0.88},
        {"start": "2022-Q3", "end": "2023-Q3", "sharpe": 1.31, "return_pct": 22.1, "max_dd_pct": -14.5, "n_trades": 95, "icir": 1.12},
    ]
    wf_result = walk_forward_analysis(wf_windows)
    for k, v in wf_result.items():
        print(f"   {k}: {v}")

    # ── ICIR Bootstrap ─────────────────────────────
    print("\n4. ICIR Bootstrap CI")
    ic_daily = np.random.normal(0.03, 0.09, 348)
    boot_ci = icir_bootstrap_ci(ic_daily, n_bootstrap=500)
    for k, v in boot_ci.items():
        print(f"   {k}: {v}")

    # ── Haircut Sharpe ─────────────────────────────
    print("\n5. Haircut Sharpe Ratio")
    sr_h = haircut_sharpe(monthly_ret, num_trials=38)
    print(f"   Nominal Sharpe: {sr_obs:.3f}")
    print(f"   Haircut Sharpe (38 trials): {sr_h:.4f}")

    print("\n" + "=" * 60)
    print("  Done. Use these diagnostics to validate your alphas.")
    print("=" * 60)
