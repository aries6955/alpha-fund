"""Layer 4 Anti-Overfitting Statistical Gates: DSR, CSCV PBO, and Stationary Bootstrap SPA."""
from __future__ import annotations

from itertools import combinations
import math
from typing import Any

import numpy as np
from scipy.stats import kurtosis, norm, skew

EULER_MASCHERONI = 0.5772156649015329


def deflated_sharpe_ratio(returns: np.ndarray, n_trials: int, sr_var: float | None = None) -> float:
    """Bailey & López de Prado (2014) Deflated Sharpe Ratio (DSR).

    CRITICAL:
    - Uses unannualized per-period Sharpe ratio matching T.
    - Uses Pearson kurtosis (Gaussian = 3.0, fisher=False), NOT excess kurtosis.
    """
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    T = len(r)
    if T < 5:
        return 0.0
    sd = np.std(r, ddof=1)
    if sd < 1e-12:
        return 0.0
    sr_hat = float(np.mean(r) / sd)
    g3 = float(skew(r))
    g4 = float(kurtosis(r, fisher=False))  # Pearson kurtosis (Gaussian = 3)

    if n_trials <= 1:
        sr0 = 0.0
    else:
        var_sr = sr_var if (sr_var is not None and sr_var > 0) else (1.0 / max(T - 1, 1))
        z1 = norm.ppf(1.0 - 1.0 / n_trials)
        z2 = norm.ppf(1.0 - 1.0 / (n_trials * math.e))
        sr0 = math.sqrt(var_sr) * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)

    denom_sq = 1.0 - g3 * sr_hat + ((g4 - 1.0) / 4.0) * (sr_hat ** 2)
    denom = math.sqrt(max(denom_sq, 1e-12))
    z = (sr_hat - sr0) * math.sqrt(T - 1) / denom
    return float(norm.cdf(z))


def stationary_bootstrap_spa_pvalue(
    diff_returns: np.ndarray,
    n_boot: int = 1000,
    avg_block_len: float = 3.0,
    seed: int = 42,
) -> float:
    """
    Politis-Romano (1994) stationary bootstrap one-sided SPA p-value testing H0: E[diff] <= 0,
    where `diff_returns = cand_returns - baseline_returns` over non-overlapping evaluation periods.
    Lower p-value indicates stronger evidence that candidate beats baseline out-of-sample.
    """
    d = np.asarray(diff_returns, dtype=np.float64)
    d = d[np.isfinite(d)]
    T = len(d)
    if T < 4:
        return 1.0
    sd_obs = float(np.std(d, ddof=1))
    mean_obs = float(np.mean(d))
    if sd_obs < 1e-12:
        return 0.0 if mean_obs > 0 else 1.0

    t_obs = mean_obs / (sd_obs / math.sqrt(T))
    # Center under the least-favorable null H0: E[d] = 0
    d_null = d - mean_obs
    p_new = 1.0 / max(float(avg_block_len), 1.0)
    rng = np.random.default_rng(seed)

    exceed = 0
    for _ in range(int(n_boot)):
        idx = np.empty(T, dtype=int)
        idx[0] = int(rng.integers(0, T))
        u = rng.random(T)
        starts = rng.integers(0, T, size=T)
        for t in range(1, T):
            if u[t] < p_new:
                idx[t] = int(starts[t])
            else:
                idx[t] = (idx[t - 1] + 1) % T
        sample = d_null[idx]
        sd_b = float(np.std(sample, ddof=1))
        if sd_b < 1e-12:
            t_b = 0.0
        else:
            t_b = float(np.mean(sample)) / (sd_b / math.sqrt(T))
        if t_b >= t_obs:
            exceed += 1
    return round(float((exceed + 1) / (int(n_boot) + 1)), 4)


def cscv_pbo_score(trial_returns_matrix: np.ndarray, n_slices: int = 8) -> float:
    """
    Bailey et al. (2015) Combinatorially Symmetric Cross-Validation (CSCV) Probability of Backtest Overfitting.
    `trial_returns_matrix` has shape (T, M): T non-overlapping periods x M candidate configurations.
    Returns PBO in [0, 1] (lower is better; <= 0.45 preferred).
    """
    mat = np.asarray(trial_returns_matrix, dtype=np.float64)
    if mat.ndim != 2:
        return 1.0
    valid_rows = np.all(np.isfinite(mat), axis=1)
    mat = mat[valid_rows]
    T, M = mat.shape
    if T < 4 or M < 2:
        return 1.0

    S = min(int(n_slices), T)
    if S % 2 == 1:
        S -= 1
    if S < 4:
        return 1.0

    blocks = np.array_split(mat, S, axis=0)
    half = S // 2
    all_idx = set(range(S))
    overfit_cnt = 0
    total_splits = 0

    for is_idx in combinations(range(S), half):
        oos_idx = sorted(all_idx - set(is_idx))
        is_mat = np.vstack([blocks[i] for i in is_idx])
        oos_mat = np.vstack([blocks[i] for i in oos_idx])

        is_sr = np.mean(is_mat, axis=0) / (np.std(is_mat, axis=0, ddof=1) + 1e-9)
        oos_sr = np.mean(oos_mat, axis=0) / (np.std(oos_mat, axis=0, ddof=1) + 1e-9)
        best_is = int(np.argmax(is_sr))

        # Relative OOS rank in (0, 1): count how many candidates have OOS Sharpe <= best_is
        oos_rank = float(np.sum(oos_sr <= oos_sr[best_is]))
        omega = np.clip(oos_rank / (M + 1.0), 1e-6, 1.0 - 1e-6)
        logit = math.log(omega / (1.0 - omega))
        if logit <= 0.0:
            overfit_cnt += 1
        total_splits += 1

    if total_splits == 0:
        return 1.0
    return round(float(overfit_cnt / total_splits), 4)


def evaluate_evolution_gates(
    cand_returns: np.ndarray,
    base_returns: np.ndarray,
    trial_returns_matrix: np.ndarray,
    *,
    min_dsr: float = 0.50,
    max_pbo: float = 0.45,
    max_spa_p: float = 0.15,
) -> dict[str, Any]:
    """Run all three anti-overfitting gates (DSR, CSCV PBO, SPA p-value) on out-of-sample period returns."""
    cand = np.asarray(cand_returns, dtype=np.float64)
    base = np.asarray(base_returns, dtype=np.float64)
    mat = np.asarray(trial_returns_matrix, dtype=np.float64)
    n_trials = int(mat.shape[1]) if mat.ndim == 2 and mat.shape[1] > 0 else 1

    dsr = round(float(deflated_sharpe_ratio(cand, n_trials=n_trials)), 4)
    pbo = cscv_pbo_score(mat, n_slices=8)
    diff = cand - base
    spa_p = stationary_bootstrap_spa_pvalue(diff)
    mean_diff_pct = round(float(np.mean(diff) * 100.0), 2) if len(diff) > 0 else 0.0

    reasons: list[str] = []
    if dsr < min_dsr:
        reasons.append(f"DSR {dsr:.3f} < {min_dsr:.2f}")
    if pbo > max_pbo:
        reasons.append(f"CSCV PBO {pbo:.3f} > {max_pbo:.2f}")
    if spa_p > max_spa_p:
        reasons.append(f"SPA p={spa_p:.3f} > {max_spa_p:.2f}")
    if mean_diff_pct <= 0.0:
        reasons.append(f"相对等权平均超额 {mean_diff_pct:+.2f}% <= 0")

    return {
        "dsr": dsr,
        "pbo_score": pbo,
        "spa_pvalue": spa_p,
        "mean_diff_vs_equal_pct": mean_diff_pct,
        "n_periods": int(len(cand)),
        "n_trials": n_trials,
        "passed": len(reasons) == 0,
        "reasons": reasons,
    }
