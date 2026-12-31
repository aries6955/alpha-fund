from itertools import combinations
import math
import numpy as np
from scipy.stats import norm, kurtosis, skew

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


def compute_pbo_cscv(return_matrix: np.ndarray, n_blocks: int = 8) -> float:
    """Bailey et al. (2017) Combinatorially Symmetric Cross-Validation (CSCV) PBO.

    Args:
        return_matrix: shape (T, N) where N is number of candidate strategies/variants.
        n_blocks: even integer S (default 8 -> 70 partitions).
    """
    M = np.asarray(return_matrix, dtype=np.float64)
    T, N = M.shape
    if n_blocks % 2 != 0 or N < 2 or T < n_blocks * 4:
        return 1.0
    block_size = T // n_blocks
    trimmed = M[: block_size * n_blocks]
    blocks = [trimmed[i * block_size : (i + 1) * block_size] for i in range(n_blocks)]

    half = n_blocks // 2
    neg_logits = 0
    total = 0
    all_idx = set(range(n_blocks))

    def _sr(arr: np.ndarray) -> np.ndarray:
        mu = np.mean(arr, axis=0)
        sd = np.std(arr, axis=0, ddof=1)
        return np.where(sd > 1e-12, mu / sd, 0.0)

    for train_blocks in combinations(range(n_blocks), half):
        test_blocks = sorted(all_idx - set(train_blocks))
        J = np.vstack([blocks[i] for i in train_blocks])
        J_bar = np.vstack([blocks[i] for i in test_blocks])
        sr_is = _sr(J)
        sr_oos = _sr(J_bar)
        n_star = int(np.argmax(sr_is))
        # Relative OOS rank in (0, 1)
        rank_oos = float(np.sum(sr_oos <= sr_oos[n_star])) / (N + 1.0)
        rank_oos = min(max(rank_oos, 1e-6), 1.0 - 1e-6)
        logit = math.log(rank_oos / (1.0 - rank_oos))
        if logit < 0:
            neg_logits += 1
        total += 1
    return float(neg_logits / total) if total > 0 else 1.0


def cpcv_splits(
    n_samples: int,
    n_blocks: int = 6,
    k_test: int = 2,
    purge_len: int = 20,
    embargo_len: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """López de Prado (2018, AFML Ch. 12) Combinatorial Purged Cross-Validation splits."""
    bounds = np.linspace(0, n_samples, n_blocks + 1, dtype=int)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for test_blocks in combinations(range(n_blocks), k_test):
        test_mask = np.zeros(n_samples, dtype=bool)
        exclude_mask = np.zeros(n_samples, dtype=bool)
        for b in test_blocks:
            s, e = int(bounds[b]), int(bounds[b + 1])
            test_mask[s:e] = True
            # Purge before test block start, embargo after test block end
            p_start = max(0, s - purge_len)
            e_end = min(n_samples, e + embargo_len)
            exclude_mask[p_start:e_end] = True
        train_idx = np.where(~exclude_mask)[0]
        test_idx = np.where(test_mask)[0]
        splits.append((train_idx, test_idx))
    return splits


def hansen_spa_pvalue(benchmark_rets: np.ndarray, strategy_matrix: np.ndarray, reps: int = 300, seed: int = 42) -> float:
    """Hansen (2005) Superior Predictive Ability test via `arch.bootstrap.SPA`.
    Tests H0: no strategy beats the benchmark (loss = -return). Returns consistent p-value.
    """
    try:
        from arch.bootstrap import SPA
    except ImportError as exc:
        raise RuntimeError("hansen_spa_pvalue requires optional package 'arch' (install via `uv add arch`).") from exc
    bm_loss = -np.asarray(benchmark_rets, dtype=np.float64)
    st_loss = -np.asarray(strategy_matrix, dtype=np.float64)
    if st_loss.ndim == 1:
        st_loss = st_loss[:, None]
    spa = SPA(bm_loss, st_loss, reps=reps, seed=seed)
    spa.compute()
    return float(spa.pvalues["consistent"])
