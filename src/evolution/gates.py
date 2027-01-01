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
