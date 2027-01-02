"""Layer 2: Comp3 cross-sectional active fund scoring engine (Peer_Rep_Resid + fitETF_Alpha_Lasso + Inv_DD_Area)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.linear_model import Lasso


def compute_avg_dd_area(
    nav_window: np.ndarray,
    *,
    half_life: float = 90.0,
    current_dd_weight: float = 0.25,
) -> float:
    """
    Recency-weighted underwater drawdown area over trailing window (lower is better).
    Combines an exponential time-weighted drawdown curve (half-life ~90 trading days) with
    a 25% anchor on current underwater depth so funds that were flat early but collapsed
    recently cannot score artificially high on drawdown resilience.
    """
    if len(nav_window) == 0 or not np.all(np.isfinite(nav_window)):
        return np.nan
    peak = np.maximum.accumulate(nav_window)
    dd = np.maximum(0.0, 1.0 - nav_window / np.maximum(peak, 1e-12))
    n = len(dd)
    if n == 1 or half_life <= 0:
        return float(np.mean(dd))
    weights = np.power(0.5, np.arange(n - 1, -1, -1, dtype=float) / float(half_life))
    weights /= float(weights.sum())
    ewm_dd = float(np.dot(weights, dd))
    cw = float(np.clip(current_dd_weight, 0.0, 1.0))
    return float((1.0 - cw) * ewm_dd + cw * float(dd[-1]))


def compute_fit_etf_alpha_lasso(fund_r: np.ndarray, etf_mat: np.ndarray) -> float:
    """Sparse non-negative LASSO (<=4 ETFs) + OLS refit annualized intercept alpha."""
    if len(fund_r) < 60 or etf_mat.shape[1] == 0:
        return 0.0
    model = Lasso(alpha=2.5e-5, positive=True, max_iter=500)
    model.fit(etf_mat, fund_r)
    coef = model.coef_
    top_idx = np.argsort(coef)[::-1]
    sel = [int(i) for i in top_idx[:4] if coef[i] > 0.03]
    if not sel:
        corrs = np.abs(np.corrcoef(etf_mat.T, fund_r)[:-1, -1])
        corrs = np.nan_to_num(corrs, nan=0.0)
        sel = [int(np.argmax(corrs))]
    X = np.column_stack([np.ones(len(fund_r)), etf_mat[:, sel]])
    beta, _, _, _ = np.linalg.lstsq(X, fund_r, rcond=None)
    return float(beta[0] * 242.0)


def clipped_zscore(series: pd.Series, clip: float = 3.0) -> pd.Series:
    vals = series.astype(float)
    m = vals.mean(skipna=True)
    s = vals.std(skipna=True, ddof=0)
    if not np.isfinite(s) or s < 1e-12:
        return pd.Series(0.0, index=series.index)
    return ((vals - m) / s).clip(-clip, clip).fillna(0.0)


def compute_peer_rep_resid_nnls(fund_r: np.ndarray, peer_mat: np.ndarray) -> float:
    """
    Non-negative peer replication residual (annualized intercept alpha).
    Solves min_{alpha in R, beta >= 0} ||fund_r - alpha - peer_mat @ beta||_2^2 via Frisch-Waugh-Lovell centering + NNLS,
    preventing extreme long/short collinearity weights across highly correlated peer funds.
    """
    if len(fund_r) < 30 or peer_mat.shape[1] == 0:
        return 0.0
    y_mean = float(np.mean(fund_r))
    x_mean = np.mean(peer_mat, axis=0)
    beta, _ = nnls(peer_mat - x_mean, fund_r - y_mean)
    alpha = y_mean - float(x_mean @ beta)
    return float(alpha * 242.0)


def compute_comp3_cross_section(
    nav_df: pd.DataFrame,
    etf_ret_df: pd.DataFrame,
    sector_ret_df: pd.DataFrame,
    eligible_codes: list[str],
    weights: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    window: int = 242,
    twin_corr_threshold: float = 0.96,
) -> pd.DataFrame:
    """
    Compute causal Comp3 cross-section at the latest date T of `nav_df`.
    Returns DataFrame indexed by `fund_code` with raw factors, Z-scores, comp3_score, rank_pct, and primary_sector.
    """
    codes = [c for c in eligible_codes if c in nav_df.columns]
    if len(codes) < 5 or len(nav_df) < window:
        return pd.DataFrame()

    nav_w = nav_df[codes].iloc[-window:].ffill()
    # No bfill: funds with leading gaps inside the window are dropped rather than given fake zero returns.
    nav_w = nav_w.loc[:, nav_w.notna().all()]
    codes = list(nav_w.columns)
    if len(codes) < 5:
        return pd.DataFrame()
    if len(nav_df) >= window + 1:
        nav_ext = nav_df[codes].iloc[-(window + 1) :].ffill()
        ret_w = nav_ext.pct_change(fill_method=None).iloc[1:].fillna(0.0)
    else:
        ret_w = nav_w.pct_change(fill_method=None).iloc[1:].fillna(0.0)

    W = ret_w.values  # (T_ret, N)
    N = len(codes)

    # Align ETF replication basis strictly to `ret_w.index` (zero fake day-0 return mismatch)
    etf_aligned = etf_ret_df.reindex(ret_w.index).fillna(0.0).values
    sec_aligned = sector_ret_df.reindex(ret_w.index).fillna(0.0)

    # Pairwise correlation matrix for Top-5 Peer Replication Residual
    corr = np.corrcoef(W.T)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, -999.0)

    # Primary sector mapping via trailing 60d max correlation
    W60 = W[-60:]
    S60 = sec_aligned.iloc[-60:].values
    sec_names = list(sec_aligned.columns)
    if S60.shape[1] > 0:
        Wc = W60 - W60.mean(axis=0, keepdims=True)
        Sc = S60 - S60.mean(axis=0, keepdims=True)
        denom = np.outer(np.linalg.norm(Wc, axis=0) + 1e-12, np.linalg.norm(Sc, axis=0) + 1e-12)
        psec_idx = np.argmax((Wc.T @ Sc) / denom, axis=1)
        primary_sectors = [sec_names[i] for i in psec_idx]
    else:
        primary_sectors = ["UNKNOWN"] * N

    fit_etf = np.zeros(N)
    peer_resid = np.zeros(N)
    inv_dda = np.zeros(N)
    nav_vs_ma120 = np.zeros(N)
    above_ma120 = np.ones(N, dtype=bool)
    vol_242 = np.std(W, axis=0, ddof=1) * np.sqrt(242.0)

    k_peers = min(5, max(1, N - 1))
    ma_win = min(120, nav_w.shape[0])
    for j in range(N):
        fit_etf[j] = compute_fit_etf_alpha_lasso(W[:, j], etf_aligned)
        row_c = corr[j]
        # Exclude near-identical twin/clone funds (same manager / duplicate share class) when genuine peers exist
        non_twin = np.where((row_c <= twin_corr_threshold) & (row_c > -900.0))[0]
        if len(non_twin) >= k_peers:
            peers = non_twin[np.argsort(row_c[non_twin])[::-1][:k_peers]]
        else:
            peers = np.argsort(row_c)[::-1][:k_peers]
        peer_resid[j] = compute_peer_rep_resid_nnls(W[:, j], W[:, peers])
        nav_col = nav_w.values[:, j]
        inv_dda[j] = -compute_avg_dd_area(nav_col)
        ma120 = float(np.mean(nav_col[-ma_win:]))
        ratio = (float(nav_col[-1]) / ma120 - 1.0) if ma120 > 1e-12 else 0.0
        nav_vs_ma120[j] = ratio
        above_ma120[j] = bool(ratio >= 0.0)

    df = pd.DataFrame(
        {
            "vol_242": vol_242,
            "fit_etf_alpha": fit_etf,
            "peer_rep_resid": peer_resid,
            "inv_dd_area": inv_dda,
            "primary_sector": primary_sectors,
            "nav_vs_ma120": nav_vs_ma120,
            "above_ma120": above_ma120,
        },
        index=pd.Index(codes, name="fund_code"),
    )
    df["z_fit_etf"] = clipped_zscore(df["fit_etf_alpha"])
    df["z_peer_resid"] = clipped_zscore(df["peer_rep_resid"])
    df["z_inv_dda"] = clipped_zscore(df["inv_dd_area"])

    w1, w2, w3 = weights
    w_sum = w1 + w2 + w3
    w1, w2, w3 = w1 / w_sum, w2 / w_sum, w3 / w_sum
    df["comp3_score"] = w1 * df["z_fit_etf"] + w2 * df["z_peer_resid"] + w3 * df["z_inv_dda"]
    df["rank_pct"] = df["comp3_score"].rank(ascending=False, pct=True)
    return df.sort_values("comp3_score", ascending=False)
