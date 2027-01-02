import numpy as np
import pandas as pd


def _empirical_pctile(x: np.ndarray) -> float:
    last = x[-1]
    if not np.isfinite(last):
        return float("nan")
    valid = x[np.isfinite(x)]
    if len(valid) == 0:
        return float("nan")
    return float(np.mean(valid <= last))


def rolling_percentile(series: pd.Series, window: int = 485, min_periods: int = 120) -> pd.Series:
    """Compute strictly backward-looking empirical percentile rank of the latest value (NaN-safe)."""
    return series.rolling(window=window, min_periods=min_periods).apply(_empirical_pctile, raw=True)


def evaluate_crowding_flags(
    bias_pctile: float,
    up_amt_pctile: float,
    turnover_pctile: float,
    vol_price_corr_pctile: float,
) -> tuple[float, bool]:
    """Guoxin Securities (2022) 4-indicator crowding rule:
    - BIAS_20d >= 0.95 -> 1
    - Up-day turnover share 40d >= 0.95 -> 1
    - Turnover rate >= 0.95 -> 1
    - Volume-Price correlation 40d <= 0.05 -> 1
    Overheated if mean(flags) >= 0.5 (at least 2 of 4 triggered).
    """
    flags = [
        1.0 if (np.isfinite(bias_pctile) and bias_pctile >= 0.95) else 0.0,
        1.0 if (np.isfinite(up_amt_pctile) and up_amt_pctile >= 0.95) else 0.0,
        1.0 if (np.isfinite(turnover_pctile) and turnover_pctile >= 0.95) else 0.0,
        1.0 if (np.isfinite(vol_price_corr_pctile) and vol_price_corr_pctile <= 0.05) else 0.0,
    ]
    score = float(np.mean(flags))
    return score, score >= 0.5


def compute_sector_crowding(sector_df: pd.DataFrame, pctile_window: int = 485) -> pd.DataFrame:
    """Compute Guoxin 4-indicator sector crowding series for a single sector DataFrame."""
    df = sector_df.sort_values("trade_date").copy()
    close = df["close"].astype(float)
    amount = df["amount"].astype(float).fillna(0.0)
    pct = df["pct_change"].astype(float).fillna(0.0)
    turnover = df["turnover_rate"].astype(float) if "turnover_rate" in df.columns else amount / amount.rolling(250, min_periods=20).mean()

    ma20 = close.rolling(20, min_periods=10).mean()
    bias_20d = (close - ma20) / ma20.replace(0, np.nan)

    up_amt = np.where(pct > 0, amount, 0.0)
    up_amt_40d = pd.Series(up_amt, index=df.index).rolling(40, min_periods=20).sum() / amount.rolling(40, min_periods=20).sum().replace(0, np.nan)

    vol_price_corr_40d = close.rolling(40, min_periods=20).corr(amount)

    df["bias_20d_pctile"] = rolling_percentile(bias_20d, window=pctile_window)
    df["up_amt_40d_pctile"] = rolling_percentile(up_amt_40d, window=pctile_window)
    df["turnover_pctile"] = rolling_percentile(turnover, window=pctile_window)
    df["vol_price_corr_pctile"] = rolling_percentile(vol_price_corr_40d, window=pctile_window)

    scores, flags = [], []
    for row in df[["bias_20d_pctile", "up_amt_40d_pctile", "turnover_pctile", "vol_price_corr_pctile"]].itertuples(index=False):
        s, f = evaluate_crowding_flags(row[0], row[1], row[2], row[3])
        scores.append(s)
        flags.append(f)

    df["crowding_score"] = scores
    df["is_overheated"] = flags
    return df[[
        "trade_date", "bias_20d_pctile", "up_amt_40d_pctile",
        "turnover_pctile", "vol_price_corr_pctile", "crowding_score", "is_overheated"
    ]]
