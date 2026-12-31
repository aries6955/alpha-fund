"""Layer 1: S7 Market Thermometer (display-only environmental context; NEVER silences daily recommendations)."""
from __future__ import annotations

from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class ThermometerSnapshot:
    trade_date: str
    regime: str  # OFFENSIVE | BREAKOUT_UNLOCK | DEFENSIVE
    breadth_60: float
    csi300_ret: float
    csi300_vol_ratio: float
    overheated_sectors: list[str]


def compute_market_thermometer(
    sec_close_df: pd.DataFrame,
    csi300_df: pd.DataFrame,
    overheated_sectors: list[str] | None = None,
) -> ThermometerSnapshot:
    """
    Causal daily S7 state machine with [0.30, 0.40] Breadth_60 hysteresis and CSI 300 volume-breakout unlock.
    Used strictly as market climate badge & yellow-alert reference; does NOT suppress fund recommendations.
    """
    dates = sec_close_df.index.intersection(csi300_df.index).sort_values()
    if len(dates) == 0:
        raise ValueError("No overlapping trading dates for market thermometer.")

    sc = sec_close_df.loc[dates]
    bm = csi300_df.loc[dates]

    breadth_60 = (sc > sc.rolling(60).mean()).mean(axis=1).fillna(0.0)
    bm_ret = bm["pct_change"].astype(float).fillna(0.0)
    bm_vol = bm["volume"].astype(float).fillna(0.0)
    bm_vol_ratio = (bm_vol / bm_vol.rolling(20).mean()).replace([float("inf"), float("-inf")], 1.0).fillna(1.0)
    sig_breakout = (bm_ret >= 0.025) & (bm_vol_ratio >= 1.50)

    regime = "DEFENSIVE"
    unlock_rem = 0
    for i in range(len(dates)):
        b60 = float(breadth_60.iloc[i])
        brk = bool(sig_breakout.iloc[i])
        if regime == "DEFENSIVE":
            if brk:
                regime = "BREAKOUT_UNLOCK"
                unlock_rem = 20
            elif b60 >= 0.40:
                regime = "OFFENSIVE"
        else:
            if brk:
                regime = "BREAKOUT_UNLOCK"
                unlock_rem = 20
            elif unlock_rem == 0:
                regime = "DEFENSIVE" if b60 < 0.30 else "OFFENSIVE"
        if unlock_rem > 0:
            unlock_rem -= 1

    last_dt = str(dates[-1])
    return ThermometerSnapshot(
        trade_date=last_dt,
        regime=regime,
        breadth_60=round(float(breadth_60.iloc[-1]), 4),
        csi300_ret=round(float(bm_ret.iloc[-1]), 5),
        csi300_vol_ratio=round(float(bm_vol_ratio.iloc[-1]), 3),
        overheated_sectors=sorted(overheated_sectors or []),
    )
