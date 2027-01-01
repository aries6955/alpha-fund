"""Layer 4: Offline Three-Boundary Slow Evolution (Causal Quarterly Rolling ICIR in [0.20, 0.50])."""
from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import SQLITE_PATH
from src.db.sqlite_client import get_sqlite_connection


def project_bounded_weights(
    raw_weights: tuple[float, float, float] | list[float] | np.ndarray,
    lower: float = 0.20,
    upper: float = 0.50,
) -> tuple[float, float, float]:
    """Project 3 non-negative weights onto {sum=1, lower<=w<=upper} via clamp-and-redistribute."""
    w = np.asarray(list(raw_weights), dtype=float)
    if w.shape != (3,):
        raise ValueError("exactly 3 weights are required")
    if not np.all(np.isfinite(w)) or np.any(w < 0) or float(w.sum()) <= 0:
        raise ValueError("weights must be finite, non-negative and sum > 0")
    if 3 * lower > 1.0 + 1e-9 or 3 * upper < 1.0 - 1e-9:
        raise ValueError("weight bounds cannot sum to 1")
    w = w / w.sum()
    fixed = np.zeros(3, dtype=bool)

    def _rescale_free() -> None:
        free = ~fixed
        if not np.any(free):
            return
        remaining = 1.0 - float(w[fixed].sum())
        free_sum = float(w[free].sum())
        if free_sum <= 0:
            w[free] = remaining / int(free.sum())
        else:
            w[free] = w[free] / free_sum * remaining

    for _ in range(6):
        high_idx = (~fixed) & (w > upper + 1e-12)
        if np.any(high_idx):
            w[high_idx] = upper
            fixed |= high_idx
            _rescale_free()
            continue
        low_idx = (~fixed) & (w < lower - 1e-12)
        if np.any(low_idx):
            w[low_idx] = lower
            fixed |= low_idx
            _rescale_free()
            continue
        break
    w = np.clip(w, lower, upper)
    return (round(float(w[0]), 4), round(float(w[1]), 4), round(float(w[2]), 4))


def compute_causal_rolling_icir_weights(
    factor_history: dict[str, dict[int, np.ndarray]],
    nav_mat: np.ndarray,
    eligible_masks: np.ndarray,
    as_of_idx: int,
    horizon_td: int = 120,
    min_periods: int = 4,
    weight_bounds: tuple[float, float] = (0.20, 0.50),
) -> tuple[float, float, float]:
    """
    Strictly causal expanding-window Rank ICIR weights for (fitETF_Alpha, Peer_Rep_Resid, Inv_DD_Area).
    Only uses periods `s` where `s + horizon_td <= as_of_idx`. Clips each weight to [0.20, 0.50].
    """
    keys = ["z_fit_etf", "z_peer_resid", "z_inv_dda"]
    available_pts = sorted(t for t in factor_history[keys[0]].keys() if t + horizon_td <= as_of_idx)
    if len(available_pts) < min_periods:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)

    ic_lists: dict[str, list[float]] = {k: [] for k in keys}
    for s in available_pts:
        m = eligible_masks[s]
        if m.sum() < 20:
            continue
        fwd = nav_mat[s + horizon_td, m] / np.maximum(nav_mat[s, m], 1e-12) - 1.0
        for k in keys:
            sig = factor_history[k][s][m]
            ok = np.isfinite(sig) & np.isfinite(fwd)
            if ok.sum() >= 20:
                ic, _ = spearmanr(sig[ok], fwd[ok])
                if np.isfinite(ic):
                    ic_lists[k].append(float(ic))

    scores = []
    for k in keys:
        arr = np.array(ic_lists[k], dtype=float)
        if len(arr) >= 3:
            icir = float(np.mean(arr) / (np.std(arr, ddof=1) + 1e-6))
        else:
            icir = 0.0
        scores.append(max(icir, 0.05))

    lo, hi = weight_bounds
    return project_bounded_weights(tuple(scores), lower=lo, upper=hi)


def register_evolution_candidate(
    version_id: str,
    weights: tuple[float, float, float],
    pbo_score: float | None = None,
    spa_pvalue: float | None = None,
    notes: str = "",
    activate: bool = False,
    db_path: Path | str = SQLITE_PATH,
) -> dict:
    """Save a candidate evolution version into SQLite (defaults to is_active=0 pending human approval)."""
    vals = tuple(float(x) for x in weights)
    if (
        len(vals) != 3
        or any((not math.isfinite(x)) or x < 0.20 - 1e-6 or x > 0.50 + 1e-6 for x in vals)
        or abs(sum(vals) - 1.0) > 1e-3
    ):
        raise ValueError("evolution weights must be 3 finite values in [0.20, 0.50] summing to 1")
    now = datetime.now(timezone.utc).isoformat()
    con = get_sqlite_connection(db_path)
    try:
        if activate:
            con.execute("UPDATE evolution_versions SET is_active = 0")
        con.execute(
            """
            INSERT INTO evolution_versions (
                version_id, w_fit_etf, w_peer_resid, w_inv_dda,
                pbo_score, spa_pvalue, is_active, notes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(version_id) DO UPDATE SET
                w_fit_etf=excluded.w_fit_etf,
                w_peer_resid=excluded.w_peer_resid,
                w_inv_dda=excluded.w_inv_dda,
                pbo_score=excluded.pbo_score,
                spa_pvalue=excluded.spa_pvalue,
                is_active=excluded.is_active,
                notes=excluded.notes
            """,
            (
                version_id,
                float(weights[0]),
                float(weights[1]),
                float(weights[2]),
                pbo_score,
                spa_pvalue,
                1 if activate else 0,
                notes,
                now,
            ),
        )
        con.commit()
        row = con.execute("SELECT * FROM evolution_versions WHERE version_id = ?", (version_id,)).fetchone()
        return dict(row)
    finally:
        con.close()
