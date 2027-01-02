"""Layer 4: Offline Three-Boundary Slow Evolution, Statistical Gates, & Web What-If Preview."""
from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import DUCKDB_PATH, SQLITE_PATH
from src.db.duckdb_client import get_duckdb_connection
from src.db.sqlite_client import get_active_evolution_version, get_sqlite_connection, init_sqlite
from src.evolution.gates import evaluate_evolution_gates

BASELINE_VERSION_ID = "v2.0.0-equal"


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
    # Keep exact sum == 1.0000 after 4-decimal rounding
    r0, r1 = round(float(w[0]), 4), round(float(w[1]), 4)
    r2 = round(1.0 - r0 - r1, 4)
    if r2 < lower - 1e-6 or r2 > upper + 1e-6:
        return (round(float(w[0]), 4), round(float(w[1]), 4), round(float(w[2]), 4))
    return (r0, r1, r2)


def compute_causal_rolling_icir_weights(
    factor_history: dict[str, dict[int, np.ndarray]],
    nav_mat: np.ndarray,
    eligible_masks: np.ndarray,
    as_of_idx: int,
    horizon_td: int = 120,
    min_periods: int = 4,
    weight_bounds: tuple[float, float] = (0.20, 0.50),
    min_spacing_td: int = 0,
) -> tuple[float, float, float]:
    """
    Strictly causal expanding-window Rank ICIR weights for (fitETF_Alpha, Peer_Rep_Resid, Inv_DD_Area).
    Only uses periods `s` where `s + horizon_td <= as_of_idx`. Clips each weight to [0.20, 0.50].
    When `min_spacing_td > 0`, enforces non-overlapping sampling spaced by at least `min_spacing_td`.
    """
    keys = ["z_fit_etf", "z_peer_resid", "z_inv_dda"]
    raw_pts = sorted(t for t in factor_history[keys[0]].keys() if t + horizon_td <= as_of_idx)
    if min_spacing_td > 0:
        available_pts: list[int] = []
        last_s = -10**9
        for s in raw_pts:
            if s - last_s >= min_spacing_td:
                available_pts.append(s)
                last_s = s
    else:
        available_pts = raw_pts

    if len(available_pts) < min_periods:
        return (0.3333, 0.3333, 0.3334)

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
    allow_overwrite: bool = True,
) -> dict:
    """Save a candidate evolution version into SQLite (defaults to is_active=0 pending human approval)."""
    vid = version_id.strip()
    if vid == BASELINE_VERSION_ID:
        raise ValueError(f"默认等权基准方案 {BASELINE_VERSION_ID} 不允许覆盖修改。")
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
        if not allow_overwrite:
            existing = con.execute(
                "SELECT version_id FROM evolution_versions WHERE version_id = ?", (vid,)
            ).fetchone()
            if existing is not None:
                raise FileExistsError(f"权重方案 {vid} 已存在，请更换方案名称。")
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
                vid,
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
        row = con.execute("SELECT * FROM evolution_versions WHERE version_id = ?", (vid,)).fetchone()
        return dict(row)
    finally:
        con.close()


def delete_evolution_version(
    version_id: str,
    db_path: Path | str = SQLITE_PATH,
) -> tuple[bool, str]:
    """Delete a non-active, non-baseline custom evolution version."""
    vid = version_id.strip()
    if vid == BASELINE_VERSION_ID:
        return False, f"默认等权基准方案 {BASELINE_VERSION_ID} 不允许删除。"
    con = get_sqlite_connection(db_path)
    try:
        row = con.execute("SELECT version_id, is_active FROM evolution_versions WHERE version_id = ?", (vid,)).fetchone()
        if row is None:
            return False, f"未找到权重方案 {vid}。"
        if int(row["is_active"]) == 1:
            return False, "当前正在使用的方案不能直接删除，请先切换到其他方案。"
        con.execute("DELETE FROM evolution_versions WHERE version_id = ?", (vid,))
        con.commit()
        return True, f"已删除权重方案 {vid}。"
    finally:
        con.close()


def preview_weight_scheme(
    raw_weights: tuple[float, float, float],
    duckdb_path: Path | str = DUCKDB_PATH,
    sqlite_path: Path | str = SQLITE_PATH,
    top_k: int = 3,
) -> dict[str, Any]:
    """
    Lightweight What-If preview (<50ms, reads only latest cross-section from DuckDB read_only=True):
    Shows exact normalized weights and simulates how the latest Top-3 ranking would change
    under the proposed weights (preserving Skip Top-5%, non-Top5 hard vetos, z_inv_dda>=0 & sector diversity).
    """
    norm = project_bounded_weights(raw_weights)
    was_adjusted = any(abs(float(a) - float(b)) > 1e-3 for a, b in zip(raw_weights, norm))

    init_sqlite(sqlite_path)
    evo = get_active_evolution_version(sqlite_path)
    duck_p = Path(duckdb_path)
    base_out: dict[str, Any] = {
        "normalized_weights": {
            "w_fit_etf": norm[0],
            "w_peer_resid": norm[1],
            "w_inv_dda": norm[2],
        },
        "was_adjusted": was_adjusted,
        "active_version_id": evo["version_id"],
        "trade_date": None,
        "eligible_count": 0,
        "current_top3": [],
        "simulated_top3": [],
        "overlap_count": 0,
        "note": "当前尚无已保存的 Comp3 截面打分数据，运行一次推荐后即可预览试算效果。",
    }
    if not duck_p.exists():
        return base_out

    dcon = get_duckdb_connection(duck_p, read_only=True)
    try:
        dt_row = dcon.execute("SELECT MAX(trade_date) FROM comp3_scores_daily").fetchone()
        if not dt_row or dt_row[0] is None:
            return base_out
        latest_dt = dt_row[0]
        sc_df = dcon.execute(
            """
            SELECT fund_code, z_fit_etf, z_peer_resid, z_inv_dda, comp3_score, primary_sector
            FROM comp3_scores_daily
            WHERE trade_date = ?
            """,
            [latest_dt],
        ).df()
        ma_df = dcon.execute(
            """
            WITH recent AS (
                SELECT fund_code, trade_date, adj_nav,
                       ROW_NUMBER() OVER (PARTITION BY fund_code ORDER BY trade_date DESC) AS rn
                FROM fund_nav_daily
                WHERE trade_date <= ?
            )
            SELECT fund_code,
                   MAX(CASE WHEN rn = 1 THEN adj_nav END) AS last_nav,
                   AVG(adj_nav) AS ma120
            FROM recent
            WHERE rn <= 120
            GROUP BY fund_code
            """,
            [latest_dt],
        ).df()
    finally:
        dcon.close()

    if sc_df.empty:
        return base_out

    above_ma120_map: dict[str, bool] = {}
    if not ma_df.empty:
        for _, mr in ma_df.iterrows():
            lnav = mr["last_nav"]
            m120 = mr["ma120"]
            if pd.notna(lnav) and pd.notna(m120) and float(m120) > 1e-12:
                above_ma120_map[str(mr["fund_code"])] = float(lnav) >= float(m120)

    latest_dt_str = str(pd.to_datetime(latest_dt).date())
    con = get_sqlite_connection(sqlite_path)
    try:
        meta_rows = con.execute("SELECT fund_code, fund_name, latest_aum_cny FROM fund_meta").fetchall()
        cur_rec_rows = con.execute(
            """
            SELECT rank, role, fund_code, fund_name, comp3_score, primary_sector
            FROM daily_recommendations
            WHERE trade_date = ?
            ORDER BY rank ASC
            """,
            (latest_dt_str,),
        ).fetchall()
        veto_rows = con.execute(
            "SELECT fund_code, veto_reason FROM veto_audit_log WHERE trade_date = ?",
            (latest_dt_str,),
        ).fetchall()
        therm_row = con.execute(
            "SELECT overheated_sectors_json FROM market_thermometer WHERE trade_date = ?",
            (latest_dt_str,),
        ).fetchone()
    finally:
        con.close()

    import json
    from src.config import MIN_FUND_AUM_CNY

    overheated_sectors: set[str] = set()
    if therm_row and therm_row["overheated_sectors_json"]:
        try:
            overheated_sectors = set(json.loads(therm_row["overheated_sectors_json"]))
        except Exception:
            overheated_sectors = set()

    fund_names = {str(r["fund_code"]): str(r["fund_name"] or r["fund_code"]) for r in meta_rows}
    mini_funds: set[str] = set()
    if MIN_FUND_AUM_CNY > 0:
        for r in meta_rows:
            av = r["latest_aum_cny"]
            if av is not None:
                try:
                    if float(av) > 0 and float(av) < MIN_FUND_AUM_CNY:
                        mini_funds.add(str(r["fund_code"]))
                except Exception:
                    pass
    # Preserve non-Top5 hard vetos recorded on that date (Top-5% membership itself re-evaluates under new weights)
    hard_vetoed = {str(r["fund_code"]) for r in veto_rows if str(r["veto_reason"]) != "SKIP_TOP5_PCT"} | mini_funds

    sc_df = sc_df.copy()
    sc_df["sim_score"] = (
        norm[0] * sc_df["z_fit_etf"].astype(float)
        + norm[1] * sc_df["z_peer_resid"].astype(float)
        + norm[2] * sc_df["z_inv_dda"].astype(float)
    )
    sc_df = sc_df.sort_values("sim_score", ascending=False).reset_index(drop=True)
    n_total = len(sc_df)
    skip_n = max(1, int(0.05 * n_total)) if n_total >= 10 else 0
    zone_limit = min(n_total, max(skip_n + max(top_k * 5, 15), int(0.20 * n_total)))

    sim_recs: list[dict[str, Any]] = []
    deferred_same_sec: list[dict[str, Any]] = []
    deferred_headwind: list[dict[str, Any]] = []
    deferred_weak_dd: list[dict[str, Any]] = []
    beyond_zone: list[dict[str, Any]] = []
    sec_counts: dict[str, int] = {}

    for idx, row in sc_df.iterrows():
        if idx < skip_n:
            continue
        fc = str(row["fund_code"])
        psec = str(row["primary_sector"] or "UNKNOWN")
        if fc in hard_vetoed or psec in overheated_sectors:
            continue
        is_stabilized = above_ma120_map.get(fc, True)
        item = {
            "fund_code": fc,
            "fund_name": fund_names.get(fc, fc),
            "sim_score": round(float(row["sim_score"]), 4),
            "orig_score": round(float(row["comp3_score"]), 4),
            "z_fit_etf": round(float(row["z_fit_etf"]), 2),
            "z_peer_resid": round(float(row["z_peer_resid"]), 2),
            "z_inv_dda": round(float(row["z_inv_dda"]), 2),
            "primary_sector": psec,
            "trend_status": "STABILIZED" if is_stabilized else "HEADWIND",
            "rank_in_pool": int(idx) + 1,
        }
        in_zone = int(idx) < zone_limit
        if in_zone:
            if float(row["z_inv_dda"]) < 0.0:
                deferred_weak_dd.append(item)
            elif not is_stabilized:
                deferred_headwind.append(item)
            elif psec != "UNKNOWN" and sec_counts.get(psec, 0) >= 1:
                deferred_same_sec.append(item)
            else:
                sim_recs.append(item)
                if psec != "UNKNOWN":
                    sec_counts[psec] = sec_counts.get(psec, 0) + 1
        elif len(sim_recs) + len(deferred_same_sec) + len(deferred_headwind) + len(deferred_weak_dd) + len(beyond_zone) < top_k:
            beyond_zone.append(item)
        if len(sim_recs) >= top_k:
            break
        if not in_zone and (len(sim_recs) + len(deferred_same_sec) + len(deferred_headwind) + len(deferred_weak_dd)) >= top_k:
            break

    if len(sim_recs) < top_k:
        for pool in (deferred_same_sec, deferred_headwind, deferred_weak_dd, beyond_zone):
            for it in pool:
                if len(sim_recs) >= top_k:
                    break
                sim_recs.append(it)

    for rank_num, it in enumerate(sim_recs, start=1):
        it["rank"] = rank_num
        it["role"] = "PRIMARY" if rank_num == 1 else "BACKUP"

    cur_top3 = [
        {
            "rank": int(r["rank"]),
            "role": str(r["role"]),
            "fund_code": str(r["fund_code"]),
            "fund_name": str(r["fund_name"]),
            "comp3_score": round(float(r["comp3_score"]), 4),
            "primary_sector": str(r["primary_sector"] or "UNKNOWN"),
        }
        for r in cur_rec_rows
    ]
    cur_codes = {x["fund_code"] for x in cur_top3}
    sim_codes = {x["fund_code"] for x in sim_recs}
    overlap = len(cur_codes & sim_codes)

    return {
        "normalized_weights": {
            "w_fit_etf": norm[0],
            "w_peer_resid": norm[1],
            "w_inv_dda": norm[2],
        },
        "was_adjusted": was_adjusted,
        "active_version_id": evo["version_id"],
        "trade_date": latest_dt_str,
        "eligible_count": n_total,
        "current_top3": cur_top3,
        "simulated_top3": sim_recs,
        "overlap_count": overlap,
        "note": (
            f"基于 {latest_dt_str} 最新截面（{n_total} 只合格基金，沿用当日已知非Top5否决）试算："
            f"预计 Top-3 与当前方案重合 {overlap}/{len(cur_top3) or top_k} 只（完整重算时还会重新核验新入围基金的公告与季报）。"
        ),
    }


def _eval_weights_on_cross_section(df: pd.DataFrame, weights: tuple[float, float, float]) -> float:
    """Evaluate equal-weight forward return of the 5%-20% candidate zone under `weights` on one cross-section."""
    if len(df) < 15:
        return float("nan")
    scores = (
        weights[0] * df["z_fit_etf"].to_numpy(dtype=float)
        + weights[1] * df["z_peer_resid"].to_numpy(dtype=float)
        + weights[2] * df["z_inv_dda"].to_numpy(dtype=float)
    )
    order = np.argsort(scores)[::-1]
    n = len(order)
    lo = max(1, int(0.05 * n))
    hi = max(lo + 3, int(0.20 * n))
    zone = order[lo:min(hi, n)]
    fwd = df["fwd_ret"].to_numpy(dtype=float)[zone]
    ok = fwd[np.isfinite(fwd)]
    return float(np.mean(ok)) if len(ok) else float("nan")


def run_offline_slow_evolution(
    duckdb_path: Path | str = DUCKDB_PATH,
    sqlite_path: Path | str = SQLITE_PATH,
    horizon_td: int = 120,
    min_periods: int = 4,
    register: bool = False,
    version_id: str | None = None,
) -> dict[str, Any]:
    """
    Offline Layer 4 Slow Evolution pipeline (run locally or in CI, never in VPS web process):
    1. Samples strictly causal, non-overlapping cross-sections spaced by `>= horizon_td` trading days.
    2. Computes causal Rank ICIR weights bounded in [0.20, 0.50].
    3. Runs DSR, CSCV PBO, and Stationary Bootstrap SPA anti-overfitting gates vs equal-weight baseline.
    4. Optionally registers candidate into SQLite `evolution_versions` with `is_active=0` (pending approval).
    """
    duck_p = Path(duckdb_path)
    init_sqlite(sqlite_path)
    if not duck_p.exists():
        return {"ok": False, "reason": "DuckDB 不存在，无法执行离线慢进化。", "n_periods": 0}

    dcon = get_duckdb_connection(duck_p, read_only=True)
    try:
        sc_dates_df = dcon.execute(
            "SELECT DISTINCT trade_date FROM comp3_scores_daily ORDER BY trade_date"
        ).df()
        nav_dates_df = dcon.execute(
            "SELECT DISTINCT trade_date FROM fund_nav_daily ORDER BY trade_date"
        ).df()
        if sc_dates_df.empty or nav_dates_df.empty:
            return {"ok": False, "reason": "历史因子截面或净值数据为空。", "n_periods": 0}

        sc_dates = [pd.to_datetime(d).date() for d in sc_dates_df["trade_date"]]
        nav_dates = pd.Index([pd.to_datetime(d).date() for d in nav_dates_df["trade_date"]]).sort_values()

        # Select strictly non-overlapping causal evaluation windows (T+1 -> T+1+horizon_td)
        pairs: list[tuple[date, date, date]] = []
        last_pos = -10**9
        for dt in sc_dates:
            pos0 = int(nav_dates.searchsorted(dt, side="right"))
            if pos0 + horizon_td < len(nav_dates) and pos0 - last_pos >= horizon_td:
                pairs.append((dt, nav_dates[pos0], nav_dates[pos0 + horizon_td]))
                last_pos = pos0

        if len(pairs) < min_periods:
            return {
                "ok": False,
                "reason": (
                    f"非重叠 {horizon_td} 交易日独立样本不足：当前仅 {len(pairs)} 期"
                    f"（至少需要 {min_periods} 期）。请继续积累数据或保持等权基准。"
                ),
                "n_periods": len(pairs),
                "min_periods": min_periods,
                "horizon_td": horizon_td,
            }

        pairs_df = pd.DataFrame(pairs, columns=["trade_date", "entry_date", "fwd_date"])
        dcon.register("tmp_evo_pairs", pairs_df)
        try:
            joined = dcon.execute(
                """
                SELECT s.trade_date, s.fund_code, s.z_fit_etf, s.z_peer_resid, s.z_inv_dda,
                       (n1.adj_nav / n0.adj_nav - 1.0) AS fwd_ret
                FROM comp3_scores_daily s
                INNER JOIN tmp_evo_pairs p ON s.trade_date = p.trade_date
                INNER JOIN fund_nav_daily n0 ON n0.fund_code = s.fund_code AND n0.trade_date = p.entry_date
                INNER JOIN fund_nav_daily n1 ON n1.fund_code = s.fund_code AND n1.trade_date = p.fwd_date
                WHERE n0.adj_nav > 0 AND n1.adj_nav > 0
                ORDER BY s.trade_date
                """
            ).df()
        finally:
            try:
                dcon.unregister("tmp_evo_pairs")
            except Exception:
                pass
    finally:
        dcon.close()

    if joined.empty:
        return {"ok": False, "reason": "关联前瞻净值后无有效样本。", "n_periods": 0}

    joined["trade_date"] = pd.to_datetime(joined["trade_date"]).dt.date
    period_dfs = [grp for _, grp in joined.groupby("trade_date") if len(grp) >= 15]
    if len(period_dfs) < min_periods:
        return {
            "ok": False,
            "reason": f"有效横截面不足（{len(period_dfs)} < {min_periods}），暂不触发慢进化。",
            "n_periods": len(period_dfs),
            "min_periods": min_periods,
            "horizon_td": horizon_td,
        }

    # Compute per-period Rank ICs and build STRICTLY CAUSAL walk-forward expanding-window OOS weights
    # (period t is evaluated ONLY using weights learned from strictly prior periods 0..t-1; zero look-ahead).
    keys = ["z_fit_etf", "z_peer_resid", "z_inv_dda"]
    ic_by_period: dict[str, list[float | None]] = {k: [] for k in keys}
    for grp in period_dfs:
        for k in keys:
            ok = grp[[k, "fwd_ret"]].dropna()
            if len(ok) >= 15:
                ic, _ = spearmanr(ok[k], ok["fwd_ret"])
                ic_by_period[k].append(float(ic) if np.isfinite(ic) else None)
            else:
                ic_by_period[k].append(None)

    def _icir_weights_from_prefix(end_excl: int) -> tuple[float, float, float]:
        sc: list[float] = []
        for k in keys:
            vals = [v for v in ic_by_period[k][:end_excl] if v is not None]
            if len(vals) >= 3:
                arr = np.array(vals, dtype=float)
                icir = float(np.mean(arr) / (np.std(arr, ddof=1) + 1e-6))
            elif len(vals) >= 1:
                icir = float(np.mean(vals))
            else:
                icir = 0.0
            sc.append(max(icir, 0.05))
        return project_bounded_weights(tuple(sc), lower=0.20, upper=0.50)

    ic_summary: dict[str, dict[str, float]] = {}
    for k in keys:
        arr = np.array([v for v in ic_by_period[k] if v is not None], dtype=float)
        mean_ic = float(np.mean(arr)) if len(arr) else 0.0
        icir = float(mean_ic / (np.std(arr, ddof=1) + 1e-6)) if len(arr) >= 3 else 0.0
        ic_summary[k] = {"n": int(len(arr)), "mean_ic": round(mean_ic, 4), "icir": round(icir, 3)}

    # Final candidate weights for future deployment (learned from all completed historical periods)
    cand_weights = _icir_weights_from_prefix(len(period_dfs))

    # Strictly causal walk-forward weights per period (t=0..1 use equal-weight warmup; t>=2 use 0..t-1 ICIR)
    eq_w = (0.3333, 0.3333, 0.3334)
    wf_weights_per_period = [
        eq_w if t_idx < 2 else _icir_weights_from_prefix(t_idx)
        for t_idx in range(len(period_dfs))
    ]

    # Structured benchmark grid for CSCV PBO & SPA comparison against equal weight:
    # Column 0 = equal weight baseline; Column 1 = strictly causal walk-forward OOS ICIR strategy;
    # Columns 2..7 = fixed static simplex benchmarks.
    static_grid: list[tuple[float, float, float]] = [
        eq_w,
        (0.50, 0.25, 0.25),
        (0.25, 0.50, 0.25),
        (0.25, 0.25, 0.50),
        (0.40, 0.40, 0.20),
        (0.20, 0.40, 0.40),
        (0.40, 0.20, 0.40),
    ]
    mat = np.zeros((len(period_dfs), len(static_grid) + 1), dtype=np.float64)
    for t_idx, grp in enumerate(period_dfs):
        mat[t_idx, 0] = _eval_weights_on_cross_section(grp, eq_w)
        mat[t_idx, 1] = _eval_weights_on_cross_section(grp, wf_weights_per_period[t_idx])
        for s_idx, w in enumerate(static_grid[1:], start=2):
            mat[t_idx, s_idx] = _eval_weights_on_cross_section(grp, w)

    base_rets = mat[:, 0]
    cand_rets = mat[:, 1]
    gates = evaluate_evolution_gates(cand_rets, base_rets, mat)

    vid = version_id or f"v-icir-{date.today().strftime('%Y%m%d')}"
    registered_row = None
    if register:
        gate_tag = "门控通过" if gates["passed"] else f"未过门控({'; '.join(gates['reasons'])})"
        note = (
            f"离线 {horizon_td}日因果样本外ICIR({len(period_dfs)}期) · "
            f"DSR={gates['dsr']:.2f} | {gate_tag} | 待人工审批"
        )[:200]
        registered_row = register_evolution_candidate(
            version_id=vid,
            weights=cand_weights,
            pbo_score=gates["pbo_score"],
            spa_pvalue=gates["spa_pvalue"],
            notes=note,
            activate=False,  # Always require human approval in Control Center
            db_path=sqlite_path,
        )

    return {
        "ok": True,
        "version_id": vid,
        "horizon_td": horizon_td,
        "n_periods": len(period_dfs),
        "evaluation_mode": "causal_walk_forward_oos",
        "candidate_weights": {
            "w_fit_etf": cand_weights[0],
            "w_peer_resid": cand_weights[1],
            "w_inv_dda": cand_weights[2],
        },
        "ic_summary": ic_summary,
        "gates": gates,
        "registered": registered_row is not None,
        "registered_row": registered_row,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Layer 4 Slow Evolution (Causal Non-Overlapping ICIR + Gates)")
    parser.add_argument("--horizon", type=int, default=120, help="Forward evaluation horizon in trading days (default 120)")
    parser.add_argument("--min-periods", type=int, default=4, help="Minimum non-overlapping periods required (default 4)")
    parser.add_argument("--register", action="store_true", help="Register candidate into SQLite (is_active=0, pending approval)")
    parser.add_argument("--version-id", type=str, default=None, help="Optional custom version_id when registering")
    args = parser.parse_args()

    res = run_offline_slow_evolution(
        horizon_td=args.horizon,
        min_periods=args.min_periods,
        register=args.register,
        version_id=args.version_id,
    )
    if not res.get("ok"):
        print(f"[SLOW_EVOLVE] Skipped: {res.get('reason')}")
        return
    w = res["candidate_weights"]
    g = res["gates"]
    print(
        f"[SLOW_EVOLVE] {res['version_id']} | periods={res['n_periods']} ({res['horizon_td']}d) | "
        f"weights=({w['w_fit_etf']:.4f}, {w['w_peer_resid']:.4f}, {w['w_inv_dda']:.4f})"
    )
    print(
        f"[GATES] passed={g['passed']} | DSR={g['dsr']:.4f} | PBO={g['pbo_score']:.4f} | "
        f"SPA_p={g['spa_pvalue']:.4f} | diff_vs_equal={g['mean_diff_vs_equal_pct']:+.2f}%"
    )
    if g["reasons"]:
        print(f"[GATES] warnings: {'; '.join(g['reasons'])}")
    if res["registered"]:
        print("[SLOW_EVOLVE] Registered in SQLite with is_active=0 (awaiting human approval in Control Center).")


if __name__ == "__main__":
    main()
