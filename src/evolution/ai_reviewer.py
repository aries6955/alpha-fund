"""Human-in-the-loop AI & Rule-Based Project Review / Post-Mortem Engine (v2.1)."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any, Literal
import uuid

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy.stats import spearmanr

from src.config import BENCHMARK_CODE, DUCKDB_PATH, SQLITE_PATH
from src.db.duckdb_client import get_duckdb_connection
from src.db.sqlite_client import get_active_evolution_version, get_sqlite_connection, init_sqlite
from src.llm.client import chat_completion_json, get_llm_config
from src.web.labels import ALERT_CODE_LABELS, SECTOR_LABELS, VETO_LABELS


class ReviewSuggestionSchema(BaseModel):
    priority: Literal["HIGH", "MEDIUM", "LOW"]
    category: Literal["UNIVERSE", "FACTOR_WEIGHT", "VETO_RULE", "ALERT_RULE", "DATA_QUALITY", "NO_CHANGE"]
    title: str = Field(..., min_length=2, max_length=100)
    rationale: str = Field(..., min_length=4, max_length=800)
    evidence_ref: str = Field(..., min_length=2, max_length=300)
    proposed_action: str = Field(..., min_length=4, max_length=600)
    risk_note: str = Field(..., min_length=2, max_length=300)


class ProjectReviewSchema(BaseModel):
    overall_verdict: Literal["HEALTHY", "WATCH", "NEEDS_ATTENTION", "INSUFFICIENT_DATA"]
    executive_summary: str = Field(..., min_length=8, max_length=1200)
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    suggestions: list[ReviewSuggestionSchema] = Field(default_factory=list)
    sample_warning: str | None = None


VERDICT_ZH: dict[str, str] = {
    "HEALTHY": "运行健康",
    "WATCH": "建议继续观察",
    "NEEDS_ATTENTION": "需要重点检查",
    "INSUFFICIENT_DATA": "样本不足，暂不下调参结论",
}
CATEGORY_ZH: dict[str, str] = {
    "UNIVERSE": "基金池范围",
    "FACTOR_WEIGHT": "因子权重",
    "VETO_RULE": "硬否决规则",
    "ALERT_RULE": "预警规则",
    "DATA_QUALITY": "数据质量",
    "NO_CHANGE": "暂不调整",
}
PRIORITY_ZH: dict[str, str] = {"HIGH": "高优先级", "MEDIUM": "中优先级", "LOW": "低优先级"}
FACTOR_ZH: dict[str, str] = {
    "z_fit_etf": "独立赚钱",
    "z_peer_resid": "跑赢同类",
    "z_inv_dda": "抗跌修复",
    "comp3_score": "Comp3 综合分",
}

VETO_HORIZON_MAP: dict[str, int] = {
    "GUOXIN_CROWD": 10,
    "CAP_LIMIT": 20,
    "SELF_BUY": 40,
    "SKIP_TOP5_PCT": 20,
    "LLM_REPORT_VETO": 20,
    "EVENT_LLM_RISK": 20,
    "MINI_FUND_AUM": 20,
    "EVENT_UNVERIFIED": 20,
}

ALERT_HORIZON_MAP: dict[str, int] = {
    "ALERT_CROWDING": 10,
    "ALERT_SELF_BUY": 40,
    "ALERT_CAP_LIMIT": 20,
    "ALERT_LLM_RISK": 20,
    "ALERT_EVENT_RISK": 20,
    "ALERT_RANK_DECAY": 20,
    "ALERT_MARKET_WEAK": 20,
    "ALERT_POOL_EXIT": 20,
    "ALERT_NAV_MISSING": 20,
}


def _safe_mean(vals: list[float]) -> float | None:
    arr = [v for v in vals if v is not None and np.isfinite(v)]
    return round(float(np.mean(arr)), 5) if arr else None


def _dedupe_events_with_cooldown(
    rows: list[dict[str, Any]],
    key_fields: tuple[str, ...],
    horizon_fn,
) -> list[dict[str, Any]]:
    """Collapse repeated daily rows for the same entity/event within its forward horizon cooldown."""
    sorted_rows = sorted(rows, key=lambda r: (str(r.get("trade_date") or ""), str(r.get("fund_code") or "")))
    last_seen: dict[tuple[Any, ...], date] = {}
    deduped: list[dict[str, Any]] = []
    for r in sorted_rows:
        dt = pd.to_datetime(r["trade_date"]).date()
        key = tuple(str(r.get(f) or "") for f in key_fields)
        h_td = int(horizon_fn(r))
        cooldown_cal_days = max(10, int(round(h_td * 1.45)))
        prev = last_seen.get(key)
        if prev is not None and (dt - prev).days < cooldown_cal_days:
            continue
        last_seen[key] = dt
        deduped.append(r)
    return deduped


def _load_bm_and_subset_nav(
    duckdb_path: Path,
    fund_codes: list[str],
    min_date: date | None,
) -> tuple[pd.Series, pd.DataFrame]:
    """Memory-safe loader: fetch only benchmark + specific fund codes from `min_date` onward."""
    if not duckdb_path.exists() or not fund_codes:
        return pd.Series(dtype=float), pd.DataFrame()
    dcon = get_duckdb_connection(duckdb_path, read_only=True)
    try:
        if min_date is not None:
            bm_df = dcon.execute(
                "SELECT trade_date, close FROM index_daily WHERE index_code = ? AND trade_date >= ? ORDER BY trade_date",
                [BENCHMARK_CODE, min_date],
            ).df()
        else:
            bm_df = dcon.execute(
                "SELECT trade_date, close FROM index_daily WHERE index_code = ? ORDER BY trade_date",
                [BENCHMARK_CODE],
            ).df()
        if bm_df.empty:
            return pd.Series(dtype=float), pd.DataFrame()
        placeholders = ",".join(["?"] * len(fund_codes))
        if min_date is not None:
            nav_df = dcon.execute(
                f"SELECT fund_code, trade_date, adj_nav FROM fund_nav_daily "
                f"WHERE fund_code IN ({placeholders}) AND trade_date >= ? ORDER BY fund_code, trade_date",
                [*fund_codes, min_date],
            ).df()
        else:
            nav_df = dcon.execute(
                f"SELECT fund_code, trade_date, adj_nav FROM fund_nav_daily "
                f"WHERE fund_code IN ({placeholders}) ORDER BY fund_code, trade_date",
                fund_codes,
            ).df()
    finally:
        dcon.close()

    if nav_df.empty:
        return pd.Series(dtype=float), pd.DataFrame()
    bm_df["trade_date"] = pd.to_datetime(bm_df["trade_date"]).dt.date
    bm_s = bm_df.set_index("trade_date")["close"].astype(float).sort_index()
    nav_df["trade_date"] = pd.to_datetime(nav_df["trade_date"]).dt.date
    nav_piv = nav_df.pivot(index="trade_date", columns="fund_code", values="adj_nav").sort_index()
    return bm_s, nav_piv


def _causal_forward_outcome(
    f_s: pd.Series,
    bm_s: pd.Series,
    signal_dt: date,
    horizon_td: int,
) -> tuple[float, float, float] | None:
    """
    Strictly causal T+1 close -> T+1+horizon close return, excess vs CSI 300, and max drawdown from entry.
    Returns (fund_ret, excess_ret, max_dd) or None if the forward window has not matured yet.
    """
    # Signal generated after close of T executes at T+1 close NAV (first real NAV strictly after signal_dt).
    entry_idx = int(f_s.index.searchsorted(signal_dt, side="right"))
    exit_idx = entry_idx + horizon_td
    if exit_idx >= len(f_s):
        return None
    entry_nav = float(f_s.iloc[entry_idx])
    exit_nav = float(f_s.iloc[exit_idx])
    if not np.isfinite(entry_nav) or not np.isfinite(exit_nav) or entry_nav <= 0:
        return None

    entry_dt = f_s.index[entry_idx]
    exit_dt = f_s.index[exit_idx]
    bm_i0 = int(bm_s.index.searchsorted(entry_dt, side="left"))
    bm_i1 = int(bm_s.index.searchsorted(exit_dt, side="left"))
    if bm_i0 >= len(bm_s) or bm_i1 >= len(bm_s):
        return None
    bm0 = float(bm_s.iloc[bm_i0])
    bm1 = float(bm_s.iloc[bm_i1])
    if not np.isfinite(bm0) or not np.isfinite(bm1) or bm0 <= 0:
        return None

    f_ret = exit_nav / entry_nav - 1.0
    b_ret = bm1 / bm0 - 1.0
    path = f_s.iloc[entry_idx + 1 : exit_idx + 1].to_numpy(dtype=float)
    min_rel = float(np.nanmin(path) / entry_nav - 1.0) if len(path) else 0.0
    max_dd = min(0.0, min_rel)
    return float(f_ret), float(f_ret - b_ret), float(max_dd)


def _compute_counterfactual_vetos(
    duckdb_path: Path,
    veto_rows: list[dict[str, Any]],
    default_horizon_td: int = 20,
) -> dict[str, Any]:
    """
    Compare realized forward excess return of vetoed funds vs CSI 300 (strictly causal T+1 entry).
    - Deduplicates repeated daily logs per (fund_code, veto_reason) within its horizon cooldown.
    - Uses empirically matched horizons per veto reason (10d crowding, 20d cap_limit, 40d self_buy).
    """
    if not veto_rows or not duckdb_path.exists():
        return {"evaluated_count": 0, "raw_log_count": len(veto_rows), "horizon_td": default_horizon_td, "unique_event_mode": True, "by_reason": {}}

    raw_counts = Counter(str(r["veto_reason"]) for r in veto_rows)
    deduped = _dedupe_events_with_cooldown(
        veto_rows,
        key_fields=("fund_code", "veto_reason"),
        horizon_fn=lambda r: VETO_HORIZON_MAP.get(str(r["veto_reason"]), default_horizon_td),
    )
    fund_codes = sorted({str(r["fund_code"]) for r in deduped})
    min_dt = min(pd.to_datetime(r["trade_date"]).date() for r in deduped)
    bm_s, nav_piv = _load_bm_and_subset_nav(duckdb_path, fund_codes, min_dt)
    if bm_s.empty or nav_piv.empty:
        return {"evaluated_count": 0, "raw_log_count": len(veto_rows), "horizon_td": default_horizon_td, "unique_event_mode": True, "by_reason": {}}

    by_reason: dict[str, list[float]] = {}
    unique_counts = Counter(str(r["veto_reason"]) for r in deduped)
    evaluated = 0
    for r in deduped:
        fc = str(r["fund_code"])
        if fc not in nav_piv.columns:
            continue
        reason = str(r["veto_reason"])
        h_td = VETO_HORIZON_MAP.get(reason, default_horizon_td)
        v_dt = pd.to_datetime(r["trade_date"]).date()
        f_s = nav_piv[fc].dropna()
        outcome = _causal_forward_outcome(f_s, bm_s, v_dt, h_td)
        if outcome is None:
            continue
        _, excess, _ = outcome
        by_reason.setdefault(reason, []).append(excess)
        evaluated += 1

    summary_by_reason = {
        k: {
            "count": len(vals),
            "unique_events": int(unique_counts.get(k, len(vals))),
            "raw_log_count": int(raw_counts.get(k, len(vals))),
            "horizon_td": int(VETO_HORIZON_MAP.get(k, default_horizon_td)),
            "avg_excess_pct": round(float(np.mean(vals) * 100.0), 2),
            "underperform_rate_pct": round(float(np.mean([v < 0 for v in vals]) * 100.0), 1),
        }
        for k, vals in by_reason.items()
    }
    return {
        "evaluated_count": evaluated,
        "unique_event_count": len(deduped),
        "raw_log_count": len(veto_rows),
        "horizon_td": default_horizon_td,
        "unique_event_mode": True,
        "by_reason": summary_by_reason,
    }


def _compute_counterfactual_alerts(
    duckdb_path: Path,
    alert_rows: list[dict[str, Any]],
    default_horizon_td: int = 20,
) -> dict[str, Any]:
    """
    Evaluate turning-point alert effectiveness: after a RED/YELLOW alert fires at close T,
    measure realized T+1 -> T+1+H fund return, excess vs CSI 300, and max drawdown (deduplicated).
    """
    if not alert_rows or not duckdb_path.exists():
        return {"evaluated_count": 0, "unique_event_count": 0, "raw_log_count": len(alert_rows), "by_severity": {}, "by_code": {}}

    raw_by_code = Counter(str(r["alert_code"]) for r in alert_rows)
    deduped = _dedupe_events_with_cooldown(
        alert_rows,
        key_fields=("fund_code", "alert_code"),
        horizon_fn=lambda r: ALERT_HORIZON_MAP.get(str(r["alert_code"]), default_horizon_td),
    )
    fund_codes = sorted({str(r["fund_code"]) for r in deduped})
    min_dt = min(pd.to_datetime(r["trade_date"]).date() for r in deduped)
    bm_s, nav_piv = _load_bm_and_subset_nav(duckdb_path, fund_codes, min_dt)
    if bm_s.empty or nav_piv.empty:
        return {
            "evaluated_count": 0,
            "unique_event_count": len(deduped),
            "raw_log_count": len(alert_rows),
            "by_severity": {},
            "by_code": {},
        }

    code_outcomes: dict[str, list[tuple[float, float, float]]] = {}
    sev_outcomes: dict[str, list[tuple[float, float, float]]] = {}
    evaluated = 0
    for r in deduped:
        fc = str(r["fund_code"])
        if fc not in nav_piv.columns:
            continue
        code = str(r["alert_code"])
        sev = str(r.get("severity") or "YELLOW").upper()
        h_td = ALERT_HORIZON_MAP.get(code, default_horizon_td)
        a_dt = pd.to_datetime(r["trade_date"]).date()
        f_s = nav_piv[fc].dropna()
        outcome = _causal_forward_outcome(f_s, bm_s, a_dt, h_td)
        if outcome is None:
            continue
        code_outcomes.setdefault(code, []).append(outcome)
        sev_outcomes.setdefault(sev, []).append(outcome)
        evaluated += 1

    def _agg(items: list[tuple[float, float, float]], extra: dict[str, Any] | None = None) -> dict[str, Any]:
        f_rets = [x[0] for x in items]
        ex_rets = [x[1] for x in items]
        dds = [x[2] for x in items]
        out = {
            "count": len(items),
            "avg_fund_return_pct": round(float(np.mean(f_rets) * 100.0), 2),
            "avg_excess_pct": round(float(np.mean(ex_rets) * 100.0), 2),
            "avg_max_drawdown_pct": round(float(np.mean(dds) * 100.0), 2),
            "underperform_rate_pct": round(float(np.mean([v < 0 for v in ex_rets]) * 100.0), 1),
            "drop_rate_pct": round(float(np.mean([v < 0 for v in f_rets]) * 100.0), 1),
        }
        if extra:
            out.update(extra)
        return out

    by_code = {
        k: _agg(
            vals,
            {
                "horizon_td": int(ALERT_HORIZON_MAP.get(k, default_horizon_td)),
                "raw_log_count": int(raw_by_code.get(k, len(vals))),
            },
        )
        for k, vals in code_outcomes.items()
    }
    by_sev = {k: _agg(vals) for k, vals in sev_outcomes.items()}
    return {
        "evaluated_count": evaluated,
        "unique_event_count": len(deduped),
        "raw_log_count": len(alert_rows),
        "by_severity": by_sev,
        "by_code": by_code,
    }


def _compute_rec_forward_performance(
    duckdb_path: Path,
    rec_rows: list[dict[str, Any]],
    horizons: tuple[int, ...] = (20, 60),
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """
    Evaluate fixed-horizon T+1 forward performance of recommendations (deduplicated per fund with 20d cooldown)
    and aggregate performance attribution by `evolution_version`.
    """
    empty_h = {
        f"{h}d": {
            "horizon_td": h,
            "evaluated_count": 0,
            "avg_fund_return_pct": None,
            "avg_excess_pct": None,
            "positive_rate_pct": None,
            "beat_csi300_rate_pct": None,
        }
        for h in horizons
    }
    if not rec_rows:
        return empty_h, {}

    by_ver_meta: dict[str, dict[str, Any]] = {}
    for r in rec_rows:
        ver = str(r.get("evolution_version") or "unknown")
        m = by_ver_meta.setdefault(ver, {"dates": set(), "funds": set(), "eval_20d": [], "eval_60d": []})
        m["dates"].add(str(r["trade_date"]))
        m["funds"].add(str(r["fund_code"]))

    deduped = _dedupe_events_with_cooldown(
        rec_rows,
        key_fields=("fund_code",),
        horizon_fn=lambda _: 20,
    )
    if not duckdb_path.exists() or not deduped:
        by_ver_out = {
            ver: {
                "rec_days": len(m["dates"]),
                "unique_funds": len(m["funds"]),
                "eval_20d_count": 0,
                "avg_excess_20d_pct": None,
                "beat_csi300_20d_pct": None,
            }
            for ver, m in by_ver_meta.items()
        }
        return empty_h, by_ver_out

    fund_codes = sorted({str(r["fund_code"]) for r in deduped})
    min_dt = min(pd.to_datetime(r["trade_date"]).date() for r in deduped)
    bm_s, nav_piv = _load_bm_and_subset_nav(duckdb_path, fund_codes, min_dt)

    out_h = dict(empty_h)
    if not bm_s.empty and not nav_piv.empty:
        for h in horizons:
            f_rets: list[float] = []
            ex_rets: list[float] = []
            for r in deduped:
                fc = str(r["fund_code"])
                if fc not in nav_piv.columns:
                    continue
                dt = pd.to_datetime(r["trade_date"]).date()
                outcome = _causal_forward_outcome(nav_piv[fc].dropna(), bm_s, dt, h)
                if outcome is None:
                    continue
                f_ret, excess, _ = outcome
                f_rets.append(f_ret)
                ex_rets.append(excess)
                ver = str(r.get("evolution_version") or "unknown")
                if ver in by_ver_meta and h in (20, 60):
                    by_ver_meta[ver][f"eval_{h}d"].append(excess)
            if f_rets:
                out_h[f"{h}d"] = {
                    "horizon_td": h,
                    "evaluated_count": len(f_rets),
                    "avg_fund_return_pct": round(float(np.mean(f_rets) * 100.0), 2),
                    "avg_excess_pct": round(float(np.mean(ex_rets) * 100.0), 2),
                    "positive_rate_pct": round(float(np.mean([v > 0 for v in f_rets]) * 100.0), 1),
                    "beat_csi300_rate_pct": round(float(np.mean([v > 0 for v in ex_rets]) * 100.0), 1),
                }

    by_ver_out = {}
    for ver, m in by_ver_meta.items():
        e20 = m["eval_20d"]
        e60 = m["eval_60d"]
        by_ver_out[ver] = {
            "rec_days": len(m["dates"]),
            "unique_funds": len(m["funds"]),
            "eval_20d_count": len(e20),
            "avg_excess_20d_pct": round(float(np.mean(e20) * 100.0), 2) if e20 else None,
            "beat_csi300_20d_pct": round(float(np.mean([v > 0 for v in e20]) * 100.0), 1) if e20 else None,
            "eval_60d_count": len(e60),
            "avg_excess_60d_pct": round(float(np.mean(e60) * 100.0), 2) if e60 else None,
        }
    return out_h, by_ver_out


def _compute_factor_ic_multi(
    duckdb_path: Path,
    period_start: str | None,
    horizons: tuple[int, ...] = (20, 60, 120),
    max_eval_dates: int = 60,
) -> dict[str, dict[str, Any]]:
    """
    Memory-safe multi-horizon Rank IC diagnostics directly via DuckDB SQL joins (never loads full fund_nav_daily).
    Computes both all-date mean IC and strictly non-overlapping independent-period mean IC & ICIR.
    """
    cols = ["z_fit_etf", "z_peer_resid", "z_inv_dda", "comp3_score"]

    def _empty(h: int) -> dict[str, Any]:
        return {
            "evaluated_dates": 0,
            "independent_periods": 0,
            "horizon_td": h,
            "factors": {
                c: {
                    "n": 0,
                    "mean_ic": None,
                    "ic_positive_rate_pct": None,
                    "independent_n": 0,
                    "independent_mean_ic": None,
                    "independent_icir": None,
                }
                for c in cols
            },
        }

    result = {f"{h}d": _empty(h) for h in horizons}
    if not duckdb_path.exists():
        return result

    dcon = get_duckdb_connection(duckdb_path, read_only=True)
    try:
        if period_start:
            sc_dates_df = dcon.execute(
                "SELECT DISTINCT trade_date FROM comp3_scores_daily WHERE trade_date >= ? ORDER BY trade_date",
                [period_start],
            ).df()
        else:
            sc_dates_df = dcon.execute(
                "SELECT DISTINCT trade_date FROM comp3_scores_daily ORDER BY trade_date"
            ).df()
        if sc_dates_df.empty:
            return result
        nav_dates_df = dcon.execute(
            "SELECT DISTINCT trade_date FROM fund_nav_daily ORDER BY trade_date"
        ).df()
        if nav_dates_df.empty:
            return result

        sc_dates = [pd.to_datetime(d).date() for d in sc_dates_df["trade_date"]]
        nav_dates = pd.Index([pd.to_datetime(d).date() for d in nav_dates_df["trade_date"]]).sort_values()

        for h in horizons:
            all_pairs: list[tuple[date, date, date, int]] = []  # (score_date, entry_date, fwd_date, entry_pos)
            for dt in sc_dates:
                # Strictly causal T+1 close execution -> T+1+H close
                pos0 = int(nav_dates.searchsorted(dt, side="right"))
                if pos0 + h < len(nav_dates):
                    all_pairs.append((dt, nav_dates[pos0], nav_dates[pos0 + h], pos0))
            if not all_pairs:
                continue

            # Greedily select strictly non-overlapping independent periods (spaced >= h trading days apart)
            indep_score_dates: set[date] = set()
            last_pos = -10**9
            for s_dt, _e_dt, _f_dt, pos0 in all_pairs:
                if pos0 - last_pos >= h:
                    indep_score_dates.add(s_dt)
                    last_pos = pos0

            # Cap evaluated dates to bound memory on 1C2G VPS (always preserving all independent anchor dates)
            if len(all_pairs) > max_eval_dates:
                indep_list = [p for p in all_pairs if p[0] in indep_score_dates]
                other_list = [p for p in all_pairs if p[0] not in indep_score_dates]
                rem = max(0, max_eval_dates - len(indep_list))
                if rem > 0 and other_list:
                    idx = np.linspace(0, len(other_list) - 1, num=min(rem, len(other_list)), dtype=int)
                    sampled = indep_list + [other_list[i] for i in sorted(set(idx.tolist()))]
                else:
                    sampled = indep_list[:max_eval_dates]
                sampled.sort(key=lambda x: x[0])
            else:
                sampled = all_pairs

            pairs_df = pd.DataFrame(
                [(p[0], p[1], p[2]) for p in sampled],
                columns=["trade_date", "entry_date", "fwd_date"],
            )
            dcon.register("tmp_ic_pairs", pairs_df)
            try:
                joined = dcon.execute(
                    """
                    SELECT s.trade_date, s.z_fit_etf, s.z_peer_resid, s.z_inv_dda, s.comp3_score,
                           (n1.adj_nav / n0.adj_nav - 1.0) AS fwd_ret
                    FROM comp3_scores_daily s
                    INNER JOIN tmp_ic_pairs p ON s.trade_date = p.trade_date
                    INNER JOIN fund_nav_daily n0 ON n0.fund_code = s.fund_code AND n0.trade_date = p.entry_date
                    INNER JOIN fund_nav_daily n1 ON n1.fund_code = s.fund_code AND n1.trade_date = p.fwd_date
                    WHERE n0.adj_nav > 0 AND n1.adj_nav > 0
                    """
                ).df()
            finally:
                try:
                    dcon.unregister("tmp_ic_pairs")
                except Exception:
                    pass

            if joined.empty:
                continue
            joined["trade_date"] = pd.to_datetime(joined["trade_date"]).dt.date

            ics_all: dict[str, list[float]] = {c: [] for c in cols}
            ics_indep: dict[str, list[float]] = {c: [] for c in cols}
            eval_dates = 0
            indep_eval_dates = 0

            for dt, grp in joined.groupby("trade_date"):
                if len(grp) < 15:
                    continue
                eval_dates += 1
                is_indep = dt in indep_score_dates
                if is_indep:
                    indep_eval_dates += 1
                for c in cols:
                    ok = grp[[c, "fwd_ret"]].dropna()
                    if len(ok) >= 15:
                        ic, _ = spearmanr(ok[c], ok["fwd_ret"])
                        if np.isfinite(ic):
                            ics_all[c].append(float(ic))
                            if is_indep:
                                ics_indep[c].append(float(ic))

            factors_out: dict[str, Any] = {}
            for c in cols:
                v_all = ics_all[c]
                v_ind = ics_indep[c]
                ind_icir = None
                if len(v_ind) >= 3:
                    sd = float(np.std(v_ind, ddof=1))
                    ind_icir = round(float(np.mean(v_ind) / (sd + 1e-6)), 3)
                factors_out[c] = {
                    "n": len(v_all),
                    "mean_ic": round(float(np.mean(v_all)), 4) if v_all else None,
                    "ic_positive_rate_pct": round(float(np.mean([x > 0 for x in v_all]) * 100.0), 1) if v_all else None,
                    "independent_n": len(v_ind),
                    "independent_mean_ic": round(float(np.mean(v_ind)), 4) if v_ind else None,
                    "independent_icir": ind_icir,
                }
            result[f"{h}d"] = {
                "evaluated_dates": eval_dates,
                "independent_periods": indep_eval_dates,
                "horizon_td": h,
                "factors": factors_out,
            }
    finally:
        dcon.close()
    return result


def _compute_factor_ic_diagnostics(
    duckdb_path: Path,
    period_start: str | None,
    horizon_td: int = 20,
) -> dict[str, Any]:
    """Single-horizon wrapper preserved for backward compatibility."""
    return _compute_factor_ic_multi(duckdb_path, period_start, horizons=(horizon_td,))[f"{horizon_td}d"]


def _load_prior_decisions(con, limit: int = 3) -> list[dict[str, Any]]:
    """Fetch recent human-decided review records so subsequent reviews respect prior decisions."""
    rows = con.execute(
        """
        SELECT review_id, created_at, overall_verdict, user_decision, user_note, report_json
        FROM ai_review_reports
        WHERE user_decision != 'PENDING'
        ORDER BY created_at DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        rep = json.loads(r["report_json"] or "{}")
        sug_titles = [str(s.get("title") or "") for s in (rep.get("suggestions") or [])[:4]]
        out.append(
            {
                "review_id": r["review_id"],
                "date": str(r["created_at"])[:10],
                "verdict": r["overall_verdict"],
                "decision": r["user_decision"],
                "note": r["user_note"],
                "suggestion_titles": sug_titles,
            }
        )
    return out


def build_review_snapshot(
    duckdb_path: Path | str = DUCKDB_PATH,
    sqlite_path: Path | str = SQLITE_PATH,
    lookback_days: int = 90,
) -> dict[str, Any]:
    """Build a strictly factual, period-aligned, memory-safe diagnostic snapshot from SQLite & DuckDB."""
    init_sqlite(sqlite_path)
    duck_p = Path(duckdb_path)
    con = get_sqlite_connection(sqlite_path)
    try:
        latest_row = con.execute("SELECT MAX(trade_date) AS dt FROM daily_recommendations").fetchone()
        latest_dt_str = str(latest_row["dt"]) if (latest_row and latest_row["dt"]) else None
        period_start: str | None = None
        if latest_dt_str and lookback_days > 0:
            end_dt = pd.to_datetime(latest_dt_str).date()
            period_start = (end_dt - timedelta(days=lookback_days)).isoformat()

        if period_start:
            rec_rows = [
                dict(r)
                for r in con.execute(
                    "SELECT * FROM daily_recommendations WHERE trade_date >= ? ORDER BY trade_date ASC",
                    (period_start,),
                ).fetchall()
            ]
            veto_rows = [
                dict(r)
                for r in con.execute(
                    "SELECT * FROM veto_audit_log WHERE trade_date >= ? ORDER BY trade_date ASC",
                    (period_start,),
                ).fetchall()
            ]
            alert_rows = [
                dict(r)
                for r in con.execute(
                    "SELECT * FROM turning_point_alerts WHERE trade_date >= ? ORDER BY trade_date ASC",
                    (period_start,),
                ).fetchall()
            ]
            therm_rows = [
                dict(r)
                for r in con.execute(
                    "SELECT * FROM market_thermometer WHERE trade_date >= ? ORDER BY trade_date ASC",
                    (period_start,),
                ).fetchall()
            ]
        else:
            rec_rows = [dict(r) for r in con.execute("SELECT * FROM daily_recommendations ORDER BY trade_date ASC").fetchall()]
            veto_rows = [dict(r) for r in con.execute("SELECT * FROM veto_audit_log ORDER BY trade_date ASC").fetchall()]
            alert_rows = [dict(r) for r in con.execute("SELECT * FROM turning_point_alerts ORDER BY trade_date ASC").fetchall()]
            therm_rows = [dict(r) for r in con.execute("SELECT * FROM market_thermometer ORDER BY trade_date ASC").fetchall()]

        tracked_rows = [dict(r) for r in con.execute("SELECT * FROM tracked_funds").fetchall()]
        eligible_cnt = int(con.execute("SELECT COUNT(*) AS c FROM fund_meta WHERE is_eligible = 1").fetchone()["c"])
        llm_audit_cnt = int(con.execute("SELECT COUNT(*) AS c FROM llm_report_audits").fetchone()["c"])
        llm_event_audit_cnt = int(con.execute("SELECT COUNT(*) AS c FROM llm_event_audits").fetchone()["c"])
        prior_decisions = _load_prior_decisions(con, limit=3)
    finally:
        con.close()

    llm_conf = get_llm_config(sqlite_path=sqlite_path)
    evo = get_active_evolution_version(sqlite_path)

    rec_dates = sorted({str(r["trade_date"]) for r in rec_rows})
    unique_rec_funds = sorted({str(r["fund_code"]) for r in rec_rows})
    unique_rec_set = set(unique_rec_funds)

    sector_dist = dict(Counter(str(r.get("primary_sector") or "UNKNOWN") for r in rec_rows))
    veto_dist = dict(Counter(str(r["veto_reason"]) for r in veto_rows))
    alert_code_dist = dict(Counter(str(r["alert_code"]) for r in alert_rows))
    alert_severity_dist = dict(Counter(str(r.get("severity") or "YELLOW").upper() for r in alert_rows))
    regime_dist = dict(Counter(str(r["regime"]) for r in therm_rows))

    # Period-filtered tracked cohort so switching 30d/90d/180d/all reflects the selected lookback window
    if period_start is not None:
        period_tracked = [r for r in tracked_rows if str(r["fund_code"]) in unique_rec_set]
    else:
        period_tracked = list(tracked_rows)

    def _summarize_tracked(rows: list[dict[str, Any]]) -> dict[str, Any]:
        cum_rets = [float(r["cum_return_since_rec"] or 0.0) for r in rows]
        excess_rets = [float(r["excess_vs_csi300"] or 0.0) for r in rows]
        sorted_r = sorted(rows, key=lambda x: float(x.get("excess_vs_csi300") or 0.0), reverse=True)
        best = (
            {
                "fund_code": sorted_r[0]["fund_code"],
                "fund_name": sorted_r[0]["fund_name"],
                "excess_pct": round(float(sorted_r[0]["excess_vs_csi300"] or 0.0) * 100.0, 2),
            }
            if sorted_r
            else None
        )
        worst = (
            {
                "fund_code": sorted_r[-1]["fund_code"],
                "fund_name": sorted_r[-1]["fund_name"],
                "excess_pct": round(float(sorted_r[-1]["excess_vs_csi300"] or 0.0) * 100.0, 2),
            }
            if sorted_r
            else None
        )
        return {
            "fund_count": len(rows),
            "avg_cum_return_pct": round(_safe_mean(cum_rets) * 100.0, 2) if _safe_mean(cum_rets) is not None else None,
            "avg_excess_vs_csi300_pct": round(_safe_mean(excess_rets) * 100.0, 2) if _safe_mean(excess_rets) is not None else None,
            "positive_return_rate_pct": round(float(np.mean([x > 0 for x in cum_rets]) * 100.0), 1) if cum_rets else None,
            "beat_csi300_rate_pct": round(float(np.mean([x > 0 for x in excess_rets]) * 100.0), 1) if excess_rets else None,
            "best_pick": best,
            "worst_pick": worst,
        }

    period_perf = _summarize_tracked(period_tracked)
    active_all_perf = _summarize_tracked([r for r in tracked_rows if r.get("status") == "ACTIVE"])
    rec_forward, by_version = _compute_rec_forward_performance(duck_p, rec_rows, horizons=(20, 60))

    veto_cf = _compute_counterfactual_vetos(duck_p, veto_rows, default_horizon_td=20)
    alert_cf = _compute_counterfactual_alerts(duck_p, alert_rows, default_horizon_td=20)
    factor_ic_multi = _compute_factor_ic_multi(duck_p, period_start, horizons=(20, 60, 120))

    return {
        "period_start": rec_dates[0] if rec_dates else period_start,
        "period_end": rec_dates[-1] if rec_dates else latest_dt_str,
        "lookback_days": lookback_days,
        "sample_days": len(rec_dates),
        "sample_sufficient": len(rec_dates) >= 20,
        "eligible_fund_count": eligible_cnt,
        "unique_recommended_funds": len(unique_rec_funds),
        "active_tracked_count": sum(1 for r in tracked_rows if r.get("status") == "ACTIVE"),
        "archived_tracked_count": sum(1 for r in tracked_rows if r.get("status") == "ARCHIVED"),
        "red_alert_funds_now": sum(1 for r in tracked_rows if r.get("status") == "ACTIVE" and r.get("alert_level") == "RED"),
        "llm_audit_count": llm_audit_cnt,
        "llm_event_audit_count": llm_event_audit_cnt,
        "llm_configured": bool(llm_conf.configured),
        "llm_summary": {
            "configured": bool(llm_conf.configured),
            "api_key_configured": bool(llm_conf.api_key),
            "base_url": llm_conf.base_url,
            "fast_model": llm_conf.fast_model,
            "reasoning_model": llm_conf.reasoning_model,
        },
        "active_evolution": {
            "version_id": evo["version_id"],
            "w_fit_etf": float(evo["w_fit_etf"]),
            "w_peer_resid": float(evo["w_peer_resid"]),
            "w_inv_dda": float(evo["w_inv_dda"]),
            "pbo_score": evo.get("pbo_score"),
            "spa_pvalue": evo.get("spa_pvalue"),
        },
        "performance": {
            **period_perf,
            "period_scope": "lookback_window" if period_start is not None else "all_history",
            "fixed_horizon": rec_forward,
            "by_evolution_version": by_version,
            "all_time_active": active_all_perf,
        },
        "distributions": {
            "sectors": sector_dist,
            "vetos": veto_dist,
            "alerts": alert_code_dist,
            "alert_severity": alert_severity_dist,
            "regimes": regime_dist,
        },
        "veto_counterfactual_20d": veto_cf,
        "alert_counterfactual": alert_cf,
        "factor_ic_20d": factor_ic_multi["20d"],
        "factor_ic_multi": factor_ic_multi,
        "prior_decisions": prior_decisions,
    }


def generate_rule_based_review(snapshot: dict[str, Any]) -> ProjectReviewSchema:
    """Deterministic, statistically honest fallback review when no LLM API key is configured."""
    sample_days = int(snapshot["sample_days"])
    elig = int(snapshot["eligible_fund_count"])
    perf = snapshot["performance"]
    veto_cf = snapshot["veto_counterfactual_20d"]
    alert_cf = snapshot.get("alert_counterfactual") or {}
    ic_multi = snapshot.get("factor_ic_multi") or {"20d": snapshot.get("factor_ic_20d") or {}}
    strengths: list[str] = []
    weaknesses: list[str] = []
    suggestions: list[ReviewSuggestionSchema] = []

    if elig == 0:
        weaknesses.append("当前还没有可用的合格基金池数据，推荐流水线可能尚未完成首次运行。")
        suggestions.append(
            ReviewSuggestionSchema(
                priority="HIGH",
                category="DATA_QUALITY",
                title="先运行一次完整的数据更新与推荐",
                rationale="系统依赖真实基金净值、行业指数与公告数据才能计算得分和生成推荐；目前数据库中没有合格基金数据，任何结论都无从谈起。",
                evidence_ref="eligible_fund_count=0, sample_days=0",
                proposed_action="在控制中心点击「现在运行」，等待同步完成后再次生成复盘报告。",
                risk_note="首次全量同步需要拉取全市场基金数据，耗时可能较长。",
            )
        )
    elif elig < 500:
        weaknesses.append(f"当前参选基金池只有 {elig} 只（偏小），可能漏掉部分表现较好的基金，结论代表性有限。")
        suggestions.append(
            ReviewSuggestionSchema(
                priority="HIGH",
                category="UNIVERSE",
                title="建议完成全量主动权益基金池同步",
                rationale="过小的基金池会明显偏向少数老牌基金，让评分和排名无法代表全市场。",
                evidence_ref=f"eligible_fund_count={elig}（完整全市场合格池通常约 3,000+ 只）",
                proposed_action="在控制中心点击「现在运行」执行全量同步，并保持每日调度使用全部合格基金池。",
                risk_note="首次全量拉取需要较长时间，之后会走增量同步。",
            )
        )
    else:
        strengths.append(f"合格基金池覆盖 {elig} 只（已剔除债基、ETF 及低波动伪债基），样本代表性良好。")

    if snapshot["llm_audit_count"] == 0:
        if snapshot.get("llm_configured"):
            llm_title = "AI 已配置，但尚未产生季报审计记录"
            llm_why = "AI 接口配置已完成，但当前还没有季报排雷结果，因此暂时看不到 AI 对风格漂移、经理变动等风险的拦截效果。"
            llm_action = "下一次推荐运行时会自动对候选基金做季报排雷；若长期为 0，请检查公告/季报抓取是否正常，以及候选基金是否有可用季报。"
        else:
            llm_title = "可按需接入季报 AI 排雷"
            llm_why = "目前尚未配置 AI 接口，也未积累季报结构化审计记录，无法在基金经理变动或风格漂移早期提前拦截。"
            llm_action = "在控制中心「AI 模型配置」中填写 OpenAI 兼容接口、API Key 与模型并保存，之后的运行会自动启用季报排雷。"
        suggestions.append(
            ReviewSuggestionSchema(
                priority="LOW",
                category="VETO_RULE" if snapshot.get("llm_configured") else "DATA_QUALITY",
                title=llm_title,
                rationale=llm_why,
                evidence_ref=f"llm_configured={bool(snapshot.get('llm_configured'))}, llm_audit_count=0",
                proposed_action=llm_action,
                risk_note="启用 AI 审计会产生少量接口调用费用；若暂不需要，可继续只用量化排雷规则。",
            )
        )

    sample_warning = None
    if sample_days < 20:
        verdict: Literal["HEALTHY", "WATCH", "NEEDS_ATTENTION", "INSUFFICIENT_DATA"] = "INSUFFICIENT_DATA"
        sample_warning = (
            f"当前只积累了 {sample_days} 个交易日的推荐记录（低于 20 个交易日的最低复盘门槛）。"
            "此时任何收益或胜率都主要受运气影响，请不要据此频繁改因子权重或风控规则，避免把噪声当成规律。"
        )
        if sample_days == 0:
            exec_sum = (
                f"截至 {snapshot.get('period_end') or '当前'}，系统还没有每日推荐记录可供复盘。"
                "请先点击控制中心「现在运行」生成推荐，并持续积累至少 20 个交易日后再评估策略是否需要调整。"
            )
        else:
            exec_sum = (
                f"截至 {snapshot.get('period_end') or '暂无'}，系统已运行 {sample_days} 个交易日、累计跟踪 {snapshot['active_tracked_count']} 只基金。"
                "目前处于冷启动阶段，样本太少还看不清策略好坏，建议保持现有规则继续积累到 20–60 个交易日再评估。"
            )
        suggestions.append(
            ReviewSuggestionSchema(
                priority="LOW",
                category="NO_CHANGE",
                title="当前阶段建议继续观察，暂不调整算法权重",
                rationale="量化选基策略至少需要 20–60 个交易日甚至一个完整季度，才能判断超额收益是否稳定；过早改参数容易追着短期噪声跑。",
                evidence_ref=f"sample_days={sample_days}, veto_evaluated={veto_cf['evaluated_count']}",
                proposed_action="保持当前权重方案和四道硬否决规则不变，继续积累记录，之后再到控制中心发起复盘查看进度。",
                risk_note="无额外风险。",
            )
        )
    else:
        # Prefer fixed-horizon 20d/60d excess if enough matured recommendations exist, else window tracked excess
        fh = perf.get("fixed_horizon") or {}
        fh60 = fh.get("60d") or {}
        fh20 = fh.get("20d") or {}
        if (fh60.get("evaluated_count") or 0) >= 5 and fh60.get("avg_excess_pct") is not None:
            avg_ex = fh60["avg_excess_pct"]
            beat = fh60.get("beat_csi300_rate_pct")
            metric_note = f"固定 60 日前瞻（{fh60['evaluated_count']} 笔独立推荐）"
        elif (fh20.get("evaluated_count") or 0) >= 5 and fh20.get("avg_excess_pct") is not None:
            avg_ex = fh20["avg_excess_pct"]
            beat = fh20.get("beat_csi300_rate_pct")
            metric_note = f"固定 20 日前瞻（{fh20['evaluated_count']} 笔独立推荐）"
        else:
            avg_ex = perf.get("avg_excess_vs_csi300_pct")
            beat = perf.get("beat_csi300_rate_pct")
            metric_note = "窗口内跟踪基金"

        if avg_ex is not None and avg_ex >= 0 and (beat is None or beat >= 50):
            verdict = "HEALTHY"
            beat_txt = f"{beat:.1f}%" if beat is not None else "暂无"
            strengths.append(f"{metric_note}平均相对沪深300超额 {avg_ex:+.2f}%，跑赢沪深300比例 {beat_txt}。")
        elif avg_ex is not None and avg_ex < -3.0:
            verdict = "NEEDS_ATTENTION"
            weaknesses.append(f"{metric_note}平均相对沪深300跑输 {avg_ex:+.2f}%，需要重点检查因子是否阶段性失效或行业过于集中。")
        else:
            verdict = "WATCH"

        # Prefer longer non-overlapping IC horizon (120d -> 60d -> 20d) to avoid overlapping-window false alarms
        chosen_h_key = None
        min_indep_req = 4
        for hk, req_n in (("120d", 3), ("60d", 4), ("20d", 6)):
            blk = ic_multi.get(hk) or {}
            if int(blk.get("independent_periods") or 0) >= req_n:
                chosen_h_key = hk
                min_indep_req = req_n
                break

        if chosen_h_key is not None:
            blk = ic_multi[chosen_h_key]
            h_td = int(blk.get("horizon_td") or 20)
            for fk, fname in [("z_fit_etf", "独立赚钱"), ("z_peer_resid", "跑赢同类"), ("z_inv_dda", "抗跌修复")]:
                info = (blk.get("factors") or {}).get(fk) or {}
                mic = info.get("mean_ic")
                ind_ic = info.get("independent_mean_ic")
                ind_n = int(info.get("independent_n") or 0)
                if mic is not None and ind_ic is not None and ind_n >= min_indep_req and mic < -0.02 and ind_ic < -0.02:
                    weaknesses.append(
                        f"因子「{fname}」在 {h_td} 日窗口的独立非重叠平均 Rank IC 为 {ind_ic:+.4f}（{ind_n} 个独立期，全截面均值 {mic:+.4f}），存在阶段性失效迹象。"
                    )
                    suggestions.append(
                        ReviewSuggestionSchema(
                            priority="MEDIUM",
                            category="FACTOR_WEIGHT",
                            title=f"离线复核并评估下调「{fname}」因子权重",
                            rationale=f"在 {ind_n} 个非重叠 {h_td} 交易日独立窗口内，该因子打分与后续收益呈负相关，值得离线做门控验证。",
                            evidence_ref=f"{fk} ({h_td}d): independent_mean_ic={ind_ic:+.4f} (n={ind_n}), mean_ic={mic:+.4f}",
                            proposed_action="运行离线慢进化 `python -m src.evolution.slow_evolve --register` 做 DSR/PBO/SPA 检验，再决定是否在控制中心切换权重（单项须保持 20%–50%）。",
                            risk_note="风格切换可能造成单周期 IC 短暂转负，严禁跳过离线统计门控直接大改权重。",
                        )
                    )
                elif ind_ic is not None and ind_n >= min_indep_req and ind_ic > 0.03:
                    strengths.append(f"因子「{fname}」在 {h_td} 日窗口独立非重叠平均 Rank IC 为 {ind_ic:+.4f}（{ind_n} 个独立期），排序区分度良好。")
        else:
            ind20 = int((ic_multi.get("20d") or {}).get("independent_periods") or 0)
            sample_warning = (
                f"当前因子评估的非重叠独立周期还不足（20日仅 {ind20} 个独立期，尚未攒满 60/120 日独立样本），"
                "暂不对任何因子权重下调整结论。"
            )

        if veto_cf["evaluated_count"] >= 5:
            for r_code, stats in veto_cf["by_reason"].items():
                avg_v = stats["avg_excess_pct"]
                h_v = stats.get("horizon_td", 20)
                r_label = (VETO_LABELS.get(r_code) or (r_code, ""))[0]
                if avg_v <= -1.0:
                    strengths.append(
                        f"拦截规则「{r_label}」有效：{stats['count']} 次独立拦截后 {h_v} 交易日平均跑输沪深300 {avg_v:+.2f}%。"
                    )
                elif avg_v >= 2.5 and stats["count"] >= 5:
                    weaknesses.append(
                        f"拦截规则「{r_label}」近期可能误杀：{stats['count']} 次独立拦截后 {h_v} 交易日平均跑赢沪深300 {avg_v:+.2f}%。"
                    )
                    suggestions.append(
                        ReviewSuggestionSchema(
                            priority="MEDIUM",
                            category="VETO_RULE",
                            title=f"复核拦截规则「{r_label}」是否过于严格",
                            rationale="去重独立事件统计显示，被该规则挡掉的高分基金后续反而跑赢沪深300，需核对是否受单边热点行情影响。",
                            evidence_ref=f"{r_code}: 独立拦截 {stats['count']} 次（原始日志 {stats.get('raw_log_count', stats['count'])} 条），后 {h_v} 日平均超额 {avg_v:+.2f}%",
                            proposed_action="用更长历史（例如 180 天）重新检验该规则胜率，再决定是否微调观察窗口；不要直接删除硬否决。",
                            risk_note="贸然放宽硬否决可能重新引入冠军魔咒、限购见顶回撤等风险。",
                        )
                    )

        # Evaluate turning-point RED alert effectiveness (P1)
        red_al = (alert_cf.get("by_severity") or {}).get("RED")
        if red_al and int(red_al.get("count") or 0) >= 3:
            r_ex = float(red_al["avg_excess_pct"])
            r_dd = float(red_al["avg_max_drawdown_pct"])
            if r_ex <= -1.0 or r_dd <= -5.0:
                strengths.append(
                    f"红灯反转预警有效：{red_al['count']} 次独立红灯触发后平均相对沪深300超额 {r_ex:+.2f}%、平均最大回撤 {r_dd:.2f}%，有效提示了风险。"
                )
            elif r_ex >= 2.5 and int(red_al["count"]) >= 5:
                weaknesses.append(
                    f"红灯反转预警近期偏保守：{red_al['count']} 次独立红灯后基金反而平均跑赢沪深300 {r_ex:+.2f}%。"
                )
                suggestions.append(
                    ReviewSuggestionSchema(
                        priority="MEDIUM",
                        category="ALERT_RULE",
                        title="复核红灯反转预警触发阈值",
                        rationale="去重独立统计显示近期红灯触发后标的仍持续跑赢基准，可能存在过早提示止盈的情况。",
                        evidence_ref=f"RED alerts: count={red_al['count']}, avg_excess={r_ex:+.2f}%, avg_max_dd={r_dd:.2f}%",
                        proposed_action="逐项查看各红灯预警码的后验表现，确认是拥挤度还是限购窗口偏敏感，再决定是否调整预警分级。",
                        risk_note="降低红灯灵敏度会延后风险提示，需权衡回撤保护与误报率。",
                    )
                )

        exec_sum = (
            f"复盘区间 {snapshot['period_start']} 至 {snapshot['period_end']}，共 {sample_days} 个交易日。"
            f"{metric_note}相对沪深300平均超额 {avg_ex:+.2f}%（跑赢比例 {beat if beat is not None else '-'}%）。"
            if avg_ex is not None
            else f"复盘区间 {snapshot['period_start']} 至 {snapshot['period_end']}，共 {sample_days} 个交易日。"
        ) + f"综合判断为「{VERDICT_ZH[verdict]}」。"

    return ProjectReviewSchema(
        overall_verdict=verdict,
        executive_summary=exec_sum,
        strengths=strengths,
        weaknesses=weaknesses,
        suggestions=suggestions,
        sample_warning=sample_warning,
    )


def _call_llm_for_review(
    snapshot: dict[str, Any],
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    sqlite_path: Path | str | None = None,
) -> ProjectReviewSchema | None:
    conf = get_llm_config(api_key=api_key, base_url=base_url, sqlite_path=sqlite_path)
    if not conf.api_key:
        return None
    system_prompt = (
        "你是严谨的公募基金量化系统复盘顾问。你只能基于提供的真实 JSON 诊断快照评估「基金推荐与预警助手」的推荐与预警逻辑，"
        "不得编造任何快照中不存在的数字。必须遵守以下项目铁律："
        "1) 这是纯主动权益推荐与反转预警系统，严禁建议改成 ETF 轮动、自动交易或输出仓位比例；"
        "2) 严禁建议重启已证伪方案（20-60日 Kalman/动量、Return Gap、LightGBM 选基、单吊 Top-1、买入限购或自购基金、取消跳过前5%）；"
        "3) 若 sample_sufficient 为 false 或样本天数 < 20，必须明确给出 INSUFFICIENT_DATA 或保守提示，劝阻过早调参；"
        "4) 评估因子 Rank IC 时必须优先关注独立非重叠周期数（independent_periods）与 60d/120d 窗口，不得依据少量重叠 20 日噪声建议大改权重；"
        "5) 同时评估推荐表现、硬否决反事实（veto_counterfactual_20d）和反转预警反事实（alert_counterfactual）；"
        "6) 参考 prior_decisions 中管理员的历史决策：对已 REJECTED 或 DEFERRED 的建议，除非新证据已发生实质变化，否则不要机械重复；"
        "7) 所有建议仅作为人工决策参考，严禁假设会自动修改系统。"
        "仅返回合法 JSON，字段为: overall_verdict(HEALTHY|WATCH|NEEDS_ATTENTION|INSUFFICIENT_DATA), "
        "executive_summary, strengths(字符串数组), weaknesses(字符串数组), sample_warning(字符串或null), "
        "suggestions(对象数组，每项含 priority(HIGH|MEDIUM|LOW), "
        "category(UNIVERSE|FACTOR_WEIGHT|VETO_RULE|ALERT_RULE|DATA_QUALITY|NO_CHANGE), "
        "title, rationale, evidence_ref, proposed_action, risk_note)。必须使用通俗易懂的中文，像给非量化背景的开发者写体检报告："
        "首次出现 Rank IC、反事实、超额收益等词时用一句话解释；每个问题都要写清「看到了什么数据 → 说明什么 → 建议怎么改 → 风险是什么」；"
        "不要编造快照里没有的数据，证据不足时直接说明证据不足。"
    )
    user_prompt = f"以下是系统真实复盘快照 JSON：\n{json.dumps(snapshot, ensure_ascii=False, indent=2)}"
    parsed = chat_completion_json(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        model=model or conf.reasoning_model,
        reasoning=True,
        temperature=0.2,
        timeout=max(conf.timeout_sec, 45.0),
        api_key=conf.api_key,
        base_url=conf.base_url,
    )
    if not parsed:
        return None
    try:
        return ProjectReviewSchema.model_validate(parsed)
    except Exception:
        return None


def run_and_save_project_review(
    duckdb_path: Path | str = DUCKDB_PATH,
    sqlite_path: Path | str = SQLITE_PATH,
    lookback_days: int = 90,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Generate a real diagnostic review (LLM when configured, otherwise honest rule-based fallback) and persist it."""
    init_sqlite(sqlite_path)
    snapshot = build_review_snapshot(duckdb_path=duckdb_path, sqlite_path=sqlite_path, lookback_days=lookback_days)

    used_llm = False
    model_name = "deterministic-rules"
    report: ProjectReviewSchema | None = None
    conf = get_llm_config(sqlite_path=sqlite_path)

    if use_llm and conf.configured:
        report = _call_llm_for_review(snapshot, sqlite_path=sqlite_path)
        if report is not None:
            used_llm = True
            model_name = conf.reasoning_model

    if report is None:
        report = generate_rule_based_review(snapshot)

    review_id = f"rev-{uuid.uuid4().hex[:10]}"
    now = datetime.now(timezone.utc).isoformat()
    con = get_sqlite_connection(sqlite_path)
    try:
        con.execute(
            """
            INSERT INTO ai_review_reports (
                review_id, created_at, period_start, period_end, lookback_days,
                sample_days, used_llm, model_name, overall_verdict, summary,
                metrics_json, report_json, user_decision, user_note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', NULL)
            """,
            (
                review_id,
                now,
                snapshot.get("period_start"),
                snapshot.get("period_end"),
                lookback_days,
                int(snapshot["sample_days"]),
                int(used_llm),
                model_name,
                report.overall_verdict,
                report.executive_summary,
                json.dumps(snapshot, ensure_ascii=False),
                report.model_dump_json(),
            ),
        )
        con.commit()
    finally:
        con.close()

    return get_review_report(review_id, sqlite_path=sqlite_path)  # type: ignore[return-value]


def _deserialize_review_row(row: Any) -> dict[str, Any]:
    d = dict(row)
    d["used_llm"] = bool(d["used_llm"])
    d["metrics"] = json.loads(d.pop("metrics_json") or "{}")
    d["report"] = json.loads(d.pop("report_json") or "{}")
    return d


def _fmt_pct(v: Any, digits: int = 2) -> str:
    if v is None:
        return "暂无数据"
    return f"{float(v):+.{digits}f}%"


def _label_sector(code: str) -> str:
    if code == "UNKNOWN":
        return "均衡配置"
    return SECTOR_LABELS.get(code, code)


def _label_alert_code(code: str) -> str:
    return ALERT_CODE_LABELS.get(code, code)


def format_review_for_ai(review: dict[str, Any]) -> str:
    """Render a saved review as a plain-Chinese report + copy-paste AI audit prompt."""
    report = review.get("report") or {}
    snap = review.get("metrics") or {}
    perf = snap.get("performance") or {}
    evo = snap.get("active_evolution") or {}
    llm_info = snap.get("llm_summary") or {}
    veto_cf = snap.get("veto_counterfactual_20d") or {}
    alert_cf = snap.get("alert_counterfactual") or {}
    ic_multi = snap.get("factor_ic_multi") or {"20d": snap.get("factor_ic_20d") or {}}
    dist = snap.get("distributions") or {}
    verdict = str(review.get("overall_verdict") or report.get("overall_verdict") or "INSUFFICIENT_DATA")
    lines: list[str] = []
    add = lines.append

    add(f"# Alpha-Fund 系统体检报告（{review.get('review_id', '-')}）")
    add("")
    add(f"- 生成时间：{review.get('created_at', '-')}")
    add(f"- 复盘区间：{review.get('period_start') or '-'} 至 {review.get('period_end') or '-'}（回看 {review.get('lookback_days')} 天，样本 {review.get('sample_days', 0)} 个交易日）")
    add(f"- 报告来源：{'AI 模型分析（' + str(review.get('model_name')) + '）' if review.get('used_llm') else '确定性规则引擎诊断'}")
    add(f"- 当前结论：{VERDICT_ZH.get(verdict, verdict)}（{verdict}）")
    add("")
    add("## 一、给非技术读者的摘要")
    add("")
    add(str(review.get("summary") or report.get("executive_summary") or "暂无摘要。"))
    if report.get("sample_warning"):
        add("")
        add(f"> ⚠️ 样本提示：{report['sample_warning']}")
    add("")
    add("## 二、系统当前状态")
    add("")
    add(f"- 合格基金池：{snap.get('eligible_fund_count', 0)} 只；区间推荐过 {snap.get('unique_recommended_funds', 0)} 只基金；当前跟踪中 {snap.get('active_tracked_count', 0)} 只，已归档 {snap.get('archived_tracked_count', 0)} 只，红灯预警 {snap.get('red_alert_funds_now', 0)} 只。")
    add(f"- 当前权重方案：{evo.get('version_id', '-')}（独立赚钱 {float(evo.get('w_fit_etf', 0))*100:.0f}% / 跑赢同类 {float(evo.get('w_peer_resid', 0))*100:.0f}% / 抗跌修复 {float(evo.get('w_inv_dda', 0))*100:.0f}%）")
    add(f"- AI 配置：{'已配置' if snap.get('llm_configured') else '未配置'}（模型 {llm_info.get('reasoning_model', '-')}；季报审计 {snap.get('llm_audit_count', 0)} 条、公告审计 {snap.get('llm_event_audit_count', 0)} 条）")
    add("")
    add("## 三、推荐表现与证据")
    add("")
    add("### 3.1 窗口内推荐表现（相对沪深300）")
    add("")
    add(f"- 窗口内跟踪基金（{perf.get('fund_count', 0)} 只）平均累计收益：{_fmt_pct(perf.get('avg_cum_return_pct'))}，平均超额：{_fmt_pct(perf.get('avg_excess_vs_csi300_pct'))}")
    add(f"- 正收益比例：{perf.get('positive_return_rate_pct') if perf.get('positive_return_rate_pct') is not None else '暂无数据'}% ；跑赢沪深300比例：{perf.get('beat_csi300_rate_pct') if perf.get('beat_csi300_rate_pct') is not None else '暂无数据'}%")
    fh = perf.get("fixed_horizon") or {}
    for hk, hlabel in (("20d", "固定 20 交易日"), ("60d", "固定 60 交易日")):
        fb = fh.get(hk) or {}
        if fb.get("evaluated_count"):
            add(f"- {hlabel}前瞻（T+1 收盘入场，{fb['evaluated_count']} 笔独立推荐）：平均收益 {_fmt_pct(fb.get('avg_fund_return_pct'))}，平均超额 {_fmt_pct(fb.get('avg_excess_pct'))}，跑赢沪深300比例 {fb.get('beat_csi300_rate_pct')}%")
    if perf.get("best_pick"):
        b = perf["best_pick"]
        add(f"- 窗口表现最好：{b.get('fund_name') or ''}（{b.get('fund_code')}），超额 {b.get('excess_pct')}%")
    if perf.get("worst_pick"):
        w = perf["worst_pick"]
        add(f"- 窗口表现最差：{w.get('fund_name') or ''}（{w.get('fund_code')}），超额 {w.get('excess_pct')}%")
    by_ver = perf.get("by_evolution_version") or {}
    if by_ver:
        add("- 按权重方案归因：" + "；".join(
            f"{v}（{info.get('rec_days', 0)}天/{info.get('unique_funds', 0)}只，20日超额 {_fmt_pct(info.get('avg_excess_20d_pct'))}）"
            for v, info in by_ver.items()
        ))
    add("")
    add("### 3.2 三个选基因子的区分能力（多周期 Rank IC 与独立非重叠检验）")
    add("")
    add("说明：Rank IC 衡量「系统打分高低」与「基金后续涨跌」的排序吻合度（越接近 +1 越好）。由于每日滚动截面存在高度重叠，调参决策必须优先看「独立非重叠期数」及 60/120 交易日周期。")
    add("")
    for hk in ("20d", "60d", "120d"):
        blk = ic_multi.get(hk) or {}
        h_td = blk.get("horizon_td") or hk.replace("d", "")
        add(f"- 【{h_td} 交易日前瞻】评估截面 {blk.get('evaluated_dates', 0)} 个，非重叠独立期 {blk.get('independent_periods', 0)} 个：")
        for key in ("z_fit_etf", "z_peer_resid", "z_inv_dda", "comp3_score"):
            info = (blk.get("factors") or {}).get(key) or {}
            mic = info.get("mean_ic")
            ind_ic = info.get("independent_mean_ic")
            ind_n = info.get("independent_n", 0)
            pos = info.get("ic_positive_rate_pct")
            add(
                f"  - {FACTOR_ZH.get(key, key)}（{key}）：全截面均 IC {'暂无' if mic is None else f'{mic:+.4f}'}，"
                f"独立非重叠均 IC {'暂无' if ind_ic is None else f'{ind_ic:+.4f}'}（{ind_n} 期），正向率 {pos if pos is not None else '暂无'}%"
            )
    add("")
    add("### 3.3 硬否决拦截是否有效（去重独立事件反事实检查）")
    add("")
    add("说明：按 (基金, 拦截规则) 做冷却期去重后，观察被拦截基金在 T+1 后对应实证周期（拥挤度 10 日 / 限购 20 日 / 自购 40 日）相对沪深300的表现。平均超额为负说明拦对了。")
    add("")
    if veto_cf.get("evaluated_count"):
        add(f"- 可评估独立拦截事件：{veto_cf.get('evaluated_count')} 次（原始日志 {veto_cf.get('raw_log_count', 0)} 条）")
        for r_code, stats in (veto_cf.get("by_reason") or {}).items():
            r_label = (VETO_LABELS.get(r_code) or (r_code, ""))[0]
            h_v = stats.get("horizon_td", 20)
            add(
                f"- {r_label}（{r_code}，后 {h_v} 日）：独立拦截 {stats.get('count', 0)} 次，"
                f"平均超额 {_fmt_pct(stats.get('avg_excess_pct'))}，跑输沪深300比例 {stats.get('underperform_rate_pct')}%"
            )
    else:
        add("- 暂无可评估记录：可能还没有足够多的独立拦截样本，或拦截后尚未走满对应交易日周期。")
    add("")
    add("### 3.4 反转预警是否有效（去重独立预警反事实检查）")
    add("")
    add("说明：检查跟踪基金触发红灯/黄灯预警后，在后续对应交易日周期内的实际涨跌、相对沪深300超额及期间最大回撤。若超额为负或回撤较大，说明预警有效避开了下跌。")
    add("")
    if alert_cf.get("evaluated_count"):
        add(f"- 可评估独立预警事件：{alert_cf.get('evaluated_count')} 次（原始记录 {alert_cf.get('raw_log_count', 0)} 条）")
        for sev, stats in (alert_cf.get("by_severity") or {}).items():
            sev_zh = "红灯预警" if sev == "RED" else "黄灯提示"
            add(
                f"- 【{sev_zh}】{stats.get('count', 0)} 次：后验平均收益 {_fmt_pct(stats.get('avg_fund_return_pct'))}，"
                f"相对沪深300超额 {_fmt_pct(stats.get('avg_excess_pct'))}，平均最大回撤 {_fmt_pct(stats.get('avg_max_drawdown_pct'))}，"
                f"跑输基准比例 {stats.get('underperform_rate_pct')}%"
            )
        for a_code, stats in (alert_cf.get("by_code") or {}).items():
            h_a = stats.get("horizon_td", 20)
            add(
                f"  - {_label_alert_code(a_code)}（{a_code}，后 {h_a} 日）：{stats.get('count', 0)} 次，"
                f"超额 {_fmt_pct(stats.get('avg_excess_pct'))}，最大回撤 {_fmt_pct(stats.get('avg_max_drawdown_pct'))}"
            )
    else:
        add("- 暂无可评估预警记录：区间内可能暂无预警，或预警触发后尚未走满验证周期。")
    add("")
    add("### 3.5 推荐、拦截与预警分布")
    add("")
    sectors = dist.get("sectors") or {}
    vetos = dist.get("vetos") or {}
    alerts = dist.get("alerts") or {}
    alert_sev = dist.get("alert_severity") or {}
    regimes = dist.get("regimes") or {}
    add("- 推荐行业分布：" + ("、".join(f"{_label_sector(k)} {v}" for k, v in sectors.items()) if sectors else "暂无数据"))
    add("- 否决原因分布：" + ("、".join(f"{(VETO_LABELS.get(k) or (k, ''))[0]} {v}" for k, v in vetos.items()) if vetos else "暂无数据"))
    add(
        "- 预警分布："
        + (
            (f"红灯 {alert_sev.get('RED', 0)} / 黄灯 {alert_sev.get('YELLOW', 0)}；明细：" if alert_sev else "")
            + "、".join(f"{_label_alert_code(k)} {v}" for k, v in alerts.items())
            if alerts
            else "暂无数据"
        )
    )
    add("- 市场温度状态分布：" + ("、".join(f"{k} {v}" for k, v in regimes.items()) if regimes else "暂无数据"))
    add("")
    strengths = report.get("strengths") or []
    weaknesses = report.get("weaknesses") or []
    if strengths or weaknesses:
        add("## 四、做得好的地方与需要关注的问题")
        add("")
        if strengths:
            add("### 做得好的地方")
            for item in strengths:
                add(f"- {item}")
            add("")
        if weaknesses:
            add("### 需要关注的问题")
            for item in weaknesses:
                add(f"- {item}")
            add("")
    suggestions = report.get("suggestions") or []
    if suggestions:
        add("## 五、修改建议（仅供人工决策，不会自动改代码或参数）")
        add("")
        for idx, sg in enumerate(suggestions, 1):
            add(f"### 建议 {idx}：[{PRIORITY_ZH.get(sg.get('priority'), sg.get('priority'))}] {sg.get('title', '')}")
            add(f"- 类别：{CATEGORY_ZH.get(sg.get('category'), sg.get('category'))}")
            add(f"- 为什么：{sg.get('rationale', '')}")
            add(f"- 证据：{sg.get('evidence_ref', '')}")
            add(f"- 建议动作：{sg.get('proposed_action', '')}")
            add(f"- 风险：{sg.get('risk_note', '')}")
            add("")
    add("## 六、证据缺口与限制")
    add("")
    gaps: list[str] = []
    if int(review.get("sample_days") or 0) < 20:
        gaps.append(f"推荐样本只有 {review.get('sample_days', 0)} 个交易日，少于 20 日门槛，收益与胜率尚不具统计意义。")
    if not (ic_multi.get("20d") or {}).get("evaluated_dates"):
        gaps.append("还没有足够多的因子截面数据来计算 Rank IC，无法判断各因子当前是否有效。")
    if not veto_cf.get("evaluated_count"):
        gaps.append("还没有可评估的独立否决拦截样本（或拦截后未满对应验证周期），无法验证硬否决规则近期是否误杀。")
    if not alert_cf.get("evaluated_count"):
        gaps.append("还没有可评估的独立预警样本，反转预警的避跌胜率尚无法统计。")
    if not snap.get("llm_audit_count"):
        gaps.append("尚无季报 AI 审计记录；公告与季报的语义排雷效果还无法评估。")
    if not snap.get("eligible_fund_count"):
        gaps.append("数据库中还没有合格基金池数据，需要先运行一次推荐流程。")
    if not gaps:
        gaps.append("当前样本较完整，但复盘仍只基于历史数据，不能保证未来收益；任何调参都需要离线验证与人工审批。")
    for g in gaps:
        add(f"- {g}")
    add("")
    add("## 七、可直接复制给 AI 的审查与修改提示词")
    add("")
    add("你是一名资深 Python + 量化投研工程师。下面是我们「Alpha-Fund」A 股纯开放式主动权益基金推荐与反转预警系统的真实体检报告与诊断快照。请帮我做独立审查，并给出可直接落地的修改建议，必要时给出补丁思路和测试用例。")
    add("")
    add("项目铁律（不可违背）：")
    add("1. 本系统只做「每日推荐 Top-3 主动权益基金 + 跟踪历史推荐并发出反转预警」，严禁加入自动交易、仓位比例指令、账户净值或资金分配建议。")
    add("2. 仅允许普通股票型、偏股混合型、高仓位灵活配置型开放式基金；必须保留滚动 242 日年化波动率 >= 12% 的清洗门控。")
    add("3. 严禁重新引入已证伪方向：20–60 日 Kalman/净值动量、7 特征 LightGBM 选基、40–60 日 Return Gap、买入限购或自购基金、单吊 Top-1、买前 5% 冠军基金；必须保持 Top-3 与跳过前 5%（Skip Top 5%）。")
    add("4. 所有信号严格 T 日收盘生成、T+1 生效，因子标准化/滚动 ICIR/过滤只能使用 <= T 的因果历史，不能有未来函数；单因子权重限制在 [0.20, 0.50]。")
    add("5. 以报告中的真实数字为准，不要编造数据；如果证据不足请明确说出还需要哪些数据或测试。")
    add("")
    add("请按以下结构输出：")
    add("A. 先用非技术语言复述当前系统健康结论与最值得担心的 1–3 件事；")
    add("B. 逐项核对报告中的证据是否支持其结论，指出矛盾、缺失或可能是统计噪声的地方；")
    add("C. 审查相关模块（src/evolution/ai_reviewer.py、src/evolution/slow_evolve.py、src/evolution/gates.py、src/quant/comp3.py、src/quant/veto_and_alerts.py、src/pipeline/daily_run.py、src/data/direct_fetcher.py、src/web/api.py 等）的潜在 bug、未来函数、过拟合与边界条件问题；")
    add("D. 针对每条高/中优先级问题给出：涉及文件与函数、修改原因、最小改动方案、风险与回滚方式、需要新增/调整的测试；")
    add("E. 说明哪些建议现在不应该做（样本不足/证据不足），以及下一步需要收集哪些数据。")
    add("")
    add("下面是真实体检报告（由系统保存的复盘记录生成）：")
    add("")
    add(f"- 报告编号：{review.get('review_id', '-')}")
    add(f"- 结论：{verdict}（{VERDICT_ZH.get(verdict, verdict)}）")
    add(f"- 复盘区间：{review.get('period_start') or '-'} ~ {review.get('period_end') or '-'}，样本天数：{review.get('sample_days', 0)}")
    add(f"- 摘要：{review.get('summary') or report.get('executive_summary') or '暂无摘要'}")
    add("")
    add("关键证据快照（JSON）：")
    add("```json")
    add(json.dumps(snap, ensure_ascii=False, indent=2))
    add("```")
    return "\n".join(lines)


def list_review_reports(sqlite_path: Path | str = SQLITE_PATH, limit: int = 20) -> list[dict[str, Any]]:
    init_sqlite(sqlite_path)
    con = get_sqlite_connection(sqlite_path)
    try:
        rows = con.execute(
            "SELECT * FROM ai_review_reports ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    finally:
        con.close()
    return [_deserialize_review_row(r) for r in rows]


def get_review_report(review_id: str, sqlite_path: Path | str = SQLITE_PATH) -> dict[str, Any] | None:
    con = get_sqlite_connection(sqlite_path)
    try:
        row = con.execute("SELECT * FROM ai_review_reports WHERE review_id = ?", (review_id,)).fetchone()
    finally:
        con.close()
    return _deserialize_review_row(row) if row else None


def update_review_decision(
    review_id: str,
    decision: Literal["PENDING", "ACCEPTED", "REJECTED", "DEFERRED"],
    note: str | None = None,
    sqlite_path: Path | str = SQLITE_PATH,
) -> dict[str, Any] | None:
    con = get_sqlite_connection(sqlite_path)
    try:
        row = con.execute("SELECT review_id FROM ai_review_reports WHERE review_id = ?", (review_id,)).fetchone()
        if row is None:
            return None
        con.execute(
            "UPDATE ai_review_reports SET user_decision = ?, user_note = ? WHERE review_id = ?",
            (decision, (note or "").strip() or None, review_id),
        )
        con.commit()
    finally:
        con.close()
    return get_review_report(review_id, sqlite_path=sqlite_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AI / rule-based post-mortem review on alpha-fund-engine")
    parser.add_argument("--days", type=int, default=90, help="Lookback calendar days (0 = all history)")
    parser.add_argument("--no-llm", action="store_true", help="Force deterministic rule-based review")
    args = parser.parse_args()

    res = run_and_save_project_review(lookback_days=args.days, use_llm=not args.no_llm)
    print(f"[{res['review_id']}] verdict={res['overall_verdict']} | used_llm={res['used_llm']} | sample_days={res['sample_days']}")
    print(f"Summary: {res['summary']}")
    for s in res["report"].get("suggestions", []):
        print(f"  - [{s['priority']}] {s['title']}: {s['proposed_action']}")


if __name__ == "__main__":
    main()
