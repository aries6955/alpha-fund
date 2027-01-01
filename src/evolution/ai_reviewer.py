"""Human-in-the-loop AI & Rule-Based Project Review / Post-Mortem Engine (v2.0)."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any, Literal
import uuid

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
import requests
from scipy.stats import spearmanr

from src.config import BENCHMARK_CODE, DUCKDB_PATH, SQLITE_PATH
from src.db.duckdb_client import get_duckdb_connection
from src.db.sqlite_client import get_active_evolution_version, get_sqlite_connection, init_sqlite
from src.llm.client import chat_completion_json, get_llm_config
from src.web.labels import SECTOR_LABELS, VETO_LABELS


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


def _safe_mean(vals: list[float]) -> float | None:
    arr = [v for v in vals if v is not None and np.isfinite(v)]
    return round(float(np.mean(arr)), 5) if arr else None


def _compute_counterfactual_vetos(
    duckdb_path: Path,
    veto_rows: list[dict[str, Any]],
    horizon_td: int = 20,
) -> dict[str, Any]:
    """Compare realized forward `horizon_td` excess return of vetoed funds vs CSI 300 (strictly causal)."""
    if not veto_rows or not duckdb_path.exists():
        return {"evaluated_count": 0, "horizon_td": horizon_td, "by_reason": {}}

    dcon = get_duckdb_connection(duckdb_path, read_only=True)
    try:
        bm_df = dcon.execute(
            "SELECT trade_date, close FROM index_daily WHERE index_code = ? ORDER BY trade_date",
            [BENCHMARK_CODE],
        ).df()
        if bm_df.empty:
            return {"evaluated_count": 0, "horizon_td": horizon_td, "by_reason": {}}
        bm_df["trade_date"] = pd.to_datetime(bm_df["trade_date"]).dt.date
        bm_s = bm_df.set_index("trade_date")["close"].astype(float)

        fund_codes = sorted({str(r["fund_code"]) for r in veto_rows})
        placeholders = ",".join(["?"] * len(fund_codes))
        nav_df = dcon.execute(
            f"SELECT fund_code, trade_date, adj_nav FROM fund_nav_daily WHERE fund_code IN ({placeholders}) ORDER BY fund_code, trade_date",
            fund_codes,
        ).df()
    finally:
        dcon.close()

    if nav_df.empty:
        return {"evaluated_count": 0, "horizon_td": horizon_td, "by_reason": {}}
    nav_df["trade_date"] = pd.to_datetime(nav_df["trade_date"]).dt.date
    nav_piv = nav_df.pivot(index="trade_date", columns="fund_code", values="adj_nav").sort_index()

    by_reason: dict[str, list[float]] = {}
    evaluated = 0
    for r in veto_rows:
        fc = str(r["fund_code"])
        if fc not in nav_piv.columns:
            continue
        v_dt = pd.to_datetime(r["trade_date"]).date()
        f_s = nav_piv[fc].dropna()
        idx_f = f_s.index.searchsorted(v_dt, side="left")
        idx_b = bm_s.index.searchsorted(v_dt, side="left")
        if idx_f + horizon_td >= len(f_s) or idx_b + horizon_td >= len(bm_s):
            continue
        f_ret = float(f_s.iloc[idx_f + horizon_td] / f_s.iloc[idx_f] - 1.0)
        b_ret = float(bm_s.iloc[idx_b + horizon_td] / bm_s.iloc[idx_b] - 1.0)
        excess = f_ret - b_ret
        reason = str(r["veto_reason"])
        by_reason.setdefault(reason, []).append(excess)
        evaluated += 1

    summary_by_reason = {
        k: {
            "count": len(vals),
            "avg_excess_pct": round(float(np.mean(vals) * 100.0), 2),
            "underperform_rate_pct": round(float(np.mean([v < 0 for v in vals]) * 100.0), 1),
        }
        for k, vals in by_reason.items()
    }
    return {"evaluated_count": evaluated, "horizon_td": horizon_td, "by_reason": summary_by_reason}


def _compute_factor_ic_diagnostics(
    duckdb_path: Path,
    period_start: str | None,
    horizon_td: int = 20,
) -> dict[str, Any]:
    """Compute realized Spearman Rank IC for Comp3 sub-factors when enough snapshot dates exist."""
    if not duckdb_path.exists():
        return {"evaluated_dates": 0, "horizon_td": horizon_td, "factors": {}}
    dcon = get_duckdb_connection(duckdb_path, read_only=True)
    try:
        if period_start:
            sc_df = dcon.execute(
                "SELECT trade_date, fund_code, z_fit_etf, z_peer_resid, z_inv_dda, comp3_score "
                "FROM comp3_scores_daily WHERE trade_date >= ? ORDER BY trade_date",
                [period_start],
            ).df()
        else:
            sc_df = dcon.execute(
                "SELECT trade_date, fund_code, z_fit_etf, z_peer_resid, z_inv_dda, comp3_score "
                "FROM comp3_scores_daily ORDER BY trade_date"
            ).df()
        if sc_df.empty:
            return {"evaluated_dates": 0, "horizon_td": horizon_td, "factors": {}}
        nav_df = dcon.execute(
            "SELECT fund_code, trade_date, adj_nav FROM fund_nav_daily ORDER BY trade_date"
        ).df()
    finally:
        dcon.close()

    if nav_df.empty:
        return {"evaluated_dates": 0, "horizon_td": horizon_td, "factors": {}}
    sc_df["trade_date"] = pd.to_datetime(sc_df["trade_date"]).dt.date
    nav_df["trade_date"] = pd.to_datetime(nav_df["trade_date"]).dt.date
    nav_piv = nav_df.pivot(index="trade_date", columns="fund_code", values="adj_nav").sort_index()
    nav_dates = nav_piv.index

    cols = ["z_fit_etf", "z_peer_resid", "z_inv_dda", "comp3_score"]
    ics: dict[str, list[float]] = {c: [] for c in cols}
    eval_dates = 0

    for dt, grp in sc_df.groupby("trade_date"):
        pos = nav_dates.searchsorted(dt, side="left")
        if pos + horizon_td >= len(nav_dates) or len(grp) < 15:
            continue
        fwd = (nav_piv.iloc[pos + horizon_td] / nav_piv.iloc[pos] - 1.0).dropna()
        merged = grp.set_index("fund_code").join(fwd.rename("fwd"), how="inner")
        if len(merged) < 15:
            continue
        eval_dates += 1
        for c in cols:
            ok = merged[[c, "fwd"]].dropna()
            if len(ok) >= 15:
                ic, _ = spearmanr(ok[c], ok["fwd"])
                if np.isfinite(ic):
                    ics[c].append(float(ic))

    factors_out = {
        c: {
            "n": len(v),
            "mean_ic": round(float(np.mean(v)), 4) if v else None,
            "ic_positive_rate_pct": round(float(np.mean([x > 0 for x in v]) * 100.0), 1) if v else None,
        }
        for c, v in ics.items()
    }
    return {"evaluated_dates": eval_dates, "horizon_td": horizon_td, "factors": factors_out}


def build_review_snapshot(
    duckdb_path: Path | str = DUCKDB_PATH,
    sqlite_path: Path | str = SQLITE_PATH,
    lookback_days: int = 90,
) -> dict[str, Any]:
    """Build a strictly factual diagnostic snapshot from SQLite & DuckDB for post-mortem review."""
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
    finally:
        con.close()

    llm_conf = get_llm_config(sqlite_path=sqlite_path)

    evo = get_active_evolution_version(sqlite_path)
    rec_dates = sorted({str(r["trade_date"]) for r in rec_rows})
    unique_rec_funds = sorted({str(r["fund_code"]) for r in rec_rows})
    sector_dist = dict(Counter(str(r.get("primary_sector") or "UNKNOWN") for r in rec_rows))
    veto_dist = dict(Counter(str(r["veto_reason"]) for r in veto_rows))
    alert_dist = dict(Counter(str(r["alert_code"]) for r in alert_rows))
    regime_dist = dict(Counter(str(r["regime"]) for r in therm_rows))

    cum_rets = [float(r["cum_return_since_rec"] or 0.0) for r in tracked_rows]
    excess_rets = [float(r["excess_vs_csi300"] or 0.0) for r in tracked_rows]
    win_rate = round(float(np.mean([x > 0 for x in cum_rets]) * 100.0), 1) if cum_rets else None
    beat_bm_rate = round(float(np.mean([x > 0 for x in excess_rets]) * 100.0), 1) if excess_rets else None

    sorted_tracked = sorted(tracked_rows, key=lambda x: float(x.get("excess_vs_csi300") or 0.0), reverse=True)
    best_pick = (
        {
            "fund_code": sorted_tracked[0]["fund_code"],
            "fund_name": sorted_tracked[0]["fund_name"],
            "excess_pct": round(float(sorted_tracked[0]["excess_vs_csi300"] or 0.0) * 100.0, 2),
        }
        if sorted_tracked
        else None
    )
    worst_pick = (
        {
            "fund_code": sorted_tracked[-1]["fund_code"],
            "fund_name": sorted_tracked[-1]["fund_name"],
            "excess_pct": round(float(sorted_tracked[-1]["excess_vs_csi300"] or 0.0) * 100.0, 2),
        }
        if sorted_tracked
        else None
    )

    veto_cf = _compute_counterfactual_vetos(duck_p, veto_rows, horizon_td=20)
    factor_ic = _compute_factor_ic_diagnostics(duck_p, period_start, horizon_td=20)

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
        },
        "performance": {
            "avg_cum_return_pct": round(_safe_mean(cum_rets) * 100.0, 2) if _safe_mean(cum_rets) is not None else None,
            "avg_excess_vs_csi300_pct": round(_safe_mean(excess_rets) * 100.0, 2) if _safe_mean(excess_rets) is not None else None,
            "positive_return_rate_pct": win_rate,
            "beat_csi300_rate_pct": beat_bm_rate,
            "best_pick": best_pick,
            "worst_pick": worst_pick,
        },
        "distributions": {
            "sectors": sector_dist,
            "vetos": veto_dist,
            "alerts": alert_dist,
            "regimes": regime_dist,
        },
        "veto_counterfactual_20d": veto_cf,
        "factor_ic_20d": factor_ic,
    }


def generate_rule_based_review(snapshot: dict[str, Any]) -> ProjectReviewSchema:
    """Deterministic, statistically honest fallback review when no LLM API key is configured."""
    sample_days = int(snapshot["sample_days"])
    elig = int(snapshot["eligible_fund_count"])
    perf = snapshot["performance"]
    veto_cf = snapshot["veto_counterfactual_20d"]
    ic_diag = snapshot["factor_ic_20d"]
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
        avg_ex = perf.get("avg_excess_vs_csi300_pct")
        beat = perf.get("beat_csi300_rate_pct")
        if avg_ex is not None and avg_ex >= 0 and (beat is None or beat >= 50):
            verdict = "HEALTHY"
            strengths.append(f"推荐基金平均相对沪深300超额 {avg_ex:+.2f}%，跑赢沪深300的比例为 {beat:.1f}%。")
        elif avg_ex is not None and avg_ex < -3.0:
            verdict = "NEEDS_ATTENTION"
            weaknesses.append(f"推荐基金平均相对沪深300跑输 {avg_ex:+.2f}%，需要重点检查因子是否阶段性失效或行业过于集中。")
        else:
            verdict = "WATCH"

        if ic_diag["evaluated_dates"] >= 10:
            for fk, fname in [("z_fit_etf", "独立赚钱"), ("z_peer_resid", "跑赢同类"), ("z_inv_dda", "抗跌修复")]:
                info = ic_diag["factors"].get(fk, {})
                mic = info.get("mean_ic")
                if mic is not None and mic < -0.02:
                    weaknesses.append(f"因子「{fname}」近 20 日平均 Rank IC 为 {mic:+.4f}（负数表示得分高的基金短期反而跑输），存在阶段性失效迹象。")
                    suggestions.append(
                        ReviewSuggestionSchema(
                            priority="MEDIUM",
                            category="FACTOR_WEIGHT",
                            title=f"评估下调「{fname}」因子权重",
                            rationale="该因子在复盘窗口内给基金打分越高，后续 20 个交易日的表现反而越弱，可能受近期市场风格切换影响。",
                            evidence_ref=f"{fk} 平均 Rank IC={mic:+.4f}（有效截面 {info.get('n')} 个）",
                            proposed_action="先用更长历史数据做离线复算和过拟合检验，再决定是否在控制中心切换权重方案（单项权重仍须保持在 20%–50%）。",
                            risk_note="单季度风格切换可能让 IC 短暂转负，不要一次性大幅调整权重。",
                        )
                    )
                elif mic is not None and mic > 0.03:
                    strengths.append(f"因子「{fname}」近 20 日平均 Rank IC 为 {mic:+.4f}，说明它能把后续表现更好的基金排到前面。")

        if veto_cf["evaluated_count"] >= 5:
            for r_code, stats in veto_cf["by_reason"].items():
                avg_v = stats["avg_excess_pct"]
                r_label = (VETO_LABELS.get(r_code) or (r_code, ""))[0]
                if avg_v <= -1.0:
                    strengths.append(f"拦截规则「{r_label}」有效：被挡基金后续 20 日平均跑输沪深300 {avg_v:+.2f}%。")
                elif avg_v >= 2.5 and stats["count"] >= 5:
                    weaknesses.append(f"拦截规则「{r_label}」近期可能误杀：被挡基金后续 20 日平均跑赢沪深300 {avg_v:+.2f}%。")
                    suggestions.append(
                        ReviewSuggestionSchema(
                            priority="MEDIUM",
                            category="VETO_RULE",
                            title=f"复核拦截规则「{r_label}」是否过于严格",
                            rationale="在这个统计窗口内，被该规则拦截的高分基金后面反而明显跑赢沪深300，需要确认是否处于单边热点行情。",
                            evidence_ref=f"{r_code}: 拦截 {stats['count']} 只，后续 20 日平均超额 {avg_v:+.2f}%",
                            proposed_action="用更长历史（例如 180 天）重新检验该规则的胜率，再决定是否微调观察窗口；不要直接删除硬否决。",
                            risk_note="贸然放宽硬否决可能重新引入冠军魔咒、限购见顶回撤等风险。",
                        )
                    )

        exec_sum = (
            f"复盘区间 {snapshot['period_start']} 至 {snapshot['period_end']}，共 {sample_days} 个交易日。"
            f"跟踪基金平均累计收益 {perf['avg_cum_return_pct'] if perf['avg_cum_return_pct'] is not None else '-'}%，"
            f"相对沪深300平均超额 {perf['avg_excess_vs_csi300_pct'] if perf['avg_excess_vs_csi300_pct'] is not None else '-'}%。"
            f"综合判断为「{VERDICT_ZH[verdict]}」。"
        )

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
        "你是严谨的公募基金量化系统复盘顾问。你只能基于提供的真实 JSON 诊断快照评估「基金推荐与预警助手」的推荐逻辑，"
        "不得编造任何快照中不存在的数字。必须遵守以下项目铁律："
        "1) 这是纯主动权益推荐与反转预警系统，严禁建议改成 ETF 轮动、自动交易或输出仓位比例；"
        "2) 严禁建议重启已证伪方案（20-60日 Kalman/动量、Return Gap、LightGBM 选基、单吊 Top-1、买入限购或自购基金、取消跳过前5%）；"
        "3) 若 sample_sufficient 为 false 或样本天数 < 20，必须明确给出 INSUFFICIENT_DATA 或保守提示，劝阻过早调参；"
        "4) 所有建议仅作为人工决策参考，严禁假设会自动修改系统。"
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


def format_review_for_ai(review: dict[str, Any]) -> str:
    """Render a saved review as a plain-Chinese report + copy-paste AI audit prompt."""
    report = review.get("report") or {}
    snap = review.get("metrics") or {}
    perf = snap.get("performance") or {}
    evo = snap.get("active_evolution") or {}
    llm_info = snap.get("llm_summary") or {}
    veto_cf = snap.get("veto_counterfactual_20d") or {}
    ic = snap.get("factor_ic_20d") or {}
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
    add(f"- 合格基金池：{snap.get('eligible_fund_count', 0)} 只；累计推荐过 {snap.get('unique_recommended_funds', 0)} 只基金；当前跟踪中 {snap.get('active_tracked_count', 0)} 只，已归档 {snap.get('archived_tracked_count', 0)} 只，红灯预警 {snap.get('red_alert_funds_now', 0)} 只。")
    add(f"- 当前权重方案：{evo.get('version_id', '-')}（独立赚钱 {float(evo.get('w_fit_etf', 0))*100:.0f}% / 跑赢同类 {float(evo.get('w_peer_resid', 0))*100:.0f}% / 抗跌修复 {float(evo.get('w_inv_dda', 0))*100:.0f}%）")
    add(f"- AI 配置：{'已配置' if snap.get('llm_configured') else '未配置'}（模型 {llm_info.get('reasoning_model', '-')}；季报审计 {snap.get('llm_audit_count', 0)} 条、公告审计 {snap.get('llm_event_audit_count', 0)} 条）")
    add("")
    add("## 三、推荐表现与证据")
    add("")
    add("### 3.1 跟踪基金整体表现（相对沪深300）")
    add("")
    add(f"- 平均累计收益：{_fmt_pct(perf.get('avg_cum_return_pct'))}")
    add(f"- 平均超额收益（跑赢或跑输沪深300多少）：{_fmt_pct(perf.get('avg_excess_vs_csi300_pct'))}")
    add(f"- 正收益比例：{perf.get('positive_return_rate_pct') if perf.get('positive_return_rate_pct') is not None else '暂无数据'}%")
    add(f"- 跑赢沪深300比例：{perf.get('beat_csi300_rate_pct') if perf.get('beat_csi300_rate_pct') is not None else '暂无数据'}%")
    if perf.get("best_pick"):
        b = perf["best_pick"]
        add(f"- 表现最好：{b.get('fund_name') or ''}（{b.get('fund_code')}），超额 {b.get('excess_pct')}%")
    if perf.get("worst_pick"):
        w = perf["worst_pick"]
        add(f"- 表现最差：{w.get('fund_name') or ''}（{w.get('fund_code')}），超额 {w.get('excess_pct')}%")
    add("")
    add("### 3.2 三个选基因子的区分能力（20 日 Rank IC）")
    add("")
    add("说明：Rank IC 可以理解为「系统给基金打的分数」与「这只基金后面 20 个交易日涨跌」的排序吻合度。越接近 +1 表示得分高的基金后续确实涨得更好；接近 0 表示没有区分度；负数表示短期反向。单期 IC 噪声很大，至少要看 10 个以上截面才有参考意义。")
    add("")
    add(f"- 有效评估截面数：{ic.get('evaluated_dates', 0)} 个；前瞻窗口：{ic.get('horizon_td', 20)} 个交易日")
    for key in ("z_fit_etf", "z_peer_resid", "z_inv_dda", "comp3_score"):
        info = (ic.get("factors") or {}).get(key) or {}
        mic = info.get("mean_ic")
        n = info.get("n", 0)
        pos = info.get("ic_positive_rate_pct")
        add(f"- {FACTOR_ZH.get(key, key)}（{key}）：平均 Rank IC {'暂无数据' if mic is None else f'{mic:+.4f}'}，有效样本 {n} 个，正向率 {pos if pos is not None else '暂无数据'}%")
    add("")
    add("### 3.3 硬否决拦截是否有效（被拦基金后续 20 日表现）")
    add("")
    add("说明：这里做的是「反事实检查」——看被规则挡掉的基金，在被挡之后 20 个交易日里相对沪深300是涨还是跌。平均超额为负数，说明拦得对（避开了一段下跌）；为正数且样本足够多，则要怀疑是否误杀。")
    add("")
    if veto_cf.get("evaluated_count"):
        add(f"- 可评估拦截记录：{veto_cf.get('evaluated_count')} 条")
        for r_code, stats in (veto_cf.get("by_reason") or {}).items():
            r_label = (VETO_LABELS.get(r_code) or (r_code, ""))[0]
            add(f"- {r_label}（{r_code}）：拦截 {stats.get('count', 0)} 只，后续 20 日平均超额 {_fmt_pct(stats.get('avg_excess_pct'))}，跑输沪深300比例 {stats.get('underperform_rate_pct')}%")
    else:
        add("- 暂无可评估记录：可能还没有足够多的拦截样本，或拦截后尚未走满 20 个交易日。")
    add("")
    add("### 3.4 推荐与拦截分布")
    add("")
    sectors = dist.get("sectors") or {}
    vetos = dist.get("vetos") or {}
    alerts = dist.get("alerts") or {}
    regimes = dist.get("regimes") or {}
    add("- 推荐行业分布：" + ("、".join(f"{_label_sector(k)} {v}" for k, v in sectors.items()) if sectors else "暂无数据"))
    add("- 否决原因分布：" + ("、".join(f"{(VETO_LABELS.get(k) or (k, ''))[0]} {v}" for k, v in vetos.items()) if vetos else "暂无数据"))
    add("- 预警分布：" + ("、".join(f"{k} {v}" for k, v in alerts.items()) if alerts else "暂无数据"))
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
    if not ic.get("evaluated_dates"):
        gaps.append("还没有足够多的因子截面数据来计算 Rank IC，无法判断各因子当前是否有效。")
    if not veto_cf.get("evaluated_count"):
        gaps.append("还没有可评估的否决拦截样本（或拦截后未满 20 个交易日），无法验证硬否决规则近期是否误杀。")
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
    add("C. 审查相关模块（src/evolution/ai_reviewer.py、src/evolution/slow_evolve.py、src/quant/factors.py、src/quant/veto_and_alerts.py、src/pipeline/daily_run.py、src/data/direct_fetcher.py、src/web/api.py 等）的潜在 bug、未来函数、过拟合与边界条件问题；")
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
