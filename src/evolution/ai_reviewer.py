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

from src.config import BENCHMARK_CODE, DUCKDB_PATH, LLM_API_KEY, LLM_BASE_URL, LLM_REASONING_MODEL, SQLITE_PATH
from src.db.duckdb_client import get_duckdb_connection
from src.db.sqlite_client import get_active_evolution_version, get_sqlite_connection, init_sqlite


class ReviewSuggestionSchema(BaseModel):
    priority: Literal["HIGH", "MEDIUM", "LOW"]
    category: Literal["UNIVERSE", "FACTOR_WEIGHT", "VETO_RULE", "ALERT_RULE", "DATA_QUALITY", "NO_CHANGE"]
    title: str = Field(..., min_length=2, max_length=80)
    rationale: str = Field(..., min_length=4, max_length=400)
    evidence_ref: str = Field(..., min_length=2, max_length=240)
    proposed_action: str = Field(..., min_length=4, max_length=320)
    risk_note: str = Field(..., min_length=2, max_length=240)


class ProjectReviewSchema(BaseModel):
    overall_verdict: Literal["HEALTHY", "WATCH", "NEEDS_ATTENTION", "INSUFFICIENT_DATA"]
    executive_summary: str = Field(..., min_length=8, max_length=600)
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    suggestions: list[ReviewSuggestionSchema] = Field(default_factory=list)
    sample_warning: str | None = None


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
    finally:
        con.close()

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

    if elig > 0:
        if elig < 500:
            weaknesses.append(f"当前参选基金池仅 {elig} 只（偏小），可能存在抽样偏差，漏掉部分中生代优质基金。")
            suggestions.append(
                ReviewSuggestionSchema(
                    priority="HIGH",
                    category="UNIVERSE",
                    title="建议完成全量主动权益基金池同步",
                    rationale="小样本池（如仅前 200 个代码）会显著偏向老牌基金，使推荐排序缺乏全市场代表性。",
                    evidence_ref=f"eligible_fund_count={elig}（全市场合格池约 4,000+ 只）",
                    proposed_action="在控制中心点击「全量更新（全部）」，并在自动调度中保持 DAILY_RUN_LIMIT=0。",
                    risk_note="首次全量拉取预计需 2–4 分钟，后续为增量同步。",
                )
            )
        else:
            strengths.append(f"合格参选基金池覆盖 {elig} 只（已剔除债基、ETF 及低波伪债基），样本代表性良好。")

    if snapshot["llm_audit_count"] == 0:
        suggestions.append(
            ReviewSuggestionSchema(
                priority="LOW",
                category="VETO_RULE",
                title="可按需接入季报 AI 排雷",
                rationale="目前尚未积累季度报告结构化审计记录，无法在风格漂移或经理变动早期提前拦截。",
                evidence_ref="llm_audit_count=0",
                proposed_action="在 .env 配置 DEEPSEEK_API_KEY 后，在季报窗口对前列候选启用 report_auditor。",
                risk_note="产生少量 API 调用费用；若暂不需要，可继续仅用量化排雷规则。",
            )
        )

    sample_warning = None
    if sample_days < 20:
        verdict: Literal["HEALTHY", "WATCH", "NEEDS_ATTENTION", "INSUFFICIENT_DATA"] = "INSUFFICIENT_DATA"
        sample_warning = f"当前仅积累 {sample_days} 个交易日的推荐记录（低于 20 天最低复盘门槛），请勿据此频繁修改因子权重或风控规则，避免过拟合噪声。"
        exec_sum = (
            f"截至 {snapshot.get('period_end') or '暂无'}，系统已运行 {sample_days} 个交易日、累计跟踪 {snapshot['active_tracked_count']} 只基金。"
            f"样本尚处于冷启动阶段，目前流程与风控规则运转正常，建议先稳定积累至少 20–60 个交易日再评估是否调参。"
        )
        suggestions.append(
            ReviewSuggestionSchema(
                priority="LOW",
                category="NO_CHANGE",
                title="当前阶段建议继续观察，暂不调整算法权重",
                rationale="量化选基策略至少需要 20–60 个交易日乃至 1 个完整季度验证超额稳定性，过早改参数容易追着短期噪声跑。",
                evidence_ref=f"sample_days={sample_days}, veto_evaluated={veto_cf['evaluated_count']}",
                proposed_action="保持当前权重方案与四道硬否决运行，定期在控制中心发起复盘查看进度。",
                risk_note="无额外风险。",
            )
        )
    else:
        avg_ex = perf.get("avg_excess_vs_csi300_pct")
        beat = perf.get("beat_csi300_rate_pct")
        if avg_ex is not None and avg_ex >= 0 and (beat is None or beat >= 50):
            verdict = "HEALTHY"
            strengths.append(f"推荐组合平均相对沪深300超额 {avg_ex:+.2f}%，胜率 {beat:.1f}%。")
        elif avg_ex is not None and avg_ex < -3.0:
            verdict = "NEEDS_ATTENTION"
            weaknesses.append(f"推荐组合平均相对沪深300跑输 {avg_ex:+.2f}%，建议重点核查因子有效性及行业集中度。")
        else:
            verdict = "WATCH"

        # Check factor IC signs if available
        if ic_diag["evaluated_dates"] >= 10:
            for fk, fname in [("z_fit_etf", "独立赚钱"), ("z_peer_resid", "跑赢同类"), ("z_inv_dda", "抗跌修复")]:
                info = ic_diag["factors"].get(fk, {})
                mic = info.get("mean_ic")
                if mic is not None and mic < -0.02:
                    weaknesses.append(f"因子「{fname}」近期 20 日平均 Rank IC 为 {mic:+.4f}，出现阶段性失效迹象。")
                    suggestions.append(
                        ReviewSuggestionSchema(
                            priority="MEDIUM",
                            category="FACTOR_WEIGHT",
                            title=f"评估下调「{fname}」因子权重",
                            rationale="该因子在复盘窗口内的截面排序与后续 20 日收益呈负相关，可能受近期市场风格切换影响。",
                            evidence_ref=f"{fk} mean_ic={mic:+.4f} (n={info.get('n')})",
                            proposed_action="待离线慢进化季度重算后，在控制中心比对 PBO/SPA 检验再决定是否切换权重（仍须在 20%–50% 内）。",
                            risk_note="单季度风格切换可能导致 IC 短暂转负，切勿一次性大幅改动。",
                        )
                    )
                elif mic is not None and mic > 0.03:
                    strengths.append(f"因子「{fname}」近期 20 日平均 Rank IC 为 {mic:+.4f}，选基区分度正向有效。")

        # Check counterfactual veto effectiveness
        if veto_cf["evaluated_count"] >= 5:
            for r_code, stats in veto_cf["by_reason"].items():
                avg_v = stats["avg_excess_pct"]
                if avg_v <= -1.0:
                    strengths.append(f"拦截规则 {r_code} 有效：被挡基金后续 20 日平均跑输沪深300 {avg_v:+.2f}%。")
                elif avg_v >= 2.5 and stats["count"] >= 5:
                    weaknesses.append(f"拦截规则 {r_code} 近期误杀偏高：被挡基金后续 20 日平均跑赢沪深300 {avg_v:+.2f}%。")
                    suggestions.append(
                        ReviewSuggestionSchema(
                            priority="MEDIUM",
                            category="VETO_RULE",
                            title=f"复核拦截规则「{r_code}」阈值",
                            rationale="统计窗口内被该规则拦截的高分基金后续反而显著跑赢基准，建议人工核查是否处于单边热点行情。",
                            evidence_ref=f"{r_code}: count={stats['count']}, avg_excess_20d={avg_v:+.2f}%",
                            proposed_action="用更长历史（如 180 天）复测该规则胜率后再决定是否微调观察窗。",
                            risk_note="放宽硬否决可能重新引入冠军魔咒或限购见顶回撤。",
                        )
                    )

        exec_sum = (
            f"复盘区间 {snapshot['period_start']} 至 {snapshot['period_end']}（{sample_days} 个交易日），"
            f"跟踪基金平均累计收益 {perf['avg_cum_return_pct'] if perf['avg_cum_return_pct'] is not None else '-'}%，"
            f"相对沪深300平均超额 {perf['avg_excess_vs_csi300_pct'] if perf['avg_excess_vs_csi300_pct'] is not None else '-'}%。"
            f"本次结论：{verdict}（基于规则诊断，建议结合下方证据由你决定是否调整）。"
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
    api_key: str = LLM_API_KEY,
    base_url: str = LLM_BASE_URL,
    model: str = LLM_REASONING_MODEL,
) -> ProjectReviewSchema | None:
    if not api_key:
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
        "title, rationale, evidence_ref, proposed_action, risk_note)。请使用简洁通俗中文。"
    )
    user_prompt = f"以下是系统真实复盘快照 JSON：\n{json.dumps(snapshot, ensure_ascii=False, indent=2)}"
    try:
        resp = requests.post(
            f"{base_url.rstrip('/')}/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "temperature": 0.2,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=45,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return ProjectReviewSchema.model_validate(json.loads(content))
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

    if use_llm and LLM_API_KEY:
        report = _call_llm_for_review(snapshot)
        if report is not None:
            used_llm = True
            model_name = LLM_REASONING_MODEL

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
