"""Layer 3: 4 Empirically Verified Hard Vetos + Tracked-Fund Turning-Point / Redemption Alert Engine."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any

import pandas as pd

from src.quant.thermometer import ThermometerSnapshot


def csrc_2026_fee_tier_hint(days_since_first_rec: int) -> str:
    """Human-readable 2026 CSRC redemption fee reference based on calendar days since first recommendation."""
    if days_since_first_rec < 7:
        return f"距首推 {days_since_first_rec} 天 (<7天, 赎回费>=1.5%)"
    if days_since_first_rec < 30:
        return f"距首推 {days_since_first_rec} 天 (7-29天, 赎回费>=1.0%)"
    if days_since_first_rec < 180:
        return f"距首推 {days_since_first_rec} 天 (30-179天, 赎回费>=0.5%)"
    return f"距首推 {days_since_first_rec} 天 (满180天, 0%惩罚赎回费)"


def build_active_event_maps(
    events_df: pd.DataFrame,
    trade_date: date,
    *,
    inclusive: bool = False,
) -> tuple[dict[str, str], dict[str, str]]:
    """
    Build active CAP_LIMIT (40d window) and SELF_BUY (60d window) maps.
    - Default (`inclusive=False`): strictly causal `event_date < trade_date` for offline backtests.
    - Live pre-market / post-close (`inclusive=True`): includes already-published `event_date <= trade_date`
      (e.g., T+1 07:30 pre-market limit notices before T+1 15:00 order cutoff).
    Returns (cap_limit_map, self_buy_map) mapping fund_code -> event title + date.
    """
    cap_map: dict[str, str] = {}
    self_map: dict[str, str] = {}
    cap_dates: dict[str, date] = {}
    self_dates: dict[str, date] = {}
    if events_df is None or events_df.empty:
        return cap_map, self_map

    for _, row in events_df.iterrows():
        fc = str(row["fund_code"])
        ev_dt = pd.to_datetime(row["date"]).date()
        if ev_dt > trade_date if inclusive else ev_dt >= trade_date:
            continue
        age = (trade_date - ev_dt).days
        etype = str(row["event"])
        desc = f"{ev_dt} {row.get('title', etype)}"
        if etype == "CAP_LIMIT" and age <= 40:
            if fc not in cap_dates or ev_dt >= cap_dates[fc]:
                cap_dates[fc] = ev_dt
                cap_map[fc] = desc
        elif etype == "SELF_BUY" and age <= 60:
            if fc not in self_dates or ev_dt >= self_dates[fc]:
                self_dates[fc] = ev_dt
                self_map[fc] = desc
    return cap_map, self_map


def build_active_risk_event_map(
    events_df: pd.DataFrame | None,
    trade_date: date,
    window_days: int = 45,
    *,
    inclusive: bool = False,
) -> dict[str, str]:
    """Build active FUND_RISK event map (manager departure, liquidation warning, massive redemption)."""
    risk_map: dict[str, str] = {}
    risk_dates: dict[str, date] = {}
    if events_df is None or events_df.empty:
        return risk_map

    for _, row in events_df.iterrows():
        if str(row.get("event") or "") != "FUND_RISK":
            continue
        fc = str(row["fund_code"])
        ev_dt = pd.to_datetime(row["date"]).date()
        if ev_dt > trade_date if inclusive else ev_dt >= trade_date:
            continue
        age = (trade_date - ev_dt).days
        if age <= window_days:
            desc = f"{ev_dt} {row.get('title', 'FUND_RISK')}"
            if fc not in risk_dates or ev_dt >= risk_dates[fc]:
                risk_dates[fc] = ev_dt
                risk_map[fc] = desc
    return risk_map


def select_top3_with_vetos(
    comp3_df: pd.DataFrame,
    fund_names: dict[str, str],
    cap_limit_map: dict[str, str],
    self_buy_map: dict[str, str],
    overheated_sectors: set[str],
    llm_veto_map: dict[str, str] | None = None,
    top_k: int = 3,
    unverified_codes: set[str] | None = None,
    fund_risk_map: dict[str, str] | None = None,
    mini_fund_map: dict[str, str] | None = None,
    max_per_sector: int = 1,
    prefer_positive_dd_z: bool = True,
    prefer_trend_stabilized: bool = True,
    audit_scan_limit: int | None = None,
    candidate_zone_pct: float = 0.20,
    verified_codes: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Apply empirically verified hard vetos + mini-fund AUM floor + LLM quarterly/event risk vetos and select Top-K.
    Within the surviving 5%-20% candidate zone (`candidate_zone_pct`, with small-pool floor), prefers right-side
    stabilized funds (`above_ma120 == True`, low-frequency 120d half-year trend health check), drawdown-resilient
    funds (`z_inv_dda >= 0`), and sector diversification (`max_per_sector` per primary sector), with guaranteed
    fallback inside the 5%-20% zone before ever looking beyond it so weak-market low-ranked funds cannot displace
    top-quintile candidates and recommendations are never silenced (0-day silence).
    When `verified_codes` is provided, any candidate outside `verified_codes` is treated as `EVENT_UNVERIFIED`
    (fail-closed: funds whose announcements were not fetched can never bypass CAP_LIMIT/SELF_BUY/risk vetos).
    Returns (recommendations, veto_logs).
    """
    if comp3_df.empty:
        return [], []

    llm_veto_map = llm_veto_map or {}
    unverified_codes = unverified_codes or set()
    fund_risk_map = fund_risk_map or {}
    mini_fund_map = mini_fund_map or {}
    ranked = comp3_df.sort_values("comp3_score", ascending=False)
    n_total = len(ranked)
    skip_n = max(1, int(0.05 * n_total)) if n_total >= 10 else 0
    scan_limit = audit_scan_limit if audit_scan_limit is not None else max(60, skip_n + 60)
    # Candidate zone boundary: 5%-20% for full pools, with a floor for small test universes
    zone_limit = min(n_total, max(skip_n + max(top_k * 5, 15), int(candidate_zone_pct * n_total)))

    recs: list[dict[str, Any]] = []
    deferred_same_sector: list[dict[str, Any]] = []
    deferred_headwind: list[dict[str, Any]] = []
    deferred_weak_dd: list[dict[str, Any]] = []
    # Fallback pools beyond 20% only used if the entire 5%-20% zone yields fewer than top_k surviving funds
    beyond_zone_pool: list[dict[str, Any]] = []
    sector_counts: dict[str, int] = {}
    veto_logs: list[dict[str, Any]] = []

    def _make_item(fc: str, fname: str, row: pd.Series, score: float, psec: str, is_stabilized: bool) -> dict[str, Any]:
        vs_ma = row.get("nav_vs_ma120") if "nav_vs_ma120" in row.index else None
        vs_ma_val = round(float(vs_ma), 4) if (vs_ma is not None and pd.notna(vs_ma)) else None
        return {
            "rank": 0,
            "role": "BACKUP",
            "fund_code": fc,
            "fund_name": fname,
            "comp3_score": round(score, 4),
            "z_fit_etf": round(float(row["z_fit_etf"]), 4),
            "z_peer_resid": round(float(row["z_peer_resid"]), 4),
            "z_inv_dda": round(float(row["z_inv_dda"]), 4),
            "primary_sector": psec,
            "trend_status": "STABILIZED" if is_stabilized else "HEADWIND",
            "nav_vs_ma120": vs_ma_val,
        }

    def _zone_total_candidates() -> int:
        return len(recs) + len(deferred_same_sector) + len(deferred_headwind) + len(deferred_weak_dd)

    for idx, (fc, row) in enumerate(ranked.iterrows()):
        fname = fund_names.get(fc, fc)
        score = float(row["comp3_score"])
        psec = str(row.get("primary_sector", "UNKNOWN"))
        in_top5 = idx < skip_n
        in_zone = idx < zone_limit
        top5_suffix = f"（同时位于得分前5%过热区，排名 #{idx+1}/{n_total}）" if in_top5 else ""
        is_unverified = (fc in unverified_codes) or (verified_codes is not None and fc not in verified_codes)

        veto_reason: str | None = None
        veto_detail = ""
        if fc in cap_limit_map:
            veto_reason = "CAP_LIMIT"
            veto_detail = f"近40日限购否决: {cap_limit_map[fc]}{top5_suffix}"
        elif fc in self_buy_map:
            veto_reason = "SELF_BUY"
            veto_detail = f"近60日自购否决: {self_buy_map[fc]}{top5_suffix}"
        elif is_unverified:
            veto_reason = "EVENT_UNVERIFIED"
            veto_detail = f"公告接口未核验（抓取失败或超出核验范围），保守起见暂不推荐{top5_suffix}"
        elif psec in overheated_sectors:
            veto_reason = "GUOXIN_CROWD"
            veto_detail = f"主风格板块 [{psec}] 触发国信4指标拥挤度极值{top5_suffix}"
        elif fc in mini_fund_map:
            veto_reason = "MINI_FUND_AUM"
            veto_detail = f"{mini_fund_map[fc]}{top5_suffix}"
        elif fc in llm_veto_map:
            veto_reason = "LLM_REPORT_VETO"
            veto_detail = f"季报LLM排雷拦截: {llm_veto_map[fc]}{top5_suffix}"
        elif fc in fund_risk_map:
            veto_reason = "EVENT_LLM_RISK"
            veto_detail = f"公告语义排雷拦截: {fund_risk_map[fc]}{top5_suffix}"
        elif in_top5:
            veto_reason = "SKIP_TOP5_PCT"
            veto_detail = f"位于得分前5%过热区 (排名 #{idx+1}/{n_total})，触发冠军魔咒截断"

        if veto_reason is not None:
            if idx < scan_limit or _zone_total_candidates() < top_k:
                veto_logs.append(
                    {
                        "fund_code": fc,
                        "fund_name": fname,
                        "comp3_score": round(score, 4),
                        "veto_reason": veto_reason,
                        "detail": veto_detail,
                    }
                )
            if (len(recs) >= top_k or (not in_zone and _zone_total_candidates() >= top_k)) and idx + 1 >= scan_limit:
                break
            continue

        if len(recs) < top_k:
            has_ma_col = "above_ma120" in row.index and pd.notna(row["above_ma120"])
            is_stabilized = bool(row["above_ma120"]) if has_ma_col else True
            item = _make_item(fc, fname, row, score, psec, is_stabilized)
            if in_zone:
                if prefer_positive_dd_z and float(row["z_inv_dda"]) < 0.0:
                    deferred_weak_dd.append(item)
                elif prefer_trend_stabilized and not is_stabilized:
                    deferred_headwind.append(item)
                elif max_per_sector > 0 and psec != "UNKNOWN" and sector_counts.get(psec, 0) >= max_per_sector:
                    deferred_same_sector.append(item)
                else:
                    recs.append(item)
                    if psec != "UNKNOWN":
                        sector_counts[psec] = sector_counts.get(psec, 0) + 1
            elif _zone_total_candidates() + len(beyond_zone_pool) < top_k:
                beyond_zone_pool.append(item)

        # Keep scanning top post-skip candidates to populate a transparent veto audit log
        if (len(recs) >= top_k or (not in_zone and _zone_total_candidates() >= top_k)) and idx + 1 >= scan_limit:
            break

    # Guaranteed fallback (0-day silence) prioritizing the 5%-20% zone first:
    # 1) same-sector stabilized resilient -> 2) headwind resilient (diverse sector first, then same sector)
    # -> 3) drawdown-weak in zone -> 4) beyond-zone verified fallback (only if entire 5%-20% zone was wiped out)
    if len(recs) < top_k:
        used_sectors = {str(r["primary_sector"]) for r in recs if r.get("primary_sector") and r["primary_sector"] != "UNKNOWN"}
        hw_diverse = [it for it in deferred_headwind if it["primary_sector"] == "UNKNOWN" or it["primary_sector"] not in used_sectors]
        hw_same = [it for it in deferred_headwind if it not in hw_diverse]
        # Order diverse headwind picks greedily by sector uniqueness
        hw_ordered: list[dict[str, Any]] = []
        hw_rem: list[dict[str, Any]] = []
        seen_hw_sec = set(used_sectors)
        for it in hw_diverse:
            ps = str(it.get("primary_sector") or "UNKNOWN")
            if max_per_sector > 0 and ps != "UNKNOWN" and ps in seen_hw_sec:
                hw_rem.append(it)
            else:
                hw_ordered.append(it)
                if ps != "UNKNOWN":
                    seen_hw_sec.add(ps)
        hw_ordered.extend(hw_rem)
        hw_ordered.extend(hw_same)

        for pool in (deferred_same_sector, hw_ordered, deferred_weak_dd, beyond_zone_pool):
            for item in pool:
                if len(recs) >= top_k:
                    break
                recs.append(item)

    for rank_num, item in enumerate(recs, start=1):
        item["rank"] = rank_num
        item["role"] = "PRIMARY" if rank_num == 1 else "BACKUP"

    return recs, veto_logs


def evaluate_tracked_fund_alerts(
    tracked_row: dict[str, Any],
    trade_date: date,
    comp3_row: dict[str, Any] | None,
    thermometer: ThermometerSnapshot,
    cap_limit_map: dict[str, str],
    self_buy_map: dict[str, str],
    overheated_sectors: set[str],
    llm_veto_map: dict[str, str] | None = None,
    fund_risk_map: dict[str, str] | None = None,
    has_latest_nav: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    """
    Evaluate turning-point / redemption warning signals for a single ACTIVE tracked fund.
    Returns (alert_level: GREEN|YELLOW|RED, alerts: list[dict]).
    """
    llm_veto_map = llm_veto_map or {}
    fund_risk_map = fund_risk_map or {}
    fc = str(tracked_row["fund_code"])
    fname = str(tracked_row["fund_name"])
    first_dt = pd.to_datetime(tracked_row["first_rec_date"]).date()
    days_since = max(0, (trade_date - first_dt).days)
    fee_hint = csrc_2026_fee_tier_hint(days_since)

    alerts: list[dict[str, Any]] = []

    def add_alert(code: str, sev: str, title: str, detail: str):
        alerts.append(
            {
                "trade_date": str(trade_date),
                "fund_code": fc,
                "fund_name": fname,
                "alert_code": code,
                "severity": sev,
                "title": title,
                "detail": detail,
                "days_since_first_rec": days_since,
                "fee_tier_hint": fee_hint,
            }
        )

    if fc in cap_limit_map:
        add_alert(
            "ALERT_CAP_LIMIT",
            "RED",
            "红灯·限购反转预警",
            f"检测到限购公告 ({cap_limit_map[fc]})；实证限购后20日平均跑输同类 -5.48%，建议关注阶段止盈或赎回。",
        )

    if fc in self_buy_map:
        add_alert(
            "ALERT_SELF_BUY",
            "RED",
            "红灯·自购反转预警",
            f"检测到自购公告 ({self_buy_map[fc]})；实证自购后40日平均跑输同类 -3.21%，建议关注回避或赎回。",
        )

    psec = str(comp3_row.get("primary_sector", "")) if comp3_row else ""
    if psec and psec in overheated_sectors:
        add_alert(
            "ALERT_CROWDING",
            "RED",
            "红灯·板块拥挤见顶预警",
            f"主风格板块 [{psec}] 触发国信4指标拥挤度极值（历史10日回调概率85.1%），建议警惕阶段见顶。",
        )

    if fc in llm_veto_map:
        add_alert(
            "ALERT_LLM_RISK",
            "RED",
            "红灯·季报基本面异动",
            f"最新季报AI排雷检出风险: {llm_veto_map[fc]}，建议重新评估持有逻辑。",
        )

    if fc in fund_risk_map:
        add_alert(
            "ALERT_EVENT_RISK",
            "RED",
            "红灯·重大风险公告预警",
            f"公告语义核验检出重大风险 ({fund_risk_map[fc]})，建议尽快核实基金经理变更、清盘或巨额赎回情况。",
        )

    if not has_latest_nav:
        add_alert(
            "ALERT_NAV_MISSING",
            "RED",
            "红灯·净值断更或退出合格池",
            f"最新交易日 {trade_date} 未获取到该基金有效净值（可能停牌、清盘或已退出合格池），请尽快核实持仓与赎回安排。",
        )
    elif comp3_row is None:
        add_alert(
            "ALERT_POOL_EXIT",
            "YELLOW",
            "黄灯·掉出合格评分池",
            f"最新交易日 {trade_date} 该基金未进入合格主动权益评分池（可能波动率不足或数据不完整），请留意后续变化。",
        )

    if comp3_row is not None:
        rank_pct = float(comp3_row.get("rank_pct", 0.5))
        if rank_pct > 0.25:
            add_alert(
                "ALERT_RANK_DECAY",
                "YELLOW",
                "黄灯·选基排名衰减",
                f"当前 Comp3 截面排位已降至前 {100*rank_pct:.1f}%（跌出前25%核心区），进入重点观察。",
            )

    if thermometer.regime == "DEFENSIVE" and days_since >= 1:
        add_alert(
            "ALERT_MARKET_WEAK",
            "YELLOW",
            "黄灯·全市场温度转弱",
            f"S7 市场温度计处于防御区（Breadth_60={thermometer.breadth_60:.2f} < 0.30），请结合自身持仓天数权衡回撤与赎回费。",
        )

    if any(a["severity"] == "RED" for a in alerts):
        level = "RED"
    elif any(a["severity"] == "YELLOW" for a in alerts):
        level = "YELLOW"
    else:
        level = "GREEN"
    return level, alerts
