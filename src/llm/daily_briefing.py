"""Presentation-Only Daily Plain-Chinese Briefing Generator (strictly never alters rankings or outputs position sizes)."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.config import SQLITE_PATH
from src.db.sqlite_client import get_sqlite_connection, init_sqlite
from src.llm.client import chat_completion_json, get_llm_config
from src.web.labels import REGIME_LABELS, sector_zh, veto_zh

logger = logging.getLogger(__name__)


class DailyBriefingSchema(BaseModel):
    headline: str = Field(..., min_length=4, max_length=60)
    summary_md: str = Field(..., min_length=15, max_length=600)


def _build_briefing_facts(
    *,
    trade_date: str,
    thermometer: Any,
    recommendations: list[dict[str, Any]],
    veto_logs: list[dict[str, Any]],
    alerts: list[dict[str, Any]],
    eligible_count: int,
) -> dict[str, Any]:
    regime = getattr(thermometer, "regime", "DEFENSIVE")
    breadth = float(getattr(thermometer, "breadth_60", 0.0))
    csi_ret = float(getattr(thermometer, "csi300_ret", 0.0))
    overheated = [sector_zh(s) for s in (getattr(thermometer, "overheated_sectors", None) or [])]

    rec_items = [
        {
            "rank": r["rank"],
            "role": "首推" if r.get("role") == "PRIMARY" else "并列核心",
            "fund_code": r["fund_code"],
            "fund_name": r["fund_name"],
            "sector": sector_zh(r.get("primary_sector")),
            "comp3_score": round(float(r["comp3_score"]), 2),
            "consecutive_days": int(r.get("consecutive_days", 1)),
        }
        for r in recommendations
    ]
    veto_counts = Counter(veto_zh(v["veto_reason"])[0] for v in veto_logs)
    reds = [
        {"fund_code": a["fund_code"], "fund_name": a["fund_name"], "title": a["title"]}
        for a in alerts
        if a.get("severity") == "RED"
    ]
    yellows = [a for a in alerts if a.get("severity") == "YELLOW"]

    return {
        "trade_date": trade_date,
        "eligible_count": eligible_count,
        "market_regime": REGIME_LABELS.get(regime, {}).get("title", regime),
        "breadth_60_pct": round(breadth * 100.0, 1),
        "csi300_ret_pct": round(csi_ret * 100.0, 2),
        "overheated_sectors": overheated,
        "recommendations": rec_items,
        "veto_total": len(veto_logs),
        "top_veto_reasons": dict(veto_counts.most_common(3)),
        "red_alerts": reds[:6],
        "red_alert_count": len(reds),
        "yellow_alert_count": len(yellows),
    }


def generate_rule_based_briefing(facts: dict[str, Any]) -> DailyBriefingSchema:
    """Deterministic plain-Chinese briefing fallback when no OpenAI-compatible LLM key is configured."""
    dt = facts["trade_date"]
    regime = facts["market_regime"]
    b60 = facts["breadth_60_pct"]
    csi = facts["csi300_ret_pct"]
    overheated = facts["overheated_sectors"]
    recs = facts["recommendations"]
    reds = facts["red_alerts"]
    veto_total = facts["veto_total"]

    if recs:
        p = recs[0]
        headline = f"{dt}｜{regime.split('（')[0]}，首推 {p['fund_name']}（{p['sector']}）"
    else:
        headline = f"{dt}｜{regime.split('（')[0]}，今日暂无通过排雷的候选基金"

    parts: list[str] = []
    hot_note = f"；过热拥挤板块：{'、'.join(overheated)}" if overheated else "；暂无行业触发过热拥挤极值"
    parts.append(f"市场温度：{regime}（{b60:.1f}% 行业站上 60 日线，沪深 300 当日 {csi:+.2f}%{hot_note}）。")

    if recs:
        rec_desc = "、".join(
            f"#{r['rank']} {r['fund_name']}({r['fund_code']}，偏{r['sector']}，连榜{r['consecutive_days']}天)"
            for r in recs
        )
        parts.append(f"今日从 {facts['eligible_count']} 只合格主动权益基金中排雷拦截 {veto_total} 只后，选出 Top-{len(recs)}：{rec_desc}。")
    else:
        parts.append(f"今日共拦截 {veto_total} 只高分候选，暂无通过全部风控门的基金。")

    if reds:
        red_names = "、".join(f"{r['fund_name']}({r['title']})" for r in reds[:3])
        parts.append(f"重点风控：触发 {facts['red_alert_count']} 条红灯预警（{red_names}），请结合自身持有天数与赎回费审慎核查。")
    elif facts["yellow_alert_count"] > 0:
        parts.append(f"重点风控：无红灯预警，另有 {facts['yellow_alert_count']} 条黄灯留意提示。")
    else:
        parts.append("重点风控：当前跟踪池无红灯预警，状态平稳。")

    return DailyBriefingSchema(headline=headline[:60], summary_md="\n".join(parts)[:600])


def generate_llm_briefing(
    facts: dict[str, Any],
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    sqlite_path: Path | str = SQLITE_PATH,
) -> tuple[DailyBriefingSchema | None, str]:
    """Generate a concise plain-Chinese briefing via OpenAI-compatible LLM (strictly presentation-only)."""
    conf = get_llm_config(api_key=api_key, base_url=base_url, sqlite_path=sqlite_path)
    if not conf.api_key:
        return None, "deterministic-rules"
    chosen_model = model or conf.fast_model

    system_prompt = (
        "你是面向普通公募基金投资者的「每日人话简报」编辑。只能严格基于提供的 JSON 事实编写简洁、自然、通俗的中文简报。\n"
        "必须严格遵守以下红线：\n"
        "1) 严禁编造任何 JSON 中不存在的基金、收益数字或市场事件；\n"
        "2) 严禁给出仓位比例建议（如 30%、半仓、满仓）、资金分配或具体买入/卖出指令；\n"
        "3) 不得修改推荐顺序，不得承诺收益或使用夸张口吻；\n"
        "4) 内容简明扼要（总计 120–260 字），分 2–3 句讲清：大盘温度与行业冷暖、今日 Top-3 亮点与风格分布、红灯预警或主要排雷情况。\n"
        "仅返回合法 JSON，包含两个字段：headline（25字以内简报标题）、summary_md（简洁中文正文，可用短换行）。"
    )
    user_prompt = f"今日真实运行事实 JSON：\n{json.dumps(facts, ensure_ascii=False)}"
    parsed = chat_completion_json(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        model=chosen_model,
        temperature=0.2,
        max_tokens=450,
        timeout=min(conf.timeout_sec, 25.0),
        api_key=conf.api_key,
        base_url=conf.base_url,
    )
    if not parsed:
        return None, "deterministic-rules"
    try:
        return DailyBriefingSchema.model_validate(parsed), chosen_model
    except Exception as exc:
        logger.warning("Daily briefing schema validation failed: %s", exc)
        return None, "deterministic-rules"


def save_daily_briefing(
    *,
    trade_date: str,
    briefing: DailyBriefingSchema,
    used_llm: bool,
    model_name: str,
    sqlite_path: Path | str = SQLITE_PATH,
) -> dict[str, Any]:
    init_sqlite(sqlite_path)
    now = datetime.now(timezone.utc).isoformat()
    con = get_sqlite_connection(sqlite_path)
    try:
        con.execute(
            """
            INSERT INTO daily_briefings (trade_date, headline, summary_md, used_llm, model_name, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(trade_date) DO UPDATE SET
                headline=excluded.headline,
                summary_md=excluded.summary_md,
                used_llm=excluded.used_llm,
                model_name=excluded.model_name,
                created_at=excluded.created_at
            """,
            (trade_date, briefing.headline, briefing.summary_md, int(used_llm), model_name, now),
        )
        con.commit()
    finally:
        con.close()
    return {
        "trade_date": trade_date,
        "headline": briefing.headline,
        "summary_md": briefing.summary_md,
        "used_llm": bool(used_llm),
        "model_name": model_name,
        "created_at": now,
    }


def load_daily_briefing(trade_date: str, sqlite_path: Path | str = SQLITE_PATH) -> dict[str, Any] | None:
    con = get_sqlite_connection(sqlite_path)
    try:
        row = con.execute("SELECT * FROM daily_briefings WHERE trade_date = ?", (trade_date,)).fetchone()
    finally:
        con.close()
    if row is None:
        return None
    d = dict(row)
    d["used_llm"] = bool(d["used_llm"])
    return d


def generate_and_save_daily_briefing(
    *,
    trade_date: str,
    thermometer: Any,
    recommendations: list[dict[str, Any]],
    veto_logs: list[dict[str, Any]],
    alerts: list[dict[str, Any]],
    eligible_count: int,
    sqlite_path: Path | str = SQLITE_PATH,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Generate (LLM when configured & requested, deterministic fallback otherwise) and persist daily briefing."""
    facts = _build_briefing_facts(
        trade_date=trade_date,
        thermometer=thermometer,
        recommendations=recommendations,
        veto_logs=veto_logs,
        alerts=alerts,
        eligible_count=eligible_count,
    )
    used_llm = False
    model_name = "deterministic-rules"
    briefing: DailyBriefingSchema | None = None

    if use_llm and get_llm_config(sqlite_path=sqlite_path).configured:
        briefing, model_name = generate_llm_briefing(facts, sqlite_path=sqlite_path)
        if briefing is not None:
            used_llm = True

    if briefing is None:
        briefing = generate_rule_based_briefing(facts)
        used_llm = False
        model_name = "deterministic-rules"

    return save_daily_briefing(
        trade_date=trade_date,
        briefing=briefing,
        used_llm=used_llm,
        model_name=model_name,
        sqlite_path=sqlite_path,
    )
