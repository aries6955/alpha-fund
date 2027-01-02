"""Webhook dispatch for daily results and pipeline failures (never raises into the pipeline)."""
from __future__ import annotations

import logging
from typing import Any

from src.notify.webhook import send_webhook_card

logger = logging.getLogger(__name__)

_DISCLAIMER = "（仅为推荐与预警参考，是否买入/赎回及金额由您自行决定）"


def build_daily_card(res: dict[str, Any]) -> tuple[str, str]:
    """Return (title, markdown) for a finished daily run."""
    therm = res.get("thermometer")
    regime = getattr(therm, "regime", "-")
    lines = [f"**交易日**：{res.get('trade_date')}  |  **市场温度**：{regime}"]
    briefing = res.get("daily_briefing")
    if isinstance(briefing, dict) and briefing.get("summary_md"):
        tag = "AI 简报" if briefing.get("used_llm") else "今日简报"
        lines.append(f"**{tag}**：{briefing['summary_md']}")
    if regime == "DEFENSIVE":
        lines.append("⚠️ 当前市场温度处于防御震荡期，以下 Top-3 仅作逆风观察参考，请谨慎决策。")
    recs = res.get("recommendations") or []
    if recs:
        lines.append("**今日 Top-3**")
        for r in recs:
            tag = "首推" if r.get("role") == "PRIMARY" else "并列核心"
            t_label = " · 逆风观察" if r.get("trend_status") == "HEADWIND" else (" · 右侧企稳" if r.get("trend_status") == "STABILIZED" else "")
            lines.append(f"- #{r['rank']} {tag} {r['fund_code']} {r['fund_name']}（Comp3 {r['comp3_score']:.2f}{t_label}）")
    else:
        lines.append("今日无可推荐基金（全部被否决门拦截）。")

    reds = [a for a in (res.get("alerts") or []) if a.get("severity") == "RED"]
    if reds:
        lines.append(f"**🔴 红灯预警 {len(reds)} 条**")
        for a in reds[:10]:
            lines.append(f"- {a['fund_code']} {a['fund_name']}：{a['title']}（{a.get('fee_tier_hint', '')}）")
        if len(reds) > 10:
            lines.append(f"- …另有 {len(reds) - 10} 条，请登录看板查看")
    else:
        lines.append("无红灯预警。")
    failed = int(res.get("event_fetch_failed") or 0)
    if failed:
        lines.append(f"⚠️ {failed} 只基金公告抓取失败，已按“未验证”处理（不会被推荐）。")
    lines.append(_DISCLAIMER)
    return "基金推荐助手 · 每日更新", "\n".join(lines)


def _safe_send(title: str, body: str) -> bool:
    try:
        return bool(send_webhook_card(title=title, markdown_body=body))
    except Exception:
        logger.exception("webhook send failed")
        return False


def notify_daily_result(res: dict[str, Any]) -> bool:
    if res.get("skipped"):
        return False
    title, body = build_daily_card(res)
    return _safe_send(title, body)


def notify_failure(message: str) -> bool:
    return _safe_send("基金推荐助手 · 任务异常", f"{message}\n请检查 scheduler 容器日志。")
