"""Layer 3: Cached OpenAI-Compatible Semantic Second-Review for Complex Fund Announcements."""
from __future__ import annotations

from datetime import date, datetime, timezone
import logging
from pathlib import Path
import re
from typing import Any, Callable, Literal

import pandas as pd
from pydantic import BaseModel, Field, field_validator

from src.config import LLM_MAX_DAILY_EVENT_AUDITS, SQLITE_PATH, PipelineCancelled
from src.data.report_fetcher import fetch_document_text
from src.db.sqlite_client import get_sqlite_connection, init_sqlite
from src.llm.client import chat_completion_json, get_llm_config

logger = logging.getLogger(__name__)


_QUOTE_PUNCT_RE = re.compile(r"[\s\"'“”‘’「」『』《》〈〉【】()（）\[\]·•…—\-_,，.。;；:：!！?？、/\\]+")


def _normalize_quote_text(s: str) -> str:
    return _QUOTE_PUNCT_RE.sub("", str(s or "")).lower()


class AnnouncementAuditSchema(BaseModel):
    """Structured semantic verdict for a single fund announcement (strictly grounded in announcement text)."""

    event_type: Literal["CAP_LIMIT", "SELF_BUY", "FUND_RISK", "NONE"]
    is_confirmed: bool = False
    confidence: float = Field(..., ge=0.0, le=1.0)
    reason_zh: str = Field(..., min_length=4, max_length=160)
    evidence_quote: str = Field(..., min_length=4, max_length=200)

    @field_validator("evidence_quote")
    @classmethod
    def quote_not_blank(cls, v: str) -> str:
        s = (v or "").strip()
        if len(s) < 4:
            raise ValueError("evidence_quote must contain at least 4 characters from the announcement.")
        return s


def _make_event_key(row: dict[str, Any]) -> str:
    art_id = str(row.get("art_id") or "").strip()
    if art_id:
        return art_id
    return f"{row.get('date', '')}|{str(row.get('title', ''))[:80]}"


def _load_cached_event_audits(sqlite_path: Path | str) -> dict[tuple[str, str], dict[str, Any]]:
    con = get_sqlite_connection(sqlite_path)
    try:
        rows = con.execute("SELECT * FROM llm_event_audits").fetchall()
    finally:
        con.close()
    return {(str(r["fund_code"]), str(r["event_key"])): dict(r) for r in rows}


def _save_event_audit(
    sqlite_path: Path | str,
    *,
    fund_code: str,
    event_key: str,
    art_id: str,
    event_date: str,
    title: str,
    raw_event: str,
    verdict: AnnouncementAuditSchema,
) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    con = get_sqlite_connection(sqlite_path)
    try:
        con.execute(
            """
            INSERT INTO llm_event_audits (
                fund_code, event_key, art_id, event_date, title, raw_event,
                audited_event, is_confirmed, confidence, reason_zh, evidence_quote, audited_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(fund_code, event_key) DO UPDATE SET
                audited_event=excluded.audited_event,
                is_confirmed=excluded.is_confirmed,
                confidence=excluded.confidence,
                reason_zh=excluded.reason_zh,
                evidence_quote=excluded.evidence_quote,
                audited_at=excluded.audited_at
            """,
            (
                fund_code,
                event_key,
                art_id or None,
                event_date,
                title,
                raw_event,
                verdict.event_type,
                int(verdict.is_confirmed),
                round(float(verdict.confidence), 4),
                verdict.reason_zh,
                verdict.evidence_quote,
                now,
            ),
        )
        con.commit()
        row = con.execute(
            "SELECT * FROM llm_event_audits WHERE fund_code = ? AND event_key = ?",
            (fund_code, event_key),
        ).fetchone()
        return dict(row)
    finally:
        con.close()


def audit_announcement_with_llm(
    fund_code: str,
    event_date: str,
    title: str,
    body_text: str = "",
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    sqlite_path: Path | str | None = None,
) -> AnnouncementAuditSchema | None:
    """Use OpenAI-compatible fast model to classify an ambiguous or risk-sensitive fund announcement."""
    conf = get_llm_config(api_key=api_key, base_url=base_url, sqlite_path=sqlite_path)
    if not conf.api_key or not title.strip():
        return None

    system_prompt = (
        "你是中国公募基金公告语义风控审核员。请严格依据公告标题与正文内容分类，不得臆造原文未提及的事实。"
        "必须从以下四类中选一类写入 event_type：\n"
        "- CAP_LIMIT：实际实施暂停申购、限制大额申购或下调申购限额（注意：若是恢复大额申购、取消限制或提高限额，必须判为 NONE）。\n"
        "- SELF_BUY：基金管理人或基金经理运用固有资金/自有资金申购、买入或增持本基金（注意：若是赎回、卖出、减持，必须判为 NONE）。\n"
        "- FUND_RISK：基金经理离任/变更、清盘预警（连续低于5000万元或200人）、基金合同终止、巨额赎回或暂停赎回等重大风险。\n"
        "- NONE：常规业务、放宽限购、单纯增聘助理无离任风险、无关公告。\n"
        "仅返回合法 JSON，字段：event_type, is_confirmed(bool), confidence(0-1), "
        "reason_zh(1句话白话说明), evidence_quote(逐字摘录标题或正文关键句，至少4字)。"
    )
    excerpt = (body_text or "").strip()[:2400]
    user_prompt = (
        f"基金代码：{fund_code}\n公告日期：{event_date}\n公告标题：{title}\n"
        f"公告正文节选：\n{excerpt if excerpt else '（无正文，请仅依据标题审慎判断并降低 confidence）'}"
    )
    parsed = chat_completion_json(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        model=model or conf.fast_model,
        temperature=0.0,
        timeout=min(conf.timeout_sec, 25.0),
        api_key=conf.api_key,
        base_url=conf.base_url,
    )
    if not parsed:
        return None
    try:
        verdict = AnnouncementAuditSchema.model_validate(parsed)
    except Exception as exc:
        logger.warning("Announcement audit schema validation failed for %s: %s", fund_code, exc)
        return None
    haystack = _normalize_quote_text(f"{title}\n{excerpt}")
    if _normalize_quote_text(verdict.evidence_quote) not in haystack:
        logger.warning("Announcement audit quote not found in source for %s: %s", fund_code, verdict.evidence_quote[:40])
        return None
    return verdict


def review_events_with_llm(
    events_df: pd.DataFrame | None,
    *,
    as_of_date: date,
    sqlite_path: Path | str = SQLITE_PATH,
    max_new_audits: int = LLM_MAX_DAILY_EVENT_AUDITS,
    lookback_days: int = 60,
    inclusive: bool = False,
    text_fetcher: Callable[..., str] | None = None,
    llm_auditor: Callable[..., AnnouncementAuditSchema | None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Perform cached semantic second-review on fetched JJGG announcements.
    - When LLM is unconfigured, drops REVIEW_CANDIDATE rows and keeps deterministic rule events intact.
    - Clears high-confidence false positives (e.g., cap relaxation misread as CAP_LIMIT).
    - Promotes confirmed disguised CAP_LIMIT / SELF_BUY and severe FUND_RISK notices.
    - Strictly point-in-time: audits `event_date < as_of_date` by default (`event_date <= as_of_date` when `inclusive=True` for live runs).
    """
    init_sqlite(sqlite_path)
    if events_df is None or events_df.empty:
        empty = pd.DataFrame(columns=["fund_code", "date", "event", "title"])
        if events_df is not None:
            empty.attrs.update(getattr(events_df, "attrs", {}))
        return empty, {"skipped": True, "reason": "no_events", "audited": 0, "cached": 0, "cleared": 0, "added_risk": 0}

    orig_attrs = dict(getattr(events_df, "attrs", {}))
    llm_available = llm_auditor is not None or get_llm_config(sqlite_path=sqlite_path).configured
    if not llm_available:
        kept = events_df[events_df["event"].isin(["CAP_LIMIT", "SELF_BUY", "FUND_RISK"])].copy()
        kept.attrs.update(orig_attrs)
        return kept, {"skipped": True, "reason": "llm_not_configured", "audited": 0, "cached": 0, "cleared": 0, "added_risk": 0}

    cached_map = _load_cached_event_audits(sqlite_path)
    fetch_text = text_fetcher or fetch_document_text
    audit_fn = (
        llm_auditor
        if llm_auditor is not None
        else (lambda fc, ev_date, title, body: audit_announcement_with_llm(fc, ev_date, title, body, sqlite_path=sqlite_path))
    )

    attempted = 0
    new_audits = 0
    cache_hits = 0
    cleared = 0
    added_risk = 0
    failed = 0
    final_rows: list[dict[str, Any]] = []
    seen_out: set[tuple[str, str, str]] = set()

    for _, s_row in events_df.iterrows():
        if cancel_check is not None:
            cancel_check()
        row = s_row.to_dict()
        fc = str(row.get("fund_code") or "").strip()
        ev_date_str = str(row.get("date") or "")[:10]
        raw_ev = str(row.get("event") or "").strip()
        title = str(row.get("title") or "").strip()
        art_id = str(row.get("art_id") or "").strip()
        if not fc or not ev_date_str:
            continue

        try:
            ev_dt = date.fromisoformat(ev_date_str)
        except ValueError:
            continue

        # Never inspect future (or same-day in strict backtest mode) or expired announcements
        age = (as_of_date - ev_dt).days
        if (ev_dt > as_of_date if inclusive else ev_dt >= as_of_date) or age > lookback_days:
            continue

        ev_key = _make_event_key(row)
        audit_rec = cached_map.get((fc, ev_key))
        if audit_rec is not None:
            cache_hits += 1
        elif max_new_audits <= 0 or attempted < max_new_audits:
            attempted += 1
            try:
                body_txt = fetch_text(art_id, is_periodic_report=False, max_chars=2400) if art_id else ""
                verdict = audit_fn(fc, ev_date_str, title, body_txt)
                if verdict is not None:
                    audit_rec = _save_event_audit(
                        sqlite_path,
                        fund_code=fc,
                        event_key=ev_key,
                        art_id=art_id,
                        event_date=ev_date_str,
                        title=title,
                        raw_event=raw_ev,
                        verdict=verdict,
                    )
                    cached_map[(fc, ev_key)] = audit_rec
                    new_audits += 1
                else:
                    failed += 1
            except PipelineCancelled:
                raise
            except Exception as exc:
                failed += 1
                logger.warning("Semantic announcement audit failed for %s (%s): %s", fc, ev_key, exc)

        # Merge rule event + semantic verdict (fail-closed for rule-matched events)
        if audit_rec is None:
            if raw_ev in {"CAP_LIMIT", "SELF_BUY", "FUND_RISK"}:
                out_key = (fc, ev_date_str, raw_ev)
                if out_key not in seen_out:
                    seen_out.add(out_key)
                    final_rows.append({"fund_code": fc, "date": ev_date_str, "event": raw_ev, "title": title})
            continue

        aud_ev = str(audit_rec.get("audited_event") or "NONE")
        is_conf = bool(audit_rec.get("is_confirmed"))
        conf_score = float(audit_rec.get("confidence") or 0.0)
        reason_zh = str(audit_rec.get("reason_zh") or "").strip()

        if aud_ev == "NONE" and conf_score >= 0.75:
            if raw_ev in {"CAP_LIMIT", "SELF_BUY"}:
                cleared += 1
            continue

        if aud_ev in {"CAP_LIMIT", "SELF_BUY", "FUND_RISK"} and is_conf and conf_score >= 0.70:
            out_key = (fc, ev_date_str, aud_ev)
            if out_key not in seen_out:
                seen_out.add(out_key)
                enriched_title = f"{title}（AI核验：{reason_zh}）" if reason_zh else title
                final_rows.append({"fund_code": fc, "date": ev_date_str, "event": aud_ev, "title": enriched_title})
                if aud_ev == "FUND_RISK" or raw_ev == "REVIEW_CANDIDATE":
                    added_risk += 1
            continue

        # Low-confidence ambiguous verdict: keep rule-matched CAP_LIMIT/SELF_BUY conservatively, drop unconfirmed candidates
        if raw_ev in {"CAP_LIMIT", "SELF_BUY"}:
            out_key = (fc, ev_date_str, raw_ev)
            if out_key not in seen_out:
                seen_out.add(out_key)
                final_rows.append({"fund_code": fc, "date": ev_date_str, "event": raw_ev, "title": title})

    out_df = pd.DataFrame(final_rows) if final_rows else pd.DataFrame(columns=["fund_code", "date", "event", "title"])
    out_df.attrs.update(orig_attrs)
    return out_df, {
        "skipped": False,
        "attempted": attempted,
        "audited": new_audits,
        "cached": cache_hits,
        "cleared": cleared,
        "added_risk": added_risk,
        "failed": failed,
    }
