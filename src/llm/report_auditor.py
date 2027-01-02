"""Layer 3 (Stage-1 Only): Strict Schema-Bound LLM Quarterly Report Auditor with Citation-Span Guardrail."""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import re
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field, field_validator

from src.config import LLM_MAX_DAILY_REPORT_AUDITS, SQLITE_PATH, PipelineCancelled
from src.data.calendar import today_shanghai
from src.data.report_fetcher import fetch_document_text, fetch_jjgg_periodic_reports
from src.db.sqlite_client import get_sqlite_connection, init_sqlite
from src.llm.client import chat_completion_json, get_llm_config

logger = logging.getLogger(__name__)


_QUOTE_PUNCT_RE = re.compile(r"[\s\"'“”‘’「」『』《》〈〉【】()（）\[\]·•…—\-_,，.。;；:：!！?？、/\\]+")
_ELLIPSIS_SPLIT_RE = re.compile(r"(?:\.{2,}|…+|……)")


def _normalize_quote_text(s: str) -> str:
    return _QUOTE_PUNCT_RE.sub("", str(s or "")).lower()


def _quote_exists_in_haystack(quote: str, norm_haystack: str) -> bool:
    """Verify verbatim quote against source excerpt; tolerates punctuation differences and middle ellipses."""
    norm_q = _normalize_quote_text(quote)
    if len(norm_q) < 6:
        return False
    if norm_q in norm_haystack:
        return True
    parts = [_normalize_quote_text(p) for p in _ELLIPSIS_SPLIT_RE.split(str(quote or ""))]
    parts = [p for p in parts if len(p) >= 6]
    if len(parts) >= 2 and all(p in norm_haystack for p in parts):
        return True
    return False


def _coerce_llm_report_payload(parsed: dict[str, Any], fund_code: str, report_period: str) -> dict[str, Any]:
    """Normalize common OpenAI-compatible LLM output quirks without inventing any data."""
    out = dict(parsed)
    out["fund_code"] = str(fund_code)
    out["report_period"] = str(report_period)[:16]

    def _to_float(val: Any) -> float | None:
        if val is None or isinstance(val, bool):
            return None
        if isinstance(val, (int, float)):
            return float(val)
        s = str(val).strip().replace("%", "").replace(",", "")
        if not s or s.lower() in {"null", "none", "n/a", "na", "未知", "无", "-"}:
            return None
        try:
            return float(s)
        except ValueError:
            return None

    def _to_bool(val: Any) -> bool:
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            return bool(val)
        s = str(val or "").strip().lower()
        return s in {"true", "1", "yes", "是", "有"}

    tone = _to_float(out.get("pos_tone_score"))
    if tone is not None:
        if 1.0 < tone <= 100.0:
            tone = tone / 100.0
        out["pos_tone_score"] = max(0.0, min(1.0, tone))
    else:
        out["pos_tone_score"] = 0.5

    pir = _to_float(out.get("profitable_investor_ratio"))
    if pir is not None:
        if 1.0 < pir <= 100.0:
            pir = pir / 100.0
        out["profitable_investor_ratio"] = pir if (0.0 <= pir <= 1.0) else None
    else:
        out["profitable_investor_ratio"] = None

    turn = _to_float(out.get("stock_turnover_pct"))
    out["stock_turnover_pct"] = turn if (turn is not None and turn >= 0.0) else None

    drift_raw = str(out.get("style_drift_risk") or "LOW").strip().upper()
    drift_map = {
        "LOW": "LOW", "低": "LOW", "无": "LOW", "NONE": "LOW",
        "MEDIUM": "MEDIUM", "MID": "MEDIUM", "中": "MEDIUM", "中等": "MEDIUM",
        "HIGH": "HIGH", "高": "HIGH", "严重": "HIGH",
    }
    out["style_drift_risk"] = drift_map.get(drift_raw, "LOW")
    out["manager_change_risk"] = _to_bool(out.get("manager_change_risk"))
    out["veto_recommended"] = _to_bool(out.get("veto_recommended"))

    summary = str(out.get("summary_zh") or "").strip()
    if len(summary) > 300:
        summary = summary[:297].rstrip() + "…"
    out["summary_zh"] = summary

    quotes = out.get("evidence_quotes")
    if isinstance(quotes, str):
        out["evidence_quotes"] = [quotes.strip()] if quotes.strip() else []
    elif isinstance(quotes, list):
        out["evidence_quotes"] = [str(q).strip() for q in quotes if q is not None and str(q).strip()]
    return out


class QuarterlyReportAuditSchema(BaseModel):
    """Strict Stage-1 qualitative extraction schema; LLM is NEVER allowed to score historical NAVs."""

    fund_code: str
    report_period: str = Field(..., min_length=4, max_length=16)
    pos_tone_score: float = Field(..., ge=0.0, le=1.0)
    profitable_investor_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    stock_turnover_pct: float | None = Field(default=None, ge=0.0)
    style_drift_risk: Literal["LOW", "MEDIUM", "HIGH"]
    manager_change_risk: bool = False
    veto_recommended: bool = False
    summary_zh: str = Field(..., min_length=5, max_length=300)
    evidence_quotes: list[str] = Field(..., min_length=1)

    @field_validator("evidence_quotes")
    @classmethod
    def quotes_must_be_non_empty(cls, v: list[str]) -> list[str]:
        cleaned = [q.strip() for q in v if q and len(q.strip()) >= 8]
        if not cleaned:
            raise ValueError(
                "evidence_quotes must contain at least one verbatim quote (>=8 chars) to prevent hallucination."
            )
        return cleaned

    def triggers_hard_veto(self) -> bool:
        return bool(self.veto_recommended or self.manager_change_risk or self.style_drift_risk == "HIGH")


def save_llm_report_audit(audit: QuarterlyReportAuditSchema, db_path: Path | str = SQLITE_PATH) -> None:
    now = datetime.now(timezone.utc).isoformat()
    con = get_sqlite_connection(db_path)
    try:
        con.execute(
            """
            INSERT INTO llm_report_audits (
                fund_code, report_period, pos_tone_score, profitable_investor_ratio,
                stock_turnover_pct, style_drift_risk, manager_change_risk,
                veto_recommended, summary_zh, evidence_quotes_json, audited_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(fund_code, report_period) DO UPDATE SET
                pos_tone_score=excluded.pos_tone_score,
                profitable_investor_ratio=excluded.profitable_investor_ratio,
                stock_turnover_pct=excluded.stock_turnover_pct,
                style_drift_risk=excluded.style_drift_risk,
                manager_change_risk=excluded.manager_change_risk,
                veto_recommended=excluded.veto_recommended,
                summary_zh=excluded.summary_zh,
                evidence_quotes_json=excluded.evidence_quotes_json,
                audited_at=excluded.audited_at
            """,
            (
                audit.fund_code,
                audit.report_period,
                audit.pos_tone_score,
                audit.profitable_investor_ratio,
                audit.stock_turnover_pct,
                audit.style_drift_risk,
                int(audit.manager_change_risk),
                int(audit.veto_recommended),
                audit.summary_zh,
                json.dumps(audit.evidence_quotes, ensure_ascii=False),
                now,
            ),
        )
        con.commit()
    finally:
        con.close()


def load_latest_llm_audits(db_path: Path | str = SQLITE_PATH) -> tuple[dict[str, str], dict[str, dict]]:
    """Return (llm_veto_map, latest_audit_by_fund) from SQLite."""
    con = get_sqlite_connection(db_path)
    try:
        rows = con.execute(
            """
            SELECT a.* FROM llm_report_audits a
            INNER JOIN (
                SELECT fund_code, MAX(audited_at) AS max_at
                FROM llm_report_audits GROUP BY fund_code
            ) latest ON a.fund_code = latest.fund_code AND a.audited_at = latest.max_at
            """
        ).fetchall()
    finally:
        con.close()

    veto_map: dict[str, str] = {}
    audit_map: dict[str, dict] = {}
    for r in rows:
        d = dict(r)
        try:
            d["evidence_quotes"] = json.loads(d.get("evidence_quotes_json") or "[]")
        except Exception:
            d["evidence_quotes"] = []
        fc = d["fund_code"]
        audit_map[fc] = d
        if d.get("veto_recommended") or d.get("manager_change_risk") or d.get("style_drift_risk") == "HIGH":
            reasons = []
            if d.get("style_drift_risk") == "HIGH":
                reasons.append("高风格漂移")
            if d.get("manager_change_risk"):
                reasons.append("基金经理变更风险")
            if d.get("veto_recommended"):
                reasons.append("审计建议否决")
            veto_map[fc] = f"{d.get('report_period', '')}: {'/'.join(reasons)} ({d.get('summary_zh', '')})"
    return veto_map, audit_map


def _load_existing_audit_keys(db_path: Path | str = SQLITE_PATH) -> set[tuple[str, str]]:
    con = get_sqlite_connection(db_path)
    try:
        rows = con.execute("SELECT fund_code, report_period FROM llm_report_audits").fetchall()
    finally:
        con.close()
    return {(str(r["fund_code"]), str(r["report_period"])) for r in rows}


def audit_report_text_with_llm(
    fund_code: str,
    report_period: str,
    report_excerpt: str,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    sqlite_path: Path | str | None = None,
    max_retries: int = 1,
    diag_out: dict[str, str] | None = None,
) -> QuarterlyReportAuditSchema | None:
    """Call OpenAI-compatible LLM strictly for Stage-1 JSON extraction; returns None if API key unset or invalid."""
    conf = get_llm_config(api_key=api_key, base_url=base_url, sqlite_path=sqlite_path)
    if not conf.api_key or not report_excerpt.strip():
        if diag_out is not None:
            diag_out["reason"] = "llm_not_configured_or_empty_excerpt"
        return None

    system_prompt = (
        "你是公募基金定期报告风控审计员。请严格根据提供的报告原文抽取结构化 JSON，"
        "不得编造原文中不存在的数字或句子，绝不预测未来净值也不给仓位建议。"
        "evidence_quotes 必须逐字复制原文中的连续句子（每条至少 8 个字符，禁止改写、禁止加省略号）。"
        "判断要点：是否发生风格大幅漂移（style_drift_risk=HIGH）、基金经理离任/变更（manager_change_risk=true）、"
        "清盘预警/连续低于5000万元/单一持有人占比过高等重大风险（veto_recommended=true）。"
        "仅返回合法 JSON，字段包含: fund_code, report_period, pos_tone_score(0-1小数), "
        "profitable_investor_ratio(0-1小数或null), stock_turnover_pct(数值或null), "
        "style_drift_risk(LOW/MEDIUM/HIGH), manager_change_risk(bool), "
        "veto_recommended(bool), summary_zh(180字以内简洁中文摘要), evidence_quotes(非空字符串数组)。"
    )
    excerpt_clip = report_excerpt[:6000]
    user_prompt = f"基金代码: {fund_code}\n报告期: {report_period}\n报告节选:\n{excerpt_clip}"
    haystack = _normalize_quote_text(excerpt_clip)
    last_reason = "llm_empty_or_http_error"

    for attempt in range(max(0, int(max_retries)) + 1):
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if attempt > 0:
            msgs.append(
                {
                    "role": "user",
                    "content": "注意：你上一次返回的 JSON 校验失败或 evidence_quotes 未能在报告节选中逐字找到。请重新返回合法 JSON，并确保 evidence_quotes 至少包含 1 条从上方报告节选中一字不差复制的连续原句（不少于 8 字）。",
                }
            )
        parsed = chat_completion_json(
            messages=msgs,
            model=model or conf.fast_model,
            temperature=0.0,
            timeout=conf.timeout_sec,
            api_key=conf.api_key,
            base_url=conf.base_url,
        )
        if not parsed:
            last_reason = "llm_request_or_json_parse_failed"
            continue
        try:
            coerced = _coerce_llm_report_payload(parsed, fund_code=fund_code, report_period=report_period)
            audit = QuarterlyReportAuditSchema.model_validate(coerced)
        except Exception as exc:
            last_reason = f"schema_validation_failed:{exc}"
            logger.warning("Quarterly report audit schema validation failed for %s: %s", fund_code, exc)
            continue

        verified_quotes = [q for q in audit.evidence_quotes if _quote_exists_in_haystack(q, haystack)]
        if verified_quotes:
            if len(verified_quotes) != len(audit.evidence_quotes):
                audit = audit.model_copy(update={"evidence_quotes": verified_quotes})
            if diag_out is not None:
                diag_out["reason"] = "ok"
            return audit
        last_reason = f"quote_not_found:{audit.evidence_quotes[0][:30]}"
        logger.warning(
            "Quarterly report audit quote not found in source for %s (attempt %d): %s",
            fund_code,
            attempt + 1,
            audit.evidence_quotes[0][:40],
        )
    if diag_out is not None:
        diag_out["reason"] = last_reason
    return None


def sync_quarterly_report_audits(
    fund_codes: list[str],
    *,
    as_of_date: date | None = None,
    sqlite_path: Path | str = SQLITE_PATH,
    max_new_audits: int = LLM_MAX_DAILY_REPORT_AUDITS,
    lookback_days: int = 160,
    report_list_fetcher: Callable[..., list[dict[str, Any]]] | None = None,
    document_text_fetcher: Callable[..., str] | None = None,
    llm_auditor: Callable[..., QuarterlyReportAuditSchema | None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """
    Incrementally fetch and audit the latest causal periodic report for prioritized funds.
    - Strictly point-in-time: only audits reports published strictly before `as_of_date`.
    - Cached by `(fund_code, report_period)` in SQLite: zero duplicate LLM calls.
    - Single fund failure never interrupts the batch.
    """
    init_sqlite(sqlite_path)
    if llm_auditor is None and not get_llm_config(sqlite_path=sqlite_path).configured:
        return {
            "skipped": True,
            "reason": "llm_not_configured",
            "audited": 0,
            "skipped_cached": 0,
            "skipped_no_report": 0,
            "failed": 0,
            "vetoed": 0,
        }

    ref_dt = as_of_date or today_shanghai()
    since_dt = ref_dt - timedelta(days=lookback_days)
    existing_keys = _load_existing_audit_keys(sqlite_path)
    list_fn = report_list_fetcher or fetch_jjgg_periodic_reports
    text_fn = document_text_fetcher or fetch_document_text
    audit_fn = (
        llm_auditor
        if llm_auditor is not None
        else (lambda fc, period, excerpt: audit_report_text_with_llm(fc, period, excerpt, sqlite_path=sqlite_path))
    )

    attempted = 0
    audited = 0
    skipped_cached = 0
    skipped_no_report = 0
    failed = 0
    vetoed = 0
    attempted_codes: list[str] = []
    no_report_codes: list[str] = []
    failed_codes: list[str] = []
    failure_reasons: dict[str, str] = {}
    seen_codes: set[str] = set()

    for raw_code in fund_codes:
        if cancel_check is not None:
            cancel_check()
        fc = str(raw_code).strip()
        if not fc or fc in seen_codes:
            continue
        seen_codes.add(fc)
        if max_new_audits > 0 and attempted >= max_new_audits:
            break

        try:
            reports = list_fn(fc, since_date=since_dt, before_date=ref_dt)
            if not reports:
                skipped_no_report += 1
                no_report_codes.append(fc)
                failure_reasons[fc] = "no_periodic_report_in_window"
                continue
            latest = reports[0]
            period = str(latest["report_period"])
            if (fc, period) in existing_keys:
                skipped_cached += 1
                continue

            excerpt = text_fn(
                latest["art_id"],
                pdf_url=latest.get("pdf_url"),
                fund_code=fc,
                report_period=period,
                is_periodic_report=True,
                max_chars=6000,
            )
            if not excerpt or len(excerpt.strip()) < 80:
                skipped_no_report += 1
                no_report_codes.append(fc)
                failure_reasons[fc] = "report_text_extraction_empty"
                continue

            attempted += 1
            attempted_codes.append(fc)
            diag: dict[str, str] = {}
            if llm_auditor is not None:
                result = audit_fn(fc, period, excerpt)
            else:
                result = audit_report_text_with_llm(fc, period, excerpt, sqlite_path=sqlite_path, diag_out=diag)
            if result is None:
                failed += 1
                failed_codes.append(fc)
                failure_reasons[fc] = diag.get("reason") or "llm_audit_returned_none"
                continue

            save_llm_report_audit(result, db_path=sqlite_path)
            existing_keys.add((fc, period))
            audited += 1
            if result.triggers_hard_veto():
                vetoed += 1
        except PipelineCancelled:
            raise
        except Exception as exc:
            failed += 1
            failed_codes.append(fc)
            failure_reasons[fc] = f"exception:{exc}"
            logger.warning("Periodic report audit failed for %s: %s", fc, exc)

    if failed_codes:
        sample_errs = ", ".join(f"{c}({failure_reasons.get(c, 'unknown')})" for c in failed_codes[:5])
        print(f"[REPORT_AUDIT][WARN] audited={audited}, cached={skipped_cached}, no_report={skipped_no_report}, failed={failed}: {sample_errs}")
    return {
        "skipped": False,
        "attempted": attempted,
        "audited": audited,
        "skipped_cached": skipped_cached,
        "skipped_no_report": skipped_no_report,
        "failed": failed,
        "vetoed": vetoed,
        "attempted_codes": attempted_codes,
        "no_report_codes": no_report_codes,
        "failed_codes": failed_codes,
        "failure_reasons": failure_reasons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Incremental Stage-1 LLM periodic report auditor")
    parser.add_argument("--codes", type=str, default="", help="Comma-separated fund codes (default: ACTIVE tracked + top eligible)")
    parser.add_argument("--max-new", type=int, default=LLM_MAX_DAILY_REPORT_AUDITS, help="Max new LLM calls in this run")
    parser.add_argument("--lookback-days", type=int, default=160, help="Report publish date lookback days")
    args = parser.parse_args()

    init_sqlite(SQLITE_PATH)
    if args.codes.strip():
        codes = [c.strip() for c in args.codes.split(",") if c.strip()]
    else:
        con = get_sqlite_connection(SQLITE_PATH)
        try:
            active = [str(r["fund_code"]) for r in con.execute("SELECT fund_code FROM tracked_funds WHERE status = 'ACTIVE'").fetchall()]
            recent = [
                str(r["fund_code"])
                for r in con.execute(
                    "SELECT DISTINCT fund_code FROM daily_recommendations ORDER BY trade_date DESC LIMIT 30"
                ).fetchall()
            ]
        finally:
            con.close()
        codes = list(dict.fromkeys(active + recent))

    res = sync_quarterly_report_audits(codes, max_new_audits=args.max_new, lookback_days=args.lookback_days)
    print(f"[REPORT_AUDITOR] {res}")


if __name__ == "__main__":
    main()
