"""Layer 3 (Stage-1 Only): Strict Schema-Bound LLM Quarterly Report Auditor with Citation-Span Guardrail."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator
import requests

from src.config import LLM_API_KEY, LLM_BASE_URL, LLM_FAST_MODEL, SQLITE_PATH
from src.db.sqlite_client import get_sqlite_connection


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
            raise ValueError("evidence_quotes must contain at least one verbatim quote (>=8 chars) to prevent hallucination.")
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


def audit_report_text_with_llm(
    fund_code: str,
    report_period: str,
    report_excerpt: str,
    api_key: str = LLM_API_KEY,
    base_url: str = LLM_BASE_URL,
    model: str = LLM_FAST_MODEL,
) -> QuarterlyReportAuditSchema | None:
    """Call OpenAI-compatible LLM strictly for Stage-1 JSON extraction; returns None if API key unset or invalid."""
    if not api_key or not report_excerpt.strip():
        return None

    system_prompt = (
        "你是公募基金定期报告风控审计员。请严格根据提供的报告原文抽取结构化 JSON，"
        "不得编造原文中不存在的数字或句子。evidence_quotes 必须逐字摘录原文句子。"
        "仅返回合法 JSON，字段包含: fund_code, report_period, pos_tone_score(0-1), "
        "profitable_investor_ratio(0-1或null), stock_turnover_pct(数值或null), "
        "style_drift_risk(LOW/MEDIUM/HIGH), manager_change_risk(bool), "
        "veto_recommended(bool), summary_zh, evidence_quotes(非空字符串数组)。"
    )
    user_prompt = f"基金代码: {fund_code}\n报告期: {report_period}\n报告节选:\n{report_excerpt[:6000]}"

    try:
        resp = requests.post(
            f"{base_url.rstrip('/')}/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=25,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        parsed["fund_code"] = fund_code
        parsed["report_period"] = report_period
        return QuarterlyReportAuditSchema.model_validate(parsed)
    except Exception:
        return None
