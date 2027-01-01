"""Tests for OpenAI-compatible LLM client, periodic report audit, announcement semantic review, and daily briefing."""
from __future__ import annotations

from datetime import date, timedelta
import json
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.data import direct_fetcher as df_mod
from src.data.report_fetcher import (
    extract_pdf_text,
    extract_report_key_sections,
    is_periodic_report_title,
    parse_report_period,
)
from src.db.sqlite_client import init_sqlite
from src.llm import client as llm_client
from src.llm.daily_briefing import generate_and_save_daily_briefing, load_daily_briefing
from src.llm.event_auditor import AnnouncementAuditSchema, review_events_with_llm
from src.llm.report_auditor import QuarterlyReportAuditSchema, load_latest_llm_audits, sync_quarterly_report_audits
from src.notify.dispatch import build_daily_card
from src.pipeline.daily_run import run_daily_engine
from src.quant.thermometer import ThermometerSnapshot
from src.quant.veto_and_alerts import build_active_risk_event_map, evaluate_tracked_fund_alerts, select_top3_with_vetos
from src.web.app import create_app
from tests.test_v2_end_to_end import _seed_synthetic_test_dbs


# ---------- 1. OpenAI-compatible client ----------
def test_openai_compatible_url_normalization_and_env_precedence(monkeypatch):
    assert llm_client.build_chat_completions_url("https://api.deepseek.com") == "https://api.deepseek.com/v1/chat/completions"
    assert llm_client.build_chat_completions_url("https://api.openai.com/v1") == "https://api.openai.com/v1/chat/completions"
    assert llm_client.build_chat_completions_url("https://api.openai.com/v1/") == "https://api.openai.com/v1/chat/completions"
    assert (
        llm_client.build_chat_completions_url("https://dashscope.aliyuncs.com/compatible-mode/v1")
        == "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    )
    assert (
        llm_client.build_chat_completions_url("https://open.bigmodel.cn/api/paas/v4")
        == "https://open.bigmodel.cn/api/paas/v4/chat/completions"
    )
    assert (
        llm_client.build_chat_completions_url("https://generativelanguage.googleapis.com/v1beta/openai")
        == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    )
    assert (
        llm_client.build_chat_completions_url("https://custom.proxy/v1/chat/completions")
        == "https://custom.proxy/v1/chat/completions"
    )

    for k in ("LLM_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "LLM_BASE_URL", "OPENAI_BASE_URL", "LLM_FAST_MODEL", "LLM_MODEL", "OPENAI_MODEL", "LLM_REASONING_MODEL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")
    conf = llm_client.get_llm_config()
    assert conf.configured is True
    assert conf.api_key == "sk-openai-test"
    assert conf.base_url == "https://api.openai.com/v1"
    assert conf.fast_model == "gpt-4o-mini"
    assert conf.reasoning_model == "gpt-4o-mini"

    # LLM_API_KEY overrides OPENAI_API_KEY
    monkeypatch.setenv("LLM_API_KEY", "sk-generic-override")
    assert llm_client.get_llm_config().api_key == "sk-generic-override"


def test_extract_json_strips_think_and_fences_and_retries_400(monkeypatch):
    raw = "<think>reasoning step</think>\n```json\n{\"ok\": true, \"score\": 0.9}\n```"
    assert llm_client.extract_json_object(raw) == {"ok": True, "score": 0.9}

    calls: list[dict[str, Any]] = []

    class FakeResp:
        def __init__(self, status_code: int, payload: dict[str, Any]):
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self):
            return self._payload

    def fake_post(endpoint, api_key, body, timeout):
        calls.append(dict(body))
        if "response_format" in body:
            return FakeResp(400, {"error": "response_format unsupported"})
        return FakeResp(200, {"choices": [{"message": {"content": "{\"verdict\": \"OK\"}"}}]})

    monkeypatch.setattr(llm_client, "_post_chat_completions", fake_post)
    out = llm_client.chat_completion_json(
        [{"role": "user", "content": "hi"}],
        api_key="sk-test",
        base_url="https://api.openai.com/v1",
        model="custom-model",
    )
    assert out == {"verdict": "OK"}
    assert len(calls) == 2
    assert "response_format" in calls[0]
    assert "response_format" not in calls[1] and "temperature" not in calls[1]


# ---------- 2. Periodic report fetcher & incremental audit ----------
def test_report_title_period_parsing_and_pdf_extraction():
    assert is_periodic_report_title("易方达蓝筹精选混合型证券投资基金2026年第3季度报告") is True
    assert is_periodic_report_title("易方达蓝筹精选混合型证券投资基金2026年第3季度报告提示性公告") is False
    assert parse_report_period("某某基金2026年第3季度报告") == "2026Q3"
    assert parse_report_period("某某基金2026年中期报告") == "2026H1"
    assert parse_report_period("某某基金2025年年度报告") == "2025A"

    big_text = ("无关法律条款" * 500) + "\n管理人报告：本报告期内基金的投资策略保持稳健。\n" + ("财务附注" * 500)
    excerpt = extract_report_key_sections(big_text, max_chars=400)
    assert "管理人报告" in excerpt and len(excerpt) <= 400

    # Minimal valid PDF containing literal text "AlphaFundReport2026Q3"
    minimal_pdf = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        b"4 0 obj << /Length 55 >> stream\nBT /F1 12 Tf 10 100 Td (AlphaFundReport2026Q3) Tj ET\nendstream endobj\n"
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
        b"xref\n0 6\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n0000000241 00000 n \n0000000346 00000 n \n"
        b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n416\n%%EOF"
    )
    extracted = extract_pdf_text(minimal_pdf)
    assert "AlphaFundReport2026Q3" in extracted


def test_sync_quarterly_report_audits_caches_and_isolates_failures(tmp_path):
    sql_p = tmp_path / "state.sqlite"
    init_sqlite(sql_p)
    llm_calls: list[str] = []

    def fake_list(fc, since_date=None, before_date=None):
        if fc == "000002":
            raise RuntimeError("transient network error")
        return [
            {
                "fund_code": fc,
                "art_id": f"ART_{fc}",
                "title": "测试基金2026年第3季度报告",
                "publish_date": "2026-10-25",
                "report_period": "2026Q3",
                "pdf_url": f"https://pdf.dfcfw.com/pdf/H2_ART_{fc}_1.pdf",
            }
        ]

    def fake_text(art_id, **_):
        return "管理人报告：本报告期内基金经理保持原有价值投资框架，未发生风格漂移，运作平稳，前十重仓变化较小。" * 2

    def fake_audit(fc, period, excerpt):
        llm_calls.append(fc)
        return QuarterlyReportAuditSchema(
            fund_code=fc,
            report_period=period,
            pos_tone_score=0.72,
            style_drift_risk="HIGH" if fc == "000003" else "LOW",
            veto_recommended=(fc == "000003"),
            summary_zh="测试季报审计结论摘要。",
            evidence_quotes=["本报告期内基金经理保持原有价值投资框架"],
        )

    res1 = sync_quarterly_report_audits(
        ["000001", "000002", "000003"],
        as_of_date=date(2026, 11, 1),
        sqlite_path=sql_p,
        report_list_fetcher=fake_list,
        document_text_fetcher=fake_text,
        llm_auditor=fake_audit,
    )
    assert res1["audited"] == 2 and res1["failed"] == 1 and res1["vetoed"] == 1
    assert llm_calls == ["000001", "000003"]

    # Second run must hit SQLite cache and invoke LLM 0 times for already-audited funds
    res2 = sync_quarterly_report_audits(
        ["000001", "000003"],
        as_of_date=date(2026, 11, 2),
        sqlite_path=sql_p,
        report_list_fetcher=fake_list,
        document_text_fetcher=fake_text,
        llm_auditor=fake_audit,
    )
    assert res2["audited"] == 0 and res2["skipped_cached"] == 2
    assert len(llm_calls) == 2

    veto_map, audit_map = load_latest_llm_audits(sql_p)
    assert "000003" in veto_map and "000001" not in veto_map and "000001" in audit_map


# ---------- 3. Announcement semantic second-review & FUND_RISK vetos/alerts ----------
def test_announcement_semantic_review_clears_fp_adds_risk_and_caches(tmp_path):
    assert df_mod.is_ambiguous_or_risk_announcement_title("关于基金经理变更的公告") is True
    assert df_mod.is_ambiguous_or_risk_announcement_title("关于基金资产净值连续低于5000万元的提示性公告") is True
    assert df_mod.is_ambiguous_or_risk_announcement_title("关于恢复大额申购业务的公告") is False

    sql_p = tmp_path / "state.sqlite"
    init_sqlite(sql_p)
    as_of = date(2026, 11, 10)
    raw_df = pd.DataFrame(
        [
            # Rule matched CAP_LIMIT, but body says cap was RAISED from 10w to 500w -> LLM clears FP
            {"fund_code": "000001", "date": "2026-11-05", "event": "CAP_LIMIT", "title": "关于调整大额申购限额的公告", "art_id": "A1"},
            # Candidate risk notice -> LLM confirms FUND_RISK (manager departure)
            {"fund_code": "000002", "date": "2026-11-06", "event": "REVIEW_CANDIDATE", "title": "关于基金经理变更的公告", "art_id": "A2"},
            # Same-day event -> must be ignored (strict T+1 causality)
            {"fund_code": "000003", "date": "2026-11-10", "event": "REVIEW_CANDIDATE", "title": "关于基金经理离任公告", "art_id": "A3"},
            # LLM fails on rule-matched CAP_LIMIT -> fail-closed keeps original rule event
            {"fund_code": "000004", "date": "2026-11-04", "event": "CAP_LIMIT", "title": "关于暂停大额申购公告", "art_id": "A4"},
        ]
    )
    raw_df.attrs["failed_codes"] = ["000099"]

    audit_calls: list[str] = []

    def fake_auditor(fc, ev_date, title, body):
        audit_calls.append(fc)
        if fc == "000001":
            return AnnouncementAuditSchema(
                event_type="NONE",
                is_confirmed=True,
                confidence=0.92,
                reason_zh="本次调整系将单日限额由10万元放宽至500万元，非收紧限购。",
                evidence_quote="将大额申购限额由10万元调整为500万元",
            )
        if fc == "000002":
            return AnnouncementAuditSchema(
                event_type="FUND_RISK",
                is_confirmed=True,
                confidence=0.95,
                reason_zh="原核心基金经理因个人原因离任。",
                evidence_quote="解聘原基金经理并办理离任手续",
            )
        return None  # simulate LLM error on 000004

    reviewed, stats = review_events_with_llm(
        raw_df,
        as_of_date=as_of,
        sqlite_path=sql_p,
        text_fetcher=lambda art_id, **_: f"正文内容 {art_id}",
        llm_auditor=fake_auditor,
    )
    assert reviewed.attrs["failed_codes"] == ["000099"]
    assert stats["cleared"] == 1 and stats["added_risk"] == 1 and stats["failed"] == 1
    ev_pairs = {(r["fund_code"], r["event"]) for _, r in reviewed.iterrows()}
    assert ("000001", "CAP_LIMIT") not in ev_pairs
    assert ("000002", "FUND_RISK") in ev_pairs
    assert ("000003", "FUND_RISK") not in ev_pairs  # causal check
    assert ("000004", "CAP_LIMIT") in ev_pairs  # fail-closed preserved

    # Second run hits SQLite cache for 000001 & 000002
    reviewed2, stats2 = review_events_with_llm(
        raw_df[raw_df["fund_code"].isin(["000001", "000002"])],
        as_of_date=as_of,
        sqlite_path=sql_p,
        text_fetcher=lambda art_id, **_: "",
        llm_auditor=fake_auditor,
    )
    assert stats2["cached"] == 2 and stats2["audited"] == 0
    assert len(audit_calls) == 3  # no extra LLM calls

    # Verify FUND_RISK vetos candidate & emits RED alert on tracked fund
    risk_map = build_active_risk_event_map(reviewed2, as_of)
    assert "000002" in risk_map
    therm = ThermometerSnapshot("2026-11-10", "OFFENSIVE", 0.65, 0.01, 1.1, [])
    lvl, alerts = evaluate_tracked_fund_alerts(
        {"fund_code": "000002", "fund_name": "测试二号", "first_rec_date": "2026-11-01"},
        as_of,
        {"rank_pct": 0.1, "primary_sector": "BANK"},
        therm,
        {},
        {},
        set(),
        fund_risk_map=risk_map,
    )
    assert lvl == "RED"
    assert any(a["alert_code"] == "ALERT_EVENT_RISK" for a in alerts)


# ---------- 4. End-to-end daily_run + daily briefing + Web/Webhook ----------
def test_end_to_end_with_llm_hooks_briefing_and_system_endpoints(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_WEB_SETUP", "1")
    monkeypatch.setenv("LLM_API_KEY", "sk-compat-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("LLM_FAST_MODEL", "gpt-4o-mini")

    duck_p, sql_p, dates = _seed_synthetic_test_dbs(tmp_path)
    last_dt = dates[-1]

    # Mock LLM JSON response for daily briefing
    monkeypatch.setattr(
        "src.llm.daily_briefing.chat_completion_json",
        lambda *args, **kwargs: {
            "headline": f"{last_dt}｜稳健选基与风控简报",
            "summary_md": "今日市场温度平稳，已完成排雷筛选并产出 Top-3 主动权益候选，暂无新增重大风险。",
        },
    )

    events_df = pd.DataFrame(
        [
            {"fund_code": "000002", "date": str(last_dt - timedelta(days=3)), "event": "FUND_RISK", "title": "基金经理离任公告"},
        ]
    )

    res = run_daily_engine(
        duckdb_path=duck_p,
        sqlite_path=sql_p,
        events_df=events_df,
        top_k=3,
        briefing_use_llm=True,
    )
    assert "000002" not in [r["fund_code"] for r in res["recommendations"]]
    assert res["daily_briefing"]["used_llm"] is True
    assert res["daily_briefing"]["model_name"] == "gpt-4o-mini"

    # Webhook card includes the generated AI briefing
    _, card_md = build_daily_card(res)
    assert "AI 简报" in card_md and "稳健" not in card_md or "今日市场温度平稳" in card_md
    assert "今日市场温度平稳" in card_md

    # Verify stored briefing & Web UI + Admin /system/test-llm endpoint
    stored = load_daily_briefing(str(last_dt), sqlite_path=sql_p)
    assert stored is not None and stored["used_llm"] is True

    app = create_app(sqlite_path=sql_p, duckdb_path=duck_p)
    client = TestClient(app)
    dash = client.get("/api/v1/dashboard").json()
    assert dash["daily_briefing"]["headline"].startswith(str(last_dt))
    assert "AI 简报" in client.get("/").text
    assert "今日市场温度平稳" in client.get("/").text

    vetos = client.get("/api/v1/vetos").json()
    assert any(v["fund_code"] == "000002" and v["veto_reason"] == "EVENT_LLM_RISK" for v in vetos)

    # Admin auth + integration status + test-llm
    assert client.post("/api/v1/auth/setup", json={"password": "strong-test-pass"}).status_code == 200
    integ = client.get("/api/v1/system/integration-status").json()
    assert integ["llm_configured"] is True
    assert integ["llm_fast_model"] == "gpt-4o-mini"
    assert integ["llm_base_url"] == "https://api.openai.com/v1"
    assert "llm_report_audit_count" in integ and "llm_event_audit_count" in integ

    monkeypatch.setattr("src.web.api.test_llm_connection", lambda **kwargs: (True, "连接成功（模型 gpt-4o-mini）"))
    t_resp = client.post("/api/v1/system/test-llm")
    assert t_resp.status_code == 200 and t_resp.json()["ok"] is True
    assert "OpenAI 兼容 AI" in client.get("/system").text


# ---------- 5. Control Center LLM config card: fetch models & persist ----------
def test_control_center_llm_config_card_fetch_models_and_persist(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_WEB_SETUP", "1")
    for k in (
        "LLM_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "LLM_BASE_URL", "OPENAI_BASE_URL",
        "LLM_FAST_MODEL", "LLM_REASONING_MODEL", "LLM_MODEL", "OPENAI_MODEL",
    ):
        monkeypatch.delenv(k, raising=False)

    sql_p = tmp_path / "state.sqlite"
    duck_p = tmp_path / "market.duckdb"
    init_sqlite(sql_p)
    client = TestClient(create_app(sqlite_path=sql_p, duckdb_path=duck_p))
    assert client.post("/api/v1/system/llm-config", json={"base_url": "https://x.example/v1", "fast_model": "m"}).status_code in (401, 403)
    assert client.post("/api/v1/auth/setup", json={"password": "strong-test-pass"}).status_code == 200

    html = client.get("/system").text
    assert "AI 模型配置" in html and "获取模型列表" in html and "保存配置" in html
    assert 'id="llm-fast-picker"' in html and 'id="llm-reasoning-picker"' in html
    assert 'id="llm-fast-search"' in html and 'id="llm-reasoning-search"' in html
    assert "datalist" not in html

    captured: dict[str, Any] = {}

    class FakeResp:
        status_code = 200

        def json(self):
            return {"data": [{"id": "gpt-4o-mini"}, {"id": "gpt-4o"}, {"id": "gpt-4o-mini"}]}

    def fake_get(url, headers=None, timeout=None):
        captured.update(url=url, headers=headers or {}, timeout=timeout)
        return FakeResp()

    monkeypatch.setattr("src.llm.client.requests.get", fake_get)

    # Fetch model list using typed Base URL + API Key (not yet saved)
    r = client.post(
        "/api/v1/system/llm-models",
        json={"base_url": "https://api.example.com/v1", "api_key": "sk-typed"},
    )
    data = r.json()
    assert r.status_code == 200 and data["ok"] is True
    assert data["models"] == ["gpt-4o", "gpt-4o-mini"]
    assert captured["url"] == "https://api.example.com/v1/models"
    assert captured["headers"]["Authorization"] == "Bearer sk-typed"
    assert captured["timeout"] <= 10

    # Invalid Base URL rejected
    assert client.post(
        "/api/v1/system/llm-config",
        json={"base_url": "ftp://bad", "fast_model": "m"},
    ).status_code == 400

    # Save config, then save again with blank key: key must be preserved
    r = client.post(
        "/api/v1/system/llm-config",
        json={
            "base_url": "https://api.example.com/v1",
            "api_key": "sk-saved",
            "fast_model": "gpt-4o-mini",
            "reasoning_model": "gpt-4o",
        },
    )
    assert r.status_code == 200 and r.json()["ok"] is True
    r = client.post(
        "/api/v1/system/llm-config",
        json={
            "base_url": "https://api.example.com/v1",
            "api_key": "",
            "fast_model": "gpt-4o-mini",
            "reasoning_model": "",
        },
    )
    assert r.status_code == 200

    conf = llm_client.get_llm_config(sqlite_path=sql_p)
    assert conf.api_key == "sk-saved"
    assert conf.base_url == "https://api.example.com/v1"
    assert conf.fast_model == "gpt-4o-mini"
    assert conf.reasoning_model == "gpt-4o-mini"

    integ = client.get("/api/v1/system/integration-status").json()
    assert integ["llm_base_url"] == "https://api.example.com/v1"
    assert integ["llm_fast_model"] == "gpt-4o-mini"
    assert integ["llm_api_key_configured"] is True
    assert integ["llm_saved"] is True

    # Fetching models with blank fields falls back to saved key
    r = client.post("/api/v1/system/llm-models", json={"base_url": "", "api_key": ""})
    assert r.json()["ok"] is True
    assert captured["headers"]["Authorization"] == "Bearer sk-saved"

    # Saved config appears in system logs with LLM category
    logs = client.get("/api/v1/system/logs").json()
    assert any(x["category"] == "LLM" for x in logs)
