"""Regression tests for the pre-launch review fixes (auth, job queue, fail-closed vetos, freshness, notify)."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.data import direct_fetcher as df_mod
from src.db.sqlite_client import init_sqlite
from src.notify.dispatch import build_daily_card
from src.quant.comp3 import compute_comp3_cross_section
from src.quant.veto_and_alerts import build_active_event_maps, select_top3_with_vetos
from src.web import auth as auth_mod
from src.web import jobs
from src.web.app import create_app


# ---------- announcement classification ----------
def test_self_buy_excludes_redemption_and_cap_excludes_resume():
    assert df_mod.is_self_buy_title("关于基金管理人运用固有资金投资本基金的公告")
    assert df_mod.is_self_buy_title("基金经理自购公告")
    assert not df_mod.is_self_buy_title("关于基金管理人运用固有资金赎回本基金的公告")
    assert not df_mod.is_self_buy_title("某某基金季度报告")
    assert df_mod.is_cap_limit_title("关于暂停大额申购业务的公告")
    assert not df_mod.is_cap_limit_title("关于恢复大额申购业务的公告")


def test_jjgg_batch_reports_failed_codes(monkeypatch):
    def fake(code, since=None, status=None, **_):
        if code == "BAD":
            status["failed"] = True
            return []
        return [{"fund_code": code, "date": "2026-01-02", "event": "CAP_LIMIT", "title": "t"}]

    monkeypatch.setattr(df_mod, "fetch_jjgg_events", fake)
    out = df_mod.fetch_jjgg_events_batch(["OK1", "BAD"], since_date=date(2026, 1, 1), max_workers=2)
    assert out.attrs["failed_codes"] == ["BAD"]
    assert list(out["fund_code"]) == ["OK1"]


# ---------- vetos ----------
def _comp3(n=30):
    idx = [f"{i:06d}" for i in range(n)]
    score = np.linspace(2.0, -2.0, n)
    return pd.DataFrame(
        {
            "comp3_score": score,
            "z_fit_etf": score,
            "z_peer_resid": score,
            "z_inv_dda": score,
            "primary_sector": "BANK",
        },
        index=pd.Index(idx, name="fund_code"),
    )


def test_skip_top5_and_unverified_fail_closed():
    c3 = _comp3(30)
    names = {c: c for c in c3.index}
    # top 5% of 30 = 1 fund skipped; 000001 unverified -> vetoed, recs must start at 000002
    recs, vetos = select_top3_with_vetos(c3, names, {}, {}, set(), unverified_codes={"000001"})
    assert [r["fund_code"] for r in recs] == ["000002", "000003", "000004"]
    reasons = {v["fund_code"]: v["veto_reason"] for v in vetos}
    assert reasons["000000"] == "SKIP_TOP5_PCT"
    assert reasons["000001"] == "EVENT_UNVERIFIED"


def test_event_maps_are_strictly_causal():
    today = date(2026, 3, 10)
    ev = pd.DataFrame(
        [
            {"fund_code": "A", "date": "2026-03-10", "event": "CAP_LIMIT", "title": "same day"},
            {"fund_code": "B", "date": "2026-03-09", "event": "CAP_LIMIT", "title": "prev day"},
            {"fund_code": "C", "date": "2025-12-01", "event": "SELF_BUY", "title": "too old"},
        ]
    )
    cap, selfb = build_active_event_maps(ev, today)
    assert "A" not in cap and "B" in cap and "C" not in selfb


# ---------- comp3: no back-fill ----------
def test_comp3_drops_funds_with_leading_gaps():
    rng = np.random.default_rng(1)
    n, window = 260, 242
    idx = pd.bdate_range("2025-01-01", periods=n)
    nav = pd.DataFrame(
        {f"F{i}": np.cumprod(1 + rng.normal(0, 0.01, n)) for i in range(8)},
        index=idx,
    )
    nav.iloc[:100, 0] = np.nan  # gap inside the trailing window for F0
    etf = pd.DataFrame(rng.normal(0, 0.01, (n, 3)), index=idx, columns=["a", "b", "c"])
    out = compute_comp3_cross_section(nav, etf, etf, list(nav.columns), window=window)
    assert "F0" not in out.index and len(out) == 7


# ---------- auth ----------
def _client(tmp_path):
    return TestClient(create_app(sqlite_path=tmp_path / "s.sqlite", duckdb_path=tmp_path / "m.duckdb"))


def test_web_setup_disabled_by_default_and_placeholder_ignored(tmp_path, monkeypatch):
    monkeypatch.delenv("ALLOW_WEB_SETUP", raising=False)
    client = _client(tmp_path)
    assert client.post("/api/v1/auth/setup", json={"password": "strong-test-pass"}).status_code == 403
    assert "管理密码尚未配置" in client.get("/system").text

    monkeypatch.setattr(auth_mod, "ADMIN_PASSWORD", "change-me-strong-password")
    assert auth_mod.is_password_configured(tmp_path / "s.sqlite") is False
    assert client.get("/api/v1/system/integration-status").status_code == 403

    monkeypatch.setattr(auth_mod, "ADMIN_PASSWORD", "a-real-strong-password")
    assert auth_mod.is_password_configured(tmp_path / "s.sqlite") is True
    assert client.post("/api/v1/auth/login", json={"password": "a-real-strong-password"}).status_code == 200
    assert client.get("/api/v1/system/integration-status").status_code == 200


def test_login_rate_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(auth_mod, "ADMIN_PASSWORD", "a-real-strong-password")
    auth_mod.login_limiter.reset()
    client = _client(tmp_path)
    codes = [client.post("/api/v1/auth/login", json={"password": "wrong-pass"}).status_code for _ in range(7)]
    assert codes[:5] == [401] * 5 and codes[5:] == [429, 429]
    # even the right password is locked out during the window
    assert client.post("/api/v1/auth/login", json={"password": "a-real-strong-password"}).status_code == 429
    auth_mod.login_limiter.reset()


# ---------- job queue ----------
def test_job_queue_single_flight_and_execution(tmp_path, monkeypatch):
    sql = tmp_path / "s.sqlite"
    init_sqlite(sql)
    ok, st = jobs.request_sync_job(sql, mode="quick", force=True)
    assert ok and st["status"] == "running" and st["queued"]
    ok2, _ = jobs.request_sync_job(sql, mode="full", force=True)
    assert ok2 is False

    def fake_run(**kwargs):
        print("hello from job")
        return {"trade_date": "2026-01-05", "eligible_count": 3, "veto_count": 1, "alert_count": 0}

    monkeypatch.setattr(df_mod, "run_sync_and_daily", fake_run)
    assert jobs.run_pending_job(tmp_path / "m.duckdb", sql) is True
    final = jobs.get_job_status(sql)
    assert final["status"] == "success" and "2026-01-05" in final["message"]
    assert any("hello from job" in ln for ln in final["logs"])
    assert jobs.run_pending_job(tmp_path / "m.duckdb", sql) is False  # nothing queued any more
    assert jobs.request_sync_job(sql)[0] is True  # new request accepted after completion


def test_job_failure_is_reported(tmp_path, monkeypatch):
    sql = tmp_path / "s.sqlite"
    init_sqlite(sql)
    jobs.request_sync_job(sql)
    monkeypatch.setattr(df_mod, "run_sync_and_daily", lambda **k: (_ for _ in ()).throw(RuntimeError("boom")))
    jobs.run_pending_job(tmp_path / "m.duckdb", sql)
    st = jobs.get_job_status(sql)
    assert st["status"] == "error" and "boom" in st["message"]


# ---------- freshness retry ----------
def test_stale_data_retries_then_skips_and_notifies(tmp_path, monkeypatch):
    sent: list[str] = []
    monkeypatch.setattr("src.notify.dispatch.notify_failure", lambda m: sent.append(m) or True)
    monkeypatch.setattr(df_mod, "sync_real_market_data", lambda **k: {})
    monkeypatch.setattr(df_mod, "latest_fund_nav_date", lambda p: date(2026, 1, 1))
    monkeypatch.setattr(df_mod, "latest_trading_day_on_or_before", lambda d=None, **k: date(2026, 1, 5))
    monkeypatch.setattr(df_mod, "is_a_share_trading_day", lambda d=None, **k: True)
    sleeps: list[float] = []
    res = df_mod.run_sync_and_daily(
        respect_calendar=True,
        require_fresh=True,
        max_retries=3,
        retry_interval_sec=7,
        sleep_fn=sleeps.append,
        duckdb_path=tmp_path / "m.duckdb",
        sqlite_path=tmp_path / "s.sqlite",
    )
    assert res["skipped"] and res["stale"]
    assert sleeps == [7, 7, 7]
    assert len(sent) == 1 and "STALE" in sent[0]


# ---------- notification card ----------
def test_daily_card_contains_top3_and_red_alerts():
    class T:
        regime = "OFFENSIVE"

    res = {
        "trade_date": "2026-01-05",
        "thermometer": T(),
        "recommendations": [{"rank": 1, "role": "PRIMARY", "fund_code": "000001", "fund_name": "甲", "comp3_score": 1.2}],
        "alerts": [
            {"severity": "RED", "fund_code": "000009", "fund_name": "乙", "title": "红灯·限购反转预警", "fee_tier_hint": "x"},
            {"severity": "YELLOW", "fund_code": "000010", "fund_name": "丙", "title": "黄灯"},
        ],
        "event_fetch_failed": 2,
    }
    title, body = build_daily_card(res)
    assert "000001" in body and "红灯预警 1 条" in body and "000010" not in body and "2 只基金公告抓取失败" in body
