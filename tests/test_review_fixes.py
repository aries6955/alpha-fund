"""Regression tests for the pre-launch review fixes (auth, job queue, fail-closed vetos, freshness, notify)."""
from __future__ import annotations

from datetime import date, datetime, timedelta
import json
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.data import direct_fetcher as df_mod
from src.data.calendar import expected_nav_trade_date
from src.db.duckdb_client import get_duckdb_connection, init_duckdb
from src.db.sqlite_client import get_sqlite_connection, init_sqlite
from src.notify.dispatch import build_daily_card
from src.quant.comp3 import compute_comp3_cross_section
from src.quant.veto_and_alerts import build_active_event_maps, build_active_risk_event_map, select_top3_with_vetos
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
            {"fund_code": "D", "date": "2026-03-11", "event": "CAP_LIMIT", "title": "future"},
            {"fund_code": "E", "date": "2026-03-10", "event": "FUND_RISK", "title": "morning risk"},
        ]
    )
    cap, selfb = build_active_event_maps(ev, today)
    assert "A" not in cap and "B" in cap and "C" not in selfb and "D" not in cap
    assert "E" not in build_active_risk_event_map(ev, today)

    # Live pre-market mode (inclusive=True) captures same-morning announcements while still blocking future dates
    cap_live, _ = build_active_event_maps(ev, today, inclusive=True)
    assert "A" in cap_live and "B" in cap_live and "D" not in cap_live
    assert "E" in build_active_risk_event_map(ev, today, inclusive=True)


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


def test_change_password_overrides_env_password(tmp_path, monkeypatch):
    monkeypatch.setattr(auth_mod, "ADMIN_PASSWORD", "a-real-strong-password")
    monkeypatch.setattr(auth_mod, "ADMIN_SESSION_SECRET", "")
    auth_mod.login_limiter.reset()
    client = _client(tmp_path)
    assert client.post("/api/v1/auth/change-password", json={"new_password": "brand-new-strong-pass"}).status_code == 401
    assert client.post("/api/v1/auth/login", json={"password": "a-real-strong-password"}).status_code == 200
    # Current password must be provided and verified
    assert client.post("/api/v1/auth/change-password", json={"new_password": "brand-new-strong-pass"}).status_code == 400
    assert client.post("/api/v1/auth/change-password", json={"current_password": "wrong-pass", "new_password": "brand-new-strong-pass"}).status_code == 400
    assert client.post("/api/v1/auth/change-password", json={"current_password": "a-real-strong-password", "new_password": "a-real-strong-password"}).status_code == 400
    assert client.post("/api/v1/auth/change-password", json={"current_password": "a-real-strong-password", "new_password": "brand-new-strong-pass"}).status_code == 200
    assert auth_mod.get_auth_source(tmp_path / "s.sqlite") == "db"
    # session cookie is reissued so the current device stays logged in
    assert client.get("/api/v1/system/integration-status").status_code == 200
    client.cookies.clear()
    assert client.post("/api/v1/auth/login", json={"password": "a-real-strong-password"}).status_code == 401
    assert client.post("/api/v1/auth/login", json={"password": "brand-new-strong-pass"}).status_code == 200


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


def test_job_stop_cancels_queued_and_running(tmp_path, monkeypatch):
    from src.config import PipelineCancelled

    sql = tmp_path / "s.sqlite"
    init_sqlite(sql)
    ok, st = jobs.request_sync_job(sql, mode="full", force=True)
    assert ok and st["status"] == "running" and st["queued"]
    stopped, st2 = jobs.request_stop_job(sql)
    assert stopped and st2["status"] == "cancelled" and not st2["queued"]
    assert jobs.run_pending_job(tmp_path / "m.duckdb", sql) is False  # cancelled before claim

    assert jobs.request_sync_job(sql, mode="full", force=True)[0]
    seen = {}

    def fake_run(**kwargs):
        cancel_check = kwargs.get("cancel_check")
        assert callable(cancel_check)
        stopped_again, _ = jobs.request_stop_job(sql)
        assert stopped_again is True
        cancel_check()
        raise AssertionError("cancel_check should have raised")

    monkeypatch.setattr(df_mod, "run_sync_and_daily", fake_run)
    assert jobs.run_pending_job(tmp_path / "m.duckdb", sql) is True
    final = jobs.get_job_status(sql)
    assert final["status"] == "cancelled" and "强制停止" in final["message"]
    assert final["stop_requested"] is False


def test_job_stop_api_cancels_pending_job(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_WEB_SETUP", "1")
    sql_p = tmp_path / "s.sqlite"
    init_sqlite(sql_p)
    client = TestClient(create_app(sqlite_path=sql_p, duckdb_path=tmp_path / "m.duckdb"))
    assert client.post("/api/v1/system/job-stop").status_code in (401, 403)
    assert client.post("/api/v1/auth/setup", json={"password": "strong-test-pass"}).status_code == 200
    assert client.post("/api/v1/system/job-stop").status_code == 409
    ok, _ = jobs.request_sync_job(sql_p, mode="full", force=True)
    assert ok
    resp = client.post("/api/v1/system/job-stop")
    assert resp.status_code == 200 and resp.json()["status"] == "cancelled"


def test_fetcher_honors_cancel_check_before_network(monkeypatch):
    from src.config import PipelineCancelled

    def cancel():
        raise PipelineCancelled("stop")

    monkeypatch.setattr(df_mod, "_get_session", lambda: (_ for _ in ()).throw(AssertionError("no network allowed")))
    with pytest.raises(PipelineCancelled):
        df_mod.fetch_pingzhongdata_nav("000001", cancel_check=cancel)
    with pytest.raises(PipelineCancelled):
        df_mod.fetch_jjgg_events("000001", cancel_check=cancel)


# ---------- freshness retry & pre-market schedule ----------
def test_expected_nav_trade_date_premarket_and_postclose(tmp_path):
    cache = tmp_path / "trade_dates.json"
    cache.write_text(
        json.dumps(
            {
                "updated_at": "2026-03-10",
                "dates": ["2026-03-06", "2026-03-09", "2026-03-10"],  # Fri, Mon, Tue
            }
        ),
        encoding="utf-8",
    )
    tz = ZoneInfo("Asia/Shanghai")
    # Tuesday 08:15 pre-market -> expects Monday's settled NAV
    assert expected_nav_trade_date(datetime(2026, 3, 10, 8, 15, tzinfo=tz), cache_path=cache, allow_network=False) == date(2026, 3, 9)
    # Monday 08:15 pre-market -> expects Friday's settled NAV (skips weekend)
    assert expected_nav_trade_date(datetime(2026, 3, 9, 8, 15, tzinfo=tz), cache_path=cache, allow_network=False) == date(2026, 3, 6)
    # Tuesday 22:30 post-close -> expects Tuesday's NAV
    assert expected_nav_trade_date(datetime(2026, 3, 10, 22, 30, tzinfo=tz), cache_path=cache, allow_network=False) == date(2026, 3, 10)
    # Tuesday 00:10 past midnight -> still expects Monday's NAV
    assert expected_nav_trade_date(datetime(2026, 3, 10, 0, 10, tzinfo=tz), cache_path=cache, allow_network=False) == date(2026, 3, 9)


def test_latest_fund_nav_date_requires_85pct_coverage(tmp_path, monkeypatch):
    duck_p = tmp_path / "cov.duckdb"
    init_duckdb(duck_p)
    d1 = date(2026, 3, 9)
    d2 = date(2026, 3, 10)
    monkeypatch.setattr(df_mod, "today_shanghai", lambda: date(2026, 3, 11))

    # 10 funds have d1, only 6 funds (60%) have d2 -> d2 is NOT fresh under 85% gate
    rows = [(f"F{i:02d}", d1, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0) for i in range(10)]
    rows += [(f"F{i:02d}", d2, 1.01, 1.01, 0.0, 1.0, 1.01, 0.01) for i in range(6)]
    con = get_duckdb_connection(duck_p, read_only=False)
    try:
        con.executemany("INSERT INTO fund_nav_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    finally:
        con.close()
    assert df_mod.latest_fund_nav_date(duck_p) == d1

    # Add 3 more funds on d2 -> 9/10 (90% >= 85%) -> d2 IS fresh
    con = get_duckdb_connection(duck_p, read_only=False)
    try:
        con.executemany(
            "INSERT INTO fund_nav_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [(f"F{i:02d}", d2, 1.01, 1.01, 0.0, 1.0, 1.01, 0.01) for i in range(6, 9)],
        )
    finally:
        con.close()
    assert df_mod.latest_fund_nav_date(duck_p) == d2


def test_retry_locks_expected_date_across_midnight(tmp_path, monkeypatch):
    tz = ZoneInfo("Asia/Shanghai")
    # Simulate clock crossing midnight between attempt 0 (23:45 Mon) and attempt 1 (00:15 Tue)
    clocks = iter([datetime(2026, 3, 9, 23, 45, tzinfo=tz), datetime(2026, 3, 10, 0, 15, tzinfo=tz)])
    nav_dates = iter([date(2026, 3, 6), date(2026, 3, 9)])

    monkeypatch.setattr(df_mod, "now_shanghai", lambda: next(clocks, datetime(2026, 3, 10, 0, 15, tzinfo=tz)))
    monkeypatch.setattr(df_mod, "today_shanghai", lambda: date(2026, 3, 10))
    monkeypatch.setattr(df_mod, "is_a_share_trading_day", lambda d=None, **k: True)
    monkeypatch.setattr(df_mod, "expected_nav_trade_date", lambda *a, **k: date(2026, 3, 9))
    monkeypatch.setattr(df_mod, "sync_real_market_data", lambda **k: {})
    monkeypatch.setattr(df_mod, "latest_fund_nav_date", lambda p: next(nav_dates))
    monkeypatch.setattr(
        "src.pipeline.daily_run.run_daily_engine",
        lambda **k: {"skipped": True, "reason": "ok-fresh", "trade_date": "2026-03-09"},
    )
    sleeps: list[float] = []
    res = df_mod.run_sync_and_daily(
        respect_calendar=True,
        require_fresh=True,
        max_retries=2,
        retry_interval_sec=5,
        sleep_fn=sleeps.append,
        duckdb_path=tmp_path / "m.duckdb",
        sqlite_path=tmp_path / "s.sqlite",
        notify=False,
    )
    assert res.get("stale") is not True and res["reason"] == "ok-fresh"
    assert sleeps == [5]


def test_stale_data_retries_then_skips_and_notifies(tmp_path, monkeypatch):
    sent: list[str] = []
    monkeypatch.setattr("src.notify.dispatch.notify_failure", lambda m: sent.append(m) or True)
    monkeypatch.setattr(df_mod, "sync_real_market_data", lambda **k: {})
    monkeypatch.setattr(df_mod, "latest_fund_nav_date", lambda p: date(2026, 1, 1))
    monkeypatch.setattr(df_mod, "expected_nav_trade_date", lambda *a, **k: date(2026, 1, 5))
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


# ---------- rate-limit retry, recovery, anchor alignment & fail-closed integrity gates ----------
def test_pingzhongdata_rate_limit_retry_and_empty_distinction(monkeypatch):
    class _Resp:
        def __init__(self, status_code: int, text: str = "", headers: dict | None = None):
            self.status_code = status_code
            self.text = text
            self.headers = headers or {}

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    ts_ms = int(datetime(2026, 3, 10, 0, 0, tzinfo=ZoneInfo("Asia/Shanghai")).timestamp() * 1000)
    ok_body = f"var Data_ACWorthTrend = [[{ts_ms}, 1.234]];"

    # Case 1: 429 with Retry-After -> recovers on 2nd retry
    seq = iter([_Resp(429, headers={"Retry-After": "2"}), _Resp(200, text=ok_body)])

    class _Sess:
        def get(self, url, timeout=10.0):
            return next(seq)

    monkeypatch.setattr(df_mod, "_get_session", lambda: _Sess())
    sleeps: list[float] = []
    st: dict = {}
    df = df_mod.fetch_pingzhongdata_nav("000001", retries=2, status=st, sleep_fn=sleeps.append)
    assert len(df) == 1 and st["failed"] is False and st["rate_limited"] is True
    assert sleeps == [2.0]

    # Case 2: persistent 503 -> marked failed=True
    class _FailSess:
        def get(self, url, timeout=10.0):
            return _Resp(503)

    monkeypatch.setattr(df_mod, "_get_session", lambda: _FailSess())
    st_fail: dict = {}
    df_fail = df_mod.fetch_pingzhongdata_nav("000002", retries=1, status=st_fail, sleep_fn=lambda _: None)
    assert df_fail.empty and st_fail["failed"] is True

    # Case 3: HTTP 200 with empty ACWorthTrend -> legitimate empty, NOT failed
    class _EmptySess:
        def get(self, url, timeout=10.0):
            return _Resp(200, text="var Data_ACWorthTrend = [];")

    monkeypatch.setattr(df_mod, "_get_session", lambda: _EmptySess())
    st_empty: dict = {}
    df_empty = df_mod.fetch_pingzhongdata_nav("000003", retries=1, status=st_empty, sleep_fn=lambda _: None)
    assert df_empty.empty and st_empty["failed"] is False


def test_sync_indices_fail_closed_when_sector_missing(tmp_path, monkeypatch):
    dates = pd.bdate_range("2025-01-02", periods=30)
    ok_df = pd.DataFrame({"date": dates, "close": 100.0, "volume": 1e6})

    monkeypatch.setattr(df_mod.ak, "index_zh_daily_sina", lambda symbol: ok_df.copy())

    def fake_etf(symbol):
        if symbol == "sh512480":  # SEMI_ELEC fails permanently
            raise RuntimeError("upstream 503")
        return ok_df.copy()

    monkeypatch.setattr(df_mod.ak, "fund_etf_hist_sina", fake_etf)
    with pytest.raises(df_mod.DataIntegrityError, match="SEMI_ELEC"):
        df_mod.sync_indices_to_duckdb(duckdb_path=tmp_path / "idx.duckdb", min_date=date(2025, 1, 1), sleep_fn=lambda _: None)


def test_incremental_sync_realigns_on_anchor_drift_and_recovers_pass1_failure(tmp_path, monkeypatch):
    duck_p = tmp_path / "m.duckdb"
    sql_p = tmp_path / "s.sqlite"
    init_duckdb(duck_p)
    init_sqlite(sql_p)

    # Seed 250 trading days ending 2026-03-09 for 000001 (normal) and 000002 (will drift + fail pass-1)
    hist_dates = pd.bdate_range("2025-03-01", periods=250).date
    max_dt = hist_dates[-1]
    next_dt = max_dt + timedelta(days=1)

    seed_rows = []
    for fc in ("000001", "000002"):
        for i, d in enumerate(hist_dates):
            nav = 1.0 + 0.001 * i
            seed_rows.append((fc, d, nav, nav, 0.0, 1.0, nav, 0.001))
    con = get_duckdb_connection(duck_p, read_only=False)
    try:
        con.executemany("INSERT INTO fund_nav_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?)", seed_rows)
    finally:
        con.close()

    monkeypatch.setattr(df_mod, "sync_indices_to_duckdb", lambda **k: (100, next_dt))
    monkeypatch.setattr(df_mod, "_check_index_alignment", lambda *a, **k: (next_dt, []))
    monkeypatch.setattr(df_mod, "expected_nav_trade_date", lambda *a, **k: next_dt)
    monkeypatch.setattr(
        df_mod,
        "select_candidate_funds",
        lambda **k: pd.DataFrame(
            [
                {"fund_code": "000001", "fund_name": "甲基金", "fund_type": "股票型", "purchase_status": "开放申购", "daily_limit_cny": np.nan},
                {"fund_code": "000002", "fund_name": "乙基金", "fund_type": "股票型", "purchase_status": "开放申购", "daily_limit_cny": np.nan},
            ]
        ),
    )

    calls = {"000001": 0, "000002": 0}

    def fake_fetch(fc, min_date=None, retries=3, status=None, sleep_fn=None):
        calls[fc] += 1
        if fc == "000002" and calls[fc] == 1:
            if status is not None:
                status["failed"] = True
                status["rate_limited"] = True
            return pd.DataFrame()
        # 000001 keeps identical anchor; 000002 has +10% retroactive restatement across full series
        mult = 1.0 if fc == "000001" else 1.10
        all_dates = list(hist_dates) + [next_dt]
        navs = [(1.0 + 0.001 * i) * mult for i in range(len(all_dates))]
        df = pd.DataFrame({"fund_code": fc, "trade_date": all_dates, "adj_nav": navs})
        df["adj_return"] = df["adj_nav"].pct_change().fillna(0.0)
        if status is not None:
            status["failed"] = False
        return df

    monkeypatch.setattr(df_mod, "fetch_pingzhongdata_nav", fake_fetch)
    res = df_mod.sync_real_market_data(
        duckdb_path=duck_p,
        sqlite_path=sql_p,
        incremental=True,
        recovery_cooldown_sec=0.0,
        sleep_fn=lambda _: None,
    )
    assert res["recovered_count"] == 1
    assert res["failed_count"] == 0
    assert res["realigned_count"] == 1

    # Verify 000002's historical anchor was rewritten cleanly (no fake jump between max_dt and next_dt)
    con = get_duckdb_connection(duck_p, read_only=True)
    try:
        rows_02 = con.execute(
            "SELECT trade_date, adj_nav, adj_return FROM fund_nav_daily WHERE fund_code = '000002' ORDER BY trade_date DESC LIMIT 2"
        ).fetchall()
    finally:
        con.close()
    assert len(rows_02) == 2
    assert rows_02[0][0] == next_dt
    assert abs(rows_02[0][1] / rows_02[1][1] - 1.0) < 0.005  # smooth continuous return, not a 10% jump


def test_run_sync_and_daily_refuses_delivery_on_high_nav_failure_rate(tmp_path, monkeypatch):
    sent: list[str] = []
    engine_called = {"n": 0}
    monkeypatch.setattr("src.notify.dispatch.notify_failure", lambda m: sent.append(m) or True)
    monkeypatch.setattr(df_mod, "is_a_share_trading_day", lambda d=None, **k: True)
    monkeypatch.setattr(df_mod, "expected_nav_trade_date", lambda *a, **k: date(2026, 3, 9))
    monkeypatch.setattr(df_mod, "latest_fund_nav_date", lambda p: date(2026, 3, 9))
    monkeypatch.setattr(
        df_mod,
        "sync_real_market_data",
        lambda **k: {
            "attempted_count": 100,
            "failed_count": 12,
            "failure_rate": 0.12,
            "stale_indices": [],
            "latest_bm_date": date(2026, 3, 9),
        },
    )
    monkeypatch.setattr(
        "src.pipeline.daily_run.run_daily_engine",
        lambda **k: engine_called.__setitem__("n", engine_called["n"] + 1) or {},
    )

    # Scheduled mode: retries then refuses delivery
    res = df_mod.run_sync_and_daily(
        respect_calendar=True,
        require_fresh=True,
        max_retries=2,
        retry_interval_sec=1,
        sleep_fn=lambda _: None,
        duckdb_path=tmp_path / "m.duckdb",
        sqlite_path=tmp_path / "s.sqlite",
    )
    assert res["skipped"] is True and res["integrity_failed"] is True
    assert engine_called["n"] == 0 and len(sent) == 1

    # Manual/forced mode: fails fast with DataIntegrityError and never emits recommendations
    with pytest.raises(df_mod.DataIntegrityError):
        df_mod.run_sync_and_daily(
            force=True,
            require_fresh=False,
            sleep_fn=lambda _: None,
            duckdb_path=tmp_path / "m.duckdb",
            sqlite_path=tmp_path / "s.sqlite",
        )
    assert engine_called["n"] == 0


def test_daily_run_refuses_delivery_on_missing_sector_or_low_nav_coverage(tmp_path):
    from src.pipeline.daily_run import run_daily_engine
    from tests.test_v2_end_to_end import _seed_synthetic_test_dbs

    # Case A: missing 1 sector on latest_date -> must refuse delivery
    dir_a = tmp_path / "case_a"
    dir_a.mkdir(parents=True, exist_ok=True)
    duck_a, sql_a, dates_a = _seed_synthetic_test_dbs(dir_a)
    con = get_duckdb_connection(duck_a, read_only=False)
    try:
        con.execute("DELETE FROM index_daily WHERE index_code = 'BANK' AND trade_date = ?", [dates_a[-1]])
    finally:
        con.close()
    with pytest.raises(df_mod.DataIntegrityError, match="BANK"):
        run_daily_engine(duckdb_path=duck_a, sqlite_path=sql_a)

    # Case B: <85% real fund NAV coverage on latest_date -> must refuse delivery
    dir_b = tmp_path / "case_b"
    dir_b.mkdir(parents=True, exist_ok=True)
    duck_b, sql_b, dates_b = _seed_synthetic_test_dbs(dir_b)
    con = get_duckdb_connection(duck_b, read_only=False)
    try:
        # Remove latest_date for 6 of 22 funds -> 16/22 = 72.7% < 85%
        con.execute(
            "DELETE FROM fund_nav_daily WHERE trade_date = ? AND fund_code IN ('000001','000002','000003','000004','000005','000006')",
            [dates_b[-1]],
        )
    finally:
        con.close()
    with pytest.raises(df_mod.DataIntegrityError, match="覆盖率不足"):
        run_daily_engine(duckdb_path=duck_b, sqlite_path=sql_b)


def test_web_shows_download_failure_banner_and_control_center_important_logs(tmp_path, monkeypatch):
    from src.db.sqlite_client import get_sync_health, list_system_logs, record_system_log, set_sync_health

    sql_p = tmp_path / "s.sqlite"
    duck_p = tmp_path / "m.duckdb"
    init_sqlite(sql_p)
    init_duckdb(duck_p)
    monkeypatch.setattr(auth_mod, "ADMIN_PASSWORD", "strong-admin-pass")
    auth_mod.login_limiter.reset()

    # Simulate a scheduled download failure recorded by the pipeline
    monkeypatch.setattr("src.notify.dispatch.notify_failure", lambda m: True)
    monkeypatch.setattr(df_mod, "is_a_share_trading_day", lambda d=None, **k: True)
    monkeypatch.setattr(df_mod, "expected_nav_trade_date", lambda *a, **k: date(2026, 3, 9))
    monkeypatch.setattr(
        df_mod,
        "sync_real_market_data",
        lambda **k: (_ for _ in ()).throw(df_mod.DataIntegrityError("行业/代理ETF拉取缺失 (1/18): SEMI_ELEC")),
    )
    res = df_mod.run_sync_and_daily(
        respect_calendar=True,
        require_fresh=True,
        max_retries=1,
        retry_interval_sec=1,
        sleep_fn=lambda _: None,
        duckdb_path=duck_p,
        sqlite_path=sql_p,
        notify=False,
        source="scheduler",
    )
    assert res["integrity_failed"] is True
    assert get_sync_health(sql_p)["status"] == "error"
    logs = list_system_logs(sql_p)
    assert any(l["level"] == "ERROR" and "数据下载失败" in l["title"] for l in logs)
    assert any(l["level"] == "WARN" for l in logs)

    client = TestClient(create_app(sqlite_path=sql_p, duckdb_path=duck_p))

    # Public pages display the prominent download failure banner & health API exposes sync_status='error'
    for url in ("/", "/tracking", "/vetos"):
        html = client.get(url).text
        assert "数据下载失败 · 本次未交付新推荐" in html
        assert "SEMI_ELEC" in html
        assert "/system#important-logs" in html

    h = client.get("/api/v1/health").json()
    assert h["sync_status"] == "error" and "SEMI_ELEC" in (h["sync_error_message"] or "")

    # /api/v1/system/logs is admin-protected
    assert client.get("/api/v1/system/logs").status_code == 401

    # Login to Control Center -> displays Important Logs panel & filter API works
    assert client.post("/api/v1/auth/login", json={"password": "strong-admin-pass"}).status_code == 200
    sys_html = client.get("/system").text
    assert "重要运行日志" not in sys_html
    assert 'id="logs-details"' in sys_html and 'id="log-search"' in sys_html
    assert "数据下载失败" in sys_html
    assert "SEMI_ELEC" in sys_html

    err_logs = client.get("/api/v1/system/logs?level=ERROR").json()
    assert len(err_logs) >= 1 and all(r["level"] == "ERROR" for r in err_logs)
    warn_logs = client.get("/api/v1/system/logs?level=WARN").json()
    assert len(warn_logs) >= 1 and all(r["level"] == "WARN" for r in warn_logs)

    # Once a subsequent sync succeeds, the global error banner clears automatically
    set_sync_health(sql_p, status="ok", message="同步完成", trade_date="2026-03-09")
    record_system_log(sql_p, level="INFO", category="PIPELINE", title="恢复同步完成", detail="一切正常")
    assert "数据下载失败 · 本次未交付新推荐" not in client.get("/").text
    assert client.get("/api/v1/health").json()["sync_status"] == "ok"


def test_scheduler_loop_runs_in_non_main_thread(monkeypatch):
    import threading
    from src.pipeline import scheduler as sched

    monkeypatch.setattr(sched, "_STOP", True)
    errs: list[Exception] = []

    def _run():
        try:
            sched.run_scheduler_loop(run_on_start=False)
        except Exception as exc:  # noqa: BLE001
            errs.append(exc)

    t = threading.Thread(target=_run)
    t.start()
    t.join(timeout=5)
    assert not t.is_alive() and errs == []


# ---------- ETF split adjustment, dividend-reinvested fund adj_nav, NNLS peer alpha & T-1 alignment ----------
def test_etf_hfq_adjustment_removes_split_and_dividend_drops_and_preserves_amount():
    dates = [date(2026, 2, 2), date(2026, 2, 3), date(2026, 2, 4), date(2026, 7, 3), date(2026, 7, 6)]
    # 1-for-3 split on 2026-02-03 (price 3.00 -> 1.02 = +2% true return, vol triples),
    # 1-for-2 split on 2026-07-06 (price 1.50 -> 0.75 = 0% true return, vol doubles).
    raw_df = pd.DataFrame(
        {
            "date": dates,
            "close": [3.00, 1.02, 1.02, 1.50, 0.75],
            "volume": [100.0, 300.0, 300.0, 200.0, 400.0],
        }
    )
    factors = pd.DataFrame(
        [
            {"date": date(2026, 2, 3), "s": 3.0, "u": 0.0},
            {"date": date(2026, 7, 6), "s": 6.0, "u": 0.0},
        ]
    )
    norm = df_mod._normalize_index_df(raw_df, "COMM", "通信", "SECTOR", date(2026, 1, 1), hfq_factors=factors)
    # No fake -66% or -50% drops; true returns are +2%, 0%, +47.06% (across months), 0%
    assert abs(norm.loc[1, "pct_change"] - 0.02) < 1e-6
    assert abs(norm.loc[4, "pct_change"] - 0.0) < 1e-6
    # Backward-adjusted anchor equals latest raw close
    assert abs(norm["close"].iloc[-1] - 0.75) < 1e-9
    # Raw CNY turnover amount stays continuous across splits (3.00*100=300, 1.02*300=306, 1.50*200=300, 0.75*400=300)
    assert abs(norm.loc[0, "amount"] - 300.0) < 1e-6
    assert abs(norm.loc[4, "amount"] - 300.0) < 1e-6

    # Cash dividend total-return check (close drops by exact dividend 0.15 -> 0% total return)
    div_raw = pd.DataFrame(
        {"date": [date(2026, 1, 20), date(2026, 1, 21)], "close": [3.15, 3.00], "volume": [100.0, 100.0]}
    )
    div_fac = pd.DataFrame([{"date": date(2026, 1, 21), "s": 1.0, "u": 0.15}])
    div_norm = df_mod._normalize_index_df(div_raw, "DIVIDEND", "红利", "SECTOR", date(2026, 1, 1), hfq_factors=div_fac)
    assert abs(div_norm.loc[1, "pct_change"]) < 1e-6


def test_etf_sync_fails_closed_when_hfq_missing_on_split_anomaly(monkeypatch):
    raw_split = pd.DataFrame(
        {
            "date": [date(2026, 7, 2), date(2026, 7, 3)],
            "close": [2.66, 1.33],
            "volume": [1e6, 2e6],
        }
    )
    monkeypatch.setattr(df_mod.ak, "fund_etf_hist_sina", lambda symbol: raw_split.copy())
    monkeypatch.setattr(df_mod, "fetch_etf_hfq_factors_sina", lambda symbol, **k: None)
    with pytest.raises(df_mod.DataIntegrityError, match="未复权拆分"):
        df_mod._fetch_adjusted_sector_etf(
            "SEMI_ELEC", "sh512480", "半导体", date(2026, 1, 1), retries=0, sleep_fn=lambda _: None
        )


def test_parse_pingzhongdata_nav_uses_networth_total_return_and_is_min_date_invariant():
    tz = ZoneInfo("Asia/Shanghai")
    d1 = int(datetime(2026, 1, 2, tzinfo=tz).timestamp() * 1000)
    d2 = int(datetime(2026, 1, 5, tzinfo=tz).timestamp() * 1000)
    d3 = int(datetime(2026, 1, 6, tzinfo=tz).timestamp() * 1000)
    # Veteran fund: unit_nav ~1.0, cum_nav ~7.0 (huge historical dividends).
    # Day 2: +2.0% normal gain (1.00 -> 1.02). Day 3: cash dividend of 0.12 -> unit_nav 0.91, true equityReturn = +1.0%.
    js_text = (
        "var Data_netWorthTrend = ["
        f'{{"x":{d1},"y":1.0000,"equityReturn":0.0,"unitMoney":""}},'
        f'{{"x":{d2},"y":1.0200,"equityReturn":2.0,"unitMoney":""}},'
        f'{{"x":{d3},"y":0.9100,"equityReturn":1.0,"unitMoney":"分红：每10份派现金1.2元"}}'
        "];"
        f"var Data_ACWorthTrend = [[{d1}, 7.00], [{d2}, 7.02], [{d3}, 7.03]];"
    )
    full_df = df_mod._parse_pingzhongdata_nav(js_text, "110005")
    assert len(full_df) == 3
    # True +2.0% return (not diluted 7.02/7.00 - 1 = +0.286%!) and true +1.0% on dividend day
    assert abs(full_df.loc[1, "adj_return"] - 0.02) < 1e-6
    assert abs(full_df.loc[2, "adj_return"] - 0.01) < 1e-6
    assert abs(full_df.loc[2, "unit_nav"] - 0.91) < 1e-6
    assert abs(full_df.loc[2, "cum_nav"] - 7.03) < 1e-6
    # Slicing by min_date preserves exact adj_nav anchor (invariant for incremental sync)
    sliced = df_mod._parse_pingzhongdata_nav(js_text, "110005", min_date=date(2026, 1, 5))
    assert len(sliced) == 2
    assert abs(sliced.loc[0, "adj_nav"] - full_df.loc[1, "adj_nav"]) < 1e-9
    assert abs(sliced.loc[1, "adj_nav"] - full_df.loc[2, "adj_nav"]) < 1e-9


def test_peer_rep_resid_nnls_prevents_collinear_negative_leverage():
    from src.quant.comp3 import compute_peer_rep_resid_nnls

    rng = np.random.default_rng(7)
    base = rng.normal(0.0005, 0.015, 242)
    # Two nearly collinear peers where peer1 has a slightly lower mean
    p1 = base + rng.normal(0.0, 0.0005, 242)
    p2 = base + rng.normal(-0.0002, 0.0005, 242)
    fund = 0.5 * base + 0.0001 + rng.normal(0.0, 0.001, 242)
    alpha_ann = compute_peer_rep_resid_nnls(fund, np.column_stack([p1, p2]))
    # True alpha ~ 0.0001 * 242 = 0.0242 (bounded, no collinear blowup)
    assert -0.05 < alpha_ann < 0.10


def test_expected_nav_trade_date_waits_for_22h_settlement(tmp_path):
    cache = tmp_path / "trade_dates.json"
    cache.write_text(
        json.dumps({"updated_at": "2026-03-10", "dates": ["2026-03-09", "2026-03-10"]}),
        encoding="utf-8",
    )
    tz = ZoneInfo("Asia/Shanghai")
    # 17:30 on a trading day: A-shares closed, but public fund NAVs are not published yet -> expects previous trading day
    assert expected_nav_trade_date(datetime(2026, 3, 10, 17, 30, tzinfo=tz), cache_path=cache, allow_network=False) == date(2026, 3, 9)
    # 22:05 on a trading day: fund NAVs settled -> expects today
    assert expected_nav_trade_date(datetime(2026, 3, 10, 22, 5, tzinfo=tz), cache_path=cache, allow_network=False) == date(2026, 3, 10)


def test_tracking_detail_nav_curve_aligns_with_entry_nav_date(tmp_path):
    duck_p = tmp_path / "m.duckdb"
    sql_p = tmp_path / "s.sqlite"
    init_duckdb(duck_p)
    init_sqlite(sql_p)

    # T=2026-03-09 (first_rec_date), T+1=2026-03-10 (entry_nav_date), T+2=2026-03-11
    dcon = get_duckdb_connection(duck_p, read_only=False)
    try:
        dcon.executemany(
            "INSERT INTO fund_nav_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("000001", date(2026, 3, 9), 1.00, 1.00, 0.0, 1.0, 1.00, 0.0),
                ("000001", date(2026, 3, 10), 1.10, 1.10, 0.0, 1.0, 1.10, 0.10),
                ("000001", date(2026, 3, 11), 1.21, 1.21, 0.0, 1.0, 1.21, 0.10),
            ],
        )
        dcon.executemany(
            "INSERT INTO index_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("sh000300", "沪深300", "BENCHMARK", date(2026, 3, 9), 4000.0, 0.0, 1e9, 1e12, 1.0),
                ("sh000300", "沪深300", "BENCHMARK", date(2026, 3, 10), 4040.0, 0.01, 1e9, 1e12, 1.0),
                ("sh000300", "沪深300", "BENCHMARK", date(2026, 3, 11), 4080.4, 0.01, 1e9, 1e12, 1.0),
            ],
        )
    finally:
        dcon.close()

    scon = get_sqlite_connection(sql_p)
    try:
        scon.execute(
            """
            INSERT INTO tracked_funds (
                fund_code, fund_name, first_rec_date, last_rec_date, rec_count,
                first_rec_nav, entry_nav_date, latest_nav, cum_return_since_rec,
                excess_vs_csi300, latest_rank_pct, alert_level, status, updated_at
            ) VALUES ('000001', '测试基', '2026-03-09', '2026-03-09', 1, 1.10, '2026-03-10', 1.21, 0.10, 0.09, 0.10, 'GREEN', 'ACTIVE', '2026-03-11T00:00:00Z')
            """
        )
        scon.commit()
    finally:
        scon.close()

    client = TestClient(create_app(sqlite_path=sql_p, duckdb_path=duck_p))
    detail = client.get("/api/v1/tracking/000001").json()
    assert detail["fund"]["entry_nav_date"] == "2026-03-10"
    assert [p["date"] for p in detail["nav_series"]] == ["2026-03-10", "2026-03-11"]
    assert detail["nav_series"][0]["fund_cum_pct"] == 0.0
    assert abs(detail["nav_series"][-1]["fund_cum_pct"] - 10.0) < 1e-6
    assert abs(detail["nav_series"][-1]["csi300_cum_pct"] - 1.0) < 1e-6


def test_control_center_llm_status_and_review_copy_export(tmp_path, monkeypatch):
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
    assert client.post("/api/v1/auth/setup", json={"password": "strong-test-pass"}).status_code == 200

    # Before config: clear notice that API key is missing
    html = client.get("/system").text
    assert "尚未填写 API Key" in html

    r = client.post(
        "/api/v1/system/llm-config",
        json={
            "base_url": "https://api.example.com/v1",
            "api_key": "sk-test-key",
            "fast_model": "gpt-4o-mini",
            "reasoning_model": "gpt-4o",
        },
    )
    assert r.status_code == 200
    html = client.get("/system").text
    assert "尚未填写 API Key" not in html
    assert "当前已生效" in html
    assert "已配置" in html

    # Run rule-based review and verify copy-for-AI export exists in HTML and API
    rev = client.post("/api/v1/reviews/run", json={"lookback_days": 90, "use_llm": False})
    assert rev.status_code == 200
    rev_data = rev.json()
    detail = client.get(f"/api/v1/reviews/{rev_data['review_id']}").json()
    export = detail["ai_copy_text"]
    for needle in (
        "给非技术读者的摘要",
        "三、推荐表现与证据",
        "Rank IC",
        "反事实",
        "证据缺口与限制",
        "可直接复制给 AI 的审查与修改提示词",
        "项目铁律",
        "关键证据快照（JSON）",
    ):
        assert needle in export
    assert "sk-test-key" not in export

    html = client.get("/system").text
    assert "复制完整报告 + AI 审查提示词" in html
    assert "证据缺口与限制" in html
    assert "rev-copy-text" in html
    assert "rev-metrics" in html


# ---------- audit fixes: weight bounds, missing tracked data, LLM guards ----------
def test_weight_projection_and_register_validation(tmp_path):
    from src.evolution.slow_evolve import project_bounded_weights, register_evolution_candidate

    for raw in ((0.70, 0.15, 0.15), (0.20, 0.20, 0.50), (0.05, 0.05, 0.90), (0.40, 0.40, 0.20)):
        w = project_bounded_weights(raw)
        assert all(0.20 <= x <= 0.50 for x in w), (raw, w)
        assert abs(sum(w) - 1.0) < 1e-3, (raw, w)

    sql_p = tmp_path / "s.sqlite"
    init_sqlite(sql_p)
    with pytest.raises(ValueError):
        register_evolution_candidate("bad-bound", weights=(0.5556, 0.2222, 0.2222), db_path=sql_p)
    with pytest.raises(ValueError):
        register_evolution_candidate("bad-sum", weights=(0.30, 0.30, 0.30), db_path=sql_p)


def test_llm_audit_caps_count_failed_attempts(tmp_path):
    from src.llm.event_auditor import review_events_with_llm
    from src.llm.report_auditor import sync_quarterly_report_audits

    sql_p = tmp_path / "s.sqlite"
    init_sqlite(sql_p)
    as_of = date(2026, 11, 10)
    raw_df = pd.DataFrame(
        [
            {
                "fund_code": f"{i:06d}",
                "date": "2026-11-05",
                "event": "REVIEW_CANDIDATE",
                "title": f"风险提示公告 {i}",
                "art_id": f"A{i}",
            }
            for i in range(1, 6)
        ]
    )
    ev_calls: list[str] = []

    def failing_event_auditor(fc, ev_date, title, body):
        ev_calls.append(fc)
        return None

    _, stats = review_events_with_llm(
        raw_df,
        as_of_date=as_of,
        sqlite_path=sql_p,
        max_new_audits=2,
        text_fetcher=lambda art_id, **_: "公告正文内容",
        llm_auditor=failing_event_auditor,
    )
    assert len(ev_calls) == 2 and stats["attempted"] == 2

    report_calls: list[str] = []

    def fake_list(fc, **k):
        return [{"report_period": "2026Q3", "art_id": "X", "pdf_url": "", "title": "2026年第三季度报告", "publish_date": "2026-10-01"}]

    def failing_report_auditor(fc, period, excerpt):
        report_calls.append(fc)
        return None

    res = sync_quarterly_report_audits(
        ["000001", "000002", "000003"],
        as_of_date=as_of,
        sqlite_path=sql_p,
        max_new_audits=2,
        report_list_fetcher=fake_list,
        document_text_fetcher=lambda *a, **k: "报告正文" * 60,
        llm_auditor=failing_report_auditor,
    )
    assert len(report_calls) == 2 and res["attempted"] == 2


def test_llm_audits_reject_fabricated_quotes(monkeypatch):
    from src.llm import event_auditor as ea
    from src.llm import report_auditor as ra

    base_report = {
        "fund_code": "000001",
        "report_period": "2026Q3",
        "pos_tone_score": 0.5,
        "profitable_investor_ratio": None,
        "stock_turnover_pct": None,
        "style_drift_risk": "LOW",
        "manager_change_risk": False,
        "veto_recommended": False,
        "summary_zh": "组合运作平稳，无重大风险提示。",
        "evidence_quotes": ["这是一句完全不存在的虚构引用句子"],
    }
    monkeypatch.setattr(ra, "chat_completion_json", lambda *a, **k: dict(base_report))
    excerpt = "第三季度报告：本基金保持稳健仓位，组合波动可控，未发生重大变化。" * 5
    assert ra.audit_report_text_with_llm("000001", "2026Q3", excerpt, api_key="k", base_url="https://x") is None

    real_report = dict(base_report)
    real_report["evidence_quotes"] = ["本基金保持稳健仓位"]
    monkeypatch.setattr(ra, "chat_completion_json", lambda *a, **k: dict(real_report))
    assert ra.audit_report_text_with_llm("000001", "2026Q3", excerpt, api_key="k", base_url="https://x") is not None

    base_event = {
        "event_type": "FUND_RISK",
        "is_confirmed": True,
        "confidence": 0.9,
        "reason_zh": "公告称基金经理离任。",
        "evidence_quote": "这是一句不存在的虚构引用内容",
    }
    monkeypatch.setattr(ea, "chat_completion_json", lambda *a, **k: dict(base_event))
    body = "经公司研究决定，解聘原基金经理，相关手续正在办理。"
    assert ea.audit_announcement_with_llm("000001", "2026-11-05", "关于基金经理变更的公告", body, api_key="k", base_url="https://x") is None

    real_event = dict(base_event)
    real_event["evidence_quote"] = "解聘原基金经理"
    monkeypatch.setattr(ea, "chat_completion_json", lambda *a, **k: dict(real_event))
    assert ea.audit_announcement_with_llm("000001", "2026-11-05", "关于基金经理变更的公告", body, api_key="k", base_url="https://x") is not None


def test_tracked_fund_alerts_when_missing_nav_or_comp3():
    from src.quant.thermometer import ThermometerSnapshot
    from src.quant.veto_and_alerts import evaluate_tracked_fund_alerts

    row = {"fund_code": "000001", "fund_name": "甲基金", "first_rec_date": str(date(2026, 3, 1))}
    therm = ThermometerSnapshot(
        trade_date="2026-03-10",
        regime="OFFENSIVE",
        breadth_60=0.6,
        csi300_ret=0.01,
        csi300_vol_ratio=1.0,
        overheated_sectors=[],
    )
    level, alerts = evaluate_tracked_fund_alerts(
        row, date(2026, 3, 10), None, therm, {}, {}, set(), has_latest_nav=False
    )
    assert level == "RED" and any(a["alert_code"] == "ALERT_NAV_MISSING" for a in alerts)

    level2, alerts2 = evaluate_tracked_fund_alerts(
        row, date(2026, 3, 10), None, therm, {}, {}, set(), has_latest_nav=True
    )
    assert level2 == "YELLOW" and any(a["alert_code"] == "ALERT_POOL_EXIT" for a in alerts2)


def test_daily_run_refuses_delivery_when_whole_sector_missing(tmp_path):
    from src.pipeline.daily_run import run_daily_engine
    from tests.test_v2_end_to_end import _seed_synthetic_test_dbs

    duck, sql, _dates = _seed_synthetic_test_dbs(tmp_path)
    con = get_duckdb_connection(duck, read_only=False)
    try:
        con.execute("DELETE FROM index_daily WHERE index_code = 'BANK'")
    finally:
        con.close()
    with pytest.raises(df_mod.DataIntegrityError, match="BANK"):
        run_daily_engine(duckdb_path=duck, sqlite_path=sql)


def test_reviews_run_rejects_concurrent_execution(tmp_path, monkeypatch):
    from src.web import api as api_mod

    monkeypatch.setattr(auth_mod, "ADMIN_PASSWORD", "a-real-strong-password")
    auth_mod.login_limiter.reset()
    client = _client(tmp_path)
    assert client.post("/api/v1/auth/login", json={"password": "a-real-strong-password"}).status_code == 200
    assert api_mod._REVIEW_LOCK.acquire(blocking=False)
    try:
        resp = client.post("/api/v1/reviews/run", json={"lookback_days": 90, "use_llm": False})
        assert resp.status_code == 409
    finally:
        api_mod._REVIEW_LOCK.release()


def test_init_sqlite_caches_and_reinits_recreated_db(tmp_path):
    p = tmp_path / "recreate.sqlite"
    init_sqlite(p)
    init_sqlite(p)
    p.unlink()
    init_sqlite(p)
    con = get_sqlite_connection(p)
    try:
        row = con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='daily_recommendations'"
        ).fetchone()
    finally:
        con.close()
    assert row is not None
