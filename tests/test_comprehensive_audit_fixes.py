"""Comprehensive regression tests covering all P0, P1, and P2 audit fixes."""
from __future__ import annotations

from datetime import date, timedelta
import io
import sys
import threading

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.config import BENCHMARK_CODE, PipelineCancelled
from src.data import direct_fetcher as df_mod
from src.db.duckdb_client import get_duckdb_connection, init_duckdb
from src.db.sqlite_client import get_sqlite_connection, init_sqlite, set_sync_health
from src.evolution.ai_reviewer import generate_rule_based_review
from src.evolution.slow_evolve import preview_weight_scheme, run_offline_slow_evolution
from src.llm.report_auditor import QuarterlyReportAuditSchema, load_latest_llm_audits, save_llm_report_audit
from src.pipeline import scheduler as sched_mod
from src.pipeline.daily_run import run_daily_engine
from src.quant.crowding import compute_sector_crowding, rolling_percentile
from src.quant.veto_and_alerts import (
    build_active_event_maps,
    build_active_risk_event_map,
    select_top3_with_vetos,
)
from src.web import auth as auth_mod
from src.web import jobs as jobs_mod
from src.web.app import create_app
from tests.test_evolution_and_review_upgrades import _seed_review_and_evolution_db
from tests.test_v2_end_to_end import _seed_synthetic_test_dbs


# ---------- P0 #1: 5%-20% zone cap & fail-closed verified_codes ----------
def test_select_top3_respects_20pct_zone_cap_and_verified_codes_fail_closed():
    # 100 funds -> skip_n = 5, 20% zone = idx 0..19.
    # All funds in 5%-20% (F005..F019) are HEADWIND (below MA120), while F080..F099 are STABILIZED with terrible scores.
    sectors = ["AI_COMP", "PHARMA", "CHEM", "BANK", "CONSUMER", "LIQUOR", "COAL", "MEDIA", "MILITARY", "COMM"]
    rows = []
    for i in range(100):
        rows.append(
            {
                "fund_code": f"F{i:03d}",
                "comp3_score": 2.0 - 0.04 * i,
                "z_fit_etf": 1.0 - 0.02 * i,
                "z_peer_resid": 1.0 - 0.02 * i,
                "z_inv_dda": 0.5,
                "primary_sector": sectors[i % len(sectors)],
                "above_ma120": i >= 80,  # Only bottom-20% junk funds are above MA120
                "nav_vs_ma120": 0.02 if i >= 80 else -0.05,
            }
        )
    c3 = pd.DataFrame(rows).set_index("fund_code")
    names = {c: c for c in c3.index}

    # Must pick HEADWIND funds from the 5%-20% zone (F005, F006, F007), NOT jump down to F080!
    recs, _ = select_top3_with_vetos(c3, names, {}, {}, set(), top_k=3)
    assert [r["fund_code"] for r in recs] == ["F005", "F006", "F007"]
    assert all(r["trend_status"] == "HEADWIND" for r in recs)

    # When verified_codes excludes F005, F005 must be vetoed as EVENT_UNVERIFIED (cannot bypass announcement check)
    verified = {f"F{i:03d}" for i in range(100) if i != 5}
    recs2, vetos2 = select_top3_with_vetos(c3, names, {}, {}, set(), top_k=3, verified_codes=verified)
    assert "F005" not in [r["fund_code"] for r in recs2]
    assert any(v["fund_code"] == "F005" and v["veto_reason"] == "EVENT_UNVERIFIED" for v in vetos2)


# ---------- P0 #2: Thread-scoped job stdout capture ----------
def test_job_log_capture_is_thread_scoped_and_preserves_other_threads(tmp_path, monkeypatch):
    sql = tmp_path / "s.sqlite"
    init_sqlite(sql)
    jobs_mod.request_sync_job(sql, mode="quick", force=True)

    started = threading.Event()
    proceed = threading.Event()

    def fake_run(**kwargs):
        print("JOB_LINE_ALPHA")
        started.set()
        proceed.wait(timeout=5)
        print("JOB_LINE_BETA")
        return {"trade_date": "2026-03-10", "eligible_count": 10, "veto_count": 1, "alert_count": 0}

    monkeypatch.setattr(df_mod, "run_sync_and_daily", fake_run)

    other_buf = io.StringIO()
    t = threading.Thread(target=jobs_mod.run_pending_job, args=(tmp_path / "m.duckdb", sql))
    t.start()
    assert started.wait(timeout=5)

    # While job is actively running, output printed from OTHER threads must NOT leak into job logs
    print("OTHER_THREAD_HTTP_ACCESS_LOG")
    other_buf.write("ok")
    proceed.set()
    t.join(timeout=5)

    st = jobs_mod.get_job_status(sql)
    assert st["status"] == "success"
    joined = "\n".join(st["logs"])
    assert "JOB_LINE_ALPHA" in joined and "JOB_LINE_BETA" in joined
    assert "OTHER_THREAD_HTTP_ACCESS_LOG" not in joined


# ---------- P0 #3 & P1 #11: Suspended tracked fund NAV sync + 1-day missing alert + realign anchor sync ----------
def test_suspended_tracked_fund_sync_and_1day_missing_red_alert_and_anchor_resync(tmp_path, monkeypatch):
    duck_p, sql_p, dates = _seed_synthetic_test_dbs(tmp_path)
    first = run_daily_engine(duckdb_path=duck_p, sqlite_path=sql_p, top_k=3)
    rec0 = first["recommendations"][0]["fund_code"]
    rec1 = first["recommendations"][1]["fund_code"]

    # Part A: sync_real_market_data still fetches ACTIVE tracked fund even if excluded from select_candidate_funds (暂停申购)
    next_dt = dates[-1] + timedelta(days=1)
    monkeypatch.setattr(df_mod, "sync_indices_to_duckdb", lambda **k: (100, next_dt))
    monkeypatch.setattr(df_mod, "_check_index_alignment", lambda *a, **k: (next_dt, []))
    monkeypatch.setattr(df_mod, "expected_nav_trade_date", lambda *a, **k: next_dt)
    monkeypatch.setattr(
        df_mod,
        "select_candidate_funds",
        lambda **k: pd.DataFrame(
            [{"fund_code": rec1, "fund_name": f"基金{rec1}", "fund_type": "股票型", "purchase_status": "开放申购", "daily_limit_cny": np.nan}]
        ),
    )
    fetched: list[str] = []

    def fake_fetch(fc, min_date=None, retries=3, status=None, sleep_fn=None):
        fetched.append(fc)
        if status is not None:
            status["failed"] = False
        return pd.DataFrame()

    monkeypatch.setattr(df_mod, "fetch_pingzhongdata_nav", fake_fetch)
    df_mod.sync_real_market_data(duckdb_path=duck_p, sqlite_path=sql_p, incremental=True, sleep_fn=lambda _: None)
    assert rec0 in fetched  # Suspended ACTIVE tracked fund was still fetched!

    # Part B: Deleting ONLY the latest_date NAV row (1-day missing, within 7-day ffill window) MUST emit ALERT_NAV_MISSING
    dcon = get_duckdb_connection(duck_p, read_only=False)
    try:
        dcon.execute("DELETE FROM fund_nav_daily WHERE fund_code = ? AND trade_date = ?", [rec0, dates[-1]])
    finally:
        dcon.close()

    res2 = run_daily_engine(duckdb_path=duck_p, sqlite_path=sql_p, top_k=3)
    assert any(a["fund_code"] == rec0 and a["alert_code"] == "ALERT_NAV_MISSING" and a["severity"] == "RED" for a in res2["alerts"])

    # Part C: Retroactive anchor realignment updates tracked_funds.first_rec_nav to match DuckDB entry_nav_date
    dcon = get_duckdb_connection(duck_p, read_only=True)
    try:
        entry_nav_db = float(
            dcon.execute(
                "SELECT adj_nav FROM fund_nav_daily WHERE fund_code = ? AND trade_date = ?",
                [rec1, dates[-2]],
            ).fetchone()[0]
        )
        latest_nav_db = float(
            dcon.execute(
                "SELECT adj_nav FROM fund_nav_daily WHERE fund_code = ? AND trade_date = ?",
                [rec1, dates[-1]],
            ).fetchone()[0]
        )
    finally:
        dcon.close()

    scon = get_sqlite_connection(sql_p)
    try:
        # Simulate stale pre-realignment first_rec_nav (2x off)
        scon.execute(
            "UPDATE tracked_funds SET first_rec_date = ?, entry_nav_date = ?, first_rec_nav = ? WHERE fund_code = ?",
            (str(dates[-3]), str(dates[-2]), entry_nav_db * 0.5, rec1),
        )
        scon.commit()
    finally:
        scon.close()

    run_daily_engine(duckdb_path=duck_p, sqlite_path=sql_p, top_k=3)
    scon = get_sqlite_connection(sql_p)
    try:
        tf = scon.execute("SELECT first_rec_nav, cum_return_since_rec FROM tracked_funds WHERE fund_code = ?", (rec1,)).fetchone()
    finally:
        scon.close()
    assert abs(float(tf["first_rec_nav"]) - entry_nav_db) < 1e-6
    expected_ret = latest_nav_db / entry_nav_db - 1.0
    assert abs(float(tf["cum_return_since_rec"]) - expected_ret) < 1e-4


# ---------- P0 #4: Causal walk-forward OOS slow evolution ----------
def test_offline_slow_evolution_uses_causal_walk_forward_oos(tmp_path):
    duck_p, sql_p, _dates, _codes = _seed_review_and_evolution_db(tmp_path, n_days=130)
    res = run_offline_slow_evolution(
        duckdb_path=duck_p,
        sqlite_path=sql_p,
        horizon_td=20,
        min_periods=4,
        register=False,
    )
    assert res["ok"] is True
    assert res["evaluation_mode"] == "causal_walk_forward_oos"
    assert res["gates"]["n_periods"] >= 4


# ---------- P1 #5: Evolution create blocks baseline & duplicate overwrite ----------
def test_evolution_create_blocks_baseline_and_duplicate_overwrite(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_WEB_SETUP", "1")
    sql_p = tmp_path / "s.sqlite"
    init_sqlite(sql_p)
    client = TestClient(create_app(sqlite_path=sql_p, duckdb_path=tmp_path / "m.duckdb"))
    assert client.post("/api/v1/auth/setup", json={"password": "strong-test-pass"}).status_code == 200

    # Cannot overwrite protected default baseline
    r_base = client.post(
        "/api/v1/evolution/create",
        json={"version_id": "v2.0.0-equal", "w_fit_etf": 0.40, "w_peer_resid": 0.30, "w_inv_dda": 0.30},
    )
    assert r_base.status_code == 400

    # First create succeeds; second create with same version_id returns 409 Conflict
    payload = {"version_id": "my-scheme-1", "w_fit_etf": 0.30, "w_peer_resid": 0.30, "w_inv_dda": 0.40}
    assert client.post("/api/v1/evolution/create", json=payload).status_code == 200
    assert client.post("/api/v1/evolution/create", json=payload).status_code == 409


# ---------- P1 #6: Crowding NaN-safe rolling_percentile ----------
def test_crowding_rolling_percentile_nan_does_not_false_trigger():
    vals = pd.Series([float(i) for i in range(150)] + [np.nan])
    pct = rolling_percentile(vals, window=150, min_periods=120)
    assert pd.isna(pct.iloc[-1])

    # Constant amount -> vol_price_corr_40d is NaN -> must NOT trigger crowding flag (0.0)
    dates = pd.bdate_range("2025-01-02", periods=200)
    df = pd.DataFrame(
        {
            "trade_date": dates,
            "close": np.linspace(1.0, 1.5, 200),
            "amount": np.full(200, 1000.0),
            "pct_change": np.full(200, 0.002),
            "turnover_rate": np.full(200, 1.0),
        }
    )
    cdf = compute_sector_crowding(df, pctile_window=150)
    assert pd.isna(cdf["vol_price_corr_pctile"].iloc[-1])


# ---------- P1 #7: Latest announcement wins regardless of descending row order ----------
def test_event_maps_keep_latest_notice_when_jjgg_descending():
    today = date(2026, 4, 10)
    # Descending order like Eastmoney JJGG API: newer notice first, older notice second
    ev = pd.DataFrame(
        [
            {"fund_code": "000001", "date": "2026-04-08", "event": "CAP_LIMIT", "title": "最新限购公告"},
            {"fund_code": "000001", "date": "2026-03-20", "event": "CAP_LIMIT", "title": "较旧限购公告"},
            {"fund_code": "000002", "date": "2026-04-05", "event": "FUND_RISK", "title": "最新风险公告"},
            {"fund_code": "000002", "date": "2026-03-15", "event": "FUND_RISK", "title": "较旧风险公告"},
        ]
    )
    cap_map, _ = build_active_event_maps(ev, today)
    risk_map = build_active_risk_event_map(ev, today)
    assert "最新限购公告" in cap_map["000001"]
    assert "最新风险公告" in risk_map["000002"]


# ---------- P1 #8: Rule review handles beat_csi300_rate_pct=None safely ----------
def test_rule_review_handles_none_beat_rate_without_crash():
    snap = {
        "period_start": "2026-01-01",
        "period_end": "2026-03-01",
        "sample_days": 25,
        "eligible_fund_count": 800,
        "active_tracked_count": 5,
        "llm_audit_count": 10,
        "llm_configured": True,
        "performance": {
            "avg_excess_vs_csi300_pct": 2.5,
            "beat_csi300_rate_pct": None,
            "fixed_horizon": {"20d": {"evaluated_count": 0}, "60d": {"evaluated_count": 0}},
        },
        "veto_counterfactual_20d": {"evaluated_count": 0, "by_reason": {}},
        "alert_counterfactual": {"evaluated_count": 0, "by_severity": {}, "by_code": {}},
        "factor_ic_multi": {"20d": {"independent_periods": 0}, "60d": {"independent_periods": 0}, "120d": {"independent_periods": 0}},
    }
    rev = generate_rule_based_review(snap)
    assert rev.overall_verdict == "HEALTHY"
    assert any("暂无" in s for s in rev.strengths)


# ---------- P1 #9: Latest LLM report audit ordered by report_period DESC ----------
def test_load_latest_llm_audits_prefers_latest_report_period_over_audited_at(tmp_path):
    sql_p = tmp_path / "s.sqlite"
    init_sqlite(sql_p)
    save_llm_report_audit(
        QuarterlyReportAuditSchema(
            fund_code="000001",
            report_period="2026Q2",
            pos_tone_score=0.8,
            style_drift_risk="LOW",
            summary_zh="2026Q2运作平稳无风险。",
            evidence_quotes=["2026年第二季度组合运作保持稳定。"],
        ),
        db_path=sql_p,
    )
    # Later backfill of an older period (2025Q4) with a veto must NOT override 2026Q2
    save_llm_report_audit(
        QuarterlyReportAuditSchema(
            fund_code="000001",
            report_period="2025Q4",
            pos_tone_score=0.2,
            style_drift_risk="HIGH",
            veto_recommended=True,
            summary_zh="2025Q4存在历史漂移。",
            evidence_quotes=["2025年第四季度风格出现较大幅度切换。"],
        ),
        db_path=sql_p,
    )
    veto_map, audit_map = load_latest_llm_audits(sql_p)
    assert audit_map["000001"]["report_period"] == "2026Q2"
    assert "000001" not in veto_map


# ---------- P1 #10: Scheduler retry sleep honors SIGTERM/_STOP immediately ----------
def test_scheduler_retry_sleep_honors_stop_signal_immediately(monkeypatch):
    monkeypatch.setattr(sched_mod, "_STOP", True)
    with pytest.raises(PipelineCancelled):
        sched_mod._retry_aware_sleep(900.0)


# ---------- P1 #12: Historical trade_date sector strength alignment ----------
def test_market_sectors_supports_historical_trade_date(tmp_path):
    duck_p, sql_p, dates = _seed_synthetic_test_dbs(tmp_path)
    run_daily_engine(duckdb_path=duck_p, sqlite_path=sql_p, top_k=3)
    hist_dt = str(dates[-20])
    latest_dt = str(dates[-1])

    client = TestClient(create_app(sqlite_path=sql_p, duckdb_path=duck_p))
    sec_latest = client.get(f"/api/v1/market/sectors?trade_date={latest_dt}").json()
    sec_hist = client.get(f"/api/v1/market/sectors?trade_date={hist_dt}").json()
    assert len(sec_latest) == 17 and len(sec_hist) == 17
    latest_map = {x["code"]: x["vs_ma60_pct"] for x in sec_latest}
    hist_map = {x["code"]: x["vs_ma60_pct"] for x in sec_hist}
    assert latest_map != hist_map


# ---------- P1 #13: Clear saved LLM API key & URL scheme check ----------
def test_llm_config_clear_api_key_and_url_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_WEB_SETUP", "1")
    for k in ("LLM_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("src.config.LLM_API_KEY", "")

    sql_p = tmp_path / "s.sqlite"
    init_sqlite(sql_p)
    client = TestClient(create_app(sqlite_path=sql_p, duckdb_path=tmp_path / "m.duckdb"))
    assert client.post("/api/v1/auth/setup", json={"password": "strong-test-pass"}).status_code == 200

    r1 = client.post(
        "/api/v1/system/llm-config",
        json={"base_url": "https://api.example.com/v1", "api_key": "sk-secret", "fast_model": "m1", "reasoning_model": "m2"},
    )
    assert r1.status_code == 200 and r1.json()["api_key_configured"] is True

    # Clear saved key explicitly
    r2 = client.post(
        "/api/v1/system/llm-config",
        json={"base_url": "https://api.example.com/v1", "api_key": "", "clear_api_key": True, "fast_model": "m1", "reasoning_model": "m2"},
    )
    assert r2.status_code == 200 and r2.json()["api_key_configured"] is False

    # Reject non-http(s) URLs in /llm-models and /test-llm
    assert client.post("/api/v1/system/llm-models", json={"base_url": "file:///etc/passwd"}).status_code == 400
    assert client.post("/api/v1/system/test-llm", json={"base_url": "ftp://example.com"}).status_code == 400


# ---------- P1 #14: Preview respects MA120 trend & overheated sectors ----------
def test_preview_weight_scheme_respects_ma120_and_overheated_sectors(tmp_path):
    duck_p, sql_p, dates, codes = _seed_review_and_evolution_db(tmp_path, n_days=130)
    latest_dt = str(dates[-1])
    # Mark AI_COMP as overheated in market_thermometer
    scon = get_sqlite_connection(sql_p)
    try:
        scon.execute(
            """
            INSERT INTO market_thermometer
            (trade_date, regime, breadth_60, csi300_ret, csi300_vol_ratio, overheated_sectors_json, created_at)
            VALUES (?, 'OFFENSIVE', 0.65, 0.01, 1.1, '["AI_COMP"]', '2026-06-01T00:00:00Z')
            """,
            (latest_dt,),
        )
        scon.commit()
    finally:
        scon.close()

    prev = preview_weight_scheme((0.3333, 0.3333, 0.3334), duckdb_path=duck_p, sqlite_path=sql_p)
    assert len(prev["simulated_top3"]) == 3
    assert all(x["primary_sector"] != "AI_COMP" for x in prev["simulated_top3"])
    assert all("trend_status" in x for x in prev["simulated_top3"])


# ---------- P2 #15: Auth hardening (setup policy, session invalidation on pw change, rate limiter cap) ----------
def test_auth_setup_weak_password_and_session_invalidated_on_pw_change(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_WEB_SETUP", "1")
    monkeypatch.setattr(auth_mod, "ADMIN_SESSION_SECRET", "fixed-test-secret-123")
    auth_mod.login_limiter.reset()

    sql_p = tmp_path / "s.sqlite"
    app = create_app(sqlite_path=sql_p, duckdb_path=tmp_path / "m.duckdb")
    c1 = TestClient(app)
    c2 = TestClient(app)

    # Weak/short passwords rejected on setup
    assert c1.post("/api/v1/auth/setup", json={"password": "123456"}).status_code == 400
    assert c1.post("/api/v1/auth/setup", json={"password": "password"}).status_code == 400
    assert c1.post("/api/v1/auth/setup", json={"password": "initial-strong-pass"}).status_code == 200

    # Device 2 logs in with initial password
    assert c2.post("/api/v1/auth/login", json={"password": "initial-strong-pass"}).status_code == 200
    assert c2.get("/api/v1/system/integration-status").status_code == 200

    # Device 1 changes password -> Device 1 stays logged in, Device 2's old session cookie is invalidated!
    assert (
        c1.post(
            "/api/v1/auth/change-password",
            json={"current_password": "initial-strong-pass", "new_password": "rotated-strong-pass"},
        ).status_code
        == 200
    )
    assert c1.get("/api/v1/system/integration-status").status_code == 200
    assert c2.get("/api/v1/system/integration-status").status_code == 401

    # LoginRateLimiter enforces max_keys cap
    lim = auth_mod.LoginRateLimiter(max_failures=5, window_sec=300, global_max=100, max_keys=5)
    for i in range(12):
        lim.record_failure(f"10.0.0.{i}")
    assert len(lim._fails) <= 5


# ---------- P2 #16 & #17: Frontend templates & deployment fixes ----------
def test_frontend_templates_audit_fixes(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_WEB_SETUP", "1")
    duck_p, sql_p, _dates = _seed_synthetic_test_dbs(tmp_path)
    run_daily_engine(duckdb_path=duck_p, sqlite_path=sql_p, top_k=3)
    set_sync_health(sql_p, status="error", message="测试同步失败")

    client = TestClient(create_app(sqlite_path=sql_p, duckdb_path=duck_p))

    # base.html has no Google Fonts external link; dashboard topbar keeps error badge
    dash_html = client.get("/").text
    assert "fonts.googleapis.com" not in dash_html
    assert "数据下载失败" in dash_html

    # /vetos URL-encodes query param q containing '+' and '&'
    vetos_html = client.get("/vetos", params={"q": "沪深+A&B", "reason": "ALL"}).text
    assert "q=%E6%B2%AA%E6%B7%B1%2BA%26B" in vetos_html

    # /system passes is_admin=True (unlocked icon), focuses pw-current, uses copyText, and renders gaps in JS
    assert client.post("/api/v1/auth/setup", json={"password": "strong-test-pass"}).status_code == 200
    sys_html = client.get("/system").text
    assert "M7 11V7a5 5 0 0 1 9.9-1" in sys_html  # unlocked padlock path
    assert 'getElementById("pw-current").focus()' in sys_html
    assert "fallbackCopyText" not in sys_html
    assert "证据缺口与限制" in sys_html
    assert "每日简报 / 公告二审 / 季报排雷" in sys_html
