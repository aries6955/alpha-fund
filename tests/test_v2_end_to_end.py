"""Comprehensive v2.0 End-to-End Test Suite: Quant, Vetos, Alerts, LLM Schema, Slow Evolution, and FastAPI Web."""
from __future__ import annotations

from datetime import date, datetime, timedelta
import json
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.data.calendar import is_a_share_trading_day
from src.db.duckdb_client import get_duckdb_connection, init_duckdb
from src.db.sqlite_client import get_sqlite_connection, init_sqlite
from src.evolution.slow_evolve import compute_causal_rolling_icir_weights, register_evolution_candidate
from src.llm.report_auditor import QuarterlyReportAuditSchema, save_llm_report_audit
from src.pipeline.daily_run import run_daily_engine
from src.pipeline.scheduler import next_run_datetime
from src.quant.thermometer import ThermometerSnapshot, compute_market_thermometer
from src.quant.universe import filter_high_equity_by_causal_vol, is_clean_active_equity_name
from src.quant.veto_and_alerts import csrc_2026_fee_tier_hint, evaluate_tracked_fund_alerts
from src.web.app import create_app


def _seed_synthetic_test_dbs(tmp_path):
    """Build isolated temporary DuckDB + SQLite databases strictly inside pytest tmp_path (zero prod mock)."""
    duck_p = tmp_path / "test_market.duckdb"
    sql_p = tmp_path / "test_state.sqlite"
    init_duckdb(duck_p)
    init_sqlite(sql_p)

    rng = np.random.default_rng(42)
    n_days = 270
    dates = pd.bdate_range("2025-01-02", periods=n_days).date

    # 1. Seed all 17 equity sectors + CSI 300 benchmark
    idx_rows = []
    from src.config import BOND_PROXY_CODE, SECTOR_CODES

    sectors = [sc for sc in SECTOR_CODES if sc != BOND_PROXY_CODE]
    sec_rets = {}
    for sc in sectors:
        r = rng.normal(0.0004, 0.015, size=n_days)
        sec_rets[sc] = r
        px = 1000.0 * np.cumprod(1.0 + r)
        vol = rng.uniform(1e8, 2e8, size=n_days)
        for i, d in enumerate(dates):
            idx_rows.append((sc, sc, "SECTOR", d, float(px[i]), float(r[i]), float(vol[i]), float(px[i] * vol[i]), float(vol[i] / 1e8)))

    bm_r = rng.normal(0.0002, 0.011, size=n_days)
    bm_px = 3800.0 * np.cumprod(1.0 + bm_r)
    bm_v = rng.uniform(2e8, 3e8, size=n_days)
    for i, d in enumerate(dates):
        idx_rows.append(("sh000300", "沪深300", "BENCHMARK", d, float(bm_px[i]), float(bm_r[i]), float(bm_v[i]), float(bm_px[i] * bm_v[i]), 1.0))

    # 2. Seed 22 clean active funds (20 high-vol >= 12% + 2 pseudo-bond < 5%)
    nav_rows = []
    meta_rows = []
    for k in range(22):
        code = f"00{k+1:04d}"
        is_pseudo_bond = k >= 20
        name = f"测试伪债灵活{k}" if is_pseudo_bond else f"测试优选主动{k+1}"
        meta_rows.append((code, name, "混合型-偏股" if not is_pseudo_bond else "混合型-灵活", "2026-01-01T00:00:00Z"))
        if is_pseudo_bond:
            r = rng.normal(0.0001, 0.002, size=n_days)  # ~3% ann vol -> must be filtered out
        else:
            base_sec = sec_rets[sectors[k % len(sectors)]]
            alpha_daily = (0.0005 if k < 5 else 0.0000)
            r = 0.75 * base_sec + rng.normal(alpha_daily, 0.009, size=n_days)
        nav = np.cumprod(1.0 + r)
        for i, d in enumerate(dates):
            nav_rows.append((code, d, float(nav[i]), float(nav[i]), 0.0, 1.0, float(nav[i]), float(r[i])))

    dcon = get_duckdb_connection(duck_p, read_only=False)
    try:
        dcon.executemany("INSERT INTO index_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", idx_rows)
        dcon.executemany("INSERT INTO fund_nav_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?)", nav_rows)
    finally:
        dcon.close()

    scon = get_sqlite_connection(sql_p)
    try:
        scon.executemany(
            "INSERT INTO fund_meta (fund_code, fund_name, fund_type, updated_at) VALUES (?, ?, ?, ?)",
            meta_rows,
        )
        scon.commit()
    finally:
        scon.close()
    return duck_p, sql_p, dates


def test_universe_filter_and_pseudo_bond_cleaner():
    assert is_clean_active_equity_name("易方达蓝筹精选混合", "混合型-偏股") is True
    assert is_clean_active_equity_name("华夏沪深300ETF联接A", "指数型") is False
    assert is_clean_active_equity_name("广发纯债债券A", "债券型") is False
    assert is_clean_active_equity_name("易方达蓝筹精选混合C", "混合型-偏股") is False

    rng = np.random.default_rng(7)
    ret = pd.DataFrame(
        {
            "HIGH_EQ": rng.normal(0.0, 0.015, 250),  # ~23% ann vol
            "PSEUDO_BOND": rng.normal(0.0, 0.003, 250),  # ~4.6% ann vol
        }
    )
    elig, vols = filter_high_equity_by_causal_vol(ret, min_ann_vol=0.12)
    assert bool(elig["HIGH_EQ"]) is True
    assert bool(elig["PSEUDO_BOND"]) is False
    assert vols["HIGH_EQ"] >= 0.12


def test_llm_schema_rejects_empty_quotes():
    with pytest.raises(Exception):
        QuarterlyReportAuditSchema(
            fund_code="000001",
            report_period="2026Q3",
            pos_tone_score=0.7,
            style_drift_risk="LOW",
            summary_zh="总结内容足够长",
            evidence_quotes=["   "],
        )

    valid = QuarterlyReportAuditSchema(
        fund_code="000001",
        report_period="2026Q3",
        pos_tone_score=0.75,
        profitable_investor_ratio=0.62,
        style_drift_risk="HIGH",
        summary_zh="季报显示重仓风格从医药大幅漂移至算力。",
        evidence_quotes=["本报告期大幅减持医药板块，转向人工智能算力基础设施。"],
    )
    assert valid.triggers_hard_veto() is True


def test_layer4_causal_icir_weight_bounds():
    rng = np.random.default_rng(123)
    T, N = 260, 40
    nav = np.cumprod(1.0 + rng.normal(0.0002, 0.012, size=(T, N)), axis=0)
    masks = np.ones((T, N), dtype=bool)
    fhist = {"z_fit_etf": {}, "z_peer_resid": {}, "z_inv_dda": {}}
    for t in range(20, 140, 20):
        fhist["z_fit_etf"][t] = rng.normal(0, 1, N)
        fhist["z_peer_resid"][t] = rng.normal(0, 1, N)
        fhist["z_inv_dda"][t] = rng.normal(0, 1, N)
    w = compute_causal_rolling_icir_weights(fhist, nav, masks, as_of_idx=259, horizon_td=120, min_periods=4)
    assert len(w) == 3
    assert abs(sum(w) - 1.0) < 1e-3
    assert all(0.19 <= x <= 0.51 for x in w)


def test_fee_tier_hints():
    assert "1.5%" in csrc_2026_fee_tier_hint(3)
    assert "1.0%" in csrc_2026_fee_tier_hint(15)
    assert "0.5%" in csrc_2026_fee_tier_hint(90)
    assert "0%" in csrc_2026_fee_tier_hint(185)


def test_market_weak_alert_not_emitted_on_day_zero():
    defensive = ThermometerSnapshot(
        trade_date="2026-12-29",
        regime="DEFENSIVE",
        breadth_60=0.22,
        csi300_ret=-0.005,
        csi300_vol_ratio=0.9,
        overheated_sectors=[],
    )
    row_day0 = {"fund_code": "000001", "fund_name": "测试基金", "first_rec_date": "2026-12-29"}
    lvl0, alerts0 = evaluate_tracked_fund_alerts(
        row_day0, date(2026, 12, 29), {"rank_pct": 0.10, "primary_sector": "AI_COMP"}, defensive, {}, {}, set()
    )
    assert lvl0 == "GREEN"
    assert alerts0 == []

    row_day3 = {"fund_code": "000001", "fund_name": "测试基金", "first_rec_date": "2026-12-26"}
    lvl3, alerts3 = evaluate_tracked_fund_alerts(
        row_day3, date(2026, 12, 29), {"rank_pct": 0.10, "primary_sector": "AI_COMP"}, defensive, {}, {}, set()
    )
    assert lvl3 == "YELLOW"
    assert any(a["alert_code"] == "ALERT_MARKET_WEAK" for a in alerts3)


def test_trade_calendar_cache_and_scheduler_next_run(tmp_path):
    cache = tmp_path / "trade_dates.json"
    cache.write_text(
        json.dumps({"updated_at": "2026-12-30", "dates": ["2026-12-29", "2026-12-30", "2026-12-31"]}),
        encoding="utf-8",
    )
    assert is_a_share_trading_day(date(2026, 12, 30), cache_path=cache, allow_network=False) is True
    assert is_a_share_trading_day(date(2026, 12, 27), cache_path=cache, allow_network=False) is False

    tz = ZoneInfo("Asia/Shanghai")
    nxt_same = next_run_datetime(21, 30, now=datetime(2026, 12, 30, 15, 0, tzinfo=tz))
    assert nxt_same.date() == date(2026, 12, 30) and nxt_same.hour == 21 and nxt_same.minute == 30
    nxt_next = next_run_datetime(21, 30, now=datetime(2026, 12, 30, 22, 0, tzinfo=tz))
    assert nxt_next.date() == date(2026, 12, 31) and nxt_next.hour == 21 and nxt_next.minute == 30


def test_full_pipeline_and_web_app_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_WEB_SETUP", "1")
    duck_p, sql_p, dates = _seed_synthetic_test_dbs(tmp_path)
    last_dt = dates[-1]

    # Inject a real CAP_LIMIT event on fund 000002 and an LLM hard veto on fund 000003
    events_df = pd.DataFrame(
        [
            {"fund_code": "000002", "date": str(last_dt - timedelta(days=5)), "event": "CAP_LIMIT", "title": "关于暂停大额申购的公告"},
        ]
    )
    save_llm_report_audit(
        QuarterlyReportAuditSchema(
            fund_code="000003",
            report_period="2026Q3",
            pos_tone_score=0.35,
            style_drift_risk="HIGH",
            veto_recommended=True,
            summary_zh="重仓风格剧烈漂移，建议拦截。",
            evidence_quotes=["本季度组合彻底退出原有消费主线并切入高波动题材股。"],
        ),
        db_path=sql_p,
    )

    # Run daily recommendation & tracking pipeline
    res = run_daily_engine(duckdb_path=duck_p, sqlite_path=sql_p, events_df=events_df, top_k=3)
    assert res["eligible_count"] == 20  # 2 pseudo-bond funds stripped!
    assert len(res["recommendations"]) == 3
    rec_codes = [r["fund_code"] for r in res["recommendations"]]
    assert "000002" not in rec_codes  # Vetoed by CAP_LIMIT
    assert "000003" not in rec_codes  # Vetoed by LLM_REPORT_VETO
    assert res["veto_count"] >= 2

    # Register a Layer 4 candidate evolution version (inactive initially)
    register_evolution_candidate(
        version_id="v2.1.0-icir",
        weights=(0.22, 0.46, 0.32),
        pbo_score=0.34,
        spa_pvalue=0.18,
        notes="Quarterly ICIR update",
        activate=False,
        db_path=sql_p,
    )

    # Test FastAPI Web App (all 4 HTML pages + all 10 REST API endpoints)
    app = create_app(sqlite_path=sql_p, duckdb_path=duck_p)
    client = TestClient(app)

    # Public pages work without login
    for page_url in ["/", "/tracking", "/vetos", "/system"]:
        resp = client.get(page_url)
        assert resp.status_code == 200
        assert "基金推荐与预警" in resp.text

    # Before password is set, /system prompts for first-time setup and mutating APIs are blocked (403)
    assert "首次设置管理密码" in client.get("/system").text
    assert client.post("/api/v1/evolution/activate/v2.1.0-icir").status_code == 403
    assert client.get("/api/v1/system/job-status").status_code == 403

    # First-time password setup sets HttpOnly session cookie
    assert client.post("/api/v1/auth/setup", json={"password": "123"}).status_code == 422
    assert client.post("/api/v1/auth/setup", json={"password": "12345"}).status_code == 400
    assert client.post("/api/v1/auth/setup", json={"password": "strong-test-pass"}).status_code == 200
    assert client.get("/api/v1/auth/status").json()["authenticated"] is True
    assert "数据更新与重新推荐" in client.get("/system").text

    h = client.get("/api/v1/health").json()
    assert h["status"] == "ok"
    assert h["eligible_fund_count"] == 20
    assert h["active_tracked_count"] == 3

    dash = client.get("/api/v1/dashboard").json()
    assert len(dash["recommendations"]) == 3
    assert dash["thermometer"]["regime"] in {"OFFENSIVE", "BREAKOUT_UNLOCK", "DEFENSIVE"}

    latest_recs = client.get("/api/v1/recommendations/latest").json()
    assert len(latest_recs) == 3

    tracked = client.get("/api/v1/tracking").json()
    assert len(tracked) == 3
    first_fc = tracked[0]["fund_code"]

    detail = client.get(f"/api/v1/tracking/{first_fc}").json()
    assert detail["fund"]["fund_code"] == first_fc
    assert len(detail["nav_series"]) >= 1

    # Archive & restore (authenticated)
    arch = client.post(f"/api/v1/tracking/{first_fc}/archive", json={"status": "ARCHIVED"}).json()
    assert arch["status"] == "ARCHIVED"
    assert len(client.get("/api/v1/tracking?status=ACTIVE").json()) == 2
    client.post(f"/api/v1/tracking/{first_fc}/archive", json={"status": "ACTIVE"})

    vetos = client.get("/api/v1/vetos").json()
    assert len(vetos) >= 2
    alerts = client.get("/api/v1/alerts").json()
    assert isinstance(alerts, list)

    # Activate & rollback evolution version (authenticated)
    vers = client.get("/api/v1/evolution/versions").json()
    assert len(vers) == 2
    act = client.post("/api/v1/evolution/activate/v2.1.0-icir").json()
    assert act["is_active"] is True
    assert client.get("/api/v1/health").json()["active_evolution_version"] == "v2.1.0-icir"

    # Control center & market sector chart endpoints
    assert client.get("/api/v1/system/job-status").json()["status"] in {"idle", "running", "success", "error"}
    integ = client.get("/api/v1/system/integration-status").json()
    assert "is_today_trading_day" in integ and "scheduler_hour" in integ
    sectors = client.get("/api/v1/market/sectors").json()
    assert isinstance(sectors, list) and len(sectors) >= 1

    bad_evo = client.post(
        "/api/v1/evolution/create",
        json={"version_id": "bad-w", "w_fit_etf": 0.80, "w_peer_resid": 0.10, "w_inv_dda": 0.10},
    )
    assert bad_evo.status_code == 422

    bad_id = client.post(
        "/api/v1/evolution/create",
        json={"version_id": "bad'id);alert(1)//", "w_fit_etf": 0.30, "w_peer_resid": 0.30, "w_inv_dda": 0.40},
    )
    assert bad_id.status_code == 422

    # Ensure optional `arch` doesn't break importing gates.py
    from src.evolution.gates import deflated_sharpe_ratio
    assert 0.0 <= deflated_sharpe_ratio(np.random.default_rng(1).normal(0, 0.01, 100), n_trials=5) <= 1.0

    ok_evo = client.post(
        "/api/v1/evolution/create",
        json={"version_id": "steady-test", "w_fit_etf": 0.25, "w_peer_resid": 0.25, "w_inv_dda": 0.50, "activate": True},
    )
    assert ok_evo.status_code == 200
    assert ok_evo.json()["is_active"] is True
    assert client.get("/api/v1/health").json()["active_evolution_version"] == "steady-test"

    # AI / rule-based post-mortem review flow (authenticated)
    rev = client.post("/api/v1/reviews/run", json={"lookback_days": 90, "use_llm": False})
    assert rev.status_code == 200
    rev_data = rev.json()
    assert rev_data["overall_verdict"] == "INSUFFICIENT_DATA"  # 1 day < 20d min sample
    assert rev_data["user_decision"] == "PENDING"
    rev_id = rev_data["review_id"]
    assert len(client.get("/api/v1/reviews").json()) == 1
    dec = client.post(f"/api/v1/reviews/{rev_id}/decision", json={"decision": "DEFERRED", "note": "先跑满60天"})
    assert dec.status_code == 200 and dec.json()["user_decision"] == "DEFERRED"
    assert "AI 复盘与推荐逻辑体检" in client.get("/system").text

    # Logout locks /system and mutating APIs (401)
    assert client.post("/api/v1/auth/logout").status_code == 200
    assert "控制中心需要验证密码" in client.get("/system").text
    assert client.post("/api/v1/evolution/activate/v2.0.0-equal").status_code == 401
    assert client.post("/api/v1/reviews/run", json={"lookback_days": 90}).status_code == 401
    assert client.post("/api/v1/auth/login", json={"password": "wrong-password"}).status_code == 401
    assert client.post("/api/v1/auth/login", json={"password": "strong-test-pass"}).status_code == 200
    assert "数据更新与重新推荐" in client.get("/system").text

    # Verify plain-Chinese AmberFund Plan B labels render on public pages
    dash_html = client.get("/").text
    assert "今日推荐工作台" in dash_html
    assert "市场温度计" in dash_html
    assert "复制" in dash_html
    assert "17 行业相对 60 日均线强弱榜" in dash_html
    assert "避雷记录" in client.get("/vetos?q=000").text


def test_evolution_create_projects_weights_into_bounds(tmp_path, monkeypatch):
    from src.web import auth as auth_mod

    _seed_synthetic_test_dbs(tmp_path)
    sql_p = tmp_path / "test_state.sqlite"
    duck_p = tmp_path / "test_market.duckdb"
    monkeypatch.setattr(auth_mod, "ADMIN_PASSWORD", "a-real-strong-password")
    auth_mod.login_limiter.reset()
    app = create_app(sqlite_path=sql_p, duckdb_path=duck_p)
    client = TestClient(app)
    assert client.post("/api/v1/auth/login", json={"password": "a-real-strong-password"}).status_code == 200
    resp = client.post(
        "/api/v1/evolution/create",
        json={"version_id": "bound-norm", "w_fit_etf": 0.20, "w_peer_resid": 0.20, "w_inv_dda": 0.50},
    )
    assert resp.status_code == 200
    data = resp.json()
    ws = [data["w_fit_etf"], data["w_peer_resid"], data["w_inv_dda"]]
    assert all(0.20 <= x <= 0.50 for x in ws), ws
    assert abs(sum(ws) - 1.0) < 1e-3, ws


def test_tracked_fund_missing_nav_emits_red_alert(tmp_path):
    duck_p, sql_p, _dates = _seed_synthetic_test_dbs(tmp_path)
    first = run_daily_engine(duckdb_path=duck_p, sqlite_path=sql_p, top_k=3)
    rec_code = first["recommendations"][0]["fund_code"]

    con = get_duckdb_connection(duck_p, read_only=False)
    try:
        con.execute("DELETE FROM fund_nav_daily WHERE fund_code = ?", [rec_code])
    finally:
        con.close()

    second = run_daily_engine(duckdb_path=duck_p, sqlite_path=sql_p, top_k=3)
    alerts = second["alerts"]
    assert any(
        a["fund_code"] == rec_code and a["alert_code"] == "ALERT_NAV_MISSING" and a["severity"] == "RED"
        for a in alerts
    ), alerts
