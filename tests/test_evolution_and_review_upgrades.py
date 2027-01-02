"""Tests for P0/P1/P2 upgrades: AI Reviewer statistics/memory/alerts & Layer 4 Slow Evolution + What-If Preview."""
from __future__ import annotations

from datetime import date, timedelta
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.config import BENCHMARK_CODE
from src.db.duckdb_client import get_duckdb_connection, init_duckdb
from src.db.sqlite_client import get_sqlite_connection, init_sqlite, list_system_logs
from src.evolution.ai_reviewer import (
    _compute_counterfactual_alerts,
    _compute_counterfactual_vetos,
    _compute_factor_ic_multi,
    build_review_snapshot,
    format_review_for_ai,
    generate_rule_based_review,
    run_and_save_project_review,
    update_review_decision,
)
from src.evolution.gates import (
    cscv_pbo_score,
    evaluate_evolution_gates,
    stationary_bootstrap_spa_pvalue,
)
from src.evolution.slow_evolve import (
    delete_evolution_version,
    preview_weight_scheme,
    register_evolution_candidate,
    run_offline_slow_evolution,
)
from src.web.app import create_app


def _seed_review_and_evolution_db(tmp_path, n_days: int = 130, n_funds: int = 24):
    """Build isolated DuckDB + SQLite fixture with known forward returns, scores, vetos, and alerts."""
    duck_p = tmp_path / "market.duckdb"
    sql_p = tmp_path / "state.sqlite"
    init_duckdb(duck_p)
    init_sqlite(sql_p)

    rng = np.random.default_rng(2026)
    dates = [d.date() for d in pd.bdate_range("2026-01-05", periods=n_days)]

    # Benchmark flat +0.02%/day
    bm_px = 4000.0 * np.cumprod(1.0 + np.full(n_days, 0.0002))
    idx_rows = [
        (BENCHMARK_CODE, "沪深300", "BENCHMARK", d, float(bm_px[i]), 0.0002, 1e8, float(bm_px[i] * 1e8), 1.0)
        for i, d in enumerate(dates)
    ]

    # Funds: F00..F23 where higher index has deterministic drift for predictable IC & counterfactuals
    nav_rows = []
    meta_rows = []
    codes = [f"10{k:04d}" for k in range(n_funds)]
    for k, fc in enumerate(codes):
        meta_rows.append((fc, f"测试主动基{k:02d}", "混合型-偏股", 1, 0.22, "2026-06-01T00:00:00Z"))
        if fc == "100000":
            # Vetoed/Alerted crash fund: drops sharply after day 25
            r = np.where(np.arange(n_days) > 25, -0.006, 0.001)
        elif fc == "100001":
            # Strong winner fund
            r = np.full(n_days, 0.003)
        else:
            # Drift correlated with k so a factor aligned with k has positive IC
            drift = -0.001 + (k / max(n_funds - 1, 1)) * 0.003
            r = rng.normal(drift, 0.003, size=n_days)
        nav = np.cumprod(1.0 + r)
        for i, d in enumerate(dates):
            nav_rows.append((fc, d, float(nav[i]), float(nav[i]), 0.0, 1.0, float(nav[i]), float(r[i])))

    # Comp3 daily scores on every trading day (z_fit_etf correlates positively with k, z_peer_resid negatively on early days)
    score_rows = []
    for i, d in enumerate(dates):
        for k, fc in enumerate(codes):
            z_fit = (k - n_funds / 2.0) / (n_funds / 4.0)
            z_peer = -0.5 * z_fit + rng.normal(0, 0.2)
            z_dd = 0.3 * z_fit + rng.normal(0, 0.1)
            comp3 = (z_fit + z_peer + z_dd) / 3.0
            rank_pct = 1.0 - (k + 0.5) / n_funds
            psec = ["AI_COMP", "PHARMA", "SEMI_ELEC", "CONSUMER"][k % 4]
            score_rows.append((d, fc, 0.22, z_fit * 0.1, z_peer * 0.1, -0.05, float(z_fit), float(z_peer), float(z_dd), float(comp3), float(rank_pct), psec))

    dcon = get_duckdb_connection(duck_p, read_only=False)
    try:
        dcon.executemany("INSERT INTO index_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", idx_rows)
        dcon.executemany("INSERT INTO fund_nav_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?)", nav_rows)
        dcon.executemany("INSERT INTO comp3_scores_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", score_rows)
    finally:
        dcon.close()

    scon = get_sqlite_connection(sql_p)
    try:
        scon.executemany(
            "INSERT INTO fund_meta (fund_code, fund_name, fund_type, is_eligible, latest_vol_242, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            meta_rows,
        )
        scon.commit()
    finally:
        scon.close()

    return duck_p, sql_p, dates, codes


def test_p0_period_filtered_performance_and_fixed_horizon_and_prompt_path(tmp_path):
    duck_p, sql_p, dates, codes = _seed_review_and_evolution_db(tmp_path, n_days=100)
    old_dt = str(dates[5])
    recent_dt = str(dates[-5])

    scon = get_sqlite_connection(sql_p)
    try:
        # Old recommendation (version v2.0.0-equal) vs Recent recommendation (version v2.1.0-custom)
        scon.execute(
            """
            INSERT INTO daily_recommendations (
                trade_date, rank, role, fund_code, fund_name, comp3_score,
                z_fit_etf, z_peer_resid, z_inv_dda, consecutive_days,
                primary_sector, evolution_version, created_at
            ) VALUES (?, 1, 'PRIMARY', '100001', '测试主动基01', 1.2, 1.0, 1.0, 1.0, 1, 'AI_COMP', 'v2.0.0-equal', '2026-01-10T00:00:00Z')
            """,
            (old_dt,),
        )
        scon.execute(
            """
            INSERT INTO daily_recommendations (
                trade_date, rank, role, fund_code, fund_name, comp3_score,
                z_fit_etf, z_peer_resid, z_inv_dda, consecutive_days,
                primary_sector, evolution_version, created_at
            ) VALUES (?, 1, 'PRIMARY', '100002', '测试主动基02', 1.1, 0.8, 0.8, 0.8, 1, 'PHARMA', 'v2.1.0-custom', '2026-05-20T00:00:00Z')
            """,
            (recent_dt,),
        )
        scon.execute(
            """
            INSERT INTO tracked_funds (
                fund_code, fund_name, first_rec_date, last_rec_date, rec_count,
                first_rec_nav, latest_nav, cum_return_since_rec, excess_vs_csi300,
                latest_rank_pct, alert_level, status, updated_at
            ) VALUES
            ('100001', '测试主动基01', ?, ?, 1, 1.0, 1.30, 0.30, 0.25, 0.10, 'GREEN', 'ACTIVE', '2026-05-20T00:00:00Z'),
            ('100002', '测试主动基02', ?, ?, 1, 1.0, 0.95, -0.05, -0.06, 0.20, 'GREEN', 'ACTIVE', '2026-05-20T00:00:00Z')
            """,
            (old_dt, old_dt, recent_dt, recent_dt),
        )
        scon.commit()
    finally:
        scon.close()

    snap_30 = build_review_snapshot(duckdb_path=duck_p, sqlite_path=sql_p, lookback_days=30)
    snap_all = build_review_snapshot(duckdb_path=duck_p, sqlite_path=sql_p, lookback_days=0)

    # 30-day window should only include 100002 (-6% excess), NOT 100001 (+25% excess)
    assert snap_30["performance"]["fund_count"] == 1
    assert snap_30["performance"]["avg_excess_vs_csi300_pct"] == -6.0
    assert snap_all["performance"]["fund_count"] == 2
    assert snap_all["performance"]["avg_excess_vs_csi300_pct"] == 9.5

    # Fixed horizon 20d/60d and per-version attribution should be populated for full history
    assert snap_all["performance"]["fixed_horizon"]["20d"]["evaluated_count"] == 1
    assert snap_all["performance"]["fixed_horizon"]["60d"]["evaluated_count"] == 1
    assert snap_all["performance"]["fixed_horizon"]["20d"]["avg_excess_pct"] > 0
    assert set(snap_all["performance"]["by_evolution_version"].keys()) == {"v2.0.0-equal", "v2.1.0-custom"}

    # Verify prompt no longer references nonexistent src/quant/factors.py
    rev = run_and_save_project_review(duckdb_path=duck_p, sqlite_path=sql_p, lookback_days=0, use_llm=False)
    exported = format_review_for_ai(rev)
    assert "src/quant/factors.py" not in exported
    assert "src/quant/comp3.py" in exported


def test_p0_veto_deduplication_and_rule_matched_horizons(tmp_path):
    duck_p, _sql_p, dates, _codes = _seed_review_and_evolution_db(tmp_path, n_days=100)
    # 10 consecutive CAP_LIMIT logs for same fund 100000 -> must dedupe to 1 unique event!
    veto_rows = [
        {"trade_date": str(dates[25 + i]), "fund_code": "100000", "veto_reason": "CAP_LIMIT"}
        for i in range(10)
    ]
    veto_rows.append({"trade_date": str(dates[25]), "fund_code": "100000", "veto_reason": "GUOXIN_CROWD"})
    veto_rows.append({"trade_date": str(dates[25]), "fund_code": "100000", "veto_reason": "SELF_BUY"})

    cf = _compute_counterfactual_vetos(duck_p, veto_rows)
    assert cf["unique_event_mode"] is True
    assert cf["raw_log_count"] == 12
    assert cf["by_reason"]["CAP_LIMIT"]["count"] == 1
    assert cf["by_reason"]["CAP_LIMIT"]["raw_log_count"] == 10
    assert cf["by_reason"]["CAP_LIMIT"]["horizon_td"] == 20
    assert cf["by_reason"]["GUOXIN_CROWD"]["horizon_td"] == 10
    assert cf["by_reason"]["SELF_BUY"]["horizon_td"] == 40
    # 100000 drops sharply after day 25 -> veto prevented negative excess!
    assert cf["by_reason"]["CAP_LIMIT"]["avg_excess_pct"] < -5.0
    assert cf["by_reason"]["SELF_BUY"]["avg_excess_pct"] < -10.0


def test_p0_multi_horizon_non_overlapping_ic_blocks_premature_weight_advice(tmp_path):
    duck_p, sql_p, dates, _codes = _seed_review_and_evolution_db(tmp_path, n_days=75)
    ic_multi = _compute_factor_ic_multi(duck_p, period_start=None, horizons=(20, 60, 120))
    # 75 days: 20d has ~54 evaluated daily dates, but only ~3 strictly non-overlapping independent periods!
    assert ic_multi["20d"]["evaluated_dates"] >= 40
    assert ic_multi["20d"]["independent_periods"] <= 3
    assert ic_multi["20d"]["factors"]["z_fit_etf"]["mean_ic"] > 0.5
    assert ic_multi["20d"]["factors"]["z_peer_resid"]["mean_ic"] < -0.2

    # Even with negative 20d IC on z_peer_resid across 40+ overlapping days, independent_periods < 6 -> must NOT advise lowering weights!
    snap = build_review_snapshot(duckdb_path=duck_p, sqlite_path=sql_p, lookback_days=0)
    snap["sample_days"] = 30
    snap["eligible_fund_count"] = 600
    rep = generate_rule_based_review(snap)
    assert not any(s.category == "FACTOR_WEIGHT" for s in rep.suggestions)
    assert rep.sample_warning is not None and "独立周期" in rep.sample_warning


def test_p1_alert_counterfactual_and_prior_decisions_loop(tmp_path):
    duck_p, sql_p, dates, _codes = _seed_review_and_evolution_db(tmp_path, n_days=90)
    # Emit 4 distinct RED alerts (spread across funds/codes) where fund 100000 crashes
    alert_rows = [
        {"trade_date": str(dates[25]), "fund_code": "100000", "alert_code": "ALERT_CAP_LIMIT", "severity": "RED"},
        {"trade_date": str(dates[26]), "fund_code": "100000", "alert_code": "ALERT_CAP_LIMIT", "severity": "RED"},  # duplicate within cooldown
        {"trade_date": str(dates[25]), "fund_code": "100000", "alert_code": "ALERT_CROWDING", "severity": "RED"},
        {"trade_date": str(dates[25]), "fund_code": "100000", "alert_code": "ALERT_SELF_BUY", "severity": "RED"},
        {"trade_date": str(dates[25]), "fund_code": "100001", "alert_code": "ALERT_MARKET_WEAK", "severity": "YELLOW"},
    ]
    acf = _compute_counterfactual_alerts(duck_p, alert_rows)
    assert acf["raw_log_count"] == 5
    assert acf["by_code"]["ALERT_CAP_LIMIT"]["count"] == 1  # deduplicated
    assert acf["by_code"]["ALERT_CROWDING"]["horizon_td"] == 10
    assert acf["by_code"]["ALERT_SELF_BUY"]["horizon_td"] == 40
    assert acf["by_severity"]["RED"]["count"] == 3
    assert acf["by_severity"]["RED"]["avg_excess_pct"] < -5.0
    assert acf["by_severity"]["RED"]["avg_max_drawdown_pct"] < -5.0

    # Prior human decision flows into subsequent review snapshot
    rev1 = run_and_save_project_review(duckdb_path=duck_p, sqlite_path=sql_p, lookback_days=90, use_llm=False)
    update_review_decision(rev1["review_id"], decision="DEFERRED", note="等攒满季度再调", sqlite_path=sql_p)
    snap2 = build_review_snapshot(duckdb_path=duck_p, sqlite_path=sql_p, lookback_days=90)
    assert len(snap2["prior_decisions"]) == 1
    assert snap2["prior_decisions"][0]["decision"] == "DEFERRED"
    assert snap2["prior_decisions"][0]["note"] == "等攒满季度再调"


def test_p2_gates_and_offline_slow_evolution_and_whatif_preview(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_WEB_SETUP", "1")
    duck_p, sql_p, dates, _codes = _seed_review_and_evolution_db(tmp_path, n_days=130)

    # 1. Statistical gates unit verification
    rng = np.random.default_rng(9)
    strong_diff = np.array([0.04, 0.035, 0.05, 0.03, 0.045, 0.038, 0.042, 0.031])
    assert stationary_bootstrap_spa_pvalue(strong_diff) < 0.05
    noise_diff = np.array([-0.02, 0.01, -0.015, 0.005, -0.01, 0.002, -0.008, 0.001])
    assert stationary_bootstrap_spa_pvalue(noise_diff) > 0.50

    # CSCV PBO: when candidate 0 dominates in every block, PBO should be low
    mat_good = np.column_stack([
        np.full(8, 0.05) + rng.normal(0, 0.002, 8),
        rng.normal(0.0, 0.01, (8, 5)),
    ])
    assert cscv_pbo_score(mat_good, n_slices=8) <= 0.25

    gates_res = evaluate_evolution_gates(mat_good[:, 0], mat_good[:, 1], mat_good)
    assert gates_res["passed"] is True

    # 2. Offline slow evolution CLI runner (using 20d horizon so 130 days yields 5+ non-overlapping periods)
    evo_res = run_offline_slow_evolution(
        duckdb_path=duck_p,
        sqlite_path=sql_p,
        horizon_td=20,
        min_periods=4,
        register=True,
        version_id="v-icir-test",
    )
    assert evo_res["ok"] is True
    assert evo_res["n_periods"] >= 4
    assert evo_res["registered"] is True
    assert evo_res["registered_row"]["is_active"] == 0  # MUST await human approval
    assert evo_res["registered_row"]["pbo_score"] is not None
    assert evo_res["registered_row"]["spa_pvalue"] is not None
    w = evo_res["candidate_weights"]
    assert all(0.20 <= x <= 0.50 for x in w.values())
    # z_fit_etf has highest positive IC -> should get higher weight than z_peer_resid
    assert w["w_fit_etf"] >= w["w_peer_resid"]

    # 3. What-If preview & safe deletion + Control Center UI check
    prev = preview_weight_scheme((0.45, 0.25, 0.30), duckdb_path=duck_p, sqlite_path=sql_p)
    assert prev["trade_date"] == str(dates[-1])
    assert len(prev["simulated_top3"]) == 3
    assert prev["was_adjusted"] is False

    # Protected baseline cannot be deleted
    ok_del_base, _ = delete_evolution_version("v2.0.0-equal", db_path=sql_p)
    assert ok_del_base is False

    # Test API endpoints + UI rendering (alerts distribution fix, PBO/SPA badges, preview, delete, clickable review history)
    scon = get_sqlite_connection(sql_p)
    try:
        scon.execute(
            """
            INSERT INTO turning_point_alerts (
                trade_date, fund_code, fund_name, alert_code, severity,
                title, detail, days_since_first_rec, fee_tier_hint, created_at
            ) VALUES (?, '100000', '测试主动基00', 'ALERT_CAP_LIMIT', 'RED', '红灯', '限购', 10, '7-29天', '2026-06-01T00:00:00Z')
            """,
            (str(dates[-1]),),
        )
        scon.commit()
    finally:
        scon.close()

    client = TestClient(create_app(sqlite_path=sql_p, duckdb_path=duck_p))
    assert client.post("/api/v1/auth/setup", json={"password": "strong-test-pass"}).status_code == 200

    # Preview endpoint
    p_resp = client.post(
        "/api/v1/evolution/preview",
        json={"w_fit_etf": 0.20, "w_peer_resid": 0.20, "w_inv_dda": 0.50},
    )
    assert p_resp.status_code == 200
    p_data = p_resp.json()
    assert p_data["was_adjusted"] is True
    assert len(p_data["simulated_top3"]) == 3

    # Create logs to system_logs & delete removes inactive version
    c_resp = client.post(
        "/api/v1/evolution/create",
        json={"version_id": "temp-scheme", "w_fit_etf": 0.30, "w_peer_resid": 0.30, "w_inv_dda": 0.40, "activate": False},
    )
    assert c_resp.status_code == 200
    assert any("temp-scheme" in l["title"] for l in list_system_logs(sql_p, category="EVOLUTION"))

    assert client.delete("/api/v1/evolution/v2.0.0-equal").status_code == 400
    assert client.delete("/api/v1/evolution/temp-scheme").status_code == 200

    # Run 2 reviews so history table renders with clickable rows + Chinese alert distribution
    r1 = client.post("/api/v1/reviews/run", json={"lookback_days": 90, "use_llm": False})
    r2 = client.post("/api/v1/reviews/run", json={"lookback_days": 30, "use_llm": False})
    assert r1.status_code == 200 and r2.status_code == 200

    html = client.get("/system").text
    assert "PBO" in html and "SPA" in html
    assert "试算预览" in html
    assert "反转预警准不准" in html
    assert "各权重方案表现归因" in html
    assert "红灯·限购反转" in html  # Chinese alert code label instead of broken RED/YELLOW lookup
    assert "loadReviewDetail" in html


def test_clear_recommendation_history_endpoint_and_ui(tmp_path, monkeypatch):
    from src.web.jobs import request_sync_job, request_stop_job

    monkeypatch.setenv("ALLOW_WEB_SETUP", "1")
    duck_p, sql_p, dates, _codes = _seed_review_and_evolution_db(tmp_path, n_days=40)
    dt_str = str(dates[-1])

    scon = get_sqlite_connection(sql_p)
    try:
        scon.execute(
            """
            INSERT INTO daily_recommendations (
                trade_date, rank, role, fund_code, fund_name, comp3_score,
                z_fit_etf, z_peer_resid, z_inv_dda, consecutive_days,
                primary_sector, evolution_version, created_at
            ) VALUES (?, 1, 'PRIMARY', '100001', '测试主动基01', 1.2, 1.0, 1.0, 1.0, 1, 'MILITARY', 'v2.0.0-equal', '2026-06-01T00:00:00Z')
            """,
            (dt_str,),
        )
        scon.execute(
            """
            INSERT INTO tracked_funds (
                fund_code, fund_name, first_rec_date, last_rec_date, rec_count,
                first_rec_nav, latest_nav, cum_return_since_rec, excess_vs_csi300,
                latest_rank_pct, alert_level, status, updated_at
            ) VALUES ('100001', '测试主动基01', ?, ?, 1, 1.0, 1.05, 0.05, 0.03, 0.1, 'GREEN', 'ACTIVE', '2026-06-01T00:00:00Z')
            """,
            (dt_str, dt_str),
        )
        scon.execute(
            """
            INSERT INTO turning_point_alerts (
                trade_date, fund_code, fund_name, alert_code, severity,
                title, detail, days_since_first_rec, fee_tier_hint, created_at
            ) VALUES (?, '100001', '测试主动基01', 'ALERT_CAP_LIMIT', 'RED', '红灯', '限购', 5, '<7天', '2026-06-01T00:00:00Z')
            """,
            (dt_str,),
        )
        scon.execute(
            """
            INSERT INTO veto_audit_log (trade_date, fund_code, fund_name, comp3_score, veto_reason, detail, created_at)
            VALUES (?, '100002', '测试主动基02', 1.5, 'CAP_LIMIT', '限购', '2026-06-01T00:00:00Z')
            """,
            (dt_str,),
        )
        scon.execute(
            """
            INSERT INTO daily_briefings (trade_date, headline, summary_md, used_llm, model_name, created_at)
            VALUES (?, '测试简报', '简报内容', 0, 'rules', '2026-06-01T00:00:00Z')
            """,
            (dt_str,),
        )
        scon.execute(
            """
            INSERT INTO llm_report_audits (fund_code, report_period, style_drift_risk, summary_zh, evidence_quotes_json, audited_at)
            VALUES ('100001', '2026Q1', 'LOW', '平稳', '["原文"]', '2026-06-01T00:00:00Z')
            """
        )
        scon.commit()
    finally:
        scon.close()

    client = TestClient(create_app(sqlite_path=sql_p, duckdb_path=duck_p))
    # Unauthenticated blocked
    assert client.post("/api/v1/system/clear-recommendations").status_code == 403

    assert client.post("/api/v1/auth/setup", json={"password": "strong-test-pass"}).status_code == 200
    assert "清除推荐历史" in client.get("/system").text

    # Blocked while a sync job is running
    request_sync_job(sql_p, mode="full", force=True)
    assert client.post("/api/v1/system/clear-recommendations").status_code == 409
    request_stop_job(sql_p)

    # Clear succeeds and removes only recommendation/tracking/alert/veto/briefing tables
    resp = client.post("/api/v1/system/clear-recommendations")
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["total_deleted"] == 5
    assert data["deleted"]["daily_recommendations"] == 1
    assert data["deleted"]["tracked_funds"] == 1
    assert data["deleted"]["turning_point_alerts"] == 1
    assert data["deleted"]["veto_audit_log"] == 1
    assert data["deleted"]["daily_briefings"] == 1

    # Preserved tables still intact
    scon = get_sqlite_connection(sql_p)
    try:
        assert scon.execute("SELECT COUNT(*) FROM fund_meta").fetchone()[0] == 24
        assert scon.execute("SELECT COUNT(*) FROM llm_report_audits").fetchone()[0] == 1
        assert scon.execute("SELECT COUNT(*) FROM evolution_versions").fetchone()[0] >= 1
    finally:
        scon.close()
    assert any("清除了推荐历史" in l["title"] for l in list_system_logs(sql_p, category="PIPELINE"))

    # All pages still render cleanly with 200 OK after clearing
    for url in ("/", "/tracking", "/vetos", "/system"):
        assert client.get(url).status_code == 200

