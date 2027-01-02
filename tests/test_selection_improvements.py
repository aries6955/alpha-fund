"""Tests for P0-P2 selection quality, broad ETF basis, LLM audit ordering/retry, sector diversity, and AUM floor."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.data import direct_fetcher as df_mod
from src.db.sqlite_client import get_sqlite_connection, init_sqlite
from src.llm import report_auditor as ra
from src.pipeline.daily_run import run_daily_engine
from src.quant.comp3 import compute_avg_dd_area, compute_comp3_cross_section
from src.quant.universe import canonical_fund_base_name, is_clean_active_equity_name
from src.quant.veto_and_alerts import select_top3_with_vetos
from src.web.app import create_app
from tests.test_v2_end_to_end import _seed_synthetic_test_dbs


def test_universe_filters_non_primary_share_classes_and_keeps_ab():
    assert is_clean_active_equity_name("汇添富高端制造股票A", "股票型") is True
    assert is_clean_active_equity_name("汇添富高端制造股票D", "股票型") is False
    assert is_clean_active_equity_name("工银成长收益混合B", "混合型-灵活") is False
    assert is_clean_active_equity_name("广发行业领先混合H", "混合型-偏股") is False
    assert is_clean_active_equity_name("中欧新趋势混合(LOF)X", "混合型-偏股") is False
    assert is_clean_active_equity_name("融通健康产业灵活配置混合A/B", "混合型-灵活") is True
    assert is_clean_active_equity_name("交银优势行业混合", "混合型-灵活") is True

    assert canonical_fund_base_name("汇添富高端制造股票A") == "汇添富高端制造股票"
    assert canonical_fund_base_name("汇添富高端制造股票D") == "汇添富高端制造股票"
    assert canonical_fund_base_name("融通健康产业灵活配置混合A/B") == "融通健康产业灵活配置混合"


def test_recency_weighted_drawdown_penalizes_recent_collapse_over_recovered_dip():
    # Fund A: flat for 180 days, then crashes linearly -25% in the last 62 days (still at bottom)
    nav_recent_crash = np.concatenate([np.ones(180), np.linspace(1.0, 0.75, 62)])
    # Fund B: dips -25% early, then recovers cleanly to new highs over the last 180 days
    nav_early_recovered = np.concatenate([np.linspace(1.0, 0.75, 31), np.linspace(0.75, 1.0, 31), np.linspace(1.0, 1.10, 180)])

    dd_crash = compute_avg_dd_area(nav_recent_crash)
    dd_recovered = compute_avg_dd_area(nav_early_recovered)
    assert dd_crash > dd_recovered * 2.5


def test_peer_rep_resid_excludes_near_identical_twin_funds():
    rng = np.random.default_rng(11)
    n_days = 260
    idx = pd.bdate_range("2025-01-01", periods=n_days)
    sec_r = rng.normal(0.0, 0.015, size=(n_days, 3))
    etf_df = pd.DataFrame(sec_r, index=idx, columns=["S1", "S2", "S3"])

    # Build 12 funds: F0 has strong true alpha (+20% ann), F0_TWIN is F0's near-identical clone (corr > 0.99),
    # and F1..F10 are ordinary sector peers with zero alpha.
    base = sec_r[:, 0]
    f0_r = 0.8 * base + 0.0008 + rng.normal(0, 0.005, n_days)
    twin_r = f0_r + rng.normal(0, 0.0003, n_days)  # corr > 0.995 with F0
    nav_cols = {
        "F0": np.cumprod(1.0 + f0_r),
        "F0_TWIN": np.cumprod(1.0 + twin_r),
    }
    for k in range(1, 11):
        pk_r = 0.8 * base + rng.normal(0, 0.006, n_days)
        nav_cols[f"F{k}"] = np.cumprod(1.0 + pk_r)
    nav_df = pd.DataFrame(nav_cols, index=idx)

    # Without twin exclusion, F0's peer_rep_resid collapses near 0 because F0_TWIN absorbs all alpha
    c3_no_filter = compute_comp3_cross_section(nav_df, etf_df, etf_df, list(nav_df.columns), twin_corr_threshold=1.01)
    c3_filtered = compute_comp3_cross_section(nav_df, etf_df, etf_df, list(nav_df.columns), twin_corr_threshold=0.96)
    assert c3_filtered.loc["F0", "peer_rep_resid"] > c3_no_filter.loc["F0", "peer_rep_resid"] + 0.08


def test_parse_pingzhongdata_extracts_latest_aum_cny():
    tz = ZoneInfo("Asia/Shanghai")
    d1 = int(datetime(2026, 1, 2, tzinfo=tz).timestamp() * 1000)
    d2 = int(datetime(2026, 1, 5, tzinfo=tz).timestamp() * 1000)
    js_text = (
        f'var Data_netWorthTrend = [{{"x":{d1},"y":1.0,"equityReturn":0.0,"unitMoney":""}},'
        f'{{"x":{d2},"y":1.01,"equityReturn":1.0,"unitMoney":""}}];'
        'var Data_fluctuationScale = {"categories":["2025-12-31","2026-03-31"],'
        '"series":[{"y":0.45,"mom":"-10%"},{"y":3.25,"mom":"12%"}]};'
    )
    df = df_mod._parse_pingzhongdata_nav(js_text, "000001")
    assert len(df) == 2
    assert df.attrs["latest_aum_cny"] == 3.25e8


def test_select_top3_sector_diversification_dd_balance_and_mini_fund_veto():
    # 20 funds -> skip_n = 1 (F00 skipped)
    rows = []
    sectors = ["AI_COMP", "AI_COMP", "AI_COMP", "PHARMA", "CHEM", "BANK"] + ["CONSUMER"] * 14
    z_dda = [1.5, 1.2, 1.1, -0.6, 0.8, 0.7] + [0.5] * 14
    for i in range(20):
        rows.append(
            {
                "fund_code": f"F{i:02d}",
                "comp3_score": 2.0 - 0.05 * i,
                "z_fit_etf": 1.0,
                "z_peer_resid": 1.0,
                "z_inv_dda": z_dda[i],
                "primary_sector": sectors[i],
            }
        )
    c3 = pd.DataFrame(rows).set_index("fund_code")
    names = {c: c for c in c3.index}

    # F01 (AI_COMP, score 1.95) -> picked #1
    # F02 (AI_COMP, score 1.90) -> deferred (same sector as F01)
    # F03 (PHARMA, z_inv_dda=-0.6) -> deferred (drawdown weak)
    # F04 (CHEM) -> vetoed as MINI_FUND_AUM
    # F05 (BANK) -> picked #2
    # F06 (CONSUMER) -> picked #3
    recs, vetos = select_top3_with_vetos(
        c3,
        names,
        cap_limit_map={},
        self_buy_map={},
        overheated_sectors=set(),
        mini_fund_map={"F04": "最新规模 0.35 亿元 (< 1.00 亿元)"},
        top_k=3,
    )
    assert [r["fund_code"] for r in recs] == ["F01", "F05", "F06"]
    assert len({r["primary_sector"] for r in recs}) == 3
    assert any(v["fund_code"] == "F04" and v["veto_reason"] == "MINI_FUND_AUM" for v in vetos)


def test_report_auditor_punctuation_tolerance_and_retry_once(monkeypatch):
    excerpt = "管理人报告：本报告期内，本基金保持高权益仓位，重点配置先进制造与医药龙头，运作平稳。" * 3
    calls = {"n": 0}

    def fake_chat(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            # First attempt returns a hallucinated quote -> triggers retry
            return {
                "fund_code": "019864",
                "report_period": "2026Q3",
                "pos_tone_score": 0.7,
                "style_drift_risk": "LOW",
                "manager_change_risk": False,
                "veto_recommended": False,
                "summary_zh": "基金保持先进制造主线，运作平稳。",
                "evidence_quotes": ["这是一段大模型自己改写的非原文句子"],
            }
        # Second attempt returns verbatim quote with ASCII comma instead of Chinese comma
        return {
            "fund_code": "019864",
            "report_period": "2026Q3",
            "pos_tone_score": 0.7,
            "style_drift_risk": "LOW",
            "manager_change_risk": False,
            "veto_recommended": False,
            "summary_zh": "基金保持先进制造主线，运作平稳。",
            "evidence_quotes": ["本基金保持高权益仓位, 重点配置先进制造与医药龙头"],
        }

    monkeypatch.setattr(ra, "chat_completion_json", fake_chat)
    audit = ra.audit_report_text_with_llm("019864", "2026Q3", excerpt, api_key="sk-test", base_url="https://api.example/v1")
    assert audit is not None
    assert calls["n"] == 2
    assert audit.fund_code == "019864"


def test_daily_run_audits_after_deterministic_vetos_and_backfills_top3(tmp_path):
    duck_p, sql_p, dates = _seed_synthetic_test_dbs(tmp_path)
    last_dt = dates[-1]

    # Mark fund 000002 as mini fund (< 1亿) and 000004 as CAP_LIMIT
    scon = get_sqlite_connection(sql_p)
    try:
        scon.execute("UPDATE fund_meta SET latest_aum_cny = 45000000.0 WHERE fund_code = '000002'")
        scon.commit()
    finally:
        scon.close()

    events_df = pd.DataFrame(
        [{"fund_code": "000004", "date": str(last_dt - timedelta(days=3)), "event": "CAP_LIMIT", "title": "暂停大额申购"}]
    )

    audited_batches: list[list[str]] = []

    def fake_report_auditor(codes: list[str], as_of: date):
        audited_batches.append(list(codes))
        # Save clean audit for all passed codes so Top-3 all receive llm_summary
        for fc in codes:
            ra.save_llm_report_audit(
                ra.QuarterlyReportAuditSchema(
                    fund_code=fc,
                    report_period="2026Q3",
                    pos_tone_score=0.75,
                    style_drift_risk="LOW",
                    summary_zh=f"{fc} 季报运作稳健，未见风格漂移。",
                    evidence_quotes=["本报告期保持稳健仓位与原有投资框架。"],
                ),
                db_path=sql_p,
            )
        return {"skipped": False, "audited": len(codes)}

    res = run_daily_engine(
        duckdb_path=duck_p,
        sqlite_path=sql_p,
        events_df=events_df,
        report_auditor=fake_report_auditor,
        top_k=3,
    )
    assert len(audited_batches) >= 1
    # Vetoed funds (000002 mini-fund, 000004 CAP_LIMIT) must NOT waste report_auditor budget
    assert "000002" not in audited_batches[0]
    assert "000004" not in audited_batches[0]
    rec_codes = [r["fund_code"] for r in res["recommendations"]]
    assert "000002" not in rec_codes and "000004" not in rec_codes
    assert len(rec_codes) == 3

    # Verify Top-3 all received llm_summary in dashboard API
    client = TestClient(create_app(sqlite_path=sql_p, duckdb_path=duck_p))
    dash = client.get("/api/v1/dashboard").json()
    assert all(r["llm_summary"] for r in dash["recommendations"])

    # Also verify fallback UI message renders when no LLM summary exists
    scon = get_sqlite_connection(sql_p)
    try:
        scon.execute("UPDATE daily_recommendations SET llm_summary = NULL")
        scon.commit()
    finally:
        scon.close()
    assert "暂无季报 AI 摘要" in client.get("/").text


def test_trend_stabilized_ma120_preference_headwind_fallback_and_ui(tmp_path):
    # 1. Selection prefers above_ma120=True over below_ma120=False, and falls back with HEADWIND tag (0-day silence)
    rows = []
    sectors = ["AI_COMP", "PHARMA", "CHEM", "BANK", "CONSUMER", "LIQUOR", "COAL", "MEDIA", "MILITARY", "COMM"]
    above = [True, False, True, False, True, True, True, True, True, True]
    for i in range(10):
        rows.append(
            {
                "fund_code": f"T{i:02d}",
                "comp3_score": 2.0 - 0.1 * i,
                "z_fit_etf": 1.0,
                "z_peer_resid": 1.0,
                "z_inv_dda": 0.8,
                "primary_sector": sectors[i],
                "above_ma120": above[i],
                "nav_vs_ma120": 0.05 if above[i] else -0.06,
            }
        )
    c3 = pd.DataFrame(rows).set_index("fund_code")
    names = {c: c for c in c3.index}

    # skip_n = 1 (T00 skipped). T01 & T03 are HEADWIND -> deferred; T02, T04, T05 are STABILIZED -> picked!
    recs, _ = select_top3_with_vetos(c3, names, {}, {}, set(), top_k=3)
    assert [r["fund_code"] for r in recs] == ["T02", "T04", "T05"]
    assert all(r["trend_status"] == "STABILIZED" for r in recs)

    # Extreme bear fallback: ALL funds below MA120 -> must still emit Top-3 (0-day silence) tagged HEADWIND
    c3_bear = c3.copy()
    c3_bear["above_ma120"] = False
    c3_bear["nav_vs_ma120"] = -0.08
    recs_bear, _ = select_top3_with_vetos(c3_bear, names, {}, {}, set(), top_k=3)
    assert len(recs_bear) == 3
    assert all(r["trend_status"] == "HEADWIND" for r in recs_bear)

    # 2. Verify UI renders both trend badges and DEFENSIVE market headwind banner
    duck_p, sql_p, dates = _seed_synthetic_test_dbs(tmp_path)
    run_daily_engine(duckdb_path=duck_p, sqlite_path=sql_p, top_k=3)
    scon = get_sqlite_connection(sql_p)
    try:
        scon.execute("UPDATE market_thermometer SET regime = 'DEFENSIVE', breadth_60 = 0.1765")
        scon.execute("UPDATE daily_recommendations SET trend_status = 'HEADWIND' WHERE rank = 2")
        scon.commit()
    finally:
        scon.close()

    client = TestClient(create_app(sqlite_path=sql_p, duckdb_path=duck_p))
    dash = client.get("/api/v1/dashboard").json()
    assert dash["recommendations"][1]["trend_status"] == "HEADWIND"
    html = client.get("/").text
    assert "大盘逆风提醒" in html
    assert "右侧企稳" in html
    assert "逆风观察" in html


def test_web_pages_include_mobile_responsive_adaptation(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_WEB_SETUP", "1")
    duck_p, sql_p, _dates = _seed_synthetic_test_dbs(tmp_path)
    run_daily_engine(duckdb_path=duck_p, sqlite_path=sql_p, top_k=3)
    client = TestClient(create_app(sqlite_path=sql_p, duckdb_path=duck_p))

    dash_html = client.get("/").text
    assert 'name="viewport"' in dash_html
    assert "@media (max-width: 640px)" in dash_html
    assert "overflow-x: clip" in dash_html

    track_html = client.get("/tracking").text
    assert "watch-controls" in track_html and "__activeDetailChart" in track_html

    vetos_html = client.get("/vetos").text
    assert "veto-table" in vetos_html and "veto-filter-form" in vetos_html

    login_html = client.get("/system").text
    assert "login-wrap" in login_html and "login-card" in login_html

    assert client.post("/api/v1/auth/setup", json={"password": "strong-test-pass"}).status_code == 200
    sys_html = client.get("/system").text
    assert "evo-create-form" in sys_html


def test_report_auditor_coerces_llm_quirks_and_handles_ellipsis_quotes(monkeypatch):
    excerpt = "管理人报告：本报告期内，本基金保持高权益仓位，重点聚焦医药创新与先进制造龙头，组合运作平稳，未发生重大风格漂移。" * 2
    quirky_resp = {
        "fund_code": "009360",
        "report_period": "2026Q3",
        "pos_tone_score": "78%",  # percentage string -> 0.78
        "profitable_investor_ratio": 64.5,  # 0-100 scale -> 0.645
        "stock_turnover_pct": "未知",  # non-numeric -> None
        "style_drift_risk": "低",  # Chinese -> LOW
        "manager_change_risk": "否",  # Chinese -> False
        "veto_recommended": "false",
        "summary_zh": "基金保持高权益仓位与医药制造主线，未见风格漂移。" * 10,  # >300 chars -> safely truncated
        "evidence_quotes": "本基金保持高权益仓位……未发生重大风格漂移",  # string + middle ellipsis
    }
    monkeypatch.setattr(ra, "chat_completion_json", lambda *a, **k: dict(quirky_resp))
    diag: dict[str, str] = {}
    audit = ra.audit_report_text_with_llm(
        "009360", "2026Q3", excerpt, api_key="sk-test", base_url="https://api.example/v1", diag_out=diag
    )
    assert audit is not None
    assert diag["reason"] == "ok"
    assert abs(audit.pos_tone_score - 0.78) < 1e-6
    assert abs((audit.profitable_investor_ratio or 0.0) - 0.645) < 1e-6
    assert audit.stock_turnover_pct is None
    assert audit.style_drift_risk == "LOW"
    assert audit.manager_change_risk is False
    assert len(audit.summary_zh) <= 300


def test_daily_run_backfills_top3_when_pass1_hits_max_new_audits_cap(tmp_path):
    duck_p, sql_p, _dates = _seed_synthetic_test_dbs(tmp_path)
    calls: list[list[str]] = []

    def capped_report_auditor(codes: list[str], as_of: date):
        calls.append(list(codes))
        # Simulate Pass 1 hitting max_new_audits=1 so remaining codes are NOT attempted in Pass 1
        to_process = codes[:1] if len(calls) == 1 else codes
        for fc in to_process:
            ra.save_llm_report_audit(
                ra.QuarterlyReportAuditSchema(
                    fund_code=fc,
                    report_period="2026Q3",
                    pos_tone_score=0.72,
                    style_drift_risk="LOW",
                    summary_zh=f"{fc} 季报运作稳健。",
                    evidence_quotes=["本报告期保持稳健仓位与原有投资框架。"],
                ),
                db_path=sql_p,
            )
        return {"skipped": False, "audited": len(to_process), "attempted_codes": list(to_process), "no_report_codes": [], "failed_codes": []}

    res = run_daily_engine(duckdb_path=duck_p, sqlite_path=sql_p, report_auditor=capped_report_auditor, top_k=3)
    assert len(calls) >= 2  # Pass 1 hit cap -> backfill pass ran for remaining Top-3
    client = TestClient(create_app(sqlite_path=sql_p, duckdb_path=duck_p))
    dash = client.get("/api/v1/dashboard").json()
    assert len(dash["recommendations"]) == 3
    assert all(r["llm_summary"] for r in dash["recommendations"])


def test_select_top3_substantive_vetos_override_top5_and_scan_deeper():
    # 100 funds -> skip_n = 5 (F000..F004).
    # F001 (in Top 5%) has CAP_LIMIT, F003 (in Top 5%) has MINI_FUND_AUM -> must log substantive reason, not SKIP_TOP5_PCT.
    # F035 (well beyond old skip_n + 10 = 15) has CAP_LIMIT -> must be captured within default scan_limit (skip_n + 60 = 65).
    rows = []
    sectors = ["AI_COMP", "PHARMA", "CHEM", "BANK", "CONSUMER", "LIQUOR", "COAL", "MEDIA", "MILITARY", "COMM"]
    for i in range(100):
        rows.append(
            {
                "fund_code": f"F{i:03d}",
                "comp3_score": 2.0 - 0.02 * i,
                "z_fit_etf": 1.0,
                "z_peer_resid": 1.0,
                "z_inv_dda": 0.8,
                "primary_sector": sectors[i % len(sectors)],
                "above_ma120": True,
                "nav_vs_ma120": 0.05,
            }
        )
    c3 = pd.DataFrame(rows).set_index("fund_code")
    names = {c: c for c in c3.index}

    recs, vetos = select_top3_with_vetos(
        c3,
        names,
        cap_limit_map={"F001": "2026-12-20 暂停大额申购", "F035": "2026-12-22 限制大额申购"},
        self_buy_map={"F040": "2026-12-15 运用固有资金自购"},
        overheated_sectors=set(),
        mini_fund_map={"F003": "最新规模 0.42 亿元 (< 1.00 亿元)"},
        top_k=3,
    )
    assert [r["fund_code"] for r in recs] == ["F005", "F006", "F007"]
    vmap = {v["fund_code"]: v for v in vetos}
    assert vmap["F000"]["veto_reason"] == "SKIP_TOP5_PCT"
    assert vmap["F001"]["veto_reason"] == "CAP_LIMIT" and "前5%过热区" in vmap["F001"]["detail"]
    assert vmap["F003"]["veto_reason"] == "MINI_FUND_AUM" and "前5%过热区" in vmap["F003"]["detail"]
    assert vmap["F035"]["veto_reason"] == "CAP_LIMIT"
    assert vmap["F040"]["veto_reason"] == "SELF_BUY"


def test_vetos_api_and_page_never_truncated_by_100_skip_top5(tmp_path):
    sql_p = tmp_path / "s.sqlite"
    duck_p = tmp_path / "m.duckdb"
    init_sqlite(sql_p)
    scon = get_sqlite_connection(sql_p)
    try:
        # Insert 130 SKIP_TOP5_PCT records with the highest scores + 3 substantive vetos with lower scores
        rows = [
            ("2026-12-31", f"9{i:05d}", f"冲顶基金{i}", 2.0 - 0.005 * i, "SKIP_TOP5_PCT", "位于得分前5%过热区", "2026-12-31T00:00:00Z")
            for i in range(130)
        ]
        rows.extend(
            [
                ("2026-12-31", "005844", "东方人工智能主题混合A", 1.08, "CAP_LIMIT", "近40日限购否决: 2026-12-20 暂停大额申购", "2026-12-31T00:00:00Z"),
                ("2026-12-31", "009999", "某迷你主动混合A", 1.05, "MINI_FUND_AUM", "最新规模 0.45 亿元 (< 1.00 亿元)", "2026-12-31T00:00:00Z"),
                ("2026-12-31", "008888", "某漂移混合A", 1.02, "LLM_REPORT_VETO", "季报LLM排雷拦截: 风格漂移", "2026-12-31T00:00:00Z"),
            ]
        )
        scon.executemany(
            """
            INSERT INTO veto_audit_log
            (trade_date, fund_code, fund_name, comp3_score, veto_reason, detail, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        scon.commit()
    finally:
        scon.close()

    client = TestClient(create_app(sqlite_path=sql_p, duckdb_path=duck_p))

    # 1. API default ordering places substantive risk vetos ahead of SKIP_TOP5_PCT
    all_api = client.get("/api/v1/vetos?trade_date=2026-12-31").json()
    assert len(all_api) == 133
    assert [x["veto_reason"] for x in all_api[:3]] == ["CAP_LIMIT", "MINI_FUND_AUM", "LLM_REPORT_VETO"]

    # 2. Reason filter and search query push down to SQL (never starves behind 130 SKIP_TOP5_PCT)
    cap_api = client.get("/api/v1/vetos?trade_date=2026-12-31&reason=CAP_LIMIT").json()
    assert [x["fund_code"] for x in cap_api] == ["005844"]
    q_api = client.get("/api/v1/vetos?trade_date=2026-12-31&q=005844").json()
    assert [x["fund_code"] for x in q_api] == ["005844"]

    # 3. /vetos HTML shows full total (133), accurate distribution, and working reason tab
    html_all = client.get("/vetos?trade_date=2026-12-31").text
    assert "已避雷 133 只" in html_all
    assert "共 133 只" in html_all
    assert "限制大额申购（防过热）" in html_all
    assert "规模过小（防清盘）" in html_all
    assert "005844" in html_all

    html_cap = client.get("/vetos?trade_date=2026-12-31&reason=CAP_LIMIT").text
    assert "命中 1 只 / 共 133 只" in html_cap
    assert "005844" in html_cap
    assert "冲顶基金0" not in html_cap


def test_incremental_sync_backfills_missing_aum_then_skips(tmp_path, monkeypatch):
    from src.db.duckdb_client import get_duckdb_connection, init_duckdb

    duck_p = tmp_path / "m.duckdb"
    sql_p = tmp_path / "s.sqlite"
    init_duckdb(duck_p)
    init_sqlite(sql_p)

    hist_dates = pd.bdate_range("2025-03-01", periods=250).date
    max_dt = hist_dates[-1]
    seed_rows = [(fc, d, 1.0 + 0.001 * i, 1.0 + 0.001 * i, 0.0, 1.0, 1.0 + 0.001 * i, 0.001)
                 for fc in ("000001", "000002") for i, d in enumerate(hist_dates)]
    dcon = get_duckdb_connection(duck_p, read_only=False)
    try:
        dcon.executemany("INSERT INTO fund_nav_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?)", seed_rows)
    finally:
        dcon.close()

    # 000001 already has latest_aum_cny; 000002 has NULL latest_aum_cny (legacy row before AUM column)
    scon = get_sqlite_connection(sql_p)
    try:
        scon.execute(
            "INSERT INTO fund_meta (fund_code, fund_name, fund_type, latest_aum_cny, updated_at) VALUES (?, ?, ?, ?, ?)",
            ("000001", "甲基金", "股票型", 5e8, "2026-01-01T00:00:00Z"),
        )
        scon.execute(
            "INSERT INTO fund_meta (fund_code, fund_name, fund_type, latest_aum_cny, updated_at) VALUES (?, ?, ?, ?, ?)",
            ("000002", "乙基金", "股票型", None, "2026-01-01T00:00:00Z"),
        )
        scon.commit()
    finally:
        scon.close()

    monkeypatch.setattr(df_mod, "sync_indices_to_duckdb", lambda **k: (100, max_dt))
    monkeypatch.setattr(df_mod, "_check_index_alignment", lambda *a, **k: (max_dt, []))
    monkeypatch.setattr(df_mod, "expected_nav_trade_date", lambda *a, **k: max_dt)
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

    fetched: list[str] = []

    def fake_fetch(fc, min_date=None, retries=3, status=None, sleep_fn=None):
        fetched.append(fc)
        navs = [1.0 + 0.001 * i for i in range(len(hist_dates))]
        df = pd.DataFrame({"fund_code": fc, "trade_date": list(hist_dates), "adj_nav": navs})
        df["adj_return"] = df["adj_nav"].pct_change().fillna(0.0)
        df.attrs["latest_aum_cny"] = 0.65e8
        if status is not None:
            status["failed"] = False
        return df

    monkeypatch.setattr(df_mod, "fetch_pingzhongdata_nav", fake_fetch)

    # First run: 000001 skipped (fresh + has AUM), 000002 fetched to backfill missing AUM
    res1 = df_mod.sync_real_market_data(duckdb_path=duck_p, sqlite_path=sql_p, incremental=True, sleep_fn=lambda _: None)
    assert fetched == ["000002"]
    assert res1["skipped_fresh"] == 1
    assert res1["aum_backfill_count"] == 1

    scon = get_sqlite_connection(sql_p)
    try:
        aum_02 = scon.execute("SELECT latest_aum_cny FROM fund_meta WHERE fund_code = '000002'").fetchone()["latest_aum_cny"]
    finally:
        scon.close()
    assert aum_02 == 0.65e8

    # Second run: both have fresh NAV + valid AUM -> both skipped
    fetched.clear()
    res2 = df_mod.sync_real_market_data(duckdb_path=duck_p, sqlite_path=sql_p, incremental=True, sleep_fn=lambda _: None)
    assert fetched == []
    assert res2["skipped_fresh"] == 2
    assert res2["aum_backfill_count"] == 0



