"""FastAPI REST API router (/api/v1/*) for alpha-fund-engine v2.0."""
from __future__ import annotations

from datetime import date, datetime, timezone
import json
from pathlib import Path
from typing import Any

import logging
import os
import threading
import duckdb
from fastapi import APIRouter, HTTPException, Query, Request, Response
import pandas as pd
from pydantic import BaseModel, Field

from src.config import BENCHMARK_CODE, BOND_PROXY_CODE, DUCKDB_PATH, SECTOR_CODES, SQLITE_PATH, WEBHOOK_URL
from src.data.calendar import is_a_share_trading_day, today_shanghai
from src.db.duckdb_client import get_duckdb_connection
from src.db.sqlite_client import (
    activate_evolution_version,
    clear_recommendation_history,
    get_active_evolution_version,
    get_sqlite_connection,
    get_sync_health,
    list_system_logs,
    record_system_log,
)
from src.evolution.ai_reviewer import (
    format_review_for_ai,
    get_review_report,
    list_review_reports,
    run_and_save_project_review,
    update_review_decision,
)
from src.evolution.slow_evolve import (
    delete_evolution_version,
    preview_weight_scheme,
    project_bounded_weights,
    register_evolution_candidate,
)
from src.llm.client import (
    get_llm_config,
    list_llm_models,
    load_saved_llm_config,
    save_llm_config_settings,
    test_llm_connection,
)
from src.notify.webhook import send_webhook_card
from src.quant.veto_and_alerts import csrc_2026_fee_tier_hint
from src.web.auth import (
    PLACEHOLDER_PASSWORDS,
    clear_admin_cookie,
    get_auth_source,
    is_admin_authenticated,
    is_password_configured,
    issue_admin_cookie,
    login_limiter,
    require_admin,
    set_db_admin_password,
    verify_admin_password,
    web_setup_allowed,
)
from src.web.jobs import get_job_status, request_stop_job, request_sync_job
from src.web.labels import sector_zh
from src.web.schemas import (
    AlertOut,
    ArchiveStatusRequest,
    DailyBriefingOut,
    DashboardOut,
    EvolutionVersionOut,
    NavPointOut,
    RecommendationOut,
    SystemHealthOut,
    SystemLogOut,
    ThermometerOut,
    TrackedFundDetailOut,
    TrackedFundOut,
    VetoLogOut,
)

router = APIRouter(prefix="/api/v1", tags=["v2"])
logger = logging.getLogger(__name__)
_REVIEW_LOCK = threading.Lock()


def _client_key(request: Request) -> str:
    if os.getenv("TRUST_PROXY_HEADERS", "0") == "1":
        xff = (request.headers.get("x-forwarded-for") or "").strip()
        if xff:
            return xff.split(",")[0].strip()
        xri = (request.headers.get("x-real-ip") or "").strip()
        if xri:
            return xri
    return request.client.host if request.client else "unknown"


def _paths(request: Request) -> tuple[Path, Path]:
    sqlite_p = Path(getattr(request.app.state, "sqlite_path", SQLITE_PATH))
    duckdb_p = Path(getattr(request.app.state, "duckdb_path", DUCKDB_PATH))
    return sqlite_p, duckdb_p


def _get_latest_trade_date(con) -> str | None:
    row = con.execute("SELECT MAX(trade_date) AS dt FROM daily_recommendations").fetchone()
    if row and row["dt"]:
        return str(row["dt"])
    row2 = con.execute("SELECT MAX(trade_date) AS dt FROM market_thermometer").fetchone()
    return str(row2["dt"]) if (row2 and row2["dt"]) else None


def _build_tracked_out(row: dict[str, Any], ref_date_str: str | None) -> TrackedFundOut:
    ref_dt = pd.to_datetime(ref_date_str).date() if ref_date_str else date.today()
    first_dt = pd.to_datetime(row["first_rec_date"]).date()
    days = max(0, (ref_dt - first_dt).days)
    return TrackedFundOut(
        fund_code=row["fund_code"],
        fund_name=row["fund_name"],
        first_rec_date=row["first_rec_date"],
        last_rec_date=row["last_rec_date"],
        rec_count=int(row["rec_count"] or 1),
        first_rec_nav=row.get("first_rec_nav"),
        entry_nav_date=row.get("entry_nav_date"),
        latest_nav=row.get("latest_nav"),
        cum_return_since_rec=float(row.get("cum_return_since_rec") or 0.0),
        excess_vs_csi300=float(row.get("excess_vs_csi300") or 0.0),
        latest_rank_pct=row.get("latest_rank_pct"),
        alert_level=str(row.get("alert_level") or "GREEN"),
        status=str(row.get("status") or "ACTIVE"),
        days_since_first_rec=days,
        fee_tier_hint=csrc_2026_fee_tier_hint(days),
    )


@router.get("/health", response_model=SystemHealthOut)
def api_health(request: Request):
    sqlite_p, duckdb_p = _paths(request)
    con = get_sqlite_connection(sqlite_p)
    try:
        latest_dt = _get_latest_trade_date(con)
        elig_cnt = int(con.execute("SELECT COUNT(*) AS c FROM fund_meta WHERE is_eligible = 1").fetchone()["c"])
        tr_cnt = int(con.execute("SELECT COUNT(*) AS c FROM tracked_funds WHERE status = 'ACTIVE'").fetchone()["c"])
        red_cnt = 0
        if latest_dt:
            red_cnt = int(
                con.execute(
                    "SELECT COUNT(*) AS c FROM turning_point_alerts WHERE trade_date = ? AND severity = 'RED'",
                    (latest_dt,),
                ).fetchone()["c"]
            )
    finally:
        con.close()
    evo = get_active_evolution_version(sqlite_p)
    sync_health = get_sync_health(sqlite_p)
    d_mb = round(duckdb_p.stat().st_size / (1024 * 1024), 2) if duckdb_p.exists() else 0.0
    s_mb = round(sqlite_p.stat().st_size / (1024 * 1024), 2) if sqlite_p.exists() else 0.0
    return SystemHealthOut(
        status="ok",
        latest_trade_date=latest_dt,
        eligible_fund_count=elig_cnt,
        active_tracked_count=tr_cnt,
        red_alerts_today=red_cnt,
        active_evolution_version=str(evo["version_id"]),
        duckdb_size_mb=d_mb,
        sqlite_size_mb=s_mb,
        sync_status=str(sync_health.get("status") or "unknown"),
        sync_error_message=sync_health.get("message") if sync_health.get("status") == "error" else None,
        sync_updated_at=sync_health.get("updated_at"),
    )


@router.get("/dashboard", response_model=DashboardOut)
def api_dashboard(request: Request, trade_date: str | None = Query(default=None)):
    sqlite_p, _ = _paths(request)
    con = get_sqlite_connection(sqlite_p)
    try:
        dt = trade_date or _get_latest_trade_date(con)
        if not dt:
            return DashboardOut(
                trade_date=None,
                thermometer=None,
                recommendations=[],
                red_alerts_count=0,
                yellow_alerts_count=0,
                veto_count=0,
            )

        t_row = con.execute("SELECT * FROM market_thermometer WHERE trade_date = ?", (dt,)).fetchone()
        therm = None
        if t_row:
            therm = ThermometerOut(
                trade_date=t_row["trade_date"],
                regime=t_row["regime"],
                breadth_60=float(t_row["breadth_60"]),
                csi300_ret=float(t_row["csi300_ret"]),
                csi300_vol_ratio=float(t_row["csi300_vol_ratio"]),
                overheated_sectors=json.loads(t_row["overheated_sectors_json"] or "[]"),
            )

        rec_rows = con.execute(
            "SELECT * FROM daily_recommendations WHERE trade_date = ? ORDER BY rank ASC", (dt,)
        ).fetchall()

        # Attach latest LLM evidence quotes (ordered by newest report_period first)
        quote_map: dict[str, list[str]] = {}
        for lr in con.execute(
            """
            SELECT fund_code, evidence_quotes_json FROM (
                SELECT fund_code, evidence_quotes_json,
                       ROW_NUMBER() OVER (
                           PARTITION BY fund_code
                           ORDER BY report_period DESC, audited_at DESC
                       ) AS rn
                FROM llm_report_audits
            ) ranked
            WHERE rn = 1
            """
        ).fetchall():
            try:
                quote_map[lr["fund_code"]] = json.loads(lr["evidence_quotes_json"] or "[]")
            except Exception:
                quote_map[lr["fund_code"]] = []

        recs = [
            RecommendationOut(
                trade_date=r["trade_date"],
                rank=int(r["rank"]),
                role=r["role"],
                fund_code=r["fund_code"],
                fund_name=r["fund_name"],
                comp3_score=float(r["comp3_score"]),
                z_fit_etf=float(r["z_fit_etf"]),
                z_peer_resid=float(r["z_peer_resid"]),
                z_inv_dda=float(r["z_inv_dda"]),
                consecutive_days=int(r["consecutive_days"] or 1),
                primary_sector=r["primary_sector"],
                trend_status=str(r["trend_status"] or "STABILIZED") if "trend_status" in r.keys() else "STABILIZED",
                nav_vs_ma120=float(r["nav_vs_ma120"]) if ("nav_vs_ma120" in r.keys() and r["nav_vs_ma120"] is not None) else None,
                llm_summary=r["llm_summary"],
                evidence_quotes=quote_map.get(r["fund_code"], []),
                evolution_version=r["evolution_version"],
            )
            for r in rec_rows
        ]
        red_cnt = int(
            con.execute(
                "SELECT COUNT(*) AS c FROM turning_point_alerts WHERE trade_date = ? AND severity = 'RED'", (dt,)
            ).fetchone()["c"]
        )
        yel_cnt = int(
            con.execute(
                "SELECT COUNT(*) AS c FROM turning_point_alerts WHERE trade_date = ? AND severity = 'YELLOW'", (dt,)
            ).fetchone()["c"]
        )
        veto_cnt = int(
            con.execute("SELECT COUNT(*) AS c FROM veto_audit_log WHERE trade_date = ?", (dt,)).fetchone()["c"]
        )
        b_row = con.execute("SELECT * FROM daily_briefings WHERE trade_date = ?", (dt,)).fetchone()
        briefing = (
            DailyBriefingOut(
                trade_date=b_row["trade_date"],
                headline=b_row["headline"],
                summary_md=b_row["summary_md"],
                used_llm=bool(b_row["used_llm"]),
                model_name=b_row["model_name"],
            )
            if b_row
            else None
        )
    finally:
        con.close()

    return DashboardOut(
        trade_date=dt,
        thermometer=therm,
        recommendations=recs,
        red_alerts_count=red_cnt,
        yellow_alerts_count=yel_cnt,
        veto_count=veto_cnt,
        daily_briefing=briefing,
    )


@router.get("/recommendations/latest", response_model=list[RecommendationOut])
def api_recommendations_latest(request: Request):
    return api_dashboard(request=request, trade_date=None).recommendations


@router.get("/tracking", response_model=list[TrackedFundOut])
def api_tracking_list(
    request: Request,
    status: str | None = Query(default="ACTIVE"),
    alert_level: str | None = Query(default=None),
):
    sqlite_p, _ = _paths(request)
    con = get_sqlite_connection(sqlite_p)
    try:
        latest_dt = _get_latest_trade_date(con)
        sql = "SELECT * FROM tracked_funds WHERE 1=1"
        params: list[Any] = []
        if status and status != "ALL":
            sql += " AND status = ?"
            params.append(status)
        if alert_level and alert_level != "ALL":
            sql += " AND alert_level = ?"
            params.append(alert_level)
        sql += " ORDER BY CASE alert_level WHEN 'RED' THEN 1 WHEN 'YELLOW' THEN 2 ELSE 3 END, last_rec_date DESC"
        rows = [dict(r) for r in con.execute(sql, params).fetchall()]
    finally:
        con.close()
    return [_build_tracked_out(r, latest_dt) for r in rows]


@router.get("/tracking/{fund_code}", response_model=TrackedFundDetailOut)
def api_tracking_detail(request: Request, fund_code: str):
    sqlite_p, duckdb_p = _paths(request)
    con = get_sqlite_connection(sqlite_p)
    try:
        latest_dt = _get_latest_trade_date(con)
        row = con.execute("SELECT * FROM tracked_funds WHERE fund_code = ?", (fund_code,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Tracked fund {fund_code} not found")
        tr_out = _build_tracked_out(dict(row), latest_dt)
        alert_rows = con.execute(
            "SELECT * FROM turning_point_alerts WHERE fund_code = ? ORDER BY trade_date DESC, severity ASC LIMIT 50",
            (fund_code,),
        ).fetchall()
        alerts = [AlertOut(**{k: r[k] for k in AlertOut.model_fields}) for r in alert_rows]
    finally:
        con.close()

    # Load normalized NAV comparison curve since actionable T+1 entry_nav_date (falls back to first_rec_date on day 0)
    curve_start_date = tr_out.entry_nav_date or tr_out.first_rec_date
    nav_series: list[NavPointOut] = []
    f_df = b_df = pd.DataFrame()
    if duckdb_p.exists():
        try:
            dcon = get_duckdb_connection(duckdb_p, read_only=True)
            try:
                f_df = dcon.execute(
                    "SELECT trade_date, adj_nav FROM fund_nav_daily WHERE fund_code = ? AND trade_date >= ? ORDER BY trade_date",
                    [fund_code, curve_start_date],
                ).df()
                b_df = dcon.execute(
                    "SELECT trade_date, close FROM index_daily WHERE index_code = ? AND trade_date >= ? ORDER BY trade_date",
                    [BENCHMARK_CODE, curve_start_date],
                ).df()
            finally:
                dcon.close()
        except duckdb.Error as exc:  # daily sync may hold the write lock; degrade gracefully
            logger.warning("DuckDB busy, returning empty NAV curve for %s: %s", fund_code, exc)
            f_df = b_df = pd.DataFrame()
        if not f_df.empty and not b_df.empty:
            f_df["trade_date"] = pd.to_datetime(f_df["trade_date"]).dt.strftime("%Y-%m-%d")
            b_df["trade_date"] = pd.to_datetime(b_df["trade_date"]).dt.strftime("%Y-%m-%d")
            merged = pd.merge(f_df, b_df, on="trade_date", how="inner").sort_values("trade_date")
            if not merged.empty:
                f0 = float(merged["adj_nav"].iloc[0])
                b0 = float(merged["close"].iloc[0])
                for _, mr in merged.iterrows():
                    nav_series.append(
                        NavPointOut(
                            date=str(mr["trade_date"]),
                            fund_cum_pct=round(100.0 * (float(mr["adj_nav"]) / f0 - 1.0), 2) if f0 > 0 else 0.0,
                            csi300_cum_pct=round(100.0 * (float(mr["close"]) / b0 - 1.0), 2) if b0 > 0 else 0.0,
                        )
                    )

    return TrackedFundDetailOut(fund=tr_out, nav_series=nav_series, alerts=alerts)


@router.post("/tracking/{fund_code}/archive", response_model=TrackedFundOut)
def api_tracking_archive(request: Request, fund_code: str, body: ArchiveStatusRequest):
    require_admin(request)
    sqlite_p, _ = _paths(request)
    con = get_sqlite_connection(sqlite_p)
    try:
        latest_dt = _get_latest_trade_date(con)
        row = con.execute("SELECT * FROM tracked_funds WHERE fund_code = ?", (fund_code,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Tracked fund {fund_code} not found")
        now = datetime.now(timezone.utc).isoformat()
        con.execute(
            "UPDATE tracked_funds SET status = ?, updated_at = ? WHERE fund_code = ?",
            (body.status, now, fund_code),
        )
        con.commit()
        updated = dict(con.execute("SELECT * FROM tracked_funds WHERE fund_code = ?", (fund_code,)).fetchone())
    finally:
        con.close()
    return _build_tracked_out(updated, latest_dt)


@router.get("/alerts", response_model=list[AlertOut])
def api_alerts(
    request: Request,
    trade_date: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    fund_code: str | None = Query(default=None),
):
    sqlite_p, _ = _paths(request)
    con = get_sqlite_connection(sqlite_p)
    try:
        sql = "SELECT * FROM turning_point_alerts WHERE 1=1"
        params: list[Any] = []
        if trade_date:
            sql += " AND trade_date = ?"
            params.append(trade_date)
        if severity and severity != "ALL":
            sql += " AND severity = ?"
            params.append(severity)
        if fund_code:
            sql += " AND fund_code = ?"
            params.append(fund_code)
        sql += " ORDER BY trade_date DESC, CASE severity WHEN 'RED' THEN 1 ELSE 2 END LIMIT 100"
        rows = con.execute(sql, params).fetchall()
    finally:
        con.close()
    return [AlertOut(**{k: r[k] for k in AlertOut.model_fields}) for r in rows]


@router.get("/vetos", response_model=list[VetoLogOut])
def api_vetos(
    request: Request,
    trade_date: str | None = Query(default=None),
    reason: str | None = Query(default=None),
    q: str | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
):
    sqlite_p, _ = _paths(request)
    con = get_sqlite_connection(sqlite_p)
    try:
        dt = trade_date or _get_latest_trade_date(con)
        if not dt:
            return []
        sql = "SELECT * FROM veto_audit_log WHERE trade_date = ?"
        params: list[Any] = [dt]
        if reason and reason != "ALL":
            sql += " AND veto_reason = ?"
            params.append(reason)
        kw = (q or "").strip()
        if kw:
            like_pat = f"%{kw}%"
            sql += " AND (LOWER(fund_code) LIKE LOWER(?) OR LOWER(fund_name) LIKE LOWER(?))"
            params.extend([like_pat, like_pat])
        sql += (
            " ORDER BY CASE WHEN veto_reason = 'SKIP_TOP5_PCT' THEN 1 ELSE 0 END ASC, "
            "comp3_score DESC LIMIT ?"
        )
        params.append(int(limit))
        rows = con.execute(sql, params).fetchall()
    finally:
        con.close()
    return [VetoLogOut(**{k: r[k] for k in VetoLogOut.model_fields}) for r in rows]


@router.get("/evolution/versions", response_model=list[EvolutionVersionOut])
def api_evolution_versions(request: Request):
    sqlite_p, _ = _paths(request)
    con = get_sqlite_connection(sqlite_p)
    try:
        rows = con.execute("SELECT * FROM evolution_versions ORDER BY is_active DESC, created_at DESC").fetchall()
    finally:
        con.close()
    return [
        EvolutionVersionOut(
            version_id=r["version_id"],
            w_fit_etf=float(r["w_fit_etf"]),
            w_peer_resid=float(r["w_peer_resid"]),
            w_inv_dda=float(r["w_inv_dda"]),
            pbo_score=r["pbo_score"],
            spa_pvalue=r["spa_pvalue"],
            is_active=bool(r["is_active"]),
            notes=r["notes"],
            created_at=r["created_at"],
        )
        for r in rows
    ]


@router.post("/evolution/activate/{version_id}", response_model=EvolutionVersionOut)
def api_evolution_activate(request: Request, version_id: str):
    require_admin(request)
    sqlite_p, _ = _paths(request)
    updated = activate_evolution_version(version_id, db_path=sqlite_p)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Evolution version {version_id} not found")
    record_system_log(
        sqlite_p,
        level="INFO",
        category="EVOLUTION",
        title=f"切换权重方案为 {updated['version_id']}",
        detail=(
            f"独立赚钱 {updated['w_fit_etf']:.0%} / 跑赢同类 {updated['w_peer_resid']:.0%} / "
            f"抗跌修复 {updated['w_inv_dda']:.0%}"
        ),
    )
    return EvolutionVersionOut(
        version_id=updated["version_id"],
        w_fit_etf=float(updated["w_fit_etf"]),
        w_peer_resid=float(updated["w_peer_resid"]),
        w_inv_dda=float(updated["w_inv_dda"]),
        pbo_score=updated["pbo_score"],
        spa_pvalue=updated["spa_pvalue"],
        is_active=bool(updated["is_active"]),
        notes=updated["notes"],
        created_at=updated["created_at"],
    )


class SyncTriggerRequest(BaseModel):
    mode: str = Field(default="full", pattern="^(quick|full)$")
    force: bool = True


class CreateEvolutionRequest(BaseModel):
    version_id: str = Field(..., min_length=2, max_length=40, pattern=r"^[A-Za-z0-9._-]+$")
    w_fit_etf: float = Field(..., ge=0.20, le=0.50)
    w_peer_resid: float = Field(..., ge=0.20, le=0.50)
    w_inv_dda: float = Field(..., ge=0.20, le=0.50)
    notes: str = Field(default="网页端创建的自定义权重方案", max_length=200)
    activate: bool = False


class AdminPasswordRequest(BaseModel):
    password: str = Field(..., min_length=4, max_length=128)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(default="", max_length=128)
    new_password: str = Field(..., min_length=8, max_length=128)


class LLMConfigRequest(BaseModel):
    base_url: str = Field(..., min_length=8, max_length=300)
    api_key: str = Field(default="", max_length=500)
    clear_api_key: bool = False
    fast_model: str = Field(..., min_length=1, max_length=120)
    reasoning_model: str = Field(default="", max_length=120)


class LLMModelsRequest(BaseModel):
    base_url: str = Field(default="", max_length=300)
    api_key: str = Field(default="", max_length=500)


class LLMTestRequest(BaseModel):
    base_url: str = Field(default="", max_length=300)
    api_key: str = Field(default="", max_length=500)
    model: str = Field(default="", max_length=120)


@router.get("/auth/status")
def api_auth_status(request: Request):
    sqlite_p, _ = _paths(request)
    return {
        "configured": is_password_configured(sqlite_p),
        "authenticated": is_admin_authenticated(request, sqlite_p),
        "source": get_auth_source(sqlite_p),
        "setup_allowed": web_setup_allowed(),
    }


@router.post("/auth/setup")
def api_auth_setup(request: Request, response: Response, body: AdminPasswordRequest):
    sqlite_p, _ = _paths(request)
    if is_password_configured(sqlite_p):
        raise HTTPException(status_code=400, detail="管理密码已设置，请直接登录。")
    if not web_setup_allowed():
        raise HTTPException(
            status_code=403,
            detail="网页首次设置已禁用：请在服务器 .env 中设置强密码 ADMIN_PASSWORD 后重启（或临时设置 ALLOW_WEB_SETUP=1）。",
        )
    pw = body.password.strip()
    if len(pw) < 8 or pw.lower() in PLACEHOLDER_PASSWORDS:
        raise HTTPException(status_code=400, detail="为了公网安全，密码至少需要 8 位字符，且不能使用常见弱口令。")
    set_db_admin_password(pw, sqlite_p)
    issue_admin_cookie(response, sqlite_p)
    return {"ok": True, "message": "管理密码设置成功，已自动登录。"}


@router.post("/auth/login")
def api_auth_login(request: Request, response: Response, body: AdminPasswordRequest):
    sqlite_p, _ = _paths(request)
    if not is_password_configured(sqlite_p):
        raise HTTPException(status_code=400, detail="尚未设置管理密码，请先设置。")
    key = _client_key(request)
    wait = login_limiter.retry_after(key)
    if wait:
        raise HTTPException(status_code=429, detail=f"登录失败次数过多，请 {wait} 秒后再试。")
    if not verify_admin_password(body.password, sqlite_p):
        login_limiter.record_failure(key)
        raise HTTPException(status_code=401, detail="密码错误，请重试。")
    login_limiter.reset(key)
    issue_admin_cookie(response, sqlite_p)
    return {"ok": True, "message": "登录成功"}


@router.post("/auth/logout")
def api_auth_logout(response: Response):
    clear_admin_cookie(response)
    return {"ok": True}


@router.post("/auth/change-password")
def api_auth_change_password(request: Request, response: Response, body: ChangePasswordRequest):
    require_admin(request)
    sqlite_p, _ = _paths(request)
    if not body.current_password or not verify_admin_password(body.current_password, sqlite_p):
        raise HTTPException(status_code=400, detail="当前密码不正确。")
    new_pw = body.new_password.strip()
    if len(new_pw) < 8 or new_pw.lower() in PLACEHOLDER_PASSWORDS:
        raise HTTPException(status_code=400, detail="新密码至少 8 位，且不能是常见弱口令。")
    if verify_admin_password(new_pw, sqlite_p):
        raise HTTPException(status_code=400, detail="新密码不能与当前密码相同。")
    set_db_admin_password(new_pw, sqlite_p)
    issue_admin_cookie(response, sqlite_p)
    return {"ok": True, "message": "密码已修改，下次登录请使用新密码。"}


@router.get("/market/sectors")
def api_market_sectors(request: Request, trade_date: str | None = Query(default=None)):
    """Return 17 equity sector ETF positions vs 60-day moving average as of `trade_date` (or latest)."""
    _, duckdb_p = _paths(request)
    if not duckdb_p.exists():
        return []
    eq_sectors = [sc for sc in SECTOR_CODES if sc != BOND_PROXY_CODE]
    placeholders = ",".join(["?"] * len(eq_sectors))
    try:
        dcon = get_duckdb_connection(duckdb_p, read_only=True)
        try:
            if trade_date:
                df = dcon.execute(
                    f"""
                    WITH ranked AS (
                        SELECT index_code, trade_date, close, pct_change,
                               ROW_NUMBER() OVER (PARTITION BY index_code ORDER BY trade_date DESC) AS rn
                        FROM index_daily
                        WHERE index_code IN ({placeholders}) AND trade_date <= ?
                    )
                    SELECT index_code, trade_date, close, pct_change
                    FROM ranked
                    WHERE rn <= 60
                    ORDER BY index_code, trade_date
                    """,
                    [*eq_sectors, trade_date],
                ).df()
            else:
                df = dcon.execute(
                    f"""
                    WITH ranked AS (
                        SELECT index_code, trade_date, close, pct_change,
                               ROW_NUMBER() OVER (PARTITION BY index_code ORDER BY trade_date DESC) AS rn
                        FROM index_daily
                        WHERE index_code IN ({placeholders})
                    )
                    SELECT index_code, trade_date, close, pct_change
                    FROM ranked
                    WHERE rn <= 60
                    ORDER BY index_code, trade_date
                    """,
                    eq_sectors,
                ).df()
        finally:
            dcon.close()
    except duckdb.Error as exc:  # daily sync may hold the write lock; degrade gracefully
        logger.warning("DuckDB busy, returning empty sector list: %s", exc)
        return []
    if df.empty:
        return []
    out = []
    for sc in eq_sectors:
        sub = df[df["index_code"] == sc].sort_values("trade_date")
        if len(sub) < 60:
            continue
        ma60 = float(sub["close"].astype(float).iloc[-60:].mean())
        last_close = float(sub["close"].astype(float).iloc[-1])
        last_ret = float(sub["pct_change"].astype(float).iloc[-1])
        vs_ma60 = (last_close / ma60 - 1.0) * 100.0 if ma60 > 0 else 0.0
        out.append(
            {
                "code": sc,
                "name": sector_zh(sc),
                "vs_ma60_pct": round(vs_ma60, 2),
                "ret_1d_pct": round(last_ret * 100.0, 2),
                "above_ma60": last_close > ma60,
            }
        )
    out.sort(key=lambda x: x["vs_ma60_pct"], reverse=True)
    return out


@router.post("/system/sync")
def api_system_sync(request: Request, body: SyncTriggerRequest):
    require_admin(request)
    sqlite_p, _ = _paths(request)
    # The web process only enqueues the request; the scheduler loop executes it (keeps web memory < 150MB).
    started, state = request_sync_job(sqlite_path=sqlite_p, mode=body.mode, force=body.force)
    if not started:
        raise HTTPException(status_code=409, detail="当前已有更新任务排队或运行中，请等待完成。")
    return state


@router.post("/system/job-stop")
def api_system_job_stop(request: Request):
    require_admin(request)
    sqlite_p, _ = _paths(request)
    stopped, state = request_stop_job(sqlite_path=sqlite_p)
    if not stopped:
        raise HTTPException(status_code=409, detail="当前没有可停止的运行任务。")
    return state


@router.post("/system/clear-recommendations")
def api_system_clear_recommendations(request: Request):
    require_admin(request)
    sqlite_p, _ = _paths(request)
    if get_job_status(sqlite_p).get("status") == "running":
        raise HTTPException(
            status_code=409,
            detail="当前有更新/推荐任务正在运行，请先等待完成或强制停止后再清除推荐历史。",
        )
    deleted = clear_recommendation_history(sqlite_p)
    total = sum(deleted.values())
    detail = (
        f"推荐记录 {deleted['daily_recommendations']} 条 · 跟踪基金 {deleted['tracked_funds']} 只 · "
        f"反转预警 {deleted['turning_point_alerts']} 条 · 避雷日志 {deleted['veto_audit_log']} 条 · "
        f"每日简报 {deleted['daily_briefings']} 条（已保留净值/指数行情、AI 审计缓存、权重方案与系统配置）"
    )
    record_system_log(
        sqlite_p,
        level="WARN",
        category="PIPELINE",
        title="管理员清除了推荐历史",
        detail=detail,
    )
    msg = f"已清除推荐历史（共 {total} 条记录），可点击「现在运行」重新生成推荐。" if total > 0 else "当前没有可清除的推荐历史记录。"
    return {"ok": True, "deleted": deleted, "total_deleted": total, "message": msg}


@router.get("/system/job-status")
def api_system_job_status(request: Request):
    require_admin(request)
    sqlite_p, _ = _paths(request)
    return get_job_status(sqlite_p)


@router.get("/system/logs", response_model=list[SystemLogOut])
def api_system_logs(
    request: Request,
    level: str = Query(default="ALL"),
    category: str = Query(default="ALL"),
    limit: int = Query(default=50, ge=1, le=200),
):
    require_admin(request)
    sqlite_p, _ = _paths(request)
    rows = list_system_logs(sqlite_p, level=level, category=category, limit=limit)
    return [SystemLogOut(**r) for r in rows]


@router.get("/system/integration-status")
def api_system_integration_status(request: Request):
    require_admin(request)
    sqlite_p, _ = _paths(request)
    today = today_shanghai()
    llm_conf = get_llm_config(sqlite_path=sqlite_p)
    con = get_sqlite_connection(sqlite_p)
    try:
        report_audit_cnt = int(con.execute("SELECT COUNT(*) AS c FROM llm_report_audits").fetchone()["c"])
        event_audit_cnt = int(con.execute("SELECT COUNT(*) AS c FROM llm_event_audits").fetchone()["c"])
    finally:
        con.close()
    return {
        "today_shanghai": today.isoformat(),
        "is_today_trading_day": is_a_share_trading_day(today, allow_network=False),
        "scheduler_hour": int(os.getenv("DAILY_RUN_HOUR", "8")),
        "scheduler_minute": int(os.getenv("DAILY_RUN_MINUTE", "15")),
        "scheduler_pool_mode": "全量合格池" if int(os.getenv("DAILY_RUN_LIMIT", "0")) <= 0 else f"抽样 {os.getenv('DAILY_RUN_LIMIT')} 只",
        "llm_configured": llm_conf.configured,
        "llm_base_url": llm_conf.base_url,
        "llm_fast_model": llm_conf.fast_model,
        "llm_reasoning_model": llm_conf.reasoning_model,
        "llm_api_key_configured": bool(llm_conf.api_key),
        "llm_saved": bool(load_saved_llm_config(sqlite_p)),
        "llm_report_audit_count": report_audit_cnt,
        "llm_event_audit_count": event_audit_cnt,
        "webhook_configured": bool(WEBHOOK_URL),
    }


@router.post("/system/llm-config")
def api_system_save_llm_config(request: Request, body: LLMConfigRequest):
    require_admin(request)
    sqlite_p, _ = _paths(request)
    base_url = body.base_url.strip().rstrip("/")
    if not (base_url.startswith("http://") or base_url.startswith("https://")):
        raise HTTPException(status_code=400, detail="Base URL 必须以 http:// 或 https:// 开头。")
    fast_model = body.fast_model.strip()
    reasoning_model = body.reasoning_model.strip() or fast_model
    saved = load_saved_llm_config(sqlite_p)
    payload = {
        "base_url": base_url,
        "fast_model": fast_model,
        "reasoning_model": reasoning_model,
    }
    if body.clear_api_key:
        api_key = ""
    else:
        api_key = body.api_key.strip() or saved.get("api_key", "")
    if api_key:
        payload["api_key"] = api_key
    save_llm_config_settings(payload, sqlite_path=sqlite_p)
    record_system_log(
        sqlite_p,
        level="INFO",
        category="LLM",
        title="更新 AI 模型配置" + ("（已清除已保存 API Key）" if body.clear_api_key else ""),
        detail=f"接口 {base_url} · 快速模型 {fast_model} · 推理模型 {reasoning_model}",
    )
    resolved_after = get_llm_config(sqlite_path=sqlite_p)
    return {
        "ok": True,
        "message": "已清除网页端保存的 API Key。" if body.clear_api_key else "AI 模型配置已保存，立即生效。",
        "base_url": base_url,
        "fast_model": fast_model,
        "reasoning_model": reasoning_model,
        "api_key_configured": bool(resolved_after.api_key),
    }


@router.post("/system/llm-models")
def api_system_llm_models(request: Request, body: LLMModelsRequest):
    require_admin(request)
    base_url = body.base_url.strip()
    if base_url and not (base_url.startswith("http://") or base_url.startswith("https://")):
        raise HTTPException(status_code=400, detail="Base URL 必须以 http:// 或 https:// 开头。")
    sqlite_p, _ = _paths(request)
    ok, models, msg = list_llm_models(
        base_url=base_url or None,
        api_key=body.api_key.strip() or None,
        sqlite_path=sqlite_p,
    )
    return {"ok": ok, "models": models, "message": msg}


@router.post("/system/test-llm")
def api_system_test_llm(request: Request, body: LLMTestRequest | None = None):
    require_admin(request)
    sqlite_p, _ = _paths(request)
    if body and (body.base_url.strip() or body.api_key.strip() or body.model.strip()):
        base_url = body.base_url.strip()
        if base_url and not (base_url.startswith("http://") or base_url.startswith("https://")):
            raise HTTPException(status_code=400, detail="Base URL 必须以 http:// 或 https:// 开头。")
        ok, msg = test_llm_connection(
            api_key=body.api_key.strip() or None,
            base_url=base_url or None,
            model=body.model.strip() or None,
            sqlite_path=sqlite_p,
        )
    else:
        ok, msg = test_llm_connection(sqlite_path=sqlite_p)
    return {"ok": ok, "message": msg}


@router.post("/system/test-webhook")
def api_system_test_webhook(request: Request):
    require_admin(request)
    if not WEBHOOK_URL:
        return {"ok": False, "message": "尚未配置消息推送地址（WEBHOOK_URL），请在 .env 文件中填写并重启服务。"}
    try:
        ok = send_webhook_card(
            title="基金推荐助手 · 测试消息",
            markdown_body="如果你看到这条消息，说明自动预警推送通道已连接成功。",
        )
        return {"ok": ok, "message": "测试消息已发送，请检查接收端。" if ok else "推送接口返回异常状态，请检查地址。"}
    except Exception:
        logger.exception("test webhook failed")
        return {"ok": False, "message": "发送失败，请检查推送地址与网络（详情见服务日志）。"}


class PreviewEvolutionRequest(BaseModel):
    w_fit_etf: float = Field(..., ge=0.20, le=0.50)
    w_peer_resid: float = Field(..., ge=0.20, le=0.50)
    w_inv_dda: float = Field(..., ge=0.20, le=0.50)


@router.post("/evolution/preview")
def api_evolution_preview(request: Request, body: PreviewEvolutionRequest):
    require_admin(request)
    sqlite_p, duckdb_p = _paths(request)
    try:
        return preview_weight_scheme(
            raw_weights=(body.w_fit_etf, body.w_peer_resid, body.w_inv_dda),
            duckdb_path=duckdb_p,
            sqlite_path=sqlite_p,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/evolution/create", response_model=EvolutionVersionOut)
def api_evolution_create(request: Request, body: CreateEvolutionRequest):
    require_admin(request)
    sqlite_p, _ = _paths(request)
    try:
        norm = project_bounded_weights((body.w_fit_etf, body.w_peer_resid, body.w_inv_dda))
        row = register_evolution_candidate(
            version_id=body.version_id.strip(),
            weights=norm,
            notes=body.notes.strip(),
            activate=body.activate,
            db_path=sqlite_p,
            allow_overwrite=False,
        )
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    record_system_log(
        sqlite_p,
        level="INFO",
        category="EVOLUTION",
        title=f"创建权重方案 {row['version_id']}" + ("（已启用）" if row["is_active"] else "（待审批）"),
        detail=(
            f"归一化后权重：独立赚钱 {row['w_fit_etf']:.1%} / 跑赢同类 {row['w_peer_resid']:.1%} / "
            f"抗跌修复 {row['w_inv_dda']:.1%}；备注：{row['notes'] or '-'}"
        ),
    )
    return EvolutionVersionOut(
        version_id=row["version_id"],
        w_fit_etf=float(row["w_fit_etf"]),
        w_peer_resid=float(row["w_peer_resid"]),
        w_inv_dda=float(row["w_inv_dda"]),
        pbo_score=row["pbo_score"],
        spa_pvalue=row["spa_pvalue"],
        is_active=bool(row["is_active"]),
        notes=row["notes"],
        created_at=row["created_at"],
    )


@router.delete("/evolution/{version_id}")
def api_evolution_delete(request: Request, version_id: str):
    require_admin(request)
    sqlite_p, _ = _paths(request)
    ok, msg = delete_evolution_version(version_id, db_path=sqlite_p)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    record_system_log(
        sqlite_p,
        level="INFO",
        category="EVOLUTION",
        title=f"删除权重方案 {version_id}",
        detail=msg,
    )
    return {"ok": True, "message": msg}


class RunReviewRequest(BaseModel):
    lookback_days: int = Field(default=90, ge=0, le=3650)
    use_llm: bool = True


class ReviewDecisionRequest(BaseModel):
    decision: str = Field(..., pattern="^(PENDING|ACCEPTED|REJECTED|DEFERRED)$")
    note: str = Field(default="", max_length=300)


@router.get("/reviews")
def api_reviews_list(request: Request, limit: int = Query(default=20, ge=1, le=100)):
    require_admin(request)
    sqlite_p, _ = _paths(request)
    return list_review_reports(sqlite_path=sqlite_p, limit=limit)


@router.get("/reviews/{review_id}")
def api_review_detail(request: Request, review_id: str):
    require_admin(request)
    sqlite_p, _ = _paths(request)
    row = get_review_report(review_id, sqlite_path=sqlite_p)
    if row is None:
        raise HTTPException(status_code=404, detail="未找到该复盘报告。")
    row["ai_copy_text"] = format_review_for_ai(row)
    return row


@router.post("/reviews/run")
def api_reviews_run(request: Request, body: RunReviewRequest):
    require_admin(request)
    if not _REVIEW_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="已有复盘任务正在运行，请等待完成后再试。")
    try:
        sqlite_p, duckdb_p = _paths(request)
        return run_and_save_project_review(
            duckdb_path=duckdb_p,
            sqlite_path=sqlite_p,
            lookback_days=body.lookback_days,
            use_llm=body.use_llm,
        )
    finally:
        _REVIEW_LOCK.release()


@router.post("/reviews/{review_id}/decision")
def api_review_decision(request: Request, review_id: str, body: ReviewDecisionRequest):
    require_admin(request)
    sqlite_p, _ = _paths(request)
    updated = update_review_decision(
        review_id=review_id,
        decision=body.decision,  # type: ignore[arg-type]
        note=body.note,
        sqlite_path=sqlite_p,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="未找到该复盘报告。")
    return updated
