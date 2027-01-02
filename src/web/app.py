"""FastAPI Web Application factory + 4 plain-Chinese AmberFund Plan-B Workbench Pages + Admin Gate."""
from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
import threading
from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from src.config import DUCKDB_PATH, SQLITE_PATH
from src.db.sqlite_client import get_sqlite_connection, get_sync_health, init_sqlite, list_system_logs
from src.evolution.ai_reviewer import format_review_for_ai, list_review_reports
from src.web.api import (
    api_alerts,
    api_dashboard,
    api_evolution_versions,
    api_health,
    api_market_sectors,
    api_system_integration_status,
    api_tracking_list,
    api_vetos,
    router as api_router,
)
from src.web.auth import get_auth_source, is_admin_authenticated, is_password_configured, web_setup_allowed
from src.web.jobs import get_job_status
from src.web.labels import (
    ALERT_CODE_LABELS,
    ALERT_LABELS,
    REGIME_LABELS,
    SECTOR_LABELS,
    VETO_LABELS,
    build_rec_plain_reason,
    comp3_grade,
    score_bar_meta,
    sector_zh,
    veto_zh,
)

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
STATIC_DIR = Path(__file__).resolve().parent / "static"


_ALLOWED_DATE_TABLES = {"daily_recommendations", "veto_audit_log"}


def _run_embedded_scheduler() -> None:
    """Daily scheduler loop embedded in the web container (single-container deployment)."""
    from src.pipeline.scheduler import run_scheduler_loop

    limit = int(os.getenv("DAILY_RUN_LIMIT", "0"))
    run_scheduler_loop(
        hour=int(os.getenv("DAILY_RUN_HOUR", "8")),
        minute=int(os.getenv("DAILY_RUN_MINUTE", "15")),
        limit=None if limit <= 0 else limit,
        lookback_days=int(os.getenv("DAILY_RUN_LOOKBACK_DAYS", "600")),
        max_workers=int(os.getenv("DAILY_RUN_WORKERS", "12")),
        run_on_start=os.getenv("RUN_ON_START", "0") == "1",
    )



def _list_available_dates(sqlite_path: Path, table: str, limit: int = 30) -> list[str]:
    if table not in _ALLOWED_DATE_TABLES:
        raise ValueError(f"Unsupported date table: {table}")
    con = get_sqlite_connection(sqlite_path)
    try:
        rows = con.execute(
            f"SELECT DISTINCT trade_date FROM {table} ORDER BY trade_date DESC LIMIT ?", (limit,)
        ).fetchall()
        return [str(r["trade_date"]) for r in rows if r["trade_date"]]
    finally:
        con.close()


def _get_veto_reason_stats(sqlite_path: Path, trade_date: str | None) -> tuple[int, list[dict[str, object]]]:
    """Aggregate full-table veto counts by reason (never truncated by page/API list limits)."""
    if not trade_date:
        return 0, []
    con = get_sqlite_connection(sqlite_path)
    try:
        rows = con.execute(
            """
            SELECT veto_reason, COUNT(*) AS c
            FROM veto_audit_log
            WHERE trade_date = ?
            GROUP BY veto_reason
            ORDER BY CASE WHEN veto_reason = 'SKIP_TOP5_PCT' THEN 1 ELSE 0 END ASC, c DESC, veto_reason ASC
            """,
            (trade_date,),
        ).fetchall()
    finally:
        con.close()
    stats = [{"code": str(r["veto_reason"]), "name": veto_zh(str(r["veto_reason"]))[0], "count": int(r["c"])} for r in rows]
    total = sum(int(s["count"]) for s in stats)
    return total, stats


def _get_sidebar_stats(sqlite_path: Path) -> dict[str, object]:
    con = get_sqlite_connection(sqlite_path)
    try:
        row = con.execute("SELECT MAX(trade_date) AS dt FROM daily_recommendations").fetchone()
        latest_dt = str(row["dt"]) if (row and row["dt"]) else None
        active_cnt = int(con.execute("SELECT COUNT(*) AS c FROM tracked_funds WHERE status = 'ACTIVE'").fetchone()["c"])
        red_cnt = 0
        veto_cnt = 0
        if latest_dt:
            red_cnt = int(
                con.execute(
                    "SELECT COUNT(*) AS c FROM turning_point_alerts WHERE trade_date = ? AND severity = 'RED'",
                    (latest_dt,),
                ).fetchone()["c"]
            )
            veto_cnt = int(
                con.execute(
                    "SELECT COUNT(*) AS c FROM veto_audit_log WHERE trade_date = ?",
                    (latest_dt,),
                ).fetchone()["c"]
            )
    finally:
        con.close()
    return {
        "latest_date": latest_dt,
        "active_count": active_cnt,
        "red_count": red_cnt,
        "veto_count": veto_cnt,
        "sync_health": get_sync_health(sqlite_path),
    }


def create_app(
    sqlite_path: Path | str = SQLITE_PATH,
    duckdb_path: Path | str = DUCKDB_PATH,
) -> FastAPI:
    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        if os.getenv("RUN_SCHEDULER", "0") == "1":
            threading.Thread(target=_run_embedded_scheduler, name="daily-scheduler", daemon=True).start()
        yield

    app = FastAPI(
        title="Alpha Fund Engine v2.0",
        description="A股纯主动权益基金推荐与反转预警系统",
        version="2.0.0",
        lifespan=_lifespan,
    )
    app.state.sqlite_path = Path(sqlite_path)
    app.state.duckdb_path = Path(duckdb_path)
    init_sqlite(app.state.sqlite_path)

    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    templates.env.globals.update(
        {
            "sector_zh": sector_zh,
            "veto_zh": veto_zh,
            "score_bar_meta": score_bar_meta,
            "comp3_grade": comp3_grade,
            "build_rec_plain_reason": build_rec_plain_reason,
            "REGIME_LABELS": REGIME_LABELS,
            "ALERT_LABELS": ALERT_LABELS,
            "ALERT_CODE_LABELS": ALERT_CODE_LABELS,
            "SECTOR_LABELS": SECTOR_LABELS,
            "VETO_LABELS": VETO_LABELS,
        }
    )
    app.include_router(api_router)
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def page_dashboard(request: Request, trade_date: str | None = Query(default=None)):
        dash = api_dashboard(request=request, trade_date=trade_date)
        red_alerts = (
            api_alerts(request=request, trade_date=dash.trade_date, severity="RED", fund_code=None)
            if dash.trade_date
            else []
        )
        health = api_health(request=request)
        dates = _list_available_dates(app.state.sqlite_path, "daily_recommendations")
        sectors = api_market_sectors(request=request, trade_date=dash.trade_date)
        sidebar = _get_sidebar_stats(app.state.sqlite_path)
        return templates.TemplateResponse(
            request=request,
            name="dashboard.html",
            context={
                "active_nav": "dashboard",
                "dash": dash,
                "red_alerts": red_alerts,
                "health": health,
                "available_dates": dates,
                "sectors": sectors,
                "sidebar": sidebar,
                "is_admin": is_admin_authenticated(request, app.state.sqlite_path),
            },
        )

    @app.get("/tracking", response_class=HTMLResponse)
    def page_tracking(
        request: Request,
        status: str = Query(default="ACTIVE"),
        alert_level: str = Query(default="ALL"),
        open_code: str | None = Query(default=None, alias="open"),
    ):
        items = api_tracking_list(request=request, status=status, alert_level=alert_level)
        all_active = api_tracking_list(request=request, status="ACTIVE", alert_level="ALL")
        recent_alerts = api_alerts(request=request, trade_date=None, severity="ALL", fund_code=None)[:8]
        counts = {
            "active": len(all_active),
            "red": sum(1 for x in all_active if x.alert_level == "RED"),
            "yellow": sum(1 for x in all_active if x.alert_level == "YELLOW"),
            "green": sum(1 for x in all_active if x.alert_level == "GREEN"),
            "archived": len(api_tracking_list(request=request, status="ARCHIVED", alert_level="ALL")),
        }
        return templates.TemplateResponse(
            request=request,
            name="tracking.html",
            context={
                "active_nav": "tracking",
                "items": items,
                "recent_alerts": recent_alerts,
                "open_code": open_code,
                "status": status,
                "alert_level": alert_level,
                "counts": counts,
                "sidebar": _get_sidebar_stats(app.state.sqlite_path),
                "is_admin": is_admin_authenticated(request, app.state.sqlite_path),
            },
        )

    @app.get("/vetos", response_class=HTMLResponse)
    def page_vetos(
        request: Request,
        trade_date: str | None = Query(default=None),
        reason: str = Query(default="ALL"),
        q: str = Query(default=""),
    ):
        health = api_health(request=request)
        effective_date = trade_date or health.latest_trade_date
        total_veto_count, reason_stats = _get_veto_reason_stats(app.state.sqlite_path, effective_date)
        items = api_vetos(
            request=request,
            trade_date=effective_date,
            reason=reason,
            q=q,
            limit=500,
        )
        dates = _list_available_dates(app.state.sqlite_path, "veto_audit_log")
        return templates.TemplateResponse(
            request=request,
            name="vetos.html",
            context={
                "active_nav": "vetos",
                "items": items,
                "total_veto_count": total_veto_count,
                "reason_stats": reason_stats,
                "trade_date": effective_date,
                "available_dates": dates,
                "reason": reason,
                "q": q,
                "sidebar": _get_sidebar_stats(app.state.sqlite_path),
            },
        )

    @app.get("/system", response_class=HTMLResponse)
    def page_system(request: Request):
        sqlite_p = app.state.sqlite_path
        configured = is_password_configured(sqlite_p)
        authed = is_admin_authenticated(request, sqlite_p)
        sidebar = _get_sidebar_stats(sqlite_p)
        if not configured or not authed:
            return templates.TemplateResponse(
                request=request,
                name="system_login.html",
                context={
                    "active_nav": "system",
                    "mode": "setup" if not configured else "login",
                    "auth_source": get_auth_source(sqlite_p),
                    "setup_allowed": web_setup_allowed(),
                    "sidebar": sidebar,
                },
            )
        health = api_health(request=request)
        versions = api_evolution_versions(request=request)
        integration = api_system_integration_status(request=request)
        job = get_job_status(sqlite_p)
        reviews = list_review_reports(sqlite_path=sqlite_p, limit=15)
        if reviews:
            reviews[0]["ai_copy_text"] = format_review_for_ai(reviews[0])
        system_logs = list_system_logs(sqlite_p, limit=50)
        return templates.TemplateResponse(
            request=request,
            name="system.html",
            context={
                "active_nav": "system",
                "is_admin": True,
                "health": health,
                "versions": versions,
                "integration": integration,
                "job": job,
                "reviews": reviews,
                "system_logs": system_logs,
                "auth_source": get_auth_source(sqlite_p),
                "sidebar": sidebar,
            },
        )

    return app


app = create_app()
