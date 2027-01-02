from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any
from zoneinfo import ZoneInfo
from src.config import SQLITE_PATH

_SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
_SYNC_HEALTH_KEY = "sync_health_status"

SQLITE_DDL = """
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS fund_meta (
    fund_code TEXT PRIMARY KEY,
    fund_name TEXT NOT NULL,
    share_class TEXT,
    parent_fund_code TEXT,
    fund_type TEXT,
    inception_date TEXT,
    latest_aum_cny REAL,
    purchase_status TEXT,
    daily_limit_cny REAL,
    a_sub_fee_10pct REAL DEFAULT 0.0015,
    c_service_fee_yr REAL DEFAULT 0.0040,
    is_active INTEGER DEFAULT 1,
    is_eligible INTEGER DEFAULT 1,
    latest_vol_242 REAL,
    liquidation_date TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS market_thermometer (
    trade_date TEXT PRIMARY KEY,
    regime TEXT NOT NULL,
    breadth_60 REAL NOT NULL,
    csi300_ret REAL NOT NULL,
    csi300_vol_ratio REAL NOT NULL,
    overheated_sectors_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS daily_recommendations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_date TEXT NOT NULL,
    rank INTEGER NOT NULL,
    role TEXT NOT NULL,
    fund_code TEXT NOT NULL,
    fund_name TEXT NOT NULL,
    comp3_score REAL NOT NULL,
    z_fit_etf REAL NOT NULL,
    z_peer_resid REAL NOT NULL,
    z_inv_dda REAL NOT NULL,
    consecutive_days INTEGER DEFAULT 1,
    primary_sector TEXT,
    trend_status TEXT DEFAULT 'STABILIZED',
    nav_vs_ma120 REAL,
    llm_summary TEXT,
    evolution_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(trade_date, fund_code)
);

CREATE TABLE IF NOT EXISTS tracked_funds (
    fund_code TEXT PRIMARY KEY,
    fund_name TEXT NOT NULL,
    first_rec_date TEXT NOT NULL,
    last_rec_date TEXT NOT NULL,
    rec_count INTEGER DEFAULT 1,
    first_rec_nav REAL,
    entry_nav_date TEXT,
    latest_nav REAL,
    cum_return_since_rec REAL DEFAULT 0.0,
    excess_vs_csi300 REAL DEFAULT 0.0,
    latest_rank_pct REAL,
    alert_level TEXT DEFAULT 'GREEN',
    status TEXT DEFAULT 'ACTIVE',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS turning_point_alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_date TEXT NOT NULL,
    fund_code TEXT NOT NULL,
    fund_name TEXT NOT NULL,
    alert_code TEXT NOT NULL,
    severity TEXT NOT NULL,
    title TEXT NOT NULL,
    detail TEXT NOT NULL,
    days_since_first_rec INTEGER,
    fee_tier_hint TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(trade_date, fund_code, alert_code)
);

CREATE TABLE IF NOT EXISTS veto_audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_date TEXT NOT NULL,
    fund_code TEXT NOT NULL,
    fund_name TEXT NOT NULL,
    comp3_score REAL NOT NULL,
    veto_reason TEXT NOT NULL,
    detail TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS llm_report_audits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fund_code TEXT NOT NULL,
    report_period TEXT NOT NULL,
    pos_tone_score REAL,
    profitable_investor_ratio REAL,
    stock_turnover_pct REAL,
    style_drift_risk TEXT,
    manager_change_risk INTEGER DEFAULT 0,
    veto_recommended INTEGER DEFAULT 0,
    summary_zh TEXT,
    evidence_quotes_json TEXT,
    audited_at TEXT NOT NULL,
    UNIQUE(fund_code, report_period)
);

CREATE TABLE IF NOT EXISTS llm_event_audits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fund_code TEXT NOT NULL,
    event_key TEXT NOT NULL,
    art_id TEXT,
    event_date TEXT NOT NULL,
    title TEXT NOT NULL,
    raw_event TEXT,
    audited_event TEXT NOT NULL,
    is_confirmed INTEGER NOT NULL DEFAULT 0,
    confidence REAL NOT NULL DEFAULT 0.0,
    reason_zh TEXT,
    evidence_quote TEXT,
    audited_at TEXT NOT NULL,
    UNIQUE(fund_code, event_key)
);

CREATE TABLE IF NOT EXISTS daily_briefings (
    trade_date TEXT PRIMARY KEY,
    headline TEXT NOT NULL,
    summary_md TEXT NOT NULL,
    used_llm INTEGER NOT NULL DEFAULT 0,
    model_name TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evolution_versions (
    version_id TEXT PRIMARY KEY,
    w_fit_etf REAL NOT NULL,
    w_peer_resid REAL NOT NULL,
    w_inv_dda REAL NOT NULL,
    pbo_score REAL,
    spa_pvalue REAL,
    is_active INTEGER DEFAULT 0,
    notes TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ai_review_reports (
    review_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    period_start TEXT,
    period_end TEXT,
    lookback_days INTEGER NOT NULL,
    sample_days INTEGER NOT NULL DEFAULT 0,
    used_llm INTEGER NOT NULL DEFAULT 0,
    model_name TEXT,
    overall_verdict TEXT NOT NULL,
    summary TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    report_json TEXT NOT NULL,
    user_decision TEXT NOT NULL DEFAULT 'PENDING',
    user_note TEXT
);

CREATE TABLE IF NOT EXISTS system_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    level TEXT NOT NULL,
    category TEXT NOT NULL,
    title TEXT NOT NULL,
    detail TEXT NOT NULL,
    trade_date TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_system_logs_id_desc ON system_logs(id DESC);
"""


_INITIALIZED_DBS: set[tuple[str, int, int]] = set()


def _db_file_key(db_path: Path | str) -> tuple[str, int, int] | None:
    p = Path(db_path)
    try:
        st = p.stat()
    except OSError:
        return None
    return (str(p.resolve()), int(st.st_dev), int(st.st_ino))


def get_sqlite_connection(db_path: Path | str = SQLITE_PATH) -> sqlite3.Connection:
    con = sqlite3.connect(str(db_path), timeout=5.0)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout = 5000;")
    return con


def init_sqlite(db_path: Path | str = SQLITE_PATH) -> None:
    key = _db_file_key(db_path)
    if key is not None and key in _INITIALIZED_DBS:
        return
    con = get_sqlite_connection(db_path)
    try:
        con.executescript(SQLITE_DDL)
        # Ensure new columns exist on migrated legacy fund_meta tables
        cols = {r["name"] for r in con.execute("PRAGMA table_info(fund_meta)").fetchall()}
        if "is_eligible" not in cols:
            con.execute("ALTER TABLE fund_meta ADD COLUMN is_eligible INTEGER DEFAULT 1")
        if "latest_vol_242" not in cols:
            con.execute("ALTER TABLE fund_meta ADD COLUMN latest_vol_242 REAL")
        tf_cols = {r["name"] for r in con.execute("PRAGMA table_info(tracked_funds)").fetchall()}
        if "entry_nav_date" not in tf_cols:
            con.execute("ALTER TABLE tracked_funds ADD COLUMN entry_nav_date TEXT")
        rec_cols = {r["name"] for r in con.execute("PRAGMA table_info(daily_recommendations)").fetchall()}
        if "trend_status" not in rec_cols:
            con.execute("ALTER TABLE daily_recommendations ADD COLUMN trend_status TEXT DEFAULT 'STABILIZED'")
        if "nav_vs_ma120" not in rec_cols:
            con.execute("ALTER TABLE daily_recommendations ADD COLUMN nav_vs_ma120 REAL")
        # Seed default v2.0.0 equal-weight evolution version if empty
        row = con.execute("SELECT COUNT(*) AS cnt FROM evolution_versions").fetchone()
        if row["cnt"] == 0:
            now = datetime.now(timezone.utc).isoformat()
            con.execute(
                """
                INSERT INTO evolution_versions
                (version_id, w_fit_etf, w_peer_resid, w_inv_dda, pbo_score, spa_pvalue, is_active, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                ("v2.0.0-equal", 0.3333, 0.3333, 0.3334, None, None, "Default Comp3 equal-weight baseline", now),
            )
        con.commit()
    finally:
        con.close()
    key = _db_file_key(db_path)
    if key is not None:
        _INITIALIZED_DBS.add(key)


def get_active_evolution_version(db_path: Path | str = SQLITE_PATH) -> dict:
    con = get_sqlite_connection(db_path)
    try:
        row = con.execute(
            "SELECT * FROM evolution_versions WHERE is_active = 1 ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return {
                "version_id": "v2.0.0-equal",
                "w_fit_etf": 1.0 / 3.0,
                "w_peer_resid": 1.0 / 3.0,
                "w_inv_dda": 1.0 / 3.0,
                "pbo_score": None,
                "spa_pvalue": None,
                "is_active": 1,
                "notes": "Fallback equal weight",
            }
        return dict(row)
    finally:
        con.close()


def activate_evolution_version(version_id: str, db_path: Path | str = SQLITE_PATH) -> dict | None:
    con = get_sqlite_connection(db_path)
    try:
        exists = con.execute(
            "SELECT * FROM evolution_versions WHERE version_id = ?", (version_id,)
        ).fetchone()
        if exists is None:
            return None
        con.execute("UPDATE evolution_versions SET is_active = 0")
        con.execute("UPDATE evolution_versions SET is_active = 1 WHERE version_id = ?", (version_id,))
        con.commit()
        row = con.execute(
            "SELECT * FROM evolution_versions WHERE version_id = ?", (version_id,)
        ).fetchone()
        return dict(row) if row else None
    finally:
        con.close()


def clear_recommendation_history(db_path: Path | str = SQLITE_PATH) -> dict[str, int]:
    """
    Clear recommendation & tracking history tables in SQLite in a single transaction,
    while preserving fund_meta, market_thermometer, evolution_versions, LLM audits, reviews, and settings.
    """
    init_sqlite(db_path)
    tables = (
        "daily_recommendations",
        "tracked_funds",
        "turning_point_alerts",
        "veto_audit_log",
        "daily_briefings",
    )
    deleted: dict[str, int] = {}
    con = get_sqlite_connection(db_path)
    try:
        for tbl in tables:
            cnt = int(con.execute(f"SELECT COUNT(*) AS c FROM {tbl}").fetchone()["c"])
            con.execute(f"DELETE FROM {tbl}")
            deleted[tbl] = cnt
        con.commit()
        return deleted
    finally:
        con.close()


def _now_shanghai_str() -> str:
    return datetime.now(_SHANGHAI_TZ).strftime("%Y-%m-%d %H:%M:%S")


def record_system_log(
    db_path: Path | str = SQLITE_PATH,
    *,
    level: str,
    category: str,
    title: str,
    detail: str,
    trade_date: str | None = None,
    max_rows: int = 500,
) -> None:
    """Persist an important operational event (sync failure, recovery, alignment, schedule, config) to SQLite."""
    lvl = str(level or "INFO").upper()
    if lvl not in {"ERROR", "WARN", "INFO"}:
        lvl = "INFO"
    cat = str(category or "SYSTEM").upper()[:24]
    title_s = str(title or "").strip()[:160]
    detail_s = str(detail or "").strip()[:1200]
    ts = _now_shanghai_str()
    try:
        init_sqlite(db_path)
        con = get_sqlite_connection(db_path)
        try:
            con.execute(
                """
                INSERT INTO system_logs (level, category, title, detail, trade_date, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (lvl, cat, title_s, detail_s, trade_date, ts),
            )
            if max_rows > 0:
                con.execute(
                    """
                    DELETE FROM system_logs
                    WHERE id NOT IN (SELECT id FROM system_logs ORDER BY id DESC LIMIT ?)
                    """,
                    (max_rows,),
                )
            con.commit()
        finally:
            con.close()
    except Exception:
        # Logging must never break the main pipeline
        pass


def list_system_logs(
    db_path: Path | str = SQLITE_PATH,
    *,
    level: str = "ALL",
    category: str = "ALL",
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Return newest-first important system logs for the admin Control Center."""
    init_sqlite(db_path)
    clauses: list[str] = []
    params: list[Any] = []
    lvl = str(level or "ALL").upper()
    if lvl in {"ERROR", "WARN", "INFO"}:
        clauses.append("level = ?")
        params.append(lvl)
    cat = str(category or "ALL").upper()
    if cat and cat != "ALL":
        clauses.append("category = ?")
        params.append(cat)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    lim = max(1, min(int(limit), 200))
    con = get_sqlite_connection(db_path)
    try:
        rows = con.execute(
            f"SELECT id, level, category, title, detail, trade_date, created_at FROM system_logs {where} ORDER BY id DESC LIMIT ?",
            (*params, lim),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()


def set_sync_health(
    db_path: Path | str = SQLITE_PATH,
    *,
    status: str,
    message: str,
    source: str = "scheduler",
    trade_date: str | None = None,
    expected_date: str | None = None,
    stats: dict[str, Any] | None = None,
) -> None:
    """Persist latest data sync health status in app_settings so Web pages can display download failure banners."""
    st = "error" if str(status).lower() == "error" else "ok"
    ts = _now_shanghai_str()
    payload = {
        "status": st,
        "message": str(message or "").strip()[:500],
        "source": str(source or "scheduler")[:24],
        "trade_date": trade_date,
        "expected_date": expected_date,
        "updated_at": ts,
        "stats": stats or {},
    }
    try:
        init_sqlite(db_path)
        con = get_sqlite_connection(db_path)
        try:
            con.execute(
                """
                INSERT INTO app_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (_SYNC_HEALTH_KEY, json.dumps(payload, ensure_ascii=False), ts),
            )
            con.commit()
        finally:
            con.close()
    except Exception:
        pass


def get_sync_health(db_path: Path | str = SQLITE_PATH) -> dict[str, Any]:
    """Return latest persisted data sync health status (safe for public banner display)."""
    default = {
        "status": "unknown",
        "message": "",
        "source": None,
        "trade_date": None,
        "expected_date": None,
        "updated_at": None,
        "stats": {},
    }
    try:
        init_sqlite(db_path)
        con = get_sqlite_connection(db_path)
        try:
            row = con.execute("SELECT value FROM app_settings WHERE key = ?", (_SYNC_HEALTH_KEY,)).fetchone()
        finally:
            con.close()
        if not row or not row["value"]:
            return default
        data = json.loads(row["value"])
        if not isinstance(data, dict):
            return default
        return {**default, **data}
    except Exception:
        return default
