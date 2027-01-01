from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from src.config import SQLITE_PATH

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
"""


def get_sqlite_connection(db_path: Path | str = SQLITE_PATH) -> sqlite3.Connection:
    con = sqlite3.connect(str(db_path), timeout=5.0)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode = WAL;")
    con.execute("PRAGMA busy_timeout = 5000;")
    return con


def init_sqlite(db_path: Path | str = SQLITE_PATH) -> None:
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
