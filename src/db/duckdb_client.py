from pathlib import Path
import time
import duckdb
from src.config import DUCKDB_PATH, DUCKDB_MEMORY_LIMIT, DUCKDB_THREADS, DUCKDB_TEMP_DIR

DUCKDB_DDL = """
CREATE TABLE IF NOT EXISTS fund_nav_daily (
    fund_code VARCHAR NOT NULL,
    trade_date DATE NOT NULL,
    unit_nav DOUBLE,
    cum_nav DOUBLE,
    cash_dividend DOUBLE DEFAULT 0.0,
    split_ratio DOUBLE DEFAULT 1.0,
    adj_nav DOUBLE,
    adj_return DOUBLE,
    PRIMARY KEY (fund_code, trade_date)
);

CREATE TABLE IF NOT EXISTS index_daily (
    index_code VARCHAR NOT NULL,
    index_name VARCHAR,
    index_type VARCHAR,
    trade_date DATE NOT NULL,
    close DOUBLE,
    pct_change DOUBLE,
    volume DOUBLE,
    amount DOUBLE,
    turnover_rate DOUBLE,
    PRIMARY KEY (index_code, trade_date)
);

CREATE TABLE IF NOT EXISTS sector_crowding_daily (
    sector_code VARCHAR NOT NULL,
    trade_date DATE NOT NULL,
    bias_20d_pctile DOUBLE,
    up_amt_40d_pctile DOUBLE,
    turnover_pctile DOUBLE,
    vol_price_corr_pctile DOUBLE,
    crowding_score DOUBLE,
    is_overheated BOOLEAN,
    PRIMARY KEY (sector_code, trade_date)
);

CREATE TABLE IF NOT EXISTS comp3_scores_daily (
    trade_date DATE NOT NULL,
    fund_code VARCHAR NOT NULL,
    vol_242 DOUBLE,
    fit_etf_alpha DOUBLE,
    peer_rep_resid DOUBLE,
    inv_dd_area DOUBLE,
    z_fit_etf DOUBLE,
    z_peer_resid DOUBLE,
    z_inv_dda DOUBLE,
    comp3_score DOUBLE,
    rank_pct DOUBLE,
    primary_sector VARCHAR,
    PRIMARY KEY (trade_date, fund_code)
);
"""


def get_duckdb_connection(
    db_path: Path | str = DUCKDB_PATH,
    read_only: bool = False,
) -> duckdb.DuckDBPyConnection:
    DUCKDB_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    attempts = 4 if read_only else 1
    last_err: Exception | None = None
    for i in range(attempts):
        try:
            con = duckdb.connect(str(db_path), read_only=read_only)
            con.execute(f"SET memory_limit = '{DUCKDB_MEMORY_LIMIT}';")
            con.execute(f"SET threads = {DUCKDB_THREADS};")
            con.execute(f"SET temp_directory = '{DUCKDB_TEMP_DIR}';")
            return con
        except duckdb.IOException as exc:
            last_err = exc
            if i < attempts - 1:
                time.sleep(0.25 * (i + 1))
    assert last_err is not None
    raise last_err


def init_duckdb(db_path: Path | str = DUCKDB_PATH) -> None:
    con = get_duckdb_connection(db_path, read_only=False)
    try:
        con.execute(DUCKDB_DDL)
    finally:
        con.close()
