"""Thread-safe free direct HTTP data fetcher with full-pool incremental DuckDB/SQLite sync (v2.0)."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import random
import re
import threading
import time
from typing import Any, Callable, TypeVar

import akshare as ak
import numpy as np
import pandas as pd
import requests

from src.config import (
    BENCHMARK_CODE,
    BROAD_STYLE_ETF_PROXIES,
    DUCKDB_PATH,
    SECTOR_ETF_PROXIES,
    SQLITE_PATH,
    PipelineCancelled,
)
from src.data.calendar import (
    expected_nav_trade_date,
    is_a_share_trading_day,
    now_shanghai,
    today_shanghai,
)
from src.db.duckdb_client import get_duckdb_connection, init_duckdb
from src.db.sqlite_client import get_sqlite_connection, init_sqlite, record_system_log, set_sync_health
from src.quant.universe import canonical_fund_base_name, is_clean_active_equity_name

_T = TypeVar("_T")


class DataIntegrityError(RuntimeError):
    """Raised when market data sync fails completeness or alignment gates (fail-closed: never emit recommendations)."""


def _check_cancelled(cancel_check: Callable[[], None] | None) -> None:
    if cancel_check is not None:
        cancel_check()


def _sleep_cancellable(
    seconds: float,
    sleep_fn: Callable[[float], None],
    cancel_check: Callable[[], None] | None,
) -> None:
    """Sleep in short slices so a force-stop request is honored quickly instead of after a long backoff."""
    if cancel_check is None:
        sleep_fn(seconds)
        return
    remaining = max(0.0, float(seconds))
    while remaining > 0:
        cancel_check()
        step = min(0.5, remaining)
        sleep_fn(step)
        remaining -= step
    cancel_check()


_RETRYABLE_STATUS_CODES = {403, 408, 429, 500, 502, 503, 504}
_RATE_LIMIT_STATUS_CODES = {403, 429}

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Referer": "https://fund.eastmoney.com/",
}
_ACWORTH_RE = re.compile(r"Data_ACWorthTrend\s*=\s*(\[.*?\]);", re.S)
_NETWORTH_RE = re.compile(r"Data_netWorthTrend\s*=\s*(\[.*?\]);", re.S)
_FLUCT_SCALE_RE = re.compile(r"Data_fluctuationScale\s*=\s*(\{.*?\});", re.S)
_SINA_HFQ_RE = re.compile(r"=\s*(\{.*?\})\s*(?:;|\r?\n|/\*|$)", re.S)
_ETF_SPLIT_ANOMALY_THRESHOLD = 0.22  # Beyond A-share ETF +/-20% daily limit -> indicates unadjusted split
_CAP_LIMIT_KEYWORDS = ("暂停大额申购", "限制大额申购", "调整大额申购")
_SELF_BUY_KEYWORDS = ("固有资金", "自购", "运用固有资金")
_CAP_LIMIT_EXCLUDE = ("恢复", "取消", "放宽", "解除")
# Own-money *redemption / selling* announcements must NOT be treated as self-purchase.
_SELF_BUY_EXCLUDE = ("赎回", "卖出", "减持", "转出")
_SELF_BUY_CONTEXT = ("申购", "认购", "投资", "买入", "增持", "持有")
_AMBIGUOUS_OR_RISK_KEYWORDS = (
    "暂停申购",
    "限制申购",
    "申购限额",
    "大额申购",
    "固有资金",
    "自购",
    "基金经理变更",
    "解聘基金经理",
    "基金经理离任",
    "清盘",
    "基金合同终止",
    "资产净值连续低于",
    "低于五千万元",
    "低于5000万元",
    "持有人数量连续",
    "巨额赎回",
    "暂停赎回",
    "延期办理赎回",
)
_SEVERE_RISK_KEYWORDS = (
    "基金经理变更",
    "解聘基金经理",
    "基金经理离任",
    "清盘",
    "基金合同终止",
    "资产净值连续低于",
    "低于五千万元",
    "低于5000万元",
    "持有人数量连续",
    "巨额赎回",
    "暂停赎回",
    "延期办理赎回",
)


def is_cap_limit_title(title: str) -> bool:
    return any(k in title for k in _CAP_LIMIT_KEYWORDS) and not any(k in title for k in _CAP_LIMIT_EXCLUDE)


def is_self_buy_title(title: str) -> bool:
    """Self-purchase announcement (manager buying its own fund); redemption by manager is excluded."""
    if any(k in title for k in _SELF_BUY_EXCLUDE):
        return False
    if "自购" in title:
        return True
    return any(k in title for k in ("固有资金", "运用固有资金")) and any(k in title for k in _SELF_BUY_CONTEXT)


def is_ambiguous_or_risk_announcement_title(title: str) -> bool:
    """Flag complex/disguised limit, manager-change, liquidation, or redemption notices for LLM semantic review."""
    t = str(title or "").strip()
    if not t:
        return False
    if any(k in t for k in _SEVERE_RISK_KEYWORDS):
        return True
    if any(k in t for k in _CAP_LIMIT_EXCLUDE) and "调整" not in t:
        return False
    return any(k in t for k in _AMBIGUOUS_OR_RISK_KEYWORDS)
_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(DEFAULT_HEADERS)
        _THREAD_LOCAL.session = sess
    return sess


def _backoff_seconds(
    attempt: int,
    *,
    base_delay: float = 0.4,
    rate_limited: bool = False,
    retry_after: str | None = None,
) -> float:
    if retry_after:
        try:
            ra = float(retry_after)
            if np.isfinite(ra) and ra > 0:
                return min(max(ra, 1.0), 15.0)
        except ValueError:
            pass
    if rate_limited:
        return min(12.0, 1.5 * (2**attempt) + random.uniform(0.2, 0.8))
    return min(8.0, base_delay * (2**attempt) + random.uniform(0.05, 0.35))


def _call_with_retry(
    fn: Callable[[], _T],
    *,
    retries: int = 3,
    base_delay: float = 0.6,
    label: str = "",
    sleep_fn: Callable[[float], None] = time.sleep,
) -> _T:
    """Retry AkShare / upstream calls with exponential backoff + jitter on transient network or rate-limit errors."""
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            res = fn()
            if isinstance(res, pd.DataFrame) and res.empty:
                raise RuntimeError(f"{label or 'upstream'} returned empty DataFrame")
            if res is None:
                raise RuntimeError(f"{label or 'upstream'} returned None")
            return res
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                msg = str(exc).lower()
                is_rl = ("429" in msg) or ("403" in msg) or ("too many" in msg) or ("rate" in msg)
                sleep_fn(_backoff_seconds(attempt, base_delay=base_delay, rate_limited=is_rl))
    assert last_exc is not None
    raise last_exc


def _parse_pingzhongdata_aum_cny(text: str) -> float | None:
    """Extract latest net asset scale (CNY) from Eastmoney pingzhongdata `Data_fluctuationScale` (unit: 亿元)."""
    m = _FLUCT_SCALE_RE.search(text or "")
    if not m:
        return None
    try:
        payload = json.loads(m.group(1))
    except Exception:
        return None
    series = payload.get("series") if isinstance(payload, dict) else None
    if not isinstance(series, list) or not series:
        return None
    for item in reversed(series):
        val_raw = item.get("y") if isinstance(item, dict) else item
        if val_raw in (None, ""):
            continue
        try:
            val_yi = float(val_raw)
        except Exception:
            continue
        if np.isfinite(val_yi) and val_yi > 0:
            return round(val_yi * 1e8, 2)
    return None


def _parse_pingzhongdata_nav(
    text: str,
    fund_code: str,
    min_date: date | None = None,
) -> pd.DataFrame:
    """
    Parse Eastmoney pingzhongdata JS into dividend-reinvested adjusted NAV series.
    - Preferred: `Data_netWorthTrend` (unit_nav `y` + true daily `equityReturn` on dividend/split days),
      building a time-invariant forward-adjusted `adj_nav` anchored at inception (`adj_nav[0] = unit_nav[0]`).
      This eliminates the additive-dividend denominator distortion present in `Data_ACWorthTrend`.
    - Fallback: `Data_ACWorthTrend` when `Data_netWorthTrend` is absent/empty.
    - Also attaches `latest_aum_cny` (parsed from `Data_fluctuationScale`) into `df.attrs`.
    """
    latest_aum = _parse_pingzhongdata_aum_cny(text)
    ac_map: dict[date, float] = {}
    m_ac = _ACWORTH_RE.search(text)
    if m_ac:
        try:
            raw_ac = json.loads(m_ac.group(1))
        except Exception:
            raw_ac = []
        for item in raw_ac or []:
            if len(item) < 2 or item[1] is None:
                continue
            try:
                val = float(item[1])
                if not np.isfinite(val) or val <= 0:
                    continue
                dt = datetime.fromtimestamp(item[0] / 1000.0, tz=timezone(timedelta(hours=8))).date()
                ac_map[dt] = val
            except Exception:
                continue

    m_nw = _NETWORTH_RE.search(text)
    if m_nw:
        try:
            raw_nw = json.loads(m_nw.group(1))
        except Exception:
            raw_nw = []
        nw_rows: list[tuple[date, float, float | None, str]] = []
        for item in raw_nw or []:
            if not isinstance(item, dict) or item.get("x") is None or item.get("y") is None:
                continue
            try:
                y_val = float(item["y"])
                if not np.isfinite(y_val) or y_val <= 0:
                    continue
                dt = datetime.fromtimestamp(item["x"] / 1000.0, tz=timezone(timedelta(hours=8))).date()
                eq_raw = item.get("equityReturn")
                eq_pct: float | None = None
                if eq_raw not in (None, ""):
                    ev = float(eq_raw)
                    if np.isfinite(ev):
                        eq_pct = ev
                um = str(item.get("unitMoney") or "").strip()
                nw_rows.append((dt, y_val, eq_pct, um))
            except Exception:
                continue

        if nw_rows:
            df = pd.DataFrame(nw_rows, columns=["trade_date", "unit_nav", "eq_pct", "unit_money"])
            df = df.drop_duplicates("trade_date", keep="last").sort_values("trade_date").reset_index(drop=True)
            y_arr = df["unit_nav"].to_numpy(dtype=float)
            eq_arr = df["eq_pct"].to_numpy(dtype=float)
            um_arr = df["unit_money"].to_numpy()
            n = len(df)
            adj = np.empty(n, dtype=float)
            rets = np.zeros(n, dtype=float)
            adj[0] = y_arr[0]
            for i in range(1, n):
                raw_r = y_arr[i] / y_arr[i - 1] - 1.0
                eq_r = eq_arr[i] / 100.0 if np.isfinite(eq_arr[i]) else np.nan
                has_event = bool(um_arr[i]) or (np.isfinite(eq_r) and abs(raw_r - eq_r) > 0.003)
                if has_event and np.isfinite(eq_r) and (-0.50 < eq_r < 2.0):
                    r = float(eq_r)
                else:
                    r = float(raw_r)
                rets[i] = r
                adj[i] = adj[i - 1] * (1.0 + r)
            df["adj_nav"] = adj
            df["adj_return"] = rets
            df["cum_nav"] = [ac_map.get(d, float(a)) for d, a in zip(df["trade_date"], adj)]
            if min_date is not None:
                df = df[df["trade_date"] >= min_date].reset_index(drop=True)
            if df.empty:
                return pd.DataFrame()
            df.insert(0, "fund_code", str(fund_code))
            out_df = df[["fund_code", "trade_date", "unit_nav", "cum_nav", "adj_nav", "adj_return"]]
            if latest_aum is not None:
                out_df.attrs["latest_aum_cny"] = latest_aum
            return out_df

    # Fallback: Data_ACWorthTrend only
    if not ac_map:
        return pd.DataFrame()
    rows = [(dt, val) for dt, val in sorted(ac_map.items()) if min_date is None or dt >= min_date]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["trade_date", "adj_nav"]).reset_index(drop=True)
    df["unit_nav"] = df["adj_nav"]
    df["cum_nav"] = df["adj_nav"]
    df["adj_return"] = df["adj_nav"].pct_change().fillna(0.0)
    df.insert(0, "fund_code", str(fund_code))
    out_df = df[["fund_code", "trade_date", "unit_nav", "cum_nav", "adj_nav", "adj_return"]]
    if latest_aum is not None:
        out_df.attrs["latest_aum_cny"] = latest_aum
    return out_df


def fetch_pingzhongdata_nav(
    fund_code: str,
    min_date: date | None = None,
    timeout: float = 10.0,
    retries: int = 3,
    status: dict[str, Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    cancel_check: Callable[[], None] | None = None,
) -> pd.DataFrame:
    """
    Fetch dividend-reinvested adjusted NAV series directly from Eastmoney pingzhongdata (thread-safe, zero py_mini_racer).
    Distinguishes network/HTTP/rate-limit failures (`status["failed"] = True`) from legitimate empty/new funds.
    Returns DataFrame with columns: [fund_code, trade_date, unit_nav, cum_nav, adj_nav, adj_return].
    """
    _check_cancelled(cancel_check)
    url = f"https://fund.eastmoney.com/pingzhongdata/{fund_code}.js"
    sess = _get_session()
    if status is not None:
        status.setdefault("failed", False)
        status.setdefault("rate_limited", False)

    for attempt in range(retries + 1):
        _check_cancelled(cancel_check)
        try:
            resp = sess.get(url, timeout=min(timeout, 10.0))
            if resp.status_code in _RETRYABLE_STATUS_CODES:
                is_rl = resp.status_code in _RATE_LIMIT_STATUS_CODES
                if status is not None and is_rl:
                    status["rate_limited"] = True
                if attempt < retries:
                    _sleep_cancellable(
                        _backoff_seconds(
                            attempt,
                            base_delay=0.5,
                            rate_limited=is_rl,
                            retry_after=resp.headers.get("Retry-After"),
                        ),
                        sleep_fn,
                        cancel_check,
                    )
                    continue
                if status is not None:
                    status["failed"] = True
                    status["reason"] = f"HTTP {resp.status_code}"
                return pd.DataFrame()
            resp.raise_for_status()
            df = _parse_pingzhongdata_nav(resp.text, fund_code=str(fund_code), min_date=min_date)
            if status is not None:
                status["failed"] = False
            return df
        except PipelineCancelled:
            raise
        except Exception as exc:
            if attempt < retries:
                _sleep_cancellable(_backoff_seconds(attempt, base_delay=0.4), sleep_fn, cancel_check)
            else:
                if status is not None:
                    status["failed"] = True
                    status["reason"] = str(exc)
    return pd.DataFrame()


def fetch_jjgg_events(
    fund_code: str,
    since_date: date | None = None,
    max_pages: int = 5,
    page_size: int = 50,
    timeout: float = 10.0,
    retries: int = 3,
    status: dict[str, Any] | None = None,
    include_review_candidates: bool = False,
    sleep_fn: Callable[[float], None] = time.sleep,
    cancel_check: Callable[[], None] | None = None,
) -> list[dict[str, Any]]:
    """Fetch fund announcements from Eastmoney JJGG API (type=0) and extract CAP_LIMIT & SELF_BUY events."""
    _check_cancelled(cancel_check)
    url = "https://api.fund.eastmoney.com/f10/JJGG"
    headers = {"Referer": "https://fundf10.eastmoney.com/"}
    sess = _get_session()
    events: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    if status is not None:
        status.setdefault("failed", False)
        status.setdefault("rate_limited", False)

    for page in range(1, max_pages + 1):
        _check_cancelled(cancel_check)
        params = {
            "fundcode": str(fund_code),
            "pageIndex": page,
            "pageSize": page_size,
            "type": 0,
        }
        data: list[dict[str, Any]] = []
        for attempt in range(retries + 1):
            _check_cancelled(cancel_check)
            try:
                resp = sess.get(url, params=params, headers=headers, timeout=min(timeout, 10.0))
                if resp.status_code in _RETRYABLE_STATUS_CODES:
                    is_rl = resp.status_code in _RATE_LIMIT_STATUS_CODES
                    if status is not None and is_rl:
                        status["rate_limited"] = True
                    if attempt < retries:
                        _sleep_cancellable(
                            _backoff_seconds(
                                attempt,
                                base_delay=0.4,
                                rate_limited=is_rl,
                                retry_after=resp.headers.get("Retry-After"),
                            ),
                            sleep_fn,
                            cancel_check,
                        )
                        continue
                    if status is not None:
                        status["failed"] = True
                    return events
                resp.raise_for_status()
                payload = resp.json()
                data = payload.get("Data") or []
                break
            except PipelineCancelled:
                raise
            except Exception:
                if attempt < retries:
                    _sleep_cancellable(_backoff_seconds(attempt, base_delay=0.35), sleep_fn, cancel_check)
                else:
                    if status is not None:
                        status["failed"] = True
                    return events
        if not data:
            break

        stop_paging = False
        for item in data:
            pub_raw = str(item.get("PUBLISHDATEDesc") or item.get("PUBLISHDATE") or "")[:10]
            if len(pub_raw) != 10:
                continue
            try:
                pub_dt = date.fromisoformat(pub_raw)
            except ValueError:
                continue
            if since_date is not None and pub_dt < since_date:
                stop_paging = True
                continue
            title = str(item.get("TITLE") or "").strip()
            if not title:
                continue
            art_id = str(item.get("ID") or "").strip()
            matched_rule = False

            if is_cap_limit_title(title):
                matched_rule = True
                key = (str(fund_code), pub_raw, "CAP_LIMIT")
                if key not in seen:
                    seen.add(key)
                    events.append(
                        {"fund_code": str(fund_code), "date": pub_raw, "event": "CAP_LIMIT", "title": title, "art_id": art_id}
                    )

            if is_self_buy_title(title):
                matched_rule = True
                key = (str(fund_code), pub_raw, "SELF_BUY")
                if key not in seen:
                    seen.add(key)
                    events.append(
                        {"fund_code": str(fund_code), "date": pub_raw, "event": "SELF_BUY", "title": title, "art_id": art_id}
                    )

            if include_review_candidates and not matched_rule and is_ambiguous_or_risk_announcement_title(title):
                key = (str(fund_code), pub_raw, f"CAND:{art_id or title[:30]}")
                if key not in seen:
                    seen.add(key)
                    events.append(
                        {
                            "fund_code": str(fund_code),
                            "date": pub_raw,
                            "event": "REVIEW_CANDIDATE",
                            "title": title,
                            "art_id": art_id,
                        }
                    )

        if stop_paging:
            break

    return events


def fetch_jjgg_events_batch(
    fund_codes: list[str],
    since_date: date | None = None,
    max_workers: int = 10,
    include_review_candidates: bool = False,
    recovery_cooldown_sec: float = 1.5,
    sleep_fn: Callable[[float], None] = time.sleep,
    cancel_check: Callable[[], None] | None = None,
) -> pd.DataFrame:
    """Thread-safe batch fetcher for JJGG events with automatic low-concurrency recovery pass on failures."""
    if not fund_codes:
        return pd.DataFrame(columns=["fund_code", "date", "event", "title"])
    if since_date is None:
        since_date = today_shanghai() - timedelta(days=90)
    all_events: list[dict[str, Any]] = []
    statuses: dict[str, dict[str, Any]] = {c: {} for c in fund_codes}

    def _run_pass(codes: list[str], workers: int) -> None:
        _check_cancelled(cancel_check)
        pool = ThreadPoolExecutor(max_workers=max(1, workers))
        futs: dict[Any, str] = {}
        try:
            for c in codes:
                submit_kwargs: dict[str, Any] = {"status": statuses[c]}
                if include_review_candidates:
                    submit_kwargs["include_review_candidates"] = True
                if cancel_check is not None:
                    submit_kwargs["cancel_check"] = cancel_check
                futs[pool.submit(fetch_jjgg_events, c, since_date, **submit_kwargs)] = c
            for fut in as_completed(futs):
                _check_cancelled(cancel_check)
                code = futs[fut]
                try:
                    all_events.extend(fut.result())
                except PipelineCancelled:
                    raise
                except Exception:
                    statuses[code]["failed"] = True
        except BaseException:
            for f in futs:
                f.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=True)

    _run_pass(list(fund_codes), max_workers)
    retry_codes = sorted(c for c, s in statuses.items() if s.get("failed"))
    if retry_codes:
        is_rl = any(statuses[c].get("rate_limited") for c in retry_codes)
        if recovery_cooldown_sec > 0:
            _sleep_cancellable(recovery_cooldown_sec * (2.0 if is_rl else 1.0), sleep_fn, cancel_check)
        for c in retry_codes:
            statuses[c] = {}
        _run_pass(retry_codes, max(2, max_workers // 3))

    failed_codes = sorted(c for c, s in statuses.items() if s.get("failed"))
    out = pd.DataFrame(all_events) if all_events else pd.DataFrame(columns=["fund_code", "date", "event", "title"])
    if not out.empty:
        out = out.drop_duplicates(subset=["fund_code", "date", "event", "title"]).reset_index(drop=True)
    # Callers MUST check `failed_codes`: an empty event list for a failed fetch means "unverified", not "clean".
    out.attrs["failed_codes"] = failed_codes
    out.attrs["requested_codes"] = list(fund_codes)
    return out


def fetch_etf_hfq_factors_sina(
    symbol: str,
    timeout: float = 10.0,
    retries: int = 2,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> pd.DataFrame | None:
    """
    Fetch ETF split & dividend schedule from Sina `hfq.js` (same host as `ak.fund_etf_hist_sina`).
    Returns DataFrame[date, s, u] (may be empty if the ETF has no splits/dividends), or None on network/HTTP error.
    """
    url = f"https://finance.sina.com.cn/realstock/company/{symbol}/hfq.js"
    sess = _get_session()
    headers = {"Referer": "https://finance.sina.com.cn/"}
    for attempt in range(retries + 1):
        try:
            resp = sess.get(url, headers=headers, timeout=min(timeout, 10.0))
            if resp.status_code == 404:
                return pd.DataFrame(columns=["date", "s", "u"])
            if resp.status_code in _RETRYABLE_STATUS_CODES:
                if attempt < retries:
                    sleep_fn(
                        _backoff_seconds(
                            attempt,
                            base_delay=0.4,
                            rate_limited=resp.status_code in _RATE_LIMIT_STATUS_CODES,
                            retry_after=resp.headers.get("Retry-After"),
                        )
                    )
                    continue
                return None
            resp.raise_for_status()
            m = _SINA_HFQ_RE.search(resp.text)
            if not m:
                return pd.DataFrame(columns=["date", "s", "u"])
            payload = json.loads(m.group(1))
            entries = payload.get("data") if isinstance(payload, dict) else None
            if not entries:
                return pd.DataFrame(columns=["date", "s", "u"])
            rows: list[tuple[date, float, float]] = []
            for item in entries:
                d_raw = str(item.get("d") or "").strip()[:10]
                if len(d_raw) != 10 or d_raw == "1900-01-01":
                    continue
                try:
                    dt = date.fromisoformat(d_raw)
                    s_val = float(item.get("s", 1.0))
                    u_val = float(item.get("u", 0.0))
                    if np.isfinite(s_val) and s_val > 0 and np.isfinite(u_val) and u_val >= 0:
                        rows.append((dt, s_val, u_val))
                except Exception:
                    continue
            if not rows:
                return pd.DataFrame(columns=["date", "s", "u"])
            fdf = pd.DataFrame(rows, columns=["date", "s", "u"]).drop_duplicates("date", keep="last")
            return fdf.sort_values("date").reset_index(drop=True)
        except Exception:
            if attempt < retries:
                sleep_fn(_backoff_seconds(attempt, base_delay=0.4))
            else:
                return None
    return None


def _apply_etf_hfq_adjustment(close_series: pd.Series, trade_dates: pd.Series, factors: pd.DataFrame | None) -> pd.Series:
    """
    Construct backward-adjusted (前复权) total-return ETF close prices using Sina `(s, u)` split/dividend factors.
    Anchored so `adj_close[-1] == raw_close[-1]`, eliminating fake -50%/-66% drops on ETF share-split days.
    """
    raw_close = close_series.to_numpy(dtype=float)
    n = len(raw_close)
    if n == 0 or factors is None or factors.empty:
        return close_series.astype(float)

    f_sorted = factors.sort_values("date").reset_index(drop=True)
    f_dates = f_sorted["date"].to_numpy()
    f_s = f_sorted["s"].to_numpy(dtype=float)
    f_u = f_sorted["u"].to_numpy(dtype=float)

    td_arr = trade_dates.to_numpy()
    pos = np.searchsorted(f_dates, td_arr, side="right") - 1
    s_arr = np.where(pos >= 0, f_s[np.maximum(pos, 0)], 1.0)
    u_arr = np.where(pos >= 0, f_u[np.maximum(pos, 0)], 0.0)

    adj = np.empty(n, dtype=float)
    adj[0] = 1.0
    for i in range(1, n):
        c_prev, c_cur = raw_close[i - 1], raw_close[i]
        if c_prev <= 0 or c_cur <= 0:
            adj[i] = adj[i - 1]
            continue
        if s_arr[i] == s_arr[i - 1] and u_arr[i] == u_arr[i - 1]:
            mult = c_cur / c_prev
        else:
            prev_val = c_prev * s_arr[i - 1]
            cur_val = c_cur * s_arr[i] + max(0.0, u_arr[i] - u_arr[i - 1])
            mult = (cur_val / prev_val) if (prev_val > 0 and cur_val > 0) else (c_cur / c_prev)
        adj[i] = adj[i - 1] * mult

    if adj[-1] > 0 and raw_close[-1] > 0:
        adj = adj * (raw_close[-1] / adj[-1])
    return pd.Series(adj, index=close_series.index, dtype=float)


def _normalize_index_df(
    df: pd.DataFrame,
    index_code: str,
    index_name: str,
    index_type: str,
    min_date: date,
    hfq_factors: pd.DataFrame | None = None,
) -> pd.DataFrame:
    out = df.copy()
    out["trade_date"] = pd.to_datetime(out["date"]).dt.date
    out = out.sort_values("trade_date").drop_duplicates("trade_date", keep="last").reset_index(drop=True)
    raw_close = out["close"].astype(float)
    out["volume"] = out["volume"].astype(float) if "volume" in out.columns else 0.0
    # Compute CNY turnover amount from RAW close * volume BEFORE split adjustment so amount stays continuous across splits.
    if "amount" in out.columns:
        out["amount"] = out["amount"].astype(float).fillna(0.0)
    else:
        out["amount"] = raw_close * out["volume"]
    out["close"] = _apply_etf_hfq_adjustment(raw_close, out["trade_date"], hfq_factors)
    out["pct_change"] = out["close"].pct_change().fillna(0.0)
    amt_ma = out["amount"].rolling(250, min_periods=20).mean().replace(0.0, np.nan)
    out["turnover_rate"] = (out["amount"] / amt_ma).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    out = out[out["trade_date"] >= min_date].copy()
    out["index_code"] = index_code
    out["index_name"] = index_name
    out["index_type"] = index_type
    return out[
        ["index_code", "index_name", "index_type", "trade_date", "close", "pct_change", "volume", "amount", "turnover_rate"]
    ]


def _fetch_adjusted_sector_etf(
    sec_code: str,
    etf_sym: str,
    sec_name: str,
    min_date: date,
    *,
    index_type: str = "SECTOR",
    retries: int = 3,
    base_delay: float = 0.5,
    label_suffix: str = "",
    sleep_fn: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    raw = _call_with_retry(
        lambda s=etf_sym: ak.fund_etf_hist_sina(symbol=s),
        retries=retries,
        base_delay=base_delay,
        label=f"{sec_code}({etf_sym}){label_suffix}",
        sleep_fn=sleep_fn,
    )
    hfq_factors = fetch_etf_hfq_factors_sina(etf_sym, retries=2, sleep_fn=sleep_fn)
    norm = _normalize_index_df(raw, sec_code, sec_name, index_type, min_date, hfq_factors=hfq_factors)
    if hfq_factors is None:
        max_jump = float(norm["pct_change"].abs().max()) if not norm.empty else 0.0
        if max_jump > _ETF_SPLIT_ANOMALY_THRESHOLD:
            raise DataIntegrityError(
                f"ETF {sec_code} ({etf_sym}) 检测到疑似未复权拆分跳变 ({max_jump:.1%}) 且复权因子拉取失败。"
            )
    return norm


def sync_indices_to_duckdb(
    duckdb_path: Path | str = DUCKDB_PATH,
    min_date: date | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[int, date]:
    """
    Sync 17 sector ETFs + bond proxy (split/dividend adjusted via Sina hfq.js) + CSI 300 benchmark.
    Fail-closed: raises DataIntegrityError if benchmark or any required sector/bond ETF fails after recovery.
    Returns (rows, latest_bm_date).
    """
    init_duckdb(duckdb_path)
    if min_date is None:
        min_date = today_shanghai() - timedelta(days=600)

    frames: list[pd.DataFrame] = []
    try:
        bm_raw = _call_with_retry(
            lambda: ak.index_zh_daily_sina(symbol=BENCHMARK_CODE),
            retries=3,
            base_delay=0.6,
            label=BENCHMARK_CODE,
            sleep_fn=sleep_fn,
        )
    except Exception as exc:
        raise DataIntegrityError(f"沪深300基准拉取失败 ({BENCHMARK_CODE}): {exc}") from exc

    bm_norm = _normalize_index_df(bm_raw, BENCHMARK_CODE, "沪深300", "BENCHMARK", min_date)
    if bm_norm.empty:
        raise DataIntegrityError(f"沪深300基准过滤后无有效记录 ({BENCHMARK_CODE}, min_date={min_date})。")
    latest_bm_date = bm_norm["trade_date"].max()
    frames.append(bm_norm)

    failed_etfs: list[tuple[str, str, str]] = []
    for sec_code, (etf_sym, sec_name) in SECTOR_ETF_PROXIES.items():
        try:
            frames.append(
                _fetch_adjusted_sector_etf(
                    sec_code, etf_sym, sec_name, min_date, retries=3, base_delay=0.5, sleep_fn=sleep_fn
                )
            )
        except Exception as exc:
            print(f"[WARN] Pass-1 failed to fetch ETF {sec_code} ({etf_sym}): {exc}")
            failed_etfs.append((sec_code, etf_sym, sec_name))

    # Second-pass cooldown recovery for any failed sector/bond ETFs
    still_missing: list[str] = []
    if failed_etfs:
        sleep_fn(2.0)
        for sec_code, etf_sym, sec_name in failed_etfs:
            try:
                frames.append(
                    _fetch_adjusted_sector_etf(
                        sec_code,
                        etf_sym,
                        sec_name,
                        min_date,
                        retries=3,
                        base_delay=1.0,
                        label_suffix="-recovery",
                        sleep_fn=sleep_fn,
                    )
                )
            except Exception as exc:
                print(f"[ERROR] Recovery failed for ETF {sec_code} ({etf_sym}): {exc}")
                still_missing.append(sec_code)

    # Sync broad-market & size/style ETFs for Comp3 fitETF_Alpha_Lasso regression basis (best-effort with recovery)
    failed_broad: list[tuple[str, str, str]] = []
    for b_code, (etf_sym, b_name) in BROAD_STYLE_ETF_PROXIES.items():
        try:
            frames.append(
                _fetch_adjusted_sector_etf(
                    b_code, etf_sym, b_name, min_date, index_type="BROAD_ETF", retries=2, base_delay=0.5, sleep_fn=sleep_fn
                )
            )
        except Exception as exc:
            print(f"[WARN] Pass-1 failed to fetch broad ETF {b_code} ({etf_sym}): {exc}")
            failed_broad.append((b_code, etf_sym, b_name))
    if failed_broad:
        sleep_fn(1.5)
        for b_code, etf_sym, b_name in failed_broad:
            try:
                frames.append(
                    _fetch_adjusted_sector_etf(
                        b_code,
                        etf_sym,
                        b_name,
                        min_date,
                        index_type="BROAD_ETF",
                        retries=2,
                        base_delay=0.8,
                        label_suffix="-recovery",
                        sleep_fn=sleep_fn,
                    )
                )
            except Exception as exc:
                print(f"[WARN] Recovery failed for broad ETF {b_code} ({etf_sym}), continuing with available basis: {exc}")

    combined = pd.concat(frames, ignore_index=True)
    fetched_codes = sorted(combined["index_code"].unique().tolist())
    placeholders = ",".join(["?"] * len(fetched_codes))
    con = get_duckdb_connection(duckdb_path, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        con.execute(
            f"DELETE FROM index_daily WHERE trade_date >= ? AND index_code IN ({placeholders})",
            [min_date, *fetched_codes],
        )
        con.register("tmp_idx", combined)
        con.execute(
            """
            INSERT OR REPLACE INTO index_daily
            (index_code, index_name, index_type, trade_date, close, pct_change, volume, amount, turnover_rate)
            SELECT index_code, index_name, index_type, trade_date, close, pct_change, volume, amount, turnover_rate
            FROM tmp_idx
            """
        )
        con.execute("COMMIT")
    except Exception:
        try:
            con.execute("ROLLBACK")
        except Exception:
            pass
        raise
    finally:
        con.close()

    if still_missing:
        raise DataIntegrityError(
            f"行业/代理ETF拉取缺失 ({len(still_missing)}/{len(SECTOR_ETF_PROXIES)}): {', '.join(still_missing)}，"
            "已中止以避免温度计和Comp3回归基底残缺。"
        )
    return len(combined), latest_bm_date


def select_candidate_funds(
    limit: int | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """
    Select clean open-ended active equity/hybrid primary-share funds from ak.fund_purchase_em() (with retries).
    When `limit` is None or <= 0, returns the FULL qualified universe (no code-order truncation bias).
    """
    try:
        raw = _call_with_retry(
            ak.fund_purchase_em,
            retries=3,
            base_delay=0.8,
            label="ak.fund_purchase_em",
            sleep_fn=sleep_fn,
        )
    except Exception as exc:
        raise DataIntegrityError(f"基金申赎清单拉取失败 (ak.fund_purchase_em): {exc}") from exc

    df = raw.copy()
    df["fund_code"] = df["基金代码"].astype(str).str.zfill(6)
    df["fund_name"] = df["基金简称"].astype(str).str.strip()
    df["fund_type"] = df["基金类型"].astype(str).str.strip()
    df["purchase_status"] = df["申购状态"].astype(str).str.strip()
    df["daily_limit_cny"] = pd.to_numeric(df["日累计限定金额"], errors="coerce")

    keep_mask = df.apply(
        lambda r: is_clean_active_equity_name(r["fund_name"], r["fund_type"])
        and "后端" not in r["fund_name"]
        and r["purchase_status"] in {"开放申购", "限大额"},
        axis=1,
    )
    df = df[keep_mask].copy()
    df["base_name"] = df["fund_name"].map(canonical_fund_base_name)
    # Prefer A / no-suffix primary shares over other variants when deduplicating by base_name
    df["_share_prio"] = df["fund_name"].map(lambda n: 0 if (n.endswith("A") or not n[-1:].isascii()) else 1)
    df = df.sort_values(["_share_prio", "fund_code"]).drop_duplicates("base_name", keep="first").drop(columns=["_share_prio"])
    if limit is not None and limit > 0:
        df = df.head(limit)
    return df.reset_index(drop=True)


def _flush_nav_batch(
    duckdb_path: Path | str,
    frames: list[pd.DataFrame],
    realign_codes: set[str] | None = None,
) -> int:
    if not frames:
        return 0
    batch = pd.concat(frames, ignore_index=True)
    if "unit_nav" not in batch.columns:
        batch["unit_nav"] = batch["adj_nav"]
    else:
        batch["unit_nav"] = batch["unit_nav"].fillna(batch["adj_nav"])
    if "cum_nav" not in batch.columns:
        batch["cum_nav"] = batch["adj_nav"]
    else:
        batch["cum_nav"] = batch["cum_nav"].fillna(batch["adj_nav"])
    batch["cash_dividend"] = 0.0
    batch["split_ratio"] = 1.0
    batch = batch[
        ["fund_code", "trade_date", "unit_nav", "cum_nav", "cash_dividend", "split_ratio", "adj_nav", "adj_return"]
    ]
    realign_list = sorted(realign_codes or set())
    con = get_duckdb_connection(duckdb_path, read_only=False)
    try:
        con.execute("BEGIN TRANSACTION")
        if realign_list:
            placeholders = ",".join(["?"] * len(realign_list))
            con.execute(f"DELETE FROM fund_nav_daily WHERE fund_code IN ({placeholders})", realign_list)
        con.register("tmp_nav", batch)
        con.execute(
            """
            INSERT OR REPLACE INTO fund_nav_daily
            (fund_code, trade_date, unit_nav, cum_nav, cash_dividend, split_ratio, adj_nav, adj_return)
            SELECT fund_code, trade_date, unit_nav, cum_nav, cash_dividend, split_ratio, adj_nav, adj_return
            FROM tmp_nav
            """
        )
        con.execute("COMMIT")
    except Exception:
        try:
            con.execute("ROLLBACK")
        except Exception:
            pass
        raise
    finally:
        con.close()
    return len(batch)


def _load_existing_nav_stats(duckdb_path: Path | str) -> dict[str, tuple[date, int, float]]:
    """Return {fund_code: (max_trade_date, row_count, adj_nav_at_max_date)} for incremental sync & anchor check."""
    con = get_duckdb_connection(duckdb_path, read_only=True)
    try:
        rows = con.execute(
            """
            SELECT
                fund_code,
                MAX(trade_date) AS max_dt,
                COUNT(*) AS cnt,
                arg_max(adj_nav, trade_date) AS last_adj_nav
            FROM fund_nav_daily
            GROUP BY fund_code
            """
        ).fetchall()
    finally:
        con.close()
    stats: dict[str, tuple[date, int, float]] = {}
    for fc, max_dt, cnt, last_nav in rows:
        if max_dt is not None:
            d = max_dt if isinstance(max_dt, date) else pd.to_datetime(max_dt).date()
            val = float(last_nav) if last_nav is not None and np.isfinite(float(last_nav)) else 0.0
            stats[str(fc)] = (d, int(cnt), val)
    return stats


def _load_existing_aum_codes(sqlite_path: Path | str) -> set[str]:
    """Return fund_codes that already have a valid positive latest_aum_cny stored in SQLite fund_meta."""
    scon = get_sqlite_connection(sqlite_path)
    try:
        rows = scon.execute(
            "SELECT fund_code FROM fund_meta WHERE latest_aum_cny IS NOT NULL AND latest_aum_cny > 0"
        ).fetchall()
    finally:
        scon.close()
    return {str(r["fund_code"]) for r in rows}


def _load_active_tracked_codes(sqlite_path: Path | str) -> list[str]:
    """Return ACTIVE tracked_funds codes so suspended-purchase tracked funds keep receiving daily NAV updates."""
    scon = get_sqlite_connection(sqlite_path)
    try:
        rows = scon.execute("SELECT fund_code FROM tracked_funds WHERE status = 'ACTIVE'").fetchall()
    finally:
        scon.close()
    return [str(r["fund_code"]) for r in rows]


def _check_index_alignment(
    duckdb_path: Path | str,
    expected_date: date,
    required_indices: list[str] | None = None,
) -> tuple[date | None, list[str]]:
    """Check whether benchmark and all required sector/bond ETFs in DuckDB have reached `expected_date`."""
    req = required_indices if required_indices is not None else [BENCHMARK_CODE, *SECTOR_ETF_PROXIES.keys()]
    con = get_duckdb_connection(duckdb_path, read_only=True)
    try:
        rows = con.execute("SELECT index_code, MAX(trade_date) AS max_dt FROM index_daily GROUP BY index_code").fetchall()
    finally:
        con.close()
    max_map: dict[str, date] = {}
    for code, max_dt in rows:
        if max_dt is not None:
            max_map[str(code)] = max_dt if isinstance(max_dt, date) else pd.to_datetime(max_dt).date()
    bm_dt = max_map.get(BENCHMARK_CODE)
    stale = [c for c in req if (c not in max_map or max_map[c] < expected_date)]
    return bm_dt, stale


def sync_real_market_data(
    duckdb_path: Path | str = DUCKDB_PATH,
    sqlite_path: Path | str = SQLITE_PATH,
    limit: int | None = None,
    lookback_days: int = 600,
    max_workers: int = 12,
    incremental: bool = True,
    fetch_all_events: bool = False,
    chunk_size: int = 400,
    recovery_cooldown_sec: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    cancel_check: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """
    Sync real market indices & FULL (or capped) active equity fund NAVs incrementally into DuckDB/SQLite.
    - First run downloads full `lookback_days` history in atomic DuckDB chunks (resumable after interruption).
    - Subsequent runs skip up-to-date funds and incrementally append only new dates, while verifying the
      overlap anchor `adj_nav` (auto-rewriting a fund's full lookback history if a dividend/split/restatement
      caused >0.01% anchor drift).
    - Failed/rate-limited funds automatically enter a low-concurrency cooldown recovery pass.
    """
    t0 = time.time()
    _check_cancelled(cancel_check)
    init_duckdb(duckdb_path)
    init_sqlite(sqlite_path)
    today = today_shanghai()
    min_date = today - timedelta(days=lookback_days)
    expected_latest = expected_nav_trade_date()

    print(f"[1/4] Syncing CSI 300 & {len(SECTOR_ETF_PROXIES)} sector/bond ETFs (since {min_date})...")
    idx_rows, latest_bm_date = sync_indices_to_duckdb(
        duckdb_path=duckdb_path, min_date=min_date, sleep_fn=sleep_fn
    )
    _check_cancelled(cancel_check)
    _, stale_indices = _check_index_alignment(duckdb_path, latest_bm_date)
    print(
        f"      -> Stored {idx_rows} index_daily rows "
        f"(latest benchmark date={latest_bm_date}, stale_vs_bm={len(stale_indices)})."
    )

    scope_label = "FULL universe" if (limit is None or limit <= 0) else f"up to {limit} funds"
    print(f"[2/4] Selecting {scope_label} from ak.fund_purchase_em()...")
    cand_df = select_candidate_funds(limit=limit, sleep_fn=sleep_fn)
    _check_cancelled(cancel_check)
    codes = cand_df["fund_code"].tolist()
    cand_code_set = set(codes)
    # Also include ACTIVE tracked funds (e.g. a previously recommended fund that switched to 暂停申购)
    # so their NAVs & returns keep updating instead of going stale.
    tracked_extra = [c for c in _load_active_tracked_codes(sqlite_path) if c not in cand_code_set]
    fetch_universe = codes + tracked_extra
    print(
        f"      -> Selected {len(codes)} clean active equity primary-share funds"
        + (f" (+ {len(tracked_extra)} active tracked funds)." if tracked_extra else ".")
    )

    # Determine full vs incremental fetch plan
    existing_stats = _load_existing_nav_stats(duckdb_path) if incremental else {}
    existing_aum_codes = _load_existing_aum_codes(sqlite_path) if incremental else set()
    target_date = min(latest_bm_date, expected_latest)
    to_fetch: list[tuple[str, date, bool]] = []
    skipped_up_to_date = 0
    aum_backfill_count = 0
    for c in fetch_universe:
        if c in existing_stats:
            max_dt, cnt, _ = existing_stats[c]
            if cnt >= 242 and max_dt >= target_date:
                if c in existing_aum_codes or c not in cand_code_set:
                    skipped_up_to_date += 1
                    continue
                # NAV is fresh but latest_aum_cny has not been populated yet -> backfill AUM via pingzhongdata
                aum_backfill_count += 1
                to_fetch.append((c, min_date, True))
                continue
            if cnt >= 242:
                # pingzhongdata returns the full JS anyway; parsing from min_date lets us self-heal anchor drift
                to_fetch.append((c, min_date, True))
                continue
        to_fetch.append((c, min_date, False))

    print(
        f"[3/4] Fetching real NAVs via pingzhongdata ({max_workers} threads): "
        f"fetch={len(to_fetch)} (aum_backfill={aum_backfill_count}), already_fresh={skipped_up_to_date}..."
    )
    buffer: list[pd.DataFrame] = []
    realign_buf: set[str] = set()
    aum_by_code: dict[str, float] = {}
    total_nav_written = 0
    realigned_count = 0
    qualified_codes: set[str] = {c for c, (_dt, cnt, _nav) in existing_stats.items() if cnt >= 242 and c in set(codes)}

    def _consume_df(c: str, is_inc: bool, df: pd.DataFrame) -> None:
        nonlocal total_nav_written, realigned_count
        if df.empty:
            return
        aum_val = getattr(df, "attrs", {}).get("latest_aum_cny")
        if aum_val is not None and np.isfinite(float(aum_val)) and float(aum_val) > 0:
            aum_by_code[c] = float(aum_val)
        if is_inc and c in existing_stats:
            max_dt, _, prev_anchor_nav = existing_stats[c]
            anchor_rows = df[df["trade_date"] == max_dt]
            anchor_ok = (
                not anchor_rows.empty
                and prev_anchor_nav > 0
                and abs(float(anchor_rows["adj_nav"].iloc[-1]) / prev_anchor_nav - 1.0) <= 1e-4
            )
            if anchor_ok:
                df_write = df[df["trade_date"] > max_dt]
            else:
                # Retroactive restatement / split / dividend change -> rewrite full lookback history cleanly
                realign_buf.add(c)
                realigned_count += 1
                df_write = df
            if c in cand_code_set:
                qualified_codes.add(c)
            if df_write.empty:
                return
            buffer.append(df_write)
        elif len(df) >= 242:
            buffer.append(df)
            if c in cand_code_set:
                qualified_codes.add(c)
        elif c not in cand_code_set:
            # Active tracked fund with shorter lookback history still gets its NAV rows persisted
            buffer.append(df)

        if len(buffer) >= chunk_size:
            total_nav_written += _flush_nav_batch(duckdb_path, buffer, realign_codes=realign_buf)
            buffer.clear()
            realign_buf.clear()

    def _fetch_pass(items: list[tuple[str, date, bool]], workers: int, retries: int) -> tuple[list[tuple[str, date, bool]], int]:
        statuses: dict[str, dict[str, Any]] = {c: {} for c, _, _ in items}
        done_cnt = 0
        pool = ThreadPoolExecutor(max_workers=max(1, workers))
        futs: dict[Any, tuple[str, date, bool]] = {}
        try:
            for c, s_dt, is_inc in items:
                _check_cancelled(cancel_check)
                submit_kwargs: dict[str, Any] = {
                    "retries": retries,
                    "status": statuses[c],
                    "sleep_fn": sleep_fn,
                }
                if cancel_check is not None:
                    submit_kwargs["cancel_check"] = cancel_check
                futs[pool.submit(fetch_pingzhongdata_nav, c, s_dt, **submit_kwargs)] = (c, s_dt, is_inc)
            for fut in as_completed(futs):
                _check_cancelled(cancel_check)
                c, s_dt, is_inc = futs[fut]
                done_cnt += 1
                try:
                    df = fut.result()
                except PipelineCancelled:
                    raise
                except Exception as exc:
                    statuses[c]["failed"] = True
                    statuses[c]["reason"] = str(exc)
                    continue
                if not statuses[c].get("failed"):
                    _consume_df(c, is_inc, df)
                if done_cnt % chunk_size == 0:
                    print(f"      ...progress {done_cnt}/{len(items)} fetched, {total_nav_written} rows written")
        except BaseException:
            for f in futs:
                f.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=True)
        failed_items = [(c, s_dt, is_inc) for c, s_dt, is_inc in items if statuses[c].get("failed")]
        rl_cnt = sum(1 for s in statuses.values() if s.get("rate_limited"))
        return failed_items, rl_cnt

    failed_pass1, rl_pass1 = _fetch_pass(to_fetch, max_workers, retries=3)
    recovered_count = 0
    rl_total = rl_pass1
    final_failed_items = failed_pass1
    if failed_pass1:
        cooldown = recovery_cooldown_sec * (2.5 if rl_pass1 > 0 else 1.0)
        rec_workers = max(2, max_workers // 3)
        print(
            f"      [RECOVERY] {len(failed_pass1)} funds failed in pass-1 (rate_limited={rl_pass1}); "
            f"cooling down {cooldown:.1f}s then retrying at {rec_workers} threads..."
        )
        if cooldown > 0:
            _sleep_cancellable(cooldown, sleep_fn, cancel_check)
        final_failed_items, rl_pass2 = _fetch_pass(failed_pass1, rec_workers, retries=3)
        rl_total += rl_pass2
        recovered_count = len(failed_pass1) - len(final_failed_items)

    _check_cancelled(cancel_check)
    if buffer:
        total_nav_written += _flush_nav_batch(duckdb_path, buffer, realign_codes=realign_buf)
        buffer.clear()
        realign_buf.clear()

    failed_codes = sorted(c for c, _, _ in final_failed_items)
    attempted_count = len(to_fetch)
    failure_rate = (len(failed_codes) / attempted_count) if attempted_count > 0 else 0.0
    print(
        f"      -> Wrote {total_nav_written} fund_nav_daily rows; "
        f"qualified={len(qualified_codes)}, realigned={realigned_count}, "
        f"recovered={recovered_count}, failed={len(failed_codes)}/{attempted_count} ({failure_rate:.1%})."
    )

    # Persist real fund_meta in SQLite
    now_iso = datetime.now(timezone.utc).isoformat()
    meta_subset = cand_df[cand_df["fund_code"].isin(qualified_codes)]
    scon = get_sqlite_connection(sqlite_path)
    try:
        rows_to_upsert = [
            (
                r["fund_code"],
                r["fund_name"],
                r["fund_type"],
                r["purchase_status"],
                None if pd.isna(r["daily_limit_cny"]) else float(r["daily_limit_cny"]),
                aum_by_code.get(str(r["fund_code"])),
                now_iso,
            )
            for _, r in meta_subset.iterrows()
        ]
        scon.executemany(
            """
            INSERT INTO fund_meta (
                fund_code, fund_name, fund_type, purchase_status, daily_limit_cny, latest_aum_cny, is_active, is_eligible, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 1, 1, ?)
            ON CONFLICT(fund_code) DO UPDATE SET
                fund_name=excluded.fund_name,
                fund_type=excluded.fund_type,
                purchase_status=excluded.purchase_status,
                daily_limit_cny=excluded.daily_limit_cny,
                latest_aum_cny=COALESCE(excluded.latest_aum_cny, fund_meta.latest_aum_cny),
                is_active=1,
                updated_at=excluded.updated_at
            """,
            rows_to_upsert,
        )
        scon.commit()
    finally:
        scon.close()

    events_df: pd.DataFrame | None = None
    if fetch_all_events:
        jjgg_since = today - timedelta(days=90)
        print(f"[4/4] Fetching JJGG events for {len(qualified_codes)} funds (since {jjgg_since})...")
        events_df = fetch_jjgg_events_batch(
            sorted(qualified_codes),
            since_date=jjgg_since,
            max_workers=max_workers,
            cancel_check=cancel_check,
        )
        print(f"      -> Found {len(events_df)} events.")
    else:
        print("[4/4] Deferred JJGG fetch to targeted candidates + ACTIVE tracked funds in daily_run.")

    print(f"[SYNC DONE] elapsed={time.time() - t0:.1f}s")
    return {
        "index_rows": idx_rows,
        "latest_bm_date": latest_bm_date,
        "stale_indices": stale_indices,
        "fund_count": len(qualified_codes),
        "nav_rows_written": total_nav_written,
        "skipped_fresh": skipped_up_to_date,
        "aum_backfill_count": aum_backfill_count,
        "attempted_count": attempted_count,
        "failed_count": len(failed_codes),
        "failed_codes": failed_codes,
        "failure_rate": round(failure_rate, 5),
        "recovered_count": recovered_count,
        "rate_limited_count": rl_total,
        "realigned_count": realigned_count,
        "events_df": events_df,
    }


def latest_fund_nav_date(
    duckdb_path: Path | str = DUCKDB_PATH,
    min_coverage_ratio: float = 0.85,
) -> date | None:
    """Latest date on which at least `min_coverage_ratio` (default 85%) of peak daily fund coverage has a NAV."""
    con = get_duckdb_connection(duckdb_path, read_only=True)
    try:
        rows = con.execute(
            "SELECT trade_date, COUNT(*) AS c FROM fund_nav_daily WHERE trade_date >= ? GROUP BY 1 ORDER BY 1 DESC",
            [today_shanghai() - timedelta(days=20)],
        ).fetchall()
    finally:
        con.close()
    if not rows:
        return None
    peak = max(int(c) for _, c in rows)
    for d, c in rows:
        if int(c) >= min_coverage_ratio * peak:
            return d if isinstance(d, date) else pd.to_datetime(d).date()
    return None


def run_sync_and_daily(
    limit: int | None = None,
    lookback_days: int = 600,
    max_workers: int = 12,
    respect_calendar: bool = False,
    skip_if_already_generated: bool = False,
    force: bool = False,
    duckdb_path: Path | str = DUCKDB_PATH,
    sqlite_path: Path | str = SQLITE_PATH,
    require_fresh: bool = False,
    retry_interval_sec: int = 900,
    max_retries: int = 4,
    max_nav_failure_rate: float = 0.05,
    sleep_fn: Callable[[float], None] = time.sleep,
    notify: bool = True,
    source: str = "cli",
    cancel_check: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """
    Unified entry point for CLI and automated daily scheduler (strict fail-closed delivery).

    Refuses to emit recommendations if ANY data completeness or alignment gate fails:
    1. Benchmark or any required sector/bond ETF failed to download or lags behind `expected`.
    2. Fund NAV download failure rate exceeds `max_nav_failure_rate` (default 5%, or 10% for small batches < 20).
    3. Synced fund NAV coverage (>=85% of peak) has not reached `expected` (when `require_fresh` and not `force`).
    `expected` is locked once before the retry loop so retries across midnight never jump to an unopened day.
    """
    from src.notify.dispatch import notify_daily_result, notify_failure

    _check_cancelled(cancel_check)
    run_started_at = now_shanghai()
    today = run_started_at.date()
    if respect_calendar and not force and not is_a_share_trading_day(today):
        msg = f"[SKIP] {today} is a non-trading day (A-share holiday/weekend)."
        print(msg)
        return {"skipped": True, "reason": msg, "date": today.isoformat()}

    expected = expected_nav_trade_date(run_started_at) if (require_fresh and not force) else None
    attempt = 0
    while True:
        _check_cancelled(cancel_check)
        issues: list[str] = []
        sync_res: dict[str, Any] = {}
        try:
            sync_res = sync_real_market_data(
                duckdb_path=duckdb_path,
                sqlite_path=sqlite_path,
                limit=limit,
                lookback_days=lookback_days,
                max_workers=max_workers,
                incremental=True,
                fetch_all_events=False,
                sleep_fn=sleep_fn,
                cancel_check=cancel_check,
            )
        except PipelineCancelled:
            raise
        except DataIntegrityError as exc:
            issues.append(str(exc))
        except Exception as exc:
            issues.append(f"数据下载异常：{exc}")

        if not issues:
            attempted = int(sync_res.get("attempted_count") or 0)
            failed_cnt = int(sync_res.get("failed_count") or 0)
            failure_rate = float(sync_res.get("failure_rate") or 0.0)
            allowed_rate = max_nav_failure_rate if attempted >= 20 else max(max_nav_failure_rate, 0.10)
            if failed_cnt > 0 and failure_rate > allowed_rate:
                issues.append(
                    f"基金净值抓取失败率过高 ({failed_cnt}/{attempted} = {failure_rate:.1%} > {allowed_rate:.0%})"
                )

            stale_vs_bm = list(sync_res.get("stale_indices") or [])
            if stale_vs_bm:
                issues.append(f"行业/代理ETF日期落后于沪深300基准: {', '.join(stale_vs_bm)}")

            if require_fresh and not force and expected is not None:
                bm_dt = sync_res.get("latest_bm_date")
                if bm_dt is not None and bm_dt < expected:
                    issues.append(f"沪深300基准日期 {bm_dt} 早于应有交易日 {expected}")
                got = latest_fund_nav_date(duckdb_path)
                if got is None or got < expected:
                    issues.append(f"最新基金净值日期 {got} 早于应有交易日 {expected}（要求>=85%覆盖）")

        if not issues:
            break

        detail = "；".join(issues)
        expected_str = expected.isoformat() if expected else None
        # Automated scheduled runs retry with interval; manual/forced runs fail fast without emitting broken recs.
        if not require_fresh or force:
            msg = f"[INTEGRITY FAILED] {detail}，已中止推荐交付。"
            print(msg)
            set_sync_health(
                sqlite_path,
                status="error",
                message=f"数据下载失败：{detail}",
                source=source,
                expected_date=expected_str,
            )
            record_system_log(
                sqlite_path,
                level="ERROR",
                category="INTEGRITY",
                title="数据下载失败 · 已中止推荐交付",
                detail=detail,
                trade_date=expected_str,
            )
            if notify:
                notify_failure(msg)
            raise DataIntegrityError(msg)

        if attempt >= max_retries:
            msg = f"[STALE] {detail}，重试 {max_retries} 次后仍未就绪，已跳过本次推荐交付。"
            print(msg)
            set_sync_health(
                sqlite_path,
                status="error",
                message=f"数据下载失败（重试 {max_retries} 次未就绪）：{detail}",
                source=source,
                expected_date=expected_str,
            )
            record_system_log(
                sqlite_path,
                level="ERROR",
                category="INTEGRITY",
                title=f"数据下载失败 · 重试 {max_retries} 次后跳过交付",
                detail=detail,
                trade_date=expected_str,
            )
            if notify:
                notify_failure(msg)
            return {"skipped": True, "stale": True, "integrity_failed": True, "reason": msg, "date": today.isoformat()}

        attempt += 1
        print(f"[WAIT] 数据尚未完整对齐 ({detail})，{retry_interval_sec}s 后增量补抓重试 {attempt}/{max_retries}...")
        record_system_log(
            sqlite_path,
            level="WARN",
            category="SYNC",
            title=f"数据未完整对齐 · 将执行第 {attempt}/{max_retries} 次补抓",
            detail=detail,
            trade_date=expected_str,
        )
        _sleep_cancellable(retry_interval_sec, sleep_fn, cancel_check)

    # Record notable sync recovery / rate-limit / split-realignment events for Control Center visibility
    rec_cnt = int(sync_res.get("recovered_count") or 0)
    rl_cnt = int(sync_res.get("rate_limited_count") or 0)
    realign_cnt = int(sync_res.get("realigned_count") or 0)
    if rec_cnt > 0 or rl_cnt > 0 or realign_cnt > 0:
        notes = []
        if rec_cnt > 0 or rl_cnt > 0:
            notes.append(f"触发限流 {rl_cnt} 次，二轮低并发补抓恢复 {rec_cnt} 只基金")
        if realign_cnt > 0:
            notes.append(f"检测到分红/拆分锚点漂移，已自动重写对齐 {realign_cnt} 只基金历史序列")
        record_system_log(
            sqlite_path,
            level="WARN" if rl_cnt > 0 else "INFO",
            category="SYNC",
            title="数据同步自动恢复与锚点对齐",
            detail="；".join(notes),
            trade_date=str(sync_res.get("latest_bm_date")) if sync_res.get("latest_bm_date") else None,
        )

    from src.llm.client import is_llm_configured
    from src.llm.event_auditor import review_events_with_llm
    from src.llm.report_auditor import sync_quarterly_report_audits
    from src.pipeline.daily_run import run_daily_engine

    event_today = today_shanghai()
    jjgg_since = event_today - timedelta(days=90)
    llm_ready = is_llm_configured(sqlite_path=sqlite_path)
    print(f"[PIPELINE] Running daily_run with real data & targeted JJGG events (llm={'ON' if llm_ready else 'OFF'})...")
    _check_cancelled(cancel_check)
    try:
        res = run_daily_engine(
            duckdb_path=duckdb_path,
            sqlite_path=sqlite_path,
            event_fetcher=lambda codes: fetch_jjgg_events_batch(
                codes,
                since_date=jjgg_since,
                max_workers=max_workers,
                include_review_candidates=llm_ready,
                cancel_check=cancel_check,
            ),
            report_auditor=(
                (
                    lambda codes, as_of: sync_quarterly_report_audits(
                        codes,
                        as_of_date=as_of + timedelta(days=1),
                        sqlite_path=sqlite_path,
                        cancel_check=cancel_check,
                    )
                )
                if llm_ready
                else None
            ),
            event_reviewer=(
                (
                    lambda ev_df, as_of: review_events_with_llm(
                        ev_df,
                        as_of_date=as_of,
                        sqlite_path=sqlite_path,
                        inclusive=True,
                        cancel_check=cancel_check,
                    )
                )
                if llm_ready
                else None
            ),
            event_as_of_date=event_today,
            event_inclusive=True,
            briefing_use_llm=llm_ready,
            skip_if_already_generated=skip_if_already_generated and not force,
            cancel_check=cancel_check,
        )
    except PipelineCancelled:
        raise
    except Exception as exc:
        err_msg = f"数据校验或推荐流水线失败：{exc}"
        set_sync_health(
            sqlite_path,
            status="error",
            message=err_msg,
            source=source,
            expected_date=expected.isoformat() if expected else None,
        )
        record_system_log(
            sqlite_path,
            level="ERROR",
            category="PIPELINE",
            title="数据下载/推荐流水线失败 · 未交付新推荐",
            detail=str(exc),
            trade_date=expected.isoformat() if expected else None,
        )
        raise

    if res.get("skipped"):
        print(f"[SKIP] {res['reason']}")
        set_sync_health(
            sqlite_path,
            status="ok",
            message=f"数据已是最新（{res.get('trade_date')}），无需重复生成。",
            source=source,
            trade_date=res.get("trade_date"),
        )
        return res

    red_cnt = sum(1 for a in (res.get("alerts") or []) if a.get("severity") == "RED")
    top_codes = ", ".join(f"{r['fund_code']} {r['fund_name']}" for r in (res.get("recommendations") or []))
    set_sync_health(
        sqlite_path,
        status="ok",
        message=f"同步与推荐完成（{res['trade_date']}）：合格 {res['eligible_count']} 只，避雷 {res['veto_count']} 只，红灯预警 {red_cnt} 条。",
        source=source,
        trade_date=res["trade_date"],
        stats={
            "eligible_count": res["eligible_count"],
            "veto_count": res["veto_count"],
            "red_alerts": red_cnt,
            "failed_nav_count": int(sync_res.get("failed_count") or 0),
        },
    )
    record_system_log(
        sqlite_path,
        level="INFO",
        category="PIPELINE",
        title=f"数据同步与推荐交付完成（{res['trade_date']}）",
        detail=(
            f"合格池 {res['eligible_count']} 只 · Top-3: {top_codes or '无'} · "
            f"避雷 {res['veto_count']} 只 · 红灯预警 {red_cnt} 条"
        ),
        trade_date=res["trade_date"],
    )
    ev_failed = int(res.get("event_fetch_failed") or 0)
    if ev_failed > 0:
        record_system_log(
            sqlite_path,
            level="WARN",
            category="SYNC",
            title=f"{ev_failed} 只基金公告核验失败",
            detail="公告接口单只抓取失败，已按保守风控规则标为“未核验”并排除出今日推荐。",
            trade_date=res["trade_date"],
        )
    if llm_ready:
        ra_stats = res.get("report_audit_stats") or {}
        reasons = ra_stats.get("failure_reasons") or {}
        missing_top3 = [
            f"{r['fund_code']}({reasons.get(r['fund_code'], '未返回摘要')})"
            for r in (res.get("recommendations") or [])
            if not r.get("llm_summary")
        ]
        if missing_top3:
            record_system_log(
                sqlite_path,
                level="WARN",
                category="LLM",
                title=f"部分推荐基金季报 AI 摘要未生成（{len(missing_top3)} 只）",
                detail="；".join(missing_top3),
                trade_date=res["trade_date"],
            )

    print(
        f"[DONE] trade_date={res['trade_date']} | eligible={res['eligible_count']} | "
        f"regime={res['thermometer'].regime} (breadth_60={res['thermometer'].breadth_60:.3f}) | "
        f"overheated={res['thermometer'].overheated_sectors} | "
        f"vetos={res['veto_count']} | alerts={res['alert_count']}"
    )
    print("Top-3 Recommendations:")
    for r in res["recommendations"]:
        print(
            f"  #{r['rank']} [{r['role']}] {r['fund_code']} {r['fund_name']} "
            f"| Comp3={r['comp3_score']:.3f} | Sector={r['primary_sector']}"
        )
    if notify:
        sent = notify_daily_result(res)
        print(f"[NOTIFY] webhook {'sent' if sent else 'not sent (未配置或失败)'}")
    return res

def main() -> None:
    parser = argparse.ArgumentParser(description="Sync real A-share fund & index data (v2.0)")
    parser.add_argument("--limit", type=int, default=0, help="Max candidate funds (0 = FULL universe)")
    parser.add_argument("--lookback-days", type=int, default=600, help="Calendar days lookback")
    parser.add_argument("--workers", type=int, default=12, help="HTTP worker threads")
    parser.add_argument("--run-daily", action="store_true", help="Also run daily recommendation & alert pipeline")
    parser.add_argument("--respect-calendar", action="store_true", help="Skip on A-share weekends/holidays")
    parser.add_argument("--skip-existing", action="store_true", help="Skip if recommendations already exist for latest trade_date")
    parser.add_argument("--force", action="store_true", help="Force run even on non-trading day or existing date")
    args = parser.parse_args()

    limit = None if args.limit <= 0 else args.limit
    if args.run_daily:
        run_sync_and_daily(
            limit=limit,
            lookback_days=args.lookback_days,
            max_workers=args.workers,
            respect_calendar=args.respect_calendar,
            skip_if_already_generated=args.skip_existing,
            force=args.force,
        )
    else:
        if args.respect_calendar and not args.force and not is_a_share_trading_day():
            print(f"[SKIP] {today_shanghai()} is a non-trading day.")
            return
        sync_real_market_data(
            limit=limit,
            lookback_days=args.lookback_days,
            max_workers=args.workers,
            incremental=True,
        )


if __name__ == "__main__":
    main()
