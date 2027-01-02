
from __future__ import annotations

from datetime import date, datetime, timedelta
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from src.config import DATA_DIR

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
DEFAULT_CALENDAR_CACHE = DATA_DIR / "trade_dates.json"


def now_shanghai() -> datetime:
    return datetime.now(SHANGHAI_TZ)


def today_shanghai() -> date:
    return now_shanghai().date()


def _refresh_calendar_cache(cache_path: Path) -> set[date]:
    import akshare as ak

    df = ak.calendar_trade_date_hist_sina()
    if df is None or df.empty or "trade_date" not in df.columns:
        raise RuntimeError("ak.calendar_trade_date_hist_sina() returned empty data.")
    dates = sorted({str(d)[:10] for d in df["trade_date"].dropna()})
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"updated_at": today_shanghai().isoformat(), "dates": dates}
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(cache_path)
    return {date.fromisoformat(d) for d in dates}


def load_trade_dates(
    cache_path: Path | str = DEFAULT_CALENDAR_CACHE,
    max_age_days: int = 30,
    allow_network: bool = True,
) -> set[date]:
    p = Path(cache_path)
    cached_dates: set[date] = set()
    cache_fresh = False

    if p.exists():
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            cached_dates = {date.fromisoformat(d) for d in payload.get("dates", [])}
            updated_raw = payload.get("updated_at")
            if updated_raw:
                age = (today_shanghai() - date.fromisoformat(updated_raw)).days
                cache_fresh = age <= max_age_days and bool(cached_dates)
        except Exception:
            cached_dates = set()
            cache_fresh = False

    if cache_fresh:
        return cached_dates

    if allow_network:
        try:
            return _refresh_calendar_cache(p)
        except Exception:
            if cached_dates:
                return cached_dates

    return cached_dates


def is_a_share_trading_day(
    target_date: date | None = None,
    cache_path: Path | str = DEFAULT_CALENDAR_CACHE,
    allow_network: bool = True,
) -> bool:
    
    d = target_date or today_shanghai()
    trade_dates = load_trade_dates(cache_path=cache_path, allow_network=allow_network)
    if trade_dates:
        max_dt = max(trade_dates)
        if d <= max_dt:
            return d in trade_dates
    return d.weekday() < 5


def latest_trading_day_on_or_before(
    target_date: date | None = None,
    cache_path: Path | str = DEFAULT_CALENDAR_CACHE,
    allow_network: bool = True,
) -> date:
    d = target_date or today_shanghai()
    for offset in range(15):
        cand = d - timedelta(days=offset)
        if is_a_share_trading_day(cand, cache_path=cache_path, allow_network=allow_network):
            return cand
    return d


def expected_nav_trade_date(
    now: datetime | None = None,
    market_close_hour: int = 22,
    cache_path: Path | str = DEFAULT_CALENDAR_CACHE,
    allow_network: bool = True,
) -> date:
    
    cur = now.astimezone(SHANGHAI_TZ) if now else now_shanghai()
    ref_date = cur.date() - timedelta(days=1) if cur.hour < market_close_hour else cur.date()
    return latest_trading_day_on_or_before(ref_date, cache_path=cache_path, allow_network=allow_network)
