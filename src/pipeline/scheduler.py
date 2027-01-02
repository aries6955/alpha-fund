"""Lightweight stdlib daily scheduler for Docker/VPS (skips A-share non-trading days)."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import os
import signal
import threading
import time
from zoneinfo import ZoneInfo

from src.data.calendar import is_a_share_trading_day
from src.config import DUCKDB_PATH, SQLITE_PATH, PipelineCancelled
from src.data.direct_fetcher import run_sync_and_daily
from src.db.sqlite_client import record_system_log, set_sync_health
from src.notify.dispatch import notify_failure
from src.web.jobs import run_pending_job

POLL_SECONDS = 15

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
_STOP = False
_IN_WEB_JOB = False


def _handle_stop(signum, frame) -> None:
    global _STOP
    _STOP = True
    print(f"[SCHEDULER] Received signal {signum}, shutting down cleanly...", flush=True)


def next_run_datetime(hour: int, minute: int, now: datetime | None = None) -> datetime:
    cur = now.astimezone(SHANGHAI_TZ) if now else datetime.now(SHANGHAI_TZ)
    target = cur.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= cur:
        target = target + timedelta(days=1)
    return target


def _poll_web_jobs() -> None:
    """Execute a sync request queued from the web control center (web never runs heavy jobs itself)."""
    global _IN_WEB_JOB
    if _IN_WEB_JOB or _STOP:
        return
    _IN_WEB_JOB = True
    try:
        if run_pending_job(DUCKDB_PATH, SQLITE_PATH):
            print("[SCHEDULER] Finished a web-triggered job.", flush=True)
    except Exception as exc:
        print(f"[SCHEDULER][ERROR] Web-triggered job crashed: {exc}", flush=True)
    finally:
        _IN_WEB_JOB = False


def _stop_check() -> None:
    if _STOP:
        raise PipelineCancelled("scheduler received shutdown signal")


def _retry_aware_sleep(seconds: float) -> None:
    """Sleep during scheduled retry backoffs while staying responsive to SIGTERM and web-triggered jobs."""
    remaining = max(0.0, float(seconds))
    poll_elapsed = 0.0
    while remaining > 0 and not _STOP:
        step = min(1.0, remaining)
        time.sleep(step)
        remaining -= step
        poll_elapsed += step
        if poll_elapsed >= POLL_SECONDS and remaining > 0 and not _STOP:
            poll_elapsed = 0.0
            _poll_web_jobs()
    _stop_check()


def _scheduled_run(limit, lookback_days, max_workers) -> None:
    try:
        run_sync_and_daily(
            limit=limit,
            lookback_days=lookback_days,
            max_workers=max_workers,
            respect_calendar=True,
            skip_if_already_generated=True,
            require_fresh=True,
            sleep_fn=_retry_aware_sleep,
            cancel_check=_stop_check,
            source="scheduler",
        )
    except PipelineCancelled:
        print("[SCHEDULER] Scheduled run interrupted cleanly by shutdown signal.", flush=True)


def run_scheduler_loop(
    hour: int = 8,
    minute: int = 15,
    limit: int | None = None,
    lookback_days: int = 600,
    max_workers: int = 12,
    run_on_start: bool = False,
) -> None:
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _handle_stop)
        signal.signal(signal.SIGINT, _handle_stop)

    print(
        f"[SCHEDULER] Started (Asia/Shanghai daily at {hour:02d}:{minute:02d}, "
        f"pool={'FULL' if not limit else limit}, skip non-trading days=True)",
        flush=True,
    )

    if run_on_start and not _STOP:
        try:
            _scheduled_run(limit, lookback_days, max_workers)
        except Exception as exc:
            print(f"[SCHEDULER][ERROR] Startup run failed: {exc}", flush=True)
            set_sync_health(SQLITE_PATH, status="error", message=f"启动补跑失败：{exc}", source="scheduler")
            record_system_log(SQLITE_PATH, level="ERROR", category="SCHEDULER", title="启动补跑任务失败", detail=str(exc))
            notify_failure(f"启动补跑失败：{exc}")

    while not _STOP:
        nxt = next_run_datetime(hour, minute)
        print(f"[SCHEDULER] Next check scheduled at {nxt.strftime('%Y-%m-%d %H:%M:%S %Z')}", flush=True)
        while not _STOP:
            remaining = (nxt - datetime.now(SHANGHAI_TZ)).total_seconds()
            if remaining <= 0:
                break
            _poll_web_jobs()
            time.sleep(min(float(POLL_SECONDS), max(1.0, remaining)))
        if _STOP:
            break

        today = datetime.now(SHANGHAI_TZ).date()
        if not is_a_share_trading_day(today):
            print(f"[SCHEDULER][SKIP] {today} is a non-trading day (weekend/holiday).", flush=True)
            continue

        try:
            print(f"[SCHEDULER][RUN] Starting daily sync & recommendation for {today}...", flush=True)
            _scheduled_run(limit, lookback_days, max_workers)
        except Exception as exc:
            print(f"[SCHEDULER][ERROR] Daily job failed for {today}: {exc}", flush=True)
            set_sync_health(SQLITE_PATH, status="error", message=f"{today} 定时数据下载失败：{exc}", source="scheduler")
            record_system_log(SQLITE_PATH, level="ERROR", category="SCHEDULER", title=f"{today} 定时调度任务失败", detail=str(exc))
            notify_failure(f"{today} 每日任务失败：{exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Daily A-share trading-day scheduler")
    parser.add_argument("--hour", type=int, default=int(os.getenv("DAILY_RUN_HOUR", "8")))
    parser.add_argument("--minute", type=int, default=int(os.getenv("DAILY_RUN_MINUTE", "15")))
    parser.add_argument("--limit", type=int, default=int(os.getenv("DAILY_RUN_LIMIT", "0")))
    parser.add_argument("--lookback-days", type=int, default=int(os.getenv("DAILY_RUN_LOOKBACK_DAYS", "600")))
    parser.add_argument("--workers", type=int, default=int(os.getenv("DAILY_RUN_WORKERS", "12")))
    parser.add_argument("--run-on-start", action="store_true", default=os.getenv("RUN_ON_START", "0") == "1")
    parser.add_argument("--run-now", action="store_true", help="Run once immediately and exit")
    parser.add_argument("--force", action="store_true", help="Bypass non-trading-day / existing-date skip with --run-now")
    args = parser.parse_args()

    limit = None if args.limit <= 0 else args.limit
    if args.run_now:
        run_sync_and_daily(
            limit=limit,
            lookback_days=args.lookback_days,
            max_workers=args.workers,
            respect_calendar=not args.force,
            skip_if_already_generated=not args.force,
            force=args.force,
            require_fresh=not args.force,
        )
        return

    run_scheduler_loop(
        hour=args.hour,
        minute=args.minute,
        limit=limit,
        lookback_days=args.lookback_days,
        max_workers=args.workers,
        run_on_start=args.run_on_start,
    )


if __name__ == "__main__":
    main()
