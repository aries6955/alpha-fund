"""Single-flight background task runner for triggering sync & daily recommendations from the Web UI."""
from __future__ import annotations

from collections import deque
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import io
from pathlib import Path
import threading
import time
from typing import Any
from zoneinfo import ZoneInfo

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


class _LogCapture(io.TextIOBase):
    def __init__(self, target: deque[str]) -> None:
        self._target = target
        self._buf = ""

    def write(self, s: str) -> int:
        if not s:
            return 0
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line = line.strip()
            if line:
                ts = datetime.now(SHANGHAI_TZ).strftime("%H:%M:%S")
                self._target.append(f"[{ts}] {line}")
        return len(s)

    def flush(self) -> None:
        if self._buf.strip():
            ts = datetime.now(SHANGHAI_TZ).strftime("%H:%M:%S")
            self._target.append(f"[{ts}] {self._buf.strip()}")
            self._buf = ""


_LOCK = threading.Lock()
_LOGS: deque[str] = deque(maxlen=60)
_STATE: dict[str, Any] = {
    "status": "idle",  # idle | running | success | error
    "mode": None,
    "started_at": None,
    "finished_at": None,
    "duration_sec": None,
    "message": "尚未从网页触发过数据更新。",
    "summary": None,
}


def get_job_status() -> dict[str, Any]:
    with _LOCK:
        return {**_STATE, "logs": list(_LOGS)}


def start_sync_job(
    duckdb_path: Path | str,
    sqlite_path: Path | str,
    mode: str = "quick",
    force: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """Start a background sync + daily recommendation job. Returns (started, state_snapshot)."""
    with _LOCK:
        if _STATE["status"] == "running":
            return False, {**_STATE, "logs": list(_LOGS)}
        limit = 200 if mode == "quick" else None
        _LOGS.clear()
        _STATE.update(
            {
                "status": "running",
                "mode": mode,
                "started_at": datetime.now(SHANGHAI_TZ).strftime("%Y-%m-%d %H:%M:%S"),
                "finished_at": None,
                "duration_sec": None,
                "message": "正在同步最新基金净值并重新计算推荐结果，请稍候…",
                "summary": None,
            }
        )

    def _worker() -> None:
        t0 = time.time()
        cap = _LogCapture(_LOGS)
        try:
            from src.data.direct_fetcher import run_sync_and_daily

            with redirect_stdout(cap), redirect_stderr(cap):
                res = run_sync_and_daily(
                    limit=limit,
                    lookback_days=600,
                    max_workers=12,
                    respect_calendar=not force,
                    skip_if_already_generated=not force,
                    force=force,
                    duckdb_path=duckdb_path,
                    sqlite_path=sqlite_path,
                )
            cap.flush()
            dur = round(time.time() - t0, 1)
            with _LOCK:
                if res.get("skipped"):
                    msg = f"已跳过：{res.get('reason', '非交易日或已更新')}"
                    summary = {"skipped": True, "trade_date": res.get("trade_date")}
                else:
                    msg = (
                        f"更新完成（{res['trade_date']}）：合格基金 {res['eligible_count']} 只，"
                        f"拦截 {res['veto_count']} 只，预警 {res['alert_count']} 条。"
                    )
                    summary = {
                        "skipped": False,
                        "trade_date": res["trade_date"],
                        "eligible_count": res["eligible_count"],
                        "veto_count": res["veto_count"],
                        "alert_count": res["alert_count"],
                    }
                _STATE.update(
                    {
                        "status": "success",
                        "finished_at": datetime.now(SHANGHAI_TZ).strftime("%Y-%m-%d %H:%M:%S"),
                        "duration_sec": dur,
                        "message": msg,
                        "summary": summary,
                    }
                )
        except Exception as exc:
            cap.flush()
            dur = round(time.time() - t0, 1)
            with _LOCK:
                _LOGS.append(f"[ERROR] {exc}")
                _STATE.update(
                    {
                        "status": "error",
                        "finished_at": datetime.now(SHANGHAI_TZ).strftime("%Y-%m-%d %H:%M:%S"),
                        "duration_sec": dur,
                        "message": f"更新失败：{exc}",
                        "summary": None,
                    }
                )

    threading.Thread(target=_worker, name="alpha-sync-job", daemon=True).start()
    return True, get_job_status()
