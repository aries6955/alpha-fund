"""SQLite-backed single-flight job queue for manual sync / daily recommendation runs.

The web process only *enqueues* a request (tiny, keeps web RSS < 150MB and never writes DuckDB).
The scheduler loop polls the queue and executes the heavy job (`run_pending_job`).
State is shared through the `app_settings` table (key `sync_job_state`).
"""
from __future__ import annotations

from datetime import datetime
import io
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any
from zoneinfo import ZoneInfo

from src.config import PipelineCancelled
from src.db.sqlite_client import get_sqlite_connection, init_sqlite

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
STATE_KEY = "sync_job_state"
MAX_LOG_LINES = 60
STALE_SECONDS = 4 * 3600  # a queued/running job without heartbeat this long is considered dead

_DEFAULT_STATE: dict[str, Any] = {
    "status": "idle",  # idle | running (queued or executing) | success | error | cancelled
    "queued": False,
    "stop_requested": False,
    "mode": None,
    "force": True,
    "requested_ts": None,
    "heartbeat_ts": None,
    "started_at": None,
    "finished_at": None,
    "duration_sec": None,
    "message": "尚未从网页触发过数据更新。",
    "summary": None,
    "logs": [],
}


def _now_str() -> str:
    return datetime.now(SHANGHAI_TZ).strftime("%Y-%m-%d %H:%M:%S")


def _load(con) -> dict[str, Any]:
    row = con.execute("SELECT value FROM app_settings WHERE key = ?", (STATE_KEY,)).fetchone()
    if not row:
        return dict(_DEFAULT_STATE)
    try:
        return {**_DEFAULT_STATE, **json.loads(row["value"])}
    except Exception:
        return dict(_DEFAULT_STATE)


def _save(con, state: dict[str, Any]) -> None:
    con.execute(
        """
        INSERT INTO app_settings (key, value, updated_at) VALUES (?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
        """,
        (STATE_KEY, json.dumps(state, ensure_ascii=False), datetime.now(SHANGHAI_TZ).isoformat()),
    )


def _mutate(sqlite_path: Path | str, fn) -> tuple[Any, dict[str, Any]]:
    """Run `fn(state) -> (result, new_state | None)` inside one BEGIN IMMEDIATE transaction."""
    con = get_sqlite_connection(sqlite_path)
    con.isolation_level = None  # manual transaction control
    try:
        con.execute("BEGIN IMMEDIATE")
        try:
            state = _load(con)
            result, new_state = fn(state)
            if new_state is not None:
                _save(con, new_state)
                state = new_state
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
        return result, state
    finally:
        con.close()


def _is_stale(state: dict[str, Any]) -> bool:
    hb = state.get("heartbeat_ts") or state.get("requested_ts")
    return bool(hb) and (time.time() - float(hb)) > STALE_SECONDS


def get_job_status(sqlite_path: Path | str) -> dict[str, Any]:
    init_sqlite(sqlite_path)
    con = get_sqlite_connection(sqlite_path)
    try:
        state = _load(con)
    finally:
        con.close()
    if state["status"] == "running" and _is_stale(state):
        state = {**state, "status": "error", "queued": False, "message": "任务心跳超时，scheduler 可能已退出，请检查其日志后重试。"}
    return state


class _StopToken:
    """Thread-safe throttled SQLite poller used by the pipeline to detect a Control Center stop request."""

    def __init__(self, sqlite_path: Path | str) -> None:
        self._path = sqlite_path
        self._last_check = 0.0
        self._lock = threading.Lock()

    def check(self) -> None:
        now = time.monotonic()
        with self._lock:
            if now - self._last_check < 0.5:
                return
            self._last_check = now
        try:
            con = get_sqlite_connection(self._path)
            try:
                state = _load(con)
            finally:
                con.close()
        except Exception:
            return
        if state.get("stop_requested"):
            raise PipelineCancelled("用户手动强制停止任务")


def request_stop_job(sqlite_path: Path | str) -> tuple[bool, dict[str, Any]]:
    """Cancel a queued job or request cooperative stop of the running pipeline job."""

    def _fn(state: dict[str, Any]):
        if state["status"] != "running":
            return False, None
        now_ts = time.time()
        stamp = datetime.now(SHANGHAI_TZ).strftime("%H:%M:%S")
        logs = list(state.get("logs") or [])
        if state.get("queued"):
            logs.append(f"[{stamp}] 已取消排队任务")
            new = {
                **state,
                "status": "cancelled",
                "queued": False,
                "stop_requested": False,
                "heartbeat_ts": now_ts,
                "finished_at": _now_str(),
                "duration_sec": 0,
                "message": "已取消尚未开始的更新任务。",
                "logs": logs[-MAX_LOG_LINES:],
            }
            return True, new
        if state.get("stop_requested"):
            return True, None
        logs.append(f"[{stamp}] 收到强制停止请求，正在取消任务")
        new = {
            **state,
            "stop_requested": True,
            "heartbeat_ts": now_ts,
            "message": "正在强制停止任务…",
            "logs": logs[-MAX_LOG_LINES:],
        }
        return True, new

    init_sqlite(sqlite_path)
    return _mutate(sqlite_path, _fn)


def request_sync_job(sqlite_path: Path | str, mode: str = "full", force: bool = True) -> tuple[bool, dict[str, Any]]:
    """Enqueue a sync request. Returns (accepted, state). Rejected while another job is queued/running."""

    def _fn(state: dict[str, Any]):
        if state["status"] == "running" and not _is_stale(state):
            return False, None
        now = time.time()
        new = {
            **_DEFAULT_STATE,
            "status": "running",
            "queued": True,
            "mode": mode,
            "force": bool(force),
            "requested_ts": now,
            "heartbeat_ts": now,
            "message": "已提交，等待 scheduler 容器执行…",
            "logs": [f"[{datetime.now(SHANGHAI_TZ).strftime('%H:%M:%S')}] 已排队（{mode}）"],
        }
        return True, new

    init_sqlite(sqlite_path)
    accepted, state = _mutate(sqlite_path, _fn)
    return accepted, state


class _LogCapture(io.TextIOBase):
    """Thread-safe capture for a job thread's stdout/stderr lines into shared SQLite job state."""

    def __init__(self, sqlite_path: Path | str) -> None:
        self._path = sqlite_path
        self._lock = threading.Lock()
        self._buf = ""
        self._pending: list[str] = []
        self._last_flush = 0.0

    def append_line(self, line: str) -> None:
        with self._lock:
            self._pending.append(line)

    def write(self, s: str) -> int:
        if not s:
            return 0
        should_flush = False
        with self._lock:
            self._buf += s
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                line = line.strip()
                if line:
                    ts = datetime.now(SHANGHAI_TZ).strftime("%H:%M:%S")
                    self._pending.append(f"[{ts}] {line}")
            if time.time() - self._last_flush > 2.0 and self._pending:
                should_flush = True
        if should_flush:
            self.flush()
        return len(s)

    def flush(self) -> None:
        with self._lock:
            if self._buf.strip():
                ts = datetime.now(SHANGHAI_TZ).strftime("%H:%M:%S")
                self._pending.append(f"[{ts}] {self._buf.strip()}")
                self._buf = ""
            lines, self._pending = self._pending, []
            self._last_flush = time.time()
        if not lines:
            return

        def _fn(state: dict[str, Any]):
            if state["status"] != "running":
                return None, None
            state = {**state, "heartbeat_ts": time.time(), "logs": (state["logs"] + lines)[-MAX_LOG_LINES:]}
            return None, state

        try:
            _mutate(self._path, _fn)
        except Exception:
            pass


class _ThreadScopedStream:
    """
    Thread-safe stdout/stderr proxy: routes output from threads registered in `_sinks` to their
    `_LogCapture` (while teeing to the real underlying stream), leaving all other threads
    (such as Uvicorn HTTP workers) completely untouched.
    """

    def __init__(self, target: Any) -> None:
        self._target = target
        self._lock = threading.Lock()
        self._sinks: dict[int, _LogCapture] = {}

    def register(self, tid: int, sink: _LogCapture) -> None:
        with self._lock:
            self._sinks[tid] = sink

    def unregister(self, tid: int) -> None:
        with self._lock:
            self._sinks.pop(tid, None)

    def write(self, s: str) -> int:
        sink = self._sinks.get(threading.get_ident())
        if sink is not None:
            sink.write(s)
        return self._target.write(s)

    def flush(self) -> None:
        sink = self._sinks.get(threading.get_ident())
        if sink is not None:
            sink.flush()
        self._target.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)


_STREAM_INSTALL_LOCK = threading.Lock()


def _install_thread_scoped_streams() -> tuple[_ThreadScopedStream, _ThreadScopedStream]:
    with _STREAM_INSTALL_LOCK:
        if not isinstance(sys.stdout, _ThreadScopedStream):
            sys.stdout = _ThreadScopedStream(sys.stdout)  # type: ignore[assignment]
        if not isinstance(sys.stderr, _ThreadScopedStream):
            sys.stderr = _ThreadScopedStream(sys.stderr)  # type: ignore[assignment]
        return sys.stdout, sys.stderr  # type: ignore[return-value]


def run_pending_job(duckdb_path: Path | str, sqlite_path: Path | str) -> bool:
    """Called by the scheduler loop. Claims and executes one queued job. Returns True if a job ran."""
    init_sqlite(sqlite_path)

    def _claim(state: dict[str, Any]):
        if state["status"] == "running" and state.get("queued") and not state.get("stop_requested") and not _is_stale(state):
            new = {
                **state,
                "queued": False,
                "started_at": _now_str(),
                "heartbeat_ts": time.time(),
                "message": "正在同步最新基金净值并重新计算推荐结果，请稍候…",
            }
            return dict(new), new
        return None, None

    claimed, _ = _mutate(sqlite_path, _claim)
    if not claimed:
        return False

    mode = claimed.get("mode") or "quick"
    force = bool(claimed.get("force", True))
    limit = 200 if mode == "quick" else None
    t0 = time.time()
    cap = _LogCapture(sqlite_path)
    stop_token = _StopToken(sqlite_path)
    out_proxy, err_proxy = _install_thread_scoped_streams()
    tid = threading.get_ident()
    out_proxy.register(tid, cap)
    err_proxy.register(tid, cap)
    final: dict[str, Any]
    try:
        from src.data.direct_fetcher import run_sync_and_daily

        res = run_sync_and_daily(
            limit=limit,
            lookback_days=600,
            max_workers=12,
            respect_calendar=not force,
            skip_if_already_generated=not force,
            force=force,
            duckdb_path=duckdb_path,
            sqlite_path=sqlite_path,
            source="manual",
            cancel_check=stop_token.check,
        )
        if res.get("stale") or res.get("integrity_failed"):
            final = {
                "status": "error",
                "message": f"数据下载失败：{res.get('reason', '数据未完整对齐')}",
                "summary": {"skipped": True, "integrity_failed": True},
            }
        elif res.get("skipped"):
            final = {
                "status": "success",
                "message": f"已跳过：{res.get('reason', '非交易日或已更新')}",
                "summary": {"skipped": True, "trade_date": res.get("trade_date")},
            }
        else:
            final = {
                "status": "success",
                "message": (
                    f"更新完成（{res['trade_date']}）：合格基金 {res['eligible_count']} 只，"
                    f"拦截 {res['veto_count']} 只，预警 {res['alert_count']} 条。"
                ),
                "summary": {
                    "skipped": False,
                    "trade_date": res["trade_date"],
                    "eligible_count": res["eligible_count"],
                    "veto_count": res["veto_count"],
                    "alert_count": res["alert_count"],
                },
            }
    except PipelineCancelled:
        final = {"status": "cancelled", "message": "已强制停止任务，本次未交付新推荐。", "summary": {"cancelled": True}}
        cap.append_line("[STOP] 任务已被管理员强制停止")
        try:
            from src.db.sqlite_client import record_system_log

            record_system_log(
                sqlite_path,
                level="WARN",
                category="SYNC",
                title="已强制停止手动更新任务",
                detail="管理员在控制中心点击了强制停止，本次同步/推荐未完成。",
            )
        except Exception:
            pass
    except Exception as exc:  # noqa: BLE001 - report every failure to the UI
        from src.db.sqlite_client import get_sync_health, record_system_log, set_sync_health

        final = {"status": "error", "message": f"数据下载失败：{exc}", "summary": None}
        cap.append_line(f"[ERROR] {exc}")
        cur_health = get_sync_health(sqlite_path)
        if cur_health.get("status") != "error":
            set_sync_health(sqlite_path, status="error", message=f"手动更新数据下载失败：{exc}", source="manual")
            record_system_log(sqlite_path, level="ERROR", category="SYNC", title="手动更新任务失败", detail=str(exc))
    finally:
        out_proxy.unregister(tid)
        err_proxy.unregister(tid)
        cap.flush()

    dur = round(time.time() - t0, 1)

    def _finish(state: dict[str, Any]):
        new = {
            **state,
            **final,
            "queued": False,
            "stop_requested": False,
            "finished_at": _now_str(),
            "duration_sec": dur,
            "heartbeat_ts": time.time(),
        }
        return None, new

    _mutate(sqlite_path, _finish)
    return True
