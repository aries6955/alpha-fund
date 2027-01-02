"""Lightweight admin password & signed-cookie session protection for /system and mutating APIs."""
from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timezone
import hashlib
import hmac
import logging
import os
from pathlib import Path
import secrets
import threading
import time

from fastapi import HTTPException, Request, Response

from src.config import ADMIN_PASSWORD, ADMIN_SESSION_SECRET, COOKIE_SECURE
from src.db.sqlite_client import get_sqlite_connection

SESSION_COOKIE_NAME = "alpha_admin_session"
SESSION_TTL_SECONDS = 7 * 24 * 3600
_PBKDF2_ITERS = 200_000
_RUNTIME_SECRET = secrets.token_hex(32)
_log = logging.getLogger(__name__)

# Placeholder / trivially weak values that must never count as a configured admin password.
PLACEHOLDER_PASSWORDS = frozenset(
    {"change-me-strong-password", "changeme", "change-me", "password", "admin", "123456", "12345678"}
)
_warned_placeholder = False


def _env_password() -> str:
    """ADMIN_PASSWORD from env, or '' when unset or still a placeholder value."""
    global _warned_placeholder
    pw = (ADMIN_PASSWORD or "").strip()
    if pw and pw.lower() in PLACEHOLDER_PASSWORDS:
        if not _warned_placeholder:
            _log.warning("ADMIN_PASSWORD is a placeholder/weak value and is IGNORED; set a strong password.")
            _warned_placeholder = True
        return ""
    return pw


def web_setup_allowed() -> bool:
    """First-time password setup over HTTP is disabled unless explicitly enabled (ALLOW_WEB_SETUP=1)."""
    return os.getenv("ALLOW_WEB_SETUP", "0") == "1"


class LoginRateLimiter:
    """In-memory sliding-window failed-login limiter (per client key + one global cap)."""

    def __init__(
        self,
        max_failures: int = 5,
        window_sec: int = 300,
        global_max: int = 40,
        max_keys: int = 2000,
    ) -> None:
        self.max_failures = max_failures
        self.window_sec = window_sec
        self.global_max = global_max
        self.max_keys = max_keys
        self._fails: dict[str, deque[float]] = defaultdict(deque)
        self._global: deque[float] = deque()
        self._lock = threading.Lock()

    def _prune(self, dq: deque[float], now: float) -> None:
        while dq and now - dq[0] > self.window_sec:
            dq.popleft()

    def _evict_if_needed(self, now: float) -> None:
        if len(self._fails) <= self.max_keys:
            return
        empty_keys = []
        for k, dq in self._fails.items():
            self._prune(dq, now)
            if not dq:
                empty_keys.append(k)
        for k in empty_keys:
            self._fails.pop(k, None)
        while len(self._fails) > self.max_keys:
            oldest_k = next(iter(self._fails))
            self._fails.pop(oldest_k, None)

    def retry_after(self, key: str) -> int:
        """Seconds to wait if locked out, else 0."""
        now = time.time()
        with self._lock:
            dq = self._fails.get(key)
            if dq is not None:
                self._prune(dq, now)
                if not dq:
                    self._fails.pop(key, None)
                    dq = None
            self._prune(self._global, now)
            if dq is not None and len(dq) >= self.max_failures:
                return max(1, int(self.window_sec - (now - dq[0])))
            if len(self._global) >= self.global_max:
                return max(1, int(self.window_sec - (now - self._global[0])))
        return 0

    def record_failure(self, key: str) -> None:
        now = time.time()
        with self._lock:
            self._fails[key].append(now)
            self._global.append(now)
            self._evict_if_needed(now)

    def reset(self, key: str | None = None) -> None:
        with self._lock:
            if key is None:
                self._fails.clear()
                self._global.clear()
            else:
                self._fails.pop(key, None)


login_limiter = LoginRateLimiter()


def _get_signing_key(sqlite_path: Path) -> bytes:
    """Derive HMAC key incorporating both optional ADMIN_SESSION_SECRET and active password fingerprint
    so changing the admin password automatically invalidates all older session cookies."""
    db_hash = _get_db_password_hash(sqlite_path)
    pw_fp = db_hash or _env_password() or ""
    if ADMIN_SESSION_SECRET:
        return hashlib.sha256(f"{ADMIN_SESSION_SECRET}::{pw_fp}".encode("utf-8")).digest()
    if pw_fp:
        return hashlib.sha256(f"alpha-fund::{pw_fp}".encode("utf-8")).digest()
    return _RUNTIME_SECRET.encode("utf-8")


def _get_db_password_hash(sqlite_path: Path) -> str | None:
    if not sqlite_path.exists():
        return None
    con = get_sqlite_connection(sqlite_path)
    try:
        row = con.execute(
            "SELECT value FROM app_settings WHERE key = 'admin_password_hash'"
        ).fetchone()
        return str(row["value"]) if row else None
    except Exception:
        return None
    finally:
        con.close()


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), _PBKDF2_ITERS)
    return f"pbkdf2_sha256${salt}${digest.hex()}"


def _verify_hash(password: str, stored: str) -> bool:
    try:
        algo, salt, hex_digest = stored.split("$", 2)
        if algo != "pbkdf2_sha256":
            return False
        calc = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), _PBKDF2_ITERS).hex()
        return hmac.compare_digest(calc, hex_digest)
    except Exception:
        return False


def get_auth_source(sqlite_path: Path) -> str:
    """Return 'env' | 'db' | 'none'. A password changed from the web (stored in DB) overrides ADMIN_PASSWORD."""
    if _get_db_password_hash(sqlite_path):
        return "db"
    if _env_password():
        return "env"
    return "none"


def is_password_configured(sqlite_path: Path) -> bool:
    return get_auth_source(sqlite_path) != "none"


def set_db_admin_password(password: str, sqlite_path: Path) -> None:
    hashed = hash_password(password)
    now = datetime.now(timezone.utc).isoformat()
    con = get_sqlite_connection(sqlite_path)
    try:
        con.execute(
            """
            INSERT INTO app_settings (key, value, updated_at)
            VALUES ('admin_password_hash', ?, ?)
            ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
            """,
            (hashed, now),
        )
        con.commit()
    finally:
        con.close()


def verify_admin_password(password: str, sqlite_path: Path) -> bool:
    db_hash = _get_db_password_hash(sqlite_path)
    if db_hash:
        return _verify_hash(password, db_hash)
    if _env_password():
        return hmac.compare_digest(password.encode("utf-8"), _env_password().encode("utf-8"))
    return False


def _sign_token(issued_ts: int, sqlite_path: Path) -> str:
    payload = f"admin:{issued_ts}"
    sig = hmac.new(_get_signing_key(sqlite_path), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{issued_ts}.{sig}"


def issue_admin_cookie(response: Response, sqlite_path: Path) -> None:
    token = _sign_token(int(time.time()), sqlite_path)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=COOKIE_SECURE,
        path="/",
    )


def clear_admin_cookie(response: Response) -> None:
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")


def is_admin_authenticated(request: Request, sqlite_path: Path) -> bool:
    if not is_password_configured(sqlite_path):
        return False
    token = request.cookies.get(SESSION_COOKIE_NAME, "")
    if "." not in token:
        return False
    ts_str, sig = token.split(".", 1)
    if not ts_str.isdigit():
        return False
    ts = int(ts_str)
    now = int(time.time())
    if ts > now + 60 or now - ts > SESSION_TTL_SECONDS:
        return False
    expected = _sign_token(ts, sqlite_path).split(".", 1)[1]
    return hmac.compare_digest(sig, expected)


def require_admin(request: Request) -> None:
    """FastAPI guard for admin endpoints. Strict once a password is configured (env or DB)."""
    sqlite_path = Path(request.app.state.sqlite_path)
    if not is_password_configured(sqlite_path):
        raise HTTPException(status_code=403, detail="请先前往控制中心设置管理密码后再执行管理操作。")
    if not is_admin_authenticated(request, sqlite_path):
        raise HTTPException(status_code=401, detail="需要管理员登录，请先在控制中心输入管理密码。")
