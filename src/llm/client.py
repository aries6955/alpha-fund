"""Unified lightweight OpenAI-compatible Chat Completions HTTP client (requests-only, low RSS)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
from typing import Any

import requests

from src import config as cfg

logger = logging.getLogger(__name__)

LLM_CONFIG_SETTING_KEY = "llm_config"

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_VERSION_SUFFIX_RE = re.compile(r"/v\d+[a-z0-9_-]*$", re.I)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    base_url: str
    fast_model: str
    reasoning_model: str
    timeout_sec: float = 35.0

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.base_url and self.fast_model)


def load_saved_llm_config(sqlite_path: Path | str | None = None) -> dict[str, str]:
    """Read LLM settings saved from the Control Center (app_settings key 'llm_config')."""
    path = Path(sqlite_path) if sqlite_path else Path(cfg.SQLITE_PATH)
    if not path.exists():
        return {}
    try:
        con = sqlite3.connect(str(path), timeout=5.0)
        try:
            row = con.execute(
                "SELECT value FROM app_settings WHERE key = ?", (LLM_CONFIG_SETTING_KEY,)
            ).fetchone()
        finally:
            con.close()
    except Exception:
        return {}
    if not row or not row[0]:
        return {}
    try:
        data = json.loads(row[0])
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v.strip() for k, v in data.items() if isinstance(v, str) and v.strip()}


def save_llm_config_settings(payload: dict[str, str], sqlite_path: Path | str | None = None) -> None:
    from src.db.sqlite_client import get_sqlite_connection, init_sqlite

    path = Path(sqlite_path) if sqlite_path else Path(cfg.SQLITE_PATH)
    init_sqlite(path)
    now = datetime.now(timezone.utc).isoformat()
    con = get_sqlite_connection(path)
    try:
        con.execute(
            """
            INSERT INTO app_settings (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
            """,
            (LLM_CONFIG_SETTING_KEY, json.dumps(payload, ensure_ascii=False), now),
        )
        con.commit()
    finally:
        con.close()


def get_llm_config(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    fast_model: str | None = None,
    reasoning_model: str | None = None,
    timeout_sec: float | None = None,
    sqlite_path: Path | str | None = None,
) -> LLMConfig:
    """Resolve OpenAI-compatible LLM settings: explicit args > Control Center saved settings > env > src.config."""
    saved = load_saved_llm_config(sqlite_path)
    resolved_key = (
        api_key
        if api_key is not None
        else (
            saved.get("api_key")
            or os.getenv("LLM_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("DEEPSEEK_API_KEY")
            or cfg.LLM_API_KEY
            or ""
        )
    ).strip()

    resolved_base = (
        base_url
        if base_url is not None
        else (
            saved.get("base_url")
            or os.getenv("LLM_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or cfg.LLM_BASE_URL
            or "https://api.deepseek.com"
        )
    ).strip()

    resolved_fast = (
        fast_model
        if fast_model is not None
        else (
            saved.get("fast_model")
            or os.getenv("LLM_FAST_MODEL")
            or os.getenv("LLM_MODEL")
            or os.getenv("OPENAI_MODEL")
            or cfg.LLM_FAST_MODEL
            or "deepseek-chat"
        )
    ).strip()

    if reasoning_model is not None:
        resolved_reasoning = reasoning_model.strip()
    elif saved.get("reasoning_model"):
        resolved_reasoning = saved["reasoning_model"]
    else:
        env_reason = os.getenv("LLM_REASONING_MODEL") or os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL")
        if env_reason:
            resolved_reasoning = env_reason.strip()
        elif "deepseek" in resolved_base.lower() and resolved_fast == "deepseek-chat":
            resolved_reasoning = cfg.LLM_REASONING_MODEL or "deepseek-reasoner"
        else:
            resolved_reasoning = resolved_fast

    resolved_timeout = float(
        timeout_sec
        if timeout_sec is not None
        else (os.getenv("LLM_TIMEOUT_SEC") or cfg.LLM_TIMEOUT_SEC or 35.0)
    )
    return LLMConfig(
        api_key=resolved_key,
        base_url=resolved_base,
        fast_model=resolved_fast,
        reasoning_model=resolved_reasoning,
        timeout_sec=resolved_timeout,
    )


def is_llm_configured(sqlite_path: Path | str | None = None) -> bool:
    return get_llm_config(sqlite_path=sqlite_path).configured


def build_chat_completions_url(base_url: str) -> str:
    """Normalize any OpenAI-compatible base URL into its /chat/completions endpoint."""
    url = (base_url or "").strip().rstrip("/")
    if not url:
        return "https://api.deepseek.com/v1/chat/completions"
    if url.endswith("/chat/completions"):
        return url
    if _VERSION_SUFFIX_RE.search(url) or url.endswith("/openai"):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


def build_models_url(base_url: str) -> str:
    """Normalize any OpenAI-compatible base URL into its /models endpoint."""
    endpoint = build_chat_completions_url(base_url)
    return endpoint[: -len("/chat/completions")] + "/models"


def _parse_model_ids(payload: Any) -> list[str]:
    raw = payload
    if isinstance(payload, dict):
        raw = payload.get("data")
        if raw is None:
            raw = payload.get("models")
    if not isinstance(raw, list):
        return []
    ids: set[str] = set()
    for item in raw:
        if isinstance(item, str):
            val = item
        elif isinstance(item, dict):
            val = item.get("id") or item.get("name") or item.get("model")
        else:
            val = None
        if isinstance(val, str) and val.strip():
            ids.add(val.strip())
    return sorted(ids, key=lambda s: s.lower())


def list_llm_models(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    sqlite_path: Path | str | None = None,
) -> tuple[bool, list[str], str]:
    """Fetch available model IDs from an OpenAI-compatible /models endpoint (timeout <= 10s)."""
    conf = get_llm_config(base_url=base_url, api_key=api_key, sqlite_path=sqlite_path)
    resolved_base = (base_url if base_url is not None else conf.base_url).strip()
    resolved_key = (api_key if api_key is not None else conf.api_key).strip()
    url = build_models_url(resolved_base)
    headers = {"User-Agent": "alpha-fund-engine/2.0"}
    if resolved_key:
        headers["Authorization"] = f"Bearer {resolved_key}"
    try:
        resp = requests.get(url, headers=headers, timeout=min(conf.timeout_sec, 10.0))
        if not (200 <= resp.status_code < 300):
            return False, [], f"获取模型列表失败：接口返回 HTTP {resp.status_code}，请检查 Base URL 与 API Key。"
        models = _parse_model_ids(resp.json())
    except Exception as exc:
        return False, [], f"获取模型列表失败：{exc}"
    if not models:
        return False, [], "接口未返回可用模型，可手动填写模型名称。"
    return True, models, f"获取到 {len(models)} 个模型，可在输入框下拉选择。"


def strip_think_tags(text: str) -> str:
    """Remove <think>...</think> reasoning traces returned by some OpenAI-compatible models."""
    return _THINK_TAG_RE.sub("", text or "").strip()


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract and parse the first valid JSON object from an LLM text response."""
    cleaned = strip_think_tags(text)
    if not cleaned:
        raise ValueError("Empty LLM response")

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fence_match = _FENCE_RE.search(cleaned)
    if fence_match:
        inner = fence_match.group(1).strip()
        try:
            parsed = json.loads(inner)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            cleaned = inner

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        parsed = json.loads(cleaned[start : end + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("No valid JSON object found in LLM response")


def _extract_message_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "text":
                parts.append(str(blk.get("text") or ""))
            elif isinstance(blk, str):
                parts.append(blk)
        return "\n".join(parts)
    return ""


def _post_chat_completions(
    endpoint: str,
    api_key: str,
    body: dict[str, Any],
    timeout: float,
) -> requests.Response:
    return requests.post(
        endpoint,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "alpha-fund-engine/2.0",
        },
        json=body,
        timeout=timeout,
    )


def chat_completion(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    reasoning: bool = False,
    json_mode: bool = False,
    temperature: float | None = 0.0,
    max_tokens: int | None = None,
    timeout: float | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> str | None:
    """
    Call any OpenAI-compatible /chat/completions API safely.
    Degrades gracefully (returns None) on missing credentials, network errors, or provider incompatibilities.
    """
    conf = get_llm_config(api_key=api_key, base_url=base_url, timeout_sec=timeout)
    if not conf.api_key:
        return None

    chosen_model = (model or (conf.reasoning_model if reasoning else conf.fast_model)).strip()
    endpoint = build_chat_completions_url(conf.base_url)

    body: dict[str, Any] = {
        "model": chosen_model,
        "messages": messages,
    }
    if temperature is not None:
        body["temperature"] = temperature
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if json_mode:
        body["response_format"] = {"type": "json_object"}

    try:
        resp = _post_chat_completions(endpoint, conf.api_key, body, conf.timeout_sec)
        # Retry once briefly on transient 429 / 5xx rate limits or gateway blips
        if resp.status_code in (429, 502, 503, 504):
            import time as _time

            _time.sleep(1.5)
            resp = _post_chat_completions(endpoint, conf.api_key, body, conf.timeout_sec)
        # Some OpenAI-compatible endpoints / reasoning models reject response_format or temperature with 400/422.
        if resp.status_code in (400, 422) and ("response_format" in body or "temperature" in body):
            fallback_body = {k: v for k, v in body.items() if k not in {"response_format", "temperature"}}
            resp = _post_chat_completions(endpoint, conf.api_key, fallback_body, conf.timeout_sec)
        resp.raise_for_status()
        text = _extract_message_content(resp.json())
        return strip_think_tags(text) if text else None
    except Exception as exc:
        logger.warning("OpenAI-compatible LLM request failed (%s / %s): %s", endpoint, chosen_model, exc)
        return None


def chat_completion_json(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    reasoning: bool = False,
    temperature: float | None = 0.0,
    max_tokens: int | None = None,
    timeout: float | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> dict[str, Any] | None:
    """Call OpenAI-compatible Chat Completions and parse a JSON object response."""
    content = chat_completion(
        messages,
        model=model,
        reasoning=reasoning,
        json_mode=True,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        api_key=api_key,
        base_url=base_url,
    )
    if not content:
        return None
    try:
        return extract_json_object(content)
    except Exception as exc:
        logger.warning("Failed to parse JSON from LLM response: %s", exc)
        return None


def test_llm_connection(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    sqlite_path: Path | str | None = None,
) -> tuple[bool, str]:
    """Perform a minimal connectivity probe against the configured OpenAI-compatible API."""
    conf = get_llm_config(api_key=api_key, base_url=base_url, sqlite_path=sqlite_path)
    if not conf.api_key:
        return False, "尚未配置 LLM API Key（LLM_API_KEY / OPENAI_API_KEY / DEEPSEEK_API_KEY）。"
    chosen_model = (model or conf.fast_model).strip()
    endpoint = build_chat_completions_url(conf.base_url)
    body: dict[str, Any] = {
        "model": chosen_model,
        "messages": [{"role": "user", "content": "请回复 OK"}],
        "max_tokens": 16,
    }
    try:
        resp = _post_chat_completions(endpoint, conf.api_key, body, min(conf.timeout_sec, 15.0))
        if resp.status_code in (400, 422):
            body.pop("max_tokens", None)
            resp = _post_chat_completions(endpoint, conf.api_key, body, min(conf.timeout_sec, 15.0))
        if not (200 <= resp.status_code < 300):
            return False, f"接口返回 HTTP {resp.status_code}，请检查 Base URL、API Key 或模型名称（{chosen_model}）。"
        txt = strip_think_tags(_extract_message_content(resp.json()))
        return True, f"连接成功（模型 {chosen_model}，响应：{txt[:40] or 'OK'}）。"
    except Exception as exc:
        return False, f"连接失败：{exc}"
