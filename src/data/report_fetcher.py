"""Direct HTTP fetcher & PDF text extractor for Eastmoney JJGG announcements/periodic reports (cninfo fallback)."""
from __future__ import annotations

from datetime import date, timedelta
import io
import logging
import re
import threading
import time
from typing import Any

import requests

logger = logging.getLogger(__name__)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Referer": "https://fundf10.eastmoney.com/",
}

_THREAD_LOCAL = threading.local()

_REPORT_INCLUDE = ("季度报告", "中期报告", "半年度报告", "年度报告")
_REPORT_EXCLUDE = ("提示性公告", "更正", "补充说明", "托管人报告")

_Q_MAP = {"1": "Q1", "一": "Q1", "2": "Q2", "二": "Q2", "3": "Q3", "三": "Q3", "4": "Q4", "四": "Q4"}
_QUARTER_RE = re.compile(r"(20\d{2})\s*年\s*第?\s*([1-4一二三四])\s*季度")
_HALF_RE = re.compile(r"(20\d{2})\s*年\s*(?:中期|半年度)")
_ANNUAL_RE = re.compile(r"(20\d{2})\s*年\s*(?:年度报告|年报)")

_SECTION_KEYWORDS = (
    "基金经理简介",
    "基金经理变动",
    "管理人报告",
    "投资策略和运作分析",
    "报告期内基金的投资策略",
    "报告期内基金的业绩表现",
    "市场展望",
    "投资组合报告",
    "报告期末按行业分类",
    "前十名股票投资明细",
    "开放式基金份额变动",
    "单一投资者",
    "预警",
    "连续二十个工作日",
    "连续六十个工作日",
    "五千万元",
    "巨额赎回",
)


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(DEFAULT_HEADERS)
        _THREAD_LOCAL.session = sess
    return sess


def is_periodic_report_title(title: str) -> bool:
    t = str(title or "").strip()
    if not t:
        return False
    if any(ex in t for ex in _REPORT_EXCLUDE):
        return False
    return any(inc in t for inc in _REPORT_INCLUDE)


def parse_report_period(title: str, publish_date: date | str | None = None) -> str:
    """Normalize Chinese fund report title into canonical period key like 2026Q3 / 2026H1 / 2025A."""
    t = str(title or "")
    m_q = _QUARTER_RE.search(t)
    if m_q:
        return f"{m_q.group(1)}{_Q_MAP[m_q.group(2)]}"
    m_h = _HALF_RE.search(t)
    if m_h:
        return f"{m_h.group(1)}H1"
    m_a = _ANNUAL_RE.search(t)
    if m_a:
        return f"{m_a.group(1)}A"
    if publish_date:
        return str(publish_date)[:7]
    return "UNKNOWN"


def fetch_jjgg_periodic_reports(
    fund_code: str,
    *,
    since_date: date | None = None,
    before_date: date | None = None,
    max_pages: int = 2,
    page_size: int = 20,
    timeout: float = 10.0,
    retries: int = 2,
) -> list[dict[str, Any]]:
    """
    Fetch periodic report metadata from Eastmoney JJGG (type=3) strictly causal (`publish_date < before_date`).
    Returns reports ordered newest-first, preferring full reports over summaries (摘要).
    """
    url = "https://api.fund.eastmoney.com/f10/JJGG"
    sess = _get_session()
    found: dict[str, dict[str, Any]] = {}

    for page in range(1, max_pages + 1):
        params = {
            "fundcode": str(fund_code),
            "pageIndex": page,
            "pageSize": page_size,
            "type": 3,
        }
        data: list[dict[str, Any]] = []
        for attempt in range(retries + 1):
            try:
                resp = sess.get(url, params=params, timeout=timeout)
                resp.raise_for_status()
                data = (resp.json() or {}).get("Data") or []
                break
            except Exception:
                if attempt < retries:
                    time.sleep(0.25 * (attempt + 1))
                else:
                    return sorted(found.values(), key=lambda x: x["publish_date"], reverse=True)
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
            if before_date is not None and pub_dt >= before_date:
                continue  # strict T+1 point-in-time causality
            if since_date is not None and pub_dt < since_date:
                stop_paging = True
                continue

            title = str(item.get("TITLE") or "").strip()
            art_id = str(item.get("ID") or "").strip()
            if not art_id or not is_periodic_report_title(title):
                continue

            period = parse_report_period(title, pub_raw)
            is_summary = "摘要" in title
            record = {
                "fund_code": str(fund_code),
                "art_id": art_id,
                "title": title,
                "publish_date": pub_raw,
                "report_period": period,
                "is_summary": is_summary,
                "pdf_url": f"https://pdf.dfcfw.com/pdf/H2_{art_id}_1.pdf",
            }
            existing = found.get(period)
            if existing is None or (existing["is_summary"] and not is_summary):
                found[period] = record

        if stop_paging:
            break

    return sorted(found.values(), key=lambda x: x["publish_date"], reverse=True)


def extract_pdf_text(pdf_bytes: bytes, *, max_pages: int = 25, max_chars: int = 24000) -> str:
    """Extract plain text from PDF bytes using pure-Python pypdf (bounded pages & memory)."""
    if not pdf_bytes:
        return ""
    try:
        from pypdf import PdfReader
    except ImportError:
        logger.warning("pypdf not installed; unable to parse PDF bytes.")
        return ""
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        chunks: list[str] = []
        total = 0
        for page in reader.pages[:max_pages]:
            txt = (page.extract_text() or "").strip()
            if not txt:
                continue
            chunks.append(txt)
            total += len(txt)
            if total >= max_chars:
                break
        return "\n".join(chunks)[:max_chars]
    except Exception as exc:
        logger.warning("PDF extraction failed: %s", exc)
        return ""


def _download_pdf_bytes(url: str, *, timeout: float = 10.0, max_bytes: int = 8 * 1024 * 1024) -> bytes:
    sess = _get_session()
    try:
        with sess.get(url, timeout=timeout, stream=True) as resp:
            resp.raise_for_status()
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit() and int(cl) > max_bytes:
                return b""
            buf = bytearray()
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    return b""
            return bytes(buf)
    except Exception:
        return b""


def fetch_eastmoney_notice_text(art_id: str, *, max_pages: int = 3, timeout: float = 10.0) -> str:
    """Fetch plain announcement/report text directly from Eastmoney notice content API."""
    if not art_id:
        return ""
    url = "https://np-cnotice-stock.eastmoney.com/api/content/ann"
    sess = _get_session()
    parts: list[str] = []
    for page_idx in range(1, max_pages + 1):
        try:
            resp = sess.get(
                url,
                params={"art_code": str(art_id), "client_source": "web", "page_index": page_idx},
                timeout=timeout,
            )
            resp.raise_for_status()
            data = (resp.json() or {}).get("data") or {}
            content = str(data.get("notice_content") or "").strip()
            if content:
                parts.append(content)
            page_size = int(data.get("page_size") or 1)
            if page_idx >= page_size:
                break
        except Exception:
            break
    return "\n".join(parts).strip()


def fetch_dfcfw_pdf_text(
    art_id: str,
    *,
    pdf_url: str | None = None,
    timeout: float = 10.0,
    max_bytes: int = 8 * 1024 * 1024,
) -> str:
    target = pdf_url or (f"https://pdf.dfcfw.com/pdf/H2_{art_id}_1.pdf" if art_id else "")
    if not target:
        return ""
    raw = _download_pdf_bytes(target, timeout=timeout, max_bytes=max_bytes)
    return extract_pdf_text(raw)


def fetch_cninfo_report_pdf_text(
    fund_code: str,
    *,
    report_period: str | None = None,
    timeout: float = 10.0,
    max_bytes: int = 8 * 1024 * 1024,
) -> str:
    """Fallback periodic report PDF lookup via cninfo (巨潮资讯)."""
    sess = _get_session()
    url = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
    payload = {
        "pageNum": 1,
        "pageSize": 10,
        "column": "fund",
        "tabName": "fulltext",
        "searchkey": str(fund_code),
        "category": "category_ndbg_jjgg;category_bndbg_jjgg;category_jdbg_jjgg",
        "isHLtitle": "false",
    }
    try:
        resp = sess.post(url, data=payload, timeout=timeout)
        resp.raise_for_status()
        anns = (resp.json() or {}).get("announcements") or []
    except Exception:
        return ""

    chosen_url = ""
    for ann in anns:
        title = str(ann.get("announcementTitle") or "")
        adj = str(ann.get("adjunctUrl") or "").strip()
        if not adj or not is_periodic_report_title(title):
            continue
        if report_period and parse_report_period(title) != report_period:
            continue
        chosen_url = f"https://static.cninfo.com.cn/{adj.lstrip('/')}"
        if "摘要" not in title:
            break
    if not chosen_url:
        return ""
    raw = _download_pdf_bytes(chosen_url, timeout=timeout, max_bytes=max_bytes)
    return extract_pdf_text(raw)


def extract_report_key_sections(full_text: str, *, max_chars: int = 6000) -> str:
    """Extract high-signal manager strategy, portfolio, holder & risk warning snippets from a fund report."""
    text = re.sub(r"[ \t\r]+", " ", str(full_text or ""))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) <= max_chars:
        return text

    spans: list[tuple[int, int]] = []
    for kw in _SECTION_KEYWORDS:
        idx = text.find(kw)
        if idx != -1:
            start = max(0, idx - 120)
            end = min(len(text), idx + 1100)
            spans.append((start, end))

    if not spans:
        head = max_chars * 2 // 3
        tail = max_chars - head - 8
        return f"{text[:head]}\n...\n{text[-tail:]}"

    spans.sort()
    merged: list[list[int]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1] + 60:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])

    out_parts: list[str] = []
    used = 0
    for s, e in merged:
        chunk = text[s:e].strip()
        if not chunk:
            continue
        if used + len(chunk) + 5 > max_chars:
            rem = max_chars - used
            if rem > 120:
                out_parts.append(chunk[:rem])
            break
        out_parts.append(chunk)
        used += len(chunk) + 5
    return "\n---\n".join(out_parts)[:max_chars]


def fetch_document_text(
    art_id: str,
    *,
    pdf_url: str | None = None,
    fund_code: str | None = None,
    report_period: str | None = None,
    is_periodic_report: bool = False,
    max_chars: int = 6000,
    timeout: float = 10.0,
) -> str:
    """
    Fetch document text with layered free sources:
    1) Eastmoney notice text JSON API (fast, low RAM)
    2) Eastmoney PDF (pdf.dfcfw.com/pdf/H2_<ID>_1.pdf) via pypdf
    3) cninfo PDF fallback (for periodic reports)
    """
    text = fetch_eastmoney_notice_text(art_id, max_pages=3 if is_periodic_report else 2, timeout=timeout)
    if len(text) < 120:
        pdf_txt = fetch_dfcfw_pdf_text(art_id, pdf_url=pdf_url, timeout=timeout)
        if len(pdf_txt) > len(text):
            text = pdf_txt
    if len(text) < 120 and is_periodic_report and fund_code:
        cn_txt = fetch_cninfo_report_pdf_text(fund_code, report_period=report_period, timeout=timeout)
        if len(cn_txt) > len(text):
            text = cn_txt

    if not text:
        return ""
    if is_periodic_report:
        return extract_report_key_sections(text, max_chars=max_chars)
    cleaned = re.sub(r"[ \t\r]+", " ", text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned[:max_chars]
