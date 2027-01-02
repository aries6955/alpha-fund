"""Layer 0: Strict open-ended A-share active equity universe filter + causal 242d vol >= 12% cleaner."""
from __future__ import annotations

import re
import numpy as np
import pandas as pd

ALLOWED_FUND_TYPES = {"混合型-偏股", "股票型", "混合型-灵活", "普通股票型", "偏股混合型", "灵活配置型"}
BANNED_NAME_KEYWORDS = (
    "货币",
    "债",
    "定开",
    "定期",
    "FOF",
    "QDII",
    "理财",
    "指数",
    "ETF",
    "联接",
    "同业存单",
    "持有",
)
# Exclude non-primary share classes (B/C/D/E/F/H/I/O/X/Y); keep combined "A/B" primary shares.
BANNED_SHARE_SUFFIXES = ("B", "C", "D", "E", "F", "H", "I", "O", "X", "Y")
_SHARE_SUFFIX_RE = re.compile(r"(?:A/B|[A-Z])$")


def canonical_fund_base_name(fund_name: str) -> str:
    """Strip trailing share-class designator (A, A/B, C, D, etc.) for primary-share deduplication."""
    return _SHARE_SUFFIX_RE.sub("", str(fund_name or "").strip()).strip()


def is_clean_active_equity_name(fund_name: str, fund_type: str | None = None) -> bool:
    """Return True only if fund name & type belong to open-ended A-share active equity/hybrid primary shares."""
    name = str(fund_name or "").strip()
    if not name:
        return False
    if any(kw in name for kw in BANNED_NAME_KEYWORDS):
        return False
    if not name.endswith("A/B") and name.endswith(BANNED_SHARE_SUFFIXES):
        return False
    if fund_type is not None and str(fund_type).strip() != "":
        if str(fund_type).strip() not in ALLOWED_FUND_TYPES:
            return False
    return True


def filter_high_equity_by_causal_vol(
    ret_df: pd.DataFrame,
    min_ann_vol: float = 0.12,
    window: int = 242,
    min_periods: int = 120,
) -> tuple[pd.Series, pd.Series]:
    """
    Strictly causal filter at the latest date T of `ret_df` to strip pseudo-bond flexible funds.
    Returns (eligible_mask: pd.Series[bool], latest_ann_vol: pd.Series[float]).
    """
    if ret_df.empty:
        return pd.Series(dtype=bool), pd.Series(dtype=float)
    tail = ret_df.iloc[-window:]
    valid_cnt = tail.notna().sum(axis=0)
    ann_vol = tail.std(axis=0, ddof=1) * np.sqrt(242.0)
    eligible = (valid_cnt >= min_periods) & (ann_vol >= min_ann_vol) & np.isfinite(ann_vol)
    return eligible, ann_vol
