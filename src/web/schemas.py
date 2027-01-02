"""Pydantic v2 API request & response schemas for alpha-fund-engine v2.0 Web API."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel


class ThermometerOut(BaseModel):
    trade_date: str
    regime: str
    breadth_60: float
    csi300_ret: float
    csi300_vol_ratio: float
    overheated_sectors: list[str]


class RecommendationOut(BaseModel):
    trade_date: str
    rank: int
    role: str
    fund_code: str
    fund_name: str
    comp3_score: float
    z_fit_etf: float
    z_peer_resid: float
    z_inv_dda: float
    consecutive_days: int
    primary_sector: str | None = None
    trend_status: str = "STABILIZED"
    nav_vs_ma120: float | None = None
    llm_summary: str | None = None
    evidence_quotes: list[str] = []
    evolution_version: str


class DailyBriefingOut(BaseModel):
    trade_date: str
    headline: str
    summary_md: str
    used_llm: bool
    model_name: str | None = None


class DashboardOut(BaseModel):
    trade_date: str | None
    thermometer: ThermometerOut | None
    recommendations: list[RecommendationOut]
    red_alerts_count: int
    yellow_alerts_count: int
    veto_count: int
    daily_briefing: DailyBriefingOut | None = None


class TrackedFundOut(BaseModel):
    fund_code: str
    fund_name: str
    first_rec_date: str
    last_rec_date: str
    rec_count: int
    first_rec_nav: float | None = None
    entry_nav_date: str | None = None
    latest_nav: float | None = None
    cum_return_since_rec: float
    excess_vs_csi300: float
    latest_rank_pct: float | None = None
    alert_level: str
    status: str
    days_since_first_rec: int
    fee_tier_hint: str


class ArchiveStatusRequest(BaseModel):
    status: Literal["ACTIVE", "ARCHIVED"]


class AlertOut(BaseModel):
    trade_date: str
    fund_code: str
    fund_name: str
    alert_code: str
    severity: str
    title: str
    detail: str
    days_since_first_rec: int | None = None
    fee_tier_hint: str | None = None


class NavPointOut(BaseModel):
    date: str
    fund_cum_pct: float
    csi300_cum_pct: float


class TrackedFundDetailOut(BaseModel):
    fund: TrackedFundOut
    nav_series: list[NavPointOut]
    alerts: list[AlertOut]


class VetoLogOut(BaseModel):
    trade_date: str
    fund_code: str
    fund_name: str
    comp3_score: float
    veto_reason: str
    detail: str


class EvolutionVersionOut(BaseModel):
    version_id: str
    w_fit_etf: float
    w_peer_resid: float
    w_inv_dda: float
    pbo_score: float | None = None
    spa_pvalue: float | None = None
    is_active: bool
    notes: str | None = None
    created_at: str


class SystemHealthOut(BaseModel):
    status: str
    latest_trade_date: str | None
    eligible_fund_count: int
    active_tracked_count: int
    red_alerts_today: int
    active_evolution_version: str
    duckdb_size_mb: float
    sqlite_size_mb: float
    sync_status: str = "unknown"
    sync_error_message: str | None = None
    sync_updated_at: str | None = None


class SystemLogOut(BaseModel):
    id: int
    level: str
    category: str
    title: str
    detail: str
    trade_date: str | None = None
    created_at: str
