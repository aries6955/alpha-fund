"""Daily End-to-End Recommendation & Turning-Point Alert Pipeline (v2.0)."""
from __future__ import annotations

from datetime import date, datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.config import (
    BENCHMARK_CODE,
    BOND_PROXY_CODE,
    BROAD_STYLE_CODES,
    DUCKDB_PATH,
    MIN_FUND_AUM_CNY,
    SECTOR_CODES,
    SQLITE_PATH,
    PipelineCancelled,
)
from src.data.direct_fetcher import DataIntegrityError
from src.db.duckdb_client import get_duckdb_connection, init_duckdb
from src.db.sqlite_client import get_active_evolution_version, get_sqlite_connection, init_sqlite
from src.llm.daily_briefing import generate_and_save_daily_briefing
from src.llm.report_auditor import load_latest_llm_audits
from src.quant.comp3 import compute_comp3_cross_section
from src.quant.crowding import compute_sector_crowding
from src.quant.thermometer import compute_market_thermometer
from src.quant.universe import filter_high_equity_by_causal_vol, is_clean_active_equity_name
from src.quant.veto_and_alerts import (
    build_active_event_maps,
    build_active_risk_event_map,
    evaluate_tracked_fund_alerts,
    select_top3_with_vetos,
)


def run_daily_engine(
    duckdb_path: Path | str = DUCKDB_PATH,
    sqlite_path: Path | str = SQLITE_PATH,
    events_df: pd.DataFrame | None = None,
    event_fetcher: Callable[[list[str]], pd.DataFrame] | None = None,
    extra_etf_ret_df: pd.DataFrame | None = None,
    top_k: int = 3,
    skip_if_already_generated: bool = False,
    report_auditor: Callable[[list[str], date], dict[str, Any]] | None = None,
    event_reviewer: Callable[[pd.DataFrame | None, date], tuple[pd.DataFrame, dict[str, Any]]] | None = None,
    event_as_of_date: date | None = None,
    event_inclusive: bool = False,
    briefing_use_llm: bool = False,
    min_latest_nav_coverage: float = 0.85,
    cancel_check: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """
    Execute the complete v2.0 daily recommendation & tracked-fund turning-point alert pipeline:
    1. Load real NAV & sector index history from DuckDB + metadata from SQLite
    2. Filter strict active equity universe + causal 242d vol >= 12%
    3. Compute S7 Market Thermometer + Guoxin 4-indicator sector crowding
    4. Compute Comp3 cross-section using active Layer 4 weights
    5. Apply 4 hard vetos + LLM quarterly audit -> persist Top-3 recommendations & veto logs
    6. Update tracked_funds watchlist & emit turning-point / redemption alerts
    """
    init_duckdb(duckdb_path)
    init_sqlite(sqlite_path)
    if cancel_check is not None:
        cancel_check()
    now_iso = datetime.now(timezone.utc).isoformat()

    dcon = get_duckdb_connection(duckdb_path, read_only=True)  # read-only: never block web readers
    try:
        nav_raw = dcon.execute(
            "SELECT fund_code, trade_date, adj_nav FROM fund_nav_daily ORDER BY fund_code, trade_date"
        ).df()
        idx_raw = dcon.execute(
            "SELECT index_code, trade_date, close, pct_change, volume, amount, turnover_rate "
            "FROM index_daily ORDER BY index_code, trade_date"
        ).df()
    finally:
        dcon.close()

    if nav_raw.empty or idx_raw.empty:
        raise RuntimeError("DuckDB has no real NAV or index data. Run data sync before daily_run.")

    nav_raw["trade_date"] = pd.to_datetime(nav_raw["trade_date"]).dt.date
    idx_raw["trade_date"] = pd.to_datetime(idx_raw["trade_date"]).dt.date

    scon = get_sqlite_connection(sqlite_path)
    try:
        meta_rows = scon.execute("SELECT fund_code, fund_name, fund_type, latest_aum_cny FROM fund_meta").fetchall()
        tracked_code_rows = scon.execute("SELECT fund_code FROM tracked_funds WHERE status = 'ACTIVE'").fetchall()
    finally:
        scon.close()

    fund_names: dict[str, str] = {}
    fund_aums: dict[str, float] = {}
    clean_meta_codes: set[str] = set()
    active_tracked_set: set[str] = {str(r["fund_code"]) for r in tracked_code_rows}
    for r in meta_rows:
        fc = str(r["fund_code"])
        fn = str(r["fund_name"] or fc)
        ft = r["fund_type"]
        fund_names[fc] = fn
        if r["latest_aum_cny"] is not None:
            try:
                av = float(r["latest_aum_cny"])
                if np.isfinite(av) and av > 0:
                    fund_aums[fc] = av
            except Exception:
                pass
        if is_clean_active_equity_name(fn, ft):
            clean_meta_codes.add(fc)

    # Keep all clean active equity funds PLUS active tracked funds in raw NAV matrix for tracking/alerting,
    # while restricting the Comp3 recommendation universe strictly to clean_meta_codes.
    if clean_meta_codes:
        keep_nav_codes = clean_meta_codes | active_tracked_set
        nav_raw = nav_raw[nav_raw["fund_code"].isin(keep_nav_codes)]

    f_nav_raw = nav_raw.pivot(index="trade_date", columns="fund_code", values="adj_nav").sort_index()
    # Drop funds whose last real NAV is stale (ffill would otherwise fake a flat, low-vol series).
    newest_obs = f_nav_raw.index.max()
    last_obs = f_nav_raw.apply(lambda s: s.last_valid_index())
    fresh_cols = [
        c for c in f_nav_raw.columns
        if (not clean_meta_codes or c in clean_meta_codes)
        and last_obs[c] is not None
        and (newest_obs - last_obs[c]).days <= 7
    ]
    f_nav = f_nav_raw[fresh_cols].ffill()
    valid_cols = [c for c in f_nav.columns if f_nav[c].notna().mean() >= 0.85]
    # NOTE: no bfill — back-filling leading gaps would inject fake zero returns (biasing vol/Comp3).
    f_nav = f_nav[valid_cols]

    eq_sectors = [sc for sc in SECTOR_CODES if sc != BOND_PROXY_CODE]
    sec_df = idx_raw[idx_raw["index_code"].isin(eq_sectors)]
    sec_close_raw = sec_df.pivot(index="trade_date", columns="index_code", values="close").sort_index()
    sec_close = sec_close_raw.ffill()
    sec_ret = sec_df.pivot(index="trade_date", columns="index_code", values="pct_change").sort_index().fillna(0.0)
    bm_df = idx_raw[idx_raw["index_code"] == BENCHMARK_CODE].set_index("trade_date").sort_index()

    dates = f_nav.index.intersection(sec_close.index).intersection(bm_df.index).sort_values()
    if len(dates) < 242:
        raise RuntimeError(f"Insufficient aligned trading days ({len(dates)} < 242).")

    f_nav = f_nav.loc[dates]
    f_ret = f_nav.pct_change(fill_method=None)
    sec_close = sec_close.loc[dates]
    sec_ret = sec_ret.loc[dates]
    bm_df = bm_df.loc[dates]
    latest_date = dates[-1]
    latest_date_str = str(latest_date)

    # Strict fail-closed alignment & completeness gate on latest_date (never deliver recommendations on broken data)
    missing_sec_latest = [
        str(c)
        for c in eq_sectors
        if c not in sec_close_raw.columns
        or latest_date not in sec_close_raw.index
        or pd.isna(sec_close_raw.loc[latest_date, c])
    ]
    if missing_sec_latest:
        raise DataIntegrityError(
            f"最新交易日 {latest_date_str} 行业指数未对齐/缺失 ({', '.join(missing_sec_latest)})，已拒绝交付推荐。"
        )

    raw_latest_notna = f_nav_raw.loc[latest_date, valid_cols].notna() if valid_cols else pd.Series(dtype=bool)
    latest_nav_coverage = float(raw_latest_notna.mean()) if len(valid_cols) else 0.0
    if latest_nav_coverage < min_latest_nav_coverage:
        raise DataIntegrityError(
            f"最新交易日 {latest_date_str} 真实基金净值覆盖率不足 "
            f"({latest_nav_coverage:.1%} < {min_latest_nav_coverage:.0%})，已拒绝交付推荐。"
        )

    # Layer 0: Causal 242d vol >= 12% pseudo-bond filter
    elig_mask, vol_242 = filter_high_equity_by_causal_vol(f_ret, min_ann_vol=0.12, window=242, min_periods=120)
    eligible_codes = [c for c in elig_mask.index if bool(elig_mask[c])]
    # Require a complete trailing window AND a real (non-ffilled) NAV on latest_date so no fund gets a fake 0% return.
    full_window = f_nav.iloc[-242:].notna().all()
    eligible_codes = [
        c for c in eligible_codes if bool(full_window.get(c, False)) and bool(raw_latest_notna.get(c, False))
    ]

    evo = get_active_evolution_version(sqlite_path)
    if skip_if_already_generated:
        scon = get_sqlite_connection(sqlite_path)
        try:
            exists = scon.execute(
                "SELECT COUNT(*) AS c FROM daily_recommendations WHERE trade_date = ?",
                (latest_date_str,),
            ).fetchone()["c"]
        finally:
            scon.close()
        if exists > 0:
            return {
                "skipped": True,
                "reason": f"Recommendations already generated for {latest_date_str}",
                "trade_date": latest_date_str,
                "eligible_count": len(eligible_codes),
                "thermometer": None,
                "recommendations": [],
                "veto_count": 0,
                "alert_count": 0,
                "evolution_version": evo["version_id"],
            }

    # Guoxin 4-indicator sector crowding on latest date
    overheated_sectors: set[str] = set()
    for sc in sec_close.columns:
        sub = idx_raw[idx_raw["index_code"] == sc].set_index("trade_date").reindex(dates).ffill().reset_index()
        sub = sub.rename(columns={"index": "trade_date"})
        cdf = compute_sector_crowding(sub, pctile_window=242)
        if not cdf.empty and bool(cdf["is_overheated"].iloc[-1]):
            overheated_sectors.add(sc)

    # Layer 1: S7 Market Thermometer (display only)
    thermometer = compute_market_thermometer(sec_close, bm_df, overheated_sectors=list(overheated_sectors))

    # Layer 2: Comp3 cross-section using active Layer 4 weights
    # Build regression basis: 17 equity sectors + broad-market/style ETFs (or CSI 300 benchmark fallback)
    weights = (float(evo["w_fit_etf"]), float(evo["w_peer_resid"]), float(evo["w_inv_dda"]))
    basis_parts: list[pd.DataFrame] = [sec_ret]
    broad_df = idx_raw[idx_raw["index_code"].isin(BROAD_STYLE_CODES)]
    if not broad_df.empty:
        broad_ret = broad_df.pivot(index="trade_date", columns="index_code", values="pct_change").sort_index()
        broad_aligned = broad_ret.reindex(dates)
        valid_broad = [c for c in broad_aligned.columns if broad_aligned[c].iloc[-242:].notna().mean() >= 0.90]
        if valid_broad:
            basis_parts.append(broad_aligned[valid_broad].fillna(0.0))
    if not any("BROAD_CSI300" in p.columns for p in basis_parts):
        basis_parts.append(bm_df["pct_change"].astype(float).fillna(0.0).rename(BENCHMARK_CODE).to_frame())
    if extra_etf_ret_df is not None and not extra_etf_ret_df.empty:
        basis_parts.append(extra_etf_ret_df.reindex(dates).fillna(0.0))
    etf_basis = pd.concat(basis_parts, axis=1)
    etf_basis = etf_basis.loc[:, ~etf_basis.columns.duplicated()]
    comp3_df = compute_comp3_cross_section(
        nav_df=f_nav,
        etf_ret_df=etf_basis,
        sector_ret_df=sec_ret,
        eligible_codes=eligible_codes,
        weights=weights,
        window=242,
    )

    # Persist Comp3 snapshot to DuckDB (atomic transaction)
    if not comp3_df.empty:
        save_df = comp3_df.reset_index().copy()
        save_df.insert(0, "trade_date", latest_date)
        dcon = get_duckdb_connection(duckdb_path, read_only=False)
        try:
            dcon.execute("BEGIN TRANSACTION")
            dcon.execute("DELETE FROM comp3_scores_daily WHERE trade_date = ?", [latest_date])
            dcon.register("tmp_comp3", save_df)
            dcon.execute(
                """
                INSERT INTO comp3_scores_daily
                (trade_date, fund_code, vol_242, fit_etf_alpha, peer_rep_resid, inv_dd_area,
                 z_fit_etf, z_peer_resid, z_inv_dda, comp3_score, rank_pct, primary_sector)
                SELECT trade_date, fund_code, vol_242, fit_etf_alpha, peer_rep_resid, inv_dd_area,
                       z_fit_etf, z_peer_resid, z_inv_dda, comp3_score, rank_pct, primary_sector
                FROM tmp_comp3
                """
            )
            dcon.execute("COMMIT")
        except Exception:
            try:
                dcon.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            dcon.close()

    if cancel_check is not None:
        cancel_check()

    # Layer 3: Hard Vetos + LLM Quarterly Audits
    unverified_codes: set[str] = set()
    event_failed_cnt = 0
    skip_n = max(1, int(0.05 * len(comp3_df))) if len(comp3_df) >= 10 else 0
    base_cands: list[str] = []
    if not comp3_df.empty:
        base_cands = comp3_df.index[: max(60, skip_n + 160)].astype(str).tolist()
        # Also include top stabilized resilient candidates in the 5%-20% zone so deep bear-market winners get full JJGG checks
        zone_end = max(len(base_cands), int(0.20 * len(comp3_df)))
        extra_stab: list[str] = []
        if zone_end > len(base_cands):
            tail_zone = comp3_df.iloc[len(base_cands) : zone_end]
            for fc_t, row_t in tail_zone.iterrows():
                is_st = bool(row_t["above_ma120"]) if "above_ma120" in tail_zone.columns else True
                if is_st and float(row_t["z_inv_dda"]) >= 0.0:
                    extra_stab.append(str(fc_t))
                    if len(extra_stab) >= 40:
                        break
        cand_codes = list(dict.fromkeys(base_cands + extra_stab))
    else:
        cand_codes = []
    audit_scan_limit = len(base_cands) if base_cands else None
    scon = get_sqlite_connection(sqlite_path)
    try:
        active_codes = [
            str(r["fund_code"])
            for r in scon.execute("SELECT fund_code FROM tracked_funds WHERE status = 'ACTIVE'").fetchall()
        ]
    finally:
        scon.close()

    verified_codes: set[str] | None = None
    if events_df is None and event_fetcher is not None and not comp3_df.empty:
        if cancel_check is not None:
            cancel_check()
        target_codes = sorted(set(cand_codes) | set(active_codes))
        events_df = event_fetcher(target_codes)
        failed_codes = {str(c) for c in getattr(events_df, "attrs", {}).get("failed_codes", [])}
        event_failed_cnt = len(failed_codes)
        if target_codes and event_failed_cnt / len(target_codes) > 0.20:
            raise RuntimeError(
                f"公告接口失败率过高 ({event_failed_cnt}/{len(target_codes)})，限购/自购否决无法可靠执行，已中止以避免静默失效。"
            )
        unverified_codes = failed_codes & set(cand_codes)
        # Fail-closed: only funds whose announcements were fetched and succeeded are eligible to pass selection
        verified_codes = set(cand_codes) - unverified_codes

    # Optional LLM semantic second-review on complex/risk announcements (never blocks pipeline on failure)
    ev_ref_date = event_as_of_date or latest_date
    event_audit_stats: dict[str, Any] = {"skipped": True}
    if event_reviewer is not None and events_df is not None:
        if cancel_check is not None:
            cancel_check()
        try:
            events_df, event_audit_stats = event_reviewer(events_df, ev_ref_date)
        except PipelineCancelled:
            raise
        except Exception as exc:
            event_audit_stats = {"skipped": False, "error": str(exc)}

    if cancel_check is not None:
        cancel_check()
    cap_map, self_map = build_active_event_maps(events_df, ev_ref_date, inclusive=event_inclusive)
    fund_risk_map = build_active_risk_event_map(events_df, ev_ref_date, inclusive=event_inclusive)
    mini_fund_map: dict[str, str] = {}
    if MIN_FUND_AUM_CNY > 0:
        for fc, aum_val in fund_aums.items():
            if aum_val < MIN_FUND_AUM_CNY:
                mini_fund_map[fc] = (
                    f"最新规模 {aum_val / 1e8:.2f} 亿元 (< {MIN_FUND_AUM_CNY / 1e8:.2f} 亿元)，流动性与清盘风险偏高"
                )

    # Incremental Stage-1 periodic report audit runs AFTER deterministic vetos so LLM budget is spent
    # strictly on surviving Top candidates + ACTIVE tracked funds (never wasted on already-vetoed funds).
    report_audit_stats: dict[str, Any] = {"skipped": True}
    audited_in_run: set[str] = set()
    all_audit_failure_reasons: dict[str, str] = {}
    if report_auditor is not None and not comp3_df.empty:
        clean_diverse: list[str] = []
        clean_same_sec: list[str] = []
        clean_fallback: list[str] = []
        seen_audit_secs: set[str] = set()
        for fc in cand_codes[skip_n:]:
            if fc in cap_map or fc in self_map or fc in unverified_codes or fc in fund_risk_map or fc in mini_fund_map:
                continue
            psec = str(comp3_df.loc[fc, "primary_sector"]) if fc in comp3_df.index else "UNKNOWN"
            if psec in overheated_sectors:
                continue
            is_stab = bool(comp3_df.loc[fc, "above_ma120"]) if ("above_ma120" in comp3_df.columns and fc in comp3_df.index) else True
            is_resil = float(comp3_df.loc[fc, "z_inv_dda"]) >= 0.0 if fc in comp3_df.index else True
            if is_stab and is_resil:
                if psec != "UNKNOWN" and psec not in seen_audit_secs:
                    clean_diverse.append(fc)
                    seen_audit_secs.add(psec)
                else:
                    clean_same_sec.append(fc)
            else:
                clean_fallback.append(fc)
            if len(clean_diverse) >= 10 and (len(clean_diverse) + len(clean_same_sec)) >= 15:
                break
        clean_candidates = (clean_diverse + clean_same_sec + clean_fallback)[:15]
        priority_report_codes = list(dict.fromkeys(clean_candidates + active_codes))
        if cancel_check is not None:
            cancel_check()
        try:
            report_audit_stats = report_auditor(priority_report_codes, ev_ref_date) or {}
            if isinstance(report_audit_stats, dict):
                all_audit_failure_reasons.update(report_audit_stats.get("failure_reasons") or {})
                # Only mark codes actually attempted/processed so codes skipped by max_new_audits can still be backfilled
                if any(k in report_audit_stats for k in ("attempted_codes", "no_report_codes", "failed_codes")):
                    audited_in_run.update(report_audit_stats.get("attempted_codes") or [])
                    audited_in_run.update(report_audit_stats.get("no_report_codes") or [])
                    audited_in_run.update(report_audit_stats.get("failed_codes") or [])
                else:
                    audited_in_run.update(priority_report_codes)
        except PipelineCancelled:
            raise
        except Exception as exc:
            report_audit_stats = {"skipped": False, "error": str(exc)}

    if cancel_check is not None:
        cancel_check()
    llm_veto_map, llm_audit_map = load_latest_llm_audits(sqlite_path)
    recs, veto_logs = select_top3_with_vetos(
        comp3_df=comp3_df,
        fund_names=fund_names,
        cap_limit_map=cap_map,
        self_buy_map=self_map,
        overheated_sectors=overheated_sectors,
        llm_veto_map=llm_veto_map,
        top_k=top_k,
        unverified_codes=unverified_codes,
        fund_risk_map=fund_risk_map,
        mini_fund_map=mini_fund_map,
        audit_scan_limit=audit_scan_limit,
        verified_codes=verified_codes,
    )

    # Guarantee Top-3 audit backfill: if any chosen Top-3 fund still lacks an audit, audit it now
    # (and re-select if it triggers a newly discovered LLM quarterly report veto).
    if report_auditor is not None and recs:
        for _ in range(3):
            missing_rec_codes = [
                r["fund_code"]
                for r in recs
                if r["fund_code"] not in llm_audit_map and r["fund_code"] not in audited_in_run
            ]
            if not missing_rec_codes:
                break
            audited_in_run.update(missing_rec_codes)
            if cancel_check is not None:
                cancel_check()
            try:
                bf_stats = report_auditor(missing_rec_codes, ev_ref_date) or {}
                if isinstance(bf_stats, dict):
                    all_audit_failure_reasons.update(bf_stats.get("failure_reasons") or {})
            except PipelineCancelled:
                raise
            except Exception as exc:
                for mc in missing_rec_codes:
                    all_audit_failure_reasons[mc] = f"backfill_exception:{exc}"
                break
            llm_veto_map, llm_audit_map = load_latest_llm_audits(sqlite_path)
            if any(c in llm_veto_map for c in missing_rec_codes):
                recs, veto_logs = select_top3_with_vetos(
                    comp3_df=comp3_df,
                    fund_names=fund_names,
                    cap_limit_map=cap_map,
                    self_buy_map=self_map,
                    overheated_sectors=overheated_sectors,
                    llm_veto_map=llm_veto_map,
                    top_k=top_k,
                    unverified_codes=unverified_codes,
                    fund_risk_map=fund_risk_map,
                    mini_fund_map=mini_fund_map,
                    audit_scan_limit=audit_scan_limit,
                    verified_codes=verified_codes,
                )
            else:
                break
        if isinstance(report_audit_stats, dict) and all_audit_failure_reasons:
            report_audit_stats["failure_reasons"] = all_audit_failure_reasons

    # Persist to SQLite: thermometer, recommendations, vetos, tracked_funds, turning_point_alerts
    scon = get_sqlite_connection(sqlite_path)
    all_alerts: list[dict[str, Any]] = []
    try:
        # Reset & update eligibility & vol in fund_meta
        scon.execute("UPDATE fund_meta SET is_eligible = 0")
        for fc in f_nav.columns:
            v = float(vol_242.get(fc, np.nan))
            el = 1 if fc in eligible_codes else 0
            scon.execute(
                """
                INSERT INTO fund_meta (fund_code, fund_name, is_eligible, latest_vol_242, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(fund_code) DO UPDATE SET
                    is_eligible=excluded.is_eligible,
                    latest_vol_242=excluded.latest_vol_242,
                    updated_at=excluded.updated_at
                """,
                (fc, fund_names.get(fc, fc), el, None if not np.isfinite(v) else round(v, 4), now_iso),
            )

        # Save market thermometer
        scon.execute(
            """
            INSERT INTO market_thermometer
            (trade_date, regime, breadth_60, csi300_ret, csi300_vol_ratio, overheated_sectors_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(trade_date) DO UPDATE SET
                regime=excluded.regime,
                breadth_60=excluded.breadth_60,
                csi300_ret=excluded.csi300_ret,
                csi300_vol_ratio=excluded.csi300_vol_ratio,
                overheated_sectors_json=excluded.overheated_sectors_json
            """,
            (
                latest_date_str,
                thermometer.regime,
                thermometer.breadth_60,
                thermometer.csi300_ret,
                thermometer.csi300_vol_ratio,
                json.dumps(thermometer.overheated_sectors, ensure_ascii=False),
                now_iso,
            ),
        )

        # Compute consecutive days from previous trade date
        prev_row = scon.execute(
            "SELECT MAX(trade_date) AS dt FROM daily_recommendations WHERE trade_date < ?",
            (latest_date_str,),
        ).fetchone()
        prev_consec: dict[str, int] = {}
        if prev_row and prev_row["dt"]:
            for pr in scon.execute(
                "SELECT fund_code, consecutive_days FROM daily_recommendations WHERE trade_date = ?",
                (prev_row["dt"],),
            ).fetchall():
                prev_consec[pr["fund_code"]] = int(pr["consecutive_days"])

        scon.execute("DELETE FROM daily_recommendations WHERE trade_date = ?", (latest_date_str,))
        for rec in recs:
            fc = rec["fund_code"]
            consec = prev_consec.get(fc, 0) + 1
            rec["consecutive_days"] = consec
            llm_sum = llm_audit_map.get(fc, {}).get("summary_zh")
            rec["llm_summary"] = llm_sum
            scon.execute(
                """
                INSERT INTO daily_recommendations (
                    trade_date, rank, role, fund_code, fund_name, comp3_score,
                    z_fit_etf, z_peer_resid, z_inv_dda, consecutive_days,
                    primary_sector, trend_status, nav_vs_ma120, llm_summary, evolution_version, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    latest_date_str,
                    rec["rank"],
                    rec["role"],
                    fc,
                    rec["fund_name"],
                    rec["comp3_score"],
                    rec["z_fit_etf"],
                    rec["z_peer_resid"],
                    rec["z_inv_dda"],
                    consec,
                    rec["primary_sector"],
                    rec.get("trend_status", "STABILIZED"),
                    rec.get("nav_vs_ma120"),
                    llm_sum,
                    evo["version_id"],
                    now_iso,
                ),
            )
            # Auto-enroll into tracked_funds watchlist
            cur_nav = float(f_nav[fc].iloc[-1])
            existing_tf = scon.execute("SELECT * FROM tracked_funds WHERE fund_code = ?", (fc,)).fetchone()
            if existing_tf is None:
                scon.execute(
                    """
                    INSERT INTO tracked_funds (
                        fund_code, fund_name, first_rec_date, last_rec_date, rec_count,
                        first_rec_nav, entry_nav_date, latest_nav, cum_return_since_rec, excess_vs_csi300,
                        latest_rank_pct, alert_level, status, updated_at
                    ) VALUES (?, ?, ?, ?, 1, ?, NULL, ?, 0.0, 0.0, ?, 'GREEN', 'ACTIVE', ?)
                    """,
                    (
                        fc,
                        rec["fund_name"],
                        latest_date_str,
                        latest_date_str,
                        cur_nav,
                        cur_nav,
                        float(comp3_df.loc[fc, "rank_pct"]),
                        now_iso,
                    ),
                )
            else:
                new_cnt = int(existing_tf["rec_count"]) + (1 if existing_tf["last_rec_date"] != latest_date_str else 0)
                scon.execute(
                    """
                    UPDATE tracked_funds
                    SET last_rec_date = ?, rec_count = ?, status = 'ACTIVE', updated_at = ?
                    WHERE fund_code = ?
                    """,
                    (latest_date_str, new_cnt, now_iso, fc),
                )

        # Persist veto audit logs
        scon.execute("DELETE FROM veto_audit_log WHERE trade_date = ?", (latest_date_str,))
        for vl in veto_logs:
            scon.execute(
                """
                INSERT INTO veto_audit_log
                (trade_date, fund_code, fund_name, comp3_score, veto_reason, detail, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    latest_date_str,
                    vl["fund_code"],
                    vl["fund_name"],
                    vl["comp3_score"],
                    vl["veto_reason"],
                    vl["detail"],
                    now_iso,
                ),
            )

        # Refresh ALL ACTIVE tracked funds & emit turning-point / redemption alerts
        scon.execute("DELETE FROM turning_point_alerts WHERE trade_date = ?", (latest_date_str,))
        active_tracked = scon.execute("SELECT * FROM tracked_funds WHERE status = 'ACTIVE'").fetchall()
        bm_close = bm_df["close"].astype(float)

        for tr in active_tracked:
            tr_d = dict(tr)
            fc = tr_d["fund_code"]
            first_dt = pd.to_datetime(tr_d["first_rec_date"]).date()
            # Strictly verify a REAL (non-ffilled) NAV exists on latest_date in f_nav_raw
            has_latest_nav = (
                fc in f_nav_raw.columns
                and latest_date in f_nav_raw.index
                and pd.notna(f_nav_raw.loc[latest_date, fc])
            )
            if has_latest_nav:
                raw_series = f_nav_raw[fc].dropna()
                cur_nav = float(f_nav_raw.loc[latest_date, fc])
                first_nav = tr_d.get("first_rec_nav") or cur_nav
                # Signal at close T is only actionable at T+1: rebase the entry NAV to the first NAV after first_rec_date.
                entry_dt_str = tr_d.get("entry_nav_date")
                if not entry_dt_str:
                    later = [d for d in raw_series.index if d > first_dt and d <= latest_date]
                    if later:
                        e_nav = float(raw_series.loc[later[0]])
                        if np.isfinite(e_nav) and e_nav > 0:
                            first_nav, entry_dt_str = e_nav, str(later[0])
                            scon.execute(
                                "UPDATE tracked_funds SET first_rec_nav = ?, entry_nav_date = ? WHERE fund_code = ?",
                                (first_nav, entry_dt_str, fc),
                            )
                else:
                    # Keep first_rec_nav synchronized if DuckDB adj_nav was retroactively realigned (e.g. split/dividend)
                    e_dt = pd.to_datetime(entry_dt_str).date()
                    if e_dt in raw_series.index:
                        db_entry_nav = float(raw_series.loc[e_dt])
                        if (
                            np.isfinite(db_entry_nav)
                            and db_entry_nav > 0
                            and (not first_nav or abs(db_entry_nav / float(first_nav) - 1.0) > 1e-4)
                        ):
                            first_nav = db_entry_nav
                            scon.execute(
                                "UPDATE tracked_funds SET first_rec_nav = ? WHERE fund_code = ?",
                                (first_nav, fc),
                            )
                cum_ret = (cur_nav / first_nav - 1.0) if (cur_nav and first_nav and first_nav > 0) else 0.0

                # CSI 300 return over same window
                bm_base_dt = pd.to_datetime(entry_dt_str).date() if entry_dt_str else first_dt
                bm_idx = bm_close.index.searchsorted(bm_base_dt, side="left")
                bm_base = float(bm_close.iloc[min(bm_idx, len(bm_close) - 1)])
                bm_ret_since = float(bm_close.iloc[-1] / bm_base - 1.0) if bm_base > 0 else 0.0
                excess_bm = cum_ret - bm_ret_since
            else:
                cur_nav = tr_d.get("latest_nav")
                cum_ret = float(tr_d.get("cum_return_since_rec") or 0.0)
                excess_bm = float(tr_d.get("excess_vs_csi300") or 0.0)

            c3_row = comp3_df.loc[fc].to_dict() if (not comp3_df.empty and fc in comp3_df.index) else None
            rank_pct = float(c3_row["rank_pct"]) if c3_row else tr_d.get("latest_rank_pct")

            level, fund_alerts = evaluate_tracked_fund_alerts(
                tracked_row=tr_d,
                trade_date=latest_date,
                comp3_row=c3_row,
                thermometer=thermometer,
                cap_limit_map=cap_map,
                self_buy_map=self_map,
                overheated_sectors=overheated_sectors,
                llm_veto_map=llm_veto_map,
                fund_risk_map=fund_risk_map,
                has_latest_nav=has_latest_nav,
            )
            scon.execute(
                """
                UPDATE tracked_funds
                SET latest_nav = ?, cum_return_since_rec = ?, excess_vs_csi300 = ?,
                    latest_rank_pct = ?, alert_level = ?, updated_at = ?
                WHERE fund_code = ?
                """,
                (
                    cur_nav,
                    round(cum_ret, 5),
                    round(excess_bm, 5),
                    None if rank_pct is None else round(rank_pct, 4),
                    level,
                    now_iso,
                    fc,
                ),
            )
            for al in fund_alerts:
                all_alerts.append(al)
                scon.execute(
                    """
                    INSERT OR REPLACE INTO turning_point_alerts (
                        trade_date, fund_code, fund_name, alert_code, severity,
                        title, detail, days_since_first_rec, fee_tier_hint, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        al["trade_date"],
                        al["fund_code"],
                        al["fund_name"],
                        al["alert_code"],
                        al["severity"],
                        al["title"],
                        al["detail"],
                        al["days_since_first_rec"],
                        al["fee_tier_hint"],
                        now_iso,
                    ),
                )

        scon.commit()
    finally:
        scon.close()

    if cancel_check is not None:
        cancel_check()
    # Presentation-only plain-Chinese daily briefing (never alters recommendations or outputs position sizing)
    daily_briefing = generate_and_save_daily_briefing(
        trade_date=latest_date_str,
        thermometer=thermometer,
        recommendations=recs,
        veto_logs=veto_logs,
        alerts=all_alerts,
        eligible_count=len(eligible_codes),
        sqlite_path=sqlite_path,
        use_llm=briefing_use_llm,
    )

    return {
        "trade_date": latest_date_str,
        "eligible_count": len(eligible_codes),
        "thermometer": thermometer,
        "recommendations": recs,
        "veto_count": len(veto_logs),
        "alert_count": len(all_alerts),
        "alerts": all_alerts,
        "event_fetch_failed": event_failed_cnt,
        "evolution_version": evo["version_id"],
        "report_audit_stats": report_audit_stats,
        "event_audit_stats": event_audit_stats,
        "daily_briefing": daily_briefing,
    }


if __name__ == "__main__":
    res = run_daily_engine()
    print(
        f"[{res['trade_date']}] Eligible={res['eligible_count']} | Regime={res['thermometer'].regime} "
        f"| Top-3={[r['fund_code'] for r in res['recommendations']]} | Vetos={res['veto_count']} | Alerts={res['alert_count']}"
    )
