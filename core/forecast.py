"""Production forecast engine — direct port of notebook Cell 16 (run_forecast).

Adds:
    * Adahi multiplier (NEW for the new app — page 3 and the annual chart)
    * Hourly blending helper (used by page 1's intraday projection)
    * What-if scenario overrides (used by page 8)

The notebook routes every forecast day through the ADAPTIVE model in v3.
We preserve that routing but expose a knob in case page 11 wants to flip it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Optional

import numpy as np
import pandas as pd
import pytz
import streamlit as st

from . import config
from .features import (
    build_features_for_date,
    days_into_ramadan,
    days_post_ramadan,
    days_to_eid_adha,
    get_days_since_migration,
    get_is_migration_ramp,
    ramadan_stage,
    in_range,
    adahi_day,
    pre_adahi_day,
)
from .model import ModelBundle


# ---------------------------------------------------------------------------
# Scenario overrides (page 8 / What-If). Empty dict = vanilla forecast.
# ---------------------------------------------------------------------------
@dataclass
class ScenarioOverrides:
    s1_mult: Optional[float] = None
    s2_mult: Optional[float] = None
    s3_mult: Optional[float] = None
    layla_27_prob: Optional[float] = None
    adahi_mult: Optional[float] = None
    campaign_start: Optional[pd.Timestamp] = None
    campaign_end: Optional[pd.Timestamp] = None
    campaign_extra_egp_per_day: float = 0.0
    growth_pct: float = 0.0  # +/- % applied to non-season days


# ---------------------------------------------------------------------------
# Laylat boost (Maghrib-aware)
# ---------------------------------------------------------------------------
def get_layla_boost(
    ram_day: int,
    r_flag: int,
    nights_override: Optional[dict] = None,
) -> tuple[float, str]:
    if not r_flag or ram_day <= 0:
        return 1.0, ""

    nights = nights_override or config.LAYLA_NIGHTS_2026
    total_above_1 = 0.0
    contributors = []
    for night_num, prob in nights.items():
        eve_day = night_num - 1
        morn_day = night_num
        if ram_day == eve_day:
            contrib = prob * (config.LAYLA_SPIKE_MULT - 1) * config.LAYLA_EVE_SHARE
            total_above_1 += contrib
            contributors.append(f"eve-of-{night_num} ({prob:.0%})")
        elif ram_day == morn_day:
            contrib = prob * (config.LAYLA_SPIKE_MULT - 1) * config.LAYLA_MORN_SHARE
            total_above_1 += contrib
            contributors.append(f"morn-of-{night_num} ({prob:.0%})")
    boost = 1.0 + total_above_1
    note = f"layla {boost:.2f}x [{', '.join(contributors)}]" if contributors else ""
    return boost, note


# ---------------------------------------------------------------------------
# Ramadan boost (notebook cold-start + stage-transition fade rules)
# ---------------------------------------------------------------------------
def get_ramadan_boost(
    r_day: int,
    r_stg: int,
    r_flag: int,
    lag1_log: float,
    lag7_log: float,
    mults: dict,
) -> tuple[float, str]:
    if not r_flag:
        return 1.0, ""

    s1 = mults.get("s1", 1.0)
    s2 = mults.get("s2", 1.0)
    s3 = mults.get("s3", 1.0)
    stage_mult = {1: s1, 2: s2, 3: s3}.get(r_stg, 1.0)

    # Cold-start days 1-7
    if r_day <= config.COLD_START_DAYS:
        fade = 1.0 - ((r_day - 1) / config.COLD_START_DAYS)
        # Reduce fade if lag1 is already elevated (avoid double-counting)
        if lag1_log and lag7_log and lag1_log > lag7_log + 0.5:
            fade *= 0.3
        eff = 1.0 + (stage_mult - 1.0) * fade
        return float(eff), f"cold-start fade {fade:.2f} -> {eff:.2f}x"

    # S1 -> S2 transition (days 11-12)
    if r_day in (11, 12) and r_stg == 2:
        fade = 1.0 - ((r_day - 11) / 2.0)
        ratio = s2 / s1 if s1 else 1.0
        eff = 1.0 + (ratio - 1.0) * fade
        return float(max(eff, 1.0)), f"S1->S2 fade {fade:.2f} -> {eff:.2f}x"

    # S2 -> S3 transition (days 21-23)
    if r_day in (21, 22, 23) and r_stg == 3:
        fade = 1.0 - ((r_day - 21) / 3.0)
        ratio = s3 / s2 if s2 else 1.0
        eff = 1.0 + (ratio - 1.0) * fade
        return float(max(eff, 1.0)), f"S2->S3 fade {fade:.2f} -> {eff:.2f}x"

    return 1.0, ""


def _adahi_boost_from_flags(
    a_day: int,
    pre_d: int,
    adahi_mults: dict,
    lag1_log: float = 0.0,
    lag7_log: float = 0.0,
    override: Optional[float] = None,
) -> tuple[float, str]:
    """Same logic as get_adahi_boost but skips the pandas Series construction
    when the caller already has a_day / pre_d as scalars."""
    if a_day == 0 and pre_d == 0:
        return 1.0, ""

    elevated = (
        lag1_log and lag7_log and lag1_log > lag7_log + config.LAG_ELEVATED_DELTA
    )
    fade = config.ELEVATED_FADE if elevated else 1.0

    if a_day > 0:
        per_day = adahi_mults.get("per_adahi_day_mult", {})
        target = per_day.get(a_day, adahi_mults.get("adahi_avg_mult", 1.0))
        if override:
            target = target * override
        eff = 1.0 + (target - 1.0) * fade
        note = f"adahi day {a_day} ({eff:.2f}x, target {target:.2f}, fade {fade:.2f})"
        return float(eff), note

    ramp_mult = adahi_mults.get("pre_adahi_avg_mult", 1.0)
    if override:
        ramp_mult = ramp_mult * override
    progress = pre_d / config.PRE_ADAHI_DAYS
    target = 1.0 + (ramp_mult - 1.0) * progress
    eff = 1.0 + (target - 1.0) * fade
    note = f"pre-adahi day {pre_d} ({eff:.2f}x, target {target:.2f}, fade {fade:.2f})"
    return float(eff), note


# ---------------------------------------------------------------------------
# Adahi multiplier — mirrors notebook Ramadan boost discipline:
# the boost only corrects for what the model misses. When lag_1 is already
# elevated (model has learned the ramp via lag features), we fade the boost
# to ~30% so we don't double-count seasonal lift.
# ---------------------------------------------------------------------------
def get_adahi_boost(
    pred_date: pd.Timestamp,
    adahi_mults: dict,
    lag1_log: float = 0.0,
    lag7_log: float = 0.0,
    override: Optional[float] = None,
) -> tuple[float, str]:
    a_day = int(adahi_day(pd.Series([pred_date])).iloc[0])
    pre_d = int(pre_adahi_day(pd.Series([pred_date])).iloc[0])

    if a_day == 0 and pre_d == 0:
        return 1.0, ""

    # Cold-start fade: if recent lags already show elevation, model has
    # learned the ramp — only apply a residual boost.
    elevated = (
        lag1_log and lag7_log and lag1_log > lag7_log + config.LAG_ELEVATED_DELTA
    )
    fade = config.ELEVATED_FADE if elevated else 1.0

    if a_day > 0:
        per_day = adahi_mults.get("per_adahi_day_mult", {})
        target = per_day.get(a_day, adahi_mults.get("adahi_avg_mult", 1.0))
        if override:
            target = target * override
        eff = 1.0 + (target - 1.0) * fade
        note = f"adahi day {a_day} ({eff:.2f}x, target {target:.2f}, fade {fade:.2f})"
        return float(eff), note

    # Pre-Adahi ramp: linear shape from 1.0 -> capped ceiling over 10 days,
    # then dampened by fade.
    ramp_mult = adahi_mults.get("pre_adahi_avg_mult", 1.0)
    if override:
        ramp_mult = ramp_mult * override
    progress = pre_d / config.PRE_ADAHI_DAYS
    target = 1.0 + (ramp_mult - 1.0) * progress
    eff = 1.0 + (target - 1.0) * fade
    note = f"pre-adahi day {pre_d} ({eff:.2f}x, target {target:.2f}, fade {fade:.2f})"
    return float(eff), note


# ---------------------------------------------------------------------------
# Main forecast engine
# ---------------------------------------------------------------------------
def run_forecast(
    start_date,
    end_date,
    seed_log_df: pd.DataFrame,
    bundle: ModelBundle,
    use_ramadan_std: bool = True,
    scenario: Optional[ScenarioOverrides] = None,
    use_adaptive: bool = True,
    known_actuals: Optional[dict] = None,
) -> pd.DataFrame:
    """Forecast donations between start_date and end_date (both inclusive).

    seed_log_df: DataFrame with columns ['date', 'log_donations'] containing
        every confirmed day BEFORE start_date.
    bundle: trained ModelBundle from core.model.get_models().
    scenario: optional ScenarioOverrides for what-if simulation (page 8).
    known_actuals: optional dict of {ISO date: amount} merged into seed.

    Returns DataFrame:
        date, predicted, lower, upper, actual, is_actual,
        is_ramadan, ramadan_day, stage, model_used, boost_note,
        is_adahi, adahi_day, is_pre_adahi, pre_adahi_day
    """
    if bundle is None or bundle.adaptive is None:
        return pd.DataFrame()

    scenario = scenario or ScenarioOverrides()
    known_actuals = known_actuals or {}

    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()
    if end_ts < start_ts:
        return pd.DataFrame()

    # Build a date-indexed log series we can update day by day
    seed = seed_log_df.copy()
    seed["date"] = pd.to_datetime(seed["date"]).dt.normalize()
    log_series = pd.Series(seed[config.TARGET_LOG].values, index=seed["date"])
    log_series = log_series[~log_series.index.duplicated(keep="last")].sort_index()

    # Optional Laylat probability override (page 8 — only night 27)
    nights_override = None
    if scenario.layla_27_prob is not None:
        nights_override = dict(config.LAYLA_NIGHTS_2026)
        nights_override[27] = max(0.0, min(scenario.layla_27_prob, 1.0))

    # Stage multipliers (scenario can override)
    mults = dict(bundle.stage_mults)
    if scenario.s1_mult is not None:
        mults["s1"] = scenario.s1_mult
    if scenario.s2_mult is not None:
        mults["s2"] = scenario.s2_mult
    if scenario.s3_mult is not None:
        mults["s3"] = scenario.s3_mult

    # ---- Vectorise all date-dependent flags once before the loop ----
    # Previously the loop called in_range / adahi_day / pre_adahi_day per day
    # with a 1-element pandas Series — that was the dominant cost in a 365-day
    # forecast. Computing them in one pass over the date range is ~50x faster.
    date_range = pd.date_range(start_ts, end_ts, freq="D")
    ds_full = pd.Series(date_range)

    is_ram_arr = in_range(ds_full, config.RAMADAN_RANGES).values
    ram_day_arr = days_into_ramadan(ds_full).values
    ram_stg_arr = ramadan_stage(ds_full).values
    post_ram_arr = days_post_ramadan(ds_full).values
    is_adahi_arr = in_range(ds_full, config.EID_ADHA_RANGES).values
    adahi_day_arr = adahi_day(ds_full).values
    pre_adahi_arr = pre_adahi_day(ds_full).values
    days_to_eid_arr = days_to_eid_adha(ds_full).values
    days_since_mig_arr = get_days_since_migration(ds_full).values
    is_mig_ramp_arr = get_is_migration_ramp(ds_full).values

    rows = []
    model = bundle.adaptive if use_adaptive else (bundle.historical or bundle.adaptive)
    feature_cols = bundle.features or config.FEATURES

    # Keep log_series sorted only ONCE — cursors are monotonic, so appending
    # via .loc keeps order valid.
    log_series = log_series.sort_index()

    for i, cursor in enumerate(date_range):
        r_flag = int(is_ram_arr[i])
        r_day = int(ram_day_arr[i])
        r_stg = int(ram_stg_arr[i])
        a_day_v = int(adahi_day_arr[i])
        pre_a_v = int(pre_adahi_arr[i])

        # Build features — skip_season_flags=True lets build_features_for_date
        # avoid expensive per-day pd.Series([pred_date]) calls. We populate the
        # season flags from our pre-computed vectorised arrays below.
        feats = build_features_for_date(cursor, log_series, skip_season_flags=True)
        feats["is_ramadan"] = r_flag
        feats["ramadan_day"] = r_day
        feats["ramadan_stage"] = r_stg
        feats["post_ramadan_day"] = int(post_ram_arr[i])
        feats["is_post_ramadan"] = int(post_ram_arr[i] > 0)
        feats["is_eid_adha"] = int(is_adahi_arr[i])
        feats["days_to_eid"] = int(days_to_eid_arr[i])
        feats["days_since_migration"] = int(days_since_mig_arr[i])
        feats["is_migration_ramp"] = int(is_mig_ramp_arr[i])

        lag1_log = feats["lag_1"]
        lag7_log = feats["lag_7"]

        # Base prediction
        X = pd.DataFrame([feats])[feature_cols]
        base = float(np.expm1(model.predict(X)[0]))
        base = max(base, 0.0)

        # Ramadan boost (cold start + stage transitions)
        rmult, ram_note = get_ramadan_boost(r_day, r_stg, r_flag, lag1_log, lag7_log, mults)
        day_pred = base * rmult

        # Stage floors for unconfirmed Ramadan S2/S3
        floor_note = ""
        if r_flag and r_stg == 2 and day_pred < config.S2_FLOOR_VAL:
            day_pred = config.S2_FLOOR_VAL
            floor_note = "S2 floor"
        elif r_flag and r_stg == 3 and day_pred < config.S3_FLOOR_VAL:
            day_pred = config.S3_FLOOR_VAL
            floor_note = "S3 floor"

        # Laylat boost (Maghrib logic)
        lmult, layla_note = get_layla_boost(r_day, r_flag, nights_override)
        day_pred *= lmult

        # Adahi boost — uses precomputed flags
        adahi_b, adahi_note = _adahi_boost_from_flags(
            a_day_v, pre_a_v, bundle.adahi_mults,
            lag1_log=lag1_log, lag7_log=lag7_log,
            override=scenario.adahi_mult,
        )
        day_pred *= adahi_b

        # Campaign boost (what-if)
        if (
            scenario.campaign_start is not None
            and scenario.campaign_end is not None
            and scenario.campaign_start <= cursor <= scenario.campaign_end
        ):
            day_pred += float(scenario.campaign_extra_egp_per_day)

        # General growth adjustment on non-season days
        if scenario.growth_pct and not r_flag and adahi_b == 1.0:
            day_pred *= (1.0 + scenario.growth_pct / 100.0)

        # Prediction range — symmetric ±1σ in EGP space.
        # NOTE: pages/4_Upload.py uses asymmetric ±1.96σ in LOG space
        # (95% CI, never negative). Migrating this engine to the same
        # methodology requires recalibrating bundle.error_std against the
        # held-out validation set; tracked as audit finding C3. Until that
        # validation pass lands, this branch keeps the original ±σ formula
        # so the production Today/Adahi cards don't shift overnight.
        active_std = bundle.error_std_ramadan if (r_flag and use_ramadan_std) else bundle.error_std
        lower = max(day_pred - active_std, 0.0)
        upper = day_pred + active_std

        # Confirmed actual?
        iso_key = cursor.strftime("%Y-%m-%d")
        if iso_key in known_actuals:
            actual = float(known_actuals[iso_key])
            is_actual = True
        elif cursor in log_series.index:
            actual = float(np.expm1(log_series.loc[cursor]))
            is_actual = True
        else:
            actual = np.nan
            is_actual = False

        # Update the rolling log (monotonic append — no resort needed)
        log_val = np.log1p(max(actual if is_actual else day_pred, 0.0))
        log_series.loc[cursor] = log_val

        note_parts = [n for n in (ram_note, floor_note, layla_note, adahi_note) if n]
        rows.append({
            "date": cursor,
            "predicted": float(day_pred),
            "lower": float(lower),
            "upper": float(upper),
            "actual": actual,
            "is_actual": is_actual,
            "is_ramadan": r_flag,
            "ramadan_day": r_day,
            "stage": r_stg,
            "is_adahi": int(is_adahi_arr[i]),
            "adahi_day": a_day_v,
            "is_pre_adahi": int(pre_a_v > 0),
            "pre_adahi_day": pre_a_v,
            "model_used": "adaptive" if use_adaptive else "historical",
            "boost_note": " | ".join(note_parts),
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Intraday blending (page 1)
# ---------------------------------------------------------------------------
def hourly_weights_for(today_ts: pd.Timestamp) -> list[float]:
    is_ram = int(in_range(pd.Series([today_ts]), config.RAMADAN_RANGES).iloc[0]) == 1
    return config.HOURLY_WEIGHTS_RAMADAN if is_ram else config.HOURLY_WEIGHTS_NORMAL


def blended_today_estimate(today_actual_egp: float, final_pred_egp: float) -> dict:
    """Return a dict with raw_projection, blended_estimate, cum_weight, blend_w.

    Reproduces the notebook's intraday blender. Uses Cairo wall-clock time.
    """
    tz = pytz.timezone(config.CAIRO_TZ)
    now = datetime.now(tz)
    hour = now.hour + now.minute / 60.0
    today_ts = pd.Timestamp(now.date())

    hw = hourly_weights_for(today_ts)
    cum_w = sum(hw[: int(hour)]) + hw[int(hour)] * (hour - int(hour))
    cum_w = max(min(cum_w, 0.99), 0.01)

    raw_proj = today_actual_egp / cum_w if today_actual_egp > 0 else final_pred_egp
    blend_w = min(cum_w * 1.2, 0.7)
    blended = raw_proj * blend_w + final_pred_egp * (1.0 - blend_w)

    return {
        "hour": hour,
        "cum_weight": cum_w,
        "raw_projection": raw_proj,
        "blend_weight": blend_w,
        "blended_estimate": float(blended),
    }


# ---------------------------------------------------------------------------
# Cached forecast helpers used by pages — all centralised here so the home
# page can pre-warm them in one pass.
# ---------------------------------------------------------------------------
def _seed_log_full(daily: pd.DataFrame) -> pd.DataFrame:
    """Build the seed dataframe (date + log_donations) used by every forecast."""
    return pd.DataFrame({
        "date": pd.to_datetime(daily["date"]),
        config.TARGET_LOG: np.log1p(daily[config.TARGET_RAW].clip(lower=0)),
    })


@st.cache_data(ttl=config.TTL_FORECAST_DAILY, show_spinner=False)
def cached_forecast_range(start_iso: str, end_iso: str) -> pd.DataFrame:
    from .data_loader import load_daily
    from .model import get_models

    bundle = get_models()
    daily = load_daily()
    if daily.empty or bundle.adaptive is None:
        return pd.DataFrame()
    seed = _seed_log_full(daily)
    seed = seed[seed["date"] < pd.Timestamp(start_iso)]
    return run_forecast(start_iso, end_iso, seed, bundle,
                        known_actuals=config.load_known_actuals())


@st.cache_data(ttl=config.TTL_FORECAST_DAILY, show_spinner=False)
def one_day_forecast(target_iso: str) -> pd.DataFrame:
    """Single-day forecast (used by today + yesterday cards on page 1)."""
    from .data_loader import load_daily
    from .model import get_models

    bundle = get_models()
    daily = load_daily()
    if daily.empty or bundle.adaptive is None:
        return pd.DataFrame()
    target = pd.Timestamp(target_iso)
    seed = _seed_log_full(daily)
    seed = seed[seed["date"] < target]
    return run_forecast(target, target, seed, bundle,
                        known_actuals=config.load_known_actuals())


@st.cache_data(ttl=config.TTL_FORECAST_DAILY, show_spinner=False)
def ytd_rolling_forecast(today_iso: str) -> pd.DataFrame:
    """Rolling YTD forecast: each day uses the prior day's ACTUAL as its lag.

    Honest comparison — not 'what we predicted on Jan 1 without ever seeing
    reality'. Today stays as a forecast (no actual yet for today).
    """
    from .data_loader import load_daily
    from .model import get_models

    bundle = get_models()
    daily = load_daily()
    if daily.empty or bundle.adaptive is None:
        return pd.DataFrame()
    today = pd.Timestamp(today_iso)
    year_start = pd.Timestamp(f"{today.year}-01-01")
    yest = today - pd.Timedelta(days=1)
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    seed = _seed_log_full(daily)
    seed_pre = seed[seed["date"] < year_start]
    actuals_dict = {
        row["date"].strftime("%Y-%m-%d"): float(row[config.TARGET_RAW])
        for _, row in daily.iterrows()
        if year_start <= row["date"] <= yest
    }
    return run_forecast(year_start, today, seed_pre, bundle,
                        known_actuals=actuals_dict)


@st.cache_data(ttl=config.TTL_FORECAST_DAILY, show_spinner=False)
def year_forecast(year: int) -> pd.DataFrame:
    """Full-year forecast for the given year. Anchored on prior-year actuals."""
    from .data_loader import load_daily
    from .model import get_models

    bundle = get_models()
    daily = load_daily()
    if daily.empty or bundle.adaptive is None:
        return pd.DataFrame()
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    y_start = pd.Timestamp(f"{year}-01-01")
    y_end = pd.Timestamp(f"{year}-12-31")
    today = pd.Timestamp.today().normalize()
    seed = _seed_log_full(daily)
    seed_pre = seed[seed["date"] < y_start]
    actuals_dict = {
        row["date"].strftime("%Y-%m-%d"): float(row[config.TARGET_RAW])
        for _, row in daily.iterrows()
        if y_start <= row["date"] <= min(y_end, today)
    }
    return run_forecast(y_start, y_end, seed_pre, bundle,
                        known_actuals=actuals_dict)


@st.cache_data(ttl=config.TTL_FORECAST_DAILY, show_spinner=False)
def rolling_window_forecast(start_iso: str, end_iso: str) -> pd.DataFrame:
    """Rolling 1-day-ahead forecast over [start, end], anchored on prior actuals.

    Used by the 30-day accuracy page.
    """
    from .data_loader import load_daily
    from .model import get_models

    bundle = get_models()
    daily = load_daily()
    if daily.empty or bundle.adaptive is None:
        return pd.DataFrame()
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    start = pd.Timestamp(start_iso)
    end = pd.Timestamp(end_iso)
    seed = _seed_log_full(daily)
    seed_pre = seed[seed["date"] < start]
    actuals_dict = {
        row["date"].strftime("%Y-%m-%d"): float(row[config.TARGET_RAW])
        for _, row in daily.iterrows()
        if start <= row["date"] < end
    }
    return run_forecast(start, end, seed_pre, bundle, known_actuals=actuals_dict)


@st.cache_data(ttl=config.TTL_FORECAST_DAILY, show_spinner=False)
def ramadan_2026_forecast() -> pd.DataFrame:
    """Rolling Ramadan 2026 forecast — anchored on prior-day actuals."""
    from .data_loader import load_daily
    from .model import get_models

    bundle = get_models()
    daily = load_daily()
    if daily.empty or bundle.adaptive is None:
        return pd.DataFrame()
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    r_start = pd.Timestamp(config.RAMADAN_RANGES[2][0])
    r_end = pd.Timestamp(config.RAMADAN_RANGES[2][1])
    today = pd.Timestamp.today().normalize()
    seed = _seed_log_full(daily)
    seed_pre = seed[seed["date"] < r_start]
    actuals_dict = {
        row["date"].strftime("%Y-%m-%d"): float(row[config.TARGET_RAW])
        for _, row in daily.iterrows()
        if r_start <= row["date"] <= min(r_end, today)
    }
    fc = run_forecast(r_start, r_end, seed_pre, bundle, known_actuals=actuals_dict)
    if not fc.empty:
        fc = fc.copy()
        fc["ramadan_day"] = (fc["date"] - r_start).dt.days + 1
    return fc


def prewarm_caches(progress=None) -> dict:
    """Eagerly warm every page-level cache at app startup.

    `progress`: optional callable(pct, label) — usually a closure over a
    Streamlit progress widget.

    Returns a small dict of timings so the UI can report what happened.
    """
    import time
    from .data_loader import load_daily, load_new_website
    from .model import get_models

    timings: dict[str, float] = {}

    def step(pct: int, label: str):
        if progress is not None:
            progress(pct, label)

    today = pd.Timestamp.today().normalize()
    yest = today - pd.Timedelta(days=1)
    today_iso = today.strftime("%Y-%m-%d")

    t0 = time.time(); step(5, "Fetching Q117 transactions…")
    load_new_website()
    timings["load_new_website"] = time.time() - t0

    t0 = time.time(); step(20, "Aggregating daily history…")
    load_daily()
    timings["load_daily"] = time.time() - t0

    t0 = time.time(); step(35, "Loading XGBoost model…")
    get_models()
    timings["get_models"] = time.time() - t0

    t0 = time.time(); step(50, "Pre-computing today + yesterday forecast…")
    one_day_forecast(today_iso)
    one_day_forecast(yest.strftime("%Y-%m-%d"))
    timings["today_yesterday"] = time.time() - t0

    t0 = time.time(); step(65, "Pre-computing YTD rolling forecast…")
    ytd_rolling_forecast(today_iso)
    timings["ytd"] = time.time() - t0

    t0 = time.time(); step(80, "Pre-computing full-year 2026 forecast…")
    year_forecast(today.year)
    timings["year"] = time.time() - t0

    t0 = time.time(); step(90, "Pre-computing Ramadan view…")
    ramadan_2026_forecast()
    timings["ramadan"] = time.time() - t0

    # 30-day accuracy window
    t0 = time.time(); step(96, "Pre-computing 30-day accuracy window…")
    rolling_window_forecast(
        (today - pd.Timedelta(days=21)).strftime("%Y-%m-%d"),
        today_iso,
    )
    timings["accuracy_30d"] = time.time() - t0

    step(100, "Ready")
    return timings
