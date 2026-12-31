"""Turns the models into forecasts.

Each day starts from the model, then three small steps are applied: Ramadan
(cold start and the moves between stages), Laylat al-Qadr, and Eid al-Adha.
A forecast day becomes the "yesterday" of the next one.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from xgboost import XGBRegressor

from . import config
from .features import (
    adahi_day,
    days_into_ramadan,
    days_post_ramadan,
    days_to_eid_adha,
    features_for_next_day,
    get_days_since_migration,
    get_is_migration_ramp,
    in_range,
    pre_adahi_day,
    ramadan_stage,
)
from .model import ModelBundle, get_models

Z95 = 1.96


# ---------------------------------------------------------------------------
# Season steps. Each returns (multiplier, note).
# ---------------------------------------------------------------------------
def get_layla_boost(ram_day: int, r_flag: int) -> tuple[float, str]:
    """A night starts at Maghrib of the day before, so its donations fall on two days."""
    if not r_flag or ram_day <= 0:
        return 1.0, ""
    extra, notes = 0.0, []
    for night, chance in config.LAYLA_NIGHTS_2026.items():
        if ram_day == night - 1:
            extra += chance * (config.LAYLA_SPIKE_MULT - 1) * config.LAYLA_EVE_SHARE
            notes.append(f"eve-of-{night} ({chance:.0%})")
        elif ram_day == night:
            extra += chance * (config.LAYLA_SPIKE_MULT - 1) * config.LAYLA_MORN_SHARE
            notes.append(f"morn-of-{night} ({chance:.0%})")
    return 1.0 + extra, f"layla {1.0 + extra:.2f}x [{', '.join(notes)}]" if notes else ""


def _already_rising(lag1_log: float, lag7_log: float) -> bool:
    """True when recent days are already up, so the model has seen the season coming."""
    return bool(lag1_log and lag7_log and lag1_log > lag7_log + config.LAG_ELEVATED_DELTA)


def get_ramadan_boost(r_day: int, r_stg: int, r_flag: int, lag1_log: float, lag7_log: float,
                      mults: dict) -> tuple[float, str]:
    if not r_flag:
        return 1.0, ""
    s1, s2, s3 = (mults.get(k, 1.0) for k in ("s1", "s2", "s3"))

    if r_day <= config.COLD_START_DAYS:  # the first days, before the model catches up
        fade = 1.0 - (r_day - 1) / config.COLD_START_DAYS
        if _already_rising(lag1_log, lag7_log):
            fade *= config.ELEVATED_FADE
        eff = 1.0 + ({1: s1, 2: s2, 3: s3}.get(r_stg, 1.0) - 1.0) * fade
        return float(eff), f"cold-start fade {fade:.2f} -> {eff:.2f}x"
    if r_day in (11, 12) and r_stg == 2:
        fade, ratio, name = 1.0 - (r_day - 11) / 2.0, s2 / s1 if s1 else 1.0, "S1->S2"
    elif r_day in (21, 22, 23) and r_stg == 3:
        fade, ratio, name = 1.0 - (r_day - 21) / 3.0, s3 / s2 if s2 else 1.0, "S2->S3"
    else:
        return 1.0, ""
    eff = max(1.0 + (ratio - 1.0) * fade, 1.0)
    return float(eff), f"{name} fade {fade:.2f} -> {eff:.2f}x"


def get_adahi_boost(a_day: int, pre_d: int, adahi_mults: dict, lag1_log: float = 0.0,
                    lag7_log: float = 0.0) -> tuple[float, str]:
    """Eid al-Adha week and the ten days before it."""
    if a_day == 0 and pre_d == 0:
        return 1.0, ""
    fade = config.ELEVATED_FADE if _already_rising(lag1_log, lag7_log) else 1.0
    if a_day > 0:
        target = adahi_mults.get("per_adahi_day_mult", {}).get(a_day, adahi_mults.get("adahi_avg_mult", 1.0))
        name = f"adahi day {a_day}"
    else:
        target = 1.0 + (adahi_mults.get("pre_adahi_avg_mult", 1.0) - 1.0) * pre_d / config.PRE_ADAHI_DAYS
        name = f"pre-adahi day {pre_d}"
    eff = 1.0 + (target - 1.0) * fade
    return float(eff), f"{name} ({eff:.2f}x, target {target:.2f}, fade {fade:.2f})"


# ---------------------------------------------------------------------------
# The forecast itself
# ---------------------------------------------------------------------------
def season_table(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Every calendar feature for a range of days, worked out in one go."""
    days = pd.Series(pd.date_range(start, end, freq="D"))
    post = days_post_ramadan(days)
    return pd.DataFrame({
        "date": days,
        "is_ramadan": in_range(days, config.RAMADAN_RANGES),
        "ramadan_day": days_into_ramadan(days),
        "ramadan_stage": ramadan_stage(days),
        "post_ramadan_day": post,
        "is_post_ramadan": (post > 0).astype(int),
        "is_eid_adha": in_range(days, config.EID_ADHA_RANGES),
        "days_to_eid": days_to_eid_adha(days),
        "days_since_migration": get_days_since_migration(days),
        "is_migration_ramp": get_is_migration_ramp(days),
        "adahi_day": adahi_day(days),
        "pre_adahi_day": pre_adahi_day(days),
    })


def predict_day(model: XGBRegressor, log_series: pd.Series, season: dict) -> tuple[float, dict]:
    """The plain model for one day, before any season step."""
    feats = features_for_next_day(season["date"], log_series, season)
    log_pred = float(model.predict(pd.DataFrame([feats])[config.FEATURES])[0])
    return max(float(np.expm1(log_pred)), 0.0), feats


def band(predicted: float, sigma: float) -> tuple[float, float]:
    """95% range. Worked out in log units, so it is wider above than below and never negative."""
    log_pred = np.log1p(max(predicted, 0.0))
    return max(float(np.expm1(log_pred - Z95 * sigma)), 0.0), float(np.expm1(log_pred + Z95 * sigma))


def run_forecast(start_date, end_date, daily: pd.DataFrame, bundle: ModelBundle,
                 model: XGBRegressor | None = None) -> pd.DataFrame:
    """One row per day from start_date to end_date.

    Days before start_date come from `daily`. A day inside the range that has
    really happened gets its forecast first, and then its real amount becomes
    the "yesterday" of the next day.
    """
    model = model or bundle.adaptive
    start, end = pd.Timestamp(start_date).normalize(), pd.Timestamp(end_date).normalize()
    if model is None or daily.empty or end < start:
        return pd.DataFrame()

    real = pd.Series(daily[config.TARGET_RAW].to_numpy(float), index=pd.to_datetime(daily["date"])).clip(lower=0)
    real = real[~real.index.duplicated(keep="last")].sort_index()
    log_series = np.log1p(real[real.index < start])

    rows = []
    for season in season_table(start, end).to_dict("records"):
        day = season["date"]
        predicted, feats = predict_day(model, log_series, season)
        r_flag, r_day, r_stg = season["is_ramadan"], season["ramadan_day"], season["ramadan_stage"]

        ramadan, ramadan_note = get_ramadan_boost(r_day, r_stg, r_flag, feats["lag_1"], feats["lag_7"], bundle.stage_mults)
        predicted *= ramadan

        floor_note = ""
        if r_flag and r_stg == 2 and predicted < config.S2_FLOOR_VAL:
            predicted, floor_note = config.S2_FLOOR_VAL, "S2 floor"
        elif r_flag and r_stg == 3 and predicted < config.S3_FLOOR_VAL:
            predicted, floor_note = config.S3_FLOOR_VAL, "S3 floor"

        layla, layla_note = get_layla_boost(r_day, r_flag)
        adahi, adahi_note = get_adahi_boost(season["adahi_day"], season["pre_adahi_day"], bundle.adahi_mults,
                                            feats["lag_1"], feats["lag_7"])
        predicted *= layla * adahi
        lower, upper = band(predicted, bundle.sigma_ramadan if r_flag else bundle.sigma)

        actual = float(real[day]) if day in real.index else np.nan
        log_series.loc[day] = np.log1p(predicted if np.isnan(actual) else actual)
        rows.append({
            "date": day, "predicted": float(predicted), "lower": lower, "upper": upper,
            "actual": actual, "is_ramadan": r_flag, "ramadan_day": r_day,
            "boost_note": " | ".join(n for n in (ramadan_note, floor_note, layla_note, adahi_note) if n),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# How today is going
# ---------------------------------------------------------------------------
def blended_today_estimate(so_far: float, forecast: float, now: datetime | None = None) -> dict:
    """Mixes the forecast with what already came in. The later it is, the more today counts."""
    now = now or config.cairo_now()
    is_ramadan = int(in_range(pd.Series([pd.Timestamp(now.date())]), config.RAMADAN_RANGES).iloc[0]) == 1
    hours = config.HOURLY_WEIGHTS_RAMADAN if is_ramadan else config.HOURLY_WEIGHTS_NORMAL
    # The weights do not add up to 1, so they are divided by their own sum
    share = (sum(hours[: now.hour]) + hours[now.hour] * now.minute / 60.0) / sum(hours)
    share = max(min(share, 0.99), 0.01)
    projection = so_far / share if so_far > 0 else forecast
    weight = min(share * 1.2, 0.7) if so_far > 0 else 0.0
    return {
        "hour": now.hour + now.minute / 60.0,
        "share": share,
        "projection": projection,
        "estimate": float(projection * weight + forecast * (1.0 - weight)),
    }


# ---------------------------------------------------------------------------
# Ready-made forecasts for the pages, kept for half an hour
# ---------------------------------------------------------------------------
def _forecast(start, end, *, before=None, past: bool = False) -> pd.DataFrame:
    from .data_loader import load_daily

    bundle, daily = get_models(), load_daily()
    model = (bundle.past or bundle.adaptive) if past else bundle.adaptive
    if daily.empty or model is None:
        return pd.DataFrame()
    known = daily[pd.to_datetime(daily["date"]) < (config.cairo_today() if before is None else before)]
    return run_forecast(start, end, known, bundle, model)


@st.cache_data(ttl=config.TTL_FORECAST_DAILY, show_spinner=False)
def forecast_range(start_iso: str, end_iso: str) -> pd.DataFrame:
    return _forecast(start_iso, end_iso)


@st.cache_data(ttl=config.TTL_FORECAST_DAILY, show_spinner=False)
def one_day_forecast(day_iso: str) -> pd.DataFrame:
    """One day, as it looked the evening before."""
    return _forecast(day_iso, day_iso, before=pd.Timestamp(day_iso))


@st.cache_data(ttl=config.TTL_FORECAST_DAILY, show_spinner=False)
def this_year(today_iso: str) -> pd.DataFrame:
    """1 January to 31 December, one day ahead each time while real days exist.

    Made with the model that stopped learning at the end of last year. A model
    that had already seen these days would look better than it is.
    """
    year = pd.Timestamp(today_iso).year
    return _forecast(f"{year}-01-01", f"{year}-12-31", past=True)


@st.cache_data(ttl=config.TTL_FORECAST_DAILY, show_spinner=False)
def recent_accuracy(today_iso: str, days: int = 30) -> dict | None:
    """How far off the last days were, next to simply repeating the same day a week earlier."""
    from .data_loader import load_daily

    today = pd.Timestamp(today_iso)
    checked = _forecast(today - pd.Timedelta(days=days), today - pd.Timedelta(days=1))
    if checked.empty:
        return None
    real = load_daily().set_index("date")[config.TARGET_RAW]
    checked["week_before"] = checked["date"].map(lambda d: real.get(d - pd.Timedelta(days=7), np.nan))
    checked = checked[checked["actual"] > 0].dropna(subset=["week_before"])
    if checked.empty:
        return None
    return {
        "days": len(checked),
        "miss_pct": float(((checked["predicted"] - checked["actual"]).abs() / checked["actual"]).mean() * 100),
        "naive_pct": float(((checked["week_before"] - checked["actual"]).abs() / checked["actual"]).mean() * 100),
        "in_range": int(checked["actual"].between(checked["lower"], checked["upper"]).sum()),
    }


def prewarm(progress) -> None:
    """Loads everything the pages need. `progress(percent, wording_key)` moves the bar."""
    from .data_loader import load_daily

    today = config.cairo_today()
    today_iso = today.strftime("%Y-%m-%d")
    for percent, key, job in (
        (10, "start_data", load_daily),
        (35, "start_model", get_models),
        (70, "start_forecast", lambda: (one_day_forecast(today_iso), recent_accuracy(today_iso))),
        (90, "start_year", lambda: this_year(today_iso)),
    ):
        progress(percent, key)
        job()
    progress(100, "start_ready")
