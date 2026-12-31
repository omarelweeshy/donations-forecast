"""Builds what the model looks at: the calendar, past days and averages.

`config.FEATURES` lists the columns the model uses. `adahi_day` and
`pre_adahi_day` are extra. They only feed the Eid al-Adha step in forecast.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _as_dt(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s)


def in_range(date_series: pd.Series, ranges: list[tuple[str, str]]) -> pd.Series:
    """Binary flag: 1 if date falls inside any (inclusive) range."""
    d = _as_dt(date_series)
    out = pd.Series(0, index=d.index, dtype=int)
    for s, e in ranges:
        out = out | d.between(pd.Timestamp(s), pd.Timestamp(e)).astype(int)
    return out


def days_into_ramadan(date_series: pd.Series, ranges: list[tuple[str, str]] | None = None) -> pd.Series:
    ranges = ranges or config.RAMADAN_RANGES
    d = _as_dt(date_series)
    out = pd.Series(0, index=d.index, dtype=int)
    for s, e in ranges:
        ts = pd.Timestamp(s)
        mask = d.between(ts, pd.Timestamp(e))
        out.loc[mask] = (d.loc[mask] - ts).dt.days + 1
    return out


def ramadan_stage(date_series: pd.Series, ranges: list[tuple[str, str]] | None = None) -> pd.Series:
    rd = days_into_ramadan(date_series, ranges)
    stage = pd.Series(0, index=rd.index, dtype=int)
    stage.loc[(rd >= 1) & (rd <= 10)] = 1
    stage.loc[(rd >= 11) & (rd <= 20)] = 2
    stage.loc[(rd >= 21) & (rd <= 30)] = 3
    return stage


def days_post_ramadan(date_series: pd.Series, ranges: list[tuple[str, str]] | None = None) -> pd.Series:
    """0 if not in the 21-day post-Ramadan window, else 1..21."""
    ranges = ranges or config.RAMADAN_RANGES
    d = _as_dt(date_series)
    out = pd.Series(0, index=d.index, dtype=int)
    for _, e in ranges:
        end = pd.Timestamp(e)
        delta = (d - end).dt.days
        mask = (delta > 0) & (delta <= 21)
        out.loc[mask] = delta.loc[mask].astype(int)
    return out


def days_to_eid_adha(date_series: pd.Series, ranges: list[tuple[str, str]] | None = None) -> pd.Series:
    """Day index inside a 10-day window starting 7 days before Adahi day 1.

    Returns 1..10 within the window, 0 elsewhere. (Original notebook semantics.)
    """
    ranges = ranges or config.EID_ADHA_RANGES
    d = _as_dt(date_series)
    out = pd.Series(0, index=d.index, dtype=int)
    for s, e in ranges:
        start = pd.Timestamp(s)
        win_start = start - pd.Timedelta(days=7)
        win_end = pd.Timestamp(e) + pd.Timedelta(days=3)
        mask = d.between(win_start, win_end)
        out.loc[mask] = (d.loc[mask] - win_start).dt.days + 1
    return out


def adahi_day(date_series: pd.Series, ranges: list[tuple[str, str]] | None = None) -> pd.Series:
    """Day-of-Adahi (1-5) if inside the Adahi week, else 0."""
    ranges = ranges or config.EID_ADHA_RANGES
    d = _as_dt(date_series)
    out = pd.Series(0, index=d.index, dtype=int)
    for s, e in ranges:
        start = pd.Timestamp(s)
        mask = d.between(start, pd.Timestamp(e))
        out.loc[mask] = (d.loc[mask] - start).dt.days + 1
    return out


def pre_adahi_day(date_series: pd.Series, ranges: list[tuple[str, str]] | None = None,
                  ramp_days: int | None = None) -> pd.Series:
    """Day-of-pre-Adahi-ramp (1..ramp_days) ending the day before Adahi day 1.

    Day 1 of the ramp = (Adahi_start - ramp_days). Day `ramp_days` = day before Adahi.
    Returns 0 outside the ramp window.
    """
    ranges = ranges or config.EID_ADHA_RANGES
    ramp_days = ramp_days or config.PRE_ADAHI_DAYS
    d = _as_dt(date_series)
    out = pd.Series(0, index=d.index, dtype=int)
    for s, _ in ranges:
        start = pd.Timestamp(s)
        ramp_start = start - pd.Timedelta(days=ramp_days)
        mask = d.between(ramp_start, start - pd.Timedelta(days=1))
        out.loc[mask] = (d.loc[mask] - ramp_start).dt.days + 1
    return out


def get_days_since_migration(date_series: pd.Series) -> pd.Series:
    d = _as_dt(date_series)
    delta = (d - config.MIGRATION_DATE_TS).dt.days
    return delta.clip(lower=0, upper=config.NEW_WEBSITE_RAMP_DAYS).astype(int)


def get_is_migration_ramp(date_series: pd.Series) -> pd.Series:
    d = _as_dt(date_series)
    delta = (d - config.MIGRATION_DATE_TS).dt.days
    return ((delta >= 0) & (delta <= config.NEW_WEBSITE_RAMP_DAYS)).astype(int)


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------
def compute_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute every feature in config.FEATURES + log target + Adahi extras.

    Input must have at least: date, total_donations_egp.
    Sorts by date and returns a new frame.
    """
    out = df.copy().sort_values("date").reset_index(drop=True)
    out["date"] = pd.to_datetime(out["date"])

    # Temporal
    out["day_of_week"] = out["date"].dt.day_of_week
    out["day_of_month"] = out["date"].dt.day
    out["month"] = out["date"].dt.month
    out["week_of_year"] = out["date"].dt.isocalendar().week.astype(int)
    out["is_weekend"] = out["date"].dt.day_of_week.isin([4, 5]).astype(int)

    # Ramadan
    out["is_ramadan"] = in_range(out["date"], config.RAMADAN_RANGES)
    out["ramadan_day"] = days_into_ramadan(out["date"])
    out["ramadan_stage"] = ramadan_stage(out["date"])
    out["post_ramadan_day"] = days_post_ramadan(out["date"])
    out["is_post_ramadan"] = (out["post_ramadan_day"] > 0).astype(int)

    # Eid al-Adha
    out["is_eid_adha"] = in_range(out["date"], config.EID_ADHA_RANGES)
    out["days_to_eid"] = days_to_eid_adha(out["date"])
    out["adahi_day"] = adahi_day(out["date"])
    out["pre_adahi_day"] = pre_adahi_day(out["date"])
    out["is_pre_adahi"] = (out["pre_adahi_day"] > 0).astype(int)

    # Log target
    out[config.TARGET_LOG] = np.log1p(out[config.TARGET_RAW].clip(lower=0))

    # Lags
    out["lag_1"] = out[config.TARGET_LOG].shift(1)
    out["lag_7"] = out[config.TARGET_LOG].shift(7)
    out["lag_14"] = out[config.TARGET_LOG].shift(14)
    out["lag_30"] = out[config.TARGET_LOG].shift(30)

    # Rolling stats (shifted by 1 to avoid lookahead)
    shifted = out[config.TARGET_LOG].shift(1)
    out["rolling_7d_mean"] = shifted.rolling(7).mean()
    out["rolling_30d_mean"] = shifted.rolling(30).mean()
    out["rolling_7d_std"] = shifted.rolling(7).std()

    # Lag ratios
    out["lag_median_recent"] = out[["lag_1", "lag_7", "lag_14"]].median(axis=1)
    out["lag1_vs_7d_mean"] = out["lag_1"] / (out["rolling_7d_mean"] + config.EPS)
    out["lag1_vs_30d_mean"] = out["lag_1"] / (out["rolling_30d_mean"] + config.EPS)
    out["lag7_vs_30d_mean"] = out["lag_7"] / (out["rolling_30d_mean"] + config.EPS)

    # Migration
    out["days_since_migration"] = get_days_since_migration(out["date"])
    out["is_migration_ramp"] = get_is_migration_ramp(out["date"])

    return out


def features_for_next_day(day: pd.Timestamp, log_series: pd.Series, season: dict) -> dict:
    """Every feature for one day that has not happened yet.

    log_series: log1p(amount) by date, sorted, for all days before `day`. Those
        can be real days or days that were just forecast.
    season: the calendar features for this day (see forecast.season_table).
    """
    prior = log_series[log_series.index < day]

    def lag(n: int) -> float:
        wanted = day - pd.Timedelta(days=n)
        if wanted in prior.index:
            return float(prior.loc[wanted])
        return float(prior.iloc[-n]) if len(prior) >= n else float(prior.iloc[-1]) if len(prior) else 0.0

    lag_1, lag_7, lag_14, lag_30 = lag(1), lag(7), lag(14), lag(30)
    last7, last30 = prior.tail(7), prior.tail(30)
    mean7 = float(last7.mean()) if len(last7) else 0.0
    mean30 = float(last30.mean()) if len(last30) else mean7
    feats = {
        "day_of_week": int(day.day_of_week),
        "day_of_month": int(day.day),
        "month": int(day.month),
        "week_of_year": int(day.isocalendar().week),
        "is_weekend": int(day.day_of_week in (4, 5)),
        "lag_1": lag_1, "lag_7": lag_7, "lag_14": lag_14, "lag_30": lag_30,
        "lag_median_recent": float(np.median([lag_1, lag_7, lag_14])),
        "lag1_vs_7d_mean": lag_1 / (mean7 + config.EPS),
        "lag1_vs_30d_mean": lag_1 / (mean30 + config.EPS),
        "lag7_vs_30d_mean": lag_7 / (mean30 + config.EPS),
        "rolling_7d_mean": mean7,
        "rolling_30d_mean": mean30,
        "rolling_7d_std": float(last7.std(ddof=1)) if len(last7) > 1 else 0.0,
    }
    return feats | {name: season[name] for name in config.FEATURES if name not in feats}


# ---------------------------------------------------------------------------
# Stage multipliers learned from history (used by forecast Ramadan boost)
# ---------------------------------------------------------------------------
def compute_stage_multipliers(daily_with_features: pd.DataFrame) -> dict[str, float]:
    """Average Ramadan-day donations / average non-Ramadan donations, per stage."""
    df = daily_with_features
    normal = df.loc[df["is_ramadan"] == 0, config.TARGET_RAW]
    normal_avg = float(normal.mean()) if len(normal) else 1.0
    if normal_avg <= 0:
        normal_avg = 1.0

    def _m(stage: int) -> float:
        x = df.loc[df["ramadan_stage"] == stage, config.TARGET_RAW]
        return float(x.mean() / normal_avg) if len(x) else 1.0

    return {"s1": _m(1), "s2": _m(2), "s3": _m(3), "normal_avg": normal_avg}


def compute_adahi_multipliers(daily_with_features: pd.DataFrame) -> dict:
    """Adahi-week and pre-Adahi-ramp multipliers vs normal-day average.

    Robust to tiny sample sizes:
      * Uses the **median** rather than mean for per-day & avg ratios so a
        single 2024 mega-spike can't pull the multiplier up.
      * Falls back to `adahi_avg_mult` for per-day values when fewer than 2
        samples exist for that day.
      * Caps every output via config.ADAHI_*_CAP and config.PRE_ADAHI_CAP
        before returning, so even a noisy median can't blow up the boost.
    """
    df = daily_with_features
    normal = df.loc[(df["is_ramadan"] == 0) & (df["is_eid_adha"] == 0)
                    & (df.get("pre_adahi_day", 0) == 0), config.TARGET_RAW]
    normal_avg = float(normal.median()) if len(normal) else 1.0
    if normal_avg <= 0:
        normal_avg = 1.0

    def _cap(v: float, ceiling: float) -> float:
        return max(min(float(v), ceiling), 0.0)

    adahi = df.loc[df["adahi_day"] > 0, config.TARGET_RAW]
    pre = df.loc[df["pre_adahi_day"] > 0, config.TARGET_RAW]

    adahi_avg = _cap(adahi.median() / normal_avg if len(adahi) else 1.0,
                     config.ADAHI_AVG_CAP)
    pre_avg = _cap(pre.median() / normal_avg if len(pre) else 1.0,
                   config.PRE_ADAHI_CAP)

    # Per-day Adahi: require ≥2 samples to trust, else fall back to capped avg
    per_day_raw = df.loc[df["adahi_day"] > 0].groupby("adahi_day")[config.TARGET_RAW]
    per_day = {}
    for d, group in per_day_raw:
        if len(group) >= 2:
            per_day[int(d)] = _cap(group.median() / normal_avg, config.ADAHI_PER_DAY_CAP)
        else:
            per_day[int(d)] = adahi_avg

    return {
        "adahi_avg_mult": adahi_avg,
        "pre_adahi_avg_mult": pre_avg,
        "per_adahi_day_mult": per_day,
        "normal_avg": normal_avg,
    }
