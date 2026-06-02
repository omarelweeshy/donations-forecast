"""Feature engineering — direct port of notebook Cell 5 + Adahi additions.

Adds to the notebook's logic:
    adahi_day      : 1-5 within an Adahi week, else 0
    pre_adahi_day  : 1-N within the 10-day pre-Adahi ramp, else 0
    is_pre_adahi   : 0/1 flag

These extra features are NOT in `FEATURES` (the trained model would need
retraining to consume them). They are used by page 3 and the Adahi multiplier
in core/forecast.py instead.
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


def days_into_ramadan(date_series: pd.Series, ranges: list[tuple[str, str]] = None) -> pd.Series:
    ranges = ranges or config.RAMADAN_RANGES
    d = _as_dt(date_series)
    out = pd.Series(0, index=d.index, dtype=int)
    for s, e in ranges:
        ts = pd.Timestamp(s)
        mask = d.between(ts, pd.Timestamp(e))
        out.loc[mask] = (d.loc[mask] - ts).dt.days + 1
    return out


def ramadan_stage(date_series: pd.Series, ranges: list[tuple[str, str]] = None) -> pd.Series:
    rd = days_into_ramadan(date_series, ranges)
    stage = pd.Series(0, index=rd.index, dtype=int)
    stage.loc[(rd >= 1) & (rd <= 10)] = 1
    stage.loc[(rd >= 11) & (rd <= 20)] = 2
    stage.loc[(rd >= 21) & (rd <= 30)] = 3
    return stage


def days_post_ramadan(date_series: pd.Series, ranges: list[tuple[str, str]] = None) -> pd.Series:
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


def days_to_eid_adha(date_series: pd.Series, ranges: list[tuple[str, str]] = None) -> pd.Series:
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


def adahi_day(date_series: pd.Series, ranges: list[tuple[str, str]] = None) -> pd.Series:
    """Day-of-Adahi (1-5) if inside the Adahi week, else 0."""
    ranges = ranges or config.EID_ADHA_RANGES
    d = _as_dt(date_series)
    out = pd.Series(0, index=d.index, dtype=int)
    for s, e in ranges:
        start = pd.Timestamp(s)
        mask = d.between(start, pd.Timestamp(e))
        out.loc[mask] = (d.loc[mask] - start).dt.days + 1
    return out


def pre_adahi_day(date_series: pd.Series, ranges: list[tuple[str, str]] = None, ramp_days: int = None) -> pd.Series:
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
    out["day_of_week"] = out["date"].dt.dayofweek
    out["day_of_month"] = out["date"].dt.day
    out["month"] = out["date"].dt.month
    out["week_of_year"] = out["date"].dt.isocalendar().week.astype(int)
    out["is_weekend"] = out["date"].dt.dayofweek.isin([4, 5]).astype(int)

    # Ramadan
    out["is_ramadan"] = in_range(out["date"], config.RAMADAN_RANGES)
    out["ramadan_day"] = days_into_ramadan(out["date"])
    out["ramadan_stage"] = ramadan_stage(out["date"])
    out["post_ramadan_day"] = days_post_ramadan(out["date"])
    out["is_post_ramadan"] = (out["post_ramadan_day"] > 0).astype(int)

    # Adahi (used for both the existing feature and the new page 3)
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


def build_features_for_date(
    pred_date: pd.Timestamp,
    completed_log_series: pd.Series,
    *,
    skip_season_flags: bool = False,
) -> dict:
    """Build the FEATURES dict for a single future date.

    completed_log_series: indexed by date, values = log1p(donations) for all days
    that have already happened (real actuals + previously-forecast values fed
    back in by the forecast loop).

    skip_season_flags: when True, leave season-dependent flags as 0 — the
    caller is expected to override them with vectorised pre-computations.
    Used by run_forecast in core/forecast.py to avoid per-day pandas Series
    construction inside a 365-day loop (~30s saved on a year forecast).
    """
    pred_date = pd.Timestamp(pred_date)
    s = completed_log_series  # caller is responsible for sorting

    def lag(n: int) -> float:
        target = pred_date - pd.Timedelta(days=n)
        if target in s.index:
            return float(s.loc[target])
        # fall through: use most recent value before target
        prev = s[s.index < pred_date]
        return float(prev.iloc[-n]) if len(prev) >= n else float(s.iloc[-1]) if len(s) else 0.0

    lag_1 = lag(1)
    lag_7 = lag(7)
    lag_14 = lag(14)
    lag_30 = lag(30)

    # Pre-slice once, reuse for both windows (saves one O(N) op per day)
    prior = s[s.index < pred_date]
    last7 = prior.tail(7)
    last30 = prior.tail(30)
    r7 = float(last7.mean()) if len(last7) else 0.0
    r30 = float(last30.mean()) if len(last30) else r7
    r7_std = float(last7.std(ddof=1)) if len(last7) > 1 else 0.0

    lag_median_recent = float(np.median([lag_1, lag_7, lag_14]))
    lag1_v7 = lag_1 / (r7 + config.EPS)
    lag1_v30 = lag_1 / (r30 + config.EPS)
    lag7_v30 = lag_7 / (r30 + config.EPS)

    feats = {
        "day_of_week": int(pred_date.dayofweek),
        "day_of_month": int(pred_date.day),
        "month": int(pred_date.month),
        "week_of_year": int(pred_date.isocalendar().week),
        "is_weekend": int(pred_date.dayofweek in (4, 5)),
        "lag_1": lag_1, "lag_7": lag_7, "lag_14": lag_14, "lag_30": lag_30,
        "lag_median_recent": lag_median_recent,
        "lag1_vs_7d_mean": lag1_v7,
        "lag1_vs_30d_mean": lag1_v30,
        "lag7_vs_30d_mean": lag7_v30,
        "rolling_7d_mean": r7,
        "rolling_30d_mean": r30,
        "rolling_7d_std": r7_std,
    }
    if skip_season_flags:
        # Caller will populate these — leave as 0 placeholders so the dict
        # has the full feature set.
        feats.update({
            "is_ramadan": 0, "ramadan_day": 0, "ramadan_stage": 0,
            "post_ramadan_day": 0, "is_post_ramadan": 0,
            "is_eid_adha": 0, "days_to_eid": 0,
            "days_since_migration": 0, "is_migration_ramp": 0,
        })
    else:
        dser = pd.Series([pred_date])
        feats.update({
            "is_ramadan": int(in_range(dser, config.RAMADAN_RANGES).iloc[0]),
            "ramadan_day": int(days_into_ramadan(dser).iloc[0]),
            "ramadan_stage": int(ramadan_stage(dser).iloc[0]),
            "post_ramadan_day": int(days_post_ramadan(dser).iloc[0]),
            "is_post_ramadan": int((days_post_ramadan(dser).iloc[0] > 0)),
            "is_eid_adha": int(in_range(dser, config.EID_ADHA_RANGES).iloc[0]),
            "days_to_eid": int(days_to_eid_adha(dser).iloc[0]),
            "days_since_migration": int(get_days_since_migration(dser).iloc[0]),
            "is_migration_ramp": int(get_is_migration_ramp(dser).iloc[0]),
        })
    return feats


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
