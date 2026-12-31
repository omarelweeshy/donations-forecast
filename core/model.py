"""Trains the two XGBoost models and keeps them for the day.

* `adaptive` makes the forecasts. It learns from everything up to a month ago
  and uses the last 30 days to decide when to stop.
* `past` stops at the end of last year. It is only used to show how well this
  year would have been predicted, so it must never see this year.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import streamlit as st
import xgboost
from xgboost import XGBRegressor

from . import config
from .features import compute_adahi_multipliers, compute_all_features, compute_stage_multipliers

log = logging.getLogger(__name__)

CHECK_DAYS = 30          # the days that decide when training stops
MIN_CHECK_DAYS = 10
MIN_TRAIN_DAYS = 30
FALLBACK_SIGMA = 0.25    # used when there are too few days to measure


@dataclass
class ModelBundle:
    adaptive: XGBRegressor | None = None
    past: XGBRegressor | None = None
    sigma: float = FALLBACK_SIGMA            # usual miss, in log units
    sigma_ramadan: float = FALLBACK_SIGMA
    stage_mults: dict = field(default_factory=dict)
    adahi_mults: dict = field(default_factory=dict)
    trained_on: str = ""                     # the day in Cairo
    made_with: str = ""                      # a saved model from another version is trained again


def _version() -> str:
    return f"3 xgboost {xgboost.__version__} {','.join(config.FEATURES)}"


def fit(train: pd.DataFrame, check: pd.DataFrame | None = None) -> XGBRegressor:
    params = dict(config.XGB_PARAMS)
    watch = {}
    if check is not None and len(check) >= MIN_CHECK_DAYS:
        params["early_stopping_rounds"] = 50
        watch["eval_set"] = [(check[config.FEATURES], check[config.TARGET_LOG])]
    model = XGBRegressor(**params)
    model.fit(train[config.FEATURES], train[config.TARGET_LOG], verbose=False, **watch)
    return model


def usual_miss(model: XGBRegressor, days: pd.DataFrame) -> float:
    """Root mean square miss in log units. 0.2 means about 20% off."""
    miss = days[config.TARGET_LOG].to_numpy() - model.predict(days[config.FEATURES])
    return float(np.sqrt(np.mean(miss**2)))


def _fit_up_to(days: pd.DataFrame, last_day: pd.Timestamp) -> tuple[XGBRegressor | None, pd.DataFrame]:
    """A model that knows nothing after `last_day`, and the days it was checked on."""
    known = days[days["date"] <= last_day]
    first_check_day = last_day - pd.Timedelta(days=CHECK_DAYS - 1)
    train, check = known[known["date"] < first_check_day], known[known["date"] >= first_check_day]
    if len(train) < MIN_TRAIN_DAYS:
        train, check = known, known.tail(0)
    if len(train) < MIN_TRAIN_DAYS:
        return None, check
    return fit(train, check), check


def usable_days(daily: pd.DataFrame, minimum: float = config.GAP_THRESHOLD) -> pd.DataFrame:
    """Days with every feature filled in. Tiny totals are outages, not donors."""
    days = compute_all_features(daily)
    return days[days[config.TARGET_RAW] >= minimum].dropna(subset=config.FEATURES).reset_index(drop=True)


def train_models(daily: pd.DataFrame, today: pd.Timestamp | None = None) -> ModelBundle:
    today = today if today is not None else config.cairo_today()
    days = usable_days(daily)
    adaptive, check = _fit_up_to(days, today - pd.Timedelta(days=1))
    if adaptive is None:
        return ModelBundle()
    past, _ = _fit_up_to(days, pd.Timestamp(f"{today.year - 1}-12-31"))

    normal = check[check["is_ramadan"] == 0]
    sigma = usual_miss(adaptive, normal) if len(normal) >= MIN_CHECK_DAYS else FALLBACK_SIGMA
    this_ramadan = days[(days["is_ramadan"] == 1) & (days["date"].dt.year == today.year)]
    enough = past is not None and len(this_ramadan) >= MIN_CHECK_DAYS
    sigma_ramadan = usual_miss(past, this_ramadan) if enough else sigma * 1.5

    return ModelBundle(
        adaptive=adaptive,
        past=past,
        sigma=sigma,
        sigma_ramadan=max(sigma_ramadan, sigma),
        stage_mults=compute_stage_multipliers(days),
        adahi_mults=compute_adahi_multipliers(days),
        trained_on=today.strftime("%Y-%m-%d"),
        made_with=_version(),
    )


# ---------------------------------------------------------------------------
# Kept for the day: in memory, and on disk so a restart is quick
# ---------------------------------------------------------------------------
def _load(day: str) -> ModelBundle | None:
    if not config.MODEL_CACHE_PATH.exists():
        return None
    try:
        with open(config.MODEL_CACHE_PATH, "rb") as f:
            saved = pickle.load(f)  # noqa: S301  (only _save below ever writes this file)
        return saved if (saved.trained_on, saved.made_with) == (day, _version()) else None
    except Exception as e:
        log.info("The saved model is not usable, training again: %s", e)
        return None


def _save(bundle: ModelBundle) -> None:
    try:
        with open(config.MODEL_CACHE_PATH, "wb") as f:
            pickle.dump(bundle, f)
    except OSError as e:
        log.warning("Could not save the model: %s", e)


@st.cache_resource(show_spinner=False, max_entries=2)
def _models_for(day: str) -> ModelBundle:
    from .data_loader import load_daily

    saved = _load(day)
    if saved is not None:
        return saved
    daily = load_daily()
    bundle = train_models(daily) if not daily.empty else ModelBundle()
    if bundle.adaptive is not None:
        _save(bundle)
    return bundle


def get_models() -> ModelBundle:
    """Today's models. The first call each day trains them again."""
    return _models_for(config.cairo_today().strftime("%Y-%m-%d"))


def clear_model_cache() -> None:
    """Forget the models, in memory and on disk, so the next page trains them again."""
    config.MODEL_CACHE_PATH.unlink(missing_ok=True)
    _models_for.clear()
