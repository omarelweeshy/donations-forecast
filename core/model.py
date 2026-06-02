"""Model training: historical (Cell 12) + adaptive (Cell 14) XGBoost models.

Both share the same hyperparameters and feature list. The historical model
uses TRAIN_END as the wall; the adaptive model trains on all data up to
yesterday with a 30-day validation tail.

Trained artefacts are pickled to data/cache/models.pkl so warm starts are
near-instant. Page 11's 'Force retrain' button deletes the pickle.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from xgboost import XGBRegressor

from . import config
from .features import compute_all_features, compute_stage_multipliers, compute_adahi_multipliers


@dataclass
class ModelBundle:
    historical: Any = None
    adaptive: Any = None
    error_std: float = 0.0
    error_std_ramadan: float = 0.0
    stage_mults: dict = field(default_factory=dict)
    adahi_mults: dict = field(default_factory=dict)
    mae: float = 0.0
    mape: float = 0.0
    naive_mape: float = 0.0
    trained_at: str = ""
    features: list = field(default_factory=list)


def _filter_clean(daily: pd.DataFrame) -> pd.DataFrame:
    return daily[daily[config.TARGET_RAW] >= config.GAP_THRESHOLD].copy()


def _fit_xgb(X_train, y_train, X_val=None, y_val=None) -> XGBRegressor:
    params = dict(config.XGB_PARAMS)
    if X_val is not None and len(X_val) >= 10:
        m = XGBRegressor(early_stopping_rounds=50, **params)
        m.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    else:
        m = XGBRegressor(**params)
        m.fit(X_train, y_train, verbose=False)
    return m


def _compute_error_stds(model, train_df: pd.DataFrame, test_df: pd.DataFrame, daily_full: pd.DataFrame, mults: dict) -> tuple[float, float]:
    if test_df.empty:
        return 0.0, 0.0
    test_preds = np.maximum(np.expm1(model.predict(test_df[config.FEATURES])), 0)
    raw_error_std = float(np.abs(test_preds - test_df[config.TARGET_RAW].values).std())

    # Scale error to current donation level
    non_ram_recent = daily_full[
        (daily_full["is_ramadan"] == 0)
        & (daily_full[config.TARGET_RAW] >= config.GAP_THRESHOLD)
        & (daily_full["date"] >= daily_full["date"].max() - pd.Timedelta(days=120))
    ].tail(60)
    if len(non_ram_recent) >= 20:
        current_level = non_ram_recent[config.TARGET_RAW].mean()
    else:
        current_level = daily_full[
            daily_full["date"] >= daily_full["date"].max() - pd.Timedelta(days=30)
        ][config.TARGET_RAW].mean() or 1.0

    test_level = train_df[config.TARGET_RAW].tail(30).mean() or current_level or 1.0
    scale_ratio = max(current_level / test_level, 1.0)
    error_std = raw_error_std * scale_ratio

    test_ram = test_df[test_df["is_ramadan"] == 1]
    if len(test_ram) >= 5:
        ram_preds = np.maximum(np.expm1(model.predict(test_ram[config.FEATURES])), 0)
        error_std_ramadan = float(np.abs(ram_preds - test_ram[config.TARGET_RAW].values).std()) * scale_ratio
    else:
        worst_stage = max(mults.get("s1", 1.0), mults.get("s2", 1.0), mults.get("s3", 1.0))
        error_std_ramadan = error_std * worst_stage * 0.5

    return float(error_std), float(error_std_ramadan)


def train_models(daily: pd.DataFrame, force: bool = False) -> ModelBundle:
    """Train both models from the daily frame. Returns a ModelBundle.

    daily: schema [date, total_donations_egp, donations_count]
    force: ignore the cached pickle and retrain from scratch
    """
    daily_feat_full = compute_all_features(daily)
    daily_clean_full = _filter_clean(daily_feat_full).dropna(subset=config.FEATURES).reset_index(drop=True)
    if daily_clean_full.empty:
        return ModelBundle()

    # ----- Historical -----
    train_end_ts = pd.Timestamp(config.TRAIN_END)
    train_start_ts = (
        pd.Timestamp(config.TRAIN_START) if config.TRAIN_START else daily_clean_full["date"].min()
    )
    train = daily_clean_full[daily_clean_full["date"].between(train_start_ts, train_end_ts)]
    test = daily_clean_full[daily_clean_full["date"] > train_end_ts]
    has_test = len(test) >= 10

    historical = _fit_xgb(
        train[config.FEATURES],
        train[config.TARGET_LOG],
        test[config.FEATURES] if has_test else None,
        test[config.TARGET_LOG] if has_test else None,
    )

    stage_mults = compute_stage_multipliers(daily_clean_full)
    adahi_mults = compute_adahi_multipliers(daily_clean_full)
    error_std, error_std_ramadan = _compute_error_stds(historical, train, test, daily_clean_full, stage_mults)

    # Accuracy metrics on non-spike / non-gap test days
    mae = mape = naive_mape = 0.0
    if has_test:
        test_preds = np.maximum(np.expm1(historical.predict(test[config.FEATURES])), 0)
        mae = float(mean_absolute_error(test[config.TARGET_RAW], test_preds))
        test_normal = test[
            (test[config.TARGET_RAW] >= config.GAP_THRESHOLD)
            & (test[config.TARGET_RAW] <= config.SPIKE_THRESHOLD)
        ]
        if len(test_normal):
            normal_preds = np.maximum(np.expm1(historical.predict(test_normal[config.FEATURES])), 0)
            mape = float(mean_absolute_percentage_error(test_normal[config.TARGET_RAW], normal_preds) * 100)
            naive = test_normal[config.TARGET_RAW].shift(1).bfill().values
            naive_mape = float(mean_absolute_percentage_error(test_normal[config.TARGET_RAW], naive) * 100)

    # ----- Adaptive -----
    yesterday_ts = pd.Timestamp(date.today()) - pd.Timedelta(days=1)
    adap_train = daily_clean_full[daily_clean_full["date"] <= yesterday_ts]
    val_start = yesterday_ts - pd.Timedelta(days=29)
    val = adap_train[adap_train["date"] >= val_start]
    tr = adap_train[adap_train["date"] < val_start]
    if len(tr) < 30:
        # Not enough history -> use full train
        tr, val = adap_train, adap_train.tail(0)
    adaptive = _fit_xgb(
        tr[config.FEATURES],
        tr[config.TARGET_LOG],
        val[config.FEATURES] if len(val) else None,
        val[config.TARGET_LOG] if len(val) else None,
    )

    bundle = ModelBundle(
        historical=historical,
        adaptive=adaptive,
        error_std=error_std,
        error_std_ramadan=error_std_ramadan,
        stage_mults=stage_mults,
        adahi_mults=adahi_mults,
        mae=mae,
        mape=mape,
        naive_mape=naive_mape,
        trained_at=pd.Timestamp.now().isoformat(timespec="seconds"),
        features=config.FEATURES,
    )
    _save_bundle(bundle)
    return bundle


# ---------------------------------------------------------------------------
# Pickle persistence
# ---------------------------------------------------------------------------
def _save_bundle(b: ModelBundle) -> None:
    try:
        config.MODEL_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(config.MODEL_CACHE_PATH, "wb") as f:
            pickle.dump(b, f)
    except Exception:
        pass


def _load_bundle() -> ModelBundle | None:
    if not config.MODEL_CACHE_PATH.exists():
        return None
    try:
        with open(config.MODEL_CACHE_PATH, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def get_models(force: bool = False) -> ModelBundle:
    """Public entrypoint. Loads from .pkl if fresh, otherwise trains.

    @st.cache_resource is used because XGBoost models are not picklable
    by st.cache_data's hasher (and we don't want to re-pickle on every call).
    """
    from .data_loader import load_daily

    if not force:
        cached = _load_bundle()
        if cached is not None and cached.historical is not None:
            return cached

    daily = load_daily()
    if daily.empty:
        return ModelBundle()
    with st.spinner("Training forecast models — this happens once per day…"):
        return train_models(daily, force=force)


def clear_model_cache() -> None:
    """Delete the pickle and reset the cache_resource — page 11 retrain button."""
    try:
        if config.MODEL_CACHE_PATH.exists():
            config.MODEL_CACHE_PATH.unlink()
    except Exception:
        pass
    try:
        get_models.clear()
    except Exception:
        pass
