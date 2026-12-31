"""Forecasting somebody's own file."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from core import config
from core.upload_forecast import FIRST_USABLE_DAY, MIN_USABLE_DAYS, forecast_upload, to_excel


def test_the_shortest_file_that_works(sample_daily):
    need = FIRST_USABLE_DAY + MIN_USABLE_DAYS
    assert forecast_upload(sample_daily.tail(need - 1).reset_index(drop=True), 30) is None
    result = forecast_upload(sample_daily.tail(need).reset_index(drop=True), 30)
    assert result.usable_days == MIN_USABLE_DAYS and result.tested_days == 14


@pytest.mark.parametrize("horizon", [30, 365])
def test_the_days_follow_the_file(sample_daily, horizon):
    result = forecast_upload(sample_daily.tail(400).reset_index(drop=True), horizon)
    assert len(result.days) == horizon and result.tested_days == 42
    assert result.days["date"].iloc[0] == sample_daily["date"].max() + pd.Timedelta(days=1)
    assert (result.days["lower"] <= result.days["predicted"]).all() and (result.days["lower"] >= 0).all()


def test_the_error_on_screen_comes_from_days_it_did_not_see():
    """Pure noise cannot be predicted. An honest test shows that, a peeking one shows almost no error."""
    rng = np.random.default_rng(7)
    days = pd.date_range("2025-06-01", periods=300)
    noise = pd.DataFrame({"date": days, config.TARGET_RAW: rng.uniform(100, 1000, len(days))})
    result = forecast_upload(noise, 30)
    assert result.miss > 150      # always saying "the average" is off by about 225
    assert result.miss_pct > 30


def test_small_amounts_and_empty_days_are_fine():
    """A small charity counts in tens of pounds, and some days bring nothing."""
    days = pd.date_range("2026-01-01", periods=200)
    amounts = np.where(np.arange(200) % 9 == 0, 0.0, 40.0 + 10 * (np.arange(200) % 7))
    result = forecast_upload(pd.DataFrame({"date": days, config.TARGET_RAW: amounts}), 30)
    assert result is not None and np.isfinite(result.miss_pct)
    assert 10 < result.days["predicted"].mean() < 120


def test_the_workbook_opens_and_has_both_sheets(sample_daily):
    daily = sample_daily.tail(150).reset_index(drop=True)
    book = pd.read_excel(BytesIO(to_excel(forecast_upload(daily, 30).days, daily)), sheet_name=None)
    assert list(book) == ["Forecast", "History"]
    assert list(book["Forecast"].columns) == ["date", "predicted", "lower", "upper"]
    assert len(book["Forecast"]) == 30 and book["History"]["amount_egp"].sum() == daily[config.TARGET_RAW].sum()
