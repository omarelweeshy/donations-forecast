"""The forecast, its range, and the promise that it never peeks."""

from __future__ import annotations

import pickle
import re
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from core import config, forecast, model
from core.features import compute_all_features, features_for_next_day


@pytest.fixture(scope="module")
def bundle(sample_daily):
    return model.train_models(sample_daily, pd.Timestamp("2026-12-31"))


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
def test_features_are_the_same_in_training_and_in_the_forecast(sample_daily):
    """If these two ever differ, the model is asked about something it has not learned."""
    table = compute_all_features(sample_daily).set_index("date")
    amounts = np.log1p(sample_daily.set_index("date")[config.TARGET_RAW])
    for day in pd.to_datetime(["2026-01-01", "2026-02-20", "2026-03-19", "2026-05-27", "2026-08-15", "2026-12-30"]):
        season = forecast.season_table(day, day).to_dict("records")[0]
        now = features_for_next_day(day, amounts[amounts.index < day], season)
        assert set(now) == set(config.FEATURES)
        for name in config.FEATURES:
            assert now[name] == pytest.approx(table.loc[day, name], rel=1e-6, abs=1e-6), f"{name} on {day:%Y-%m-%d}"


def test_features_never_look_ahead(sample_daily):
    """Changing a day must not change its own features, or those of any day before it."""
    changed = sample_daily.copy()
    changed.loc[changed["date"] >= "2026-06-01", config.TARGET_RAW] *= 50
    before, after = (compute_all_features(d).set_index("date").loc[:"2026-06-01", config.FEATURES]
                     for d in (sample_daily, changed))
    pd.testing.assert_frame_equal(before, after)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def test_the_yearly_model_has_never_seen_this_year(sample_daily, bundle):
    changed = sample_daily.copy()
    changed.loc[changed["date"] >= "2026-01-01", config.TARGET_RAW] *= 3
    other = model.train_models(changed, pd.Timestamp("2026-12-31"))
    row = compute_all_features(sample_daily)[config.FEATURES].tail(5)
    assert np.array_equal(bundle.past.predict(row), other.past.predict(row))
    assert not np.array_equal(bundle.adaptive.predict(row), other.adaptive.predict(row))


def test_a_new_day_trains_again_and_a_restart_does_not(at, monkeypatch):
    at("2026-12-31 09:00")
    first = model.get_models()
    assert first.trained_on == "2026-12-31"
    runs = []
    train = model.train_models
    monkeypatch.setattr(model, "train_models", lambda daily: runs.append(1) or train(daily))

    at("2026-12-31 18:00")      # a restart on the same day reads the saved model
    assert model.get_models().trained_on == "2026-12-31" and not runs
    at("2027-01-01 09:00")
    assert model.get_models().trained_on == "2027-01-01" and len(runs) == 1
    model.clear_model_cache()   # the "Train again" button
    model.get_models()
    assert len(runs) == 2


def test_a_model_from_another_version_is_not_used(at, monkeypatch):
    at("2026-12-31 09:00")
    old = model.ModelBundle(trained_on="2026-12-31", made_with="something else")
    config.MODEL_CACHE_PATH.write_bytes(pickle.dumps(old))
    assert model._load("2026-12-31") is None
    config.MODEL_CACHE_PATH.write_bytes(b"broken")
    assert model._load("2026-12-31") is None


def test_too_few_days_give_no_model(sample_daily):
    assert model.train_models(sample_daily.tail(45), pd.Timestamp("2026-12-31")).adaptive is None
    assert forecast.run_forecast("2026-12-31", "2026-12-31", sample_daily.tail(45), model.ModelBundle()).empty


# ---------------------------------------------------------------------------
# Forecasts
# ---------------------------------------------------------------------------
def test_a_forecast_never_uses_the_day_it_is_about(sample_daily, bundle):
    day = pd.Timestamp("2026-11-20")
    changed = sample_daily.copy()
    changed.loc[changed["date"] == day, config.TARGET_RAW] *= 10
    a, b = (forecast.run_forecast(day, day, d, bundle)["predicted"].iloc[0] for d in (sample_daily, changed))
    assert a == b
    # The day after may use it, that is what "yesterday" means
    a, b = (forecast.run_forecast(day, day + pd.Timedelta(days=1), d, bundle)["predicted"].iloc[1]
            for d in (sample_daily, changed))
    assert a != b


def test_the_95_percent_range_holds_on_days_the_model_has_not_seen(sample_daily, bundle):
    year = forecast.run_forecast("2026-01-01", "2026-12-30", sample_daily, bundle, bundle.past)
    held = year["actual"].between(year["lower"], year["upper"]).mean()
    assert 0.90 <= held <= 0.995
    assert (year["lower"] >= 0).all() and (year["lower"] < year["predicted"]).all()
    assert (year["upper"] > year["predicted"]).all()


def test_the_accuracy_in_the_readme(sample_daily, bundle):
    year = forecast.run_forecast("2026-01-01", "2026-12-30", sample_daily, bundle, bundle.past)
    week_before = sample_daily.set_index("date")[config.TARGET_RAW].shift(7).reindex(year["date"]).to_numpy()
    measured = [((guess - year["actual"]).abs() / year["actual"]).mean() * 100 for guess in (year["predicted"], week_before)]
    measured.append(year["actual"].between(year["lower"], year["upper"]).mean() * 100)
    text = (config.APP_ROOT / "README.md").read_text(encoding="utf-8")
    written = re.search(r"were off by (\d+)%.*?be off by (\d+)%\. (\d+)% of the days", text).groups()
    assert [float(n) for n in written] == pytest.approx(measured, abs=1.5)


def test_the_range_is_95_percent_wide_in_log_units():
    low, high = forecast.band(100_000, 0.2)
    assert np.log1p(high) - np.log1p(low) == pytest.approx(2 * 1.96 * 0.2)
    assert forecast.band(0, 5) == (0.0, pytest.approx(np.expm1(1.96 * 5)))


def test_long_forecasts_stay_in_a_sane_place(sample_daily, bundle):
    year = forecast.run_forecast("2027-01-01", "2027-12-31", sample_daily, bundle)
    assert len(year) == 365 and year["actual"].isna().all()
    usual = sample_daily[config.TARGET_RAW].tail(365)
    assert usual.quantile(0.02) < year["predicted"].median() < usual.quantile(0.98)
    assert year["predicted"].max() < usual.max() * 3


def test_seasons_only_touch_their_own_days():
    assert forecast.get_layla_boost(15, 1) == (1.0, "")
    assert forecast.get_layla_boost(27, 0) == (1.0, "")
    assert forecast.get_layla_boost(27, 1)[0] > 1.0
    assert forecast.get_ramadan_boost(5, 1, 0, 10, 10, {"s1": 2})[0] == 1.0
    assert forecast.get_ramadan_boost(1, 1, 1, 10, 10, {"s1": 2})[0] == 2.0
    assert forecast.get_ramadan_boost(9, 1, 1, 10, 10, {"s1": 2})[0] == 1.0
    assert forecast.get_adahi_boost(0, 0, {}) == (1.0, "")
    assert forecast.get_adahi_boost(2, 0, {"per_adahi_day_mult": {2: 3.0}})[0] == 3.0


# ---------------------------------------------------------------------------
# How today is going
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("month", [7, 3])  # a normal day and a day in Ramadan 2026
def test_the_projection_ends_at_what_really_came_in(month):
    """The hourly weights add up to less than one, which used to add up to 19% that never came."""
    night = forecast.blended_today_estimate(500_000, 500_000, datetime(2026, month, 10, 23, 59))  # noqa: DTZ001
    assert night["projection"] == pytest.approx(500_000, rel=0.02)


def test_a_day_that_goes_exactly_as_planned_keeps_its_forecast():
    for weights, month in ((config.HOURLY_WEIGHTS_NORMAL, 7), (config.HOURLY_WEIGHTS_RAMADAN, 3)):
        for hour in (6, 12, 18, 22):
            so_far = 500_000 * sum(weights[:hour]) / sum(weights)
            result = forecast.blended_today_estimate(so_far, 500_000, datetime(2026, month, 10, hour))  # noqa: DTZ001
            assert result["estimate"] == pytest.approx(500_000)


def test_nothing_yet_means_the_forecast_stands():
    assert forecast.blended_today_estimate(0, 400_000, datetime(2026, 7, 10, 3))["estimate"] == 400_000  # noqa: DTZ001


# ---------------------------------------------------------------------------
# What the pages ask for
# ---------------------------------------------------------------------------
def test_accuracy_is_measured_next_to_a_simple_rule(at):
    at("2026-12-31 09:00")
    score = forecast.recent_accuracy("2026-12-31")
    assert score["days"] == 30 and 0 <= score["in_range"] <= 30
    assert 0 < score["miss_pct"] < score["naive_pct"] < 100


@pytest.mark.parametrize("moment", ["2027-01-01 00:10", "2028-02-29 12:00", "2027-02-08 12:00"])
def test_the_turn_of_the_year_and_odd_days(at, moment):
    today = at(moment)
    iso = today.strftime("%Y-%m-%d")
    assert len(forecast.one_day_forecast(iso)) == 1
    year = forecast.this_year(iso)
    assert year["date"].iloc[0] == pd.Timestamp(f"{today.year}-01-01")
    assert len(year) == (366 if today.year == 2028 else 365)
    done = year[year["date"] < today]
    assert done["actual"].notna().all() and year[year["date"] >= today]["actual"].isna().all()


def test_loading_reports_progress(at):
    at("2026-12-31 09:00")
    steps = []
    forecast.prewarm(lambda percent, key: steps.append((percent, key)))
    assert [p for p, _ in steps] == sorted(p for p, _ in steps) and steps[-1] == (100, "start_ready")
