"""Trains on an uploaded file and forecasts it.

Before the real forecast, the model has to predict the last weeks of the file
without seeing them, one day after another on its own numbers, exactly like the
real forecast. The error on screen is what it got wrong there.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import numpy as np
import pandas as pd

from . import config
from .forecast import band, predict_day, season_table
from .model import FALLBACK_SIGMA, fit, usable_days

TEST_DAYS = 14
MAX_TESTS = 3
MIN_TRAIN_DAYS = 60
MIN_USABLE_DAYS = MIN_TRAIN_DAYS + TEST_DAYS
FIRST_USABLE_DAY = 30  # the model looks 30 days back, so the first 30 only serve as history


@dataclass
class UploadForecast:
    days: pd.DataFrame           # date, predicted, lower, upper
    usable_days: int
    tested_days: int
    miss: float                  # EGP per day, on the tested days
    miss_pct: float
    naive_miss: float            # the same, for repeating the last known week
    sigma: float
    importance: pd.Series


def roll_forward(model, history: pd.Series, days: int) -> pd.Series:
    """Predicts `days` days after the last one in `history` (EGP by date)."""
    start = history.index.max() + pd.Timedelta(days=1)
    log_series = np.log1p(history.clip(lower=0)).sort_index()
    out = {}
    for season in season_table(start, start + pd.Timedelta(days=days - 1)).to_dict("records"):
        out[season["date"]], _ = predict_day(model, log_series, season)
        log_series.loc[season["date"]] = np.log1p(out[season["date"]])
    return pd.Series(out, dtype=float)


def _backtest(history: pd.Series, usable: pd.DataFrame) -> pd.DataFrame:
    """Up to three tries at predicting two weeks the model has not seen."""
    tries = []
    for n in range(1, MAX_TESTS + 1):
        cut = history.index.max() - pd.Timedelta(days=TEST_DAYS * n)
        train = usable[usable["date"] <= cut]
        if len(train) < MIN_TRAIN_DAYS:
            break
        known = history[history.index <= cut]
        predicted = roll_forward(fit(train), known, TEST_DAYS)
        week = known.tail(7).to_numpy()
        tries.append(pd.DataFrame({
            "actual": history.reindex(predicted.index).to_numpy(),
            "predicted": predicted.to_numpy(),
            "naive": np.resize(week, len(predicted)),
        }))
    result = pd.concat(tries) if tries else pd.DataFrame(columns=["actual", "predicted", "naive"], dtype=float)
    return result[result["actual"] > 0]  # a day without donations is a hole in the file, not a miss


def forecast_upload(daily: pd.DataFrame, horizon: int) -> UploadForecast | None:
    """None when there are not enough days to train and test on."""
    usable = usable_days(daily, minimum=0.01)
    if len(usable) < MIN_USABLE_DAYS:
        return None
    history = pd.Series(daily[config.TARGET_RAW].to_numpy(float), index=pd.to_datetime(daily["date"]))
    tested = _backtest(history, usable)

    sigma, miss, miss_pct, naive = FALLBACK_SIGMA, np.nan, np.nan, np.nan
    if len(tested):
        sigma = float(np.sqrt(np.mean((np.log1p(tested["actual"]) - np.log1p(tested["predicted"])) ** 2)))
        off = (tested["predicted"] - tested["actual"]).abs()
        miss, miss_pct = float(off.mean()), float((off / tested["actual"]).mean() * 100)
        naive = float((tested["naive"] - tested["actual"]).abs().mean())

    model = fit(usable)  # now with every day
    predicted = roll_forward(model, history, horizon)
    ranges = [band(p, sigma) for p in predicted]
    return UploadForecast(
        days=pd.DataFrame({
            "date": predicted.index, "predicted": predicted.to_numpy(),
            "lower": [low for low, _ in ranges], "upper": [high for _, high in ranges],
        }),
        usable_days=len(usable),
        tested_days=len(tested),
        miss=miss,
        miss_pct=miss_pct,
        naive_miss=naive,
        sigma=sigma,
        importance=pd.Series(model.feature_importances_, index=config.FEATURES).sort_values(ascending=False),
    )


def to_excel(forecast: pd.DataFrame, history: pd.DataFrame) -> bytes:
    """A workbook with the forecast on one sheet and the days it learned from on the other."""
    out = BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl", datetime_format="yyyy-mm-dd") as book:
        whole = {name: 0 for name in ("predicted", "lower", "upper")}
        forecast.round(whole).to_excel(book, sheet_name="Forecast", index=False)
        history.rename(columns={config.TARGET_RAW: "amount_egp"}).to_excel(book, sheet_name="History", index=False)
        for sheet in book.sheets.values():
            sheet.freeze_panes = "A2"
            for column in sheet.columns:
                sheet.column_dimensions[column[0].column_letter].width = 14
    return out.getvalue()
