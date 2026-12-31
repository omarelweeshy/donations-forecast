"""How today is going, the last 30 days, and the year so far."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core import config
from core.data_loader import load_daily, refresh, today_so_far
from core.features import days_into_ramadan, ramadan_stage
from core.forecast import blended_today_estimate, forecast_range, one_day_forecast, recent_accuracy, this_year
from utils.charts import fmt_egp, numbers_table, percent, recent_days, show, year_so_far
from utils.i18n import t
from utils.styles import live_banner, number_card

ONE_DAY = pd.Timedelta(days=1)


@st.fragment(run_every=config.TTL_FORECAST_DAILY)
def keep_fresh() -> None:
    """Runs the page again every half hour. A browser reload would lose the language."""
    if st.session_state.pop("page_just_ran", False):
        return
    st.rerun()


def season(today: pd.Timestamp) -> None:
    day = int(days_into_ramadan(pd.Series([today])).iloc[0])
    if not day:
        return
    st.info(t("ramadan_active", n=day, stage=int(ramadan_stage(pd.Series([today])).iloc[0])), icon=":material/nights_stay:")
    for night, chance in config.LAYLA_NIGHTS_2026.items():
        if day in (night - 1, night) and chance >= 0.25:
            st.info(t("laylat_alert", night=night, chance=percent(chance * 100)), icon=":material/auto_awesome:")


def day_numbers(daily: pd.DataFrame, forecast: pd.DataFrame, today: pd.Timestamp) -> None:
    expected, low, high = (float(forecast[name].iloc[0]) for name in ("predicted", "lower", "upper"))
    live = today_so_far()
    before = one_day_forecast((today - ONE_DAY).strftime("%Y-%m-%d"))
    row = daily[daily["date"] == today - ONE_DAY]
    actual = float(row[config.TARGET_RAW].iloc[0]) if len(row) and row[config.TARGET_RAW].iloc[0] > 0 else None
    was = float(before["predicted"].iloc[0]) if not before.empty else None

    a, b, c, d = st.columns(4)
    number_card(a, t("todays_forecast"), fmt_egp(expected), help=t("range_between", low=fmt_egp(low), high=fmt_egp(high)))
    number_card(b, t("today_so_far"), fmt_egp(live[0] if live else None),
                f"{live[1]:,} {t('donations')}" if live else t("no_live_feed"))
    number_card(c, t("yesterday_actual"), fmt_egp(actual))
    number_card(d, t("yesterday_error"), percent((was - actual) / actual * 100, sign=True) if actual and was else "–",
                t("it_was_forecast", amount=fmt_egp(was)))
    if not live:
        return

    estimate = blended_today_estimate(live[0], expected)
    st.markdown(f'<p class="big">{t("end_of_day")}: {fmt_egp(estimate["estimate"])}</p>', unsafe_allow_html=True)
    money = live[0] / expected if expected else 0.0
    st.caption(t("day_progress", day=percent(estimate["hour"] / 24 * 100), money=percent(money * 100)))
    st.progress(min(money, 1.0))


def last_month(forecast: pd.DataFrame, today: pd.Timestamp) -> None:
    st.header(t("last_30_days"))
    past = forecast_range((today - 30 * ONE_DAY).strftime("%Y-%m-%d"), (today - ONE_DAY).strftime("%Y-%m-%d"))
    days = pd.concat([past, forecast.assign(actual=float("nan"))], ignore_index=True)
    show(recent_days(days), "last30", numbers_table(days[::-1], {"actual": t("actual"), "predicted": t("forecast")}),
         alt=t("last_30_days"))
    score = recent_accuracy(today.strftime("%Y-%m-%d"))
    if score:
        st.caption(t("accuracy", days=score["days"], miss=percent(score["miss_pct"]), naive=percent(score["naive_pct"])))


def the_year(today: pd.Timestamp) -> None:
    st.header(t("ytd"))
    year = this_year(today.strftime("%Y-%m-%d"))
    done = year[(year["date"] < today) & year["actual"].notna()] if not year.empty else year
    if done.empty:
        st.info(t("ytd_starts"))
        return
    actual, predicted = done["actual"].sum(), done["predicted"].sum()
    a, b, c = st.columns(3)
    number_card(a, t("actual"), fmt_egp(actual))
    number_card(b, t("forecast"), fmt_egp(predicted))
    number_card(c, t("ytd_difference"), percent((predicted - actual) / actual * 100, sign=True) if actual else "–")
    if len(done) > 1:
        show(year_so_far(done), "ytd", numbers_table(done[::-1], {"actual": t("actual"), "predicted": t("forecast")}),
             alt=t("ytd"))
    st.caption(t("ytd_note"))


now, today = config.cairo_now(), config.cairo_today()
st.title(t("today_title"))
daily = load_daily()
forecast = one_day_forecast(today.strftime("%Y-%m-%d"))
if daily.empty or forecast.empty:
    st.info(t("no_data") if daily.empty else t("model_not_ready"))
    st.stop()

season(today)
st.markdown(live_banner(t("cairo_time"), f"\u2066{now:%Y-%m-%d %H:%M}\u2069 · {t('updates_every')}"), unsafe_allow_html=True)
day_numbers(daily, forecast, today)
last_month(forecast, today)
the_year(today)

if st.button(t("refresh"), icon=":material/refresh:"):
    refresh()
    st.rerun()
st.session_state["page_just_ran"] = True
keep_fresh()
