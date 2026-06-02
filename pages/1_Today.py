"""Page 1 — Today's Dashboard.

Live KPIs, intraday projection, season alerts, last-30-days chart, YTD summary.
Auto-refreshes every 30 minutes via a meta tag (cache TTLs are tuned to match).
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytz
import streamlit as st

from core import config
from core.data_loader import load_daily, today_so_far
from core.features import (
    days_into_ramadan as _ram_day,
    ramadan_stage as _ram_stage,
)
from core.forecast import (
    blended_today_estimate,
    one_day_forecast,
    ytd_rolling_forecast,
)
from core.model import get_models
from utils.charts import (
    TV,
    apply_global_theme,
    ar,
    comparison_bar,
    cumulative_actual_vs_forecast,
    fmt_egp,
    line_actual_vs_forecast,
)
from utils.i18n import apply_rtl, lang_toggle, t
from utils.styles import apply_global_styles, live_banner, section_header


# ---------------------------------------------------------------------------
# Streamlit page setup
# ---------------------------------------------------------------------------
st.set_page_config(page_title="FoodBank · Today", page_icon=":material/dashboard:", layout="wide")
apply_global_styles()
apply_rtl()
# Hard browser refresh every 30 min — aligned with TTL_FORECAST_DAILY
st.markdown('<meta http-equiv="refresh" content="1800">', unsafe_allow_html=True)


# All forecast helpers live in core.forecast — pre-warmed at app startup.


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
lang_toggle("today")
st.title(t("today_title"))


# ---------------------------------------------------------------------------
# Load data + models with staged progress (first run trains the bundle ~30-90s,
# subsequent runs hit the .pkl cache and finish in milliseconds).
# ---------------------------------------------------------------------------
with st.spinner(f"{t('loading')}…"):
    daily = load_daily()
    bundle = get_models()

if daily.empty:
    st.error(t("no_data"))
    st.caption(t("metabase_offline"))
    st.stop()

if bundle is None or bundle.adaptive is None:
    st.error(t("model_training_failed"))
    st.stop()


# ---------------------------------------------------------------------------
# Time anchors (Cairo)
# ---------------------------------------------------------------------------
cairo = pytz.timezone(config.CAIRO_TZ)
now = datetime.now(cairo)
today_ts = pd.Timestamp(now.date())
yesterday_ts = today_ts - pd.Timedelta(days=1)
year_start = pd.Timestamp(f"{today_ts.year}-01-01")


# ---------------------------------------------------------------------------
# Pull all the numbers (single section so any failure short-circuits clean)
# ---------------------------------------------------------------------------
fc_today = one_day_forecast(today_ts.strftime("%Y-%m-%d"))
fc_yest = one_day_forecast(yesterday_ts.strftime("%Y-%m-%d"))
fc_ytd = ytd_rolling_forecast(today_ts.strftime("%Y-%m-%d"))

today_pred = float(fc_today["predicted"].iloc[0]) if not fc_today.empty else 0.0
today_lower = float(fc_today["lower"].iloc[0]) if not fc_today.empty else 0.0
today_upper = float(fc_today["upper"].iloc[0]) if not fc_today.empty else 0.0

yest_pred = float(fc_yest["predicted"].iloc[0]) if not fc_yest.empty else 0.0
y_row = daily[pd.to_datetime(daily["date"]) == yesterday_ts]
yest_actual = float(y_row[config.TARGET_RAW].iloc[0]) if not y_row.empty else 0.0
yest_err_pct = ((yest_pred - yest_actual) / yest_actual * 100.0) if yest_actual else 0.0

today_actual, today_count = today_so_far()
blend = blended_today_estimate(today_actual, today_pred)

# Season context
ram_day_today = int(_ram_day(pd.Series([today_ts])).iloc[0])
ram_stage_today = int(_ram_stage(pd.Series([today_ts])).iloc[0])


# ---------------------------------------------------------------------------
# Season alert strip (only renders if active)
# ---------------------------------------------------------------------------
if ram_day_today > 0:
    st.success(f":material/nights_stay: {t('ramadan_active', n=ram_day_today)} · "
               f"{t(f'stage_{ram_stage_today}')}")
    for night, prob in config.LAYLA_NIGHTS_2026.items():
        if ram_day_today in (night - 1, night) and prob >= 0.25:
            st.warning(f":material/auto_awesome: {t('laylat_alert')} — "
                       f"night {night} (p={prob:.0%})")


# ---------------------------------------------------------------------------
# Live banner + 4 KPI cards
# ---------------------------------------------------------------------------
st.markdown(
    live_banner(
        "LIVE · CAIRO",
        sub=f"{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')} — auto-refresh every 30 min",
    ),
    unsafe_allow_html=True,
)
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    t("todays_forecast"),
    fmt_egp(today_pred),
    help=f"{t('range')}: {fmt_egp(today_lower)} – {fmt_egp(today_upper)}",
)
k2.metric(
    t("today_so_far"),
    fmt_egp(today_actual),
    help=f"{today_count:,} {t('amount').lower()}",
)
k3.metric(t("yesterday_actual"), fmt_egp(yest_actual))
k4.metric(
    t("yesterday_error"),
    f"{yest_err_pct:+.1f}%",
    delta=f"{t('predicted')}: {fmt_egp(yest_pred)}",
    delta_color="off",
)


# ---------------------------------------------------------------------------
# Progress bar + intraday blended projection
# ---------------------------------------------------------------------------
hour_pct = (blend["hour"] / 24.0) * 100.0
collected_pct = (today_actual / today_pred * 100.0) if today_pred else 0.0

st.markdown(
    f"#### {t('end_of_day_projection')}: "
    f"<span style='color:{TV['predicted']}'>**{fmt_egp(blend['blended_estimate'])}**</span>",
    unsafe_allow_html=True,
)
st.caption(t("day_progress", pct_day=int(hour_pct), pct_fc=int(collected_pct)))
st.progress(min(max(int(hour_pct), 0), 100) / 100.0)


# ---------------------------------------------------------------------------
# Last 30 days chart
# ---------------------------------------------------------------------------
st.markdown(section_header(":material/show_chart:", t("last_30_days"),
                            "actual line + today's forecast"),
            unsafe_allow_html=True)
last30_start = today_ts - pd.Timedelta(days=30)
mask30 = (pd.to_datetime(daily["date"]) >= last30_start) & (pd.to_datetime(daily["date"]) < today_ts)
actual_30d = daily.loc[mask30, ["date", config.TARGET_RAW]].rename(columns={config.TARGET_RAW: "actual"})
actual_30d["date"] = pd.to_datetime(actual_30d["date"])

fig30 = line_actual_vs_forecast(
    actual_30d, fc_today,
    title="", ylabel="EGP",
    actual_label=t("actual"), forecast_label=t("forecast"),
)
st.pyplot(fig30, width="stretch")


# ---------------------------------------------------------------------------
# Yesterday bar + YTD summary
# ---------------------------------------------------------------------------
y_col, ytd_col = st.columns(2)

with y_col:
    st.subheader(t("yesterday"))
    fig_y = comparison_bar(
        labels=[t("predicted"), t("actual")],
        values=[yest_pred, yest_actual],
        colors=[TV["predicted"], TV["actual"]],
        ylabel="EGP (M)",
        delta_pct=yest_err_pct,
    )
    st.pyplot(fig_y, width="stretch")

with ytd_col:
    st.subheader(t("ytd"))
    if fc_ytd.empty:
        st.info(t("no_data"))
    else:
        ytd_mask = (pd.to_datetime(daily["date"]) >= year_start) & (pd.to_datetime(daily["date"]) <= yesterday_ts)
        ytd_actual = float(daily.loc[ytd_mask, config.TARGET_RAW].sum())
        ytd_pred = float(fc_ytd[fc_ytd["date"] <= yesterday_ts]["predicted"].sum())
        ytd_err = ((ytd_pred - ytd_actual) / ytd_actual * 100.0) if ytd_actual else 0.0

        yc1, yc2, yc3 = st.columns(3)
        yc1.metric(t("actual"), fmt_egp(ytd_actual))
        yc2.metric(t("predicted"), fmt_egp(ytd_pred))
        yc3.metric(
            f"Δ",
            f"{ytd_err:+.1f}%",
            delta_color=("normal" if abs(ytd_err) < 10 else "inverse"),
        )

        ytd_actual_series = daily.loc[ytd_mask, ["date", config.TARGET_RAW]].copy()
        ytd_actual_series = ytd_actual_series.rename(columns={config.TARGET_RAW: "actual"})
        ytd_actual_series["date"] = pd.to_datetime(ytd_actual_series["date"])

        fig_ytd = cumulative_actual_vs_forecast(
            ytd_actual_series, fc_ytd,
            ylabel="EGP (M, cumulative)",
            actual_label=t("actual"), forecast_label=t("predicted"),
        )
        st.pyplot(fig_ytd, width="stretch")


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.divider()
fc1, fc2, fc3 = st.columns([6, 2, 2])
with fc2:
    if st.button(t("refresh"), width="stretch", key="today_refresh",
                 icon=":material/refresh:"):
        st.cache_data.clear()
        st.rerun()
with fc3:
    next_at = (now + timedelta(minutes=30)).strftime("%H:%M")
    st.caption(f":material/schedule: {t('next_refresh')} 30 min · {next_at}")
