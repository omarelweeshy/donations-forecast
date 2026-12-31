"""Bring a file, check what was read, and see its forecast."""

from __future__ import annotations

import logging

import pandas as pd
import streamlit as st

from core import config
from core.ai import AIProblem, KeyProblem, suggest_columns
from core.forecast import forecast_range
from core.tables import UnreadableFile, clean, guess_columns, read_table, to_daily
from core.upload_forecast import FIRST_USABLE_DAY, MIN_USABLE_DAYS, forecast_upload, to_excel
from data.demo.generate import history as sample_history
from utils.charts import fmt_egp, importance, numbers_table, percent, plain_table, show, uploaded
from utils.i18n import t
from utils.styles import number_card

log = logging.getLogger(__name__)
MAX_BYTES = 50 * 1024 * 1024
HORIZONS = {30: "upload_days", 90: "upload_days", 180: "upload_days", 365: "upload_year"}
PROVIDERS = {"openai": "OpenAI", "anthropic": "Anthropic"}


@st.cache_data(ttl=3600, max_entries=20, show_spinner=False)
def open_file(name: str, data: bytes) -> pd.DataFrame:
    return read_table(name, data)


@st.cache_data(ttl=3600, max_entries=20, show_spinner=False)
def train(daily: pd.DataFrame, horizon: int):
    return forecast_upload(daily, horizon)


@st.cache_data(ttl=3600, show_spinner=False)
def sample_file(today_iso: str) -> bytes:
    """Two years of made-up days in the shape the page expects."""
    last = pd.Timestamp(today_iso) - pd.Timedelta(days=1)
    rows = pd.DataFrame(sample_history(last.date())[-730:], columns=["date", "amount"])
    return rows.to_csv(index=False).encode("utf-8")


def pick_file() -> tuple[str, bytes] | None:
    sample = sample_file(config.cairo_today().strftime("%Y-%m-%d"))
    file = st.file_uploader(t("upload_file"), type=["csv", "xlsx"], max_upload_size=MAX_BYTES // 1024**2, key="up_file")
    if file is not None:
        st.session_state.pop("up_sample", None)
        if file.size > MAX_BYTES:
            st.error(t("upload_too_large"))
            st.stop()
        return file.name, file.getvalue()
    with st.container(horizontal=True):
        if st.button(t("upload_sample"), icon=":material/play_arrow:", type="primary"):
            st.session_state["up_sample"] = True
        st.download_button(t("upload_template"), data=sample, file_name="donations_sample.csv", mime="text/csv",
                           icon=":material/download:")
    return ("sample.csv", sample) if st.session_state.get("up_sample") else None


def ai_helper(table: pd.DataFrame, prefix: str) -> None:
    provider, key = config.get_llm_provider()
    with st.expander(t("upload_ai"), icon=":material/auto_awesome:"):
        if not key:
            st.caption(t("upload_ai_no_key"))
            return
        st.caption(t("upload_ai_note", provider=PROVIDERS[provider]))
        words = st.text_input(t("upload_ai_describe"), placeholder=t("upload_ai_example"), max_chars=500,
                              key=f"{prefix}words")
        if st.button(t("upload_ai_run"), key=f"{prefix}ask"):
            try:
                with st.spinner(t("assistant_thinking")):
                    choice = suggest_columns(table, words, provider, key)
            except (AIProblem, KeyProblem) as e:
                log.warning("The AI could not help with a file: %s", e)
                choice = None
            st.session_state[f"{prefix}ai"] = "done" if choice else "failed"
            st.session_state[f"{prefix}choice"] = choice
            st.rerun()
        if result := st.session_state.get(f"{prefix}ai"):
            st.caption(t("upload_ai_done") if result == "done" else t("upload_ai_failed"))


def fill_in(prefix: str, choice: dict) -> None:
    """Puts the AI's choice in the fields. Only possible before the page draws them."""
    st.session_state[f"{prefix}date"] = choice["date_col"]
    st.session_state[f"{prefix}amount"] = choice["amount_col"]
    st.session_state[f"{prefix}thousands"] = choice["multiply_by"] == 1000
    if choice["day_first"] is not None:
        st.session_state[f"{prefix}order"] = "upload_day_first" if choice["day_first"] else "upload_month_first"


def read(table: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Shows which columns are used, lets the person change them, and returns one row per day."""
    st.header(t("upload_columns"))
    names = list(table.columns)
    if f"{prefix}seen" not in st.session_state:
        st.session_state[f"{prefix}seen"] = True
        st.session_state[f"{prefix}date"], st.session_state[f"{prefix}amount"] = guess_columns(table)
    if choice := st.session_state.pop(f"{prefix}choice", None):
        fill_in(prefix, choice)
    left, right = st.columns(2)
    date_col = left.selectbox(t("upload_date_col"), names, key=f"{prefix}date", index=None, format_func=str)
    amount_col = right.selectbox(t("upload_amount_col"), names, key=f"{prefix}amount", index=None, format_func=str)
    in_thousands = st.checkbox(t("upload_thousands"), key=f"{prefix}thousands")
    ai_helper(table, prefix)
    if date_col is None or amount_col is None or date_col == amount_col:
        st.info(t("upload_pick_columns"))
        st.stop()

    factor = 1000.0 if in_thousands else 1.0
    result = clean(table, date_col, amount_col, multiply_by=factor)
    if result.day_first is not None:  # every day number is 12 or less, so only the person knows
        orders = {name: t(name) for name in ("upload_day_first", "upload_month_first")}
        order = st.radio(t("upload_order"), list(orders), format_func=orders.get, horizontal=True, key=f"{prefix}order")
        result = clean(table, date_col, amount_col, day_first=order == "upload_day_first", multiply_by=factor)

    st.header(t("upload_check"))
    daily = to_daily(result.rows)
    left_out = {"upload_bad_dates": result.bad_dates, "upload_bad_amounts": result.bad_amounts,
                "upload_not_positive": result.not_positive}
    if any(left_out.values()):
        why = "، " if st.session_state.get("lang", "ar") == "ar" else ", "
        st.warning(t("upload_left_out", n=f"{sum(left_out.values()):,}",
                     why=why.join(t(name, n=f"{n:,}") for name, n in left_out.items() if n)))
    if daily.empty:
        st.info(t("upload_pick_columns"))
        st.stop()
    summary = t("upload_summary", days=f"{len(daily):,}", start=daily["date"].min().strftime("%Y-%m-%d"),
                end=daily["date"].max().strftime("%Y-%m-%d"))
    gaps = int((daily[config.TARGET_RAW] == 0).sum())
    st.caption(f"{summary} {t('upload_gaps', n=f'{gaps:,}')}" if gaps else summary)
    with st.expander(t("upload_first_rows")):
        first = daily.head(8).rename(columns={config.TARGET_RAW: "amount"})
        plain_table(numbers_table(first, {"amount": t("upload_amount_col")}))
    return daily


def forecast(daily: pd.DataFrame) -> None:
    st.header(t("forecast"))
    horizons = {days: t(name, n=days) for days, name in HORIZONS.items()}
    horizon = st.radio(t("upload_horizon"), list(horizons), format_func=horizons.get, horizontal=True, key="up_horizon")
    with st.spinner(t("upload_training")):
        result = train(daily, horizon)
    if result is None:
        st.error(t("upload_too_short", n=len(daily), need=MIN_USABLE_DAYS + FIRST_USABLE_DAY))
        st.stop()

    a, b, c = st.columns(3)
    number_card(a, t("upload_total"), fmt_egp(result.days["predicted"].sum()))
    number_card(b, t("upload_average"), fmt_egp(result.days["predicted"].mean()))
    number_card(c, t("upload_miss"), fmt_egp(result.miss))

    other = None
    if st.checkbox(t("upload_compare"), key="up_compare"):
        first, last = result.days["date"].iloc[0], result.days["date"].iloc[-1]
        other = forecast_range(first.strftime("%Y-%m-%d"), last.strftime("%Y-%m-%d"))
    recent = daily.tail(90).rename(columns={config.TARGET_RAW: "amount"})
    columns = {"predicted": t("forecast"), "lower": t("low"), "upper": t("high")}
    show(uploaded(recent, result.days, other), "upload", numbers_table(result.days, columns), alt=t("forecast"))
    if result.tested_days:
        st.caption(t("upload_tested", days=result.tested_days, miss=fmt_egp(result.miss), pct=percent(result.miss_pct),
                     naive=fmt_egp(result.naive_miss)))
    if horizon > 30:
        st.caption(t("upload_far"))
    st.download_button(t("upload_export"), data=to_excel(result.days, daily), file_name=f"forecast_{horizon}_days.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", icon=":material/download:",
                       type="primary")
    with st.expander(t("upload_importance")):
        show(importance(result.importance), "importance", alt=t("upload_importance"))


st.title(t("upload_title"))
st.caption(t("upload_intro"))
chosen = pick_file()
if chosen is None:
    st.stop()
file_name, content = chosen
try:
    table = open_file(file_name, content)
except UnreadableFile as e:
    st.error(t(str(e)))
    st.stop()
# Choices belong to one file. A new file starts clean.
forecast(read(table, f"up_{hash((file_name, content))}_"))
