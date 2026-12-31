"""The first page: three numbers and a card for each other page."""

from __future__ import annotations

import hmac
import time

import streamlit as st

from core import config
from core.data_loader import is_sample, load_daily, refresh, today_so_far
from core.forecast import one_day_forecast
from core.model import clear_model_cache
from utils.charts import fmt_egp, percent
from utils.i18n import t
from utils.styles import number_card


def numbers() -> None:
    daily, today = load_daily(), config.cairo_today()
    if daily.empty:
        st.info(t("no_data"))
        return
    forecast = one_day_forecast(today.strftime("%Y-%m-%d"))
    expected = float(forecast["predicted"].iloc[0]) if not forecast.empty else None
    live = today_so_far()
    this_year = daily[(daily["date"].dt.year == today.year) & (daily["date"] < today)][config.TARGET_RAW].sum()

    a, b, c = st.columns(3)
    share = t("collected", pct=percent(live[0] / expected * 100)) if live and expected else None
    number_card(a, t("todays_forecast"), fmt_egp(expected), share)
    number_card(b, t("today_so_far"), fmt_egp(live[0] if live else None),
                f"{live[1]:,} {t('donations')}" if live else t("no_live_feed"))
    number_card(c, t("ytd"), fmt_egp(this_year), str(today.year))


def cards() -> None:
    pages = (
        ("views/today.py", ":material/dashboard:", "today_title", "home_today"),
        ("views/assistant.py", ":material/forum:", "assistant_title", "home_assistant"),
        ("views/upload.py", ":material/upload_file:", "upload_title", "home_upload"),
    )
    for column, (path, icon, title, text) in zip(st.columns(3), pages, strict=True):
        with column, st.container(key=f"card_{title}", height="stretch"):
            st.page_link(path, label=t(title), icon=icon)
            st.caption(t(text))


def admin_tools(pin: str) -> None:
    """Only there when ADMIN_PIN is set. Both buttons make the next page slow for everyone."""
    with st.expander(t("admin_tools"), icon=":material/lock:"):
        if not st.session_state.get("admin_ok"):
            with st.form("admin_pin_form", clear_on_submit=True, border=False):
                typed = st.text_input(t("admin_pin"), type="password")
                if st.form_submit_button(t("admin_unlock")):
                    if hmac.compare_digest(typed.encode(), pin.encode()):
                        st.session_state["admin_ok"] = True
                        st.rerun()
                    time.sleep(1)  # slows down guessing
                    st.error(t("admin_wrong"))
            return
        with st.container(horizontal=True):
            reload_data = st.button(t("admin_reload"), icon=":material/sync:")
            retrain = st.button(t("admin_retrain"), icon=":material/model_training:")
        if reload_data or retrain:
            refresh()
            if retrain:
                clear_model_cache()
            st.session_state.pop("loaded", None)
            st.success(t("admin_done"))


st.title(t("app_title"))
st.caption(t("tagline_sample") if is_sample() else t("tagline_own"))
numbers()
st.space("small")
cards()
if admin_pin := config.get_admin_pin():
    st.space("small")
    admin_tools(admin_pin)
