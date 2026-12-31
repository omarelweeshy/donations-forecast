"""Donations Forecast. Run with: streamlit run Home.py

This file is the frame around every page: theme, language, menu, the sidebar,
and loading everything once. Add ?lang=en to the address to start in English.
"""

from __future__ import annotations

import logging

import streamlit as st

from core.data_loader import clear_session, is_sample, metabase_status, refresh
from core.forecast import prewarm
from utils.i18n import apply_rtl, t
from utils.styles import apply_global_styles, controls

log = logging.getLogger(__name__)


def start_state() -> None:
    for name, allowed in (("lang", ("ar", "en")), ("theme", ("dark", "light"))):
        wanted = st.query_params.get(name)
        if name not in st.session_state and wanted in allowed:
            st.session_state[name] = wanted


def sidebar() -> None:
    connected, status = metabase_status()
    with st.sidebar:
        st.markdown(f"### {t('app_title')}")
        st.caption(t("tagline_sample") if is_sample() else t("tagline_own"))
        st.markdown(f"**{t('data_source')}**")
        st.caption(t(status))
        if not connected and status.startswith("metabase_") and st.button(t("try_again"), icon=":material/sync:"):
            clear_session()
            refresh()
            st.rerun()


def load_everything() -> None:
    """Shows a progress bar on the first visit. After that the pages open at once."""
    if st.session_state.get("loaded"):
        return
    box = st.empty()
    try:
        prewarm(lambda percent, key: box.progress(percent, text=t(key)))
        st.session_state["loaded"] = True
        box.empty()
    except Exception:
        log.exception("Loading failed")
        box.warning(t("start_failed"))


start_state()
st.set_page_config(page_title=t("app_title"), page_icon=":material/insights:", layout="wide")
apply_global_styles()
apply_rtl()
page = st.navigation([
    st.Page("views/home.py", title=t("nav_home"), icon=":material/home:", default=True),
    st.Page("views/today.py", title=t("nav_today"), icon=":material/dashboard:", url_path="Today"),
    st.Page("views/assistant.py", title=t("nav_assistant"), icon=":material/forum:", url_path="Assistant"),
    st.Page("views/upload.py", title=t("nav_upload"), icon=":material/upload_file:", url_path="Upload"),
])
sidebar()
controls()
load_everything()
page.run()
