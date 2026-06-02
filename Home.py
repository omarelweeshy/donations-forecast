"""FoodBank Donations — Streamlit entry point.

Streamlit auto-detects pages/ for multi-page navigation. This file is the
landing page and pre-warms every page-level cache so subsequent navigation
is instant. Named Home.py (instead of app.py) so the sidebar entry reads
"Home" — Streamlit derives sidebar labels from filenames.

Run with:
    streamlit run Home.py
"""

from __future__ import annotations

import streamlit as st

from core import config
from core.data_loader import metabase_status, clear_session
from core.forecast import prewarm_caches
from utils.i18n import apply_rtl, lang_toggle, t, get_lang
from utils.styles import apply_global_styles, TOKENS


def _page_setup(redirecting: bool = False) -> None:
    st.set_page_config(
        page_title="FoodBank Donations",
        page_icon=":material/insights:",
        layout="wide",
        # When we know we're about to redirect, start with the sidebar
        # collapsed so Streamlit doesn't paint the empty nav skeleton before
        # the JS redirect fires. Less visual noise during the brief flash.
        initial_sidebar_state="collapsed" if redirecting else "expanded",
    )
    if "lang" not in st.session_state:
        st.session_state["lang"] = "ar"


def _sidebar() -> None:
    from utils.styles import status_dot, TOKENS as _TK
    with st.sidebar:
        st.markdown(f"### {t('app_title')}")
        st.caption(t("app_tagline"))
        st.divider()
        st.markdown(f"**{t('language')}**")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("EN", disabled=(get_lang() == "en"),
                         width="stretch", key="sb_en"):
                st.session_state["lang"] = "en"
                st.rerun()
        with c2:
            if st.button("العربية", disabled=(get_lang() == "ar"),
                         width="stretch", key="sb_ar"):
                st.session_state["lang"] = "ar"
                st.rerun()
        st.divider()
        ok, msg = metabase_status()
        dot = status_dot(_TK["primary"] if ok else _TK["rose"], size=10)
        st.markdown(
            f"{dot} &nbsp; **{t('metabase_status')}**",
            unsafe_allow_html=True,
        )
        st.caption(msg)
        if st.button("Re-test connection", key="sb_retry_metabase",
                     icon=":material/sync:", width="stretch"):
            clear_session()
            st.rerun()


def _run_prewarm() -> dict:
    """Eagerly fill every page-level cache the first time the user lands."""
    progress_box = st.empty()
    with progress_box.container():
        bar = st.progress(0, text="Initialising — Q117 + model + forecasts")

        def _update(pct: int, label: str):
            bar.progress(pct, text=label)

        try:
            timings = prewarm_caches(progress=_update)
        except Exception as e:
            progress_box.error(
                f"Pre-warm failed: {e}. Pages will still work but may be slow on first open."
            )
            return {"error": str(e)}
    progress_box.empty()
    return timings


_QUICK_LINK_CSS_INJECTED = False


def _inject_quick_link_css() -> None:
    """One-time CSS injection for the home-page card-styled page links.

    Targets ONLY the link container and the <p> label — leaves the icon span
    alone so Streamlit's bundled Material Symbols font keeps rendering.
    """
    global _QUICK_LINK_CSS_INJECTED
    if _QUICK_LINK_CSS_INJECTED:
        return
    st.markdown(
        f"""
        <style>
          a[data-testid="stPageLink-NavLink"] {{
            background: {TOKENS['surface']};
            border: 1px solid {TOKENS['border']};
            border-radius: 14px;
            padding: 18px 22px !important;
            margin-bottom: 14px;
            transition: all 0.2s ease;
            text-decoration: none !important;
            display: flex;
            align-items: center;
            gap: 14px;
            min-height: 78px;
            height: 78px;
          }}
          a[data-testid="stPageLink-NavLink"]:hover {{
            transform: translateY(-2px);
            box-shadow: 0 10px 28px rgba(0,0,0,0.35);
            background: {TOKENS['surface_hi']};
          }}
          a[data-testid="stPageLink-NavLink"] p {{
            color: {TOKENS['text']} !important;
            font-weight: 700 !important;
            font-size: 17px !important;
            font-family: 'Inter','Noto Kufi Arabic',sans-serif !important;
            letter-spacing: -0.018em;
            margin: 0 !important;
          }}
          a[data-testid="stPageLink-NavLink"] span.material-symbols-rounded,
          a[data-testid="stPageLink-NavLink"] [data-testid="stIconMaterial"] {{
            font-size: 26px !important;
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    _QUICK_LINK_CSS_INJECTED = True


def _quick_link_card(page_path: str, icon: str, title: str, subtitle: str, accent: str) -> None:
    """Render a styled card that switches to the target page when clicked."""
    _inject_quick_link_css()
    # Per-card accent — use a narrow CSS class targeting only this specific link
    st.markdown(
        f"<style>div.quick-link-{accent[1:]} a[data-testid='stPageLink-NavLink'] {{ "
        f"border-left: 4px solid {accent} !important; }} "
        f"div.quick-link-{accent[1:]} a[data-testid='stPageLink-NavLink']:hover {{ "
        f"border-color: {accent} !important; }} "
        f"div.quick-link-{accent[1:]} a[data-testid='stPageLink-NavLink'] "
        f"span.material-symbols-rounded, "
        f"div.quick-link-{accent[1:]} a[data-testid='stPageLink-NavLink'] "
        f"[data-testid='stIconMaterial'] {{ color: {accent} !important; }}"
        f"</style>"
        f"<div class='quick-link-{accent[1:]}'>",
        unsafe_allow_html=True,
    )
    st.page_link(page_path, label=title, icon=icon)
    st.markdown(
        f"<div style='color:{TOKENS['text_muted']}; font-size:13px; "
        f"margin: -6px 0 14px 14px; line-height: 1.45;'>{subtitle}</div></div>",
        unsafe_allow_html=True,
    )


def _render_live_insights() -> None:
    """Top-of-home KPIs — pulls from already-warmed caches so this is fast."""
    try:
        import pandas as pd
        import pytz
        from datetime import datetime
        from core.data_loader import load_daily, today_so_far
        from core.forecast import one_day_forecast
        from utils.charts import fmt_egp

        cairo = pytz.timezone(config.CAIRO_TZ)
        now = datetime.now(cairo)
        today_ts = pd.Timestamp(now.date())

        daily = load_daily()
        if daily.empty:
            return
        fc_today = one_day_forecast(today_ts.strftime("%Y-%m-%d"))
        today_pred = float(fc_today["predicted"].iloc[0]) if not fc_today.empty else 0.0
        today_actual, today_count = today_so_far()
        pct_collected = (today_actual / today_pred * 100) if today_pred else 0.0

        st.markdown("##### Live insights")
        c1, c2, c3 = st.columns(3)
        c1.metric(
            ":material/track_changes: Today's donation forecast",
            fmt_egp(today_pred),
            delta=f"so far {fmt_egp(today_actual)} · {pct_collected:.0f}% of forecast",
            delta_color="off",
        )
        c2.metric(
            ":material/payments: Today so far",
            fmt_egp(today_actual),
            delta=f"{today_count:,} donations",
            delta_color="off",
        )
        c3.metric(
            ":material/event: Year-to-date",
            fmt_egp(float(daily[daily["date"].dt.year == today_ts.year]
                          ["total_donations_egp"].sum())),
            delta=f"{today_ts.year} so far",
            delta_color="off",
        )
        st.write("")  # small spacer
    except Exception as e:
        st.caption(f":material/info: Live insights unavailable: {e}")


def _render_admin_tools() -> None:
    """PIN-gated section for dangerous admin actions.

    Without ADMIN_PIN configured in .env the section hides entirely — admins
    must set a PIN before they can use these tools.
    """
    required_pin = config.get_admin_pin()
    if not required_pin:
        st.caption(
            ":material/lock: Admin tools disabled — set `ADMIN_PIN` in `.env` to enable."
        )
        return

    if not st.session_state.get("admin_pin_ok"):
        with st.expander(":material/lock: Admin tools", expanded=False):
            st.caption("Enter the admin PIN to unlock cache + model controls.")
            with st.form("admin_pin_form", clear_on_submit=True):
                pin_in = st.text_input("PIN", type="password",
                                        key="admin_pin_input")
                submitted = st.form_submit_button("Unlock",
                                                   icon=":material/key:")
            if submitted:
                if pin_in and pin_in == required_pin:
                    st.session_state["admin_pin_ok"] = True
                    st.rerun()
                else:
                    st.error("Incorrect PIN.")
        return

    # PIN unlocked for this session — show the tools
    st.markdown(":material/admin_panel_settings: **Admin tools** (PIN unlocked)")
    _tool_cols = st.columns([2, 2, 6])
    with _tool_cols[0]:
        if st.button("Clear all caches", key="clear_caches",
                      icon=":material/cleaning_services:", width="stretch",
                      help="Wipe @st.cache_data + @st.cache_resource. "
                           "Next page load will refetch everything fresh."):
            try:
                st.cache_data.clear()
                st.cache_resource.clear()
                st.success("Caches cleared. Open Today to refetch.")
            except Exception as e:
                st.error(f"Could not clear caches: {e}")
    with _tool_cols[1]:
        if st.button("Retrain models", key="retrain_models",
                      icon=":material/model_training:", width="stretch",
                      help="Wipe Streamlit's cache_resource. Next page load "
                           "will retrain the XGBoost bundle from scratch."):
            try:
                st.cache_resource.clear()
                st.success("Model cache cleared. Next page load will retrain.")
            except Exception as e:
                st.error(f"Could not clear model cache: {e}")


def main() -> None:
    # Home is public — anyone reaching the root URL sees it. Dangerous admin
    # tools (clear caches, retrain models) are PIN-gated further down.
    _page_setup(redirecting=False)
    apply_global_styles()
    apply_rtl()

    _sidebar()
    lang_toggle("home")

    st.title(t("app_title"))
    st.caption(t("app_tagline"))

    # Pre-warm caches exactly once per session
    if "prewarmed" not in st.session_state:
        timings = _run_prewarm()
        st.session_state["prewarmed"] = True
        st.session_state["prewarm_timings"] = timings

    # ---- Live insights row (high-level KPIs the CEO wants at a glance) ----
    _render_live_insights()

    # Active pages — clickable navigation cards
    cards = st.columns(3)
    is_ar = get_lang() == "ar"
    cards_data = [
        ("pages/1_Today.py", ":material/dashboard:",
         t("nav_today"),
         ("التوقع اليومي · ما تم تحصيله الآن · أهم مؤشرات اليوم."
          if is_ar else
          "Today's forecast, what's been collected so far, key daily KPIs."),
         TOKENS["primary"]),
        ("pages/3_Assistant.py", ":material/auto_awesome:",
         ("المساعد الذكي" if is_ar else "AI Assistant"),
         ("اسأل عن أي شيء يخص التبرعات. الإجابات مبنية على البيانات الحيّة."
          if is_ar else
          "Ask anything about donations. Answers grounded on live data."),
         TOKENS["amber"]),
        ("pages/4_Upload.py", ":material/upload_file:",
         ("رفع وتنبؤ" if is_ar else "Upload & Predict"),
         ("ارفع بياناتك الخاصة وشاهد التنبؤ لأي قناة جديدة."
          if is_ar else
          "Upload your own data and forecast any new channel."),
         TOKENS["positive"]),
    ]
    for col, (path, icon, title, sub, accent) in zip(cards, cards_data):
        with col:
            _quick_link_card(path, icon, title, sub, accent)

    st.divider()

    # Admin tools — PIN-gated. Clearing caches or wiping the trained models
    # has user-visible consequences (next page load takes 30-90s while the
    # bundle retrains), so we don't want a curious visitor triggering them.
    _render_admin_tools()

    # Environment status
    with st.expander("Environment status", expanded=False):
        rows = [
            ("METABASE_URL", bool(config.METABASE_URL)),
            ("METABASE_USERNAME", bool(config.METABASE_USERNAME)),
            ("METABASE_PASSWORD", bool(config.METABASE_PASSWORD)),
            ("ANTHROPIC_API_KEY (optional)", bool(config.get_anthropic_key())),
            ("ADMIN_PIN (optional)", bool(config.get_admin_pin())),
        ]
        for name, present in rows:
            icon = ":material/check_circle:" if present else ":material/cancel:"
            color = TOKENS["primary"] if present else TOKENS["rose"]
            st.markdown(
                f"<span class='msr' style='color:{color}; font-size:18px; "
                f"vertical-align:middle;'>"
                f"{'check_circle' if present else 'cancel'}</span> &nbsp; "
                f"<span style='vertical-align:middle;'>{name}</span>",
                unsafe_allow_html=True,
            )

    # Startup timings
    timings = st.session_state.get("prewarm_timings") or {}
    if timings:
        with st.expander(
            f"Startup pre-warm — {sum(timings.values()):.1f}s total",
            expanded=False,
            icon=":material/bolt:",
        ):
            from utils.styles import status_dot as _dot, TOKENS as _TK
            for step_name, secs in timings.items():
                color = _TK["primary"] if secs < 1 else _TK["amber"] if secs < 5 else _TK["rose"]
                st.markdown(
                    f"{_dot(color, size=9)} &nbsp; "
                    f"<code style='font-family:JetBrains Mono,monospace;'>"
                    f"{step_name:<22}</code> &nbsp; <strong>{secs:>6.2f}s</strong>",
                    unsafe_allow_html=True,
                )



if __name__ == "__main__":
    main()
