"""Colours, type and the light and dark themes.

Call apply_global_styles() once per page. TOKENS always holds the colours of
the theme in use: it is one shared dict that is refilled on each run, so other
modules can import it once.
"""

from __future__ import annotations

import streamlit as st

from .i18n import t

_DARK = {
    "primary": "#D5F477",
    "primary_light": "#E4F9A6",
    "primary_glow": "rgba(213, 244, 119, 0.18)",
    "primary_fg": "#22222A",  # text on the primary colour
    "bg": "#22222A",
    "surface": "#2A2A33",
    "surface_hi": "#33333E",
    "border": "#3F3F4B",
    "text": "#ECE9E3",
    "text_muted": "#B5AEB3",
    "sidebar_bg": "#1E1E26",
    "warn": "#F0A055",
}
_LIGHT = {
    "primary": "#B8DC4F",
    "primary_light": "#D5F477",
    "primary_glow": "rgba(184, 220, 79, 0.28)",
    "primary_fg": "#22222A",
    "bg": "#F4F1EB",
    "surface": "#FFFFFF",
    "surface_hi": "#FAF8F4",
    "border": "#DDD6CB",
    "text": "#22222A",
    "text_muted": "#625A55",
    "sidebar_bg": "#EDE9E1",
    "warn": "#A8560F",
}
TOKENS: dict[str, str] = dict(_DARK)


def get_theme() -> str:
    return st.session_state.get("theme", "dark")


def _css() -> str:
    c = TOKENS
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Noto+Kufi+Arabic:wght@400;500;600;700&display=swap');

/* The theme can change while the app runs, so these win over Streamlit's own colours */
.stApp, [data-testid="stHeader"], [data-testid="stToolbar"] {{ background: {c['bg']}; color: {c['text']}; }}
.stApp p, .stApp span, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp summary {{ color: {c['text']}; }}
.stApp a:not([data-testid]) {{ color: {c['text']}; text-decoration: underline; }}
[data-testid="stCaptionContainer"] {{ opacity: 1; text-align: start; }}
[data-testid="stCaptionContainer"] * {{ color: {c['text_muted']} !important; font-size: 0.875rem; }}
[data-testid="stMainBlockContainer"] {{ max-width: 1180px; padding-top: 4rem; padding-bottom: 4rem; }}

h1 {{ font-size: 2rem !important; font-weight: 800 !important; letter-spacing: -0.02em; }}
h2 {{ font-size: 1.3rem !important; font-weight: 700 !important; margin-top: 1rem !important; }}
h3 {{ font-size: 1.05rem !important; font-weight: 700 !important; }}

/* Cards */
[data-testid="stMetric"], [class*="st-key-card_"] {{
  background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 12px; padding: 16px 18px;
}}
[data-testid="stMetricLabel"] * {{ color: {c['text_muted']} !important; font-size: 0.875rem; font-weight: 500; }}
[data-testid="stMetricValue"] {{
  font-size: 1.65rem; font-weight: 700; font-variant-numeric: tabular-nums; letter-spacing: -0.02em;
}}
[data-testid="stMetricDelta"], [data-testid="stMetricDelta"] * {{
  color: {c['text_muted']} !important; background: none !important; font-size: 0.8125rem; padding: 0;
}}
[class*="st-key-card_"] {{ transition: border-color 0.15s ease; }}
[class*="st-key-card_"]:hover {{ border-color: {c['primary']}; }}
[class*="st-key-card_"] [data-testid="stPageLink"] a {{ padding: 0; background: none; }}
[class*="st-key-card_"] [data-testid="stPageLink"] p {{ font-size: 1.05rem; font-weight: 700; }}
[class*="st-key-card_"] [data-testid="stIconMaterial"] {{ color: {c['warn']}; }}

/* Buttons and fields */
.stApp button[kind^="secondary"], .stApp [data-testid="stBaseButton-secondary"] {{
  background: {c['surface']}; color: {c['text']}; border: 1px solid {c['border']}; border-radius: 10px;
}}
.stApp button[kind^="secondary"]:hover {{ border-color: {c['primary']}; background: {c['surface_hi']}; }}
.stApp button[kind^="primary"] {{ background: {c['primary']}; border: 1px solid {c['primary']}; border-radius: 10px; }}
.stApp button[kind^="primary"], .stApp button[kind^="primary"] * {{ color: {c['primary_fg']}; font-weight: 600; }}
.stApp button[kind^="primary"]:hover {{ background: {c['primary_light']}; }}
.stApp button:focus-visible, .stApp a:focus-visible, .stApp summary:focus-visible {{
  outline: 3px solid {c['primary']}; outline-offset: 2px;
}}
[data-testid="stExpander"] details {{ background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 12px; }}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary:hover {{ background: none; }}
[data-testid="stAlert"] > div {{ background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 12px; }}
[data-testid="stAlert"] * {{ color: {c['text']} !important; }}
[data-testid="stFileUploaderDropzone"] {{
  background: {c['surface']}; border: 1px dashed {c['border']}; border-radius: 12px;
}}
[data-testid="stFileUploaderDropzone"] * {{ color: {c['text']}; }}
.stApp [role="group"], .stApp input, .stApp textarea, [data-testid="stChatInput"] > div,
[data-testid="stTextInputRootElement"] {{ background-color: {c['surface']} !important; color: {c['text']} !important; }}
.stApp input::placeholder, .stApp textarea::placeholder {{ color: {c['text_muted']} !important; opacity: 1; }}
.stApp [role="group"], [data-testid="stTextInputRootElement"], [data-testid="stChatInput"] > div {{
  border-color: {c['border']};
}}
.stApp [role="group"] button {{ background: none; }}
.stApp [role="group"] button, .stApp [role="group"] button * {{ color: {c['text_muted']} !important; }}
[data-testid="stCheckbox"] label[data-selected] svg * {{ stroke: {c['primary_fg']}; }}
[data-testid="stCheckbox"] label:not([data-selected]) > div:first-of-type,
[data-testid="stRadioOption"]:not([data-selected]) > div > div:first-child {{
  background: {c['surface']}; border-color: {c['text_muted']}; box-shadow: inset 0 0 0 1px {c['text_muted']};
}}
[data-testid="stSelectboxVirtualDropdown"] {{ background: {c['surface_hi']}; }}
[data-testid="stSelectboxVirtualDropdown"] [role="option"] {{ color: {c['text']}; }}
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:is([data-focused], [data-hovered], :hover) {{
  background: {c['primary_glow']};
}}
[data-testid="stTable"] * {{ color: {c['text']} !important; border-color: {c['border']} !important; }}
[data-testid="stTable"] th {{ background: {c['surface']} !important; font-weight: 600; }}
[data-testid="stTable"] td {{ font-variant-numeric: tabular-nums; }}
[data-testid="stProgressBarTrack"] {{ background: {c['border']}; }}
[data-testid="stProgressBarTrack"] > div {{ background: {c['primary']}; }}
[data-testid="stTooltipIcon"] {{ margin-inline-start: 4px; }}
[data-testid="stTooltipIcon"] svg {{ stroke: {c['text_muted']} !important; }}
[data-testid="stChatMessage"] {{ background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 12px; }}
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {{ background: {c['bg']}; }}
div[role="tooltip"] * {{ color: #ECE9E3 !important; }}

/* Sidebar */
[data-testid="stSidebar"] {{ background: {c['sidebar_bg']}; border-inline-end: 1px solid {c['border']}; }}
[data-testid="stSidebarNav"] a {{ min-height: 40px; }}
[data-testid="stSidebarNav"] a[aria-current="page"] {{ background: {c['surface_hi']}; }}

.live {{
  display: flex; flex-wrap: wrap; align-items: center; gap: 4px 10px; padding: 10px 14px; margin-bottom: 12px;
  background: {c['primary_glow']}; border-radius: 10px; font-size: 0.9375rem;
}}
.live i {{ width: 8px; height: 8px; border-radius: 50%; background: {c['primary']}; box-shadow: 0 0 0 1px {c['text']}; }}
.live b {{ font-weight: 700; }}
.big {{ font-size: 1.3rem; font-weight: 700; margin: 0.5rem 0 0; }}

/* Two cards per row on a phone instead of a long stack */
@media (max-width: 640px) {{
  [data-testid="stMainBlockContainer"] {{ padding: 3.5rem 1rem 3rem; }}
  [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {{ gap: 0.6rem; }}
  [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"] {{
    min-width: calc(50% - 0.6rem); flex: 1 1 calc(50% - 0.6rem);
  }}
  [data-testid="stMetric"] {{ padding: 12px 14px; }}
  [data-testid="stMetricValue"] {{ font-size: 1.35rem; }}
}}
@media (prefers-reduced-motion: reduce) {{
  .stApp * {{ transition: none !important; animation-duration: 0.01ms !important; }}
}}
</style>
"""


def apply_global_styles() -> None:
    TOKENS.clear()
    TOKENS.update(_LIGHT if get_theme() == "light" else _DARK)
    st.markdown(_css(), unsafe_allow_html=True)


def controls() -> None:
    """Theme and language, top corner of every page."""
    from .i18n import get_lang

    def switch(**choice: str) -> None:
        st.session_state.update(choice)

    lang, dark = get_lang(), get_theme() == "dark"
    with st.container(horizontal=True, horizontal_alignment="right", gap="small"):
        st.button(t("theme_light") if dark else t("theme_dark"), key="ctl_theme",
                  icon=":material/light_mode:" if dark else ":material/dark_mode:",
                  on_click=switch, kwargs={"theme": "light" if dark else "dark"})
        st.button("English", key="ctl_en", type="primary" if lang == "en" else "secondary",
                  on_click=switch, kwargs={"lang": "en"})
        st.button("العربية", key="ctl_ar", type="primary" if lang == "ar" else "secondary",
                  on_click=switch, kwargs={"lang": "ar"})


def live_banner(label: str, sub: str) -> str:
    return f'<div class="live"><i></i><b>{label}</b><span>{sub}</span></div>'


def number_card(column, label: str, value: str, note: str | None = None, help: str | None = None) -> None:
    """One number on a card. The note under it is plain text, not a rise or a fall."""
    column.metric(label, value, note, delta_color="off", delta_arrow="off", help=help, height="stretch")
