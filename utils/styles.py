"""Global CSS + typography injection — FoodBank house style with light/dark theming.

Call apply_global_styles() once per page (right after st.set_page_config).
Brand palette + typography is derived from example.org's bundled stylesheet:

    Theme dark base    #22222A   (header / page background)
    Brand accent       #D5F477   (CTAs, active state, key numbers)
    Brand deep green   #0A5849   (positive semantics — growth, "on target")
    Brand cream        #ECE9E3   (foreground text)
    Brand warm grey    #C2B4B3   (muted / secondary text)
    Brand off-black    #232329   (card surfaces)

Typography mirrors example.org:
    Latin   :  Inter (open-source stand-in for TWK Lausanne — same modern
                proportions and tracking)
    Arabic  :  Noto Kufi Arabic (open-source stand-in for DIN Next LT Arabic)
    Numbers :  JetBrains Mono (tabular figures for KPIs)

Theme switching
---------------
TOKENS is a single shared dict that gets mutated on each render based on
st.session_state["theme"] ("dark" | "light"). Other modules import TOKENS
once and read it at call-time; because they hold the same dict reference,
they automatically see the active theme's values.
"""

from __future__ import annotations

import streamlit as st


# ---------------------------------------------------------------------------
# Two palettes — dark = FoodBank website default, light = warm-cream paper variant.
# Both keep the same lime accent (slightly darkened on light for legibility).
# ---------------------------------------------------------------------------
_TOKENS_DARK = {
    "primary":       "#D5F477",
    "primary_dark":  "#A8C45A",
    "primary_light": "#E4F9A6",
    "primary_glow":  "rgba(213, 244, 119, 0.20)",
    "primary_fg":    "#22222A",   # text colour ON primary fill
    "positive":      "#0A5849",
    "positive_glow": "rgba(10, 88, 73, 0.20)",
    "amber":         "#F0A055",
    "amber_glow":    "rgba(240, 160, 85, 0.18)",
    "rose":          "#E5705F",
    "rose_glow":     "rgba(229, 112, 95, 0.18)",
    "bg":            "#22222A",
    "surface":       "#2A2A33",
    "surface_hi":    "#33333E",
    "border":        "#3A3A45",
    "text":          "#ECE9E3",
    "text_muted":    "#A8A0A6",
    "text_dim":      "#777078",
    "sidebar_bg":    "#1E1E26",
}

_TOKENS_LIGHT = {
    "primary":       "#B8DC4F",   # darker lime — passes contrast on cream
    "primary_dark":  "#9DBB36",
    "primary_light": "#D5F477",
    "primary_glow":  "rgba(184, 220, 79, 0.22)",
    "primary_fg":    "#22222A",
    "positive":      "#0A5849",
    "positive_glow": "rgba(10, 88, 73, 0.16)",
    "amber":         "#C2691C",
    "amber_glow":    "rgba(194, 105, 28, 0.18)",
    "rose":          "#BC4030",
    "rose_glow":     "rgba(188, 64, 48, 0.18)",
    "bg":            "#F4F1EB",   # warm cream paper
    "surface":       "#FFFFFF",
    "surface_hi":    "#FAF8F4",
    "border":        "#DDD6CB",
    "text":          "#22222A",
    "text_muted":    "#6F6660",
    "text_dim":      "#A8A0A6",
    "sidebar_bg":    "#EDE9E1",
}


def get_theme() -> str:
    """Active theme — 'dark' (default) or 'light'."""
    return st.session_state.get("theme", "dark")


def set_theme(name: str) -> None:
    if name in ("dark", "light"):
        st.session_state["theme"] = name


# TOKENS is a mutable dict that we update in place on each render. Any module
# that did `from utils.styles import TOKENS` holds the same dict reference and
# automatically sees the active theme.
TOKENS: dict[str, str] = dict(_TOKENS_DARK)


def _refresh_tokens() -> None:
    palette = _TOKENS_LIGHT if get_theme() == "light" else _TOKENS_DARK
    TOKENS.clear()
    TOKENS.update(palette)


def _build_css() -> str:
    return f"""
<style>
/* ---- Fonts (open-source stand-ins for FoodBank's TWK Lausanne + DIN Next Arabic) -- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Noto+Kufi+Arabic:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

/* Material Symbols (Google) — used everywhere for inline icons. */
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@24,500,0,0&display=block');

.msr {{
  font-family: 'Material Symbols Rounded';
  font-weight: normal;
  font-style: normal;
  font-size: 22px;
  line-height: 1;
  letter-spacing: normal;
  text-transform: none;
  white-space: nowrap;
  word-wrap: normal;
  direction: ltr;
  -webkit-font-smoothing: antialiased;
  -webkit-font-feature-settings: 'liga';
  -moz-osx-font-smoothing: grayscale;
  font-feature-settings: 'liga';
  vertical-align: middle;
}}

html, body, [class*="css"], .stApp, [data-testid="stAppViewContainer"] {{
  background-color: {TOKENS['bg']} !important;
  color: {TOKENS['text']} !important;
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
  font-feature-settings: 'cv02', 'cv03', 'cv04', 'cv11', 'tnum' on, 'lnum' on;
  letter-spacing: -0.01em;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
}}
[data-testid="stAppViewContainer"][dir="rtl"],
[data-testid="stAppViewContainer"] [dir="rtl"] {{
  font-family: 'Noto Kufi Arabic', 'Segoe UI', sans-serif;
}}

/* ---- Force text colour through every Streamlit-managed wrapper -------
   Streamlit's `base = "dark"` config sets textColor at the framework
   level which fights our runtime theme switch. These rules override it
   so light/dark theme always uses the active TOKENS['text']. */
.stApp, .stApp p, .stApp span, .stApp div, .stApp li,
.stMarkdown, .stMarkdown *,
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] * {{
  color: {TOKENS['text']};
}}
/* Block-level chrome backgrounds (toolbar/header bars Streamlit injects) */
[data-testid="stHeader"], [data-testid="stToolbar"] {{
  background-color: {TOKENS['bg']} !important;
}}
/* Sidebar nav text */
[data-testid="stSidebarNav"] a, [data-testid="stSidebarNav"] a * {{
  color: {TOKENS['text']} !important;
}}
/* Dataframe cells — make sure both header and body follow the theme */
[data-testid="stDataFrame"] [class*="cell"],
[data-testid="stDataFrame"] [class*="row"],
[data-testid="stDataFrame"] [data-testid*="StyledFullScreenButton"] {{
  color: {TOKENS['text']};
}}
/* Tabular content + plotly fallback containers */
.stPlotlyChart, .stPyplot, [data-testid="stTable"] {{
  background-color: {TOKENS['surface']};
  border-radius: 12px;
}}

/* ---- Headings ------------------------------------------------------- */
h1, h2, h3, h4, h5, h6,
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {{
  color: {TOKENS['text']};
  font-family: 'Inter', sans-serif;
  font-weight: 700;
  letter-spacing: -0.025em;
  line-height: 1.18;
}}
h1 {{ font-size: 2.0rem !important; margin-bottom: 0.3rem !important; font-weight: 800 !important; }}
h2 {{ font-size: 1.45rem !important; margin-top: 1.4rem !important; }}
h3 {{ font-size: 1.10rem !important; margin-top: 0.9rem !important; font-weight: 600 !important; }}

[dir="rtl"] h1, [dir="rtl"] h2, [dir="rtl"] h3 {{
  font-family: 'Noto Kufi Arabic', sans-serif;
  letter-spacing: 0;
}}

/* ---- Captions / muted text ----------------------------------------- */
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *,
.stMarkdown small, .stCaption, .stCaption * {{
  color: {TOKENS['text_muted']} !important;
  font-size: 0.82rem !important;
}}

/* ---- Streamlit alert / notification colours (st.info/warning/error) -- */
[data-testid="stAlert"] {{
  background: {TOKENS['surface']} !important;
  color: {TOKENS['text']} !important;
  border: 1px solid {TOKENS['border']};
}}
[data-testid="stAlert"] * {{
  color: {TOKENS['text']} !important;
}}

/* ---- Tooltips (hover text from `help=` arguments) -------------------
   Only override the TEXT colour — leave Streamlit's default tooltip box
   alone. Earlier attempts that also styled the wrapper produced nested
   boxes because the box rules applied to every descendant. The original
   problem was just that our .stApp * colour cascade was leaking into the
   tooltip and making the text dark on dark in light mode. */
[data-baseweb="tooltip"],
[data-baseweb="tooltip"] *,
div[role="tooltip"],
div[role="tooltip"] * {{
  color: #ECE9E3 !important;
  fill: #ECE9E3 !important;
}}

/* Home is publicly visible; sidebar nav shows every page including Home. */

/* ---- Metric cards (uniform height) ---------------------------------- */
[data-testid="stMetric"] {{
  background: {TOKENS['surface']};
  border: 1px solid {TOKENS['border']};
  border-radius: 12px;
  padding: 16px 18px 14px 18px;
  min-height: 128px;
  display: flex !important;
  flex-direction: column !important;
  justify-content: space-between !important;
  transition: transform 0.18s ease, border-color 0.18s ease, background 0.18s ease;
}}
[data-testid="stMetric"]:hover {{
  border-color: {TOKENS['primary']};
  background: {TOKENS['surface_hi']};
  transform: translateY(-1px);
}}
[data-testid="stMetricLabel"] {{
  color: {TOKENS['text_muted']} !important;
  font-size: 0.72rem !important;
  font-weight: 600 !important;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  min-height: 2.2em;
  display: flex;
  align-items: flex-start;
}}
[data-testid="stMetricValue"] {{
  font-family: 'JetBrains Mono', 'SF Mono', Menlo, monospace;
  font-feature-settings: 'tnum' on, 'zero' on;
  font-weight: 600 !important;
  font-size: 1.6rem !important;
  letter-spacing: -0.015em;
  color: {TOKENS['text']} !important;
}}
[data-testid="stMetricDelta"] {{
  font-size: 0.78rem !important;
  font-weight: 500;
  min-height: 1.2em;
}}

/* ---- Buttons (Apple-style segmented look) --------------------------
   Maximum specificity: html.stApp button kind selector beats Streamlit's
   own injected styles. Without this the EN / العربية buttons rendered
   as dark rectangles in light mode because the framework wins. */
html .stApp .stButton button,
html .stApp [data-testid="stButton"] button,
html .stApp [data-testid="stDownloadButton"] button,
html .stApp button[kind="secondary"],
html .stApp button[kind="tertiary"] {{
  background-color: {TOKENS['surface']} !important;
  background-image: none !important;
  color: {TOKENS['text']} !important;
  border: 1px solid {TOKENS['border']} !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
  letter-spacing: -0.005em;
  transition: all 0.15s ease;
  padding: 8px 14px !important;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  min-width: 0;
  box-shadow: none !important;
}}
/* Every nested text/icon span inside the button picks up the same colour. */
html .stApp .stButton button *,
html .stApp [data-testid="stButton"] button *,
html .stApp [data-testid="stDownloadButton"] button *,
html .stApp button[kind="secondary"] *,
html .stApp button[kind="tertiary"] * {{
  color: {TOKENS['text']} !important;
  fill: {TOKENS['text']} !important;
  white-space: nowrap;
}}
html .stApp .stButton button:hover,
html .stApp [data-testid="stButton"] button:hover,
html .stApp button[kind="secondary"]:hover {{
  border-color: {TOKENS['primary']} !important;
  background-color: {TOKENS['surface_hi']} !important;
}}
/* Disabled = currently-active language → paint lime fill with dark text */
html .stApp .stButton button:disabled,
html .stApp .stButton button[disabled],
html .stApp [data-testid="stButton"] button:disabled,
html .stApp [data-testid="stButton"] button[disabled],
html .stApp button[kind="secondary"]:disabled,
html .stApp button[kind="secondary"][disabled] {{
  background-color: {TOKENS['primary']} !important;
  background-image: none !important;
  color: {TOKENS['primary_fg']} !important;
  border-color: {TOKENS['primary']} !important;
  opacity: 1 !important;
  font-weight: 700 !important;
  cursor: default !important;
}}
html .stApp .stButton button:disabled *,
html .stApp .stButton button[disabled] *,
html .stApp [data-testid="stButton"] button:disabled *,
html .stApp [data-testid="stButton"] button[disabled] *,
html .stApp button[kind="secondary"]:disabled *,
html .stApp button[kind="secondary"][disabled] * {{
  color: {TOKENS['primary_fg']} !important;
  fill: {TOKENS['primary_fg']} !important;
}}
/* Primary action buttons */
html .stApp button[kind="primary"] {{
  background-color: {TOKENS['primary']} !important;
  color: {TOKENS['primary_fg']} !important;
  border: none !important;
  font-weight: 700 !important;
}}
html .stApp button[kind="primary"]:hover {{
  background-color: {TOKENS['primary_light']} !important;
}}
html .stApp button[kind="primary"] * {{
  color: {TOKENS['primary_fg']} !important;
}}

/* ---- Tabs ----------------------------------------------------------- */
[data-baseweb="tab-list"] {{
  border-bottom: 1px solid {TOKENS['border']} !important;
  gap: 4px;
}}
[data-baseweb="tab"] {{
  font-weight: 600 !important;
  letter-spacing: -0.005em;
  color: {TOKENS['text_muted']} !important;
  border-radius: 8px 8px 0 0 !important;
  padding: 8px 16px !important;
}}
[data-baseweb="tab"][aria-selected="true"] {{
  color: {TOKENS['primary']} !important;
  border-bottom-color: {TOKENS['primary']} !important;
}}

/* ---- Expanders ------------------------------------------------------ */
[data-testid="stExpander"] {{
  border: 1px solid {TOKENS['border']};
  border-radius: 12px;
  background: {TOKENS['surface']};
}}
[data-testid="stExpander"] summary {{
  font-weight: 600;
  letter-spacing: -0.005em;
  color: {TOKENS['text']};
}}

/* ---- Sidebar -------------------------------------------------------- */
[data-testid="stSidebar"] {{
  background: {TOKENS['sidebar_bg']};
  border-right: 1px solid {TOKENS['border']};
}}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {{
  font-size: 1rem !important;
  letter-spacing: -0.015em;
}}
[data-testid="stSidebarNav"] a {{
  border-radius: 8px;
  padding: 6px 10px;
}}
[data-testid="stSidebarNav"] a:hover {{
  background: {TOKENS['surface']};
}}

/* ---- Dataframes ----------------------------------------------------- */
[data-testid="stDataFrame"] {{
  border-radius: 12px;
  overflow: hidden;
  border: 1px solid {TOKENS['border']};
}}

/* ---- Inputs --------------------------------------------------------- */
.stTextInput input, .stNumberInput input, .stDateInput input,
[data-baseweb="select"] > div {{
  border-radius: 10px !important;
  border: 1px solid {TOKENS['border']} !important;
  background: {TOKENS['surface']} !important;
  color: {TOKENS['text']} !important;
  font-family: 'Inter', sans-serif;
}}
.stTextInput input:focus, .stNumberInput input:focus,
.stDateInput input:focus {{
  border-color: {TOKENS['primary']} !important;
  box-shadow: 0 0 0 3px {TOKENS['primary_glow']} !important;
}}

/* ---- Progress bar --------------------------------------------------- */
[data-testid="stProgress"] > div > div > div > div {{
  background: linear-gradient(90deg, {TOKENS['primary']} 0%, {TOKENS['primary_light']} 100%);
}}

/* ---- Chat (assistant) ---------------------------------------------- */
[data-testid="stChatMessage"] {{
  background: {TOKENS['surface']};
  border: 1px solid {TOKENS['border']};
  border-radius: 14px;
  padding: 14px 16px;
  color: {TOKENS['text']};
}}

/* ---- Numbers should look like numbers ------------------------------- */
.tabular-nums {{ font-variant-numeric: tabular-nums; }}

/* ---- Page container ------------------------------------------------- */
.main .block-container {{
  padding-top: 1.8rem;
  padding-bottom: 3rem;
  max-width: 1320px;
}}
</style>
"""


def apply_global_styles() -> None:
    """Inject the global CSS + Google Fonts based on the active theme.
    Safe to call once per page after st.set_page_config."""
    _refresh_tokens()
    st.markdown(_build_css(), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Reusable HTML helpers
# ---------------------------------------------------------------------------
def _icon_html(icon: str, size: int = 22, color: str | None = None) -> str:
    """Render a material icon. Accepts either:
       * ':material/name:' (Streamlit-style, we extract the name)
       * 'name'             (bare material symbol name like 'pets')
       * '<svg ...>'        (raw SVG passes through)
    """
    if not icon:
        return ""
    if icon.startswith("<svg"):
        return icon
    name = icon
    if icon.startswith(":material/") and icon.endswith(":"):
        name = icon[len(":material/"):-1]
    if name and name.replace("_", "").isalnum():
        style = f"font-size:{size}px;"
        if color:
            style += f"color:{color};"
        return f"<span class='msr' style='{style}'>{name}</span>"
    return f"<span style='font-size:{size}px;'>{icon}</span>"


def theme_toggle(key: str = "theme_toggle_top") -> None:
    """Single-button light/dark switch.

    Shows the icon+label for the theme the user will SWITCH TO (sun + 'Light'
    when currently dark, moon + 'Dark' when currently light), so the
    affordance reads as "click here to go light/dark." A visible label is
    important — an empty/whitespace-only label makes Streamlit collapse the
    button to a near-invisible rectangle on some platforms.
    """
    current = get_theme()
    next_theme = "light" if current == "dark" else "dark"
    if current == "dark":
        label, icon = "Light", ":material/light_mode:"
        help_txt = "Switch to light theme"
    else:
        label, icon = "Dark", ":material/dark_mode:"
        help_txt = "Switch to dark theme"
    if st.button(label, key=key, icon=icon, help=help_txt, width="stretch"):
        set_theme(next_theme)
        st.rerun()


def live_banner(label: str, sub: str | None = None) -> str:
    """LIVE banner with a pulsing lime dot."""
    sub_html = (f"<span style='color:{TOKENS['text_muted']}; margin-left:8px;'>"
                f"· {sub}</span>") if sub else ""
    return f"""
    <div style="
      display:flex; align-items:center; gap:10px;
      background: linear-gradient(90deg, {TOKENS['primary_glow']} 0%, transparent 100%);
      border-left: 4px solid {TOKENS['primary']};
      padding: 10px 16px; border-radius: 10px; margin: 6px 0 12px 0;
    ">
      <span style="
        width:8px; height:8px; border-radius:50%;
        background: {TOKENS['primary']};
        box-shadow: 0 0 0 0 {TOKENS['primary']};
        animation: efbpulse 2s infinite;
      "></span>
      <span style="color:{TOKENS['primary']}; font-weight:700; font-size:0.78rem;
                   letter-spacing:0.08em; text-transform:uppercase;">
        {label}
      </span>
      {sub_html}
    </div>
    <style>
      @keyframes efbpulse {{
        0%   {{ box-shadow: 0 0 0 0   {TOKENS['primary_glow']}; }}
        70%  {{ box-shadow: 0 0 0 10px transparent; }}
        100% {{ box-shadow: 0 0 0 0   transparent; }}
      }}
    </style>
    """


def kpi_card(label: str, value: str, sublabel: str | None = None,
             color: str | None = None, icon: str = "") -> str:
    """Custom KPI card for layouts where st.metric isn't flexible enough."""
    color = color or TOKENS["primary"]
    sub_html = (f"<div style='color:{TOKENS['text_muted']}; font-size:0.75rem; margin-top:4px;'>"
                f"{sublabel}</div>") if sublabel else ""
    icon_html = (f"<span style='color:{color}; margin-right:8px;'>"
                 f"{_icon_html(icon, size=18, color=color)}</span>") if icon else ""
    return f"""
    <div style="
      background: {TOKENS['surface']};
      border: 1px solid {TOKENS['border']};
      border-left: 3px solid {color};
      border-radius: 12px;
      padding: 14px 18px;
      transition: all 0.15s ease;
    ">
      <div style="color:{TOKENS['text_muted']}; font-size:0.72rem; font-weight:600;
                  text-transform:uppercase; letter-spacing:0.08em;
                  display:flex; align-items:center;">
        {icon_html}{label}
      </div>
      <div style="font-family:'JetBrains Mono',monospace; font-weight:600;
                  font-size:1.55rem; color:{TOKENS['text']}; margin-top:6px;
                  letter-spacing:-0.01em;">
        {value}
      </div>
      {sub_html}
    </div>
    """


def section_header(icon: str, text: str, hint: str | None = None) -> str:
    """Section title between content blocks."""
    hint_html = (f"<span style='color:{TOKENS['text_dim']}; font-size:0.85rem; "
                 f"font-weight:400; margin-left:10px;'>{hint}</span>") if hint else ""
    icon_html = _icon_html(icon, size=22, color=TOKENS["primary"])
    return f"""
    <div style="display:flex; align-items:center; margin: 18px 0 10px 0; gap:10px;">
      {icon_html}
      <span style="font-size:1.2rem; font-weight:700; letter-spacing:-0.02em;
                   color:{TOKENS['text']}; font-family:'Inter',sans-serif;">
        {text}
      </span>
      {hint_html}
    </div>
    """


def status_dot(color: str = None, size: int = 10) -> str:
    """A small colored dot — replaces emoji indicators in cards."""
    color = color or TOKENS["primary"]
    return (f"<span style='display:inline-block; width:{size}px; height:{size}px; "
            f"border-radius:50%; background:{color}; "
            f"box-shadow:0 0 0 2px {color}33; vertical-align:middle;'></span>")
