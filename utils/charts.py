"""Shared chart helpers styled with the TV palette.

Matplotlib + seaborn (no plotly in requirements). All helpers return a Figure
ready for st.pyplot(fig).

Arabic shaping
--------------
matplotlib renders Arabic as disjoint LTR glyphs out of the box. We wrap every
user-facing string through `ar()` which applies arabic-reshaper + python-bidi
when the active language is Arabic. Axis labels stay technical English when
the user opts for it (set `force_english_labels=True` per chart).
"""

from __future__ import annotations

from typing import Iterable, Optional

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from core import config

try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    _HAS_AR = True
except Exception:
    _HAS_AR = False

# ---------------------------------------------------------------------------
# Chart palettes — theme-aware. Mirrors the utils/styles.TOKENS pattern so the
# matplotlib charts follow the user's light/dark choice in real time.
#   _TV_DARK  uses config.TV (the long-standing palette) but recolours the
#             role-neutral primary/accent to FoodBank lime so it matches the shell.
#   _TV_LIGHT is a warm-cream variant — same semantic roles, contrast-safe
#             values on a #F4F1EB background.
# Chart-drawing helpers should call _refresh_tv() (which apply_global_theme
# does automatically) so they always read the active palette.
# ---------------------------------------------------------------------------
_TV_DARK = dict(config.TV)
_TV_DARK.update({
    "bg":            "#22222A",   # match FoodBank shell instead of legacy #0D0D0D
    "grid":          "#3A3A45",
    "text":          "#ECE9E3",
    "primary":       "#D5F477",   # FoodBank lime
    "primary_dark":  "#A8C45A",
    "primary_light": "#E4F9A6",
    "accent":        "#E4F9A6",
})

_TV_LIGHT = dict(_TV_DARK)
_TV_LIGHT.update({
    "bg":            "#F4F1EB",   # warm cream paper
    "grid":          "#DDD6CB",
    "text":          "#22222A",
    "primary":       "#B8DC4F",   # darker lime for cream contrast
    "primary_dark":  "#9DBB36",
    "primary_light": "#D5F477",
    "accent":        "#0A5849",
    # Role colours rebalanced for legibility on cream
    "actual":        "#0A5849",
    "predicted":     "#B8DC4F",
    "y2024":         "#4F6F8A",
    "y2025":         "#C2691C",
    "conf26":        "#0A5849",
    "fore26":        "#B8DC4F",
    "ramadan":       "#0A5849",
    "today":         "#BC4030",
    "lower":         "#C2691C",
    "upper_c":       "#BC4030",
    "range_fill":    "#B8DC4F",
    "lastyear":      "#6F6660",
    "salmon":        "#BC4030",
    "in_range":      "#0A5849",
    "out_range":     "#BC4030",
    "bar_s1":        "#B8DC4F",
    "bar_s2":        "#4F6F8A",
    "bar_s3":        "#BC4030",
    "bar_conf":      "#0A5849",
})

# Mutable shared dict — same trick as utils.styles.TOKENS. Modules holding a
# reference to TV automatically see the active palette on each render.
TV: dict = dict(_TV_DARK)


def _refresh_tv() -> None:
    from .styles import get_theme
    palette = _TV_LIGHT if get_theme() == "light" else _TV_DARK
    TV.clear()
    TV.update(palette)


# ---------------------------------------------------------------------------
# Text shaping helper
# ---------------------------------------------------------------------------
def ar(text: str) -> str:
    """Shape Arabic strings for matplotlib if the UI language is Arabic.

    Safe to call on English strings — returns them untouched.
    """
    if not text or not _HAS_AR:
        return text or ""
    try:
        # Cheap check: is there any Arabic codepoint?
        if not any("؀" <= ch <= "ۿ" for ch in text):
            return text
        from utils.i18n import get_lang
        if get_lang() != "ar":
            return text
        reshaped = arabic_reshaper.reshape(text)
        return get_display(reshaped)
    except Exception:
        return text


# ---------------------------------------------------------------------------
# Global theme
# ---------------------------------------------------------------------------
def apply_global_theme() -> None:
    """Apply the matplotlib rcParams matching the active FoodBank theme.
    Always call _refresh_tv() first so charts pick up runtime theme changes."""
    _refresh_tv()
    plt.rcParams.update({
        "figure.dpi": 120,
        "figure.facecolor": TV["bg"],
        "axes.facecolor": TV["bg"],
        "savefig.facecolor": TV["bg"],
        "text.color": TV["text"],
        "axes.labelcolor": TV["text"],
        "xtick.color": TV["text"],
        "ytick.color": TV["text"],
        "axes.edgecolor": TV["grid"],
        "grid.color": TV["grid"],
        "font.size": 11,
        "axes.titlepad": 12,
        "axes.titleweight": "bold",
    })


def apply_tv(ax, title: str = "", ylabel: str = "", xlabel: str = "", fontsize: int = 12) -> None:
    ax.set_facecolor(TV["bg"])
    ax.tick_params(colors=TV["text"])
    for spine in ax.spines.values():
        spine.set_color(TV["grid"])
        spine.set_alpha(0.7)
    ax.grid(True, color=TV["grid"], alpha=0.35, linestyle="-", linewidth=0.6)
    if title:
        ax.set_title(ar(title), color=TV["text"], fontsize=fontsize + 2, fontweight="bold")
    if ylabel:
        ax.set_ylabel(ar(ylabel), color=TV["text"], fontsize=fontsize)
    if xlabel:
        ax.set_xlabel(ar(xlabel), color=TV["text"], fontsize=fontsize)


def style_legend(ax, fontsize: int = 9) -> None:
    leg = ax.legend(loc="best", fontsize=fontsize, framealpha=0.9)
    if leg is not None:
        leg.get_frame().set_facecolor(TV["bg"])
        leg.get_frame().set_edgecolor(TV["grid"])
        for text in leg.get_texts():
            text.set_color(TV["text"])
            text.set_text(ar(text.get_text()))


def style_fig(fig, title: str = "", fontsize: int = 14) -> None:
    fig.patch.set_facecolor(TV["bg"])
    if title:
        fig.suptitle(ar(title), color=TV["text"], fontsize=fontsize, fontweight="bold")


def _auto_date_axis(ax, dates):
    """Choose a date locator + formatter sized to the span of dates passed."""
    if dates is None or len(dates) == 0:
        return
    span_days = (pd.to_datetime(max(dates)) - pd.to_datetime(min(dates))).days or 1
    if span_days <= 31:
        loc = mdates.DayLocator(interval=max(1, span_days // 10))
        fmt = mdates.DateFormatter("%b %d")
    elif span_days <= 120:
        loc = mdates.WeekdayLocator(interval=max(1, span_days // 60))
        fmt = mdates.DateFormatter("%b %d")
    elif span_days <= 400:
        loc = mdates.MonthLocator()
        fmt = mdates.DateFormatter("%b")
    else:
        loc = mdates.MonthLocator(interval=2)
        fmt = mdates.DateFormatter("%b %y")
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(fmt)
    for label in ax.get_xticklabels():
        label.set_rotation(0)
        label.set_ha("center")


# ---------------------------------------------------------------------------
# Specialised helpers
# ---------------------------------------------------------------------------
def line_actual_vs_forecast(
    actual_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    *,
    title: str = "",
    ylabel: str = "EGP",
    figsize: tuple = (12, 4.2),
    actual_label: str = "Actual",
    forecast_label: str = "Forecast",
):
    apply_global_theme()
    fig, ax = plt.subplots(figsize=figsize)
    all_dates = []
    if not actual_df.empty:
        a = actual_df.copy()
        a["date"] = pd.to_datetime(a["date"])
        ax.plot(
            a["date"], a["actual"],
            color=TV["actual"], lw=2.2, marker="o", markersize=4,
            markerfacecolor=TV["primary_light"], markeredgecolor=TV["actual"],
            label=actual_label,
        )
        ax.fill_between(a["date"], 0, a["actual"], color=TV["actual"], alpha=0.08)
        all_dates += list(a["date"])
    if not forecast_df.empty:
        f = forecast_df.copy()
        f["date"] = pd.to_datetime(f["date"])
        if {"lower", "upper"}.issubset(f.columns):
            ax.fill_between(f["date"], f["lower"], f["upper"],
                            color=TV["range_fill"], alpha=0.18, label="Range")
        ax.plot(f["date"], f["predicted"], color=TV["predicted"], lw=2.2, ls="--",
                marker="D", markersize=6, label=forecast_label)
        all_dates += list(f["date"])
    apply_tv(ax, title=title, ylabel=ylabel)
    _auto_date_axis(ax, all_dates)
    style_legend(ax)
    fig.tight_layout()
    return fig


def cumulative_actual_vs_forecast(
    actual_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    *,
    title: str = "",
    ylabel: str = "EGP (M, cumulative)",
    figsize: tuple = (8, 4),
    actual_label: str = "Actual",
    forecast_label: str = "Forecast",
):
    apply_global_theme()
    fig, ax = plt.subplots(figsize=figsize)
    all_dates = []
    if not actual_df.empty:
        a = actual_df.sort_values("date").copy()
        a["date"] = pd.to_datetime(a["date"])
        cum = a["actual"].cumsum() / 1e6
        ax.plot(a["date"], cum, color=TV["actual"], lw=2.4, label=actual_label)
        ax.fill_between(a["date"], 0, cum, color=TV["actual"], alpha=0.12)
        all_dates += list(a["date"])
    if not forecast_df.empty:
        f = forecast_df.sort_values("date").copy()
        f["date"] = pd.to_datetime(f["date"])
        ax.plot(f["date"], f["predicted"].cumsum() / 1e6,
                color=TV["predicted"], lw=2.2, ls="--", label=forecast_label)
        all_dates += list(f["date"])
    apply_tv(ax, title=title, ylabel=ylabel)
    _auto_date_axis(ax, all_dates)
    style_legend(ax)
    fig.tight_layout()
    return fig


def comparison_bar(
    labels: list[str],
    values: list[float],
    colors: list[str] | None = None,
    *,
    title: str = "",
    ylabel: str = "EGP (M)",
    figsize: tuple = (6, 3.8),
    delta_pct: float | None = None,
):
    """Two-bar comparison with value labels and an optional delta badge."""
    apply_global_theme()
    fig, ax = plt.subplots(figsize=figsize)
    colors = colors or [TV["predicted"], TV["actual"]]
    bars = ax.bar(
        [ar(l) for l in labels],
        [v / 1e6 for v in values],
        color=colors, edgecolor=TV["grid"], linewidth=1.2, width=0.55,
    )
    # Soft glow effect — extra fill at half opacity behind each bar
    for b, c in zip(bars, colors):
        ax.bar(b.get_x() + b.get_width() / 2, b.get_height(),
               width=b.get_width() * 1.15, color=c, alpha=0.18, edgecolor="none")
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                f"  {fmt_egp(v)}", ha="center", va="bottom",
                color=TV["text"], fontsize=11, fontweight="bold")
    apply_tv(ax, title=title, ylabel=ylabel)
    ax.set_ylim(0, max(values) / 1e6 * 1.18 if max(values) else 1)
    if delta_pct is not None:
        badge = f"Δ {delta_pct:+.1f}%"
        col = TV["in_range"] if abs(delta_pct) < 10 else TV["out_range"]
        ax.text(
            0.98, 0.95, badge, transform=ax.transAxes, ha="right", va="top",
            color=col, fontsize=11, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#161A1F", edgecolor=col, linewidth=1.2),
        )
    fig.tight_layout()
    return fig


def ramadan_bar_chart(
    forecast_df: pd.DataFrame,
    title: str = "",
    *,
    actual_2024: pd.Series | None = None,
    actual_2025: pd.Series | None = None,
    laylat_eves: list[int] | None = None,
    use_actual_when_confirmed: bool = True,
):
    """30-day Ramadan bars colored by stage with cyan/emerald for confirmed.

    actual_2024, actual_2025: optional Series indexed by ramadan_day (1..30)
        with EGP values. Drawn as overlay lines for cross-year comparison.
    laylat_eves: optional list of ramadan_day values (the EVE day of each
        Laylat night) to mark with vertical gold lines.
    """
    apply_global_theme()
    fig, ax = plt.subplots(figsize=(14, 5))
    if forecast_df.empty:
        ax.text(0.5, 0.5, ar("No Ramadan data"), ha="center", va="center", color=TV["text"])
        return fig
    df = forecast_df.copy()

    # Bar heights: prefer actual when confirmed (retrospective accuracy)
    if use_actual_when_confirmed and "actual" in df.columns:
        df["bar_val"] = np.where(
            df.get("is_actual", False) & df["actual"].notna(),
            df["actual"], df["predicted"],
        )
    else:
        df["bar_val"] = df["predicted"]

    colors = []
    for _, r in df.iterrows():
        if r.get("is_actual"):
            colors.append(TV["bar_conf"])
        elif r["stage"] == 1:
            colors.append(TV["bar_s1"])
        elif r["stage"] == 2:
            colors.append(TV["bar_s2"])
        elif r["stage"] == 3:
            colors.append(TV["bar_s3"])
        else:
            colors.append(TV["fore26"])

    ax.bar(df["ramadan_day"], df["bar_val"] / 1e6,
           color=colors, edgecolor=TV["grid"], linewidth=0.8,
           label="2026", zorder=2)

    # Cross-year overlays
    if actual_2024 is not None and len(actual_2024):
        ax.plot(actual_2024.index, actual_2024.values / 1e6,
                color=TV["y2024"], lw=2, marker="o", markersize=5,
                markerfacecolor=TV["y2024"], label="2024", zorder=3)
    if actual_2025 is not None and len(actual_2025):
        ax.plot(actual_2025.index, actual_2025.values / 1e6,
                color=TV["y2025"], lw=2, marker="s", markersize=5,
                markerfacecolor=TV["y2025"], label="2025", zorder=3)

    # Laylat markers
    if laylat_eves:
        for d in laylat_eves:
            ax.axvline(d, color=TV["layla"], ls="--", alpha=0.55, lw=1.2, zorder=1)
        ax.axvline(d, color=TV["layla"], ls="--", alpha=0.55, lw=1.2,
                   label="Laylat eves")

    ax.set_xticks(range(1, 31))
    ax.set_xlim(0.4, 30.6)
    apply_tv(ax, title=title, ylabel="EGP (M)", xlabel="Ramadan day")
    ax.axvline(10.5, color=TV["grid"], ls=":", alpha=0.7, zorder=1)
    ax.axvline(20.5, color=TV["grid"], ls=":", alpha=0.7, zorder=1)
    # Stage labels at the top
    y_top = ax.get_ylim()[1] * 0.95
    for label, x_mid in (("S1", 5.5), ("S2", 15.5), ("S3", 25.5)):
        ax.text(x_mid, y_top, label, ha="center", va="top",
                color=TV["text"], fontsize=10, alpha=0.7,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#161A1F",
                          edgecolor=TV["grid"], linewidth=0.6))
    style_legend(ax, fontsize=9)
    fig.tight_layout()
    return fig


def ramadan_cumulative_overlay(
    cum_2024: pd.Series | None,
    cum_2025: pd.Series | None,
    cum_2026: pd.Series,
    *,
    title: str = "",
):
    """Three-year cumulative trajectories indexed by ramadan_day."""
    apply_global_theme()
    fig, ax = plt.subplots(figsize=(12, 4))
    if cum_2024 is not None and len(cum_2024):
        ax.plot(cum_2024.index, cum_2024.values / 1e6,
                color=TV["y2024"], lw=2, marker="o", markersize=4, label="2024")
    if cum_2025 is not None and len(cum_2025):
        ax.plot(cum_2025.index, cum_2025.values / 1e6,
                color=TV["y2025"], lw=2, marker="s", markersize=4, label="2025")
    if len(cum_2026):
        ax.plot(cum_2026.index, cum_2026.values / 1e6,
                color=TV["conf26"], lw=2.6, marker="D", markersize=5, label="2026")
        ax.fill_between(cum_2026.index, 0, cum_2026.values / 1e6,
                        color=TV["conf26"], alpha=0.1)
    ax.set_xticks(range(1, 31))
    ax.set_xlim(0.4, 30.6)
    ax.axvline(10.5, color=TV["grid"], ls=":", alpha=0.6)
    ax.axvline(20.5, color=TV["grid"], ls=":", alpha=0.6)
    apply_tv(ax, title=title, ylabel="EGP (M, cumulative)", xlabel="Ramadan day")
    style_legend(ax)
    fig.tight_layout()
    return fig


def cumulative_line(forecast_df: pd.DataFrame, label: str = "Forecast", title: str = ""):
    apply_global_theme()
    fig, ax = plt.subplots(figsize=(12, 4))
    if forecast_df.empty:
        ax.text(0.5, 0.5, ar("No data"), ha="center", va="center", color=TV["text"])
        return fig
    df = forecast_df.copy().sort_values("date")
    df["date"] = pd.to_datetime(df["date"])
    ax.plot(df["date"], df["predicted"].cumsum() / 1e6,
            color=TV["predicted"], lw=2.4, ls="--", label=label)
    apply_tv(ax, title=title, ylabel="EGP (M, cumulative)")
    _auto_date_axis(ax, df["date"].tolist())
    style_legend(ax)
    fig.tight_layout()
    return fig


def dow_month_heatmap(daily: pd.DataFrame, year: int):
    apply_global_theme()
    fig, ax = plt.subplots(figsize=(11, 5))
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d[d["date"].dt.year == year]
    if d.empty:
        ax.text(0.5, 0.5, ar(f"No data for {year}"), ha="center", va="center", color=TV["text"])
        return fig
    d["dow"] = d["date"].dt.dayofweek
    d["month"] = d["date"].dt.month
    pivot = d.pivot_table(index="dow", columns="month",
                          values=config.TARGET_RAW, aggfunc="mean") / 1e6
    pivot.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    sns.heatmap(pivot, ax=ax, cmap="YlGn", annot=True, fmt=".1f",
                cbar_kws={"label": "Avg EGP (M)"})
    apply_tv(ax, title=f"Day-of-week × Month — {year}",
             ylabel="Day of week", xlabel="Month")
    fig.tight_layout()
    return fig


def grouped_bar_yearly(values_by_year: dict, labels: list, *,
                       title: str = "", ylabel: str = "EGP"):
    apply_global_theme()
    fig, ax = plt.subplots(figsize=(13, 5))
    years = sorted(values_by_year.keys())
    n = len(years)
    x = np.arange(len(labels))
    width = 0.8 / max(n, 1)
    palette = {2024: TV["y2024"], 2025: TV["y2025"], 2026: TV["fore26"]}
    for i, y in enumerate(years):
        ax.bar(x + (i - (n - 1) / 2) * width,
               np.array(list(values_by_year[y])) / 1e6,
               width=width, color=palette.get(y, TV["predicted"]),
               label=str(y), edgecolor=TV["grid"], linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([ar(l) for l in labels])
    apply_tv(ax, title=title, ylabel=ylabel)
    style_legend(ax)
    fig.tight_layout()
    return fig


def horizontal_top_n(labels: list, values: list, *,
                     title: str = "", color: str = None):
    apply_global_theme()
    fig, ax = plt.subplots(figsize=(10, max(4, 0.4 * len(labels))))
    ax.barh([ar(l) for l in labels[::-1]], np.array(values[::-1]) / 1e6,
            color=color or TV["primary"], edgecolor=TV["grid"], linewidth=0.6)
    apply_tv(ax, title=title, xlabel="EGP (M)")
    fig.tight_layout()
    return fig


def fmt_egp(v: float) -> str:
    if v is None or pd.isna(v):
        return "—"
    if abs(v) >= 1e6:
        return f"{v/1e6:,.2f}M"
    if abs(v) >= 1e3:
        return f"{v/1e3:,.1f}K"
    return f"{v:,.0f}"
