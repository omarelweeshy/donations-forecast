"""The app's charts (Plotly) and how amounts are written.

Real amounts are green and solid, forecasts are orange and dashed, in both
themes. The two colours were checked for contrast and for colour blindness.
Arabic is shaped by the browser, so the labels need no special handling.
"""

from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .i18n import get_lang, t
from .styles import TOKENS, get_theme

COLORS = {
    "dark": {"actual": "#2FA37C", "forecast": "#D9822B", "band": "rgba(217,130,43,0.16)", "wash": "rgba(47,163,124,0.10)"},
    "light": {"actual": "#12805F", "forecast": "#B85F14", "band": "rgba(184,95,20,0.14)", "wash": "rgba(18,128,95,0.10)"},
}
FONT = "Inter, 'Noto Kufi Arabic', 'Segoe UI', sans-serif"


def colors() -> dict[str, str]:
    return COLORS[get_theme()]


def fmt_egp(value: float | None) -> str:
    """539.6K, 1.25M, or a dash when there is no number."""
    if value is None or pd.isna(value):
        return "–"
    for size, letter, digits in ((1e9, "B", 2), (1e6, "M", 2), (1e3, "K", 1)):
        if abs(value) >= size * 0.99995:
            return f"{value / size:,.{digits}f}{letter}"
    return f"{value:,.0f}"


def percent(value: float, sign: bool = False) -> str:
    """Kept left to right, so +3.0% does not turn into 3.0+ inside Arabic text."""
    return f"\u2066{value:+.1f}%\u2069" if sign else f"\u2066{value:.0f}%\u2069"


# ---------------------------------------------------------------------------
# Lines
# ---------------------------------------------------------------------------
def _line(x, y, name: str, color: str, *, dashed: bool = False, wash: str | None = None) -> go.Scatter:
    return go.Scatter(
        x=x, y=y, name=name, mode="lines", connectgaps=False,
        line=dict(color=color, width=2, dash="dash" if dashed else "solid"),
        fill="tozeroy" if wash else None, fillcolor=wash,
        hovertemplate="%{y:,.0f}<extra>" + name + "</extra>",
    )


def _range(days: pd.DataFrame, name: str) -> list[go.Scatter]:
    quiet = dict(mode="lines", line=dict(width=0), hoverinfo="skip")
    return [
        go.Scatter(x=days["date"], y=days["lower"], showlegend=False, **quiet),
        go.Scatter(x=days["date"], y=days["upper"], name=name, fill="tonexty", fillcolor=colors()["band"], **quiet),
    ]


def _ticks(top: float) -> list[float]:
    """Four to six round numbers from zero up to at least `top`."""
    if not top > 0:
        return [0.0]
    size = 10 ** math.floor(math.log10(top / 4))
    step = next(s * size for s in (1, 2, 2.5, 5, 10) if top / (s * size) <= 5)
    return [i * step for i in range(math.ceil(top / step) + 1)]


def _day_ticks(first: pd.Timestamp, last: pd.Timestamp) -> list[pd.Timestamp]:
    """Every seventh day back from the last one, or the start of a month on a longer chart."""
    if (last - first).days <= 62:
        return list(pd.date_range(end=last, periods=(last - first).days // 7 + 1, freq="7D"))
    months = pd.date_range(first, last, freq="MS")
    return list(months[:: math.ceil(len(months) / 5)])


def _finish(fig: go.Figure, height: int, top: float | None = None, days: pd.Series | None = None) -> go.Figure:
    ink, grid = TOKENS["text_muted"], TOKENS["border"]
    fig.update_layout(
        height=height, margin=dict(l=8, r=28, t=8, b=30), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=ink, size=12), hovermode="x unified", dragmode=False,
        hoverlabel=dict(bgcolor=TOKENS["surface_hi"], bordercolor=grid, font=dict(color=TOKENS["text"], family=FONT)),
        legend=dict(orientation="h", traceorder="normal", y=1.02, yanchor="bottom", x=1 if get_lang() == "ar" else 0,
                    xanchor="right" if get_lang() == "ar" else "left", font=dict(color=TOKENS["text"], size=12)),
    )
    fig.update_xaxes(showgrid=False, linecolor=grid, hoverformat="%Y-%m-%d", fixedrange=True)
    fig.update_yaxes(gridcolor=grid, zeroline=False, fixedrange=True, automargin=True)
    if days is not None:
        ticks = _day_ticks(days.min(), days.max())
        fig.update_xaxes(tickvals=ticks, ticktext=[t("day_month", day=d.day, month=t(f"month_{d.month}")) for d in ticks],
                         range=[days.min(), days.max() + (days.max() - days.min()) * 0.02])
    if top is not None:
        ticks = _ticks(top)
        fig.update_yaxes(tickvals=ticks, ticktext=[_tick_text(v) for v in ticks], range=[0, max(ticks[-1], 1.0)])
    return fig


def _tick_text(value: float) -> str:
    for size, letter in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if value >= size:
            return f"{value / size:g}{letter}"
    return f"{value:g}"


def show(fig: go.Figure, key: str, table: pd.DataFrame | None = None, alt: str = "") -> None:
    """Draws a chart, with the same numbers in a table right below it."""
    st.plotly_chart(fig, width="stretch", theme=None, key=key, alt=alt or None, config={"displayModeBar": False})
    if table is not None:
        with st.expander(t("show_numbers")):
            plain_table(table)


def plain_table(table: pd.DataFrame) -> None:
    """An ordinary table. The interactive one is drawn on a canvas, which cannot follow the light theme or Arabic."""
    written = table.map(lambda v: v if isinstance(v, str) else "–" if pd.isna(v) else f"{v:,}")
    st.table(written, border="horizontal", hide_index=True, height=min(42 * len(table) + 44, 360))


def numbers_table(days: pd.DataFrame, columns: dict[str, str]) -> pd.DataFrame:
    """Whole EGP and plain dates, with headings in the reader's language."""
    out = days[["date", *columns]].copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    for name in columns:
        out[name] = out[name].round(0).astype("Int64")
    return out.rename(columns={"date": t("date"), **columns})


def recent_days(days: pd.DataFrame) -> go.Figure:
    """Real days next to what was forecast the evening before, ending with today's forecast."""
    c = colors()
    fig = go.Figure(_range(days, t("range_95")))
    fig.add_trace(_line(days["date"], days["actual"], t("actual"), c["actual"], wash=c["wash"]))
    fig.add_trace(_line(days["date"], days["predicted"], t("forecast"), c["forecast"], dashed=True))
    last = days.iloc[-1]
    fig.add_trace(go.Scatter(x=[last["date"]], y=[last["predicted"]], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(size=11, color=c["forecast"], line=dict(width=2, color=TOKENS["bg"]))))
    return _finish(fig, 320, days[["actual", "upper"]].max().max(), days["date"])


def year_so_far(days: pd.DataFrame) -> go.Figure:
    """Running totals since 1 January."""
    c, actual, predicted = colors(), days["actual"].cumsum(), days["predicted"].cumsum()
    fig = go.Figure(_line(days["date"], actual, t("actual"), c["actual"], wash=c["wash"]))
    fig.add_trace(_line(days["date"], predicted, t("forecast"), c["forecast"], dashed=True))
    return _finish(fig, 300, max(actual.max(), predicted.max()), days["date"])


def uploaded(history: pd.DataFrame, forecast: pd.DataFrame, other: pd.DataFrame | None = None) -> go.Figure:
    """The last weeks of a file and the days after it."""
    c = colors()
    last = history.iloc[[-1]].rename(columns={"amount": "predicted"})
    joined = pd.concat([last[["date", "predicted"]], forecast[["date", "predicted"]]])
    fig = go.Figure(_range(forecast, t("range_95")))
    fig.add_trace(_line(history["date"], history["amount"], t("upload_history"), c["actual"], wash=c["wash"]))
    fig.add_trace(_line(joined["date"], joined["predicted"], t("forecast"), c["forecast"], dashed=True))
    other = None if other is None or other.empty else other
    if other is not None:
        fig.add_trace(go.Scatter(x=other["date"], y=other["predicted"], name=t("upload_dashboard_line"), mode="lines",
                                 line=dict(color=TOKENS["text_muted"], width=2, dash="dot"),
                                 hovertemplate="%{y:,.0f}<extra>" + t("upload_dashboard_line") + "</extra>"))
    top = max(history["amount"].max(), forecast["upper"].max(), other["predicted"].max() if other is not None else 0)
    return _finish(fig, 400, top, pd.concat([history["date"], forecast["date"]]))


def importance(values: pd.Series) -> go.Figure:
    top = values.head(10)[::-1]
    fig = go.Figure(go.Bar(x=top.values, y=[t(f"feature_{name}") for name in top.index], orientation="h",
                           marker=dict(color=colors()["actual"], cornerradius=4), width=0.55,
                           hovertemplate="%{x:.0%}<extra></extra>"))
    _finish(fig, 340).update_layout(hovermode="closest")
    fig.update_xaxes(tickformat=".0%", showgrid=True, gridcolor=TOKENS["border"])
    fig.update_yaxes(showgrid=False)
    return fig
