"""Data-driven recommendation engine — used by pages 3, 4, and 10.

generate_recommendations(...) returns a list of Recommendation objects.
Each recommendation has: text, priority ("high"|"medium"|"low"), icon, category.

Render with render_recommendation(rec) which produces a styled st.info-ish box.

The engine intentionally returns *something* even on partial data — pages
should never crash because they fed it an empty frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import streamlit as st

from core import config
from .i18n import get_lang, program_name_col


def _looks_like_mojibake(s: str) -> bool:
    """Detect double-encoded UTF-8 strings like 'Ø§Ù\x84Ù\x82Ø§Ù\x87Ø±Ø©'.

    These are typical when raw UTF-8 bytes get decoded as Latin-1 once and
    saved again as UTF-8. They contain Latin-1-extended characters in
    sequences that real Arabic / English strings never produce.
    """
    if not isinstance(s, str) or not s:
        return False
    # Most mojibake sequences contain the Latin Ø (U+00D8) or × (U+00D7)
    # right next to a Latin-1 letter with a diacritic — these almost never
    # occur in normal city names. >2 such markers = junk.
    markers = sum(1 for ch in s if ch in "ØÙÚÛÜÝÞßàáâãäå")
    return markers >= 2


def _clean_name(s: str) -> str | None:
    """Return the string if it looks safe, else None so callers can skip it."""
    if s is None or pd.isna(s):
        return None
    s = str(s).strip()
    if not s or _looks_like_mojibake(s):
        return None
    return s


@dataclass
class Recommendation:
    text: str
    priority: str = "medium"     # "high" / "medium" / "low"
    icon: str = "lightbulb"      # material-symbol name (rendered via _icon_html)
    category: str = "general"    # "timing" / "program" / "channel" / "geo" / "campaign"


# Map priority -> brand-aware color from utils.styles.TOKENS at call time
# (lazy import to avoid cycles).
def _priority_color(priority: str) -> str:
    from .styles import TOKENS as _TK
    return {
        "high":   _TK["rose"],
        "medium": _TK["amber"],
        "low":    _TK["primary"],
    }.get(priority, _TK["amber"])


def render_recommendation(rec: Recommendation) -> None:
    from .styles import _icon_html, TOKENS as _TK
    color = _priority_color(rec.priority)
    icon = _icon_html(rec.icon, size=16, color=color)
    st.markdown(
        f"""
        <div style="
            background: {_TK['surface']};
            border-left: 4px solid {color};
            padding: 12px 16px;
            margin: 8px 0;
            border-radius: 10px;
        ">
            <div style="color:{color}; font-size:11px; font-weight:700;
                        letter-spacing:0.08em; text-transform:uppercase;
                        display:flex; align-items:center; gap:6px;">
                {icon}
                <span>{rec.priority} · {rec.category}</span>
            </div>
            <div style="color:{_TK['text']}; font-size:14px; line-height:1.55; margin-top:6px;">
                {rec.text}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_recommendations(recs: Iterable[Recommendation]) -> None:
    for r in recs:
        render_recommendation(r)


# ---------------------------------------------------------------------------
# Insight builders
# ---------------------------------------------------------------------------
def _safe_div(a: float, b: float, default: float = 0.0) -> float:
    return (a / b) if b else default


def _timing_insights(daily: pd.DataFrame) -> list[Recommendation]:
    out: list[Recommendation] = []
    if daily.empty:
        return out
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["dow"] = d["date"].dt.day_name()
    dow_avg = d.groupby("dow")[config.TARGET_RAW].mean().sort_values(ascending=False)
    if len(dow_avg):
        top_dow = dow_avg.index[0]
        out.append(Recommendation(
            text=f"Donations historically peak on {top_dow}s (avg {dow_avg.iloc[0]/1e6:.2f}M EGP).",
            priority="medium", icon="calendar_month", category="timing",
        ))

    # Pre-Adahi vs Adahi-week revenue share
    if "pre_adahi_day" in d.columns and "is_eid_adha" in d.columns:
        pre_total = d.loc[d["pre_adahi_day"] > 0, config.TARGET_RAW].sum()
        adahi_total = d.loc[d["is_eid_adha"] == 1, config.TARGET_RAW].sum()
        combined = pre_total + adahi_total
        if combined > 0:
            pct = pre_total / combined * 100
            out.append(Recommendation(
                text=f"The 10-day pre-Adahi ramp generates {pct:.0f}% of the combined "
                     f"pre-Adahi + Adahi-week revenue — heavy outreach window.",
                priority="high", icon="local_florist", category="timing",
            ))

    # Ramadan stage strength ratio
    if "ramadan_stage" in d.columns:
        s1 = d.loc[d["ramadan_stage"] == 1, config.TARGET_RAW].mean()
        s3 = d.loc[d["ramadan_stage"] == 3, config.TARGET_RAW].mean()
        if s1 and s3:
            ratio = s3 / s1
            out.append(Recommendation(
                text=f"Ramadan Stage 3 is {ratio:.1f}× stronger than Stage 1 on average — "
                     f"reserve highest-impact campaigns for the last 10 nights.",
                priority="high", icon="dark_mode", category="timing",
            ))
    return out


def _program_insights(tx_df: pd.DataFrame) -> list[Recommendation]:
    """tx_df: transaction-level frame from data_loader.load_new_website()."""
    out: list[Recommendation] = []
    if tx_df.empty or "final_amount_egp" not in tx_df.columns:
        return out
    name_col = program_name_col()
    if name_col not in tx_df.columns:
        return out

    df = tx_df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # Concentration risk
    by_program = df.groupby(name_col)["final_amount_egp"].sum().sort_values(ascending=False)
    total = by_program.sum()
    if total > 0 and len(by_program) >= 3:
        top3_share = by_program.head(3).sum() / total * 100
        if top3_share > 60:
            out.append(Recommendation(
                text=f"Your top 3 programs account for {top3_share:.0f}% of all donations — "
                     f"high concentration risk. Diversification could stabilise revenue.",
                priority="high", icon="warning", category="program",
            ))

    # Program seasonality: Ramadan share vs normal-days share, per program
    df["month"] = df["date"].dt.month
    if "is_ramadan" not in df.columns:
        # Best-effort flag using Ramadan ranges
        df["is_ramadan"] = 0
        for s, e in config.RAMADAN_RANGES:
            df.loc[df["date"].between(s, e), "is_ramadan"] = 1
    ram_share = df[df["is_ramadan"] == 1].groupby(name_col)["final_amount_egp"].sum()
    norm_share = df[df["is_ramadan"] == 0].groupby(name_col)["final_amount_egp"].sum()
    ram_total = ram_share.sum() or 1
    norm_total = norm_share.sum() or 1
    common = ram_share.index.intersection(norm_share.index)
    deltas = []
    for prog in common:
        rp = ram_share.get(prog, 0) / ram_total * 100
        npct = norm_share.get(prog, 0) / norm_total * 100
        deltas.append((prog, rp, npct, rp - npct))
    deltas.sort(key=lambda x: x[3], reverse=True)
    # Pick the top delta whose program name is not mojibake
    for prog, rp, npct, _ in deltas:
        clean = _clean_name(prog)
        if clean is None:
            continue
        out.append(Recommendation(
            text=f"Program '{clean}' is {rp:.0f}% of Ramadan revenue but only "
                 f"{npct:.0f}% of normal-day revenue — feature it heavily in Ramadan campaigns.",
            priority="high", icon="track_changes", category="program",
        ))
        break
    return out


def _channel_insights(tx_df: pd.DataFrame) -> list[Recommendation]:
    out: list[Recommendation] = []
    if tx_df.empty:
        return out

    # Installment uplift
    if "use_installments" in tx_df.columns:
        inst = tx_df[tx_df["use_installments"].astype(str).str.lower().isin(("true", "1", "t", "yes"))]
        non_inst = tx_df[~tx_df.index.isin(inst.index)]
        if len(inst) and len(non_inst):
            avg_inst = inst["final_amount_egp"].mean()
            avg_norm = non_inst["final_amount_egp"].mean()
            if avg_norm > 0:
                ratio = avg_inst / avg_norm
                if ratio >= 1.3:
                    out.append(Recommendation(
                        text=f"Installment donations have {ratio:.1f}× higher average value than "
                             f"one-off donations — promote installment options more prominently.",
                        priority="high", icon="credit_card", category="channel",
                    ))

    # Recurring share
    if "subscription_id" in tx_df.columns:
        rec_mask = tx_df["subscription_id"].notna()
        rec_share = rec_mask.mean() * 100
        rec_value = tx_df.loc[rec_mask, "final_amount_egp"].sum()
        total_value = tx_df["final_amount_egp"].sum() or 1
        rec_value_share = rec_value / total_value * 100
        if rec_share or rec_value_share:
            out.append(Recommendation(
                text=f"Recurring donors are {rec_share:.0f}% of transactions and contribute "
                     f"{rec_value_share:.0f}% of revenue. {'Healthy retention base.' if rec_value_share > 20 else 'Opportunity to grow recurring giving.'}",
                priority="medium", icon="autorenew", category="channel",
            ))

    # Payment type with highest avg
    if "payment_type" in tx_df.columns:
        by_pt = tx_df.groupby("payment_type")["final_amount_egp"].mean().sort_values(ascending=False)
        if len(by_pt) >= 2:
            top, top_val = by_pt.index[0], by_pt.iloc[0]
            second = by_pt.iloc[1] or 1
            uplift = (top_val / second - 1) * 100
            if uplift > 15:
                out.append(Recommendation(
                    text=f"'{top}' donations have {uplift:.0f}% higher average value than the next channel — "
                         f"prioritise this payment surface in donation flows.",
                    priority="medium", icon="account_balance", category="channel",
                ))
    return out


def _geo_insights(tx_df: pd.DataFrame) -> list[Recommendation]:
    out: list[Recommendation] = []
    if tx_df.empty or "city" not in tx_df.columns:
        return out

    df = tx_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    years = sorted(df["year"].dropna().unique())
    if len(years) >= 2:
        last_y, prev_y = years[-1], years[-2]
        cur = df[df["year"] == last_y].groupby("city")["final_amount_egp"].sum()
        prev = df[df["year"] == prev_y].groupby("city")["final_amount_egp"].sum()
        common = cur.index.intersection(prev.index)
        if len(common):
            growth = ((cur[common] - prev[common]) / prev[common].replace(0, np.nan) * 100).dropna()
            # Cap absurd growth (often from tiny base rows) and drop mojibake cities
            growth = growth[growth < 1000].sort_values(ascending=False)
            for top_city in growth.index:
                clean = _clean_name(top_city)
                if clean is None:
                    continue
                top_g = growth.loc[top_city]
                out.append(Recommendation(
                    text=f"{clean} is your fastest-growing city: +{top_g:.0f}% YoY. "
                         f"Consider local activations.",
                    priority="medium", icon="location_on", category="geo",
                ))
                break

    # International share
    if "client_country" in df.columns:
        intl = df[df["client_country"].astype(str).str.lower().ne("egypt")]
        total = df["final_amount_egp"].sum() or 1
        intl_share = intl["final_amount_egp"].sum() / total * 100
        if intl_share > 0:
            out.append(Recommendation(
                text=f"International donations are {intl_share:.0f}% of total — diaspora channel is a real lever.",
                priority="low" if intl_share < 5 else "medium",
                icon="public", category="geo",
            ))
    return out


def _campaign_timing(daily: pd.DataFrame) -> list[Recommendation]:
    out: list[Recommendation] = []
    if daily.empty:
        return out
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["month"] = d["date"].dt.month
    monthly = d.groupby("month")[config.TARGET_RAW].mean()
    if len(monthly):
        peak = monthly.idxmax()
        trough = monthly.idxmin()
        out.append(Recommendation(
            text=f"Historically strongest month: {peak}. Weakest month: {trough}. "
                 f"Schedule major campaigns toward month {peak} and use the quieter "
                 f"window for testing or low-cost outreach.",
            priority="medium", icon="campaign", category="campaign",
        ))
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def generate_recommendations(
    daily_df: Optional[pd.DataFrame] = None,
    program_df: Optional[pd.DataFrame] = None,
    season: Optional[str] = None,
) -> list[Recommendation]:
    """Return all relevant recommendations. Empty list is a valid response.

    daily_df: feature-enriched daily frame (output of features.compute_all_features).
    program_df: transaction-level frame from data_loader.load_new_website().
    season: optional filter — "ramadan", "adahi", "normal". Future use.
    """
    daily_df = daily_df if daily_df is not None else pd.DataFrame()
    program_df = program_df if program_df is not None else pd.DataFrame()

    recs: list[Recommendation] = []
    recs += _timing_insights(daily_df)
    recs += _program_insights(program_df)
    recs += _channel_insights(program_df)
    recs += _geo_insights(program_df)
    recs += _campaign_timing(daily_df)
    return recs
