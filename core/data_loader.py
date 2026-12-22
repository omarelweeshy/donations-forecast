"""Data ingestion: Metabase Q117 (new website) + old-website Excel/parquet.

Strategy
--------
* New website: hit Metabase question 117 over CSV. The new SQL pre-computes
  `final_amount_egp` so we use it directly.
* Old website: read from the legacy Excel / cached parquet shipped in
  ../data/raw and ../data/cache. Treat it as read-only history.
* Both are concatenated for daily aggregation. New website also keeps the
  raw transaction-level frame for per-program / per-channel pages.
* If Metabase is unreachable we fall back to the most recent cached CSV at
  NEW_DOWNLOAD_PATH so the app stays usable offline.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from io import StringIO
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
import streamlit as st

from . import config


# ---------------------------------------------------------------------------
# Metabase auth + fetch
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _session_cache() -> dict:
    """Single shared session-token cache. Keyed by (url, user) so credential
    changes invalidate cleanly. Use clear_session() to force a re-auth."""
    return {}


def metabase_session(force: bool = False) -> Optional[str]:
    """Return a session token, reusing the cached one when possible.

    Without caching, every page render would POST /api/session — Metabase
    rate-limits this and locks the IP out for ~10 minutes after a handful of
    failed attempts. We cache the token for the process lifetime and only
    re-auth when the caller forces it or the token has been cleared.
    """
    if not (config.METABASE_URL and config.METABASE_USERNAME and config.METABASE_PASSWORD):
        return None
    cache = _session_cache()
    key = f"{config.METABASE_URL}|{config.METABASE_USERNAME.strip()}"
    if not force and cache.get(key):
        return cache[key]
    try:
        r = requests.post(
            f"{config.METABASE_URL.rstrip('/')}/api/session",
            json={
                "username": config.METABASE_USERNAME.strip(),
                "password": config.METABASE_PASSWORD.strip(),
            },
            timeout=20,
        )
        if r.status_code == 200:
            tok = r.json().get("id")
            cache[key] = tok
            cache["last_error"] = ""
            return tok
        # Surface server-side messages (e.g. rate-limit text) to the status UI
        msg = ""
        try:
            errs = r.json().get("errors", {})
            msg = "; ".join(f"{k}: {v}" for k, v in errs.items()) or r.text[:200]
        except Exception:
            msg = r.text[:200]
        cache["last_error"] = f"HTTP {r.status_code} — {msg}"
        return None
    except Exception as e:
        cache["last_error"] = f"connection error: {e}"
        return None


@st.cache_data(ttl=60, show_spinner=False)
def metabase_status() -> tuple[bool, str]:
    """Lightweight health check, cached for 60s to avoid hammering /api/session."""
    if not config.METABASE_URL:
        return False, "Not set up. Showing sample data."
    token = metabase_session()
    if token is None:
        cache = _session_cache()
        return False, cache.get("last_error") or "Cannot authenticate with Metabase."
    return True, "Connected."


def clear_session() -> None:
    """Drop the cached token + status. Call after rotating credentials."""
    try:
        _session_cache().clear()
    except Exception:
        pass
    try:
        metabase_status.clear()
    except Exception:
        pass


def fetch_question_csv(question_id: int = config.QUESTION_ID, token: Optional[str] = None) -> Optional[pd.DataFrame]:
    """Pull a Metabase question as CSV. Caches a copy to NEW_DOWNLOAD_PATH on success.

    Token is reused across calls via _session_cache(); only a 401 triggers
    a single re-auth attempt.
    """
    token = token or metabase_session()
    if token is None:
        return None
    url = f"{config.METABASE_URL.rstrip('/')}/api/card/{question_id}/query/csv"
    try:
        r = requests.post(url, headers={"X-Metabase-Session": token}, timeout=120)
        if r.status_code == 401:
            # Token expired — clear cache and try once more.
            clear_session()
            token = metabase_session(force=True)
            if token is None:
                return None
            r = requests.post(url, headers={"X-Metabase-Session": token}, timeout=120)
        r.raise_for_status()
        # CRITICAL: decode the raw bytes as UTF-8 explicitly. If we let
        # requests use the response charset (often falls back to ISO-8859-1
        # when the server omits it), Arabic city / program names come out as
        # mojibake like "Ø§ÙØ¯Ø§Ø´ÙÙØ©" because UTF-8 bytes get read as Latin-1.
        csv_text = r.content.decode("utf-8", errors="replace")
        config.NEW_DOWNLOAD_PATH.write_bytes(r.content)
        return pd.read_csv(StringIO(csv_text), low_memory=False)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Numeric cleaner used by both sources
# ---------------------------------------------------------------------------
def _to_numeric(s: pd.Series) -> pd.Series:
    if s.dtype.kind in "biufc":
        return pd.to_numeric(s, errors="coerce")
    return pd.to_numeric(
        s.astype(str).str.replace(",", "", regex=False),
        errors="coerce",
    )


def _normalise_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


# ---------------------------------------------------------------------------
# New website (Metabase Q117) loader
# ---------------------------------------------------------------------------
_NEW_PARQUET_PATH = config.CACHE_DIR / "new_website_clean.parquet"
_PARQUET_MAX_AGE_SECONDS = config.TTL_RAW_DATA  # 1 hour


def _parquet_is_fresh() -> bool:
    """True when the parquet snapshot exists and is younger than the TTL."""
    if not _NEW_PARQUET_PATH.exists():
        return False
    import time
    age = time.time() - _NEW_PARQUET_PATH.stat().st_mtime
    return age < _PARQUET_MAX_AGE_SECONDS


@st.cache_data(ttl=config.TTL_RAW_DATA, show_spinner=False)
def load_new_website(force_refresh: bool = False) -> pd.DataFrame:
    """Return cleaned transaction-level frame from Q117. Empty df on failure.

    Load strategy:
      1. If a fresh parquet snapshot (< TTL old) exists, read it directly —
         this is the fast path on Streamlit restart (sub-second).
      2. Otherwise hit Metabase, clean, and persist a fresh parquet for next
         time.
      3. Fall back to the on-disk CSV if Metabase fails.

    force_refresh=True skips the parquet shortcut and re-fetches.
    """
    if not force_refresh and _parquet_is_fresh():
        try:
            return pd.read_parquet(_NEW_PARQUET_PATH)
        except Exception:
            pass  # corrupt parquet — fall through to refetch

    df: Optional[pd.DataFrame] = None
    if not force_refresh or not _parquet_is_fresh():
        df = fetch_question_csv()
    if df is None and config.NEW_DOWNLOAD_PATH.exists():
        try:
            df = pd.read_csv(config.NEW_DOWNLOAD_PATH, low_memory=False, encoding="utf-8")
        except Exception:
            df = None
    if df is None or df.empty:
        # Last-resort: serve stale parquet if it exists, even if past TTL
        if _NEW_PARQUET_PATH.exists():
            try:
                return pd.read_parquet(_NEW_PARQUET_PATH)
            except Exception:
                pass
        return pd.DataFrame()

    cleaned = _clean_new_website(df)
    # Persist the CLEAN frame as parquet for the next restart
    try:
        if not cleaned.empty:
            cleaned.to_parquet(_NEW_PARQUET_PATH, index=False)
    except Exception:
        pass
    return cleaned


def _clean_new_website(raw: pd.DataFrame) -> pd.DataFrame:
    df = _normalise_cols(raw)

    # Find the date column. Q117 returns "date"; tolerate "created_at".
    date_col = next((c for c in ("date", "created_at", "donation_date") if c in df.columns), None)
    if date_col is None:
        return pd.DataFrame()

    df["date_parsed"] = pd.to_datetime(df[date_col], format="mixed", errors="coerce", utc=True)
    df = df.dropna(subset=["date_parsed"])
    df["date"] = df["date_parsed"].dt.tz_convert(config.CAIRO_TZ).dt.tz_localize(None)
    df["date_only"] = df["date"].dt.date

    # Status filter: keep only "S" (successful)
    if "status" in df.columns:
        df = df[df["status"].astype(str).str.upper() == "S"]

    # Use the pre-computed final_amount_egp directly per the new spec.
    if "final_amount_egp" in df.columns:
        df["final_amount_egp"] = _to_numeric(df["final_amount_egp"])
    elif "amount_egp" in df.columns:  # backward-compat fallback
        df["final_amount_egp"] = _to_numeric(df["amount_egp"])
    else:
        return pd.DataFrame()

    df = df[df["final_amount_egp"].notna() & (df["final_amount_egp"] > 0)]

    keep = [
        "date", "date_only", "final_amount_egp",
        "program_name_ar", "program_name_en",
        "payment_type", "payment_option",
        "subscription_id",
        "city", "client_country", "card_country",
        "is_special_donation", "use_installments",
    ]
    keep = [c for c in keep if c in df.columns]
    return df[keep].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Old website (legacy Excel / parquet)
# ---------------------------------------------------------------------------
def _sample_history() -> pd.DataFrame:
    """Synthetic history up to yesterday in Cairo, so the demo never goes stale."""
    from data.demo.generate import history

    yesterday = pd.Timestamp.now(tz=config.CAIRO_TZ).date() - timedelta(days=1)
    df = pd.DataFrame(history(yesterday), columns=["date", "amount_egp"])
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(ttl=config.TTL_RAW_DATA, show_spinner=False)
def load_old_website() -> pd.DataFrame:
    """Return daily-aggregated frame from the legacy old-website source.

    Order of preference: cached parquet -> Excel -> CSV. Returns empty df if
    nothing is found (the new app still works, just with less history).
    """
    src = config.OLD_DATA_PATH if config.OLD_DATA_PATH.exists() else config.OLD_DATA_SHEET
    if src.parent.name == "demo":
        return _sample_history()

    p = config.OLD_CACHE_PATH
    if p.exists() and p.suffix == ".parquet":
        try:
            return pd.read_parquet(p)
        except Exception:
            pass

    if not src.exists():
        return pd.DataFrame(columns=["date", "amount_egp"])
    try:
        if src.suffix.lower() in (".xlsx", ".xls"):
            df = pd.read_excel(src)
        else:
            df = pd.read_csv(src)
    except Exception:
        return pd.DataFrame(columns=["date", "amount_egp"])

    df = _normalise_cols(df)
    rename = {"created_at": "date", "total_amount": "amount_egp"}
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    if "date" not in df.columns or "amount_egp" not in df.columns:
        return pd.DataFrame(columns=["date", "amount_egp"])

    if "status" in df.columns:
        df = df[pd.to_numeric(df["status"], errors="coerce") == 1]

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["amount_egp"] = _to_numeric(df["amount_egp"])
    df = df[df["amount_egp"].notna() & (df["amount_egp"] > 0)]

    # Cache the cleaned version as parquet for next time
    try:
        df[["date", "amount_egp"]].to_parquet(config.OLD_CACHE_PATH, index=False)
    except Exception:
        pass

    return df[["date", "amount_egp"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Combined daily frame (single source of truth for the model)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=config.TTL_RAW_DATA, show_spinner=False)
def load_daily(force_refresh: bool = False) -> pd.DataFrame:
    """Concatenate old + new sources, aggregate to one row per day, gap-fill,
    apply KNOWN_ACTUALS patches. Schema: [date, total_donations_egp, donations_count].
    """
    new_tx = load_new_website(force_refresh=force_refresh)
    old_daily = load_old_website()

    import logging
    _log = logging.getLogger(__name__)

    # Enforce a clean migration cut: old Excel is authoritative BEFORE
    # MIGRATION_DATE_TS, Q117 is authoritative ON OR AFTER it. Without this,
    # ~150 days of overlap silently double-count in the groupby below. We
    # trim each source to its half of the timeline and report what we
    # dropped, so the cut is auditable.
    mig = config.MIGRATION_DATE_TS

    frames = []
    if not new_tx.empty:
        n = new_tx.copy()
        n["date"] = pd.to_datetime(n["date_only"]).dt.normalize()
        before_n = len(n)
        n = n[n["date"] >= mig]
        dropped_new = before_n - len(n)
        if dropped_new:
            _log.info(
                "Dropped %d Q117 rows dated before migration cut %s "
                "(those dates are owned by the old-website Excel).",
                dropped_new, mig.date(),
            )
        frames.append(n[["date", "final_amount_egp"]].rename(
            columns={"final_amount_egp": "amount_egp"}
        ))
    if not old_daily.empty:
        o = old_daily.copy()
        o["date"] = pd.to_datetime(o["date"]).dt.normalize()
        # Only trim the old source if Q117 is available — otherwise let it
        # cover the full timeline. (In the bundled demo there is no Q117, so
        # the synthetic CSV needs to flow through to the current date.)
        if not new_tx.empty:
            before_o = len(o)
            o = o[o["date"] < mig]
            dropped_old = before_o - len(o)
            if dropped_old:
                _log.info(
                    "Dropped %d old-website rows dated on or after migration cut "
                    "%s (those dates are owned by Q117).",
                    dropped_old, mig.date(),
                )
        # Old data may already be daily-aggregated or transaction-level; we
        # handle both via the groupby below.
        frames.append(o[["date", "amount_egp"]])

    if not frames:
        return pd.DataFrame(columns=["date", "total_donations_egp", "donations_count"])

    all_tx = pd.concat(frames, ignore_index=True)
    all_tx["date"] = pd.to_datetime(all_tx["date"]).dt.normalize()

    daily = all_tx.groupby("date").agg(
        total_donations_egp=("amount_egp", "sum"),
        donations_count=("amount_egp", "count"),
    ).reset_index().sort_values("date")

    # Gap-fill: ensure every calendar day between min and max exists.
    if not daily.empty:
        full = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
        daily = daily.set_index("date").reindex(full).rename_axis("date").reset_index()
        daily["total_donations_egp"] = daily["total_donations_egp"].fillna(0)
        daily["donations_count"] = daily["donations_count"].fillna(0).astype(int)

    # Apply admin patches (KNOWN_ACTUALS)
    patches = config.load_known_actuals()
    if patches:
        for iso, val in patches.items():
            try:
                ts = pd.Timestamp(iso).normalize()
            except Exception:
                continue
            mask = daily["date"] == ts
            if mask.any():
                daily.loc[mask, "total_donations_egp"] = float(val)
            else:
                daily = pd.concat(
                    [daily, pd.DataFrame({"date": [ts], "total_donations_egp": [float(val)], "donations_count": [0]})],
                    ignore_index=True,
                ).sort_values("date").reset_index(drop=True)

    return daily


# ---------------------------------------------------------------------------
# Helpers used by Today's dashboard
# ---------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)  # 5-min TTL for live counter
def today_so_far() -> tuple[float, int]:
    """Sum of today's successful donations (Cairo date) and transaction count.

    Pulled live from the most recent Q117 fetch — uses the cached file if the
    network call already happened this session.
    """
    new_tx = load_new_website()
    if new_tx.empty:
        return 0.0, 0
    today_cairo = pd.Timestamp.now(tz=config.CAIRO_TZ).date()
    mask = new_tx["date_only"] == today_cairo
    rows = new_tx[mask]
    return float(rows["final_amount_egp"].sum()), int(len(rows))


def clear_all_caches() -> None:
    """Wipe Streamlit's @st.cache_data layer. Used by page 11 'refresh' button."""
    st.cache_data.clear()



