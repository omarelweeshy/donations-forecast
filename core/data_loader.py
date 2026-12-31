"""Where the donations come from.

* Live feed: Metabase question 117, one row per donation (optional).
* History: `old_website.xlsx` or `oldweb.csv` in `data/raw/` (optional).
* Neither: made-up sample data that always ends yesterday.

If Metabase cannot be reached, the last download is used.
"""

from __future__ import annotations

import logging
import time
from io import StringIO
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from . import config
from .tables import clean, parse_amounts, read_table

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Metabase auth + fetch
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _session_cache() -> dict:
    """The Metabase login, shared by everyone who has the page open."""
    return {}


def metabase_session(force: bool = False) -> str | None:
    """A login token. One login is reused, because Metabase locks an address
    out for about ten minutes after a few failed ones.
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
        # The details go to the log. Visitors only learn that the login failed.
        log.warning("Metabase login failed: HTTP %s %s", r.status_code, r.text[:200])
        cache["last_error"] = "metabase_login_failed"
        return None
    except requests.RequestException as e:
        log.warning("Metabase cannot be reached: %s", e)
        cache["last_error"] = "metabase_unreachable"
        return None


@st.cache_data(ttl=60, show_spinner=False)
def metabase_status() -> tuple[bool, str]:
    """(connected, wording key). Kept for a minute so pages do not log in again and again."""
    if not config.METABASE_URL:
        return False, "own_data" if history_file() else "sample_data"
    if metabase_session() is None:
        return False, _session_cache().get("last_error") or "metabase_login_failed"
    return True, "metabase_connected"


def clear_session() -> None:
    """Forget the login, so the next page logs in again."""
    _session_cache().clear()
    metabase_status.clear()


def fetch_question_csv(question_id: int = config.QUESTION_ID, token: str | None = None) -> pd.DataFrame | None:
    """A Metabase question as a table. Keeps a copy at LIVE_CSV_PATH."""
    token = token or metabase_session()
    if token is None:
        return None
    url = f"{config.METABASE_URL.rstrip('/')}/api/card/{question_id}/query/csv"
    try:
        r = requests.post(url, headers={"X-Metabase-Session": token}, timeout=120)
        if r.status_code == 401:
            # The login ran out. Try once more with a new one.
            clear_session()
            token = metabase_session(force=True)
            if token is None:
                return None
            r = requests.post(url, headers={"X-Metabase-Session": token}, timeout=120)
        r.raise_for_status()
        # Metabase does not always name the encoding, and a guess turns Arabic names into garbage
        csv_text = r.content.decode("utf-8", errors="replace")
        config.LIVE_CSV_PATH.write_bytes(r.content)
        return pd.read_csv(StringIO(csv_text), low_memory=False)
    except Exception as e:
        log.warning("The Metabase download failed: %s", e)
        return None


def _normalise_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    return df


# ---------------------------------------------------------------------------
# Live feed
# ---------------------------------------------------------------------------
def _age(path: Path) -> float:
    return time.time() - path.stat().st_mtime if path.exists() else float("inf")


@st.cache_data(ttl=config.TTL_RAW_DATA, show_spinner=False)
def load_new_website() -> pd.DataFrame:
    """One clean row per donation. Empty without a live feed.

    A copy younger than an hour is used as it is, so a restart is quick.
    refresh() deletes that copy.
    """
    copy = config.LIVE_CACHE_PATH
    if _age(copy) < config.TTL_RAW_DATA:
        try:
            return pd.read_parquet(copy)
        except Exception as e:
            log.warning("The saved copy cannot be read, downloading again: %s", e)

    df = fetch_question_csv()
    if df is None and config.LIVE_CSV_PATH.exists():
        try:
            df = pd.read_csv(config.LIVE_CSV_PATH, low_memory=False, encoding="utf-8")
        except Exception as e:
            log.warning("The last download cannot be read: %s", e)
    if df is None or df.empty:
        return pd.DataFrame()

    cleaned = _clean_new_website(df)
    if not cleaned.empty:
        try:
            cleaned.to_parquet(copy, index=False)
        except Exception as e:
            log.warning("Could not save a copy: %s", e)
    return cleaned


def _clean_new_website(raw: pd.DataFrame) -> pd.DataFrame:
    df = _normalise_cols(raw)

    date_col = next((c for c in ("date", "created_at", "donation_date") if c in df.columns), None)
    if date_col is None:
        return pd.DataFrame()

    df["date_parsed"] = pd.to_datetime(df[date_col], format="mixed", errors="coerce", utc=True)
    df = df.dropna(subset=["date_parsed"])
    df["date"] = df["date_parsed"].dt.tz_convert(config.CAIRO_TZ).dt.tz_localize(None)
    df["date_only"] = df["date"].dt.date

    # "S" means the payment went through
    if "status" in df.columns:
        df = df[df["status"].astype(str).str.upper() == "S"]

    if "final_amount_egp" in df.columns:
        df["final_amount_egp"] = parse_amounts(df["final_amount_egp"])
    elif "amount_egp" in df.columns:
        df["final_amount_egp"] = parse_amounts(df["amount_egp"])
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
# History
# ---------------------------------------------------------------------------
def history_file() -> Path | None:
    """Your own file in data/raw/, or None. Looked up each time, so no restart is needed."""
    return next((p for p in config.HISTORY_FILES if p.exists()), None)


def is_sample() -> bool:
    """True while everything on screen is made up."""
    return not config.METABASE_URL and history_file() is None and not config.LIVE_CSV_PATH.exists()


def _sample_history() -> pd.DataFrame:
    """Made-up history up to yesterday in Cairo, so the demo never goes stale."""
    from data.demo.generate import history

    df = pd.DataFrame(history((config.cairo_today() - pd.Timedelta(days=1)).date()), columns=["date", "amount_egp"])
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(ttl=config.TTL_RAW_DATA, show_spinner=False)
def load_old_website() -> pd.DataFrame:
    """History as [date, amount_egp]. Sample data when there is no file and no live feed."""
    empty = pd.DataFrame(columns=["date", "amount_egp"])
    path = history_file()
    if path is None:
        return _sample_history() if is_sample() else empty
    try:
        df = _normalise_cols(read_table(path.name, path.read_bytes()))
    except (ValueError, OSError) as e:
        log.error("%s cannot be read: %s", path.name, e)
        return empty
    df = df.rename(columns={old: new for old, new in {"created_at": "date", "total_amount": "amount_egp"}.items()
                            if old in df.columns and new not in df.columns})
    if not {"date", "amount_egp"} <= set(df.columns):
        log.error("%s needs a 'date' and an 'amount_egp' column, it has: %s", path.name, ", ".join(df.columns))
        return empty
    if "status" in df.columns:  # 1 means the payment went through
        df = df[pd.to_numeric(df["status"], errors="coerce") == 1]
    result = clean(df, "date", "amount_egp")
    if result.bad_dates or result.bad_amounts:
        log.warning("%s: left out %d rows without a real date and %d without an amount",
                    path.name, result.bad_dates, result.bad_amounts)
    return result.rows.rename(columns={"amount": "amount_egp"})


# ---------------------------------------------------------------------------
# One row per day
# ---------------------------------------------------------------------------
@st.cache_data(ttl=config.TTL_RAW_DATA, show_spinner=False)
def load_daily() -> pd.DataFrame:
    """date, total_donations_egp, donations_count. One row per day, no holes.

    History counts before MIGRATION_DATE_TS and the live feed from that day on.
    The two overlap by months, and adding both would count those days twice.
    """
    columns = ["date", config.TARGET_RAW, "donations_count"]
    live, old = load_new_website(), load_old_website()
    parts = []
    if not live.empty:
        days = pd.to_datetime(live["date_only"])
        parts.append(pd.DataFrame({"date": days, "amount_egp": live["final_amount_egp"]})[days >= config.MIGRATION_DATE_TS])
        old = old[pd.to_datetime(old["date"]) < config.MIGRATION_DATE_TS]
    if not old.empty:
        parts.append(old[["date", "amount_egp"]])
    if not parts:
        return pd.DataFrame(columns=columns)

    everything = pd.concat(parts, ignore_index=True)
    amounts = everything.groupby(pd.to_datetime(everything["date"]).dt.normalize())["amount_egp"]
    daily = pd.DataFrame({config.TARGET_RAW: amounts.sum(), "donations_count": amounts.count()})
    # Days corrected by hand
    for iso, value in config.load_known_actuals().items():
        day = pd.to_datetime(iso, errors="coerce")
        if pd.notna(day):
            daily.loc[day.normalize(), config.TARGET_RAW] = float(value)
    if daily.empty:
        return pd.DataFrame(columns=columns)
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D")).fillna(0)
    daily["donations_count"] = daily["donations_count"].astype(int)
    return daily.rename_axis("date").reset_index()[columns]


# ---------------------------------------------------------------------------
# Today
# ---------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def today_so_far() -> tuple[float, int] | None:
    """(EGP, donations) since midnight in Cairo. None when nothing feeds the page live."""
    if is_sample():
        from data.demo.generate import so_far

        return so_far(config.cairo_now())
    new_tx = load_new_website()
    if new_tx.empty:
        return None
    rows = new_tx[pd.to_datetime(new_tx["date_only"]) == config.cairo_today()]
    return float(rows["final_amount_egp"].sum()), len(rows)


def refresh() -> None:
    """Forget everything that was loaded, so the next page reads the source again."""
    config.LIVE_CACHE_PATH.unlink(missing_ok=True)
    st.cache_data.clear()
