"""Settings and constants.

Secrets come from this project's own `.env` (or `st.secrets` on Streamlit
Cloud). Nothing here is a secret.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from dotenv import load_dotenv

log = logging.getLogger(__name__)

APP_ROOT = Path(__file__).resolve().parent.parent
# Named on purpose: a bare load_dotenv() also picks up a `.env` from any parent folder.
ENV_PATH = APP_ROOT / ".env"

load_dotenv(ENV_PATH, override=True)

try:
    import streamlit as st
    _HAS_ST = True
except ImportError:
    _HAS_ST = False


def _get_secret(name: str, default: str = "") -> str:
    val = os.getenv(name)
    if val:
        return val
    if _HAS_ST:
        try:
            return st.secrets.get(name, default)
        except Exception:
            return default
    return default


# ---------------------------------------------------------------------------
# Secrets. The keys and the PIN are read again on each use, so changing .env
# needs no restart. The Metabase settings do need one.
# ---------------------------------------------------------------------------
METABASE_URL = _get_secret("METABASE_URL")
# The login travels in the request, so plain http would show it to the network
if METABASE_URL and not METABASE_URL.lower().startswith("https://"):
    log.error("METABASE_URL has to start with https://. Metabase stays off until it does.")
    METABASE_URL = ""
METABASE_USERNAME = _get_secret("METABASE_USERNAME")
METABASE_PASSWORD = _get_secret("METABASE_PASSWORD")


DEFAULT_MODELS = {"anthropic": "claude-sonnet-5-6", "openai": "gpt-6-luna"}


def get_llm_provider() -> tuple[str, str]:
    """("openai" or "anthropic", key), or two empty strings. OpenAI wins when both are set."""
    load_dotenv(ENV_PATH, override=True)
    for provider, name in (("openai", "OPENAI_API_KEY"), ("anthropic", "ANTHROPIC_API_KEY")):
        if key := _get_secret(name).strip():
            return provider, key
    return "", ""


def get_llm_model(provider: str) -> str:
    """The model to use. Set ANTHROPIC_MODEL or OPENAI_MODEL to pick another one."""
    load_dotenv(ENV_PATH, override=True)
    return _get_secret(f"{provider.upper()}_MODEL") or DEFAULT_MODELS[provider]


def get_admin_pin() -> str:
    load_dotenv(ENV_PATH, override=True)
    return _get_secret("ADMIN_PIN").strip()


# Use Question 117 (new SQL with final_amount_egp + program names + payment + geo)
QUESTION_ID = 117

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = APP_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"        # your own data, never committed
CACHE_DIR = DATA_DIR / "cache"

for _d in (RAW_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

HISTORY_FILES = (RAW_DIR / "old_website.xlsx", RAW_DIR / "oldweb.csv")  # first one found is used
LIVE_CSV_PATH = RAW_DIR / "new_website_live.csv"
LIVE_CACHE_PATH = CACHE_DIR / "new_website_clean.parquet"
MODEL_CACHE_PATH = CACHE_DIR / "models.pkl"
KNOWN_ACTUALS_PATH = CACHE_DIR / "known_actuals.json"

# ---------------------------------------------------------------------------
# Ramadan & Eid Adha ranges
# ---------------------------------------------------------------------------
RAMADAN_RANGES = [
    ("2024-03-11", "2024-04-09"),
    ("2025-03-01", "2025-03-30"),
    ("2026-02-19", "2026-03-20"),
]

EID_ADHA_RANGES = [
    ("2023-06-28", "2023-07-02"),
    ("2024-06-15", "2024-06-19"),
    ("2025-06-05", "2025-06-09"),
    ("2026-05-27", "2026-05-31"),
    ("2027-05-16", "2027-05-20"),  # expected, can move by a day
    ("2028-05-05", "2028-05-09"),  # expected, can move by a day
]

# Adahi pre-ramp window (10 days before Adahi day 1)
PRE_ADAHI_DAYS = 10

# Caps on learned Adahi multipliers. With only 2 historical seasons in scope,
# a single mega-spike day (e.g. 2024 Day 1) skews the per-day mean wildly
# (was 25.97×). These caps prevent any single-year outlier from dominating
# the boost layer — the adaptive model still picks up real seasonal lift
# through its lag features.
ADAHI_PER_DAY_CAP = 4.0   # max per-Adahi-day multiplier
ADAHI_AVG_CAP = 3.5       # max Adahi-week average multiplier
PRE_ADAHI_CAP = 2.0       # max pre-Adahi ramp ceiling

# How elevated lag_1 must be (vs lag_7) before we treat the model as
# already pricing in the seasonal ramp. log-space delta.
LAG_ELEVATED_DELTA = 0.5
# Boost fade applied when lag_1 is already elevated.
ELEVATED_FADE = 0.30

# ---------------------------------------------------------------------------
# Laylat Al-Qadr (Maghrib-aware: night N begins at Maghrib of day N-1)
# ---------------------------------------------------------------------------
LAYLA_NIGHTS_2026 = {21: 0.05, 23: 0.05, 25: 0.10, 27: 0.55, 29: 0.25}
LAYLA_SPIKE_MULT = 1.58
LAYLA_EVE_SHARE = 0.55
LAYLA_MORN_SHARE = 0.45
LAYLA_CANDIDATES_2026 = [
    pd.Timestamp("2026-03-12"),  # night 22 morn
    pd.Timestamp("2026-03-14"),  # night 24 morn
    pd.Timestamp("2026-03-16"),  # night 26 morn
    pd.Timestamp("2026-03-18"),  # night 28 morn
    pd.Timestamp("2026-03-20"),  # night 30 morn
]

# ---------------------------------------------------------------------------
# Stage boundaries (S1: 1-10, S2: 11-20, S3: 21-30)
# Used by ramadan_stage feature and the boost engine.
# ---------------------------------------------------------------------------
STAGE_BOUNDARIES = {"S1": (1, 10), "S2": (11, 20), "S3": (21, 30)}

# ---------------------------------------------------------------------------
# Migration & data quality
# ---------------------------------------------------------------------------
MIGRATION_DATE_TS = pd.Timestamp("2025-09-07")
NEW_WEBSITE_RAMP_DAYS = 45

GAP_THRESHOLD = 50_000

# ---------------------------------------------------------------------------
# Feature list & target
# ---------------------------------------------------------------------------
FEATURES = [
    "day_of_week", "day_of_month", "month", "week_of_year", "is_weekend",
    "lag_1", "lag_7", "lag_14", "lag_30",
    "lag_median_recent",
    "lag1_vs_7d_mean", "lag1_vs_30d_mean", "lag7_vs_30d_mean",
    "rolling_7d_mean", "rolling_30d_mean", "rolling_7d_std",
    "is_ramadan", "ramadan_day", "ramadan_stage",
    "post_ramadan_day", "is_post_ramadan",
    "is_eid_adha", "days_to_eid",
    "days_since_migration", "is_migration_ramp",
]

TARGET_LOG = "log_donations"
TARGET_RAW = "total_donations_egp"
COLD_START_DAYS = 7
EPS = 1e-6

# ---------------------------------------------------------------------------
# Stage floor values (carried forward from notebook; used when S2/S3 forecast
# falls below historical average and the day isn't confirmed yet).
# ---------------------------------------------------------------------------
HIST_S2_AVG = (19_700_000 + 21_300_000) / 2 / 10
HIST_S3_AVG = (35_376_805 + 39_598_100) / 2 / 10
S2_FLOOR_VAL = HIST_S2_AVG * 0.65
S3_FLOOR_VAL = HIST_S3_AVG * 0.65

# ---------------------------------------------------------------------------
# Cairo timezone + hourly intraday blending weights
# ---------------------------------------------------------------------------
CAIRO_TZ = "Africa/Cairo"


def cairo_now() -> datetime:
    """The time in Cairo. The server can be anywhere, the donations are in Egypt."""
    return datetime.now(ZoneInfo(CAIRO_TZ))


def cairo_today() -> pd.Timestamp:
    return pd.Timestamp(cairo_now().date())


HOURLY_WEIGHTS_RAMADAN = [
    .003, .003, .003, .003, .005, .007, .010, .012, .015, .015,
    .015, .015, .020, .020, .020, .025, .030, .050, .100, .120,
    .110, .100, .080, .060,
]
HOURLY_WEIGHTS_NORMAL = [
    .005, .005, .005, .005, .010, .015, .020, .025, .030, .030,
    .030, .030, .035, .035, .035, .035, .040, .045, .070, .080,
    .080, .075, .060, .040,
]

# ---------------------------------------------------------------------------
# Cache TTLs (seconds)
# ---------------------------------------------------------------------------
TTL_RAW_DATA = 3600          # 1 hour
TTL_FORECAST_DAILY = 1800    # 30 minutes

# ---------------------------------------------------------------------------
# XGBoost hyperparameters (shared by historical + adaptive)
# ---------------------------------------------------------------------------
XGB_PARAMS = dict(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric="mae",
)


def load_known_actuals() -> dict[str, float]:
    """Days corrected by hand, such as {"2026-03-01": 512000}. The file is optional."""
    if not KNOWN_ACTUALS_PATH.exists():
        return {}
    try:
        return {day: float(value) for day, value in json.loads(KNOWN_ACTUALS_PATH.read_text(encoding="utf-8")).items()}
    except (ValueError, TypeError, AttributeError) as e:
        log.error("%s cannot be read, so no day is corrected: %s", KNOWN_ACTUALS_PATH.name, e)
        return {}
