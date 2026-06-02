"""Central configuration. All constants from the v3 notebook live here.

Secrets are loaded from environment variables (via python-dotenv locally,
st.secrets in Streamlit Cloud). Never hardcode credentials.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv(override=True)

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
# Secrets / environment.
#
# Read at module import for fast path, but ALSO exposed as functions so pages
# can call get_anthropic_key() to fetch the current .env value without needing
# a Streamlit restart after editing .env.
# ---------------------------------------------------------------------------
METABASE_URL = _get_secret("METABASE_URL")
# Reject plaintext HTTP — Metabase credentials POST in the request body and
# would leak on the wire. If the URL is set but uses http://, log loudly and
# blank it out so the rest of the app degrades to "Metabase unreachable"
# rather than silently shipping credentials in cleartext.
if METABASE_URL and not METABASE_URL.lower().startswith("https://"):
    import logging
    logging.getLogger(__name__).error(
        "METABASE_URL must use https:// (got %r). Refusing to send "
        "credentials over plaintext. Update .env and restart.",
        METABASE_URL,
    )
    METABASE_URL = ""
METABASE_USERNAME = _get_secret("METABASE_USERNAME")
METABASE_PASSWORD = _get_secret("METABASE_PASSWORD")
ANTHROPIC_API_KEY = _get_secret("ANTHROPIC_API_KEY")
OPENAI_API_KEY = _get_secret("OPENAI_API_KEY")
ADMIN_PIN = _get_secret("ADMIN_PIN")


def get_anthropic_key() -> str:
    """Fresh read of ANTHROPIC_API_KEY — re-loads .env each call so the user
    can paste a new key into .env and click around without restarting."""
    load_dotenv(override=True)
    return _get_secret("ANTHROPIC_API_KEY")


def get_openai_key() -> str:
    """Fresh read of OPENAI_API_KEY — same pattern as get_anthropic_key()."""
    load_dotenv(override=True)
    return _get_secret("OPENAI_API_KEY")


def get_crm_question_ids() -> tuple[int, int]:
    """Return the (today, yesterday) Metabase question IDs for CRM channels.
    Both default to 0 when not configured — that signals the Adahi page to
    hide the CRM section instead of throwing."""
    load_dotenv(override=True)
    def _intify(v: str | None) -> int:
        try:
            return int(str(v).strip() or "0")
        except (TypeError, ValueError):
            return 0
    return _intify(_get_secret("CRM_Q_TODAY")), _intify(_get_secret("CRM_Q_YESTERDAY"))


def get_llm_provider() -> tuple[str, str]:
    """Detect which LLM provider is active by looking at the configured key.

    Returns (provider, key) where provider is 'openai' | 'anthropic' | ''.
    Priority: OPENAI_API_KEY wins if both are set, since users typically
    only set one at a time and the explicit OpenAI var signals intent.
    """
    load_dotenv(override=True)
    oai = _get_secret("OPENAI_API_KEY")
    ant = _get_secret("ANTHROPIC_API_KEY")
    # Auto-detect by key prefix if the user pasted an OpenAI key into the
    # legacy ANTHROPIC_API_KEY slot (common while migrating).
    if oai and oai.strip():
        return "openai", oai.strip()
    if ant and ant.strip():
        if ant.strip().startswith("sk-ant-"):
            return "anthropic", ant.strip()
        # Anything else starting with sk- is almost certainly OpenAI
        # (sk-proj-..., sk-svcacct-..., sk-...)
        if ant.strip().startswith("sk-"):
            return "openai", ant.strip()
    return "", ""


def get_admin_pin() -> str:
    load_dotenv(override=True)
    return _get_secret("ADMIN_PIN")

# Use Question 117 (new SQL with final_amount_egp + program names + payment + geo)
QUESTION_ID = 117

# ---------------------------------------------------------------------------
# Paths (all relative to the app root, runtime-safe on Streamlit Cloud)
# ---------------------------------------------------------------------------
APP_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = APP_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "cache"
CHANNELS_DIR = CACHE_DIR / "channels"
LOGS_DIR = DATA_DIR / "logs"
EXPORTS_DIR = DATA_DIR / "exports"

for _d in (RAW_DIR, CACHE_DIR, CHANNELS_DIR, LOGS_DIR, EXPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Data source paths. Two patterns supported:
#   - "real" data lives under data/raw/ (gitignored) — bring your own
#   - "demo" data lives under data/demo/ (committed, synthetic) so anyone
#     who clones the repo can run the app immediately. The loader prefers
#     real data when present and falls back to the bundled demo.
_LEGACY_RAW = APP_ROOT.parent / "data" / "raw"
_LEGACY_CACHE = APP_ROOT.parent / "data" / "cache"
_DEMO_DIR = DATA_DIR / "demo"


def _first_existing(*candidates: Path) -> Path:
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


OLD_DATA_PATH = _first_existing(
    RAW_DIR / "old_website.xlsx",
    _LEGACY_RAW / "old_website.xlsx",
)
OLD_DATA_SHEET = _first_existing(
    RAW_DIR / "oldweb.csv",
    _LEGACY_RAW / "oldweb.csv",
    _DEMO_DIR / "oldweb.csv",   # bundled synthetic fallback
)
OLD_CACHE_PATH = _first_existing(
    CACHE_DIR / "old_website_clean.parquet",
    _LEGACY_CACHE / "old_website_clean.parquet",
)
NEW_DOWNLOAD_PATH = RAW_DIR / "new_website_live.csv"
MODEL_CACHE_PATH = CACHE_DIR / "models.pkl"
LOG_PATH = LOGS_DIR / "daily_prediction_log.csv"
SNAPSHOT_PATH = LOGS_DIR / "forecast_snapshots.csv"
BACKUPS_DIR = LOGS_DIR / "backups"
BACKUPS_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_OVERRIDE_PATH = CACHE_DIR / "config_override.json"
KNOWN_ACTUALS_PATH = CACHE_DIR / "known_actuals.json"

# ---------------------------------------------------------------------------
# Training windows & forecast horizon
# ---------------------------------------------------------------------------
DATA_CUTOFF = "2025-12-31"
TRAIN_END = "2025-11-30"
TRAIN_START: str | None = None
PREDICT_START = "2026-01-01"
PREDICT_END = "2026-12-31"
FORECAST_YEAR = 2026

# ---------------------------------------------------------------------------
# Ramadan & Eid Adha ranges (3 years)
# ---------------------------------------------------------------------------
RAMADAN_RANGES = [
    ("2024-03-11", "2024-04-09"),
    ("2025-03-01", "2025-03-30"),
    ("2026-02-19", "2026-03-20"),
]

EID_ADHA_RANGES = [
    ("2024-06-15", "2024-06-19"),
    ("2025-06-05", "2025-06-09"),
    ("2026-05-27", "2026-05-31"),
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
SPIKE_THRESHOLD = 3_000_000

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
# TV palette — emerald primary, kept analogous so brand identity flows
# through every chart. Roles (actual / predicted / 2024 / 2025) keep their
# semantic colours so users can still read charts at a glance.
# ---------------------------------------------------------------------------
TV = dict(
    bg="#0D0D0D",
    grid="#2A2A2A",
    text="#FFFFFF",
    # Brand primary — emerald green
    primary="#10B981",
    primary_dark="#059669",
    primary_light="#34D399",
    accent="#A7F3D0",
    # Chart role colours
    actual="#10B981",      # emerald (was cyan)
    predicted="#FBBF24",   # warm amber (a bit softer than gold)
    y2024="#60A5FA",       # sky blue
    y2025="#F59E0B",       # amber
    conf26="#10B981",      # emerald
    fore26="#6EE7B7",      # mint
    ramadan="#10B981",
    today="#F43F5E",       # rose
    lower="#FB923C",
    upper_c="#F43F5E",
    range_fill="#10B981",
    layla="#FDE68A",
    in_range="#10B981",
    out_range="#F43F5E",
    bar_s1="#34D399",      # light emerald
    bar_s2="#06B6D4",      # cyan (kept for stage contrast)
    bar_s3="#F43F5E",      # rose (final stretch)
    bar_conf="#10B981",
    lastyear="#C4B5FD",    # soft violet
    salmon="#FCA5A5",
)

# ---------------------------------------------------------------------------
# Cache TTLs (seconds)
# ---------------------------------------------------------------------------
TTL_RAW_DATA = 3600          # 1 hour
TTL_MODELS = 86_400          # 24 hours
TTL_FORECAST_DAILY = 1800    # 30 minutes
TTL_PROGRAM_AGG = 3600       # 1 hour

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


def load_config_overrides() -> dict:
    """Merge user-edited overrides from CONFIG_OVERRIDE_PATH onto defaults."""
    import json
    if not CONFIG_OVERRIDE_PATH.exists():
        return {}
    try:
        return json.loads(CONFIG_OVERRIDE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_config_overrides(overrides: dict) -> None:
    import json
    CONFIG_OVERRIDE_PATH.write_text(json.dumps(overrides, indent=2), encoding="utf-8")


def load_known_actuals() -> dict[str, float]:
    """Manually-patched daily actuals keyed by ISO date string."""
    import json
    if not KNOWN_ACTUALS_PATH.exists():
        return {}
    try:
        return json.loads(KNOWN_ACTUALS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_known_actuals(actuals: dict[str, float]) -> None:
    import json
    KNOWN_ACTUALS_PATH.write_text(json.dumps(actuals, indent=2), encoding="utf-8")
