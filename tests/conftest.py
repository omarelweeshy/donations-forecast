"""Every test runs offline, without the real .env, and on throwaway folders."""

from __future__ import annotations

import os
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

SECRETS = ("METABASE_URL", "METABASE_USERNAME", "METABASE_PASSWORD", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
           "OPENAI_MODEL", "ANTHROPIC_MODEL", "ADMIN_PIN")
for _name in SECRETS:
    os.environ[_name] = ""

import requests  # noqa: E402
import streamlit as st  # noqa: E402

from core import config, data_loader  # noqa: E402

NOW = datetime(2026, 12, 31, 14, 30, tzinfo=ZoneInfo("Africa/Cairo"))


@pytest.fixture(autouse=True)
def sealed(tmp_path, monkeypatch):
    """No network, no real files, no leftovers from another test, and a fixed clock."""
    raw, cache = tmp_path / "raw", tmp_path / "cache"
    raw.mkdir()
    cache.mkdir()
    monkeypatch.setattr(config, "ENV_PATH", tmp_path / ".env")
    monkeypatch.setattr(config, "RAW_DIR", raw)
    monkeypatch.setattr(config, "HISTORY_FILES", (raw / "old_website.xlsx", raw / "oldweb.csv"))
    monkeypatch.setattr(config, "LIVE_CSV_PATH", raw / "new_website_live.csv")
    monkeypatch.setattr(config, "LIVE_CACHE_PATH", cache / "new_website_clean.parquet")
    monkeypatch.setattr(config, "MODEL_CACHE_PATH", cache / "models.pkl")
    monkeypatch.setattr(config, "KNOWN_ACTUALS_PATH", cache / "known_actuals.json")
    for name in SECRETS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, "cairo_now", lambda: NOW)

    def no_network(*_a, **_k):
        raise requests.ConnectionError("tests are offline")

    monkeypatch.setattr(requests, "post", no_network)
    st.cache_data.clear()
    st.cache_resource.clear()
    data_loader._session_cache().clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


@pytest.fixture
def at(monkeypatch):
    """Moves the clock: at("2027-01-01 00:10")."""
    def move(moment: str) -> pd.Timestamp:
        now = datetime.fromisoformat(moment).replace(tzinfo=ZoneInfo("Africa/Cairo"))
        monkeypatch.setattr(config, "cairo_now", lambda: now)
        st.cache_data.clear()
        st.cache_resource.clear()
        return config.cairo_today()

    return move


@pytest.fixture(scope="session")
def sample_daily() -> pd.DataFrame:
    """Four made-up years, one row per day, up to 30 December 2026."""
    from data.demo.generate import history

    rows = history(datetime(2026, 12, 30).date())  # noqa: DTZ001
    return pd.DataFrame({"date": pd.to_datetime([d for d, _ in rows]), config.TARGET_RAW: [float(a) for _, a in rows]})
