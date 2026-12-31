"""One row per day out of the live feed, the history file or the sample."""

from __future__ import annotations

import json

import pandas as pd
import pytest
import requests
import streamlit as st

from core import config, data_loader


def live_feed(monkeypatch, csv: str, login: int = 200):
    """A pretend Metabase. Returns the list of calls it got."""
    calls = []

    class Reply:
        def __init__(self, status, body=b"", token=None):
            self.status_code, self.content, self._token = status, body, token
            self.text = body.decode("utf-8", "replace")

        def json(self):
            return {"id": self._token}

        def raise_for_status(self):
            if self.status_code >= 400:
                raise requests.HTTPError(str(self.status_code))

    def post(url, **kw):
        calls.append(url)
        if url.endswith("/api/session"):
            return Reply(login, b"no" if login != 200 else b"", "token")
        assert kw["headers"]["X-Metabase-Session"] == "token"
        return Reply(200, csv.encode("utf-8"))

    monkeypatch.setattr(config, "METABASE_URL", "https://metabase.test")
    monkeypatch.setattr(config, "METABASE_USERNAME", "someone")
    monkeypatch.setattr(config, "METABASE_PASSWORD", "not a real one")
    monkeypatch.setattr(requests, "post", post)
    return calls


FEED = ("date,status,final_amount_egp,program_name_ar\n"
        "2025-09-06T10:00:00Z,S,999,قبل النقل\n"           # before the move: history counts
        "2025-09-07T10:00:00Z,S,100,زكاة\n"
        "2025-09-07T21:30:00Z,S,\"1,000\",زكاة\n"          # 00:30 the next day in Cairo
        "2025-09-08T10:00:00Z,F,5000,زكاة\n"               # did not go through
        "2025-09-10T10:00:00Z,S,40,صدقة\n")


def test_sample_data_ends_yesterday_and_says_so():
    daily = data_loader.load_daily()
    assert data_loader.is_sample()
    assert daily["date"].max() == pd.Timestamp("2026-12-30")
    assert daily["date"].diff().dropna().eq(pd.Timedelta(days=1)).all()
    assert (daily[config.TARGET_RAW] > 0).all()
    assert data_loader.metabase_status() == (False, "sample_data")


def test_live_feed_and_history_are_joined_without_counting_twice(monkeypatch):
    config.HISTORY_FILES[1].write_text("date,amount_egp\n2025-09-05,10\n2025-09-06,20\n2025-09-07,7000\n",
                                       encoding="utf-8")
    live_feed(monkeypatch, FEED)
    daily = data_loader.load_daily().set_index("date")[config.TARGET_RAW]
    assert daily.index.strftime("%m-%d").tolist() == ["09-05", "09-06", "09-07", "09-08", "09-09", "09-10"]
    assert daily.tolist() == [10, 20, 100, 1000, 0, 40]
    assert not data_loader.is_sample()
    assert data_loader.load_new_website()["program_name_ar"].iloc[-1] == "صدقة"


def test_one_login_is_reused(monkeypatch):
    calls = live_feed(monkeypatch, FEED)
    data_loader.fetch_question_csv()
    data_loader.fetch_question_csv()
    data_loader.metabase_status()
    assert sum(url.endswith("/api/session") for url in calls) == 1


def test_a_refused_login_is_reported_without_details(monkeypatch):
    live_feed(monkeypatch, FEED, login=401)
    assert data_loader.metabase_status() == (False, "metabase_login_failed")
    data_loader.clear_session()
    monkeypatch.setattr(requests, "post", lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError("down")))
    assert data_loader.metabase_status() == (False, "metabase_unreachable")


def test_the_last_download_is_used_while_metabase_is_down(monkeypatch):
    live_feed(monkeypatch, FEED)
    assert len(data_loader.load_new_website()) == 4
    data_loader.refresh()
    data_loader.clear_session()
    monkeypatch.setattr(requests, "post", lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError("down")))
    assert len(data_loader.load_new_website()) == 4


def test_refresh_reads_the_source_again(monkeypatch):
    live_feed(monkeypatch, FEED)
    assert data_loader.load_daily()[config.TARGET_RAW].sum() == 1140
    live_feed(monkeypatch, FEED + "2025-09-11T10:00:00Z,S,60,صدقة\n")
    assert data_loader.load_daily()[config.TARGET_RAW].sum() == 1140
    data_loader.refresh()
    assert data_loader.load_daily()[config.TARGET_RAW].sum() == 1200


def test_history_from_excel_with_old_names(monkeypatch):
    pd.DataFrame({"Created At": ["13/04/2026", "03/04/2026", "04/04/2026"], "Total Amount": ["1,200", "300", "50"],
                  "Status": [1, 1, 0]}).to_excel(config.HISTORY_FILES[0], index=False)
    history = data_loader.load_old_website()
    assert history["date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-04-13", "2026-04-03"]
    assert history["amount_egp"].sum() == 1500


@pytest.mark.parametrize("content", ["name,city\na,b\n", "", "date,amount_egp\n"])
def test_a_wrong_history_file_shows_nothing_instead_of_the_sample(content):
    config.HISTORY_FILES[1].write_text(content, encoding="utf-8")
    assert not data_loader.is_sample()
    assert data_loader.load_daily().empty


def test_a_corrected_day_keeps_every_day_in_the_table():
    config.HISTORY_FILES[1].write_text("date,amount_egp\n2026-12-01,10\n2026-12-02,20\n", encoding="utf-8")
    config.KNOWN_ACTUALS_PATH.write_text(json.dumps({"2026-12-02": 25, "2026-12-05": 40}), encoding="utf-8")
    assert data_loader.load_daily()[config.TARGET_RAW].tolist() == [10, 25, 0, 0, 40]
    config.KNOWN_ACTUALS_PATH.write_text("[1, 2]", encoding="utf-8")
    st.cache_data.clear()
    assert data_loader.load_daily()[config.TARGET_RAW].tolist() == [10, 20]


def test_today_so_far(at, monkeypatch):
    at("2026-12-31 08:00")
    early = data_loader.today_so_far()
    at("2026-12-31 23:00")
    late = data_loader.today_so_far()
    assert 0 < early[0] < late[0] and 0 < early[1] < late[1]

    config.HISTORY_FILES[1].write_text("date,amount_egp\n2026-12-30,10\n", encoding="utf-8")
    st.cache_data.clear()
    assert data_loader.today_so_far() is None  # a file says nothing about today


def test_today_is_the_day_in_cairo(at, monkeypatch):
    at("2025-09-08 00:45")
    live_feed(monkeypatch, FEED)
    assert data_loader.today_so_far() == (1000.0, 1)


def test_plain_http_is_refused(monkeypatch):
    import importlib

    monkeypatch.setenv("METABASE_URL", "http://metabase.test")
    try:
        assert importlib.reload(config).METABASE_URL == ""
    finally:
        monkeypatch.delenv("METABASE_URL")
        importlib.reload(config)
