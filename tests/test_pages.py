"""Opens every page like a visitor would, in both languages."""

from __future__ import annotations

from itertools import pairwise

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from core import ai, config, forecast, model
from utils.i18n import T

PAGES = {"home": "views/home.py", "today": "views/today.py", "assistant": "views/assistant.py", "upload": "views/upload.py"}


_done: dict = {}


@pytest.fixture(autouse=True)
def share_the_slow_parts(monkeypatch):
    """Every test starts empty, so the same model would be trained again 60 times."""
    def remember(function):
        def wrapped(*args):
            key = (function.__name__, *(
                (len(a), a[config.TARGET_RAW].sum()) if isinstance(a, pd.DataFrame)
                else str(a) if isinstance(a, (str, pd.Timestamp))
                else id(a)
                for a in args))
            if key not in _done:
                _done[key] = (function(*args), args)  # keeps the arguments, so an id is never used twice
            return _done[key][0]

        return wrapped

    train = model.train_models
    monkeypatch.setattr(model, "train_models", lambda daily: remember(train)(daily, config.cairo_today()))
    monkeypatch.setattr(forecast, "run_forecast", remember(forecast.run_forecast))


def open_page(name: str, lang: str = "en", theme: str = "dark") -> AppTest:
    app = AppTest.from_file(str(config.APP_ROOT / "Home.py"), default_timeout=60)
    app.session_state["lang"] = lang
    app.session_state["theme"] = theme
    app.run()
    if name != "home":
        app.switch_page(PAGES[name]).run()
    assert not app.exception, app.exception
    return app


def words(app: AppTest) -> str:
    parts = [*app.title, *app.header, *app.markdown, *app.caption, *app.info, *app.warning, *app.error, *app.success]
    return "\n".join([str(p.value) for p in parts] + [f"{m.label} {m.value} {m.delta}" for m in app.metric])


def button(app: AppTest, label: str):
    return next(b for b in app.button if b.label == label)


@pytest.mark.parametrize("theme", ["dark", "light"])
@pytest.mark.parametrize("lang", ["en", "ar"])
@pytest.mark.parametrize("name", PAGES)
def test_every_page_opens(name, lang, theme):
    app = open_page(name, lang, theme)
    title = {"home": "app_title", "today": "today_title", "assistant": "assistant_title", "upload": "upload_title"}[name]
    assert app.title[0].value == T[lang][title]
    assert not app.error
    assert "nan" not in words(app).lower().split()


def test_arabic_is_the_first_language_and_can_be_changed():
    app = AppTest.from_file(str(config.APP_ROOT / "Home.py"), default_timeout=60).run()
    assert app.title[0].value == T["ar"]["app_title"]
    button(app, "English").click().run()
    assert app.title[0].value == T["en"]["app_title"]
    assert T["en"]["tagline_sample"] in words(app)


def test_the_address_can_ask_for_english():
    app = AppTest.from_file(str(config.APP_ROOT / "Home.py"), default_timeout=60)
    app.query_params["lang"] = "en"
    assert app.run().title[0].value == T["en"]["app_title"]
    app = AppTest.from_file(str(config.APP_ROOT / "Home.py"), default_timeout=60)
    app.query_params["lang"] = "<script>"
    assert app.run().title[0].value == T["ar"]["app_title"]


@pytest.mark.parametrize("moment", ["2027-01-01 00:05", "2027-01-02 00:05", "2026-12-31 23:59", "2026-03-10 20:00"])
@pytest.mark.parametrize("name", ["home", "today", "assistant"])
def test_the_edges_of_the_day_and_the_year(at, name, moment):
    at(moment)
    text = words(open_page(name))
    assert "inf" not in text.split() and "nan" not in text.lower().split()


def test_ramadan_shows_on_the_day(at):
    at("2026-03-16 20:00")
    text = words(open_page("today"))
    assert "Day 26 of Ramadan, stage 3" in text and "night 27" in text
    at("2026-07-16 20:00")
    assert "Ramadan" not in words(open_page("today"))


def test_an_unreadable_file_never_looks_like_zero_donations():
    config.HISTORY_FILES[1].write_text("a,b\n1,2\n", encoding="utf-8")
    for name in ("home", "today", "assistant"):
        assert T["en"]["no_data"] in words(open_page(name))


def test_a_short_history_says_why_there_is_no_forecast():
    days = pd.date_range(end="2026-12-30", periods=40)
    pd.DataFrame({"date": days, "amount_egp": 100_000.0}).to_csv(config.HISTORY_FILES[1], index=False)
    assert T["en"]["model_not_ready"] in words(open_page("today"))


def test_admin_tools_need_the_pin(monkeypatch):
    assert not [e for e in open_page("home").expander if e.label == T["en"]["admin_tools"]]
    monkeypatch.setenv("ADMIN_PIN", "4321")
    monkeypatch.setattr("time.sleep", lambda _s: None)
    app = open_page("home")
    app.text_input[0].set_value("1234")
    button(app, T["en"]["admin_unlock"]).click().run()
    assert T["en"]["admin_wrong"] in words(app)
    assert T["en"]["admin_retrain"] not in [b.label for b in app.button]
    app.text_input[0].set_value("4321")
    button(app, T["en"]["admin_unlock"]).click().run()
    button(app, T["en"]["admin_retrain"]).click().run()
    assert T["en"]["admin_done"] in words(app)
    assert not config.MODEL_CACHE_PATH.exists()


# ---------------------------------------------------------------------------
# Assistant
# ---------------------------------------------------------------------------
def test_without_a_key_the_answers_are_ready():
    app = open_page("assistant")
    assert [e.label for e in app.expander] == [T["en"][q] for q in ("q_today", "q_yesterday", "q_year", "q_accuracy")]
    assert not app.chat_input


def test_a_chat(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    asked = []
    monkeypatch.setattr(ai, "ask", lambda provider, key, system, messages, **_: asked.append((system, messages)) or "Fine.")
    app = open_page("assistant")
    assert config.DEFAULT_MODELS["anthropic"] in words(app)
    app.chat_input[0].set_value("How is today?").run()
    assert [m.markdown[0].value for m in app.chat_message] == ["How is today?", "Fine."]
    for n in range(12):
        app.chat_input[0].set_value(f"Question {n}").run()
    system, messages = asked[-1]
    assert "made-up sample data" in system and "Today's forecast" in system
    assert messages[0]["role"] == "user" and messages[-1]["content"] == "Question 11" and len(messages) == 11
    assert all(a["role"] != b["role"] for a, b in pairwise(messages))
    button(app, T["en"]["assistant_clear"]).click().run()
    assert not app.chat_message


def test_a_long_chat_stops(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(ai, "ask", lambda *a, **k: "Fine.")
    app = open_page("assistant")
    app.session_state["chat"] = [{"role": r, "content": "x"} for _ in range(20) for r in ("user", "assistant")]
    app.run()
    assert app.chat_input[0].disabled and T["en"]["assistant_limit"] in words(app)


def test_a_broken_key_falls_back_until_it_changes(monkeypatch):
    def broken(*_a, **_k):
        raise ai.KeyProblem("401 invalid key sk-secret")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "old")
    monkeypatch.setattr(ai, "ask", broken)
    app = open_page("assistant")
    app.chat_input[0].set_value("Hello").run()
    assert T["en"]["assistant_key_problem"] in words(app) and "sk-secret" not in words(app)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "new")
    app.run()
    assert app.chat_input


def test_a_bad_moment_keeps_the_chat(monkeypatch):
    def busy(*_a, **_k):
        raise ai.AIProblem("timeout")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(ai, "ask", busy)
    app = open_page("assistant")
    app.chat_input[0].set_value("Hello").run()
    assert T["en"]["assistant_error"] in words(app) and app.chat_input


# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------
def upload(app: AppTest, name: str, text: str) -> AppTest:
    app.file_uploader[0].set_value((name, text.encode("utf-8"), "text/csv")).run()
    assert not app.exception, app.exception
    return app


def donations(days: int, date_format: str = "%Y-%m-%d", amount: str = "{}") -> str:
    dates = pd.date_range(end="2026-12-30", periods=days)
    rows = [f'{d.strftime(date_format)},"{amount.format(1000 + 100 * (i % 7))}"' for i, d in enumerate(dates)]
    return "Paid on,Donation\n" + "\n".join(rows) + "\n"


@pytest.mark.parametrize("lang", ["en", "ar"])
def test_the_sample_button_goes_all_the_way(lang):
    app = open_page("upload", lang)
    button(app, T[lang]["upload_sample"]).click().run()
    assert not app.exception
    assert [m.label for m in app.metric] == [T[lang][k] for k in ("upload_total", "upload_average", "upload_miss")]
    app.radio(key="up_horizon").set_value(365).run()
    app.checkbox(key="up_compare").check().run()
    assert not app.exception and T[lang]["upload_far"] in words(app)


def test_a_file_with_commas_and_day_first_dates():
    app = upload(open_page("upload"), "gifts.csv", donations(150, "%d/%m/%Y", "{:,} EGP"))
    assert [s.value for s in app.selectbox] == ["Paid on", "Donation"]
    assert "150 days, from 2026-08-03 to 2026-12-30." in words(app)
    average = next(m.value for m in app.metric if m.label == T["en"]["upload_average"])
    assert 1.0 <= float(average.removesuffix("K")) <= 1.6


def test_choices_belong_to_one_file():
    app = upload(open_page("upload"), "a.csv", donations(120))
    app.checkbox[0].check().run()
    assert next(m.value for m in app.metric if m.label == T["en"]["upload_average"]).endswith("M")
    upload(app, "b.csv", donations(130))
    assert not app.checkbox[0].value
    assert next(m.value for m in app.metric if m.label == T["en"]["upload_average"]).endswith("K")


@pytest.mark.parametrize(("name", "text", "key"), [
    ("empty.csv", "", "upload_empty"), ("x.xlsx", "not a workbook", "upload_unreadable"),
    ("names.csv", "name,city\nMona,Cairo\nKarim,Giza\n", "upload_pick_columns"),
])
def test_files_that_do_not_work_say_so(name, text, key):
    assert T["en"][key] in words(upload(open_page("upload"), name, text))


def test_a_short_file_says_how_much_is_missing():
    assert T["en"]["upload_too_short"].format(n=60, need=104) in words(upload(open_page("upload"), "s.csv", donations(60)))


def test_left_out_rows_are_counted():
    text = donations(150) + "soon,100\n2026-12-30,abc\n2026-12-30,-5\n"
    said = words(upload(open_page("upload"), "g.csv", text))
    assert "Left out 3 rows: 1 without a usable date, 1 without a usable amount, 1 zero or negative." in said


def test_the_ai_choice_can_be_wrong_without_harm(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(ai, "ask", lambda *a, **k: '{"date_col": "nope", "amount_col": "os.system"}')
    app = upload(open_page("upload"), "a.csv", donations(120))
    button(app, T["en"]["upload_ai_run"]).click().run()
    assert T["en"]["upload_ai_failed"] in words(app) and app.metric
    monkeypatch.setattr(ai, "ask", lambda *a, **k: '{"date_col": "Paid on", "amount_col": "Donation", "multiply_by": 1000}')
    button(app, T["en"]["upload_ai_run"]).click().run()
    assert T["en"]["upload_ai_done"] in words(app) and app.checkbox[0].value
