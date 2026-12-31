"""Both languages say the same things, and the README tells the truth."""

from __future__ import annotations

import re
import string
import tomllib

import pytest

from core import config
from core.upload_forecast import FIRST_USABLE_DAY, MIN_USABLE_DAYS, TEST_DAYS
from utils.i18n import T

ROOT = config.APP_ROOT
SOURCES = [p for folder in ("core", "utils", "views") for p in (ROOT / folder).glob("*.py")] + [ROOT / "Home.py"]
CODE = "\n".join(p.read_text(encoding="utf-8") for p in SOURCES if p.name != "i18n.py")
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_both_languages_have_the_same_keys():
    assert set(T["ar"]) == set(T["en"])


@pytest.mark.parametrize("key", sorted(T["en"]))
def test_each_text_is_complete_in_both_languages(key):
    english, arabic = T["en"][key], T["ar"][key]
    fields = [sorted(f for _, f, _, _ in string.Formatter().parse(text) if f) for text in (english, arabic)]
    assert fields[0] == fields[1], "the same numbers go into both"
    assert re.search(r"[\u0600-\u06ff]", arabic) or key == "day_month"
    assert "—" not in english + arabic


def test_every_text_is_used_and_every_used_text_exists():
    made = {f"feature_{name}" for name in config.FEATURES} | {f"month_{n}" for n in range(1, 13)}
    named = set(re.findall(r"""["']([a-z][a-z0-9_]+)["']""", CODE)) | made
    assert not set(T["en"]) - named, "never shown"
    called = set(re.findall(r"""\bt\(["']([a-z0-9_]+)["']""", CODE))
    assert not called - set(T["en"]), "missing"


def test_readme_facts():
    assert f"{len(config.FEATURES)} features" in README
    assert f"{TEST_DAYS} days" in README
    assert str(MIN_USABLE_DAYS + FIRST_USABLE_DAY) in README
    for path in re.findall(r"`((?:core|utils|views|data|tests)/[\w./]*)`", README):
        assert (ROOT / path).exists(), path


def test_every_setting_is_documented():
    settings = set(re.findall(r'_get_secret\("([A-Z_]+)"\)', CODE)) | {"OPENAI_API_KEY", "ANTHROPIC_API_KEY",
                                                                      "OPENAI_MODEL", "ANTHROPIC_MODEL"}
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert settings == set(re.findall(r"^([A-Z_]+)=", example, re.MULTILINE))
    assert not re.search(r"^[A-Z_]+=.+", example, re.MULTILINE), "the example has no values"
    assert all(f"`{name}`" in README for name in settings)


def test_visitors_do_not_see_errors_or_send_statistics():
    settings = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert settings["client"]["showErrorDetails"] == "none"
    assert settings["browser"]["gatherUsageStats"] is False
