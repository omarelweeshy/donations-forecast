"""The two AI providers, talking to a pretend server on this machine."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pandas as pd
import pytest

from core import ai, config

ANTHROPIC = {"id": "m1", "type": "message", "role": "assistant", "model": "x",
             "stop_reason": "end_turn", "stop_sequence": None,
             "content": [{"type": "thinking", "thinking": "hidden", "signature": "s"}, {"type": "text", "text": " Hello. "}],
             "usage": {"input_tokens": 1, "output_tokens": 1}}
OPENAI = {"id": "c1", "object": "chat.completion", "created": 1, "model": "x",
          "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": " Hello. "}}]}


@pytest.fixture
def server(monkeypatch):
    """Answers like the real services do and keeps every request."""
    seen: list[tuple[str, dict]] = []
    answer = {"status": 200, "body": None}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            body = answer["body"] or (ANTHROPIC if self.path.endswith("/messages") else OPENAI)
            data = json.dumps(body).encode()
            self.send_response(answer["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    web = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{web.server_port}"
    monkeypatch.setenv("ANTHROPIC_BASE_URL", base)
    monkeypatch.setenv("OPENAI_BASE_URL", f"{base}/v1")
    yield seen, answer
    web.shutdown()


QUESTION = [{"role": "user", "content": "How is today?"}]


def test_anthropic_request_and_answer(server):
    seen, _ = server
    assert ai.ask("anthropic", "test", "Rules", QUESTION) == "Hello."
    path, body = seen[0]
    assert path == "/v1/messages" and body["model"] == config.DEFAULT_MODELS["anthropic"]
    assert body["system"] == "Rules" and body["messages"] == QUESTION
    assert "temperature" not in body and body["max_tokens"] > 1500


def test_openai_request_and_answer(server):
    seen, _ = server
    assert ai.ask("openai", "test", "Rules", QUESTION) == "Hello."
    path, body = seen[0]
    assert path == "/v1/chat/completions" and body["model"] == config.DEFAULT_MODELS["openai"]
    assert body["messages"][0] == {"role": "system", "content": "Rules"} and "max_tokens" not in body


@pytest.mark.parametrize("provider", ["anthropic", "openai"])
@pytest.mark.parametrize(("status", "message", "kind"), [
    (401, "invalid x-api-key", ai.KeyProblem), (404, "model: old-model not found", ai.KeyProblem),
    (400, "Your credit balance is too low", ai.KeyProblem), (400, "messages: too long", ai.AIProblem),
])
def test_a_broken_key_is_told_apart_from_a_bad_moment(server, provider, status, message, kind):
    _, answer = server
    answer.update(status=status, body={"type": "error", "error": {"type": "e", "message": message}})
    with pytest.raises(kind):
        ai.ask(provider, "test", "Rules", QUESTION)


def test_an_empty_answer_is_a_problem(server):
    _, answer = server
    answer["body"] = ANTHROPIC | {"content": []}
    with pytest.raises(ai.AIProblem):
        ai.ask("anthropic", "test", "Rules", QUESTION)


TABLE = pd.DataFrame({
    "Donor": ["Mona Adel", "Karim Samy"], "Phone": ["01001234567", "01119876543"],
    "Email": ["mona@mail.test", "k@mail.test"],
    "National ID": ["29801010112345", "29902020212345"], "Paid on": ["03/04/2026", "04/04/2026"], "Total": ["1,200", "300"],
})


def test_names_phones_and_ids_never_leave_the_computer(server):
    seen, answer = server
    answer["body"] = ANTHROPIC | {"content": [{"type": "text", "text": '{"date_col": "Paid on", "amount_col": "Total"}'}]}
    ai.suggest_columns(TABLE, "monthly sheet", "anthropic", "test")
    sent = json.dumps(seen[0][1], ensure_ascii=False)
    for private in ("Mona", "Karim", "0100123", "0111987", "mail.test", "2980101", "2990202"):
        assert private not in sent
    for useful in ("Paid on", "03/04/2026", "Total", "1,200", "Phone", "monthly sheet"):
        assert useful in sent


@pytest.mark.parametrize(("reply", "expected"), [
    ('Sure!\n```json\n{"date_col": "Paid on", "amount_col": "Total", "day_first": true, "multiply_by": 1000}\n```',
     {"date_col": "Paid on", "amount_col": "Total", "day_first": True, "multiply_by": 1000.0}),
    ('{"date_col": "Paid on", "amount_col": "Total", "day_first": "maybe", "multiply_by": 999999}',
     {"date_col": "Paid on", "amount_col": "Total", "day_first": None, "multiply_by": 1.0}),
    ('{"date_col": "Paid on", "amount_col": "Paid on"}', None),
    ('{"date_col": "__class__", "amount_col": "Total"}', None),
    ('{"date_col": null, "amount_col": "Total"}', None),
    ("I cannot tell.", None),
    ("{broken", None),
    ("{broken}", None),
])
def test_only_real_columns_are_accepted(monkeypatch, reply, expected):
    monkeypatch.setattr(ai, "ask", lambda *a, **k: reply)
    assert ai.suggest_columns(TABLE, "", "openai", "test") == expected


def test_which_key_and_model_are_used(monkeypatch):
    assert config.get_llm_provider() == ("", "")
    monkeypatch.setenv("ANTHROPIC_API_KEY", " a ")
    assert config.get_llm_provider() == ("anthropic", "a")
    monkeypatch.setenv("OPENAI_API_KEY", "o")
    assert config.get_llm_provider() == ("openai", "o")
    monkeypatch.setenv("OPENAI_MODEL", "another-model")
    assert config.get_llm_model("openai") == "another-model"
    assert config.get_llm_model("anthropic") == config.DEFAULT_MODELS["anthropic"]


def test_only_this_projects_env_file_is_read(monkeypatch, tmp_path):
    config.ENV_PATH.write_text("ADMIN_PIN=4321\n", encoding="utf-8")
    assert config.get_admin_pin() == "4321"
    monkeypatch.delenv("ADMIN_PIN")
    (tmp_path / "app").mkdir()
    monkeypatch.chdir(tmp_path / "app")
    config.ENV_PATH.rename(tmp_path / ".env.moved")
    (tmp_path / ".env").write_text("ADMIN_PIN=9999\n", encoding="utf-8")
    monkeypatch.setattr(config, "ENV_PATH", tmp_path / "app" / ".env")
    assert config.get_admin_pin() == ""
