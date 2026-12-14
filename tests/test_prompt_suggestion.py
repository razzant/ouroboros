"""One suggestion per direct web turn through the actual subscription transport and usage store."""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from ouroboros import config, llm_claudexor, prompt_suggestion, usage_store
from ouroboros.gateway.router import collect_routes
from ouroboros.project_dialogue import build_owner_message_ref
from ouroboros.task_results import load_task_result, write_task_result
from supervisor.message_ingress import log_chat
from tests._client_contract import assert_bound
from tests._native_model_testing import Gateway, MODEL, MODEL_ACCOUNTS_KEY, result

PATH = "/api/chat/suggestion"
REQUEST = {"task_id": "turn", "chat_id": 1, "client_message_id": "sent"}
ASK = "Why is the test slow?"
ANSWER = "The test waits for a new browser on every case."
HINT = "Can we reuse the browser?"


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(config.SETTINGS_PATH))
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "")
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"light": "account-a"}))
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    stub = Gateway([{**result(), "message": {"role": "assistant", "content": HINT}}])
    monkeypatch.setattr(llm_claudexor, "ensure_owned_gateway", lambda **kw: stub)
    return stub


def turn(root, *, source="web", model=MODEL, ask=ASK, **changes):
    row = log_chat("in", 1, 0, ask, source=source, client_message_id="sent", drive_root=root, require_write=True)
    ref = build_owner_message_ref(chat_id=1, client_message_id="sent", ts=row["ts"], text=ask)
    fields = dict(_is_direct_chat=True, origin_message_ref=ref, result=ANSWER, chat_id=1, root_task_id="turn",
                  terminal_origin="model_final", root_phase_checkpoint={"post_task_synthesis": "completed"},
                  model_execution={"source": "usable_solve_response", "used_model": model, "used_local": False})
    write_task_result(root, "turn", changes.pop("status", "completed"), **{**fields, **changes})


def test_only_the_sending_room_can_request_one_accounted_preview(tmp_path, engine):
    turn(tmp_path)
    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    with TestClient(app) as client:
        for bad in [{}, {**REQUEST, "draft": "private"}, {**REQUEST, "task_id": "../other"}]:
            assert assert_bound("POST " + PATH, client.post(PATH, json=bad)) == "ErrorResponse"
        for other in [{"chat_id": 2}, {"client_message_id": "other"}]:
            assert client.post(PATH, json={**REQUEST, **other}).json() == {"suggestion": ""}
        assert not engine.creates
        response = client.post(PATH, json=REQUEST)
        assert assert_bound("POST " + PATH, response) == "PromptSuggestionResponse"
        assert response.json() == {"suggestion": HINT}
        assert client.post(PATH, json=REQUEST).json() == {"suggestion": ""}
    assert len(engine.creates) == 1
    request = engine.uploads[0][0]
    assert request["account"] == {"mode": "pin", "profileId": "account-a"}
    assert not request.get("tools") and request["source"] == "codex"
    text = request["messages"][0]["content"]
    assert ASK in text and ANSWER in text
    with usage_store.read(tmp_path) as txn:
        assert len(txn.task_attempt_page("turn", "prompt_suggestion", limit=2)) == 1
    saved = load_task_result(tmp_path, "turn")
    assert saved["result"] == ANSWER and saved["status"] == "completed"
    assert (saved["prompt_tokens"], saved["completion_tokens"]) == (20, 7)


def suggest(root):
    return prompt_suggestion.suggest(root, **REQUEST, deadline=time.time() + 5)


@pytest.mark.parametrize("changes", [
    {"wake_silent": True, "owner_message_sent": True}, {"reason_code": "owner_requested_finalization"},
    {"cancel_origin": {"source": "http_single", "stop_policy": "immediate"}},
    {"status": "failed"}, {"terminal_origin": "host_notice"}, {"_is_direct_chat": False},
    {"parent_task_id": "another"}, {"source": "telegram"}, {"model": "openai::another"},
    {"model": "claudexor@other::codex=exact-model"}, {"model": "claudexor::another=exact-model"},
])
def test_no_other_turn_can_generate_a_suggestion(tmp_path, engine, changes):
    turn(tmp_path, **changes)
    assert not suggest(tmp_path)
    assert not engine.uploads


def test_a_different_light_provider_never_receives_the_turn(tmp_path, engine, monkeypatch):
    turn(tmp_path)
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "openai::other")
    monkeypatch.setattr(prompt_suggestion, "short_light_text", lambda *a, **kw: pytest.fail("unexpected call"))
    assert not suggest(tmp_path)


def test_preview_bounds_quoted_input_and_preserves_a_unicode_line(tmp_path, engine):
    turn(tmp_path, ask=ASK + "a" * 8000, result="b" * 8000 + ANSWER)
    line = "Et la suite\u00a0? 👩\u200d💻"
    engine.results[0]["message"]["content"] = line
    assert suggest(tmp_path) == line
    text = engine.uploads[0][0]["messages"][0]["content"]
    assert ASK in text and ANSWER in text and text.count("omitted for this suggestion") == 2
    assert len(text) < 9000


def test_quoted_text_is_decoded_before_it_reaches_the_draft(tmp_path, engine):
    turn(tmp_path)
    engine.results[0]["message"]["content"] = json.dumps(HINT)
    assert suggest(tmp_path) == HINT


@pytest.mark.parametrize("line", [
    '""', '" "', "''", '"/status"', "/panic", json.dumps("\ufeff/panic"), "one\ntwo", "x" * 121, "one\0two",
    "a\u202eb", "a\U000e0061b",
])
def test_ignore_unusable_lines(tmp_path, engine, line):
    turn(tmp_path)
    engine.results[0]["message"]["content"] = line
    assert not suggest(tmp_path)
    assert len(engine.creates) == 1


def test_timed_out_browser_and_duplicate_never_take_a_second_attempt(tmp_path, engine, monkeypatch):
    turn(tmp_path)
    entered, finish = threading.Event(), threading.Event()
    create = engine.create_model_operation

    def slow(*args, **kwargs):
        entered.set()
        assert finish.wait(5)
        return create(*args, **kwargs)

    monkeypatch.setattr(engine, "create_model_operation", slow)
    monkeypatch.setattr(config, "PROMPT_SUGGESTION_TIMEOUT_SEC", 0.5)
    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    with TestClient(app) as client:
        try:
            assert client.post(PATH, json=REQUEST).json() == {"suggestion": ""}
            assert entered.is_set() and not suggest(tmp_path)
        finally:
            finish.set()
    assert len(engine.creates) == 1
    assert not suggest(tmp_path)


def test_accepted_operation_still_observes_preview_deadline(tmp_path, engine, monkeypatch):
    turn(tmp_path)
    # The operation has been created but its first poll still sees it running.
    deadline = time.time() + 10
    engine.pending = True
    monkeypatch.setattr(prompt_suggestion, "time", SimpleNamespace(
        time=lambda: deadline + 1 if engine.creates else deadline - 10))
    read = engine.get_model_operation

    def eventually_finishes(*args, **kwargs):
        engine.pending = False
        return read(*args, **kwargs)

    monkeypatch.setattr(engine, "get_model_operation", eventually_finishes)
    assert prompt_suggestion.suggest(tmp_path, **REQUEST, deadline=deadline) == ""
    assert engine.cancels == [("op-0", "host_cancelled")]
    with usage_store.read(tmp_path) as txn:
        [attempt] = txn.task_attempt_page("turn", "prompt_suggestion", limit=2)
    assert attempt["state"] == "unresolved"
    assert load_task_result(tmp_path, "turn")["cost_final"] is False
    assert not suggest(tmp_path) and len(engine.creates) == 1
