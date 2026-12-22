"""Synthetic usage ledgers and actual sealed requests at the Context library boundary."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from ouroboros import context_attempt_reader, reader_context, usage_store
from ouroboros import usage_accounting as ua
from tests import _context_reports as captures
from tests._usage_store_testing import root, write_journal  # noqa: F401 - shared fixture


@pytest.fixture(autouse=True)
def local_tariff(monkeypatch):
    monkeypatch.setattr(ua, "estimate_cost_optional", lambda *args, **kwargs: 0.01)


def _ids(page):
    return [item["id"] for item in page["items"]]


def _import_attempts(root, count):
    initial = []
    for index in range(count):
        base = {"attempt_id": f"fixture-{index}", "model": "Fixture-Ω", "provider": "fixture", "kind": "attempt",
                "category": "consciousness" if index == 0 else "task", "task_id": f"task-{index}",
                "root_task_id": f"task-{index}", "reservation_upper_bound_usd": 1.0, "pricing_known": True}
        initial.append({**base, "state": "reserved"})
    write_journal(root, initial)
    with usage_store.hold(root, write=False) as txn:
        assert txn.marker()[1] == count


def test_history_metadata_search_and_stable_keyset(root, monkeypatch):
    _import_attempts(root, 12)
    monkeypatch.setattr(reader_context, "_PAGE_SIZE", 3)
    monkeypatch.setattr(reader_context, "_SCAN_SIZE", 4)
    first = reader_context.list_items(root, query="FIXTURE-ω")
    assert _ids(first) == ["fixture-11", "fixture-10", "fixture-9"]
    assert first["items"][0]["ts"] == "2026-01-01T00:00:00+00:00"
    assert first["next_cursor"]
    # A new physical row must not shift a previous cursor; a later transition
    # of an earlier row must not promote it to the top of the walk.
    captures._dispatch(root, "new-task")
    with usage_store.hold(root) as txn:
        previous = txn.attempt("fixture-0")
        txn.write({**previous, "state": "released"}, previous=previous)
    all_ids, cursor = _ids(first), first["next_cursor"]
    while cursor:
        page = reader_context.list_items(root, query="fixture-Ω", cursor=cursor)
        all_ids.extend(_ids(page))
        cursor = page["next_cursor"]
    assert all_ids == [f"fixture-{n}" for n in reversed(range(12))]
    for term in ("wake-up", "consciousness", "task-0", "fixture-0", "released"):
        assert _ids(reader_context.list_items(root, query=term)) == ["fixture-0"]
    assert reader_context.list_items(root, query="not in archive") == {"items": [], "next_cursor": ""}
    with pytest.raises(ValueError, match="cursor"):
        reader_context.list_items(root, query="different", cursor=first["next_cursor"])
    with pytest.raises(ValueError, match="cursor"):
        reader_context.list_items(root, cursor="!!not a cursor!!")


def test_history_spans_attempt_review_wake_child_failure_and_receipts(root, monkeypatch):
    old = captures._scope
    monkeypatch.setattr(captures, "_scope", lambda drive, task: dataclasses.replace(
        old(drive, task), root_task_id="root", parent_task_id="root", billing_group_id="root"
    ) if task == "child" else old(drive, task))
    child = captures._dispatch(root, "child")["attempt_id"]
    review = captures._dispatch(root, "wave", category="commit_review_review")["attempt_id"]
    wake = captures._dispatch(root, "alarm", category="consciousness")["attempt_id"]
    failed, answered = captures._rejected_then_answered(root, "retried", monkeypatch)
    receipt = ua.record_received_attempt(ua.AttemptRequest(
        model="realtime", provider="openai", task_id="call", drive_root=root, source="live_connection_usage"),
        {"prompt_tokens": 30}, cost_usd=0.01).attempt_id
    session = ua.record_subscription_session("fixture-session", drive_root=root, route="fixture", task_id="seat")
    assert _ids(reader_context.list_items(root)) == [session, receipt, answered, failed, wake, review, child]
    assert _ids(reader_context.list_items(root, query="subagent child")) == [child]
    assert _ids(reader_context.list_items(root, query="commit review wave")) == [review]
    assert _ids(reader_context.list_items(root, query="failed retried")) == [failed]
    assert "summarize this" in reader_context.read_item(root, failed)["text"]
    for attempt in (child, review, wake):
        assert "summarize this" in reader_context.read_item(root, attempt)["text"]
    missing = reader_context.read_item(root, receipt)
    assert not missing["text"] and "usage receipt" in missing["notice"]
    opaque_session = reader_context.read_item(root, session)
    assert not opaque_session["text"] and "one physical model request" in opaque_session["notice"]


def test_sparse_search_can_continue_without_repeating_a_scan(root, monkeypatch):
    _import_attempts(root, 12)
    monkeypatch.setattr(reader_context, '_SCAN_SIZE', 2)
    first = reader_context.list_items(root, query='task-0')
    assert first['items'] == [] and first['next_cursor']
    assert _ids(reader_context.list_items(root, query='task-0', cursor=first['next_cursor'])) == ['fixture-0']


def test_cut_and_cross_route_replays_keep_only_visible_tail(root):
    rows = [
        {'role': 'user', 'content': '<think>owner words</think>'},
        {'role': 'assistant', 'content': '<think>empty echo plan</think>Visible after switch.', 'reasoning_content': ''},
        {'role': 'assistant', 'content': '<think>cut draft</think>Visible draft.', 'reasoning': 'private field'},
        {'role': 'assistant', 'content': [{'type': 'output_text', 'text': '<think>prior plan</think>Visible tail.'}]},
        {'role': 'assistant', 'content': [{'type': 'text', 'text': '<think>early plan</think>Visible reply.'}]},
    ]
    payload = {'model': 'gpt-x', 'max_tokens': 32, 'messages': rows}
    attempt = captures._dispatch(root, 'cut-replay', payload=payload)
    text = reader_context.read_item(root, attempt['attempt_id'])['text']
    assert all(word in text for word in ('owner words', 'Visible draft.', 'Visible tail.', 'Visible reply.'))
    assert not any(word in text for word in ('cut draft', 'private field', 'prior plan', 'early plan'))
    assert 'empty echo plan' not in text and 'Visible after switch.' in text
    assert text.count('Ambiguous leading text withheld') == 4


def test_saved_custom_catalog_and_replayed_visible_narration(root):
    from ouroboros.openai_chat_custom import project_function_tools_to_openai_custom

    tools = project_function_tools_to_openai_custom([{
        'type': 'function', 'function': {'name': 'look_up', 'description': 'Read one entry.',
        'parameters': {'type': 'object', 'properties': {'entry_id': {'type': 'string'}}}},
    }]).wire_tools()
    call = {'type': 'custom', 'custom': {'name': 'look_up', 'input': '{"entry_id":"fixture"}'}}
    payload = {'model': 'gpt-x', 'max_tokens': 32, 'tools': tools, 'messages': [
        {'role': 'user', 'content': '<think>user markup</think>'},
        {'role': 'assistant', 'content': 'private replay\n</think>\nVisible words', 'tool_calls': [call]},
        {'role': 'assistant', 'content': '<think>hidden only</think>', 'tool_calls': [call]},
        {'role': 'assistant', 'content': '<think>literal example</think>', 'reasoning_content': 'private field',
         'tool_calls': [call]},
    ]}
    saved = captures._dispatch(root, 'custom', payload=payload)
    text = reader_context.read_item(root, saved['attempt_id'])['text']
    assert 'private replay' not in text and 'hidden only' not in text
    assert 'Ambiguous leading text withheld' in text and 'literal example' in text and 'private field' not in text
    assert 'user markup' in text and 'Visible words' in text and 'fixture' in text
    catalog = text.split('### Tools')[-1]
    assert all(word in catalog for word in ('look_up', 'Read one entry.', 'entry_id', 'grammar'))


def test_saved_document_reads_long_whole_input_and_only_its_displayable_parts(root, monkeypatch):
    token = "long fixture token with no provider-specific prefix"
    monkeypatch.setattr(reader_context.redaction, "configured_secret_values", lambda: (token,))
    long_text = "Owner begins\n\n" + "Привет | 9876543210 | context line\n" * 32_000 + "\nOwner ends"
    assert len(long_text.encode()) > 1024 * 1024
    payload = {
        "model": "gpt-x", "max_tokens": 32, "output": "THIS-ATTEMPT-OUTPUT",
        "api_key": "TOP-LEVEL-SECRET", "messages": [
            {"role": "system", "content": "Historical system words\n" + token},
            {"role": "user", "content": [{"type": "text", "text": long_text},
                                             {"type": "input_image", "image_url": "IMAGE-BYTES"}]},
            {"role": "assistant", "reasoning_content": "PRIVATE-REASONING", "content": "A previous visible answer",
             "tool_calls": [{"type": "function", "function": {"name": "browser_action",
                "arguments": json.dumps({"action": "fill", "selector": "#fixture", "value": "OPAQUE-FORM-VALUE"})}}]},
            {"type": "reasoning", "role": "assistant", "content": "PRIVATE-NATIVE-REASONING"},
            {"role": "tool", "content": "Earlier tool result"},
            {"role": "tool", "content": {"results": [{"text": "Earlier structured tool result",
                "encrypted_content": "PRIVATE-ENCRYPTED-CONTENT"}]}},
        ],
        "tools": [{"type": "function", "function": {"name": "inspect", "description": "Definition to read",
                   "parameters": {"type": "object", "properties": {"arg": {"type": "string"}}}}}],
    }
    attempt = captures._dispatch(root, "full-input", payload=payload)["attempt_id"]
    read = reader_context.read_item(root, attempt)
    text = read["text"]
    assert long_text in text
    expected = ["Historical system words", "Owner begins", "Owner ends", "A previous visible answer", "#fixture",
                "Earlier tool result", "Earlier structured tool result", "Definition to read", '"arg"']
    positions = [text.index(word) for word in expected]
    assert positions == sorted(positions)
    for absent in ("THIS-ATTEMPT-OUTPUT", "TOP-LEVEL-SECRET", "IMAGE-BYTES", "PRIVATE-REASONING",
                   "PRIVATE-NATIVE-REASONING", "PRIVATE-ENCRYPTED-CONTENT", "OPAQUE-FORM-VALUE", token):
        assert absent not in text
    assert "Private reasoning not shown" in text and "Non-text" in text
    assert "Some values were masked" in read["notice"]


@pytest.mark.parametrize("wire, expected, private", [
    ({"system": [{"type": "text", "text": "native-system"}], "messages": [
         {"role": "user", "content": "native-user"},
         {"role": "assistant", "content": [{"type": "thinking", "thinking": "native-private"},
            {"type": "text", "text": "native-answer"}, {"type": "tool_use", "name": "inspect", "input": {"n": 2}}]},
         {"role": "user", "content": [{"type": "tool_result", "content": [{"type": "text", "text": "native-result"}]}]}],
      "tools": [{"name": "native-tool", "input_schema": {"type": "object"}}]},
     ["native-system", "native-user", "native-answer", '"n": 2', "native-result", "native-tool"], "native-private"),
    ({"instructions": "response-instructions", "input": [
         {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "response-user"}]},
         {"type": "reasoning", "summary": [{"type": "summary_text", "text": "response-private"}]},
         {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "previous-response"}]},
         {"type": "function_call", "name": "inspect", "arguments": '{"prior":  3}'},
         {"type": "function_call_output", "output": [{"type": "input_text", "text": "response-result"}]}],
      "tools": [{"type": "function", "name": "response-tool", "parameters": {"type": "object"}}]},
     ["response-instructions", "response-user", "previous-response", '{"prior":  3}', "response-result", "response-tool"],
     "response-private"),
])
def test_native_input_shapes_keep_order(root, wire, expected, private):
    # Seal the final wire shape using the production capture seam (no API calls).
    attempt = captures._dispatch(root, "native-shape", payload={"model": "gpt-x", "max_tokens": 20, **wire})
    text = reader_context.read_item(root, attempt["attempt_id"])["text"]
    positions = [text.index(word) for word in expected]
    assert positions == sorted(positions) and private not in text


def test_missing_or_unverified_request_stays_a_gap_without_migration(root, monkeypatch):
    write_journal(root, [])
    with pytest.raises(usage_store.UsageAccountingError):
        reader_context.list_items(root)
    assert not (root / usage_store.STORE_REL).exists()
    attempt = captures._dispatch(root, "retained-task")
    with usage_store.hold(root, write=False) as txn:
        before = txn.marker()
    monkeypatch.setattr(context_attempt_reader, "_BODY_LIMIT", 1)
    monkeypatch.setattr(reader_context, "_REQUEST_BYTES", 2)
    too_big = reader_context.read_item(root, attempt["attempt_id"])
    assert not too_big["text"] and "too large" in too_big["notice"]
    monkeypatch.setattr(reader_context, "_REQUEST_BYTES", 64 * 1024 * 1024)
    manifest = Path(attempt["candidate_manifest_ref"]["path"])
    manifest.write_text("{}", encoding="utf-8")
    damaged = reader_context.read_item(root, attempt["attempt_id"])
    assert not damaged["text"] and "verified" in damaged["notice"]
    assert str(manifest) not in damaged["notice"]
    with pytest.raises(FileNotFoundError):
        reader_context.read_item(root, "../../unrelated")
    with usage_store.hold(root, write=False) as txn:
        assert txn.marker() == before
