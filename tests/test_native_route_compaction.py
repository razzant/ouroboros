"""Unconsumed native tool turns keep the local fold floor after their replay receipt is discarded."""

import copy
import json
from types import SimpleNamespace

import pytest

from ouroboros import loop, route_choice
from ouroboros import anthropic_native_custody as anthropic
from ouroboros import openai_responses_custody as responses
from ouroboros.context_budget import NATIVE_TOOL_FOLD_HOLD_KEY, NATIVE_VISIBLE_SOURCE_KEY
from ouroboros.context_compaction import _atomic_units
from ouroboros.context_renewal import _cut_units
from ouroboros.llm import LLMClient
from ouroboros.llm_attempt import _canonical_candidate_bytes, _physical_candidate
from ouroboros.llm_messages import project_wire_messages
from ouroboros.loop_model_call import _adopt_fallback_route, _fallback_rows
from ouroboros.loop_routes import bind_round_route, working_messages_on_model_switch
from ouroboros.owner_model import restore_current
from ouroboros.owner_wait import continuation_state, restore_continuation_state
from ouroboros.reasoning_artifacts import note_replay_omission
from ouroboros.send_clock import main_send_scope
from ouroboros.tools.compact_context import _compact_context, record_context_view
from ouroboros.tools.core import _read_file
from ouroboros.tools.registry import ToolContext
from ouroboros.tool_result_record import TOOL_RESULT_RECORD_KEY, make_tool_result_record
from tests._tool_result_delivery_shared import read_ceiling, read_menu_json

DESTINATION = "openrouter::other/fixture"
TITLE = "The unseen fixture title"
URL = "https://fixture.example/only-in-native-result"
CITATION = "A quotation only present in the citation"
TOKEN = "synthetic-fixture"


def _history(provider, consumed, *, title=TITLE):
    call = {"id": "fixture-call", "type": "function", "function": {"name": "switch_model", "arguments": "{}"}}
    head = {"role": "assistant", "content": "Selecting a model.", "tool_calls": [call]}
    later = {"role": "assistant", "content": "Continuing."}
    if provider == "anthropic":
        model = "anthropic/claude-fixture"
        target = {"provider": provider, "resolved_model": "claude-fixture", "base_url": "https://fixture.example/v1"}
        native = [{"type": "thinking", "thinking": "hidden-thinking-fixture", "signature": "opaque-signature-fixture"},
                  {"type": "server_tool_use", "id": "private-native-id", "name": "web_search",
                   "input": {"query": "private-query-fixture"}},
                  {"type": "web_search_tool_result", "tool_use_id": "private-native-id", "content": [
                      {"type": "web_search_result", "title": title, "url": URL + "?token=" + TOKEN,
                       "encrypted_content": "private-result-fixture",
                       "opaque": {"encrypted": {"text": "private-nested-fixture"}}},
                      {"type": "web_search_result", "title": "Second result", "url": "https://fixture.example/second"},
                      {"type": "unrecognised", "text": "unsupported-fixture"}]},
                  {"type": "text", "text": head["content"], "citations": [
                      {"type": "web_search_result_location", "url": URL, "title": title, "cited_text": CITATION,
                       "encrypted_index": "private-citation-fixture"}]},
                  {"type": "tool_use", "id": call["id"], "name": "switch_model", "input": {},
                   "caller": {"type": "direct", "fixture": "source-only"}}]
        head = anthropic.retain_native_assistant_content(head, native, target)
        if consumed:
            with anthropic.anthropic_replay_scope():
                assert anthropic.native_content_for_replay(head, target, [call["id"]]) == native
                later = anthropic.mark_replayed_receipts_consumed(later)
    else:
        model = "openai::gpt-fixture"
        target = {"provider": "openai", "api_surface": "responses", "connection": "fixture",
                  "resolved_model": "gpt-fixture", "base_url": "https://fixture.example/v1"}
        head = responses.retain_items(head, [
            {"type": "reasoning", "encrypted_content": "private-result-fixture", "summary": [{"text": "hidden-thinking-fixture"}]},
            {"type": "web_search_call", "id": "private-native-id", "action": {"type": "search",
                "query": "private-query-fixture", "sources": [{"type": "url", "url": URL + "?token=" + TOKEN}]}},
            {"type": "message", "role": "assistant", "phase": "commentary", "id": "source-only",
             "content": [{"type": "output_text", "text": head["content"], "annotations": [
                 {"type": "url_citation", "title": title, "url": URL, "start_index": 0, "end_index": 3},
                 {"type": "file_citation", "file_id": "private-citation-fixture"}]}]},
            {"type": "function_call", "call_id": call["id"], "name": "switch_model", "arguments": "{}"},
        ], target, "completed")
        if consumed:
            receipt, items = responses.validated_items(head, target)
            later = responses.mark_consumed(later, {responses.REPLAYED_TARGET_KEY: [(0, len(items), "", receipt["items_sha256"])]})
    text = "Model selected."
    result = {"role": "tool", "tool_call_id": call["id"], "content": text,
              TOOL_RESULT_RECORD_KEY: make_tool_result_record(
                  {"fn_name": "switch_model", "tool_call_id": call["id"]}, text,
                  source_ref={"kind": "fixture_reader", "path": "existing-result.txt"})}
    rows = [{"role": "system", "content": "Fixture."}, {"role": "user", "content": "Go on."}, head, result, later]
    return model, rows


def _foldability(rows, expected):
    groups = _cut_units(rows)[0]
    assert ((2, 3) in groups) is expected
    assert bool(_atomic_units(rows)) is expected


@pytest.mark.parametrize("path", ["next_round", "owner_restore", "fallback", "answered_recovery"])
@pytest.mark.parametrize("provider", ["anthropic", "responses"])
@pytest.mark.parametrize("consumed", [False, True], ids=["active", "settled"])
def test_native_tool_unit_protection_survives_route_adoption(tmp_path, monkeypatch, path, provider, consumed):
    model, messages = _history(provider, consumed)
    before = copy.deepcopy(messages)
    _foldability(before, consumed)  # the very same source is protected before the switch
    visible = LLMClient.sanitize_reasoning_on_model_switch(before, model, DESTINATION)
    slot = SimpleNamespace(task_id="fixture", drive_root=tmp_path, active_model=model, active_model_override=DESTINATION,
                           active_effort_override=None,
                           active_use_local=False, active_use_local_override=False)
    tools = SimpleNamespace(_ctx=slot)
    if path == "next_round":
        monkeypatch.setattr(route_choice, "round_route", lambda *_: None)
        monkeypatch.setattr(loop, "_rebind_context_fit_plan", lambda *_a, **_kw: (None, "max"))
        monkeypatch.setattr("ouroboros.lead_fact.publish_lead", lambda _ctx: None)
        bind_round_route(tools, messages, (model, False, "medium"), None, "max", "max", [])
        assert slot.active_model == DESTINATION
    elif path == "owner_restore":
        monkeypatch.setattr("ouroboros.owner_model.apply_current", lambda _ctx: True)
        assert restore_current(slot, messages)
        assert slot.active_model == DESTINATION
    elif path == "answered_recovery":
        visible = LLMClient._strip_openrouter_roundtrip_metadata(before, keep_reasoning_content=True)
        with main_send_scope(None, messages, source_target=(slot.drive_root, slot.task_id)):
            note_replay_omission(True)  # model-free witness for the already answered recovery
    else:
        plan, trial, schemas, mode = _fallback_rows((None, messages, [], "max", model), DESTINATION, slot)
        assert messages == before  # a trial has not changed source rows
        from ouroboros.artifacts import task_artifact_dir_path
        assert not (task_artifact_dir_path(tmp_path, slot.task_id) / "source_handles/native_visible_results").exists()
        _foldability(trial, consumed)  # a trial can also checkpoint, before adoption
        candidate = SimpleNamespace(active_model=DESTINATION, active_use_local=False, messages=trial, tool_schemas=schemas,
                                    context_fit_plan=plan, tools=tools)
        _adopt_fallback_route(SimpleNamespace(), candidate, messages, [], mode)
        assert slot.active_model == DESTINATION

    _foldability(messages, consumed)
    assert (messages[2].get(NATIVE_TOOL_FOLD_HOLD_KEY) is True) is (not consumed)
    assert project_wire_messages(messages) == project_wire_messages(visible)
    assert _canonical_candidate_bytes(_physical_candidate({"messages": messages})) == _canonical_candidate_bytes(
        _physical_candidate({"messages": visible}))
    assert [{k: v for k, v in row.items() if k not in {NATIVE_TOOL_FOLD_HOLD_KEY, NATIVE_VISIBLE_SOURCE_KEY}} for row in messages] == visible
    assert not any(anthropic.custody_private_key(key) for row in messages for key in row)
    assert "source-only" not in json.dumps(messages)
    assert TITLE not in json.dumps(project_wire_messages(messages))

    # Same-ID checkpoints carry JSON rows. A cold return to the source model restores no replay bytes or rights.
    saved = json.loads(json.dumps(continuation_state(slot, messages, {}, {}, 1, [], set())))
    reader = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=slot.task_id)
    restored = []
    restore_continuation_state(SimpleNamespace(_ctx=reader), saved, restored, {}, {}, set())
    assert restored == messages
    back = working_messages_on_model_switch(restored, DESTINATION, model)
    _foldability(back, consumed)
    assert project_wire_messages(back) == project_wire_messages(visible)
    assert not any(anthropic.custody_private_key(key) for row in back for key in row)

    # Inspect an answering call after Resume, then invoke the advertised reader as-is.
    sources = _inspect_sources(reader, back)
    ref, = sources
    assert ref["row_position"] == 2 and ref["status"] == "retained_partial"
    body = _read_file(reader, **ref["read"]["arguments"])
    _, _, text = body.split("\n", 1)[1].partition("\t")
    projection = json.loads(text)
    first = projection["parts"][0]
    assert ref["read_mode"] == "paged" and len(text.removesuffix("\n")) == ref["complete_chars"]
    assert projection["source_row"] == 2 and projection["redaction_count"] > 0
    assert first["entries"][0]["url"] == URL + "?token=***REDACTED***"
    assert any(part["coverage"] == "partial" for part in projection["parts"])
    if provider == "anthropic":
        assert body.index(TITLE) < body.index("Second result") < body.index(CITATION)
        assert first["server_tool_use_position"] == 1
    else:
        assert projection["parts"][1]["entries"][0]["title"] == TITLE
    for secret in (TOKEN, "private-native-id", "private-query-fixture", "private-result-fixture", "private-nested-fixture",
                   "private-citation-fixture", "hidden-thinking-fixture", "opaque-signature-fixture",
                   "source-only", "unsupported-fixture", "_native_visible_source"):
        assert secret not in body and secret not in json.dumps(project_wire_messages(back))
    other = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="other-fixture")
    assert TITLE not in _read_file(other, **ref["read"]["arguments"])


def _inspect_sources(reader, messages):
    record_context_view(reader, messages, [])
    result, offset = [], 0
    while offset is not None:
        page = json.loads(_compact_context(reader, inspect=True, offset=offset))
        result.extend(page.get("native_visible_sources", []))
        offset = page.get("next_offset")
    return result


@pytest.mark.parametrize(("bindings", "read_mode"), [
    pytest.param({"max_chars": 71}, "paged", id="bound-page-size"),
    pytest.param({"start_char": 0}, "fixed_cursor", id="whole-at-zero"),
    pytest.param({"start_char": 0, "max_chars": 71}, None, id="fixed-short-page"),
    pytest.param({"start_char": 1}, None, id="fixed-missing-prefix"),
    pytest.param({"start_line": 2}, None, id="fixed-missing-line"),
    pytest.param({"path": "another-result.json"}, None, id="retargeted-file"),
    pytest.param({"root": "task_drive"}, None, id="retargeted-root"),
])
def test_inspect_native_source_reader_respects_effective_read_grant(tmp_path, bindings, read_mode):
    task_id = "fixture-reader"
    title = "First line\u2028Находка"
    model, rows = _history("anthropic", False, title=title)
    switched = working_messages_on_model_switch(rows, model, DESTINATION, source_target=(tmp_path, task_id))
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=task_id, task_contract={
        "capability_ceiling": read_ceiling(bindings=bindings.items(), roots=("artifact_store", "task_drive")),
    })
    entry, = _inspect_sources(ctx, switched)
    if read_mode is None:
        assert entry == {"kind": "native_visible_source", "row_position": 2, "eligible": False,
                         "status": "reader_unavailable"}
        return
    assert entry["status"] == "retained_partial" and entry["read_mode"] == read_mode
    source = switched[2][NATIVE_VISIBLE_SOURCE_KEY]["source"]
    assert entry["read"]["arguments"]["path"] == source["path"]
    if read_mode == "fixed_cursor":
        assert entry["read"]["arguments"]["max_chars"] == entry["complete_chars"]
    else:
        assert entry["read"]["arguments"]["max_chars"] == 71
    value = read_menu_json(ctx, {**source, "read": entry["read"]}, multipage=read_mode == "paged")
    assert value["parts"][0]["entries"][0]["title"] == title


def test_inspect_binds_each_retained_result_and_discloses_reader_and_io_gaps(tmp_path, monkeypatch):
    from ouroboros.artifacts import task_artifact_dir_path

    reader = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="fixture-repeat")
    target = (tmp_path, reader.task_id)
    model, first = _history("anthropic", False, title="First titled result")
    _, second = _history("anthropic", False, title="Second titled result")
    first = working_messages_on_model_switch(first, model, DESTINATION, source_target=target)
    second = working_messages_on_model_switch(second, model, DESTINATION, source_target=target)
    # Both original bytes were at row 2 in their source views. The borrowed position alone is not an address.
    combined = [*first, *second[2:]]
    old, new = _inspect_sources(reader, combined)
    assert (old["row_position"], new["row_position"]) == (2, len(first))
    assert old["read"]["arguments"]["path"] != new["read"]["arguments"]["path"]
    assert "First titled result" in _read_file(reader, **old["read"]["arguments"])
    assert "Second titled result" in _read_file(reader, **new["read"]["arguments"])
    disabled = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=reader.task_id,
                           task_metadata={"disabled_tools": ["read_file"]})
    assert all(entry["status"] == "reader_unavailable" and "read" not in entry
               for entry in _inspect_sources(disabled, combined))
    (task_artifact_dir_path(tmp_path, reader.task_id) / new["read"]["arguments"]["path"]).unlink()
    assert _inspect_sources(reader, combined)[1]["status"] == "source_unavailable"

    def unavailable(*args, **kwargs):
        if kwargs["category"] == "native_visible_results":
            raise OSError("fixture storage unavailable")
        return store(*args, **kwargs)

    from ouroboros.artifacts import store_actor_source_bytes as store
    monkeypatch.setattr("ouroboros.artifacts.store_actor_source_bytes", unavailable)
    _, third = _history("anthropic", False, title="Third titled result")
    third = working_messages_on_model_switch(third, model, DESTINATION, source_target=target)
    assert _inspect_sources(reader, third) == [
        {"kind": "native_visible_source", "row_position": 2, "eligible": False, "status": "store_unavailable"}]
    assert "Third titled result" not in json.dumps(project_wire_messages(third))


def test_observed_request_does_not_export_a_working_fold_hold(tmp_path):
    from ouroboros.llm_observability import record_main_request

    model, source = _history("responses", False)
    legacy = LLMClient.sanitize_reasoning_on_model_switch(source, model, DESTINATION)
    working = working_messages_on_model_switch(source, model, DESTINATION, source_target=(tmp_path, "fixture"))
    assert working[2][NATIVE_TOOL_FOLD_HOLD_KEY] is True
    projected = record_main_request(
        tmp_path, task_id="fixture", llm_call_id="fixture", messages=working, send_messages=working, tools=[],
        model=DESTINATION, effort="medium", max_tokens=256, use_local=False, allow_server_web_search=False,
        response_cache_bypass_requested=False, accumulated_usage={}, call_ids={}, context_fit_event_fields={},
        persist=lambda *_args, **kwargs: kwargs["payload"])
    assert projected["messages"] == projected["send_messages"] == legacy
    assert working[2][NATIVE_TOOL_FOLD_HOLD_KEY] is True  # checkpoint can still save it
    assert working[2][NATIVE_VISIBLE_SOURCE_KEY]["status"] == "retained_partial"
