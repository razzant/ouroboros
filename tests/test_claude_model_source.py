"""Claude Code as a Main model source through Claudexor (#859), on the engine simulator.

The owner's setting reaches only the engine Ouroboros starts. A request keeps Claude Code's contract: the typed name goes
unchanged, and a choice its adapter cannot keep or another route's turn it cannot replay is refused here, before anything
is uploaded. A call whose arguments break the declared types is refused alone: its reply, words and other calls stay. A
refusal is never answered by the same or a weaker request. Images fit its stated limits; a PDF, video or audio original is left out with a note. Its unknown window
follows the role's own Context window: a work that overflowed into Low stays there after a Resume, the next starts in Max.
Results have the shapes its adapter gives them (Claudexor 2aecfedd, ``harness-claude/src/model-stream.ts``).
"""
from __future__ import annotations

import base64
import dataclasses
import functools
import io
import json
import random
from copy import deepcopy
from types import SimpleNamespace

import pytest

from ouroboros import llm_claudexor as transport
from ouroboros.claudexor_model_source import ENGINE_ENV, KEY, explain_unanswered, unanswered_words, unavailable_words
from ouroboros.tools.arg_feedback import argument_type_refusal, json_type_refusal
from tests._native_model_testing import (
    _BAD, ANSWERED, CLAUDE, MODEL, ROUTE, SOURCES, UNOFFERED, _answered, _bounded_creates, _ends,
    _ends_unoffered, _loop_tools, _lost, _scripted_round, _turn_engine, result, run_simulated_model_loop,
)
from tests._native_model_testing import claude as claude  # noqa: F401 - fixture
from tests._native_model_testing import live_wait as live_wait  # noqa: F401 - fixture
from tests._native_model_testing import main_call as main_call  # noqa: F401 - fixture
from tests._native_model_testing import setup as setup  # noqa: F401 - fixture
from tests._openrouter_wire import isolated as isolated  # noqa: F401 - fixture
from tests._openrouter_wire import observe_route
from tests._usage_store_testing import ledger_rows
from tests._vision_media_fixtures import MP4, OGG, PDF, PNG, _turn
from tests._vision_media_fixtures import chat as chat  # noqa: F401 - fixture

# --- The owner's setting and the engine start ------------------------------------------------------------------------

def test_the_flag_is_saved_or_seeded_by_the_operator_and_settings_names_the_seed(tmp_path, monkeypatch):
    from ouroboros import config
    from ouroboros.settings_defaults import SETTINGS_DEFAULTS
    from ouroboros.settings_launch_inputs import launch_seeded_flags
    from ouroboros.settings_scales import setting_effect

    assert SETTINGS_DEFAULTS[KEY] == "false" and KEY in config.FLAG_SETTING_KEYS
    assert setting_effect(KEY) == "next_task_engine"  # a running engine keeps what it was started with
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")  # no saved document
    monkeypatch.delenv(KEY, raising=False)
    assert config._settings_flag_enabled(KEY) is False and launch_seeded_flags({}) == []
    monkeypatch.setenv(KEY, "true")  # an operator's launch variable seeds the absent key
    assert config._settings_flag_enabled(KEY) is True
    assert KEY in launch_seeded_flags({}) and launch_seeded_flags({KEY: False}) == []  # a saved value is the owner's


def test_the_engine_child_never_inherits_the_variable(tmp_path, monkeypatch):
    from ouroboros.claudexor_daemon import _daemon_env

    monkeypatch.setenv(ENGINE_ENV, "on")
    assert ENGINE_ENV not in _daemon_env(tmp_path / "home")


# --- The request on the engine simulator ------------------------------------------------------------------------------

def _refused(code, message, context):
    """A step refused before any generation: it counts nothing, names no answering model and holds no reply."""
    row = _answered(message=None, outcome="failed", route={**ANSWERED, "model": None}, problem={
        "code": code, "message": message, "retryable": False, "context": context})
    return {**row, "usage": dict.fromkeys(row["usage"]),
            "cost": {**row["cost"], "valuationUsd": None, "valuationKnowledge": "unknown"}}


IMAGE_REFUSED = _refused("unsupported_input", "An image exceeds 5242880 bytes.", {
    "messageIndex": 1, "partIndex": 0, "reason": "image_too_large", "bytes": 5242881, "maxBytes": 5242880})
READ = {"type": "function", "function": {"name": "read", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
STRICT = {"type": "function", "function": {**READ["function"], "strict": True}}
NATIVE = {"route": dict(ROUTE), "format": "codex.responses.v1", "payload": [{"type": "reasoning",
                                                                             "encrypted_content": "opaque"}]}


def _verdict(error):
    from ouroboros.loop_llm_call import classify_llm_exception

    found = classify_llm_exception(error)
    return found.kind, found.retry_same_request


def test_a_typed_name_goes_out_unchanged_with_none_of_the_options_claude_code_refuses(claude):
    _root, gateway, client = claude
    tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]
    answer, usage = client.chat([{"role": "user", "content": "hi"}], CLAUDE, tools, model_role="main",
                                max_tokens=65432, processing_preference="economy", default_temperature=0.3)
    payload = gateway.uploads[0][0]
    assert (payload["source"], payload["model"]) == ("claude", "claude-opus-5-6[1m]")  # brackets and all
    # No maxOutputTokens, temperature (a host hint stays off this wire), serviceTier or processingPreference.
    assert set(payload["options"]) <= {"reasoningEffort", "cacheKey"}
    assert payload["tools"] == tools and "strict" not in payload["tools"][0]["function"]  # nothing added
    assert not {"responseFormat", "response_format"} & set(payload)
    assert answer == {"role": "assistant", "content": "Done."}
    assert usage["claudexor"]["route"]["accountFingerprint"] is None  # no crash, and nothing stands in for it
    assert usage["cost"] is None and usage["claudexor"]["cost_evidence"]["valuationUsd"] == 0.0123  # unknown, not 0


@pytest.mark.parametrize("ask,context", [
    pytest.param({"temperature": 0.2}, {"parameter": "temperature"}, id="temperature"),
    pytest.param({"temperature": 0}, {"parameter": "temperature"}, id="temperature-zero"),
    pytest.param({"service_tier": "priority"}, {"parameter": "serviceTier"}, id="service-tier"),
    *(pytest.param({"tools": [STRICT], "tool_choice": choice}, {"parameter": "strict", "functionName": "read"},
                   id=f"strict-{name}") for name, choice in (
        ("auto", "auto"), ("required", "required"), ("named", {"type": "function", "function": {"name": "read"}}))),
])
def test_a_choice_claude_code_cannot_keep_is_refused_here_and_nothing_weaker_is_sent(claude, ask, context):
    _root, gateway, client = claude
    messages, tools = [{"role": "user", "content": "hi"}], ask.get("tools")
    options = {key: value for key, value in ask.items() if key != "tools"}
    with pytest.raises(transport.ClaudexorModelError) as raised:
        if "service_tier" in ask:  # only the transport itself takes a tier: no host caller names one here
            transport.chat_claudexor(client._resolve_remote_target(CLAUDE), messages, tools, **options)
        else:
            client.chat(messages, CLAUDE, tools, **options)
    assert not gateway.uploads and not gateway.creates  # the engine never saw the request, whole or loosened
    assert (raised.value.code, raised.value.problem["context"]) == ("unsupported_parameter", context)
    assert "the request was not sent" in raised.value.display_message and _verdict(raised.value) == ("bad_request", False)
    codex = transport._request({"source": "codex", "resolved_model": "exact-model"}, messages, tools, options)
    assert codex["tools"] == (tools or []) and codex["options"] == {  # another source gets the choice as asked
        wire: ask[name] for name, wire in (("temperature", "temperature"), ("service_tier", "serviceTier")) if name in ask}


def test_a_strict_function_goes_as_declared_where_no_call_may_be_made(claude):
    _root, gateway, client = claude
    client.chat([{"role": "user", "content": "hi"}], CLAUDE, [STRICT], tool_choice="none")
    assert gateway.uploads[0][0]["tools"] == [STRICT] and gateway.uploads[0][0]["toolChoice"] == "none"


def test_another_routes_turn_goes_as_its_words_and_calls_and_one_with_neither_is_refused_not_lost(claude):
    _root, gateway, client = claude
    calls = [{"id": "a", "type": "function", "function": {"name": "read", "arguments": '{ "path": "a" }'}}]
    history = [{"role": "user", "content": "hi"},
               {"role": "assistant", "content": "Earlier answer.", "nativeContinuation": deepcopy(NATIVE)},
               {"role": "user", "content": "go on"},
               {"role": "assistant", "content": None, "tool_calls": calls, "nativeContinuation": deepcopy(NATIVE)},
               {"role": "tool", "tool_call_id": "a", "content": "read"}]
    shown = deepcopy(history)
    client.chat(history, CLAUDE, [READ])
    assert b"nativeContinuation" not in gateway.uploaded_bytes[0] and history == shown  # only the send copy changed
    sent = gateway.uploads[0][0]["messages"]
    assert [row.get("content") for row in sent] == ["hi", "Earlier answer.", "go on", None, "read"]
    assert sent[3]["tool_calls"] == calls
    history[3] = {"role": "assistant", "content": "", "nativeContinuation": deepcopy(NATIVE)}  # nothing to send for it
    shown = deepcopy(history[:4])
    with pytest.raises(transport.ClaudexorModelError) as raised:
        client.chat(history[:4], CLAUDE)
    assert len(gateway.uploads) == 1 and history[:4] == shown  # refused before any upload, the turn kept
    assert raised.value.code == "invalid_continuation" and _verdict(raised.value) == ("bad_request", False)
    assert raised.value.problem["context"] == {"messageIndex": 3, "format": "codex.responses.v1"}
    codex = transport._request({"source": "codex", "resolved_model": "exact-model"}, history[:4], None, {})
    assert codex["messages"][3]["nativeContinuation"] == NATIVE  # the route that wrote it still replays it


@pytest.mark.parametrize("answered", [True, False], ids=["answered", "refused-before-its-start"])
def test_codexs_turn_in_flight_never_reaches_claude_code_and_waits_only_while_claude_has_not_answered(claude, answered):
    _root, gateway, client = claude
    ask = [{"role": "user", "content": "hi"}]
    turn = {"route": dict(ROUTE), "format": "codex.turn.v1", "payload": {"turnState": "codex-turn"}}
    slot = transport.ModelTurnState(deepcopy(turn))
    gateway.results = [{**(_answered() if answered else IMAGE_REFUSED), "nativeContinuation": None}, result()]
    gateway.dispatch = ["response_received" if answered else "not_started", "response_received"]
    if answered:
        client.chat(ask, CLAUDE, model_turn_state=slot)
    else:
        with pytest.raises(transport.ClaudexorModelError):
            client.chat(ask, CLAUDE, model_turn_state=slot)
    client.chat(ask, MODEL, model_turn_state=slot)  # back on Codex
    sent = [payload["nativeContinuation"] for payload, _key in gateway.uploads]
    assert sent == [None, None if answered else turn]


def test_a_reply_beside_an_unconfirmed_stop_of_its_processes_is_delivered(claude):
    _root, gateway, client = claude
    gateway.results = [_answered("Kept.", problem={
        "code": "termination_unconfirmed", "message": "Claude Code answered, but Claudexor could not confirm that its "
        "processes ended after the stop.", "retryable": False, "context": {"termination_unconfirmed": {
            "survivors": [4242], "unresolved": [], "reason": "group_alive"}}})]
    answer, usage = client.chat([{"role": "user", "content": "hi"}], CLAUDE)
    assert answer["content"] == "Kept." and usage["claudexor"]["problem"]["code"] == "termination_unconfirmed"


@pytest.mark.parametrize("source,door", [("claude", "Claude Code: turn it on in Settings"),
                                         ("", "If it is Claude Code: turn it on in Settings"), ("codex", None)])
def test_a_missing_source_names_where_the_owner_turns_claude_code_on(source, door):
    said = unavailable_words(source, "model_source_unavailable: No such model source")
    assert said.startswith("Claudexor does not offer this model source now.")
    assert said.endswith("(model_source_unavailable: No such model source)")
    assert (door in said) if door else ("Settings" not in said)
    error = transport.ClaudexorModelError({"code": "model_source_unavailable", "message": "No such model source"},
                                          route={"source": source} if source else {})
    assert "Accounts and keys › Claude Code" in error.display_message or source == "codex"


def _on_a_server(monkeypatch, gateway):
    """Claude Code's target on the trusted server engine ``vps``, whose part the simulator then plays."""
    from ouroboros.llm_routing import resolve_target
    from ouroboros.remote_engines import ENGINE_CONNECTIONS_KEY, TRUST_KEY

    place = {"ssh_host": "fixture-a", "engine_home": "/fixture/engine"}
    trust = {"store": "fixture-store", "principal": "fixture-principal"}
    gateway.engine_ref = {"kind": "remote", "connection": "vps", **place, **trust}
    monkeypatch.setattr(transport, "metadata_gateway", lambda *_a, **_kw: gateway)
    monkeypatch.setattr("ouroboros.remote_recipients.admit_send", lambda *_a, **_kw: None)  # the owner consented
    return resolve_target(CLAUDE.replace("::", "@vps::"), {
        ENGINE_CONNECTIONS_KEY: [{"name": "vps", **place, "trusted": True}], TRUST_KEY: {"vps": trust}})


@pytest.mark.parametrize("server", [False, True], ids=["this-computers-engine", "a-server-engine"])
def test_a_refusal_by_an_engine_that_lost_claude_code_names_the_step_for_that_engine(claude, monkeypatch, server):
    _root, gateway, client = claude
    _ends_unoffered(monkeypatch, gateway)
    target = _on_a_server(monkeypatch, gateway) if server else client._resolve_remote_target(CLAUDE)
    with pytest.raises(transport.ClaudexorModelNotDispatched) as raised:
        transport.chat_claudexor(target, [{"role": "user", "content": "hi"}], None)
    error, told = raised.value, raised.value.presend_guidance
    assert len(gateway.uploads) == len(gateway.creates) == 1 and _verdict(error) == ("bad_request", False)
    assert error.route == {}  # the source asked for never stands in for one the engine observed
    assert "did not start an answer" in told and "choose another model" in told.lower()
    assert UNOFFERED not in told and "not sent" not in told  # its raw words are for Logs, and the request did reach it
    assert error.display_message == f"{told} ({error})"  # Logs say the same beside those words
    here = [words in told for words in ("Settings › Accounts and keys › Claude Code", "Restart Claudexor", "next starts")]
    assert here == [not server] * 3 and ("'vps'" in told) is server


@pytest.mark.parametrize("model,code", [(MODEL, "model_source_unavailable"), (CLAUDE, "model_outcome_unknown")],
                         ids=["another-source", "a-create-answered-404"])
def test_another_source_or_an_unconfirmed_create_gets_no_claude_code_step(claude, monkeypatch, model, code):
    """The same code as an HTTP answer to the create is no receipt: the operation may exist, its outcome is unknown."""
    _root, gateway, client = claude
    _ends_unoffered(monkeypatch, gateway)
    if model == CLAUDE:
        def refused(*_args, **_kwargs):
            raise transport.ClaudexorUnavailable("model_source_unavailable", UNOFFERED, status_code=404)

        monkeypatch.setattr(gateway, "create_model_operation", refused)
    with pytest.raises(transport.ClaudexorModelError) as raised:
        client.chat([{"role": "user", "content": "hi"}], model)
    assert raised.value.code == code and getattr(raised.value, "presend_guidance", None) is None


@pytest.mark.parametrize("begun,kind", [(False, "provider_outcome_unknown"), (True, "provider_error")],
                         ids=["no-known-outcome", "generation-begun"])
def test_a_request_claude_code_got_no_answer_to_keeps_its_reason_beside_the_same_verdict(claude, begun, kind):
    """Its typed reason becomes the owner's words; one it does not name leaves the error as it was before it said so."""
    _root, gateway, client = claude
    told = {("connection_failed", "ECONNRESET"): " after a connection reset",
            ("connection_failed", "ECONNREFUSED"): " after a refused connection",
            ("connection_failed", "ENOTFOUND"): " after a failed DNS lookup",
            ("connection_failed", None): " after a connection failure",
            ("no_response", None): " after the API gave no response to the last request",
            (None, None): "", ("connection_failed", "ECONNABORTED"): "", ("no_response", "ECONNRESET"): ""}
    _ends(gateway, *(_lost(begun, *said) for said in told))
    for words in told.values():
        with pytest.raises(transport.ClaudexorModelError) as raised:
            client.chat([{"role": "user", "content": "hi"}], CLAUDE)
        assert (unanswered_words(vars(raised.value)), _verdict(raised.value)) == (words, (kind, False))


def test_a_reason_the_two_receipts_do_not_both_give_for_this_source_is_not_told():
    """The operation's receipt and its body are written by one engine for one request. Where they differ, name another
    source, or show the request another way, the error stays unmarked, and no shape of theirs is a crash."""
    def marked(*changes, begun=False, source="claude"):
        receipts = deepcopy(_lost(begun))
        for which, path, *value in changes:
            for row in {"detail": receipts[:1], "result": receipts[1:], "both": receipts}[which]:
                *steps, last = path.split(".")
                for step in steps:
                    row = row[step]
                row.pop(last, None)
                row.update(zip([last], value))  # a change without a value leaves the field out
        return bool(unanswered_words(vars(explain_unanswered(SimpleNamespace(), source, *receipts))))

    said, elsewhere = "problem.context.", {**ANSWERED, "source": "codex"}
    foreign = ("detail", "dispatch.route", elsewhere), ("result", "route", elsewhere)
    assert marked() and marked(begun=True)
    for begun in (False, True):
        # Only the engine can identify a model mismatch. Its two spellings may differ.
        assert marked(("detail", "dispatch.route.model", "opus"), begun=begun)
        for key in ("credentialProfileId", "accountFingerprint"):
            sent, reported = ("detail", "dispatch.route." + key), ("result", "route." + key)
            assert marked((*sent, "a"), (*reported, "a"), begun=begun)
            assert marked(sent, (*reported, "a"), begun=begun)
            assert marked((*sent, "a"), (*reported, None), begun=begun)
            assert not marked((*sent, "a"), (*reported, "b"), begun=begun)
    # Whichever way it ended: a body without ``message`` has not said there is none, and the optional flag may not say the opposite.
    flag = said + "generationStarted"
    assert marked(("both", flag, False)) and marked(("both", flag, True), begun=True)
    assert [(begun, change) for begun in (False, True) for change in [
        ("result", "message"), ("detail", flag, not begun), ("result", flag, not begun),
        ("detail", flag, int(begun)), ("result", flag, int(begun)),  # a number, though equal to the right flag
    ] if marked(change, begun=begun)] == []
    assert not marked(source="codex") and not marked(*foreign) and not marked(*foreign, source="codex")
    assert [change for change in [
        ("detail", said + "errorCode", "ENOTFOUND"), ("result", said + "apiError", "no_response"),  # two reasons
        *foreign, ("detail", "dispatch.state", "response_received"), ("result", "outcome", "incomplete"),  # two ends
        ("result", said + "failure.generation", "started"), ("both", said + "failure.generation", "not_started"),
        ("detail", "state", "failed"), ("result", "message", {"role": "assistant", "content": "Kept."}),
        ("both", said + "httpStatus", 503), ("result", said + "requestDelivery", "not_delivered"),
        ("both", said + "terminalReason", "completed"), ("both", said + "failure.scope", "account"),
        ("both", "problem.code", "provider_failed"), ("both", "problem.retryable", True), ("both", "problem.retryable", 0),
        ("both", "problem.context", "connection_failed"), ("both", "problem", None), ("detail", "dispatch", []),
    ] if marked(change)] == []


# --- A reply's arguments, held call by call to the declared types -----------------------------------------------------

def test_a_reply_with_a_call_of_a_wrong_type_is_handed_on_whole_and_accounted(claude):
    _root, gateway, client = claude
    calls = [("send_user_message", {"text": "hi"}), ("read", {"path": 7})]
    gateway.results = [_answered("On it.", calls)]
    answer, usage = client.chat([{"role": "user", "content": "hi"}], "claudexor::claude=claude-opus-5-6", [READ])
    assert answer["content"] == "On it."
    assert [json.loads(call["function"]["arguments"]) for call in answer["tool_calls"]] == [row[1] for row in calls]
    assert usage["_density_route_confirmed"] is True and usage["prompt_tokens"] and usage["completion_tokens"] == 7


@pytest.mark.parametrize("name,arguments,said", [
    ("read_file", {"path": "note.md", "start_line": "3"}, "start_line must be integer, got string"),
    ("read_file", {"path": "note.md", "start_line": None}, "start_line must be integer, got null"),
    ("read_file", {"path": None}, "path must be string, got null"),
    ("search_code", {"query": "line", "regex": "false"}, "regex must be boolean, got string"),  # would run as a regex
    ("search_code", {"query": "line", "max_entries": "5"}, "max_results must be integer, got string"),  # as folded
    ("edit_batch", {"edits": [{"path": "note.md", "old_str": 5, "new_str": "x"}]},
     "edits/0/old_str must be string, got integer"),
    ("switch_model", {"project_id": 7}, "project_id must be string or array, got integer"),
    ("switch_model", {"project_id": ["a", 5]}, "project_id/1 must be string, got integer"),
    ("inspect_subagent", {"subagent_id": 7}, "subagent_id must be string, got integer"),  # a name no catalog shows
    # Every other word of a schema stays with dispatch and the handler, which carry these calls out.
    ("list_files", {"path": ".", "depth": 50}, None),
    ("edit_batch", {"path": "note.md", "edits": [{"old_str": "one", "new_str": "ONE"}]}, None),
    ("manage_schedules", {"action": "List"}, None),
    ("switch_model", {"project_id": ["a", "b"]}, None),
    # The doors answer for their envelope and a completion control for its own arguments.
    ("call_tool", {"name": 7}, None),
    ("finish_task", {"rationale": None}, None),
])
def test_a_call_is_held_to_the_json_types_its_tool_declares(tmp_path, name, arguments, said):
    from ouroboros.tools.registry import ToolRegistry

    sent = deepcopy(arguments)
    refusal = argument_type_refusal(ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path), name, arguments)
    assert arguments == sent  # judged, never rewritten
    if said is None:
        assert refusal is None
        return
    assert (refusal.status, refusal.code) == ("error", "TOOL_ARG_ERROR")
    assert refusal.text.startswith(f"⚠️ TOOL_ARG_ERROR ({name}): {said}. Nothing ran;")
    assert ("Leave an optional argument out" in refusal.text) is said.endswith("got null")


def test_every_built_in_schema_can_be_read_and_so_keeps_its_tool_callable(tmp_path):
    from ouroboros.tools.registry import ToolRegistry

    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    assert [name for name in registry._entries if argument_type_refusal(registry, name, {}) is not None] == []


def _kind(name, **fields):
    return {"type": "object", "properties": {"kind": {"const": name}, **fields}}


BOOLEAN, FOREIGN = {"type": "boolean"}, "\\p{L}+"  # a JavaScript pattern Python cannot read
AUTO = {"oneOf": [BOOLEAN, {"enum": ["auto", "off"]}]}
CHOICE = {"anyOf": [{"oneOf": [_kind("a", on={"type": "string"}), _kind("b", on=BOOLEAN)]}, {"type": "null"}]}
ELSEWHERE = {"anyOf": [{"$ref": "https://schemas.invalid/exact.json"}, {"type": "null"}]}
UNKNOWN = "the JSON type of exact cannot be established: this tool's schema leaves it to a "


@pytest.mark.parametrize("declared,given,said", [
    ({"anyOf": [BOOLEAN, {"const": None}]}, "false", "exact must be boolean or null, got string"),
    ({"anyOf": [BOOLEAN, {"const": None}]}, None, ""),
    (AUTO, "false", ""),  # a string is an admitted type; the server checks which strings
    (AUTO, 5, "exact must be boolean or string, got integer"),
    (AUTO, "Auto", ""),  # an unlisted literal stays with its server, as every value does
    ({"enum": ["auto", 1, None]}, "1", ""),
    ({"type": "string", "enum": ["auto", 1]}, "1", ""),
    ({"type": "string", "enum": ["auto", 1]}, 1, "exact must be string, got integer"),
    ({"anyOf": [BOOLEAN, {"enum": [None]}]}, "false", "exact must be boolean or null, got string"),
    ({"type": ["string", "null"], "enum": ["auto"]}, None, ""),
    # A literal says which branch was meant, and one the schema does not list hides no wrong type beside it.
    (CHOICE, {"kind": "b", "on": "false"}, "exact/on must be boolean, got string"),
    (CHOICE, {"kind": "a", "on": "false"}, ""),
    (CHOICE, {"kind": "c", "on": "false"}, ""),
    ({"anyOf": [_kind("a", on=BOOLEAN), {"type": "null"}]}, {"kind": "c", "on": "false"},
     "exact/on must be boolean, got string"),
    # What Python cannot read is left out where no type depends on it, else the call is refused in its own words.
    ({"type": "string", "pattern": FOREIGN}, "x", ""),
    ({"type": "string", "pattern": FOREIGN}, 5, "exact must be string, got integer"),
    ({"if": {"pattern": FOREIGN}, "then": {"minLength": 9}}, "x", ""),
    ({"if": {"pattern": FOREIGN}, "then": BOOLEAN}, "x", UNKNOWN + "pattern Python cannot read"),
    ({"patternProperties": {FOREIGN: BOOLEAN}}, {"a": "x"}, UNKNOWN + "pattern Python cannot read"),
    (ELSEWHERE, True, UNKNOWN + "reference it does not hold, and nothing is fetched"),
    (ELSEWHERE, None, ""),
    ({"type": "bool"}, True, "this tool's own schema is invalid, so the call's arguments cannot be checked"),
])
def test_an_outside_schema_is_read_for_its_types_alone(monkeypatch, declared, given, said):
    monkeypatch.setattr("socket.create_connection", lambda *_a, **_kw: pytest.fail("a schema reference was fetched"))
    refusal = json_type_refusal("mcp_demo__find", {"type": "object", "properties": {"exact": declared}}, {"exact": given})
    assert (refusal.text.partition(". Nothing ran")[0] if refusal else "") == (
        said and f"⚠️ TOOL_ARG_ERROR (mcp_demo__find): {said}")
    assert refusal is None or (refusal.status, refusal.code) == ("error", "TOOL_ARG_ERROR")


def test_an_extension_tool_is_judged_by_its_own_schema_and_only_when_asked(tmp_path, monkeypatch):
    from ouroboros.tools import extension_dispatch
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.tools.tool_result import ToolResult

    ran, held = [], {"name": "ext_probe_find", "schema": {"type": "object", "properties": {"exact": BOOLEAN}},
                     "handler": lambda *_a, **_kw: None}

    def handed_on(_ctx, _name, _tool, args, **_kw):  # what follows is the dispatcher's own: Safety, handler
        ran.append(args)
        return ToolResult(status="ok", code="OK", text="found")

    monkeypatch.setattr(extension_dispatch, "_extension_dispatch_candidate", lambda *_a: (held, False))
    monkeypatch.setattr(extension_dispatch, "_dispatch_extension_tool_result", handed_on)
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    asked = registry.execute_result("ext_probe_find", {"exact": "false"}, check_types=True)
    assert asked.code == "TOOL_ARG_ERROR" and "exact must be boolean, got string" in asked.text and ran == []
    for exact, judged in (("false", False), (False, True)):
        assert registry.execute_result("ext_probe_find", {"exact": exact}, check_types=judged).text == "found"
    assert ran == [{"exact": "false"}, {"exact": False}]


@pytest.mark.parametrize("name", ["mcp_demo__find", "ext_probe_find", "serch_code"])
def test_a_name_that_is_no_tool_keeps_its_own_refusal(tmp_path, monkeypatch, name):
    from ouroboros import mcp_client
    from ouroboros.tools.registry import ToolRegistry

    monkeypatch.setattr(mcp_client.MCPManager, "get_tool", lambda *_a: pytest.fail("a held descriptor was read"))
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    plain = registry.execute_result(name, {"exact": "false"})
    assert registry.execute_result(name, {"exact": "false"}, check_types=True) == plain and plain.status != "ok"


def _recorded(registry, name):
    """What the tool's handler is given; its own body, and so its effect, never runs."""
    given, handler = [], registry._entries[name].handler

    @functools.wraps(handler)
    def record(_ctx, **kwargs):
        given.append({key: value for key, value in kwargs.items() if not key.startswith("_")})
        return "ran"

    registry.override_handler(name, record)
    return given


@pytest.mark.parametrize("provider,asked,since,judged", [
    ("claudexor", ANSWERED, ROUTE, True), ("claudexor", ROUTE, ANSWERED, False),
    ("openrouter", ANSWERED, ANSWERED, False)])  # whatever route another provider's own body names
def test_a_call_that_starts_late_keeps_the_route_of_the_reply_that_asked(tmp_path, provider, asked, since, judged):
    from ouroboros.loop_tool_execution import _execute_single_tool
    from ouroboros.tool_call_log import new_invocation
    from ouroboros.tools.registry import ToolRegistry

    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    given, sent = _recorded(registry, "read_file"), {"path": "note.md", "start_line": "3"}
    invocation = new_invocation("call_0", {"physical_provider": provider, "observed_route": asked}, 1)
    registry._ctx._current_llm_call_meta = {"physical_provider": "claudexor", "observed_route": since}  # a later reply's
    done = _execute_single_tool(registry, {"id": "call_0", "function": {
        "name": "read_file", "arguments": json.dumps(sent)}}, tmp_path / "logs", "tlate", invocation)
    assert (done["is_error"], given) == ((True, []) if judged else (False, [sent]))


def test_a_right_is_refused_before_a_type(tmp_path):
    from ouroboros.tools.registry import ToolRegistry

    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    registry._ctx.task_contract = {"disabled_tools": ["search_code"]}
    withheld = registry.execute_result("search_code", {"query": "x", "regex": "false"}, check_types=True)
    assert withheld.code == "RESOURCE_CONSTRAINT_BLOCKED" and "must be" not in withheld.text


# --- Images, and the originals this wire has no form for --------------------------------------------------------------

def _picture(width, height, *, noise=False, form="PNG"):
    """A synthetic picture as the ``image_url`` part a caller hands over."""
    from PIL import Image

    image = Image.new("RGB", (width, height), (40, 90, 160))
    if noise:
        rng = random.Random(7)
        image.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256)) for _ in range(width * height)])
    buffer = io.BytesIO()
    image.save(buffer, format=form)
    url = f"data:image/{form.lower()};base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": url}}


def test_each_image_fits_what_claude_code_takes_and_an_explicit_auto_stays():
    from ouroboros.vision_image_limits import prepare_image_block_for_route, prepare_query_images, prepare_route_images

    plain = _picture(8, 8)

    def hinted(hint):  # the two places its adapter reads the hint in: inside ``image_url``, else beside it
        return {**plain, "image_url": {**plain["image_url"], "detail": hint}}, {**plain, "detail": hint}

    for fit in (plain, *hinted("auto")):
        assert prepare_image_block_for_route(fit, CLAUDE)[0] is fit  # already what the adapter takes
    for asked in hinted("high"):
        fitted, note = prepare_image_block_for_route(asked, CLAUDE)
        assert fitted == plain and 'detail "high" was not sent' in note  # the pixels unchanged, the change said
    assert prepare_image_block_for_route({**plain, "detail": None}, CLAUDE)[0] == plain  # it refuses a null there too
    with pytest.raises(ValueError, match="IMAGE_ROUTE_URL_UNSUPPORTED"):
        prepare_image_block_for_route({"type": "image_url", "image_url": {"url": "https://example.invalid/a.png"}},
                                      CLAUDE)
    big = _picture(1600, 1200, noise=True)["image_url"]["url"]
    assert len(base64.b64decode(big.split(",", 1)[1])) > 5 * 1024 * 1024
    fitted, note = prepare_image_block_for_route({"type": "image_url", "image_url": {"url": big, "detail": "auto"}},
                                                 CLAUDE)
    sent = base64.b64decode(fitted["image_url"]["url"].split(",", 1)[1])
    assert len(sent) <= 5 * 1024 * 1024 and fitted["_original_image_url"] == big and note
    assert fitted["image_url"]["detail"] == "auto"  # an explicit auto survives the fitting, and a later one:
    assert prepare_image_block_for_route(fitted, CLAUDE)[0] == fitted  # made anew from the original it keeps
    images = [_picture(4 + index, 4) for index in range(22)]
    rows = [{"role": "user", "content": [{"type": "text", "text": f"image {index}"}, image]}
            for index, image in enumerate(images)]
    prepared = prepare_route_images(deepcopy(rows), CLAUDE)
    kinds = [[part["type"] for part in row["content"]] for row in prepared]
    assert kinds[:2] == [["text", "text"]] * 2 and all(kind == ["text", "image_url"] for kind in kinds[2:])
    assert "takes at most 20 images in a conversation" in prepared[0]["content"][1]["text"]
    with pytest.raises(ValueError, match="IMAGE_ROUTE_TOO_MANY"):
        prepare_query_images([{"url": image["image_url"]["url"]} for image in images], CLAUDE)


def _on_routes(monkeypatch):
    """Claude Code through Claudexor for ``CLAUDE``, an OpenRouter route for anything else (the route-independent control)."""
    from ouroboros.llm import LLMClient

    monkeypatch.setattr(LLMClient, "_resolve_remote_target", lambda self, model: (
        {"provider": "claudexor", "source": "claude"} if model == CLAUDE
        else {"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1"}))


def test_an_image_past_the_newest_20_keeps_its_own_caption_and_saved_file_in_its_place(monkeypatch):
    from ouroboros.vision_image_limits import prepare_route_images

    _on_routes(monkeypatch)
    images = [_picture(4 + index, 4) for index in range(23)]
    images[0].update(_caption="Settings page after Save", _source_path="/work/shots/settings.png")  # a browser screenshot
    images[1]["_caption"] = "only words"
    rows = [{"role": "user", "content": [{"type": "text", "text": f"image {index}"}, image]}
            for index, image in enumerate(images)]
    before = deepcopy(rows)
    prepared = prepare_route_images(rows, CLAUDE)
    assert rows == before  # the history is as it was: the placeholders are on the send copy only
    older = [row["content"][1] for row in prepared[:3]]
    assert [block["type"] for block in older] == ["text"] * 3
    assert older[0]["text"] == "[image evicted: Settings page after Save; path=/work/shots/settings.png]"
    assert older[0]["_source_path"] == "/work/shots/settings.png" and older[0]["_evicted_image"] is True
    assert older[1]["text"] == "[image evicted: only words]"  # a caption alone invents no address
    assert "takes at most 20 images in a conversation" in older[2]["text"] and "path=" not in older[2]["text"]
    assert [row["content"][1] for row in prepared[3:]] == images[3:]  # the newest 20, exactly as they were
    # Control, route independent: another route keeps every image as it is, the same screenshot included.
    assert prepare_route_images(rows, "openrouter/control") is rows


def test_a_recent_image_that_cannot_be_sent_does_not_take_a_slot(monkeypatch):
    from ouroboros.vision_image_limits import prepare_route_images

    _on_routes(monkeypatch)
    valid = [_picture(4 + index, 4) for index in range(21)]
    link = {"type": "image_url", "image_url": {"url": "https://example.invalid/a.png"}}
    sent = prepare_route_images([{"role": "user", "content": [*valid, link]}], CLAUDE)[0]["content"]
    assert sent[1:-1] == valid[1:]  # backfill to 20 valid images, in order
    assert "older image omitted" in sent[0]["text"]
    assert "IMAGE_ROUTE_URL_UNSUPPORTED" in sent[-1]["text"]


def test_a_null_detail_is_never_sent_wherever_it_stands_and_an_explicit_auto_stays():
    from ouroboros.vision_image_limits import prepare_image_block_for_route

    plain = _picture(8, 8)
    url = plain["image_url"]["url"]

    def fit(detail_in, detail_beside):
        block = {**plain, "image_url": {"url": url, **detail_in}, **detail_beside}
        return prepare_image_block_for_route(block, CLAUDE)

    assert fit({"detail": None}, {}) == (plain, "")  # inside ``image_url``
    assert fit({"detail": None}, {"detail": None}) == (plain, "")  # in both places
    assert fit({}, {"detail": None}) == (plain, "")  # beside the image
    for nulled in (fit({"detail": "auto"}, {"detail": None})[0], fit({"detail": None}, {"detail": "auto"})[0]):
        assert nulled == {**plain, "image_url": {"url": url, "detail": "auto"}}  # the explicit auto stays, once, inside
    assert fit({"detail": "auto"}, {})[0]["image_url"] == {"url": url, "detail": "auto"}


CLAUDE_CLASSES = [  # what the engine's Claude source declares: no line of it is read from the model's catalog
    {"kind": "image", "mime_types": ["image/png"], "max_bytes": 5 << 20, "max_count": 20, "transport": "base64_stream",
     "roles": ["user", "tool"]},
    {"kind": "file", "mime_types": ["application/pdf"], "max_bytes": 20 << 20, "max_count": 10,
     "max_turn_bytes": 20 << 20, "transport": "base64_stream", "roles": ["user", "tool"]}]


def _claude_engine(monkeypatch, classes):
    from tests._claudexor_input_fixtures import OPS

    engine = SimpleNamespace(operations=lambda **_kw: OPS, close=lambda: None,
                             list_model_sources=lambda **_kw: {"sources": [{"id": "claude", "inputClasses": classes}]},
                             list_source_models=lambda *_a, **_kw: _claude_catalog())
    monkeypatch.setattr(transport, "ensure_owned_gateway", lambda **_kw: engine)
    return engine


@pytest.mark.parametrize("model", ["claude-opus-5-6", "opus", "opus[1m]"])
@pytest.mark.parametrize("declared", ["base64_stream", "base64_inline"])
def test_a_pdf_goes_on_the_source_s_own_word_and_what_it_does_not_name_is_a_note(chat, monkeypatch, model, declared):  # noqa: F811
    """Claude Code carries a PDF itself, so its source's declaration proves it: the catalog names a login, no fingerprint
    and no modality, for a short name too. A source that leaves it to the model's catalog (``WIDE``) proves nothing
    there. Each copy keeps the recipient its Send confirmed."""
    from ouroboros.tools.vision_media import MEDIA_REF_KEY
    from ouroboros.tools.vision_media_recipient import chosen_media_route
    from tests._claudexor_input_fixtures import WIDE

    _claude_engine(monkeypatch, CLAUDE_CLASSES if declared == "base64_stream" else WIDE)
    model = f"claudexor::claude={model}"
    pin = chosen_media_route({"kind": "model", "model": model, "use_local": False}, read=None)
    assert pin["model"] == model and pin["key"]
    content = chat.message(("clip.mp4", MP4), ("brief.pdf", PDF), ("tone.ogg", OGG), ("dot.png", PNG),
                           turn=_turn(model))
    prepared = chat.send(content, model=model)
    assert [part[MEDIA_REF_KEY]["route"] for part in content if MEDIA_REF_KEY in part] == [pin] * 3
    words = json.dumps(prepared, ensure_ascii=False)
    sent = [part["type"] for row in prepared for part in row["content"] if part.get("type") != "text"]
    if declared == "base64_stream":
        assert sent == ["file", "image_url"] and base64.b64encode(PDF).decode() in words
        assert words.count("original omitted") == 2 and words.count("source claude declares no inline audio input") == 1
    else:
        assert sent == ["image_url"] and words.count("original omitted") == 3 and words.count("does not prove") == 2
    assert "When does the tone start?" in words and words.count("no form for it") == 1  # the video has no wire form
    assert not any(base64.b64encode(raw).decode() in words for raw in (MP4, OGG))


@pytest.mark.parametrize("account", ["", "claude-login"], ids=["auto", "pin"])
def test_claude_code_s_pdf_is_uploaded_with_no_ask_the_engine_would_refuse(claude, monkeypatch, account):
    """The engine answers an explicit ``inputRequirements`` of this source with ``catalog_unverified``: the sealed request
    carries the file part alone, and its accepted reply names the recipient by source, profile and its own null."""
    from ouroboros import llm_claudexor_inputs as inputs
    from tests._claudexor_input_fixtures import OPS

    _root, gateway, client = claude
    engine = _claude_engine(monkeypatch, CLAUDE_CLASSES)
    gateway.operation_catalog = OPS
    gateway.list_model_sources, gateway.list_source_models = engine.list_model_sources, engine.list_source_models
    monkeypatch.setattr(transport, "ensure_owned_gateway", lambda **_kw: gateway)
    target, route = client._resolve_remote_target(CLAUDE), inputs.input_route(CLAUDE, model_account_override=account)
    target[inputs.INPUT_BINDING_KEY] = binding = inputs._prove(route, ("file",), transport.observe_inline_inputs(route))
    assert (binding.profile, binding.fingerprint, binding.requirements()) == ("claude-login", "", {})
    target[inputs.RECIPIENT_TARGET_KEY] = {"model": CLAUDE, "key": "claudexor|fixture", "account": account}
    part = {"type": "file", "file": {"filename": "brief.pdf",
                                     "file_data": "data:application/pdf;base64," + base64.b64encode(PDF).decode()}}
    _message, usage = transport.chat_claudexor(target, [{"role": "user", "content": [
        {"type": "text", "text": "Read it."}, part]}], None, model_account_override=account)
    [request] = [json.loads(raw) for raw in gateway.uploaded_bytes]
    assert "inputRequirements" not in request and request["messages"][-1]["content"][-1] == part
    assert usage[inputs.RECIPIENT_TARGET_KEY] == {"model": CLAUDE, "key": "claudexor|fixture"}


# --- The window: the role's own Context window, Max kept where it fits (lead's decision on item 5) --------------------

def _claude_catalog():
    """What the Claude source publishes: its login account, no fingerprint, no window, no output limit."""
    from ouroboros import capability_evidence as ce

    return {"source": "claude", "credentialProfileId": "claude-login", "accountFingerprint": None,
            "observedAt": ce.utc_now_iso(), "provenance": "exact raw transport catalog",
            "models": [{"id": "claude-opus-5-6", "contextWindow": None, "maxContextWindow": None,
                        "maxOutputTokens": None}]}


def _claude_settings(monkeypatch, root, window, *, base=None):
    from ouroboros import capability_evidence as ce
    from ouroboros import config, server_runtime
    from ouroboros.llm import LLMClient

    own = {"OUROBOROS_MODEL": CLAUDE, **({"OUROBOROS_MODEL_CONTEXT_WINDOWS": {"main": window}} if window else {})}
    monkeypatch.setattr(config, "runtime_settings", lambda: {**(base() if base else {}), **own})
    monkeypatch.setattr(config, "DATA_DIR", root)
    monkeypatch.setattr(server_runtime, "apply_runtime_provider_defaults", lambda s: (s, False, []))
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: root)
    monkeypatch.setattr(LLMClient, "claudexor_model_catalog", staticmethod(lambda *_a, **_kw: _claude_catalog()),
                        raising=False)


@pytest.mark.parametrize("window,mode,tokens", [
    pytest.param(1_000_000, "max", 1_000_000, id="a-role-window-keeps-max"),
    pytest.param(None, "max", 0, id="b-unknown-window-keeps-max"),
    pytest.param(70_000, "low", 70_000, id="control-a-small-role-window-narrows"),
])
def test_a_start_sizes_by_the_roles_own_window_and_an_unknown_one_keeps_max(tmp_path, monkeypatch, window, mode,
                                                                            tokens):
    from ouroboros import context_fit as cf

    _claude_settings(monkeypatch, tmp_path, window)
    route, evidence = cf.resolve_context_fit_route({"model": CLAUDE, "model_role": "main"}, allow_fetch=True)
    assert route["provider"] == "claudexor" and not route["options"].get("account_fingerprint")
    assert evidence.window_tokens == tokens and (evidence.source == "user_setting") is bool(window)
    core = cf.ContextCore("Core governance. " * 4000, "", "", "", "", "", '"Assignment"')
    plan = cf.build_context_fit_plan(None, core, {"model": CLAUDE, "model_role": "main", "task_metadata": {}},
                                     preferred_mode="max", route_resolver=cf.resolve_context_fit_route)
    assert (plan.initial_mode == "max") is (mode == "max") and plan.window_tokens == tokens


# --- A model chosen for one work (its lead) on Main's own Claude Code route -------------------------------------------

NAMED = "claudexor@work::claude=claude-opus-5-6[1m]"  # the same request on a named engine


def _mains_size(main=CLAUDE, accounts=None):
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY

    return {"OUROBOROS_MODEL": main, MODEL_CONTEXT_WINDOWS_KEY: {"main": 820_000}, MODEL_ACCOUNTS_KEY: accounts or {}}


@pytest.mark.parametrize("main,model,role,accounts,declared", [
    pytest.param(CLAUDE, CLAUDE, "lead", {}, (820_000, "main", ""), id="same-route-both-auto"),
    pytest.param(NAMED, NAMED, "lead", {}, (820_000, "main", ""), id="same-named-engine"),
    pytest.param(CLAUDE, CLAUDE, "main", {}, (820_000, "main", ""), id="control-main-itself"),
    pytest.param(CLAUDE, CLAUDE, "lead", {"main": "claude-login"}, (0, "lead", ""), id="main-pinned"),
    pytest.param(CLAUDE, NAMED, "lead", {}, (0, "lead", ""), id="another-engine"),
    pytest.param(CLAUDE, "claudexor::claude=claude-sonnet-5-6", "lead", {}, (0, "lead", ""), id="another-model"),
    pytest.param(CLAUDE, "claudexor::claude=opus", "lead", {}, (0, "lead", ""), id="an-alias-is-another-request"),
    pytest.param(MODEL, CLAUDE, "lead", {}, (0, "lead", ""), id="main-on-another-source"),
    pytest.param(MODEL, MODEL, "lead", {}, (0, "lead", ""), id="another-source-as-before"),
    pytest.param(CLAUDE, CLAUDE, "fallback:0", {}, (0, "fallback:0", ""), id="a-fallback-keeps-its-own"),
    pytest.param(CLAUDE, CLAUDE, "subagent:worker", {}, (0, "subagent:worker", ""), id="a-helper-keeps-its-own"),
])
def test_only_a_lead_on_mains_own_claude_route_starts_from_mains_size(main, model, role, accounts, declared):
    from ouroboros.response_limits import role_window_declaration

    assert role_window_declaration(model, role, use_local=False, settings=_mains_size(main, accounts)) == declared


@pytest.mark.parametrize("stated,stale,pin,window", [
    pytest.param(0, False, "", 820_000, id="no-window-stated"),
    pytest.param(1_000_000, False, "", 820_000, id="a-larger-one-stated"),
    pytest.param(200_000, True, "", 820_000, id="a-stale-smaller-one"),
    pytest.param(200_000, False, "", 200_000, id="a-fresh-smaller-one-stands"),
    pytest.param(0, False, "claude-login", 0, id="a-pinned-lead-takes-none"),
])
def test_a_leads_inherited_size_yields_to_a_smaller_fresh_window_and_to_its_own_account(stated, stale, pin, window):
    from ouroboros import capability_evidence as ce
    from ouroboros.response_limits import resolve_role_window

    evidence = ce.CapabilityEvidence(stated, "confirmed" if stated else "unprobeable", "metadata", "fixture-route",
                                     model=CLAUDE, provider="claudexor", stale=stale)
    sized, inherited = resolve_role_window(evidence, model=CLAUDE, role="lead", use_local=False,
                                           settings=_mains_size(), account_pin=pin)
    assert sized.window_tokens == window
    if window == 820_000:  # an owner's sizing assertion, no evidence of capacity
        assert inherited == {"role": "main", "tokens": 820_000, "limited_by_account": False}
        assert (sized.source, sized.detail) == ("user_setting", "Window inherited from main")
    else:
        assert inherited is None and sized is evidence


def test_the_size_pins_no_send_and_a_pinned_lead_is_not_sized_by_main(tmp_path, monkeypatch):
    from ouroboros import context_fit as cf

    _claude_settings(monkeypatch, tmp_path, 820_000)
    lead = {"model": CLAUDE, "use_local_model": False, "model_role": "lead"}
    answers = [cf.resolve_context_fit_route({**lead, **pin}, allow_fetch=True)
               for pin in ({}, {"credential_profile_id": "claude-login"})]
    assert [(route["account_pin"], evidence.window_tokens) for route, evidence in answers] == [
        ("", 820_000), ("claude-login", 0)]


def _wide_core():
    """A small core beside about 500,000 tokens of memory in live shape; every page and conversation has a telling."""
    from ouroboros import context_fit as cf
    from ouroboros.memory_view_job import canonical_view
    from tests import _memory_view_synthetic as syn

    memory = syn.snapshot(story=syn.placed_pages(540, 2_500), conversations=[
        syn.conversation(i, words=6, word_chars=800) for i in range(120)], room_facts=syn.room(
            "1", lane2=12, lane1=[syn.spoken(i, "human", 2_000) for i in range(4)]))
    return cf.ContextCore("Core governance. " * 1_500, "BIBLE text. " * 300, "ARCH text. " * 800, "DEV text. " * 300,
                          "Semi stable.", "Dynamic.", '"Assignment"', memory_view=canonical_view(memory))


def _unstated(monkeypatch, core, model):
    """A Max start on a route that states no window."""
    from ouroboros import capability_evidence as ce, context_fit as cf

    monkeypatch.setattr(cf, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    return cf.build_context_fit_plan(None, core, {"id": "tlead", "chat_id": 1}, preferred_mode="max",
        route_resolver=lambda *_a, **_kw: ({"model": model, "provider": "claudexor", "model_role": "lead"},
                                           ce.CapabilityEvidence(0, "unprobeable", "none", "fixture-route")))


@pytest.mark.parametrize("resumed", [False, True], ids=["first-dispatch", "cold-resume"])
def test_a_lead_on_mains_claude_route_is_fitted_to_mains_size_at_its_start_and_its_return(tmp_path, monkeypatch, resumed):
    from ouroboros import context_fit as cf, held_notes, owner_wait

    _claude_settings(monkeypatch, tmp_path, 300_000)
    monkeypatch.setattr(cf, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    core, task = _wide_core(), {"id": "tlead", "chat_id": 1, "task_metadata": {
        "lead": {"source": "room", "model": CLAUDE, "use_local": False}}}
    if resumed:  # the saved work's own route and role, in a new process
        core = dataclasses.replace(core, held_note_resume=held_notes.restored_capture(
            {"messages": [{"role": "assistant", "content": "Continue."}]}))
        ask, _effort = owner_wait.context_start_route(SimpleNamespace(task_metadata={}), task, {
            "route": {"active_model": CLAUDE, "active_use_local": False, "active_effort": "none",
                      "route_choice": {"kind": "explicit", "source": "switch_model"}},
            "messages": [], "context_model_role": "lead"}, "high")
    else:
        ask = cf.RouteQuestion(task, cf.resolve_context_fit_route)
    plan = cf.build_context_fit_plan(None, core, task, preferred_mode="max", route_resolver=ask)
    shown = plan.projection(plan.initial_mode)
    assert (plan.model, plan.model_role, plan.window_tokens, plan.account_pin) == (CLAUDE, "lead", 300_000, "")
    assert shown.calibrated_tokens + plan.output_reserve_tokens <= 300_000  # the request its first send makes


def test_a_restored_leads_rebind_narrows_the_view_to_mains_size(tmp_path, monkeypatch):
    from ouroboros import context, context_fit as cf, loop
    from ouroboros.tools.registry import ToolRegistry

    whole = dataclasses.replace(_unstated(monkeypatch, _wide_core(), MODEL), model=CLAUDE)  # saved before any size was known
    _claude_settings(monkeypatch, tmp_path, 300_000)
    monkeypatch.setattr(context, "_context_fit_route", cf.resolve_context_fit_route)
    tools = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    tools._ctx.task_id = "tlead"
    rebound, mode = loop._rebind_context_fit_plan(whole, tools, whole.messages_for("max"), model=CLAUDE, use_local=False,
                                                  tool_schemas=[], model_role="lead")
    assert whole.projection("max").calibrated_tokens > 400_000 and rebound.window_tokens == 300_000
    assert rebound.projection(mode).calibrated_tokens <= rebound.window_record.admitted


# --- A real Main loop on the source: its role window 1,000,000 and no fallback model ----------------------------------

OVERFLOW = _refused("context_overflow", "The conversation exceeds the model's context window.", {
    "terminalReason": "prompt_too_long",  # the provider's own refusal: its CLI's check never sees the system prompt
    "failure": {"cause": "context_overflow", "scope": "request", "generation": "not_started"}})
COMPACTED = _answered(message=None, outcome="incomplete", problem={  # its CLI shortened the conversation by itself
    "code": "context_overflow", "message": "Claude Code compacted the conversation instead of sending it; the reply is "
    "withheld.", "retryable": False, "context": {
        "nativeCompaction": {"trigger": "auto", "preTokens": 190000},
        "failure": {"cause": "context_overflow", "scope": "request", "generation": "started"}}})
OUTGROWN = {**COMPACTED, "problem": {**OVERFLOW["problem"], "context": {  # it wrote, then its next request did not fit
    "failure": {"cause": "context_overflow", "scope": "request", "generation": "started"}}}}
WITHHELD = _answered(message=None, outcome="incomplete", problem={  # a started step whose reply is lost, size not named
    "code": "provider_incomplete", "message": "Claude Code's run was cut off before it provably ended; no reply is "
    "returned.", "retryable": False, "context": {
        "reason": "stream_cut", "failure": {"cause": "unknown", "scope": "request", "generation": "started"}}})
FROM_CODEX = {**COMPACTED, "route": dict(ROUTE)}  # the same shape under another source's receipt


def _bill(row):
    """What an attempt's row counted and is worth; its price stays unknown, never 0."""
    return row["prompt_tokens"], row["completion_tokens"], row["cost_evidence"]["valuationUsd"], row["cost_usd"]


def _billed(answer):
    return answer["usage"]["input_tokens"], answer["usage"]["output_tokens"], answer["cost"]["valuationUsd"], None


@pytest.mark.parametrize("refusal", [OVERFLOW, COMPACTED, OUTGROWN], ids=["refused", "compacted-by-its-cli", "outgrown"])
def test_a_request_that_did_not_fit_is_a_size_refusal_also_where_the_cli_shortened_it(claude, monkeypatch, refusal):
    root, gateway, client = claude
    gateway.results, route = [refusal], "claudexor::claude=claude-opus-5-6"
    with pytest.raises(transport.ClaudexorModelError) as raised:
        client.chat([{"role": "user", "content": "hi"}], route)
    assert _verdict(raised.value) == ("context_overflow", False)  # so Main folds its context instead of ending the work
    assert raised.value.physical_attempt_capture.state == "settled"  # and the refused bytes are there to be shrunk
    assert "_density_route_confirmed" not in raised.value.usage
    assert raised.value.usage["claudexor"]["problem"] == refusal["problem"]  # what its CLI did stays readable
    (row,) = ledger_rows(root)
    assert row["model_response"] == {"outcome": "failed", "cause": "context_overflow"} and _bill(row) == _billed(refusal)
    assert observe_route(root, monkeypatch, route)["failure_causes"] == [
        {"status": None, "words": "context_overflow", "count": 1}]


@pytest.mark.parametrize("model,answer,cause", [
    pytest.param(CLAUDE, COMPACTED, "context_overflow", id="compacted-by-its-cli"),
    pytest.param(CLAUDE, WITHHELD, "response_rejected", id="withheld-for-another-reason"),
    pytest.param(MODEL, FROM_CODEX, "response_rejected", id="the-same-shape-from-codex"),
    # Another model's window says nothing of the asked one's: the substitution stays the cause.
    pytest.param(CLAUDE, {**COMPACTED, "modelMismatch": {"requested": "claude-opus-5-6", "observed": "claude-haiku-5-5"}},
                 "model_substituted", id="another-model-answered"),
])
def test_an_answer_read_after_a_restart_has_the_cause_and_the_bill_it_has_live(claude, monkeypatch, model, answer, cause):
    """The same answer twice: received live, then left by a process that ends while the engine answers. The next process
    settles that operation from the engine's record; the bytes it keeps say the same without the engine."""
    from ouroboros import claudexor_daemon
    from ouroboros.task_results import write_task_result
    from ouroboros.terminal_cost_reconciliation import reconcile_abandoned_usage
    from supervisor import queue

    def leaves(*_args, **_kwargs):
        raise SystemExit

    root, gateway, client = claude
    ask, gateway.results, gateway.dispatch = [{"role": "user", "content": "hi"}], [answer] * 2, ["response_received"] * 2
    monkeypatch.setattr(transport.config, "get_model_substitution_redos", lambda: 0)
    with pytest.raises(transport.ClaudexorModelError):
        client.chat(ask, model)
    with monkeypatch.context() as leaving:
        leaving.setattr(gateway, "get_model_result", leaves)
        with pytest.raises(SystemExit):
            client.chat(ask, model)
    live, left = ledger_rows(root)
    assert left["state"] == "unresolved" and "model_response" not in left  # sent, and nothing known of its answer yet
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda: gateway)
    monkeypatch.setattr(queue, "task_has_live_ownership", lambda *_args, **_kwargs: False)
    write_task_result(root, "task-one", "cancelled", result="Left.", budget_drive_root=str(root))
    reconcile_abandoned_usage(root)
    _live, read = ledger_rows(root)
    assert live["model_response"] == read["model_response"] == {"outcome": "failed", "cause": cause}
    assert live["state"] == read["state"] == "settled" and _bill(live) == _bill(read) == _billed(answer)
    ending, usage, _cost, _final = transport.recover_model_attempt(
        root, left, gateway_factory=lambda: pytest.fail("the kept bytes answer by themselves"))
    assert (ending, usage.model_observation) == ("settled", (left["attempt_id"], read["model_response"]))
    assert len(gateway.creates) == 2  # nothing is generated again


@pytest.mark.parametrize("answer,state,dispatch,ends,said", [
    pytest.param(COMPACTED, "cancelled", "response_received", "operation", {"outcome": "unknown"}, id="cancelled"),
    pytest.param({**COMPACTED, "outcome": "unknown"}, "failed", "unknown", "message", {"outcome": "unknown"},
                 id="unknown"),
    *(pytest.param({**COMPACTED, **broken}, "failed", "response_received", "message",
                   {"outcome": "failed", "cause": "response_rejected"}, id=f"unreadable-{next(iter(broken))}-{at}")
      for at, broken in enumerate(({"route": None}, {"problem": {"code": "x", "context": "context_overflow"}},
                                   {"problem": {"code": "x", "context": {"failure": "context_overflow"}}}))),
])
def test_a_cancelled_unknown_or_unreadable_end_is_never_read_as_a_size_refusal(answer, state, dispatch, ends, said):
    from ouroboros.claudexor_model_recovery import operation_receipt, result_rejection

    assert result_rejection(answer, state) == ends
    assert operation_receipt(answer, state, dispatch_state=dispatch) == said


@pytest.fixture
def main_work(main_call, monkeypatch, tmp_path):  # noqa: F811
    """A work's own life on the simulator. ``start(task_id)`` captures it as production does; ``run(plan, *results)``
    answers it, and one operation more or fewer than those results fails; ``resume(plan)`` loads the state it saves in
    a new registry. ``ran``: what the existing ``read_file`` handler was given. ``rows()``: the ledger's attempts."""
    from ouroboros import config, context, loop, owner_wait
    from ouroboros import context_fit as cf
    from ouroboros import memory_view as mv
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
    from ouroboros.tool_policy import initial_tool_schemas
    from tests import _memory_view_synthetic as syn
    from tests._memory_view_context import world
    from tests._reference_book_fixtures import booked
    from tests._usage_store_testing import attempt_rows_in_start_order

    ctx, gateway, owner, events, _decide, _observations = main_call
    for key, value in {"OUROBOROS_CONTEXT_MODE": "max", "OUROBOROS_TASK_REVIEW_MODE": "off",
                       "OUROBOROS_SAFETY_MODE": "off", "OUROBOROS_MAX_ROUNDS": "4", "MCP_ENABLED": "false",
                       "OUROBOROS_IMAGE_INPUT_MODE": "inline", "OUROBOROS_MODEL": CLAUDE,
                       "OUROBOROS_MODEL_FALLBACKS": ""}.items():
        monkeypatch.setenv(key, value)
    for key in ("USE_LOCAL_MAIN", "USE_LOCAL_FALLBACK", MODEL_ACCOUNTS_KEY):
        monkeypatch.delenv(key, raising=False)
    _claude_settings(monkeypatch, config.DATA_DIR, 1_000_000, base=config.runtime_settings)
    monkeypatch.setattr(ctx.llm, "claudexor_model_sources", lambda: deepcopy(SOURCES))
    monkeypatch.setattr(ctx.llm, "claudexor_model_catalog", lambda *_a, **_kw: _claude_catalog())
    monkeypatch.setattr(transport, "model_sources", lambda **_kw: deepcopy(SOURCES))
    monkeypatch.setattr(transport, "owned_engine_version", _turn_engine)
    monkeypatch.setattr(context, "_context_fit_route", cf.resolve_context_fit_route)  # the production route builder
    env, store, _rooms = world(tmp_path / "w")
    (ctx.drive_root / "note.md").write_text("one\ntwo\nthree\n", encoding="utf-8")
    work = SimpleNamespace(ctx=ctx, gateway=gateway, ran=[], roomy=False)
    gateway.results, gateway.dispatch = [], []

    def registry():
        work.tools = tools = _loop_tools(ctx, owner)
        tools._ctx.task_model_override, tools._ctx.task_metadata = CLAUDE, {"model_role": "main"}
        tools._ctx.model_wait_context = owner
        work.read_file = tools._entries["read_file"].handler

        @functools.wraps(work.read_file)
        def counted(tool_ctx, **kwargs):
            work.ran.append({key: value for key, value in kwargs.items() if not key.startswith("_")})
            return work.read_file(tool_ctx, **kwargs)

        tools.override_handler("read_file", counted)

    def start(task_id):
        task = {"type": "task", "text": "hi", "id": task_id, "chat_id": 1}
        core = context._capture_context_core(env, store, task, None, None)
        if work.roomy:  # a live-scale memory view and a real Body Map: a refusal has something to fold
            core = booked(dataclasses.replace(core, memory_view=mv.snapshot_from_json(mv.snapshot_json(
                syn.live_scale(groups=4, word_chars=1_000)))), tmp_path / "b", headings=12, body="Its facts. " * 48)
        return context._build_context_fit_plan(env, core, task, preferred_mode="max",
                                               tool_schemas=initial_tool_schemas(work.tools, context_mode="max"),
                                               route_resolver=cf.resolve_context_fit_route)

    def run(plan, *results, history=(), resumed=False):
        if not resumed:
            ctx.messages[:] = [*plan.messages_for("max"), *deepcopy(list(history))]
        before = len(gateway.uploads)
        gateway.results += results
        gateway.dispatch += ["not_started" if (row["problem"] or {}).get("code") in {"unsupported_input", "auth_changed"} else
                             "response_received" for row in results]
        with monkeypatch.context() as bounded:
            _bounded_creates(bounded, gateway, before + len(results))
            text, usage, _trace = run_simulated_model_loop(ctx, work.tools, events, plan)
        sent = [payload for payload, _key in gateway.uploads[before:]]
        assert len(sent) == len(results), text
        return text, sent, usage

    def resume(plan, usage=None):
        saved = json.loads(json.dumps(owner_wait.continuation_state(
            work.tools._ctx, list(ctx.messages), {"reasoning_notes": [], "tool_calls": []}, usage or {}, 3,
            initial_tool_schemas(work.tools, context_mode="max"), set())))
        saved.update(wait_id="w-door", quiz_id="", reason="owner")
        registry()
        work.tools._ctx.owner_wait_resume = {"wait_id": "w-door", "quiz_id": "", "reason": "owner"}
        work.tools._ctx.owner_wait_callback = lambda _ctx, _checkpoint: "answered"
        loaded = [saved]
        monkeypatch.setattr(loop, "load_owner_wait", lambda _ctx, *_a, **_kw: loaded.pop() if loaded else {})
        return saved

    registry()
    work.start, work.run, work.resume = start, run, resume
    work.rows = lambda: attempt_rows_in_start_order(ctx.drive_root)
    return work


def _modes(work):
    """The mode each physical attempt really went out in, by its own ledger row."""
    return [row["physical_context"]["rendered_mode"] for row in work.rows()]


def _words(payload):
    return json.dumps(payload["messages"], ensure_ascii=False)


def test_main_works_on_claude_code_runs_its_tool_once_and_answers(main_work):
    plan = main_work.start("tmain")
    assert (plan.initial_mode, plan.window_tokens) == ("max", 1_000_000)  # the role's window, Max
    call = ("read_file", {"path": "note.md", "start_line": 3})
    text, (first, second), _usage = main_work.run(plan, _answered("Reading.", [call]), _answered("Done."))
    assert text == "Done." and main_work.ran == [call[1]]  # the existing handler, once, with the arguments as sent
    kept = len(first["messages"])
    assert second["messages"][:kept] == first["messages"]  # what was said before goes again unchanged
    said, shown = second["messages"][kept:kept + 2]
    assert said["content"] == "Reading." and said["tool_calls"][0]["function"]["arguments"] == json.dumps(call[1])
    assert shown["tool_call_id"] == said["tool_calls"][0]["id"] and shown["content"].endswith("3\tthree\n")
    assert first["account"] == {"mode": "auto"}
    assert second["account"] == {"mode": "auto", "preferredProfileId": ANSWERED["credentialProfileId"]}
    same = ("source", "model", "tools", "options")  # the same tools and limits in both requests
    assert [first[key] for key in same] == [second[key] for key in same] and first["model"] == "claude-opus-5-6[1m]"
    assert not any("nativeContinuation" in row for payload in (first, second) for row in payload["messages"])
    assert first["nativeContinuation"] is second["nativeContinuation"] is None  # no active turn of any route either
    assert not main_work.tools._ctx.context_fit_plan.model_route["accountFingerprint"]  # and no name in its place
    spent = [(row["cost_usd"], row["cost_evidence"]["valuationUsd"]) for row in main_work.rows()]
    assert spent == [(None, 0.0123)] * 2  # the price stays unknown beside its list-price valuation, never 0


def test_stateless_auto_keeps_the_answering_profile_across_resume_only(main_work):
    plan = main_work.start("task-one")
    answered = {**ANSWERED, "credentialProfileId": "rotated"}
    _, _, usage = main_work.run(plan, _answered("Saved.", route=answered))
    main_work.resume(plan, usage)
    text, (resumed,), _ = main_work.run(main_work.start("task-one"), _answered("Back."), resumed=True)
    assert text == "Back." and resumed["account"] == {"mode": "auto", "preferredProfileId": "rotated"}
    _, (fresh,), _ = main_work.run(main_work.start("tnext"), _answered())
    assert fresh["account"] == {"mode": "auto"}


def test_auto_advice_tracks_a_usable_response_and_never_creates_a_binding(monkeypatch):
    from ouroboros.llm_substitution import _FAILED_PROFILE, send_account

    request = "claudexor@work::claude=opus"
    target = {"source": "claude", "connection": "work", "resolved_model": "opus", "usage_model": request,
              "_density_engine": "engine-a"}
    receipt = {"stateless_auto": ["this", "lead", "engine-a"], "usable_reply": True, "requested_profile": "",
               "provider": "claudexor", "observed_route": ANSWERED, "resolved_model": request}
    work = SimpleNamespace(task_id="this", _accumulated_usage={"_last_llm_call_meta": receipt})
    monkeypatch.setattr(transport, "current_model_wait", lambda: SimpleNamespace(tool_context=work))
    params = {"model_role": "lead", "model_account_override": "", "cache_affinity": "scope"}
    prefer = {"mode": "auto", "preferredProfileId": ANSWERED["credentialProfileId"]}
    bare = {"mode": "auto"}
    assert send_account(target, [], params, work=work) == (prefer, {})
    for changed in ({"usable_reply": False}, {"requested_profile": "pinned"}, {"failure_code": "refused"},
                    {"resolved_model": CLAUDE}, {"observed_route": ROUTE}, {"stateless_auto": ["other", "lead", "engine-a"]}):
        work._accumulated_usage["_last_llm_call_meta"] = {**receipt, **changed}
        assert send_account(target, [], params, work=work) == (bare, {})
    work._accumulated_usage["_last_llm_call_meta"] = receipt
    assert send_account({**target, "_density_engine": "repointed"}, [], params, work=work) == (bare, {})
    assert send_account(target, [], {**params, "model_role": "main"}, work=work) == (bare, {})
    assert send_account(target, [], {**params, "_no_account_preference": True}, work=work) == (bare, {})
    assert send_account(target, [], {**params, "model_account_override": "chosen"}, work=work)[0] == {
        "mode": "pin", "profileId": "chosen"}
    token = _FAILED_PROFILE.set(("scope", "claude", "opus", ANSWERED["credentialProfileId"]))
    try:
        assert [transport._request(dict(target), [], None, {**params, "prospective": priced})["account"]
                for priced in (True, False, False)] == [bare, bare, prefer]
    finally:
        _FAILED_PROFILE.reset(token)


def _reply_lost(**limits):
    """990,000 read and 3,000 written, both inside the stated million, and no reply: a further request was refused."""
    refused = _answered(message=None, outcome="incomplete", problem={"code": "context_overflow", "message": "It did not fit.",
        "retryable": False, "context": {"terminalReason": "blocking_limit", "failure": {
            "cause": "context_overflow", "scope": "request", "generation": "started"}}})
    return {**refused, "usage": {**refused["usage"], "input_tokens": 990_000, "output_tokens": 3_000}, "modelLimits": {
        "model": "claude-opus-5-6", "contextWindow": 1_000_000, "maxOutputTokens": 64_000, "firstInputTokens": 990_000, **limits}}


def test_a_lost_reply_after_a_repaired_send_is_asked_for_again_under_the_rebuilt_calls_own_admission(main_work, monkeypatch):
    """The sign-in changed before the send, so the work built its request anew. That request's reply is lost: it goes once more
    as it was, held to its own fit and checked by its own predicate."""
    from ouroboros import loop_model_call

    prepared, checked, prepare = [], [], loop_model_call._reprepare_waiting_main

    def rebuilt(*args, **kwargs):
        call = prepare(*args, **kwargs)
        own = dataclasses.replace(call, physical_context=dataclasses.replace(call.physical_context, capacity_total_tokens=1_234_567),
                      candidate_predicate=lambda request: checked.append(request.physical_context) or True)
        prepared.append(own)
        return own

    monkeypatch.setattr(loop_model_call, "_reprepare_waiting_main", rebuilt)
    changed = _answered(message=None, outcome="failed", problem={"code": "auth_changed", "message": "Signed in anew.", "retryable": True})
    text, sent, _usage = main_work.run(main_work.start("task-one"), changed, _reply_lost(), _answered("Done."))
    assert text == "Done." and len(prepared) == 1
    assert len(sent[1]["messages"]) == len(sent[2]["messages"]) and sent[1]["options"] == sent[2]["options"]
    totals = [row["physical_context"]["capacity_total_tokens"] for row in main_work.rows()]
    assert totals[0] != 1_234_567 and totals[1:] == [1_234_567] * 2
    assert [context.capacity_total_tokens for context in checked] == [1_234_567] * 2


def _tool_answers(payload):
    return [row["content"] for row in payload["messages"] if row["role"] == "tool"]


def test_a_wrong_type_refuses_its_own_call_and_the_work_goes_on(main_work):
    wrong, right = {"path": "note.md", "start_line": "3"}, {"path": "note.md", "start_line": 3}
    beside = {"path": "note.md", "start_line": 2}
    assert main_work.read_file(main_work.tools._ctx, **wrong).endswith("3\tthree\n")  # the handler would have taken it
    text, (first, second, third), _usage = main_work.run(
        main_work.start("tmain"), _answered("Reading.", [("read_file", wrong), ("read_file", beside)]),
        _answered("Once more.", [("read_file", right)]), _answered("Done."))
    assert text == "Done." and main_work.ran == [beside, right]
    said = second["messages"][len(first["messages"])]
    assert said["content"] == "Reading." and len(said["tool_calls"]) == 2  # its words and both calls stay in the work
    refused, read, again = _tool_answers(third)
    assert all(part in refused for part in ("TOOL_ARG_ERROR", "read_file", "start_line", "integer",
                                            "got string", "Nothing ran", "declared JSON types"))
    assert "2\ttwo\n" in read and again.endswith("lines 3–3 of 3\n     3\tthree\n")
    calls = map(json.loads, (main_work.ctx.drive_logs / "tools.jsonl").read_text(encoding="utf-8").splitlines())
    settled = sorted((row["is_error"], row["tool_result_code"]) for row in calls if row["type"] == "tool_call")
    assert settled == [(False, "OK"), (False, "OK"), (True, "TOOL_ARG_ERROR")]  # one receipt for each call asked
    assert "[PROVIDER_UNAVAILABLE]" not in _words(third)  # no lost reply, no closing request in its place
    assert [row["cost_evidence"]["valuationUsd"] for row in main_work.rows()] == [0.0123] * 3  # each reply paid once


def test_the_tool_behind_the_door_is_judged_and_a_git_one_is_never_entered(main_work):
    def through(name, **arguments):
        return "call_tool", {"name": name, "arguments": arguments}

    picked, found = _recorded(main_work.tools, "cherry_pick_pr_commits"), _recorded(main_work.tools, "search_code")
    text, (_first, second, _third), _usage = main_work.run(
        main_work.start("tmain"), _answered("Both.", [
            through("cherry_pick_pr_commits", shas=["a" * 40], stop_on_conflict=None),
            through("search_code", query="t.o", regex="false")]),
        _answered("Once more.", [through("search_code", query="t.o", regex=False)]), _answered("Done."))
    assert text == "Done." and picked == [] and found == [{"query": "t.o", "regex": False}]
    pick, search = _tool_answers(second)
    assert "(cherry_pick_pr_commits): stop_on_conflict must be boolean, got null. Nothing ran;" in pick
    assert "Leave an optional argument out" in pick and "(search_code): regex must be boolean, got string." in search


def test_the_reply_that_asked_decides_and_not_the_model_in_settings(main_call, monkeypatch):  # noqa: F811
    """Codex is the work's own model and its call runs as on every other route. The next round, which it refuses, is
    answered by the Claude Code fallback: the same call of that reply is judged."""
    spare, wrong, given = "claude-opus-5-6", {"path": "note.md", "start_line": "3"}, []
    monkeypatch.setattr(transport, "model_sources", lambda **_kw: deepcopy(SOURCES))
    monkeypatch.setattr(transport, "owned_engine_version", _turn_engine)

    def asks(route):
        return _answered("Reading.", [("read_file", wrong)], route=dict(route)), "response_received"

    def steps(tools):
        given.append(_recorded(tools, "read_file"))
        ends = _answered("", [("finish_task", {"action": "finish", "answer": "Done."})]), "response_received"
        return {"exact-model": [asks(ROUTE), _BAD], spare: [asks(ANSWERED), ends]}

    run = _scripted_round(main_call, monkeypatch, [f"claudexor::claude={spare}"], steps)
    # Whoever takes a work over is asked once more before its answer goes: the host's own rule of a changed model.
    assert (run.models, run.text) == (["exact-model", "exact-model", spare, spare, spare], "Done.")
    ran, refused, _held = _tool_answers(run.uploads[-1][0])[-3:]  # after the scene's own history
    assert ran == "ran" and given == [[wrong]]
    assert refused.startswith("⚠️ TOOL_ARG_ERROR (read_file): start_line must be integer, got string.")


def test_finishing_keeps_its_own_words_for_its_arguments(main_work):
    def finish(answer, **options):
        return _answered("", [("finish_task", {"action": "finish", "answer": answer, **options})])

    text, (_first, second), _usage = main_work.run(
        main_work.start("tmain"), finish("Draft.", silent="false"), finish("Whole.", rationale=None, silent=None))
    assert text == "Whole."  # a null names nothing there, on this route as on every other
    (refused,) = _tool_answers(second)
    assert "COMPLETION_ARGUMENT" in refused and "must be boolean, got" not in refused


def test_unsupported_input_is_never_sent_again_and_only_the_closing_request_follows(main_work):
    """``unsupported_input`` is a request the loop must not repeat (``failure_classification``): the refused one never
    goes again; the provider-unavailable rail asks once for a closing summary (``loop_forced_finalization``), refused
    here too, and the work ends in host words. Both refusals come before Claude Code's CLI starts."""
    text, (first, closing), _usage = main_work.run(main_work.start("tmain"), IMAGE_REFUSED, IMAGE_REFUSED)
    assert "[PROVIDER_UNAVAILABLE]" in _words(closing) and "[PROVIDER_UNAVAILABLE]" not in _words(first)
    assert "The model request did not start generation." in text
    error = transport.ClaudexorModelError(IMAGE_REFUSED["problem"])
    assert _verdict(error) == ("bad_request", False) and "reason=image_too_large" in error.display_message


def test_a_turn_claude_code_cannot_replay_ends_the_work_in_those_words_with_nothing_sent(main_work):
    history = [{"role": "assistant", "content": "", "nativeContinuation": deepcopy(NATIVE)},
               {"role": "user", "content": "go on"}]
    text, sent, _usage = main_work.run(main_work.start("tmain"), history=history)
    assert sent == [] and "holds only another model route's native reply, which Claude Code cannot replay; the " \
                          "request was not sent." in text  # the closing request is the same history: refused here too
    assert all(row in main_work.ctx.messages for row in history)  # kept for the route that wrote it


def test_a_work_whose_engine_lost_claude_code_ends_in_the_owners_next_step(main_work, monkeypatch):
    """Its own request and the one closing request, as after any refusal of this kind: neither is repeated or paid."""
    plan = main_work.start("tmain")
    _ends_unoffered(monkeypatch, main_work.gateway)
    text, (_first, closing), _usage = main_work.run(plan, *[_refused("model_source_unavailable", UNOFFERED, {})] * 2)
    assert "[PROVIDER_UNAVAILABLE]" in _words(closing)
    assert "Claudexor accepted the request but does not offer Claude Code now" in text
    assert "Settings › Accounts and keys › Claude Code" in text and "choose another model" in text
    assert not [words for words in (UNOFFERED, "The host could not send it", "not sent") if words in text]
    assert [row["state"] for row in main_work.rows()] == ["released"] * 2


def test_only_a_fitted_image_goes_out_with_its_explicit_auto(main_work):
    bitmap = _picture(8, 8, form="BMP")
    bitmap["image_url"]["detail"] = "auto"
    text, (sent,), _usage = main_work.run(main_work.start("tmain"), _answered("Seen."), history=[
        {"role": "user", "content": [{"type": "text", "text": "Look."}, bitmap, {**_picture(9, 9), "detail": "high"}]}])
    wire = main_work.gateway.uploaded_bytes[0]
    assert text == "Seen." and b"data:image/bmp" not in wire and b"_original_image_url" not in wire
    images = [part for row in sent["messages"] if isinstance(row["content"], list) for part in row["content"]
              if part["type"] == "image_url"]
    assert [part["image_url"].get("detail") for part in images] == ["auto", None] and "detail" not in images[1]
    assert images[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert 'image detail \\"high\\" was not sent' in _words(sent)


def test_a_work_that_overflowed_goes_on_in_low_also_after_a_resume_and_the_next_starts_in_max(main_work):
    """The role's window says 1,000,000 and the source refuses twice. The first numberless refusal folds memory and the
    work stays in Max; the second steps the Body Map to its parts, which is Low (``loop_model_call``'s refusal passes).
    Each retry is strictly smaller. The state the work itself saves keeps Low; a new work starts by the role's window."""
    from ouroboros.llm_substitution import account_bounded_window

    main_work.roomy = True
    plan = main_work.start("tmain")
    text, sent, _usage = main_work.run(plan, COMPACTED, OVERFLOW, _answered("Done."))
    sizes = [len(_words(payload)) for payload in sent]
    assert text == "Done." and sizes[0] > sizes[1] > sizes[2]
    assert ["## Body map (parts and addresses)" in _words(payload) for payload in sent] == [False, False, True]
    assert _modes(main_work) == ["max", "max", "low"]
    assert [row["model_response"].get("cause") for row in main_work.rows()] == ["context_overflow"] * 2 + [None]
    assert main_work.resume(plan)["route"]["active_context_mode"] == "low"
    again = main_work.start("tmain")  # the new process's own capture: whole again, and by itself it would be Max
    assert again.initial_mode == "max"
    text, (whole, folded), _usage = main_work.run(again, OVERFLOW, _answered("Resumed."), resumed=True)
    assert text == "Resumed." and len(_words(folded)) < len(_words(whole))
    assert _modes(main_work)[3:] == ["low", "low"] and "mode low for this window" in _words(whole)
    bound = main_work.tools._ctx.context_fit_plan
    assert not (bound.model_route or {}).get("accountFingerprint")  # nothing stands in for the missing one,
    assert account_bounded_window(bound.window_record, bound.window_record.route_fp) is None  # so no Max is asked back
    text, _sent, _usage = main_work.run(main_work.start("tnext"), _answered("New."))
    assert text == "New." and _modes(main_work)[5:] == ["max"]
