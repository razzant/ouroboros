"""The live Main call rebinds routes without replaying its completed work."""

from copy import deepcopy
from dataclasses import replace
import json
import queue
from types import SimpleNamespace

import pytest

from ouroboros import loop, model_wait, usage_accounting as ua
from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY
from ouroboros.llm_attempt import _attempt_request, _candidate_before_dispatch
from ouroboros.llm_claudexor import ClaudexorModelNotDispatched, cache_key_for_model
from ouroboros.loop_model_call import _reprepare_waiting_main
from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
from ouroboros.send_clock import CLOCK_NOTE_PREFIX
from tests._native_model_testing import (
    MODEL, ROUTE, ROUTE_B, live_wait as live_wait, main_call as main_call, result, setup as setup,
)
from tests.test_llm_claudexor import busy_release as busy_release, ledger
from tests._usage_store_testing import dispatched_attempts
from tests._shared import saved_settings

def _without_context_facts(messages, *, physical=False):
    """Compare protocol/source bytes independently of the required, validated facts tail."""
    from ouroboros.loop_messages import CONTEXT_FACTS_HEADER, CONTEXT_FACTS_NAME

    facts = ([row for row in messages if row.get("role") == "user" and isinstance(row.get("content"), str)
              and row["content"].startswith(CONTEXT_FACTS_HEADER + " ")] if physical else
             [row for row in messages if row.get(HOST_CONTEXT_KIND_KEY) == CONTEXT_FACTS_NAME])
    assert facts, "Main dispatch/reprepare must include its own context facts"
    assert all(row["role"] == "user" and isinstance(row["content"], str)
               and row["content"].startswith(CONTEXT_FACTS_HEADER + " ") for row in facts)
    assert all("name" not in row for row in facts)
    if physical:
        assert all(HOST_CONTEXT_KIND_KEY not in row for row in facts)
    return [row for row in messages if row not in facts]


def _failed(code, route=ROUTE):
    return result(outcome="failed", route=route, problem={"code": code, "message": code})


def _dispatch(ctx):
    return loop._call_round_model(ctx)


def test_native_account_repair_rebinds_real_physical_candidate_before_send(main_call):
    ctx, gateway, controller, _events, _decide, observations = main_call
    original = deepcopy(ctx.messages)
    gateway.results = [_failed("invalid_continuation", ROUTE_B), result(route=ROUTE_B)]
    gateway.dispatch = ["not_started", "response_received"]
    answer, _cost, _mode = _dispatch(ctx)
    assert answer["content"] == result()["message"]["content"]
    rows = ledger(ctx.drive_root)  # one current row per attempt: the released send, then the answered one
    assert [(row["state"], row["revision"]) for row in rows] == [("released", 4), ("settled", 3)]
    assert rows[0]["physical_failure"]["stage"] == "raised_exception"
    dispatched = dispatched_attempts(ctx.drive_root)
    assert dispatched[0]["physical_context"]["route_fp"] == "capacity-account-a"
    assert dispatched[1]["physical_context"]["route_fp"] == "capacity-account-b"
    # The round's frame for a stated 240,000 total nothing has proved: less the reply floor, plus the reserve.
    assert dispatched[1]["physical_context"]["capacity_total_tokens"] == 240_000 - 8_192 + 65_536
    assert observations[0]["model_route"] == ROUTE_B
    assert len(gateway.accepted_operations) == 2 and gateway.creates[0] != gateway.creates[1]
    resent = _without_context_facts(gateway.uploads[1][0]["messages"], physical=True)
    assert "nativeContinuation" not in resent[2]
    # A Main round's repaired send is a new host preparation: canonical rows, then its own clock line.
    assert resent[-1]["content"].startswith(CLOCK_NOTE_PREFIX)
    assert resent[2]["tool_calls"] == original[2]["tool_calls"] and resent[3:-1] == original[3:]
    assert "nativeContinuation" not in ctx.messages[2]
    assert ctx.context_fit_plan.core_sha256 == "a" * 64


@pytest.mark.parametrize("code, kind", [("context_overflow", "context_overflow"), ("provider_failed", "provider_error")])
def test_a_refusal_after_a_repaired_send_comes_through_with_its_type_and_its_route(main_call, monkeypatch, code, kind):
    """The sign-in changed before the first send, so the request was built anew. What refuses that one is told as it is."""
    ctx, gateway, _controller, _events, _decide, _observations = main_call
    monkeypatch.setattr("ouroboros.loop_model_call._recover_context_overflow", lambda *_a, **_kw: (None, None, "max"))
    refused = _failed(code, ROUTE_B)
    refused["problem"].update(retryable=False, context={"failure": {"cause": code, "scope": "request", "generation": "not_started"}})
    gateway.results, gateway.dispatch = [_failed("auth_changed", ROUTE_B), refused], ["not_started", "response_received"]
    answer, _cost, _mode = _dispatch(replace(ctx, max_retries=1))
    usage = ctx.accumulated_usage
    assert answer is None and len(gateway.accepted_operations) == 2
    assert (usage["_last_llm_error_kind"], usage["_model_route"]) == (kind, ROUTE_B)
    assert code in usage["_last_llm_error"] and "AttributeError" not in usage["_last_llm_error"], usage["_last_llm_error"]


def test_quota_auto_wait_rejoins_same_round_then_repairs_changed_account(main_call, monkeypatch):
    ctx, gateway, _controller, events, _decide, observations = main_call
    saved_settings(monkeypatch, ctx.drive_root, OUROBOROS_MODEL_FALLBACKS="")  # no configured route: the wait is in place
    gateway.results = [_failed("subscription_window_exhausted"),
                       _failed("invalid_continuation", ROUTE_B), result(route=ROUTE_B)]
    gateway.dispatch = ["not_started", "not_started", "response_received"]
    answer, cost, mode = _dispatch(ctx)
    assert answer and cost is None and mode == "max"
    assert len(gateway.accepted_operations) == 3
    assert ctx.accumulated_usage["rounds"] == 1
    assert ctx.accumulated_usage["_model_route"] == ROUTE_B
    assert ctx.accumulated_usage["_context_route_fp"] == "capacity-account-b"
    assert any(item["model_route"] == ROUTE_B for item in observations)
    waits = [event for event in list(events.queue) if event.get("type") == "task_model_wait"]
    assert [event["state"] for event in waits] == ["waiting", "waiting", "resolved"]
    assert waits[-1]["resolution"] == "resource_available"
    assert [row["state"] for row in ledger(ctx.drive_root)].count("settled") == 1


def _rotating_main(main_call, monkeypatch, sent_mode="max", fallback=False, narrow=130_000):
    """A Main whose first account holds the whole view and whose answering account, for a Max send, only ``narrow``:
    its tools, the Map line only Max shows, and the route that answers."""
    from ouroboros import capability_evidence as ce, context, context_fit
    from tests._native_model_testing import SIBLING, SIBLING_C, _loop_tools
    from tests._reference_book_fixtures import _core

    ctx, _gateway, owner, _events, _decide, _observations = main_call
    for key, value in {"OUROBOROS_CONTEXT_MODE": "max", "OUROBOROS_TASK_REVIEW_MODE": "off",
                       "OUROBOROS_SAFETY_MODE": "off", "MCP_ENABLED": "false",
                       "OUROBOROS_MODEL": MODEL, "OUROBOROS_MODEL_FALLBACKS": SIBLING if fallback else "",
                       MODEL_ACCOUNTS_KEY: '{"main":"account-a","fallback":[""]}' if fallback else "{}"}.items():
        monkeypatch.setenv(key, value)
    for key in ("USE_LOCAL_MAIN", "USE_LOCAL_FALLBACK"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(loop, "_maybe_inject_finalization_nudges", lambda *_args: False)
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)

    answered_route = SIBLING_C if fallback else ROUTE_B
    answering_model = SIBLING if fallback else MODEL

    def evidence(task, **_kw):
        model = task.get("model", MODEL)
        served = task.get("model_route") or {}
        moved = model == answering_model and served.get("credentialProfileId") == answered_route["credentialProfileId"]
        binding = answered_route if moved else ROUTE_B if model == SIBLING else ROUTE
        window = (narrow if sent_mode == "max" else 800_000) if moved else 1_000_000
        options = {"source_id": "codex", "credential_profile_id": binding["credentialProfileId"],
                   "account_fingerprint": binding["accountFingerprint"]}
        scope = ce.route_fingerprint(provider="claudexor", model=model, options=options)
        now = ce.utc_now_iso()
        return ({"model": model, "provider": "claudexor", "options": options}, ce.CapabilityEvidence(
            window, "confirmed", ce.SOURCE_PROVIDER_METADATA, scope, model, "claudexor", ts=now,
            account_window=(scope, window, "total", now), **options))

    monkeypatch.setattr(context, "_context_fit_route", evidence)
    # Price a long whole Map and a short address-only one. The engine can accept a request for which the
    # host's new account estimate is too large; omit usage on that reply so no density witness changes this fit.
    marker = "Whole-map marker."
    core = replace(_core(ctx.drive_root, arch_words=1, page_chars=800),
                   body_map="## Body map\n\n" + " Internationalization" * 35_000 + "\n" + marker)
    plan = context_fit.build_context_fit_plan(None, core, {"id": ctx.task_id, "type": "task"}, preferred_mode="max",
                                              route_resolver=lambda *_a, **_kw: evidence({}))
    assert plan.initial_mode == "max"
    ctx.context_fit_plan = replace(plan, initial_mode=sent_mode)
    ctx.messages[:] = ctx.context_fit_plan.messages_for(sent_mode)
    return _loop_tools(ctx, owner), marker, answered_route


@pytest.mark.parametrize(("sent_mode", "fallback"), [
    pytest.param("max", False, id="view-narrows"),
    pytest.param("low", False, id="same-low"),
    pytest.param("max", True, id="fallback-auto-view-narrows"),
])
def test_an_auto_account_rotation_records_the_view_the_answer_actually_read(main_call, monkeypatch, sent_mode, fallback):
    from ouroboros.llm_substitution import answered_continuation
    from ouroboros.tools import compact_context
    from ouroboros.tools.compact_context import _max_recipient
    from tests._main_loop import call
    from tests._native_model_testing import _BAD, _bounded_creates, _run_denial_loop

    ctx, gateway, _owner, events, _decide, _observations = main_call
    tools, marker, answered_route = _rotating_main(main_call, monkeypatch, sent_mode, fallback)
    (ctx.drive_root / "source.txt").write_text("Source retained through the rotation.", encoding="utf-8")
    first = result(route=answered_route)
    first["message"].update(call("read_file", {"path": "source.txt"}, "read"))
    first["usage"].update(input_tokens=None, cached_input_tokens=None)
    final = result(route=answered_route)
    final["message"] = {"role": "assistant", "content": "done"}
    gateway.results, gateway.dispatch = [first, final], ["response_received"] * 2
    if fallback:
        refusal, dispatch = deepcopy(_BAD)
        gateway.results.insert(0, refusal)
        gateway.dispatch.insert(0, dispatch)
    sends = len(gateway.results)
    _bounded_creates(monkeypatch, gateway, sends)
    accepted_plans, observed_at_next_send, create = [], [], gateway.create_model_operation
    published, publish = [], compact_context.publish_context_observation

    def record_view(tool_ctx, observation):
        published.append(observation.get("physical_attempt_id"))
        return publish(tool_ctx, observation)

    def record(*args, **kwargs):
        if len(gateway.creates) == sends - 2:
            accepted_plans.append(tools._ctx.context_fit_plan)
        elif len(gateway.creates) == sends - 1:
            observed_at_next_send.append((tools._ctx._last_context_observation, tools._ctx.context_fit_plan))
        return create(*args, **kwargs)

    monkeypatch.setattr(compact_context, "publish_context_observation", record_view)
    monkeypatch.setattr(gateway, "create_model_operation", record)
    assert _run_denial_loop(ctx, tools, events)[0] == "done"
    *rejected, sent, following = dispatched_attempts(ctx.drive_root)
    assert len(rejected) == int(fallback)
    assert published == [sent["attempt_id"], following["attempt_id"]]
    assert [row["physical_context"]["rendered_mode"] for row in (sent, following)] == [sent_mode, "low"]
    *prior, (wire, _), (next_wire, _) = gateway.uploads
    assert wire["account"].get("mode") == next_wire["account"].get("mode") == "auto"
    assert wire["account"].get("preferredProfileId") == ("account-b" if fallback else "account-a")
    assert next_wire["account"].get("preferredProfileId") == answered_route["credentialProfileId"]
    assert "Source retained through the rotation." in json.dumps(next_wire["messages"])
    [(observed, next_plan)] = observed_at_next_send
    assert next_plan.model_route == answered_route
    assert observed["memory_mode"] == sent_mode and observed["physical_attempt_id"] == sent["attempt_id"]
    [accepted_plan] = accepted_plans
    if fallback:
        [(primary_wire, _)] = prior
        assert [payload["model"] for payload in (primary_wire, wire, next_wire)] == ["exact-model", "sibling-model", "sibling-model"]
        assert next_plan.model_role == "fallback:0"
        [trial] = [row["content"] for row in observed["messages"] if row.get(HOST_CONTEXT_KIND_KEY) == "fallback_trial"]
        assert sum(row.get("content") == trial for row in wire["messages"]) == 1
        assert all(row.get("content") != trial for row in primary_wire["messages"])
    assert observed["memory_facts"] == accepted_plan.projection(sent_mode).memory_facts
    assert sorted(observed["tool_schemas"], key=lambda row: row["function"]["name"]) == wire["tools"]
    assert (marker in str(observed["messages"][0]["content"])) == (marker in str(wire["messages"]))
    if sent_mode == "max":
        assert marker in str(wire["messages"]) and marker not in str(next_wire["messages"])
        assert not observed.get("recipient") and _max_recipient(observed, next_plan, "low")[0] is None
    else:
        expected = answered_continuation(first["message"], ROUTE_B)
        assert expected and observed["recipient"] == ["claudexor", MODEL, "", expected, next_plan.window_record.route_fp]
        assert _max_recipient(observed, next_plan, "low")[0] == {"sent": observed["recipient"]}


@pytest.mark.parametrize(("case", "expected"), [
    pytest.param("fold", "applied", id="the-answer-that-rotated"),
    pytest.param("inspected", "binding_mismatch", id="its-inspected-view-once-old-host-rows-left"),
    pytest.param("source", "binding_mismatch", id="a-source-changed-since"),
    pytest.param("frame", "binding_mismatch", id="another-memory-frame"),
])
def test_a_rotated_answers_fold_binds_to_its_own_view_and_to_no_later_change(main_call, monkeypatch, case, expected):
    """After the answer the rebind rewrites only the host's memory frame, so a fold asked in that answer still applies.
    What changes later refuses it: a source, a frame that rebind did not write, or, before a later fold cites the
    revision inspected in that answer, the old host rows that leave where the next request departs."""
    from ouroboros.artifacts import read_actor_source_bytes
    from tests._main_loop import call
    from tests._native_model_testing import _bounded_creates, _reply, _run_denial_loop

    ctx, gateway, _owner, events, _decide, _observations = main_call
    tools, marker, answered_route = _rotating_main(main_call, monkeypatch, narrow=170_000)  # room for an inspect page in Low
    (ctx.drive_root / "source.txt").write_text("Evidence read before the rotation.", encoding="utf-8")
    fold = {"working_note": "The evidence is understood.", "keep_unit_ids": []}
    calls = [(ROUTE, call("read_file", {"path": "source.txt"}, "read")),
             *([(answered_route, call("compact_context", {"inspect": True}, "inspect"))] if case == "inspected" else []),
             (answered_route, call("compact_context", fold, "fold"))]
    gateway.results = [_reply(route, message) for route, message in calls]  # no continuation: only an answer names B
    for row in gateway.results:
        row["usage"].update(input_tokens=None, cached_input_tokens=None)  # no density witness, as above
    gateway.results.append(_reply(answered_route, {"role": "assistant", "content": "done"}))
    gateway.dispatch = ["response_received"] * len(gateway.results)
    _bounded_creates(monkeypatch, gateway, len(gateway.results))
    create, boundary = gateway.create_model_operation, loop._run_round_compaction

    def answer(*args, **kwargs):
        if case == "inspected" and len(gateway.creates) == 2:  # the third answer cites the revision the second inspected
            gateway.results[2]["message"] = call("compact_context", {
                **fold, "expected_view_revision": tools._ctx._inspected_context_view["revision"]}, "fold")
        return create(*args, **kwargs)

    def at_boundary(messages, limit):
        if getattr(tools._ctx, "_pending_compaction", None):
            if case == "source":
                next(row for row in messages if row.get("tool_call_id") == "read")["content"] = "Changed evidence."
            elif case == "frame":
                messages[0]["content"][-1]["text"] += " A later memory frame."
        return boundary(messages, limit)

    monkeypatch.setattr(gateway, "create_model_operation", answer)
    monkeypatch.setattr(loop, "_run_round_compaction", at_boundary)
    assert _run_denial_loop(ctx, tools, events)[0] == "done"
    modes = [row["physical_context"]["rendered_mode"] for row in dispatched_attempts(ctx.drive_root)]
    assert modes == ["max", "max"] + ["low"] * (len(gateway.results) - 2)  # the second answer moved the account
    receipt = tools._ctx._context_view_receipt
    assert receipt["status"] == expected, receipt
    third = json.dumps(gateway.uploads[2][0]["messages"])  # the first request after the rotation
    assert ("superseded host rows (" in third) is (case == "inspected")  # old host rows left inside the inspected view
    assert any(row.get("tool_call_id") == "read" for row in gateway.uploads[-1][0]["messages"]) is (expected != "applied")
    if expected == "applied":
        saved = json.loads(read_actor_source_bytes(ctx.drive_root, "task-one", receipt["checkpoint_ref"]))
        assert marker in str(saved["messages"][0])  # the checkpoint keeps the view that answer read


def linked_rows(ctx, tool_ctx=None):
    """Two invented rows of a linked conversation (``held_note_relay``) appended to ``ctx``'s acting list, their
    record on the work's context (``tool_ctx``, else the round's own): one an accepted request carried (KEPT_WORDS),
    one staged since (PENDING_WORDS), whose links this work cannot read now (no note of it links that conversation).
    Returns the pending row."""
    from ouroboros.context_budget import HOST_TEXT_SHA_KEY, bound_host_row
    from ouroboros.held_note_sources import SOURCE_HEADER, SOURCE_ROWS_KIND, linked_by, source_header

    link = linked_by({"name": "conversation:chat/T/C", "links": [("team-page", "room:1", 3)]})
    kept, pending = (bound_host_row(SOURCE_ROWS_KIND, f"{SOURCE_HEADER}\n{source_header(7, seq, seq, link)}\n{words}")
                     for seq, words in ((4, "KEPT_WORDS: carried by an accepted request."), (5, "PENDING_WORDS: staged since.")))
    ctx.messages.extend([kept, pending])
    (tool_ctx or ctx.tools._ctx)._held_note_relay = {"shown": ["conversation:chat/T/C"],
                                                     "rows": {kept[HOST_TEXT_SHA_KEY]: {"credited": True}}}
    return pending


def test_the_send_after_a_quota_wait_holds_only_the_linked_rows_heard_after_it(main_call, monkeypatch):
    """The send after an in-call wait carries the linked row an accepted request carried and not the pending one
    whose links cannot be read now (``linked_rows``); the send before the wait held both."""
    ctx, gateway, _controller, _events, _decide, _observations = main_call
    saved_settings(monkeypatch, ctx.drive_root, OUROBOROS_MODEL_FALLBACKS="")  # no configured route: the wait is in place
    pending = linked_rows(ctx)
    gateway.results = [_failed("subscription_window_exhausted"), result()]
    gateway.dispatch = ["not_started", "response_received"]
    answer, _cost, _mode = _dispatch(ctx)
    assert answer and len(gateway.uploads) == 2
    before, after = (json.dumps(upload[0]["messages"], ensure_ascii=False) for upload in gateway.uploads)
    assert "KEPT_WORDS" in before and "PENDING_WORDS" in before
    assert "KEPT_WORDS" in after and "PENDING_WORDS" not in after and pending not in ctx.messages


@pytest.mark.parametrize("image_mode", ["off", "caption"])
def test_wait_reprepares_vision_from_canonical_images(main_call, monkeypatch, image_mode):
    from ouroboros import vision_routing

    saved_settings(monkeypatch, main_call[0].drive_root, OUROBOROS_MODEL_FALLBACKS="")  # the wait is in place

    ctx, gateway, _controller, _events, _decide, _observations = main_call
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}}
    ctx.messages[-1]["content"] = [{"type": "text", "text": "Original visual evidence"}, image]
    original = deepcopy(ctx.messages)
    monkeypatch.setattr(vision_routing, "get_image_input_mode", lambda: image_mode)
    monkeypatch.setattr(vision_routing, "resolve_vision_caption_model", lambda *a, **kw: "fixture/vision")
    captions = []

    def caption(*args, **kwargs):
        captions.append(True)
        return "The exact diagram caption", {"prompt_tokens": 2, "completion_tokens": 3, "cost": 0.01}

    monkeypatch.setattr(ctx.llm, "vision_query", caption)
    gateway.results = [_failed("subscription_window_exhausted"), result()]
    gateway.dispatch = ["not_started", "response_received"]
    answer, _, _ = _dispatch(ctx)
    assert answer and len(gateway.accepted_operations) == 2
    # The consumed clock line of the answered send now closes the canonical transcript.
    assert ctx.messages[-1]["content"] == gateway.uploads[1][0]["messages"][-1]["content"]
    canonical = _without_context_facts(ctx.messages)
    assert canonical[:-1] == original  # only the consumed clock may follow the exact source rows
    assert canonical[-2]["content"] == original[-1]["content"]
    sent = [_without_context_facts(item[0]["messages"], physical=True)[-2]["content"] for item in gateway.uploads]
    assert sent[0] == sent[1] and "image_url" not in str(sent)
    assert len(captions) == (1 if image_mode == "caption" else 0)
    assert canonical[-3]["content"] == "verified read A"


def test_main_authored_checkpoint_after_a_real_projected_image_wait(main_call, monkeypatch, tmp_path):
    from ouroboros import vision_routing
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.tools.registry import ToolRegistry
    from tests._main_loop import call

    ctx, gateway, controller, events, _decide, _observations = main_call
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "max")
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "off")
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_SAFETY_MODE", "off")
    monkeypatch.setenv("MCP_ENABLED", "false")
    monkeypatch.setattr(loop, "_maybe_inject_finalization_nudges", lambda *_a: False)
    monkeypatch.setattr(vision_routing, "get_image_input_mode", lambda: "off")
    registry = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=ctx.drive_root)
    registry._ctx.repo_dir.mkdir()
    (registry._ctx.repo_dir / "source.txt").write_text("Complete evidence.\n" * 160, encoding="utf-8")
    registry._ctx.context_fit_plan = ctx.context_fit_plan
    registry._ctx.task_model_override = MODEL
    controller.tool_context = registry._ctx
    image_turn = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}}]}
    def response(message):
        row = result()
        row["message"] = message
        return row
    gateway.results = [response(call("read_file", {"path": "source.txt"}, "read")),
        _failed("subscription_window_exhausted"),
        response(call("compact_context", {"working_note": "The image and source remain available.", "keep_unit_ids": []}, "compact")),
        response({"role": "assistant", "content": "done"})]
    gateway.dispatch = ["response_received", "not_started", "response_received", "response_received"]
    answer, _, _ = loop.run_llm_loop(
        messages=[*ctx.context_fit_plan.messages_for("max"), deepcopy(image_turn)], tools=registry,
        llm=ctx.llm, drive_root=ctx.drive_root, drive_logs=ctx.drive_logs,
        incoming_messages=queue.Queue(), emit_progress=lambda *a, **kw: None,
        event_queue=events, task_id="task-one")
    assert answer == "done" and len(gateway.accepted_operations) == 4
    receipt = registry._ctx._context_view_receipt
    assert receipt["status"] == "applied"
    checkpoint = json.loads(read_actor_source_bytes(ctx.drive_root, "task-one", receipt["checkpoint_ref"]))
    assert image_turn in checkpoint["messages"] and image_turn in registry._ctx.messages
    assert any(m.get("tool_call_id") == "read" for m in checkpoint["messages"])
    assert not any(m.get("tool_call_id") == "read" for m in gateway.uploads[-1][0]["messages"])
    assert all("image omitted" in str(payload[0]["messages"]) for payload in gateway.uploads)


@pytest.mark.parametrize("inline_first", [True, False])
def test_reprepare_selected_vision_route_preserves_source_and_accounts_caption(main_call, monkeypatch, inline_first):
    from ouroboros import vision_routing
    from ouroboros.loop_llm_call import _prepare_main_messages
    from ouroboros.llm_observability import SendRefusals
    from ouroboros.llm_attempt import single_physical_send, single_physical_send_active, track_physical_attempts
    from ouroboros.physical_attempt_context import observe_dispatch
    from ouroboros.transport_custody import (note_standard_retry_answer, physical_attempt_tracker, standard_retry_attempt,
                                             standard_retry_sink)

    ctx, _gateway, _controller, events, _decide, _observations = main_call
    ctx.accumulated_usage.update(execution_id="vision-reprepare", _rewrite_sends=0)
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}}
    ctx.messages[-1]["content"] = [deepcopy(image)]
    monkeypatch.setattr(vision_routing, "get_image_input_mode", lambda: "auto")
    monkeypatch.setattr(vision_routing, "supports_vision", lambda model, **kw: (model == MODEL) == inline_first)
    monkeypatch.setattr(vision_routing, "resolve_vision_caption_model", lambda *a, **kw: "fixture/vision")
    captions, marked = [], []

    def rendered(model, text, usage, *, main=False):
        return ua.execute_physical_attempt(ua.AttemptRequest(
            model=model, provider="openai", reservation_usd=0.0, allow_live_fetch=False,
            physical_context=ua.current_physical_attempt_context()),
            lambda: (text, usage), task_receiver=main, extractor=lambda reply: (reply[1], reply[1]["cost"], True))

    def caption(*args, **kwargs):
        assert ua.current_physical_attempt_context() is None
        captions.append((single_physical_send_active(), physical_attempt_tracker(), standard_retry_attempt()))
        note_standard_retry_answer()  # an answered Standard retry of the caption's own: never Main's mark
        return rendered("fixture/vision", "A complete caption", {"prompt_tokens": 2, "completion_tokens": 3, "cost": 0.01})
    def solve_mark():  # Main's solve-send sink, as ``llm_observability.solve_send_mark`` binds it
        marked.append(1)
    solve_mark.task_attempt = 1
    monkeypatch.setattr(ctx.llm, "vision_query", caption)
    sent = _prepare_main_messages(ctx.messages, model=MODEL, model_role="main", model_account_override=None,
        llm=ctx.llm, accumulated_usage=ctx.accumulated_usage, drive_root=ctx.drive_root,
        task_id=ctx.task_id, event_queue=ctx.event_queue, use_local=False, task_attempt=1, deadline_ts=None)
    assert (sent[-1]["content"] == [image]) is inline_first
    physical = loop._physical_context_for_fit(loop._measure_round_main_fit(ctx, automatic_pass_used=False))
    round_id = physical.round_id
    tracker = SendRefusals(None, ctx.drive_logs, events, {"round_id": round_id}, ctx.accumulated_usage)
    identity = (ctx.task_id, 1, "switched-main", "vision-reprepare", round_id, 1)
    with track_physical_attempts(tracker), observe_dispatch(tracker.dispatch_observer(identity, set())):
        with (ua.bind_physical_attempt_context(physical), single_physical_send(lambda _reservation: None),
              standard_retry_sink(solve_mark)):
            prepared = _reprepare_waiting_main(ctx, {"messages": sent, "model": "openai::vision-route",
                                                    "model_role": "main", "tools": []})
            # Main's scopes resume after helper preparation, its Standard retry sink too.
            assert single_physical_send_active() and physical_attempt_tracker() is tracker and standard_retry_attempt() == 1
        with ua.bind_physical_attempt_context(prepared.physical_context):
            rendered("openai::vision-route", "Usable Main answer", {"prompt_tokens": 20, "completion_tokens": 3, "cost": 0.02},
                     main=True)
    prepared_source = _without_context_facts(prepared.kwargs["messages"])
    assert (prepared_source[-1]["content"] == [image]) is not inline_first
    assert "image caption" in str(prepared_source[-1]["content"] if inline_first else sent[-1]["content"])
    assert _without_context_facts(ctx.messages)[-1]["content"] == [image] and captions == [(False, None, None)]
    assert marked == []
    assert ctx.accumulated_usage["cost"] == 0.01
    vision, main = dispatched_attempts(ctx.drive_root)
    assert vision["model"] == "fixture/vision" and not vision.get("physical_context")
    assert main["model"] == "openai::vision-route" and main["physical_context"]["round_id"] == round_id
    assert [event["context_attempt"]["attempt_id"] for event in events.queue
            if event.get("type") == "main_llm_call_state" and event.get("phase") == "dispatched"] == [main["attempt_id"]]
    assert ctx.accumulated_usage["_rewrite_sends"] == 1  # the caption's separate ledger row is not a second Main send


@pytest.mark.parametrize("destination,ceiling", [
    ("openai::gpt-5.6-terra", 128), ("openai/gpt-5.6-luna", None), (MODEL, None),
])
def test_a_wait_card_switch_sends_the_list_fitted_to_the_chosen_routes_ceiling(main_call, destination, ceiling):
    from tests.test_route_tool_schema_limit import PINNED, _catalog, _names

    ctx = main_call[0]
    # A route switch reselects from the registry; keep its full catalog independent of the fitted send.
    available = _catalog(129)  # extras first, then core and meta
    ctx.tools.schemas = lambda: deepcopy(available)
    ctx.tool_schemas[:] = ctx.tools.schemas()
    catalog = _names(available)
    physical = loop._physical_context_for_fit(loop._measure_round_main_fit(ctx, automatic_pass_used=False))
    with ua.bind_physical_attempt_context(physical):
        prepared = _reprepare_waiting_main(ctx, {"messages": deepcopy(ctx.messages), "model": destination,
                                                "model_role": "main", "tools": deepcopy(ctx.tool_schemas)})
    sent, notice = _names(prepared.kwargs["tools"]), "at most 128 tool schemas" in str(prepared.kwargs["messages"])
    # The switched send, its measurement and discovery carry one list: fitted on a ceiling, untouched without one.
    assert sent == _names(ctx.tool_schemas) and notice is (ceiling is not None)
    assert ("and enable_tools loads one" in str(prepared.kwargs["messages"])) is notice  # a selector Main can call
    last_extra = catalog[-len(PINNED) - 1]
    assert sent == ([name for name in catalog if name != last_extra] if ceiling else catalog)


@pytest.mark.parametrize(("carried", "explicit", "planned", "asked"), [
    (131_072, None, 0, 65_536),  # the earlier route's raise does not reach a route that plans none
    (65_536, None, 131_072, 131_072),  # a route whose measurement proves the room asks its own raise
    (65_536, 65_536, 131_072, 65_536),  # an explicit cap (a strict-shrink retry's) survives the switch
])
def test_a_switched_send_asks_the_reply_its_new_route_plans(main_call, monkeypatch, carried, explicit, planned, asked):
    """#4522 review (Carbon A1, Astra): a model-wait switch measures the new route and asks the reply that measurement
    plans; only an explicit caller cap is carried through the switch."""
    from ouroboros import context_measurement

    ctx = main_call[0]
    monkeypatch.setattr(context_measurement.MainFitMeasurement, "raised_reply_tokens", property(lambda _self: planned))
    physical = loop._physical_context_for_fit(loop._measure_round_main_fit(ctx, automatic_pass_used=False))
    with ua.bind_physical_attempt_context(physical):
        prepared = _reprepare_waiting_main(ctx, {"messages": deepcopy(ctx.messages), "model": MODEL, "model_role": "main",
                                                "tools": deepcopy(ctx.tool_schemas), "max_tokens": carried}, explicit)
    assert prepared.kwargs["max_tokens"] == asked


def test_a_repaired_native_send_reserves_the_ask_its_preparation_made(main_call, monkeypatch):
    """#4522 review wave 2 (Astra): a Claudexor account repair rebuilds the call; its invocation reserves the
    reprepared route's ask, not the first route's planned raise (Nano admission with a book charges that reserve)."""
    from ouroboros import context_measurement, llm_claudexor

    ctx, gateway, _controller, _events, _decide, _observations = main_call
    gateway.results = [_failed("invalid_continuation", ROUTE_B), result(route=ROUTE_B)]
    gateway.dispatch = ["not_started", "response_received"]
    planned = iter([131_072])  # the first route's measurement plans a raise; the repaired one plans none
    monkeypatch.setattr(context_measurement.MainFitMeasurement, "raised_reply_tokens",
                        property(lambda _self: next(planned, 0)))
    reserved, accounted = [], llm_claudexor._accounted_request
    monkeypatch.setattr(llm_claudexor, "_accounted_request",
                        lambda invocation: reserved.append(invocation.output_reserve) or accounted(invocation))
    answer, _cost, _mode = _dispatch(ctx)
    assert answer["content"] == result()["message"]["content"]
    assert reserved == [131_072, 65_536]


def test_processing_repair_does_not_authorize_native_source_reset(main_call, monkeypatch):
    from ouroboros import llm_claudexor
    from tests.test_processing_claudexor import refusal

    ctx, gateway, _controller, _events, _decide, observations = main_call
    monkeypatch.setenv("OUROBOROS_PROCESSING_PREFERENCE", "economy")
    monkeypatch.setattr(llm_claudexor, "model_sources", lambda **kw: {
        "sources": [{"id": "codex", "processingPreferences": ["standard", "economy"]}]})
    original = deepcopy(ctx.messages[2]["nativeContinuation"])
    failed = refusal()
    failed["route"] = ROUTE_B
    gateway.results = [failed, result(route=ROUTE_B)]
    gateway.dispatch = ["response_received", "response_received"]
    answer, _, _ = _dispatch(ctx)
    assert answer and len(gateway.accepted_operations) == 2
    assert ctx.messages[2]["nativeContinuation"] == original
    assert gateway.uploads[1][0]["messages"][2]["nativeContinuation"] == original
    assert observations[0]["model_route"] == ROUTE_B
    assert gateway.uploads[1][0]["options"]["processingPreference"] == "standard"


def _switch_waiting_main(events, decide, destination, use_local=False, pin=""):
    wait = next(event for event in reversed(list(events.queue)) if event.get("type") == "task_model_wait")
    response = decide({"request_id": "switch-once", "decision_id": f"model_wait:task-one:{wait['wait_id']}",
                       "revision": wait["revision"], "action": "switch", "model": destination,
                       "credential_profile_id": pin, "use_local": use_local, "persist_role": False})
    assert response.status_code == 202
    return json.loads(response.body)


@pytest.mark.parametrize("destination,use_local,pin", [
    ("openai::alternate", False, ""), ("local-model", True, ""), (MODEL, False, "account-b"),
])
def test_manual_switch_updates_only_waiting_role_and_continues_current_main_call(
    main_call, monkeypatch, destination, use_local, pin,
):
    from supervisor.active_activity import TurnExecution, dispatch_basis
    from supervisor.log_addressing import TurnEventQueue

    ctx, gateway, controller, events, decide, _observations = main_call
    execution = TurnExecution(chat_id=1, task_id="task-one", owner_turn=True)
    ctx.event_queue = TurnEventQueue(events, "task-one", 1, on_frame=execution.observe)
    saved_settings(monkeypatch, ctx.drive_root, OUROBOROS_MODEL_FALLBACKS="")  # the wait is in place
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "light": "light-account"}))
    gateway.results = [_failed("subscription_window_exhausted"), result(route=ROUTE_B), result(route=ROUTE_B)]
    gateway.dispatch = ["not_started", "response_received", "response_received"]
    if destination == MODEL:
        gateway.results.insert(1, _failed("invalid_continuation", ROUTE_B))
        gateway.dispatch.insert(1, "not_started")
    decisions = []

    def catalog(*_args, **_kwargs):
        assert not any("direct_turn" in event for event in events.queue), "the quota refusal or prepare frame proves no send"
        decisions.append(_switch_waiting_main(events, decide, destination, use_local, pin))
        return {}

    monkeypatch.setattr(ctx.llm, "claudexor_model_catalog", catalog)
    remote = ctx.llm._chat_remote

    def direct(messages, model, tools):
        target = {"provider": "local" if use_local else "openai", "usage_model": model}
        payload = {"messages": deepcopy(messages), "tools": tools or [], "model": model}
        request = _attempt_request(target, payload)
        usage = {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0 if use_local else 0.2,
                 "provider": target["provider"], "resolved_model": model, "cost_final": True}
        return ua.execute_physical_attempt(
            request, lambda: ({"role": "assistant", "content": "switched answer"}, usage),
            extractor=lambda value: (value[1], value[1]["cost"], True),
            before_dispatch=_candidate_before_dispatch(payload, request))

    def remote_call(target, messages, tools, *args, **kwargs):
        if target["provider"] == "claudexor":
            return remote(target, messages, tools, *args, **kwargs)
        return direct(messages, destination, tools)

    monkeypatch.setattr(ctx.llm, "_chat_remote", remote_call)
    monkeypatch.setattr(ctx.llm, "_chat_local", lambda messages, tools, *_args, **_kwargs: direct(messages, destination, tools))
    answer, cost, _mode = _dispatch(ctx)
    [first_answer] = [event for event in events.queue if "direct_turn" in event]
    assert first_answer["phase"] == ("observed" if destination == MODEL else "finished")
    receipt = first_answer["direct_turn"]
    assert receipt["dispatch"] == dispatch_basis(first_answer["phase"], first_answer) == "response_only"
    assert receipt["execution_id"] == execution.execution_id and "observed_at" in receipt
    assert not {"dispatched_at", "handler_wait_sec", "owner_wait_sec"}.intersection(receipt)
    assert answer and len(decisions) == 1 and decisions[0]["saved"] is False
    assert ctx.active_model == destination and ctx.active_use_local is use_local
    assert controller.overrides == {"main": {"model": destination, "use_local": use_local, "model_account_override": pin}}
    assert json.loads(__import__("os").environ[MODEL_ACCOUNTS_KEY])["light"] == "light-account"
    assert cost == (None if destination == MODEL else 0 if use_local else 0.2)
    rows = [row for row in _without_context_facts(ctx.messages)
            if not str(row.get("content") or "").startswith(CLOCK_NOTE_PREFIX)]
    assert rows[-2]["content"] == "verified read A" and rows[-1]["content"] == "completed review B"
    # Only a real stamping lane seals — and so replays — a clock line; this fixture's direct lane does not.
    assert str(ctx.messages[-1]["content"]).startswith(CLOCK_NOTE_PREFIX) is (destination == MODEL)
    # The same model used by Light remains pinned to its own account after Main switches.
    ctx.llm.chat([], MODEL, model_role="light")
    assert gateway.uploads[-1][0]["account"] == {"mode": "pin", "profileId": "light-account"}


@pytest.mark.parametrize("switch", [False, True], ids=["stay", "switch"])
def test_pause_before_create_holds_the_waiting_models_route_on_resume(main_call, monkeypatch, request, switch):
    from ouroboros.loop_routes import send_refused
    from ouroboros.transport_custody import engine_hold
    from tests._native_model_testing import A, B, SIBLING

    ctx, gateway, controller, events, decide, _ = main_call
    saved_settings(monkeypatch, ctx.drive_root, OUROBOROS_MODEL_FALLBACKS="")
    destination, model = (SIBLING, B) if switch else (MODEL, A)
    gateway.results = [_failed("subscription_window_exhausted"), result(route={**ROUTE, "model": model})]
    gateway.dispatch = ["not_started", "response_received"]
    catalog = ctx.llm.claudexor_model_catalog

    def waiting(*args, **kwargs):
        # The quota refusal has already released A. Only the interrupted upload meets a busy ledger.
        request.getfixturevalue("busy_release")
        if not switch:
            return catalog(*args, **kwargs)
        _switch_waiting_main(events, decide, destination)
        return {}

    with monkeypatch.context() as paused:
        paused.setattr(ctx.llm, "claudexor_model_catalog", waiting)
        paused.setattr("ouroboros.owner_pause.scope_fence", lambda: {"state": "requested"} if len(gateway.uploads) >= 2 else {})
        with pytest.raises(model_wait.ModelWaitInterrupted) as stopped:
            _dispatch(ctx)
        assert stopped.value.control_reason == "owner_pause"
        assert stopped.value.model_role_route["model"] == ctx.active_model == destination
        assert [body["model"] for body, _ in gateway.uploads] == [A, model]
        assert gateway.creates == [gateway.uploads[0][1]]
        hold = engine_hold(ctx.accumulated_usage, ctx.round_idx).copy()
        assert hold["attempt_custody_state"] == "reserved"
        assert request.getfixturevalue("busy_release") == [hold["physical_attempt_id"]] == [gateway.uploads[1][1]]

    # Warm Resume keeps the round and the choice. An automatic paid fallback still cannot start.
    assert send_refused(ctx.accumulated_usage, "openai::alternate", False, "fallback:0", controller, ctx.round_idx, lambda: False)
    answer, _, _ = _dispatch(ctx)
    assert (hold["model"], hold["use_local"], bool(answer)) == (destination, False, True)
    assert [body["model"] for body, _ in gateway.uploads] == [A, model, model]
    assert gateway.creates == [gateway.uploads[0][1], gateway.uploads[2][1]]
    assert [row["state"] for row in ledger(ctx.drive_root)] == ["released", "reserved", "settled"]


def test_main_control_interrupt_is_typed_no_retry_and_keeps_operation_custody(main_call, monkeypatch):
    ctx, gateway, controller, _events, _decide, _observations = main_call
    gateway.pending = True
    monkeypatch.setattr(controller, "control_reason", lambda **_kw: "cancelled" if gateway.accepted_operations else None)
    with pytest.raises(model_wait.ModelWaitInterrupted) as raised:
        _dispatch(ctx)
    error = raised.value
    assert error.control_reason == "cancelled" and error.operation_id == "op-0"
    assert error.physical_attempt_capture.state == "unresolved"
    assert error.model_role_route["role"] == "main"
    assert len(gateway.accepted_operations) == 1 and gateway.cancels == [("op-0", "host_cancelled")]
    assert not controller.waits and not ctx.accumulated_usage.get("_last_llm_retry_same_request")


def test_cancel_after_result_keeps_settled_usage_and_exact_result(main_call, monkeypatch):
    ctx, gateway, controller, _events, _decide, _observations = main_call
    monkeypatch.setattr(controller, "control_reason", lambda **_kw: "cancelled" if gateway.acks else None)
    with pytest.raises(model_wait.ModelWaitInterrupted) as raised:
        _dispatch(ctx)
    assert raised.value.model_result == result()
    assert raised.value.usage["prompt_tokens"] == 20
    assert raised.value.physical_attempt_capture.state == "settled"
    assert raised.value.route == ROUTE
    assert len(gateway.accepted_operations) == 1


def test_native_repair_without_main_callback_refuses_stale_physical_fit(setup):
    _root, gateway, client = setup
    gateway.results = [_failed("invalid_continuation", ROUTE_B), result(route=ROUTE_B)]
    gateway.dispatch = ["not_started", "response_received"]
    physical = ua.PhysicalAttemptContext(
        profile="owner_max", route_fp="old-account", rendered_mode="max",
        measurement_basis="cold_estimate", round_id="round-one", target_total_tokens=None,
        capacity_total_tokens=900_000, context_target_miss=False, automatic_pass_used=False)
    with ua.bind_physical_attempt_context(physical):
        with pytest.raises(ClaudexorModelNotDispatched) as raised:
            client.chat([result()["message"]], MODEL, model_role="main")
    assert raised.value.code == "invalid_continuation" and raised.value.operation_id == "op-0"
    assert len(gateway.accepted_operations) == 1


@pytest.mark.parametrize("dispatch", ["response_received", "not_started", "unknown"])
def test_reading_child_finishes_at_round_limit_without_redialing_an_unprepared_send(main_call, monkeypatch, tmp_path, dispatch):
    """Wrap-up binds a physical fit, outside the ordinary round's reprepare scope."""
    from ouroboros.tools.registry import ToolRegistry
    from tests._main_loop import call

    ctx, gateway, controller, events, _, _ = main_call
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "1")
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setenv("MCP_ENABLED", "false")
    repo = tmp_path / "reader"
    repo.mkdir()
    (repo / "source.txt").write_text("A complete synthetic observation.\n", encoding="utf-8")
    registry = ToolRegistry(repo_dir=repo, drive_root=ctx.drive_root)
    registry._ctx.context_fit_plan = replace(ctx.context_fit_plan, model_role="subagent:reader")
    registry._ctx.task_model_override = MODEL
    registry._ctx.exact_model_route = True
    registry._ctx._configured_subagent_route_kind = "api_model"
    controller.tool_context = registry._ctx
    # Observe the real controller's refusal, without changing the role binding.
    reprepare, refusals = controller.reprepare, []

    def observe_reprepare(role, values):
        try:
            return reprepare(role, values)
        except model_wait.ModelWaitInterrupted as error:
            refusals.append((role, error.control_reason, ua.current_physical_attempt_context() is not None))
            raise

    monkeypatch.setattr(controller, "reprepare", observe_reprepare)
    first = {**result(), "message": call("read_file", {"path": "source.txt"}, "read")}
    last = ({**result(), "message": {"role": "assistant", "content": "The observation was read."}}
            if dispatch == "response_received" else _failed("auth_changed"))
    gateway.results, gateway.dispatch = [first, last], ["response_received", dispatch]

    answer, usage, trace = loop.run_llm_loop(
        messages=list(ctx.context_fit_plan.messages_for("max")), tools=registry,
        llm=ctx.llm, drive_logs=ctx.drive_logs, drive_root=ctx.drive_root,
        incoming_messages=queue.Queue(), emit_progress=lambda *_a, **_k: None,
        event_queue=events, task_id="task-one")

    assert len(gateway.uploads) == len(gateway.creates) == 2
    [read] = [m for m in gateway.uploads[-1][0]["messages"] if m.get("tool_call_id") == "read"]
    assert "A complete synthetic observation." in read["content"]
    assert refusals == ([("subagent:reader", "model_wait_reprepare_required", True)] if dispatch == "not_started" else [])
    assert usage["reason_code"] == "round_limit"
    assert trace["forced_finalization"]["reason_code"] == "round_limit"
    if dispatch == "response_received":
        assert answer == "The observation was read."
        assert ledger(ctx.drive_root)[-1]["state"] == "settled"
    else:
        assert "MAX_ROUNDS (1)" in answer
        assert usage["_last_llm_error_kind"] == ("bad_request" if dispatch == "not_started" else "provider_outcome_unknown")
        assert ledger(ctx.drive_root)[-1]["state"] == ("released" if dispatch == "not_started" else "unresolved")


def test_unknown_main_outcome_never_retries_or_waits_for_quota(main_call):
    ctx, gateway, controller, _events, _decide, _observations = main_call
    gateway.results, gateway.dispatch = [result(outcome="unknown")], ["unknown"]
    answer, _cost, _mode = _dispatch(ctx)
    assert answer is None and ctx.accumulated_usage["_last_llm_error_kind"] == "provider_outcome_unknown"
    assert len(gateway.accepted_operations) == 1 and not controller.waits
    assert ledger(ctx.drive_root)[-1]["state"] == "unresolved"


def test_original_fallback_ordinal_keeps_account_after_filters(tmp_path, monkeypatch):
    from tests.test_loop_compaction import _ctx

    ctx = _ctx(tmp_path)
    configured = [ctx.active_model, MODEL, MODEL, "openai::third"]
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", ",".join(configured))
    seen = []
    monkeypatch.setattr(loop, "_rebind_context_fit_plan", lambda _plan, *_args, **kwargs: (seen.append(kwargs["model_role"]) or _plan, "max"))
    monkeypatch.setattr(loop, "_call_round_model", lambda call: (None, 0, "max"))
    loop._run_cross_model_fallback_chain(
        llm=ctx.llm, ctx=ctx.tools._ctx, tools=ctx.tools, messages=ctx.messages,
        active_model=ctx.active_model, active_use_local=False, tool_schemas=[], active_effort="medium",
        max_retries=1, drive_logs=ctx.drive_logs, task_id=ctx.task_id, round_idx=1,
        event_queue=None, accumulated_usage={}, task_type="task",
        emit_progress=lambda _text, *, incident=None: None,
        context_fit_plan=ctx.context_fit_plan, active_context_mode="max")
    assert seen == ["fallback:1", "fallback:3"]


def test_same_round_delivery_uses_the_route_changed_inside_model_call(tmp_path, monkeypatch):
    from ouroboros.tools.registry import ToolRegistry

    class Client:
        def default_model(self):
            return MODEL

    def switched(call):
        call.active_model, call.active_use_local = "local-destination", True
        return {"role": "assistant", "content": "finished"}, 0, "max"

    def final(_content, limit, trace, tools, *_args, explicit_candidate=False, resume_candidate=False, kept_candidate=False):
        assert not (explicit_candidate or resume_candidate or kept_candidate)  # This fixture's first ordinary reply stays plain.
        assert limit.active_model == tools._ctx.active_model == "local-destination"
        assert limit.active_use_local is tools._ctx.active_use_local is True
        return "finished", limit.accumulated_usage, trace

    monkeypatch.setattr(loop, "_call_round_model", switched)
    monkeypatch.setattr(loop, "_no_tool_final_answer", final)
    value, _usage, _trace = loop.run_llm_loop(
        messages=[{"role": "user", "content": "go"}],
        tools=ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path), llm=Client(),
        drive_logs=tmp_path / "logs", emit_progress=lambda _text, **_kwargs: None,
        incoming_messages=queue.Queue(), task_id="route-delivery", drive_root=tmp_path)
    assert value == "finished"


TURN = {"route": ROUTE, "format": "codex.turn.v1", "payload": {"turnState": "live-turn"}}


@pytest.fixture
def turn_engine(monkeypatch):
    """A serving engine whose strict request schema accepts the active-turn field."""
    from ouroboros import config, llm_claudexor

    monkeypatch.setattr(llm_claudexor, "owned_engine_version",
                        lambda: config.CLAUDEXOR_MODEL_TURN_STATE_MIN_VERSION)


def _slot(envelope=None):
    from ouroboros.llm_claudexor import ModelTurnState

    return ModelTurnState(deepcopy(envelope) if envelope else None)


@pytest.mark.parametrize("repaired", [False, True])
def test_a_same_route_wait_and_reprepare_update_the_original_slot(main_call, turn_engine, repaired, monkeypatch):
    """Both real reprepare routes deep-copy their kwargs and must keep ONE owner: the live quota wait and the
    proven-un-sent account repair (``repaired``)."""
    ctx, gateway, controller, _events, _decide, _observations = main_call
    saved_settings(monkeypatch, ctx.drive_root, OUROBOROS_MODEL_FALLBACKS="")  # the wait is in place
    landed = {**result(route=ROUTE_B if repaired else ROUTE), "nativeContinuation": deepcopy(TURN)}
    gateway.results = [_failed("invalid_continuation", ROUTE_B) if repaired
                       else _failed("subscription_window_exhausted"), landed]
    gateway.dispatch = ["not_started", "response_received"]
    slot = _slot()
    ctx.tools._ctx.model_turn_state = slot
    assert _dispatch(ctx)[0]
    # The slot the loop still owns is the one the durable result must have replaced.
    assert ctx.tools._ctx.model_turn_state is slot and slot.envelope == TURN
    assert len(gateway.accepted_operations) == 2 and gateway.uploads[-1][0]["nativeContinuation"] is None


def test_a_helper_call_cannot_overwrite_the_running_loop_slot(setup, turn_engine):
    _root, gateway, client = setup
    gateway.results = [{**result(), "nativeContinuation": deepcopy(TURN)}]
    slot = _slot({"route": ROUTE, "format": "codex.turn.v1", "payload": {"turnState": "main-turn"}})
    client.chat([{"role": "user", "content": "compact this"}], MODEL, model_role="light")
    assert slot.envelope["payload"]["turnState"] == "main-turn"
    assert "nativeContinuation" not in gateway.uploads[-1][0]


@pytest.mark.parametrize("destination,use_local", [("openai::alternate", False), ("local-model", True)])
def test_leaving_this_transport_ends_the_turn_and_returning_does_not_revive_it(
    setup, turn_engine, monkeypatch, destination, use_local,
):
    _root, gateway, client = setup
    answer = ({"role": "assistant", "content": "elsewhere"}, {"cost": None, "provider": "other"})
    subscription, remote = {"on": False}, client._chat_remote
    monkeypatch.setattr(client, "_chat_remote",
                        lambda *args, **kwargs: remote(*args, **kwargs) if subscription["on"] else deepcopy(answer))
    monkeypatch.setattr(client, "_chat_local", lambda *_args, **_kwargs: deepcopy(answer))
    slot = _slot(TURN)
    client.chat([{"role": "user", "content": "hi"}], destination, use_local=use_local, model_turn_state=slot)
    assert slot.envelope is None
    subscription["on"] = True
    client.chat([{"role": "user", "content": "hi"}], MODEL, model_turn_state=slot)
    assert gateway.uploads[-1][0]["nativeContinuation"] is None


def _run_loop(tmp_path, monkeypatch, rounds, registry=None):
    """Drive one real run_llm_loop invocation, recording the slot every round saw."""
    from ouroboros.tools.registry import ToolRegistry

    seen, replies = [], iter(rounds)

    def call_round(call):
        slot = call.tools._ctx.model_turn_state
        seen.append((slot, deepcopy(slot.envelope)))
        reply = next(replies)
        return reply(call) if callable(reply) else reply

    def tools_then_steering(calls, _tools, _logs, _task, _executor, messages, *_args,
                            fit_candidate=None, tool_schemas=None):
        messages.append({"role": "tool", "tool_call_id": calls[0]["id"], "content": "done"})
        # Owner steering and host notices arrive as user turns INSIDE one loop;
        # they must never be read as the start of a new transport turn (P5).
        messages.append({"role": "user", "content": "[SYSTEM NOTICE]\nkeep going"})

    def ordinary_reply(_content, limit, trace, *_args, explicit_candidate=False, resume_candidate=False, kept_candidate=False):
        assert not (explicit_candidate or resume_candidate or kept_candidate)
        return "finished", limit.accumulated_usage, trace

    monkeypatch.setattr(loop, "_call_round_model", call_round)
    monkeypatch.setattr(loop, "_no_tool_final_answer", ordinary_reply)
    monkeypatch.setattr(loop, "handle_tool_calls", tools_then_steering)
    registry = registry if registry is not None else ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    loop.run_llm_loop(
        messages=[{"role": "user", "content": "go"}], tools=registry,
        llm=SimpleNamespace(default_model=lambda: MODEL), drive_logs=tmp_path / "logs",
        emit_progress=lambda _text, **_kwargs: None, incoming_messages=queue.Queue(),
        task_id="turn-loop", drive_root=tmp_path)
    return registry, seen


def test_every_round_of_one_loop_shares_its_slot_and_a_next_loop_starts_empty(tmp_path, monkeypatch):
    def tool_round(call):
        call.tools._ctx.model_turn_state.envelope = deepcopy(TURN)  # the engine answered
        return ({"role": "assistant", "content": "", "tool_calls": [
            {"id": "t1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]}, 0, "max")

    final_round = ({"role": "assistant", "content": "finished"}, 0, "max")
    registry, seen = _run_loop(tmp_path, monkeypatch, [tool_round, final_round])
    (first_slot, first_value), (second_slot, second_value) = seen
    assert first_slot is second_slot and first_value is None and second_value == TURN
    # A next loop over the SAME context and history — the shape a cold restart
    # takes — opens a new turn instead of replaying the finished one.
    _registry, again = _run_loop(tmp_path, monkeypatch, [final_round], registry=registry)
    assert again[0][0] is not first_slot and again[0][1] is None


def test_a_legacy_shaped_exchange_leaves_a_live_turn_untouched(setup, monkeypatch):
    """A legacy result is SILENCE about the turn, not a disclaimer (BIBLE P1).

    The version floor can be closed while the caller already holds a token: an
    engine this process has never proven, a slot armed by an earlier proven one.
    Such a request asks nothing about the turn and its result answers nothing,
    so adopting its absent field would discard a token the engine never dropped.
    """
    from ouroboros import llm_claudexor

    _root, gateway, client = setup
    monkeypatch.setattr(llm_claudexor, "owned_engine_version", lambda: "")
    slot, messages = _slot(TURN), [{"role": "user", "content": "hi"}]
    client.chat(messages, MODEL, model_turn_state=slot)
    assert "nativeContinuation" not in gateway.uploads[-1][0]
    assert slot.envelope == TURN


def test_an_opted_in_exchange_still_adopts_and_then_clears_the_turn(setup, turn_engine):
    """The opt-in contract the legacy guard sits beside is kept."""
    _root, gateway, client = setup
    gateway.results = [{**result(), "nativeContinuation": deepcopy(TURN)}, result()]
    gateway.dispatch = ["response_received"] * 2
    slot, messages = _slot(), [{"role": "user", "content": "hi"}]

    def send():
        client.chat(messages, MODEL, model_turn_state=slot)

    send()
    assert slot.envelope == TURN and gateway.uploads[0][0]["nativeContinuation"] is None
    send()
    # The engine answered without an envelope: the turn is stateless, not stale.
    assert gateway.uploads[-1][0]["nativeContinuation"] == TURN and slot.envelope is None


# Main execution affinity follows the actual route after a live role override.
CACHE_REPREPARE_API = "openrouter::openai/fixture-model"
CACHE_REPREPARE_EXECUTION = "execution-reprepare-proof"


@pytest.mark.parametrize(
    "destination,use_local",
    [(CACHE_REPREPARE_API, False), ("local-fixture", True), (MODEL, False)],
    ids=["claudexor-to-openrouter", "claudexor-to-local", "same-claudexor-control"],
)
def test_live_owner_wait_reprojects_affinity(main_call, monkeypatch, destination, use_local):
    ctx, gateway, controller, events, decide, _ = main_call
    saved_settings(monkeypatch, ctx.drive_root, OUROBOROS_MODEL_FALLBACKS="")  # the wait is in place
    ctx.accumulated_usage["execution_id"] = CACHE_REPREPARE_EXECUTION
    gateway.results = [_failed("subscription_window_exhausted"), result(route=ROUTE_B)]
    gateway.dispatch = ["not_started", "response_received"]
    # The selected API fixture uses an explicit synthetic tariff, never a live pricing lookup.
    monkeypatch.setattr(ua, "estimate_cost_optional", lambda *a, **kw: 0.0)
    decisions = []
    wire = []
    prepared = []
    from ouroboros import loop_model_call

    reprepare = loop_model_call._reprepare_waiting_main

    def observed_reprepare(call, values, *carried, **options):  # the seam passes ``hint=`` by keyword
        answer = reprepare(call, values, *carried, **options)
        prepared.append(
            {
                "model": answer.kwargs["model"],
                "use_local": answer.kwargs.get("use_local"),
                "cache_affinity": answer.kwargs.get("cache_affinity"),
            }
        )
        return answer

    monkeypatch.setattr(loop_model_call, "_reprepare_waiting_main", observed_reprepare)

    def catalog(*args, **kwargs):
        wait = next(x for x in reversed(list(events.queue)) if x.get("type") == "task_model_wait")
        response = decide(
            {
                "request_id": "switch-once",
                "decision_id": f"model_wait:task-one:{wait['wait_id']}",
                "revision": wait["revision"],
                "action": "switch",
                "model": destination,
                "credential_profile_id": "",
                "use_local": use_local,
                "persist_role": False,
            }
        )
        assert response.status_code == 202
        decisions.append(json.loads(response.body))
        return {}

    monkeypatch.setattr(ctx.llm, "claudexor_model_catalog", catalog)
    remote = ctx.llm._chat_remote

    def direct(messages, model, tools):
        target = {"provider": "local" if use_local else "openrouter", "usage_model": model}
        payload = {"messages": deepcopy(messages), "tools": tools or [], "model": model}
        request = _attempt_request(target, payload)
        usage = {
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "cost": 0,
            "provider": target["provider"],
            "resolved_model": model,
            "cost_final": True,
        }
        return ua.execute_physical_attempt(
            request,
            lambda: ({"role": "assistant", "content": "switched"}, usage),
            extractor=lambda value: (value[1], 0, True),
            before_dispatch=_candidate_before_dispatch(payload, request),
        )

    def remote_call(target, messages, tools, *args, **kwargs):
        wire.append(
            {
                "provider": target["provider"],
                "model": target.get("resolved_model"),
                "cache_affinity": kwargs.get("cache_affinity"),
            }
        )
        if target["provider"] == "claudexor":
            return remote(target, messages, tools, *args, **kwargs)
        return direct(messages, destination, tools)

    monkeypatch.setattr(ctx.llm, "_chat_remote", remote_call)
    monkeypatch.setattr(
        ctx.llm, "_chat_local", lambda messages, tools, *args, **kwargs: direct(messages, destination, tools)
    )
    answer, _, _ = _dispatch(ctx)
    assert answer and len(decisions) == 1 and prepared
    facts = {
        "route": destination,
        "use_local": use_local,
        "prepared": prepared,
        "remote_boundaries": wire,
        "execution_id": ctx.accumulated_usage["execution_id"],
        "owner_switch_saved": decisions[0]["saved"],
        "completed_tool_texts": [x["content"] for x in ctx.messages if x.get("role") == "tool"],
        "gateway_operations": len(gateway.accepted_operations),
    }
    assert facts["completed_tool_texts"] == ["verified read A", "completed review B"]
    assert ctx.accumulated_usage["execution_id"] == CACHE_REPREPARE_EXECUTION
    assert prepared[-1]["cache_affinity"] == ("" if use_local or destination != MODEL else cache_key_for_model(MODEL)), (
        facts
    )
    if not use_local:
        assert wire[-1]["cache_affinity"] == prepared[-1]["cache_affinity"]


@pytest.mark.parametrize(
    "initial_model,initial_local",
    [(CACHE_REPREPARE_API, False), ("local-fixture", True)],
    ids=["openrouter-to-claudexor", "local-to-claudexor"],
)
def test_recorded_wait_override_reprojects_affinity_before_send(main_call, initial_model, initial_local):
    ctx, gateway, controller, events, decide, _ = main_call
    ctx.accumulated_usage["execution_id"] = CACHE_REPREPARE_EXECUTION
    ctx.active_model = ctx.tools._ctx.active_model = initial_model
    ctx.active_use_local = initial_local
    ctx.context_fit_plan = replace(
        ctx.context_fit_plan,
        model=initial_model,
        provider="local" if initial_local else "openrouter",
        model_route={},
        route_fp="prior-api-local",
    )
    ctx.tools._ctx.context_fit_plan = ctx.context_fit_plan
    # Existing task-local override is the ordinary model_wait.prepare branch;
    # API/local have no subscription quota wait of their own.
    controller.overrides["main"] = {"model": MODEL, "use_local": False, "model_account_override": ""}
    answer, _, _ = _dispatch(ctx)
    assert answer and len(gateway.accepted_operations) == 1
    payload = gateway.uploads[0][0]
    facts = {
        "initial_model": initial_model,
        "initial_local": initial_local,
        "active_model": ctx.active_model,
        "cache_key": payload["options"].get("cacheKey"),
        "execution_id": ctx.accumulated_usage["execution_id"],
        "gateway_operations": len(gateway.accepted_operations),
        "completed_tool_texts": [x["content"] for x in ctx.messages if x.get("role") == "tool"],
    }
    assert facts["completed_tool_texts"] == ["verified read A", "completed review B"]
    assert ctx.accumulated_usage["execution_id"] == CACHE_REPREPARE_EXECUTION
    # The override re-prepared the send for the subscription route, so the wire
    # carries the install-scoped Codex key that route shares across executions.
    assert payload["options"].get("cacheKey") == cache_key_for_model(MODEL), facts
