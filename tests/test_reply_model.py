"""The model named under an answer is the one whose own call that answer was accepted from: through a fallback, a later
call, a selected, deferred or refused completion request and a forced text, then the live frame, the stored row, the
history API and a redelivery. Another model's equal words never take or hide the label. Anything short of a confirmed
call (none recorded, a request or price label, changed words, an earlier attempt's fact) names nobody."""
from __future__ import annotations

import asyncio
import hashlib
import json
import queue
from types import SimpleNamespace

import pytest

from ouroboros.gateway.contracts import ChatOutbound
from ouroboros.gateway.history import make_chat_history_endpoint
from ouroboros.gateway.history_contracts import ChatHistoryMessage
from ouroboros.gateway.schema import validate_ingress
from ouroboros.loop_llm_call import call_llm_with_retry
from ouroboros.reply_model import (
    ANSWER_CALL_KEY, accept_answer_call, public_model_name, reply_attribution, reply_authorship, selected_answer_call,
    sent_effort,
)
from ouroboros.task_finalization import prepare_terminal_send_event, terminal_result_fields
from supervisor import message_bus
from supervisor.terminal_delivery import build_completed_result_event
from tests.test_loop_compaction import _ctx


class Model:
    def __init__(self, message, usage):
        self.message, self.usage = message, usage

    def chat(self, **_kwargs):
        return self.message, {"cost": 0.0, "prompt_tokens": 1, "completion_tokens": 1, "provider": "openrouter",
                              **self.usage}


def _say(text):
    return {"role": "assistant", "content": text}


def _finish(answer, *, prose=""):
    return {"role": "assistant", "content": prose, "tool_calls": [{"id": "f", "type": "function", "function": {
        "name": "finish_task", "arguments": json.dumps({"action": "finish", "answer": answer})}}]}


def _call(ctx, message, requested="requested-model", **usage):
    """One real Main call through the shared sender and its recorder."""
    call_llm_with_retry(Model(message, usage), ctx.messages, requested, [], "high", 1, ctx.drive_logs,
                        ctx.task_id, len(ctx.accumulated_usage.get("llm_call_refs") or ()) + 1, None,
                        ctx.accumulated_usage, attempt_cap=1)
    return ctx.accumulated_usage


def _accepted(usage, call=-1):
    """The usage as an accepting exit leaves it when the answer came from this ``call``."""
    return {**usage, ANSWER_CALL_KEY: usage["llm_call_refs"][call]["llm_call_id"]}


def _named(usage, text, call=-1):
    return reply_authorship(_accepted(usage, call), text).get("model", "")


def test_the_fallback_that_answered_is_named_not_the_request(tmp_path):
    ctx = _ctx(tmp_path)
    _call(ctx, _say(""), "primary", reported_model="vendor/primary")
    usage = _call(ctx, _say("The plan is ready.\n"), "fallback", reported_model="vendor/fallback-2026",
                  resolved_model="price-label")
    assert _named(usage, "The plan is ready.") == "vendor/fallback-2026"


@pytest.mark.parametrize("message", [
    _finish("Done: 3 files.", prose="Closing."),
    _say('{"action": "finish", "answer": "Done: 3 files."}'),
    {"role": "assistant", "content": [{"type": "text", "text": "Done: "}, {"type": "text", "text": "3 files."}]},
])
def test_every_form_an_answer_is_offered_in_confirms_its_call(message):
    usage = {"llm_call_refs": [{"llm_call_id": "c1", **reply_attribution(message, {"reported_model": "writer"})}]}
    assert _named(usage, "Done: 3 files.") == "writer"


def test_two_models_with_the_same_words_are_told_apart_by_the_accepted_call(tmp_path):
    ctx = _ctx(tmp_path)
    _call(ctx, _say("Yes."), reported_model="one")
    usage = _call(ctx, _say("Yes."), reported_model="two")
    ids = [row["llm_call_id"] for row in usage["llm_call_refs"]]
    assert all(ids) and len(set(ids)) == 2
    for index, model in enumerate(("one", "two")):
        assert reply_authorship(_accepted(usage, index), "Yes.") == {
            "model": model, "llm_call_id": ids[index], "text_sha256": hashlib.sha256(b"Yes.").hexdigest()}


@pytest.mark.parametrize("sent,effort", [
    ({"reasoning_effort": "High"}, "high"), ({"options.reasoningEffort": "xhigh"}, "xhigh"),
    ({"output_config.effort": "medium"}, "medium"), ({"reasoning": {"effort": "low"}}, "low"), ({}, "")])
def test_the_accepted_call_names_the_effort_it_sent_never_the_one_asked_for(sent, effort):
    """The effort is the settled attempt's own send (``llm_attempt.effort_request_facts``): a request, a recommendation
    or a vendor default the host did not send is not what the answer was written at."""
    facts = {"requested": "max", "sent": sent, "sent_state": "explicit" if sent else "omitted"}
    row = {"llm_call_id": "c1", "effort": facts, **reply_attribution(_say("Done."), {"reported_model": "writer"})}
    fact = reply_authorship({"llm_call_refs": [row], ANSWER_CALL_KEY: "c1"}, "Done.")
    assert fact["model"] == "writer" and fact.get("effort", "") == effort
    assert sent_effort(facts) == effort and sent_effort(None) == sent_effort("high") == ""


def test_without_a_confirmed_call_nobody_is_named(tmp_path):
    silent = _call(_ctx(tmp_path), _say("Hello."), resolved_model="price-label")
    assert _named(silent, "Hello.") == "", "a request or price label is not what answered"
    named = _call(_ctx(tmp_path), _say("Hello."), reported_model="writer")
    assert _named(named, "Hello.") == "writer"
    assert reply_authorship(named, "Hello.") == {}, "equal words alone are no evidence, even of one model"
    assert reply_authorship({**named, ANSWER_CALL_KEY: "unknown"}, "Hello.") == {}
    assert _named(named, "Hello!") == _named(named, "") == "", "words that call did not write exactly"
    twice = {**named, "llm_call_refs": named["llm_call_refs"] * 2}
    assert _named(twice, "Hello.") == "", "an id that names two rows names no call"
    mixed = _ctx(tmp_path)
    _call(mixed, _say("Yes."), reported_model="one")
    assert _named(_call(mixed, _say("Yes.")), "Yes.") == "", "the accepted reply named no model: the other is not it"


def test_a_subscription_names_its_served_route_and_nothing_of_the_account(tmp_path):
    usage = _call(_ctx(tmp_path), _say("From the plan."), provider="claudexor", claudexor={
        "requested_profile": "private-profile", "route": {"model": "served-model", "profile": "private-profile"}})
    row = usage["llm_call_refs"][-1]
    assert _named(usage, "From the plan.") == "served-model"
    assert "private-profile" not in json.dumps([row["answer_model"], row["answer_digests"]])


@pytest.mark.parametrize("stated, shown", [
    ("vendor/model:free", "vendor/model:free"), ("/home/someone/models/qwen-9b.gguf", "qwen-9b.gguf"),
    ("C:\\Users\\someone\\qwen-9b.gguf", "qwen-9b.gguf"), ("~/models/qwen/", "qwen"), ("unknown", ""),
    ("two\nlines", ""), ("x" * 5000, ""), (None, ""), (7, ""),
])
def test_the_shown_name_is_bounded_and_holds_no_private_path(stated, shown):
    assert public_model_name(stated) == shown


def _final(tmp_path, usage, text, **task):
    return prepare_terminal_send_event(tmp_path, {"id": "t1", "chat_id": 1, **task}, text, usage,
                                       {"type": "send_message", "chat_id": 1, "text": text, "task_id": "t1"},
                                       presence=False)


@pytest.mark.parametrize("change", [{"terminal_origin": "host_notice"}, {"terminal_origin": "host_salvage"},
                                    {"terminal_origin": ""}, {"wake_silent": True}])
def test_only_the_models_own_final_is_labelled(tmp_path, change):
    usage = {**_accepted(_call(_ctx(tmp_path), _say("Words."), reported_model="writer")), "terminal_origin": "model_final", **change}
    usage["reply_authorship"] = {"model": "an-earlier-final", "text_sha256": "0"}
    assert "reply_model" not in _final(tmp_path, usage, "Words.").get("progress_meta", {})
    assert "reply_authorship" not in terminal_result_fields(usage)


@pytest.fixture
def room(tmp_path, monkeypatch):
    (tmp_path / "logs").mkdir(exist_ok=True)
    (tmp_path / "logs" / "progress.jsonl").touch()
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "publish_event", lambda *_a, **_kw: None)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 7})
    bridge, frames = message_bus.LocalChatBridge({}), []
    bridge._broadcast_fn = frames.append
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)

    def history():
        response = asyncio.run(make_chat_history_endpoint(tmp_path)(SimpleNamespace(query_params={})))
        return json.loads(response.body.decode("utf-8"))["messages"]
    return SimpleNamespace(root=tmp_path, frames=frames, history=history)


def _two_authors(root):
    """The accepted answer is the first model's; a later call of another model wrote the same words."""
    ctx = _ctx(root)
    _call(ctx, _say("The answer."), reported_model="writer")
    usage = _call(ctx, _say("The answer."), reported_model="echo")
    return {**_accepted(usage, 0), "terminal_origin": "model_final"}


def _send(event):
    message_bus.send_with_budget(1, event["text"], task_id="t1", progress_meta=event.get("progress_meta"),
                                 role=event.get("role", ""), system_type=event.get("system_type", ""))


def test_live_frame_stored_row_and_reload_say_the_same_model(room):
    usage = _two_authors(room.root)
    event = _final(room.root, usage, "The answer.")
    _send(event)
    message_bus.send_with_budget(1, "Nobody named.", task_id="t2")
    [live] = [frame for frame in room.frames if frame.get("content") == "The answer."]
    rows = {row["text"]: row for row in room.history()}
    assert live["reply_model"] == rows["The answer."]["reply_model"] == "writer"
    assert "reply_model" not in rows["Nobody named."]
    assert not validate_ingress(live, ChatOutbound) and not validate_ingress(rows["The answer."], ChatHistoryMessage)
    assert not {"claudexor", "dispatch_account", "requested_profile", "observed_route"} & (set(live) | set(rows["The answer."]))


def test_a_redelivered_answer_keeps_its_model_and_a_host_row_never_has_one(room):
    usage = _two_authors(room.root)
    _final(room.root, usage, "The answer.")
    stored = {"result": "The answer.", **terminal_result_fields(usage)}
    _send(build_completed_result_event(room.root, {"id": "t1", "chat_id": 1}, "t1", stored))
    message_bus.send_with_budget(1, "A host row.", task_id="t1", role="system", system_type="custody_notice",
                                 progress_meta={"reply_model": "writer"})
    rows = {row["text"]: row for row in room.history()}
    assert rows["The answer."]["reply_model"] == "writer"
    assert "reply_model" not in rows["A host row."]
    # A record whose words or author were replaced keeps no earlier answer's model.
    for replaced in ({"result": "Another attempt's words."}, {"terminal_origin": "host_notice"}, {"reply_authorship": None}):
        event = build_completed_result_event(room.root, {"id": "t1", "chat_id": 1}, "t1", {**stored, **replaced})
        assert "reply_model" not in event.get("progress_meta", {}), replaced


def test_an_earlier_attempts_author_never_names_a_later_ones_equal_words(room):
    usage = _two_authors(room.root)
    _final(room.root, usage, "The answer.")
    stored = {"result": "The answer.", **terminal_result_fields(usage)}
    assert stored["reply_authorship"]["model"] == "writer"
    later = {**_call(_ctx(room.root), _say("The answer.")), "terminal_origin": "model_final"}
    _final(room.root, later, "The answer.")
    stored.update(terminal_result_fields(later, existing=stored))
    assert stored["reply_authorship"] == {}
    event = build_completed_result_event(room.root, {"id": "t1", "chat_id": 1}, "t1", stored)
    assert "reply_model" not in event.get("progress_meta", {})


# The real accepting exits. Model-free: each reply leaves the row the shared recorder writes (its fields are pinned
# above), and two models always write the SAME words, so only the accepted call can tell them apart.
WORDS = "The same final words."
SHA = hashlib.sha256(WORDS.encode()).hexdigest()


def _replied(usage, message, model):
    row = {"llm_call_id": f"call-{model}", "model": "test-model", **reply_attribution(message, {"reported_model": model})}
    usage["_last_llm_call_meta"] = row
    usage.setdefault("llm_call_refs", []).append(row)
    return row


def _heard(registry, ctx, message, model):
    registry._ctx._current_llm_call_meta = _replied(ctx.accumulated_usage, message, model)


@pytest.fixture
def work(tmp_path, monkeypatch):
    from tests.test_delivery_forced_finalization import _forced_test_context

    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    loop, registry, ctx, trace = _forced_test_context(tmp_path, usage={})
    monkeypatch.setattr(loop, "_maybe_inject_finalization_nudges", lambda *_a, **_k: False)
    monkeypatch.setattr(loop, "_plan_gate_disclosure", lambda *_a, **_k: "")
    return SimpleNamespace(loop=loop, registry=registry, ctx=ctx, trace=trace)


def _keep(work, model):
    """One model's prose becomes the kept answer of this turn, as before a gate holds it."""
    from ouroboros.loop_delivery import _prepare_delivery_candidate

    _heard(work.registry, work.ctx, _say(WORDS), model)
    ready, kept = _prepare_delivery_candidate(WORDS, work.registry, work.ctx, work.trace, explicit=False, resumed=False)
    assert ready and kept == WORDS


def _deliver(work, *, explicit):
    result = work.loop._no_tool_final_answer(WORDS, work.ctx, work.trace, work.registry, queue.Queue(), set(),
                                             lambda _t: None, explicit_candidate=explicit)
    assert result is not None and result[0] == WORDS
    return reply_authorship(result[1], result[0]).get("model", "")


@pytest.mark.parametrize("form, author", [("prose", "second"), ("literal", "second"), ("by_hash", "first")])
def test_the_delivered_answer_is_its_accepted_calls(work, form, author):
    from tests.test_delivery_forced_finalization import _select_completion

    _keep(work, "first")
    message = {"prose": _say(WORDS), "literal": _finish(WORDS), "by_hash": _say("Selecting the kept answer.")}[form]
    _heard(work.registry, work.ctx, message, "second")
    if form != "prose":
        _select_completion(work.registry, work.ctx, work.trace,
                           **({"answer": WORDS} if form == "literal" else {"answer_sha256": SHA}))
    assert _deliver(work, explicit=form != "prose") == author


def test_an_answer_whose_call_was_not_recorded_is_delivered_unnamed(work):
    _keep(work, "first")
    work.registry._ctx._current_llm_call_meta = None  # the accepted reply left no call; equal words exist beside it
    assert _deliver(work, explicit=False) == ""


@pytest.mark.parametrize("saved, author", [("current", "first"), ("older", "")])
def test_a_deferred_finish_keeps_its_call_across_a_pause(tmp_path, saved, author):
    """``finish_task`` staged by one model, a pause, another model's equal words, then the request is consumed."""
    from ouroboros.loop_delivery import completion_observation, consume_completion_request
    from ouroboros.owner_wait import continuation_state, restore_continuation_state
    from ouroboros.tools.control_runtime import stage_completion_request
    from tests.test_acceptance_preparation_loop import _delivery_ctx

    trace = {"tool_calls": [], "reasoning_notes": []}
    registry, ctx = _delivery_ctx(tmp_path, trace)
    _heard(registry, ctx, _finish(WORDS), "first")
    registry._ctx._completion_observation = completion_observation(registry._ctx, trace)
    assert "completion_requested" in stage_completion_request(registry._ctx, {"action": "finish", "answer": WORDS})
    state = json.loads(json.dumps(continuation_state(
        registry._ctx, ctx.messages, trace, ctx.accumulated_usage, 1, [], set()), default=str))
    if saved == "older":  # a checkpoint written before the offers kept their calls
        del state["delivery"]["_answer_calls"]
    trace = {"tool_calls": [], "reasoning_notes": []}
    registry, ctx = _delivery_ctx(tmp_path, trace)
    usage = ctx.accumulated_usage
    restore_continuation_state(registry, state, ctx.messages, trace, usage, set())
    _heard(registry, ctx, _say(WORDS), "second")
    assert consume_completion_request(registry, ctx, trace), trace.get("completion_refusals")
    accept_answer_call(registry._ctx, usage, registry._ctx._delivery_candidate)
    assert reply_authorship(usage, WORDS).get("model", "") == author


def test_a_request_for_the_next_reply_takes_that_replys_call(work):
    from ouroboros.loop_delivery import completion_observation, consume_completion_request
    from ouroboros.tools.control_runtime import stage_completion_request

    live = work.registry._ctx
    _heard(work.registry, work.ctx, _say(WORDS), "first")
    live._completion_observation = completion_observation(live, work.trace)
    assert "completion_requested" in stage_completion_request(live, {"action": "finish"}, reply_later=True)
    _heard(work.registry, work.ctx, _say(WORDS), "second")
    assert consume_completion_request(work.registry, work.ctx, work.trace, WORDS), work.trace.get("completion_refusals")
    assert _deliver(work, explicit=True) == "second"


def test_a_refused_finish_stays_its_writers_when_another_model_selects_it(tmp_path, monkeypatch):
    from ouroboros.loop_delivery import consume_completion_request
    from tests.test_completion_selection import _held_offer, _read_new_input, _stage

    step = {"id": "call-first"}
    monkeypatch.setattr("ouroboros.mermaid_repair.authoring_step", lambda *_a, **_k: step["id"])
    registry, ctx, trace, _words = _held_offer(tmp_path, "owner", answer=WORDS)
    step["id"] = "call-second"
    assert selected_answer_call(registry._ctx, {"answer_sha256": SHA}, draft=True) == "call-first"
    _read_new_input(registry, ctx)
    _stage(registry, trace, answer_sha256=SHA)
    assert consume_completion_request(registry, ctx, trace), trace.get("completion_refusals")
    kept = registry._ctx._delivery_candidate
    assert registry._ctx._answer_calls["kept"] == [kept.revision, "call-first"]


@pytest.mark.parametrize("reply, author", [
    (_say(WORDS), "fallback"), (_say(json.dumps({"action": "finish", "answer": WORDS})), "fallback"),
    (_say(json.dumps({"action": "finish", "answer_sha256": SHA})), "first"),
])
def test_a_forced_final_names_the_model_it_was_accepted_from(work, monkeypatch, reply, author):
    _keep(work, "first")

    def forced(*_args, **_kwargs):
        _replied(work.ctx.accumulated_usage, reply, "fallback")
        return reply, 0.0

    monkeypatch.setattr(work.loop, "call_llm_with_retry", forced)
    text, usage, _trace = work.loop._handle_round_limit(work.ctx)
    assert text == WORDS and usage["terminal_origin"] == "model_final"
    assert reply_authorship(usage, text).get("model", "") == author


def test_an_answer_auto_chose_the_model_for_says_so_live_stored_and_redelivered(room):
    """CLIENT_CONTRACT basis ``auto`` on the answer itself: ``reply_basis`` beside ``reply_model``."""
    usage = _two_authors(room.root)
    lead = {"source": "auto", "model": "gpt-6.2-astra", "use_local": False}
    event = _final(room.root, usage, "The answer.", metadata={"lead": lead})
    assert event["progress_meta"]["reply_basis"] == "auto"
    _send(event)
    [live] = [frame for frame in room.frames if frame.get("content") == "The answer."]
    rows = {row["text"]: row for row in room.history()}
    assert live["reply_basis"] == rows["The answer."]["reply_basis"] == "auto"
    assert not validate_ingress(live, ChatOutbound) and not validate_ingress(rows["The answer."], ChatHistoryMessage)
    stored = {"result": "The answer.", **terminal_result_fields(usage)}
    again = build_completed_result_event(room.root, {"id": "t1", "chat_id": 1}, "t1", stored)
    assert again["progress_meta"]["reply_basis"] == "auto"


def test_an_owners_switch_after_autos_choice_takes_the_auto_basis_away(tmp_path):
    """``owner_model`` replaces the worker's lead, not the task row the turn started from: the live one decides."""
    usage = {**_accepted(_call(_ctx(tmp_path), _say("Words."), reported_model="writer")), "terminal_origin": "model_final"}
    auto = {"lead": {"source": "auto", "model": "gpt-6.2-astra", "use_local": False}}
    owner = SimpleNamespace(task_metadata={"lead": {"source": "owner", "model": "writer", "use_local": False}})
    event = prepare_terminal_send_event(tmp_path, {"id": "t1", "chat_id": 1, "metadata": auto}, "Words.", dict(usage),
                                        {"type": "send_message", "chat_id": 1, "text": "Words.", "task_id": "t1"},
                                        presence=False, ctx=owner)
    assert event["progress_meta"]["reply_model"] == "writer" and "reply_basis" not in event["progress_meta"]
    kept = prepare_terminal_send_event(tmp_path, {"id": "t1", "chat_id": 1, "metadata": auto}, "Words.", dict(usage),
                                       {"type": "send_message", "chat_id": 1, "text": "Words.", "task_id": "t1"},
                                       presence=False, ctx=SimpleNamespace(task_metadata=dict(auto)))
    assert kept["progress_meta"]["reply_basis"] == "auto"


def test_an_answer_that_followed_main_has_no_auto_basis(tmp_path):
    usage = {**_accepted(_call(_ctx(tmp_path), _say("Words."), reported_model="writer")), "terminal_origin": "model_final"}
    event = _final(tmp_path, usage, "Words.", metadata={"lead": {"source": "main"}})
    assert event["progress_meta"]["reply_model"] == "writer"
    assert "reply_basis" not in event["progress_meta"]


def test_a_fenced_completion_request_still_names_its_literal_answer():
    from ouroboros.reply_model import _digest, reply_attribution

    body = '```json\n{"delivery_control": {"action": "finish"}, "answer": "Fenced words."}\n```'
    fields = reply_attribution({"content": body}, {})
    assert _digest("Fenced words.") in fields["answer_digests"]
