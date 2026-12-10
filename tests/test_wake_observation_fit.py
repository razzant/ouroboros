"""A wake's complete observation is delivered whole when the actual request fits it,
and by its exact stored source when it does not (``loop_model_call._project_wake_input``).

The decision reads the real Main measurement — tool schemas, the answer reserve and a
clock line against a KNOWN capacity — at every round boundary until a response has
consumed the wake input (a grown tool set or a switched route is measured again);
unknown capacity sends the whole input, and a real provider overflow before consumption
may use the smaller delivery as its one strict-shrink retry. Consumed history is never
rewritten, and only a strictly smaller delivery is ever swapped in. The task text and
stored source never change.

The start makes the same delivery when no view of its known window can hold the whole
observation (``context_input_selection.rescued_start``): the bound projection, only while
its stored source reads back exactly; the round boundary then measures the plan's whole
input again (``whole_wake_input``).
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ouroboros import capability_evidence, loop, usage_accounting as ua
from ouroboros.llm import _canonical_candidate_bytes
from ouroboros.loop_model_call import _project_wake_input, _RoundModelCallContext
from ouroboros.send_clock import CLOCK_NOTE_PREFIX
from tests.test_context_fit_integration import _plan
from tests.test_llm_claudexor import ledger, result, setup as gateway_fixture
from tests.test_model_wait import live_wait as wait_fixture
from tests.test_subscription_main_wait import main_call as main_fixture

setup = gateway_fixture
live_wait = wait_fixture
main_call = main_fixture

FULL = "Wake facts:\n" + "\n".join(f"- task t{index:04d} completed: " + "x" * 120 for index in range(2500))
PROJECTION = "Wake facts: 2500 task terminals; the complete observation is stored at <source>."
WAKE = {"projection_text": PROJECTION, "composition": {"task_terminal": 2500},
        "source": {"sha256": "f" * 64, "read": {"tool": "read_file"}}}
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "d" * 400,
                                           "parameters": {"type": "object"}}}]


@pytest.fixture(autouse=True)
def _density(monkeypatch):
    from ouroboros import capability_evidence

    monkeypatch.setattr(capability_evidence, "resolve_main_token_density", lambda *_a, **_kw: (1.0, "fresh_route_usage"))


def _sized(plan, **changes):
    """``replace`` for a fixture plan. A window a local server states (``local_health``) is dated and carried as the
    plan's record, as a built plan carries its read."""
    from ouroboros.context_window import WindowLimit, WindowRecord

    plan = replace(plan, **changes)
    if plan.evidence_source != "local_health":
        return plan
    limit = WindowLimit(plan.window_tokens, "total", "local_health", capability_evidence.utc_now_iso())
    return replace(plan, window_record=WindowRecord(plan.route_fp, total=limit, reserve=plan.output_reserve_tokens,
                                                    declared=(limit,)))


def _ctx(tmp_path, *, window, text=FULL, wake=WAKE, tools=TOOLS, status="confirmed", holds_reply=True):
    """``holds_reply``: the stated window is one buffer that holds the reply too (as a local server's, or a total a
    size refusal confirmed), so the whole reply reserve is charged, which is the geometry these tests are written in;
    a total nothing has proved is read less the reply floor alone (``test_an_unproved_total_...`` below)."""
    plan = _sized(_plan(preferred="max", window=window), status=status,
                   evidence_source="local_health" if holds_reply else "metadata")
    messages = [plan.messages_for("max")[0], {"role": "user", "content": text}]
    events = []
    inner = SimpleNamespace(task_id="wake0001", task_metadata={"wake_observation": wake} if wake else {},
                            messages=messages, context_fit_plan=plan)
    ctx = _RoundModelCallContext(
        llm=None, messages=messages, tools=SimpleNamespace(_ctx=inner), context_fit_plan=plan,
        active_model=plan.model, tool_schemas=tools, active_effort="medium", max_retries=1,
        drive_logs=tmp_path / "logs", task_id="wake0001", round_idx=1, event_queue=None,
        accumulated_usage={}, task_type="task", active_use_local=False, active_context_mode="max",
        drive_root=tmp_path)
    return ctx, events


def _record_events(monkeypatch):
    events = []
    monkeypatch.setattr(loop, "_emit_checkpoint_event", lambda *_a, **_kw: events.append(_a[-1]))
    return events


def test_a_fitting_observation_is_sent_whole(tmp_path, monkeypatch):
    events = _record_events(monkeypatch)
    ctx, _ = _ctx(tmp_path, window=500_000)
    assert _project_wake_input(ctx) is False
    assert ctx.messages[1]["content"] == FULL and events == []


def test_a_route_switch_before_any_response_is_measured_again(tmp_path, monkeypatch):
    """No response consumed the input yet (the first send failed): the next round's route is
    smaller, so its own measurement decides again."""
    events = _record_events(monkeypatch)
    ctx, _ = _ctx(tmp_path, window=500_000)
    assert _project_wake_input(ctx) is False
    ctx.context_fit_plan = _sized(ctx.context_fit_plan, window_tokens=120_000)
    assert _project_wake_input(ctx) is True and ctx.messages[1]["content"] == PROJECTION
    assert [event["after_overflow"] for event in events] == [False]


@pytest.mark.parametrize('overflow', [False, True])
def test_failed_cross_family_fallback_projects_each_actual_candidate(main_call, monkeypatch, overflow):
    from ouroboros import context, fallback_cooldown
    from ouroboros.context_fit import extract_plain_text_from_content

    ctx, gateway, _controller, _events, _decide, _observations = main_call
    targets = ['claudexor::claude=claude-test', 'claudexor::gemini=gemini-test']
    monkeypatch.setenv('OUROBOROS_MODEL_FALLBACKS', ','.join(targets))
    monkeypatch.setattr(fallback_cooldown, 'is_cooling_down', lambda *_args: False)
    monkeypatch.setattr(fallback_cooldown, 'attempts_per_model', lambda: 1)
    route_evidence = context._context_fit_route
    def capacity(task, **kwargs):
        route, evidence = route_evidence(task, **kwargs)
        evidence.window_tokens = 500_000 if overflow and task['model'] == targets[0] else 120_000
        evidence.source = "local_health"  # one buffer that holds the reply: the whole reserve is charged
        evidence.ts = capability_evidence.utc_now_iso()  # dated, as that server's read is
        return route, evidence
    monkeypatch.setattr(context, '_context_fit_route', capacity)
    ctx.messages[:] = [ctx.context_fit_plan.messages_for('max')[0], {'role': 'user', 'content': FULL}]
    ctx.max_retries = ctx.attempt_cap = 1
    ctx.tools._ctx.task_metadata = {'wake_observation': deepcopy(WAKE)}
    failure = result(outcome='failed', problem={'code': 'invalid_request', 'message': 'fixture failure',
                                               'context': {'httpStatus': 400}})
    too_long = result(outcome='failed', problem={'code': 'provider_failed', 'message': 'too long', 'context': {
        'httpStatus': 400, 'vendorCode': 'context_length_exceeded', 'parameter': 'input'}})
    gateway.results = [failure, *([too_long] if overflow else []), failure, result()]
    gateway.dispatch = ['response_received'] * len(gateway.results)
    assert loop._call_round_model(ctx)[0] is None  # large primary sends full input and fails
    answer, *_rest = loop._run_cross_model_fallback_chain(
        llm=ctx.llm, ctx=ctx.tools._ctx, tools=ctx.tools, messages=ctx.messages,
        active_model=ctx.active_model, active_use_local=False, tool_schemas=[], active_effort='medium',
        max_retries=1, drive_logs=ctx.drive_logs, task_id=ctx.task_id, round_idx=1,
        event_queue=ctx.event_queue, accumulated_usage=ctx.accumulated_usage, task_type='task',
        emit_progress=lambda _text, **_kwargs: None,
        context_fit_plan=ctx.context_fit_plan, active_context_mode='max')
    assert answer is not None
    sent = [extract_plain_text_from_content(payload['messages'][1]['content']) for payload, _key in gateway.uploads]
    assert sent == [FULL, *([FULL] if overflow else []), PROJECTION, PROJECTION]
    assert extract_plain_text_from_content(ctx.messages[1]['content']) == PROJECTION


def test_a_grown_tool_set_before_any_response_is_measured_again(tmp_path, monkeypatch):
    _record_events(monkeypatch)
    small = FULL[:120_000]
    ctx, _ = _ctx(tmp_path, window=100_000, text=small, tools=[])
    assert _project_wake_input(ctx) is False
    ctx.tool_schemas = [{"type": "function", "function": {"name": f"t{i}", "description": "d" * 4_000,
                                                          "parameters": {"type": "object"}}} for i in range(12)]
    assert _project_wake_input(ctx) is True


def test_consumed_history_is_never_rewritten_even_by_an_overflow(tmp_path, monkeypatch):
    """A response followed the whole input: later rounds, a smaller route and a real overflow
    all leave it as sent (the ordinary overflow path shrinks other material)."""
    events = _record_events(monkeypatch)
    ctx, _ = _ctx(tmp_path, window=500_000)
    assert _project_wake_input(ctx) is False
    ctx.messages.extend([{"role": "user", "content": "[Host clock at this request: …]"},
                         {"role": "assistant", "content": "I read the whole wake."},
                         {"role": "user", "content": "a later owner line"}])
    ctx.context_fit_plan = _sized(ctx.context_fit_plan, window_tokens=70_000)
    assert _project_wake_input(ctx) is False and _project_wake_input(ctx, overflowed=True) is False
    assert ctx.messages[1]["content"] == FULL and events == []


def test_a_reply_that_read_the_wake_leaves_it_as_sent_without_a_row(tmp_path, monkeypatch):
    """Astra r12: a reply that read the input leaves the read-reply receipt (``transcript_prefix.note_prefix_answer``),
    an empty one at its output limit too, and no assistant row: what it read stays as sent."""
    from ouroboros.transcript_prefix import note_prefix_answer

    events = _record_events(monkeypatch)
    ctx, _ = _ctx(tmp_path, window=120_000)
    note_prefix_answer(ctx.accumulated_usage, {"prompt_tokens": 90_000, "completion_tokens": 4_096}, ctx.active_model, False)
    assert _project_wake_input(ctx) is False and _project_wake_input(ctx, overflowed=True) is False
    assert ctx.messages[1]["content"] == FULL and events == []


def test_the_starts_own_assistant_row_is_no_reply_to_the_wake(tmp_path, monkeypatch):
    """Astra and Opus r12: an assistant row the start's own request carries after the input (a review history's applied
    capsule, ``core.supplementary_messages_json``) is no reply that read it: the wake is still delivered by its source."""
    from ouroboros.context_fit import ContextCore

    _record_events(monkeypatch)
    ctx, _ = _ctx(tmp_path, window=120_000)
    capsule = {"role": "assistant", "content": [{"type": "text", "text": "An earlier review's applied actor capsule."}]}
    core = ContextCore(base_prompt="", bible_md="", body_map="", development_md="", semi_stable_text="", dynamic_text="",
                       user_content_json=json.dumps(FULL), supplementary_messages_json=json.dumps([capsule]))
    ctx.context_fit_plan = replace(ctx.context_fit_plan, core=core)
    ctx.messages.append(deepcopy(capsule))
    assert _project_wake_input(ctx) is True and ctx.messages[1]["content"] == PROJECTION
    assert ctx.messages[2] == capsule  # the start's own row stays


def test_only_a_strictly_smaller_delivery_is_swapped_in(tmp_path, monkeypatch):
    events = _record_events(monkeypatch)
    tiny = "Wake facts: one owner line."
    ctx, _ = _ctx(tmp_path, window=0, status="unknown", text=tiny,
                  wake={**WAKE, "projection_text": tiny + " " + "The complete observation is stored at <source>."})
    assert _project_wake_input(ctx, overflowed=True) is False
    assert ctx.messages[1]["content"] == tiny and events == []


def test_a_known_window_that_cannot_hold_it_gets_the_source_overview(tmp_path, monkeypatch):
    events = _record_events(monkeypatch)
    ctx, _ = _ctx(tmp_path, window=120_000)
    assert _project_wake_input(ctx) is True
    assert ctx.messages[1]["content"] == PROJECTION
    assert ctx.messages[1]["cache_control"] == {"type": "ephemeral"}  # re-sealed as the prefix anchor
    assert ctx.tools._ctx.task_metadata["wake_observation"] is WAKE  # the source facts are untouched
    assert events == [{"checkpoint_kind": "wake_input_by_source", "round": 1, "after_overflow": False, "form": "pointer",
                       "composition": {"task_terminal": 2500}, "source_sha256": "f" * 64}]


def test_an_unproved_total_is_read_favourably_before_the_overview(tmp_path, monkeypatch):
    """The owner's rule (30 Sep 2026): the host acts before sending only when the request does not fit even on the
    most favourable reading. A stated total nothing has proved to hold the reply is read less the reply floor, so the
    whole observation goes out where the same number, proved, gets the overview; a window too small on any reading
    gets the overview either way."""
    _record_events(monkeypatch)
    assert _project_wake_input(_ctx(tmp_path, window=120_000, holds_reply=False)[0]) is False  # ~92K fits 111,808
    assert _project_wake_input(_ctx(tmp_path, window=120_000)[0]) is True  # proved: 54,464 cannot hold it
    assert _project_wake_input(_ctx(tmp_path, window=90_000, holds_reply=False)[0]) is True  # 81,808 cannot either


def test_the_decision_is_tool_inclusive(tmp_path, monkeypatch):
    _record_events(monkeypatch)
    small = FULL[:120_000]  # ~30K tokens: fits a 100K window beside the 65K reserve without tools
    assert _project_wake_input(_ctx(tmp_path, window=100_000, text=small, tools=[])[0]) is False
    heavy = [{"type": "function", "function": {"name": f"t{i}", "description": "d" * 4_000,
                                               "parameters": {"type": "object"}}} for i in range(12)]
    assert _project_wake_input(_ctx(tmp_path, window=100_000, text=small, tools=heavy)[0]) is True


@pytest.mark.parametrize("status", ["failed", "unknown"])
def test_unknown_capacity_sends_the_whole_input_and_overflow_may_shrink_it(tmp_path, monkeypatch, status):
    events = _record_events(monkeypatch)
    ctx, _ = _ctx(tmp_path, window=0, status=status)
    assert _project_wake_input(ctx) is False and ctx.messages[1]["content"] == FULL
    # A real provider overflow is proof: the stored-source delivery is the smaller retry.
    assert _project_wake_input(ctx, overflowed=True) is True
    assert ctx.messages[1]["content"] == PROJECTION
    assert events[-1]["after_overflow"] is True
    assert _project_wake_input(ctx, overflowed=True) is False  # once


@pytest.mark.parametrize("wake", [None, {"source_error": "OSError: store unavailable", "composition": {}}])
def test_without_a_stored_source_the_complete_input_is_the_only_delivery(tmp_path, monkeypatch, wake):
    _record_events(monkeypatch)
    ctx, _ = _ctx(tmp_path, window=120_000, wake=wake)
    assert _project_wake_input(ctx) is False and _project_wake_input(ctx, overflowed=True) is False
    assert ctx.messages[1]["content"] == FULL


def test_the_projected_wake_is_what_is_measured_priced_sealed_and_sent(main_call, monkeypatch):
    """Through the real Main round and the real Claudexor lane: one candidate, one set of bytes."""
    ctx, gateway, _controller, events, _decide, _observations = main_call
    plan = _sized(ctx.context_fit_plan, window_tokens=120_000, evidence_source="local_health")  # holds the reply
    ctx.context_fit_plan = ctx.tools._ctx.context_fit_plan = plan
    ctx.messages[:] = [plan.messages_for("max")[0], {"role": "user", "content": FULL}]
    ctx.tools._ctx.task_metadata = {"wake_observation": deepcopy(WAKE)}
    gateway.results, gateway.dispatch = [result()], ["response_received"]
    answer, _cost, _mode = loop._call_round_model(ctx)
    assert answer and len(gateway.uploads) == 1
    sent = gateway.uploads[0][0]
    assert sent["messages"][1]["content"] == PROJECTION  # the seal's mark stays host-only
    assert sent["messages"][-1]["content"].startswith(CLOCK_NOTE_PREFIX)
    assert FULL not in json.dumps(sent)
    rows = ledger(ctx.drive_root)
    settled = [row for row in rows if row["state"] == "settled"][-1]
    digest = hashlib.sha256(_canonical_candidate_bytes(sent)).hexdigest()
    assert {row["candidate_raw_sha256"] for row in rows if row["attempt_id"] == settled["attempt_id"]} == {digest}
    # The canonical transcript now holds the projected input and the consumed clock line.
    assert ctx.messages[1]["content"] == PROJECTION
    assert ctx.messages[-1]["content"] == sent["messages"][-1]["content"]
    checkpoints = [event for event in list(events.queue)
                   if "wake_input_by_source" in json.dumps(event, default=str)]
    assert len(checkpoints) == 1 and ua.last_physical_attempt_capture().state == "settled"


def test_a_real_overflow_before_any_response_retries_with_the_strictly_smaller_delivery(main_call, monkeypatch):
    """Through the real Main round and Claudexor lane: the whole input fits the prediction, the
    provider proves otherwise, and the one strict-shrink retry carries the stored-source delivery —
    measured, priced, sealed and sent as one candidate."""
    ctx, gateway, _controller, events, _decide, _observations = main_call
    ctx.messages[:] = [ctx.context_fit_plan.messages_for("max")[0], {"role": "user", "content": FULL}]
    ctx.tools._ctx.task_metadata = {"wake_observation": deepcopy(WAKE)}
    overflow = result(outcome="failed", problem={"code": "provider_failed", "message": "too long", "context": {
        "httpStatus": 400, "vendorCode": "context_length_exceeded", "parameter": "input"}})
    gateway.results, gateway.dispatch = [overflow, result()], ["response_received", "response_received"]
    answer, _cost, _mode = loop._call_round_model(ctx)
    assert answer and len(gateway.uploads) == 2
    first, retry = gateway.uploads[0][0], gateway.uploads[1][0]
    assert first["messages"][1]["content"] == FULL  # unsealed: the whole input went out first
    assert retry["messages"][1]["content"] == PROJECTION
    assert json.dumps(FULL)[1:-1] not in json.dumps(retry)
    rows = ledger(ctx.drive_root)
    settled = [row for row in rows if row["state"] == "settled"][-1]
    digest = hashlib.sha256(_canonical_candidate_bytes(retry)).hexdigest()
    assert {row["candidate_raw_sha256"] for row in rows if row["attempt_id"] == settled["attempt_id"]} == {digest}
    checkpoints = [event for event in list(events.queue) if "wake_input_by_source" in json.dumps(event, default=str)]
    assert len(checkpoints) == 1 and '"after_overflow": true' in json.dumps(checkpoints[0], default=str)


def test_unconsumed_pointer_returns_to_full_input_on_larger_route_then_stays_history(tmp_path, monkeypatch):
    events = _record_events(monkeypatch)
    ctx, _ = _ctx(tmp_path, window=120_000)
    assert _project_wake_input(ctx)
    assert PROJECTION in json.dumps(ctx.messages[1])
    ctx.context_fit_plan = _sized(ctx.context_fit_plan, window_tokens=500_000)
    assert _project_wake_input(ctx)
    assert FULL in json.dumps(ctx.messages[1], ensure_ascii=False).replace("\\n", "\n")
    assert [e["checkpoint_kind"] for e in events] == ["wake_input_by_source", "wake_input_inline"]
    ctx.messages.append({"role": "assistant", "content": "consumed"})
    before = deepcopy(ctx.messages)
    ctx.context_fit_plan = _sized(ctx.context_fit_plan, window_tokens=120_000)
    assert not _project_wake_input(ctx)
    assert ctx.messages == before


@pytest.mark.parametrize("initial_window,next_window", [(900_000, 120_000), (120_000, 500_000)])
def test_waiting_account_repair_reprojects_wake_before_dispatch(main_call, monkeypatch, initial_window, next_window):
    from ouroboros import context
    from tests.test_subscription_main_wait import ROUTE_B, _failed

    ctx, gateway, _controller, events, decide, _observations = main_call
    route_evidence = context._context_fit_route
    def changed_capacity(*args, **kwargs):
        route, evidence = route_evidence(*args, **kwargs)
        evidence.window_tokens, evidence.source = next_window, "local_health"  # one buffer that holds the reply
        evidence.ts = capability_evidence.utc_now_iso()  # dated, as that server's read is
        return route, evidence
    monkeypatch.setattr(context, "_context_fit_route", changed_capacity)
    ctx.context_fit_plan = ctx.tools._ctx.context_fit_plan = _sized(
        ctx.context_fit_plan, window_tokens=initial_window, evidence_source="local_health")
    ctx.messages[:] = [ctx.context_fit_plan.messages_for("max")[0], {"role": "user", "content": FULL}]
    ctx.tools._ctx.task_metadata = {"wake_observation": deepcopy(WAKE)}
    gateway.results = [_failed("subscription_window_exhausted"), result(route=ROUTE_B)]
    def select_account(*_args, **_kwargs):
        wait = next(e for e in reversed(list(events.queue)) if e.get("type") == "task_model_wait")
        response = decide({"request_id": "wake-account-switch", "decision_id": f"model_wait:task-one:{wait['wait_id']}",
                           "revision": wait["revision"], "action": "switch", "model": ctx.active_model,
                           "credential_profile_id": "account-b", "use_local": False, "persist_role": False})
        assert response.status_code == 202
        return {}
    monkeypatch.setattr(ctx.llm, "claudexor_model_catalog", select_account)
    gateway.dispatch = ["not_started", "response_received"]
    answer, _cost, _mode = loop._call_round_model(ctx)
    assert answer, json.dumps({k: v for k, v in ctx.accumulated_usage.items() if "error" in k}, default=str)
    assert len(gateway.uploads) == 2
    first, second = (entry[0]["messages"][1] for entry in gateway.uploads)
    def text_of(message):
        value = message["content"]
        return value if isinstance(value, str) else "".join(b.get("text", "") for b in value)
    assert text_of(first) == (FULL if initial_window > 120_000 else PROJECTION)
    assert text_of(second) == (FULL if next_window > 120_000 else PROJECTION)
    settled = [row for row in ledger(ctx.drive_root) if row["state"] == "settled"][-1]
    assert settled["physical_context"]["capacity_total_tokens"] == next_window
    assert settled["candidate_raw_sha256"] == hashlib.sha256(_canonical_candidate_bytes(gateway.uploads[1][0])).hexdigest()


def test_a_first_message_already_projected_is_measured_by_the_plans_whole_input(tmp_path, monkeypatch):
    """A projected start (or a restored transcript holding the projection) keeps the whole input in its plan: the
    round boundary measures that, so a route that holds it receives it before any response."""
    events = _record_events(monkeypatch)
    ctx, _ = _ctx(tmp_path, window=120_000, text=PROJECTION)
    ctx.context_fit_plan = _sized(ctx.context_fit_plan, user_content_json=json.dumps(FULL))
    assert _project_wake_input(ctx) is False and ctx.messages[1]["content"] == PROJECTION and events == []
    ctx.context_fit_plan = _sized(ctx.context_fit_plan, window_tokens=500_000)
    assert _project_wake_input(ctx) is True and ctx.messages[1]["content"] == FULL
    assert [event["checkpoint_kind"] for event in events] == ["wake_input_inline"]


def test_another_delivered_first_message_stays_the_input_it_measures(tmp_path, monkeypatch):
    """Owner-Nano's exact input pointer is not this wake's projection: it stays as the start delivered it."""
    events = _record_events(monkeypatch)
    pointer = "[Exact task input source]\nThe complete original user input is stored as JSON at this source. " + "r" * 40
    ctx, _ = _ctx(tmp_path, window=120_000, text=pointer)
    ctx.context_fit_plan = _sized(ctx.context_fit_plan, user_content_json=json.dumps(FULL))
    assert _project_wake_input(ctx) is False and ctx.messages[1]["content"] == pointer and events == []


@pytest.mark.parametrize("window", [120_000, 500_000])
def test_a_projected_start_is_what_its_first_round_measures_prices_and_sends(main_call, monkeypatch, window):
    """Through the real Main round and Claudexor lane from the transcript a projected start leaves: a route that
    cannot hold the whole input sends the projection as one candidate; one that can receives the whole input."""
    ctx, gateway, _controller, events, _decide, _observations = main_call
    plan = _sized(ctx.context_fit_plan, window_tokens=window, user_content_json=json.dumps(FULL),
                   evidence_source="local_health")  # one buffer that holds the reply
    ctx.context_fit_plan = ctx.tools._ctx.context_fit_plan = plan
    ctx.messages[:] = [plan.messages_for("max")[0], {"role": "user", "content": PROJECTION}]
    ctx.tools._ctx.task_metadata = {"wake_observation": deepcopy(WAKE)}
    gateway.results, gateway.dispatch = [result()], ["response_received"]
    answer, _cost, _mode = loop._call_round_model(ctx)
    assert answer and len(gateway.uploads) == 1
    sent = gateway.uploads[0][0]
    assert sent["messages"][1]["content"] == (PROJECTION if window == 120_000 else FULL)
    assert (json.dumps(FULL)[1:-1] in json.dumps(sent)) is (window == 500_000)
    rows = ledger(ctx.drive_root)
    settled = [row for row in rows if row["state"] == "settled"][-1]
    digest = hashlib.sha256(_canonical_candidate_bytes(sent)).hexdigest()
    assert {row["candidate_raw_sha256"] for row in rows if row["attempt_id"] == settled["attempt_id"]} == {digest}
    kinds = [event.get("data", event).get("checkpoint_kind") for event in list(events.queue)
             if "wake_input_" in json.dumps(event, default=str)]
    assert kinds == ([] if window == 120_000 else ["wake_input_inline"])


# ---------------------------------------------------------------------------
# The start: ``context.build_llm_messages`` over the real capture, tool schemas and fitter
# ---------------------------------------------------------------------------

START_WINDOW = 200_000  # a known window no view of the whole observation fits


def _start_wake(tmp_path, monkeypatch, *, lines=30_000, padding="", installation=False, additional_events=None):
    """A real own-clock wake on a fresh drive (``installation``: the shared one, with people's words in its rooms):
    its task text, the source and projection its producer bound (``consciousness_wake.bind_wake_observation``)
    and the tool context its carrier runs."""
    from ouroboros import context_fit
    from ouroboros.consciousness_wake import WakeObservation, bind_wake_observation, wake_task_metadata
    from ouroboros.tools.registry import ToolRegistry
    from tests._memory_view_context import world
    from tests.test_cache_optimization import _make_env_and_memory

    env, memory = world(tmp_path)[:2] if installation else _make_env_and_memory(tmp_path)
    observation = WakeObservation(
        trigger="", outstanding=(), gaps=(), captured_at="2026-11-04T00:00:00+00:00",
        window={"lower": 0, "upper": 1, "basis": "fixture"},
        events=tuple(("task_terminal", None, f"- Completed task t{index:05d}: synthetic details.")
                     for index in range(lines)) + (additional_events(env.drive_root) if additional_events else ()))

    def render(events):
        return f"[Wake-up · heartbeat]{padding} No request started this turn: it is yours. Wake context: {events}"

    task = {"id": "wakestart0001", "type": "task", "chat_id": 1, "_is_direct_chat": True,
            "metadata": wake_task_metadata("act", "heartbeat"), "text": render(observation.full_text())}
    bind_wake_observation(env.drive_root, task, observation, render)
    assert task["metadata"]["wake_observation"]["projection_text"]  # stored and read back by its producer
    registry = ToolRegistry(repo_dir=env.repo_dir, drive_root=env.drive_root)
    registry._ctx.task_id, registry._ctx.task_metadata = task["id"], dict(task["metadata"])
    monkeypatch.setattr(context_fit, "main_output_reserve_tokens", lambda **_kw: 16_384)
    return env, memory, task, observation, registry


def _first_build(env, memory, task, registry, monkeypatch, mode, *, window=START_WINDOW):
    from ouroboros import context
    from ouroboros.tool_policy import initial_tool_schemas

    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", mode)
    evidence = SimpleNamespace(route_fp="wake-start-route", status="confirmed", stale=False, window_tokens=window,
                               route_facts={}, source="fixture")
    return context.build_llm_messages(
        env=env, memory=memory, task=task, ctx=registry._ctx, tool_registry=registry,
        tool_schemas=initial_tool_schemas(registry, context_mode=mode),
        route_resolver=lambda *_a, **_kw: ({"provider": "fixture", "model": "fixture-model"}, evidence))


def _wake_checkpoints(env):
    path = env.drive_root / "logs" / "events.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    keys = ("task_id", "checkpoint_kind", "round", "after_overflow", "composition", "source_sha256")
    return [{key: row.get(key) for key in keys} for row in rows
            if str(row.get("checkpoint_kind") or "").startswith("wake_input_")]


@pytest.mark.parametrize("mode", ["max", "low", "nano"])
def test_a_start_that_cannot_hold_the_observation_delivers_its_bound_projection(tmp_path, monkeypatch, mode):
    """Owner Max, Low and Nano: no view of the known window holds the whole observation, so the first request
    carries the projection its producer bound, as the round boundary would. The core rides whole, the plan keeps
    the whole input, the source reads back the complete observation and the decision is recorded."""
    from ouroboros.artifacts import read_actor_source_bytes

    env, memory, task, observation, registry = _start_wake(tmp_path, monkeypatch)
    wake = task["metadata"]["wake_observation"]
    messages, _cap = _first_build(env, memory, task, registry, monkeypatch, mode)
    plan = registry._ctx.context_fit_plan
    assert messages[1] == {"role": "user", "content": wake["projection_text"]}
    assert "t29999" not in json.dumps(messages) and json.loads(plan.user_content_json) == task["text"]
    system = json.dumps(messages[0]["content"], ensure_ascii=False)
    assert "You are Ouroboros." in system and "# Principle 0: Agency" in system
    assert read_actor_source_bytes(env.drive_root, task["id"], wake["source"]) == observation.source_bytes()
    assert _wake_checkpoints(env) == [{"task_id": task["id"], "checkpoint_kind": "wake_input_by_source", "round": 0,
                                       "after_overflow": False, "composition": {"task_terminal": 30_000},
                                       "source_sha256": wake["source"]["sha256"]}]


def test_a_rescued_start_keeps_the_core_and_the_words_a_whole_start_shows(tmp_path, monkeypatch):
    """Only the observation changes form: common governance, the handbook and my story are byte for byte those of
    a start whose route holds the whole observation, and so is the wake's room with its owner's unsealed words;
    the other-room directory and its readers keep their existing form."""
    from tests._memory_view_context import section

    env, memory, task, _observation, registry = _start_wake(tmp_path, monkeypatch, installation=True)
    whole, _cap = _first_build(env, memory, task, registry, monkeypatch, "max", window=3_000_000)
    rescued, _cap = _first_build(env, memory, task, registry, monkeypatch, "max")
    assert whole[1]["content"] == task["text"]
    assert rescued[1]["content"] == task["metadata"]["wake_observation"]["projection_text"]
    (*core_whole, room_whole), (*core_rescued, room_rescued) = (
        [block["text"] for block in messages[0]["content"]] for messages in (whole, rescued))
    assert core_rescued == core_whole
    assert section(room_rescued, "## This room (Main [chat_id=1])") == section(room_whole, "## This room (Main [chat_id=1])")
    assert "next please" in section(room_rescued, "## This room (Main [chat_id=1])")
    assert section(room_rescued, "## Other conversations") == section(room_whole, "## Other conversations")


def test_a_start_whose_route_holds_the_observation_sends_it_whole(tmp_path, monkeypatch):
    env, memory, task, _observation, registry = _start_wake(tmp_path, monkeypatch)
    messages, _cap = _first_build(env, memory, task, registry, monkeypatch, "max", window=3_000_000)
    assert messages[1]["content"] == task["text"] and _wake_checkpoints(env) == []


@pytest.mark.parametrize("window", [START_WINDOW, 3_000_000], ids=["projected", "whole"])
def test_the_first_request_names_a_moved_conversations_technical_end_whole_or_projected(tmp_path, monkeypatch, window):
    """#3070 in the first physical input: a place focus turn my human moved to a project ended technically. A route
    that holds the observation receives it whole; one that cannot receives the bound projection, and the round
    boundary keeps that. Either way the one line about it is there, once."""
    import time

    from ouroboros.consciousness_wake import observe_wake
    from ouroboros.tool_policy import initial_tool_schemas
    from tests.test_consciousness_wake import _end_technically, _moved_focus_turn

    def technical_event(root):
        _end_technically(root, _moved_focus_turn(root, monkeypatch))
        now = time.time()
        return observe_wake(root, boundary=None, since=now - 3600, now=now, reason="heartbeat").events

    env, memory, task, _, registry = _start_wake(tmp_path, monkeypatch, additional_events=technical_event)
    messages, _ = _first_build(env, memory, task, registry, monkeypatch, "max", window=window)
    projected = window == START_WINDOW
    if projected:
        plan = registry._ctx.context_fit_plan
        ctx = _RoundModelCallContext(
            llm=None, messages=messages, tools=registry, context_fit_plan=plan, active_model=plan.model,
            tool_schemas=initial_tool_schemas(registry, context_mode="max"), active_effort="medium", max_retries=1,
            drive_logs=env.drive_root / "logs", task_id=task["id"], round_idx=1, event_queue=None,
            accumulated_usage={}, task_type="task", active_use_local=False, active_context_mode=plan.initial_mode,
            drive_root=env.drive_root)
        assert _project_wake_input(ctx) is False
    selected = messages[1]["content"]
    assert selected == (task["metadata"]["wake_observation"]["projection_text"] if projected else task["text"])
    line, = (line for line in selected.splitlines() if line.startswith("- Interrupted project work "))
    assert '"Fixture moved work"' in line and ": resource_refusal_no_resend; project room answer unknown; " in line
    assert ("; place reply outcome not recorded; final words unknown; Continue refused (resource_refusal_continue_unconfirmed); "
            "get_task_result(task_id=") in line
    assert ("t29999" in selected) is not projected


def _technical_event(monkeypatch):
    """The events of a real observation whose one moved place focus turn ended technically (``_moved_focus_turn``)."""
    import time

    from ouroboros.consciousness_wake import observe_wake
    from tests.test_consciousness_wake import _end_technically, _moved_focus_turn

    def events(root):
        _end_technically(root, _moved_focus_turn(root, monkeypatch))
        now = time.time()
        return observe_wake(root, boundary=None, since=now - 3600, now=now, reason="heartbeat").events

    return events


def _source_input(env, task, content):
    """The exact task input the owner-Nano pointer's own reader returns (its source on the pointer's third line)."""
    from ouroboros.artifacts import read_actor_source_bytes

    source = json.loads(content.split("\n")[2])
    return json.loads(read_actor_source_bytes(env.drive_root, task["id"], source).decode("utf-8"))


def test_owner_nanos_last_rescue_names_the_interruption_when_no_wake_form_fits(tmp_path, monkeypatch):
    """No view holds the observation and no bound wake form fits (the padded message is in each): owner-Nano keeps its
    exact input pointer, which now carries the observation's own interrupted project work line from its verified
    source; the pointer's reader still returns the exact original input, which holds that line too."""
    env, memory, task, observation, registry = _start_wake(tmp_path, monkeypatch, padding=" " + "p" * 1_000_000,
                                                           additional_events=_technical_event(monkeypatch))
    line, = (line for kind, _, line in observation.events if kind == "interrupted_project_turn")
    messages, _cap = _first_build(env, memory, task, registry, monkeypatch, "nano")
    content = messages[1]["content"]
    assert content.startswith("[Exact task input source]") and _wake_checkpoints(env) == []
    assert content.count(line) == 1 and "t29999" not in content
    assert _source_input(env, task, content) == task["text"] and line in task["text"]


@pytest.mark.parametrize("form", ["lines", "count", "pointer"])
def test_owner_nanos_last_rescue_gives_lines_then_a_count_then_the_pointer_alone(tmp_path, monkeypatch, form):
    """The same real wake and pointer at the start's own rescue (``rescued_start``), the window measured by length:
    the lines where they fit, else their count naming where the exact input holds them, else the pointer alone (the
    work is admitted, never refused for a note). No other task gets a note."""
    from ouroboros.context_fit import MinimumViewUnfit
    from ouroboros.context_input_selection import rescued_start, task_input_pointer, wake_interruption_notes

    env, memory, task, observation, registry = _start_wake(tmp_path, monkeypatch, lines=10, padding=" " + "p" * 20_000,
                                                           additional_events=_technical_event(monkeypatch))
    line, = (line for kind, _, line in observation.events if kind == "interrupted_project_turn")
    whole = json.dumps(task["text"], ensure_ascii=False)  # every bound wake form carries the padding: none fits
    pointer = task_input_pointer(env, task, whole)
    lines, count = wake_interruption_notes(task)
    assert lines.endswith(line) and "named by this wake's observation: 1, each a line starting" in count
    noted = [json.dumps(json.loads(pointer) + "\n\n" + note, ensure_ascii=False) for note in (lines, count)]

    def refusal():
        return MinimumViewUnfit("fixture", fixed_tokens=2, memory_tokens=0, reserve_tokens=0, window_tokens=1,
                                ratio=1.0)

    expected = {"lines": noted[0], "count": noted[1], "pointer": pointer}[form]

    def fit(text):
        if len(text) > len(expected):
            raise refusal()
        return (text,), "nano"

    assert rescued_start(env, task, whole, refusal(), "nano", fit)[2] == {"nano": expected}
    assert wake_interruption_notes({**task, "metadata": {**task["metadata"], "wake_cause": ""}}) == []

    # Carry the precise fitted form on the original Nano projection, even after the route chose another mode.
    ctx, _ = _ctx(tmp_path, window=3_000_000, text=json.loads(expected), wake=task["metadata"]["wake_observation"])
    plan = ctx.context_fit_plan
    ctx.context_fit_plan = replace(plan, start=("nano", ""), initial_mode="low", user_content_json=whole,
                                   nano_projection=replace(plan.projection("nano"), user_content_json=expected))
    ctx.tools._ctx.task_metadata = task["metadata"]
    events = _record_events(monkeypatch)
    assert _project_wake_input(ctx) and ctx.messages[1]["content"] == task["text"]
    assert [event["checkpoint_kind"] for event in events] == ["wake_input_inline"]
    ctx.messages.append({"role": "assistant", "content": "I read the restored input."})
    before = deepcopy(ctx.messages)
    assert not _project_wake_input(ctx, overflowed=True) and ctx.messages == before


def test_owner_nanos_interruption_note_reads_its_source_one_record_per_lf(tmp_path):
    """The wake source is JSON lines, one record per LF: a line separator inside a value (U+2028 in a work's name, kept
    literal by ``ensure_ascii=False``) stays inside its record, so the note keeps the observation's own line."""
    from ouroboros.chat_chain import retain_memory_source
    from ouroboros.consciousness_wake import WAKE_OBSERVATION_KEY, wake_task_metadata
    from ouroboros.context_input_selection import wake_interruption_notes

    line = ('- Interrupted project work "Fixture\u2028name" (fixturework001) in "Fixture project", 1 minute ago: '
            "provider_unavailable; project room answer unknown; Continue open (provider_unavailable); "
            "get_task_result(task_id='fixturework001')")
    data = ("\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in (
        {"kind": "wake_observation"}, {"kind": "interrupted_project_turn", "chat_offset": None, "line": line}))
        + "\n").encode("utf-8")
    assert len(data.decode("utf-8").splitlines()) == 3  # what a Unicode-aware split would cut the record into
    source = retain_memory_source(SimpleNamespace(drive_root=tmp_path, task_id="wakestart0002"), "wake_observation",
                                  data, extension="jsonl")
    metadata = {**wake_task_metadata("act", "heartbeat"),
                WAKE_OBSERVATION_KEY: {"source": source, "composition": {"interrupted_project_turn": 1}}}
    lines, count = wake_interruption_notes({"id": "wakestart0002", "metadata": metadata})
    assert lines.endswith("\n" + line) and count.endswith("in the exact input above.")


@pytest.mark.parametrize("mixed", [False, True], ids=["main-only", "beside-project-work"])
def test_both_interruption_readers_keep_my_humans_main_turns_alone_or_beside_moved_work(tmp_path, mixed):
    """The two readers of the interruption kinds, the bounded overview (``WakeObservation.overview_text``) and
    owner-Nano's note (``wake_interruption_notes``), keep a window of my human's Main turns alone, and one beside a
    moved project work, each kind whole under its own heading and counted on its own line."""
    from ouroboros.chat_chain import retain_memory_source
    from ouroboros.consciousness_wake import WAKE_OBSERVATION_KEY, WakeObservation, wake_task_metadata
    from ouroboros.context_input_selection import wake_interruption_notes

    address = "row:1@2027-01-15T11:55:00+00:00#0123456789ab"
    main = ('- Interrupted Main turn "Synthetic report" (fixturemain001), 1 minute ago: provider_unavailable, as '
            "recorded, neither a request nor authority to resume; Main answer unknown; Continue open "
            "(provider_unavailable); my human's opening row "
            f"{address}: memory_read(rows=true, room_id='1', from={address!r}) reads it and every Main row after it; "
            "get_task_result(task_id='fixturemain001')")
    project = ('- Interrupted project work "Fixture work" (fixturework001) in "Fixture project", 1 minute ago: '
               "provider_unavailable; project room answer unknown; Continue open (provider_unavailable); "
               "get_task_result(task_id='fixturework001')")
    events = (("owner_message", 0, "[owner] counted"), *([("interrupted_project_turn", None, project)] if mixed else []),
              ("interrupted_main_turn", None, main))
    observation = WakeObservation(trigger="", events=events, outstanding=(), window={}, gaps=(),
                                  captured_at="2027-01-15T12:00:00+00:00")
    main_head = "My human's Main turns that ended technically"
    for form in (observation.overview_text({}), observation.overview_text({}, mine=False)):
        assert form.count(main) == 1 and f"\n{main_head} in this window:\n{main}" in form
        assert (f"\nProject work from conversations that ended technically in this window:\n{project}\n" in form) is mixed
    source = retain_memory_source(SimpleNamespace(drive_root=tmp_path, task_id="wakestart0002"), "wake_observation",
                                  observation.source_bytes(), extension="jsonl")
    metadata = {**wake_task_metadata("act", "heartbeat"),
                WAKE_OBSERVATION_KEY: {"source": source, "composition": observation.counts()}}
    lines, count = wake_interruption_notes({"id": "wakestart0002", "metadata": metadata})
    assert lines.count(main) == 1 and lines.endswith(f"{main_head}, named by this wake's observation:\n{main}")
    assert (project in lines) is mixed and count.count("named by this wake's observation") == 1 + mixed
    assert count.endswith(f"{main_head}, named by this wake's observation: 1, each a line starting "
                          "\"- Interrupted Main turn \" in the exact input above.")


@pytest.mark.parametrize(("damage", "mode"), [("missing", "max"), ("corrupt", "low"), ("never_stored", "nano")])
def test_a_projection_without_its_retained_source_is_never_delivered(tmp_path, monkeypatch, caplog, mode, damage):
    """A projection is usable only beside the complete source it names. A source gone, damaged or never stored
    leaves the whole input the only delivery: Max and Low name the impossible start, owner-Nano keeps its exact
    input pointer, and nothing claims the observation is stored whole."""
    from ouroboros import context_fit
    from tests._source_store_helpers import corrupt_retained_source, delete_retained_source, read_retained_source_bytes

    env, memory, task, _observation, registry = _start_wake(tmp_path, monkeypatch)
    wake = task["metadata"]["wake_observation"]
    if damage == "missing":
        delete_retained_source(env.drive_root, task["id"], wake["source"])
    elif damage == "corrupt":
        raw = read_retained_source_bytes(env.drive_root, task["id"], wake["source"])
        corrupt_retained_source(env.drive_root, task["id"], wake["source"], b"{}\n" + raw[3:])  # same size, other bytes
    else:  # the producer's own failure record (``bind_wake_observation``): no source, no projection
        task["metadata"]["wake_observation"] = {"source_error": "OSError: store unavailable",
                                                "composition": {"task_terminal": 30_000}}
    registry._ctx.task_metadata = dict(task["metadata"])
    if mode == "nano":
        messages, _cap = _first_build(env, memory, task, registry, monkeypatch, mode)
        assert messages[1]["content"].startswith("[Exact task input source]")
        assert "stored whole as an exact source" not in json.dumps(messages)
    else:
        with pytest.raises(context_fit.MinimumViewUnfit) as refused:
            _first_build(env, memory, task, registry, monkeypatch, mode)
        assert refused.value.physical and refused.value.fixed_input_tokens > START_WINDOW  # the whole input's frame
    assert _wake_checkpoints(env) == []
    warned = [record.getMessage() for record in caplog.records if "observation source does not verify" in record.getMessage()]
    assert len(warned) == (0 if damage == "never_stored" else 1)


@pytest.mark.parametrize("metadata", [{"wake_cause": ""}, {"initiator": "", "work_kind": "owner"}])
def test_only_its_own_clock_wake_is_delivered_by_the_bound_projection(tmp_path, monkeypatch, metadata):
    """Work a wake started never inherits its cause, and owner work is no wake: the same input keeps its refusal."""
    from ouroboros import context_fit

    env, memory, task, _observation, registry = _start_wake(tmp_path, monkeypatch)
    task["metadata"] = {**task["metadata"], **metadata}
    registry._ctx.task_metadata = dict(task["metadata"])
    with pytest.raises(context_fit.MinimumViewUnfit):
        _first_build(env, memory, task, registry, monkeypatch, "max")
    assert _wake_checkpoints(env) == []


def test_a_projection_that_cannot_fit_either_leaves_the_existing_refusal_and_pointer(tmp_path, monkeypatch):
    """The projection keeps the wake's whole message around the pointer; when even that cannot fit, Max names
    the start and owner-Nano keeps its exact input pointer (owner 2026-10-13, #1527)."""
    from ouroboros import context_fit

    env, memory, task, _observation, registry = _start_wake(tmp_path, monkeypatch, padding=" " + "p" * 1_000_000)
    with pytest.raises(context_fit.MinimumViewUnfit):
        _first_build(env, memory, task, registry, monkeypatch, "max")
    messages, _cap = _first_build(env, memory, task, registry, monkeypatch, "nano")
    assert messages[1]["content"].startswith("[Exact task input source]") and _wake_checkpoints(env) == []


@pytest.mark.parametrize("shape", ["bound", "last-rescue", "last-rescue-after-unknown"])
def test_after_a_projected_start_the_round_boundary_keeps_or_returns_the_whole_input(tmp_path, monkeypatch, shape):
    """From the real start's own plan and transcript: a wider route gets the whole input before dispatch,
    but does not replace an exact-pointer opening after an unknown model outcome."""
    from ouroboros.tool_policy import initial_tool_schemas

    events = _record_events(monkeypatch)
    mode, padding = ("max", "") if shape == "bound" else ("nano", " " + "p" * 1_000_000)
    env, memory, task, _observation, registry = _start_wake(tmp_path, monkeypatch, padding=padding)
    messages, _cap = _first_build(env, memory, task, registry, monkeypatch, mode)
    plan = registry._ctx.context_fit_plan
    ctx = _RoundModelCallContext(
        llm=None, messages=messages, tools=registry, context_fit_plan=plan, active_model=plan.model,
        tool_schemas=initial_tool_schemas(registry, context_mode=mode), active_effort="medium", max_retries=1,
        drive_logs=env.drive_root / "logs", task_id=task["id"], round_idx=1, event_queue=None, accumulated_usage={},
        task_type="task", active_use_local=False, active_context_mode=plan.initial_mode, drive_root=env.drive_root)
    projection = messages[1]["content"]
    if mode == "nano":
        assert projection.startswith("[Exact task input source]")
    else:
        assert projection == task["metadata"]["wake_observation"]["projection_text"]
    assert _project_wake_input(ctx) is False and messages[1]["content"] == projection and events == []
    ctx.context_fit_plan = replace(plan, window_tokens=3_000_000, window_record=None)
    if shape == "last-rescue-after-unknown":
        from ouroboros import loop_llm_call
        from ouroboros.loop_round_limits import start_unread
        from ouroboros.loop_transport import append_unknown_recovery_input

        monkeypatch.setattr(loop_llm_call, "append_jsonl", lambda *_a, **_kw: True)
        monkeypatch.setattr(loop_llm_call, "emit_log_event", lambda *_a, **_kw: None)
        error = RuntimeError("synthetic disconnect after dispatch")
        error.physical_attempt_capture = SimpleNamespace(
            attempt_id="first-attempt", state="unresolved", provider_status_code=None)
        usage = ctx.accumulated_usage
        assert loop_llm_call._record_llm_call_error(error, loop_llm_call._LlmErrorContext(
            task_id=ctx.task_id, task_type="task", execution_id="wake-exec", round_id="wake-round-1",
            llm_call_id="wake-send-1", round_idx=1, attempt=0, model=ctx.active_model, request_ref=None,
            drive_logs=ctx.drive_logs, event_queue=None, accumulated_usage=usage))
        assert usage["_last_llm_retry_same_request"] is False and start_unread(registry._ctx, usage)
        previous = usage["_pending_transport_outcome"]
        assert previous["physical_attempt_id"] == "first-attempt" and not previous["attempt_end_known"]
        assert not _project_wake_input(ctx) and messages[1]["content"] == projection
        assert append_unknown_recovery_input(messages, usage, previous, lead="Upstream is reachable again.",
                                             continuation="new_physical_attempt")
        del usage["_pending_transport_outcome"]  # the connectivity recovery hands off this fact before re-entry
        before = deepcopy(messages)
        assert not _project_wake_input(ctx) and messages == before and events == []
        return
    assert _project_wake_input(ctx) is True and messages[1]["content"] == task["text"]
    assert [event["checkpoint_kind"] for event in events] == ["wake_input_inline"]
