"""Overflow recovery in a rendered Nano, the reprepare rebinding of one call (A8/A9), and the road out of a Nano my human
did not choose: which route may run a work there, when it goes on in Low, and that no work ends for it.

Shares the serial Main fit fixtures of ``tests.test_loop_compaction`` and the whole loop of ``tests.test_max_return``.
"""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from tests import test_max_return as loop_world
from tests.test_loop_compaction import _candidate_request, _ctx, _failed_capture, _fit, _measure_cycle, _steps_applied

work = loop_world.work  # the whole loop on a task whose own start is real, requested by parameter name


def test_a_nano_overflow_stays_nano_and_the_retry_carries_the_failed_allowance(tmp_path, monkeypatch):
    """A8: an actual overflow never raises Nano (or Low) to a larger Low; the one strict-shrink retry
    sends under the failed attempt's sent allowance as its logical ceiling, so the rule can never
    produce a larger reply for the smaller input."""
    from ouroboros import loop

    context = _ctx(tmp_path, preferred="nano", mode="nano")
    events, ceilings = [], []
    measure = _measure_cycle([_fit(profile="owner_nano", mode="nano")])

    def dispatch(ctx, disposition, *, candidate_predicate=None, max_tokens=None, **_kwargs):
        ceilings.append(max_tokens)
        if len(ceilings) == 1:
            ctx.accumulated_usage["_last_llm_error_kind"] = "context_overflow"
            return None, 0.0
        assert candidate_predicate(_candidate_request(disposition, size=700, reserve=20_000))
        assert candidate_predicate(_candidate_request(disposition, size=700, reserve=8_192))
        assert not candidate_predicate(_candidate_request(disposition, size=700, reserve=20_001))
        return {"role": "assistant", "content": "fits", "tool_calls": []}, 0.0

    monkeypatch.setattr(loop, "_measure_round_main_fit", measure)
    _steps_applied(monkeypatch)
    monkeypatch.setattr(loop, "_dispatch_round_model", dispatch)
    monkeypatch.setattr(loop, "last_physical_attempt_capture",
                        lambda: _failed_capture(profile="owner_nano", mode="nano", reserve=20_000))
    monkeypatch.setattr(loop, "_emit_checkpoint_event", lambda *_a, **kw: events.append(kw or _a[-1]))
    msg, _cost, mode = loop._call_round_model(context)
    assert msg["content"] == "fits" and mode == "nano"
    assert context.messages[0]["content"] == "NANO_SYSTEM"  # never re-projected to Low
    assert ceilings == [None, 20_000]  # the retry's logical ceiling is the failed attempt's sent allowance
    assert not any(event.get("checkpoint_kind") == "context_fit_low_retry" for event in events)


def test_the_retry_ceiling_reaches_the_send_and_the_request_log_names_it(tmp_path, monkeypatch):
    import queue

    from ouroboros import loop_llm_call

    seen, logs = [], tmp_path / "logs"
    logs.mkdir()

    def chat(**kwargs):
        seen.append(kwargs["max_tokens"])
        return {"role": "assistant", "content": "ok"}, {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0}

    llm = SimpleNamespace(chat=chat)
    monkeypatch.setattr(loop_llm_call, "_prepare_main_messages", lambda messages, **_kw: messages)
    recorded = []
    monkeypatch.setattr(loop_llm_call, "persist_observed_call", lambda *_a, **kw: recorded.append(kw) or {})
    loop_llm_call.call_llm_with_retry(llm, [{"role": "user", "content": "go"}], "m", None, "high", 1, logs, "t", 1,
                                      queue.Queue(), {}, max_tokens=20_000)
    loop_llm_call.call_llm_with_retry(llm, [{"role": "user", "content": "go"}], "m", None, "high", 1, logs, "t", 2,
                                      queue.Queue(), {})
    assert seen == [20_000, loop_llm_call.MAIN_LOOP_MAX_TOKENS]
    requests = [kw["payload"] for kw in recorded if kw.get("call_type") == "llm_request"]
    assert [request["max_tokens"] for request in requests] == [20_000, loop_llm_call.MAIN_LOOP_MAX_TOKENS]


def test_a_local_pre_dispatch_refusal_is_compared_with_its_own_candidate_facts(tmp_path, monkeypatch):
    """A8: the local lane refuses before any send, so there is no capture of this round; the retry
    compares with the refused candidate's facts, never with an earlier round's capture."""
    from ouroboros import loop, loop_llm_call, loop_model_call
    from ouroboros.usage_accounting import PhysicalAttemptContext

    context = _ctx(tmp_path, preferred="nano", mode="nano")
    measure = _measure_cycle([_fit(profile="owner_nano", mode="nano")])
    refused = {"model": "same-model", "provider": "local", "max_completion_tokens": 4_096,
               "candidate_measurement_kind": "canonical_json_v1", "candidate_raw_sha256": "refused",
               "candidate_raw_size_bytes": 1_100, "candidate_context_sha256": "refused-context",
               "candidate_context_size_bytes": 1_000, "physical_context": {
                   "profile": "owner_nano", "rendered_mode": "nano", "measurement_basis": "cold_estimate",
                   "route_fp": "route-a", "round_id": "exec:round:1", "target_total_tokens": 85_000,
                   "capacity_total_tokens": 16_384, "context_target_miss": False, "automatic_pass_used": False,
                   "measurement_density": None}}
    stale = _failed_capture(profile="owner_nano", mode="nano")  # an earlier round's capture
    stale = replace(stale, physical_context=replace(stale.physical_context, round_id="exec:round:0"))
    checked = []

    def dispatch(ctx, disposition, *, candidate_predicate=None, max_tokens=None, **_kwargs):
        if candidate_predicate is None:
            ctx.accumulated_usage["_last_llm_error_kind"] = "context_overflow"
            ctx.accumulated_usage[loop_llm_call.REFUSED_CANDIDATE_KEY] = dict(refused)  # what the error recorder stashes
            return None, 0.0
        smaller = _candidate_request(disposition, size=900, reserve=4_096)
        checked.append((candidate_predicate(smaller), candidate_predicate(replace(smaller, provider="local")), max_tokens))
        return {"role": "assistant", "content": "fits", "tool_calls": []}, 0.0

    monkeypatch.setattr(loop, "_measure_round_main_fit", measure)
    _steps_applied(monkeypatch)
    monkeypatch.setattr(loop, "_dispatch_round_model", dispatch)
    monkeypatch.setattr(loop, "last_physical_attempt_capture", lambda: stale)
    monkeypatch.setattr(loop, "_emit_checkpoint_event", lambda *_a, **_kw: None)
    msg, _cost, mode = loop._call_round_model(context)
    assert msg["content"] == "fits" and mode == "nano"
    # The retry is admitted against the refused candidate (same round, local, strictly smaller, <= its allowance);
    # the stale capture's provider/round would have refused it. The key is consumed by the round.
    assert checked == [(False, True, 4_096)]
    assert loop_llm_call.REFUSED_CANDIDATE_KEY not in context.accumulated_usage
    assert loop_model_call._failed_capture_is_comparable(loop_model_call._refused_candidate(refused))
    assert isinstance(loop_model_call._refused_candidate(refused).physical_context, PhysicalAttemptContext)
    assert not loop_model_call._failed_capture_is_comparable(replace(stale, state="released"))


def test_the_error_recorder_stashes_a_refused_candidate_and_the_next_call_clears_it(tmp_path):
    import queue

    from ouroboros import loop_llm_call
    from ouroboros.context_budget import LocalContextTooLargeError

    logs = tmp_path / "logs"
    logs.mkdir()
    usage = {}
    error = LocalContextTooLargeError("the window leaves 100 for the reply, below the floor")
    error.refused_candidate = {"model": "local-model", "provider": "local", "max_completion_tokens": 2_048}
    stop = loop_llm_call._record_llm_call_error(error, loop_llm_call._LlmErrorContext(
        task_id="t", task_type="task", execution_id="e", round_id="e:round:1", llm_call_id="c", round_idx=1, attempt=0,
        model="local-model", request_ref=None, drive_logs=logs, event_queue=queue.Queue(), accumulated_usage=usage))
    assert stop and usage["_last_llm_error_kind"] == "context_overflow"
    assert usage[loop_llm_call.REFUSED_CANDIDATE_KEY] == error.refused_candidate
    plain = LocalContextTooLargeError("compacted chars still above target")
    loop_llm_call._record_llm_call_error(plain, loop_llm_call._LlmErrorContext(
        task_id="t", task_type="task", execution_id="e", round_id="e:round:1", llm_call_id="c2", round_idx=1, attempt=0,
        model="local-model", request_ref=None, drive_logs=logs, event_queue=queue.Queue(), accumulated_usage={}))
    llm = SimpleNamespace(chat=lambda **_kw: ({"role": "assistant", "content": "ok"}, {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0}))
    loop_llm_call.call_llm_with_retry(llm, [{"role": "user", "content": "go"}], "m", None, "high", 1, logs, "t", 2,
                                      queue.Queue(), usage, initial_messages=[{"role": "user", "content": "go"}])
    assert loop_llm_call.REFUSED_CANDIDATE_KEY not in usage  # a last-invocation marker, like the retry wall


def test_a_reprepare_inside_one_call_rebinds_the_context_of_its_later_attempts(tmp_path, monkeypatch):
    """A9: a wait's reprepare measures the new route; the attempts that follow in the same
    ``call_llm_with_retry`` invocation send under that context, not the one bound at entry."""
    import queue

    from ouroboros import loop_llm_call
    from ouroboros.usage_accounting import PhysicalAttemptContext, current_physical_attempt_context

    def physical(route):
        return PhysicalAttemptContext(profile="owner_nano", rendered_mode="nano", measurement_basis="cold_estimate",
                                      route_fp=route, round_id="e:round:1", target_total_tokens=85_000,
                                      capacity_total_tokens=128_000, context_target_miss=False, automatic_pass_used=False)

    entry, rebound, bound, logs = physical("route-a"), physical("route-b"), [], tmp_path / "logs"
    logs.mkdir()

    def chat(**kwargs):
        bound.append((current_physical_attempt_context().route_fp, kwargs["max_tokens"]))
        if len(bound) == 1:
            if rebind:  # what _reprepare_waiting_main leaves for the invocation
                loop_llm_call.note_main_reprepare(usage, rebound, {**kwargs, "max_tokens": 8_192})
            error = RuntimeError("server error 502")
            error.status_code = 502
            raise error
        return {"role": "assistant", "content": "ok"}, {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0}

    monkeypatch.setattr(loop_llm_call, "_prepare_main_messages", lambda messages, **_kw: messages)
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_kw: True)
    for rebind in (True, False):
        bound.clear()
        usage = {}
        msg, _cost = loop_llm_call.call_llm_with_retry(
            SimpleNamespace(chat=chat), [{"role": "user", "content": "go"}], "m", None, "high", 2, logs, "t", 1,
            queue.Queue(), usage, physical_context=entry, max_tokens=4_096)
        assert msg["content"] == "ok"
        assert bound == [("route-a", 4_096), ("route-b", 8_192) if rebind else ("route-a", 4_096)]
        assert loop_llm_call.REBOUND_SEND_KEY not in usage


# --- the road out of a Nano my human did not choose (owner, 23.12.2026) --------------------------------------------

STORY = "Story. "  # the fixture's one page of my story, said over and over: its words stand only where it is shown whole


def _on_window(tmp_path, monkeypatch, plan, rows, window, mode, name, **kwargs):
    """``rows`` rebound in place on another model of ``window`` tokens, a total that holds the reply too."""
    from tests._context_fit_fixtures import _rebind

    return _rebind(monkeypatch, tmp_path / name, plan, rows, window=window, holds_reply=True, start_mode=mode, **kwargs)[:2]


def _started(tmp_path, monkeypatch, preferred="max", words=60_000):
    from tests._context_fit_fixtures import _built

    _core, plan_on = _built(tmp_path / "w", monkeypatch, ratio=1.0, page_chars=120_000)
    start = plan_on(1_000_000, preferred=preferred)
    return start, [*start.messages_for(start.initial_mode), {"role": "user", "content": "word " * words}]


@pytest.mark.parametrize("preferred", ["max", "low"])
def test_a_work_leaves_a_windows_nano_in_a_real_low_view_on_the_first_route_that_holds_its_low_start(
        tmp_path, monkeypatch, preferred):
    """A fallback of 80,000 tokens cannot hold Low and runs the work in Nano, as before, and is not asked twice. The next
    route holds a Low start of it: the work goes on there in a Low view drawn as a start draws one, with its own note and
    fact and my memory whole again where it fits, never Nano's text under another name. A Nano my human chose stays."""
    from ouroboros.window_learning import low_unasked

    start, rows = _started(tmp_path, monkeypatch, preferred)
    narrow, mode = _on_window(tmp_path, monkeypatch, start, rows, 80_000, start.initial_mode, "narrow")
    assert (mode, narrow.low_start) == ("nano", False) and not low_unasked(narrow, {}, rows)
    assert "this task runs in Nano" in json.dumps(rows[0]) and STORY * 3 not in json.dumps(rows)
    wide, mode = _on_window(tmp_path, monkeypatch, narrow, rows, 1_000_000, "nano", "wide")
    fact = wide.projection("low").memory_facts["floor"]
    assert (mode, wide.initial_mode, wide.low_start, fact["mode"]) == ("low", "low", True, "low")
    assert "Nano" not in json.dumps(rows[0]) and STORY * 3 in json.dumps(rows) and not fact["steps"]
    assert ("Low for this window; my human's mode is Max." in json.dumps(rows[0])) is (preferred == "max")
    chosen = replace(narrow, preferred_mode="nano")
    assert _on_window(tmp_path, monkeypatch, chosen, rows, 1_000_000, "nano", "chosen")[1] == "nano"


@pytest.mark.parametrize("ran", ["nano", "low", "max"])
def test_a_window_nobody_could_read_keeps_a_work_in_the_form_it_ran_in(tmp_path, monkeypatch, ran):
    """A private server that is not up yet after a restart, a catalogue that is out for a while: such a window decides nothing,
    in either direction, on the same model or on another. A Nano is asked about again once the window is read."""
    from tests._context_fit_fixtures import _rebind
    from ouroboros.window_learning import low_unasked

    shown, rows = _started(tmp_path, monkeypatch, preferred="max" if ran == "nano" else ran)
    if ran == "nano":
        shown, mode = _on_window(tmp_path, monkeypatch, shown, rows, 80_000, "max", "narrow")
        assert mode == "nano"
    after, mode, _event = _rebind(monkeypatch, tmp_path / "unread", shown, rows, window=0, status="failed", start_mode=ran)
    assert mode == ran
    assert ran != "nano" or [low_unasked(after, {}, rows), low_unasked(after, {}, rows, lambda: True)] == [False, True]


def _edge(plan):
    """``(holds, window)``: whether a window of so many tokens holds a Low start of ``plan``'s work at a count, and the
    smallest that does at a count of one, by the token."""
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.window_learning import holds_low_start

    def holds(window, plan=plan, ratio=1.0):
        limit = WindowLimit(window, "total", "local_health", "2026-12-23T00:00:00+00:00")
        return holds_low_start(plan, WindowRecord("r", total=limit, reserve=65_536, declared=(limit,)), window, ratio=ratio,
                               output_reserve=65_536, tool_schemas=[])

    less, edge = 80_000, 1_000_000
    while edge - less > 1:
        less, edge = (less, middle) if holds(middle := (less + edge) // 2) else (middle, edge)
    return holds, edge


def test_one_eighth_beside_a_low_start_decides_both_ways_to_the_token_and_never_by_the_transcript(tmp_path, monkeypatch):
    """One question and one room for every focus, here for a root whose own start is promised two eighths. The smallest
    window that holds my shortest Low start beside the whole reply reserve and one eighth keeps a running work in Low,
    however long it grew, and takes one out of Nano; one token less and both are Nano, though Low itself would still go in.
    So a root an older body left in Nano where Low leaves its work less than two eighths is back in Low, as every new root
    starts there."""
    import math

    from ouroboros.context_budget import RECLAIM_LOW_WATER_DIVISOR
    from tests._context_fit_fixtures import _built

    _core, plan_on = _built(tmp_path / "w", monkeypatch, ratio=1.0, page_chars=120_000)
    start = plan_on(1_000_000)
    rows = [*start.messages_for(start.initial_mode), {"role": "user", "content": "word " * 400_000}]
    narrow, mode = _on_window(tmp_path, monkeypatch, start, list(rows[:2]), 80_000, "max", "narrow")
    assert mode == "nano" and narrow.core.memory_view.spec.work_room_levels == 2

    def bare(window, eighths):  # the start alone beside so many eighths of its window
        return narrow.reproject_for_route(
            window_tokens=window - eighths * math.ceil(window / RECLAIM_LOW_WATER_DIVISOR), known_window=True, ratio=1.0,
            output_reserve=65_536, tool_schemas=[], start_mode="low", current_messages=rows[:2]).initial_mode

    holds, edge = _edge(narrow)
    assert _edge(start)[1] == edge  # the question of a start: nothing the work's present form left out answers it
    between = edge + edge // 12
    assert (bare(edge - 1, 0), bare(edge, 1), bare(between, 2), plan_on(between).initial_mode) == ("low", "low", "nano", "low")
    for window, form in ((edge - 1, "nano"), (edge, "low"), (between, "low")):
        assert _on_window(tmp_path, monkeypatch, start, list(rows), window, "max", f"stays-{window}")[1] == form, window
        assert _on_window(tmp_path, monkeypatch, narrow, list(rows[:2]), window, "nano", f"back-{window}")[1] == form, window
    long = replace(narrow, low_projection=replace(narrow.low_projection, continuation_messages_json=json.dumps(
        [{"role": "user", "content": "word " * 2_000_000}])))
    assert (holds(edge, long), holds(edge - 1, long)) == (True, False)


def test_a_count_that_moves_by_a_hair_at_the_edge_turns_no_work_back_and_forth(tmp_path, monkeypatch):
    """A window that holds my Low start and its eighth at one count and no longer at one 2 % heavier. A wall a shorter memory
    answers leaves no no behind: asked at the heavier count the work stays in Low, and its next wall asks again, at the
    count its answers have proved by then. A yes stands while the route acts: past its length, at the heavier count again,
    the work is still in Low. A no that did throw it down is taken back at the first count that proves more room. So at the
    very worst a work makes one detour through Nano on a route, and ends in Low."""
    from ouroboros import context_fit

    start, _rows = _started(tmp_path, monkeypatch)
    first = start.messages_for(start.initial_mode)
    holds, edge = _edge(_on_window(tmp_path, monkeypatch, start, list(first), 80_000, "max", "narrow")[0])
    window, heavy, asked, ask = edge + 250, 1.02, [], context_fit.holds_low_start
    assert holds(window) and not holds(window, ratio=heavy)
    monkeypatch.setattr(context_fit, "holds_low_start", lambda *a, **kw: asked.append(ask(*a, **kw)) or asked[-1])
    works = [*first, {"role": "user", "content": "word " * 2_000}]
    outlived, mode = _on_window(tmp_path, monkeypatch, start, works, window, "low", "outlived", ratio=heavy)
    assert (mode, asked, outlived.low_start, outlived.low_room) == ("low", [False], None, None)

    def wall(plan, ratio):  # as a round's memory pass asks it, of a transcript no memory can make room for
        return plan.reproject_for_route(
            window_tokens=window, known_window=True, admitted=True, ratio=ratio, output_reserve=65_536, tool_schemas=[],
            start_mode="low", current_messages=[*works, {"role": "user", "content": "word " * 40_000}], refused_tokens=1, telling_floor=True)

    held = wall(outlived, 1.0)
    assert (held.initial_mode, held.low_start, wall(held, heavy).initial_mode, asked) == ("low", True, "low", [False, True])
    fallen = wall(outlived, heavy)
    assert (fallen.initial_mode, fallen.low_start) == ("nano", False) and fallen.low_room
    back, mode = _on_window(tmp_path, monkeypatch, fallen, list(works), window, "nano", "back")
    assert (mode, back.low_start, back.low_room) == ("low", True, None)


def test_a_work_only_its_length_took_to_nano_comes_back_when_that_length_fits(tmp_path, monkeypatch):
    """A route that holds a Low start keeps a work too long for it in Low: its own rows are what yields. Only a round's last step
    stands it in Nano for its length, and then a return waits for that length: the same transcript or a longer one is not
    asked about, a shorter one that still leaves no start's room stays with its new length on record, and one that does goes
    on in Low. The work never loses the one form it is answered in."""
    from ouroboros.loop_model_call import _rebind_context_fit_plan
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.window_learning import NANO_STEP_KEY, low_unasked, only_long, step_route

    start, rows = _started(tmp_path, monkeypatch, words=200_000)  # 250,000 tokens of words nothing may take away
    kept, mode = _on_window(tmp_path, monkeypatch, start, long := list(rows), 300_000, "max", "kept")
    assert (mode, kept.low_start) == ("low", True)
    floor = kept.projection("low").memory_facts["floor"]  # a real Low, told as one, not my human's Max under its name
    assert (kept.initial_mode, floor["mode"], floor["mode_switch"]["to"]) == ("low", "low", "low")
    assert "Low for this window; my human's mode is Max." in json.dumps(long[0])
    registry = ToolRegistry(repo_dir=tmp_path / "last", drive_root=tmp_path / "last")

    def again(plan, transcript, mode, **kwargs):  # the same route once more
        return _rebind_context_fit_plan(plan, registry, transcript, model="m2", use_local=False, start_mode=mode,
                                        tool_schemas=[], **kwargs)

    registry._ctx._accumulated_usage = {NANO_STEP_KEY: step_route(kept)}
    alone, mode = again(start, rows, "max")
    assert (mode, alone.low_start) == ("nano", True)
    registry._ctx._accumulated_usage = {}
    assert not low_unasked(alone, {}, rows) and not low_unasked(alone, {}, [*rows, {"role": "user", "content": "more"}])
    assert only_long(alone, kept) and not only_long(alone, replace(kept, route_fp="the same model on another account"))
    shorter = [rows[0], {"role": "user", "content": "word " * 170_000}]
    assert low_unasked(alone, {}, shorter)
    stays, mode = again(alone, shorter, "nano")
    assert (mode, stays.low_start) == ("nano", True) and stays.low_room > alone.low_room and not low_unasked(stays, {}, shorter)
    short = [shorter[0], {"role": "user", "content": "word " * 40_000}]
    assert low_unasked(stays, {}, short)
    back, mode = again(stays, short, "nano")
    assert (mode, back.low_start, back.low_room) == ("low", True, None) and back.projection("low").memory_facts["floor"]["mode"] == "low"


@pytest.mark.parametrize("yields", [True, False], ids=["they-have-a-first-sentence", "nothing-in-them-may-yield"])
def test_a_wake_on_a_grown_memory_is_judged_by_the_shortest_forms_its_tellings_have(monkeypatch, yields):
    """The shape of a wake of 23.12.2026, 18:25 MSK: 872,000 tokens at 1.21 a token of mine, a core of 390,000 and 88 texts
    told across rooms, 300,000 together. Where such a text may go to its first sentence the wake starts above Nano, and the
    judge of a route prices it so too: this window holds a Low start of it. Where nothing in them may yield (the same
    weight, each a single sentence, as they stood when no window could shorten them) the wake starts in Nano for its
    memory, the judge says the same, and the wake is not asked again while its route has no more room than then."""
    from ouroboros import context_fit as cf
    from ouroboros.memory_view_job import canonical_view
    from ouroboros.utils import utc_now_iso
    from ouroboros.window_learning import holds_low_start, low_unasked
    from tests import _memory_view_synthetic as syn

    monkeypatch.setattr(cf, "_route_calibration_ratio", lambda *_a, **_kw: 1.21)
    body = "one settled matter of many rooms told in its own words " * 248
    story = [{"kind": "telling", "id": f"telling-{n:03d}", "room_id": "1", "label": "My telling across rooms", "scope": "across",
              "period": f"p{n}", "text": f"Matter {n} is settled{'. ' if yields else ', '}{body.strip()}.", "status": "", "stamp": "",
              "fixes": [], "quotes": [], "holds": {"rows": 9, "notes": 0, "rooms": 2, "records": 1}, "lead_rule": 1,
              "floor_order": [1_000 + n, 100 + n]} for n in range(88)]
    core = cf.ContextCore("Core " * 312_000, "BIBLE", "", "", "Identity", "Facts", '"Assignment"',
                          memory_view=canonical_view(syn.snapshot(role="consciousness", story=story)))
    evidence = SimpleNamespace(route_fp="codex", status="confirmed", stale=False, window_tokens=872_000, source="local_health",
                               ts=utc_now_iso())
    plan = cf.build_context_fit_plan(None, core, {"id": "wake", "type": "consciousness", "chat_id": 1, "model": "m"}, preferred_mode="max",
                                     tool_schemas=[], reasoning_effort="none",
                                     route_resolver=lambda *_a, **_kw: ({"model": "m", "provider": "p"}, evidence))
    assert core.memory_view.spec.work_room_levels == 1 and plan.start[0] == plan.initial_mode
    assert (plan.initial_mode != "nano", holds_low_start(plan, plan.window_record, 872_000, ratio=1.21, output_reserve=65_536,
                                                         tool_schemas=[])) == (yields, yields)
    if not yields:
        assert plan.start == ("nano", "memory") and not low_unasked(plan, {}, plan.messages_for("nano"))


# The same promises in the real loop, tool boundary and materializer (``tests.test_max_return.work``).

READ = 220_000  # characters of one reading: with its line numbers about 65,000 tokens
WORDS = "Use last week's numbers for the west region"


@pytest.fixture
def long_work(work, monkeypatch, tmp_path):
    """``begin(window)`` starts the task on a primary of ``window`` tokens that hold the reply too, nothing read yet, in the
    mode its start chose or in ``mode``, as a work restored in it; ``readings(n)`` are ``n`` turns that each read one more
    file, a range each (a read I chose) unless ``chosen=False``; ``live(turn, *replies)`` runs the loop on a provider that
    answers with ``replies`` in order, asking ``turn(size, kwargs)`` first about every request: it may refuse one, which
    spends no reply. The work has lived when every reply was given. ``lines`` are the host's lines to my human."""
    from ouroboros import capability_evidence as ce, config, context, context_fit
    from ouroboros.context_measurement import estimate_context_prompt_tokens
    from supervisor import terminal_delivery

    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "40")
    # The work's window store is its own: the one store at the host data dir (``canonical_evidence_root``) belongs to
    # no work, and every test of a process shares it. A refusal's window observation (``context_window.record_refusal``)
    # written under this route's scope would reach the next work on the route as a window already learned from a refusal
    # (#6684): the case below passed only after its sibling, whose numberless refusal left that observation behind.
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path / "evidence")
    routed, work.lines = context._context_fit_route, []
    monkeypatch.setattr(terminal_delivery, "enqueue_terminal_delivery_outcome",
                        lambda _root, event, event_queue=None: work.lines.append(event["text"]) or "queued")

    def begin(window, preferred="max", fallbacks=(), words=0, provider="openrouter", mode=None):
        monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", preferred)
        monkeypatch.setitem(loop_world.WINDOWS, "primary", window)
        monkeypatch.setattr(config, "fallback_candidate_targets",
                            lambda **_kw: [SimpleNamespace(model_id=name) for name in fallbacks])
        monkeypatch.setattr(context, "_context_fit_route", lambda task, **kw: (
            {**(answer := routed(task, **kw))[0], "provider": provider}, answer[1]))
        plan = context_fit.build_context_fit_plan(
            None, work.plan_on("primary", preferred).core, {"id": loop_world.TASK, "chat_id": 1}, preferred_mode=preferred,
            tool_schemas=[], reasoning_effort="medium", route_resolver=lambda *_a, **_kw: context._context_fit_route({"model": "primary"}))
        work.plan = work.ctx.context_fit_plan = replace(plan, initial_mode=mode or plan.initial_mode)
        work.messages = [*work.plan.messages_for(work.plan.initial_mode),
                         *([{"role": "user", "content": "word " * words}] if words else [])]
        return work

    def readings(count, chosen=True, size=READ):
        for n in range(count):
            line = f"part {n}: one ordinary measured line of a long module\n"
            (work.ctx.repo_dir / f"part{n}.txt").write_text(line * (size // len(line)), encoding="utf-8")
        scope = {"start_line": 1, "max_lines": 9_000} if chosen else {}
        return [loop_world.call("read_file", {"path": f"part{n}.txt", **scope}, f"read-{n}") for n in range(count)]

    def live(turn, *replies):
        left = list(replies)

        def answer(kwargs):
            turn(estimate_context_prompt_tokens(kwargs["messages"], kwargs["tools"], provider="openrouter",
                                                reasoning_effort="medium"), kwargs)
            return left.pop(0)

        sent = work.sends(*[answer] * 40)
        assert not left, f"the work ended with {len(left)} replies never asked for"
        return sent

    work.begin, work.readings, work.live = begin, readings, live
    return work


def _refuse(status, code, message):
    """An HTTP refusal as a Chat provider sends it, no Retry-After beside it."""
    raise httpx.HTTPStatusError(message, request=httpx.Request("POST", "https://fixture.invalid"),
                                response=httpx.Response(status, json={"error": {"code": code, "message": message}}))


def _too_long():
    _refuse(400, "context_length_exceeded", "Your input exceeds the context window of this model.")


def _no_money():
    error = RuntimeError("Payment required: this key has no credit left.")
    error.status_code, error.task_resource_wait_reason = 402, "api_key_billing"
    raise error


def _cut_off(error, state):
    """The network's own failure: the request never left (``released``), or its answer was lost (``unresolved``)."""
    error.attempt_state = state
    raise error


class _Asked(list):
    """The models a card asked my human about; ``switch`` is the one they choose there instead (none: Retry), on the account
    ``account``; ``chosen`` are choices they made on earlier cards."""
    switch, account, chosen = "", "", {}


@pytest.fixture
def cards(long_work, monkeypatch):
    """The task's real wait context around the loop. Every card it would show my human is answered at once (``_Asked``)."""
    from ouroboros import loop, model_wait, owner_pause
    from ouroboros.model_slots import apply_wait_rebind

    for name in ("wait_member_fence", "_control_projection", "member_fence"):
        monkeypatch.setattr(owner_pause, name, lambda *_args, **_kw: {})
    run, ctx, asked = loop.run_llm_loop, long_work.ctx, _Asked()

    def waiting(**kwargs):
        inner, ctx.task_lifecycle_bound = kwargs["llm"], False

        class Waitable:
            def default_model(self):
                return inner.default_model()

            @model_wait.model_waitable
            def chat(self, **request):
                request.pop("model_poll_control", None)
                return inner.chat(**request)

        with model_wait.task_model_wait_scope(task={"id": loop_world.TASK, "type": "task", "chat_id": 1}, drive_root=ctx.drive_root,
                                              event_queue=long_work.events, worker_slot_held=False) as context:
            context.control_reason, context.pre_dispatch_pause = (lambda **_kw: None), (lambda: None)
            context.overrides.update(asked.chosen)

            def answered(_llm, _error, request, *_args, **_kw):
                asked.append(request["model"])
                if not asked.switch:
                    return request
                context.overrides[request["model_role"]] = {"model": asked.switch, "use_local": False, "model_account_override": asked.account}
                return apply_wait_rebind(request, (asked.switch, False, asked.account), explicit=True)

            context.wait = answered
            ctx.model_wait_context = context
            return run(**{**kwargs, "llm": Waitable()})

    monkeypatch.setattr(loop, "run_llm_loop", waiting)
    return asked


@pytest.fixture
def no_sleep(monkeypatch):
    """The pauses between a call's attempts and a round's own wait pass at once, and the provider is there again after them."""
    from ouroboros import loop_llm_call, loop_transport

    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_kw: True)
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda *_a, **_kw: False)
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_kw: {"kind": "upstream_http", "status_code": 200})


@pytest.mark.parametrize("preferred", ["max", "low"])
def test_a_work_found_in_nano_is_in_low_at_its_very_next_request_and_can_ask_for_max_there(long_work, preferred):
    """A work an earlier body left in Nano on a wide window, as an update finds it: nobody has asked yet whether this route
    holds a Low start of it, so the first request does, and goes out in Low. My human reads no line, for it stands in
    Nano no more. From a Low the window took of their Max, I can ask for that Max again, and get it where it holds."""
    work = long_work.begin(1_000_000, preferred=preferred, mode="nano")
    sent = work.live(lambda *_a: None, loop_world._view("ask", view_address=[loop_world.MAX_RETURN]), loop_world.DONE)
    assert [row.mode for row in sent] == ["low", "max" if preferred == "max" else "low"] and work.lines == []
    assert "this task runs in Nano" not in json.dumps(sent[0].rows)
    if preferred == "low":
        assert "my human's mode is Low" in loop_world._result(sent[1].rows, "ask")


@pytest.mark.parametrize("reads,provider", [("chosen", "answers"), ("chosen", "refuses"), ("unasked", "refuses")])
def test_a_long_work_lives_past_the_wall_of_its_window_in_low(long_work, reads, provider):
    """300,000 tokens that hold the reply too, 65,000 more a round (an unasked page 37,000). Unasked bodies I have read
    yield on this host's own estimate and nothing goes past it. A body I chose never does (owner 2A): with nothing else
    left the request goes to the provider once as it is. An answer proves the number wrong, and every reading stays whole;
    a refusal is the fact 2A asks for, one a wall, and only then do shown readings go to their addresses. The work never
    stands in Nano and never ends (on 23.12.2026 such a work fell to Nano at the wall and ended three rounds later)."""
    past, whole, count = [], [], 5 if reads == "chosen" else 8

    def turn(size, kwargs):
        text = json.dumps(kwargs["messages"][1:], ensure_ascii=False)
        whole.append([n for n in range(count) if text.count(f"part {n}: one ordinary measured line") > 1_000])
        if size > 245_000:  # clear of the host's own line, 234,464, and of what the two estimates differ by
            past.append(len(whole))
            if provider == "refuses":
                _too_long()

    work = long_work.begin(300_000)
    sent = work.live(turn, *work.readings(count, chosen=reads == "chosen"), loop_world.DONE)
    assert "nano" not in {row.mode for row in sent} and work.lines == []
    if reads == "unasked":
        assert past == [] and work.refused and len(whole[-1]) < count
    elif provider == "answers":
        assert past and whole[-1] == list(range(count))
    else:
        assert past and all(len(whole[at - 1]) > len(whole[at]) for at in past)  # the very next request is the smaller one
        assert [len(row) for row in whole[:past[0]]] == list(range(past[0]))  # and none had gone before the first refusal


def _whole(row, count):
    """Which of the first ``count`` readings a request carries whole."""
    return [n for n in range(count) if row.text.count(f"part {n}: one ordinary measured line") > 300]


def test_a_refusal_the_passes_meet_lets_the_reads_i_chose_yield_in_that_very_round(long_work):
    """This host stops a request at the wall, my Map steps to its parts, and the request goes out well inside the estimate;
    the provider refuses it all the same. Nothing else is left to give, and nobody need be asked: that refusal is the fact
    the reads I chose wait for (owner 2A). The shown one goes to its address, the one that just came stays whole, and the
    work goes on in Low in that very round (before, such a round was over: Nano for a work in Low, the end for one in Nano)."""
    refused = []

    def turn(_size, _kwargs):
        if work.refused and _whole(work.sent[-1], 2) == [0, 1]:
            refused.append(len(work.sent))
            _too_long()

    work = long_work.begin(210_000)
    sent = work.live(turn, *work.readings(3, size=102_000), loop_world.DONE)
    assert "nano" not in {row.mode for row in sent} and work.lines == []
    assert refused and _whole(sent[refused[-1]], 2) == [1]


def test_a_provider_that_has_refused_the_size_is_asked_once_for_each_smaller_request(long_work, monkeypatch):
    """This host stops a request at the wall, so the first cut one is the first the provider sees in that round, and gets the
    ordinary attempts of a call. The provider refuses that one by its size. After its own word each smaller request goes out
    once, as after a refusal that opened the round."""
    from ouroboros import loop

    asked, refused, dispatch = [], [], loop._dispatch_round_model
    monkeypatch.setattr(loop, "_dispatch_round_model", lambda ctx, fit, **kw: asked.append(
        (ctx.round_idx, len(work.sent), kw.get("attempt_cap"))) or dispatch(ctx, fit, **kw))

    def turn(_size, _kwargs):
        if work.refused and not refused:
            refused.append(len(work.sent))
            _too_long()

    work = long_work.begin(300_000)
    work.live(turn, *work.readings(6, chosen=False, size=150_000), loop_world.DONE)
    [wall] = {number for number, sent, _cap in asked if sent == refused[0]}
    assert [cap for number, _sent, cap in asked if number == wall] == [None, None, 1]


@pytest.mark.parametrize("again", [False, True], ids=["once", "and-the-smaller-request-too"])
def test_a_round_goes_by_the_providers_word_once_it_was_asked_and_until_nothing_i_chose_can_yield(long_work, again):
    """200,000 tokens, 87,500 of them my human's words. This host stops at 134,464; this provider takes all that leaves the
    least reply, 191,808, so every reading of 24,000 goes out past the estimate, asked once a round. Then one is refused. The
    passes make the room this very provider was seen to take, and the smaller request goes out past the estimate too: judged
    by the estimate again it never would, and the work would leave Low for its length. Where the provider counts that one too
    long as well, the passes open once more, on the newer refusal, while a reading can still yield: it pays before my human's
    words, which stand whole in every request."""
    from ouroboros.context_measurement import estimate_context_prompt_tokens

    sizes, limits = [], [200_000 - 8_192]

    def turn(size, _kwargs):
        sizes.append(size)
        if size > limits[-1]:
            limits.append(130_000 if again and len(limits) == 1 else 200_000 - 8_192)
            _too_long()

    work = long_work.begin(200_000, words=70_000)
    work.tokens = lambda kwargs: estimate_context_prompt_tokens(kwargs["messages"], kwargs["tools"], provider="openrouter",
                                                                reasoning_effort="medium")
    sent = work.live(turn, *work.readings(4, size=80_000), loop_world.DONE)
    assert {row.mode for row in sent} == {"low"} and work.lines == [] and len(limits) == (3 if again else 2)
    assert all("word " * 70_000 in row.text for row in sent)
    first = next(n for n, size in enumerate(sizes) if size > 200_000 - 8_192)
    assert _whole(sent[first], 3) == [0, 1, 2] and _whole(sent[first + 1], 3)[-1:] == [2]  # the reading that just came goes last
    assert 134_464 < sizes[first + 1] < sizes[first]  # past this host's line, inside what this provider took before


@pytest.mark.parametrize("stated", [False, True], ids=["without-a-number", "one-token-under-each-request"])
def test_a_provider_that_refuses_everything_gets_a_request_a_reading_at_most_and_none_is_left_whole(long_work, stated):
    """What bounds a round: the reads open only on a refusal nobody answered yet, and once the round's own passes have
    spent what they may shed, each retry is smaller by one of them at least. Without a number the shown ones go at once
    and then the one that just came. A provider that names a limit one token under each request also pays the passes'
    own smaller requests — the host's rows, then the books — each still carrying every reading, before the reads open
    one by one; a real provider answers the first of those, the request already under the limit it stated. Then nothing
    can yield any more, nothing more goes out, and the round ends with its refusal. Each case answers its provider from
    an empty window store of its own (#6684): a sibling's refusal window must not reach this one."""
    from ouroboros.context_measurement import estimate_context_prompt_tokens

    refused, answered = [], []

    def turn(size, _kwargs):
        if len(answered) < 5:
            return answered.append(size)
        refused.append(_whole(work.sent[-1], 5))
        _refuse(400, "invalid_request_error", f"prompt is too long: {size} tokens > {size - 1} maximum") if stated else _too_long()

    work = long_work.begin(80_000, preferred="nano")
    work.tokens = lambda kwargs: estimate_context_prompt_tokens(kwargs["messages"], kwargs["tools"], provider="openrouter",
                                                                reasoning_effort="medium")
    with pytest.raises(AssertionError, match="the work ended with 1 replies"):
        work.live(turn, *work.readings(5, size=17_000), loop_world.DONE)
    assert refused[0] == [0, 1, 2, 3, 4] and refused[-1] == [] and len(refused) <= 5 + 3
    assert stated or refused[-2] == [4]


def _counts_more(monkeypatch, model, times):
    """``model`` counts my text ``times`` as many tokens, and this host knows it."""
    from ouroboros import capability_evidence as ce, context_fit

    dense = lambda name: times if name == model else 1.0
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda _root, _fp, name, _size, **_kw: dense(name))
    monkeypatch.setattr(ce, "resolve_main_token_density", lambda _root, _fp, name, *_a, **_kw: (dense(name), "fresh_model_usage"))


@pytest.mark.parametrize("first,window,count", [(1_000_000, 300_000, 5), (300_000, 250_000, 8), (1_000_000, 1_000_000, 21)],
                         ids=["in-small", "after-its-first-model-made-room", "750k-to-a-window-of-1m"])
def test_a_work_a_fallback_took_over_in_nano_makes_its_room_and_is_in_low_with_the_next_request(long_work, monkeypatch, first, window, count):
    """A Codex work that has to go to Claude: the account of its model is refused, and the only fallback counts my text 1.4 times.
    For this one request the length decides, so it is answered in Nano, with every page I have read still whole. From the
    next one on it is the model the work runs on: my oldest pages go to their addresses, the work stands in Low, and my
    human reads no line about a Nano that lasted one request."""
    _counts_more(monkeypatch, "small", 1.4)
    monkeypatch.setitem(loop_world.WINDOWS, "small", window)
    whole, later = [], first < 1_000_000
    work = long_work.begin(first, fallbacks=("small",))

    def turn(_size, kwargs):
        whole.append(_whole(work.sent[-1], count))
        if kwargs["model"] == "primary" and (work.refused if later else len(work.sent) > count):
            _refuse(401, "invalid_api_key", "This account may not use the model.")

    look = [loop_world.call("list_files", {"path": "."}, f"list-{n}") for n in range(2)]
    sent = work.live(turn, *work.readings(count, chosen=False), *look, loop_world.DONE)
    at = [row.model for row in sent].index("small")
    assert [(row.model, row.mode) for row in sent[at:]] == [("small", "nano")] + [("small", "low")] * (len(sent) - at - 1) and len(sent) > at + 1
    assert whole[at] == whole[at - 1] and 0 < len(whole[at + 1]) < len(whole[at]) and work.lines == []


@pytest.mark.parametrize("wider", [False, True], ids=["the-only-fallback", "a-wider-one-behind-it"])
def test_no_work_ends_because_its_fallback_is_too_small_for_it_in_low(long_work, wider):
    """The primary fails with no Retry-After on a work whose 200,000 tokens of my human's words nothing may take away. The first
    fallback, 300,000 tokens, holds a Low start of this work, not this length: it is asked in Nano at once and answers, as
    before this rule, a wider one behind it or not. The next request tries Low there once, for nothing else can yield, and
    that round's last step stands the work in Nano for its length: from then on nobody asks again, it changes form no more, and
    my human reads one line."""
    tried = []
    work = long_work.begin(1_000_000, fallbacks=("small", "other") if wider else ("small",), words=160_000)

    def turn(size, kwargs):  # every model refuses what its own window cannot hold beside the least reply
        if kwargs["model"] == "primary" and len(work.sent) > 1:
            _refuse(401, "invalid_api_key", "This account may not use the model.")
        tried.append(len(work.refused))
        if size > loop_world.WINDOWS[kwargs["model"]] - 8_192:
            _too_long()

    look = [loop_world.call("list_files", {"path": "."}, f"list-{n}") for n in range(5)]
    sent = work.live(turn, *look, loop_world.DONE)
    assert [(row.model, row.mode) for row in sent if row.model != "primary"] == [("small", "nano")] * 5
    assert [line.partition(" (")[0] for line in work.lines] == [f"Task {loop_world.TASK} runs in Nano, the reduced form, until the window of small"]
    assert "the work itself is too long for that" in work.lines[0]
    assert tried[1] == 0 < tried[2] and set(tried[2:]) == {tried[2]} and {refused.rendered_mode for refused in work.refused} == {"low"}


def test_a_route_that_said_no_is_asked_again_once_its_answers_prove_the_text_lighter(long_work, monkeypatch):
    """I move to a model of 145,000 tokens that is new here, and a cold estimate counts my text at twice its tokens: by that it
    holds no Low start of this work, which goes on there in Nano. Its first answer reports the true count, once: now it has
    more room for a Low start than when it said no, so the next request asks again and goes out in Low, with nobody asking."""
    from ouroboros import capability_evidence as ce, context_fit
    from ouroboros.context_measurement import estimate_context_prompt_tokens

    dense = lambda model: 2.0 if model == "small" else 1.0
    monkeypatch.setitem(loop_world.WINDOWS, "small", 145_000)
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda _root, _fp, model, _size, **_kw: dense(model))
    monkeypatch.setattr(ce, "resolve_main_token_density", lambda _root, _fp, model, *_a, **_kw: (dense(model), "cold_estimate"))
    work = long_work.begin(1_000_000, words=20_000)
    work.tokens = lambda kwargs: estimate_context_prompt_tokens(kwargs["messages"], kwargs["tools"], provider="openrouter")
    look = [loop_world.call("list_files", {"path": "."}, f"list-{n}") for n in range(2)]
    sent = work.live(lambda *_a: None, loop_world._move("small"), *look, loop_world.DONE)
    assert [(row.model, row.mode) for row in sent[1:]] == [("small", "nano"), ("small", "low"), ("small", "low")]
    assert len(work.lines) == 1 and "(145,000 tokens) or a wider one holds it in Low: by the counts so far what it starts with" in work.lines[0]


@pytest.mark.parametrize("primary,spare,words,answers", [
    (300_000, 0, 184_000, "primary"), (300_000, 225_000, 184_000, "primary"), (100_000, 200_000, 88_000, "small"),
    (300_000, 360_000, 240_000, "small")],
    ids=["nobody-else-to-ask", "the-acting-one-goes-first", "a-wider-one-beside-a-narrow-one", "only-the-wider-one-holds-it"])
def test_no_work_ends_at_its_own_wall_where_nothing_can_yield_nor_renew(long_work, monkeypatch, primary, spare, words, answers):
    """My human sends a message into a running work that is too long for Low, beside the reply, on every configured model. No
    pass takes my human's words, a renewal never moves the newest of them and there is no chosen read to ask about, so the
    round would end the work. In that very round its length takes it to Nano instead: on the model it runs on where that
    holds it, else on the first other one that does, the message whole in it, with one line; the next request stays there,
    asked about Low no more, and nothing was sent that a window could not hold."""
    monkeypatch.setitem(loop_world.WINDOWS, "small", spare)
    work = long_work.begin(primary, fallbacks=("small",) if spare else ())

    def turn(size, kwargs):
        if len(work.sent) == 1:
            work.incoming.put({"text": "word " * words, "msg_id": "long"})
        assert size <= loop_world.WINDOWS[kwargs["model"]] - 8_192

    look = [loop_world.call("list_files", {"path": "."}, f"list-{n}") for n in range(2)]
    sent = work.live(turn, *look, loop_world.DONE)
    assert [(row.model, row.mode) for row in sent[1:]] == [(answers, "nano")] * 2 and "word " * words in sent[1].text
    assert "the work itself is too long for that" in work.lines[-1] and f"the window of {answers} " in work.lines[-1]
    assert sum("runs in Nano" in line for line in work.lines) == (2 if primary == 100_000 else 1)  # that one stood in its window's Nano before


@pytest.mark.parametrize("spare", [False, True], ids=["alone", "beside-one-spare"])
def test_no_row_of_the_host_calls_the_acting_model_in_nano_a_fallback(long_work, monkeypatch, spare):
    """The model the work runs on is asked again, in Nano, as in any request of the round, and before any fallback. My human
    reads no row about one."""
    from ouroboros import loop

    said, run = [], loop.run_llm_loop
    monkeypatch.setattr(loop, "run_llm_loop", lambda **kw: run(**{**kw, "emit_progress": lambda text="", **_meta: said.append(text)}))
    work = long_work.begin(300_000, words=184_000, fallbacks=("small",) if spare else ())
    sent = work.live(lambda size, _kwargs: size <= 300_000 - 8_192 or _too_long(), loop_world.DONE)
    assert [(row.model, row.mode) for row in sent] == [("primary", "nano")]
    assert [text for text in said if text.startswith("⚡")] == []


@pytest.mark.parametrize("spare", ["a-wide-one-paid-by-use", "a-server-that-may-cut-in-silence"])
def test_no_other_model_is_asked_while_my_own_one_holds_the_work(long_work, monkeypatch, spare):
    """My human's long message fills the window of the model they chose for me: it holds the work in Nano, not in Low. A wide model
    they pay by use would take it as it is, and keep it to its end at their cost; a small private server whose window nobody
    could read would answer on a history it cut. Neither is asked: the work stays where it was put, both here and on every
    later request."""
    from ouroboros import context

    work, routed = long_work.begin(300_000, fallbacks=("other",)), context._context_fit_route

    def resolve(task, **kwargs):
        route, evidence = routed(task, **kwargs)
        if task["model"] == "other" and "silence" in spare:
            route = {**route, "provider": "openai-compatible"}
            evidence.status, evidence.stale, evidence.window_tokens = "failed", True, 0
        return route, evidence

    monkeypatch.setattr(context, "_context_fit_route", resolve)

    def turn(size, _kwargs):
        if len(work.sent) == 1:
            work.incoming.put({"text": "word " * 160_000, "msg_id": "long"})
        assert size <= 300_000 - 8_192

    look = [loop_world.call("list_files", {"path": "."}, f"list-{n}") for n in range(3)]
    sent = work.live(turn, *look, loop_world.DONE)
    assert [(row.model, row.mode) for row in sent[1:]] == [("primary", "nano")] * 3 and all("word " * 160_000 in row.text for row in sent[1:])


def test_a_work_my_human_calls_back_to_its_own_model_stays_there_in_nano(long_work):
    """Its account was refused once, and a wide model paid by use took the work. My human calls it back ("Return to primary", the
    act of ``switch_model``). Its own window holds the work in Nano, not in Low: it answers there from that request on, and
    the paid model does not take the work back in that very round."""
    work, refused = long_work.begin(300_000, fallbacks=("other",)), []

    def turn(_size, kwargs):
        if len(work.sent) == 2:
            work.incoming.put({"text": "word " * 160_000, "msg_id": "long"})
        if kwargs["model"] == "primary" and len(work.sent) == 2:
            refused.append(1)
            _refuse(401, "invalid_api_key", "This account may not use the model.")

    look = [loop_world.call("list_files", {"path": "."}, f"list-{n}") for n in range(3)]
    sent = work.live(turn, *look, loop_world.call("switch_model", {"primary": "return"}, "back"), loop_world.call("list_files", {"path": "."}, "on"), loop_world.DONE)
    assert refused and [row.model for row in sent[2:5]] == ["other"] * 3 and [(row.model, row.mode) for row in sent[5:]] == [("primary", "nano")] * 2


def test_the_last_step_goes_by_decision_where_the_estimate_still_says_low_fits(long_work):
    """My text weighs 1.4 times what this host believes of a new model. By that estimate 150,000 tokens of my human's words
    and the whole reply go into 300,000 in Low; the provider refuses them, and nothing yields. An estimate that has just
    been wrong decides no work's end: the round's last step stands the work in Nano all the same, and it is answered."""
    work = long_work.begin(300_000)

    def turn(size, _kwargs):
        if len(work.sent) == 1:
            work.incoming.put({"text": "word " * 120_000, "msg_id": "long"})
        if size * 1.4 + (8_192 if work.sent[-1].mode == "nano" else 65_536) > 300_000:
            _too_long()

    look = [loop_world.call("list_files", {"path": "."}, f"list-{n}") for n in range(2)]
    sent = work.live(turn, *look, loop_world.DONE)
    assert [row.mode for row in sent][-2:] == ["nano", "nano"] and "word " * 120_000 in sent[-1].text and len(work.lines) == 1


@pytest.mark.parametrize("began,window,forms", [("max", 250_000, ["max", "max", "max"]), ("nano", 1_000_000, ["nano", "nano", "low"])],
                         ids=["it-holds-the-form-it-gets", "read-again-a-round-later"])
def test_a_fallback_whose_window_nobody_read_gets_the_form_the_work_has_until_something_is_known(long_work, monkeypatch, began, window, forms):
    """The account of the primary is refused, and what the fallback holds nobody could read. So nothing here stops the form
    the work runs in, and the fallback answers it. A work that came in the Nano of a narrow primary goes on in it, and is back
    in Low with the first request after the window was read."""
    from ouroboros import context

    monkeypatch.setitem(loop_world.WINDOWS, "small", window)
    work, answered = long_work.begin(80_000 if began == "nano" else 1_000_000, fallbacks=("small",), words=10_000), []
    routed = context._context_fit_route

    def resolve(task, **kwargs):
        route, evidence = routed(task, **kwargs)
        if task["model"] == "small" and (began == "max" or len(answered) < 2):
            evidence.status, evidence.stale, evidence.window_tokens = "failed", True, 0
        return route, evidence

    monkeypatch.setattr(context, "_context_fit_route", resolve)

    def turn(size, kwargs):
        if kwargs["model"] == "primary" and len(work.sent) > 1:
            _refuse(401, "invalid_api_key", "This account may not use the model.")
        if kwargs["model"] == "small":
            if size + (8_192 if work.sent[-1].mode == "nano" else 65_536) > window:
                _too_long()
            answered.append(work.sent[-1].mode)

    look = [loop_world.call("list_files", {"path": "."}, f"list-{n}") for n in range(3)]
    work.live(turn, *look, loop_world.DONE)
    assert answered == forms


def test_the_last_step_costs_no_round(long_work, monkeypatch):
    """Two rounds are allowed. My human's long message comes with the first, and the second cannot hold it in Low: the request in
    Nano is that same round's, and what it answers is the work's own answer, not a wrap-up at the limit."""
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "2")
    work = long_work.begin(300_000)

    def turn(_size, _kwargs):
        if len(work.sent) == 1:
            work.incoming.put({"text": "word " * 184_000, "msg_id": "long"})

    sent = work.live(turn, loop_world.call("list_files", {"path": "."}, "list"), loop_world.DONE)
    assert [row.mode for row in sent] == ["max", "nano"] and "[ROUND_LIMIT]" not in sent[-1].text


@pytest.mark.parametrize("words,marked", [(211_000, False), (184_000, True)], ids=["no-room-for-another-round", "room-for-one"])
def test_the_last_steps_request_buys_a_cache_entry_only_with_room_for_another_round(long_work, words, marked):
    """The round was refused for its size, and its last step in Nano is a retry after that refusal like any other. An hour's cache
    entry costs twice the plain price, and pays only where the next request still extends those bytes: with my human's message
    leaving less than one ordinary round, none is bought; with more, the transcript is marked."""
    work = long_work.begin(300_000)

    def turn(_size, _kwargs):
        if len(work.sent) == 1:
            work.incoming.put({"text": "word " * words, "msg_id": "long"})

    sent = work.live(turn, loop_world.call("list_files", {"path": "."}, "list"), loop_world.DONE)
    assert sent[-1].mode == "nano" and any("cache_control" in row for row in sent[-1].rows[1:]) is marked


def test_no_word_of_my_human_leaves_the_view_while_nano_still_holds_them_all(long_work):
    """120,000 tokens of my human's words, a sentence of mine, 90,000 more: too long for Low, not for Nano. A renewal could
    move the first message to its address and go on in Low. My own work may leave so, their words may not: both messages
    stay whole, in Nano, to the end."""
    work, first, second = long_work.begin(300_000), "alpha " * 80_000, "bravo " * 60_000

    def turn(size, _kwargs):
        if text := {1: first, 2: second}.get(len(work.sent)):
            work.incoming.put({"text": text, "msg_id": f"m{len(work.sent)}"})
        assert size <= 300_000 - 8_192

    look = [{**loop_world.call("list_files", {"path": "."}, f"list-{n}"), "content": f"Step {n}: I look further."} for n in range(3)]
    sent = work.live(turn, *look, loop_world.DONE)
    assert [row.mode for row in sent[2:]] == ["nano", "nano"] and all(first in row.text and second in row.text for row in sent[2:])


def test_a_round_that_still_holds_a_request_of_unknown_outcome_takes_no_last_step(long_work, monkeypatch):
    """A restart brought back a round whose request nobody knows the end of, as a record of an older form. Until that is
    settled nothing new goes out for it: at its wall the round asks nobody in Nano, where it would."""
    from ouroboros import loop
    from ouroboros.transport_custody import RESTORED_UNKNOWN_ROUND_KEY

    work, recover = long_work.begin(300_000, words=184_000), loop._recover_failed_round

    def restored(limit_ctx, *args, **kwargs):
        limit_ctx.accumulated_usage[RESTORED_UNKNOWN_ROUND_KEY] = {"round": limit_ctx.round_idx}
        return recover(limit_ctx, *args, **kwargs)

    monkeypatch.setattr(loop, "_recover_failed_round", restored)
    assert "nano" not in {row.mode for row in work.sends(*[loop_world.DONE] * 3)}


@pytest.mark.parametrize("spare", [False, True], ids=["alone", "beside-one-spare"])
@pytest.mark.parametrize("times", [1, 3], ids=["once", "three-times"])
@pytest.mark.parametrize("fault", ["the-network-is-away", "the-answer-is-lost", "the-server-is-busy", "too-many-requests"])
def test_the_last_steps_request_waits_and_repeats_like_any_request_of_the_round(long_work, monkeypatch, no_sleep, fault, times, spare):
    """The round's last step asks the model the work runs on in Nano, for two long messages of my human that fit there alone,
    and that request meets a fault that says nothing of its size. It is this round's own request: repeated in its call, or
    waited for, as any other, and never the reason to cut their words for a Low view or to end the work."""
    faults = {"the-network-is-away": lambda: _cut_off(httpx.ConnectError("All connection attempts failed"), "released"),
              "the-answer-is-lost": lambda: _cut_off(httpx.ReadError("the socket died after dispatch"), "unresolved"),
              "the-server-is-busy": lambda: _refuse(503, "overloaded", "The server is overloaded, try again."),
              "too-many-requests": lambda: _refuse(429, "rate_limit_exceeded", "Rate limit reached, slow down.")}
    monkeypatch.setitem(loop_world.WINDOWS, "small", 300_000)
    work, met = long_work.begin(300_000, fallbacks=("small",) if spare else ()), []
    first, second = "alpha " * 86_667, "bravo " * 73_333

    def turn(size, kwargs):
        if text := {1: first, 2: second}.get(len(work.sent)):
            work.incoming.put({"text": text, "msg_id": f"m{len(work.sent)}"})
        assert size <= 300_000 - 8_192
        if work.sent[-1].mode == "nano" and kwargs["model"] == "primary" and len(met) < times:
            met.append(size)
            faults[fault]()

    look = [{**loop_world.call("list_files", {"path": "."}, f"list-{n}"), "content": f"Step {n}: I look further."} for n in range(2)]
    sent = work.live(turn, *look, loop_world.DONE)
    assert met and {row.mode for row in sent[2:]} == {"nano"} and all(first in row.text and second in row.text for row in sent[2:])
    assert not any("[ATTEMPT FACTS]" in row.text for row in sent if row.model == "primary")  # a row for another model that takes over
    if (fault, times) == ("the-answer-is-lost", 1):
        assert {row.model for row in sent} == {"primary"}  # its first loss is waited out ahead of any other model


@pytest.mark.parametrize("fault,spare", [("the-network-is-away", "small"), ("the-answer-is-lost", "small"), ("", "other")],
                         ids=["the-network-is-away", "the-answer-is-lost", "a-wider-model-stands-ready"])
def test_a_wait_on_the_primary_i_chose_holds_in_the_last_step(long_work, no_sleep, fault, spare):
    """I asked to stay with the primary instead of other models (``switch_model``: wait). At its full window its own last step
    comes before any of them, a wide one that would take the work in Low included. Where that step meets the network's own
    failure, the primary is waited for and answers. My choice stands."""
    work, met = long_work.begin(300_000, fallbacks=(spare,)), []
    failure = (httpx.ConnectError("All connection attempts failed"), "released") if fault == "the-network-is-away" else (
        httpx.ReadError("the socket died after dispatch"), "unresolved")

    def turn(_size, _kwargs):
        if len(work.sent) in (1, 2):
            work.incoming.put({"text": ("alpha " if len(work.sent) == 1 else "bravo ") * 80_000, "msg_id": f"m{len(work.sent)}"})
        if work.sent[-1].mode == "nano" and not met:
            met.append(len(work.sent))
            fault and _cut_off(*failure)

    sent = work.live(turn, loop_world.call("list_files", {"path": "."}, "list"), loop_world.call("switch_model", {"primary": "wait"}, "wait"), loop_world.DONE)
    assert met and [(row.model, row.mode) for row in sent[2:]] == [("primary", "nano")] * (2 if fault else 1) and work.ctx.route_wait_on_primary


@pytest.mark.parametrize("weight", [8_000, 6_000])
def test_a_renewal_of_a_view_that_never_left_costs_no_round(long_work, monkeypatch, no_sleep, weight):
    """Five rounds are allowed, four go to my long turns, and this host stops the fourth request before it is sent. The view is
    renewed and goes out in that very round: so the fifth is still there for the answer, and a connection that fails once is
    redialled in it, instead of a wrap-up that has no second try."""
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "5")
    work, met = long_work.begin(300_000), []
    prose = [{**loop_world.call("list_files", {"path": "."}, f"list-{n}"), "content": "I weigh one more case of my own. " * weight} for n in range(4)]

    def turn(_size, _kwargs):
        if f"list-{len(prose) - 1}" in work.sent[-1].text and not met:
            met.append(len(work.sent))
            _cut_off(httpx.ConnectError("All connection attempts failed"), "released")

    sent = work.live(turn, *prose, loop_world.DONE)
    assert met and "nano" not in {row.mode for row in sent} and "[ROUND_LIMIT]" not in sent[-1].text


def test_nor_does_the_renewal_after_a_request_its_provider_refused(long_work, monkeypatch):
    """Four rounds are allowed, and the last one is for the answer. Its request goes out, and the provider refuses the size.
    What stands before my newest note leaves the view, and the renewed one goes out in that same last round, which would have
    held the request in Nano too: the answer is the work's own, not lost at the limit."""
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "4")
    work = long_work.begin(300_000)
    prose = [{**loop_world.call("list_files", {"path": "."}, f"list-{n}"), "content": "I weigh one more case of my own. " * 7_000} for n in range(2)]
    note = loop_world._view("note", working_note="Both cases are weighed. The west one decides.")
    sent = work.live(lambda size, _kwargs: "Both cases are weighed" in work.sent[-1].text and size > 110_000 and _too_long(), *prose, note, loop_world.DONE)
    assert sent[-1].mode == "low" and "[ROUND_LIMIT]" not in sent[-1].text and work.refused == []


def test_a_fallback_asked_after_my_own_last_step_has_the_work_in_low_with_its_next_request(long_work):
    """My own prose is too long in Low for the model the work runs on. The view is renewed, still in that round, and its provider
    refuses it all the same, in Low and in Nano. Only now a fallback of the same window is asked, in the Nano the work stands
    in. It holds the renewed view in Low, beside room to work: the work goes on so there with the next request."""
    work = long_work.begin(300_000, fallbacks=("small",))

    def turn(size, kwargs):
        renewed = "list-2" in work.sent[-1].text and "list-0" not in work.sent[-1].text
        if size > 300_000 - 65_536 or kwargs["model"] == "primary" and renewed:
            _too_long()

    prose = [{**loop_world.call("list_files", {"path": "."}, f"list-{n}"), "content": "I weigh one more case of my own. " * 8_400} for n in range(3)]
    sent = work.live(turn, *prose, loop_world.call("list_files", {"path": "."}, "on"), loop_world.DONE)
    assert {row.route_fp.split("-")[0] for row in work.refused} == {"primary"}
    assert [(row.model, row.mode) for row in sent[-3:]] == [("primary", "nano"), ("small", "nano"), ("small", "low")]


@pytest.mark.parametrize("counts,form,picked", [(1.0, "low", False), (1.35, "nano", False), (1.35, "nano", True)],
                         ids=["as-this-host-believes", "a-third-more-than-it-believes", "picked-on-the-card-of-a-fallback"])
def test_a_work_that_stands_in_nano_is_asked_of_another_model_in_nano_first(long_work, cards, monkeypatch, counts, form, picked):
    """230,000 tokens of my human's words keep the work in Nano on its own model, whose account is then refused for good. The one
    other model has 400,000 tokens, or my human picks it on the card of a fallback without money. By this host's estimate
    they hold the work in Low, but its provider may count a third more, and refuses without a number: asked in Low the work
    would end there, with no form left to try in that round. It is asked in Nano and answers. The next request asks for Low
    by itself and has it, or stays in Nano by the count just proved."""
    from ouroboros.context_measurement import estimate_context_prompt_tokens

    size_of = lambda kwargs: int(counts * estimate_context_prompt_tokens(kwargs["messages"], kwargs["tools"], provider="openrouter", reasoning_effort="medium"))
    monkeypatch.setitem(loop_world.WINDOWS, "other", 400_000)
    work, cards.switch = long_work.begin(300_000, fallbacks=("small" if picked else "other",)), "other"
    work.tokens = lambda kwargs: size_of(kwargs) if kwargs["model"] == "other" else 100

    def turn(_size, kwargs):
        if len(work.sent) == 1:
            work.incoming.put({"text": "word " * 184_000, "msg_id": "long"})
        if kwargs["model"] == "primary" and len(work.sent) > 2:
            _refuse(401, "invalid_api_key", "This account may not use the model.")
        if kwargs["model"] == "small":
            _no_money()
        if kwargs["model"] == "other" and size_of(kwargs) + (8_192 if work.sent[-1].mode == "nano" else 65_536) > 400_000:
            _too_long()

    look = [loop_world.call("list_files", {"path": "."}, f"list-{n}") for n in range(4)]
    sent = work.live(turn, *look, loop_world.DONE)
    asked = [("primary", "nano")] * 2 + [("small", "nano")] * picked + [("other", "nano")]
    assert [(row.model, row.mode) for row in sent[1:]] == asked + [("other", form)] * 2 and cards == ["small"] * picked


def test_a_renewal_in_low_comes_before_any_other_model(long_work):
    """My own prose fills the window of the model the work runs on, and a wide one paid by use stands ready. The renewal moves my
    prose aside and costs nothing: the work goes on in Low where it ran, and nobody else is asked."""
    work = long_work.begin(300_000, fallbacks=("other",))
    prose = [{**loop_world.call("list_files", {"path": "."}, f"list-{n}"), "content": "I weigh one more case of my own. " * 8_000} for n in range(4)]
    sent = work.live(lambda size, _kwargs: size <= 300_000 - 8_192 or _too_long(), *prose, loop_world.DONE)
    assert {row.model for row in sent} == {"primary"} and sent[-1].mode == "low" and work.refused


@pytest.mark.parametrize("provider,form", [("openrouter", "low"), ("openai-compatible", "nano")],
                         ids=["its-provider-takes-it", "a-server-nobody-may-ask"])
def test_a_file_i_chose_that_low_cannot_hold_is_not_cut_by_an_estimate(long_work, monkeypatch, provider, form):
    """I ask for a part of a file and move to a narrower model in the same breath, so nobody has shown me that part yet. Beside
    Low's whole reply it fits that window not even alone, beside Nano's it does. No estimate sends it to its address: the
    provider is asked with it whole, and where a server may not be asked, that round's last step stands the work in Nano
    with it whole."""
    monkeypatch.setitem(loop_world.WINDOWS, "small", 145_000)
    work = long_work.begin(1_000_000, provider=provider)
    read, move = work.readings(1, size=330_000)[0], loop_world._move("small")
    both = {**read, "tool_calls": [*read["tool_calls"], *move["tool_calls"]]}
    sent = work.live(lambda *_a: None, both, loop_world.DONE)
    assert [(row.model, row.mode) for row in sent[1:]] == [("small", form)] and _whole(sent[-1], 1) == [0] and work.refused


@pytest.mark.parametrize("kind,source,room", [("total", "local_health", 291_808), ("total", "metadata", 291_808), ("input", "metadata", 300_000)],
                         ids=["a-total-that-holds-the-reply", "a-total-nobody-proved", "an-input-limit"])
def test_a_read_i_chose_stands_whole_beside_nanos_reply_and_never_beyond_its_window(long_work, monkeypatch, kind, source, room):
    """Above Nano two places ask whether a read I chose fits its window alone: the passes, which then leave it to the provider's
    word, and the renewal before the round's last step. Both count Nano's reply beside it, not Low's, and neither ever counts
    more than the window: a total nobody proved to hold the reply too charges Low no larger one already, an input limit none."""
    from ouroboros import context, context_renewal, context_source_view

    work, routed, asked = long_work.begin(1_000_000), context._context_fit_route, set()
    monkeypatch.setattr(context, "_context_fit_route", lambda task, **kw: (
        (answer := routed(task, **kw))[0], SimpleNamespace(**{**vars(answer[1]), "source": source, "window_kind": kind})))
    for place, name in ((context_source_view, "emergency_address_view"), (context_renewal, "_prepare_renewal_view")):
        monkeypatch.setattr(place, name, lambda *args, _real=getattr(place, name), _name=name, **kw: (
            asked.add((_name, kw["usable_input"])), _real(*args, **kw))[1])

    def turn(_size, _kwargs):
        if len(work.sent) == 1:
            work.incoming.put({"text": "word " * 216_000, "msg_id": "long"})  # some 8,000 tokens past Low's room, as many within Nano's

    sent = work.live(turn, loop_world._move("small"), loop_world.DONE)
    assert [(row.model, row.mode) for row in sent[1:]] == [("small", "nano")]
    assert asked == {("emergency_address_view", room), ("_prepare_renewal_view", room)}


@pytest.mark.parametrize("ends", ["a-short-failure", "a-word-about-the-reply-alone", "a-word-about-its-price"])
def test_a_work_at_its_wall_outlives_an_end_of_the_asked_request_that_is_no_word_on_its_size(long_work, ends):
    """At the wall this host stops a request before it is sent; what goes out then, cut or past the estimate, is the first one
    the provider sees in that round. An overloaded server is asked again, as of any first request. An answer that only the reply
    is too large for the room left, or that the money left does not cover this request, says nothing of my reads: they stand,
    and the refusal that opened the recovery is still the round's, so its last step takes the work on in Nano, whose request
    is smaller and asks for a smaller reply."""
    work, met = long_work.begin(300_000), []

    def turn(size, _kwargs):
        if ends.startswith("a-word") and size + (8_192 if work.sent[-1].mode == "nano" else 65_536) > 300_000:
            _no_money() if "price" in ends else _refuse(400, "invalid_request_error", "The requested max_tokens is too large for the remaining space.")
        if ends == "a-short-failure" and work.refused and size not in met and (not met or size > 300_000 - 65_536):
            met.append(size)
            _refuse(503, "overloaded", "The server is overloaded, try again.")

    look = loop_world.call("list_files", {"path": "."}, "list")  # and it still works after that round, not only wraps up
    sent = work.live(turn, *work.readings(6 if ends == "a-short-failure" else 4, size=199_000), look, loop_world.DONE)
    if met:  # once a cut request, once a whole one past the estimate
        assert met[0] <= 300_000 - 65_536 < met[1] and "nano" not in {row.mode for row in sent} and work.lines == []
    else:
        assert [row.mode for row in sent[-2:]] == ["nano", "nano"] and _whole(sent[-1], 4) == [0, 1, 2, 3]


@pytest.mark.parametrize("status", [402, 403])
def test_key_limit_at_a_full_window_asks_before_any_smaller_send(long_work, cards, monkeypatch, status):
    from ouroboros import loop

    work, refused = long_work.begin(300_000), []
    capture = loop.last_physical_attempt_capture

    def receipt():
        current = capture()
        return replace(current, refused_key="stamp") if current and refused and not cards else current

    def turn(size, _kwargs):
        if len(work.sent) > 4 and not cards:
            refused.append(work.sent[-1].mode)
            error = RuntimeError("Key spending limit reached")
            error.status_code, error.task_resource_wait_reason = status, "api_key_billing"
            raise error

    monkeypatch.setattr(loop, "last_physical_attempt_capture", receipt)
    work.live(turn, *work.readings(4, size=199_000), loop_world.DONE)
    assert len(refused) == 1 and refused[0] != "nano" and cards == ["primary"]


@pytest.mark.parametrize("covered", [True, False], ids=["it-covers-the-smaller-one", "it-covers-neither"])
def test_the_price_of_the_whole_request_opens_no_card_while_a_smaller_one_follows(long_work, cards, covered):
    """The same word about the price, in a work that can ask my human. The money left covers the round's request in Nano: it
    goes out, and nobody is asked. It covers neither: then one card opens, on the smaller one, and it is that one my human
    pays for and has sent again."""
    work = long_work.begin(300_000)

    def turn(size, _kwargs):
        nano = work.sent[-1].mode == "nano"
        if size + (8_192 if nano else 65_536) > 300_000 or nano and not covered and not cards:
            _no_money()

    sent = work.live(turn, *work.readings(4, size=199_000), loop_world.call("list_files", {"path": "."}, "list"), loop_world.DONE)
    assert cards == ([] if covered else ["primary"]) and [row.mode for row in sent[-2:]] == ["nano", "nano"]
    assert [row.mode for row in sent[4:]].count("nano") == (2 if covered else 3)


@pytest.mark.parametrize("route", ["the-ordinary-one", "an-exact-one", "wait-on-the-primary"])
@pytest.mark.parametrize("about", ["a-sign-in", "a-spent-subscription", "money", "money-once-its-size-was-refused"])
def test_a_question_about_the_account_reaches_my_human_at_a_full_window(long_work, cards, route, about):
    """Files I chose fill the window, and the answer to this round's request is about the account, not about its size: a sign-in,
    a subscription's quota, no money, on the request past the estimate or on a smaller one that fits. Nothing goes through
    before my human answers. On every route one card asks them, a helper's exact one and a wait they chose included, and the
    work goes on; it does not end on a question nobody was asked."""
    from ouroboros.llm_claudexor import ClaudexorModelError

    work, seen = long_work.begin(300_000), []
    work.ctx.exact_model_route = route == "an-exact-one"

    def turn(size, _kwargs):
        work.ctx.route_wait_on_primary = route == "wait-on-the-primary"
        if len(work.sent) > 4 and not cards:
            seen.append(size)
            if about.endswith("refused") and len(seen) == 1:
                _too_long()
            if about.startswith("money"):
                _no_money()
            raise ClaudexorModelError({"code": "auth_required" if "sign" in about else "subscription_window_exhausted", "message": "The account needs you."})

    sent = work.live(turn, *work.readings(4, size=199_000), loop_world.call("list_files", {"path": "."}, "list"), loop_world.DONE)
    assert seen and cards == ["primary"] and {row.model for row in sent} == {"primary"}


@pytest.mark.parametrize("window,preferred,words,chosen", [(300_000, "nano", 50_000, True), (80_000, "max", 8_000, True), (300_000, "max", 30_000, False)],
                         ids=["a-nano-i-chose", "a-small-window", "a-request-cut-to-fit"])
def test_a_price_is_a_price_where_the_size_is_no_question(long_work, window, preferred, words, chosen):
    """Nano is the shortest form a work has, and a request whose tool results stepped aside fits in Low. There an answer that the
    money left does not cover the request is no word about its size: the work ends on it, takes no other form, and no message
    of my human's leaves the view for it."""
    work = long_work.begin(window, preferred)

    def turn(size, _kwargs):
        if text := {1: "alpha ", 2: "bravo "}.get(len(work.sent)):
            work.incoming.put({"text": text * words, "msg_id": text})
        if work.refused:
            _no_money()

    look = [loop_world.call("list_files", {"path": "."}, f"list-{n}") for n in range(2)]
    with pytest.raises(AssertionError, match="never asked for"):
        work.live(turn, *look, *work.readings(3, chosen, size=window if chosen else 200_000), loop_world.DONE)
    assert all(row.text.count("alpha ") >= words and row.text.count("bravo ") >= words for row in work.sent[2:])
    assert work.refused and work.ctx._accumulated_usage["_last_llm_error_kind"] == "quota_exhausted"
    assert ("nano" in {row.mode for row in work.sent if "[PROVIDER_UNAVAILABLE]" not in row.text}) is chosen


def test_a_server_that_counts_exactly_only_the_second_time_has_refused_by_its_own_word(long_work, monkeypatch):
    """The built-in server was busy when this host asked for the count, so an estimate stopped the request; asked with the same
    request again it counts, and refuses before anything is sent. That is the refusal the reads I chose wait for: the shown
    ones go to their addresses in that round and the work goes on in Low."""
    from ouroboros import llm_attempt

    judged, seen = llm_attempt.main_context_fit_refusal, set()

    def judge(request):
        refused, again = judged(request), request.candidate_raw_sha256 in seen
        seen.add(request.candidate_raw_sha256)
        return refused if refused is None or not again else {
            **{key: value for key, value in refused.items() if key != "predicted_free_tokens"}, "cause": "exact_local_count"}

    monkeypatch.setattr(llm_attempt, "main_context_fit_refusal", judge)
    work = long_work.begin(300_000)
    sent = work.live(lambda size, _kwargs: size <= 300_000 - 65_536 or _too_long(), *work.readings(5), loop_world.DONE)
    assert "nano" not in {row.mode for row in sent} and work.lines == [] and 0 < len(_whole(sent[-1], 5)) < 5


@pytest.mark.parametrize("chosen,form", [("small", "nano"), ("narrow", "nano"), ("other", "max")],
                         ids=["the-same-one-again", "a-narrower-one", "a-wider-one"])
def test_a_card_answered_inside_a_fallbacks_request_keeps_the_work_alive_on_whatever_my_human_chooses(long_work, monkeypatch, chosen, form):
    """The primary is refused for its account, and its only fallback holds this work in Nano alone. That very request meets a
    key without money: a card opens in it, and my human pays and presses Retry, or chooses another model there. The request
    is prepared anew inside the same call, from the view the work had, in the form that holds this length on the model they
    chose: Nano again for the same one or one as narrow, Max for a wide one."""
    from contextlib import nullcontext
    from ouroboros import loop, loop_model_call, model_wait

    monkeypatch.setitem(loop_world.WINDOWS, "narrow", 280_000)
    calls, dispatch = [], loop._call_round_model
    monkeypatch.setattr(loop, "_call_round_model", lambda call: calls.append(call) or dispatch(call))
    work, answered = long_work.begin(1_000_000, fallbacks=("small",), words=160_000), []

    def turn(size, kwargs):
        if kwargs["model"] == "primary" and len(work.sent) > 1:
            _refuse(401, "invalid_api_key", "This account may not use the model.")
        if kwargs["model"] == "small" and not answered:
            step = calls[-1]
            answered.append((step.active_model, work.sent[-1].mode))
            waiter = model_wait.current_model_wait()
            scope = (nullcontext() if (chosen == "small" or waiter is not None)
                     else model_wait.operation_wait_scope(SimpleNamespace(overrides={}, tool_context=step.tools._ctx)))
            with scope:
                if chosen != "small":
                    model_wait.current_model_wait().overrides[step.model_role] = {"model": chosen, "use_local": False}
                loop_model_call._reprepare_waiting_main(step, {"model": chosen, "use_local": False, "model_role": step.model_role})
            answered.append((step.active_model, step.active_context_mode))
        elif size + (8_192 if work.sent[-1].mode == "nano" else 65_536) > loop_world.WINDOWS[kwargs["model"]]:
            _too_long()

    look = [loop_world.call("list_files", {"path": "."}, f"list-{n}") for n in range(2)]
    sent = work.live(turn, *look, loop_world.DONE)
    assert answered == [("small", "nano"), (chosen, form)] and (sent[-1].model, sent[-1].mode) == (chosen, form)


def test_a_card_after_the_walk_asks_that_model_in_nano_once_more(long_work, cards, monkeypatch):
    """Both configured models hold this work in Nano alone. The first has no money left on its key and is kept for a card while
    the second is still to be asked; the second's account is refused. My human pays and presses Retry: the request goes out
    in Nano again, and is answered."""
    monkeypatch.setitem(loop_world.WINDOWS, "narrow", 300_000)
    work = long_work.begin(1_000_000, fallbacks=("small", "narrow"), words=168_000)

    def turn(_size, kwargs):
        if kwargs["model"] == "narrow" or kwargs["model"] == "primary" and len(work.sent) > 1:
            _refuse(401, "invalid_api_key", "This account may not use the model.")
        if kwargs["model"] == "small" and not cards:
            _no_money()

    sent = work.live(turn, loop_world.call("list_files", {"path": "."}, "list"), loop_world.DONE)
    assert cards == ["small"] and [(row.model, row.mode) for row in sent[2:]] == [("small", "nano"), ("narrow", "nano"), ("small", "nano")]


@pytest.mark.parametrize("asks,answer,window,form", [
    ("other", "chosen", 285_000, "nano"), ("other", "chosen", 350_000, "low"), ("other", "chosen", 1_000_000, "max"), ("other", "Retry", 285_000, "nano"),
    ("primary", "chosen", 285_000, "nano"), ("primary", "Retry", 285_000, "nano")])
def test_a_card_after_the_walk_gives_its_model_the_fullest_form_that_holds_this_length(long_work, cards, monkeypatch, asks, answer, window, form):
    """One model has no money left and the accounts of all the others are refused. My human chooses another model on the card, or
    pays and presses Retry. That request has no round to go again, so it goes out at once in the fullest form its window
    holds this very work in, every row whole, and my human is asked once."""
    chosen = "chosen" if answer == "chosen" else asks
    windows = {"primary": 1_000_000, "far": 1_000_000, "other": 1_000_000, chosen: window}
    for name, size in windows.items():
        monkeypatch.setitem(loop_world.WINDOWS, name, size)
    work, cards.switch = long_work.begin(windows["primary"], fallbacks=("other", "far"), words=168_000), answer.removeprefix("Retry")

    def turn(size, kwargs):
        model, reply = kwargs["model"], 8_192 if work.sent[-1].mode == "nano" else 65_536
        if model != chosen or not cards:
            if model == asks and len(work.sent) > 1:
                _no_money()
            if model != "primary" or len(work.sent) > 1:
                _refuse(401, "invalid_api_key", "This account may not use the model.")
        assert size + reply <= loop_world.WINDOWS[model]

    sent = work.live(turn, loop_world.call("list_files", {"path": "."}, "list"), loop_world.DONE)
    assert cards == [asks] and (sent[-1].model, sent[-1].mode) == (chosen, form)


@pytest.mark.parametrize("asked", ["the-last-step", "a-card-inside-the-last-step", "the-way-out-of-nano"])
def test_the_account_my_human_chose_on_a_card_decides_what_its_window_holds(long_work, cards, monkeypatch, asked):
    """Settings name one account of my model, and on a card my human chose another one, with another window. The account that
    serves the work is asked, not the one Settings name: a narrow one it moved to holds the work in Nano alone and gets that
    very request in that round, never one too long for it. A wide one lets a work out of Nano at once, on the card of the
    narrow one's last step too: that Nano was the narrow account's, not the model's."""
    from ouroboros import context

    step, routed = asked == "the-last-step", context._context_fit_route
    windows = {"second": 300_000 if step else 1_000_000}
    work = long_work.begin(1_000_000 if step else 300_000, words=184_000, mode="nano" if asked == "the-way-out-of-nano" else None)
    choice = {"model": "primary", "use_local": False, "model_account_override": "second"}
    cards.switch, cards.account, cards.chosen = "primary", "second", {"main": choice} if asked == "the-way-out-of-nano" else {}

    def resolve(task, **kwargs):
        route, evidence = routed(task, **kwargs)
        if account := task.get("credential_profile_id"):
            evidence.window_tokens, evidence.route_fp = windows[account], f"primary-{account}"
        return route, evidence

    monkeypatch.setattr(context, "_context_fit_route", resolve)

    def turn(size, _kwargs):
        if not (cards or cards.chosen or step and len(work.sent) == 1):
            _no_money()
        if cards or cards.chosen:
            assert size + (8_192 if work.sent[-1].mode == "nano" else 65_536) <= windows["second"]

    sent = work.live(turn, *[loop_world.call("list_files", {"path": "."}, f"list-{n}") for n in range(2)], loop_world.DONE)
    assert [(row.route, row.mode) for row in sent[-2:]] == [("primary-second", "nano" if step else "low")] * 2


def test_a_retry_of_the_acting_models_own_last_step_is_no_change_of_route(long_work, cards, monkeypatch):
    """The work already runs on a fallback when my human's long message comes, which it and the next one hold in Nano alone.
    Neither key has money left; my human pays for the first and presses Retry. The work goes on where it ran: nothing is
    recorded as a return to the primary, whose account was refused."""
    monkeypatch.setitem(loop_world.WINDOWS, "narrow", 300_000)
    work = long_work.begin(1_000_000, fallbacks=("small", "narrow"))

    def turn(_size, kwargs):
        if kwargs["model"] == "primary":
            _refuse(401, "invalid_api_key", "This account may not use the model.")
        if len(work.sent) == 2:
            work.incoming.put({"text": "word " * 160_000, "msg_id": "long"})
        if work.sent[-1].mode == "nano" and not cards:
            _no_money()

    look = [loop_world.call("list_files", {"path": "."}, f"list-{n}") for n in range(2)]
    sent = work.live(turn, *look, loop_world.DONE)
    assert cards == ["small"] and [(row.model, row.mode) for row in sent[2:]] == [
        ("small", "nano"), ("primary", "max"), ("narrow", "nano"), ("small", "nano"), ("small", "nano")]  # the primary refuses again
    assert work.ctx.route_choice == {"kind": "explicit", "source": "fallback"}


def test_a_model_chosen_on_the_card_after_the_last_step_has_the_work_in_low_with_its_next_request(long_work, cards):
    """The model the work runs on and its only fallback hold my human's long message in Nano alone, and neither key has money
    left. On the one card they choose a model of 1,000,000 tokens. The request they paid for goes out there as it stood, in
    Nano; the next one asks for Low, which that window holds, and my human reads no line about it."""
    work, cards.switch = long_work.begin(300_000, fallbacks=("small",)), "other"

    def turn(_size, kwargs):
        if len(work.sent) == 1:
            work.incoming.put({"text": "word " * 160_000, "msg_id": "long"})
        if work.sent[-1].mode == "nano" and kwargs["model"] != "other":
            _no_money()

    look = [loop_world.call("list_files", {"path": "."}, f"list-{n}") for n in range(2)]
    sent = work.live(turn, *look, loop_world.DONE)
    assert len(cards) == 1 and [(row.model, row.mode) for row in sent[1:]] == [
        ("primary", "nano"), ("small", "nano"), ("other", "nano"), ("other", "low")] and work.lines == []


def test_a_word_that_breaks_the_last_step_off_finds_the_round_in_the_view_the_step_left(long_work, monkeypatch):
    """Two models hold my human's message in Nano at most, the acting one not even there. While the second is asked, my human
    writes again: the walk ends at once, and the round starts from its top. It starts in the Nano the work stands in by then,
    not in the plan of the Low it left with Nano's text in its rows."""
    from ouroboros import loop
    from ouroboros.loop_llm_call import OWNER_WORDS_WAITING
    from ouroboros.model_wait import ModelWaitInterrupted

    monkeypatch.setitem(loop_world.WINDOWS, "small", 360_000)
    calls, dispatch, broken = [], loop._call_round_model, []
    work = long_work.begin(300_000, fallbacks=("small",))

    def observed(call):
        calls.append((call.active_model, call.active_context_mode, "this task runs in Nano" in json.dumps(call.messages[0])))
        return dispatch(call)

    def turn(_size, kwargs):
        if len(work.sent) == 1:
            work.incoming.put({"text": "word " * 240_000, "msg_id": "long"})
        if kwargs["model"] == "small" and not broken:
            broken.append(len(calls))
            raise ModelWaitInterrupted(OWNER_WORDS_WAITING)

    monkeypatch.setattr(loop, "_call_round_model", observed)
    sent = work.live(turn, loop_world.call("list_files", {"path": "."}, "list"), loop_world.DONE)
    assert calls[broken[0]] == ("primary", "nano", True) and (sent[-1].model, sent[-1].mode) == ("small", "nano")


@pytest.mark.parametrize("words,form", [(214_000, "nano"), (180_000, "nano"), (60_000, "max")])
def test_a_wrap_up_on_the_model_my_last_turn_chose_takes_the_form_that_window_asks(long_work, monkeypatch, words, form):
    """On my last allowed turn I move a work from 1,000,000 tokens to a model of 300,000. No ordinary request follows there,
    so nothing shortens the view it is bound to: too long for it, the wrap-up goes out in Nano, with the tools of that form
    (the longest of these fits with no others), and its reply is kept; one that fits goes as it stands."""
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "1")
    work = long_work.begin(1_000_000, words=words)

    def turn(size, kwargs):
        if size + (8_192 if work.sent[-1].mode == "nano" else 65_536) > loop_world.WINDOWS[kwargs["model"]]:
            _too_long()

    sent = work.live(turn, loop_world._move("small"), loop_world.DONE)
    assert [(row.model, row.mode) for row in sent] == [("primary", "max"), ("small", form)] and "[ROUND_LIMIT]" in sent[-1].text


def test_a_wrap_up_priced_and_never_sent_leaves_the_work_its_own_view_and_tools(long_work, monkeypatch):
    """Near its spending limit, a work whose last reading fills its window has its wrap-up priced: too long as it stands, it
    would go out in Nano with Nano's tools. The money turns out to be enough for more than that, so nothing is wrapped up, and
    the work goes on as it was: in Low, with the text and the tools of Low."""
    from ouroboros import loop, loop_budget, task_pacing

    work, priced, left = long_work.begin(300_000), [], []
    ceiling = task_pacing.CostCeiling(state=task_pacing.COST_CEILING_ACTIVE, ceiling_usd=90.0, root_cap_usd=100.0,
                                      planning_margin_usd=10.0, basis="the task's own limit")
    check = loop._check_budget_limits

    def shown(ctx):
        return work.ctx.active_context_mode, "this task runs in Nano" in json.dumps(ctx.messages[0]), len(ctx.tool_schemas)

    def checked(ctx, remaining, cost_ceiling=None):
        before = json.dumps(ctx.messages)
        assert check(ctx, remaining, cost_ceiling=ceiling) is None and json.dumps(ctx.messages) == before
        left.append(shown(ctx))

    monkeypatch.setattr(loop, "_check_budget_limits", checked)
    monkeypatch.setattr(loop, "_loop_tree_accounting", lambda **_kw: {"settled_usd": 1.0, "root_limit_usd": 100.0})
    monkeypatch.setattr(task_pacing, "cost_stop_authority", lambda _ctx: task_pacing.COST_STOP_EXPLICIT)
    monkeypatch.setattr(task_pacing, "wrapup_reservation_fits", lambda **_kw: True)
    monkeypatch.setattr(loop_budget, "_second_reservation_fits", lambda *_a, **_kw: False)

    def exact(ctx, *_rest):  # only the shortest view leaves room for a second request
        priced.append(shown(ctx))
        return True, work.ctx.active_context_mode == "nano" or len(work.sent) < 4

    monkeypatch.setattr(loop_budget, "_exact_reservations", exact)

    sent = work.live(lambda size, _kwargs: size <= 300_000 - 8_192 or _too_long(), *work.readings(4), loop_world.DONE)
    assert priced[-1][:2] == ("nano", True) and priced[-1][2] < left[-1][2] == left[0][2]
    assert left[-1][:2] == ("low", False) and "nano" not in {row.mode for row in sent}


def test_the_leave_to_go_past_the_estimate_is_the_asked_routes_alone(tmp_path):
    """It was given to a provider seen to refuse what is too long. A route a wait card puts in its place has given no such
    sign: past its own estimate nothing goes there, as it might drop the head of my history without a word."""
    from ouroboros.loop_model_call import _presend_context_fit

    ctx, fit = _ctx(tmp_path), _fit()
    request = _candidate_request(fit, size=2_000_000)
    ctx.past_estimate = request.physical_context.route_fp
    over = replace(request, prompt_tokens_bounded_estimate=500_000)
    with _presend_context_fit(ctx) as admit:
        assert admit(over)
        assert not admit(replace(over, physical_context=replace(over.physical_context, route_fp="the route my human switched to")))


@pytest.mark.parametrize("preferred", ["nano", "max", "low"])
def test_a_small_window_runs_a_work_in_nano_as_before_and_is_not_asked_again_and_again(long_work, monkeypatch, preferred):
    """80,000 tokens, a window no Low start of this work goes into, whatever my human chose: every request is a Nano one, as
    before this rule, and its view is never drawn again on the route it acts on: the fit that took it there wrote down the
    room it said no at, and nothing gave it more since."""
    from ouroboros import loop

    drawn, rebind = [], loop._rebind_context_fit_plan
    monkeypatch.setattr(loop, "_rebind_context_fit_plan", lambda *args, **kwargs: drawn.append(1) or rebind(*args, **kwargs))
    work = long_work.begin(80_000, preferred=preferred)
    sent = work.live(lambda *_a: None, *[loop_world.call("list_files", {"path": "."}, f"list-{n}") for n in range(3)], loop_world.DONE)
    assert [row.mode for row in sent] == ["nano"] * 4 and drawn == [] and len({json.dumps(row.system) for row in sent}) == 1
    assert sum("runs in Nano" in line for line in work.lines) == (preferred != "nano")


def test_a_start_in_a_windows_nano_is_told_once_after_its_first_answer(long_work):
    """The start says nothing of it: the line of the first answer names the model, its window and what ends it."""
    work = long_work.begin(80_000, mode="nano")
    sent = work.live(lambda *_a: None, loop_world.DONE)
    assert [row.mode for row in sent] == ["nano"] and [line.partition(" (")[0] for line in work.lines] == [
        f"Task {loop_world.TASK} runs in Nano, the reduced form, until the window of primary"]


@pytest.mark.parametrize("preferred", ["nano", "max"])
def test_a_read_too_long_for_a_small_window_goes_to_its_address_once_refused_instead_of_ending_the_work(long_work, preferred):
    """80,000 tokens, Nano chosen or the window's, and one read of 65,000 I chose: it fits the window alone, not beside my
    view. The round's passes take what they can and the ask is refused. That refused request carried every change of the
    round, so nothing else can be the reason: the body I just chose goes to its exact address, last of all, and the work
    goes on to read it in parts (before, the round's own earlier changes kept the body and the work ended)."""
    work = long_work.begin(80_000, preferred=preferred)
    look = [loop_world.call("list_files", {"path": "."}, f"list-{n}") for n in range(2)]
    sent = work.live(lambda size, _kwargs: size <= 80_000 - 8_192 or _too_long(), look[0], *work.readings(1), look[1], loop_world.DONE)
    assert {row.mode for row in sent} == {"nano"}
    whole = [row.text.count("part 0: one ordinary measured line") > 1_000 for row in sent]
    assert whole == [False, False, True, False, False]  # asked once with the body whole, then on without it


def test_a_server_that_may_cut_in_silence_is_not_asked_and_its_work_is_back_in_low_once_shorter(long_work):
    """A private server nobody saw refuse a size can drop the head of a history without a word and answer a request it
    never read whole, so nothing goes past this host's estimate there. At the wall, with only reads I chose left, the work
    stands in Nano for its length instead of ending; the very request that carries my fold of them is a Low one again."""
    sizes = []
    work = long_work.begin(300_000, provider="openai-compatible")
    sent = work.live(lambda size, _kwargs: sizes.append(size), *work.readings(4), loop_world._fold(), loop_world.DONE)
    assert [row.mode for row in sent] == ["max", "max", "max", "low", "nano", "low"]
    assert max(sizes) < 300_000 - 8_192 and loop_world.NOTE in sent[-1].text and len(work.lines) == 1


@pytest.mark.parametrize("during", ["return", "renewal", "the last step"])
def test_a_word_of_my_human_that_comes_while_the_view_changes_is_in_the_next_request_and_in_its_helpers(
        long_work, monkeypatch, during):
    """My human writes in the middle of the work's return to Low, of a renewal that moves my older prose aside, or just before
    a round's last step in Nano. None of them touches the words: the very next request carries them once, as my human's, and
    the drain that brought them has handed them to the running helper, which reads them at its own next step as my human's
    words that reached this work."""
    from ouroboros import context_renewal, dialogue_store, loop_model_call
    from ouroboros.contracts.task_contract import build_task_contract
    from ouroboros.owner_mailbox import write_owner_message
    from ouroboros.tools import control
    from tests import _helper_owner_words_shared as tree

    monkeypatch.setattr(control, "load_settings", lambda: tree._settings(tree._api_row()))
    monkeypatch.setenv("OUROBOROS_MAX_SUBAGENT_DEPTH", "4")
    work = long_work.begin(1_000_000 if during == "return" else 300_000, mode="nano" if during == "return" else None,
                           words=184_000 if during == "the last step" else 0)
    root, ctx, at = work.ctx.drive_root, work.ctx, []
    ctx.event_queue, ctx.task_metadata = work.events, {"root_task_id": loop_world.TASK}
    ctx.task_contract = build_task_contract({"id": loop_world.TASK, "type": "task", "text": "Compare the regions"})
    helper = tree._child(root, tree._schedule(ctx)[2])

    def write(original):
        def writing(*args, **kwargs):
            if not at:
                at.append(len(work.sent))
                dialogue_store.append(root, "chat", {"chat_id": 1, "direction": "in", "ts": "2026-12-23T18:00:00+00:00", "text": WORDS,
                                                     "client_message_id": "late"})
                write_owner_message(root, WORDS, loop_world.TASK, msg_id="mail-late", client_message_id="late")
            return original(*args, **kwargs)
        return writing

    module, name = (loop_model_call, "leave_nano") if during == "return" else (context_renewal, "renew_after_refusal")
    monkeypatch.setattr(module, name, write(getattr(module, name)))
    prose = {**loop_world.call("list_files", {"path": "."}, "list"), "content": "I weigh one more case of my own. " * 8_000}
    replies = [prose] if during == "return" else [loop_world.call("list_files", {"path": "."}, "list")] if during == "the last step" else [{**prose, "tool_calls": [{**prose["tool_calls"][0], "id": f"list-{n}"}]} for n in range(4)]
    sent = work.live(lambda *_a: None, *replies, loop_world.DONE)
    assert ("nano" in {row.mode for row in sent}) is (during == "the last step") and len(at) == 1
    said = [[row for row in request.rows if row["role"] == "user" and WORDS in str(row["content"])] for request in sent]
    first = at[0] + (1 if during == "return" else 0)  # the return's own request was drained before the words came
    assert [len(rows) for rows in said[first - 1:first + 1]] == [0, 1] if first else len(said[0]) == 1
    assert WORDS in json.dumps(ctx._owner_directives, ensure_ascii=False)
    messages, _controls = tree._drain(helper)
    [carried] = [str(row["content"]) for row in messages if WORDS in str(row["content"])]
    assert "[Owner words quoted verbatim;" in carried and "(reached this work)" in carried
