"""The rolling working checkpoint (#1563, consolidated #1543) through its real consumers.

One serializer (``owner_wait.continuation_state``), one atomically replaced file
per attempt, the four loop boundaries, the pre-effect HOLD, the delayed content
ACK, the recovery freeze and its precedence rules, and the real loop restoring a
frozen state for the same and a new execution id.
"""
from __future__ import annotations

import json
import queue
import time
from types import SimpleNamespace

import pytest

from ouroboros import budget_pause, working_checkpoint as wc
from ouroboros.task_results import write_task_result
from tests._budget_pause_exact_helpers import _loop_ctx
from tests._owner_relay_shared import continuation_metadata
from tests._store_shared import read_result


def _file(root, task_id="pause-task", attempt=1):
    return wc.checkpoint_path(root, task_id, attempt)


def test_each_boundary_replaces_one_attempt_file_with_the_one_serializer(tmp_path):
    ctx, limit_ctx = _loop_ctx(tmp_path)
    assert wc.save_round(limit_ctx, "pre_effect") is True
    first = wc.read_working(tmp_path, "pause-task", 1)[1]  # the file is a skeleton over CAS parts: read through the reader
    assert first["task_id"] == "pause-task" and first["task_attempt"] == 1
    assert first["working"]["boundary"] == "pre_effect" and first["working"]["seq"] == 1
    assert first["working"]["pending_tool_call_ids"] == ["call_b"], "the unanswered call is named"
    assert first["messages"] == limit_ctx.messages and first["round_idx"] == 4
    assert "execution_status" not in first["usage"], "a rail's terminal projection never travels"

    limit_ctx.messages.append({"role": "tool", "tool_call_id": "call_b", "content": "done b"})
    assert wc.save_round(limit_ctx, "post_batch") is True
    second = wc.read_working(tmp_path, "pause-task", 1)[1]
    assert second["working"]["seq"] == 2 and second["working"]["pending_tool_call_ids"] == []
    assert wc.save_round(limit_ctx, "ready") is False, "nothing changed since the batch was saved"
    limit_ctx.messages.append({"role": "user", "content": "[owner] also check B"})
    assert wc.save_round(limit_ctx, "ready") is True
    stats = limit_ctx.accumulated_usage["working_checkpoint"]
    assert stats["saves"] == 3 and stats["max_bytes"] > 0 and stats["last_boundary"] == "ready"
    assert sorted(p.name for p in _file(tmp_path).parent.glob("working_checkpoint-a*")) == [
        "working_checkpoint-a1.json"], "one file per attempt, replaced, never one per boundary"

    ctx.task_attempt = 2  # a later attempt is a different single writer
    wc.save_round(limit_ctx, "ready")
    assert _file(tmp_path, attempt=2).is_file() and _file(tmp_path, attempt=1).is_file()
    wc.discard(tmp_path, "pause-task", 2)  # an attempt retires its own file; an earlier one's is the retirer's
    assert _file(tmp_path, attempt=1).is_file() and not _file(tmp_path, attempt=2).exists()
    wc.discard(tmp_path, "pause-task", 1)
    assert not list(_file(tmp_path).parent.glob("working_checkpoint-a*"))


def test_half_a_surrogate_pair_in_the_state_never_stops_a_save(tmp_path):
    """A model may escape half a surrogate pair in any text it sends, and the state holds what was parsed: a call's
    argument or its name, a refused finish's words. A state that could not be encoded held the work before its next tool
    until Stop. It reads back equal, and a pause or an owner's wait stores it whole."""
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.owner_wait import store_continuation_source

    ctx, limit_ctx = _loop_ctx(tmp_path)
    limit_ctx.llm_trace = {"tool_calls": [{"tool": "write_file", "args": {"half \ud83d a name": "half \ud83d a pair"}}],
                           "completion_refusals": [{"rationale": "half \ud83d a pair"}]}
    assert wc.save_round(limit_ctx, "pre_effect") is True
    saved = wc.read_working(tmp_path, "pause-task", 1)[1]
    assert {key: saved["trace"][key] for key in limit_ctx.llm_trace} == limit_ctx.llm_trace
    paused = store_continuation_source(ctx, saved, "pause")
    assert json.loads(read_actor_source_bytes(tmp_path, ctx.task_id, paused))["trace"] == saved["trace"]


@pytest.mark.parametrize('failure,cause', [
    ({'failure_code': 'quota_exhausted'}, 'quota_exhausted'),
    ({'failure_code': 'transport_unavailable', 'provider_code': 'remote_scope_unconfirmed'}, 'remote_scope_unconfirmed')])
def test_checkpoint_for_fallback_exhaustion_keeps_one_selected_frame(tmp_path, failure, cause):
    ctx, limit = _loop_ctx(tmp_path)
    ctx.route_wait_on_primary = True
    ctx.route_choice = {'kind': 'following', 'source': 'main'}
    limit.tool_schemas = [{'function': {'name': 'primary_only'}}]
    from ouroboros.context_budget import bound_host_row
    from ouroboros.primary_route_observation import FALLBACK_TRIAL_KIND

    rows = [{'role': 'system', 'content': 'nano'}, {'role': 'user', 'content': 'Reply was length limited.'}]
    schemas = [{'function': {'name': 'nano_only'}}]
    # A restored frame keeps the record of selection, not an instruction to take the alternate again.
    trial = bound_host_row(FALLBACK_TRIAL_KIND, '[SYSTEM NOTICE]\n[Fallback route] At time T the host prepared an alternate request.')
    call = SimpleNamespace(messages=[*rows, trial], tool_schemas=schemas, model_role='fallback:0', active_model='alternate',
        active_use_local=False, active_context_mode='nano', fallback_is_primary=False,
        fallback_entry_failure=failure)
    with wc.model_call_scope(limit):
        wc.save_model_call(model_call=call)
    saved = wc.read_working(tmp_path, 'pause-task', 1)[1]
    route = saved['route']
    assert saved['messages'] == [*rows, trial] and saved['tool_schemas'] == schemas
    assert call.messages[-1] is trial  # the live request keeps what it sent
    assert saved['context_model_role'] == route['_lead_role'] == 'fallback:0'
    assert route['_lead_cause'] == cause  # what a restored card says is what the live one did
    assert route['active_context_mode'] == 'nano' and route['active_model'] == 'alternate'
    assert not route['route_wait_on_primary'] and route['route_choice']['source'] == 'fallback'
    assert ctx.route_wait_on_primary and limit.tool_schemas == [{'function': {'name': 'primary_only'}}]


def test_a_failed_pre_effect_write_holds_visibly_and_only_the_task_controls_end_it(tmp_path, monkeypatch):
    _ctx, limit_ctx = _loop_ctx(tmp_path)
    monkeypatch.setattr(budget_pause, "_HOLD_POLL_SEC", 0.01)
    published = []
    monkeypatch.setattr(budget_pause, "_publish_hold", lambda _ctx, row: published.append(row))
    failures = {"left": 3}
    import ouroboros.utils as utils

    real_write = utils.write_bytes_atomic

    def flaky(path, data, **kw):
        if failures["left"]:
            failures["left"] -= 1
            raise OSError(28, "No space left on device")
        return real_write(path, data, **kw)

    monkeypatch.setattr(utils, "write_bytes_atomic", flaky)
    monkeypatch.setattr(budget_pause, "_hold_control_reason", lambda _ctx: "")
    wc.save_before_effects(limit_ctx)  # returns only once the state is durable
    assert wc.read_working(tmp_path, "pause-task", 1)[1]["working"]["boundary"] == "pre_effect"
    assert published and published[0]["hold_reason"] == wc.HOLD_UNWRITABLE
    assert published[0]["rail"] == "working_checkpoint"
    assert "budget_pause_hold" not in limit_ctx.accumulated_usage

    from ouroboros.model_wait import ModelWaitInterrupted

    failures["left"] = 10**6
    controls = iter(["", "", "cancelled"])
    monkeypatch.setattr(budget_pause, "_hold_control_reason", lambda _ctx: next(controls))
    limit_ctx.messages.append({"role": "assistant", "tool_calls": [{"id": "call_c"}]})
    with pytest.raises(ModelWaitInterrupted) as stopped:
        wc.save_before_effects(limit_ctx)
    assert stopped.value.control_reason == "cancelled", "Stop ends the hold; no tool of the batch ran"


def test_a_disappeared_saved_root_holds_the_cut_batch_until_write_or_control(tmp_path, monkeypatch):
    from ouroboros.loop_output_exhaustion import intermediate_reply
    from ouroboros.model_wait import ModelWaitInterrupted

    finish = {"finish_reason_present": True, "finish_reason": "length"}
    reply = {"role": "assistant", "content": "Saving a note.", "tool_calls": [
        {"id": "fixture-call", "function": {"name": "note_fixture", "arguments": "{}"}}]}
    real_write = wc._write
    for outcome in ("restored", "cancelled", "deadline"):
        root = tmp_path / outcome
        root.mkdir()
        moved = tmp_path / f"{outcome}-away"
        ctx, limit = _loop_ctx(root)
        ctx._round_response_facts = finish
        limit.messages = [{"role": "user", "content": "Save a note."}]
        limit.llm_trace = {"reasoning_notes": []}
        assert wc.save_round(limit, "ready")
        controls, updates = [], []

        def fail_then_disappear(ctx, limit, boundary):
            if not controls:
                root.rename(moved)
                raise OSError("fixture write failed as the root disappeared")
            return real_write(ctx, limit, boundary)

        def control(_ctx):
            assert not updates and not root.exists()
            controls.append(True)
            if len(controls) == 2:
                if outcome != "restored":
                    return outcome
                moved.rename(root)
            return ""

        def progress(_text, **_meta):
            updates.append(wc.read_working(root, ctx.task_id, 1)[1])

        with monkeypatch.context() as held:
            held.setattr(wc, "_write", fail_then_disappear)
            held.setattr(budget_pause, "_HOLD_POLL_SEC", 0)
            held.setattr(budget_pause, "_publish_hold", lambda *_: None)
            held.setattr(budget_pause, "_hold_control_reason", control)
            if outcome == "restored":
                assert intermediate_reply(limit, reply, progress)
                [state] = updates
                assert state["working"]["boundary"] == "post_batch"
                assert state["working"]["pending_tool_call_ids"] == []
                assert state["messages"][-1]["content"].startswith("[HOST NOTICE] NOT STARTED:")
            else:
                with pytest.raises(ModelWaitInterrupted) as stopped:
                    intermediate_reply(limit, reply, progress)
                assert stopped.value.control_reason == outcome and not updates
                assert wc.read_working(moved, ctx.task_id, 1)[1]["working"]["boundary"] == "ready"
        assert len(controls) == 2

    # A named task that never had a durable directory does not inherit this hold.
    root = tmp_path / "never-provisioned"
    ctx, limit = _loop_ctx(root)
    ctx._round_response_facts = finish
    limit.llm_trace = {"reasoning_notes": []}
    emitted = []
    assert intermediate_reply(limit, reply, lambda text, **_meta: emitted.append(text))
    assert emitted == ["Saving a note."] and not root.exists()


def test_content_mail_is_acknowledged_only_after_the_ready_state_that_holds_it(tmp_path):
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_mailbox import drain_owner_entries, write_owner_message

    ctx, limit_ctx = _loop_ctx(tmp_path)
    write_task_result(tmp_path, "pause-task", "running")
    assert write_owner_message(tmp_path, "please also check B", "pause-task", msg_id="m-b")
    messages = list(limit_ctx.messages)
    seen: set = set()
    _drain_incoming_messages(messages, queue.Queue(), tmp_path, "pause-task", None, seen,
                             owner_ctx=ctx, defer_content_ack=True)
    assert any("please also check B" in str(row.get("content")) for row in messages)
    # A crash here: nothing saved held this mail, and nothing acknowledged it.
    assert [e["msg_id"] for e in drain_owner_entries(tmp_path, "pause-task", set(), 1)] == ["m-b"]
    limit_ctx.messages, limit_ctx.owner_msg_seen = messages, seen
    wc.save_ready(limit_ctx)
    saved = wc.read_working(tmp_path, "pause-task", 1)[1]
    assert "m-b" in saved["seen"] and any("please also check B" in str(r.get("content")) for r in saved["messages"])
    assert drain_owner_entries(tmp_path, "pause-task", set(), 1) == [], "acknowledged once its state is saved"


def test_the_round_drain_without_deferral_still_acknowledges_at_once(tmp_path):
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_mailbox import drain_owner_entries, write_owner_message

    ctx, _limit = _loop_ctx(tmp_path)
    write_task_result(tmp_path, "pause-task", "running")
    write_owner_message(tmp_path, "now", "pause-task", msg_id="m-now")
    _drain_incoming_messages([], queue.Queue(), tmp_path, "pause-task", None, set(), owner_ctx=ctx)
    assert drain_owner_entries(tmp_path, "pause-task", set(), 1) == []


def test_recovery_freezes_exact_bytes_but_a_live_park_or_an_owed_final_wins(tmp_path):
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.owner_wait import checkpoint_owner_wait, set_owner_wait

    ctx, limit_ctx = _loop_ctx(tmp_path)
    write_task_result(tmp_path, "pause-task", "running")
    wc.save_round(limit_ctx, "pre_effect")
    exact, rolling = wc.read_working(tmp_path, "pause-task", 1)[0], _file(tmp_path).read_bytes()
    task: dict = {"id": "pause-task"}
    assert wc.attach_recovery(tmp_path, task, source_task_id="pause-task", from_attempt=1, cause="worker_crash")
    handoff = task["_working_recovery"]
    assert handoff["boundary"] == "pre_effect" and handoff["from_attempt"] == 1 and handoff["cause"] == "worker_crash"
    assert read_actor_source_bytes(tmp_path, "pause-task", handoff["source_ref"]) == exact
    # Parent 2026-10-08: the locator is in memory until the retry's own publication;
    # a crash before it finds the SAME file and freezes the same bytes again.
    assert _file(tmp_path).read_bytes() == rolling, "the rolling file stays until a consumer captured it"
    again: dict = {"id": "pause-task"}
    assert wc.attach_recovery(tmp_path, again, source_task_id="pause-task", from_attempt=1, cause="worker_crash")
    assert again["_working_recovery"] == handoff and handoff["source_kind"] == wc.SOURCE_WORKING
    consumer = SimpleNamespace(task_id="pause-task", task_attempt=2, drive_root=tmp_path, budget_drive_root=tmp_path)
    loaded = wc.load_recovery(consumer, handoff)
    wc.consume_recovery(consumer, loaded["_working_handoff"])
    assert not _file(tmp_path).exists(), "removed only after the consumer loaded the frozen copy"
    assert not wc.attach_recovery(tmp_path, {}, source_task_id="pause-task", from_attempt=1, cause="x")

    wc.save_round(limit_ctx, "post_batch")  # a newer park's source is the authority
    wait = checkpoint_owner_wait(ctx, limit_ctx.messages, {}, {}, 4, [], set())
    set_owner_wait(tmp_path, "pause-task", {**wait, "state": "waiting"})
    assert wc.prepare_recovery(tmp_path, "pause-task", from_attempt=1, cause="restart") == {}

    write_task_result(tmp_path, "owed-task", "running")
    owed_ctx, owed_limit = _loop_ctx(tmp_path, "owed-task")
    wc.save_round(owed_limit, "candidate")
    from supervisor.terminal_delivery import register_pending_delivery

    register_pending_delivery(tmp_path, {"delivery_id": "final:owed-task:0123456789abcdef", "task_id": "owed-task",
                                         "chat_id": 1, "text": "the answer", "type": "send_message"})
    assert wc.prepare_recovery(tmp_path, "owed-task", from_attempt=1, cause="restart") == {}, \
        "an answer the host already owes is never answered twice"


def test_a_retained_wait_parks_only_while_the_pause_that_retained_it_is_live(tmp_path):
    """A stop moves a warm wait into an exact pause and marks the wait ``retained``. Its Resume
    continues the SAME attempt, so once that pause is consumed the attempt's newer working
    state is the source: restart and retry recovery freeze it instead of refusing (19.10.2026,
    two updates in a row cancelled work the restart had promised to return)."""
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.owner_wait import checkpoint_owner_wait, set_owner_wait

    ctx, limit_ctx = _loop_ctx(tmp_path)
    write_task_result(tmp_path, "pause-task", "running")
    wait = checkpoint_owner_wait(ctx, limit_ctx.messages, {}, {}, 4, [], set())
    set_owner_wait(tmp_path, "pause-task", {**wait, "state": "retained"})
    pause = {"pause_id": "owner-pause-1", "pause_generation": 1, "task_attempt": 1, "reason": "owner",
             "rail": "owner_pause", "scope": "root", "source_ref": wait["source_ref"],
             "retained_owner_wait_id": wait["wait_id"], "state": budget_pause.STATE_PAUSED}
    budget_pause.set_budget_pause(tmp_path, "pause-task", pause)
    wc.save_round(limit_ctx, "post_batch")
    assert wc.live_park(tmp_path, "pause-task", 1) == "owner_wait", "the live pause's own source still wins"
    assert wc.prepare_recovery(tmp_path, "pause-task", from_attempt=1, cause="restart") == {}

    budget_pause.set_budget_pause(tmp_path, "pause-task", {**pause, "state": budget_pause.STATE_RESUMED})
    assert wc.live_park(tmp_path, "pause-task", 1) == ""
    limit_ctx.messages.append({"role": "user", "content": "[owner] work after the Resume"})
    wc.save_round(limit_ctx, "ready")
    handoff = wc.prepare_recovery(tmp_path, "pause-task", from_attempt=1, cause="restart")
    assert handoff["source_kind"] == wc.SOURCE_WORKING
    frozen = json.loads(read_actor_source_bytes(tmp_path, "pause-task", handoff["source_ref"]))
    assert frozen["messages"][-1]["content"] == "[owner] work after the Resume"

    # A newer live pause that never retained this wait is the park; the old wait is history.
    budget_pause.set_budget_pause(tmp_path, "pause-task", {
        **pause, "pause_id": "budget-2", "pause_generation": 2, "reason": "budget", "rail": "global_exhausted",
        "retained_owner_wait_id": "", "state": budget_pause.STATE_PAUSED})
    assert wc.live_park(tmp_path, "pause-task", 1) == "budget_pause"


def test_a_sourceless_pausing_seed_is_completed_from_the_same_attempts_working_state(tmp_path):
    from ouroboros.artifacts import read_actor_source_bytes

    _ctx, limit_ctx = _loop_ctx(tmp_path)
    limit_ctx.accumulated_usage["_rewrite_sends"] = 0
    limit_ctx.llm_trace = {"completion_refusals": [{"rationale": "half \ud83d a pair"}]}  # stored here too
    write_task_result(tmp_path, "pause-task", "running")
    wc.save_round(limit_ctx, "pre_effect")
    seed = {"pause_id": "p1", "state": budget_pause.STATE_PAUSING, "reason": "budget", "rail": "global_exhausted",
            "pause_generation": 1, "scope": "global", "task_attempt": 1, "source_ref": None}
    budget_pause.set_budget_pause(tmp_path, "pause-task", seed)
    row = wc.complete_pause_from_working(tmp_path, "pause-task", seed, 1)
    assert row["source_ref"] and row["exact_continuation"] and row["resume_point"]["unanswered_tool_call_ids"] == ["call_b"]
    state = json.loads(read_actor_source_bytes(tmp_path, "pause-task", row["source_ref"]))
    assert state["pause_id"] == "p1" and state["messages"] == limit_ctx.messages
    assert state["usage"]["cost"] == 1.25
    assert "_rewrite_sends" not in state["usage"], "the dead worker may have sent more after that save"
    assert budget_pause.budget_pause_row(tmp_path, "pause-task")["source_ref"] == row["source_ref"]


# --- the real loop continues a frozen state ----------------------------------------------

def _registry(tmp_path, monkeypatch, task_id, attempt):
    from ouroboros import context, task_pacing
    from ouroboros.tools.registry import ToolRegistry
    from tests.test_context_fit_v664 import _plan
    from types import SimpleNamespace

    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    ctx = registry._ctx
    ctx.task_id, ctx.task_attempt = task_id, attempt
    ctx.active_model, ctx.active_effort = "same-model", "high"
    ctx.active_use_local, ctx.active_context_mode = False, "max"
    ctx._cost_ceiling = task_pacing.CostCeiling(state="disabled")
    ctx.owner_wait_callback = lambda *_: None
    ctx.context_fit_plan = _plan(window=500_000, known=True)
    monkeypatch.setattr(context, "_context_fit_route", lambda task, **_: (
        {"model": task["model"], "provider": "openai", "use_local": False},
        SimpleNamespace(status="confirmed", stale=False, window_tokens=500_000, route_fp="route-a"),
    ))
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "max")
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    return registry


def _mail_sources(call):
    """The send seam's own reading of this request's task-mail facts: each fact's source hash, beside the text of
    the one prepared row it located ("" where it located none)."""
    from ouroboros.context_assembly_trace import bind_contribution_input, verified_contributions
    from ouroboros.llm_messages import project_wire_messages
    from ouroboros.loop_messages import _extract_plain_text_from_content
    from ouroboros.physical_attempt_context import PhysicalAttemptContext

    fit = PhysicalAttemptContext("owner_max", "max", "cold_estimate", "", "", None, None, False, False)
    wire = {"messages": project_wire_messages(call.messages)}
    bound = bind_contribution_input(fit, wire, call.messages, call.tools._ctx)
    rows = [_extract_plain_text_from_content(row.get("content")) for row in wire["messages"]]
    return [(fact["source_id_sha256"], rows[int(fact["path"][11:-1])] if "path" in fact else "")
            for fact in verified_contributions(wire, bound.contribution_input)["entries"] if fact["family"] == "task_mail"]


def _saved_working_state(tmp_path, monkeypatch, task_id, usage=None, cause="worker_crash"):
    """The dead attempt 1: a batch accepted, one call answered, one not."""
    from types import SimpleNamespace

    from tests.test_context_fit_v664 import _plan

    write_task_result(tmp_path, task_id, "running")
    registry = _registry(tmp_path, monkeypatch, task_id, 1)
    messages = _plan().messages_for("max") + [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "done", "type": "function", "function": {"name": "save", "arguments": "{}"}},
            {"id": "inflight", "type": "function", "function": {"name": "save", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "done", "content": "Saved object 42"},
    ]
    limit = SimpleNamespace(tools=registry, messages=messages, llm_trace={"tool_calls": []},
                            accumulated_usage=usage or {"cost": 3.0}, round_idx=7, tool_schemas=[],
                            owner_msg_seen=set(), budget_tail="tool")
    wc.save_round(limit, "pre_effect")
    task: dict = {"id": task_id}
    assert wc.attach_recovery(tmp_path, task, source_task_id=task_id, from_attempt=1, cause=cause)
    return task["_working_recovery"]


@pytest.mark.parametrize("new_id,cause,why", [
    (False, "worker_crash", "its worker process ended unexpectedly"),
    (True, "restart", "its worker was stopped for a planned restart")])  # true of a restart that was then refused too
def test_the_real_loop_continues_the_frozen_state_and_never_reruns_the_unknown_call(
        tmp_path, monkeypatch, new_id, cause, why):
    from ouroboros import loop
    from tests.test_loop_transport_wait import _loop_kwargs

    monkeypatch.setattr("ouroboros.llm.LLMClient.chat", lambda *a, **k: pytest.fail("no provider call"))
    handoff = _saved_working_state(tmp_path, monkeypatch, "t-wait", cause=cause)
    task_id = "t-retry" if new_id else "t-wait"
    if new_id:
        write_task_result(tmp_path, task_id, "running")
    registry = _registry(tmp_path, monkeypatch, task_id, 2)
    registry._ctx.working_recovery = handoff
    seen_messages, ran = [], []
    monkeypatch.setattr(registry, "execute_result", lambda *a, **k: ran.append(a) or pytest.fail("no tool"),
                        raising=False)

    def dispatch(call, disposition, *, candidate_predicate=None, **kwargs):
        seen_messages.extend(call.messages)
        return {"role": "assistant", "content": "Continued from the saved state", "tool_calls": []}, 0.0

    monkeypatch.setattr(loop, "_dispatch_round_model", dispatch)
    noted = []  # a continued task's view was captured at its start: no second Low-start line
    monkeypatch.setattr(loop, "_note_low_start", lambda *a, **kw: noted.append(a))
    kwargs = _loop_kwargs(tmp_path, registry, [])
    kwargs["task_id"] = task_id
    result, usage, _trace = loop.run_llm_loop(**kwargs)
    assert result == "Continued from the saved state" and not ran and noted == []
    contents = [str(row.get("content") or "") for row in seen_messages]
    assert "Saved object 42" in contents, "completed results are restored"
    unknown = [row for row in seen_messages if row.get("tool_call_id") == "inflight"]
    assert unknown and "UNKNOWN" in unknown[0]["content"] and "NOT re-executed" in unknown[0]["content"]
    notice = next(text for text in contents if "continued from its working checkpoint" in text)
    assert "pre_effect" in notice and f"because {why}" in notice
    # The list is of the execution that held the runs; with none in it nothing is said of continuing them.
    assert f"\nDelegated runs of {'task t-wait' if new_id else 'this task'}:\n- none" in notice
    assert "The host continues none of them" not in notice and "Files may have changed since: what was read above tells what they held then." in notice
    assert ("new execution of task t-wait: rounds and working time go on, its own spend counts from here" in notice) is new_id
    assert ("Cumulative spend, rounds and elapsed execution time were NOT reset." in notice) is not new_id
    assert registry._ctx.working_recovery is None
    assert usage.get("cost", 0.0) == (0.0 if new_id else 3.0), "a new id keeps its own accounting"
    assert not wc.checkpoint_path(tmp_path, "t-wait", 1).exists(), "the consumer retired the captured file"


@pytest.mark.parametrize("attempt", [2, 1], ids=["crash-retry", "control-same-attempt"])
def test_a_new_attempt_names_no_last_call_its_predecessors_provider_answered(tmp_path, monkeypatch, attempt):
    """A crash retry continues the saved usage (its cost, its predecessor's Standard mark, its model request), but its
    ending names a Last call only once its own provider answers. Control: the same attempt's continuation keeps it
    (an exact Pause/Resume and an owner wait restore through ``owner_wait.restore_continuation_state`` alone)."""
    from ouroboros import owner_wait
    from ouroboros.lead_fact import PROCESSING_LAST_KEY, STANDARD_RETRY_KEY
    from ouroboros.task_finalization import model_execution_projection

    last = {"requested": "economy", "submitted": "economy", "observed": "standard"}
    saved = {"cost": 3.0, "_task_attempt": 1, STANDARD_RETRY_KEY: 1, PROCESSING_LAST_KEY: last,
             "initial_model_request": {"model": "same-model"}}
    handoff = _saved_working_state(tmp_path, monkeypatch, "t-wait", usage=saved)
    registry = _registry(tmp_path, monkeypatch, "t-wait", attempt)
    registry._ctx.working_recovery = handoff
    monkeypatch.setattr("ouroboros.owner_mailbox.write_task_message", lambda *a, **k: True)
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_k: (None, "max"))
    usage: dict = {}
    wc.resume_from_working(registry, wc.load_recovery(registry._ctx, handoff), [], {}, usage, set())
    assert usage["cost"] == 3.0 and usage[STANDARD_RETRY_KEY] == 1 and usage["_task_attempt"] == attempt
    execution = model_execution_projection(usage)
    assert execution["requested_model"] == "same-model"
    if attempt == 1:
        assert usage[PROCESSING_LAST_KEY] == last and execution["processing"] == last
        assert execution["standard_retry"] is True
    else:
        assert PROCESSING_LAST_KEY not in usage and not {"processing", "standard_retry"} & execution.keys()


@pytest.mark.parametrize("new_id", [False, True])
def test_a_resumed_task_is_told_its_own_held_paid_waves_and_nothing_is_woken(tmp_path, monkeypatch, new_id):
    """The restore notice ends with an inventory of the resumed task's own paid waves review custody still holds
    outside this process, one line of facts each (surface, attempt, when started), and nothing after it: no other
    task's wave, a predecessor execution's included, no call to make, and nothing launched, parked or woken."""
    from ouroboros import owner_wait
    from ouroboros.review_state import CommitAttemptRecord, update_state

    handoff = _saved_working_state(tmp_path, monkeypatch, "t-wait")
    task_id = "t-retry" if new_id else "t-wait"
    if new_id:
        write_task_result(tmp_path, task_id, "running")
    for number, holder in enumerate(("t-wait", "t-other", "t-retry"), start=1):
        update_state(tmp_path, lambda state, task=holder, n=number: state.record_attempt(CommitAttemptRecord(
            ts=f"2026-12-0{n}T00:00:00+00:00", commit_message="review", status="reviewing", phase="late_wait",
            task_id=task, repo_key=f"/repo-{task}", tool_name="review_change", attempt=n, paid=True,
            review_record_id=f"rl-{task}", review_retry_key=f"round-{task}", late_result_pending=True,
            review_owner_pid=4_194_301, review_owner_session_id="gone", triad_raw_results=[
                {"slot_id": "s1", "model_id": "m", "status": "error", "operation_id": f"op-{task}",
                 "operation_state": "in_flight", "late_result_pending": True}])))
    registry = _registry(tmp_path, monkeypatch, task_id, 2)
    registry._ctx.working_recovery = handoff
    woken = []
    monkeypatch.setattr("ouroboros.owner_mailbox.write_task_message", lambda *a, **k: woken.append(a) or True)
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_k: (None, "max"))
    messages: list = []
    wc.resume_from_working(registry, wc.load_recovery(registry._ctx), messages, {}, {}, set())
    notice = next(str(row.get("content") or "") for row in messages
                  if "continued from its working checkpoint" in str(row.get("content") or ""))
    _head, *waves = notice.split("[Review custody]", 1)[1].split("\n")  # the head's own line, then one line per wave
    own = 3 if new_id else 1
    assert len(waves) == 1 and waves[0].endswith(f"change review, attempt #{own}, started 2026-12-0{own}T00:00:00+00:00"), waves
    assert woken == []


@pytest.mark.parametrize("start", ["first", "restored", "unfrozen", "unusable"])
def test_same_task_retry_rebuilds_acknowledged_ordinary_mail_without_redelivery(tmp_path, monkeypatch, start):
    from ouroboros import loop
    from ouroboros.context_assembly_trace import digest
    from ouroboros.owner_mailbox import _ack_path, PROVENANCE_INDEPENDENT_TASK, write_task_message
    from tests.test_loop_transport_wait import _loop_kwargs

    task_id = "t-wait"  # the existing loop fixture supplies this same admitted id
    write_task_result(tmp_path, task_id, "running")
    assert write_task_message(tmp_path, "exact ordinary note", task_id,
                              source_task_id="parent-task", msg_id="ordinary")
    assert write_task_message(tmp_path, "exact relayed note", task_id, source_task_id="parent-task",
                              provenance="peer_via_ancestor", relayed_from_task_id="peer-task", msg_id="relayed")
    assert write_task_message(tmp_path, "exact independent note", task_id, source_task_id="other-root",
                              provenance=PROVENANCE_INDEPENDENT_TASK, msg_id="independent")
    task = {"id": task_id}
    ack_path = _ack_path(tmp_path, task_id)
    if start != "first":
        dead = _registry(tmp_path, monkeypatch, task_id, 1)
        messages, ids = _loop_kwargs(tmp_path, dead, [])["messages"], set()
        loop._drain_incoming_messages(messages, queue.Queue(), tmp_path, task_id, None, ids,
                                      owner_ctx=dead._ctx, defer_content_ack=True)
        wc.save_ready(SimpleNamespace(tools=dead, messages=messages, llm_trace={"tool_calls": []},
                                     accumulated_usage={}, round_idx=1, tool_schemas=[], owner_msg_seen=ids,
                                     budget_tail="no_tool"))
        assert {json.loads(line)["msg_id"] for line in ack_path.read_bytes().splitlines()} == {
            "ordinary", "relayed", "independent"}
        if start == "unfrozen":
            wc.checkpoint_path(tmp_path, task_id, 1).unlink()
        assert wc.attach_recovery(tmp_path, task, source_task_id=task_id, from_attempt=1,
                                  cause="worker_crash") is (start != "unfrozen")
        if start == "unusable":
            task["_working_recovery"]["from_attempt"] = 9  # identity mismatch
    before = ack_path.read_bytes() if ack_path.exists() else b""
    registry = _registry(tmp_path, monkeypatch, task_id, 1 if start == "first" else 2)
    registry._ctx.working_recovery = task.get("_working_recovery")
    seen, events, mail_sources = [], queue.Queue(), []

    def dispatch(call, disposition, *, candidate_predicate=None, **kwargs):
        seen.append("\n".join(loop._extract_plain_text_from_content(row.get("content"))
                              for row in call.messages if row.get("role") == "user"))
        mail_sources.append(_mail_sources(call))
        call.tools._ctx._round_response_facts = {
            "finish_reason_present": True, "finish_reason": "commentary" if len(seen) == 1 else "stop",
        }
        return {"role": "assistant", "content": "working" if len(seen) == 1 else "done"}, 0.0

    monkeypatch.setattr("ouroboros.llm.LLMClient.chat", lambda *a, **k: pytest.fail("no provider call"))
    monkeypatch.setattr(loop, "_dispatch_round_model", dispatch)
    # The real emitter (OuroborosAgent._emit_progress) also takes narration=; the borrowed fixture's lambda takes incident= only.
    shown = []
    loop_kwargs = dict(_loop_kwargs(tmp_path, registry, []),
                       emit_progress=lambda text, **meta: shown.append((text, meta.get("narration"))))
    result, _usage, _trace = loop.run_llm_loop(**loop_kwargs, task_type="task", event_queue=events)
    assert result == "done"
    assert ("working", True) in shown, "the commentary round is shown as the model's own words"
    ordinary = "[Message from ancestor task parent-task]\nexact ordinary note"
    relayed = "[Message from task peer-task, relayed by ancestor parent-task]\nexact relayed note"
    history = "[Previous-attempt mailbox history; not a new delivery]\n"
    assert len(seen) == 2
    for text in seen:
        assert text.count(ordinary) == text.count(relayed) == 1
        assert text.index(ordinary) < text.index(relayed)
        assert text.count(history) == 2 * int(start in {"unfrozen", "unusable"})
        if start in {"unfrozen", "unusable"}:
            assert history + ordinary in text and history + relayed in text
    independent = ("[Note from another work of mine: work other-root; "
                   "context only, not an owner directive or change to your assignment]\n"
                   "exact independent note")
    assert [text.count(independent) for text in seen] == [int(start in {"first", "restored"})] * 2
    # Each delivery this run made, live or recovered, is one producer fact on the exact row that carries the letter;
    # the restored checkpoint's rows carry no receipt of the dead attempt's deliveries, so none is invented.
    letters = {"ordinary": ordinary, "relayed": relayed, "independent": independent}
    delivered = {"first": ("ordinary", "relayed", "independent"), "restored": ()}.get(start, ("ordinary", "relayed"))
    for sources in mail_sources:
        assert sorted(source for source, _row in sources) == sorted(digest(msg_id) for msg_id in delivered)
        for msg_id in delivered:
            (row,) = [row for source, row in sources if source == digest(msg_id)]
            assert letters[msg_id] in row and row.startswith(history) is (start != "first")
    assert ("could not be restored" in seen[0]) is (start == "unusable")
    # That start knows no run of the lost work, so it is told of the one duty it could break unawares.
    assert ("never start a second writer over a run whose end is not confirmed" in seen[0]) is (start == "unusable")
    assert ("continued from its working checkpoint" in seen[0]) is (start == "restored")
    injections = [row["source_task_id"] for row in events.queue if row.get("type") == "task_message_injected"]
    if start == "first":
        assert injections == ["parent-task", "parent-task", "other-root"]
        assert len(ack_path.read_bytes().splitlines()) == 3
    else:
        assert injections == [] and ack_path.read_bytes() == before


def test_representative_checkpoint_io_is_measured_not_promised(tmp_path):
    """Disclosure only (owner F7): bytes and encode+replace time at ~12 MB, no threshold."""
    _ctx, limit_ctx = _loop_ctx(tmp_path)
    blob = "x" * 4000
    limit_ctx.messages = [{"role": "tool", "tool_call_id": f"c{i}", "content": blob} for i in range(3000)]
    started = time.perf_counter()
    wc.save_round(limit_ctx, "post_batch")
    elapsed = time.perf_counter() - started
    stats = limit_ctx.accumulated_usage["working_checkpoint"]
    assert stats["last_whole_bytes"] > 11_000_000, "the state is representative; its file is a skeleton over CAS parts"
    print(f"WORKING_CHECKPOINT_IO whole_bytes={stats['last_whole_bytes']} file_bytes={stats['last_bytes']} "
          f"parts={stats['parts_written']} encode_ms={stats['encode_ms']} write_ms={stats['write_ms']} total_s={elapsed:.3f}")


@pytest.mark.parametrize("start", ["first", "restored", "emptied", "unfrozen", "unusable", "busy", "busy_unattested",
                                  "helper_saved", "helper_empty", "helper_busy"])
def test_a_retry_that_restores_nothing_starts_from_the_rows_its_own_record_holds(tmp_path, monkeypatch, start):
    """#3555: attempt 2 that restores nothing builds its held rows and open relays from its own record before its first
    send; a first start and a root restore with a parked map read nothing extra. A cold helper had no preceding room
    build: join just its own held rows even with a valid parked map. The held-only read never takes its reply map."""
    from ouroboros import loop, owner_relay

    task_id, kept, relay = "t-held", {"row:1@a": {"text": "Please keep the report short."}}, {"relay-1": {"note": "inert"}}
    parked = ({"row:1@b": {"text": "Use the second draft."}}, {"relay-2": {"note": "inert too"}}) if start in (
        "restored", "helper_saved") else ({}, {})
    write_task_result(tmp_path, task_id, "running")
    previous = _registry(tmp_path, monkeypatch, task_id, 1)
    previous._ctx._held_owner_messages, previous._ctx._open_relays = dict(kept), dict(relay)
    if start in {"busy", "busy_unattested"}:
        previous._ctx._open_relays = {}  # attempt 1 closed the inherited relay's return address
    owner_relay.persist_held_state(previous._ctx)  # the record keeps what attempt 1 retained
    task = {"id": task_id}
    if start not in {"first", "busy", "busy_unattested"}:
        previous._ctx._held_owner_messages, previous._ctx._open_relays = map(dict, parked)  # its checkpoint parks another view
        wc.save_ready(SimpleNamespace(tools=previous, messages=[{"role": "user", "content": "go"}], llm_trace={"tool_calls": []},
                                     accumulated_usage={}, round_idx=1, tool_schemas=[], owner_msg_seen=set(), budget_tail="no_tool"))
        if start == "unfrozen":
            wc.checkpoint_path(tmp_path, task_id, 1).unlink()
        assert wc.attach_recovery(tmp_path, task, source_task_id=task_id, from_attempt=1,
                                  cause="worker_crash") is (start != "unfrozen")
        if start == "unusable":
            task["_working_recovery"]["from_attempt"] = 9  # identity mismatch
    registry = _registry(tmp_path, monkeypatch, task_id, 1 if start == "first" else 2)
    registry._ctx.working_recovery = task.get("_working_recovery")
    inherited = {"row:1@b": {"text": "Use the second draft."}}
    if start.startswith("helper_"):
        registry._ctx.task_metadata = {"delegation_role": "subagent"}
        assert getattr(registry._ctx, "_held_owner_messages", None) is None
    if start in {"busy", "busy_unattested"}:
        sources = {"held_owner_messages": inherited, "open_relays": dict(relay)}
        registry._ctx.task_metadata = (continuation_metadata("predecessor", sources) if start == "busy"
                                       else {"continuation": {"predecessor_task_id": "predecessor", "owner_sources": sources}})
    reads, first = [], {}
    own_state = owner_relay.owner_held_state.read_held_state

    def _read(ctx):
        reads.append(1)
        if start in ("busy", "busy_unattested", "helper_busy") and len(reads) == 1:
            return None  # the first read is unavailable, not an empty record
        return own_state(ctx)

    monkeypatch.setattr(owner_relay.owner_held_state, "read_held_state", _read)
    persists, real_persist = [], owner_relay.persist_held_state
    monkeypatch.setattr(owner_relay, "persist_held_state",  # leave the writer real; witness its invocation
                        lambda ctx: persists.append(ctx) or real_persist(ctx))
    monkeypatch.setattr("ouroboros.llm.LLMClient.chat", lambda *a, **k: pytest.fail("no provider call"))

    def dispatch(call, disposition, *, candidate_predicate=None, **kwargs):
        ctx = call.tools._ctx  # raw attributes: asking the seeder would build the very state under test
        if not first:
            snap = lambda value: None if value is None else dict(value)
            first.update(maps=(snap(getattr(ctx, "_held_owner_messages", None)), snap(getattr(ctx, "_open_relays", None))),
                         reads=len(reads))
            assert not persists, "restoring the maps must not invoke the held-map writer before the first send"
            # The real loop's pre-send save already ran. Read exactly what it parked.
            first["parked"] = tuple(map(wc.read_working(tmp_path, task_id, ctx.task_attempt)[1].get, ("held_owner_messages", "open_relays")))
        ctx._round_response_facts = {"finish_reason_present": True, "finish_reason": "stop"}
        return {"role": "assistant", "content": "done"}, 0.0

    monkeypatch.setattr(loop, "_dispatch_round_model", dispatch)
    result, _usage, _trace = loop.run_llm_loop(
        messages=[{"role": "user", "content": "go"}], tools=registry, llm=SimpleNamespace(default_model=lambda: "test-model"),
        drive_logs=tmp_path, emit_progress=lambda text, **meta: None, incoming_messages=queue.Queue(), task_id=task_id,
        drive_root=tmp_path, task_type="task", event_queue=queue.Queue())
    assert result == "done"
    held, relays = first["maps"]
    if start in {"unfrozen", "unusable"}:
        assert (held, relays) == first["parked"] == (kept, relay) and held is not kept and first["reads"]
    elif start == "first":
        assert held is None and relays is None and first["reads"] == 0  # a healthy first start builds and reads nothing
    elif start == "busy":
        assert (held, relays) == first["parked"] == ({**kept, **inherited}, {})
        assert first["reads"] == 2  # the retry settled the inherited view against its own record
    elif start == "busy_unattested":
        assert (held, relays) == first["parked"] == (kept, {}) and first["reads"] == 2
    elif start.startswith("helper_"):
        assert (held, relays) == first["parked"] == ({**parked[0], **kept}, parked[1])
        assert first["reads"] == (2 if start == "helper_busy" else 1)
    else:
        assert (held, relays) == first["parked"] == parked and first["reads"] == 0  # the checkpoint's own maps, empty ones too


def test_an_unreadable_record_keeps_a_retry_view_and_no_return_address(tmp_path, monkeypatch):
    """The inherited view stays provisional until the task's own record can be read."""
    from ouroboros import owner_relay, task_store
    from ouroboros.store import StoreError

    def unreadable(*args, **kwargs):
        raise StoreError("reader convoy")

    ctx = _registry(tmp_path, monkeypatch, "t-blind", 2)._ctx
    ctx.task_metadata = continuation_metadata("t-blind-orig", {
        "held_owner_messages": {"row:1@a": {"text": "the inherited row"}},
        "open_relays": {"r1": {"relay_id": "r1", "source": {"chat_id": 1}}}})
    monkeypatch.setattr(task_store, "read_document", unreadable)
    held = owner_relay.held_owner_messages(ctx, defer_persist=True)
    assert held == {"row:1@a": {"text": "the inherited row"}} and list(ctx._open_relays) == ["r1"]
    assert ctx._held_state_seed == {"r1"} and ctx._held_state_dirty is True
    assert owner_relay.select_return(ctx, "") == (
        {}, "RELAY_RETURN_UNRESOLVED: this start's own record could not be read; no return address is confirmed")


@pytest.mark.parametrize("saved", ["settled", "unsettled", "unbuilt_held"])
def test_a_restored_checkpoint_keeps_its_return_addresses_after_a_busy_build(tmp_path, monkeypatch, saved):
    """#3869 changes held owner rows only: a checkpoint's open relays, seed and paired flush come back exactly as
    before, also after this start's own first build could not read its record and where an unbuilt held map was left
    out. That build's seed does not follow the restore, so the record cannot reopen a relay the checkpoint had closed;
    a seed the checkpoint saved still settles against the record (one only the record held comes back)."""
    from ouroboros import owner_relay, owner_wait, task_store
    from ouroboros.store import StoreError
    from ouroboros.task_results import load_task_result

    ident = "t-returns"
    closed, kept = {"relay_id": "r1", "source": {"chat_id": 1}}, {"relay_id": "r2", "source": {"chat_id": 1}}
    write_task_result(tmp_path, ident, "running")
    previous = _registry(tmp_path, monkeypatch, ident, 1)
    if saved != "unbuilt_held":
        previous._ctx._held_owner_messages = {}
    previous._ctx._open_relays = {"r1": closed}
    owner_relay.persist_held_state(previous._ctx)  # its record still holds r1, answered before the checkpoint
    previous._ctx._open_relays = {"r2": kept}
    if saved == "unsettled":
        previous._ctx._held_state_seed = {"r2"}  # inherited while its record could not be read, never settled
    wc.save_ready(SimpleNamespace(tools=previous, messages=[{"role": "user", "content": "go"}], llm_trace={"tool_calls": []},
                                 accumulated_usage={}, round_idx=1, tool_schemas=[], owner_msg_seen=set(), budget_tail="no_tool"))
    state = wc.read_working(tmp_path, ident, 1)[1]
    assert ("held_owner_messages" in state) is (saved != "unbuilt_held") and state["open_relays"] == {"r2": kept}

    resumed = _registry(tmp_path, monkeypatch, ident, 2)
    ctx, real_read, busy = resumed._ctx, task_store.read_document, [True]

    def read_document(*args, **kwargs):
        if busy[0]:
            raise StoreError("reader convoy")
        return real_read(*args, **kwargs)

    monkeypatch.setattr(task_store, "read_document", read_document)
    owner_relay.held_owner_messages(ctx)  # the room's first build precedes the restore; its record is unreadable
    assert ctx._held_state_seed == set() and ctx._held_state_dirty is True
    busy[0] = False
    owner_wait.restore_continuation_state(resumed, state, [], {}, {}, set())
    assert ctx._open_relays == {"r2": kept} and ctx._held_state_dirty is True
    assert ctx._held_state_seed == ({"r2"} if saved == "unsettled" else None)
    answer = closed if saved == "unsettled" else kept
    assert owner_relay.select_return(ctx, "") == (answer, "")  # a first reply after the busy read, as before
    owner_relay.flush_held_state(ctx)
    assert load_task_result(tmp_path, ident)["open_relays"] == {answer["relay_id"]: answer}


@pytest.mark.parametrize("saved", ["settled", "unsettled"])
@pytest.mark.parametrize("late_read", ["available", "unavailable"])
def test_a_cold_helper_s_late_held_map_keeps_its_restored_return_addresses(tmp_path, monkeypatch, saved, late_read):
    """A native child builds no held map with its room, and its checkpoint omits an unbuilt one. After a restore whose
    own read found no held rows, the first ordinary reader builds that map late: its rows join, while the checkpoint's
    open relays, seed and flush stay as restored, with no settle or write of its own. The next persist and the first
    reply then follow the restored seed exactly as a restore that installed a map did."""
    from ouroboros import owner_held_state, owner_relay, owner_wait, task_store
    from ouroboros.store import StoreError
    from ouroboros.task_results import load_task_result

    ident = "t-cold-returns"
    closed, kept = {"relay_id": "r1", "source": {"chat_id": 1}}, {"relay_id": "r2", "source": {"chat_id": 1}}
    inherited = {"row:1@2026-11-28T08:00:00+00:00#0123456789ab": {"text": "Keep the legend short."}}
    write_task_result(tmp_path, ident, "running")
    previous = _registry(tmp_path, monkeypatch, ident, 1)
    previous._ctx.task_metadata = {"delegation_role": "subagent"}
    previous._ctx._open_relays = {"r1": closed}
    owner_relay.persist_held_state(previous._ctx)  # its record holds r1 and no held rows: this helper built none
    previous._ctx._open_relays = {"r2": kept}
    if saved == "unsettled":
        previous._ctx._held_state_seed = {"r2"}
    wc.save_ready(SimpleNamespace(tools=previous, messages=[{"role": "user", "content": "go"}], llm_trace={"tool_calls": []},
                                 accumulated_usage={}, round_idx=1, tool_schemas=[], owner_msg_seen=set(), budget_tail="no_tool"))
    state = wc.read_working(tmp_path, ident, 1)[1]
    assert "held_owner_messages" not in state and state["open_relays"] == {"r2": kept}

    resumed = _registry(tmp_path, monkeypatch, ident, 2)
    ctx, real_read, busy = resumed._ctx, task_store.read_document, [False]
    ctx.task_metadata = {"delegation_role": "subagent",
                         **continuation_metadata("t-cold-orig", {"held_owner_messages": inherited})}

    def read_document(*args, **kwargs):
        if busy[0]:
            raise StoreError("reader convoy")
        return real_read(*args, **kwargs)

    monkeypatch.setattr(task_store, "read_document", read_document)
    owner_wait.restore_continuation_state(resumed, state, [], {}, {}, set())
    seed = {"r2"} if saved == "unsettled" else None
    assert owner_held_state.capture_held_rows(ctx) == {} and (ctx._held_state_seed, ctx._held_state_dirty) == (seed, True)
    busy[0] = late_read == "unavailable"
    assert owner_relay.held_owner_messages(ctx) == inherited  # the later ordinary reader builds the map
    busy[0] = False
    assert ctx._open_relays == {"r2": kept} and (ctx._held_state_seed, ctx._held_state_dirty) == (seed, True)
    record = load_task_result(tmp_path, ident)
    assert record["open_relays"] == {"r1": closed} and "held_owner_messages" not in record  # nothing settled or written
    answer = closed if saved == "unsettled" else kept
    assert owner_relay.select_return(ctx, "") == (answer, "")  # the first reply, by the restored seed
    owner_relay.flush_held_state(ctx)
    record = load_task_result(tmp_path, ident)
    assert record["open_relays"] == {answer["relay_id"]: answer} and record["held_owner_messages"] == inherited


@pytest.mark.parametrize("answer", ["older", "revised", "none"])
def test_an_elapsed_deadline_names_the_recovered_clarification_only_for_an_older_answer(tmp_path, monkeypatch, answer):
    """No request follows an elapsed deadline either way. An answer prepared after recovered owner input, stale since
    for other evidence, is not reported as unrevised, nor is a recovery that found no prepared answer at all: the
    ordinary deadline notice ends those runs. Either notice stands over the prepared answer where there is one."""
    from datetime import datetime, timedelta, timezone

    from ouroboros.loop_completion_schema import drain_before_completion
    from ouroboros.loop_round_limits import _maybe_deadline_local_finalize
    from tests.test_delivery_forced_finalization import _arm_latch_with_candidate, _forced_test_context

    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    ctx = registry._ctx
    if answer == "none":
        def drain(*_args, owner_ctx, **_kwargs):  # the restored drain's own facts: newer owner input, nothing prepared
            owner_ctx._delivery_evidence_revision = owner_ctx._restored_owner_revision = 1
            return {"restored_owner_input_changed": True}

        drain_before_completion(registry, limit_ctx, pending_candidate=False, drain=drain)
        assert ctx._restored_owner_revision is None and ctx._delivery_evidence_revision == 1
    else:
        if answer == "revised":
            ctx._delivery_evidence_revision = ctx._restored_owner_revision = 1
        candidate = _arm_latch_with_candidate(loop, registry, limit_ctx, trace, text="The chart title is blue.")
        if answer == "older":
            ctx._restored_owner_revision = candidate.evidence_revision + 1
        ctx._delivery_evidence_revision = candidate.evidence_revision + 1  # newer evidence: the answer is stale
    ctx.task_metadata["deadline_at"] = (datetime.now(timezone.utc) - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **_k: pytest.fail("no request after the deadline"))
    text, usage, _trace = _maybe_deadline_local_finalize(limit_ctx, registry)
    assert usage["reason_code"] == "deadline_local"
    line = ("⚠️ The task stopped before it could revise its answer using your recovered clarification." if answer == "older"
            else "⚠️ Task reached its deadline; local finalization produced no answer.")
    saved = "\n\nThe last complete answer, written before the work last changed:\n\n> The chart title is blue."
    assert text == line + saved * (answer != "none") and usage["terminal_origin"] == "host_notice"


@pytest.mark.parametrize("recovered", [False, True])
def test_a_forced_draft_repeating_a_stale_answer_is_its_own_only_after_recovered_input(tmp_path, monkeypatch, recovered):
    """An ordinary forced reply whose words repeat a stale retained answer keeps the existing stale-evidence disposition.
    After recovered owner input the same unfinished reply is this rail's own draft, kept byte for byte as nonfinal."""
    from tests.test_delivery_forced_finalization import _forced_test_context

    words = "The chart title is blue."
    loop, registry, limit_ctx, trace = _forced_test_context(tmp_path)
    ctx = registry._ctx
    candidate = loop._replace_delivery_candidate(registry, limit_ctx, trace, words, control="replace")
    if recovered:
        ctx._restored_owner_revision = candidate.evidence_revision + 1
    ctx._delivery_evidence_revision = candidate.evidence_revision + 1  # newer evidence: the retained answer is stale
    reply = {"role": "assistant", "content": words, "tool_calls": [
        {"id": "more", "type": "function", "function": {"name": "chat_history", "arguments": "{}"}}]}
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **_k: (reply, 0.0))
    text, usage, returned = loop._forced_final_answer(limit_ctx, prompt="finalize", fallback_text="fallback",
                                                      reason_code="round_limit")
    assert text == words and usage.get("terminal_origin") != "model_final"
    if recovered:
        assert returned["forced_finalization"]["source"] == "forced_model_incomplete"
        assert "out of date" not in usage.get("terminal_host_notice", "")
    else:
        assert returned["forced_finalization"]["source"] == "forced_model_incomplete_stale_evidence_resume_required"
        assert "⚠️ This answer was written at an earlier step of the work. The answer may be out of date" in usage[
            "terminal_host_notice"], "the same evidence at a newer step: neither a change nor a gap"
        assert ctx._delivery_candidate.acceptance_binding["stale_evidence"] is True


@pytest.mark.parametrize("tail", ["candidate", "post_batch"])
@pytest.mark.parametrize(("mail", "mode"), [
    ("carried", "prebuilt"), ("carried", "prebuilt_busy"), ("direct_reply", "prebuilt"),
    ("carried", "cold_helper"), ("carried", "elapsed"),
    ("carried", "mixed_presence"), ("carried", "reserve_draft"), ("carried", "reserve_same_words"),
    ("carried", "healthy_then_elapsed"), ("carried", "ordinary_draft"), ("carried", "ordinary_same_words"),
    ("carried", "ordinary_block_draft"),
    ("carried", "ordinary_supervisor"), ("carried", "ordinary_then_textless"),
    ("carried", "ordinary_then_cut"), ("carried", "ordinary_then_visible_cut"), ("carried", "ordinary_then_new_owner"),
])
def test_restored_answer_observes_new_owner_clarification(tmp_path, monkeypatch, tail, mail, mode):
    """A newer exact held source and its typed mail stand apart from an older prepared answer. At the deadline a reply
    written after that input stays the unfinished draft it is, word for word even where it repeats the older answer,
    and a deadline that passes during a later round buys no further request."""
    from copy import deepcopy
    from hashlib import sha256

    from ouroboros import chat_chain, dialogue_store, loop, owner_held_state, owner_relay, task_store, usage_accounting
    from ouroboros.chat_uploads import store_upload
    from ouroboros.llm_attempt import _physical_candidate
    from ouroboros.llm_messages import project_wire_messages
    from ouroboros.loop_delivery import DeliveryCandidate, completion_observation
    from ouroboros.loop_messages import _extract_plain_text_from_content
    from ouroboros.owner_mailbox import acknowledged_task_message_ids
    from ouroboros.store import StoreError
    from ouroboros.task_results import load_task_result
    from ouroboros.tools.control_runtime import stage_completion_request
    from supervisor.task_reaper import request_finalization_grace
    from tests.test_context_fit_v664 import _plan

    ident, original, revised = "chart-draft", "The title is violet.", "The title is blue."
    words = "Use «Синяя таблица» as the title.\nKeep the rows in their current order."
    first = _registry(tmp_path, monkeypatch, ident, 1)
    write_task_result(tmp_path, ident, "running")
    messages = _plan().messages_for("max") + [{"role": "user", "content": "Prepare a compact chart."}]
    trace = {"tool_calls": []}
    if tail == "candidate":
        first._ctx._delivery_candidate = DeliveryCandidate(original, sha256(original.encode()).hexdigest(), 1, 0, "", {})
    else:
        arguments = {"action": "finish", "answer": original}
        first._ctx._completion_observation = completion_observation(first._ctx, trace)
        receipt = stage_completion_request(first._ctx, arguments)
        assert json.loads(receipt)["status"] == "completion_requested"
        messages += [{"role": "assistant", "tool_calls": [{"id": "finish-chart", "type": "function", "function": {
            "name": "finish_task", "arguments": json.dumps(arguments)}}]},
            {"role": "tool", "tool_call_id": "finish-chart", "content": receipt}]
    if mode == "mixed_presence":
        first._ctx._presence_completion = {"outcome": "message", "message": original}
    first._ctx._held_owner_messages, first._ctx._open_relays = {}, {}
    assert wc.save_round(SimpleNamespace(tools=first, messages=messages, llm_trace=trace, accumulated_usage={},
        round_idx=1, tool_schemas=[], owner_msg_seen=set(), budget_tail="tool" if tail == "post_batch" else "no_tool"), tail)

    # An actual local ingress and host carriage. The first worker retained the source but stopped before a ready save.
    _path, document = store_upload(b"item,count\nblue,3\n", "chart-values.csv", data_dir=tmp_path)
    selected_text = "the chart title"
    target = {"chat_id": 1, "direction": "out", "ts": "2026-11-28T08:01:00+00:00",
              "text": "Choose the chart title before export."}
    dialogue_store.append(tmp_path, "chat", target)
    target_address = owner_relay.owner_row_address(target)
    row = {"chat_id": 1, "direction": "in", "ts": "2026-11-28T08:02:00+00:00", "text": words,
           "client_message_id": "chart-title-update", "attachments": [document],
           "reply_to": {"address": target_address, "excerpt": {"text": selected_text, "start_utf16": 7}}}
    dialogue_store.append(tmp_path, "chat", row)
    address = owner_relay.owner_row_address(row)
    direct = mail == "direct_reply"
    relay_id = f"work-reply:{address}" if direct else f"carry:{address}"
    entry, fresh = owner_relay.write_relay(tmp_path, ident, relay_id=relay_id, note="", chat_id=1,
        teller_task_id="" if direct else "fixture-parent", quotes=[owner_relay.owner_quote(tmp_path, row, address=address)],
        canonical_root=tmp_path, **({"work_reply": True} if direct else {"host_carried": {"went_to": ""}}))
    assert fresh
    controls = loop._drain_incoming_messages(deepcopy(messages), queue.Queue(), tmp_path, ident, None, set(),
        owner_ctx=first._ctx, defer_content_ack=True)
    assert controls.get("owner_carried_addressed", []) == ([] if direct else [address])
    captured_only = not direct and mode in {"prebuilt", "prebuilt_busy"}
    if captured_only:
        captured = owner_relay.captured_selection(tmp_path, row)
        assert captured["text"] == target["text"] and "_owner_reply_target" not in entry["owner_rows"][0]
        owner_relay.retain_owner_message(first._ctx, {**row, "_owner_reply_target": captured}, source_root=tmp_path)
    held = load_task_result(tmp_path, ident)["held_owner_messages"][address]
    if captured_only:
        assert held["_owner_reply_target"] == captured
    assert entry["msg_id"] not in acknowledged_task_message_ids(tmp_path, ident, attempt_key=1)
    if mode == "mixed_presence":
        from ouroboros.dialogue_provenance import recorded_author
        from ouroboros.owner_mailbox import PROVENANCE_AGENT_NOTE, write_task_message

        assert write_task_message(tmp_path, "The legend is ready.", ident, source_task_id="",
                                  provenance=PROVENANCE_AGENT_NOTE, agent_note={"author": recorded_author("Chart agent"),
                                  "row_address": "row:1@2026-11-28T08:03:00+00:00#0123456789ab"})
        monkeypatch.setattr("ouroboros.presence_context.presence_send_record", lambda *_: {
            "sent": ["The draft chart was sent."], "uncertain": 1, "partial": False, "actions": [],
        })
    retry = {"id": ident}
    assert wc.attach_recovery(tmp_path, retry, source_task_id=ident, from_attempt=1, cause="worker_crash")
    resumed = _registry(tmp_path, monkeypatch, ident, 2)
    resumed._ctx.working_recovery = retry["_working_recovery"]
    if mode == "cold_helper":
        resumed._ctx.task_metadata = {"delegation_role": "subagent"}
        assert owner_held_state.capture_held_rows(resumed._ctx) == {}
    elif captured_only:
        reads, read_held_state = [], owner_held_state.read_held_state

        def read_own(ctx):
            assert ctx is resumed._ctx
            reads.append(ctx.task_id)
            return read_held_state(ctx)

        def busy_record(root, task_id):
            assert root == tmp_path and task_id == ident
            raise StoreError("fixture: the task record is busy during prebuild")

        monkeypatch.setattr(owner_held_state, "read_held_state", read_own)
        with monkeypatch.context() as prebuild:
            if mode == "prebuilt_busy":
                prebuild.setattr(task_store, "read_document", busy_record)
            live_held = owner_relay.held_owner_messages(resumed._ctx)  # the root's pre-loop builder
        assert live_held == ({} if mode == "prebuilt_busy" else {address: held})
        assert reads == [ident] * (2 if mode == "prebuilt_busy" else 1)
        resolve_row = chat_chain.resolve_row
        # The original reply target isn't available when building the recovery request. The pending frame names
        # the selection, but only the same work's own read can supply the whole captured source.
        monkeypatch.setattr(chat_chain, "resolve_row", lambda root, address, **kwargs: (
            (None, {}) if address == target_address else resolve_row(root, address, **kwargs)))
    else:
        assert owner_relay.held_owner_messages(resumed._ctx, defer_persist=True) == {address: held}
    from datetime import datetime, timedelta, timezone

    clock = [datetime.now(timezone.utc)]
    ordinary_drafts = {
        "ordinary_draft": "  Заголовок — «Синяя таблица».\nПорядок строк ещё проверяю.\n",
        "ordinary_block_draft": "  Заголовок — «Синяя таблица».\nПорядок строк ещё проверяю.\n",
        "ordinary_same_words": original,
        "ordinary_supervisor": "  Заголовок изменён.\nЭкспорт CSV ещё не готов.\n",
    }
    followup = mode.startswith("ordinary_then_")
    ordinary = mode in ordinary_drafts or followup
    cut = mode in {"ordinary_then_cut", "ordinary_then_visible_cut"}
    elapsed_during_round = mode == "healthy_then_elapsed" or ordinary
    if mode == "elapsed":
        resumed._ctx.task_metadata = {"deadline_at": "2026-11-28T08:10:00Z"}
        monkeypatch.setattr(loop, "utc_now", lambda: datetime(2026, 11, 28, 8, 11, tzinfo=timezone.utc))
    elif mode.startswith("reserve") or elapsed_during_round:
        resumed._ctx.task_metadata = {"deadline_at": (clock[0] + timedelta(
            seconds=90 if mode.startswith("reserve") else 900)).strftime("%Y-%m-%dT%H:%M:%SZ")}
        monkeypatch.setattr(loop, "utc_now", lambda: clock[0])
    reserve_drafts = {"reserve_draft": "The title is blue; the row order still needs a check.", "reserve_same_words": original}
    draft = {**reserve_drafts, **ordinary_drafts}.get("ordinary_draft" if followup else mode, revised)
    if direct:
        # An isolated author with no outbound tool can read the Reply and finish its local result.
        # The open return stays as the existing Reply path put it; no test answer is transmitted.
        resumed._ctx.task_contract = {"disabled_tools": ["send_user_message"]}

    sent, events, incoming = [], queue.Queue(), queue.Queue()
    later_words = "Use a green title instead."
    reasoning = "Fixture: hidden chart reasoning."
    cut_draft = "  Синие строки готовы.\nПроверяю CSV…\n"
    expected_calls = 2 if followup else 1
    monkeypatch.setattr("ouroboros.llm.LLMClient.chat", lambda *_a, **_kw: pytest.fail("no real provider call"))

    class Provider:
        def default_model(self):
            return "same-model"

        def chat(self, **kwargs):
            assert mode != "elapsed", "an elapsed deadline must not buy another model request"
            usage_accounting.adopt_physical_attempt_capture(None)
            sent.append(deepcopy(kwargs["messages"]))
            assert len(sent) <= expected_calls, "expiry buys no further request"
            assert resumed._ctx._completion_request is None and resumed._ctx._completion_selected is None
            if captured_only:
                assert resumed._ctx._held_owner_messages is live_held
                assert reads == [ident] * (3 if mode == "prebuilt_busy" else 1)
            second = len(sent) == 2
            reply = {"content": "" if second or mode == "healthy_then_elapsed" else draft}
            if mode == "ordinary_block_draft":
                title, rows = draft.split("\n", 1)
                reply["content"] = [
                    {"type": "text", "text": title + "\n"},
                    {"thought": True, "text": "FINAL ANSWER: internal chart reasoning\n"},
                    {"text": rows},
                ]
            usage = {"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.0, "provider": "openai"}
            if mode in reserve_drafts or elapsed_during_round:  # still asking for a tool: not a finished answer
                reply["tool_calls"] = [{"id": "last-read" if second else "more", "type": "function",
                                        "function": {"name": "chat_history", "arguments": "{}"}}]
            if second:
                reply["reasoning"] = reasoning
                if cut:
                    usage["response_finish_reason"] = "length"
                if mode == "ordinary_then_visible_cut":
                    reply["content"] = [{"type": "thinking", "text": reasoning}, {"type": "text", "text": cut_draft}]
                if mode == "ordinary_then_new_owner":
                    incoming.put(later_words)
            if elapsed_during_round and (second or not followup):
                clock[0] += timedelta(seconds=960)  # the ordinary call answers just before its loop next checks expiry
            if mode == "ordinary_supervisor":
                assert request_finalization_grace(tmp_path, ident, "deadline", chat_id=1,
                                                  stamp=int(clock[0].timestamp()), quiet=True)
            return reply, usage

    result, usage, trace = loop.run_llm_loop(messages=_plan().messages_for("max"), tools=resumed, llm=Provider(),
        drive_logs=tmp_path, emit_progress=lambda _text, **_meta: None, incoming_messages=incoming,
        task_id=ident, drive_root=tmp_path, task_type="task", event_queue=events)
    assert resumed._ctx._held_owner_messages[address] == held
    if mode in {"elapsed", "healthy_then_elapsed"}:
        assert len(sent) == (mode != "elapsed") and "using your recovered clarification.\n\nThe last complete" in result
        assert result.endswith(":\n\n> " + original.replace("\n", "\n> "))  # quoted: no answer to the clarification
        assert usage["reason_code"] == "deadline_local" and usage["terminal_origin"] == "host_notice"
        assert not any(record.get("type") == "send_message" for record in events.queue)
        return
    if followup:
        assert reasoning not in result
        replies = {row["tool_call_id"]: row["content"] for row in resumed._ctx.messages if row.get("role") == "tool"}
        on_page = words.replace("\n", "\n  ")  # a history page indents every line of a row's text
        assert on_page in replies["more"]
        assert ("NOT STARTED" if cut else on_page) in replies["last-read"]
        if cut:
            from ouroboros.tool_result_record import TOOL_RESULT_RECORD_KEY

            refusal = next(row for row in resumed._ctx.messages if row.get("tool_call_id") == "last-read")
            assert refusal[TOOL_RESULT_RECORD_KEY]["facts"]["code"] == "output_limit_cut"
            assert len(trace["tool_calls"]) == 1  # the first read ran; the cut batch never reached the executor
    if ordinary:
        supervisor_expired = mode == "ordinary_supervisor"
        assert usage["reason_code"] == ("finalization_grace" if supervisor_expired else "deadline_local")
        assert usage["execution_status"] == "failed"
        if mode == "ordinary_then_new_owner":
            assert any(row.get("role") == "user" and later_words in str(row.get("content")) for row in resumed._ctx.messages)
            assert usage["terminal_origin"] == "host_notice" and "recovered clarification" in result
            assert draft not in result and result.endswith(":\n\n> " + original.replace("\n", "\n> "))
        else:
            expected_draft = cut_draft if mode == "ordinary_then_visible_cut" else draft
            assert result == expected_draft and usage["terminal_origin"] == "host_salvage"
            final = trace["forced_finalization"]
            assert final["source"] == ("finalization_grace_window_elapsed" if supervisor_expired else "model_wait_control")
            assert final["degraded"] is True
            assert final["candidate_sha256"] == sha256(expected_draft.encode()).hexdigest()
            binding = trace["delivery_candidate"]["acceptance_binding"]
            assert binding["acceptance_status"] == "unaccepted" and binding["authoritative"] is False
            if mode == "ordinary_block_draft":
                assert "best_valid_final_answer" not in trace
    elif mode in reserve_drafts:
        assert result == reserve_drafts[mode] and trace["forced_finalization"]["source"] == "forced_model_incomplete"
        assert usage.get("terminal_origin") != "model_final" and "out of date" not in usage.get("terminal_host_notice", "")
    else:
        assert result == revised
    assert len(sent) == expected_calls
    # The request kept my human's input stamp on its canonical rows; the send copies built from it carry none.
    assert any(owner_held_state.OWNER_INPUT_STAMP_KEY in row for row in sent[0])
    projected = project_wire_messages(sent[0])
    for send_copy in (projected, _physical_candidate({"messages": sent[0]})["messages"]):
        assert all(owner_held_state.OWNER_INPUT_STAMP_KEY not in row for row in send_copy)
    rendered = "\n".join(_extract_plain_text_from_content(message.get("content")) for message in projected)
    assert rendered.count(words) == 1
    assert rendered.count("Completion held: new words for this work arrived after this answer was prepared (shown above). "
                          "The answer was not sent.") == 1
    if mode == "mixed_presence":
        assert rendered.count("The legend is ready.") == rendered.count("[PRESENCE_FINISH_NOT_ACCEPTED]") == 1
        assert 'Sends confirmed for this task so far: "The draft chart was sent."' in rendered
        assert "1 more part(s) have an uncertain outcome" in rendered
        holds = [event["data"] for event in events.queue if event.get("type") == "log_event"
                 and event["data"].get("checkpoint_kind") == "completion_held"
                 and event["data"].get("reason") == "owner_input_changed"]
        assert [hold["origin"] for hold in holds] == ["resume" if tail == "candidate" else "selection"]
    assert f"handle {address}]\n{words}" in rendered
    assert target_address in rendered and selected_text in rendered and "chart-values.csv" in rendered
    if captured_only:
        assert target["text"] in rendered
    from ouroboros.artifacts import task_artifact_dir_path

    staged = task_artifact_dir_path(tmp_path, ident, create=False) / "attachments"
    assert any(file.read_bytes() == b"item,count\nblue,3\n" for file in staged.glob("*chart-values.csv"))
    assert load_task_result(tmp_path, ident)["held_owner_messages"][address] == held
    assert set(resumed._ctx._open_relays) == ({relay_id} if direct else set())
    if direct:
        assert [row["content"] for row in resumed._ctx._owner_directives if row.get("msg_id") == address] == [words]
    assert not any(record.get("type") == "send_message" for record in events.queue)


@pytest.mark.parametrize("card", [False, True])
def test_context_carriage_does_not_void_the_restored_completion_selection(tmp_path, monkeypatch, card):
    from ouroboros import dialogue_store, owner_held_state, owner_relay
    from ouroboros.loop_completion_schema import drain_before_completion
    from ouroboros.loop_delivery import completion_observation
    from ouroboros.owner_quiz import quiz_answer_frame
    from ouroboros.tools.control_runtime import stage_completion_request

    ident = "chart-reader"
    registry = _registry(tmp_path, monkeypatch, ident, 2)
    write_task_result(tmp_path, ident, "running")
    messages, incoming, trace = [], queue.Queue(), {"tool_calls": []}
    ctx = registry._ctx
    ctx._open_relays = {}
    ctx._completion_observation = completion_observation(ctx, trace)
    stage_completion_request(ctx, {"action": "finish", "answer": "The chart is ready."})
    staged = ctx._completion_request
    assert staged

    words = "I prefer the dark theme."
    row = {"chat_id": 1, "direction": "in", "ts": "2026-11-28T08:00:00Z", "text": words}
    if card:
        quiz = {"quiz_id": "palette", "task_id": "chart-asker", "question": "Which theme should the chart use?",
                "state": "answered", "answered_index": 0, "options": ["Dark"], "comment": words}
        row.update(direction="system", source="owner_quiz_answer", type="quiz_answer", task_id="chart-asker",
                   client_message_id="quiz_answer:chart-asker:palette", quiz=quiz, text=quiz_answer_frame(quiz, 0, words))
    dialogue_store.append(tmp_path, "chat", row)
    address = owner_relay.owner_row_address(row)
    held = {**row, "carried": {"went_to": "", "handled_by_source_room": True}}
    owner_held_state.restore_held_rows(ctx, {"task_id": ident, "held_owner_messages": {address: held}})
    assert owner_relay.write_relay(tmp_path, ident, relay_id=f"carry-context:{address}", note="", chat_id=1,
        teller_task_id="fixture-parent", quotes=[owner_relay.owner_quote(tmp_path, row, address=address)],
        canonical_root=tmp_path, host_carried={"went_to": "", "handled_by_source_room": True})[1]
    controls = drain_before_completion(registry, SimpleNamespace(messages=messages, incoming_messages=incoming,
        drive_root=tmp_path, status_drive_root=tmp_path, task_id=ident, root_task_id=ident, event_queue=None,
        owner_msg_seen=set(), llm_trace=trace), pending_candidate=False)
    assert ctx._completion_selected is staged and not controls.get("owner_carried_addressed")
    assert ctx._delivery_candidate.full_text == "The chart is ready." and ctx._completion_request is None
    frame = "\n".join(str(item.get("content") or "") for item in messages)
    delivered = [item for item in messages if owner_held_state.OWNER_INPUT_STAMP_KEY in item]
    assert len(delivered) == 1 and delivered[0][owner_held_state.OWNER_INPUT_STAMP_KEY][1] is False
    assert "the source room handles the answer; context only" in frame
    assert frame.partition("\n[Host question frame]")[0].count(words) == 1
    if card:
        assert "Which theme should the chart use?" in frame and "chart-asker" in frame
    assert owner_held_state.standing(ctx._held_owner_messages[address]) == 0


def test_restored_own_chat_mail_is_not_replaced_by_its_context_copy(tmp_path, monkeypatch):
    from ouroboros import dialogue_store, loop, owner_held_state, owner_relay
    from ouroboros.owner_mailbox import write_owner_message

    ident = "chart-writer"
    registry = _registry(tmp_path, monkeypatch, ident, 2)
    write_task_result(tmp_path, ident, "running")
    ctx = registry._ctx
    ctx._open_relays = {}
    owner_held_state.restore_held_rows(ctx, {"task_id": ident, "held_owner_messages": {}})
    target = {"chat_id": 1, "ts": "2026-11-28T08:00:01Z", "direction": "out", "text": "Keep the chart labels."}
    dialogue_store.append(tmp_path, "chat", target)
    reply = {"address": owner_relay.owner_row_address(target), "excerpt": {"text": "the chart labels", "start_utf16": 5}}
    words = "Use full month names."
    row = {"chat_id": 1, "direction": "in", "ts": "2026-11-28T08:00:02Z", "text": words,
           "client_message_id": "chart-own-accepted", "reply_to": reply}
    dialogue_store.append(tmp_path, "chat", row)
    source, _ = owner_relay.owner_row_source(row)
    address = owner_relay.owner_row_address(row)
    assert write_owner_message(tmp_path, words, ident, client_message_id=row["client_message_id"],
                              origin_message_ref=source, reply_reference=reply)
    assert owner_relay.write_relay(tmp_path, ident, relay_id=f"carry-context:{address}", note="", chat_id=1,
        teller_task_id="fixture-parent", quotes=[owner_relay.owner_quote(tmp_path, row, address=address)],
        canonical_root=tmp_path, host_carried={"went_to": "source-room", "context_only": True})[1]
    messages = []
    controls = loop._drain_incoming_messages(messages, queue.Queue(), tmp_path, ident, None, set(), owner_ctx=ctx)
    held = ctx._held_owner_messages[address]
    assert held[owner_held_state.DIRECT] is True and "carried" not in held
    assert held["_owner_reply_target"]["text"] == target["text"]
    assert controls["restored_owner_input_changed"] and not controls.get("owner_carried_addressed")
    assert sum(str(m["content"]).count(words) for m in messages) == 1 and not ctx._open_relays


def test_a_held_question_wait_continues_through_its_own_reader_after_quit_and_resume(tmp_path, monkeypatch):
    """Parent 2026-10-08: a REAL question park → application stop → actual boot restore
    → Resume → the real loop. The wait's own continuation source is named as such
    (``source_kind=owner_wait``, bound to its ``wait_id``), never posing as a rolling
    state; the consumed wait reads ``resumed`` (an answer is still accepted)."""

    from ouroboros import loop
    from ouroboros.owner_wait import checkpoint_owner_wait, set_owner_wait
    from supervisor.events_budget import HOLD_SAVED_WORK, budget_hold_fact
    from tests._budget_pause_exact_helpers import _install_queue
    from tests.test_context_fit_v664 import _plan
    from tests.test_loop_transport_wait import _loop_kwargs
    from tests.test_restart_retention import _pool_events

    monkeypatch.setattr("ouroboros.llm.LLMClient.chat", lambda *a, **k: pytest.fail("no provider call"))
    queue_mod, state_mod, workers = _install_queue(tmp_path, monkeypatch)
    _pool_events(workers, monkeypatch)
    write_task_result(tmp_path, "asker", "running", chat_id=0, root_task_id="asker")
    asker = _registry(tmp_path, monkeypatch, "asker", 1)
    asker._ctx._owner_wait_requested = "quiz-1"
    messages = _plan().messages_for("max") + [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "ask", "type": "function", "function": {"name": "ask_owner", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "ask", "content": "Question posted; waiting for the owner"}]
    wait = checkpoint_owner_wait(asker._ctx, messages, {"tool_calls": []}, {"cost": 1.0}, 5, [], set())
    set_owner_wait(tmp_path, "asker", {**wait, "state": "waiting"})
    workers.RUNNING["asker"] = {"task": {"id": "asker", "type": "task", "chat_id": 0, "root_task_id": "asker",
                                         "_attempt": 1}, "worker_id": 0, "attempt": 1, "owner_wait": wait}
    workers.kill_workers(force=True, terminal_status="cancelled", result_reason="Server shutdown.",
                         stop_source="server_shutdown", retain_saved_work=True)
    workers.PENDING[:] = []
    workers.RUNNING.clear()
    queue_mod.restore_pending_from_snapshot()

    [row] = [task for task in workers.PENDING if task["id"] == "asker"]
    assert budget_hold_fact(row)["reason"] == HOLD_SAVED_WORK
    handoff = row["_working_recovery"]
    assert handoff["source_kind"] == wc.SOURCE_OWNER_WAIT and handoff["wait_id"] == wait["wait_id"]
    monkeypatch.setattr(state_mod, "budget_remaining", lambda *_a, **_k: 5.0)
    assert queue_mod.resume_budget_paused_task("asker")["ok"]

    registry = _registry(tmp_path, monkeypatch, "asker", row["_attempt"])
    registry._ctx.working_recovery = handoff
    seen = []

    def dispatch(call, disposition, *, candidate_predicate=None, **kwargs):
        seen.extend(call.messages)
        return {"role": "assistant", "content": "Continued after the stop", "tool_calls": []}, 0.0

    monkeypatch.setattr(loop, "_dispatch_round_model", dispatch)
    kwargs = _loop_kwargs(tmp_path, registry, [])
    kwargs["task_id"] = "asker"
    result, _usage, _trace = loop.run_llm_loop(**kwargs)
    assert result == "Continued after the stop"
    contents = [str(item.get("content") or "") for item in seen]
    assert "Question posted; waiting for the owner" in contents
    notice = next(text for text in contents if "continued from its working checkpoint" in text)
    assert "owner_wait" in notice and "that question stays open" in notice
    stored = read_result(tmp_path, "asker")["owner_wait"]
    assert stored["wait_id"] == wait["wait_id"] and stored["state"] == "resumed"


@pytest.mark.parametrize("new_id", [False, True])
def test_s3_integration_pin_working_recovery_restores_its_saved_cost_ceiling(tmp_path, monkeypatch, new_id):
    """INTEGRATION PIN (S3 money seam, parent 2026-10-08). A working recovery must restore
    its SAVED cost ceiling through the common ``task_pacing.restore_cost_ceiling(ctx, saved)``
    (the restore the owner-wait and budget-pause continuations use), assign
    ``ctx._cost_ceiling`` and return it from ``loop._resume_continuation`` — an explicit
    saved point (7) stays 7 although the wallet changed. Skipped while this baseline
    lacks S3's symbol; no S3 code is copied here."""
    from types import SimpleNamespace as NS

    from ouroboros import loop, task_pacing

    if not hasattr(task_pacing, "restore_cost_ceiling"):
        pytest.skip("S3 task_pacing.restore_cost_ceiling is not in this baseline: wire it at integration")
    from tests.test_context_fit_v664 import _plan

    write_task_result(tmp_path, "t-wait", "running")
    dead = _registry(tmp_path, monkeypatch, "t-wait", 1)
    dead._ctx._cost_ceiling = task_pacing.CostCeiling(state="active", ceiling_usd=7.0, basis="explicit_saved")
    limit = NS(tools=dead, messages=_plan().messages_for("max"), llm_trace={"tool_calls": []},
               accumulated_usage={"cost": 1.0}, round_idx=3, tool_schemas=[], owner_msg_seen=set(),
               budget_tail="tool")
    wc.save_round(limit, "post_batch")
    task: dict = {"id": "t-wait"}
    assert wc.attach_recovery(tmp_path, task, source_task_id="t-wait", from_attempt=1, cause="worker_crash")
    task_id = "t-retry" if new_id else "t-wait"
    if new_id:
        write_task_result(tmp_path, task_id, "running")
    registry = _registry(tmp_path, monkeypatch, task_id, 2)
    registry._ctx.task_contract = {"budget_profile": {"cost_hard_stop_pct": 50}}
    registry._ctx.working_recovery = task["_working_recovery"]
    saved = wc.load_recovery(registry._ctx)
    fresh = task_pacing.CostCeiling(state="active", ceiling_usd=3.0, basis="current_wallet")
    route = ("same-model", "high", False, "max", 0, registry._ctx.context_fit_plan)
    resumed = loop._resume_continuation(registry, ({}, {}, saved), [], {}, {}, set(), route, fresh, 1.0)
    assert resumed[6].ceiling_usd == 7.0 and registry._ctx._cost_ceiling is resumed[6]


@pytest.mark.parametrize("writer", ["working", "owner_wait"])
def test_verified_new_id_restores_the_predecessors_legacy_context_exposure(tmp_path, monkeypatch, writer):
    from ouroboros import owner_wait
    from ouroboros.model_send_seal import persist_physical_candidate
    from ouroboros.tools.compact_context import record_context_view

    ctx = _registry(tmp_path, monkeypatch, "t-wait", 1)._ctx
    messages = [{"role": "user", "content": "Check the saved result."},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "done", "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path":"notes.txt"}'}}]},
                {"role": "tool", "tool_call_id": "done", "content": "Exact synthetic result."}]
    saved = persist_physical_candidate(tmp_path, task_id=ctx.task_id, attempt_id="old-send",
                                      candidate={"messages": messages}, candidate_facts={})
    capture = SimpleNamespace(candidate_manifest_ref=saved["manifest_ref"], attempt_id="old-send")
    record_context_view(ctx, messages, [], physical_capture=capture)
    proven = ctx._last_context_observation["exposed_units"]
    assert proven
    # Before this correction's observation version, recovery rechecks the sent
    # evidence, not the previously (possibly under-)credited unit list.
    del ctx._last_context_observation["exposure_version"]
    ctx._last_context_observation["exposed_units"] = []
    ctx._inspected_context_view = dict(ctx._last_context_observation)
    ctx._pending_compaction = {"observed": dict(ctx._last_context_observation)}

    state = json.loads(json.dumps(owner_wait.continuation_state(ctx, messages, {}, {}, 3, [], set())))
    write_task_result(tmp_path, "ordinary-restore", "running")
    unrelated = _registry(tmp_path, monkeypatch, "ordinary-restore", 2)
    owner_wait.restore_continuation_state(unrelated, state, [], {}, {}, set())
    assert unrelated._ctx._last_context_observation["exposed_units"] == []
    assert unrelated._ctx._last_context_observation["exposure_basis"] == "unavailable"

    fresh, _ = cold_continuation(ctx, {}, monkeypatch, writer=writer, new_id=True, messages=messages)
    assert fresh.task_id != ctx.task_id
    assert fresh._last_context_observation["exposed_units"] == proven
    assert fresh._inspected_context_view == fresh._pending_compaction["observed"] == fresh._last_context_observation
    assert fresh._last_context_observation["physical_source_ref"] == saved["manifest_ref"]


def cold_continuation(ctx, trace, monkeypatch, *, writer="working", new_id=False, legacy=False, messages=None):
    """``ctx`` saved through a real writer — the rolling working checkpoint (its encoder turns non-JSON values into
    opaque markers) or a parked owner wait (strict JSON) — attached to a retry by the supervisor's own carrier
    (``restart_retention._recovery_source``) and continued as a new worker process does: a fresh context, the
    loop's turn reset, then ``resume_from_working`` for the same task or a new execution id. Only the route
    rebind, which needs a live model plan, is stubbed. ``legacy`` drops the result review's shown facts from
    the saved bytes, as a source written before they were carried. Returns ``(fresh context, restored trace)``."""
    from ouroboros import loop, owner_wait
    from ouroboros.tools.registry import ToolContext
    from supervisor.restart_retention import _recovery_source

    root = ctx.drive_root
    if messages is None:
        messages = [{"role": "user", "content": "task"}]
    ctx.task_attempt = 1  # a worker's context always names its attempt
    write_task_result(root, ctx.task_id, "running")
    if writer == "owner_wait":
        wait = owner_wait.checkpoint_owner_wait(ctx, messages, trace, {}, 3, [], set())
        owner_wait.set_owner_wait(root, ctx.task_id, {**wait, "state": "waiting"})
    else:
        wc.save_round(SimpleNamespace(tools=SimpleNamespace(_ctx=ctx), messages=messages, llm_trace=trace,
                                      accumulated_usage={}, round_idx=3, tool_schemas=[], owner_msg_seen=set(),
                                      budget_tail="no_tool"), "candidate")
    if legacy:
        path = wc.checkpoint_path(root, ctx.task_id, 1)
        state = wc.read_working(root, ctx.task_id, 1)[1]  # written back whole: the reader takes both forms
        state["acceptance"] = {key: value for key, value in state["acceptance"].items()
                               if not key.startswith("_result_review_")}
        path.write_text(json.dumps(state), encoding="utf-8")
    task = {"id": ctx.task_id, "_attempt": 1}
    assert _recovery_source(root, task, 1, "restart")
    fresh = ToolContext(repo_dir=ctx.repo_dir, system_repo_dir=ctx.system_repo_dir, drive_root=root,
                        workspace_root=ctx.workspace_root, workspace_mode=ctx.workspace_mode,
                        task_id="task-retry" if new_id else ctx.task_id)
    fresh.task_attempt, fresh.working_recovery = 2, task["_working_recovery"]
    loop._reset_turn_state(fresh)
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_k: (None, "max"))
    restored: dict = {}
    wc.resume_from_working(SimpleNamespace(_ctx=fresh), wc.load_recovery(fresh), [], restored, {}, set())
    return fresh, restored
