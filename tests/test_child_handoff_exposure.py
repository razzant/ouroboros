"""The Finish reminder observes physical delivery, not a renderer's candidate metadata."""
from __future__ import annotations

import json
import queue

import pytest

from ouroboros import owner_wait, usage_accounting as ua
from ouroboros.capability_evidence import CapabilityEvidence
from ouroboros.child_result_handoff import shown_child_readers
from ouroboros.context_fit import ContextCore, build_context_fit_plan
from ouroboros.loop import run_llm_loop
from ouroboros.task_status import load_effective_task_result
from ouroboros.tools.join_ledger import _child_result_sha256
from ouroboros.tools.registry import ToolRegistry
from tests.test_native_task_wait import _child
from tests.test_native_task_wait_sources import _retried
from tests.test_stream_timeout_repeat import DONE, MODEL, Wire, WireLLM, chunk, ok_wire
from tests.test_stream_timeout_repeat import wire_env as wire_env


BODY = "Terminal handoff witness A."
NEW = "Terminal handoff witness B."
UNREAD = "A different child's terminal handoff."
ALREADY = "FULL RESULT ALREADY SHOWN WHOLE"


def _tool(name, args, call, *, on_read=None):
    return Wire(chunk({"role": "assistant", "tool_calls": [{"index": 0, "id": call, "type": "function",
                  "function": {"name": name, "arguments": json.dumps(args)}}]}, gen=call),
                chunk({}, finish="tool_calls", usage={"prompt_tokens": 200, "completion_tokens": 20, "cost": 0.01},
                      gen=call), DONE, on_read=on_read)


@pytest.mark.parametrize("gateway", [False, True])
@pytest.mark.parametrize("case", [
    "get", "get-answer", "answer-conditional", "answer-wire-cut", "slot", "ready", "wake", "wait_reread",
    "summary", "conditional", "changed", "wire_cut",
    "batch_slot", "batch_ready", "batch_wake", "batch_summary", "batch_conditional", "batch_cut", "batch_reread",
    "batch_answer", "batch_answer_conditional", "batch_answer_cut",
    "batch_compact", "batch_compact_cut",
    "reminder_whole", "reminder_cut", "reminder_changed",
    "retry_get", "retry_get-answer", "retry_slot", "retry_wake", "retry_wait_reread",
    "retry_batch_slot", "retry_batch_wake", "retry_batch_reread", "retry_batch_answer",
    "retry_batch_answer_conditional", "retry_batch_answer_cut", "retry_changed",
    "retry_batch_compact", "retry_batch_compact_wake",
])
def test_finish_reuses_only_the_whole_child_result_the_model_was_shown(wire_env, monkeypatch, case, gateway):
    root = wire_env
    _child(root, "parent", parent="")
    retry = case.startswith("retry_")
    case = case.removeprefix("retry_")
    address = "kid-old" if retry else "kid-a"
    batch, repeat = case.startswith("batch_"), case.startswith("reminder_")
    compact = case.startswith("batch_compact")
    waking = case in {"wake", "batch_wake", "batch_compact_wake"}
    batch_cut = case in {"batch_cut", "batch_answer_cut", "batch_compact_cut"}
    if retry:
        _retried(root, address, "kid-a", successor_status="running" if waking else "completed",
                 **({} if waking else {"result": BODY}))
    elif waking:
        _child(root, "kid-a")
    else:
        _child(root, "kid-a", "completed", result=BODY)
    _child(root, "kid-b", "completed", result=UNREAD)
    if batch:
        _child(root, "kid-c", "completed", result="Another selected batch handoff.")
    registry = ToolRegistry(repo_dir=root, drive_root=root)
    ctx = registry._ctx
    ctx.task_id, ctx.task_attempt, ctx.task_metadata = "parent", 1, {"root_task_id": "parent"}
    ctx.task_model_override, ctx.exact_model_route = MODEL, True
    core = ContextCore("Fixture system", "", "", "", "", "", json.dumps("Read kid-a's handoff and finish."))
    ctx.context_fit_plan = build_context_fit_plan(None, core, {"id": "parent", "type": "task"}, preferred_mode="max",
        route_resolver=lambda *_a, **_kw: ({"provider": "openrouter", "model": MODEL},
            CapabilityEvidence(200_000, "confirmed", "metadata", "child-handoff-fixture", window_kind="input")))
    parks = []

    def park(sleeper, checkpoint):
        parks.append(checkpoint["sleep"]["task_wait"])
        _child(root, "kid-a", "completed", result=BODY)
        return owner_wait._sleep_wake(sleeper, checkpoint)

    ctx.owner_wait_callback = park
    name, args = "get_task_result", {"task_id": address}
    if case in {"slot", "wait_reread"}:
        name = "wait_task"
        args.update(sleep_mode="in_slot", timeout_sec=0)
    if case in {"ready", "wake"}:
        name = "wait_task"
        args["sleep_mode"] = "warm"
    if case == "summary":
        args["view"] = "summary"
    if case == "get-answer" or case.startswith("answer-"):
        args["view"] = "answer"
    if case in {"conditional", "answer-conditional"}:
        args["known_result_sha256"] = _child_result_sha256(load_effective_task_result(root, address))
    if batch:
        batch_views = {"batch_summary": "summary", "batch_answer": "answer",
                       "batch_answer_conditional": "answer", "batch_answer_cut": "answer"}
        name, args = "wait_tasks", {"task_ids": [address, "kid-c"],
            "sleep_mode": "warm" if waking or case == "batch_ready" else "in_slot"}
        if not compact:
            args["view"] = batch_views.get(case, "full")
        if args["sleep_mode"] == "in_slot":
            args["timeout_sec"] = 5
        if case in {"batch_conditional", "batch_answer_conditional"}:
            args["known_result_sha256_by_task"] = {address: _child_result_sha256(load_effective_task_result(root, address))}
    if repeat:
        args["view"] = "summary"
    if case in {"wait_reread", "batch_reread"}:
        from ouroboros.tools import control_task_results

        read = control_task_results._get_task_result

        def changed_after_poll(context, task_id, **kwargs):
            if task_id == address:
                _child(root, "kid-a", "completed", result=NEW)
            return read(context, task_id, **kwargs)

        monkeypatch.setattr(control_task_results, "_get_task_result", changed_after_poll)
    if gateway:
        # The model calls the inner reader through the outer gateway envelope: exposure evidence must be
        # the expression the model actually sent, not the resolved inner name/arguments.
        name, args = "call_tool", {"name": name, "arguments": args}
    wire_cut = batch_cut or case in {"wire_cut", "answer-wire-cut", "reminder_cut"}
    if wire_cut:
        normalize = WireLLM._normalize_system_message_placement

        def projected(messages):
            return [{**row, "content": "Only a short projection."}
                    if row.get("role") == ("user" if case == "reminder_cut" else "tool")
                    and BODY in str(row.get("content"))
                    and (case != "reminder_cut" or UNREAD in str(row.get("content")))
                    else row for row in normalize(messages)]

        monkeypatch.setattr(WireLLM, "_normalize_system_message_placement", staticmethod(projected))

    before_answer = []

    def before_finish_answer():
        before_answer.append(shown_child_readers(ctx))  # candidate sent, but no usable reply has returned yet
        if case == "changed":
            _child(root, "kid-a", "completed", result=NEW)

    def before_repeat_answer():
        _child(root, "kid-b", "completed", result="New result of the other child.")
        if case == "reminder_changed":
            _child(root, "kid-a", "completed", result=NEW)

    replies = [_tool(name, args, "child-read"),
               _tool("finish_task", {"action": "finish", "answer": "Initial finish."}, "first-finish",
                     on_read=before_finish_answer)]
    if repeat:
        replies.append(_tool("finish_task", {"action": "finish", "answer": "Read the first reminder."},
                             "finish-after-reminder", on_read=before_repeat_answer))
    llm = WireLLM(*replies, ok_wire("Final answer after the reminder.", gen="final"))
    with ua.usage_scope(ua.UsageScope(drive_root=root, task_id="parent", root_task_id="parent")):
        text, _usage, _trace = run_llm_loop(
            messages=ctx.context_fit_plan.messages_for(ctx.context_fit_plan.initial_mode), tools=registry, llm=llm,
            drive_logs=root / "logs", emit_progress=lambda *_a, **_k: None, incoming_messages=queue.Queue(),
            task_type="task", task_id="parent", drive_root=root)

    assert text.startswith("Final answer after the reminder.") and len(llm.sent) == (4 if repeat else 3)
    assert before_answer == [{}]
    assert bool(parks) == waking
    second = json.dumps(llm.sent[1]["messages"], ensure_ascii=False)
    assert ("[BEGIN_TASK_WAIT_OUTPUT]" in second) == waking
    if case in {"conditional", "answer-conditional", "batch_conditional", "batch_answer_conditional"}:
        assert "result_unchanged" in second and BODY not in second
    elif case in {"wait_reread", "batch_reread"}:
        assert NEW in second and BODY not in second
    elif wire_cut and case != "reminder_cut":
        assert "Only a short projection." in second and BODY not in second
    elif case not in {"summary", "batch_summary"} and not repeat:
        assert BODY in second
    if retry and compact:
        key = f'"{address}": '
        row_text = next(m["content"] for m in llm.sent[1]["messages"] if key in str(m.get("content")))
        row, _ = json.JSONDecoder().raw_decode(row_text.split(key, 1)[1])
        assert row["task_id"] == "kid-a" and row["result"] == BODY and "view" not in row
    elif retry and batch and case not in {"batch_answer_conditional", "batch_answer_cut"}:
        row_text = next(m["content"] for m in llm.sent[1]["messages"]
                        if "effective_task_id" in str(m.get("content")) and m.get("role") != "system")
        assert '"kid-old":' in row_text and '"effective_task_id": "kid-a"' in row_text

    first = json.dumps(llm.sent[2]["messages"], ensure_ascii=False)
    if case == "reminder_cut":
        user_rows = [str(row.get("content")) for row in llm.sent[2]["messages"] if row.get("role") == "user"]
        assert any("Only a short projection." in text for text in user_rows)
        assert not any(BODY in text for text in user_rows)
    else:
        assert UNREAD in first.split("[SUBAGENT_RESULTS", 1)[1]

    reminder = json.dumps(llm.sent[-1]["messages"], ensure_ascii=False).rsplit("[SUBAGENT_RESULTS", 1)[1]
    seen_a = (compact and not batch_cut) or case in {
        "get", "get-answer", "slot", "ready", "wake", "wait_reread", "batch_slot", "batch_ready", "batch_wake",
        "batch_reread", "batch_answer", "reminder_whole"}
    assert "absorb your children's work before finalizing" in reminder
    assert ("New result of the other child." if repeat else UNREAD) in reminder
    assert "## child kid-a" in reminder and "child_result_sha256=" in reminder
    a = reminder.split("## child kid-a", 1)[1].split("## child ", 1)[0]
    assert (ALREADY in a) == seen_a
    assert ((NEW if case in {"changed", "wait_reread", "batch_reread", "reminder_changed"} else BODY) in a) == (not seen_a)
    if seen_a:
        assert "decide on this child" in a
    if batch:
        assert "## child kid-c" in reminder
        c = reminder.split("## child kid-c", 1)[1].split("## child ", 1)[0]
        assert (ALREADY in c) == (case != "batch_summary" and not batch_cut)


@pytest.mark.parametrize("case", ["whole", "later_merge", "cut", "other_model", "wrong_attempt", "unanswered", "no_attempt", "pointer"])
def test_merged_child_reminder_needs_the_same_answered_request(monkeypatch, case):
    from types import SimpleNamespace

    from ouroboros import transcript_prefix
    from ouroboros.child_result_handoff import observe_answered_request, stage_whole_children
    from ouroboros.context_compaction import _source_atoms
    from ouroboros.loop_messages import _append_or_merge_user_message
    from ouroboros.task_status import format_subagent_absorption_message

    call = {"usable_solve_response": case != "unanswered", "physical_provider": "fixture",
            "physical_model": "model-a", "physical_attempt_id": "" if case == "no_attempt" else "attempt-1"}
    ctx = SimpleNamespace(task_id="parent", _accumulated_usage={}, _current_llm_call_meta=call)
    kid = {"task_id": "kid-a", "parent_task_id": "parent", "status": "completed", "result": BODY}

    def render(**kwargs):
        return format_subagent_absorption_message([kid], parent_task_id="parent", **kwargs)

    reminder = render(budget_chars=0 if case == "pointer" else 1000)
    messages = [{"role": "user", "content": "Other pending context."}]
    monkeypatch.setattr(transcript_prefix, "unsent_in_previous_send", lambda *_: True)
    if case == "later_merge":
        from ouroboros.child_result_handoff import CHILD_HANDOFF_KIND
        _append_or_merge_user_message(messages, reminder, slot=ctx, kind=CHILD_HANDOFF_KIND)
        assert len(messages) == 2 and messages[0] == {"role": "user", "content": "Other pending context."}
    else:
        _append_or_merge_user_message(messages, reminder)
        assert len(messages) == 1 and reminder in messages[0]["content"]
    stage_whole_children(ctx, reminder.complete_children, messages[-1:])
    assert not shown_child_readers(ctx)
    if case == "later_merge":
        # The staged row is evidence: later host text is its own row, not a rewrite
        # of the bytes the next answered request must prove.
        _append_or_merge_user_message(messages, "Later control.")
        assert len(messages) == 3 and messages[-1]["content"] == "Later control."
    if case == "cut":
        messages[0]["content"] = messages[0]["content"].replace(BODY, BODY[:-1])
    observe_answered_request(ctx, _source_atoms(messages), attempt_id="attempt-2" if case == "wrong_attempt" else "attempt-1")
    if case == "other_model":
        call["physical_model"] = "model-b"
    view = render(shown_whole=shown_child_readers(ctx))
    shown = case in {"whole", "later_merge"}
    assert (BODY in view) == (not shown)
    assert (ALREADY in view) == shown
    assert "kid-a" in view and _child_result_sha256(kid) in view
    if shown:
        assert "decide on this child" in view
    if case == "other_model":
        call["physical_model"] = "model-a"
        assert ALREADY in render(shown_whole=shown_child_readers(ctx))


def test_stage_tool_result_credits_the_outer_gateway_expression_not_a_reconstruction():
    """A read through call_tool is exposed as the outer envelope the model sent.

    Rebuilding the inner get_task_result call would produce atoms the transcript never carried, so the
    answered request could not prove the whole child body was shown. The current assistant batch is the
    only place that expression is read from; a missing batch is no evidence at all.
    """
    from types import SimpleNamespace

    from ouroboros.child_result_handoff import (
        observe_answered_request, stage_tool_result,
    )
    from ouroboros.context_compaction import _source_atoms
    from ouroboros.tools.tool_result import ToolResult

    body = "Terminal handoff witness A."
    pair = "kid-a:result-sha"
    typed = ToolResult(status="ok", code="OK", text=body,
                       meta={"whole_child_candidate": pair})
    executed = {"fn_name": "get_task_result", "tool_call_id": "call-1",
                "tool_args": {"task_id": "kid-a"}, "is_error": False, "tool_result": typed}
    ctx = SimpleNamespace(task_id="parent", _accumulated_usage={}, messages=[],
                          _current_llm_call_meta={
                              "usable_solve_response": True, "physical_attempt_id": "attempt-1",
                              "physical_provider": "fixture", "physical_model": "model-a"})
    outer = {"name": "call_tool", "arguments": json.dumps({
        "name": "get_task_result", "arguments": {"task_id": "kid-a"}})}
    messages = [
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "call-1", "type": "function", "function": outer}]},
        {"role": "tool", "tool_call_id": "call-1", "content": body},
    ]
    stage_tool_result(ctx, executed, {"result": body}, body, messages)
    observe_answered_request(ctx, _source_atoms(messages), attempt_id="attempt-1")
    assert shown_child_readers(ctx).keys() == {pair}

    # A direct inner call is still credited from its own transcript expression (regression).
    inner_only = [
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "call-1", "type": "function", "function": {
             "name": "get_task_result", "arguments": json.dumps({"task_id": "kid-a"})}}]},
        {"role": "tool", "tool_call_id": "call-1", "content": body},
    ]
    other = SimpleNamespace(task_id="parent", _accumulated_usage={}, messages=[],
                            _current_llm_call_meta=ctx._current_llm_call_meta)
    stage_tool_result(other, executed, {"result": body}, body, inner_only)
    observe_answered_request(other, _source_atoms(inner_only), attempt_id="attempt-1")
    assert shown_child_readers(other).keys() == {pair}
    # No current-batch expression at all: no exposure credit, however complete the producer text is.
    # Reconstructing the inner call here (the old behavior) would have credited a row the model never saw.
    missing = SimpleNamespace(task_id="parent", _accumulated_usage={}, messages=[],
                              _current_llm_call_meta=ctx._current_llm_call_meta)
    stage_tool_result(missing, executed, {"result": body}, body, [])
    observe_answered_request(missing, _source_atoms([]), attempt_id="attempt-1")
    assert not shown_child_readers(missing)


def test_prepared_pointer_keeps_its_reader_when_fallback_copies_the_frame():
    from types import SimpleNamespace

    from ouroboros.child_result_handoff import CHILD_HANDOFF_KIND, observe_answered_request, stage_whole_children
    from ouroboros.context_compaction import _source_atoms
    from ouroboros.loop_messages import _append_or_merge_user_message
    from ouroboros.loop_model_call import _fallback_rows
    from ouroboros.task_status import format_subagent_absorption_message

    call = {"usable_solve_response": True, "physical_attempt_id": "attempt-a",
            "physical_provider": "openrouter", "physical_model": "model-a", "dispatch_account": "private-test-pin"}
    ctx = SimpleNamespace(task_id="parent", _accumulated_usage={}, _current_llm_call_meta=call)
    kid = {"task_id": "kid-a", "parent_task_id": "parent", "status": "completed", "result": BODY}

    def reminder(children):
        return format_subagent_absorption_message(children, parent_task_id="parent", shown_whole=shown_child_readers(ctx))

    messages = []
    whole = reminder([kid])
    _append_or_merge_user_message(messages, whole, slot=ctx, kind=CHILD_HANDOFF_KIND)
    assert BODY in messages[-1]["content"]
    stage_whole_children(ctx, whole.complete_children, messages[-1:])
    observe_answered_request(ctx, _source_atoms(messages), attempt_id="attempt-a")

    second_kid = {**kid, "task_id": "kid-b", "result": UNREAD}
    pointer = reminder([kid, second_kid])
    _append_or_merge_user_message(messages, pointer, slot=ctx, kind=CHILD_HANDOFF_KIND)
    stage_whole_children(ctx, pointer.complete_children, messages[-1:])
    # Model B's actual candidate carries the newly built reminder, not A's previous full-body row.
    _, fallback, _, _ = _fallback_rows((None, messages[-1:], [], "max", "openrouter::model-a"),
                                       "openai::model-b", ctx)
    assert fallback[-1]["content"] == pointer
    assert f'{ALREADY} to "model-a" via "openrouter" earlier' in fallback[-1]["content"]
    assert 'get_task_result(task_id="kid-a")' in fallback[-1]["content"]
    assert BODY not in fallback[-1]["content"] and "private-test-pin" not in pointer
    ctx._current_llm_call_meta = {**call, "physical_attempt_id": "attempt-b", "physical_provider": "openai",
                                  "physical_model": "model-b"}
    observe_answered_request(ctx, _source_atoms(fallback), attempt_id="attempt-b")
    assert shown_child_readers(ctx).keys() == {f'kid-b:{_child_result_sha256(second_kid)}'}
    assert BODY in reminder([kid])


@pytest.mark.parametrize("view", ["full", "answer"])
def test_retry_of_another_parents_child_is_not_exposure_evidence(wire_env, view):
    from ouroboros.tools.control_task_results import _wait_child_handoff

    _retried(wire_env, "kid-old", "kid-a", parent="another-parent", successor_status="completed", result=BODY)
    ctx = ToolRegistry(repo_dir=wire_env, drive_root=wire_env)._ctx
    ctx.task_id = "parent"
    text, pair = _wait_child_handoff(ctx, "kid-old", view, None)
    assert BODY in text and not pair


def test_batch_answer_credit_requires_the_exact_whole_answer():
    """An answer view is evidence only for its own complete, freshly read body."""
    import hashlib

    from ouroboros.child_result_handoff import child_pairs_for_text

    body = "The complete answer body."
    sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
    meta = {"whole_batch_children": [0]}

    def producer(**row):
        return json.dumps({"tasks": {"kid-a": {
            "view": "answer", "task_id": "kid-a", "child_result_sha256": "result-sha", **row}}})

    assert child_pairs_for_text(meta, producer(answer=body, answer_sha256=sha)) == ("kid-a:result-sha",)
    # A reference to an earlier read, a clipped body, a missing body, and a
    # summary all fail the producer-side check even though the row has a digest.
    assert child_pairs_for_text(meta, producer(answer=body, answer_sha256=sha,
                                                result_unchanged=True)) == ()
    assert child_pairs_for_text(meta, producer(answer=body[:-1], answer_sha256=sha)) == ()
    assert child_pairs_for_text(meta, producer(answer_sha256=sha)) == ()
    assert child_pairs_for_text(meta, json.dumps({"tasks": {"kid-a": {
        "view": "summary", "task_id": "kid-a", "child_result_sha256": "result-sha"}}})) == ()


def test_early_compact_batch_marks_only_complete_direct_children(wire_env, monkeypatch):
    from ouroboros.child_result_handoff import child_pairs_for_text, whole_batch_meta
    from ouroboros.tools import control_task_results as results

    ctx = ToolRegistry(repo_dir=wire_env, drive_root=wire_env)._ctx
    ctx.task_id = "parent"
    direct = {"parent_task_id": "parent", "delegation_role": "subagent", "status": "completed", "result": BODY}
    tasks = {
        "kid-old": {**direct, "task_id": "kid-final", "retry_lineage": [
            {"task_id": "kid-old", "retry_task_id": "kid-final"}]},
        "kid-omitted": {**direct, "task_id": "kid-omitted"},
        "kid-clipped": {**direct, "task_id": "kid-clipped"},
        "kid-empty": {**direct, "task_id": "kid-empty", "result": ""},
        "kid-running": {**direct, "task_id": "kid-running", "status": "running"},
        "kid-foreign": {**direct, "task_id": "kid-foreign", "parent_task_id": "another-parent"},
        "kid-unbound": {**direct, "task_id": "kid-final"},  # matching bytes / ID alone do not prove this alias
    }
    compact = results._compact_child_projection

    def clipped(tid, data, known, *, reader, dispatch):
        row = compact(tid, data, known, reader=reader, dispatch=dispatch)
        if tid == "kid-clipped":
            row["result"] = BODY[:-1]
        return row

    monkeypatch.setattr(results, "_compact_child_projection", clipped)
    monkeypatch.setattr(results, "current_costs", lambda rows, _root: list(rows))
    complete = set()
    payload = results._batch_wait_payload(ctx, {"tasks": tasks, "early_return": {"reason": "child_attention_beacon"}},
        list(tasks), {"kid-omitted": _child_result_sha256(tasks["kid-omitted"])}, [], complete=complete)
    assert payload["early_return"]["reason"] == "child_attention_beacon"
    assert payload["tasks"]["kid-omitted"]["result_unchanged"] is True
    assert payload["tasks"]["kid-running"]["result"] == BODY
    assert payload["tasks"]["kid-clipped"]["result"] == BODY[:-1]
    assert complete == {"kid-old"}
    wire = json.dumps(payload)
    assert child_pairs_for_text(whole_batch_meta(payload, complete), wire) == (
        f'kid-final:{_child_result_sha256(tasks["kid-old"])}',)
    assert child_pairs_for_text({}, wire) == ()


@pytest.mark.parametrize('clipped', [True, False], ids=['preview-then-reference', 'whole-then-reference'])
@pytest.mark.parametrize('batch', [False, True], ids=['single', 'compact-batch'])
def test_finish_after_an_unchanged_child_reference(wire_env, monkeypatch, clipped, batch):
    """Vary only the room for the first result. Read again by hash, then finish with a new sibling."""
    from ouroboros import loop_tool_execution as execution
    from ouroboros.tool_result_delivery import project_tool_result_batch

    root = wire_env
    conclusion = 'A: using the measured circumference gives 11.8 cm.'
    other = 'B: the requested sketch is available.'
    _child(root, 'parent', parent='')
    padding = 'measurement notes\n' * 225
    _child(root, 'kid-a', 'completed', result=padding + conclusion + '\n' + padding)
    digest = _child_result_sha256(load_effective_task_result(root, 'kid-a'))
    reg = ToolRegistry(repo_dir=root, drive_root=root)
    ctx = reg._ctx
    ctx.task_id, ctx.task_attempt, ctx.task_metadata = 'parent', 1, {'root_task_id': 'parent'}
    ctx.task_model_override, ctx.exact_model_route = MODEL, True
    core = ContextCore('Fixture system', '', '', '', '', '', json.dumps('Read the measurements and finish.'))
    ctx.context_fit_plan = build_context_fit_plan(None, core, {'id': 'parent', 'type': 'task'}, preferred_mode='max',
        route_resolver=lambda *_a, **_kw: ({'provider': 'openrouter', 'model': MODEL},
            CapabilityEvidence(200_000, 'confirmed', 'metadata', 'child-result-sequence', window_kind='input')))
    deliver = execution._deliver_tool_results

    def bounded(slot, rows, messages, schemas, fit, trace, pending=None):
        if clipped and len(rows) == 1 and rows[0]['tool_call_id'] == 'initial-read':
            # Use the normal retained-result projector; neither end can reach the conclusion.
            views, receipt = project_tool_result_batch(rows, messages, schemas, drive_root=root, task_id='parent',
                fit_candidate=lambda frame, _schemas: {'accepted': len(frame[-1]['content']) <= 2200})
            assert receipt['status'] == 'projected' and views[0]['result_partial']
            return views
        return deliver(slot, rows, messages, schemas, fit, trace, pending)

    monkeypatch.setattr(execution, '_deliver_tool_results', bounded)
    if batch:
        name, args = 'wait_tasks', {'task_ids': ['kid-a'], 'sleep_mode': 'in_slot', 'timeout_sec': 0}
        known = {'known_result_sha256_by_task': {'kid-a': digest}}
    else:
        name, args = 'get_task_result', {'task_id': 'kid-a'}
        known = {'known_result_sha256': digest}
    llm = WireLLM(_tool(name, args, 'initial-read'), _tool(name, {**args, **known}, 'reference'),
        _tool('finish_task', {'action': 'finish', 'answer': 'Initial answer.'}, 'finish',
              on_read=lambda: _child(root, 'kid-b', 'completed', result=other)), ok_wire('Final answer.', gen='final'))
    with ua.usage_scope(ua.UsageScope(drive_root=root, task_id='parent', root_task_id='parent')):
        _, _, trace = run_llm_loop(messages=ctx.context_fit_plan.messages_for(ctx.context_fit_plan.initial_mode),
            tools=reg, llm=llm, drive_logs=root/'logs', emit_progress=lambda *_args, **_kwargs: None,
            incoming_messages=queue.Queue(), task_type='task', task_id='parent', drive_root=root)
    assert len(llm.sent) == 4

    def tool_text(n, cid):
        return next(m['content'] for m in llm.sent[n]['messages'] if m.get('tool_call_id') == cid)

    initial = tool_text(1, 'initial-read')
    assert (conclusion in initial) is not clipped
    issued = next(c for c in trace['tool_calls'] if c['tool_call_id'] == 'initial-read')
    assert bool(issued.get('result_partial')) == clipped
    reference = tool_text(2, 'reference')
    assert 'result_unchanged' in reference and digest in reference and conclusion not in reference
    reminders = [m['content'] for m in llm.sent[-1]['messages'] if m.get('role') == 'user'
                 and '[SUBAGENT_RESULTS' in str(m.get('content'))]
    assert reminders and other in reminders[-1], 'the new sibling must be available at Finish'
    assert (conclusion in reminders[-1]) == clipped, 'only a whole prior read can suppress the first report'
    assert 'kid-a' in reminders[-1] and digest in reminders[-1]
    assert (ALREADY in reminders[-1]) is not clipped


def test_forced_finish_preserves_the_decision_for_a_previously_shown_report(tmp_path, monkeypatch):
    from ouroboros.child_result_handoff import stage_whole_children, observe_answered_request
    from ouroboros.context_compaction import _source_atoms
    from tests.test_delivery_forced_finalization import _forced_test_context

    loop, registry, limit, trace = _forced_test_context(tmp_path)
    for cid, body in [('kid-a', BODY), ('kid-b', UNREAD)]:
        _child(tmp_path, cid, 'completed', parent='parent1', result=body)
    sha = _child_result_sha256(load_effective_task_result(tmp_path, 'kid-a'))
    ctx = registry._ctx
    ctx._accumulated_usage = limit.accumulated_usage
    ctx._current_llm_call_meta = {'usable_solve_response': True, 'physical_provider': 'fixture',
                                  'physical_model': 'model-a', 'physical_attempt_id': 'read'}
    row = {'role': 'user', 'content': BODY}
    stage_whole_children(ctx, [f'kid-a:{sha}'], [row])
    observe_answered_request(ctx, _source_atoms([row]), attempt_id='read')
    assert shown_child_readers(ctx).keys() == {f'kid-a:{sha}'}
    prompts = []

    def finish(_llm, messages, *_args, **_kwargs):
        prompts.extend(str(m.get('content', '')) for m in messages if '[TASK_STATE_FACTS]' in str(m.get('content')))
        return {'role': 'assistant', 'content': 'Final.'}, 0.0

    monkeypatch.setattr(loop, 'call_llm_with_retry', finish)
    _, usage, _ = loop._forced_final_answer(limit, prompt='Finalize.', fallback_text='Fallback.', reason_code='round_limit')
    assert any('children_undecided=2' in p and 'kid-a [completed]' in p and 'kid-b [completed]' in p
               and sha in p and BODY not in p for p in prompts)
    notice = usage['terminal_host_notice']
    assert 'kid-a [completed]' in notice and 'kid-b [completed]' in notice
