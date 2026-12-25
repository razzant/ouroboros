"""Explicit outward words survive as dialogue, separately from raw tool batches."""
from copy import deepcopy
from dataclasses import replace
import json
import queue
from types import SimpleNamespace

import pytest

from ouroboros import context_compaction as cc
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY
from ouroboros.owner_wait import continuation_state, restore_continuation_state, store_continuation_source
from ouroboros.tools.owner_delivery import (
    deliver_owner_event, pending_owner_dialogue, publish_pending_owner_dialogue,
)
from ouroboros.working_checkpoint import close_unanswered_calls
from tests.test_context_reclaim_materializer import _request
from tests._main_loop import call, main_loop as _main_loop

main_loop = _main_loop


def _dialogue(messages):
    return [m for m in messages if m.get(HOST_CONTEXT_KIND_KEY) == "owner_dialogue"]


def _facts(row):
    return json.loads(row["content"].split("\n", 2)[1])


def _batch():
    calls = [call("send_user_message", {"text": "I will keep the old route.\nChoose A or B?"}, "say"),
             call("read_file", {"path": "evidence.txt"}, "large")]
    return {"role": "assistant", "content": "", "tool_calls": [c["tool_calls"][0] for c in calls]}


def test_real_send_producer_is_a_separate_exact_row_after_the_completed_batch(main_loop):
    f = main_loop
    f.ctx.current_chat_id = 1
    f.run([_batch(), {"content": "done"}])
    before, after = f.inputs[0]["messages"], f.inputs[1]["messages"]
    rows = _dialogue(after)
    assert len(rows) == 1 and not _dialogue(before)
    row = rows[0]
    assert [m.get("tool_call_id") for m in after[after.index(row) - 2:after.index(row)]] == ["say", "large"]
    facts = _facts(row)
    exact = "I will keep the old route.\nChoose A or B?"
    assert row["content"].endswith("[Exact addressed text]\n" + exact)
    assert read_actor_source_bytes(f.ctx.drive_root, f.ctx.task_id, facts["source_ref"]).decode("utf-8") == exact
    assert facts["author"]["kind"] == "ouroboros"
    assert facts["transport_mode"] == "live"
    assert facts["delivery_confirmation"] == facts["read_confirmation"] == "unknown"
    from ouroboros.context_budget import host_row_intact
    from ouroboros.llm_messages import project_wire_messages
    # Bound to its text at the producer (a call's completed speech, same role and kind, is not); never on the wire.
    assert row["role"] == "assistant" and host_row_intact(row)
    assert set(project_wire_messages([row])[0]) <= {"role", "content"}
    assert not pending_owner_dialogue(f.ctx)
    assert all(exact not in str(d) for d in getattr(f.ctx, "_owner_directives", []))
    # Appending explicit dialogue does not rewrite any earlier byte of history; only the seal's
    # host-only boundary mark (a message-level cache_control) moves on to the newest row.
    unmarked = lambda rows: [{k: v for k, v in m.items() if k != "cache_control"} for m in rows]  # noqa: E731
    assert unmarked(after[:len(before)]) == unmarked(before)


@pytest.mark.parametrize("recovery", ["authored", "emergency"])
def test_outward_speech_survives_while_the_unrelated_large_tool_body_folds(main_loop, monkeypatch, recovery):
    f = main_loop
    f.ctx.current_chat_id = 1
    (f.ctx.repo_dir / "evidence.txt").write_text("large unrelated result\n" * 3000, encoding="utf-8")
    f.run([_batch(), {"content": "done"}])
    messages = deepcopy(f.ctx.messages)
    rows = _dialogue(messages)
    assert len(rows) == 1
    # This working draft was never sent to the human; authored selection may fold it.
    internal = {"role": "assistant", "content": "Internal working draft. " * 1000}
    messages.append(internal)
    request = _request(messages, 1)
    if recovery == "emergency":
        from ouroboros.context_source_view import emergency_address_view
        rebuilt, receipt = emergency_address_view(messages, request, rung="unseen_bodies",
                                                  drive_root=f.ctx.drive_root, task_id=f.ctx.task_id)
    else:
        request = replace(request, working_note="The large source is recorded; the question remains explicit.",
                          expected_view_revision=request.transcript_sha256, keep_unit_ids=())
        rebuilt, receipt = cc.compact_tool_history_llm(messages, request=request,
            observed_messages=messages, tool_schemas=[], fit_candidate=lambda *_: {"accepted": True},
            drive_root=f.ctx.drive_root, task_id=f.ctx.task_id)
    assert receipt.status == "applied"
    assert all(row in rebuilt for row in rows)
    assert not any(m.get("tool_call_id") == "large" for m in rebuilt)
    if recovery == "authored":
        assert internal not in rebuilt
    checkpoint = json.loads(read_actor_source_bytes(f.ctx.drive_root, f.ctx.task_id, receipt.checkpoint_ref))
    assert checkpoint["messages"] == messages


def test_real_escalate_keeps_question_options_details_and_assumption(main_loop):
    from ouroboros.task_results import write_task_result
    f = main_loop
    f.ctx.current_chat_id = 1
    write_task_result(f.ctx.drive_root, "authored-main", "running")
    args = {"question": "Which exact destination?", "options": [
        {"label": "A: keep", "detail": "Preserve the existing route.", "recommended": True},
        {"label": "B: change", "detail": "Move to the new route."}],
        "stake": "The public behavior changes.", "assumption": "Keep the old route while waiting."}
    f.run([call("escalate", args, "question"), {"content": "done"}])
    rows = _dialogue(f.ctx.messages)
    assert len(rows) == 1
    facts = _facts(rows[0])
    assert facts["event_type"] == "send_quiz"
    spoken = json.loads(rows[0]["content"].split("[Exact addressed text]\n", 1)[1])
    assert spoken == args
    assert json.loads(read_actor_source_bytes(f.ctx.drive_root, f.ctx.task_id, facts["source_ref"])) == args


def test_post_batch_cold_checkpoint_keeps_words_without_resending(main_loop):
    f = main_loop
    f.ctx.current_chat_id = 1
    f.run([_batch(), {"content": "done"}])
    state = continuation_state(f.ctx, f.ctx.messages, {}, {}, 2, [], set())
    ref = store_continuation_source(f.ctx, state, "dialogue-cold")
    saved = json.loads(read_actor_source_bytes(f.ctx.drive_root, f.ctx.task_id, ref))
    restored, events_before = [], f.events.qsize()
    restore_continuation_state(f.registry, saved, restored, {}, {}, set())
    publish_pending_owner_dialogue(f.ctx, restored)
    assert _dialogue(restored) == _dialogue(state["messages"])
    assert f.events.qsize() == events_before


@pytest.mark.parametrize("live,recorded", [(True, True), (False, True), (True, False)])
def test_words_sent_before_a_spent_limit_survive_its_pause_once(main_loop, monkeypatch, live, recorded):
    """A limit met by one call pauses the work after the results of its batch, so what was said is in the history at once.
    Where the results could not be recorded, the words wait beside the history, as those of a send that landed after its
    batch do; the saved pause keeps them, and they stand once, behind the closed batch."""
    from ouroboros.loop_tool_execution import handle_tool_calls, StatefulToolExecutor
    from ouroboros.usage_accounting import BudgetExceeded

    f = main_loop
    f.ctx.task_id, f.ctx.current_chat_id = "dialogue-abort", 1
    f.ctx.messages = f.messages
    f.ctx.event_queue = f.events if live else None
    # The first real handler sends; the second meets the limit.
    execute = f.registry.execute_result
    def execute_or_refuse(name, args):
        if name == "read_file":
            assert pending_owner_dialogue(f.ctx), "The outward send must precede the refusal"
            raise BudgetExceeded("test: budget admission refused")
        return execute(name, args)

    def unmeasured(*_a):
        raise RuntimeError("test: measurement interrupted")

    monkeypatch.setattr(f.registry, "execute_result", execute_or_refuse)
    batch = _batch()
    f.messages.append(batch)
    executor = StatefulToolExecutor()
    try:
        with pytest.raises(BudgetExceeded):
            handle_tool_calls(batch["tool_calls"], f.registry, f.ctx.drive_root / "logs", f.ctx.task_id,
                              executor, f.messages, {"tool_calls": []}, lambda *_a, **_kw: None,
                              **({} if recorded else {"fit_candidate": unmeasured}))
    finally:
        executor.shutdown()
    [said] = _dialogue(f.messages) if recorded else pending_owner_dialogue(f.ctx)
    assert len([*_dialogue(f.messages), *pending_owner_dialogue(f.ctx)]) == 1
    deliver_owner_event(f.ctx, {"type": "send_message", "chat_id": 1, "text": "Sent by a call whose batch had ended."})
    late = pending_owner_dialogue(f.ctx)[-1]
    state = continuation_state(f.ctx, f.messages, {}, {}, 1, [], set())
    ref = store_continuation_source(f.ctx, state, "after-budget-abort")
    saved = json.loads(read_actor_source_bytes(f.ctx.drive_root, f.ctx.task_id, ref))
    f.ctx._pending_owner_dialogue = []
    restored, count = [], f.events.qsize()
    restore_continuation_state(f.registry, saved, restored, {}, {}, set())
    closed = close_unanswered_calls(restored, "budget pause")
    from ouroboros.loop_round_limits import _run_round_compaction
    from tests.test_context_view_tool import _context
    restored = _run_round_compaction(restored, _context(f.ctx.drive_root, f.ctx, [], monkeypatch))
    assert not closed  # each call of the batch had its answer before the pause
    assert _dialogue(restored) == [said, late] and not pending_owner_dialogue(f.ctx)
    assert f.events.qsize() == count  # restoring words never dispatches a send
    position = restored.index(said)
    assert [r.get("tool_call_id") for r in restored[position-2:position]] == ["say", "large"]
    for facts in map(_facts, (said, late)):
        assert facts["transport_mode"] == ("live" if live else "deferred")
        assert facts["delivery_confirmation"] == facts["read_confirmation"] == "unknown"


def test_progress_and_child_or_host_authorship_are_not_protected_dialogue(tmp_path):
    ctx = SimpleNamespace(messages=[], pending_events=[], drive_root=tmp_path, task_id="dialogue-origin",
                          task_metadata={}, event_queue=queue.Queue())
    for event in ({"is_progress": True}, {"role": "system"}, {"parent_task_id": "parent"}):
        deliver_owner_event(ctx, {"type": "send_message", "chat_id": 1, "text": "Not root-authored speech", **event})
    assert not pending_owner_dialogue(ctx)
    deliver_owner_event(ctx, {"type": "send_message", "chat_id": 1, "text": "Explicitly addressed to you."})
    assert len(pending_owner_dialogue(ctx)) == 1


def test_only_spoken_attachment_fields_are_retained(tmp_path):
    ctx = SimpleNamespace(messages=[], pending_events=[], drive_root=tmp_path, task_id="dialogue-caption",
                          task_metadata={}, event_queue=None)
    deliver_owner_event(ctx, {"type": "send_photo", "chat_id": 1,
                              "caption": "These are the measured pixels.", "image_base64": "binary" * 10000})
    [row] = pending_owner_dialogue(ctx)
    assert "These are the measured pixels." in row["content"]
    assert "binary" not in row["content"]
    assert _facts(row)["transport_mode"] == "deferred"


def test_failed_batch_measurement_keeps_pending_words_without_reemitting(tmp_path):
    from ouroboros.loop_tool_execution import process_tool_results
    ctx = SimpleNamespace(messages=[], pending_events=[], drive_root=tmp_path, task_id="dialogue-fit",
                          task_metadata={}, event_queue=queue.Queue())
    deliver_owner_event(ctx, {"type": "send_message", "chat_id": 1, "text": "The exact question stays here."})
    pending = pending_owner_dialogue(ctx)
    result = {"tool_call_id": "say", "fn_name": "send_user_message", "result": "OK", "is_error": False,
              "tool_args": {}, "args_for_log": {}, "result_meta": {}}
    def failed_measurement(*_a):
        raise RuntimeError("test: measurement interrupted")
    with pytest.raises(RuntimeError, match="measurement interrupted"):
        process_tool_results([result], ctx.messages, {"tool_calls": []}, lambda *_: None,
                             SimpleNamespace(_ctx=ctx), fit_candidate=failed_measurement)
    assert not ctx.messages and pending_owner_dialogue(ctx) == pending
    process_tool_results([result], ctx.messages, {"tool_calls": []}, lambda *_: None, SimpleNamespace(_ctx=ctx))
    assert _dialogue(ctx.messages) == pending and not pending_owner_dialogue(ctx)
    assert ctx.event_queue.qsize() == 1


# --- a Presence-bound run's words in Main or a Project room, my human's rooms (#3098) -----

PLACE_BOUND = {"presence": {"binding_id": "b1", "place_id": "place-1", "event": {"conversation_key": "slack:c1"}}}


def _place_bound(tmp_path, *, project, event_queue=True):
    from ouroboros.loop_messages import _record_owner_directive
    from ouroboros.projects_registry import bind_task_to_project, create_project

    ctx = SimpleNamespace(messages=[], pending_events=[], drive_root=tmp_path, task_id="place-work",
                          task_metadata=deepcopy(PLACE_BOUND), event_queue=queue.Queue() if event_queue else None,
                          _owner_directives=[])
    chat = 7
    if project:
        made = create_project(tmp_path, "launch", name="Launch")
        bind_task_to_project(tmp_path, ctx.task_id, made["id"], made["chat_id"], origin={"absent": "system"})
        chat = int(made["chat_id"])
    _record_owner_directive(ctx, source="owner_mailbox", content="Is the report ready?", msg_id="m1")
    return ctx, chat


def _owed(ctx):
    from ouroboros.loop_messages import owner_reply_owed

    return owner_reply_owed(ctx)


def test_presence_bound_live_send_in_a_project_room_answers_my_human_and_stays_dialogue(tmp_path):
    ctx, chat = _place_bound(tmp_path, project=True)
    assert _owed(ctx)
    assert deliver_owner_event(ctx, {"type": "send_message", "chat_id": chat, "text": "The report is ready.",
                                     "system_type": "proactive_message"}) == "live"
    assert ctx._owner_reply_revision == 1 and not _owed(ctx)
    [row] = pending_owner_dialogue(ctx)
    assert "The report is ready." in row["content"] and _facts(row)["transport_mode"] == "live"


@pytest.mark.parametrize("case", ["place-local-room", "unreadable", "resolved-peer", "frame-peer"])
def test_presence_bound_send_elsewhere_discharges_and_retains_nothing(tmp_path, monkeypatch, case):
    import ouroboros.tools.owner_delivery as delivery

    ctx, chat = _place_bound(tmp_path, project=case != "place-local-room")
    if case == "unreadable":
        def unavailable(*_args, **_kwargs):
            raise OSError("bindings temporarily unavailable")
        monkeypatch.setattr(delivery, "_delivery_chat", unavailable)
    if case == "resolved-peer":
        monkeypatch.setattr(delivery, "_delivery_chat", lambda *_a: -5)
    if case == "frame-peer":
        chat = -5
    mode = deliver_owner_event(ctx, {"type": "send_message", "chat_id": chat, "text": "Done.",
                                     "system_type": "proactive_message"})
    assert mode == ("deferred" if case == "frame-peer" else "live")
    assert _owed(ctx) and not getattr(ctx, "_owner_reply_revision", None)
    assert not pending_owner_dialogue(ctx)


def test_presence_private_main_contact_still_answers_my_human(tmp_path):
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.control_runtime import _send_user_message

    ctx, chat = _place_bound(tmp_path, project=False)
    ctx.current_chat_id = chat
    ctx.task_metadata["presence"]["event"]["source_event_id"] = "contact-event"
    write_task_result(tmp_path, ctx.task_id, "running", chat_id=chat, metadata=ctx.task_metadata)

    assert _owed(ctx)
    receipt = _send_user_message(ctx, "Privately: it is done.", destination="main")
    assert "accepted for delivery" in receipt, receipt
    event = ctx.event_queue.get_nowait()
    assert (event["chat_id"], event["system_type"]) == (1, "main_notice")
    assert event["progress_meta"]["presence_contact"]["source_event_id"] == "contact-event"
    assert ctx._owner_reply_revision == 1 and not _owed(ctx)
    [row] = pending_owner_dialogue(ctx)
    assert row["content"].endswith("[Exact addressed text]\nPrivately: it is done.")


def test_presence_bound_live_send_in_main_answers_my_human(tmp_path):
    ctx, _chat = _place_bound(tmp_path, project=False)
    assert deliver_owner_event(ctx, {"type": "send_message", "chat_id": 1, "text": "Done; details are here.",
                                     "system_type": "proactive_message"}) == "live"
    assert ctx._owner_reply_revision == 1 and not _owed(ctx)
    assert len(pending_owner_dialogue(ctx)) == 1


def test_presence_bound_deferred_project_words_stay_dialogue_and_answer_nothing(tmp_path):
    """As for any Project work: deferred words are kept, and only a live send answers (``owner_reply_owed``)."""
    ctx, chat = _place_bound(tmp_path, project=True, event_queue=False)
    assert deliver_owner_event(ctx, {"type": "send_message", "chat_id": chat, "text": "Queued report.",
                                     "system_type": "proactive_message"}) == "deferred"
    assert _owed(ctx) and not getattr(ctx, "_owner_reply_revision", None)
    [row] = pending_owner_dialogue(ctx)
    assert "Queued report." in row["content"] and _facts(row)["transport_mode"] == "deferred"
