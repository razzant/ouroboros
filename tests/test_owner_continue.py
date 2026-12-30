"""Owner Batch4 (1A/3A/4A): the Continue of an interrupted root, through its REAL consumers.

``supervisor/continuation_admission.admit_continuation`` (behind ``POST
/api/tasks/{id}/continue``) is driven on an installed queue with durable task
results and a real owner mailbox: crash boundaries, replay after the
successor ended, refusals by typed cause, exact owner sources kept apart from
peer context, the mailbox retained until a Continue copied it, the stale card
pointer, and the held unknown writer.
"""

from __future__ import annotations

import pytest

from tests._budget_pause_exact_helpers import _install_queue
from tests._dialogue import healthy_main_fixture as healthy_main_fixture  # noqa: F401
from tests._owner_continue_helpers import NONCE, _interrupted, _running_predecessor
from tests._store_shared import delete_result, seed_result


def _owner_mail(tmp_path, task_id="pred-1"):
    from ouroboros.owner_mailbox import (
        KIND_OWNER_TEXT, KIND_TASK_MESSAGE, acknowledge_transcript_entry, write_owner_message,
    )

    write_owner_message(tmp_path, "Also add the charts", task_id, msg_id="owner-2", kind=KIND_OWNER_TEXT)
    acknowledge_transcript_entry(tmp_path, task_id, {"msg_id": "owner-2"})
    write_owner_message(tmp_path, "Use last week's numbers", task_id, msg_id="owner-3", kind=KIND_OWNER_TEXT)
    write_owner_message(tmp_path, "peer says hi", task_id, msg_id="peer-1", kind=KIND_TASK_MESSAGE)


# ``accounting_wait_expired``: an earlier version's direct turn whose accounting wait outlived its idle window.
@pytest.mark.parametrize("reason_code", ["", "accounting_wait_expired"], ids=["restart", "accounting_expiry"])
def test_continue_admits_a_new_root_with_exact_owner_sources_and_replays_it_forever(tmp_path, monkeypatch, reason_code):
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor.continuation_admission import admit_continuation

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    returns = {"relay-1": {"relay_id": "relay-1", "source": {"chat_id": 1, "address": "held-row"}}}
    held = {"held-row": {"direction": "in", "chat_id": 1, "text": "quoted words"}}
    _interrupted(tmp_path, reason_code=reason_code, open_relays=returns, held_owner_messages=held)
    _owner_mail(tmp_path)

    first = admit_continuation("pred-1", action_nonce=NONCE)

    assert first["ok"] is True and first["replay"] is False and first["held"] is False
    successor = first["successor_task_id"]
    assert successor != "pred-1" and successor.startswith("pred-1-c")
    row = next(task for task in workers.PENDING if task["id"] == successor)
    assert row["chat_id"] == 7 and row["root_task_id"] == successor and row["deadline_at"].startswith("2099")
    assert row["predecessor_task_id"] == "pred-1"
    meta = row["metadata"]
    assert meta["continuation"]["owner_sources"]["open_relays"] == returns
    assert meta["continuation"]["owner_sources"]["held_owner_messages"] == held
    assert meta["objective_author"]["kind"] == "continuation"
    corpus = [(r["source"], r["content"]) for r in meta["owner_corpus"]]
    assert corpus == [("origin_message", "Write the Friday report"),
                      ("owner_mailbox", "Also add the charts"), ("owner_mailbox", "Use last week's numbers")]
    assert [p["text"] for p in meta["continuation"]["peer_context"]] == ["peer says hi"], \
        "peer mail is context, never an owner source"
    assert "Also add the charts" in row["text"] and "not an owner instruction" in row["text"]
    stored = load_task_result(tmp_path, successor)
    assert stored["status"] == "scheduled" and stored["continuation_admission"]["binding"]["action_nonce"] == NONCE
    claim = load_task_result(tmp_path, "pred-1")["continued_by"]
    assert claim["successor_task_id"] == successor and claim["state"] == "admitted"

    # The same press again: the SAME admission, no second task.
    again = admit_continuation("pred-1", action_nonce=NONCE)
    assert again["replay"] is True and again["successor_task_id"] == successor
    assert [task["id"] for task in workers.PENDING].count(successor) == 1
    # ...even after the successor ended.
    workers.PENDING[:] = []
    write_task_result(tmp_path, successor, "completed", result="done")
    late = admit_continuation("pred-1", action_nonce=NONCE)
    assert late["replay"] is True and late["status"] == "completed" and late["successor_task_id"] == successor
    # A NEW press on the stale card is answered with the accepted successor.
    other = admit_continuation("pred-1", action_nonce="another-press-99")
    assert other == {"ok": False, "error": "already_continued", "successor_task_id": successor}


def test_the_successor_seeds_its_owner_corpus_with_the_owners_words_only(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ouroboros.loop_messages import _initialize_owner_directives
    from supervisor.continuation_admission import admit_continuation

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path)
    ack = admit_continuation("pred-1", action_nonce=NONCE)
    row = next(task for task in workers.PENDING if task["id"] == ack["successor_task_id"])
    ctx = SimpleNamespace(task_metadata=row["metadata"], _owner_directives=[])
    _initialize_owner_directives(ctx, [{"role": "user", "content": row["text"]}])
    assert [d["content"] for d in ctx._owner_directives] == ["Write the Friday report"], \
        "the host-composed work order never becomes an owner directive"


@pytest.mark.parametrize("interval", [None, [], ["Keep the draft private."]], ids=["unobserved", "checked-empty", "withdrawn"])
def test_continue_after_interruption_keeps_the_waiting_answers_recorded_interval(tmp_path, monkeypatch, interval):
    from types import SimpleNamespace

    from ouroboros.answer_facts import AFTER_ANSWER, ANSWER_INTERVAL
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.safety import _exact_call
    from ouroboros.safety_records import owner_card
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor import update_quiz_turn
    from supervisor.continuation_admission import admit_continuation

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    _running_predecessor(tmp_path, "pred-1")
    tool, args = "github_write", {"method": "comment", "repo": "fixture/board", "number": 1, "body": "Draft"}
    raw = _exact_call(tool, args)
    origin = {"chat_id": 7, "client_message_id": "quiz_late_answer:asker:q1"}
    block = {"quiz_id": "q1", "state": "answered", "answered_after_terminal": True,
             "question": raw, "options": ["Send the draft"], "answered_index": 0}
    metadata = {"origin_message_ref": origin, update_quiz_turn.WINDOW: 12, "late_answer": {
        "task_id": "asker", "quiz_id": "q1", "answer_snapshot": {"task_id": "asker", "quiz": block}}}
    write_task_result(tmp_path, "pred-1", "running", task_attempt=1, metadata=metadata,
                      origin_message_ref=origin, origin_message_text="1. Send the draft")
    if interval is not None:
        observed = [{"chat_id": 7, "ts": "2026-12-16T08:01:00Z", "row_sha256": "a" * 64, "text": text}
                    for text in interval]
        monkeypatch.setattr(update_quiz_turn, "post_answer_context", lambda *_: observed)
        ctx = SimpleNamespace(task_id="pred-1", task_attempt=1, drive_root=tmp_path, task_metadata=dict(metadata))
        update_quiz_turn.append_post_answer_context(ctx, [])
    # The worker dies before review evidence or its model's transcript is captured. Only CURRENT survives.
    write_task_result(tmp_path, "pred-1", "cancelled", cancel_origin={"source": "snapshot_restore"}, result="Interrupted")
    stored = load_task_result(tmp_path, "pred-1")
    assert not stored.get("review_evidence") and AFTER_ANSWER not in stored["metadata"]["late_answer"]
    assert (ANSWER_INTERVAL in stored) == (interval is not None)
    monkeypatch.setattr(update_quiz_turn, "post_answer_context", lambda *_: pytest.fail("Continue may not read the source room"))
    admitted = admit_continuation("pred-1", action_nonce=NONCE)
    if interval is None:
        assert admitted == {"ok": False, "error": "owner_source_missing", "gaps": ["post_answer_owner_context_unavailable"]}
        assert not workers.PENDING
        return

    assert admitted["ok"], admitted
    row = next(task for task in workers.PENDING if task["id"] == admitted["successor_task_id"])
    ctx = SimpleNamespace(task_metadata=row["metadata"], _owner_directives=[], drive_root=tmp_path)
    _initialize_owner_directives(ctx, [{"role": "user", "content": row["text"]}])
    [pressed] = ctx._owner_directives
    assert pressed["source"] == "owner_press" and pressed["content"] == "1. Send the draft"
    subject = lambda: (raw, [], True, [])
    match, stale = owner_card(ctx, subject, with_stale=True)
    assert stale == bool(interval) and (match is None) == bool(interval)
    assert raw in row["text"]
    if interval:
        assert row["text"].count(interval[0]) == 1
        assert row["metadata"]["owner_corpus"][0][AFTER_ANSWER][0]["content"] == interval[0]


def test_the_opening_names_the_predecessors_tree_and_its_reader_without_counters_or_an_owner_door(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.task_results import write_task_result
    from supervisor.continuation_admission import admit_continuation

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, swarm_fanout_rollup={"children": 0, "terminal": 0})
    for child, parent, status in (("child-a", "pred-1", "completed"), ("child-b", "pred-1", "failed"),
                                  ("grand-1", "child-a", "completed")):
        write_task_result(tmp_path, child, status, parent_task_id=parent, root_task_id="pred-1", result="its final")
    ack = admit_continuation("pred-1", action_nonce=NONCE)
    row = next(task for task in workers.PENDING if task["id"] == ack["successor_task_id"])
    tree = next((line for line in row["text"].splitlines() if line.startswith("Its helper tree")), "")
    assert "child-a (completed), child-b (failed), grand-1 (completed, under child-a)" in tree, row["text"]
    assert "get_task_result(task_id=<id>)" in tree and "include_work_order_source=True" in tree
    assert "pred-1 (" not in tree and "swarm_fanout" not in row["text"], "no counters copied, the root not its own child"
    assert [(r["source"], r["content"]) for r in row["metadata"]["owner_corpus"]] == [
        ("origin_message", "Write the Friday report")]
    ctx = SimpleNamespace(task_metadata=row["metadata"], _owner_directives=[])
    _initialize_owner_directives(ctx, [{"role": "user", "content": row["text"]}])
    assert [d["content"] for d in ctx._owner_directives] == ["Write the Friday report"], "the tree opens no owner door"
    # Its own Continue had no helper, yet it may still decide the first task's results: the rule and that task are named.
    workers.PENDING.clear()
    write_task_result(tmp_path, row["id"], "cancelled", cancel_origin={"source": "snapshot_restore"})
    again = admit_continuation(row["id"], action_nonce=NONCE)
    text = next(task for task in workers.PENDING if task["id"] == again["successor_task_id"])["text"]
    assert "It had no helpers of its own; task pred-1, which it continued, may have had some. No helper" in text, text
    assert "integrate_subagent_patch(task_id=...)" in text and "Its helper tree" not in text


@pytest.mark.parametrize("origin,reason_code,refusal", [
    ({"source": "http_single", "reason": "Stop now"}, "", "stopped_by_owner"),
    ({"source": "panic"}, "", "stopped_by_owner"),
    ({}, "", "interruption_cause_unrecorded"),
])
def test_continue_is_refused_after_a_stop_a_panic_or_an_unrecorded_cause(tmp_path, monkeypatch, origin,
                                                                        reason_code, refusal):
    from ouroboros.task_results import load_task_result
    from supervisor.continuation_admission import admit_continuation

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, origin=origin)
    outcome = admit_continuation("pred-1", action_nonce=NONCE)
    assert outcome["ok"] is False and outcome["error"] == refusal
    assert "continued_by" not in load_task_result(tmp_path, "pred-1") and workers.PENDING == []


@pytest.mark.parametrize("case", [
    "confirmed", "received", "caller-classified", "inline", "unrelated", "old-attempt", "ready", "unknown", "hard-stop",
    "spent-group", "late", "unknown-route", "old-round", "string-round", "string-attempt", "accepted", "accepted-not-started",
    "generic-429", "candidate", "retained-candidate", "selected-answer", "commentary", "tool-prose", "stored-commentary",
    "progress", "merged", "queued", "interrupted-tool", "timeout-tool", "unknown-image",
    "finish-tool", "malformed-finish", "browser-unknown", "browser-legacy-error", "pending-tool", "live-delegate",
    "recovered-final", "other-request"])
def test_promoted_project_quota_requires_a_proven_no_send_before_manual_continue(tmp_path, monkeypatch, case):
    from tests.test_quota_fallback import check_promoted_project_quota_continue

    check_promoted_project_quota_continue(tmp_path, monkeypatch, case)


@pytest.mark.parametrize("answer,bound,origin,attempt", [("delivered", True, "model_final", 2),
    ("owed", True, "model_final", 2),  # answer is the snapshot at adoption, unchanged by the own late receipt
    ("delivered", True, "model_final", 1), ("owed", False, "model_final", 2),
    ("exhausted", False, "model_final", 2), ("delivered", False, "model_final", 2),
    ("delivered", True, "host_salvage", 2)])
def test_an_adopted_final_does_not_admit_another_answer(tmp_path, monkeypatch, answer, bound, origin, attempt):
    from ouroboros.owner_continue import continuation_offer
    from ouroboros.task_results import load_task_result
    from supervisor.continuation_admission import admit_continuation

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, reason_code="finalization_incomplete", terminal_origin=origin, task_attempt=2,
                 finalization_recovery={"answer": answer, "delivery_bound": bound, "attempt": attempt,
                                        "delivery_id": "final:pred-1:0000000000000000"})
    row = load_task_result(tmp_path, "pred-1")
    expected = ("finalization_incomplete_delivered", "final_answer_delivered") if bound and attempt == 2 and origin == "model_final" else (
        "finalization_incomplete", "finalization_delivery_unconfirmed")
    assert (row["status"], row["reason_code"]) == ("failed", "finalization_incomplete")
    offer = continuation_offer(row, "pred-1")
    assert (offer["eligible"], offer["cause"], offer["refusal"]) == (False, *expected)
    assert admit_continuation("pred-1", action_nonce=NONCE) == {
        "ok": False, "cause": expected[0], "error": expected[1]}
    assert not workers.PENDING and "continued_by" not in load_task_result(tmp_path, "pred-1")


@pytest.mark.parametrize("terminal,refusal", [
    ({"cancel_origin": {"source": "http_single", "reason": "Stop now"}}, "stopped_by_owner"),
    ({"deadline_at": "2000-01-01T00:00:00+00:00"}, "hard_limit_reached"),
    ({"status": "completed"}, "author_finished"),
], ids=["stop", "deadline", "answered"])
def test_an_accounting_expiry_never_outranks_a_stop_or_a_whole_work_bound(tmp_path, monkeypatch, terminal, refusal):
    """The new technical cause admits only what it names: a recorded owner Stop or Panic, the work's own
    reached deadline or money, and a finished answer still refuse, write no claim and queue nothing."""
    from ouroboros.task_results import load_task_result
    from supervisor.continuation_admission import admit_continuation

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, reason_code="accounting_wait_expired")
    seed_result(tmp_path, "pred-1", {**load_task_result(tmp_path, "pred-1"), **terminal})
    outcome = admit_continuation("pred-1", action_nonce=NONCE)
    assert outcome["ok"] is False and outcome["error"] == refusal
    assert workers.PENDING == [] and "continued_by" not in load_task_result(tmp_path, "pred-1")


_STAMP = "delegated_custody_unreconciled"


@pytest.mark.parametrize("carried,recorded,resumed,source,limits,earlier,refusal", [
    ("budget_exhausted", "dated", False, "owner_restart", {}, "budget_exhausted", ""),
    ("budget_exhausted", "", False, "owner_restart", {}, None, ""),
    ("budget_exhausted", "dated", False, "http_single", {}, "budget_exhausted", "stopped_by_owner"),
    ("", "", False, "owner_restart", {"deadline_at": "2000-01-01T00:00:00+00:00"}, None, "hard_limit_reached"),
    ("budget_exhausted", "dated", True, "owner_restart", {}, "budget_exhausted", ""),
    ("budget_exhausted", "undated", True, "owner_restart", {}, None, ""),
], ids=["dated-pause-from-its-producer", "lonely-inherited-code", "owner-stop", "recorded-deadline",
        "dated-pause-lifted-by-the-real-resume", "undated-pause-lifted-by-the-real-resume"])
def test_pool_cancel_names_an_earlier_stop_only_where_the_row_recorded_one(
        tmp_path, monkeypatch, carried, recorded, resumed, source, limits, earlier, refusal):
    """#3210. The cancel states its own cause (``cancel_origin``; ``reason_code`` becomes ``cancelled``) and may name beside
    it, as an observation only (``earlier_stop``, which Continue never reads), a budget pause THIS row recorded: the code with
    its producer's dated pause record (``worker_assignment``: ``paused_before_dispatch``, ``paused_at``), or that dated record
    as the real explicit Resume (``queue_transitions``) leaves it: status ``resumed``, code cleared. A code alone proves no
    event (no writer of a running or interrupted row records a budget stop), nor does an undated record (an event-shaped
    pause, or what a held selection writes): that is unknown, not an earlier stop. A Stop and a deadline the work recorded
    decide Continue as ever, label or none."""
    from types import SimpleNamespace

    from ouroboros.cancel_intents import request_cancel
    from ouroboros.outcomes import normalize_outcome_axes
    from ouroboros.owner_continue import continuation_eligibility
    from ouroboros.project_dialogue import _completion_verdict
    from ouroboros.server_routing_context import _ended_work_facts
    from ouroboros.task_results import (
        STATUS_INTERRUPTED, STATUS_RUNNING, STATUS_SCHEDULED, load_task_result, write_task_result,
    )
    from supervisor.queue_transitions import resume_budget_paused_task

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    events = []
    monkeypatch.setattr(workers, "get_event_q", lambda: SimpleNamespace(put=events.append))
    tid = "pred-1"
    pause = {"status": "paused_before_dispatch", "scope": "global", "physical_calls": 0, "replay_safe": True,
             "auto_resume": False, "resume_policy": "manual_same_generation",
             **({"paused_at": "2026-11-17T09:00:00+00:00"} if recorded == "dated" else {})}
    if carried:  # ``worker_assignment``'s pause (one write: the code and its record, explicit zero calls) or the code alone
        write_task_result(tmp_path, tid, STATUS_SCHEDULED, reason_code=carried, **({"resource_limit": pause} if recorded else {}))
    if resumed:  # the REAL explicit Resume lifts it: its record kept whole under status ``resumed``, the code cleared
        workers.PENDING.append({"id": tid, "type": "task", "chat_id": 7, "_attempt": 1,
                                "admitted_dispatch": "none", "_budget_pause": pause})
        assert (outcome := resume_budget_paused_task(tid))["ok"], outcome
    _running_predecessor(tmp_path, tid)
    write_task_result(tmp_path, tid, STATUS_RUNNING, task_attempt=1, result="Task is running.", **limits)
    write_task_result(tmp_path, tid, STATUS_INTERRUPTED, result="Worker process died mid-task (attempt 1). Retrying.")
    held = load_task_result(tmp_path, tid)
    assert held.get("reason_code", "") == ("" if resumed else carried), "the premise: the code only rode along"
    if resumed:  # what the real writer left: the pause record whole under a lifted status
        assert held["resource_limit"]["status"] == "resumed" and held["resource_limit"].get("paused_at") == pause.get("paused_at")
    if source:
        intent = request_cancel(tmp_path, tid, source=source, requested_stop_policy="immediate",
                                reason="Owner restart" if source == "owner_restart" else "Owner requested a stop")
    assert workers._settle_terminalization_task(
        {"id": tid, "_attempt": 1}, status="cancelled", reason="External cancellation", trigger="worker_pool_kill",
        stop_source="owner_restart" if source else "", reconcile_delegate_custody=False)
    assert [(e["task_id"], e["status"]) for e in events if e["type"] == "task_done"] == [(tid, "cancelled")]
    row = load_task_result(tmp_path, tid, strict=True)
    axes = normalize_outcome_axes(row)
    execution = axes["execution"]
    assert row["status"] == row["reason_code"] == execution["status"] == execution["reason_code"] == "cancelled"
    assert execution.get("earlier_stop") == _ended_work_facts(row, tid).get("earlier_stop") == earlier
    assert ("Earlier recorded stop:" in _completion_verdict(row, {})) is bool(earlier)
    if source:
        assert row["cancel_origin"]["request_id"] == intent["request_id"]
    assert (row.get("cancel_origin") or {}).get("source") == (source or None)
    verdict = continuation_eligibility(row, tid)
    assert (verdict["eligible"], verdict["refusal"]) == (not refusal, refusal)
    view_only = {**row, "outcome_axes": {**axes, "execution": {k: v for k, v in execution.items() if k != "earlier_stop"}}}
    assert continuation_eligibility(view_only, tid) == verdict, "an observation: Continue never reads it"


@pytest.mark.parametrize("settled,stop_source,refusal", [
    ({"status": "failed", "reason_code": "budget_exhausted",
      "result": "Budget exhausted after prior dispatch; cancel or start a new run."}, "", "hard_limit_reached"),
    ({"status": "cancelled", "cancel_origin": {"source": "http_single", "reason": "Stop now"},
      "result": "Task cancelled by user/agent request."}, "owner_restart", "stopped_by_owner"),
], ids=["recorded-hard-limit", "owner-stop"])
def test_a_writer_that_settles_the_row_after_the_pool_pre_read_keeps_its_whole_row(
        tmp_path, monkeypatch, settled, stop_source, refusal):
    """The pool writer reads the row before it writes, and the reducer lets a rewrite with the SAME terminal status
    through, so a writer that settled the task in that gap lost its result, cause, author and stop origin to the
    pool's own (an owner Stop turned into a Restart, a hard limit into a worker failure). The gap is generated
    without a process: the real pre-read, then the neighbour's real publication, then the pool's write."""
    from ouroboros import task_results
    from ouroboros.owner_continue import continuation_eligibility
    from tests._store_shared import read_result, result_signature

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    tid, status = "pred-1", settled["status"]
    _running_predecessor(tmp_path, tid)
    read, race = task_results.load_task_result, {"armed": True}

    def read_then_lose_the_race(root, task_id, **kwargs):
        seen = read(root, task_id, **kwargs)  # the row is still live: the pre-read passes
        if race.pop("armed", False):
            task_results.write_task_result(root, task_id, status, **{k: v for k, v in settled.items() if k != "status"})
            race["after"] = (result_signature(root, task_id), read_result(root, task_id))
        return seen

    monkeypatch.setattr(task_results, "load_task_result", read_then_lose_the_race)
    assert workers._write_failure_result(
        tid, reason="External cancellation", status=status, stop_source=stop_source) == status
    assert race["after"] == (result_signature(tmp_path, tid), read_result(tmp_path, tid)), "the pool's write left the row alone"
    row = read_result(tmp_path, tid)
    assert row["result"] == settled["result"] and row.get("cancel_origin") == settled.get("cancel_origin")
    assert continuation_eligibility(row, tid)["refusal"] == refusal


def test_legacy_cancel_with_its_own_technical_reason_still_admits_continue(tmp_path, monkeypatch):
    from ouroboros.server_routing_context import _ended_work_facts
    from ouroboros.task_results import load_task_result
    from supervisor.continuation_admission import admit_continuation

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, origin={})
    row = seed_result(tmp_path, "pred-1", {**load_task_result(tmp_path, "pred-1"), "reason_code": "provider_failure"})
    facts = _ended_work_facts(row, "pred-1")
    assert facts["cause"] == "provider_failure" and "earlier_stop" not in facts
    assert admit_continuation("pred-1", action_nonce=NONCE)["ok"]
    assert workers.PENDING[0]["metadata"]["continuation"]["cause"] == "provider_failure"


@pytest.mark.parametrize("stored,admitted,cause_or_refusal", [
    ({"reason_code": "provider_failure", "delegated_runs_unreconciled": ["run-open"],
      "outcome_axes": {"execution": {"status": "infra_failed", "reason_code": "provider_failure"}}},
     True, "provider_failure"),
    ({"reason_code": _STAMP, "outcome_axes": {"execution": {"status": "infra_failed", "reason_code": "provider_failure"}}},
     True, "provider_failure"),
    ({"status": "completed", "reason_code": _STAMP,
      "outcome_axes": {"execution": {"status": "best_effort", "reason_code": "round_limit"}}}, True, "round_limit"),
    ({"reason_code": _STAMP, "cancel_origin": {"source": "http_single", "reason": "Stop now"},
      "outcome_axes": {"execution": {"status": "failed", "reason_code": "provider_failure"}}}, False, "stopped_by_owner"),
    ({"reason_code": _STAMP, "outcome_axes": {"execution": {"status": "failed", "reason_code": "budget_exhausted"}}},
     False, "hard_limit_reached"),
    ({"status": "completed", "reason_code": _STAMP,
      "outcome_axes": {"execution": {"status": "ok", "reason_code": "final_message"}}}, False, "author_finished"),
    ({"reason_code": _STAMP, "outcome_axes": {"execution": {"status": "failed"}}}, False, "interruption_cause_unrecorded"),
    ({"reason_code": _STAMP, "outcome_axes": {"execution": {"status": "failed", "reason_code": _STAMP}}},
     False, "interruption_cause_unrecorded"),
], ids=["new-provider-failure", "legacy-provider-failure", "legacy-technical-rail", "legacy-owner-stop",
        "legacy-hard-bound", "legacy-completed-author", "legacy-missing-cause", "legacy-stamp-read-back-as-cause"])
def test_continue_reads_a_custody_stamp_by_the_cause_beneath_it(tmp_path, monkeypatch, stored, admitted,
                                                                cause_or_refusal):
    """#1583: an open debt never was the cause. A new row keeps its own reason; an older row's
    custody stamp is read beneath, from its typed execution reason (never prose), and every
    guard still answers first: a Stop, a hard bound and a finished answer refuse, and a stamped
    row whose cause was never recorded still refuses, naming the stamp. History keeps its bytes."""
    from ouroboros.task_results import load_task_result
    from supervisor.continuation_admission import admit_continuation

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, reason_code="provider_failure")
    seed_result(tmp_path, "pred-1", {**load_task_result(tmp_path, "pred-1"), **stored})
    before = load_task_result(tmp_path, "pred-1")
    outcome = admit_continuation("pred-1", action_nonce=NONCE)
    after = load_task_result(tmp_path, "pred-1")
    assert {key: after.get(key) for key in ("reason_code", "outcome_axes")} == {
        key: before.get(key) for key in ("reason_code", "outcome_axes")}, "no migration of the stored row"
    if not admitted:
        assert outcome["ok"] is False and outcome["error"] == cause_or_refusal
        assert outcome["cause"] == {"stopped_by_owner": "http_single", "hard_limit_reached": "budget_exhausted",
                                    "author_finished": "finished", "interruption_cause_unrecorded": _STAMP}[
            cause_or_refusal], "a refusal names the guard's own fact, or the stamp it could not see beneath"
        assert workers.PENDING == [] and "continued_by" not in after
        return
    assert outcome["ok"] is True and outcome["held"] is False
    row = next(task for task in workers.PENDING if task["id"] == outcome["successor_task_id"])
    assert row["metadata"]["continuation"]["cause"] == cause_or_refusal
    assert _STAMP not in row["text"], "the successor's work order names the real cause"


def test_a_legacy_stamped_root_with_a_live_writer_is_held_not_doubled(tmp_path, monkeypatch):
    """The cause beneath the stamp admits Continue; a writer that really remains unsettled still holds it."""
    from ouroboros.task_results import STATUS_RUNNING, load_task_result, write_task_result
    from supervisor.continuation_admission import admit_continuation

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, reason_code=_STAMP,
                 outcome_axes={"execution": {"status": "infra_failed", "reason_code": "provider_failure"}})
    assert load_task_result(tmp_path, "pred-1")["reason_code"] == _STAMP
    write_task_result(tmp_path, "pred-child", STATUS_RUNNING, chat_id=7)
    workers.RUNNING["pred-child"] = {"task": {"id": "pred-child", "root_task_id": "pred-1",
                                              "parent_task_id": "pred-1"}, "worker_id": 0, "attempt": 1}
    ack = admit_continuation("pred-1", action_nonce=NONCE)
    assert ack["ok"] is True and ack["held"] is True
    assert ack["blockers"] == [{"kind": "running_member", "task_id": "pred-child"}]
    assert [task["id"] for task in workers.PENDING] == [ack["successor_task_id"]]


def test_a_finished_answer_and_a_live_task_refuse_while_a_technical_limit_admits(tmp_path, monkeypatch):
    from ouroboros.task_results import STATUS_RUNNING, write_task_result
    from supervisor.continuation_admission import admit_continuation

    _install_queue(tmp_path, monkeypatch)
    write_task_result(tmp_path, "done-1", "completed", chat_id=7, root_task_id="done-1")
    assert admit_continuation("done-1", action_nonce=NONCE)["error"] == "author_finished"
    write_task_result(tmp_path, "live-1", STATUS_RUNNING, chat_id=7, root_task_id="live-1")
    assert admit_continuation("live-1", action_nonce=NONCE)["error"] == "predecessor_live"
    _interrupted(tmp_path, "limit-1", reason_code="round_limit")
    assert admit_continuation("limit-1", action_nonce=NONCE)["ok"] is True


def test_a_deep_self_review_refuses_continue_by_type_and_writes_nothing_while_an_ordinary_root_admits(
        tmp_path, monkeypatch):
    """A deep self-review keeps no saved midpoint: its Continue would start an ordinary task under its name. The
    refusal is typed and early: no claim, no successor row, no offer on the card; the same record of an ordinary
    root admits."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.task_continue import api_task_continue
    from ouroboros.owner_continue import continuation_offer
    from ouroboros.task_results import load_task_result
    from supervisor.continuation_admission import admit_continuation

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    for task_id, task_type in (("review-1", "deep_self_review"), ("ordinary-1", "task")):
        _interrupted(tmp_path, task_id, task_contract={"task_type": task_type})
    refused = {"eligible": False, "cause": "deep_self_review", "refusal": "deep_review_restart_required"}
    assert continuation_offer(load_task_result(tmp_path, "review-1"), "review-1") == refused
    assert admit_continuation("review-1", action_nonce=NONCE) == {
        "ok": False, "error": "deep_review_restart_required", "cause": "deep_self_review"}
    client = TestClient(Starlette(routes=[Route("/api/tasks/{task_id}/continue", api_task_continue,
                                                methods=["POST"])]))
    answer = client.post("/api/tasks/review-1/continue", json={"action_nonce": NONCE})
    assert answer.status_code == 409 and answer.json()["reason_code"] == "deep_review_restart_required"
    stored = load_task_result(tmp_path, "review-1")
    assert not {"continued_by", "superseded_by", "retry_task_id"} & set(stored) and workers.PENDING == []
    assert continuation_offer(load_task_result(tmp_path, "ordinary-1"), "ordinary-1")["eligible"] is True
    assert admit_continuation("ordinary-1", action_nonce=NONCE)["ok"] is True
    # A finished review and an owner-stopped one keep their own refusals (no "start it again" note on a success).
    from ouroboros.task_results import write_task_result

    write_task_result(tmp_path, "review-done", "completed", chat_id=7, root_task_id="review-done",
                      task_contract={"task_type": "deep_self_review"}, result="report")
    assert continuation_offer(load_task_result(tmp_path, "review-done"), "review-done")["refusal"] == "author_finished"
    _interrupted(tmp_path, "review-stopped", origin={"source": "http_single", "reason": "Stop now"},
                 task_contract={"task_type": "deep_self_review"})
    assert continuation_offer(load_task_result(tmp_path, "review-stopped"), "review-stopped")["refusal"] == (
        "stopped_by_owner")


def test_an_older_bound_claim_on_a_deep_self_review_creates_no_successor_while_an_admitted_one_answers(
        tmp_path, monkeypatch):
    """A claim bound before this refusal, with no successor row yet, must not create an ordinary task on replay; a
    successor that was really admitted is still answered with its receipt; an ordinary root's bound claim completes."""
    from ouroboros.task_results import load_task_result
    from supervisor.continuation_admission import admit_continuation

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    real_persist = queue.persist_queue_snapshot
    for task_id in ("bound-review", "bound-task"):
        _interrupted(tmp_path, task_id, task_contract={"task_type": "task"})
        monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": False)
        assert admit_continuation(task_id, action_nonce=NONCE)["error"] == "queue_snapshot_persist_failed"
        monkeypatch.setattr(queue, "persist_queue_snapshot", real_persist)
        assert load_task_result(tmp_path, task_id)["continued_by"]["state"] == "bound"
    # The first record names a deep self-review (an older admission, before the kind refusal).
    seed_result(tmp_path, "bound-review", {**load_task_result(tmp_path, "bound-review"),
                                            "task_contract": {"task_type": "deep_self_review"}})
    assert admit_continuation("bound-review", action_nonce=NONCE) == {
        "ok": False, "error": "deep_review_restart_required", "cause": "deep_self_review"}
    assert workers.PENDING == []
    assert admit_continuation("bound-task", action_nonce=NONCE)["ok"] is True  # the ordinary kind completes
    _interrupted(tmp_path, "admitted-review", task_contract={"task_type": "task"})
    admitted = admit_continuation("admitted-review", action_nonce=NONCE)
    assert admitted["ok"] is True
    seed_result(tmp_path, "admitted-review", {**load_task_result(tmp_path, "admitted-review"),
                                               "task_contract": {"task_type": "deep_self_review"}})
    again = admit_continuation("admitted-review", action_nonce=NONCE)
    assert again["ok"] is True and again["successor_task_id"] == admitted["successor_task_id"]


def test_a_deep_self_review_queued_through_the_real_admission_is_recognised_before_it_starts(tmp_path, monkeypatch):
    """The kind is recorded at admission: the scheduled receipt carries the contract (in its metadata), so a review
    interrupted before its first run is refused too."""
    from ouroboros.owner_continue import continuation_eligibility, recorded_task_type
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor import queue as q

    from tests.test_owner_wait_pool import InputQueue, Process
    from tests.worker_pool_support import affirm_ready

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    slot = workers.Worker(0, Process(42), InputQueue())  # a started pool: the review needs one
    affirm_ready(slot)
    workers.WORKERS[0] = slot
    said = []
    monkeypatch.setattr(q, "send_with_budget", lambda *a, **k: said.append(a), raising=False)
    monkeypatch.setattr(q, "load_state", lambda: {"owner_chat_id": 7}, raising=False)
    tid = q.queue_deep_self_review_task(reason="owner:/review", force=True, chat_id=7)
    assert tid, said
    stored = load_task_result(tmp_path, tid)
    assert stored["status"] == "scheduled" and recorded_task_type(stored) == "deep_self_review"
    write_task_result(tmp_path, tid, "cancelled", result="interrupted",
                      cancel_origin={"source": "snapshot_restore", "reason": "server_shutdown"})
    assert continuation_eligibility(load_task_result(tmp_path, tid), tid)["refusal"] == "deep_review_restart_required"


def test_the_continues_barriers_run_outside_q_and_its_record_is_written_with_the_row_still_queued(tmp_path, monkeypatch):
    """Q spans memory only: the successor is enqueued under Q, its snapshot published outside it, its result row
    written under Q again (the row revalidated still queued), its final publication outside Q once more."""
    from supervisor.continuation_admission import admit_continuation

    queue, _state, _workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path)
    seen = []
    real = queue.persist_queue_snapshot
    monkeypatch.setattr(queue, "persist_queue_snapshot",
                        lambda reason="": seen.append((reason, queue._queue_lock._is_owned())) or real(reason=reason))
    answer = admit_continuation("pred-1", action_nonce=NONCE)
    assert answer["ok"] is True
    barriers = [(reason, under_q) for reason, under_q in seen if reason.startswith("owner_continue")]
    assert barriers == [("owner_continue_admitted", False), ("owner_continue_committed", False)]


def test_a_stop_that_takes_the_row_between_the_holds_leaves_the_record_unwritten_and_the_answer_unconfirmed(tmp_path, monkeypatch):
    """The window the two holds open: a Stop's custody can pop the queued successor before its record is written.
    The admission writes no scheduled record over the Stop's, answers unconfirmed (the same nonce reads the
    recorded outcome), and the reservation is released."""
    from ouroboros.task_results import load_task_result
    from supervisor.continuation_admission import admit_continuation

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path)
    real = queue.persist_queue_snapshot

    def stop_during_the_barrier(reason=""):
        answered = real(reason=reason)
        if reason == "owner_continue_admitted":  # as a Stop's custody would, under Q, after the barrier's capture
            with queue._queue_lock:
                workers.PENDING[:] = [row for row in workers.PENDING if not str(row.get("id") or "").startswith("pred-1-")]
        return answered

    monkeypatch.setattr(queue, "persist_queue_snapshot", stop_during_the_barrier)
    answer = admit_continuation("pred-1", action_nonce=NONCE)
    assert answer["ok"] is False and answer["error"] == "continuation_unconfirmed" and answer["unconfirmed"]
    assert workers.PENDING == [] and load_task_result(tmp_path, answer["successor_task_id"]) is None
    assert queue.ADMISSION_RESERVATIONS == {}


def test_crash_after_the_claim_or_after_the_snapshot_converges_on_one_identity(tmp_path, monkeypatch):
    """Claim written, then the process died: the same nonce completes THAT admission.
    Queue row persisted but no result row: the same nonce recovers it, never twice.
    A failed snapshot refuses without a queue row and keeps the claim for the retry."""
    from ouroboros.task_results import load_task_result
    from supervisor import continuation_admission as admission
    from supervisor.continuation_admission import admit_continuation

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path)
    real_persist = queue.persist_queue_snapshot
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": False)
    failed = admit_continuation("pred-1", action_nonce=NONCE)
    assert failed["ok"] is False and failed["error"] == "queue_snapshot_persist_failed"
    assert workers.PENDING == [] and load_task_result(tmp_path, failed["successor_task_id"]) is None
    assert load_task_result(tmp_path, "pred-1")["continued_by"]["state"] == "bound"
    assert admit_continuation("pred-1", action_nonce="different-press")["error"] == "already_continued"
    monkeypatch.setattr(queue, "persist_queue_snapshot", real_persist)
    retried = admit_continuation("pred-1", action_nonce=NONCE)
    assert retried["ok"] is True and retried["successor_task_id"] == failed["successor_task_id"]

    # Queue row present, result row lost: recovered as the SAME admission.
    successor = retried["successor_task_id"]
    delete_result(tmp_path, successor)
    recovered = admit_continuation("pred-1", action_nonce=NONCE)
    assert recovered["replay"] is True and recovered.get("recovered") is True
    assert [task["id"] for task in workers.PENDING].count(successor) == 1
    assert load_task_result(tmp_path, successor)["continuation_admission"]["binding"]["action_nonce"] == NONCE
    assert admission._replay(queue, "pred-1", "nonce-of-someone-else", successor)["error"] \
        == "continuation_identity_conflict"


@pytest.mark.parametrize("reason_code", ["", "accounting_wait_expired"], ids=["restart", "accounting_expiry"])
def test_an_unsettled_writer_holds_the_same_continue_until_a_fresh_check_releases_it(tmp_path, monkeypatch, reason_code):
    """A child of the interrupted root still RUNS: the Continue is admitted but
    HELD (no diagnostic successor, no second writer). Resume refuses while it
    runs; the child's terminal reconciles and releases the SAME task."""
    from ouroboros.task_results import STATUS_RUNNING, write_task_result
    from supervisor.continuation_admission import admit_continuation, release_settled_continuations
    from supervisor.events_budget import HOLD_CONTINUATION_WRITER, budget_hold_fact

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, reason_code=reason_code)
    write_task_result(tmp_path, "pred-child", STATUS_RUNNING, chat_id=7)
    workers.RUNNING["pred-child"] = {"task": {"id": "pred-child", "root_task_id": "pred-1",
                                              "parent_task_id": "pred-1"}, "worker_id": 0, "attempt": 1}

    ack = admit_continuation("pred-1", action_nonce=NONCE)
    assert ack["ok"] is True and ack["held"] is True
    assert ack["blockers"] == [{"kind": "running_member", "task_id": "pred-child"}]
    held = next(task for task in workers.PENDING if task["id"] == ack["successor_task_id"])
    assert budget_hold_fact(held)["reason"] == HOLD_CONTINUATION_WRITER
    refused = queue.resume_budget_paused_task(held["id"])
    assert refused["ok"] is False and refused["error"] == "predecessor_writers_unsettled"
    assert release_settled_continuations("pred-1") == []

    workers.RUNNING.pop("pred-child")
    assert release_settled_continuations("pred-1") == [held["id"]]
    assert budget_hold_fact(held) is None


def test_cleanup_retains_acknowledged_owner_rows_before_unlink(tmp_path, monkeypatch):
    from ouroboros.owner_mailbox import _mailbox_path
    from ouroboros.task_custody import settle_task_mailbox
    from ouroboros.task_results import load_task_result
    from ouroboros.owner_continue import owner_sources

    _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, root_phase_checkpoint={}, child_ref_promotion={})
    _owner_mail(tmp_path)
    assert settle_task_mailbox(tmp_path, "pred-1", tmp_path)
    assert not _mailbox_path(tmp_path, "pred-1").exists()
    sources = owner_sources(tmp_path, load_task_result(tmp_path, "pred-1"), "pred-1")
    assert not sources["gaps"]
    assert [r["content"] for r in sources["later"]] == ["Also add the charts", "Use last week's numbers"]


@pytest.mark.parametrize("followup", [False, True], ids=["nul-tail", "nul-before-next-letter"])
def test_nul_damage_keeps_mail_and_acks_without_authorizing_continue(tmp_path, monkeypatch, followup):
    from ouroboros.owner_mailbox import _ack_path, _mailbox_path, sweep_settled_owner_mailboxes, write_owner_message
    from ouroboros.task_results import write_task_result
    from supervisor.continuation_admission import admit_continuation

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    task = "pred-1"
    _running_predecessor(tmp_path, task)
    _owner_mail(tmp_path, task)
    mailbox, acks = _mailbox_path(tmp_path, task), _ack_path(tmp_path, task)
    read, unread, peer, _ = mailbox.read_text(encoding="utf-8").split("\n")
    receipts = acks.read_bytes()
    damaged = mailbox.read_bytes() + b"\x00" * 4096
    mailbox.write_bytes(damaged)
    later = []
    if followup:
        assert write_owner_message(tmp_path, "Another correction", task, msg_id="owner-4")
        assert mailbox.read_bytes().startswith(damaged + b"\n")
        later = [mailbox.read_bytes()[len(damaged) + 1:].decode("utf-8").removesuffix("\n")]

    evidence = mailbox.read_bytes()
    result = write_task_result(tmp_path, task, "failed", reason_code="worker_crash_signal", result="crashed")
    assert result["owner_mailbox"]["rows"] == [read, unread, *later]
    assert result["unread_mailbox"]["rows"] == [unread, peer, *later]
    assert result["owner_mailbox"]["read_complete"] is False
    assert result["unread_mailbox"]["read_complete"] is False
    assert sweep_settled_owner_mailboxes(tmp_path) == {"removed": [], "kept": 1}
    assert admit_continuation(task, action_nonce=NONCE) == {
        "ok": False, "error": "owner_source_missing", "gaps": ["owner_mailbox_unreadable"]}
    assert not workers.PENDING and mailbox.read_bytes() == evidence and acks.read_bytes() == receipts


def test_an_unreadable_owner_mailbox_refuses_instead_of_inventing_owner_text(tmp_path, monkeypatch):
    from ouroboros.owner_mailbox import _mailbox_path
    from supervisor.continuation_admission import admit_continuation

    _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path)
    path = _mailbox_path(tmp_path, "pred-1")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"msg_id": "x", "kind": "owner_text", "text": "torn', encoding="utf-8")
    outcome = admit_continuation("pred-1", action_nonce=NONCE)
    assert outcome["ok"] is False and outcome["error"] == "owner_source_missing"
    assert outcome["gaps"] == ["owner_mailbox_unreadable"]


@pytest.mark.parametrize("reason_code", ["", "accounting_wait_expired"], ids=["restart", "accounting_expiry"])
def test_the_continue_endpoint_and_the_detail_offer(tmp_path, monkeypatch, reason_code):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.task_continue import api_task_continue
    from ouroboros.owner_continue import continuation_offer
    from ouroboros.task_results import load_task_result

    _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, reason_code=reason_code)
    assert continuation_offer(load_task_result(tmp_path, "pred-1"), "pred-1")["eligible"] is True
    client = TestClient(Starlette(routes=[Route("/api/tasks/{task_id}/continue", api_task_continue,
                                                methods=["POST"])]))
    assert client.post("/api/tasks/pred-1/continue", json={"action_nonce": NONCE, "x": 1}).status_code == 400
    assert client.post("/api/tasks/pred-1/continue", json={"action_nonce": "bad"}).status_code == 400
    ok = client.post("/api/tasks/pred-1/continue", json={"action_nonce": NONCE})
    assert ok.status_code == 200 and ok.json()["successor_task_id"].startswith("pred-1-c")
    again = client.post("/api/tasks/pred-1/continue", json={"action_nonce": "a-new-press-77"})
    assert again.status_code == 409 and again.json()["successor_task_id"] == ok.json()["successor_task_id"]
    offer = continuation_offer(load_task_result(tmp_path, "pred-1"), "pred-1")
    assert offer == {"eligible": False, "refusal": "already_continued",
                     "successor_task_id": ok.json()["successor_task_id"], "state": "admitted"}


def _corpus(*rows, unavailable=()):
    """The retained owner corpus as ``capture_task_inputs`` freezes it on the result."""
    return {"task_inputs": {"version": 1, "owner_requirements_and_decisions": list(rows),
                            "unavailable_sections": list(unavailable)}}


def _settled_with_corpus(tmp_path, *rows, unavailable=(), late=False):
    """Mailbox rows captured on the terminal row and cleaned; the corpus retained beside them."""
    from ouroboros.owner_mailbox import _mailbox_path, write_owner_message
    from ouroboros.task_custody import settle_task_mailbox
    from ouroboros.task_results import write_task_result

    _interrupted(tmp_path, root_phase_checkpoint={}, child_ref_promotion={})
    _owner_mail(tmp_path)
    if late:
        from ouroboros.owner_quiz import record_answered, record_asked

        record_asked(tmp_path, "asker-1", quiz_id="q-1", question="Which sheet?", options=["Sheet B"])
        record_answered(tmp_path, "asker-1", quiz_id="q-1", option_index=0, comment="Option B, please",
                        request_id="sheet-answer")
        write_owner_message(tmp_path, "Option B, please", "pred-1", msg_id="late-1",
                            late_answer={"task_id": "asker-1", "quiz_id": "q-1"})
    assert settle_task_mailbox(tmp_path, "pred-1", tmp_path)
    assert not _mailbox_path(tmp_path, "pred-1").exists()
    write_task_result(tmp_path, "pred-1", "cancelled", review_evidence=_corpus(*rows, unavailable=unavailable))


def test_the_retained_corpus_fallback_keeps_identity_provenance_and_dedup(tmp_path, monkeypatch):
    """Regression: the corpus fallback called ``seen.add`` on a dict and crashed every
    Continue whose terminal row retained an owner corpus. Now each branch obeys ONE
    identity rule: a msg_id names one text (a duplicate is skipped, a rival text is a
    gap), the run's first text never becomes a "later" owner message, a task's words
    are context, and a row of unknown provenance is never promoted to owner text.
    The exact mailbox row keeps the bytes and identity it always had, its entry's time in
    ``ts`` named beside it as the mailbox's receipt; what its delivered copy verified (the
    chat row's room, client id, digest and time) is shown beside it, never adopted."""
    import json

    from ouroboros.owner_continue import owner_sources, row_identity, work_order_text
    from ouroboros.task_results import load_task_result

    _install_queue(tmp_path, monkeypatch)
    delivered = {"chat_id": "7", "client_message_id": "cm-2", "row_sha256": "c" * 64, "ts": "2026-10-01T09:00:00+00:00"}
    _settled_with_corpus(
        tmp_path,
        {"source": "initial_user", "content": "Write the Friday report"},  # the original's projection
        {"source": "owner_mailbox", "content": "Also add the charts", "msg_id": "owner-2", **delivered},  # captured twin
        {"source": "direct_incoming", "content": "And a summary slide", "msg_id": "cm-9"},  # only here
        {"source": "direct_incoming", "content": "And a summary slide"},  # same words, no id
        {"source": "principal_task_message", "content": "parent: numbers attached", "msg_id": "t-1",
         "source_task_id": "parent-x"},
    )
    sources = owner_sources(tmp_path, load_task_result(tmp_path, "pred-1"), "pred-1")

    assert sources["gaps"] == []
    assert sources["original"]["content"] == "Write the Friday report"
    assert [(row["source"], row["content"]) for row in sources["later"]] == [
        ("owner_mailbox", "Also add the charts"), ("owner_mailbox", "Use last week's numbers"),
        ("direct_incoming", "And a summary slide")]
    charts, numbers = sources["later"][:2]
    assert charts["exact_row"], "the exact mailbox row outranks its corpus projection"
    for row, msg_id in ((charts, "owner-2"), (numbers, "owner-3")):
        mailed = json.loads(row["exact_row"])["ts"]
        assert {key: value for key, value in row.items() if key not in ("received", "delivered")} == {
            "source": "owner_mailbox", "content": row["content"], "msg_id": msg_id, "ts": mailed,
            "exact_row": row["exact_row"], "mail_kind": "owner_text"}, "the bytes the row always carried"
        assert row_identity(row) == msg_id and row["received"] == mailed, "its identity, and its receipt named"
    assert charts["delivered"] == delivered and "delivered" not in numbers, "the verified chat row, beside it"
    order = work_order_text("pred-1", "cancelled", sources)
    assert f"- {delivered['ts']} (received {charts['received']}) Also add the charts" in order
    assert f"- received {numbers['received']} Use last week's numbers" in order
    assert [(row["source_task_id"], row["text"]) for row in sources["peer_context"]] == [
        ("", "peer says hi"), ("parent-x", "parent: numbers attached")]


def test_a_delivered_copy_is_shown_only_beside_a_listed_row_whose_coordinates_agree(tmp_path, monkeypatch):
    """A verified chat row joins a listed row of the same message (one delivery id) only beside it, and only when that
    row names no other room or client id: a start corpus row carried under another client id keeps its own
    coordinates and identity, and nothing is shown beside it."""
    from ouroboros.owner_continue import owner_sources, row_identity
    from ouroboros.task_results import load_task_result

    _install_queue(tmp_path, monkeypatch)
    _settled_with_corpus(tmp_path, {"source": "owner_mailbox", "content": "Also add the charts", "msg_id": "owner-2",
                                    "chat_id": "7", "client_message_id": "cm-2", "row_sha256": "c" * 64,
                                    "ts": "2026-10-01T09:00:00+00:00"})
    result = load_task_result(tmp_path, "pred-1")
    listed = {"source": "owner_mailbox", "content": "Also add the charts", "msg_id": "owner-2", "chat_id": "7",
              "client_message_id": "cm-other"}
    sources = owner_sources(tmp_path, {**result, "metadata": {**(result.get("metadata") or {}), "owner_corpus": [listed]}},
                            "pred-1")

    [charts] = [row for row in sources["later"] if row["msg_id"] == "owner-2"]
    assert sources["gaps"] == [] and row_identity(charts) == "owner-2" and "delivered" not in charts
    assert (charts["chat_id"], charts["client_message_id"]) == ("7", "cm-other") and "row_sha256" not in charts


def test_a_successor_sees_where_and_when_a_delivered_reply_was_sent_beside_its_own_receipt(tmp_path, monkeypatch):
    """The whole path to what the Safety check is shown (``owner_sources`` → ``owner_corpus_rows`` →
    ``_initialize_owner_directives`` → ``safety._build_check_prompt``, whose ``occasion.sources`` it reads; no model is
    called). A reply whose delivered copy verified its chat row (room 7, the time that room accepted it) shows that room
    and time in ``delivered``, apart from its own id and the later time the mailbox received it, though the successor works
    in another room (42); a reply with no verified copy shows none, and nothing is filled in."""
    import json
    from types import SimpleNamespace

    from ouroboros import safety
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_continue import owner_corpus_rows, owner_sources
    from ouroboros.task_results import load_task_result

    _install_queue(tmp_path, monkeypatch)
    delivered = {"chat_id": "7", "client_message_id": "cm-2", "row_sha256": "c" * 64, "ts": "2026-10-01T09:00:00+00:00"}
    _settled_with_corpus(tmp_path, {"source": "initial_user", "content": "Write the Friday report"},
                         {"source": "owner_mailbox", "content": "Also add the charts", "msg_id": "owner-2", **delivered})
    sources = owner_sources(tmp_path, load_task_result(tmp_path, "pred-1"), "pred-1")
    successor = SimpleNamespace(task_id="pred-1-c1", drive_root=tmp_path, current_chat_id=42, _owner_directives=[],
                                task_metadata={"objective_author": {"kind": "continuation"},
                                               "owner_corpus": owner_corpus_rows(sources)})
    _initialize_owner_directives(successor, [])
    prompt = safety._build_check_prompt("run_command", {"cmd": ["echo", "hello"]}, None, ctx=successor)
    shown = {row["content"]: row for row in json.loads(
        prompt.split("Host evidence (provenance is not consent):\n", 1)[1].split("\nProposed tool call:", 1)[0]
    )["occasion"]["sources"]}

    charts, numbers = shown["Also add the charts"], shown["Use last week's numbers"]
    assert charts["msg_id"] == "owner-2" and charts["ts"] == charts["received"] != delivered["ts"], "its own id and receipt"
    assert charts["delivered"] == {"chat_id": "7", "ts": delivered["ts"]}, "the room and time that room accepted it"
    assert "delivered" not in numbers and "row_sha256" not in charts and "client_message_id" not in charts


def test_continue_carries_my_humans_confirmed_place_words_citable_without_promoting_them(tmp_path, monkeypatch):
    """Astra finding 3 (R1 MINOR-3): the words a focus heard from my human's confirmed account are provenance rows in
    its corpus. Continue carries them to the successor whole, with their id and reply target, shows them verbatim in
    its start text and seeds them so a cite verifies there; they owe no reply and are no order. A peer task's words
    and a forwarded line stay what they were: context, uncitable. The row keeps its provider identity through the
    Continue, so once my send receipt names it (my own post through my human's account), the successor's cite is
    refused, while my human's own message in the same words stays citable."""
    from types import SimpleNamespace

    from ouroboros.loop_messages import _initialize_owner_directives, owner_input_revision
    from ouroboros.owner_continue import owner_sources, work_order_text
    from ouroboros.owner_words import cited_owner_basis
    from ouroboros.task_results import load_task_result
    from supervisor.continuation_admission import admit_continuation

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    words, peer, forwarded = "Проверь, пожалуйста, экономику", "parent: numbers attached", "<@U2> fwd: Deploy the hotfix now"
    target = {"address": "platform message m-1 in this room", "author": "", "text": ""}
    _settled_with_corpus(  # a forward reaches a focus only inside its frame text, never as a provenance row
        tmp_path,
        {"source": "initial_text", "content": f"[FOCUS] frame\n\n{forwarded}"},
        {"source": "place_confirmed", "content": words, "carried": True, "msg_id": "chat 7 / e1", "reply_to": target,
         "conversation_id": "C7", "message_id": "1793991999.000001"},
        {"source": "principal_task_message", "content": peer, "msg_id": "t-1", "source_task_id": "parent-x"},
    )
    sources = owner_sources(tmp_path, load_task_result(tmp_path, "pred-1"), "pred-1")
    assert sources["gaps"] == []
    assert sources["confirmed_place"] == [{"source": "place_confirmed", "content": words, "msg_id": "chat 7 / e1",
                                           "conversation_id": "C7", "message_id": "1793991999.000001", "reply_to": target}]
    assert [row["text"] for row in sources["peer_context"]] == ["peer says hi", peer]
    text = work_order_text("pred-1", "cancelled", sources, successor_task_id="succ-1")
    assert f"- chat 7 / e1: {words} (in reply to platform message m-1 in this room)" in text
    assert peer not in text and forwarded not in text
    admitted = admit_continuation("pred-1", action_nonce=NONCE)
    assert admitted["ok"], admitted
    task = next(t for t in workers.PENDING if t["id"] == admitted["successor_task_id"])
    assert words in task["text"] and task["metadata"]["continuation"]["owner_sources"]["confirmed_place"] == sources["confirmed_place"]
    ctx = SimpleNamespace(task_metadata=task["metadata"], _owner_directives=[], drive_root=tmp_path)
    _initialize_owner_directives(ctx, [{"role": "user", "content": task["text"]}])
    assert owner_input_revision(ctx) == 0, "carried provenance owes no reply and is no order"
    basis, error = cited_owner_basis(ctx, words)
    assert error == "" and basis == {"source": "place_owner", "content": words, "cited": words, "basis": "cited", "carried": True,
                                     "msg_id": "chat 7 / e1", "reply_to": target}
    for other in (peer, forwarded):
        assert cited_owner_basis(ctx, other)[0] is None, other
    from ouroboros import own_sends
    from ouroboros.loop_messages import _record_owner_directive
    from ouroboros.owner_words import PLACE_CONFIRMED
    from ouroboros.presence_message_facts import place_row_facts
    seeded = next(row for row in ctx._owner_directives if row.get("source") == PLACE_CONFIRMED)
    assert (seeded["conversation_id"], seeded["message_id"]) == ("C7", "1793991999.000001"), "a next Continue reads it"
    receipt = f'MsgID,Channel,Text\n1793991999.000001,C7,"{words}"\n'
    assert own_sends.record_result(tmp_path, {"annotations": {"readOnlyHint": False}}, receipt, via="mcp:slack/post")
    assert cited_owner_basis(ctx, words)[0] is None, "the receipt names it: my own post, no order of theirs"
    _record_owner_directive(ctx, source=PLACE_CONFIRMED, content=words, carried=True, msg_id="chat 7 / e2",
                            **place_row_facts("C7", {"message_id": "1793992000.000002"}))
    assert cited_owner_basis(ctx, words)[0]["msg_id"] == "chat 7 / e2", "their own message in the same words"


@pytest.mark.parametrize("row,gap", [
    ({"source": "owner_mailbox", "content": "Use LAST MONTH's numbers", "msg_id": "owner-3"},
     "owner_message_identity_conflict"),
    # Shapes the recorder never writes are gaps, not silently dropped or str()-promoted.
    ({"source": "owner_mailbox", "content": "   "}, "retained_owner_corpus_row_malformed"),
    # A task id beside an unknown label is not a task's provenance either.
    ({"source": "task_local", "content": "who said this", "source_task_id": "t-9"},
     "owner_source_provenance_unknown"),
])
def test_a_corpus_row_that_cannot_be_trusted_is_a_named_gap_and_admits_nothing(tmp_path, monkeypatch, row, gap):
    from ouroboros.task_results import load_task_result
    from supervisor.continuation_admission import admit_continuation

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _settled_with_corpus(tmp_path, row)
    outcome = admit_continuation("pred-1", action_nonce=NONCE)
    assert outcome == {"ok": False, "error": "owner_source_missing", "gaps": [gap]}
    assert "continued_by" not in load_task_result(tmp_path, "pred-1") and workers.PENDING == []


def test_a_failed_corpus_capture_is_a_gap_not_an_empty_corpus(tmp_path, monkeypatch):
    from supervisor.continuation_admission import admit_continuation

    _install_queue(tmp_path, monkeypatch)
    _settled_with_corpus(tmp_path, unavailable=("owner_requirements_and_decisions",))
    outcome = admit_continuation("pred-1", action_nonce=NONCE)
    assert outcome["error"] == "owner_source_missing" and outcome["gaps"] == ["owner_corpus_capture_unavailable"]


def test_a_late_answer_frame_is_the_projection_of_its_exact_owner_row_not_a_rival(tmp_path, monkeypatch):
    """The corpus keeps a late quiz answer as the model-facing card frame; the mailbox
    row keeps the owner's own words with typed ``late_answer`` provenance. Same id,
    different bytes, one message: the exact row is kept and nothing is refused."""
    from supervisor.continuation_admission import admit_continuation

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _settled_with_corpus(tmp_path, {
        "source": "owner_mailbox", "msg_id": "late-1",
        "content": "[Late answer to a question asked by task asker-1, which had finished]\nOption B, please"},
        late=True)
    ack = admit_continuation("pred-1", action_nonce=NONCE)
    assert ack["ok"] is True
    row = next(task for task in workers.PENDING if task["id"] == ack["successor_task_id"])
    corpus = [(r["source"], r["content"]) for r in row["metadata"]["owner_corpus"]]
    assert corpus == [("origin_message", "Write the Friday report"), ("owner_mailbox", "Also add the charts"),
                      ("owner_mailbox", "Use last week's numbers"), ("owner_mailbox", "Option B, please")]


def test_a_chained_continue_reads_its_seeded_corpus_once_and_flags_a_rival(tmp_path, monkeypatch):
    """A Continue of a Continue: the chained sources are the authority, the seeded
    corpus rows (``origin_message`` + the carried owner rows) are their copies — each
    message appears once in the next work order; a rival text under a carried id is a gap."""
    from ouroboros.owner_continue import owner_sources, work_order_text
    from ouroboros.task_results import load_task_result, write_task_result

    _install_queue(tmp_path, monkeypatch)
    chained = {"original": {"source": "origin_message", "content": "Write the Friday report"},
               "later": [{"source": "owner_mailbox", "content": "Also add the charts", "msg_id": "owner-2"}]}
    seeded = [{"source": "origin_message", "content": "Write the Friday report"},
              {"source": "owner_mailbox", "content": "Also add the charts", "msg_id": "owner-2"},
              {"source": "owner_mailbox", "content": "Then email it to Ann", "msg_id": "owner-7"}]
    _interrupted(tmp_path, "succ-1", metadata={"continuation": {"owner_sources": chained}},
                 review_evidence=_corpus(*seeded))
    result = load_task_result(tmp_path, "succ-1")
    sources = owner_sources(tmp_path, result, "succ-1")
    assert sources["gaps"] == []
    assert [row["content"] for row in sources["later"]] == ["Also add the charts", "Then email it to Ann"]
    text = work_order_text("succ-1", "owner_restart", sources)
    assert text.count("Also add the charts") == 1 and text.count("Write the Friday report") == 1

    write_task_result(tmp_path, "succ-1", "cancelled", review_evidence=_corpus(
        {"source": "owner_mailbox", "content": "Also add the maps", "msg_id": "owner-2"}))
    assert owner_sources(tmp_path, load_task_result(tmp_path, "succ-1"), "succ-1")["gaps"] == [
        "owner_message_identity_conflict"]


def test_a_retained_later_form_reads_once_but_rival_values_are_a_gap(tmp_path):
    """Read legacy fixture rows without submitting a form or admitting a continuation."""
    from ouroboros.owner_continue import owner_corpus_rows, owner_sources

    opening = {"source": "origin_message", "content": "Summarize the tea menu."}
    reply = {"card_id": "legacy-tea-card", "pressed_label": "Order tea", "submitted_values": {"tea": "Green tea"}}
    form = {"source": "owner_mailbox", "content": "Green tea", "msg_id": "tea-1", "reply_to": reply}
    rival = {**form, "content": "Black tea", "reply_to": {**reply, "submitted_values": {"tea": "Black tea"}}}
    [same] = owner_corpus_rows({"later": [form]})
    [different] = owner_corpus_rows({"later": [rival]})
    assert same["content"] == different["content"]  # the values are beside the same neutral notice

    for metadata in (
        {"continuation": {"owner_sources": {"original": opening, "later": [form]}}, "owner_corpus": [opening, same]},
        {"owner_corpus": [opening, form]},
    ):
        retained = {"metadata": metadata, "origin_message_text": opening["content"],
                    "owner_mailbox": {"read_complete": True, "rows": []}}
        sources = owner_sources(tmp_path, {**retained, "review_evidence": _corpus(same)}, "reader-1")
        assert sources["gaps"] == []
        [kept] = sources["later"]
        assert (kept["source"], kept["content"], kept["reply_to"]) == ("owner_card_input", same["content"], reply)
        assert "was typed is not recorded" in kept["content"] and "words" not in kept

        conflicting = owner_sources(tmp_path, {**retained, "review_evidence": _corpus(different)}, "reader-1")
        assert conflicting["gaps"] == ["owner_message_identity_conflict"]


@pytest.mark.parametrize("carrier, shape", [
    ("start-corpus", "press"), ("chained", "press"), ("terminal-corpus", "press"),
    ("start-corpus", "same-values"), ("chained", "rival-values"), ("mailbox", "rival-values"),
])
def test_legacy_card_carriers_agree_only_for_the_same_input(tmp_path, carrier, shape):
    """Compare retained tea-menu records only; do not submit a card or admit a successor."""
    import json

    from ouroboros.answer_facts import unrecorded_entry_input
    from ouroboros.owner_continue import owner_sources
    from ouroboros.owner_source import held_twin

    opening = {"source": "origin_message", "content": "Summarize the tea menu."}
    label, asker, card_id = "Keep this menu", "tea-desk", "card_1234567890abcdef"
    values = {} if shape == "press" else {"tea": "Green tea"}
    reply = {"card_id": card_id, "pressed_label": label}
    if values:
        reply["submitted_values"] = values
    previous = {"msg_id": "tea-1", "source": "owner_mailbox" if values else "owner_press",
                "content": values.get("tea", label), "source_task_id": asker, "reply_to": reply}

    def mail(submitted):
        return {"kind": "card_input", "msg_id": "tea-1", "text": "A tea menu selection was received.",
                "card_press": {"card_id": card_id, "task_id": asker, "request_id": "tea-choice",
                               "submission": {"label": label, "title": "Tea menu", "values": submitted}}}

    next_values = {"tea": "Black tea"} if shape == "rival-values" else values
    metadata, evidence, rows = {}, {}, [mail(next_values)]
    if carrier == "chained":
        metadata["continuation"] = {"owner_sources": {"original": opening, "later": [previous]}}
    elif carrier == "start-corpus":
        metadata["owner_corpus"] = [previous]
    elif carrier == "terminal-corpus":
        evidence = _corpus(previous)
    else:
        rows.insert(0, mail(values))
    result = {"metadata": metadata, "origin_message_text": opening["content"], "review_evidence": evidence,
              "owner_mailbox": {"read_complete": True, "rows": [json.dumps(row) for row in rows]}}
    sources = owner_sources(tmp_path, result, "tea-reader")
    assert sources["gaps"] == (["owner_message_identity_conflict"] if shape == "rival-values" else [])
    [kept] = sources["later"]
    assert kept["source"] == "owner_card_input" and "words" not in kept
    assert kept["reply_to"].get("submitted_values", {}) == values
    assert "entered_fields" not in kept["reply_to"]
    if shape == "press":
        physical = {"direction": "in", "chat_id": 1, "client_message_id": "tea-1",
                    "ts": "2040-01-01T00:00:00Z", "text": label, "card_press": rows[0]["card_press"]}
        projected = {**unrecorded_entry_input(previous), "client_message_id": "tea-1"}
        assert held_twin(projected, {"tea": physical}, root=tmp_path) == physical
        assert not held_twin({**projected, "content": "A different selection."}, {"tea": physical}, root=tmp_path)


def test_malformed_mailbox_chained_and_original_shapes_are_gaps(tmp_path, monkeypatch):
    """Every owner source branch refuses a shape its writer never produces instead of
    ``str()``-promoting it: a mailbox body that is not text, a chained source row that
    is not text, and an original owner message that is not text."""
    import json

    from ouroboros.owner_continue import owner_sources
    from ouroboros.owner_mailbox import _mailbox_path
    from ouroboros.task_results import load_task_result, write_task_result

    _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path)
    path = _mailbox_path(tmp_path, "pred-1")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"msg_id": "odd", "kind": "owner_text", "text": {"b": 1}}) + "\n", encoding="utf-8")
    assert owner_sources(tmp_path, load_task_result(tmp_path, "pred-1"), "pred-1")["gaps"] == [
        "owner_mailbox_row_malformed"]
    path.unlink()

    chained = {"original": {"source": "origin_message", "content": "Write the Friday report"},
               "later": [{"source": "owner_mailbox", "content": ["not", "text"], "msg_id": "o-1"}]}
    _interrupted(tmp_path, "succ-2", metadata={"continuation": {"owner_sources": chained}})
    assert owner_sources(tmp_path, load_task_result(tmp_path, "succ-2"), "succ-2")["gaps"] == [
        "chained_owner_source_malformed"]

    write_task_result(tmp_path, "odd-origin", "cancelled", chat_id=7, root_task_id="odd-origin",
                      origin_message_text={"not": "text"}, origin_message_ref={"chat_id": 7},
                      cancel_origin={"source": "owner_restart"})
    assert owner_sources(tmp_path, load_task_result(tmp_path, "odd-origin"), "odd-origin")["gaps"] == [
        "original_owner_message_text"]


# --- Batch4 F4: the typed rail, not the status word, decides a technical limit ---

def _ADMITTED_GROUP(task_id):
    """The whole-work money group a root's task admission pins (as ``_interrupted`` writes it)."""
    return {"billing_group_id": task_id, "billing_group_limit_usd": 20.0,
            "billing_group_limit_source": "initial_task_admission", "billing_group_limit_revision": "admission-1"}


def _rail_result(tmp_path, monkeypatch, rail, *, reason="absolute_ceiling"):
    """Run a REAL forced-finalization rail and derive its terminal row the way the
    pipeline does (``derive_loop_outcome`` + ``_durable_terminal_status``)."""
    from types import SimpleNamespace

    from ouroboros.agent_task_pipeline import _durable_terminal_status
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION, derive_loop_outcome
    from tests.test_delivery_forced_finalization import _forced_test_context

    loop_root = tmp_path / f"loop-{rail}"
    loop_root.mkdir()
    loop, _registry, limit_ctx, _trace = _forced_test_context(loop_root)
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **_k: (
        {"role": "assistant", "content": "Best answer from the verified work so far."}, 0.0))
    if rail == "round_limit":
        text, usage, trace = loop._handle_round_limit(limit_ctx)
    elif rail == "finalization_grace":
        text, usage, trace = loop._handle_forced_finalization(limit_ctx, reason)
    elif rail == "budget_exhausted":
        from tests._usage_store_testing import fresh_tariff_reads

        fresh_tariff_reads(monkeypatch)  # no catalog prices the round's route: unknown, so it pays
        monkeypatch.setattr("ouroboros.settings_setup_contract.resolve_total_budget_usd", lambda: 0.0)  # live: spent
        limit_ctx.round_idx = 1
        text, usage, trace = loop._check_budget_limits(limit_ctx, 0.0)
    else:  # deadline_local / owner_requested_finalization through the one forced-answer rail
        code = REASON_OWNER_REQUESTED_FINALIZATION if rail == "owner_wrap_up" else rail
        text, usage, trace = loop._forced_final_answer(limit_ctx, prompt="Finish now.", fallback_text="x",
                                                      reason_code=code)
    outcome = derive_loop_outcome(text, usage, trace)
    execution = outcome["outcome_axes"]["execution"]["status"]
    status = _durable_terminal_status(SimpleNamespace(drive_root=tmp_path), {"id": "x"}, execution, existing={})
    return status, outcome


@pytest.mark.parametrize("rail", ["round_limit", "finalization_grace"])
def test_a_technical_limit_that_still_answered_is_offered_continue(tmp_path, monkeypatch, rail):
    """F4: the real rail extracts a best-effort answer, so the root settles ``completed``
    under the rail's code — it used to be read as a finished answer and refused."""
    from ouroboros.owner_continue import continuation_offer
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor.continuation_admission import admit_continuation

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    status, outcome = _rail_result(tmp_path, monkeypatch, rail)
    assert (status, outcome["reason_code"]) == ("completed", rail)
    assert outcome["outcome_axes"]["execution"]["status"] == "best_effort"
    write_task_result(tmp_path, "limited-1", "running", chat_id=7, root_task_id="limited-1",
                      origin_message_text="Write the Friday report", origin_message_ref={"chat_id": 7},
                      deadline_at="2099-01-01T00:00:00+00:00", billing_group=_ADMITTED_GROUP("limited-1"))
    write_task_result(tmp_path, "limited-1", status, result=outcome["final_text"], reason_code=outcome["reason_code"],
                      outcome_axes=outcome["outcome_axes"])
    assert continuation_offer(load_task_result(tmp_path, "limited-1"), "limited-1") == {
        "eligible": True, "cause": rail, "refusal": ""}
    ack = admit_continuation("limited-1", action_nonce=NONCE)
    assert ack["ok"] is True, ack
    successor = next(task for task in workers.PENDING if task["id"] == ack["successor_task_id"])
    assert successor["deadline_at"].startswith("2099"), "the hard deadline travels; no new one is minted"


@pytest.mark.parametrize("rail,status,refusal", [
    ("deadline_local", "completed", "hard_limit_reached"),
    ("budget_exhausted", "failed", "hard_limit_reached"),
    ("owner_wrap_up", "completed", "author_finished"),
])
def test_the_works_own_deadline_money_and_wrap_up_are_never_offered_continue(tmp_path, monkeypatch, rail,
                                                                          status, refusal):
    from ouroboros.owner_continue import continuation_eligibility

    _install_queue(tmp_path, monkeypatch)
    derived, outcome = _rail_result(tmp_path, monkeypatch, rail)
    assert derived == status
    row = {"status": derived, "reason_code": outcome["reason_code"], "root_task_id": "r"}
    assert continuation_eligibility(row, "r")["refusal"] == refusal
    # The same hard bounds refuse on the failed (no answer) side too.
    if rail != "owner_wrap_up":
        assert continuation_eligibility({**row, "status": "failed"}, "r")["refusal"] == "hard_limit_reached"


def test_a_grace_rail_that_was_the_hard_deadline_refuses_and_the_reaper_rails_are_classified(tmp_path, monkeypatch):
    """``finalization_grace`` is also how the supervisor's DEADLINE grace ends a task:
    once the work's own hard deadline is reached the new id would not extend it.
    Every reaper rail (``queue_timeouts.TIMEOUT_TERMINAL_REASONS``) has a verdict."""
    from ouroboros.owner_continue import continuation_eligibility
    from supervisor.queue_timeouts import TIMEOUT_TERMINAL_REASONS

    _install_queue(tmp_path, monkeypatch)
    status, outcome = _rail_result(tmp_path, monkeypatch, "finalization_grace", reason="deadline")
    row = {"status": status, "reason_code": outcome["reason_code"], "root_task_id": "r"}
    assert continuation_eligibility({**row, "deadline_at": "2000-01-01T00:00:00+00:00"}, "r")["refusal"] \
        == "hard_limit_reached"
    assert continuation_eligibility({**row, "metadata": {"deadline_at": "2000-01-01T00:00:00Z"}}, "r")["refusal"] \
        == "hard_limit_reached"
    assert continuation_eligibility({**row, "deadline_at": "2099-01-01T00:00:00+00:00"}, "r")["eligible"] is True
    verdicts = {code: continuation_eligibility({"status": "failed", "reason_code": code, "root_task_id": "r"}, "r")
                for code in TIMEOUT_TERMINAL_REASONS}
    assert {code: (v["eligible"], v["refusal"]) for code, v in verdicts.items()} == {
        "absolute_ceiling": (True, ""), "idle_timeout": (True, ""), "deadline": (False, "hard_limit_reached")}


def test_history_replays_the_offer_so_a_collapsed_card_needs_no_opening(tmp_path, monkeypatch):
    """The chat history projection carries the host's ``continuation_offer`` beside the
    terminal truth: an interrupted root's replayed rows offer Continue, a continued
    one points to its successor, a finished one says no — without a detail read."""
    import asyncio
    import json
    from types import SimpleNamespace

    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.gateway.history import make_chat_history_endpoint
    from ouroboros.project_registry_recovery import initialize_new_root
    from ouroboros.task_results import write_task_result
    from supervisor.continuation_admission import admit_continuation

    _install_queue(tmp_path, monkeypatch)
    # A healthy Main already has its empty Project registry before the history is written.
    initialize_new_root(tmp_path)
    _interrupted(tmp_path, "pred-1", chat_id=WEB_UI_CHAT_ID)
    _interrupted(tmp_path, "pred-2", chat_id=WEB_UI_CHAT_ID)
    write_task_result(tmp_path, "done-1", "completed", chat_id=WEB_UI_CHAT_ID, root_task_id="done-1", result="done")
    (tmp_path / "logs").mkdir(exist_ok=True)
    (tmp_path / "logs" / "chat.jsonl").write_text("".join(json.dumps({
        "ts": f"2026-09-27T00:00:0{i}Z", "direction": "system", "type": "task_summary", "task_id": task_id,
        "chat_id": WEB_UI_CHAT_ID, "text": "summary"}) + "\n" for i, task_id in enumerate(("pred-1", "pred-2", "done-1"))),
        encoding="utf-8")
    (tmp_path / "logs" / "progress.jsonl").write_text("", encoding="utf-8")
    successor = admit_continuation("pred-2", action_nonce=NONCE)["successor_task_id"]

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"limit": "20"})))
    assert response.status_code == 200, response.body
    payload = json.loads(response.body)["messages"]
    offers = {row["task_id"]: row.get("continuation_offer") for row in payload if row.get("task_id")}
    assert offers["pred-1"] == {"eligible": True, "cause": "snapshot_restore", "refusal": ""}
    assert offers["pred-2"]["successor_task_id"] == successor and offers["pred-2"]["eligible"] is False
    assert offers["done-1"]["refusal"] == "author_finished"


@pytest.mark.parametrize("field,value,gap", [
    ("corpus", {}, "retained_owner_corpus_malformed"),
    ("corpus", None, "retained_owner_corpus_malformed"),
    ("inputs", [], "retained_owner_corpus_malformed"),
    ("continuation", "lost chain", "chained_owner_source_malformed"),
    ("sources", [], "chained_owner_source_malformed"),
    ("later", [{"source": "principal_task_message", "content": "peer words"}], "owner_source_provenance_unknown"),
    ("later", [{"source": "owner_mailbox", "content": "first", "msg_id": "same"},
               {"source": "owner_mailbox", "content": "rival", "msg_id": "same"}], "owner_message_identity_conflict"),
    ("gaps", [{}], "chained_owner_source_malformed"),
])
def test_malformed_owner_source_containers_refuse_without_claim(tmp_path, monkeypatch, field, value, gap):
    from ouroboros.task_results import load_task_result
    from supervisor.continuation_admission import admit_continuation

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path)
    row = load_task_result(tmp_path, "pred-1")
    chain = {"original": {"source": "origin_message", "content": "Original words"}}
    if field in {"corpus", "inputs", "unavailable"}:
        inputs = {"owner_requirements_and_decisions": value} if field == "corpus" else (
            value if field == "inputs" else {"unavailable_sections": value})
        row["review_evidence"] = {"task_inputs": inputs}
    elif field == "mailrows":
        row["owner_mailbox"] = {"read_complete": True, "rows": value}
    else:
        if field not in {"continuation", "sources"}:
            chain[field] = value
        row["metadata"] = {"continuation": value if field == "continuation" else {
            "owner_sources": value if field == "sources" else chain}}
    seed_result(tmp_path, "pred-1", row)
    result = admit_continuation("pred-1", action_nonce=NONCE)
    assert result["error"] == "owner_source_missing" and gap in result["gaps"]
    assert workers.PENDING == [] and "continued_by" not in load_task_result(tmp_path, "pred-1")


def test_chained_continue_keeps_peer_context_as_peer_context(tmp_path, monkeypatch):
    from ouroboros.owner_continue import owner_sources, owner_corpus_rows
    from ouroboros.task_results import load_task_result

    _install_queue(tmp_path, monkeypatch)
    peer = {"msg_id": "peer-1", "text": "Peer's exact words", "source_task_id": "child-1",
            "provenance": "peer_task", "ts": "2026-09-27"}
    chained = {"original": {"source": "origin_message", "content": "Original words"},
               "later": [], "gaps": []}
    _interrupted(tmp_path, metadata={"continuation": {"owner_sources": chained, "peer_context": [peer]}})
    sources = owner_sources(tmp_path, load_task_result(tmp_path, "pred-1"), "pred-1")
    assert sources["gaps"] == [] and sources["peer_context"] == [peer]
    assert owner_corpus_rows(sources) == [{"source": "origin_message", "content": "Original words"}]


@pytest.mark.parametrize("source,gap", [("unknown_source", "owner_source_provenance_unknown"),
                                      ("principal_task_message", "owner_message_identity_conflict")])
def test_duplicate_identity_cannot_hide_provenance_gap(tmp_path, monkeypatch, source, gap):
    from ouroboros.task_results import load_task_result
    from supervisor.continuation_admission import admit_continuation

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, metadata={"continuation": {"owner_sources": {
        "original": {"source": "origin_message", "content": "Original words"},
        "later": [{"source": "owner_mailbox", "content": "same words", "msg_id": "same"}]}}},
        review_evidence={"task_inputs": {"owner_requirements_and_decisions": [
            {"source": source, "content": "same words", "msg_id": "same"}]}})
    result = admit_continuation("pred-1", action_nonce=NONCE)
    assert result["error"] == "owner_source_missing" and gap in result["gaps"]
    assert workers.PENDING == [] and "continued_by" not in load_task_result(tmp_path, "pred-1")


def test_equal_unidentified_owner_and_peer_words_keep_both_sources(tmp_path, monkeypatch):
    from supervisor.continuation_admission import admit_continuation

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, review_evidence={"task_inputs": {"owner_requirements_and_decisions": [
        {"source": "principal_task_message", "content": "same words", "source_task_id": "peer"},
        {"source": "owner_mailbox", "content": "same words"}]}})
    assert admit_continuation("pred-1", action_nonce=NONCE)["ok"]
    continuation = workers.PENDING[0]["metadata"]["continuation"]
    assert continuation["owner_sources"]["later"] == [
        {"source": "owner_mailbox", "content": "same words", "msg_id": ""}]
    assert continuation["peer_context"][0]["text"] == "same words"


def test_a_row_an_older_continue_listed_keeps_its_place_and_takes_the_event_its_mail_proves(tmp_path, monkeypatch):
    """An earlier Continue listed my human's mail in ``owner_sources.later`` before copies named their event. The
    predecessor's mailbox still holds that entry, whose words its source's hash proves: the listed row keeps its place
    and its words, and the next Continue carries the proven event beside them (``COPY_EVENT``), never dropping it."""
    from ouroboros import dialogue_store
    from ouroboros.delegated_owner_projection import COPY_EVENT
    from ouroboros.owner_mailbox import write_owner_message
    from ouroboros.owner_relay import owner_row_source
    from supervisor.continuation_admission import admit_continuation

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    said = {"chat_id": 7, "direction": "in", "ts": "2026-10-04T06:00:00+00:00", "text": "Also add the charts",
            "client_message_id": "owner-2"}
    dialogue_store.append(tmp_path, "chat", said)
    ref = owner_row_source(said)[0]
    listed = [{"source": "owner_mailbox", "content": "Also add the charts", "msg_id": "owner-2:pred-1"},
              {"source": "owner_mailbox", "content": "And the summary", "msg_id": "owner-3"}]
    _interrupted(tmp_path, metadata={"continuation": {"owner_sources": {
        "original": {"source": "origin_message", "content": "Original words"}, "later": listed}}})
    assert write_owner_message(tmp_path, "Also add the charts", "pred-1", msg_id="owner-2:pred-1",
                               client_message_id="owner-2", origin_message_ref=ref)
    assert admit_continuation("pred-1", action_nonce=NONCE)["ok"]
    later = workers.PENDING[0]["metadata"]["continuation"]["owner_sources"]["later"]
    assert [row["content"] for row in later] == ["Also add the charts", "And the summary"]
    assert later[0][COPY_EVENT] == ref["row_sha256"] and COPY_EVENT not in later[1]


@pytest.mark.parametrize("sent_at", [None, "2025-12-01T08:30:00+00:00"], ids=["source_time_absent", "source_time_present"])
def test_a_predecessor_that_heard_my_human_mid_turn_continues_while_its_mailbox_is_kept(tmp_path, monkeypatch, sent_at):
    """#2811: the drain records my human's mid-turn place words under the opening's id, never under their context
    mailbox row's id. One id is one text and one owner-ness, so Continue admits the predecessor while its mailbox is
    still kept, and the successor carries their words: with the provider identity of the message and the time the
    work captured it (``received``), through completion's record and the Continue, beside the provider's send time
    (``message.sent_at``) as ``ts`` when the connector recorded one, and no invented time when it did not."""
    import json
    from types import SimpleNamespace

    from ouroboros.owner_continue import owner_corpus_rows, owner_sources
    from ouroboros.owner_mailbox import _mailbox_path, write_task_message
    from ouroboros.review_evidence_sections import _accept_owner_directives
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor.continuation_admission import admit_continuation
    from tests.test_place_arrival_wake import _delivered

    _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, root_phase_checkpoint={}, child_ref_promotion={})
    words, provider = "Send the status to the leads", {"conversation_id": "C7", "message_id": "1793991999.000001"}
    assert write_task_message(tmp_path, json.dumps({"event": words}), "pred-1", source_task_id="presence-x",
                              provenance="place_event", msg_id="place-event:ident-1",
                              sender_origin={"place_id": "p1", "conversation_key": "chat:a:r"},
                              place_arrival={"source_event_id": "e1", "conversation_id": provider["conversation_id"],
                                             "message": {"message_id": provider["message_id"],
                                                         **({"sent_at": sent_at} if sent_at else {})},
                                             "wake": True, "owner_words": words})
    reader = SimpleNamespace(task_id="pred-1", task_attempt=1, task_metadata={}, _loop_mailbox_seen_ids=set(),
                             _owner_directives=[{"source": "initial_user", "content": "Write the Friday report"}])
    _delivered(tmp_path, reader)
    write_task_result(tmp_path, "pred-1", "cancelled", review_evidence=_corpus(
        *_accept_owner_directives(reader, tmp_path, "pred-1")))
    sources = owner_sources(tmp_path, load_task_result(tmp_path, "pred-1"), "pred-1")
    # A confirmed account's later place message is provenance the run may cite, never an owner directive of its own;
    # the Continue packet's owner rows therefore do not carry it (its words stay in the kept mailbox).
    assert sources["gaps"] == [] and sources["later"] == []
    [arrival] = [json.loads(line) for line in _mailbox_path(tmp_path, "pred-1").read_text(encoding="utf-8").splitlines()]
    [heard] = sources["confirmed_place"]
    assert (heard["content"], {key: heard[key] for key in provider}) == (words, provider)
    assert heard["received"] == arrival["ts"]  # when the work captured it
    if sent_at:  # the provider's send time, beside the capture, never standing for it
        assert heard["ts"] == sent_at != heard["received"]
    else:  # the connector recorded none: no time stands in for it
        assert "ts" not in heard
    assert [row for row in owner_corpus_rows(sources) if row["source"] == "place_confirmed"] == [heard]
    assert admit_continuation("pred-1", action_nonce=NONCE)["ok"] is True


def test_a_late_answer_in_a_kept_mailbox_reaches_the_successor_with_its_card(tmp_path, monkeypatch):
    """Audit 05.11 item 37: a late answer delivered to a head still reading is my human's words with the card it
    answers. Continue rebuilds that row from the kept mailbox with the card beside it, never the bare label."""
    from ouroboros.owner_continue import owner_corpus_rows, owner_sources
    from ouroboros.owner_mailbox import write_owner_message
    from ouroboros.task_results import load_task_result

    _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, root_phase_checkpoint={}, child_ref_promotion={})
    card = {"quiz_id": "q7", "question": "Publish exactly this reply?", "state": "answered", "answered_index": 0,
            "options": ["Publish it", "Not now"], "answered_after_terminal": True}
    assert write_owner_message(tmp_path, "1. Publish it", "pred-1", msg_id="owner-late", late_answer={
        "task_id": "asker", "quiz_id": "q7", "answer_snapshot": {"task_id": "asker", "quiz": card}})
    sources = owner_sources(tmp_path, load_task_result(tmp_path, "pred-1"), "pred-1")
    assert not sources["gaps"]
    [row] = [row for row in owner_corpus_rows(sources) if row["content"] == "1. Publish it"]
    assert (row["reply_to"]["author"], row["reply_to"]["text"].split("\n")[0]) == (
        "Ouroboros, task asker", "Publish exactly this reply?")


@pytest.mark.parametrize("shape", ["quiz_row", "late_answer"])
def test_a_relayed_answer_kept_in_a_mailbox_reaches_the_successor_with_its_card(tmp_path, monkeypatch, shape):
    """Audit 05.11 item 37: a quoted answer relayed to a work is my human's words with the card it answers. Continue
    rebuilds that row from the work's kept mailbox with the card beside it (for its Supervisor and its model). A row
    the host carried to this work (``host_carried``) is the tree's: it enters neither the corpus nor the peers."""
    from ouroboros import dialogue_store
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.owner_continue import owner_corpus_rows, owner_sources
    from ouroboros.owner_relay import owner_quote, write_relay
    from ouroboros.task_results import load_task_result

    _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, root_phase_checkpoint={}, child_ref_promotion={})
    card = {"quiz_id": "q7", "question": "Publish exactly this reply?", "state": "answered", "answered_index": 0,
            "options": ["Publish it", "Not now"]}
    answer = {"chat_id": 1, "direction": "in", "ts": "2026-10-01T00:01:00Z", "client_message_id": "owner-answer",
              "text": "1. Publish it", **({"type": "quiz_answer", "task_id": "asker", "quiz": card} if shape == "quiz_row"
                                           else {"late_answer": {"task_id": "asker", "quiz_id": "q7", "answer_snapshot": {
                                               "task_id": "asker", "quiz": {**card, "answered_after_terminal": True}}}})}
    dialogue_store.append(tmp_path, "chat", answer)
    write_relay(tmp_path, "pred-1", relay_id="r1", note="Please act on it.", quotes=[owner_quote(tmp_path, answer)],
                chat_id=1, teller_task_id="teller")
    carried = {"chat_id": 1, "direction": "in", "ts": "2026-10-01T00:02:00Z", "client_message_id": "owner-carried",
               "text": "Use the Berlin numbers"}
    dialogue_store.append(tmp_path, "chat", carried)
    address = format_address(row_address(carried))
    write_relay(tmp_path, "pred-1", relay_id=f"carry:{address}", note="", chat_id=1, teller_task_id="root",
                quotes=[owner_quote(tmp_path, carried, address=address)], canonical_root=tmp_path,
                host_carried={"went_to": ""})
    sources = owner_sources(tmp_path, load_task_result(tmp_path, "pred-1"), "pred-1")
    assert not sources["gaps"]
    rows = owner_corpus_rows(sources)
    [row] = [row for row in rows if row["content"] == "1. Publish it"]
    assert (row["reply_to"]["author"], row["reply_to"]["text"].split("\n")[0]) == (
        "Ouroboros, task asker", "Publish exactly this reply?")
    assert "Use the Berlin numbers" not in [row["content"] for row in rows]  # the tree's row, not this corpus
    assert [peer["msg_id"] for peer in sources["peer_context"]] == ["relay:r1:pred-1"]  # the note is a peer; the carried entry none


@pytest.mark.parametrize("earlier", ["none", "physical", "alias-only"])
def test_continue_keeps_the_writer_kind_of_an_attested_relay_and_of_its_exact_twin(tmp_path, monkeypatch, earlier):
    """Rebuild the successor's Safety corpus from a physical relay, with and without an earlier by-value row.
    A previously listed exact twin keeps its address and time and gains its missing kind; a legacy alias alone
    cannot borrow a writer's kind from that relay."""
    from types import SimpleNamespace

    from ouroboros import dialogue_store
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_continue import owner_corpus_rows, owner_sources
    from ouroboros.owner_relay import owner_quote, write_relay
    from ouroboros.owner_words import safety_sources
    from ouroboros.safety_evidence import call_sources, locate_safety_quote
    from ouroboros.task_results import load_task_result

    _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, root_phase_checkpoint={}, child_ref_promotion={})
    result = load_task_result(tmp_path, "pred-1")
    source = {"chat_id": 1, "direction": "in", "source": "web", "ts": "2026-10-01T00:03:00Z",
              "client_message_id": "gallery-words", "text": "The painting stays in the west wing."}
    dialogue_store.append(tmp_path, "chat", source)
    identity = row_address(source)
    address, digest = format_address(identity), identity["row_sha256"]
    expected_address = "retained-west-wing" if earlier == "physical" else address
    if earlier != "none":
        original = owner_sources(tmp_path, result, "pred-1")["original"]
        prior = {"msg_id": expected_address, "source": "owner_mailbox", "ts": source["ts"], "carried": True,
                 "content": source["text"], **({"row_sha256": digest} if earlier == "physical" else {})}
        result = {**result, "metadata": {**result.get("metadata", {}), "continuation": {"owner_sources": {
            "original": original, "later": [prior]}}}}
    write_relay(tmp_path, "pred-1", relay_id="gallery", note="This is the owner's caption correction.",
                quotes=[owner_quote(tmp_path, source, address=address)], chat_id=1, teller_task_id="catalog")
    sources = owner_sources(tmp_path, result, "pred-1")
    assert not sources["gaps"]
    assert [peer["msg_id"] for peer in sources["peer_context"]] == ["relay:gallery:pred-1"]
    ctx = SimpleNamespace(task_id="successor", drive_root=tmp_path, task_metadata={
        "objective_author": {"kind": "continuation", "task_id": "pred-1"}, "owner_corpus": owner_corpus_rows(sources)})
    _initialize_owner_directives(ctx, [{"role": "user", "content": "Continue the gallery notes."}])
    rows = call_sources(safety_sources(ctx), ctx.task_metadata, [])
    [listed] = [row for row in rows if row.get("content") == source["text"]]
    assert listed["carried"] is True and listed["msg_id"] == expected_address and listed["ts"] == source["ts"]
    quote = locate_safety_quote(source["text"], {"occasion": {"retained_host_sources": True, "sources": rows}})
    assert quote == ({"kind": "unconfirmed", "author": "unrecorded-kind mail row"} if earlier == "alias-only" else
                     {"kind": "owner", "address": expected_address})


@pytest.mark.parametrize("exact", [True, False], ids=["same-physical-relay", "another-row-with-the-same-words"])
def test_continue_keeps_a_relayed_answers_clock_from_its_exact_captured_copy(tmp_path, monkeypatch, exact):
    """The owner's earlier captured reading can complete the same listed relay even after the card lost its clock."""
    from types import SimpleNamespace

    from ouroboros import dialogue_store, owner_quiz
    from ouroboros.answer_facts import ANSWER_ACCEPTED_AT, card_input
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_relay import owner_quote, owner_row_address, owner_row_source, write_relay
    from ouroboros.task_results import write_task_result
    from supervisor.continuation_admission import admit_continuation
    from tests.test_safety_focus_bundle import _sources

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    asker, quiz, comment = "map-asker", "map-legend", "For the printed copy only."
    owner_quiz.record_asked(tmp_path, asker, quiz_id=quiz, question="Which legend?", options=["Blue"])
    block = owner_quiz.record_answered(tmp_path, asker, quiz_id=quiz, option_index=0, comment=comment,
                                       request_id="map-answer")["block"]
    late = {"task_id": asker, "quiz_id": quiz}
    row = dialogue_store.append(tmp_path, "chat", {"direction": "in", "chat_id": 1, "source": "web",
        "client_message_id": "map-1", "ts": "2040-01-01T00:00:01+00:00", "text": comment, "late_answer": late}).row
    _interrupted(tmp_path)
    assert write_relay(tmp_path, "pred-1", relay_id="map-relay", teller_task_id="map-reader", chat_id=1,
                       note="The submitted correction", quotes=[owner_quote(tmp_path, row)])[1]
    read_row = row if exact else dialogue_store.append(tmp_path, "chat", {
        "direction": "in", "chat_id": 1, "source": "web", "client_message_id": "map-2",
        "ts": "2040-01-01T00:00:02+00:00", "text": comment, "late_answer": late}).row
    captured = {**card_input(read_row, tmp_path), "msg_id": owner_row_address(read_row),
                "row_sha256": owner_row_source(read_row)[0]["row_sha256"], "ts": read_row["ts"]}
    assert captured[ANSWER_ACCEPTED_AT] == block["answered_at"]
    write_task_result(tmp_path, "pred-1", "cancelled", review_evidence=_corpus(captured))
    read_quizzes = owner_quiz.quiz_states
    old_block = {key: value for key, value in block.items() if key != "answered_at"}
    monkeypatch.setattr(owner_quiz, "quiz_states", lambda root, task, *a, **kw:
                        {quiz: old_block} if task == asker else read_quizzes(root, task, *a, **kw))
    assert ANSWER_ACCEPTED_AT not in card_input(row, tmp_path)

    ack = admit_continuation("pred-1", action_nonce=NONCE)
    assert ack.get("ok"), ack
    [successor] = workers.PENDING
    ctx = SimpleNamespace(task_id=successor["id"], drive_root=tmp_path, task_metadata=successor["metadata"])
    _initialize_owner_directives(ctx, [{"role": "user", "content": successor["text"]}])
    readings = [(item["msg_id"], item.get(ANSWER_ACCEPTED_AT)) for item in _sources(ctx)["occasion"]["sources"]
                if item.get("content") == comment]
    expected = [(owner_row_address(row), block["answered_at"] if exact else None)]
    if not exact:
        expected.append((owner_row_address(read_row), block["answered_at"]))
    assert readings == expected


# --- one owner image message, one identity (#2941) ---------------------------------------------------------

IMAGE_WORDS = "Keep this exact wording.\n[image: literal owner syntax]\nDo not publish yet."  # image-like words are words


def _uploads(tmp_path, names):
    from tests._owner_image_mail import png_bytes

    folder = tmp_path / "uploads"
    folder.mkdir(exist_ok=True)
    for index, name in enumerate(names):
        (folder / name).write_bytes(png_bytes(180 + index) if name.endswith(".png") else b"owner notes\n")
    return [folder / name for name in names]


def _image_mail_read(tmp_path, files, *, legacy=False, alter=None, broken=None, monkeypatch=None):
    """The real producer rows of one owner message: the server door stages FILES and writes it, the predecessor's own
    drain reads it, its terminal captures the corpus and the mailbox, and the settled mailbox goes (captured only).
    ``legacy`` drops ``words`` from the recorded row: the exact row a drain wrote for this message before #2941, as a
    restored pre-upgrade checkpoint still holds it. ``alter`` edits the captured corpus row;
    ``broken`` makes the drain's image composition raise (the drain's
    binding only: a later rebuild composes with the real composer)."""
    import queue
    from types import SimpleNamespace

    from ouroboros import loop_round_limits
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.post_task_synthesis import capture_task_inputs
    from ouroboros.task_custody import settle_task_mailbox
    from ouroboros.task_results import write_task_result
    from tests._owner_image_mail import write_owner_images

    _interrupted(tmp_path)
    text, manifest = write_owner_images(tmp_path, "pred-1", IMAGE_WORDS, files, msg_id="owner-img",
                                        client_message_id="cm-img")
    if broken is not None:
        monkeypatch.setattr(loop_round_limits, "build_incoming_user_content", broken)
    ctx = SimpleNamespace(task_attempt=1, task_id="pred-1", drive_root=tmp_path, task_metadata={})
    messages = [{"role": "user", "content": "Write the Friday report"}]
    _initialize_owner_directives(ctx, messages)
    loop_round_limits._drain_incoming_messages(messages, queue.Queue(), tmp_path, "pred-1", None, set(), ctx)
    for row in ctx._owner_directives if legacy else ():
        row.pop("words", None)
    inputs = capture_task_inputs(ctx, {"id": "pred-1"}, tmp_path, [])
    [row] = [row for row in inputs["owner_requirements_and_decisions"] if row.get("msg_id") == "owner-img"]
    if alter is not None:
        alter(row, text)
    write_task_result(tmp_path, "pred-1", "cancelled", review_evidence={"task_inputs": inputs})
    assert settle_task_mailbox(tmp_path, "pred-1", tmp_path)
    return text, manifest, row


def _refused(ack, workers, tmp_path, gap="owner_message_identity_conflict"):
    from ouroboros.task_results import load_task_result

    assert ack == {"ok": False, "error": "owner_source_missing", "gaps": [gap]}, ack
    assert workers.PENDING == [] and "continued_by" not in load_task_result(tmp_path, "pred-1")


def _replace(old, new):
    def alter(row, _text):
        assert old(row) in row["content"]
        row["content"] = row["content"].replace(old(row), new(row))
    return alter


@pytest.mark.parametrize("case, files, admitted", [
    ("one_image", ("a.png",), True),
    ("two_images", ("a.png", "b.png"), True),
    ("past_the_limit", tuple(f"{name}.png" for name in "abcdefg"), True),
    ("past_the_limit_and_gone", tuple(f"{name}.png" for name in "abcdefg"), True),
    ("manifest_ref", ("notes.txt", "a.png"), True),
    ("literal_words", (), True),
    ("altered_original_path", ("a.png",), False),
    ("altered_image_ref", ("a.png",), False),
    ("appended_words", ("a.png",), False),
    ("pixels_unavailable_tail", ("a.png",), False),
    ("not_composed_tail", ("a.png",), False),
    ("bytes_changed_since", ("a.png",), False),
    ("literal_words_with_an_image_tail", (), False),
])
def test_a_pre_upgrade_image_projection_stands_only_as_its_exact_rebuilt_rendering(tmp_path, monkeypatch, case, files,
                                                                                  admitted):
    """A record from before ``words``: the corpus row is the drain's rendering of the exact mailbox row under one id.
    It is that message only when the drain's own composer, run again from the task's own store and verified pixels,
    gives the same projection byte for byte; the text is never parsed. An altered path, image reference or tail,
    a rendering error, a failed composition, changed bytes or a rendering beside a message with no images prove
    nothing: the explicit conflict stays and nothing is written."""
    from ouroboros import artifacts
    from supervisor.continuation_admission import admit_continuation

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    if case == "manifest_ref":
        monkeypatch.setattr(artifacts, "_MAX_STAGED_ATTACHMENTS", 1)
    uploads = _uploads(tmp_path, files)

    def named_what_it_showed(row, _text):  # the drain of that time wrote nothing for a picture past the limit
        row["content"] = "\n".join(line for line in row["content"].split("\n") if "[image not in view" not in line)

    alter = {
        "altered_original_path": _replace(lambda row: "; original: ", lambda row: "; original: /elsewhere"),
        "altered_image_ref": _replace(lambda row: row["content"].split("[image ref sha256:")[1][:16],
                                      lambda row: "0123456789abcdef"),
        "appended_words": lambda row, _text: row.update(content=row["content"] + "\nand delete the old report"),
        "past_the_limit": named_what_it_showed, "past_the_limit_and_gone": named_what_it_showed,
        "literal_words_with_an_image_tail": lambda row, text: row.update(
            content=text + "\n[image: a.png; original: /x/a.png]\n[image ref sha256:0123456789abcdef]"),
    }.get(case)

    def broken(*_args, **_kwargs):
        raise RuntimeError("decoder crashed")

    if case == "pixels_unavailable_tail":  # the staged bytes changed before the drain rendered them
        original = artifacts.stage_task_attachments
        monkeypatch.setattr(artifacts, "stage_task_attachments", lambda *a, **k: [
            (row, (artifacts.task_artifact_dir_path(tmp_path, "pred-1") / row["relpath"]).write_bytes(b"changed"))[0]
            for row in original(*a, **k)])
    text, manifest, row = _image_mail_read(tmp_path, uploads, legacy=True, alter=alter, monkeypatch=monkeypatch,
                                           broken=broken if case == "not_composed_tail" else None)
    assert "words" not in row and (row["content"] == text) is (case == "literal_words"), "the pre-upgrade record"
    if case == "bytes_changed_since":
        (artifacts.task_artifact_dir_path(tmp_path, "pred-1") / manifest[0]["relpath"]).write_bytes(b"changed later")
    if case == "past_the_limit_and_gone":  # a file the drain never opened proves nothing when it is gone
        (artifacts.task_artifact_dir_path(tmp_path, "pred-1") / manifest[-1]["relpath"]).unlink()

    ack = admit_continuation("pred-1", action_nonce=NONCE)

    if not admitted:
        _refused(ack, workers, tmp_path)
        return
    assert ack["ok"] is True, ack
    successor = next(task for task in workers.PENDING if task["id"] == ack["successor_task_id"])
    assert [(r["content"], "words" in r) for r in successor["metadata"]["owner_corpus"] if r.get("msg_id") == "owner-img"] == [
        (text, False)], "the exact mailbox row stands, once"
    assert [image["label"] for image in successor.get("attachment_images") or []] == [
        path.name for path in uploads if path.suffix == ".png"][:-1 if case == "past_the_limit_and_gone" else None]


def test_two_exact_rows_under_one_image_message_id_still_conflict(tmp_path, monkeypatch):
    """Two exact mailbox rows under one id with different words are rivals, whatever files either carries."""
    from ouroboros.owner_mailbox import write_owner_message
    from supervisor.continuation_admission import admit_continuation
    from tests._owner_image_mail import write_owner_images

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    write_owner_images(tmp_path, "pred-1", IMAGE_WORDS, _uploads(tmp_path, ("a.png",)), msg_id="owner-img")
    assert write_owner_message(tmp_path, "Publish it now", "pred-1", msg_id="owner-img")
    _interrupted(tmp_path)

    _refused(admit_continuation("pred-1", action_nonce=NONCE), workers, tmp_path)


@pytest.mark.parametrize("carried, same", [("exact_text", True), ("words_beside_a_rendering", True), ("rival", False)])
def test_a_message_its_start_already_carried_keeps_its_files_and_a_rival_attaches_none(tmp_path, monkeypatch,
                                                                                       carried, same):
    """The start's own corpus can name a message before the mailbox pass reads its exact row: the same words keep
    that row's files as this work's inputs, once; other words under that id are a conflict and attach nothing."""
    from ouroboros.owner_continue import owner_sources
    from ouroboros.task_results import load_task_result
    from supervisor.continuation_admission import admit_continuation
    from tests._owner_image_mail import write_owner_images

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    text, _manifest = write_owner_images(tmp_path, "pred-1", IMAGE_WORDS, _uploads(tmp_path, ("a.png",)),
                                         msg_id="owner-img")
    row = {"source": "owner_mailbox", "msg_id": "owner-img", **{
        "exact_text": {"content": text}, "words_beside_a_rendering": {"content": text + "\n[image: a.png]", "words": text},
        "rival": {"content": text + "\nPublish it now"}}[carried]}
    _interrupted(tmp_path, metadata={"objective_author": {"kind": "task", "task_id": "drafter"}, "owner_corpus": [row]})
    sources = owner_sources(tmp_path, load_task_result(tmp_path, "pred-1"), "pred-1")
    assert [entry["msg_id"] for entry in sources["attached"]] == (["owner-img"] if same else [])
    ack = admit_continuation("pred-1", action_nonce=NONCE)
    if not same:
        _refused(ack, workers, tmp_path)
        return
    successor = next(task for task in workers.PENDING if task["id"] == ack["successor_task_id"])
    assert [image["label"] for image in successor["attachment_images"]] == ["a.png"]


@pytest.mark.parametrize("carrier, gap", [("start", "start_owner_corpus_row_malformed"),
                                          ("chained", "chained_owner_source_malformed")])
def test_words_that_are_not_text_refuse_wherever_the_row_rides(tmp_path, monkeypatch, carrier, gap):
    """A present ``words`` that is not text is a malformed row on every carrier: never read as its content."""
    from supervisor.continuation_admission import admit_continuation

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    row = {"source": "owner_mailbox", "content": "Use last week's numbers\n[image ref sha256:0123456789abcdef]",
           "msg_id": "owner-2", "words": None}
    metadata = ({"objective_author": {"kind": "task", "task_id": "drafter"}, "owner_corpus": [row]} if carrier == "start"
                else {"continuation": {"predecessor_task_id": "pred-0", "owner_sources": {"later": [row], "original": {
                    "source": "origin_message", "content": "Write the Friday report",
                    "origin_message_ref": {"chat_id": 7, "client_message_id": "m-1"}}}}})
    _interrupted(tmp_path, metadata=metadata)

    _refused(admit_continuation("pred-1", action_nonce=NONCE), workers, tmp_path, gap=gap)


def test_a_carried_rendering_keeps_its_reference_and_its_words_through_each_continue(tmp_path, monkeypatch):
    """A message of my human's that reached the work through a carried corpus (a routed start's, by value) has no
    mailbox row in it: each successor keeps its image reference for re-viewing and its words for identity, so a
    Continue of a Continue (C1 → C2 → C3) compares the same words on every carrier."""
    import queue
    from types import SimpleNamespace

    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_words import carried_owner_corpus
    from ouroboros.post_task_synthesis import capture_task_inputs
    from ouroboros.task_results import write_task_result
    from supervisor.continuation_admission import admit_continuation
    from tests._owner_image_mail import write_owner_images

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    text, _manifest = write_owner_images(tmp_path, "drafter", IMAGE_WORDS, _uploads(tmp_path, ("a.png",)),
                                         msg_id="owner-img:drafter")
    drafter = SimpleNamespace(task_attempt=1, task_id="drafter", drive_root=tmp_path, task_metadata={})
    _drain_incoming_messages([], queue.Queue(), tmp_path, "drafter", None, set(), drafter)
    [carried] = [row for row in carried_owner_corpus(drafter) if row.get("msg_id") == "owner-img:drafter"]
    assert carried["words"] == text and carried["content"] != text and "[image ref sha256:" in carried["content"]
    _interrupted(tmp_path, metadata={"objective_author": {"kind": "task", "task_id": "drafter"},
                                     "owner_corpus": [carried]})
    current, nonce = "pred-1", NONCE
    for hop in range(3):
        ack = admit_continuation(current, action_nonce=nonce)
        assert ack["ok"] is True, (hop, ack)
        successor = next(task for task in workers.PENDING if task["id"] == ack["successor_task_id"])
        assert [(row["content"], row["words"]) for row in successor["metadata"]["owner_corpus"]
                if row.get("msg_id") == "owner-img:drafter"] == [(carried["content"], text)], hop
        assert carried["content"] in successor["text"], "the image reference stays readable"
        ctx = SimpleNamespace(task_attempt=1, task_id=successor["id"], drive_root=tmp_path,
                              task_metadata=successor["metadata"], _owner_directives=[])
        _initialize_owner_directives(ctx, [{"role": "user", "content": successor["text"]}])
        inputs = capture_task_inputs(ctx, {"id": successor["id"]}, tmp_path, [])
        assert [row["words"] for row in inputs["owner_requirements_and_decisions"]
                if row.get("msg_id") == "owner-img:drafter"] == [text], hop
        workers.PENDING[:] = []
        write_task_result(tmp_path, successor["id"], "cancelled", result="interrupted", review_evidence={
            "task_inputs": inputs}, cancel_origin={"source": "snapshot_restore", "reason": "server_shutdown"})
        current, nonce = successor["id"], f"hop-{hop}-press-2941"


@pytest.mark.parametrize("revoke_before", [None, 0, 1], ids=["confirmed", "revoked", "revoked_between_continues"])
def test_continue_rechecks_a_delivered_place_quote_against_its_held_row(tmp_path, monkeypatch, revoke_before):
    """A retained review corpus and a chained Continue keep the old reading, while fresh work uses current authorship."""
    from ouroboros import dialogue_store, places
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_mailbox import acknowledge_transcript_entry, write_owner_message
    from ouroboros.owner_relay import held_owner_messages, inject_relay, owner_quote, owner_row_address, owner_row_identity, write_relay
    from ouroboros.owner_words import safety_sources
    from ouroboros.post_task_synthesis import capture_task_inputs
    from ouroboros.project_dialogue import chat_annotation_receipt
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor.continuation_admission import admit_continuation
    from tests._owner_relay_shared import context

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    source_root = tmp_path / "place-source"
    place = places.connect_place(source_root, connector="bridge", provider="chat", account_id="qa", label="Book club")
    account = dict(author="owner", platform_actor_id="reader", account_id="qa")
    places.edit_place(source_root, place.place_id, "confirm_owner_account", **account)
    words = "Leave the blue bookmark in the library."
    dialogue_store.append(source_root, "chat", {
        "direction": "in", "chat_id": 321, "ts": "2026-11-04T10:00:00Z", "source": "presence:chat",
        "client_message_id": "bookmark-1", "text": words,
        "place_id": place.place_id, "presence_provenance": {"place_id": place.place_id},
        "transport": {"provider": "chat", "account_id": "qa", "conversation_id": "library",
                      "actor": {"platform_actor_id": "reader", "display_name": "Reader"}},
    })
    [stored] = [entry.row for entry in dialogue_store.rows_by_client_id(source_root, "bookmark-1")]
    digest, address = owner_row_identity(stored)["row_sha256"], owner_row_address(stored)
    current = "pred-1"
    _running_predecessor(tmp_path, current)
    receiver = context(tmp_path)
    receiver.task_id = current
    relay, created = write_relay(tmp_path, current, relay_id="book-club", note="Book club note",
                                 quotes=[owner_quote(source_root, stored)], chat_id=321,
                                 teller_task_id="quote-reader", canonical_root=source_root)
    assert created
    messages = []
    inject_relay(receiver, relay, messages)
    assert acknowledge_transcript_entry(tmp_path, current, relay)
    assert chat_annotation_receipt(source_root, "bookmark-1", "book-club")["status"] == "read"
    assert any(row.get("row_sha256") == digest and row["mail_kind"] == "owner_text"
               for row in safety_sources(receiver, _private=True))

    # Equal text from a different delivery keeps its own authority and proves the filter is source-specific.
    assert write_owner_message(tmp_path, words, current, msg_id="other-bookmark-wording", kind="owner_text")
    frozen = capture_task_inputs(receiver, {"id": current}, tmp_path, [])
    assert any(row.get("row_sha256") == digest and row["source"] == "owner_mailbox"
               for row in frozen["owner_requirements_and_decisions"])
    write_task_result(tmp_path, current, "cancelled", result="interrupted", review_evidence={"task_inputs": frozen},
                      cancel_origin={"source": "snapshot_restore", "reason": "server_shutdown"})
    for hop in range(2):
        if hop == revoke_before:
            places.edit_place(source_root, place.place_id, "revoke_owner_account", **account)
        revoked = revoke_before is not None and hop >= revoke_before
        if hop == 0 and revoked:
            assert any(row.get("row_sha256") == digest and row["source"] == "unconfirmed_place_message"
                       for row in safety_sources(receiver, _private=True))
        ack = admit_continuation(current, action_nonce=f"bookmark-press-{hop}")
        assert ack["ok"], ack
        successor = next(row for row in workers.PENDING if row["id"] == ack["successor_task_id"])
        meta = successor["metadata"]
        carry = meta["continuation"]["owner_sources"]
        assert owner_row_identity(carry["held_owner_messages"][address])["row_sha256"] == digest
        [recorded] = [row for row in carry["later"] if row.get("row_sha256") == digest]
        assert recorded["content"] == words and recorded["source"] == "owner_mailbox"
        assert "mail_kind" not in recorded, "a current Place reading is not a permanent kind"
        assert any(row.get("msg_id") == "other-bookmark-wording" for row in meta["owner_corpus"])
        context_line = f"{address} · Place context (owner account unconfirmed):\n{words}"
        assert (context_line in successor["text"]) is revoked
        assert "Mail of an unrecorded kind" not in successor["text"]  # known while confirmed, context after revocation
        assert successor["text"].count(words) == 2
        assert any(row.get("row_sha256") == digest for row in meta["owner_corpus"]) is not revoked
        ctx = context(tmp_path)
        ctx.task_id, ctx.task_metadata = successor["id"], meta
        held_owner_messages(ctx)
        _initialize_owner_directives(ctx, [{"role": "user", "content": successor["text"]}])
        inputs = capture_task_inputs(ctx, {"id": ctx.task_id}, tmp_path, [])
        assert any(row.get("row_sha256") == digest and row["source"] == "owner_mailbox"
                   for row in inputs["owner_requirements_and_decisions"]) is not revoked
        workers.PENDING[:] = []
        write_task_result(tmp_path, ctx.task_id, "cancelled", result="interrupted", review_evidence={"task_inputs": inputs},
                          cancel_origin={"source": "snapshot_restore", "reason": "server_shutdown"})
        current = ctx.task_id

    assert load_task_result(tmp_path, "pred-1")["review_evidence"]["task_inputs"] == frozen
    assert chat_annotation_receipt(source_root, "bookmark-1", "book-club")["status"] == "read"


from ouroboros.owner_continue import continuation_eligibility


def test_both_size_refusal_endings_offer_continue():
    for reason in ("llm_api_error", "context_overflow"):
        verdict = continuation_eligibility({"status": "failed", "reason_code": reason}, "solo")
        assert verdict == {"eligible": True, "cause": reason, "refusal": ""}, reason


def test_an_owner_stop_after_a_size_refusal_still_refuses():
    verdict = continuation_eligibility({"status": "cancelled", "reason_code": "context_overflow",
                                        "cancel_origin": {"source": "owner_stop"}}, "solo")
    assert verdict["eligible"] is False and verdict["refusal"] == "stopped_by_owner"
    child = continuation_eligibility({"status": "failed", "reason_code": "context_overflow",
                                      "parent_task_id": "root", "root_task_id": "root"}, "child")
    assert child["refusal"] == "not_a_root_task"


@pytest.mark.parametrize("comment", ["", "  only the blue tiles  "])
def test_opening_answer_keeps_its_authorship_in_continue_and_start(tmp_path, monkeypatch, comment):
    from types import SimpleNamespace

    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_continue import owner_sources
    from ouroboros.owner_words import carried_owner_corpus, owner_words_contain
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.task_results import load_task_result
    from supervisor.continuation_admission import admit_continuation

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    label, asker, qid = "Turn the tiles", "tile-setter", "tile-order"
    shown = comment or "1. " + label
    ref = build_owner_message_ref(chat_id=7, client_message_id="tile-answer", ts="2040-01-01T00:00:00Z", text=shown)
    block = {"state": "answered", "quiz_id": qid, "question": "Which side?", "options": [label],
             "answered_index": 0, "comment": comment, "answered_after_terminal": True}
    metadata = {"origin_message_text": shown, "origin_message_ref": ref,
                "late_answer": {"task_id": asker, "quiz_id": qid, "answer_snapshot": {"task_id": asker, "quiz": block}}}
    def opened(task_metadata, text):
        ctx = SimpleNamespace(task_metadata=task_metadata, drive_root=tmp_path)
        _initialize_owner_directives(ctx, [{"role": "user", "content": text}])
        return ctx
    head = opened(metadata, shown)
    _interrupted(tmp_path, origin_message_text=shown, origin_message_ref=ref, metadata=metadata,
                 owner_mailbox={"read_complete": True, "rows": []}, review_evidence=_corpus(*head._owner_directives))
    before_capture = load_task_result(tmp_path, "pred-1")
    before_capture.pop("review_evidence")
    opening = owner_sources(tmp_path, before_capture, "pred-1")["original"]
    assert opening["reply_to"]["text"].startswith("Which side?")
    assert (opening.get("input_source") == "owner_press") == (not comment)
    ack = admit_continuation("pred-1", action_nonce=NONCE)
    assert ack.get("ok"), ack
    [successor] = workers.PENDING
    drafted = {"objective_author": {"kind": "task"}, "owner_corpus": carried_owner_corpus(head, shown)}
    for ctx in (head, opened(successor["metadata"], successor["text"]), opened(drafted, "Draft the work")):
        [opening] = ctx._owner_directives
        assert opening["reply_to"]["text"].startswith("Which side?")
        assert owner_words_contain(ctx, label) is False
        assert opening["content"] == shown
        if comment:
            assert owner_words_contain(ctx, comment)
        else:
            assert opening["source"] == "owner_press"
    if not comment:
        assert "Owner's original instruction (verbatim):" not in successor["text"]
        assert label in successor["text"] and "pressed" in successor["text"]
    chained = load_task_result(tmp_path, successor["id"])
    chained["owner_mailbox"] = {"read_complete": True, "rows": []}
    assert not owner_sources(tmp_path, chained, successor["id"])["gaps"]


@pytest.mark.parametrize("physical", [True, False], ids=["exact-inbound-row", "only-flat-snapshot"])
def test_late_opening_comment_keeps_its_physical_authorship_in_safety(tmp_path, monkeypatch, physical):
    from types import SimpleNamespace

    from ouroboros import dialogue_store
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_relay import origin_snapshot, owner_row_source
    from ouroboros.safety_evidence import locate_safety_quote
    from ouroboros.task_results import write_task_result
    from supervisor.continuation_admission import admit_continuation
    from tests.test_safety_focus_bundle import _sources

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    asker, qid, label = "mosaic-desk", "tile-order", "Turn the tiles"
    words, ts = "  only the blue tiles  ", "2040-01-01T00:00:00Z"
    block = {"state": "answered", "quiz_id": qid, "question": "Which side?", "options": [label],
             "answered_index": 0, "comment": words, "answered_after_terminal": True}
    late = {"task_id": asker, "quiz_id": qid, "answer_snapshot": {"task_id": asker, "quiz": block}}
    row = {"direction": "in", "source": "web", "chat_id": 7, "ts": ts, "text": words,
           "client_message_id": f"quiz_late_answer:{asker}:{qid}", "late_answer": late}
    ref, _ = owner_row_source(row)
    if physical:
        dialogue_store.append(tmp_path, "chat", row)
    # This is the ingress's compact opening, which can survive loss of the physical row.
    meta = {"origin_message_ref": ref, "origin_message_text": words, "late_answer": late,
            "origin_message_snapshot": origin_snapshot(row, tmp_path)}
    _interrupted(tmp_path, metadata=meta, origin_message_ref=ref, origin_message_text=words,
                 owner_mailbox={"read_complete": True, "rows": []})

    current = "pred-1"
    for hop in range(2):
        ack = admit_continuation(current, action_nonce=f"mosaic-continue-{hop}")
        assert ack["ok"], ack
        [successor] = workers.PENDING
        ctx = SimpleNamespace(task_id=successor["id"], task_metadata=successor["metadata"], drive_root=tmp_path)
        _initialize_owner_directives(ctx, [{"role": "user", "content": successor["text"]}])
        [opening] = ctx._owner_directives
        assert (opening["source"], opening["content"], opening["row_sha256"], opening["client_message_id"]) == (
            "owner_mailbox", words, ref["row_sha256"], ref["client_message_id"])
        bundle = _sources(ctx)
        quote = locate_safety_quote(words, bundle)
        assert quote["kind"] == ("owner" if physical else "unconfirmed"), quote
        assert locate_safety_quote(label, bundle)["kind"] == "quoted_context"
        if hop == 0:
            workers.PENDING.clear()
            write_task_result(tmp_path, ctx.task_id, "cancelled", result="interrupted",
                              cancel_origin={"source": "snapshot_restore", "reason": "server_shutdown"})
            current = ctx.task_id


@pytest.mark.parametrize("kind", ["press", "comment", "message"])
def test_cold_opening_keeps_its_identity_through_a_routed_start(tmp_path, monkeypatch, kind):
    from pathlib import Path
    from types import SimpleNamespace

    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_words import owner_words_contain
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.tools import control_routing
    from ouroboros.tools.registry import ToolContext
    from supervisor.continuation_admission import admit_continuation

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    label, stamp = "Choose the blue tiles", "2040-01-01T00:00:00Z"
    words = "  send a sample  " if kind == "comment" else label if kind == "message" else "1. " + label
    ref = build_owner_message_ref(chat_id=7, client_message_id="cold-tiles", ts=stamp, text=words)
    meta = {"origin_message_ref": ref, "origin_message_text": words}
    if kind != "message":
        block = {"state": "answered", "quiz_id": "tiles", "question": "Which tiles?", "options": [label],
                 "answered_index": 0, "comment": words if kind == "comment" else "", "answered_after_terminal": True}
        meta["late_answer"] = {"task_id": "tile-desk", "quiz_id": "tiles",
                               "answer_snapshot": {"task_id": "tile-desk", "quiz": block}}
    _interrupted(tmp_path, metadata=meta, origin_message_ref=ref, origin_message_text=words, owner_mailbox={"read_complete": True, "rows": []})
    assert admit_continuation("pred-1", action_nonce=NONCE)["ok"]
    [successor] = workers.PENDING
    ctx = ToolContext(repo_dir=Path.cwd(), drive_root=tmp_path, task_metadata=successor["metadata"])
    ctx.current_chat_id, ctx.task_id = 7, successor["id"]
    _initialize_owner_directives(ctx, [{"role": "user", "content": successor["text"]}])
    events = []
    monkeypatch.setattr(control_routing, "send_act",
                        lambda _ctx, event, **_kw: events.append(event) or {"status": "queued"})
    monkeypatch.setattr(control_routing, "_promotion_pool_disabled_from_snapshot", lambda _ctx: "")
    control_routing._start_task(ctx, "Read the building notes", title="Read notes")
    [event] = events
    routed = SimpleNamespace(task_metadata={"objective_author": event["objective_author"], "owner_corpus": event["owner_corpus"]})
    _initialize_owner_directives(routed, [{"role": "user", "content": "Read the building notes"}])
    for focus in (ctx, routed):
        [row] = focus._owner_directives
        assert row["content"] == words
        assert (row["chat_id"], row["client_message_id"], row["ts"]) == ("7", "cold-tiles", stamp)
        assert owner_words_contain(focus, words) is (kind != "press")
        assert owner_words_contain(focus, label) is (kind == "message")



@pytest.mark.parametrize("kind", ["press", "comment", "unavailable"])
def test_a_reference_only_late_answer_keeps_its_type_on_every_opening(tmp_path, monkeypatch, kind):
    from types import SimpleNamespace

    from ouroboros.loop_messages import _initialize_owner_directives, owner_input_revision, owner_reply_owed
    from ouroboros.owner_quiz import late_answer_model_text, record_answered, record_asked
    from ouroboros.owner_words import carried_owner_corpus, cited_owner_basis, owner_words_contain
    from ouroboros.project_dialogue import build_owner_message_ref
    from supervisor.continuation_admission import admit_continuation

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    asker, quiz, label = "fern-desk", "fern-card", "Use the fern chart"
    comment = "  after moonrise  " if kind == "comment" else ""
    bubble = comment or "1. " + label
    reference = {"task_id": asker, "quiz_id": quiz}
    if kind != "unavailable":
        record_asked(tmp_path, asker, quiz_id=quiz, question="Which chart?", options=[label])
        record_answered(tmp_path, asker, quiz_id=quiz, option_index=0, comment=comment, request_id="fern-choice")
    ref = build_owner_message_ref(chat_id=7, client_message_id="fern-late", ts="2040-01-01T00:00:00Z", text=bubble)
    meta = {"origin_message_text": bubble, "origin_message_ref": ref, "late_answer": reference}

    def opened(metadata, frame):
        ctx = SimpleNamespace(task_metadata=metadata, drive_root=tmp_path)
        _initialize_owner_directives(ctx, [{"role": "user", "content": frame}])
        return ctx

    head = opened(meta, late_answer_model_text(tmp_path, reference, bubble))
    assert owner_input_revision(head) == 1 and owner_reply_owed(head)
    start = opened({"objective_author": {"kind": "task"}, "owner_corpus": carried_owner_corpus(head, bubble)}, "Read notes")
    _interrupted(tmp_path, metadata=meta, origin_message_ref=ref, origin_message_text=bubble,
                 owner_mailbox={"read_complete": True, "rows": []})
    assert admit_continuation("pred-1", action_nonce=NONCE)["ok"]
    [successor] = workers.PENDING
    for focus in (head, start, opened(successor["metadata"], successor["text"])):
        [row] = focus._owner_directives
        assert not owner_words_contain(focus, label)
        if kind == "unavailable":
            assert row["source"] == "owner_card_input" and not cited_owner_basis(focus, label)[0]
        else:
            assert row["content"] == bubble and "Which chart?" in row["reply_to"]["text"]
            if comment:
                assert owner_words_contain(focus, comment)
            else:
                assert cited_owner_basis(focus, label)[0]["source"] == "owner_press"


def test_continue_labels_a_later_unavailable_answer_and_preserves_the_words_around_it(tmp_path, monkeypatch):
    from ouroboros.owner_mailbox import write_owner_message
    from supervisor.continuation_admission import admit_continuation

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path)
    notice = "Quiz answer received. Its accepted answer is unavailable."
    after = "  keep the elm dates  "
    assert write_owner_message(tmp_path, notice, "pred-1", msg_id="elm-copy")
    assert write_owner_message(tmp_path, "1. Elm chart", "pred-1", msg_id="elm-late",
                               late_answer={"task_id": "elm-desk", "quiz_id": "elm-chart"})
    assert write_owner_message(tmp_path, after, "pred-1", msg_id="elm-after")
    assert admit_continuation("pred-1", action_nonce=NONCE)["ok"]
    [successor] = workers.PENDING
    rows = successor["metadata"]["owner_corpus"]
    assert [(row["msg_id"], row["source"], row["content"]) for row in rows if row.get("msg_id")] == [
        ("elm-copy", "owner_mailbox", notice), ("elm-late", "owner_card_input", notice),
        ("elm-after", "owner_mailbox", after)]
    order = successor["text"]
    assert "Other owner words in that task's record (verbatim, in order):" not in order
    assert order.count(notice) == 2 and order.count(after) == 1
    assert order.index("Owner words (verbatim): " + notice) < order.index("Host record: " + notice) < order.index(after)


@pytest.mark.parametrize("has_snapshot", [True, False])
def test_continue_reads_the_retained_form_opening(tmp_path, monkeypatch, has_snapshot):
    import json
    from types import SimpleNamespace

    from ouroboros.card_store import owner_press_text, record_submission, write_card
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_relay import origin_snapshot, owner_row_source
    from ouroboros.owner_words import cited_owner_basis, owner_words_contain
    from ouroboros.projects_registry import bind_task_to_project, create_project, project_binding_for_task
    from supervisor.continuation_admission import admit_continuation

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    asker, label = "map-desk", "Save map notes"
    values = {"notes": "line one\nline two", "copies": 2}
    source = tmp_path / "source"
    card = write_card(source, chat_id=1, task_id=asker, title="Map notes", fallback_text="Map notes",
                      kind="components", body={"components": []})
    record_submission(source, card["card_id"], request_id="notes-1", action_id="save", label=label,
                      values=values, once=False, revision=1)
    original = {"direction": "in", "chat_id": 1, "client_message_id": "map-form", "ts": "2040-01-01T00:00:00Z",
                "text": owner_press_text(label, values), "card_press": {"task_id": asker,
                    "card_id": card["card_id"], "request_id": "notes-1"}}
    ref, display = owner_row_source(original)
    snapshot = origin_snapshot({**original, "_owner_source_root": str(source)}, tmp_path, include_reply=True)

    project = create_project(tmp_path, "notes")
    bound = bind_task_to_project(tmp_path, "pred-1", project["id"], origin={"ref": ref, "text": display, "snapshot": snapshot})
    meta = {"origin_message_ref": ref, "origin_message_text": display}
    if has_snapshot:
        meta["origin_message_snapshot"] = snapshot
    _interrupted(tmp_path, metadata=meta,
                 origin_message_ref=ref, origin_message_text=display, owner_mailbox={"read_complete": True, "rows": []})
    receipt = admit_continuation("pred-1", action_nonce=NONCE)
    assert receipt["ok"]
    [successor] = workers.PENDING
    assert successor["chat_id"] == project["chat_id"]
    retained = project_binding_for_task(tmp_path, successor["id"])
    assert retained["source_ref"] == ref and retained["source_text"] == display
    assert retained["source_input"] == bound["source_input"] == snapshot["input"]
    order = successor["text"]
    card_id = card["card_id"]
    assert "was typed is not recorded" in order and "Owner's original instruction (verbatim):" not in order
    data = f"[Host record: submitted fields (JSON): {json.dumps(values, ensure_ascii=False)}; independently entered fields: not recorded]"
    assert order.splitlines().count(data) == 1
    ctx = SimpleNamespace(task_metadata=successor["metadata"], drive_root=tmp_path)
    _initialize_owner_directives(ctx, [{"role": "user", "content": successor["text"]}])
    [row] = ctx._owner_directives
    assert row["source"] == "owner_card_input" and row["row_sha256"] == ref["row_sha256"] and row["ts"] == ref["ts"]
    assert (row["chat_id"], row["client_message_id"]) == (str(ref["chat_id"]), ref["client_message_id"])
    target = row["reply_to"]
    assert target["address"] == f"card {card_id} of task {asker}" and target["card_id"] == card_id
    assert target["submitted_values"] == values and target["pressed_label"] == label
    assert "entered_fields" not in target and "basis" not in row and "cited" not in row
    for text in (values["notes"], str(values["copies"]), label):
        assert not owner_words_contain(ctx, text) and cited_owner_basis(ctx, text)[0] is None


@pytest.mark.parametrize("conflict", [None, "selection", "quiz_id", "comment"],
                         ids=["released", "changed-option", "other-card", "trimmed-comment"])
def test_continue_retypes_the_previous_releases_later_quiz_answers(tmp_path, monkeypatch, conflict):
    from types import SimpleNamespace

    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_mailbox import acknowledge_transcript_entry, write_owner_message
    from ouroboros.owner_words import cited_owner_basis, owner_words_contain
    from ouroboros.task_results import load_task_result
    from supervisor.continuation_admission import admit_continuation

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    asker, label, comment = "larch-desk", "Violet ledger", "  after the print proof  "
    _interrupted(tmp_path, task_id=asker)
    for quiz_id, question, options, typed in (
        ("ledger", "Which ledger?", ["Amber ledger", label], ""),
        ("print", "When?", ["Now", "Later"], comment),
    ):
        card = {"state": "answered", "quiz_id": quiz_id, "question": question, "options": options,
                "answered_index": 1, **({"comment": typed} if typed else {})}
        assert write_owner_message(tmp_path, typed or "2. " + label, asker, kind="quiz_answer",
                                   msg_id=f"quiz_answer:{asker}:{quiz_id}", quiz_delivery={
                                       "task_id": asker, "quiz_id": quiz_id, "answer_snapshot": card})
        # The work read each answer: only a read answer rides into its Continue (no asker record holds these cards).
        assert acknowledge_transcript_entry(tmp_path, asker, {"msg_id": f"quiz_answer:{asker}:{quiz_id}"})

    # The previous Continue wrote both accepted cards and their corpus copies under owner_quiz_answer.
    with monkeypatch.context() as previous:
        previous.setattr("ouroboros.owner_continue.row_source", lambda entry, words_source: words_source)
        first = admit_continuation(asker, action_nonce=NONCE)
    assert first["ok"], first
    predecessor = first["successor_task_id"]
    assert not workers.WORKERS
    assert workers.kill_workers(terminal_status="cancelled", result_reason="server shutdown", stop_source="server_shutdown")
    record = load_task_result(tmp_path, predecessor)
    press, words = record["metadata"]["continuation"]["owner_sources"]["later"]
    assert press["source"] == words["source"] == "owner_quiz_answer"
    assert press["content"] == "2. " + label and words["content"] == words["card"]["comment"] == comment
    if conflict:
        if conflict == "selection":
            press["card"]["answered_index"] = 0
        elif conflict == "quiz_id":
            press["card"]["quiz_id"] = words["quiz_id"]
        else:
            words["card"]["comment"] = comment.strip()
        seed_result(tmp_path, predecessor, record)
        refused = admit_continuation(predecessor, action_nonce=NONCE)
        assert refused == {"ok": False, "error": "owner_source_missing", "gaps": ["chained_owner_source_malformed"]}
        assert not workers.PENDING and "continued_by" not in load_task_result(tmp_path, predecessor)
        return

    second = admit_continuation(predecessor, action_nonce=NONCE)
    assert second["ok"], second
    [successor] = workers.PENDING
    meta = successor["metadata"]
    focus = SimpleNamespace(task_metadata=meta)
    _initialize_owner_directives(focus, [{"role": "user", "content": successor["text"]}])
    assert not owner_words_contain(focus, label) and not owner_words_contain(focus, "ledger")
    assert cited_owner_basis(focus, "ledger")[0] is None
    whole = cited_owner_basis(focus, label)[0]
    assert (whole["source"], whole["msg_id"], whole["cited"]) == ("owner_press", press["msg_id"], label)
    assert owner_words_contain(focus, comment)
    worded = cited_owner_basis(focus, "print proof")[0]
    assert (worded["source"], worded["msg_id"], worded["content"]) == ("owner_quiz_answer", words["msg_id"], comment)
    assert [(row["msg_id"], row["source"]) for row in meta["owner_corpus"] if row.get("quiz_id")] == [
        (press["msg_id"], "owner_press"), (words["msg_id"], "owner_quiz_answer")]
    assert meta["continuation"]["owner_sources"]["later"] == [{**press, "source": "owner_press"}, words]


def test_continue_and_snapshot_gc_still_see_the_original_pending_writer(tmp_path, monkeypatch):
    from tests._owner_pause_ended_helpers import _decide, _pending, _resume
    from ouroboros import delegate_custody as custody
    from tests._delegated_transport_shared import _rows
    from ouroboros.task_results import write_task_result
    from supervisor.continuation_admission import admit_continuation, release_settled_continuations

    _install_queue(tmp_path, monkeypatch)
    write_task_result(tmp_path, "pred-1", "running", root_task_id="pred-1")
    start = _pending(tmp_path, "pred-1", "lost", tree="pred-1", snapshot_id="retained-copy")
    assert _decide(tmp_path, start)
    _interrupted(tmp_path)
    successor = admit_continuation("pred-1", action_nonce=NONCE)
    assert successor["ok"] and successor["held"]
    assert any(b.get("invocation_id") == "lost" for b in successor["blockers"])
    refused = _resume("owner", [start["choice_id"]], selected=successor["successor_task_id"])
    assert refused["error"] == "predecessor_writers_unsettled" and not refused.get("acceptable_unknown")
    assert release_settled_continuations("pred-1") == []
    assert len(_rows(tmp_path, custody.START_RISK_ACCEPTED)) == 1
    assert "retained-copy" in custody.open_snapshot_ids(tmp_path)


def test_continue_and_owner_corpus_preserve_host_typed_closure_and_ignore_bad_mail_kind(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_continue import owner_corpus_rows, owner_sources, row_identity
    from ouroboros.owner_mailbox import KIND_QUIZ_CLOSED, _mailbox_path, write_owner_message
    from ouroboros.owner_words import safety_sources
    from ouroboros.review_evidence_sections import _accept_owner_directives
    from ouroboros.safety_evidence import with_author
    from ouroboros.task_results import load_task_result
    from supervisor.continuation_admission import admit_continuation

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    closure_text = (
        "[Owner question closed without answer] quiz q-ink — closed 2026-11-20T10:00:00+00:00. "
        "Reason: Wait until Tuesday\n"
        "This closes the question; no option was chosen and no approval was given."
    )
    _interrupted(
        tmp_path, task_id="ink-desk",
        metadata={
            "owner_corpus": [{"source": "owner_mailbox", "content": closure_text, "msg_id": "quiz_closed:q-ink"}],
            "continuation": {"predecessor_task_id": "ink-0", "owner_sources": {
                "original": {"source": "origin_message", "content": "Write the Friday report",
                             "origin_message_ref": {"chat_id": 7, "client_message_id": "m-1"}},
                "later": [
                    {"source": "owner_mailbox", "content": "Check the wax seal", "msg_id": "chained-bad",
                     "mail_kind": {"unexpected": True}},
                    {"source": "owner_mailbox", "content": "Trim the parchment", "msg_id": "chained-unknown",
                     "mail_kind": "invented"},
                ],
            }},
        },
        review_evidence={"task_inputs": {"owner_requirements_and_decisions": [
            {"source": "owner_mailbox", "content": "Fold the inserts", "msg_id": "corpus-bad", "mail_kind": 123},
        ]}},
    )
    assert write_owner_message(tmp_path, closure_text, "ink-desk", msg_id="quiz_closed:q-ink", kind=KIND_QUIZ_CLOSED)
    with _mailbox_path(tmp_path, "ink-desk").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"msg_id": "legacy-ink-1", "text": "Keep the cream envelopes",
                                 "ts": "2026-11-20T10:01:00+00:00"}) + "\n")

    first = admit_continuation("ink-desk", action_nonce=NONCE)
    assert first["ok"], first
    [succ] = workers.PENDING
    by_id = {row.get("msg_id"): row for row in succ["metadata"]["owner_corpus"]}
    assert by_id["quiz_closed:q-ink"]["mail_kind"] == "quiz_closed"
    assert row_identity(by_id["quiz_closed:q-ink"]) == row_identity(
        {k: v for k, v in by_id["quiz_closed:q-ink"].items() if k != "mail_kind"})
    for mid in ("legacy-ink-1", "chained-bad", "chained-unknown", "corpus-bad"):
        assert by_id[mid]["source"] == "owner_mailbox" and "mail_kind" not in by_id[mid]
    # The successor's work order keeps the closure the host's record and a legacy row of no recorded kind neither my
    # human's words nor the host's; the mailbox's time is named a receipt, and the row keeps the ``ts`` it always had.
    assert "Host record: " + closure_text in succ["text"] and "(verbatim): " + closure_text not in succ["text"]
    assert ("- received 2026-11-20T10:01:00+00:00 Mail of an unrecorded kind (my human's words or the host's record of "
            "an act of theirs): Keep the cream envelopes") in succ["text"]
    assert "(verbatim): Keep the cream envelopes" not in succ["text"]
    assert by_id["legacy-ink-1"]["received"] == by_id["legacy-ink-1"]["ts"] == "2026-11-20T10:01:00+00:00"

    ctx = SimpleNamespace(task_id=succ["id"], task_metadata=succ["metadata"], drive_root=tmp_path)
    _initialize_owner_directives(ctx, [{"role": "user", "content": succ["text"]}])
    rendered = {row.get("msg_id"): with_author(row, succ["metadata"]) for row in safety_sources(ctx)}
    assert rendered["quiz_closed:q-ink"]["author"] == (
        "the host's notice that the owner closed the question it names without an answer: no option was "
        "chosen and nothing was approved. The notice's words are the host's; the reason it quotes is the "
        "owner's own words or the host's standard sentence"
    )
    assert rendered["legacy-ink-1"]["author"] == (
        "a record of owner input carried into this run; any host framing is not the owner's wording"
    )
    assert "without a retained kind" in with_author(
        {k: v for k, v in rendered["legacy-ink-1"].items() if k != "carried"}, {})["author"]

    # Retained review evidence and a chained Continue pass keep the typed closure without adding gaps.
    accepted = _accept_owner_directives(ctx, tmp_path, succ["id"])
    chained_record = {**load_task_result(tmp_path, succ["id"]), "owner_mailbox": {"read_complete": True, "rows": []},
                      "review_evidence": {"task_inputs": {"owner_requirements_and_decisions": accepted}}}
    hop2 = owner_sources(tmp_path, chained_record, succ["id"])
    assert not hop2["gaps"]
    by_id_2 = {row.get("msg_id"): row for row in owner_corpus_rows(hop2)}
    assert by_id_2["quiz_closed:q-ink"]["mail_kind"] == "quiz_closed"
    assert all("mail_kind" not in by_id_2[mid] for mid in ("legacy-ink-1", "chained-bad", "chained-unknown", "corpus-bad"))


@pytest.mark.parametrize("settled", [False, True], ids=["live_mailbox", "settled_unread_mailbox"])
@pytest.mark.parametrize("part_words", [
    None, "", "Beginning.\n" + "x" * 4700 + "\nThe exact middle.\n" + "y" * 4500 + "\nEnd.",
], ids=["ordinary", "given-empty", "given-long"])
def test_unread_committed_work_reply_keeps_return_address_on_continue(tmp_path, monkeypatch, healthy_main, settled,
                                                                     part_words):
    """A normal work that really received a direct Reply and crashed before reading it keeps that return address
    on Continue (whether the mailbox is still live or already settled into ``unread_mailbox``), and answers once
    under the existing idempotent relay path."""
    import queue as stdqueue

    from ouroboros import dialogue_store
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.loop_messages import owner_reply_owed
    from ouroboros.owner_relay import held_owner_messages, owner_quote, write_relay
    from ouroboros.task_custody import settle_task_mailbox
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.tools.control_runtime import _send_user_message, open_work_reply_ids
    from ouroboros.tools.registry import ToolRegistry
    from supervisor import terminal_delivery
    from supervisor.continuation_admission import admit_continuation

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    owner_row = {"chat_id": 1, "direction": "in", "source": "web", "ts": "2026-11-24T10:00:00Z",
                 "text": "Switch to the smaller cohort.", "client_message_id": "reply-crash-1", "attachments": []}
    if part_words is not None:
        from ouroboros.chat_references import ingress_reply, stored_reply
        from ouroboros.reply_source import captured_selection
        from tests._peer_letter_reply import _row, _selection

        fact = {"answer": ""} if not part_words else {"answer": None, "answer_chars": len(part_words)}
        monkeypatch.setattr("ouroboros.place_projection.letter_words", lambda *_a: part_words)
        card = _row(tmp_path, state="done", reply="given", to="Sample Peer", **fact)
        accepted = ingress_reply(tmp_path, _selection(card, "answer"), web_chat_id=1)
        owner_row["reply_to"] = stored_reply(accepted)
        # This capture lives in the delivery, not in the accepted chat row or its digest.
        peer_source = captured_selection(tmp_path, owner_row, accepted)
    dialogue_store.append(tmp_path, "chat", owner_row)
    address = format_address(row_address(owner_row))
    rid = f"work-reply:{row_address(owner_row)['row_sha256']}"
    did = f"relay-return:{rid}"

    _running_predecessor(tmp_path, "pred-1", chat_id=7)
    write_task_result(tmp_path, "pred-1", "running", open_relays={})  # persisted before the Reply arrived
    entry, fresh = write_relay(tmp_path, "pred-1", relay_id=rid, note="",
                               quotes=[owner_quote(tmp_path, owner_row if part_words is None else
                                                   {**owner_row, "_owner_reply_target": peer_source}, address=address)],
                               chat_id=1, teller_task_id="", canonical_root=tmp_path, work_reply=True)
    assert fresh and entry["work_reply"] is True
    # Predecessor crashes before draining the mailbox.
    write_task_result(tmp_path, "pred-1", "failed", reason_code="worker_crash_signal", result="crashed")
    if settled:
        assert settle_task_mailbox(tmp_path, "pred-1", tmp_path)

    if part_words is not None:
        monkeypatch.setattr("ouroboros.peer_letter_reply.resolve_row", lambda *_a, **_kw: (None, {}))
    admitted = admit_continuation("pred-1", action_nonce=NONCE)
    assert admitted["ok"] is True, admitted
    successor_id = admitted["successor_task_id"]
    [succ] = [row for row in workers.PENDING if row["id"] == successor_id]
    owner_sources_meta = succ["metadata"]["continuation"]["owner_sources"]
    assert succ["metadata"]["continuation"]["peer_context"] == []  # this delivery includes no peer note
    assert list(owner_sources_meta["open_relays"]) == [rid]
    carried = owner_sources_meta["open_relays"][rid]
    assert carried["work_reply"] is True and carried["source"]["chat_id"] == 1 and carried["source"]["address"] == address
    assert address in owner_sources_meta["held_owner_messages"]
    if part_words is not None:
        from ouroboros.delegated_owner_projection import CONTINUE_SPANS
        from ouroboros.peer_letter_reply import captured, source_header

        text = succ["text"]
        [reply] = [r["reply_to"] for r in succ["metadata"]["owner_corpus"] if r.get("reply_to")]
        assert captured(reply)["words"] == part_words
        heading = source_header(peer_source)
        assert text.count(heading) == 1 and "Sample Peer (peer; MultiBrain final reply" in heading
        assert "Letter status text must not be quoted." not in text and "source unavailable" not in heading
        if part_words:
            from ouroboros.peer_letters import quoted_letter

            assert text.count(quoted_letter(part_words)) == 1 and text.count("The exact middle.") == 1
        else:
            assert "empty reply" in heading
        spans = succ["metadata"][CONTINUE_SPANS]["spans"]
        assert owner_row["text"] in [text[start:end] for start, end, _event in spans]
        assert all(not start <= text.index(heading) < end for start, end, _event in spans)

    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    ctx = registry._ctx
    ctx.task_id, ctx.current_chat_id, ctx.event_queue = successor_id, 7, stdqueue.Queue()
    ctx.task_metadata = succ["metadata"]
    ctx.pending_events = []
    ctx.drive_logs = lambda: tmp_path / "logs"
    (tmp_path / "logs").mkdir(parents=True, exist_ok=True)
    write_task_result(tmp_path, successor_id, "running", chat_id=7, root_task_id=successor_id)
    held_owner_messages(ctx)
    assert open_work_reply_ids(registry) == (rid,) and owner_reply_owed(ctx)

    receipt = _send_user_message(ctx, "Switched to the smaller cohort.", reply_to_relay=rid)
    assert receipt.startswith(f"OK: answer to relay {rid} owed to Main (delivery {did});")
    [event] = list(ctx.event_queue.queue)
    assert (event["chat_id"], event["system_type"], event["delivery_id"],
            event["progress_meta"]["reply_to"]["address"], event["progress_meta"]["reply_to_relay"]) == (
        1, "relay_reply", did, address, rid)
    assert not ctx._open_relays and (load_task_result(tmp_path, successor_id) or {}).get("open_relays") == {}

    # A stale second attempt holding the same relay meets the first committed wording via the idempotent path.
    ctx._open_relays = {rid: dict(carried)}
    second = _send_user_message(ctx, "Different second wording.", reply_to_relay=rid)
    assert "already has its first answer" in second and "these words were not sent" in second
    assert ctx.event_queue.qsize() == 1 and not ctx._open_relays
    owed = {item["delivery_id"]: item for item in terminal_delivery.pending_deliveries(tmp_path)}
    assert owed[did]["text"] == "Switched to the smaller cohort."


@pytest.mark.parametrize("captured_in", ["accepted_reference", "terminal_corpus", "another_part"])
def test_continue_keeps_the_letter_words_a_first_turn_reply_captured(tmp_path, monkeypatch, healthy_main, captured_in):
    """A first turn that replies to a part of a peer letter is interrupted after its sender ended, and the card's
    history cannot be read at Continue. The words accepted with that Reply come back from the predecessor's
    ``reply_reference`` or its captured owner corpus, for that very part only, and never as the owner's words."""
    from types import SimpleNamespace

    from ouroboros import dialogue_store
    from ouroboros.chat_chain import row_address
    from ouroboros.chat_references import ingress_reply, stored_reply
    from ouroboros.delegated_owner_projection import CONTINUE_SPANS
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.peer_letter_reply import captured, source_header
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.review_evidence_sections import _accept_owner_directives
    from supervisor.continuation_admission import admit_continuation
    from tests._peer_letter_reply import _row, _selection

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    answer = "The cohort answer words."
    card = _row(tmp_path, state="done", reply="given", answer=answer, to="Sample Peer")
    letter = card["peer_letter_card"]["text"]
    accepted = ingress_reply(tmp_path, _selection(card, "letter"), web_chat_id=1)
    other_part = ingress_reply(tmp_path, _selection(card, "answer"), web_chat_id=1)
    owner_row = {"chat_id": 1, "direction": "in", "source": "web", "ts": "2026-12-21T10:12:00Z",
                 "text": "Use the smaller cohort.", "client_message_id": "reply-first-1", "attachments": [],
                 "reply_to": stored_reply(accepted)}
    dialogue_store.append(tmp_path, "chat", owner_row)
    ref = {**build_owner_message_ref(chat_id=1, client_message_id="reply-first-1", ts=owner_row["ts"],
                                     text=owner_row["text"]), "row_sha256": row_address(owner_row)["row_sha256"]}
    turn = {"origin_message_ref": ref, "origin_message_text": owner_row["text"],
            "reply_reference": other_part if captured_in == "another_part" else accepted}
    evidence = {}
    if captured_in != "accepted_reference":  # the corpus the running turn had captured before it was interrupted
        ctx = SimpleNamespace(task_id="pred-1", drive_root=tmp_path, task_metadata=turn, _owner_directives=[])
        _initialize_owner_directives(ctx, [{"role": "user", "content": owner_row["text"]}])
        evidence = {"review_evidence": {"task_inputs": {
            "owner_requirements_and_decisions": _accept_owner_directives(ctx, tmp_path, "pred-1")}}}
    if captured_in == "terminal_corpus":  # the corpus alone holds the capture
        turn = {key: value for key, value in turn.items() if key != "reply_reference"}
    _interrupted(tmp_path, chat_id=1, metadata=turn, origin_message_ref=ref, origin_message_text=owner_row["text"],
                 **evidence)
    monkeypatch.setattr("ouroboros.peer_letter_reply.resolve_row", lambda *_a, **_kw: (None, {}))

    admitted = admit_continuation("pred-1", action_nonce=NONCE)
    assert admitted["ok"] is True, admitted
    [succ] = [row for row in workers.PENDING if row["id"] == admitted["successor_task_id"]]
    [opening] = succ["metadata"]["owner_corpus"]
    assert opening["content"] == owner_row["text"]
    reply, text = opening["reply_to"], succ["text"]
    heading = source_header(reply)
    assert text.count(heading) == 1 and answer not in text
    spans = succ["metadata"][CONTINUE_SPANS]["spans"]
    assert owner_row["text"] in [text[start:end] for start, end, _event in spans]
    assert all(not start <= text.index(heading) < end for start, end, _event in spans)
    if captured_in == "another_part":  # another part's capture names another address
        assert captured(reply) is None and "source unavailable" in heading and "Exact literal" not in text
    else:
        from ouroboros.peer_letters import quoted_letter

        assert captured(reply)["words"] == letter and text.count(quoted_letter(letter)) == 1
        assert (reply["source_available"], reply["text"], reply["author"]) == (True, letter, "Ouroboros")
        assert "source unavailable" not in heading


def _web_opened_turn(tmp_path, monkeypatch, sent):
    """The metadata a web message leaves in the record of the first turn it opens, as that door and the dequeue write
    it: the sender's own selection (``reply_to``), the reference its acceptance captured, the saved row's identity."""
    from supervisor import message_bus
    from tests._web_chat import _web_bridge

    bridge, _echoes = _web_bridge(tmp_path, monkeypatch)
    bridge.handle_web_message("Use the smaller cohort.", client_message_id="reply-first-1", task_metadata=sent)
    packet = bridge._inbox.get_nowait()
    ref = message_bus.record_inbound_message(bridge, packet, chat_id=1, user_id=1, client_message_id="reply-first-1",
                                             text=packet["text"], ts="")
    return {**packet["task_metadata"], "origin_message_ref": ref, "origin_message_text": packet["text"],
            "origin_message_snapshot": packet["_origin_snapshot"]}


def _interrupted_turn(tmp_path, turn, *, twin=None):
    """That turn as its interruption left it; ``twin``: the metadata whose opening its captured owner corpus holds."""
    from types import SimpleNamespace

    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.review_evidence_sections import _accept_owner_directives

    evidence = {}
    if twin:
        ctx = SimpleNamespace(task_id="pred-1", drive_root=tmp_path, task_metadata=twin, _owner_directives=[])
        _initialize_owner_directives(ctx, [{"role": "user", "content": twin["origin_message_text"]}])
        evidence = {"review_evidence": {"task_inputs": {
            "owner_requirements_and_decisions": _accept_owner_directives(ctx, tmp_path, "pred-1")}}}
    _interrupted(tmp_path, chat_id=1, metadata=turn, origin_message_ref=turn["origin_message_ref"],
                 origin_message_text=turn["origin_message_text"], **evidence)


def _continue_unread(monkeypatch):
    """Continue while the saved owner row cannot be read. Nothing may read the letter's card in its place."""
    from supervisor.continuation_admission import admit_continuation

    with monkeypatch.context() as unread:
        unread.setattr("ouroboros.project_dialogue.resolve_owner_message_source", lambda *_a, **_kw: None)
        unread.setattr("ouroboros.peer_letter_reply.resolve_row",
                       lambda *_a, **_kw: pytest.fail("Continue read the letter's card instead"))
        return admit_continuation("pred-1", action_nonce=NONCE)


@pytest.mark.parametrize("record", ["own_selection", "given_empty_reply", "matching_twin", "twin_of_the_selected_part",
                                    "twin_beside_the_accepted_words", "twin_without_words"])
def test_continue_keeps_a_proven_letter_part_when_the_owner_row_cannot_be_read(
        tmp_path, monkeypatch, healthy_main, record):
    """An interrupted first turn answered a part of a peer letter, and at Continue its saved owner row cannot be read.
    The sender's own retained selection proves the words accepted with that Reply, a given empty reply included; else
    the opening's corpus twin must name that very part. A part whose words nobody kept stays named, as unavailable."""
    from ouroboros.chat_references import ingress_reply, stored_reply
    from ouroboros.delegated_owner_projection import CONTINUE_SPANS
    from ouroboros.peer_letter_reply import captured, same_selection, source_header
    from tests._peer_letter_reply import _row, _selection

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    part, answer = ("answer", "") if record == "given_empty_reply" else ("letter", "The cohort answer words.")
    card = _row(tmp_path, state="done", reply="given", answer=answer, to="Sample Peer")
    chosen = _selection(card, part)
    turn = _web_opened_turn(tmp_path, monkeypatch, chosen)
    accepted, twin = turn["reply_reference"], dict(turn)
    kept = captured(accepted)
    assert kept and same_selection(accepted, turn["reply_to"]), "the door leaves both in the record"
    if record == "matching_twin":  # the start record proves nothing: no selection, and its reference kept no words
        del turn["reply_to"]
        turn["reply_reference"] = stored_reply(accepted)
    elif record == "twin_of_the_selected_part":
        turn["reply_reference"] = ingress_reply(tmp_path, _selection(card, "answer"), web_chat_id=1)
    elif record == "twin_beside_the_accepted_words":  # the twin names the part, the accepted reference has its words
        del turn["reply_to"]
        twin["reply_reference"] = stored_reply(accepted)
    elif record == "twin_without_words":
        turn["reply_reference"] = twin["reply_reference"] = stored_reply(accepted)
        kept = None
    with monkeypatch.context() as unread:  # the running turn could not read the letter's card for its corpus either
        unread.setattr("ouroboros.peer_letter_reply.resolve_row", lambda *_a, **_kw: (None, {}))
        _interrupted_turn(tmp_path, turn, twin=twin if "twin" in record else None)

    admitted = _continue_unread(monkeypatch)
    assert admitted["ok"] is True, admitted
    [succ] = [row for row in workers.PENDING if row["id"] == admitted["successor_task_id"]]
    [opening] = succ["metadata"]["owner_corpus"]
    assert opening["content"] == "Use the smaller cohort."
    reply, text = opening["reply_to"], succ["text"]
    assert same_selection(reply, chosen["reply_to"]) and captured(reply) == kept
    if kept and kept["words"]:
        from ouroboros.peer_letters import quoted_letter

        assert text.count(quoted_letter(kept["words"])) == 1
    assert reply["source_available"] is bool(kept)
    heading = source_header(reply)
    assert text.count(heading) == 1 and ("source unavailable" in heading) is (kept is None)
    assert ("; empty reply" in heading) is (part == "answer")
    assert part == "answer" or answer not in text, "another part's words never stand in"
    spans = succ["metadata"][CONTINUE_SPANS]["spans"]
    assert opening["content"] in [text[start:end] for start, end, _event in spans]
    assert all(not start <= text.index(heading) < end for start, end, _event in spans)


@pytest.mark.parametrize("record", ["unnamed", "another_part", "another_part_and_its_twin",
                                    "unnamed_with_another_twin", "another_card", "words_not_kept"])
def test_continue_names_an_unproven_letter_part_instead_of_dropping_it(tmp_path, monkeypatch, healthy_main, record):
    """What the record keeps does not prove which letter part the interrupted turn's opening answered, and the saved
    owner row that names it cannot be read. Continue refuses with that owner-source gap before any write, so the same
    press admits the work, with the right words, once the row can be read again."""
    from ouroboros.chat_references import ingress_reply, stored_reply
    from ouroboros.peer_letter_reply import captured
    from ouroboros.task_results import load_task_result
    from supervisor.continuation_admission import admit_continuation
    from tests._peer_letter_reply import _row, _selection

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    facts = {"state": "done", "reply": "given", "answer": "The cohort answer words.", "to": "Sample Peer"}
    card = _row(tmp_path, **facts)
    turn = _web_opened_turn(tmp_path, monkeypatch, _selection(card, "letter"))
    another = ingress_reply(tmp_path, _selection(card, "answer"), web_chat_id=1)
    if record.startswith("unnamed"):
        del turn["reply_to"]
    elif record.startswith("another_part"):
        turn["reply_reference"] = another
    elif record == "another_card":
        later = _row(tmp_path, roles={"ts": "2026-12-21T10:11:13.001000+00:00"}, text="A later letter.", **facts)
        turn["reply_to"] = _selection(later, "letter")["reply_to"]
    else:
        turn["reply_reference"] = stored_reply(turn["reply_reference"])
    _interrupted_turn(tmp_path, turn, twin={**turn, "reply_reference": another} if "twin" in record else None)

    refused = _continue_unread(monkeypatch)
    assert refused == {"ok": False, "error": "owner_source_missing", "gaps": ["original_owner_reply_unverified"]}
    assert workers.PENDING == [] and not load_task_result(tmp_path, "pred-1").get("continued_by")

    admitted = admit_continuation("pred-1", action_nonce=NONCE)
    assert admitted["ok"] is True, admitted
    [succ] = [row for row in workers.PENDING if row["id"] == admitted["successor_task_id"]]
    [opening] = succ["metadata"]["owner_corpus"]
    assert captured(opening["reply_to"])["words"] == card["peer_letter_card"]["text"]


@pytest.mark.parametrize("replied", [False, True], ids=["no_reply", "ordinary_reply"])
def test_an_unreadable_owner_row_refuses_no_ordinary_message(tmp_path, monkeypatch, healthy_main, replied):
    """That refusal belongs to letter parts alone: an opening without a Reply, or with one to an ordinary message,
    is admitted as before."""
    from ouroboros import dialogue_store
    from ouroboros.chat_chain import format_address, row_address

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    said = {"chat_id": 1, "direction": "out", "ts": "2026-12-21T10:11:12Z", "text": "Two cohorts are ready."}
    dialogue_store.append(tmp_path, "chat", said)
    address = format_address(row_address(said))
    turn = _web_opened_turn(tmp_path, monkeypatch, {"reply_to": address} if replied else {})
    assert (turn.get("reply_reference") or {}).get("address", "") == (address if replied else "")
    _interrupted_turn(tmp_path, turn)

    admitted = _continue_unread(monkeypatch)
    assert admitted["ok"] is True, admitted
    [succ] = [row for row in workers.PENDING if row["id"] == admitted["successor_task_id"]]
    assert [row["content"] for row in succ["metadata"]["owner_corpus"]] == ["Use the smaller cohort."]


def test_a_busy_store_is_asked_once_and_does_not_cost_the_proven_letter_part(tmp_path, monkeypatch, healthy_main):
    """A store too busy to give the owner row counts as an unreadable row, never as an opening without its Reply, and
    the retained proof costs no second read of it."""
    from ouroboros.owner_continue import owner_sources
    from ouroboros.peer_letter_reply import captured
    from ouroboros.store import StoreBusy
    from ouroboros.task_results import load_task_result
    from tests._peer_letter_reply import _row, _selection

    asked = []

    def busy(_root, ref):
        asked.append(ref)
        raise StoreBusy("simulated: the dialogue store is busy", reason="contention")

    _install_queue(tmp_path, monkeypatch)
    turn = _web_opened_turn(tmp_path, monkeypatch, _selection(_row(tmp_path), "letter"))
    _interrupted_turn(tmp_path, turn)
    monkeypatch.setattr("ouroboros.project_dialogue.resolve_owner_message_source", busy)
    sources = owner_sources(tmp_path, load_task_result(tmp_path, "pred-1"), "pred-1")
    assert sources["gaps"] == [] and asked == [turn["origin_message_ref"]]
    assert captured(sources["original"]["reply_to"]) == captured(turn["reply_reference"])


@pytest.mark.parametrize("settled", [False, True], ids=["live_mailbox", "settled_unread_mailbox"])
def test_continue_does_not_reopen_acknowledged_handled_passive_teller_or_unverified_relays(tmp_path, monkeypatch, settled):
    """Only an unread, host-verified active ``work_reply`` re-enters ``open_relays`` on Continue; acknowledged,
    handled-fallback, passive-context, ordinary teller and unverified entries stay closed."""
    from ouroboros import dialogue_store
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.owner_mailbox import _mailbox_path, acknowledge_transcript_entry
    from ouroboros.owner_relay import ROUTED_BY_HEAD, owner_quote, write_relay
    from ouroboros.task_custody import settle_task_mailbox
    from ouroboros.task_results import write_task_result
    from ouroboros.utils import append_jsonl
    from supervisor.continuation_admission import admit_continuation

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)

    def _msg(cid, text):
        row = {"chat_id": 1, "direction": "in", "source": "web", "ts": "2026-11-24T10:00:00Z",
               "text": text, "client_message_id": cid, "attachments": []}
        dialogue_store.append(tmp_path, "chat", row)
        return row, format_address(row_address(row))

    acked_row, acked_addr = _msg("c-acked", "Already read and answered.")
    handled_row, handled_addr = _msg("c-handled", "Source room answered while paused.")
    passive_row, passive_addr = _msg("c-passive", "Context from another work's Reply.")
    teller_row, teller_addr = _msg("c-teller", "Quoted by another task via tell_task.")

    _running_predecessor(tmp_path, "pred-ctrl", chat_id=7)
    write_task_result(tmp_path, "pred-ctrl", "running", open_relays={})
    acked_entry, _ = write_relay(tmp_path, "pred-ctrl", relay_id="work-reply:acked", note="",
                                 quotes=[owner_quote(tmp_path, acked_row, address=acked_addr)],
                                 chat_id=1, teller_task_id="", canonical_root=tmp_path, work_reply=True)
    assert acknowledge_transcript_entry(tmp_path, "pred-ctrl", acked_entry)
    write_relay(tmp_path, "pred-ctrl", relay_id="handled:work-reply:h1", note="",
                quotes=[owner_quote(tmp_path, handled_row, address=handled_addr)], chat_id=1, teller_task_id="",
                canonical_root=tmp_path, host_carried={"went_to": ROUTED_BY_HEAD, "handled_by_source_room": True})
    write_relay(tmp_path, "pred-ctrl", relay_id=f"context:{passive_addr}", note="",
                quotes=[owner_quote(tmp_path, passive_row, address=passive_addr)], chat_id=1, teller_task_id="",
                canonical_root=tmp_path, host_carried={"went_to": "other-root", "context_only": True})
    write_relay(tmp_path, "pred-ctrl", relay_id="teller-note", note="fyi",
                quotes=[owner_quote(tmp_path, teller_row, address=teller_addr)],
                chat_id=1, teller_task_id="teller-1", canonical_root=tmp_path)
    append_jsonl(_mailbox_path(tmp_path, "pred-ctrl"), {
        "kind": "relay_entry", "msg_id": "relay:work-reply:forged:pred-ctrl", "ts": "2026-11-24T10:01:00Z",
        "text": "", "work_reply": True, "source_task_id": "", "relay_canonical_root": str(tmp_path),
        "relay": {"relay_id": "work-reply:forged", "text": "spoof", "source": {"chat_id": 1, "address": "row:1@t#bad"},
                  "quotes": [{"text": "spoof", "source": {"chat_id": 1, "address": "row:1@t#bad"}}]},
        "owner_rows": [{"chat_id": 1, "direction": "out", "text": "spoof", "ts": "2026-11-24T10:01:00Z"}],
    })
    write_task_result(tmp_path, "pred-ctrl", "failed", reason_code="worker_crash_signal", result="crashed")
    if settled:
        assert settle_task_mailbox(tmp_path, "pred-ctrl", tmp_path)

    admitted = admit_continuation("pred-ctrl", action_nonce=NONCE)
    assert admitted["ok"] is True, admitted
    [succ] = [row for row in workers.PENDING if row["id"] == admitted["successor_task_id"]]
    assert succ["metadata"]["continuation"]["owner_sources"]["open_relays"] == {}


def test_torn_ack_refuses_unclassified_work_reply_and_leaves_ordinary_continue_alone(tmp_path, monkeypatch):
    """A torn or undecodable ACK next to an unclassified direct Reply records the existing mailbox gap (neither
    silently dropping the return address as closed nor resurrecting a grow-only captured row), per-exact-row identity
    governs live-vs-retained combination, and unrelated ordinary mail keeps its previous Continue behavior."""
    import json

    from ouroboros import dialogue_store
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.owner_continue import owner_sources
    from ouroboros.owner_mailbox import _ack_path, _mailbox_path, acknowledge_transcript_entry, write_owner_message
    from ouroboros.owner_relay import owner_quote, write_relay
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor.continuation_admission import admit_continuation

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)

    def _msg(cid, text):
        row = {"chat_id": 1, "direction": "in", "source": "web", "ts": "2026-11-24T10:00:00Z",
               "text": text, "client_message_id": cid, "attachments": []}
        dialogue_store.append(tmp_path, "chat", row)
        return row, format_address(row_address(row)), f"work-reply:{row_address(row)['row_sha256']}"

    # 1. Unrelated ordinary mail with torn/undecodable ACK bytes: Continue never reads .acks and succeeds unchanged.
    _running_predecessor(tmp_path, "pred-ord", chat_id=7)
    write_owner_message(tmp_path, "Keep going with the ordinary follow-up.", "pred-ord", msg_id="ord-1")
    ack_ord = _ack_path(tmp_path, "pred-ord")
    ack_ord.parent.mkdir(parents=True, exist_ok=True)
    ack_ord.write_bytes(b'\xff{"type":"task_message_acknowledged","msg_id":"torn')
    write_task_result(tmp_path, "pred-ord", "failed", reason_code="worker_crash_signal", result="crashed")
    ord_ok = admit_continuation("pred-ord", action_nonce=NONCE)
    assert ord_ok["ok"] is True, ord_ok
    [ord_succ] = [row for row in workers.PENDING if row["id"] == ord_ok["successor_task_id"]]
    assert [r["content"] for r in ord_succ["metadata"]["continuation"]["owner_sources"]["later"]] == [
        "Keep going with the ordinary follow-up."]
    assert ord_succ["metadata"]["continuation"]["owner_sources"]["open_relays"] == {}

    # 2. Direct Reply (live-only, no captured unread_mailbox) + torn ACK: cannot be treated as definitively closed.
    row1, addr1, rid1 = _msg("torn-live-1", "Check the live return.")
    _running_predecessor(tmp_path, "pred-torn-live", chat_id=7)
    write_task_result(tmp_path, "pred-torn-live", "failed", reason_code="worker_crash_signal", open_relays={})
    write_relay(tmp_path, "pred-torn-live", relay_id=rid1, note="",
                quotes=[owner_quote(tmp_path, row1, address=addr1)], chat_id=1, teller_task_id="",
                canonical_root=tmp_path, work_reply=True)
    _ack_path(tmp_path, "pred-torn-live").write_text('{"msg_id":"relay:work-reply:torn', encoding="utf-8")
    live_src = owner_sources(tmp_path, load_task_result(tmp_path, "pred-torn-live"), "pred-torn-live")
    assert live_src["gaps"] == ["owner_mailbox_unreadable"] and live_src["open_relays"] == {}
    live_refused = admit_continuation("pred-torn-live", action_nonce=NONCE)
    assert live_refused == {"ok": False, "error": "owner_source_missing", "gaps": ["owner_mailbox_unreadable"]}

    # 3. Direct Reply in BOTH grow-only unread_mailbox and live mailbox + undecodable ACK: cannot resurrect captured row.
    row2, addr2, rid2 = _msg("torn-cap-1", "Check the captured return.")
    _running_predecessor(tmp_path, "pred-torn-cap", chat_id=7)
    write_task_result(tmp_path, "pred-torn-cap", "running", open_relays={})
    write_relay(tmp_path, "pred-torn-cap", relay_id=rid2, note="",
                quotes=[owner_quote(tmp_path, row2, address=addr2)], chat_id=1, teller_task_id="",
                canonical_root=tmp_path, work_reply=True)
    write_task_result(tmp_path, "pred-torn-cap", "failed", reason_code="worker_crash_signal", result="crashed")
    assert load_task_result(tmp_path, "pred-torn-cap")["unread_mailbox"]["read_complete"] is True
    _ack_path(tmp_path, "pred-torn-cap").write_bytes(b'\xff{"msg_id":"torn')
    cap_src = owner_sources(tmp_path, load_task_result(tmp_path, "pred-torn-cap"), "pred-torn-cap")
    assert cap_src["gaps"] == ["owner_mailbox_unreadable"] and cap_src["open_relays"] == {}
    cap_refused = admit_continuation("pred-torn-cap", action_nonce=NONCE)
    assert cap_refused == {"ok": False, "error": "owner_source_missing", "gaps": ["owner_mailbox_unreadable"]}

    # 4. Per-exact-row identity: an intact live ACK closes exact row A even when grow-only unread_mailbox kept it,
    #    without suppressing a distinct retained exact row B that reused the same msg_id.
    row_a, addr_a, rid_a = _msg("exact-a", "Already read row A.")
    row_b, addr_b, rid_b = _msg("exact-b", "Still unread row B.")
    _running_predecessor(tmp_path, "pred-exact", chat_id=7)
    write_task_result(tmp_path, "pred-exact", "running", open_relays={})
    entry_a, _ = write_relay(tmp_path, "pred-exact", relay_id=rid_a, note="",
                             quotes=[owner_quote(tmp_path, row_a, address=addr_a)], chat_id=1, teller_task_id="",
                             canonical_root=tmp_path, work_reply=True)
    quote_b = owner_quote(tmp_path, row_b, address=addr_b)
    entry_b = {**entry_a, "ts": "2026-11-24T10:05:00Z", "owner_rows": [quote_b["owner_row"]],
               "relay": {**{k: v for k, v in quote_b.items() if k != "owner_row"},
                         "relay_id": rid_b, "quotes": [{k: v for k, v in quote_b.items() if k != "owner_row"}]}}
    entry_a_line = _mailbox_path(tmp_path, "pred-exact").read_text(encoding="utf-8").strip()
    write_task_result(tmp_path, "pred-exact", "failed", reason_code="worker_crash_signal",
                      unread_mailbox={"schema": 1, "total": 2, "read_complete": True,
                                      "captured_at": "2026-11-24T10:06:00Z",
                                      "rows": [entry_a_line, json.dumps(entry_b, ensure_ascii=False)]})
    assert acknowledge_transcript_entry(tmp_path, "pred-exact", entry_a)
    exact_ok = admit_continuation("pred-exact", action_nonce=NONCE)
    assert exact_ok["ok"] is True, exact_ok
    [exact_succ] = [row for row in workers.PENDING if row["id"] == exact_ok["successor_task_id"]]
    assert list(exact_succ["metadata"]["continuation"]["owner_sources"]["open_relays"]) == [rid_b]
