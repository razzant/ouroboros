"""Canonical accepted quiz effects recover automatically with bounded durable retries."""
import asyncio
import base64
import json
import queue as queue_module
import threading

import pytest
from tests._dialogue import chat_rows

from ouroboros.gateway.task_decision import recover_question_deliveries
from ouroboros.owner_quiz import (
    _mutate_projection, late_answer_model_text, late_answer_ref, quiz_states,
    record_closed,
)
from ouroboros.task_results import load_task_result, write_task_result
from supervisor import message_bus, queue
from tests.test_quiz_history_evidence import runtime as runtime, _ask, _answer, _facts


def block(runtime, qid="q"):
    return quiz_states(runtime.root, runtime.task["id"])[qid]


def due(runtime, qid="q"):
    def advance(quizzes):
        quizzes[qid]["delivery"]["next_retry_at"] = ""
        return True
    _mutate_projection(runtime.root, runtime.task["id"], advance)


def recover(runtime):
    return asyncio.run(recover_question_deliveries(runtime.root))


def prepare(runtime):
    write_task_result(runtime.root, runtime.task["id"], "running", chat_id=1)
    _ask(runtime, "q")


@pytest.mark.parametrize("reason, door, received, ended, release", [
    ("saved_work_hold", "app_stop", True, True, "resume"),
    ("saved_work_hold", "panic", True, True, "owner"),
    ("saved_work_hold", "app_stop", False, False, "resume"),
    ("saved_work_hold", "panic", False, False, "owner"),
    ("panic_hold", "panic", True, False, "owner"),
    ("owner_restart_hold", "owner_restart", True, False, "resume"),
])
def test_hold_projects_only_a_confirmed_saved_work_return(tmp_path, monkeypatch, reason, door, received, ended, release):
    from ouroboros import owner_quiz, owner_wait_store
    from ouroboros.work_stop import stop_record
    from supervisor.events_budget import project_hold_result

    monkeypatch.setattr(owner_wait_store, "_pending", {})
    monkeypatch.setattr(owner_quiz, "_DELIVERED", {})
    write_task_result(tmp_path, "task", "running")
    owner_quiz.record_asked(tmp_path, "task", quiz_id="q", question="Proceed?", options=[], wait_for_answer=True)
    wait = {"wait_id": "park", "quiz_id": "q", "task_attempt": 1, "state": "waiting", "reason": "owner"}
    owner_wait_store.set_owner_wait(tmp_path, "task", wait)
    grant = owner_wait_store.set_owner_wait(tmp_path, "task", {
        **wait, "state": "resumed", "resume_grant_id": "token", "resume_reason": "timeout"})
    if received:
        owner_wait_store.announce_wait_ended(tmp_path, "task", "q", 1, ended_at=grant["wait_ended_at"],
                                             receipt=owner_quiz.quiz_grant(wait, "token"))
    waiting = quiz_states(tmp_path, "task", strict=True)["q"]
    assert waiting["wait_for_answer"] and "wait_ended_at" not in waiting

    # Read the hold's own write before an answer or the deferred announcement can settle the card.
    hold = stop_record(reason, held_at="2026-12-01T00:00:00Z", binding={"door": door})
    assert project_hold_result(tmp_path, "task", hold) is None
    row = load_task_result(tmp_path, "task")
    assert row["resource_limit"]["release"] == release
    card = row["owner_quiz"]["q"]
    assert card["state"] == "open"
    if ended:
        assert "wait_for_answer" not in card and card["wait_ended_at"] == grant["wait_ended_at"]
    else:
        assert card == waiting


@pytest.mark.parametrize("proof", ["received", "restarted", "provisional", "changed", "paused", "control", "earlier_answer"])
def test_held_answer_uses_the_frozen_worker_receipt_before_resume(runtime, monkeypatch, proof):
    from ouroboros import owner_mailbox, owner_quiz, owner_wait, owner_wait_store, working_checkpoint
    from supervisor.restart_retention import recover_saved_running
    from tests._budget_pause_exact_helpers import _loop_ctx

    root, task_id = runtime.root, runtime.task["id"]
    monkeypatch.setattr(owner_wait_store, "_pending", {})
    monkeypatch.setattr(owner_quiz, "_DELIVERED", {})
    ctx, limit = _loop_ctx(root, task_id)
    owner_quiz.record_asked(root, task_id, quiz_id="q", question="Proceed?", options=["Yes", "No"],
                            assumption="Keep the draft", wait_for_answer=True, chat_id=1)
    assert runtime.bridge.send_quiz(1, "q", "Proceed?", [{"label": "Yes"}, {"label": "No"}],
                                    wait_for_answer=True, task_id=task_id)[0]
    owner_quiz.request_quiz_wait(ctx, "q")
    working_checkpoint.save_round(limit, "post_batch")
    wait = owner_wait.checkpoint_owner_wait(ctx, limit.messages, {}, {}, 4, [], set())
    owner_wait.set_owner_wait(root, task_id, {**wait, "state": "waiting"})
    grant = owner_wait.set_owner_wait(root, task_id, lambda row: {
        **row, "state": "resumed", "resume_grant_id": "token", "resume_reason": "timeout"})
    if proof != "provisional":
        owner_wait_store.confirm_question_return(ctx, wait, "control:owner_pause" if proof == "paused" else "timeout",
                                                 "token", (queue_module.Queue(), {}))
        assert working_checkpoint.save_round(limit, "ready")
    if proof == "changed":
        owner_wait.set_owner_wait(root, task_id, {**grant, "source_ref": {"sha256": "changed"}})
    if proof == "control":
        owner_wait.set_owner_wait(root, task_id, {**grant, "resume_reason": "control:finalize_now"})
    if proof == "earlier_answer":
        assert _answer(runtime, "q", request_id="winner")[0] == 200

    def recover_asker():
        return recover_saved_running([{"task": runtime.task, "attempt": 1}], root, transaction={}, cause="app_stop")

    if proof == "received":
        from contextlib import closing

        from ouroboros.store import acquisition_budget
        from tests._store_journal_shared import write_hold

        # Neither the hold nor the deferred card write can reach the readable store.
        with closing(write_hold(root / "state/current.sqlite")), acquisition_budget(0):
            [held] = recover_asker()
            owner_wait_store.retry_wait_writes()
        assert block(runtime)["wait_for_answer"] and owner_wait_store._pending
    else:
        [held] = recover_asker()
    queue.RUNNING.clear()
    queue.PENDING.append(held)
    assert held["_budget_pause_hold"] and held["_attempt"] == 2
    if proof in ("restarted", "provisional"):
        # A second crash before the first retry leaves just the held successor.
        assert block(runtime).get("wait_ended_at") == (grant["wait_ended_at"] if proof == "restarted" else None)
        assert queue.publish_queue_snapshot(reason="main_loop")
        queue.PENDING.clear()
        owner_wait_store._pending.clear()
        owner_quiz._DELIVERED.clear()
        assert queue.restore_pending_from_snapshot() == 1
        [restored] = queue.PENDING
        assert restored["_working_recovery"] == held["_working_recovery"]
        assert restored["_budget_pause_hold"] == held["_budget_pause_hold"]
        held = restored
    # The click fixes the answer's snapshot while the work still awaits Resume.
    assert _answer(runtime, "q", request_id="winner")[0] == 200
    [entry] = owner_mailbox.drain_owner_entries(root, task_id, set())
    winner = entry["quiz_delivery"]["answer_snapshot"]
    received = proof in ("received", "restarted")
    assert ("Keep the draft" in entry["text"]) == received
    assert winner.get("wait_ended_at") == (grant["wait_ended_at"] if received else None)
    owner_wait_store.retry_wait_writes()
    assert block(runtime).get("wait_ended_at") == winner.get("wait_ended_at")
    assert queue.PENDING == [held] and held["_budget_pause_hold"]


def test_a_confirmed_return_survives_a_failed_hold_and_a_second_interruption(runtime, monkeypatch):
    """#7087: the ``received`` and ``restarted`` paths combined. A hold write that fails while the queue still
    retains the saved successor, then a process loss before the next retry, must not erase the confirmed return:
    the late answer keeps ``wait_ended_at`` and the assumption, the hold survives, and recovery released nothing."""
    from contextlib import closing

    from ouroboros import owner_mailbox, owner_quiz, owner_wait, owner_wait_store, working_checkpoint
    from ouroboros.store import acquisition_budget
    from supervisor.restart_retention import recover_saved_running
    from tests._budget_pause_exact_helpers import _loop_ctx
    from tests._store_journal_shared import write_hold

    root, task_id = runtime.root, runtime.task["id"]
    monkeypatch.setattr(owner_wait_store, "_pending", {})
    monkeypatch.setattr(owner_quiz, "_DELIVERED", {})
    ctx, limit = _loop_ctx(root, task_id)
    owner_quiz.record_asked(root, task_id, quiz_id="q", question="Proceed?", options=["Yes", "No"],
                            assumption="Keep the draft", wait_for_answer=True, chat_id=1)
    assert runtime.bridge.send_quiz(1, "q", "Proceed?", [{"label": "Yes"}, {"label": "No"}],
                                    wait_for_answer=True, task_id=task_id)[0]
    owner_quiz.request_quiz_wait(ctx, "q")
    working_checkpoint.save_round(limit, "post_batch")
    wait = owner_wait.checkpoint_owner_wait(ctx, limit.messages, {}, {}, 4, [], set())
    owner_wait.set_owner_wait(root, task_id, {**wait, "state": "waiting"})
    grant = owner_wait.set_owner_wait(root, task_id, lambda row: {
        **row, "state": "resumed", "resume_grant_id": "token", "resume_reason": "timeout"})
    owner_wait_store.confirm_question_return(ctx, wait, "timeout", "token", (queue_module.Queue(), {}))
    assert working_checkpoint.save_round(limit, "ready")

    def recover_asker():
        return recover_saved_running([{"task": runtime.task, "attempt": 1}], root, transaction={}, cause="app_stop")

    # The first interruption: neither the hold nor the deferred card write can reach the readable store.
    with closing(write_hold(root / "state/current.sqlite")), acquisition_budget(0):
        [held] = recover_asker()
        owner_wait_store.retry_wait_writes()
    assert block(runtime)["wait_for_answer"] and owner_wait_store._pending
    assert block(runtime).get("wait_ended_at") is None  # the failed hold ended nothing

    # The second interruption: the writer is released, the snapshot keeps the held successor, and the process
    # is lost before the next retry.
    queue.RUNNING.clear()
    queue.PENDING.append(held)
    assert held["_budget_pause_hold"] and held["_attempt"] == 2
    assert queue.publish_queue_snapshot(reason="main_loop")
    queue.PENDING.clear()
    owner_wait_store._pending.clear()
    owner_quiz._DELIVERED.clear()
    assert queue.restore_pending_from_snapshot() == 1
    [restored] = queue.PENDING
    assert restored["_working_recovery"] == held["_working_recovery"]
    assert restored["_budget_pause_hold"] == held["_budget_pause_hold"]
    held = restored

    # The click fixes the answer's snapshot while the work still awaits Resume.
    assert _answer(runtime, "q", request_id="winner")[0] == 200
    [entry] = owner_mailbox.drain_owner_entries(root, task_id, set())
    winner = entry["quiz_delivery"]["answer_snapshot"]
    assert "Keep the draft" in entry["text"]
    assert winner.get("wait_ended_at") == grant["wait_ended_at"]
    owner_wait_store.retry_wait_writes()
    assert block(runtime).get("wait_ended_at") == winner.get("wait_ended_at")
    assert queue.PENDING == [held] and held["_budget_pause_hold"]


def test_history_failure_recovers_without_client_retry_or_history_scan(runtime, monkeypatch):
    from ouroboros.memory import Memory
    from ouroboros.owner_mailbox import drain_owner_entries, acknowledge_transcript_entry

    prepare(runtime)
    real_log = message_bus.log_chat
    def unavailable(*args, **kwargs):
        if kwargs.get("record_type") == "quiz_answer":
            raise OSError("evidence unavailable")
        return real_log(*args, **kwargs)
    monkeypatch.setattr(message_bus, "log_chat", unavailable)
    status, reply = _answer(runtime, "q", request_id="stable-owner-request", index=1, comment=" exact choice ")
    assert status == 503 and reply["state"] == "answered"
    assert reply["question_delivery"] == {
        "kind": "answer", "state": "owed", "reason_code": "quiz_history_write_failed"}
    original = block(runtime)
    assert original["delivery"]["attempts"] == 1 and not original.get("discharged_at")
    assert recover(runtime) == {"attempted": 0, "delivered": 0, "pending": 0}
    assert block(runtime)["delivery"] == original["delivery"]
    monkeypatch.setattr(message_bus, "log_chat", real_log)
    monkeypatch.setattr(Memory, "read_chat_generations", lambda *a, **kw: pytest.fail("maintenance scanned chat generations"))
    due(runtime)
    assert recover(runtime) == {"attempted": 1, "delivered": 0, "pending": 1}
    repaired = block(runtime)
    assert not repaired.get("discharged_at") and repaired["delivery"]["attempts"] == 2
    assert repaired["request_id"] == original["request_id"] == "stable-owner-request"
    assert repaired["answered_at"] == original["answered_at"]
    assert repaired["answered_index"] == 1 and repaired["comment"] == " exact choice "
    [entry] = drain_owner_entries(runtime.root, runtime.task["id"], set())
    assert entry["kind"] == "quiz_answer" and "option 2 («Second», your text) and wrote:  exact choice " in entry["text"]
    assert acknowledge_transcript_entry(runtime.root, runtime.task["id"], entry)
    assert block(runtime)["delivery"]["state"] == "delivered"
    assert recover(runtime)["attempted"] == 0


def test_live_answer_mailbox_failure_then_terminal_recovers_through_accepted_ingress(runtime, monkeypatch):
    from ouroboros import owner_mailbox

    prepare(runtime)
    real_write = owner_mailbox.write_owner_message
    monkeypatch.setattr(owner_mailbox, "write_owner_message", lambda *a, **kw: False)
    status, reply = _answer(runtime, "q", request_id="owner-live", index=None, comment="My exact alternative")
    assert status == 503 and reply["question_delivery"]["reason_code"] == "mailbox_write_failed"
    original = block(runtime)
    assert original["delivery"]["history_at"] and not original.get("answered_after_terminal")
    original_history = chat_rows(runtime.root)
    monkeypatch.setattr(queue, "RUNNING", {})
    write_task_result(runtime.root, runtime.task["id"], "completed", result="finished before delivery")
    monkeypatch.setattr(owner_mailbox, "write_owner_message", real_write)
    due(runtime)
    assert recover(runtime) == {"attempted": 1, "delivered": 1, "pending": 0}
    repaired = block(runtime)
    assert repaired["delivery_after_terminal"] is True and not repaired.get("answered_after_terminal")
    assert repaired["answered_at"] == original["answered_at"]
    assert repaired["delivery"]["attempts"] == 2
    rows = chat_rows(runtime.root)
    assert len([row for row in rows if row.get("type") == "quiz_answer"]) == 1
    [accepted] = [row for row in rows if row.get("client_message_id") == "quiz_late_answer:task-quiz:q"]
    ref = late_answer_ref(accepted["late_answer"])
    assert ref["answer_snapshot"]["quiz"]["comment"] == "My exact alternative"
    assert ref["answer_snapshot"]["quiz"]["request_id"] == "owner-live"
    queued = runtime.bridge._inbox.get_nowait()
    assert queued["task_metadata"]["late_answer"] == ref
    # Canonical hot-set GC cannot remove the accepted message's frame authority.
    def remove(quizzes):
        del quizzes["q"]
        return True
    _mutate_projection(runtime.root, runtime.task["id"], remove)
    frame = late_answer_model_text(runtime.root, ref, accepted["text"])
    assert "Question was: Choose for q?" in frame
    assert "My exact alternative" in frame and "without choosing an offered option" in frame
    assert "could not be read" not in frame
    assert "answer_snapshot" not in late_answer_ref({**ref, "quiz_id": "other"})
    assert chat_rows(runtime.root)[:len(original_history)] == original_history


@pytest.mark.parametrize("mail_time,releases", [(None, False), ("08:01:00", False), ("08:00:00", False), ("07:59:00", True), ("unknown", False)],
                         ids=["physical-row", "mailbox-only", "tied", "fresh-approval", "unknown"])
def test_owner_withdrawal_stays_later_than_delayed_live_answer(runtime, monkeypatch, mail_time, releases):
    from types import SimpleNamespace

    from ouroboros import loop_round_limits, owner_mailbox, owner_quiz
    from ouroboros.answer_facts import ANSWER_ACCEPTED_AT
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_mailbox import write_owner_message
    from ouroboros.owner_relay import owner_row_source
    from ouroboros.review_evidence_sections import _accept_owner_directives
    from ouroboros.safety_records import owner_card

    prepare(runtime)
    root, task_id, accepted = runtime.root, runtime.task["id"], "2005-01-01T08:00:00Z"
    real_log = message_bus.log_chat

    def missing_answer_row(*args, **kwargs):
        if kwargs.get("record_type") == "quiz_answer":
            raise OSError("not published yet")
        return real_log(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(owner_quiz, "utc_now_iso", lambda: accepted)
        m.setattr(message_bus, "log_chat", missing_answer_row)
        status, reply = _answer(runtime, "q", request_id="delayed-card", index=1)
    assert status == 503 and reply["state"] == "answered"
    when = "08:01:00" if mail_time in (None, "unknown") else mail_time
    correction = real_log("in", 1, 1, "Don't do it", ts=f"2005-01-01T{when}Z", client_message_id="change-of-mind")
    ref, _ = owner_row_source(correction)
    with monkeypatch.context() as m:
        if mail_time is not None:
            # Receipt can be delayed past the approval. It must not stand in for the original acceptance.
            m.setattr(owner_mailbox, "utc_now_iso", lambda: "2005-01-01T08:02:00Z")
        assert write_owner_message(root, correction["text"], task_id, msg_id="later-withdrawal",
                                   client_message_id="change-of-mind", origin_message_ref=None if mail_time == "unknown" else ref)
    due(runtime)
    assert recover(runtime)["attempted"] == 1
    ctx = SimpleNamespace(task_id=task_id, drive_root=root, budget_drive_root=str(root), task_metadata={}, _owner_directives=[])
    real_stamp = loop_round_limits._stamp_row
    with monkeypatch.context() as m:
        if mail_time is not None:
            m.setattr(loop_round_limits, "_stamp_row", lambda owner, row:
                      None if row.get("msg_id") == "later-withdrawal" else real_stamp(owner, row))
        _drain_incoming_messages([], queue_module.Queue(), root, task_id, None, set(), owner_ctx=ctx)
    word, answer = ctx._owner_directives
    assert word["content"] == correction["text"]
    assert word.get("ts") == (None if mail_time == "unknown" else correction["ts"])
    if mail_time == "unknown":
        assert word["received"] == "2005-01-01T08:02:00Z"
    # The live answer history is dated at acceptance even when it was written and delivered later.
    assert answer[ANSWER_ACCEPTED_AT] == accepted == answer["ts"]
    [captured] = [row for row in _accept_owner_directives(ctx, root, task_id) if row.get("quiz_id") == "q"]
    assert captured[ANSWER_ACCEPTED_AT] == accepted
    found, stale = owner_card(ctx, lambda: ("Choose for q?", [], True, []), with_stale=True)
    assert bool(found) is releases and stale is not releases


def test_a_file_alone_answer_whose_first_letter_failed_recovers_with_its_staged_copy(runtime, monkeypatch):
    """The asker's first mailbox write failed: recovery replays the recorded winner (no words, its one file) and the
    letter it writes names a copy that exists in the reader's store."""
    from ouroboros import chat_uploads, owner_mailbox
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.gateway.task_decision import answer_decision

    prepare(runtime)
    ref = chat_uploads.store_upload(b"\x89PNG\r\n\x1a\nshot", "shot.png", data_dir=runtime.root)[1]
    real_write = owner_mailbox.write_owner_message
    monkeypatch.setattr(owner_mailbox, "write_owner_message", lambda *a, **kw: False)
    status, reply = asyncio.run(answer_decision(runtime.root, {
        "request_id": "tg:9:m:42:7", "decision_id": f"quiz:{runtime.task['id']}:q"}, attachments=[ref]))
    assert status == 503 and reply["question_delivery"]["reason_code"] == "mailbox_write_failed"
    monkeypatch.setattr(owner_mailbox, "write_owner_message", real_write)
    due(runtime)

    assert recover(runtime)["attempted"] == 1

    [entry] = [e for e in owner_mailbox.drain_owner_entries(runtime.root, runtime.task["id"], set())
               if e.get("kind") == "quiz_answer"]
    assert "with an attachment and no words" in entry["text"] and "Verbatim:" not in entry["text"]
    [staged] = [row for row in entry["attachment_manifest"] if row.get("status") == "staged"]
    assert (task_artifact_dir_path(runtime.root, runtime.task["id"]) / staged["relpath"]).read_bytes() == b"\x89PNG\r\n\x1a\nshot"
    assert block(runtime)["attachments"] == [ref], "the recorded winner is unchanged by its replay"


def test_legacy_late_answer_keeps_owner_words_when_card_storage_is_unavailable(tmp_path, monkeypatch):
    from ouroboros import owner_quiz

    def unavailable(*args, **kwargs):
        raise OSError("fixture card storage unavailable")

    monkeypatch.setattr(owner_quiz, "quiz_states", unavailable)
    frame = late_answer_model_text(tmp_path, {"task_id": "ended", "quiz_id": "old-question"},
                                   "Keep my exact decision: research only.")
    assert "Keep my exact decision: research only." in frame
    assert "could not be read" in frame


def test_closed_history_failure_recovers_without_owner_answer(runtime, monkeypatch):
    from ouroboros.owner_mailbox import drain_owner_entries

    prepare(runtime)
    record_closed(runtime.root, runtime.task["id"], quiz_id="q", reason="The proposed action was withdrawn", actor_task_id=runtime.task["id"])
    real_log = message_bus.log_chat
    monkeypatch.setattr(message_bus, "log_chat", lambda *a, **kw: (_ for _ in ()).throw(OSError("unavailable")))
    assert recover(runtime) == {"attempted": 1, "delivered": 0, "pending": 1}
    first = block(runtime)
    assert first["delivery"]["state"] == "owed"
    assert recover(runtime)["attempted"] == 0
    monkeypatch.setattr(message_bus, "log_chat", real_log)
    due(runtime)
    assert recover(runtime) == {"attempted": 1, "delivered": 1, "pending": 0}
    settled = block(runtime)
    assert settled["state"] == "closed" and settled["discharged_at"]
    assert "answered_at" not in settled and "answered_index" not in settled
    assert drain_owner_entries(runtime.root, runtime.task["id"], set()) == []
    rows = chat_rows(runtime.root)
    assert not [row for row in rows if row.get("type") == "quiz_answer"]
    [closed] = [row for row in rows if row.get("type") == "quiz_closed"]
    assert closed["text"] == settled["closed_reason"]
    assert runtime.frames[-1]["question_delivery"] == {"kind": "closure", "state": "delivered"}


def forget_witness(runtime):
    """A question an import could not address (ambiguous or unstable history)."""
    def forget(quizzes):
        quizzes["q"].pop("publication_chat_id")
        quizzes["q"].pop("publication_evidence")
        return True
    _mutate_projection(runtime.root, runtime.task["id"], forget)


def test_legacy_unknown_publication_stays_typed_debt_until_an_import_binds_it(runtime, monkeypatch):
    from ouroboros.owner_quiz import record_publication

    prepare(runtime)
    forget_witness(runtime)
    monkeypatch.setattr(queue, "RUNNING", {})
    status, reply = _answer(runtime, "q", request_id="old-route", index=0)
    assert status == 200 and not reply["forwarded"]
    assert reply["question_delivery"]["reason_code"] == "publication_address_unknown"
    due(runtime)  # no retry can bind an address: the debt stays current without attempts
    assert recover(runtime)["attempted"] == 0
    debt = block(runtime)["delivery"]
    assert debt["attempts"] == 1 and debt["reason_code"] == "publication_address_unknown"
    assert runtime.bridge._inbox.empty()
    record_publication(runtime.root, runtime.task["id"], "q", 1, evidence="history")
    due(runtime)
    assert recover(runtime) == {"attempted": 1, "delivered": 1, "pending": 0}
    assert runtime.bridge._inbox.get_nowait()["client_message_id"] == "quiz_late_answer:task-quiz:q"
    assert block(runtime)["discharged_at"] and block(runtime)["delivery"]["attempts"] == 2


def migrated_without_address(runtime):
    """An older body's ask (no delivery record, no publication address) whose card history names
    two chats: the one-time import keeps it a typed ``question:`` unknown, never a guessed chat."""
    from ouroboros.obligations import members
    from ouroboros.startup_migrations import migrate_question_publications
    from ouroboros import dialogue_store as ds

    def legacy(quizzes):
        for key in ("publication_chat_id", "publication_evidence", "publication_bound_at", "published_at", "delivery"):
            quizzes["q"].pop(key, None)
        return True
    _mutate_projection(runtime.root, runtime.task["id"], legacy)
    # Two imported publication witnesses disagree on the address.
    ds.append(runtime.root, "chat", {"direction": "out", "type": "quiz", "task_id": runtime.task["id"],
                                                    "chat_id": 2, "quiz": {"quiz_id": "q"}})
    assert migrate_question_publications(runtime.root) == {"bound": 0, "unknown": 1}
    assert members(runtime.root, "unknowns")["question:task-quiz:q"]["reason"] == "publication_address_ambiguous"


@pytest.mark.parametrize("author", ["running"])
def test_live_author_receives_an_answer_whose_card_address_is_unknown_once(runtime, monkeypatch, author):
    """A task alive across the upgrade asked under the older body; its migration found no
    unique publication witness. Its mailbox needs no chat address: the winning answer reaches
    the author once, and only the transcript row waits, typed, for an address."""
    from ouroboros.obligations import members
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.owner_quiz import quiz_delivery_due, record_publication

    prepare(runtime)
    migrated_without_address(runtime)
    if author == "paused_pending":
        monkeypatch.setattr(queue, "RUNNING", {})
        monkeypatch.setattr(queue, "PENDING", [dict(runtime.task)])
    status, reply = _answer(runtime, "q", request_id="live-owner", index=1, comment=" exact words ")
    assert status == 200 and reply["state"] == "answered" and reply["duplicate"] is False
    assert reply["question_delivery"] == {
        "kind": "answer", "state": "owed", "reason_code": "publication_address_unknown"}
    def mailbox():
        return [entry for entry in drain_owner_entries(runtime.root, runtime.task["id"], set())
                if entry["msg_id"] == "quiz_answer:task-quiz:q"]
    [entry] = mailbox()
    assert entry["kind"] == "quiz_answer" and "option 2 («Second», your text) and wrote:  exact words " in entry["text"]
    debt = block(runtime)["delivery"]
    assert debt["mailbox_at"] and not debt.get("history_at") and not block(runtime).get("discharged_at")
    due(runtime)
    assert not quiz_delivery_due(block(runtime)) and recover(runtime)["attempted"] == 0
    assert runtime.task["id"] in members(runtime.root, "owner_questions")
    retried = _answer(runtime, "q", request_id="live-owner", index=1, comment=" exact words ")
    assert retried[0] == 200 and retried[1]["duplicate"] is True
    loser = _answer(runtime, "q", request_id="competing", index=0)
    assert loser[0] == 409 and loser[1]["answered_index"] == 1
    assert len(mailbox()) == 1 and block(runtime)["answered_index"] == 1
    from ouroboros.owner_mailbox import acknowledge_transcript_entry
    assert acknowledge_transcript_entry(runtime.root, runtime.task["id"], entry)
    # The author settles; an explicit import later binds the address from exact history: the
    # row is written once, and the answer the author already holds never becomes an owner turn.
    monkeypatch.setattr(queue, "RUNNING", {})
    monkeypatch.setattr(queue, "PENDING", [])
    write_task_result(runtime.root, runtime.task["id"], "completed", result="finished")
    record_publication(runtime.root, runtime.task["id"], "q", 1, evidence="history")
    due(runtime)
    assert recover(runtime) == {"attempted": 1, "delivered": 1, "pending": 0}
    settled = block(runtime)
    assert settled["discharged_at"] and not settled.get("delivery_after_terminal")
    rows = chat_rows(runtime.root)
    [row] = [row for row in rows if row.get("type") == "quiz_answer"]
    assert row["chat_id"] == 1 and row["quiz"]["comment"] == " exact words "
    assert not [row for row in rows if row.get("client_message_id") == "quiz_late_answer:task-quiz:q"]
    assert runtime.bridge._inbox.empty() and mailbox() == []  # saved ACK excludes read mail


def test_owner_closure_reaches_a_live_author_while_its_row_waits_for_an_address(runtime):
    from ouroboros.gateway.task_decision import answer_decision
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.owner_quiz import record_publication

    prepare(runtime)
    migrated_without_address(runtime)
    status, reply = asyncio.run(answer_decision(runtime.root, {
        "request_id": "close-1", "decision_id": "quiz:task-quiz:q", "action": "close", "reason": "Withdrawn"}))
    assert status == 200 and reply["state"] == "closed"
    assert reply["question_delivery"] == {
        "kind": "closure", "state": "owed", "reason_code": "publication_address_unknown"}
    [entry] = drain_owner_entries(runtime.root, runtime.task["id"], set())
    assert entry["kind"] == "quiz_closed" and "no approval was given" in entry["text"]
    due(runtime)
    assert recover(runtime)["attempted"] == 0 and block(runtime)["delivery"]["mailbox_at"]
    record_publication(runtime.root, runtime.task["id"], "q", 1, evidence="history")
    due(runtime)
    assert recover(runtime) == {"attempted": 1, "delivered": 1, "pending": 0}
    assert len(drain_owner_entries(runtime.root, runtime.task["id"], set())) == 1
    rows = chat_rows(runtime.root)
    assert [row["text"] for row in rows if row.get("type") == "quiz_closed"] == ["Withdrawn"]


@pytest.mark.parametrize("door", ["rebuild", "rollback"])
def test_a_closure_owing_its_unpublished_ask_is_no_import_unknown(runtime, monkeypatch, door):
    """An ask interrupted before publication and then closed hands its publication to the closure
    (``publication_pending``), which binds the card's address itself. The rebuild or a rollback's
    import must not record it as a ``question:`` unknown: once that closure is delivered, later
    boots return early and nothing would clear the row. An older body's ask stays unknown."""
    from ouroboros import obligations, startup_migrations
    from ouroboros.owner_quiz import record_asked
    from tests.test_main_decisions import older_body_ask

    tid = runtime.task["id"]
    write_task_result(runtime.root, tid, "running", chat_id=1)
    if door == "rollback":
        startup_migrations.prepare_startup_state(runtime.root)  # this body's watermarks precede the rollback
    record_asked(runtime.root, tid, quiz_id="q", question="Still needed?", options=["Yes", "No"], chat_id=1)
    record_closed(runtime.root, tid, quiz_id="q", reason="Withdrawn", actor_task_id=tid)
    assert block(runtime)["delivery"]["publication_pending"] is True
    older_body_ask(runtime.root, tid, "older", chat_id=1)  # its card left no history row

    def questions():
        return {key for key in obligations.members(runtime.root, "unknowns") if key.startswith("question:")}
    report = startup_migrations.prepare_startup_state(runtime.root, rebuild=door == "rebuild")
    if door == "rollback":
        from ouroboros.store_import import run_legacy_reconcile
        assert report["question_publications"] == {}
        report = run_legacy_reconcile(runtime.root)
    assert report["question_publications"] == {"bound": 0, "unknown": 1}
    assert questions() == {f"question:{tid}:older"}
    assert recover(runtime) == {"attempted": 1, "delivered": 1, "pending": 0}
    settled = block(runtime)
    assert (settled["publication_chat_id"], settled["publication_evidence"]) == (1, "pre_exposure")
    assert settled["discharged_at"] and settled["delivery"]["state"] == "delivered"
    rows = chat_rows(runtime.root)
    assert [(row["chat_id"], row["text"]) for row in rows if row.get("type") == "quiz_closed"] == [(1, "Withdrawn")]
    monkeypatch.setattr(startup_migrations, "_legacy_question_publications", lambda *a: pytest.fail("repeat import"))
    assert startup_migrations.prepare_startup_state(runtime.root)["question_publications"] == {}
    assert questions() == {f"question:{tid}:older"}


@pytest.mark.parametrize("history", ["no_card_row", "ambiguous"])
@pytest.mark.parametrize("attempt", ["this_body", "older_body", "import"])
def test_a_closure_no_room_shows_retires_its_note_and_leaves_current_questions(runtime, monkeypatch, history, attempt):
    """An older body's question whose card left no row in readable, stable history, closed by a model after its
    task ended, owes its closure note nowhere: the closure's delivery attempt retires it as ``no_target`` (never
    delivered, no guessed room, the closed record kept), its task leaves the current questions and its
    ``question:`` unknown goes with it. One an older body's attempt left owed retires at this body's first boot,
    once, or in a later import of its verdict (the legacy reconcile job); a stamped boot reads no row. An answer under the same verdict keeps its debt (it carries my human's
    words); with an ambiguous history an import may still bind the address, so the closure note keeps waiting."""
    from ouroboros import dialogue_store as ds, obligations, startup_migrations
    from ouroboros.gateway.task_decision import answer_decision
    from ouroboros.owner_quiz import (question_delivery_projection, quiz_needs_retention, reconcile_terminal,
                                      record_quiz_delivery_failure)
    from tests.test_main_decisions import older_body_ask

    tid, other = runtime.task["id"], "answered-task"
    write_task_result(runtime.root, other, "running", chat_id=1)
    older_body_ask(runtime.root, tid, "closed", chat_id=1)
    older_body_ask(runtime.root, other, "a", chat_id=1)
    if history == "ambiguous":  # two card rows name different chats
        for chat in (1, 2):
            ds.append(runtime.root, "chat", {"direction": "out", "type": "quiz", "task_id": tid, "chat_id": chat,
                                            "quiz": {"quiz_id": "closed"}})
    assert startup_migrations.prepare_startup_state(runtime.root)["question_publications"] == {"bound": 0, "unknown": 2}
    verdict = "publication_address_missing" if history == "no_card_row" else "publication_address_ambiguous"
    assert obligations.members(runtime.root, "unknowns")[f"question:{tid}:closed"]["reason"] == verdict
    monkeypatch.setattr(queue, "RUNNING", {})
    for task_id in (tid, other):
        write_task_result(runtime.root, task_id, "completed", result="finished")
        reconcile_terminal(runtime.root, task_id)
    assert record_closed(runtime.root, tid, quiz_id="closed", reason="Answered elsewhere", actor_task_id="closer")["ok"]
    status, reply = asyncio.run(answer_decision(runtime.root, {"request_id": "late", "decision_id": f"quiz:{other}:a",
                                                               "option_index": 0}))
    assert status == 200 and reply["question_delivery"]["reason_code"] == "publication_address_unknown"
    due(runtime, "closed")
    if attempt == "this_body":
        recover(runtime)  # the closure's attempt finds no address and rechecks the import's verdict
    else:  # an older body's attempt left the note owed, and its watermarks know no such retirement
        record_quiz_delivery_failure(runtime.root, tid, "closed", "publication_address_unknown")
        marks = startup_migrations.watermarks(runtime.root)
        assert marks.pop("closures_owed_nowhere_generation") == startup_migrations.CLOSURES_OWED_NOWHERE_GENERATION
        (runtime.root / "state" / "migrations.json").write_text(json.dumps(marks), encoding="utf-8")
        assert block(runtime, "closed")["delivery"]["reason_code"] == "publication_address_unknown"
        assert {tid, other} <= set(obligations.members(runtime.root, "owner_questions"))
    if attempt == "import":  # an attempt left the note owed; the legacy reconcile job repeats the import
        record_quiz_delivery_failure(runtime.root, tid, "closed", "publication_address_unknown")
        imported = startup_migrations.migrate_question_publications(runtime.root, legacy=True)

    report = startup_migrations.prepare_startup_state(runtime.root)["question_publications"]
    closed, answered = block(runtime, "closed"), quiz_states(runtime.root, other)["a"]
    owner_questions, unknowns = obligations.members(runtime.root, "owner_questions"), obligations.members(runtime.root, "unknowns")
    assert quiz_needs_retention(answered) and other in owner_questions and f"question:{other}:a" in unknowns
    if history == "ambiguous":
        assert report == {} and quiz_needs_retention(closed) and tid in owner_questions
        assert closed["delivery"]["state"] == "owed" and f"question:{tid}:closed" in unknowns
        return
    assert report == ({"retired": 1} if attempt == "older_body" else {})
    assert attempt != "import" or imported["retired"] == 1
    assert (closed["state"], closed["closed_reason"]) == ("closed", "Answered elsewhere")
    assert (closed["delivery"]["state"], closed["delivery"]["reason_code"]) == ("no_target", "no_publication_target")
    assert not closed.get("discharged_at") and "publication_chat_id" not in closed and question_delivery_projection(closed) == {}
    assert not quiz_needs_retention(closed) and tid not in owner_questions and f"question:{tid}:closed" not in unknowns
    due(runtime, "closed")
    assert recover(runtime)["attempted"] == 0 and block(runtime, "closed")["delivery"]["state"] == "no_target"
    assert not [row for row in chat_rows(runtime.root) if row.get("type") == "quiz_closed"]
    with monkeypatch.context() as patch:
        patch.setattr(obligations, "members", lambda *_a: pytest.fail("a stamped boot reads no row"))
        assert startup_migrations.prepare_startup_state(runtime.root)["question_publications"] == {}


@pytest.mark.parametrize("fault", ["legacy-stat", "stream-moved", "rollback-tail", "rollback-tail-conflict",
                                    "rollback-tail-indexed-conflict"])
def test_full_import_never_retires_a_closure_on_a_false_empty_horizon(runtime, monkeypatch, fault):
    import errno
    from pathlib import Path

    from ouroboros import dialogue_import, dialogue_store as ds, obligations, server_maintenance, startup_migrations
    from ouroboros.memory import Memory
    from ouroboros.owner_quiz import record_quiz_delivery_failure
    from ouroboros.utils import append_jsonl
    from tests.test_main_decisions import older_body_ask

    root, tid, qid = runtime.root, runtime.task["id"], "closing"
    key = f"question:{tid}:{qid}"
    indexed = fault == "rollback-tail-indexed-conflict"
    conflict = fault.endswith("-conflict")
    older_body_ask(root, tid, qid, chat_id=1)
    if indexed:  # an indexed recheck needs an incumbent hold, created before closing the ask
        assert startup_migrations.prepare_startup_state(root)["question_publications"] == {"bound": 0, "unknown": 1}
        held = obligations.members(root, "unknowns")
        assert held[key]["reason"] == "publication_address_missing"
    assert record_closed(root, tid, quiz_id=qid, reason="Withdrawn", actor_task_id=tid)["ok"]
    record_quiz_delivery_failure(root, tid, qid, "publication_address_unknown")
    card = {"direction": "out", "type": "quiz", "task_id": tid, "chat_id": 4, "quiz": {"quiz_id": qid}}
    with monkeypatch.context() as patch:
        if fault == "legacy-stat":
            live = root / "logs/chat.jsonl"
            assert not ds.present(root) and append_jsonl(live, card)
            stat, failed = Path.stat, []

            def unreadable(path, *args, **kwargs):
                if path == live and not failed:
                    failed.append(path)
                    raise OSError(errno.EIO, "the legacy chat could not be measured")
                return stat(path, *args, **kwargs)

            patch.setattr(Path, "stat", unreadable)
        elif fault == "stream-moved":
            capture = Memory.read_chat_generations

            def moving(self, **kwargs):
                result = capture(self, **kwargs)
                ds.append(root, "chat", card)
                return result

            patch.setattr(Memory, "read_chat_generations", moving)
        else:
            earlier = ({**card, "chat_id": 2} if conflict else
                       {"direction": "out", "type": "message", "chat_id": 1, "text": "Earlier row"})
            ds.append(root, "chat", earlier)
            dialogue_import.export_for_older_body(root)
            assert append_jsonl(root / "logs/chat.jsonl", card)  # the older body still writes the file
        if indexed:
            patch.setattr(Memory, "read_chat_generations", lambda *_a, **_kw: pytest.fail("full history reread"))
            startup_migrations.recheck_question_gaps(root, held)
            assert obligations.members(root, "unknowns") == held
        else:
            report = startup_migrations.prepare_startup_state(root)["question_publications"]
            assert report == {"bound": 0, "unknown": 1}
    assert fault != "legacy-stat" or failed == [live]
    assert "publication_chat_id" not in block(runtime, qid)
    assert block(runtime, qid)["delivery"]["state"] == "owed"
    if not indexed:
        assert obligations.members(root, "unknowns")[key]["reason"] == (
            "publication_history_unavailable" if fault == "legacy-stat" else "publication_history_unstable")
    if fault.startswith("rollback-tail"):
        dialogue_import.cutover(root)  # the server opens dialogue between store import and addressed recovery
    monkeypatch.setattr(Memory, "read_chat_generations", lambda *_a, **_kw: pytest.fail("full history reread"))
    recovery = server_maintenance._run_startup_task_recovery(root, root, skip_live_data=False, prior_worker_pids={})
    assert not recovery["errors"]
    if conflict:
        assert obligations.members(root, "unknowns")[key]["reason"] == "publication_address_ambiguous"
        assert "publication_chat_id" not in block(runtime, qid) and block(runtime, qid)["delivery"]["state"] == "owed"
        return
    assert tid not in recovery["script_blockers"]
    assert block(runtime, qid)["publication_chat_id"] == 4
    assert key not in obligations.members(root, "unknowns")


@pytest.mark.parametrize("door", ["first-boot", "dispatch"])
@pytest.mark.parametrize("witness", ["missing-generation", "card"])
def test_legacy_absence_verdict_needs_a_fresh_closure_proof(runtime, monkeypatch, door, witness):
    from ouroboros import dialogue_store as ds, obligations, startup_migrations
    from ouroboros.memory import Memory
    from ouroboros.owner_quiz import record_quiz_delivery_failure
    from tests.test_main_decisions import older_body_ask

    root, tid, qid = runtime.root, runtime.task["id"], "closing"
    key = f"question:{tid}:{qid}"
    older_body_ask(root, tid, qid, chat_id=1)
    assert startup_migrations.prepare_startup_state(root)["question_publications"] == {"bound": 0, "unknown": 1}
    assert obligations.members(root, "unknowns")[key]["reason"] == "publication_address_missing"
    assert record_closed(root, tid, quiz_id=qid, reason="Withdrawn", actor_task_id=tid)["ok"]
    record_quiz_delivery_failure(root, tid, qid, "publication_address_unknown")
    if witness == "missing-generation":
        # The old reader could issue its clean verdict while this cursor was unreadable.
        (root / "memory").mkdir(exist_ok=True)
        (root / "memory/dialogue_meta.json").write_text('{"last_consolidated_offset": 10}', encoding="utf-8")
    else:
        ds.append(root, "chat", {"direction": "out", "type": "quiz", "task_id": tid,
                                 "chat_id": 4, "quiz": {"quiz_id": qid}})
    monkeypatch.setattr(Memory, "read_chat_generations", lambda *_a, **_kw: pytest.fail("full history reread"))
    if door == "first-boot":
        startup_migrations.stamp(root, closures_owed_nowhere_generation=None)
        assert startup_migrations.prepare_startup_state(root)["question_publications"] == {}
    else:
        # Rejoin the actual delivery consumer; automatic retries already wait for the missing address.
        from types import SimpleNamespace
        from supervisor.events_chat_delivery import _handle_send_quiz_state
        _handle_send_quiz_state({"task_id": tid, "quiz_id": qid, "owner_retry": True},
                                SimpleNamespace(DRIVE_ROOT=root, bridge=runtime.bridge))
    closed, held = block(runtime, qid), obligations.members(root, "unknowns")
    assert closed["delivery"]["state"] == "owed"
    if witness == "missing-generation":
        assert [gap["kind"] for gap in held[key]["history_gaps"]] == ["consolidation_cursor_generation_missing"]
        assert "publication_chat_id" not in closed
    else:
        assert key not in held and closed["publication_chat_id"] == 4
        due(runtime, qid)
        assert recover(runtime)["delivered"] == 1
        assert [row["chat_id"] for row in chat_rows(root) if row["type"] == "quiz_closed"] == [4]


@pytest.mark.parametrize("repair", ["positive-witness", "full-coverage"])
@pytest.mark.parametrize("kind,history", [
    (kind, history)
    for kind in ("consolidation_cursor_generation_missing", "durable_consolidation_gap")
    for history in ("prior-verdict", "first-confirming-read-busy", "first-verdict-write-busy", "full-retry-busy")
] + [
    ("consolidation_cursor_generation_missing", "full-meta-eio"),
    ("consolidation_cursor_generation_missing", "indexed-meta-eio"),
    ("consolidation_cursor_missing", "prior-verdict"),
    ("durable_consolidation_gap", "invalid-blocks"),
])
def test_addressed_boot_cannot_retire_closure_over_a_non_indexed_history_gap(runtime, monkeypatch, kind, repair, history):
    import errno
    from pathlib import Path

    from ouroboros import dialogue_store as ds, maintenance_jobs, obligations, server_maintenance, startup_migrations
    from ouroboros import store, task_results
    from ouroboros.memory import Memory
    from ouroboros.owner_quiz import reconcile_terminal, record_quiz_delivery_failure
    from ouroboros.store_import import run_legacy_reconcile
    from tests.test_main_decisions import older_body_ask

    tid, qid = runtime.task["id"], "closed"
    key = f"question:{tid}:{qid}"
    older_body_ask(runtime.root, tid, qid, chat_id=1)
    memory = runtime.root / "memory"
    memory.mkdir(exist_ok=True)
    if kind == "consolidation_cursor_generation_missing":
        source, data = memory / "dialogue_meta.json", {"last_consolidated_offset": 10}
    elif kind == "consolidation_cursor_missing":
        # The retired consolidator wrote this ordinary block before its first cursor commit.
        source, data = memory / "dialogue_blocks.json", [{"type": "summary", "content": "Earlier dialogue"}]
    else:
        source, data = memory / "dialogue_blocks.json", [{"gap_id": "missing history"}]
        (memory / "dialogue_meta.json").write_text('{"last_consolidated_offset":0}', encoding="utf-8")
    source.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(queue, "RUNNING", {})
    write_task_result(runtime.root, tid, "completed", result="finished")
    reconcile_terminal(runtime.root, tid)
    assert record_closed(runtime.root, tid, quiz_id=qid, reason="Withdrawn", actor_task_id="closer")["ok"]
    record_quiz_delivery_failure(runtime.root, tid, qid, "publication_address_unknown")
    owed = block(runtime, qid)

    def busy(*_a, **_kw):
        raise store.StoreBusy("synthetic question recovery contention")

    if history.startswith("first-") or history == "indexed-meta-eio":
        read, signed = task_results.load_task_result, []
        put = obligations.put_gap

        def confirming_read(base, task_id, **kwargs):
            if base == runtime.root and task_id == tid and kwargs.get("signed"):
                signed.append(task_id)
                if len(signed) == 2:
                    busy()
            return read(base, task_id, **kwargs)

        def confirming_write(txn, identity, facts):
            return busy() if identity == key else put(txn, identity, facts)

        with monkeypatch.context() as fault:
            if history == "first-confirming-read-busy":
                fault.setattr(task_results, "load_task_result", confirming_read)
            else:
                fault.setattr(obligations, "put_gap", confirming_write)
            report = startup_migrations.prepare_startup_state(runtime.root)
        assert report["question_publications"] == {"bound": 0, "unknown": 1}
        assert history != "first-confirming-read-busy" or len(signed) >= 2
        assert set(obligations.members(runtime.root, "unknowns")) == {f"question-document:{tid}"}
    else:
        startup_migrations.prepare_startup_state(runtime.root)
        hold = obligations.members(runtime.root, "unknowns")[key]
        assert hold["reason"] == "publication_address_missing"
        assert [gap["kind"] for gap in hold["history_gaps"]] == [kind]

    failed = []
    open_file = Path.open

    def unreadable_source(path, *args, **kwargs):
        if path == source and not failed:
            failed.append(path)
            raise OSError(errno.EIO, "synthetic consolidation source read failure", str(path))
        return open_file(path, *args, **kwargs)

    if history in {"full-retry-busy", "full-meta-eio", "invalid-blocks"}:
        maintenance_jobs.record(runtime.root, "legacy_reconcile", state="pending", cursor=None, done=0)
        if history == "invalid-blocks":
            source.write_text("{}", encoding="utf-8")  # present valid JSON, but no block array
        with monkeypatch.context() as fault:
            if history == "full-meta-eio":
                fault.setattr(Path, "open", unreadable_source)
            elif history == "full-retry-busy":
                fault.setattr(Memory, "read_chat_generations", busy)
            assert run_legacy_reconcile(runtime.root)["question_publications"] == {"bound": 0, "unknown": 1}
        assert history != "full-meta-eio" or failed == [source]
        hold_after_busy = obligations.members(runtime.root, "unknowns")[key]
        assert {gap["kind"] for gap in hold_after_busy["history_gaps"]} == {kind, "generation_unreadable"}
        assert block(runtime, qid) == owed
        if history == "invalid-blocks":
            source.write_text(json.dumps(data), encoding="utf-8")

    def reboot():
        with monkeypatch.context() as indexed:
            indexed.setattr(Memory, "read_chat_generations", lambda *_a, **_kw: pytest.fail("history scanned on boot"))
            return server_maintenance._run_startup_task_recovery(runtime.root, runtime.root,
                                                                skip_live_data=False, prior_worker_pids={})

    if history == "indexed-meta-eio":
        with monkeypatch.context() as fault:
            fault.setattr(Path, "open", unreadable_source)
            reboot()
        assert failed == [source]
        held = obligations.members(runtime.root, "unknowns")[key]
        assert held["reason"] == "publication_history_unavailable"
        assert [gap["kind"] for gap in held["history_gaps"]] == ["generation_unreadable"]
        assert block(runtime, qid) == owed
    recovery = reboot()
    assert not recovery["errors"] and tid not in recovery["script_blockers"]
    gaps = obligations.members(runtime.root, "unknowns")
    assert set(gaps) == {key}
    assert [gap["kind"] for gap in gaps[key]["history_gaps"]] == [kind]
    if history == "prior-verdict":
        assert gaps[key] == hold
    assert block(runtime, qid) == owed and tid in obligations.members(runtime.root, "owner_questions")
    if repair == "positive-witness":
        source.write_text("[malformed", encoding="utf-8")  # known address does not need the negative proof
        ds.append(runtime.root, "chat", {"direction": "out", "type": "quiz", "task_id": tid,
                                        "chat_id": 1, "quiz": {"quiz_id": qid}})
        reboot()
        assert (block(runtime, qid)["publication_chat_id"], block(runtime, qid)["publication_evidence"]) == (1, "history")
        assert block(runtime, qid)["delivery"]["state"] == "owed"
    else:
        source.unlink()  # The full reader, not the indexed probe, can now establish no target.
        maintenance_jobs.record(runtime.root, "legacy_reconcile", state="pending", cursor=None, done=0)
        assert run_legacy_reconcile(runtime.root)["question_publications"]["retired"] == 1
        assert block(runtime, qid)["delivery"]["state"] == "no_target"
    assert key not in obligations.members(runtime.root, "unknowns")


@pytest.mark.parametrize("author", ["running", "finished"])
def test_an_owner_closure_retires_only_once_its_authors_letter_is_settled(runtime, monkeypatch, author):
    """The owner closed an older body's question whose card no room shows; the delivery attempt recorded the missing
    address and wrote no letter. A living author is still owed it, so no door retires that note yet (nothing writes
    that letter later either); once the letter is written, the import retires it. A finished author's terminal status
    never turns back, so no letter can reach it and the import retires the note at once."""
    from ouroboros import startup_migrations
    from ouroboros.owner_quiz import mark_quiz_history_written, record_quiz_delivery_failure
    from tests.test_main_decisions import older_body_ask

    tid = runtime.task["id"]
    write_task_result(runtime.root, tid, "running", chat_id=1)
    older_body_ask(runtime.root, tid, "closed", chat_id=1)
    assert startup_migrations.prepare_startup_state(runtime.root)["question_publications"] == {"bound": 0, "unknown": 1}
    assert record_closed(runtime.root, tid, quiz_id="closed", reason="Withdrawn", actor="owner", request_id="close-1")["ok"]
    record_quiz_delivery_failure(runtime.root, tid, "closed", "publication_address_unknown")  # no letter was written
    if author == "finished":
        monkeypatch.setattr(queue, "RUNNING", {})
        write_task_result(runtime.root, tid, "completed", result="finished")
        assert startup_migrations.migrate_question_publications(runtime.root, legacy=True)["retired"] == 1
        assert not block(runtime, "closed")["delivery"].get("mailbox_at")
        assert block(runtime, "closed")["delivery"]["state"] == "no_target"
        return
    assert "retired" not in startup_migrations.migrate_question_publications(runtime.root, legacy=True)
    assert block(runtime, "closed")["delivery"]["state"] == "owed"
    mark_quiz_history_written(runtime.root, tid, "closed", receipt="mailbox_at")  # the letter reached its author
    assert startup_migrations.migrate_question_publications(runtime.root, legacy=True)["retired"] == 1
    assert block(runtime, "closed")["delivery"]["state"] == "no_target"


@pytest.mark.parametrize("author", ["live", "finished"])
def test_the_owner_closing_a_card_no_room_shows_settles_its_letter_before_the_note_retires(runtime, monkeypatch, author):
    """The owner closes an older body's question whose card left no row in readable, stable history. Its delivery
    attempt finds no address: a living author first gets the closure letter in its mailbox, then the note retires as
    ``no_target``; a finished author is owed no letter and the note retires in the same attempt."""
    from ouroboros import obligations, startup_migrations
    from ouroboros.gateway.task_decision import answer_decision
    from ouroboros.owner_mailbox import drain_owner_entries
    from tests.test_main_decisions import older_body_ask

    tid = runtime.task["id"]
    older_body_ask(runtime.root, tid, "closed", chat_id=1)
    assert startup_migrations.prepare_startup_state(runtime.root)["question_publications"] == {"bound": 0, "unknown": 1}
    assert obligations.members(runtime.root, "unknowns")[f"question:{tid}:closed"]["reason"] == "publication_address_missing"
    if author == "finished":
        monkeypatch.setattr(queue, "RUNNING", {})
        write_task_result(runtime.root, tid, "completed", result="finished")
    status, reply = asyncio.run(answer_decision(runtime.root, {
        "request_id": "close-1", "decision_id": f"quiz:{tid}:closed", "action": "close", "reason": "Withdrawn"}))
    assert status == 200 and reply["state"] == "closed"
    letters = [entry for entry in drain_owner_entries(runtime.root, tid, set()) if entry["kind"] == "quiz_closed"]
    assert len(letters) == (1 if author == "live" else 0)
    delivery = block(runtime, "closed")["delivery"]
    assert (delivery["state"], delivery["reason_code"]) == ("no_target", "no_publication_target")
    assert bool(delivery.get("mailbox_at")) == (author == "live")
    assert f"question:{tid}:closed" not in obligations.members(runtime.root, "unknowns")
    assert not [row for row in chat_rows(runtime.root) if row.get("type") == "quiz_closed"]


def test_photo_material_serves_exact_selected_bytes_at_existing_artifact_endpoint(tmp_path):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from ouroboros.artifacts import store_task_artifact_bytes
    from ouroboros.gateway import task_archive
    from ouroboros.gateway.tasks import api_task_artifact
    from ouroboros.tools.core_artifacts import _escalate
    from tests.test_quiz_answer import _tool_ctx

    photo = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aXuoAAAAASUVORK5CYII=")
    ctx = _tool_ctx(tmp_path)
    stored = store_task_artifact_bytes(tmp_path, "root-1", name="photo.png", data=photo)
    assert _escalate(ctx, question="Is this the requested image?", assumption="Continue documenting", materials=[{"name": "photo.png"}]).startswith("OK:")
    [question] = quiz_states(tmp_path, "root-1").values()
    [material] = question["materials"]
    assert material["sha256"] == stored["sha256"]
    app = Starlette(routes=[Route("/api/tasks/{task_id}/artifacts/{name}", api_task_artifact)])
    app.state.drive_root = tmp_path
    reply = TestClient(app).get(material["download_url"])
    if not task_archive.CONFINED:  # owner-approved #1297: no confined open, a typed refusal, never unconfined bytes
        assert reply.status_code == 503 and reply.json()["reason_code"] == "artifact_unavailable"
        return
    assert reply.status_code == 200 and reply.content == photo
    assert reply.headers["content-type"] == "image/png"


def test_explicit_close_releases_existing_parked_worker_only_after_native_grant(tmp_path):
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.owner_quiz import record_asked
    from ouroboros.owner_wait import append_wake_notice, set_owner_wait, worker_owner_wait
    from tests.test_owner_wait import context

    ctx = context(tmp_path)
    record_asked(tmp_path, "root-1", quiz_id="q1", question="Proceed?", options=[], wait_for_answer=True)
    checkpoint = {"wait_id": "wait-close", "quiz_id": "q1", "task_attempt": ctx.task_attempt}
    set_owner_wait(tmp_path, "root-1", {**checkpoint, "state": "waiting"})
    commands, events, outcome = queue_module.Queue(), queue_module.Queue(), []
    thread = threading.Thread(target=lambda: outcome.append(worker_owner_wait(2, commands, events, ctx, checkpoint)))
    thread.start()
    try:
        park = events.get(timeout=2)
        identity = {key: park[key] for key in ("type", "task_id", "task_attempt", "wait_id")}
        commands.put({**identity, "phase": "parked"})
        record_closed(tmp_path, "root-1", quiz_id="q1", reason="The action is withdrawn", actor_task_id="root-1")
        resume = events.get(timeout=3)
        assert resume["phase"] == "resume" and resume["resume_reason"] == "question_closed"
        assert not outcome and load_task_result(tmp_path, "root-1")["owner_wait"]["state"] == "waiting"
        # Simulate the existing supervisor's capacity grant, not a self-grant.
        reason = resume["resume_reason"]
        set_owner_wait(tmp_path, "root-1", {**checkpoint, "state": "resumed", "resume_reason": reason},
                       checkpoint["wait_id"], expected_state="waiting", expected_attempt=ctx.task_attempt)
        commands.put({**identity, "phase": "resume_granted", "resume_reason": reason})
        thread.join(timeout=2)
        assert outcome == ["question_closed"]
        assert load_task_result(tmp_path, "root-1")["owner_wait"]["resume_reason"] == "question_closed"
        assert drain_owner_entries(tmp_path, "root-1", set()) == []
        notices = []
        append_wake_notice(ctx, checkpoint, outcome[0], notices)
        assert "The action is withdrawn" in notices[0]["content"]
        assert "without an owner answer" in notices[0]["content"]
        assert "remains open" not in notices[0]["content"]
    finally:
        commands.put({"type": "owner_wait", "phase": "resume_granted", "task_id": "root-1", "task_attempt": 1, "wait_id": "wait-close"})
        thread.join(timeout=2)


def test_typed_owed_beats_stale_discharge_and_backoff_survives_more_than_five_attempts(runtime, monkeypatch):
    from ouroboros.owner_quiz import quiz_needs_retention
    from ouroboros.obligations import members
    from ouroboros import owner_mailbox
    import datetime

    prepare(runtime)
    monkeypatch.setattr(owner_mailbox, "write_owner_message", lambda *a, **kw: False)
    assert _answer(runtime, "q", request_id="keep", index=1)[0] == 503
    def stale_stamp(quizzes):
        quizzes["q"]["discharged_at"] = "2020-01-01T00:00:00+00:00"
        return True
    _mutate_projection(runtime.root, runtime.task["id"], stale_stamp)
    assert quiz_needs_retention(block(runtime))
    assert runtime.task["id"] in members(runtime.root, "owner_questions")
    original = block(runtime)
    logical_id = original["delivery"]["logical_id"]
    for attempt in range(2, 10):
        due(runtime)
        assert recover(runtime) == {"attempted": 1, "delivered": 0, "pending": 1}
        retained = block(runtime)
        delivery = retained["delivery"]
        assert delivery["state"] == "owed" and delivery["attempts"] == attempt
        assert delivery["logical_id"] == logical_id
        delay = datetime.datetime.fromisoformat(delivery["next_retry_at"]) - datetime.datetime.fromisoformat(delivery["last_attempt_at"])
        assert delay.total_seconds() == min(3600, 30 * 2 ** min(attempt - 1, 7))
        assert recover(runtime)["attempted"] == 0
    assert block(runtime)["answered_at"] == original["answered_at"]
    assert quiz_needs_retention({"state": "open", "delivery": {"kind": "publication", "state": "delivered"}})
    assert not quiz_needs_retention({"state": "closed", "delivery": {"kind": "closure", "state": "delivered"}})


def test_late_enqueue_failure_is_not_acknowledged_as_delivery_on_automatic_retry(runtime, monkeypatch):
    prepare(runtime)
    monkeypatch.setattr(queue, "RUNNING", {})
    monkeypatch.setattr(runtime.bridge, "enqueue_local_message", lambda *a, **kw: (_ for _ in ()).throw(OSError("queue refused")))
    status, reply = _answer(runtime, "q", request_id="queue-error", index=1)
    assert status == 503 and reply["question_delivery"]["state"] == "owed"
    due(runtime)
    assert recover(runtime) == {"attempted": 1, "delivered": 0, "pending": 1}
    retained = block(runtime)
    assert retained["delivery"]["reason_code"] == "late_answer_delivery_unknown"
    assert not retained.get("discharged_at") and runtime.bridge._inbox.empty()
    rows = chat_rows(runtime.root)
    assert len([row for row in rows if row.get("client_message_id") == "quiz_late_answer:task-quiz:q"]) == 1
    # No retry learns more than the lost witness: automatic attempts stop, the debt stays current,
    # and the card says unknown rather than pending.
    from ouroboros.obligations import members
    from ouroboros.project_dialogue import project_question_pointer
    due(runtime)
    assert recover(runtime)["attempted"] == 0 and block(runtime)["delivery"]["attempts"] == 2
    assert runtime.task["id"] in members(runtime.root, "owner_questions")
    pointer = project_question_pointer({"task_id": runtime.task["id"], "quiz_id": "q"}, block(runtime),
                                       {"id": "p", "chat_id": 1, "name": "Project"})
    assert pointer["text"] == "Answer recorded · delivery unknown in Project"


def unknown_late_delivery(runtime, monkeypatch):
    """An accepted late answer whose dispatch witness was lost after acceptance."""
    prepare(runtime)
    monkeypatch.setattr(queue, "RUNNING", {})
    monkeypatch.setattr(runtime.bridge, "enqueue_local_message", lambda *a, **kw: (_ for _ in ()).throw(OSError("queue refused")))
    assert _answer(runtime, "q", request_id="queue-error", index=1)[0] == 503
    due(runtime)
    recover(runtime)
    assert block(runtime)["delivery"]["reason_code"] == "late_answer_delivery_unknown"


def _decide(runtime, **body):
    from ouroboros.gateway.task_decision import answer_decision
    return asyncio.run(answer_decision(runtime.root, {"decision_id": f"quiz:{runtime.task['id']}:q", **body}))


def test_owner_removes_an_unknown_late_answer_from_current_questions_without_resend(runtime, monkeypatch):
    from ouroboros.obligations import members
    from ouroboros.project_dialogue import project_question_pointer

    unknown_late_delivery(runtime, monkeypatch)
    before, history = block(runtime), chat_rows(runtime.root)
    assert runtime.task["id"] in members(runtime.root, "owner_questions")
    assert _decide(runtime, request_id="rm-1", action="dismiss", comment="no")[1]["reason_code"] == "dismiss_payload_invalid"
    assert _decide(runtime, request_id="rm-1", action="dismiss", decision_id="quiz:task-quiz:other")[0] == 404
    status, reply = _decide(runtime, request_id="rm-1", action="dismiss")
    assert status == 200 and reply["ok"] is True and reply["duplicate"] is False and reply["state"] == "answered"
    assert reply["question_delivery"] == {"kind": "answer", "state": "owed", "dismissed": True,
                                          "reason_code": "late_answer_delivery_unknown"}
    removed = block(runtime)
    assert (removed["answered_index"], removed["request_id"]) == (before["answered_index"], before["request_id"]) == (1, "queue-error")
    assert removed["delivery"]["state"] == "owed" and "delivered_at" not in removed["delivery"]
    assert not removed.get("discharged_at") and removed["delivery"]["dismissed_request_id"] == "rm-1"
    assert runtime.task["id"] not in members(runtime.root, "owner_questions")  # leaves current questions
    assert [frame["question_delivery"] for frame in runtime.frames if frame.get("type") == "quiz_state"][-1] == reply["question_delivery"]
    # Repeated clicks, another client's stale removal and the original answer's retried request all
    # settle on the recorded fact; nothing is attempted, written to chat or resent.
    assert _decide(runtime, request_id="rm-1", action="dismiss")[1]["duplicate"] is True
    assert _decide(runtime, request_id="rm-2", action="dismiss")[1]["duplicate"] is True
    retried = _answer(runtime, "q", request_id="queue-error", index=1)
    assert retried[0] == 200 and retried[1]["duplicate"] is True and retried[1]["question_delivery"]["dismissed"] is True
    due(runtime)
    assert recover(runtime)["attempted"] == 0 and runtime.bridge._inbox.empty()
    unchanged = lambda delivery: {key: value for key, value in delivery.items() if key != "next_retry_at"}  # due() clears it
    assert chat_rows(runtime.root) == history
    assert unchanged(block(runtime)["delivery"]) == unchanged(removed["delivery"])  # no attempt, failure or settlement
    pointer = project_question_pointer({"task_id": runtime.task["id"], "quiz_id": "q"}, block(runtime),
                                       {"id": "p", "chat_id": 1, "name": "Project"})
    assert pointer["text"] == "Answer recorded · delivery unknown in Project"  # the record stays honest


def test_removal_refuses_anything_but_an_unknown_late_answer(runtime):
    prepare(runtime)
    status, reply = _decide(runtime, request_id="rm-open", action="dismiss")
    assert status == 409 and reply["error"] == "delivery_not_unknown" and reply["state"] == "open"
    assert _answer(runtime, "q", request_id="live", index=0)[0] == 200
    from ouroboros.owner_mailbox import drain_owner_entries, acknowledge_transcript_entry
    [entry] = drain_owner_entries(runtime.root, runtime.task["id"], set())
    assert acknowledge_transcript_entry(runtime.root, runtime.task["id"], entry)
    status, reply = _decide(runtime, request_id="rm-delivered", action="dismiss")
    assert status == 409 and reply["error"] == "delivery_not_unknown"
    assert reply["question_delivery"] == {"kind": "answer", "state": "delivered"} and "dismissed_at" not in block(runtime)["delivery"]


def test_removal_refuses_an_answer_whose_delivery_still_retries(runtime, monkeypatch):
    """Only an unknown dispatch is removable: removing a retrying debt would silence its delivery."""
    prepare(runtime)
    monkeypatch.setattr(queue, "RUNNING", {})
    real_accept = message_bus.accept_chat
    def write_then_raise(*args, **kwargs):
        receipt = real_accept(*args, **kwargs)
        if kwargs.get("client_message_id") == "quiz_late_answer:task-quiz:q":
            raise OSError("write returned an error after durable append")
        return receipt
    with monkeypatch.context() as failing:
        failing.setattr(message_bus, "accept_chat", write_then_raise)
        assert _answer(runtime, "q", request_id="committed", index=1)[0] == 503
    owed = block(runtime)["delivery"]
    assert owed["state"] == "owed" and owed["reason_code"] != "late_answer_delivery_unknown"
    status, reply = _decide(runtime, request_id="rm-retrying", action="dismiss")
    assert status == 409 and reply["error"] == "delivery_not_unknown"
    assert "dismissed_at" not in block(runtime)["delivery"]
    due(runtime)
    assert recover(runtime) == {"attempted": 1, "delivered": 1, "pending": 0}, "the retry still delivers"


def test_proven_undispatched_acceptance_recovers_its_saved_snapshot_automatically(runtime, monkeypatch):
    prepare(runtime)
    monkeypatch.setattr(queue, "RUNNING", {})
    real_accept = message_bus.accept_chat
    def write_then_raise(*args, **kwargs):
        receipt = real_accept(*args, **kwargs)
        if kwargs.get("client_message_id") == "quiz_late_answer:task-quiz:q":
            raise OSError("write returned an error after durable append")
        return receipt
    monkeypatch.setattr(message_bus, "accept_chat", write_then_raise)
    assert _answer(runtime, "q", request_id="committed", index=1, comment=" exact ")[0] == 503
    assert runtime.bridge._inbox.empty()
    monkeypatch.setattr(message_bus, "accept_chat", real_accept)
    due(runtime)
    assert recover(runtime) == {"attempted": 1, "delivered": 1, "pending": 0}
    [accepted] = [row for row in chat_rows(runtime.root) if row.get("client_message_id") == "quiz_late_answer:task-quiz:q"]
    queued = runtime.bridge._inbox.get_nowait()
    # The retry's attempt stamps differ; saved ingress authority wins verbatim.
    assert queued["task_metadata"]["late_answer"] == accepted["late_answer"]
    assert accepted["late_answer"]["answer_snapshot"]["quiz"]["delivery"]["attempts"] == 1
    assert block(runtime)["delivery"]["attempts"] == 2
    assert runtime.bridge._inbox.empty()


def test_question_published_in_main_then_converted_retains_publication_destination(runtime, monkeypatch):
    from ouroboros.projects_registry import bind_task_to_project, create_project

    prepare(runtime)
    assert block(runtime)["publication_chat_id"] == 1
    project = create_project(runtime.root, "converted", name="Converted source")
    bind_task_to_project(runtime.root, runtime.task["id"], project["id"], origin={"absent": "system"})
    monkeypatch.setattr(queue, "RUNNING", {})
    write_task_result(runtime.root, runtime.task["id"], "completed", project_id=project["id"], chat_id=project["chat_id"])
    status, reply = _answer(runtime, "q", request_id="after-conversion", index=1)
    assert status == 200 and reply["forwarded"]
    queued = runtime.bridge._inbox.get_nowait()
    assert queued["chat_id"] == 1
    assert block(runtime)["publication_chat_id"] == 1
    [fact] = _facts(runtime)
    assert fact["chat_id"] == 1
    assert [row for row in runtime.frames if row.get("type") == "chat" and row.get("chat_id") == 1]


@pytest.mark.parametrize("stamp", ["bad-time", "2020-01-01T00:00:00"])
def test_invalid_retry_time_repairs_to_bounded_canonical_attempt(runtime, stamp):
    from ouroboros.owner_quiz import claim_quiz_delivery, quiz_delivery_due

    prepare(runtime)
    record_closed(runtime.root, runtime.task["id"], quiz_id="q", reason="Withdrawn", actor_task_id=runtime.task["id"])
    def invalid(quizzes):
        quizzes["q"]["delivery"]["next_retry_at"] = stamp
        return True
    _mutate_projection(runtime.root, runtime.task["id"], invalid)
    assert quiz_delivery_due(block(runtime))
    claimed = claim_quiz_delivery(runtime.root, runtime.task["id"], "q")
    assert claimed["delivery"]["attempts"] == 1
    assert not quiz_delivery_due(claimed)


def test_closed_fact_outlives_delivery_gc_until_paired_wait_can_observe_it(tmp_path):
    from ouroboros.owner_quiz import mark_discharged, record_asked
    from ouroboros.owner_wait import _question_closed, set_owner_wait
    from tests.test_owner_wait import context

    ctx = context(tmp_path)
    record_asked(tmp_path, "root-1", quiz_id="q1", question="Proceed?", options=[], wait_for_answer=True)
    set_owner_wait(tmp_path, "root-1", {"quiz_id": "q1", "wait_id": "w", "state": "waiting"})
    record_closed(tmp_path, "root-1", quiz_id="q1", reason="Withdrawn", actor_task_id="root-1")
    mark_discharged(tmp_path, "root-1", "q1")
    for index in range(20):
        record_asked(tmp_path, "root-1", quiz_id=f"new-{index}", question="Follow-up", options=[])
    assert quiz_states(tmp_path, "root-1")["q1"]["closed_reason"] == "Withdrawn"
    assert _question_closed(ctx, {"quiz_id": "q1"})
