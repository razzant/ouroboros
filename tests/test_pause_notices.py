"""A confirmed pause owes one local System row, independently of future Resume.

The duty reads the ``pause_notices`` obligation set the pause writer publishes;
it never enumerates results and never reads chat history (invariant 10).
"""
from __future__ import annotations

from tests import _dialogue as dialogue_test

import json
import pathlib
from types import SimpleNamespace

import pytest

from ouroboros import obligations, pause_notices
from ouroboros.budget_pause import set_budget_pause
from ouroboros.startup_migrations import prepare_startup_state
from ouroboros.task_results import load_task_result, write_task_result
from supervisor import message_bus, terminal_delivery as td
from supervisor.event_observation import ObservedEventQueue



@pytest.fixture
def notices(tmp_path, monkeypatch):
    root = tmp_path / "data"
    root.mkdir()
    sent = []
    monkeypatch.setattr(message_bus, "DATA_DIR", root)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 1})
    bridge = SimpleNamespace(send_message=lambda chat, text, **kw: sent.append((chat, text, kw)))
    monkeypatch.setattr(message_bus, "get_bridge", lambda: bridge)
    prepare_startup_state(root)  # the lifecycle import creates the sets, as boot does
    write_task_result(root, "task", "running", chat_id=1)
    return root, sent


def _pause(root, episode="one", reason="budget", state="paused"):
    return set_budget_pause(root, "task", {"pause_id": episode, "state": state, "reason": reason})


def _rows(root):
    path = root / "logs" / "chat.jsonl"
    return dialogue_test.log_rows(path)


def _owing(root):
    return set(obligations.members(root, "pause_notices"))


def test_confirmed_pause_persists_system_row_and_repeated_confirmation_does_not_duplicate(notices):
    root, sent = notices
    _pause(root, state="pausing")
    assert not _owing(root)  # nothing confirmed, nothing owed
    pause_notices.reconcile_pause_notices(root)
    assert _rows(root) == []
    _pause(root)
    assert _owing(root) == {"task"}
    pause_notices.reconcile_pause_notices(root)
    _pause(root)
    pause_notices.reconcile_pause_notices(root)
    assert len(sent) == len(_rows(root)) == 1
    row = _rows(root)[0]
    assert row["direction"] == "system" and row["type"] == "task_pause_notice"
    assert row["task_id"] == "task" and row["chat_id"] == 1
    assert row["card_row_id"] == "pause:task:one"
    assert row["notice"] == {"code": "pause_budget", "template": row["text"], "values": {}}
    assert "pause_notices" not in load_task_result(root, "task")
    assert load_task_result(root, "task")["status"] == "running"
    # Discharged: the membership and the transient receipt are both gone.
    assert not _owing(root) and not obligations.members(root, "pause_notice_receipts")


def test_a_saved_tasks_start_decision_reaches_its_history_once(notices):
    from ouroboros import delegate_custody as custody
    from tests._owner_pause_ended_helpers import REASON, _decide, _pending

    root, _sent = notices
    start = _pending(root, "task", "lost", tree="task")
    assert _decide(root, start)
    assert _owing(root) == {"task"}
    pause_notices.reconcile_pause_notices(root)
    assert _decide(root, start)
    pause_notices.reconcile_pause_notices(root)
    row, = _rows(root)
    assert row["task_id"] == "task" and row["chat_id"] == 1
    assert row["card_row_id"] == "pause:task:delegate_start:task/task/lost"
    assert "The owner accepted" in row["text"] and REASON in row["text"] and "spending money" in row["text"]
    assert REASON not in row["notice"]["template"] and row["notice"]["values"]["reason"] == REASON
    assert row["notice"]["template"].format_map(row["notice"]["values"]) == row["text"]
    assert custody.invocation_record(root, "lost")["state"] == "pending" and not _owing(root)


def test_resume_and_second_pause_preserve_both_owed_episodes(notices):
    root, sent = notices
    _pause(root)
    _pause(root, state="resumed")
    _pause(root, episode="two")
    pending = load_task_result(root, "task")["pause_notices"]
    assert len(pending) == 2
    # The duty holds no process memory: the durable membership alone finds the task.
    assert _owing(root) == {"task"}
    pause_notices.reconcile_pause_notices(root)
    assert len(sent) == 2
    assert {r["card_row_id"] for r in _rows(root)} == {"pause:task:one", "pause:task:two"}
    assert load_task_result(root, "task")["budget_pause"]["pause_id"] == "two"
    assert not _owing(root)


def test_chat_append_before_ack_is_recovered_without_a_second_send(notices, monkeypatch):
    root, sent = notices
    _pause(root)
    original = pause_notices._acknowledge
    monkeypatch.setattr(pause_notices, "_acknowledge", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    pause_notices.reconcile_pause_notices(root)
    assert len(_rows(root)) == 1 and load_task_result(root, "task")["pause_notices"]
    assert obligations.members(root, "pause_notice_receipts") and _owing(root) == {"task"}
    monkeypatch.setattr(pause_notices, "_acknowledge", original)
    pause_notices.reconcile_pause_notices(root)
    assert len(_rows(root)) == len(sent) == 1
    assert "pause_notices" not in load_task_result(root, "task")
    assert not obligations.members(root, "pause_notice_receipts")


def test_a_send_that_fails_after_its_row_landed_is_not_repeated(notices, monkeypatch):
    """A live transport error after the append: the receipt, not the failed call, decides."""
    root, sent = notices
    _pause(root)
    real_send = message_bus.send_with_budget

    def lands_then_raises(*args, **kwargs):
        real_send(*args, **kwargs)
        raise OSError("transport down")

    monkeypatch.setattr(message_bus, "send_with_budget", lands_then_raises)
    pause_notices.reconcile_pause_notices(root)
    assert len(_rows(root)) == 1 and load_task_result(root, "task")["pause_notices"]
    pause_notices.reconcile_pause_notices(root)  # still failing: no second row, and now acknowledged
    assert len(_rows(root)) == 1 and "pause_notices" not in load_task_result(root, "task")


def test_failed_required_append_remains_owed_and_retries(notices, monkeypatch):
    root, sent = notices
    _pause(root)
    original = message_bus.log_chat
    monkeypatch.setattr(message_bus, "log_chat", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    pause_notices.reconcile_pause_notices(root)
    assert not sent and not _rows(root) and load_task_result(root, "task")["pause_notices"]
    assert _owing(root) == {"task"} and td.pending_deliveries(root) == []  # one owner: this duty
    monkeypatch.setattr(message_bus, "log_chat", original)
    pause_notices.reconcile_pause_notices(root)
    td.replay_pending_deliveries(root, event_queue=ObservedEventQueue())  # nothing else owes the episode
    assert len(sent) == len(_rows(root)) == 1 and "pause_notices" not in load_task_result(root, "task")


def test_owner_members_do_not_announce_tree_confirmation(notices):
    from ouroboros.owner_pause import install_fence, set_fence_state
    root, sent = notices
    _pause(root, reason="owner")
    pause_notices.reconcile_pause_notices(root)
    assert not sent
    fence, _ = install_fence(root, "task", request_id="request")
    set_fence_state(root, "task", fence_id=fence["fence_id"], state="paused", expected_state="requested")
    assert _owing(root) == {"task"}
    pause_notices.reconcile_pause_notices(root)
    # A press that declared nobody is never told as the owner's own.
    assert [text for _chat, text, _kw in sent] == ["This task was paused. Its work is retained; Resume continues it."]


def test_each_pause_generation_keeps_the_author_its_own_fence_declared(notices):
    """The notice is worded from the Pause it confirms, never from the latest fence of the task."""
    from ouroboros.owner_pause import install_fence, release_fence, set_fence_state
    root, sent = notices
    owner = {"actor": "owner", "text": "", "at": "2026-10-20T00:43:00+00:00"}
    mind = {"actor": "ouroboros", "text": "Freeing the worker for the update", "at": "2026-10-20T01:10:00+00:00"}
    first, _ = install_fence(root, "task", request_id="owner-press", by=owner)
    set_fence_state(root, "task", fence_id=first["fence_id"], state="paused", expected_state="requested")
    release_fence(root, "task", reason="owner_resume")
    second, _ = install_fence(root, "task", request_id="mind-press", by=mind)
    set_fence_state(root, "task", fence_id=second["fence_id"], state="paused", expected_state="requested")
    pending = load_task_result(root, "task")["pause_notices"]
    assert pending[f"pause:task:{first['fence_id']}"]["by"] == owner
    pause_notices.reconcile_pause_notices(root)
    rows = {row["card_row_id"]: row for row in _rows(root)}
    words = {identity: row["text"] for identity, row in rows.items()}
    assert words == {
        f"pause:task:{first['fence_id']}": "You paused this task. Its work is retained; Resume continues it.",
        f"pause:task:{second['fence_id']}": ("Ouroboros paused this task: Freeing the worker for the update. "
                                             "Its work is retained; Resume continues it."),
    }
    assert len(sent) == 2 and not _owing(root)
    notice = rows[f"pause:task:{second['fence_id']}"]["notice"]
    assert notice["template"] == "Ouroboros paused this task: {words} Its work is retained; Resume continues it."
    assert notice["values"] == {"words": "Freeing the worker for the update."}
    assert notice["template"].format_map(notice["values"]) == words[f"pause:task:{second['fence_id']}"]


def test_owner_pause_words_name_its_declared_author_and_never_default_to_the_owner():
    text = pause_notices.notice_text
    tail = " Its work is retained; Resume continues it."
    assert text({"reason": "owner"}) == "This task was paused." + tail, "a notice saved before authors were kept"
    assert text({"reason": "owner", "by": {"actor": "", "text": "mine"}}) == "This task was paused." + tail
    assert text({"reason": "owner", "by": {"actor": "owner", "text": ""}}) == "You paused this task." + tail
    assert text({"reason": "owner", "by": {"actor": "ouroboros", "text": " "}}) == "Ouroboros paused this task." + tail
    assert text({"reason": "owner", "by": {"actor": "ouroboros", "text": "Is the update done?"}}) == (
        "Ouroboros paused this task: Is the update done?" + tail)
    # An agent's press declared for the owner keeps its head and says the words it recorded, on one line; the owner's
    # own button records none and reads as before.
    assert text({"reason": "owner", "by": {"actor": "owner", "text": "Anton asked to stop\n  the export run"}}) == (
        "You paused this task: Anton asked to stop the export run." + tail)
    assert "on your behalf" not in text({"reason": "owner", "by": {"actor": "owner", "text": "Anton asked"}}).lower()
    # The budget sentence is unchanged and never borrows an author.
    assert text({"reason": "budget", "by": {"actor": "owner"}}) == (
        "The task paused because of its budget limit. Its work is retained. Use Resume on the task when available.")


def test_first_dispatch_budget_pause_publishes_its_membership(notices):
    """The third pause writer goes through ``write_task_result`` with a projector."""
    root, sent = notices
    write_task_result(root, "task", "scheduled",
                      _field_projector=lambda current, incoming: {
                          **incoming, **pause_notices.notice_fields(current, root, "task", "episode", "budget")})
    assert _owing(root) == {"task"}
    pause_notices.reconcile_pause_notices(root)
    assert len(sent) == 1 and not _owing(root)


def test_closed_generation_does_not_publish_or_acknowledge(notices):
    root, sent = notices
    _pause(root)
    pause_notices.reconcile_pause_notices(root, stop_requested=lambda: True)
    assert not sent and load_task_result(root, "task")["pause_notices"]
    pause_notices.reconcile_pause_notices(root, stop_requested=lambda: False)
    assert len(sent) == 1


def test_missing_address_never_falls_back_to_owner_main(notices):
    root, sent = notices
    write_task_result(root, "task", "running", chat_id=None)
    _pause(root)
    pause_notices.reconcile_pause_notices(root)
    assert not sent and load_task_result(root, "task")["pause_notices"]
    assert _owing(root) == {"task"}  # no destination keeps the debt


def test_worker_replica_cannot_resurrect_an_acknowledged_notice():
    from ouroboros.post_task_checkpoint import project_replica_task_result_fields
    overlay = project_replica_task_result_fields(
        {"task_id": "task", "status": "running"},
        {"pause_notices": {"pause:task:old": {"reason": "budget"}}},
    )
    assert "pause_notices" not in overlay


def test_a_pass_reads_only_owing_tasks_among_completed_history(notices, monkeypatch):
    """Two-sided: 300 completed results and a long chat history cost nothing; the owing task is served."""
    import ouroboros.task_store as task_store
    import ouroboros.task_results as results
    root, sent = notices
    for index in range(300):
        write_task_result(root, f"done{index}", "completed", chat_id=1, result="ok")
    (root / "logs").mkdir(exist_ok=True)
    with (root / "logs" / "chat.jsonl").open("a", encoding="utf-8") as handle:
        for index in range(500):
            handle.write(json.dumps({"direction": "in", "chat_id": 1, "text": f"old {index}"}) + "\n")
    monkeypatch.setattr(task_store, "list_documents", lambda *a, **k: pytest.fail("results enumerated"))
    monkeypatch.setattr(task_store, "task_facts", lambda *a, **k: pytest.fail("results enumerated"))
    monkeypatch.setattr(results, "list_task_results", lambda *a, **k: pytest.fail("results listed"))
    loaded = []
    real_load = results.load_task_result
    monkeypatch.setattr(results, "load_task_result", lambda r, tid, **k: loaded.append(tid) or real_load(r, tid, **k))
    pause_notices.reconcile_pause_notices(root)  # nothing owed: no result is opened at all
    assert not loaded and not sent
    _pause(root)
    pause_notices.reconcile_pause_notices(root)
    assert len(sent) == 1 and set(loaded) == {"task"}


def test_membership_is_the_row_and_leaves_with_the_acknowledgement_or_the_row(notices):
    """The membership is a column of the result row: it cannot exist without the result, the
    acknowledgement retires it in the same write, and a deleted row owes nothing."""
    from ouroboros.task_store import delete_document

    root, sent = notices
    _pause(root)
    assert _owing(root) == {"task"}
    pause_notices.reconcile_pause_notices(root)
    assert len(sent) == 1 and not _owing(root)
    _pause(root, episode="two")
    assert _owing(root) == {"task"}
    delete_document(root, "task")
    assert not _owing(root)
    pause_notices.reconcile_pause_notices(root)
    assert len(sent) == 1


def test_unavailable_sets_send_nothing_and_scan_nothing(notices, monkeypatch):
    import ouroboros.task_results as results
    from ouroboros import store
    root, sent = notices
    _pause(root)
    monkeypatch.setattr(store, "open_store", lambda *a, **kw: (_ for _ in ()).throw(store.StoreBusy("busy")))
    monkeypatch.setattr(results, "load_task_result", lambda *a, **k: pytest.fail("a result was read"))
    pause_notices.reconcile_pause_notices(root)
    assert not sent


def test_the_lifecycle_import_seeds_pauses_owed_by_an_older_body(tmp_path, monkeypatch):
    """An install upgraded with a pause already owed: the one-time import publishes it."""
    from ouroboros.task_results import stamp_task_result_schema

    root = tmp_path / "data"
    (root / "task_results").mkdir(parents=True)
    monkeypatch.setattr(message_bus, "DATA_DIR", root)
    row = stamp_task_result_schema({"task_id": "old", "status": "running", "chat_id": 1, "pause_notices": {
        "pause:old:one": {"reason": "budget", "confirmed_at": "2026-10-01T00:00:00+00:00"}}})
    (root / "task_results" / "old.json").write_text(json.dumps(row), encoding="utf-8")  # as a body without the store wrote it
    prepare_startup_state(root)
    assert set(obligations.members(root, "pause_notices")) == {"old"}


def test_an_authority_pause_says_it_is_technical_and_never_a_budget_limit(notices):
    root, sent = notices
    _pause(root, reason="authority")
    pause_notices.reconcile_pause_notices(root)
    assert len(sent) == 1
    text = sent[0][1]
    assert "could not read a saved decision about spending or permission to work" in text
    assert "budget limit" not in text and "Its work is saved." in text
    # Resume rereads the authority and refuses while it stays unreadable; the owner is not asked to diagnose it (#1911).
    assert text.endswith("Use Resume to check again.")
    assert "Fix the cause" not in text


def test_safety_write_pause_names_the_failure_and_manual_resume(notices):
    from ouroboros.gateway.work_status import said_works
    from ouroboros.safety_records import UNWRITABLE
    from ouroboros.work_stop import stop_presentation

    root, sent = notices
    pause = {"pause_id": "safety-write", "state": "paused", "reason": "authority", "cause": UNWRITABLE}
    set_budget_pause(root, "task", pause)
    pause_notices.reconcile_pause_notices(root)

    expected = "The task could not save a Safety objection. Use Resume to check again."
    assert [entry[1] for entry in sent] == [f"{expected} Its work is saved."]
    view = stop_presentation({"id": "task", "_budget_pause": pause})
    assert view["reason"] == {"code": "technical_pause", "text": expected}
    assert view["resumable"] and not view["waiting"]
    spoken, = said_works({"works_complete": True, "works": [
        {"name": "Test work", "activity": "paused", "because": [view["reason"]]}]})
    assert spoken["reason_parts"] == {"text": expected}


# The browser fills a press's recorded words into its translated frame by cutting this module's sentence
# (web/modules/host_notice_text.js hostSentenceText); these shared cases pin both sides. Run this module as a script
# to regenerate web/tests/fixtures/pause_notice_parity.json after an intended change of the sentence.
PARITY_FIXTURE = pathlib.Path(__file__).resolve().parents[1] / "web" / "tests" / "fixtures" / "pause_notice_parity.json"


def _pressed(actor, words, **notice):
    return {"reason": "owner", "by": {"actor": actor, "text": words, "at": "2026-11-03T12:00:00Z"}, **notice}


PARITY_CASES = (  # name, notice, the author's words as the sentence carries them (None: one exact sentence)
    ("owner_words", _pressed("owner", "По просьбе Антона: stop the export"), "По просьбе Антона: stop the export."),
    ("ouroboros_question", _pressed("ouroboros", "Is the worker free?"), "Is the worker free?"),
    ("spaced_words", _pressed("owner", "  hold\n the   release "), "hold the release."),
    ("words_quote_the_clause", _pressed("owner", "Its work is retained; Resume continues it."),
     "Its work is retained; Resume continues it."),
    ("words_and_gaps", _pressed("owner", "wait", membership_gaps={"count": 2, "rows": [{"task_id": "gone-1"}]}),
     "wait."),
    ("owner_without_words", _pressed("owner", ""), None),
    ("nobody_declared", {"reason": "owner"}, None),
    ("budget", {"reason": "budget"}, None),
    ("authority", {"reason": "authority"}, None),
    ("dispatch_read", {"reason": "authority", "cause": "dispatch_fence_unreadable"}, None),
    ("safety_write", {"reason": "authority", "cause": "safety_record_unwritable"}, None),
)


def parity_cases():
    return [{"name": name, "text": pause_notices.notice_text(notice), "words": words}
            for name, notice, words in PARITY_CASES]


def test_the_browsers_pause_cases_are_this_modules_sentences():
    """Python writes each case's sentence; its recorded words follow the head once, before the retained clause."""
    recorded = json.loads(PARITY_FIXTURE.read_text(encoding="utf-8"))["cases"]
    assert recorded == parity_cases()
    for case in recorded:
        if case["words"] is not None:
            assert f"paused this task: {case['words']} Its work is retained;" in case["text"], case


if __name__ == "__main__":  # regenerate the browser's cases after an intended change of the sentence
    PARITY_FIXTURE.write_text(json.dumps({
        "_note": "Generated by tests/test_pause_notices.py (run it as a script): pause_notices.notice_text sentences "
                 "and the recorded words web/modules/host_notice_text.js hostSentenceText fills into its frame.",
        "cases": parity_cases()}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def _repark(root, pause, **grant):
    grant = {"grant_id": "first", **grant}
    set_budget_pause(root, "task", {**pause, "state": "resume_granted", "grant": grant})
    set_budget_pause(root, "task", {**pause, "grant": {**grant, "revoked_at": "now"}})


@pytest.mark.parametrize("second_cause", [None, "owner_pause_authority_unreadable"])
@pytest.mark.parametrize("first_row", ["pending", "recorded", "acknowledged"])
def test_failed_wake_return_corrects_the_technical_notice_once(notices, second_cause, first_row):
    root, sent = notices
    pause = _pause(root, reason="authority", state="pausing")
    pause.update(state="paused", task_attempt=1, cause="dispatch_fence_unreadable", auto_resume=True)
    set_budget_pause(root, "task", pause)
    expected = []
    if first_row != "pending":
        pause_notices.reconcile_pause_notices(root, stop_requested=lambda: first_row == "recorded" and bool(sent))
        expected.append(pause_notices.notice_text(pause))
        assert "continue automatically" in expected[0] and [r["text"] for r in _rows(root)] == expected
        assert bool(obligations.members(root, "pause_notice_receipts")) == (first_row == "recorded")
    if second_cause:
        set_budget_pause(root, "task", {**pause, "state": "resumed"})
        pause.update(pause_id="two", cause=second_cause)
        set_budget_pause(root, "task", pause)
    _repark(root, pause, return_refusal="saved_work_unverified")
    [owed] = load_task_result(root, "task")["pause_notices"].values()
    if first_row != "acknowledged":
        assert owed["cause"] == "dispatch_fence_unreadable"
    if second_cause:
        # The next park cannot change the correction, even before it lands.
        _repark(root, pause, grant_id="retry", revoke_reason="restart_before_dispatch")
    expected.append(pause_notices.WAKE_RETURN_REFUSED)
    pause_notices.reconcile_pause_notices(root, stop_requested=lambda: len(sent) == len(expected))
    assert _owing(root) and obligations.members(root, "pause_notice_receipts")
    pause_notices.reconcile_pause_notices(root)
    _repark(root, pause, grant_id="again", return_refusal="saved_work_unverified")
    pause_notices.reconcile_pause_notices(root)
    rows = _rows(root)
    assert [text for _, text, _ in sent] == [r["text"] for r in rows] == expected
    assert len({r["card_row_id"] for r in rows}) == len(expected)
    assert not _owing(root) and not obligations.members(root, "pause_notice_receipts")


@pytest.mark.parametrize("grant", [
    {"revoke_reason": "saved_work_unverified"}, {"return_refusal": "another_reason"},
    {"return_refusal": "saved_work_unverified", "consumed_at": "earlier"},
])
def test_other_revocations_leave_the_automatic_notice_alone(notices, grant):
    root, sent = notices
    pause = {"pause_id": "read", "state": "paused", "reason": "authority", "task_attempt": 1,
             **pause_notices.authority_envelope("dispatch_fence_invalid")}
    set_budget_pause(root, "task", pause)
    _repark(root, pause, **grant)
    pause_notices.reconcile_pause_notices(root)
    _repark(root, pause, **grant)
    pause_notices.reconcile_pause_notices(root)
    assert [text for _, text, _ in sent] == [pause_notices.notice_text(pause)]


def test_manual_safety_repark_does_not_reword_an_earlier_read(notices):
    root, sent = notices
    pause = {"state": "paused", "reason": "authority", "task_attempt": 1}
    read = {**pause, "pause_id": "read", **pause_notices.authority_envelope("dispatch_fence_invalid")}
    manual = {**pause, "pause_id": "write", **pause_notices.authority_envelope(pause_notices.SAFETY_RECORD_UNWRITABLE)}
    set_budget_pause(root, "task", read)
    set_budget_pause(root, "task", manual)
    _repark(root, manual, return_refusal="saved_work_unverified")
    pause_notices.reconcile_pause_notices(root)
    assert {r["card_row_id"]: r["text"] for r in _rows(root)} == {
        "pause:task:authority": pause_notices.notice_text(read), "pause:task:write": pause_notices.notice_text(manual)}
    assert len(sent) == 2 and not _owing(root)


def test_technical_repark_names_the_read_and_owes_one_notice_per_work(notices):
    from ouroboros.gateway.main_decisions import owner_actions
    from ouroboros.peer_roster import _pause_fact, _queue_hold_facts

    root, sent = notices
    for episode in ("first", "second"):
        pause = {"pause_id": episode, "state": "paused", "reason": "authority",
                 "rail": "control_authority_unreadable", "cause": "dispatch_fence_unreadable"}
        set_budget_pause(root, "task", pause)
        pause_notices.reconcile_pause_notices(root)
    assert len(sent) == 1 and "stopped for spending" in sent[0][1] and "continue automatically" in sent[0][1]
    waits = [_pause_fact(pause, {})]
    projected = _queue_hold_facts({"id": "task", "_budget_pause": pause}, {}, waits)
    assert [fact["kind"] for fact in waits + projected] == ["authority"]
    assert projected[0]["cause"] == pause["cause"]
    activity = {"phase": "budget_paused", "can_resume": True, "live": False}
    assert owner_actions({**activity, "pause_cause": "authority"}) == ({}, False)
    assert owner_actions({**activity, "pause_cause": "owner"}) == ({}, True)


@pytest.mark.parametrize("order", [("automatic", "manual"), ("manual", "automatic")])
def test_manual_safety_write_notice_has_its_own_episodes(notices, monkeypatch, order):
    root, sent = notices
    types = {"automatic": "dispatch_fence_unreadable", "manual": pause_notices.SAFETY_RECORD_UNWRITABLE}

    def park(episode, kind):
        set_budget_pause(root, "task", {"pause_id": episode, "state": "paused", "reason": "authority",
                                       "cause": types[kind], "auto_resume": kind == "automatic",
                                       "reason_text": "PRIVATE TEST DETAIL"})

    for kind in order:
        park(kind, kind)
    # Both notices are owed even if neither has landed yet. Lose one acknowledgement after append.
    with monkeypatch.context() as patch:
        # A raised ack leaves the receipt intact for the next maintenance pass.
        def failed_ack(*_):
            raise OSError("synthetic acknowledgement failure")

        patch.setattr(pause_notices, "_acknowledge", failed_ack)
        pause_notices.reconcile_pause_notices(root)
    pause_notices.reconcile_pause_notices(root)
    park("another-read", "automatic")
    park("another-write", "manual")
    park("another-write", "manual")
    pause_notices.reconcile_pause_notices(root)

    recorded = {row["card_row_id"]: row["text"] for row in _rows(root)}
    assert len(sent) == len(recorded) == 3
    assert "continue automatically" in recorded["pause:task:authority"]
    assert recorded["pause:task:manual"] == recorded["pause:task:another-write"]
    assert "Use Resume" in recorded["pause:task:manual"]
    assert all("PRIVATE TEST DETAIL" not in text for text in recorded.values())
    assert not _owing(root) and not obligations.members(root, "pause_notice_receipts")


def test_cap_exhausted_error_separates_the_works_own_cap_from_an_independent_fence():
    """The typed refusal follows what the money snapshot shows binds: the work's own cap (amended
    or not) keeps the conversational remedy; a fence of another provenance never claims it."""
    from ouroboros.pause_notices import RESUME_REFUSAL_WORDS, cap_exhausted_error

    def axis(source, group=False):
        return {"binding_axis": "group" if group else "root",
                "root_axis": (None if group else {"limit_usd": 5.0, "source": source}),
                "group_axis": ({"limit_usd": 5.0, "source": source} if group
                               else {"limit_usd": 5.0, "source": "initial_task_admission"})}
    # The work's own ordinary cap on either axis, and its raised record, keep the amendable refusal.
    for money in (axis(""), axis("", group=True), axis("initial_task_admission", group=True),
                  axis("work_cap"), axis("work_cap", group=True)):
        assert cap_exhausted_error(money) == "root_hard_cap_exhausted"
    # A fence of another provenance is a different limit, on either axis.
    assert cap_exhausted_error(axis("producer")) == "independent_cap_exhausted"
    assert cap_exhausted_error(axis("review_envelope", group=True)) == "independent_cap_exhausted"
    # The caller that knows which axis's tree was exhausted reads that axis's own source.
    mixed = {"binding_axis": "root", "root_axis": {"limit_usd": 5.0, "source": "producer"},
             "group_axis": {"limit_usd": 5.0, "source": "initial_task_admission"}}
    assert cap_exhausted_error(mixed, axis="group") == "root_hard_cap_exhausted"
    # Nothing readable keeps the ordinary refusal — the common per-task cap.
    assert cap_exhausted_error({}) == "root_hard_cap_exhausted"
    assert cap_exhausted_error(None) == "root_hard_cap_exhausted"
    assert cap_exhausted_error({"binding_axis": None}) == "root_hard_cap_exhausted"
    # Finite local root cap inside an originally unlimited group is independent (work_cap_unlimited).
    assert cap_exhausted_error({"binding_axis": "root", "root_axis": {"limit_usd": 5.0, "source": ""},
                                "group_axis": {"limit_usd": None, "source": "initial_task_admission"}}) == "independent_cap_exhausted"
    # Refusals carry owner words; non-amendable refusals never tell the user set_task_cost_cap raises it now.
    assert "set_task_cost_cap does not raise it" in RESUME_REFUSAL_WORDS["independent_cap_exhausted"]
    assert "reconciliation is pending" in RESUME_REFUSAL_WORDS["work_cap_reconcile_pending"]
    assert "set_task_cost_cap" in RESUME_REFUSAL_WORDS["root_hard_cap_exhausted"]
