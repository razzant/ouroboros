"""The Done card follows the answer: the outbox's own debt gates it (owner Fork 2, 20:48).

``owed`` for any pending model final, Stop/reap salvage receipt or cascade digest
holds the card. A delivery warning and its saved copy belong to the evidenced
answer and chat. Unbound failures stay visible as task facts. The two writers
that used to write their terminal row before owing the salvage answer (pending-deadline
expiry, running cancel) now owe first, so a settle landing between the write
and the registration sees "not yet", never a card without the answer.
"""
from __future__ import annotations

from tests import _dialogue as dialogue_test

import json
import pathlib
import queue as stdqueue
import types
from collections import deque

import pytest

from ouroboros import cancel_intents as ci
from ouroboros.task_results import STATUS_RUNNING, load_task_result, write_task_result
from ouroboros.terminal_projection import (
    SETTLEMENT_DEFERRED, SETTLEMENT_NONE, SETTLEMENT_SETTLED, settle_terminal_projection,
)
from ouroboros.utils import append_jsonl
from supervisor import events_chat_delivery as delivery
from supervisor import terminal_delivery as td
from tests._cancel_intents_shared import _LiveProc, _reap_spawned_live_procs, _seed_llm_response  # noqa: F401 - autouse reaper
from tests._cancel_intents_shared import qenv as _qenv

# The fixture is requested by name as a test parameter, so it is re-bound through a
# module attribute (a direct import that reappears as a parameter is an F811 under ruff).
qenv = _qenv
from tests.test_pending_execution_deadlines import add_task, clock, host  # noqa: F401 - the real deadline lane


class _Q:
    def __init__(self):
        self.events = []

    def put(self, evt):
        self.events.append(evt)


def _ctx(root, sent):
    def send(chat, text, **kw):
        sent.append((chat, text))
        append_jsonl(root / "logs" / "chat.jsonl", {"ts": "2026-10-15T00:00:00Z", "chat_id": chat, "text": text,
                                                     "task_id": kw.get("task_id"), "direction": "system"})

    return types.SimpleNamespace(DRIVE_ROOT=root, RUNNING={}, append_jsonl=append_jsonl,
                                 EVENT_Q=stdqueue.Queue(), send_with_budget=send)


def _chat_rows(root):
    path = root / "logs" / "chat.jsonl"
    return [row for row in map(json.loads, filter(str.strip, dialogue_test.log_text(path).splitlines()))]


def _terminal_rows(root, tid):
    return [row for row in _chat_rows(root) if row.get("summary_id") == f"task-terminal:{tid}"]


@pytest.fixture(autouse=True)
def _fresh_dedupe(monkeypatch):
    monkeypatch.setattr(delivery, "_DELIVERED_MESSAGE_IDS", deque(maxlen=256))


# ------------------------------------------------------------------ the six-case matrix (VERIFY_DELIVERY step 2)

@pytest.mark.parametrize("status,result,origin", [
    ("cancelled", "Running task cancelled and worker terminated.", ""),          # task_lifecycle running cancel
    ("failed", "The explicit task deadline elapsed before worker dispatch.", ""),  # queue_timeouts pending deadline
    ("cancelled", "Rewrote the atlas builder and reran the suite.", "host_salvage"),  # salvage-text root
])
def test_a_host_terminal_root_with_a_delivered_salvage_receipt_publishes_its_card(tmp_path, status, result, origin):
    """DEL-1: the receipt hashes its own framed lines, never the stored prose; once it is
    delivered nothing is owed, so the card is published (the candidate held it forever)."""
    tid = "root-host-1"
    write_task_result(tmp_path, tid, status, _terminal_observed=True, chat_id=7, result=result,
                      **({"terminal_origin": origin} if origin else {}))
    queue = _Q()
    assert td.deliver_unreviewed_salvage(tmp_path, {"chat_id": 7}, tid, outcome=status,
                                         salvaged_text="Partial work: rewrote X.", preserved_path="",
                                         settled_status=status, event_queue=queue) is True
    (evt,) = queue.events
    assert evt["delivery_id"].startswith(f"final:{tid}:")
    assert evt["delivery_id"] != td.delivery_id_for(tid, result)  # the receipt hashes its own lines
    assert td.terminal_answer_receipts(tmp_path, tid)["state"] == "owed"
    assert settle_terminal_projection(tmp_path, tid) == SETTLEMENT_DEFERRED, "owed: the card waits"
    sent = []
    delivery._handle_send_message(evt, _ctx(tmp_path, sent))
    assert sent and td.terminal_answer_receipts(tmp_path, tid)["state"] == "delivered"
    # The delivery ack re-entered the settle owner: the card is already published.
    assert isinstance(load_task_result(tmp_path, tid).get("canonical_terminal_projection"), dict)
    assert settle_terminal_projection(tmp_path, tid) == SETTLEMENT_NONE, "nothing left to settle"
    rows = _chat_rows(tmp_path)
    (card,) = _terminal_rows(tmp_path, tid)
    assert rows.index(card) > rows.index(next(row for row in rows if row.get("text") == evt["text"]))


def test_a_new_owed_primary_is_not_masked_by_an_older_delivered_receipt(tmp_path):
    """Owner 20:48: an old or technical receipt must not hide a NEW owed answer (natural order:
    the primary is registered owed BEFORE the terminal write)."""
    tid = "root-old-receipt"
    old = {"type": "send_message", "chat_id": 1, "task_id": tid, "text": "Earlier technical notice.",
           "delivery_id": td.delivery_id_for(tid, "Earlier technical notice.")}
    assert td.register_delivery(tmp_path, old["delivery_id"], emitted=old)
    new = {"type": "send_message", "chat_id": 1, "task_id": tid, "text": "Current primary answer.",
           "delivery_id": td.delivery_id_for(tid, "Current primary answer.")}
    assert td.register_pending_delivery(tmp_path, new)
    write_task_result(tmp_path, tid, "completed", _terminal_observed=True, chat_id=1, result="Current primary answer.")
    assert td.terminal_answer_receipts(tmp_path, tid)["state"] == "owed"
    assert settle_terminal_projection(tmp_path, tid) == SETTLEMENT_DEFERRED
    assert _terminal_rows(tmp_path, tid) == []          # Done held while the primary is owed
    assert td.register_delivery(tmp_path, new["delivery_id"], emitted=new)
    assert settle_terminal_projection(tmp_path, tid) == SETTLEMENT_SETTLED
    assert len(_terminal_rows(tmp_path, tid)) == 1      # and published once it is delivered


@pytest.mark.parametrize(("ended", "facts_attempt"), [("observed", 2), ("unrecorded", 2), ("observed", 1)],
                         ids=["own-clock", "no-clock", "other-attempt"])
def test_the_visible_facts_row_waits_for_the_owed_answer_then_carries_the_proven_end(tmp_path, ended, facts_attempt):
    """While the primary is owed the facts row holds: finalizing, no end, no status. The acknowledgement alone
    releases it (the card may still be unpublished): the same attempt's row is final and carries the stored end.
    An unrecorded end stays unknown, and another attempt's row keeps only its own reading beside it."""
    import asyncio

    from ouroboros.gateway.history import make_chat_history_endpoint
    from ouroboros.post_task_synthesis import _record_task_facts

    tid = "root-owed-clock"
    owed = {"type": "send_message", "chat_id": 1, "task_id": tid, "text": "Current primary answer.",
            "delivery_id": td.delivery_id_for(tid, "Current primary answer.")}
    assert td.register_pending_delivery(tmp_path, owed)
    stored = write_task_result(tmp_path, tid, "completed", _terminal_observed=ended == "observed", chat_id=1,
                               task_attempt=2, result="Current primary answer.")
    assert settle_terminal_projection(tmp_path, tid) == SETTLEMENT_DEFERRED and _terminal_rows(tmp_path, tid) == []
    task = {"id": tid, "chat_id": 1, "_attempt": facts_attempt}
    _record_task_facts(types.SimpleNamespace(drive_root=tmp_path), task, {"rounds": 3}, {"tool_calls": []},
                       tmp_path / "logs")

    def facts_row():  # a fresh page read each time: the card's truth is read, never cached
        request = types.SimpleNamespace(query_params={"chat_id": "1"})
        response = asyncio.run(make_chat_history_endpoint(tmp_path)(request))
        assert response.status_code == 200
        [row] = [r for r in json.loads(response.body)["messages"]
                 if r.get("task_id") == tid and r.get("system_type") == "task_summary"]
        assert row["task_attempt"] == facts_attempt
        return row

    held = facts_row()  # owed: no clock and no status, not Done
    assert held["outcome_final"] is False and "task_terminal_status" not in held and "terminal_time" not in held
    assert held["task_phase"] == ("finalizing" if facts_attempt == 2 else "unfinished")
    assert td.register_delivery(tmp_path, owed["delivery_id"], emitted=owed)  # only the acknowledgement, no settle
    assert td.terminal_answer_receipts(tmp_path, tid)["state"] != "owed" and _terminal_rows(tmp_path, tid) == []
    row = facts_row()  # delivered: the proven end shows whether or not the card is out yet
    if facts_attempt == 2:
        assert row["outcome_final"] is True and row["task_terminal_status"] == "completed"
        assert row.get("task_phase") != "finalizing"
    else:
        assert "task_terminal_status" not in row
    if (ended, facts_attempt) == ("observed", 2):
        assert row["terminal_time"] == stored["terminal_time"]
        assert row["terminal_time"]["source"] == "executor_terminal"
    else:
        assert "terminal_time" not in row
    if facts_attempt == 1:  # the stored end stays with its own attempt, beside this row
        assert row["current_outcome"]["terminal_time"] == stored["terminal_time"]


def test_an_unreadable_registry_publishes_the_card_instead_of_hiding_it(tmp_path):
    """DEL-2: unknown is a disclosed state, never an indefinite hold (owner: «неизвестная доставка честно»)."""
    tid = "root-corrupt-registry"
    write_task_result(tmp_path, tid, "completed", _terminal_observed=True, chat_id=1, result="Answer.")
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    (tmp_path / "state" / "terminal_deliveries.json").write_text("{corrupt", encoding="utf-8")
    assert td.terminal_answer_receipts(tmp_path, tid).get("registry") == "unreadable"
    assert settle_terminal_projection(tmp_path, tid) == SETTLEMENT_SETTLED
    assert len(_terminal_rows(tmp_path, tid)) == 1


def test_a_task_without_any_terminal_message_keeps_its_plain_card(tmp_path):
    """No debt known (nothing owed, nothing delivered): the card is published as before."""
    tid = "root-no-message"
    write_task_result(tmp_path, tid, "completed", _terminal_observed=True, chat_id=1, result="Answer.")
    assert td.terminal_answer_receipts(tmp_path, tid)["state"] == "unknown"
    assert settle_terminal_projection(tmp_path, tid) == SETTLEMENT_SETTLED
    (row,) = _terminal_rows(tmp_path, tid)
    assert row["outcome_phase"] == "done" and "terminal_delivery" not in row


# ------------------------------------------------------------------ the id families the debt covers (Astra R4)

def test_a_stop_episode_answer_is_owed_until_its_actual_send(tmp_path):
    """Astra R4: an owner Stop with an active intent mints ``cancel:<tid>:<request_id>`` — the only
    rescued paragraph rides it, so it is terminal-message debt, not an unknown."""
    tid = "stop-answer"
    write_task_result(tmp_path, tid, "running", result="working", chat_id=4)
    intent = ci.request_cancel(tmp_path, tid)
    event = td.build_unreviewed_salvage_event(
        tmp_path, {"chat_id": 4}, tid, outcome="cancelled",
        salvaged_text="the only rescued paragraph", settled_status="cancelled")
    assert event["delivery_id"] == "cancel:stop-answer:" + intent["request_id"]
    assert td._TERMINAL_ANSWER_ID.fullmatch(event["delivery_id"]) is None, "exact-bytes evidence stays narrow"
    assert td.register_pending_delivery(tmp_path, event) is True
    assert td.terminal_answer_receipts(tmp_path, tid)["state"] == "owed"
    write_task_result(tmp_path, tid, "cancelled", _terminal_observed=True, chat_id=4, result="stopped")
    assert settle_terminal_projection(tmp_path, tid) == SETTLEMENT_DEFERRED
    sent = []
    delivery._handle_send_message(event, _ctx(tmp_path, sent))
    assert sent == [(4, event["text"])]
    receipts = td.terminal_answer_receipts(tmp_path, tid)
    assert receipts["state"] == "unknown" and receipts["unverified_delivery_ids"] == [event["delivery_id"]]
    assert settle_terminal_projection(tmp_path, tid) == SETTLEMENT_NONE, "the ack already published the card"
    rows = _chat_rows(tmp_path)
    (card,) = _terminal_rows(tmp_path, tid)
    assert rows.index(card) > rows.index(next(row for row in rows if row.get("text") == event["text"]))


def test_a_cascade_digest_is_debt_while_custody_notice_main_mirror_and_incident_rows_are_not(tmp_path):
    tid = "cascade-root"
    for did in (f"cascade:{tid}:ci_1234",):
        assert td.register_pending_delivery(tmp_path, {"type": "send_message", "chat_id": 1, "task_id": tid,
                                                       "text": "digest", "delivery_id": did})
    assert td.terminal_answer_receipts(tmp_path, tid)["state"] == "owed"
    assert td.register_delivery(tmp_path, f"cascade:{tid}:ci_1234")
    assert td.terminal_answer_receipts(tmp_path, tid)["state"] == "unknown"
    final = td.delivery_id_for(tid, "answer")
    for did in (final + ":custody_notice", final + ":terminal_incident", f"project-completion:{tid}",
                f"cancel:{tid}:ci_1:notice", f"merge-receipt:{tid}:2"):
        assert td.register_pending_delivery(tmp_path, {"type": "send_message", "chat_id": 1, "task_id": tid,
                                                       "text": "row", "delivery_id": did})
    assert td.terminal_answer_receipts(tmp_path, tid)["state"] == "unknown", "only the answer families are debt"
    assert td.terminal_answer_receipts(tmp_path, tid)["owed_delivery_ids"] == []


# ------------------------------------------------------------------ the writers owe BEFORE their terminal row

def test_running_cancel_owes_the_salvage_before_its_terminal_row_and_the_card_follows_the_answer(qenv, monkeypatch):
    """A settle landing right after the cancelled row is written sees "not yet": the salvage
    is already owed. After the real send the card is published behind the salvage paragraph."""
    order: list = []
    real_register = td.register_pending_delivery
    monkeypatch.setattr(
        "supervisor.terminal_delivery.register_pending_delivery",
        lambda root, evt, **kw: order.append(("owed", str(evt.get("delivery_id") or ""))) or real_register(root, evt, **kw),
    )
    from ouroboros import task_results as tr

    real_write = tr.write_task_result
    probes: list = []
    probing: list = []
    task_id = "owed-before-row"

    def write_then_probe(root, tid, status, **kwargs):
        stored = real_write(root, tid, status, **kwargs)
        if tid == task_id and status == "cancelled" and not probing:
            probing.append(True)
            order.append(("write", status))
            # The exact window the old order left open: terminal row written, salvage not yet owed.
            probes.append(settle_terminal_projection(qenv.drive, task_id))
        return stored

    monkeypatch.setattr("ouroboros.task_results.write_task_result", write_then_probe)
    monkeypatch.setattr(qenv.q, "_emit_cancel_task_done", lambda *_a, **_kw: None)
    task = {"id": task_id, "chat_id": 9, "_attempt": 2}
    proc = _LiveProc()
    qenv.workers.WORKERS[0] = types.SimpleNamespace(wid=0, proc=proc, busy_task_id=task_id, reaping=False)
    qenv.q.RUNNING[task_id] = {"task": task, "worker_id": 0, "attempt": 2}
    earlier = "Earlier attempt's intermediate draft."
    _seed_llm_response(qenv.drive, task_id, earlier)  # legacy manifest; the retry saved no response
    real_write(qenv.drive, task_id, STATUS_RUNNING, result="working", chat_id=9, task_attempt=2)
    intent = ci.request_cancel(qenv.drive, task_id, reason="stop")
    try:
        assert qenv.tl.cancel_task_custody(task_id) == qenv.tl.CANCEL_CANCELLED
    finally:
        proc.terminate()
    expected = f"cancel:{task_id}:{intent['request_id']}"
    assert order.index(("owed", expected)) < order.index(("write", "cancelled")), order
    assert probes == [SETTLEMENT_DEFERRED], "a settle between the row and the send sees the debt"
    assert _terminal_rows(qenv.drive, task_id) == []
    (owed,) = [row for row in td.pending_deliveries(qenv.drive) if row["delivery_id"] == expected]
    assert "This saved task text may come from an earlier attempt.\n\n" + earlier in owed["text"]
    stored = load_task_result(qenv.drive, task_id)
    assert stored["status"] == "cancelled" and stored["cancel_receipt"]["delivery_id"] == expected
    assert stored.get("terminal_origin") != "model_final"
    assert "may be from an earlier attempt; not a final answer):\n" + earlier in stored["result"]
    assert pathlib.Path(stored["cancel_receipt"]["salvage"]["path"]).read_text(encoding="utf-8") == earlier
    sent = []
    delivery._handle_send_message({**owed, "type": "send_message"}, _ctx(qenv.drive, sent))
    assert sent == [(9, owed["text"])]
    assert settle_terminal_projection(qenv.drive, task_id) == SETTLEMENT_NONE, "the ack already published the card"
    rows = _chat_rows(qenv.drive)
    (card,) = _terminal_rows(qenv.drive, task_id)
    assert rows.index(card) > rows.index(next(row for row in rows if row.get("text") == owed["text"]))
    assert card["outcome_phase"] == "cancelled"


def test_pending_deadline_expiry_owes_the_salvage_before_its_terminal_row(host, clock, monkeypatch):  # noqa: F811
    """The queue_timeouts writer: the deadline salvage is owed before the failed row exists;
    a settle right after the write defers; the card follows the delivered salvage."""
    from supervisor import queue
    from ouroboros import task_results as tr

    task = add_task(host, clock)
    order: list = []
    real_register = td.register_pending_delivery
    monkeypatch.setattr(
        "supervisor.terminal_delivery.register_pending_delivery",
        lambda root, evt, **kw: order.append(("owed", str(evt.get("delivery_id") or ""))) or real_register(root, evt, **kw),
    )
    real_write = tr.write_task_result
    probes: list = []
    probing: list = []

    def write_then_probe(root, tid, status, **kwargs):
        stored = real_write(root, tid, status, **kwargs)
        if tid == "pending" and status == "failed" and not probing:
            probing.append(True)
            order.append(("write", "failed"))
            probes.append(settle_terminal_projection(host.root, "pending"))
        return stored

    monkeypatch.setattr("ouroboros.task_results.write_task_result", write_then_probe)
    clock.now[0] += 100
    queue.enforce_task_timeouts()
    clock.reap()
    assert task not in host.pending
    owed_at = next(index for index, item in enumerate(order) if item[0] == "owed")
    assert owed_at < order.index(("write", "failed")), order
    assert probes == [SETTLEMENT_DEFERRED]
    assert _terminal_rows(host.root, "pending") == []
    (owed,) = td.pending_deliveries(host.root)
    assert owed["task_id"] == "pending" and owed["delivery_id"].startswith("final:pending:")
    sent = []
    delivery._handle_send_message({**owed, "type": "send_message"}, _ctx(host.root, sent))
    assert sent == [(1, owed["text"])]
    assert settle_terminal_projection(host.root, "pending") == SETTLEMENT_NONE, "the ack already published the card"
    rows = _chat_rows(host.root)
    (card,) = _terminal_rows(host.root, "pending")
    assert rows.index(card) > rows.index(next(row for row in rows if row.get("text") == owed["text"]))
    assert card["outcome_phase"] == "cancelled"


def test_no_debt_and_no_readiness_settles_nothing(tmp_path):
    assert settle_terminal_projection(tmp_path, "never-stored") == SETTLEMENT_NONE


# ------------------------------------------------------------------ honest delivery state ON the card (owner 20:48)

def test_an_unreadable_registry_card_says_delivery_could_not_be_confirmed(tmp_path):
    """DEL-2 rendering: the sixth case of the matrix. The warning is row-level only."""
    tid = "root-corrupt-registry-2"
    write_task_result(tmp_path, tid, "completed", _terminal_observed=True, chat_id=1, result="Answer.")
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    (tmp_path / "state" / "terminal_deliveries.json").write_text("{corrupt", encoding="utf-8")
    assert settle_terminal_projection(tmp_path, tid) == SETTLEMENT_SETTLED
    (row,) = _terminal_rows(tmp_path, tid)
    assert row["outcome_phase"] == "warn" and row["outcome"] == "Done with warnings"
    assert row["terminal_delivery"] == {"state": "unknown", "registry": "unreadable"}
    assert row["outcome_axes"]["objective"]["warning"] == "terminal_delivery_unknown"
    assert row["reason_detail"] == (
        "Delivery of the final answer could not be confirmed because the delivery registry could not be read. "
        "The result is in task details.")
    assert row["reason_detail"] in row["text"]
    stored = load_task_result(tmp_path, tid)
    assert "warning" not in (stored.get("outcome_axes") or {}).get("objective", {}), "no durable change to the task's axes"
    assert "terminal_delivery" not in stored


def test_an_exhausted_delivery_is_shown_with_its_saved_copy_and_a_late_receipt_clears_the_mark(tmp_path, monkeypatch):
    notices: list = []
    monkeypatch.setattr("supervisor.message_bus.send_with_budget",
                        lambda chat_id, text, **kw: notices.append((chat_id, text, kw)))
    tid = "root-exhausted"
    event = {"type": "send_message", "chat_id": 9, "task_id": tid, "text": "the answer nobody confirmed",
             "delivery_id": td.delivery_id_for(tid, "the answer nobody confirmed")}
    assert td.register_pending_delivery(tmp_path, event)
    write_task_result(tmp_path, tid, "completed", _terminal_observed=True, chat_id=9, result="the answer nobody confirmed")
    assert settle_terminal_projection(tmp_path, tid) == SETTLEMENT_DEFERRED, "owed holds the card"
    # Exhaustion is a transition inside the registry: the payload stays, the copy is preserved,
    # the disclosure is supervisor-owned (this test is the supervisor), and the held card settles.
    for _ in range(td._PENDING_MAX_REPLAYS):
        assert td.record_replay_dispatch(tmp_path, event["delivery_id"])  # transport entered; receipt unknown
    (owed,) = td.pending_deliveries(tmp_path)
    td._retire_exhausted(tmp_path, [owed])
    receipts = td.terminal_answer_receipts(tmp_path, tid)
    assert receipts["state"] == "exhausted" and td.pending_deliveries(tmp_path) == []
    (mark,) = receipts["exhausted"]
    assert mark["text"] == "the answer nobody confirmed" and mark["reason"] == "replay_exhausted"
    assert mark["attempts"] == td._PENDING_MAX_REPLAYS and mark["preserved_path"].endswith(".txt")
    (notice,) = notices
    assert notice[0] == 9 and "was not confirmed" in notice[1] and notice[2]["system_type"] == "terminal_incident"
    (card,) = _terminal_rows(tmp_path, tid)
    assert card["outcome_phase"] == "warn" and card["terminal_delivery"] == {
        "state": "exhausted", "delivery_id": event["delivery_id"], "chat_id": 9, "preserved_path": mark["preserved_path"]}
    assert card["reason_detail"] == ("Sending the final answer was not confirmed after the delivery attempts "
                                     f"ran out; a copy of the answer is saved at {mark['preserved_path']}.")
    # The queued original lands after all: the real receipt retires only that id's mark.
    sent = []
    delivery._handle_send_message(event, _ctx(tmp_path, sent))
    assert sent == [(9, event["text"])]
    receipts = td.terminal_answer_receipts(tmp_path, tid)
    assert receipts["state"] == "delivered" and receipts["exhausted"] == []


@pytest.mark.parametrize(("chat", "destination", "attempt", "binding"), [
    (0, 0, 1, "current"), (0, 7, 1, "different"), (7, 0, 1, "different"),
    (None, 0, 1, "unbound"), (0, None, 1, "unbound"), (7, 7, 2, "different"),
])
def test_published_delivery_uses_the_recorded_attempt_and_address(tmp_path, monkeypatch, chat, destination, attempt, binding):
    tid, words = "source-address", "Answer"
    event = {"task_id": tid, "chat_id": destination, "progress_meta": {"task_attempt": attempt},
             "text": words, "delivery_id": td.delivery_id_for(tid, words)}
    assert td.register_pending_delivery(tmp_path, event)
    with monkeypatch.context() as worker:
        worker.setattr("ouroboros.utils.in_worker_process", lambda: True)
        td._retire_exhausted(tmp_path, [event])
    [failure] = td.terminal_answer_receipts(tmp_path, tid)["exhausted"]
    path = failure["preserved_path"]
    assert path
    write_task_result(tmp_path, tid, "completed", _terminal_observed=True, chat_id=chat, result=words, task_attempt=1)
    assert settle_terminal_projection(tmp_path, tid) == SETTLEMENT_SETTLED
    [card] = _terminal_rows(tmp_path, tid)
    if binding == "current":
        assert card["terminal_delivery"] == {"state": "exhausted", "delivery_id": event["delivery_id"],
                                             "chat_id": 0, "preserved_path": path}
    elif binding == "different":
        assert "terminal_delivery" not in card
    else:
        assert card["terminal_delivery"] == {"state": "exhausted", "scope": "task"}
    for detail in (card["text"], card["completion_notice"]["detail"]):
        assert (path in detail) is (binding == "current")
        assert ("affected answer is unknown" in detail) is (binding == "unbound")


@pytest.mark.parametrize("child", [False, True], ids=["root", "restarted-child"])
def test_exact_unconfirmed_first_send_says_so_with_the_saved_answer(tmp_path, child):
    from ouroboros.late_review_marks import current_outcome
    from ouroboros.terminal_outbox import retain_unconfirmed_first
    from ouroboros.terminal_projection import current_answer_delivery
    from supervisor.progress_delivery import child_delivery_disposition

    tid, words, attempt, chat = "unconfirmed-answer", "An answer we still have.", 7, 9
    event = {"type": "send_message", "chat_id": chat, "task_id": tid, "text": words,
             "task_attempt": attempt, "delivery_id": td.delivery_id_for(tid, words)}
    child_facts = {"parent_task_id": "parent", "root_task_id": "parent", "delegation_role": "subagent"} if child else {}
    if child:
        event["child_completion"] = {"task_attempt": attempt, "chat_id": chat}
    assert td.register_pending_delivery(tmp_path, event)
    write_task_result(tmp_path, tid, "completed", _terminal_observed=True, chat_id=chat,
                      result=words, task_attempt=attempt, terminal_origin="model_final", **child_facts)
    saved, mark, evicted = retain_unconfirmed_first(tmp_path, event)
    assert saved and mark["attempts"] == 0 and evicted == []
    td._disclose_exhausted_delivery(tmp_path, mark, reason=td.FIRST_SEND_UNCONFIRMED, may_send=lambda: False)
    registry = td._read_registry(tmp_path)
    path = registry["exhausted"][event["delivery_id"]]["preserved_path"]
    assert pathlib.Path(path).read_text(encoding="utf-8") == words
    expected = {"state": "exhausted", "delivery_id": event["delivery_id"], "chat_id": chat,
                "preserved_path": path, "reason": td.FIRST_SEND_UNCONFIRMED}
    stored = load_task_result(tmp_path, tid)
    assert current_outcome(stored, expected)["terminal_delivery"] == expected
    assert "reason" not in current_outcome(stored, {**expected, "reason": "outbox_capacity"})["terminal_delivery"]
    if child:
        assert child_delivery_disposition(registry, event, root=tmp_path) == expected  # the copy is byte-checked there
        assert child_delivery_disposition(registry, {**event, "task_attempt": attempt + 1}) == {"state": "unknown"}
        td._kept_send_facts(tmp_path)  # Restart continuation from the existing outbox locator
    else:
        assert settle_terminal_projection(tmp_path, tid) == SETTLEMENT_SETTLED
    (card,) = _terminal_rows(tmp_path, tid)
    assert card["terminal_delivery"] == expected
    assert card["reason_detail"] == ("The first attempt to send the final answer could not be confirmed"
                                     f"; a copy of the answer is saved at {path}.")
    assert "attempts ran out" not in card["text"]
    td._registry_path(tmp_path).unlink()
    assert current_answer_delivery(tmp_path, load_task_result(tmp_path, tid), destination_chat_id=chat) == expected


def _detail(root, tid):
    """``GET /api/tasks/<id>``: the record a card closes from when it missed its repaint frame."""
    from ouroboros.gateway.tasks import _task_get_response

    response = _task_get_response(types.SimpleNamespace(
        path_params={"task_id": tid}, app=types.SimpleNamespace(state=types.SimpleNamespace(drive_root=root))))
    assert response.status_code == 200, response.body
    return json.loads(response.body)


def test_the_task_detail_holds_a_card_for_its_owed_answer_then_states_the_exhausted_delivery(tmp_path, monkeypatch):
    """A card closed from the detail says what the published card says. While the answer is owed the detail reads
    finalizing; once the replays ran out it carries the card's delivery (saved copy included) and its warning beside
    the stored axes, which keep no trace of it."""
    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda *_a, **_k: None)  # the exhaustion's notice
    tid, words = "root-detail-exhausted", "the answer nobody confirmed"
    event = {"type": "send_message", "chat_id": 9, "task_id": tid, "text": words,
             "delivery_id": td.delivery_id_for(tid, words)}
    assert td.register_pending_delivery(tmp_path, event)
    write_task_result(tmp_path, tid, "completed", _terminal_observed=True, chat_id=9, result=words)
    assert settle_terminal_projection(tmp_path, tid) == SETTLEMENT_DEFERRED, "owed holds the card"
    held = _detail(tmp_path, tid)
    assert held["task_phase"] == "finalizing" and "terminal_delivery" not in held
    for _ in range(td._PENDING_MAX_REPLAYS):
        assert td.record_replay_dispatch(tmp_path, event["delivery_id"])
    (owed,) = td.pending_deliveries(tmp_path)
    td._retire_exhausted(tmp_path, [owed])
    (mark,) = td.terminal_answer_receipts(tmp_path, tid)["exhausted"]
    (card,) = _terminal_rows(tmp_path, tid)
    detail = _detail(tmp_path, tid)
    assert detail["terminal_delivery"] == card["terminal_delivery"] == {
        "state": "exhausted", "delivery_id": event["delivery_id"], "chat_id": 9, "preserved_path": mark["preserved_path"]}
    assert "terminal_delivery_exhausted" in detail["outcome_axes"]["objective"]["warnings"]
    assert "task_phase" not in detail
    assert "terminal_delivery_exhausted" not in json.dumps(load_task_result(tmp_path, tid).get("outcome_axes") or {})


def test_the_task_detail_names_only_the_task_when_the_exhausted_answer_is_unidentified(tmp_path, monkeypatch):
    """No address binds the saved answer to this task (as on its card): the detail says only that this task's
    delivery is unconfirmed, without an id or a copy, and warns."""
    tid, words = "source-address", "Answer"
    event = {"task_id": tid, "chat_id": 0, "progress_meta": {"task_attempt": 1}, "text": words,
             "delivery_id": td.delivery_id_for(tid, words)}
    assert td.register_pending_delivery(tmp_path, event)
    with monkeypatch.context() as worker:
        worker.setattr("ouroboros.utils.in_worker_process", lambda: True)
        td._retire_exhausted(tmp_path, [event])
    write_task_result(tmp_path, tid, "completed", _terminal_observed=True, chat_id=None, result=words, task_attempt=1)
    detail = _detail(tmp_path, tid)
    assert detail["terminal_delivery"] == {"state": "exhausted", "scope": "task"}
    assert "terminal_delivery_exhausted" in detail["outcome_axes"]["objective"]["warnings"]
    assert "task_phase" not in detail


@pytest.mark.parametrize("case", ["owed", "earlier-attempt", "delivered", "no-debt"])
def test_a_child_owes_its_exact_answer_over_a_restart_before_it_reads_done(tmp_path, case):
    """The outbox keeps a child's answer and its summary (``child_completion``) over a Restart: until the answer is
    sent, the page view (history) and the detail say finalizing, never done. Another attempt's debt, an acknowledged
    answer and no debt at all leave it closed."""
    from ouroboros.terminal_projection import terminal_answer_page_view

    tid, attempt = "child-owed", 7
    owed_attempt = attempt - 1 if case == "earlier-attempt" else attempt
    words = f"The sample is intact (attempt {owed_attempt})."
    event = {"type": "send_message", "chat_id": 1, "task_id": tid, "text": words, "task_attempt": owed_attempt,
             "delivery_id": td.delivery_id_for(tid, words),
             "child_completion": {"task_attempt": owed_attempt, "chat_id": 1}}
    if case != "no-debt":
        assert td.register_pending_delivery(tmp_path, event)
    write_task_result(tmp_path, tid, "completed", _terminal_observed=True, chat_id=1, task_attempt=attempt,
                      result="The sample is intact (attempt 7).", terminal_origin="model_final",
                      parent_task_id="root-9", root_task_id="root-9", delegation_role="subagent")
    if case == "delivered":
        assert td.register_delivery(tmp_path, event["delivery_id"], emitted=event)
    held = case == "owed"
    assert terminal_answer_page_view(tmp_path)(tid, load_task_result(tmp_path, tid)) is held
    assert (_detail(tmp_path, tid).get("task_phase") == "finalizing") is held


@pytest.mark.parametrize("registry", ["absent", "unreadable", "id-only"])
@pytest.mark.parametrize("saved", ["current", "different", "unbound", "adopted", "confirmed"])
def test_retained_delivery_evidence_when_the_registry_has_no_answer(tmp_path, registry, saved):
    tid, words = "retained-answer", "Current words"
    copy = tmp_path / "retained-copy.txt"
    copy.write_text(words if saved in ("current", "confirmed") else "Older words", encoding="utf-8")
    path = str(copy)
    did = td.delivery_id_for(tid, copy.read_text(encoding="utf-8"))
    fields = {"terminal_delivery": {"state": "exhausted", "preserved_path": path,
                                    **({"delivery_id": did, "chat_id": 7} if saved != "unbound" else {})}}
    if saved == "adopted":
        fields = {"reason_code": "finalization_incomplete", "terminal_origin": "host_salvage",
                  "finalization_recovery": {"answer": "exhausted", "delivery_id": did, "attempt": 1}}
    elif saved == "confirmed":
        fields = {"terminal_delivery": {"state": "delivered", "delivery_id": did, "chat_id": 7}}
    write_task_result(tmp_path, tid, "failed" if saved == "adopted" else "completed", _terminal_observed=True,
                      chat_id=7, result=words, task_attempt=1, **fields)
    if registry == "unreadable":
        (tmp_path / "state").mkdir(exist_ok=True)
        (tmp_path / "state" / "terminal_deliveries.json").write_text("{", encoding="utf-8")
    elif registry == "id-only":
        assert td.register_delivery(tmp_path, did)
        assert td.terminal_answer_receipts(tmp_path, tid)["unverified_delivery_ids"] == [did]
    assert settle_terminal_projection(tmp_path, tid) == SETTLEMENT_SETTLED
    [card] = _terminal_rows(tmp_path, tid)
    if saved == "current":
        assert card["terminal_delivery"] == fields["terminal_delivery"]
    elif saved == "confirmed":
        assert "terminal_delivery" not in card and "could not be confirmed" not in card["text"]
    elif saved == "different":
        assert card.get("terminal_delivery") == ({"state": "unknown", "registry": "unreadable"} if registry == "unreadable" else None)
    else:
        assert card["terminal_delivery"] == {"state": "exhausted", "scope": "task"}
        assert "affected answer is unknown" in card["completion_notice"]["detail"]
    assert (path in card["text"]) is (saved == "current")


@pytest.mark.parametrize("reached", [7, 0, None])
def test_stop_receipt_keeps_the_destination_the_sender_confirmed(tmp_path, reached):
    tid, episode = "stop-receipt", "one-stop"
    did = f"cancel:{tid}:{episode}"
    write_task_result(tmp_path, tid, "cancelled", _terminal_observed=True, chat_id=7, task_attempt=1,
                      cancel_origin={"request_id": episode}, cancel_receipt={"settled_status": "cancelled", "delivery_id": did})
    if reached is not None:
        td.record_cancel_receipt_delivery(tmp_path, tid, did, reached, strict=True)
    (tmp_path / "state").mkdir(exist_ok=True)
    (tmp_path / "state" / "terminal_deliveries.json").write_text("{", encoding="utf-8")
    assert settle_terminal_projection(tmp_path, tid) == SETTLEMENT_SETTLED
    [card] = _terminal_rows(tmp_path, tid)
    assert card.get("terminal_delivery") == (None if reached == 7 else {"state": "unknown", "registry": "unreadable"})


def test_a_capacity_eviction_in_a_worker_records_the_mark_and_the_copy_only(tmp_path, monkeypatch):
    """Worker-side eviction: no chat write, no settle from a worker (DEL-5); the registry mark
    plus the preserved copy and the typed event are the disclosure the supervisor reads."""
    notices: list = []
    monkeypatch.setattr("supervisor.message_bus.send_with_budget",
                        lambda chat_id, text, **kw: notices.append((chat_id, text)))
    monkeypatch.setattr("ouroboros.utils.in_worker_process", lambda: True)
    monkeypatch.setattr("ouroboros.terminal_projection.settle_terminal_projection",
                        lambda *_a, **_k: pytest.fail("a worker never settles the card"))
    for index in range(td.PENDING_CAP + 1):
        assert td.register_pending_delivery(tmp_path, {
            "type": "send_message", "chat_id": 5, "task_id": f"cap{index}",
            "text": f"answer {index}", "delivery_id": td.delivery_id_for(f"cap{index}", f"answer {index}")})
    assert notices == []
    receipts = td.terminal_answer_receipts(tmp_path, "cap0")
    assert receipts["state"] == "exhausted"
    (mark,) = receipts["exhausted"]
    assert mark["reason"] == "outbox_capacity" and mark["text"] == "answer 0"
    assert pathlib.Path(mark["preserved_path"]).read_text(encoding="utf-8") == "answer 0"
    rows = [json.loads(line) for line in (tmp_path / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    (event,) = [row for row in rows if row.get("type") == "terminal_delivery_exhausted"]
    assert event["task_id"] == "cap0" and event["reason"] == "outbox_capacity"
    assert len(td.pending_deliveries(tmp_path)) == td.PENDING_CAP


def test_a_failed_copy_leaves_an_honest_empty_pointer(tmp_path, monkeypatch):
    monkeypatch.setattr("supervisor.message_bus.send_with_budget", lambda *_a, **_k: None)

    def refuse(*_args, **_kwargs):
        raise OSError("Too many open files")

    monkeypatch.setattr("ouroboros.observability.preserve_undelivered_output", refuse)
    tid = "root-no-copy"
    event = {"type": "send_message", "chat_id": 9, "task_id": tid, "text": "lost",
             "delivery_id": td.delivery_id_for(tid, "lost")}
    assert td.register_pending_delivery(tmp_path, event)
    write_task_result(tmp_path, tid, "completed", _terminal_observed=True, chat_id=9, result="lost")
    assert settle_terminal_projection(tmp_path, tid) == SETTLEMENT_DEFERRED
    (owed,) = td.pending_deliveries(tmp_path)
    td._retire_exhausted(tmp_path, [owed])
    (mark,) = td.terminal_answer_receipts(tmp_path, tid)["exhausted"]
    assert mark["preserved_path"] == ""
    (card,) = _terminal_rows(tmp_path, tid)
    assert card["reason_detail"].endswith("; no copy of the answer could be saved.")
    assert "saved at" not in card["reason_detail"]


# ------------------------------------------------------ the sending beside an author's finish without sign-off (#3418)

ATTEMPT = 2
_DECISIONS: dict = {}  # one production decision per kind: each needs its own Git project and review seats


def _decided(tmp_path_factory, kind):
    """The production decision (``review_result``): Required's host review FAILs the answer, its author receives that
    whole and delivers the same bytes (``same``) or others after it (``revised``), or finishes while the review still
    runs (``pending``). The answer and the axes its result stores."""
    import copy

    import ouroboros.review_substrate as substrate
    from ouroboros.outcomes import derive_loop_outcome
    from ouroboros.tools.review_result import _finish_pending, result_review_at_delivery
    from tests.test_result_review import CRITICAL, _floor_ctx, _produced_answer_protocol, _seam

    if kind not in _DECISIONS:
        answer, trace, shown, sends = "FINAL ANSWER: 2", {"tool_calls": []}, [], []
        with pytest.MonkeyPatch.context() as patch:
            if kind == "pending":
                ctx = types.SimpleNamespace(_completion_selected={"rationale": "The call starts now."}, task_metadata={},
                                            task_id="author")
                assert _finish_pending(ctx, trace, "rec-pending", types.SimpleNamespace(diff_sha="current")) is False
            else:
                ctx = _floor_ctx(tmp_path_factory.mktemp("author"), patch)
                _produced_answer_protocol(patch)
                patch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends, {"t1": CRITICAL}))
                assert result_review_at_delivery(ctx, answer, trace, shown.append) is True and "FAIL" in shown[0]
                if kind == "revised":
                    answer = "FINAL ANSWER: 3"
                    assert result_review_at_delivery(ctx, answer, trace, shown.append) is True  # the earlier FAIL, once
                    ctx._completion_selected = {"action": "finish", "rationale": "Revised after the finding."}
                assert result_review_at_delivery(ctx, answer, trace, shown.append) is False and len(sends) == 3
        _DECISIONS[kind] = answer, derive_loop_outcome(answer, {}, trace)["outcome_axes"]
    return copy.deepcopy(_DECISIONS[kind])


def _store_final(root, tid, answer, axes, **fields):
    """Save a final of room 7 in an install with a readable Project registry."""
    from ouroboros.projects_registry import create_project, get_project

    get_project(root, "elsewhere") or create_project(root, "elsewhere", name="Elsewhere")
    return write_task_result(root, tid, "completed", **{
        "_terminal_observed": True, "chat_id": 7, "result": answer, "outcome_axes": axes,
        "terminal_origin": "model_final", "task_attempt": ATTEMPT, **fields})


def _stored(root, tid, answer, axes, **fields):
    """Save a final of a root that already owes an ordinary answer and build the event."""
    event = td.build_completed_result_event(root, None, tid, _store_final(root, tid, answer, axes, **fields))
    assert event is not None
    assert event["delivery_id"] == td.delivery_id_for(tid, answer)
    return event


def _send(root, event, *, to=None, register=True):
    """The native sender and chat store (``local_answer_host``); its acknowledgement settles the card held behind the
    owed answer. ``to``: the send seam owns the final room lookup and names another room it wrote and read."""
    from tests._cancel_intents_shared import local_answer_host

    with pytest.MonkeyPatch.context() as patch:
        host, broadcast = local_answer_host(root, patch)
        if to is not None:
            host.send_with_budget = lambda chat, text, **_kw: {"chat_id": to, "resolved_chat_id": to}
        assert not register or td.register_pending_delivery(root, event)
        delivery._handle_send_message(event, host)
    assert td.terminal_answer_receipts(root, event["task_id"])["state"] == "delivered"
    return [frame["chat_id"] for frame in broadcast if frame.get("type") == "chat" and frame.get("task_id") == event["task_id"]
            and frame.get("role") == "assistant" and not frame.get("system_type") and not frame.get("is_progress")]


def _sent_card(root, event, *, to=None):
    tid = event["task_id"]
    assert td.register_pending_delivery(root, event)
    assert settle_terminal_projection(root, tid) == SETTLEMENT_DEFERRED, "owed: the card waits for the answer"
    _send(root, event, to=to)
    (card,) = _terminal_rows(root, tid)
    return card


def _stated(axes):
    from ouroboros.project_completion_facts import FINISH_DELIVERY

    return [code for code in axes["objective"].get("warnings") or [] if code in FINISH_DELIVERY]


def _reloaded(root, tid, chat=7):
    from ouroboros.gateway.history import _assemble_history_response

    rows = json.loads(_assemble_history_response(root, chat, 50, 200))["messages"]
    (stated,) = {tuple(_stated(row["outcome_axes"])) for row in rows  # its host facts row reads the same ending
                 if (row.get("task_id"), row.get("system_type"), row.get("task_attempt")) == (
                     tid, "task_summary", load_task_result(root, tid)["task_attempt"])}
    return list(stated)


# Each receipt shape once; each decision once beside a confirmed sending (the decision never reads the receipt).
_RECEIPTS = [*(("same", case) for case in ("sent_here", "untyped", "other_attempt", "nested_attempt", "other_bytes",
                                           "other_room", "rounded_room", "host_salvage")),
             ("revised", "sent_here"), ("pending", "sent_here")]


@pytest.mark.parametrize("kind, case", _RECEIPTS, ids=[f"{kind}-{case}" for kind, case in _RECEIPTS])
def test_the_card_says_its_stored_answer_reached_its_room_only_from_that_sendings_typed_receipt(
        tmp_path_factory, monkeypatch, kind, case):
    """Whatever the finish went over (this answer's received FAIL, an earlier version's beside a revised answer, no
    verdict yet), the card's sending follows the sender's receipt of the stored answer alone: typed for this attempt and
    origin, of these bytes, in this room. Any other receipt is not confirmed, never denied; the decision keeps its own
    sentence either way."""
    from ouroboros.project_dialogue import TASK_CAUSE_PHRASES

    answer, axes = _decided(tmp_path_factory, kind)
    assert axes["review"]["author_finish_over"] == {
        "same": {"kind": "same_answer", "verdict": "FAIL"}, "revised": {"kind": "earlier_version", "verdict": "FAIL"},
        "pending": {"kind": "before_verdict", "verdict": ""}}[kind]
    root = tmp_path_factory.mktemp("room")
    event = _stored(root, f"finish-{kind}-{case}", answer, axes,
                    **({"terminal_origin": "host_salvage"} if case == "host_salvage" else {}))
    if case == "untyped":
        del event["task_attempt"]
    elif case == "other_attempt":
        event["task_attempt"] = ATTEMPT - 1
    elif case == "other_bytes":
        event["text"] += " "  # same delivery id, different bytes on the wire
    elif case in {"rounded_room", "nested_attempt"}:
        capture = td._capture_emitted_answer

        def malformed(drive_root, delivery_id, emitted):
            receipt = capture(drive_root, delivery_id, emitted)
            if delivery_id != event["delivery_id"]:
                return receipt
            assert receipt is not None
            if case == "rounded_room":
                assert type(receipt["chat_id"]) is int and receipt["chat_id"] == 7
                receipt["chat_id"] = 7.75
            else:
                attempt = receipt.pop("task_attempt")
                assert type(attempt) is int and attempt == ATTEMPT
                receipt["terminal_time"] = {"attempt": {"task_attempt": attempt}}
            return receipt

        monkeypatch.setattr(td, "_capture_emitted_answer", malformed)
    card = _sent_card(root, event, to=8 if case == "other_room" else None)
    if case in {"rounded_room", "nested_attempt"}:
        receipt, = td.terminal_answer_receipts(root, event["task_id"])["delivered"]
        assert receipt["delivery_id"] == event["delivery_id"]
        if case == "rounded_room":
            assert receipt["chat_id"] == 7.75
        else:
            assert "task_attempt" not in receipt and receipt["terminal_time"]["attempt"]["task_attempt"] == ATTEMPT
    stated = "answer_sent" if case == "sent_here" else "answer_delivery_unconfirmed"
    assert _stated(card["outcome_axes"]) == [stated]
    said = {code for code in ("answer_sent", "answer_delivery_unconfirmed", "author_finish_over_fail",
                              "author_finish_revised", "author_finish_pending", "author_finish")
            if TASK_CAUSE_PHRASES[code].rstrip(".") in card["text"]}
    decided = {"same": "author_finish_over_fail", "revised": "author_finish_revised", "pending": "author_finish_pending"}
    assert said >= {stated} and len(said & {"answer_sent", "answer_delivery_unconfirmed"}) == 1, card["text"]
    if case != "host_salvage":
        assert said == {stated, decided[kind]} and card["outcome_phase"] == "warn", card["text"]
    assert "terminal_delivery" not in card and "delivered this answer" not in card["text"], card["text"]


@pytest.mark.parametrize("kind, to, stated", [
    ("same", None, "answer_sent"), ("revised", None, "answer_sent"), ("same", 8, "answer_delivery_unconfirmed")])
def test_the_task_detail_states_an_unsigned_finishs_sending_as_history_does(tmp_path_factory, kind, to, stated):
    """A card that missed both updates closes from the detail: it says the sending history and a repaint say, from the
    publication marker once the registry forgot it, beside the detail's own review and the untouched stored axes."""
    from ouroboros.late_review_marks import current_card_outcome

    answer, axes = _decided(tmp_path_factory, kind)
    root, tid = tmp_path_factory.mktemp("room"), "finish-detail"
    _sent_card(root, _stored(root, tid, answer, axes), to=to)
    saved = load_task_result(root, tid)
    for _ in range(2):
        detail = _detail(root, tid)
        current = current_card_outcome(root, {**saved, "task_id": tid})
        assert _stated(detail["outcome_axes"]) == _stated(current["outcome_axes"]) == _reloaded(root, tid) == [stated]
        assert "terminal_delivery" not in detail and "task_phase" not in detail
        assert detail["outcome_axes"]["review"]["author_finish_over"] == axes["review"]["author_finish_over"]
        (root / "state" / "terminal_deliveries.json").unlink(missing_ok=True)
    assert load_task_result(root, tid)["outcome_axes"] == saved["outcome_axes"] and _stated(saved["outcome_axes"]) == []


@pytest.mark.parametrize("provider_failed", [False, True])
@pytest.mark.parametrize("now", ["same_unconfirmed", "other_answer", "confirmed", "other_answer_owed",
                                 "registry_unreadable"])
def test_the_task_detail_shows_a_saved_copy_only_while_it_is_the_current_answers(tmp_path, now, provider_failed):
    """A stored ``terminal_delivery`` is evidence, not what the detail says: its copy shows only while it is the current
    answer's unconfirmed one, never beside another answer (sent or still owed) or a confirmed sending, in the card's
    delivery or a failed task's completion notice."""
    tid, words = "detail-saved-copy", "Current words"
    old = words if now in ("same_unconfirmed", "confirmed") else "Older words"
    copy = tmp_path / "retained-copy.txt"
    copy.write_text(old, encoding="utf-8")
    stored = {"state": "exhausted", "delivery_id": td.delivery_id_for(tid, old), "chat_id": 7,
              "preserved_path": str(copy)}
    failed = {"reason_code": "provider_unavailable", "terminal_provider_cause": "auth_error"} if provider_failed else {}
    write_task_result(tmp_path, tid, "failed" if provider_failed else "completed", _terminal_observed=True, chat_id=7,
                      result=words, task_attempt=1, terminal_origin="model_final", terminal_delivery=stored, **failed)
    event = {"type": "send_message", "chat_id": 7, "task_id": tid, "text": words, "task_attempt": 1,
             "delivery_id": td.delivery_id_for(tid, words)}
    if now == "other_answer_owed":
        assert td.register_pending_delivery(tmp_path, event)
        assert settle_terminal_projection(tmp_path, tid) == SETTLEMENT_DEFERRED
    else:
        if now == "confirmed":
            assert td.register_delivery(tmp_path, event["delivery_id"], emitted=event)
        elif now == "registry_unreadable":
            (tmp_path / "state").mkdir(exist_ok=True)
            (tmp_path / "state" / "terminal_deliveries.json").write_text("{", encoding="utf-8")
        assert settle_terminal_projection(tmp_path, tid) == SETTLEMENT_SETTLED
    detail = _detail(tmp_path, tid)
    assert (detail.get("task_phase") == "finalizing") is (now == "other_answer_owed")
    assert ("completion_notice" in detail) is provider_failed
    if now == "same_unconfirmed":
        assert detail["terminal_delivery"] == stored
        assert "terminal_delivery_exhausted" in detail["outcome_axes"]["objective"]["warnings"]
        assert not provider_failed or str(copy) in detail["completion_notice"]["detail"]
    else:
        assert "retained-copy.txt" not in json.dumps(detail)
        assert detail.get("terminal_delivery") == (
            {"state": "unknown", "registry": "unreadable"} if now == "registry_unreadable" else None)
        assert not (provider_failed and now == "registry_unreadable") or (
            "delivery registry could not be read" in detail["completion_notice"]["detail"])
        assert "terminal_delivery_exhausted" not in (detail["outcome_axes"]["objective"].get("warnings") or [])
    assert load_task_result(tmp_path, tid)["terminal_delivery"] == stored


@pytest.mark.parametrize("owner_only", [False, True])
def test_attempt_zero_is_a_known_attempt(tmp_path_factory, owner_only):
    from ouroboros.project_completion_facts import stated_finish_delivery

    answer, axes = _decided(tmp_path_factory, "pending")
    root, tid = tmp_path_factory.mktemp("room"), "finish-zero"
    fields = ({"task_attempt": None, "execution_owner": {"task_id": tid, "task_attempt": 0}}
              if owner_only else {"task_attempt": 0})
    card = _sent_card(root, _stored(root, tid, answer, axes, **fields))
    row = load_task_result(root, tid)
    assert _stated(card["outcome_axes"]) == ["answer_sent"]
    assert row["canonical_terminal_projection"]["task_attempt"] == 0 and stated_finish_delivery(root, row) == "answer_sent"
    if owner_only:
        assert stated_finish_delivery(root, {**row, "execution_owner": {"task_id": tid, "task_attempt": 1}}) == ""


def test_a_reload_keeps_the_sending_for_its_own_attempt_and_room_alone(tmp_path_factory):
    """A history read rebuilds the card from its stored result and publication marker: the confirmed sending outlives the
    bounded registry, is not another attempt's, and leaves with a late PASS that ends the finish itself. A task whose
    room is another one now, or unreadable, is not confirmed there: the former room's receipt is never borrowed."""
    from ouroboros.project_completion_facts import stated_finish_delivery
    from ouroboros.projects_registry import RoomResolver, bind_task_to_project, create_project
    from ouroboros.terminal_projection import current_answer_delivery
    from tests._bindings import break_bindings, load_bindings, save_bindings

    answer, axes = _decided(tmp_path_factory, "revised")
    root, tid = tmp_path_factory.mktemp("room"), "finish-reload"
    card = _sent_card(root, _stored(root, tid, answer, axes))
    assert _stated(card["outcome_axes"]) == ["answer_sent"] == _reloaded(root, tid)
    (root / "state" / "terminal_deliveries.json").unlink()  # the registry is a bounded cache
    assert _reloaded(root, tid) == ["answer_sent"]
    row = {**load_task_result(root, tid), "task_id": tid}
    assert current_answer_delivery(root, row, destination_chat_id=7) == {"state": "delivered"}
    assert stated_finish_delivery(root, {**row, "result": answer + " "}) == "answer_delivery_unconfirmed"
    assert row["canonical_terminal_projection"]["answer_sent_to"] == {
        "chat_id": 7, "delivery_id": td.delivery_id_for(tid, answer)}
    old_marker = {k: v for k, v in row["canonical_terminal_projection"].items() if k != "task_attempt"}
    assert stated_finish_delivery(root, {**row, "canonical_terminal_projection": old_marker}) == "answer_sent"
    assert stated_finish_delivery(root, {**row, "task_attempt": ATTEMPT + 1}) == ""
    resolved = {**axes, "review": {key: value for key, value in axes["review"].items() if key != "author_finish"}}
    assert stated_finish_delivery(root, {**row, "outcome_axes": resolved}) == ""
    project = create_project(root, "launch", name="Launch")
    bind_task_to_project(root, tid, project["id"], project["chat_id"], origin={"absent": "system"})
    assert project["chat_id"] != 7 and _reloaded(root, tid, project["chat_id"]) == ["answer_delivery_unconfirmed"]
    held = load_bindings(root)
    held["bindings"][tid] = {**held["bindings"][tid], "project_id": "ghost", "project_chat_id": 7}
    save_bindings(root, held)  # its Project unknown to the registry, though the row names the very room it reached
    assert RoomResolver(root)(tid) == 7, "a display reads the row's room"
    with pytest.raises(ValueError, match="project_source_unknown"):
        RoomResolver(root, strict=True)(tid)
    assert stated_finish_delivery(root, row) == "answer_delivery_unconfirmed", "an unproven Project is unknown"
    del held["bindings"][tid]
    save_bindings(root, held)
    assert stated_finish_delivery(root, row) == "answer_sent", "its own chat again: the room it reached"
    break_bindings(root)
    assert stated_finish_delivery(root, row) == "answer_delivery_unconfirmed", "unreadable is unknown"


@pytest.mark.parametrize("rooms_agree", [True, False], ids=["same-room", "split-room"])
def test_ordinary_finish_history_after_move_from_main(tmp_path_factory, monkeypatch, rooms_agree):
    """An ordinary revised finish; neither the task's move nor its Main portal attests a second send."""
    import asyncio
    import hashlib

    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.gateway.history import make_chat_history_endpoint
    from ouroboros.projects_registry import RoomResolver, bind_task_to_project, create_project
    from supervisor import message_bus as bus
    from tests._cancel_intents_shared import local_answer_host

    root, tid = tmp_path_factory.mktemp("main-finish"), "ordinary-finish-moved"
    answer, axes = _decided(tmp_path_factory, "revised")
    decision = {"kind": "earlier_version", "verdict": "FAIL"}
    assert axes["review"]["author_finish_over"] == decision
    event = _stored(root, tid, answer, axes, chat_id=1)
    assert (event["chat_id"], event["task_attempt"], event["terminal_origin"]) == (1, ATTEMPT, "model_final")
    did, raw = event["delivery_id"], answer.encode("utf-8")
    assert td.register_pending_delivery(root, event)

    project = create_project(root, "launch", name="Launch")
    room = project["chat_id"]
    assert room != 1 and not RoomResolver(root, strict=True)(tid)
    bind_task_to_project(root, tid, project["id"], room, origin={"absent": "system"})
    assert RoomResolver(root, strict=True)(tid) == room
    answer_host, broadcast = local_answer_host(root, monkeypatch)
    assert settle_terminal_projection(root, tid, event_queue=answer_host.EVENT_Q) == SETTLEMENT_DEFERRED

    written_room = room if rooms_agree else 1
    if not rooms_agree:
        log_chat = bus.log_chat

        def write_in_old_room(direction, chat_id, user_id, text, **kwargs):
            if (kwargs.get("message_meta") or {}).get("delivery_id") == did:
                assert chat_id == room and text == answer
                chat_id = 1  # Only the row writer gets the stale address; send and read use their normal paths.
            return log_chat(direction, chat_id, user_id, text, **kwargs)

        monkeypatch.setattr(bus, "log_chat", write_in_old_room)

    assert delivery._handle_send_message(event, answer_host)
    (receipt,) = td.terminal_answer_receipts(root, tid)["delivered"]
    assert (receipt["chat_id"], receipt["resolved_chat_id"], receipt["task_attempt"]) == (room, written_room, ATTEMPT)
    assert receipt["text_sha256"] == hashlib.sha256(raw).hexdigest()
    source = json.loads(read_actor_source_bytes(root, tid, receipt["source_ref"]))
    assert source["delivery_id"] == did and source["text"].encode("utf-8") == raw
    assert (source["chat_id"], source["resolved_chat_id"]) == (room, written_room)
    assert [r["chat_id"] for r in _chat_rows(root)
            if r.get("task_id") == tid and r.get("direction") == "out" and r.get("text") == answer] == [written_room]

    mirror = answer_host.EVENT_Q.get_nowait()
    assert (mirror["chat_id"], mirror["system_type"], mirror["delivery_id"]) == (
        1, "project_completion_summary", f"project-completion:{tid}")
    assert delivery._handle_send_message(mirror, answer_host)
    assert [(f["chat_id"], f["content"].encode("utf-8")) for f in broadcast
            if f.get("type") == "chat" and f.get("task_id") == tid
            and f.get("role") == "assistant" and not f.get("system_type")] == [(room, raw)]

    endpoint = make_chat_history_endpoint(root)

    def history(chat):
        response = asyncio.run(endpoint(types.SimpleNamespace(query_params={"chat_id": str(chat)})))
        assert response.status_code == 200
        return [row for row in json.loads(response.body)["messages"] if row.get("task_id") == tid]

    cards = [row for row in history(room)
             if (row.get("system_type"), row.get("task_attempt")) == ("task_summary", ATTEMPT)]
    assert cards
    for card in cards:
        assert card["outcome_final"] is True
        assert card["outcome_axes"]["review"]["author_finish_over"] == decision
        assert _stated(card["outcome_axes"]) == ["answer_sent" if rooms_agree else "answer_delivery_unconfirmed"]
    main = history(1)
    (portal,) = [row for row in main if row.get("system_type") == "project_completion_summary"]
    assert (portal["delivery_id"], portal["project_id"], portal["completion_answer"]) == (
        mirror["delivery_id"], project["id"], answer)
    assert not any(row.get("role") == "assistant" and row.get("text") == answer for row in main)


def _forked_finish(tmp_path_factory, monkeypatch, tid):
    """An ordinary revised finish of a folder-bound Project's root that runs on its own retained fork
    (``headless.prepare_task_drive``, ``forked``): its child drive keeps a replica of the same attempt and bytes, the
    canonical row names that drive and takes it by copy-back, the native sender's typed receipt confirms the sending in
    the Project room and its Main copy is delivered as Main's own row. Returns the drive, Project, answer, the replica's
    fields and the event."""
    from ouroboros import headless
    from ouroboros.projects_registry import RoomResolver, bind_task_to_project, create_project
    from tests._cancel_intents_shared import local_answer_host

    root = tmp_path_factory.mktemp("forked-finish")
    folder = tmp_path_factory.mktemp("forked-folder")
    answer, axes = _decided(tmp_path_factory, "revised")
    project = create_project(root, "forked", name="Forked", working_dir=str(folder))
    room = project["chat_id"]
    bind_task_to_project(root, tid, project["id"], room, origin={"absent": "system"})
    assert RoomResolver(root, strict=True)(tid) == room and room != 1
    child = headless.prepare_task_drive(root, tid, "forked", project_id=project["id"])
    replica = {"_terminal_observed": True, "chat_id": room, "result": answer, "outcome_axes": axes,
               "terminal_origin": "model_final", "task_attempt": ATTEMPT, "project_id": project["id"],
               "root_task_id": tid, "delegation_role": "root"}
    write_task_result(child, tid, "completed", **replica)  # the worker's own drive first, then the canonical row
    event = _stored(root, tid, answer, axes, chat_id=room, project_id=project["id"], root_task_id=tid,
                    delegation_role="root", child_drive_root=str(child))
    # The fork's drive is taken by copy-back before any card may state a fact of it: the publication
    # gate (``headless.terminal_task_files_ready``) asks the canonical row whether it adopted the
    # child's result, and a canonical row that did not take it publishes nothing at all. Without this
    # the settle below defers as ``child_files`` and no canonical receipt is ever written.
    adopted = headless.copy_child_task_result(root, {"id": tid, "drive_root": str(child)})
    assert adopted is not None, "the canonical row did not take the fork's result by copy-back"
    canonical = load_task_result(root, tid)
    assert "result" in canonical, canonical
    assert headless.terminal_task_files_ready(root, {"id": tid, "drive_root": str(child)}, canonical), (
        "the canonical row must have adopted the fork's drive before a card may state its sending")
    answer_host, _broadcast = local_answer_host(root, monkeypatch)
    assert td.register_pending_delivery(root, event)
    assert settle_terminal_projection(root, tid, event_queue=answer_host.EVENT_Q) == SETTLEMENT_DEFERRED
    assert delivery._handle_send_message(event, answer_host)
    (receipt,) = td.terminal_answer_receipts(root, tid)["delivered"]
    assert (receipt["chat_id"], receipt["task_attempt"], receipt["terminal_origin"]) == (room, ATTEMPT, "model_final")
    assert load_task_result(root, tid)["canonical_terminal_projection"]["answer_sent_to"] == {
        "chat_id": room, "delivery_id": event["delivery_id"]}
    mirror = answer_host.EVENT_Q.get_nowait()
    assert (mirror["chat_id"], mirror["system_type"], mirror["delivery_id"]) == (
        1, "project_completion_summary", f"project-completion:{tid}")
    assert delivery._handle_send_message(mirror, answer_host)
    return root, child, project, answer, replica, event


def _history_rows(root, chat, tid):
    import asyncio

    from ouroboros.gateway.history import make_chat_history_endpoint

    response = asyncio.run(make_chat_history_endpoint(root)(
        types.SimpleNamespace(query_params={"chat_id": str(chat)})))
    assert response.status_code == 200
    return [row for row in json.loads(response.body)["messages"] if row.get("task_id") == tid]


# The fork as a reload finds it: the same attempt and bytes (the ordinary case), another attempt's replica (lends no
# ending), the same attempt with other words or without an answer (its ending is the effective one, unconfirmed).
_FORKS = {"same": "answer_sent", "other_attempt": "answer_sent",
          "other_words": "answer_delivery_unconfirmed", "no_answer": "answer_delivery_unconfirmed"}


@pytest.mark.parametrize("fork", list(_FORKS))
def test_a_project_finish_keeps_its_confirmed_sending_after_a_reload_through_its_retained_fork(
        tmp_path_factory, monkeypatch, fork):
    """A reload reads the task through its child-drive replica. The sending the card states follows the answer that
    effective read chose, at the revision each view was read at: the fork's own words when it lends its ending, the
    canonical words when it lends none. Equal bytes keep the confirmed sending; other words or no answer are not
    confirmed: the canonical marker is never granted to a different effective answer. The Main copy sends nothing."""
    from ouroboros.task_reads import TaskReads

    tid = f"forked-finish-{fork}"
    root, child, project, answer, replica, event = _forked_finish(tmp_path_factory, monkeypatch, tid)
    later = {"other_attempt": {"task_attempt": ATTEMPT - 1, "result": "An earlier attempt's answer."},
             "other_words": {"result": answer + " Revised in the fork."}, "no_answer": {"result": ""}}
    if fork == "other_attempt":
        # A settled row keeps its attempt against every writer (``terminal_time.preserve_terminal_attempt``), so a
        # ``write_task_result`` here would store this attempt with other words. The fork as the reload finds it holds
        # an earlier attempt's own row: stored as such, its terminal witness naming that attempt too.
        from ouroboros.task_store import patch_document

        def earlier(row):
            stamped = row.get("terminal_time") if isinstance(row.get("terminal_time"), dict) else {}
            witness = stamped.get("attempt") if isinstance(stamped.get("attempt"), dict) else None
            return {**row, **later[fork], **({"terminal_time": {**stamped, "attempt": {
                **witness, "task_attempt": ATTEMPT - 1}}} if witness is not None else {})}

        patch_document(child, tid, earlier)
        assert load_task_result(child, tid)["task_attempt"] == ATTEMPT - 1, "the fork names another attempt"
    elif fork in later:  # the replica as the reload finds it, rewritten after the card
        write_task_result(child, tid, "completed", **{**replica, **later[fork]})

    reads = TaskReads(root)
    view = reads.effective(tid)
    assert tid in reads.replica_results and "result" not in view, "the reload reads the retained fork"
    pin = reads.answer_pin(tid, ATTEMPT)
    assert reads.answer_pin(tid, ATTEMPT + 1) is None, "another attempt's card names none of these words"
    if fork == "no_answer":
        assert view["_result_text_present"] is False
    else:
        assert pin is not None and (pin[0] == str(root)) is (fork == "other_attempt"), "the source the read chose"
        words = reads.answer_words_at(pin)
        assert words == (answer + " Revised in the fork." if fork == "other_words" else answer)
        assert (td.delivery_id_for(tid, words) == event["delivery_id"]) is (_FORKS[fork] == "answer_sent")

    cards = [row for row in _history_rows(root, project["chat_id"], tid)
             if (row.get("system_type"), row.get("task_attempt")) == ("task_summary", ATTEMPT)]
    assert cards
    for card in cards:
        assert card["outcome_final"] is True
        assert _stated(card["outcome_axes"]) == [_FORKS[fork]], card
    main = _history_rows(root, 1, tid)
    (portal,) = [row for row in main if row.get("system_type") == "project_completion_summary"]
    assert portal["project_id"] == project["id"] and portal["completion_answer"] == answer
    assert not any(row.get("role") == "assistant" and row.get("text") == answer for row in main)
    assert not any("answer_sent" in _stated(row.get("outcome_axes") or {"objective": {}}) for row in main)
    assert [row["chat_id"] for row in _chat_rows(root) if row.get("task_id") == tid
            and row.get("direction") == "out" and row.get("text") == answer] == [project["chat_id"]]


def test_a_forked_finish_pinned_by_one_read_confirms_nothing_once_its_fork_moved(tmp_path_factory, monkeypatch):
    """The page's own read pins the fork's answer at the revision its view was read at: a replica rewritten after that
    read (even with the same words) is not read back as the answer the card names; the next read pins the new revision
    again. Within one page the words are read once, whatever its cards ask. The row carries no address: one it brings
    (an old pin, a forged one) is never read, and outside a page no stored words are looked up at all."""
    from ouroboros import task_store
    from ouroboros.project_completion_facts import ANSWER_DELIVERY_UNCONFIRMED, ANSWER_SENT, PageRooms
    from ouroboros.project_completion_facts import stated_finish_delivery
    from ouroboros.task_reads import TaskReads

    tid = "forked-finish-moved"
    root, child, _project, _answer, replica, _event = _forked_finish(tmp_path_factory, monkeypatch, tid)

    def page():
        reads = TaskReads(root)
        rooms = PageRooms(root)
        rooms.reads = reads
        view = reads.effective(tid)
        return reads, rooms, {**view, "task_id": tid}

    reads, rooms, row = page()
    assert reads.answer_pin(tid, ATTEMPT)[0] != str(root), "the fork's own words, at its own revision"
    write_task_result(child, tid, "completed", **replica)  # the same bytes, a new revision
    assert stated_finish_delivery(root, row, rooms=rooms) == ANSWER_DELIVERY_UNCONFIRMED
    assert stated_finish_delivery(root, row) == ANSWER_DELIVERY_UNCONFIRMED, "the page's reader or none"

    fetched = []
    real = task_store.result_text_at
    monkeypatch.setattr(task_store, "result_text_at", lambda *a, **k: fetched.append(a) or real(*a, **k))
    reads, rooms, row = page()
    fresh = reads.answer_pin(tid, ATTEMPT)
    forged = {**row, "_history_answer": (str(root), tid, 1), "_history_write_seq": 1}
    assert [stated_finish_delivery(root, card, rooms=rooms) for card in (row, forged, row)] == [ANSWER_SENT] * 3
    assert len(fetched) == 1 and fetched[0][:3] == fresh, "one read of the words per page, at the page's own pin"
    assert len(rooms.answer_ids) == 1, "and one identity"
    fetched.clear()
    carried = {**row, "_history_answer": fresh}
    assert [stated_finish_delivery(root, card) for card in (row, carried)] == [ANSWER_DELIVERY_UNCONFIRMED] * 2
    assert fetched == [], "outside its page no address a row carries is read"


def test_a_receipt_that_came_after_the_card_reaches_a_reload(tmp_path_factory, monkeypatch):
    """The ordinary ACK arrives under the publication lock. Main settles after its snapshot, before its write."""
    from ouroboros import terminal_projection as projection

    answer, axes = _decided(tmp_path_factory, "pending")
    root, tid = tmp_path_factory.mktemp("room"), "finish-late"
    event = _stored(root, tid, answer, axes)
    with monkeypatch.context() as pending:
        pending.setattr(projection, "clear_terminal_projection_obligation", lambda *_: False)
        assert settle_terminal_projection(root, tid) == SETTLEMENT_DEFERRED
    (card,) = _terminal_rows(root, tid)
    assert _stated(card["outcome_axes"]) == ["answer_delivery_unconfirmed"] == _reloaded(root, tid)
    published = load_task_result(root, tid)
    read, reads = projection._delivery_disposition, []

    def settle_main_after_read(drive_root, task_id):
        snapshot = read(drive_root, task_id)
        reads.append(snapshot["state"])
        assert projection.clear_terminal_projection_obligation(drive_root, task_id, published, "ineligible")
        return snapshot

    with monkeypatch.context() as concurrent:
        concurrent.setattr(projection, "_delivery_disposition", settle_main_after_read)
        with projection._publication_lock(root, tid) as held:
            assert held
            assert _send(root, event) == [7]
    assert reads == ["delivered"]
    marker = load_task_result(root, tid)["canonical_terminal_projection"]
    assert marker["main_disposition"] == "ineligible" and marker["answer_sent_to"]["delivery_id"] == event["delivery_id"]
    (root / "state" / "terminal_deliveries.json").unlink()
    assert _reloaded(root, tid) == ["answer_sent"]


@pytest.mark.parametrize("meanwhile", ["same_answer", "other_words", "other_room", "next_attempt"])
def test_a_history_read_between_the_card_row_and_its_marker_states_only_this_answers_sending(
        tmp_path_factory, monkeypatch, meanwhile):
    """``_append_project`` saves the card's row, then its marker. ``/api/chat/history`` read exactly between them keeps
    the sending its receipt proves, on Main's copy of the hidden summary too; an answer, a room or an attempt that
    changed after the row was saved borrows nothing from it."""
    from ouroboros import project_dialogue
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.task_store import patch_document

    answer, axes = _decided(tmp_path_factory, "revised")
    root, tid = tmp_path_factory.mktemp("main-finish"), f"finish-between-{meanwhile}"
    event = _stored(root, tid, answer, axes, chat_id=1)
    project = create_project(root, "launch", name="Launch")
    room = project["chat_id"] if meanwhile == "other_room" else 1
    changes = {"other_words": {"result": answer + " Revised."}, "next_attempt": {"task_attempt": ATTEMPT + 1}}
    append, between = project_dialogue.append_canonical_task_summary, []

    def read_between(drive_root, row, **kwargs):
        appended = append(drive_root, row, **kwargs)
        if appended and not between and row.get("summary_kind") == "terminal_root_projection":
            marker = load_task_result(root, tid).get("canonical_terminal_projection")
            if meanwhile in changes:
                patch_document(root, tid, lambda stored: {**stored, **changes[meanwhile]})
            elif meanwhile == "other_room":
                bind_task_to_project(root, tid, project["id"], room, origin={"absent": "system"})
            between.append((row, marker, _history_rows(root, room, tid)))
        return appended

    assert td.register_pending_delivery(root, event)
    assert settle_terminal_projection(root, tid) == SETTLEMENT_DEFERRED
    with monkeypatch.context() as window:
        window.setattr(project_dialogue, "append_canonical_task_summary", read_between)
        assert _send(root, event, register=False) == [1], "one sending, never repeated by a read"
    ((card, marker, rows),) = between
    assert marker is None and _stated(card["outcome_axes"]) == ["answer_sent"], "the row is saved, its marker is not"
    shown = [row for row in rows if isinstance(row.get("outcome_axes"), dict)]
    if meanwhile == "same_answer":
        assert [row for row in shown if row.get("summary_kind") == "terminal_root_projection"], rows
        assert all(_stated(row["outcome_axes"]) == ["answer_sent"] for row in shown), shown
        assert load_task_result(root, tid)["canonical_terminal_projection"]["answer_sent_to"] == {
            "chat_id": 1, "delivery_id": event["delivery_id"]}
        after = [row for row in _history_rows(root, 1, tid) if isinstance(row.get("outcome_axes"), dict)]
        assert after and all(_stated(row["outcome_axes"]) == ["answer_sent"] for row in after), after
        return
    # The earlier attempt's own receipt keeps its record; the attempt that is current now takes none of it.
    endings = [row["outcome_axes"] for row in shown if meanwhile != "next_attempt" or row.get("task_attempt") != ATTEMPT]
    endings += [row["current_outcome"]["outcome_axes"] for row in rows
                if isinstance(row.get("current_outcome"), dict) and row["current_outcome"].get("outcome_axes")]
    assert endings and all("answer_sent" not in _stated(ending) for ending in endings), rows


def _summary_reads(root, tid, chat=7):
    """What a history read shows of the task's card: each summary row's own ending and its current outcome."""
    from ouroboros.gateway.history import _assemble_history_response

    return [{key: row.get(key) for key in ("ts", "outcome_axes", "outcome_phase", "terminal_delivery", "current_outcome")}
            for row in json.loads(_assemble_history_response(root, chat, 50, 200))["messages"]
            if (row.get("task_id"), row.get("system_type")) == (tid, "task_summary")]


def _warned(reads):
    return {code for row in reads for ending in (row, row["current_outcome"]) if ending
            for code in ending["outcome_axes"]["objective"].get("warnings") or [] if code.startswith("terminal_delivery_")}


@pytest.mark.parametrize("masked", ["exhausted", "unknown"])
@pytest.mark.parametrize("case", ["sent_here", "other_attempt", "other_room"])
def test_a_late_confirmed_sending_outlives_the_warning_its_card_was_published_with(
        tmp_path_factory, monkeypatch, masked, case):
    """A card published with its delivery exhausted (or its registry unreadable), then the sender's exact typed receipt of
    that answer, then that receipt gone from the bounded registry: a history read still states the sending and never the
    old warning again, while the card's own row and marker keep what they recorded. A receipt of another attempt or
    another room confirms nothing, before its eviction or after."""
    from ouroboros.project_completion_facts import projected_delivery
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.terminal_projection import current_answer_delivery

    answer, axes = _decided(tmp_path_factory, "pending")
    root, tid = tmp_path_factory.mktemp("room"), f"finish-masked-{masked}-{case}"
    event = _stored(root, tid, answer, axes)
    registry = root / "state" / "terminal_deliveries.json"
    if masked == "exhausted":
        assert td.register_pending_delivery(root, event)
        assert settle_terminal_projection(root, tid) == SETTLEMENT_DEFERRED
        for _ in range(td._PENDING_MAX_REPLAYS):
            assert td.record_replay_dispatch(root, event["delivery_id"])
        with monkeypatch.context() as quiet:  # the exhaustion's own notice
            quiet.setattr("supervisor.message_bus.send_with_budget", lambda *_a, **_k: None)
            td._retire_exhausted(root, td.pending_deliveries(root))
    else:
        registry.write_text("{corrupt", encoding="utf-8")
        assert settle_terminal_projection(root, tid) == SETTLEMENT_SETTLED
        registry.unlink()  # repaired before the queued original lands
    (card,) = _terminal_rows(root, tid)
    published = load_task_result(root, tid)["canonical_terminal_projection"]
    assert card["terminal_delivery"]["state"] == published["terminal_delivery"]["state"] == masked
    assert _warned(_summary_reads(root, tid)) == {f"terminal_delivery_{masked}"}

    if case == "other_attempt":
        event["task_attempt"] = ATTEMPT - 1
    # The queued original lands after all; its acknowledgement re-enters settle.
    _send(root, event, to=8 if case == "other_room" else None, register=False)
    (receipt,) = td.terminal_answer_receipts(root, tid)["delivered"]
    held = _summary_reads(root, tid)
    td._kept_send_facts(root)  # retire the durable binding before evicting the bounded receipt
    assert event["delivery_id"] not in _bindings(root)
    _evict_receipt_history(root, monkeypatch, event["delivery_id"])
    gone = td.terminal_answer_receipts(root, tid)
    assert (gone["state"], gone["delivered"], gone["unverified_delivery_ids"]) == ("unknown", [], []), gone

    (kept,) = _terminal_rows(root, tid)
    stored = {**load_task_result(root, tid), "task_id": tid}
    marker = stored["canonical_terminal_projection"]
    assert kept == card and marker["terminal_delivery"] == published["terminal_delivery"], "the record keeps its history"
    evicted = _summary_reads(root, tid)
    if case != "sent_here":
        assert not marker["answer_sent_to"] and _warned(evicted) == {f"terminal_delivery_{masked}"}
        assert all("answer_sent" not in _stated(ending["outcome_axes"]) for row in held + evicted
                   for ending in (row, row["current_outcome"]) if ending)
        return
    assert (receipt["task_attempt"], receipt["chat_id"]) == (ATTEMPT, 7)
    for reads in (held, evicted):
        assert _warned(reads) == set(), reads
        assert {tuple(_stated(row["outcome_axes"])) for row in reads} == {("answer_sent",)}, reads
        nested = [row["current_outcome"] for row in reads if row["current_outcome"]]  # the card's own repaint reading
        assert all(_stated(ending["outcome_axes"]) == ["answer_sent"] for ending in nested), nested
    assert evicted == held, "the eviction changes nothing a reader is shown"
    registry.write_text("{corrupt", encoding="utf-8")
    assert _warned(_summary_reads(root, tid)) == set(), "nor does an unreadable registry"
    registry.unlink()
    # Another attempt, other words or another room borrow nothing of it.
    assert not projected_delivery({**stored, "task_attempt": ATTEMPT + 1})
    assert current_answer_delivery(root, {**stored, "result": "Other words."}).get("state") != "delivered"
    project = create_project(root, "launch", name="Launch")
    bind_task_to_project(root, tid, project["id"], project["chat_id"], origin={"absent": "system"})
    assert current_answer_delivery(root, stored).get("state") != "delivered"
    moved = _summary_reads(root, tid, project["chat_id"])
    assert moved and all("answer_sent" not in _stated(row["outcome_axes"]) for row in moved), moved


@pytest.mark.parametrize("presence", [False, True], ids=["ordinary", "presence"])
def test_the_project_room_a_root_lives_in_is_where_its_final_is_confirmed(tmp_path_factory, monkeypatch, presence):
    """An ordinary final can be owed before placement. A Presence final is only rebuilt for a proven Project;
    an outbox replay sends the answer once and confirms the room where it actually landed."""
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from tests._cancel_intents_shared import local_answer_host

    answer, axes = _decided(tmp_path_factory, "revised")
    root, tid = tmp_path_factory.mktemp("room"), f"finish-placed-{presence}"
    stored = _store_final(root, tid, answer, axes, **({"metadata": {"presence": {"place": "p"}}} if presence else {}))
    event = td.build_completed_result_event(root, None, tid, stored)
    if presence:
        assert event is None
    else:
        assert event is not None and event["chat_id"] == 7
    project = create_project(root, "launch", name="Launch")
    room = project["chat_id"]
    bind_task_to_project(root, tid, project["id"], room, origin={"absent": "system"})
    if presence:
        event = td.build_completed_result_event(root, None, tid, load_task_result(root, tid, strict=True))
        assert event is not None and event["chat_id"] == room
    did = td.delivery_id_for(tid, answer)
    assert event["delivery_id"] == did and event["text"] == answer
    sender, broadcast = local_answer_host(root, monkeypatch)
    queue = sender.EVENT_Q
    assert td.register_pending_delivery(root, event)
    monkeypatch.setattr(td, "_REPLAY_MIN_AGE_SEC", 0)
    assert td.replay_pending_deliveries(root, event_queue=queue) == [did]
    assert td.replay_pending_deliveries(root, event_queue=queue) == []  # still queued
    replay = queue.get_nowait()
    assert replay["delivery_id"] == did and replay["_delivery_replay"] is True
    assert delivery._handle_send_message(replay, sender)
    queue.release_delivery(did)
    (receipt,) = td.terminal_answer_receipts(root, tid)["delivered"]
    assert (receipt["delivery_id"], receipt["chat_id"], receipt["task_attempt"]) == (did, room, ATTEMPT)
    settle_terminal_projection(root, tid, event_queue=queue)  # Main's portal is a separate row
    (card,) = _terminal_rows(root, tid)
    assert _stated(card["outcome_axes"]) == ["answer_sent"] == _reloaded(root, tid, room)
    stored = load_task_result(root, tid, strict=True)
    assert stored["canonical_terminal_projection"]["answer_sent_to"] == {"chat_id": room, "delivery_id": did}
    assert not td.deliver_completed_result(root, None, tid, stored, event_queue=queue)
    assert did not in td.replay_pending_deliveries(root, event_queue=queue)
    assert [row["chat_id"] for row in _chat_rows(root) if row.get("task_id") == tid
            and row.get("direction") == "out" and row.get("text") == answer] == [room]
    assert [(f["chat_id"], f["content"]) for f in broadcast if f.get("type") == "chat"
            and f.get("task_id") == tid and f.get("role") == "assistant"
            and not f.get("system_type") and not f.get("is_progress")] == [(room, answer)]


@pytest.mark.parametrize("fields", [{"metadata": {"presence": {"place": "p"}}}, {"wake_silent": True}],
                         ids=["presence", "silent"])
def test_a_finish_that_owes_its_room_no_final_says_nothing_of_a_local_sending(tmp_path_factory, monkeypatch, fields):
    """A Presence root outside a Project speaks through its conversation's own sender and a silent finish sends nothing:
    neither has a local sending to confirm or leave unconfirmed, whatever receipt another sender may hold."""
    answer, axes = _decided(tmp_path_factory, "pending")
    from tests._cancel_intents_shared import DeliveryBus

    root, tid = tmp_path_factory.mktemp("room"), "finish-elsewhere"
    stored = _store_final(root, tid, answer, axes, **fields)
    bus = DeliveryBus()
    assert td.build_completed_result_event(root, None, tid, stored) is None
    assert not td.deliver_completed_result(root, None, tid, stored, event_queue=bus)
    assert settle_terminal_projection(root, tid, event_queue=bus) == SETTLEMENT_SETTLED
    monkeypatch.setattr(td, "_REPLAY_MIN_AGE_SEC", 0)
    assert td.pending_deliveries(root, strict=True) == []
    assert td.replay_pending_deliveries(root, event_queue=bus) == [] and bus.empty()
    (card,) = _terminal_rows(root, tid)
    assert _stated(card["outcome_axes"]) == []
    assert "answer_sent_to" not in load_task_result(root, tid)["canonical_terminal_projection"]


def test_ordinary_finish_sent_to_main_before_project_binding(tmp_path_factory, monkeypatch):
    import asyncio
    import hashlib

    from ouroboros.gateway.history import make_chat_history_endpoint
    from ouroboros.project_completion_facts import ANSWER_DELIVERY_UNCONFIRMED, stated_finish_delivery
    from ouroboros.projects_registry import RoomResolver, bind_task_to_project, create_project
    from ouroboros.terminal_outbox import model_answer_receipt_identity, read_emitted_answer
    from tests._cancel_intents_shared import local_answer_host

    root, tid = tmp_path_factory.mktemp("main-finish"), "finish-sent-before-binding"
    answer, axes = _decided(tmp_path_factory, "revised")
    decision = {"kind": "earlier_version", "verdict": "FAIL"}
    assert axes["review"]["author_finish_over"] == decision
    event = _stored(root, tid, answer, axes, chat_id=1)
    did = event["delivery_id"]
    assert (event["chat_id"], event["task_attempt"], event["terminal_origin"]) == (1, ATTEMPT, "model_final")
    assert not RoomResolver(root, strict=True)(tid)
    answer_host, broadcast = local_answer_host(root, monkeypatch)
    assert td.register_pending_delivery(root, event)
    assert settle_terminal_projection(root, tid, event_queue=answer_host.EVENT_Q) == SETTLEMENT_DEFERRED
    assert delivery._handle_send_message(event, answer_host)

    (receipt,) = td.terminal_answer_receipts(root, tid)["delivered"]
    digest = hashlib.sha256(answer.encode("utf-8")).hexdigest()
    assert model_answer_receipt_identity(receipt) == (tid, did, digest, ATTEMPT)
    assert (receipt["chat_id"], receipt["resolved_chat_id"]) == (1, 1)
    assert read_emitted_answer(root, tid, receipt)["text"] == answer
    assert load_task_result(root, tid)["canonical_terminal_projection"]["answer_sent_to"] == {
        "chat_id": 1, "delivery_id": did,
    }

    endpoint = make_chat_history_endpoint(root)

    def history(chat, **query):
        response = asyncio.run(endpoint(types.SimpleNamespace(query_params={"chat_id": str(chat), **query})))
        assert response.status_code == 200
        return json.loads(response.body)

    def answer_row(page):
        (row,) = [r for r in page["messages"] if r.get("task_id") == tid
                  and r["role"] == "assistant" and not r["system_type"] and not r["is_progress"]]
        assert row["text"] == answer
        return row

    original = answer_row(history(1))
    address = original["row_address"]
    # Main history attaches the current ending to the answer, not to the historical system summary.
    assert original["outcome_final"] is True
    assert original["outcome_axes"]["review"]["author_finish_over"] == decision
    assert original["outcome_axes"]["objective"]["warnings"] == ["answer_sent"]
    project = create_project(root, "launch", name="Launch")
    room = project["chat_id"]
    assert room != 1
    bind_task_to_project(root, tid, project["id"], room, origin={"absent": "system"})
    assert RoomResolver(root, strict=True)(tid) == room

    main_link = history(1, around=address)
    # The same marker still names Main; it proves no sending to the Project the task answers in now.
    moved_result = load_task_result(root, tid)
    assert moved_result["canonical_terminal_projection"]["answer_sent_to"] == {"chat_id": 1, "delivery_id": did}
    assert stated_finish_delivery(root, moved_result) == ANSWER_DELIVERY_UNCONFIRMED
    assert main_link["anchor"] == {"state": "moved", "chat_id": room, "row_address": address}
    # After it, the same history address leads to the Project, where the Main receipt proves no sending.
    assert not [r for r in history(1)["messages"] if r.get("task_id") == tid
                and _stated(r.get("outcome_axes") or {"objective": {}}) == ["answer_sent"]]
    page = history(room)
    moved = answer_row(page)
    assert (moved["row_address"], moved["history_id"]) == (address, original["history_id"])
    cards = [r for r in page["messages"] if r.get("task_id") == tid
             and (r["system_type"], r.get("task_attempt")) == ("task_summary", ATTEMPT)]
    assert cards
    for card in cards:
        assert card["outcome_final"] is True
        assert card["outcome_axes"]["review"]["author_finish_over"] == decision
        assert _stated(card["outcome_axes"]) == ["answer_delivery_unconfirmed"]
    assert [r["chat_id"] for r in _chat_rows(root) if r.get("task_id") == tid
            and r.get("direction") == "out" and r["text"] == answer] == [1]
    assert [(f["chat_id"], f["content"]) for f in broadcast if f.get("type") == "chat"
            and f.get("task_id") == tid and f.get("role") == "assistant"
            and not f.get("system_type") and not f.get("is_progress")] == [(1, answer)]


def test_the_finish_words_never_say_a_verdict_that_was_not_reached():
    """An earlier version's review without a verdict is never said to have judged it; only a wave its record proves
    sent nothing (``unsent`` beside the NOT_DISPATCHED) is said never sent, as a reviewer may have answered any other
    one; and a finish before the verdict stays true whatever seats had answered (``finish_cause``; its twin is held by
    the parity fixture)."""
    from ouroboros.project_completion_facts import finish_cause
    from ouroboros.project_dialogue import TASK_CAUSE_PHRASES

    revised = {verdict: finish_cause("author_finish", {"kind": "earlier_version", "verdict": verdict})
               for verdict in ("FAIL", "PASS", "", "DEGRADED", "QUORUM_FAILED", "NOT_DISPATCHED")}
    assert revised == {"FAIL": "author_finish_revised", "PASS": "author_finish_revised",
                       "": "author_finish_revised_unjudged", "DEGRADED": "author_finish_revised_unjudged",
                       "QUORUM_FAILED": "author_finish_revised_unjudged", "NOT_DISPATCHED": "author_finish_revised_unjudged"}
    unsent = {"kind": "earlier_version", "verdict": "NOT_DISPATCHED", "unsent": True}
    assert finish_cause("author_finish", unsent) == "author_finish_revised_unsent"
    for code in ("author_finish_revised_unjudged", "author_finish_revised_unsent"):
        assert "judged" not in TASK_CAUSE_PHRASES[code] and "reached" not in TASK_CAUSE_PHRASES[code], code
    assert "no verdict formed" in TASK_CAUSE_PHRASES["author_finish_revised_unjudged"].lower()
    assert "never sent" in TASK_CAUSE_PHRASES["author_finish_revised_unsent"]
    pending = finish_cause("author_finish", {"kind": "before_verdict", "verdict": ""})
    assert pending == "author_finish_pending" and "answered" not in TASK_CAUSE_PHRASES[pending]


@pytest.mark.parametrize("receipt", ["this_attempt", "other_attempt"])
def test_the_task_done_frame_states_the_sending_its_own_settlement_recorded(tmp_path_factory, receipt):
    """The real ``task_done`` (``_handle_task_done``): the model final leaves first, then the event settles the card
    and pushes its frame. The frame states the sending that settlement recorded for this attempt and these bytes, read
    back from the stored marker, never the stale result the dispatch held, the frame's own words or a chat summary; a
    reload says the same."""
    from ouroboros.headless import prepare_terminal_task_files
    from supervisor.events import _handle_task_done
    from tests.test_task_done_durable_vs_transport import _mk_ctx

    answer, axes = _decided(tmp_path_factory, "pending")
    root, tid = tmp_path_factory.mktemp("room"), f"finish-live-{receipt}"
    (root / "logs").mkdir(parents=True, exist_ok=True)
    event = _stored(root, tid, answer, axes)
    if receipt == "other_attempt":
        event["task_attempt"] = ATTEMPT - 1
    assert _send(root, event) == [7]
    sent, pushed = [], []
    ctx = _mk_ctx(root, sent, pushed)
    task = {"id": tid, "type": "task", "chat_id": 7, "_attempt": ATTEMPT}
    ctx.RUNNING[tid] = {"task": task, "attempt": ATTEMPT}
    assert not prepare_terminal_task_files(root, task)["error"]
    _handle_task_done({"type": "task_done", "task_id": tid, "task_type": "task", "worker_id": 0, "chat_id": 7,
                       "status": "completed", "ts": "2026-12-06T00:00:00Z", "_files_prepared_attempt": ATTEMPT}, ctx)
    (frame,) = [p for p in pushed if p.get("type") == "task_done" and p.get("task_id") == tid]
    (card,) = _terminal_rows(root, tid)
    stated = ["answer_sent" if receipt == "this_attempt" else "answer_delivery_unconfirmed"]
    assert _stated(frame["outcome_axes"]) == stated == _stated(card["outcome_axes"]) == _reloaded(root, tid), frame
    assert frame["task_attempt"] == ATTEMPT and frame["revision"], frame
    assert frame["outcome_axes"]["review"]["author_finish_over"] == {"kind": "before_verdict", "verdict": ""}


@pytest.mark.parametrize("masked", ["exhausted", "unknown"])
def test_the_task_done_frame_carries_the_delivery_its_card_records(tmp_path_factory, monkeypatch, masked):
    """The real ``task_done`` whose settlement publishes the card with its answer's delivery exhausted (replays ran out
    first) or unknown (the registry unreadable then): the frame carries that delivery as the card records it, saved-copy
    pointer included, and states no sending, as a reload does; never the generic unconfirmed sending. The sender's late
    exact ACK then repaints the card sent, at a newer revision than the frame's, which the client keeps."""
    from ouroboros.headless import prepare_terminal_task_files
    from supervisor.events import _handle_task_done
    from tests.test_task_done_durable_vs_transport import _mk_ctx

    answer, axes = _decided(tmp_path_factory, "pending")
    root, tid = tmp_path_factory.mktemp("room"), f"finish-live-{masked}"
    (root / "logs").mkdir(parents=True, exist_ok=True)
    event = _stored(root, tid, answer, axes)
    registry = root / "state" / "terminal_deliveries.json"
    if masked == "exhausted":
        assert td.register_pending_delivery(root, event)
        for _ in range(td._PENDING_MAX_REPLAYS):
            assert td.record_replay_dispatch(root, event["delivery_id"])
        with monkeypatch.context() as quiet:  # the exhaustion's own notice
            quiet.setattr("supervisor.message_bus.send_with_budget", lambda *_a, **_k: None)
            td._retire_exhausted(root, td.pending_deliveries(root))
    sent, pushed = [], []
    ctx = _mk_ctx(root, sent, pushed)
    task = {"id": tid, "type": "task", "chat_id": 7, "_attempt": ATTEMPT}
    ctx.RUNNING[tid] = {"task": task, "attempt": ATTEMPT}
    assert not prepare_terminal_task_files(root, task)["error"]
    if masked == "unknown":
        registry.write_text("{corrupt", encoding="utf-8")
    _handle_task_done({"type": "task_done", "task_id": tid, "task_type": "task", "worker_id": 0, "chat_id": 7,
                       "status": "completed", "ts": "2026-12-06T00:00:00Z", "_files_prepared_attempt": ATTEMPT}, ctx)
    (frame,) = [p for p in pushed if p.get("type") == "task_done" and p.get("task_id") == tid]
    (card,) = _terminal_rows(root, tid)
    said = {key: frame.get("terminal_delivery", {}).get(key) for key in ("state", "preserved_path", "registry")}
    assert said == {key: card["terminal_delivery"].get(key) for key in said} and said["state"] == masked, frame
    code = f"terminal_delivery_{masked}"
    assert code in frame["outcome_axes"]["objective"]["warnings"] and _stated(frame["outcome_axes"]) == [], frame
    assert frame["task_attempt"] == ATTEMPT and frame["revision"], frame
    assert _warned(_summary_reads(root, tid)) == {code} and _reloaded(root, tid) == []

    if masked == "unknown":
        registry.unlink()  # repaired before the queued original lands
    repaints = _repaints(monkeypatch)
    _send(root, event, register=False)
    (repaint,) = [f for f in repaints if f.get("type") == "task_outcome_updated" and f.get("task_id") == tid]
    current = repaint["current_outcome"]
    assert not current.get("terminal_delivery") and _stated(current["outcome_axes"]) == ["answer_sent"], current
    assert frame["revision"] < current["revision"], (frame["revision"], current["revision"])
    assert _reloaded(root, tid) == ["answer_sent"]


def _repaints(monkeypatch):
    """The live bridge's pushes (``_refresh_card``), as an open card receives them."""
    pushed = []
    monkeypatch.setattr("supervisor.message_bus.try_get_bridge",
                        lambda: types.SimpleNamespace(push_log=lambda frame: pushed.append(json.loads(json.dumps(frame)))))
    return pushed


@pytest.mark.parametrize("room", ["own", "project"])
def test_a_late_acknowledged_sending_repaints_the_open_card_in_its_own_room(tmp_path_factory, monkeypatch, room):
    """A card published before its answer's acknowledgement states the sending unconfirmed; the late ACK writes the
    marker and the existing ``task_outcome_updated`` repaints that card, addressed to the card's room (a Project's,
    never Main's or the transport's), naming its exact attempt, with the nested current outcome a reload reads (its
    stored revision, the decision and the sending). The client accepts only that shape (``lateOutcomeIsCurrent``)."""
    from ouroboros.projects_registry import bind_task_to_project, create_project

    answer, axes = _decided(tmp_path_factory, "revised")
    root, tid = tmp_path_factory.mktemp("room"), f"finish-repaint-{room}"
    event = _stored(root, tid, answer, axes, chat_id=1 if room == "project" else 7)
    card_room = 7
    if room == "project":
        project = create_project(root, "launch", name="Launch")
        card_room = project["chat_id"]
        bind_task_to_project(root, tid, project["id"], card_room, origin={"absent": "system"})
    assert settle_terminal_projection(root, tid) == (SETTLEMENT_DEFERRED if room == "project" else SETTLEMENT_SETTLED)
    if room == "project":  # the local card is published; the distinct Main mirror is still owed
        mirror = load_task_result(root, tid)["canonical_terminal_projection_ready"]["main_delivery"]["event"]
        assert (mirror["chat_id"], mirror["delivery_id"]) == (1, f"project-completion:{tid}")
    (card,) = _terminal_rows(root, tid)
    assert _stated(card["outcome_axes"]) == ["answer_delivery_unconfirmed"] == _reloaded(root, tid, card_room)
    pushed = _repaints(monkeypatch)
    assert _send(root, event, register=False) == [card_room]
    stored = load_task_result(root, tid)
    assert stored["canonical_terminal_projection"]["answer_sent_to"] == {"chat_id": card_room,
                                                                        "delivery_id": event["delivery_id"]}
    (frame,) = [f for f in pushed if f.get("type") == "task_outcome_updated" and f.get("task_id") == tid]
    current = frame["current_outcome"]
    assert (frame["chat_id"], frame["task_attempt"]) == (card_room, ATTEMPT), frame
    assert (current["task_id"], current["task_attempt"]) == (tid, ATTEMPT) and current["revision"] <= stored["updated_at"]
    assert _stated(current["outcome_axes"]) == ["answer_sent"] == _reloaded(root, tid, card_room)
    assert current["outcome_axes"]["review"]["author_finish_over"] == {"kind": "earlier_version", "verdict": "FAIL"}
    pushed.clear()
    _send(root, event, register=False)  # a duplicate acknowledgement changes nothing a reader sees
    assert not [f for f in pushed if f.get("type") == "task_outcome_updated"]


def test_a_recovery_pass_that_mints_and_publishes_the_card_in_one_call_repaints_it(tmp_path, monkeypatch):
    """The usual order acknowledges the answer before any pass minted the card's readiness, so that acknowledgement
    settles nothing. With no live ``task_done`` frame left to close the open card, the recovery pass mints and
    publishes in one call, and its own ``task_outcome_updated`` repaints the card in its room, once."""
    tid, words = "root-recovered-repaint", "Current primary answer."
    owed = {"type": "send_message", "chat_id": 7, "task_id": tid, "text": words,
            "delivery_id": td.delivery_id_for(tid, words)}
    assert td.register_pending_delivery(tmp_path, owed)
    write_task_result(tmp_path, tid, "completed", _terminal_observed=True, chat_id=7, task_attempt=ATTEMPT, result=words)
    assert td.register_delivery(tmp_path, owed["delivery_id"], emitted=owed)  # acknowledged: nothing owed, no card yet
    assert _terminal_rows(tmp_path, tid) == []
    pushed = _repaints(monkeypatch)
    assert settle_terminal_projection(tmp_path, tid) == SETTLEMENT_SETTLED
    assert len(_terminal_rows(tmp_path, tid)) == 1
    (frame,) = [f for f in pushed if f.get("type") == "task_outcome_updated" and f.get("task_id") == tid]
    assert (frame["chat_id"], frame["task_attempt"]) == (7, ATTEMPT), frame
    assert (frame["current_outcome"]["task_id"], frame["current_outcome"]["task_attempt"]) == (tid, ATTEMPT), frame
    pushed.clear()
    assert settle_terminal_projection(tmp_path, tid) == SETTLEMENT_NONE
    assert not pushed, "a repeated pass has nothing to repaint"


def _bindings(root):
    data = json.loads((root / "state" / "terminal_deliveries.json").read_text(encoding="utf-8"))
    return data.get("answer_bindings") or {}


@pytest.mark.parametrize("reading", ["confirmed", "unreadable_then_confirmed", "missed_write_then_confirmed",
                                     "other_words"])
def test_a_restart_between_the_acknowledgement_and_the_marker_keeps_the_receipt_until_the_card_states_it(
        tmp_path_factory, monkeypatch, reading):
    """The sender's receipt is durable (``answer_bindings``) before the card's marker reads it. A restart after the
    ACK and before the settlement it triggers: the startup pass (``_kept_send_facts``) confirms the card from that
    receipt and only then retires it. A source unreadable now keeps it for the next pass, and so does a strict match
    whose marker write a concurrent writer left unapplied on that same attempt; a checked mismatch (other words) retires it and leaves the sending unconfirmed, never denied. Before the card is published the receipt is
    kept for the publication itself."""
    from ouroboros import terminal_outbox

    answer, axes = _decided(tmp_path_factory, "pending")
    root, tid = tmp_path_factory.mktemp("room"), f"finish-restart-{reading}"
    event = _stored(root, tid, answer, axes)
    assert settle_terminal_projection(root, tid) == SETTLEMENT_SETTLED
    with monkeypatch.context() as crash:  # the process ends between the receipt's write and its settlement
        crash.setattr(delivery, "_handoff_delivered_review", lambda *_a, **_k: None)
        _send(root, event, register=False)
    did = event["delivery_id"]
    assert did in _bindings(root) and _reloaded(root, tid) == ["answer_delivery_unconfirmed"]
    if reading == "other_words":
        bindings = _bindings(root)
        held = json.loads((root / "state" / "terminal_deliveries.json").read_text(encoding="utf-8"))
        held["answer_bindings"] = {did: {**bindings[did], "text_chars": bindings[did]["text_chars"] + 1}}
        (root / "state" / "terminal_deliveries.json").write_text(json.dumps(held), encoding="utf-8")
    if reading == "unreadable_then_confirmed":
        with monkeypatch.context() as unread:
            def unreadable(*_a, **_k):
                raise OSError("the answer source is not readable now")

            unread.setattr(terminal_outbox, "read_emitted_answer", unreadable)
            td._kept_send_facts(root)
        assert did in _bindings(root), "a reading that failed now is no mismatch: the receipt stays owed"
        assert _reloaded(root, tid) == ["answer_delivery_unconfirmed"]
    if reading == "missed_write_then_confirmed":
        from ouroboros import terminal_projection

        with monkeypatch.context() as race:  # the marker's compare-and-set lost to a concurrent writer: nothing applied
            race.setattr(terminal_projection, "write_task_result", lambda root_, tid_, *_a, **_k: load_task_result(root_, tid_))
            td._kept_send_facts(root)
        assert did in _bindings(root), "the receipt matched; only its write missed this attempt's card: still owed"
        assert _reloaded(root, tid) == ["answer_delivery_unconfirmed"]
    td._kept_send_facts(root)  # the next start
    marker = load_task_result(root, tid)["canonical_terminal_projection"]
    assert did not in _bindings(root)
    if reading == "other_words":
        assert marker["answer_sent_to"] == {} and _reloaded(root, tid) == ["answer_delivery_unconfirmed"]
    else:
        assert marker["answer_sent_to"] == {"chat_id": 7, "delivery_id": did}
        (root / "state" / "terminal_deliveries.json").unlink()
        assert _reloaded(root, tid) == ["answer_sent"]


def test_a_receipt_that_lands_before_its_card_is_kept_for_the_publication(tmp_path_factory):
    """The usual order: the model final is acknowledged before task_done mints the card. A startup pass in between
    keeps the receipt (the card's publication still reads it); after publication the pass retires it."""
    answer, axes = _decided(tmp_path_factory, "pending")
    root, tid = tmp_path_factory.mktemp("room"), "finish-before-card"
    event = _stored(root, tid, answer, axes)
    assert load_task_result(root, tid)["canonical_terminal_projection_origin"] == "terminal_transition"  # owed, unminted
    _send(root, event)
    td._kept_send_facts(root)
    assert event["delivery_id"] in _bindings(root)
    assert settle_terminal_projection(root, tid) == SETTLEMENT_SETTLED
    (card,) = _terminal_rows(root, tid)
    assert _stated(card["outcome_axes"]) == ["answer_sent"]
    td._kept_send_facts(root)
    assert event["delivery_id"] not in _bindings(root)


def _evict_receipt_history(root, monkeypatch, old_id):
    """One later receipt displaces the old ID and receipt at the registry's own (test-sized) bound."""
    from ouroboros import terminal_outbox

    monkeypatch.setattr(terminal_outbox, "_REGISTRY_CAP", 1)
    later = {"type": "send_message", "chat_id": 7, "task_id": "later", "text": "A later answer.",
             "delivery_id": td.delivery_id_for("later", "A later answer.")}
    assert td.register_delivery(root, later["delivery_id"], emitted=later, strict=True)
    registry = json.loads((root / "state" / "terminal_deliveries.json").read_text(encoding="utf-8"))
    assert old_id not in registry["delivered"] and old_id not in registry["receipts"]


@pytest.mark.parametrize("receipt", ["this_answer", "unreadable_now", "other_words"])
def test_a_receipt_waiting_behind_open_synthesis_outlives_receipt_history_until_its_card_reads_it(
        tmp_path_factory, monkeypatch, receipt):
    """An ordinary root completes, its model final is acknowledged, and its post-task synthesis is still pending: the
    card is owed but not ready. A restart pass then keeps this exact answer's receipt in its room (also while its source
    is unreadable now), though the bounded receipt history evicts the id meanwhile; once synthesis closes the card
    publishes the sending, and the next pass retires the receipt. A checked mismatch (other words) is retired at once
    and its card states the sending unconfirmed, never denied."""
    from ouroboros import terminal_outbox
    from ouroboros.terminal_projection import terminal_projection_owed

    answer, axes = _decided(tmp_path_factory, "pending")
    root, tid = tmp_path_factory.mktemp("room"), f"finish-behind-synthesis-{receipt}"
    event = _stored(root, tid, answer, axes, root_phase_checkpoint={"post_task_synthesis": "pending_once"})
    assert not terminal_projection_owed(tid, load_task_result(root, tid)), "the card is owed, not ready to publish"
    _send(root, event)
    did = event["delivery_id"]
    assert did in _bindings(root) and not _terminal_rows(root, tid)
    if receipt == "other_words":
        held = json.loads((root / "state" / "terminal_deliveries.json").read_text(encoding="utf-8"))
        held["answer_bindings"][did] = {**held["answer_bindings"][did],
                                        "text_chars": held["answer_bindings"][did]["text_chars"] + 1}
        (root / "state" / "terminal_deliveries.json").write_text(json.dumps(held), encoding="utf-8")
    with monkeypatch.context() as restart:
        if receipt == "unreadable_now":
            def unreadable(*_a, **_k):
                raise OSError("the answer source is not readable now")

            restart.setattr(terminal_outbox, "read_emitted_answer", unreadable)
        td._kept_send_facts(root)  # the restart's pass while synthesis is still open
    assert (did in _bindings(root)) is (receipt != "other_words"), _bindings(root)
    _evict_receipt_history(root, monkeypatch, did)
    readable = [item["delivery_id"] for item in td.terminal_answer_receipts(root, tid)["delivered"]]
    assert readable == ([] if receipt == "other_words" else [did]), "only the kept binding outlives the history"
    write_task_result(root, tid, "completed", root_phase_checkpoint={"post_task_synthesis": "completed"})
    assert settle_terminal_projection(root, tid) == SETTLEMENT_SETTLED
    (card,) = _terminal_rows(root, tid)
    stated = ["answer_delivery_unconfirmed" if receipt == "other_words" else "answer_sent"]
    assert _stated(card["outcome_axes"]) == stated == _reloaded(root, tid), card["outcome_axes"]
    td._kept_send_facts(root)
    assert did not in _bindings(root)
