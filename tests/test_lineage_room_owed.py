"""A task's lineage room the bindings cannot name now keeps its delivery owed, never sent to the task's own chat.

``supervisor.terminal_delivery.lineage_chat_id`` reads the task-to-Project bindings strictly and re-raises the
store's typed error (``ouroboros.store.StoreError``) while they cannot be read; a row the send seam delivers takes
``send_address`` instead: its unbound address, which the seam's strict room rule corrects, or holds the row owed
while the bindings still cannot be read (``test_task_room_rule``: the seam). One pin per caller family, over the
real store, the real terminal outbox and the real caller, in both directions: readable bindings address the
delivery to the bound Project room; unreadable ones (``tests._bindings.break_bindings``: a failed import, every
reader typed-unavailable) reach no room and leave the delivery owed (``NotOwed`` names a family that drops it).
"""
from __future__ import annotations

import contextlib
import logging
import time
import traceback
from types import SimpleNamespace

import pytest

from ouroboros.store import StoreError
from ouroboros.task_results import load_task_result, write_task_result
from tests import test_evolution_cleanup_disclosure as cleanup_scene
from tests._bindings import break_bindings, heal_bindings
from tests._cancel_intents_shared import _CaptureQueue

# Requested by name as a test parameter, so re-bound through a module attribute (a direct import is an F811).
cycle = cleanup_scene.cycle  # a real evolution cycle over a temporary Git repository, outbox and send handler

OWN_CHAT = 4  # the chat a task's own record names; never its Project room


class NotOwed(AssertionError):
    """A delivery dropped while the bindings could not be read: neither sent nor owed (a reported defect)."""


def _require_owed(rows, what, escaped=None):
    if rows:
        return
    where = "" if escaped is None else " ({} escaped via {})".format(type(escaped).__name__, " -> ".join(
        frame.name for frame in traceback.extract_tb(escaped.__traceback__)[-9:]))
    raise NotOwed(f"{what} is neither sent nor owed while the bindings cannot be read{where}")


def _bound(root, task_id, project="lineage-room"):
    """TASK bound to a real Project through the production writer; that Project room's chat."""
    from ouroboros.projects_registry import bind_task_to_project, project_chat_for_task

    bind_task_to_project(root, task_id, project, origin={"absent": "system"})
    room = project_chat_for_task(root, task_id, strict=True)
    assert room and room != OWN_CHAT
    return room


def _owed(root, task_id):
    from supervisor.terminal_delivery import pending_deliveries

    return [row for row in pending_deliveries(root) if row.get("task_id") == task_id]


def _sent(queue, task_id=None):
    return [event for event in queue.events
            if event.get("type") == "send_message" and task_id in (None, event.get("task_id"))]


@pytest.mark.parametrize("status", ["cancelled", "completed", "failed"])
def test_custody_lanes_owe_the_terminal_message_until_the_bindings_name_its_room(tmp_path, status):
    """terminal_delivery.py:1443 (salvage), :884/:944 (completed answer), :1137 (open-runs notice) on the custody
    lanes. Unreadable bindings: the miss lane answers False, its "leave the intent open" (cancel_publication
    ``_settle_or_reopen_intent``; queue_timeouts keeps the row in custody), and so does the kill path's owed
    registration (task_lifecycle releases its claim). Nothing is sent, owed at a guessed room or receipted; once the
    bindings read, the retried call owes and sends the message in the bound Project room."""
    from supervisor import cancel_publication, terminal_delivery as td

    tid = f"lane-{status}"
    room = _bound(tmp_path, tid)
    write_task_result(tmp_path, tid, status, chat_id=OWN_CHAT, result="the retained answer")
    row = {"task_id": tid, "chat_id": OWN_CHAT, "result": "the retained answer"}
    runs = ["run-open"] if status == "failed" else []  # a failed outcome speaks only of its open runs here
    queue = _CaptureQueue()

    break_bindings(tmp_path)
    handed = td.deliver_miss_lane_outcome(tmp_path, tmp_path, row, tid, status, event_queue=queue,
                                          unreconciled_runs=runs)
    if handed:  # the salvage receipt is owed in the outbox at its unbound address, which the send seam's strict
        # room rule corrects or holds (test_task_room_rule: the seam), never delivers as if unbound
        assert status == "cancelled" and [owed["chat_id"] for owed in _owed(tmp_path, tid)] == [OWN_CHAT]
        return
    if status != "failed":  # the kill path owes a cancelled or completed outcome before it settles the intent
        assert cancel_publication._register_owed_terminal_delivery(
            SimpleNamespace(DRIVE_ROOT=tmp_path), {"chat_id": OWN_CHAT}, tid, load_task_result(tmp_path, tid),
            deliver=True) is False
    assert _sent(queue) == [] and _owed(tmp_path, tid) == []
    assert "cancel_receipt" not in load_task_result(tmp_path, tid)  # no receipt names a message that is not owed

    heal_bindings(tmp_path)
    assert td.deliver_miss_lane_outcome(tmp_path, tmp_path, row, tid, status, event_queue=queue,
                                        unreconciled_runs=runs) is True
    [event] = _sent(queue)
    assert event["chat_id"] == room
    assert [owed["chat_id"] for owed in _owed(tmp_path, tid)] == [room]


def _emit_final(root, monkeypatch, task_id):
    """The real end-of-task emission of an ordinary root whose model wrote its final answer; the StoreError that
    escaped it, else None."""
    from ouroboros import agent_task_pipeline as pipeline

    class Env:
        drive_root = root

        def drive_path(self, sub):
            path = root / sub
            path.mkdir(parents=True, exist_ok=True)
            return path

    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *_a, **_kw: None)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    try:
        pipeline.emit_task_results(
            Env(), None, None, [], {"id": task_id, "type": "task", "chat_id": OWN_CHAT, "text": "hello"},
            "the final answer", {"terminal_origin": "model_final", "rounds": 1, "cost": 0.0},
            {"tool_calls": [], "reasoning_notes": []}, time.time() - 1.0, root / "logs",
            ctx=SimpleNamespace(pending_restart_reason=None))
    except StoreError as exc:
        return exc
    return None


def test_a_root_final_is_owed_while_the_bindings_cannot_be_read(tmp_path, monkeypatch):
    """terminal_delivery.py:944 via task_finalization.py:389 (and agent_task_pipeline.py:983 for a host notice). The
    final names its producer's chat; the send seam's strict room rule places a durable row (message_bus.py:1295-1309),
    so the bindings decide nothing here, bound or not. Readable or not, the answer must be owed for the replay."""
    assert _emit_final(tmp_path, monkeypatch, "final-readable") is None
    [owed] = _owed(tmp_path, "final-readable")
    assert owed["delivery_id"].startswith("final:final-readable:") and owed["text"] == "the final answer"

    break_bindings(tmp_path)
    escaped = _emit_final(tmp_path, monkeypatch, "final-unreadable")
    _require_owed(_owed(tmp_path, "final-unreadable"), "an ordinary root's final answer", escaped)


def test_a_reaped_task_salvage_is_owed_while_the_bindings_cannot_be_read(tmp_path, monkeypatch):
    """terminal_delivery.py:1443 via deliver_unreviewed_salvage from the reaper's non-retry reap."""
    from supervisor import task_reaper, workers

    queue = _CaptureQueue()
    monkeypatch.setattr(workers, "get_event_q", lambda create=True: queue)
    reaper_queue = SimpleNamespace(DRIVE_ROOT=tmp_path, _task_drive_for_task=lambda _task, _tid: tmp_path)

    def reap(task_id):
        write_task_result(tmp_path, task_id, "failed", chat_id=OWN_CHAT, reason_code="idle_timeout",
                          result="Task killed by idle_timeout after 9s.")
        task_reaper._deliver_reap_salvage(reaper_queue, {"id": task_id, "chat_id": OWN_CHAT}, task_id,
                                          "idle_timeout", [])

    room = _bound(tmp_path, "reap-readable")
    reap("reap-readable")
    [event] = _sent(queue, "reap-readable")
    assert event["chat_id"] == room and [row["chat_id"] for row in _owed(tmp_path, "reap-readable")] == [room]

    _bound(tmp_path, "reap-unreadable")
    break_bindings(tmp_path)
    reap("reap-unreadable")
    _require_owed(_owed(tmp_path, "reap-unreadable"), "the reaped task's salvage receipt")
    assert [row["chat_id"] for row in _owed(tmp_path, "reap-unreadable")] == [OWN_CHAT], "its unbound address only"


def test_the_project_row_keeps_its_readiness_until_the_bindings_name_the_answer_room(tmp_path, monkeypatch, caplog):
    """terminal_projection.py:209 (current_answer_delivery, from _append_project): a root's Project row binds its
    answer's delivery at the answer's room. Unreadable bindings defer the settlement (terminal_projection.py:779)
    with its readiness kept for the reconcile pass and write no row; readable, the row names the bound room."""
    from ouroboros.terminal_projection import SETTLEMENT_DEFERRED, settle_terminal_projection, terminal_projection_owed
    from supervisor import terminal_delivery as td, workers
    from tests._dialogue import chat_rows

    queue = _CaptureQueue()
    monkeypatch.setattr(workers, "get_event_q", lambda create=True: queue)
    tid, words = "root-turned", "the answer"
    room = _bound(tmp_path, tid)
    event = {"task_id": tid, "chat_id": room, "text": words, "delivery_id": td.delivery_id_for(tid, words)}
    assert td.register_pending_delivery(tmp_path, event)
    with monkeypatch.context() as worker:  # a worker's retirement records the mark and its copy, no chat notice
        worker.setattr("ouroboros.utils.in_worker_process", lambda: True)
        td._retire_exhausted(tmp_path, [event])  # the answer gave up at its Project room
    # The task began in its own chat and was turned into the Project: its record keeps that chat.
    write_task_result(tmp_path, tid, "completed", _terminal_observed=True, chat_id=OWN_CHAT, result=words)

    def card_rows():
        return [row for row in chat_rows(tmp_path) if row.get("summary_id") == f"task-terminal:{tid}"]

    break_bindings(tmp_path)
    waits = {}
    with caplog.at_level(logging.WARNING, logger="ouroboros.terminal_projection"):
        assert settle_terminal_projection(tmp_path, tid, waits=waits) == SETTLEMENT_DEFERRED
    [deferral] = [record for record in caplog.records if "Terminal projection deferred" in record.getMessage()]
    assert "lineage_chat_id" in "".join(traceback.format_exception(*deferral.exc_info))  # this caller's read
    assert waits == {} and terminal_projection_owed(tid, load_task_result(tmp_path, tid))  # the next pass retries
    assert card_rows() == [] and _sent(queue) == []

    heal_bindings(tmp_path)
    settle_terminal_projection(tmp_path, tid)
    [card] = card_rows()
    assert card["terminal_delivery"]["chat_id"] == room
    assert card["terminal_delivery"]["delivery_id"] == event["delivery_id"]


def _deliver_held(scene):
    """The supervisor's send handler over what the bus holds; a durable row whose room the store cannot name raises
    at the send seam and keeps its outbox debt, as the event dispatcher leaves it (supervisor/events.py:500-506)."""
    from supervisor import events_chat_delivery as delivery

    for event in scene.bus.drain():
        with contextlib.suppress(StoreError):
            delivery._handle_send_message(dict(event), scene.ctx)


def test_an_evolution_cleanup_row_is_owed_while_the_bindings_cannot_be_read(cycle):
    """evolution_cleanup.py:345. The cleanup's fact still reaches the task result and the campaign transaction."""
    from ouroboros.projects_registry import bind_task_to_project, project_chat_for_task
    from supervisor import terminal_delivery as td
    from tests.test_evolution_cleanup_placement import live_rooms

    bind_task_to_project(cycle.data, cleanup_scene.TASK, "evolution-room", origin={"absent": "system"})
    room = project_chat_for_task(cycle.data, cleanup_scene.TASK, strict=True)
    cleanup_scene.dirty(cycle)
    break_bindings(cycle.data)
    first = cycle.end()
    _deliver_held(cycle)
    oids = cleanup_scene.stash_oids(cycle)
    assert first["transaction"]["cleanup_stash_oids"] == oids != []  # the move happened and stays on record
    assert live_rooms(cycle) == []  # no room heard it, the task's own chat included
    owed = [row for row in _owed(cycle.data, cleanup_scene.TASK)
            if str(row.get("delivery_id") or "").startswith("evolution-cleanup:")]

    heal_bindings(cycle.data)
    replay = cycle.end()  # the same transaction's duplicate terminal
    cycle.deliver()  # its copy waits behind the first send the refusal still holds for this exact row
    td.replay_pending_deliveries(cycle.data, event_queue=cycle.bus)  # the delivery duty resumes that held send
    assert replay["replay"] is True and live_rooms(cycle) == [room]
    [row] = cleanup_scene.rows(cycle, room)
    assert oids[0] in row["text"] and cleanup_scene.rows(cycle) == []
    _require_owed(owed, "the evolution cleanup's card row")


def test_a_body_adoption_row_is_owed_while_the_bindings_cannot_be_read(tmp_path, monkeypatch):
    """body_adoption.py:810. The adoption fact still lands on the task result (written before the room read)."""
    from ouroboros import body_adoption
    from supervisor import workers

    queue = _CaptureQueue()
    monkeypatch.setattr(workers, "get_event_q", lambda create=True: queue)

    def publish(task_id):
        write_task_result(tmp_path, task_id, "completed", chat_id=OWN_CHAT, result="Fixed the composer focus.")
        result = {"task_id": task_id, "adoption_id": f"adoption-{task_id}", "outcome": "adopted",
                  "candidate": "c" * 40, "previous": "", "branch": "ouroboros", "card_row_revision": 1}
        body_adoption._publish_on_task(tmp_path, tmp_path, result, "Adopted candidate commit cccccccccccc.")

    room = _bound(tmp_path, "adopt-readable")
    publish("adopt-readable")
    [event] = _sent(queue, "adopt-readable")
    assert event["chat_id"] == room and [row["chat_id"] for row in _owed(tmp_path, "adopt-readable")] == [room]

    _bound(tmp_path, "adopt-unreadable")
    break_bindings(tmp_path)
    with contextlib.suppress(Exception):  # boot's follow-up step logs a failure and moves on (settle_on_boot)
        publish("adopt-unreadable")
    adoptions = load_task_result(tmp_path, "adopt-unreadable")["body_adoptions"]
    assert [fact["adoption_id"] for fact in adoptions] == ["adoption-adopt-unreadable"]
    assert all(row["chat_id"] == OWN_CHAT for row in _owed(tmp_path, "adopt-unreadable")), "its unbound address only"
    _require_owed(_owed(tmp_path, "adopt-unreadable"), "the body adoption's card row")


def test_a_task_whose_own_chat_an_older_body_wrote_as_text_keeps_its_address(tmp_path):
    """R2-6: the task's own chat as older bodies wrote it (text, a JSON real) still addresses its terminal row; a
    boolean is no chat; an exact integer reads as itself; a binding still wins."""
    from supervisor.terminal_delivery import lineage_chat_id, send_address

    for written, read in (("123", 123), (123.0, 123), (123, 123), (True, 0), ("not-a-chat", 0), (None, 0)):
        assert lineage_chat_id(tmp_path, {"chat_id": written}, "unbound-task") == read, written
    room = _bound(tmp_path, "bound-task")
    assert lineage_chat_id(tmp_path, {"chat_id": "123"}, "bound-task") == room
    break_bindings(tmp_path)
    assert send_address(tmp_path, {"chat_id": "123"}, "bound-task") == 123, "unreadable: its own chat, held by the seam"
    heal_bindings(tmp_path)
