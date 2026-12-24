"""A correspondent's turn that an update or a Restart cut comes back as the same turn (owner, 22 December 2026).

End to end, for each moment the cut can fall on: attempt 1 runs in a process of its own and dies inside a tool call
(``tests/presence_cut_turn.py``); here the real stop names, kills and keeps it, the real boot restores the saved queue
under the acknowledged receipt, the lane assigns the returned row to an idle carrier and the real worker body runs it.
Scripted: the model's words, the connector's tools, the launcher's acknowledgement.
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import pytest

from tests import presence_cut_turn as fixture

REPO = pathlib.Path(__file__).resolve().parents[1]
RESUMED = "[PRESENCE CONVERSATION RESUMED]"


@pytest.fixture
def cut_turn(tmp_path, monkeypatch):
    """The data root attempt 1 left, with the turn's lane row as its admission and dispatch wrote it."""
    from tests.test_presence_continuation import _build_harness_repo

    def cut(ending):
        case = pathlib.Path(tempfile.mkdtemp(dir=tmp_path))
        root, repo = case / "data", case / "repo"
        root.mkdir()
        repo.mkdir()
        _build_harness_repo(repo)
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(REPO),  # this process's own data root, as here
               "OUROBOROS_TASK_REVIEW_MODE": "off", "OUROBOROS_REVIEW_ENFORCEMENT": "advisory", "TOTAL_BUDGET": "10",
               "OUROBOROS_SAFETY_MODE": "off", "MCP_ENABLED": "false"}
        child = subprocess.Popen([sys.executable, "-m", "tests.presence_cut_turn", str(root), str(repo), ending], cwd=REPO,
                                 env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            out, err = child.communicate(timeout=180)
        except subprocess.TimeoutExpired:
            child.kill()
            out, err = child.communicate()
        assert child.returncode == 9, out[-2000:] + err[-4000:]
        for name in ("OUROBOROS_TASK_REVIEW_MODE", "OUROBOROS_REVIEW_ENFORCEMENT", "OUROBOROS_SAFETY_MODE", "MCP_ENABLED"):
            monkeypatch.setenv(name, env[name])
        return _Turn(root, repo, monkeypatch, child.pid)

    return cut


class _Turn:
    def __init__(self, root, repo, monkeypatch, pid):
        from ouroboros import presence_carrier
        from ouroboros.presence_runner import presence_event_identity
        from supervisor import worker_pool_lifecycle
        from tests.conversation_carrier_support import lane_row

        self.root, self.repo, self.patch = root, repo, monkeypatch
        self.queue, self.workers = fixture.install(root, monkeypatch)
        self.event, admission = fixture.event(), fixture.admission()
        seed = presence_carrier.presence_seed_task(
            admission=admission, event=self.event, skill_name="telegram-bot", staged_files=[], gate_wait=True,
            event_payload={key: getattr(self.event, key) for key in (
                "source_event_id", "provider", "account_id", "conversation_id", "thread_id", "conversation_key", "actor",
                "conversation", "message", "text")})
        self.id, self.identity = seed["id"], presence_event_identity(admission.binding_id, self.event)
        slot = lane_row(self.workers, {**seed, "_execution_owner": {"kind": "presence"}}, wid=97)
        for claim in (self.row.get("launch_handoffs") or {}).values():  # the exit door retires what this very process held
            slot.process_birth = claim["local_owner"]["process_birth"]
        alive = [False]  # its process is the dead child
        slot.proc = SimpleNamespace(pid=pid, exitcode=-9, is_alive=lambda: alive[0], join=lambda *_a, **_k: None,
                                    terminate=lambda: None, kill=lambda: None)
        for module in (self.workers, worker_pool_lifecycle):
            monkeypatch.setattr(module, "kill_worker_tree", lambda _pid, **_k: None)  # no pid is ever signalled

    @property
    def row(self):
        from ouroboros.task_results import load_task_result

        return load_task_result(self.root, self.id) or {}

    def poll(self):
        """What the connector's poll and its resend of the same event hear now."""
        from ouroboros.gateway.host_service_places import _queue_custody_refusal
        from ouroboros.presence_events import PresenceTurnError
        from ouroboros.presence_recovery import retained_work_view

        status, body = retained_work_view(self.row, self.id, self.root)
        try:
            _queue_custody_refusal(self.root, self.id, self.identity)
            resend = ""
        except PresenceTurnError as refusal:
            resend = refusal.custody
        return status, body["status"], resend

    def write_again(self):
        from ouroboros.presence_runner import capture_presence_event

        capture_presence_event(fixture.admission(), fixture.event(43, fixture.AGAIN), drive_root=self.root)

    def stop(self, *, captured=False, names=True):
        """The returning door: its list, then the worker stop that keeps what it named. ``names`` False: Quit's."""
        from ouroboros import custody_owed
        from supervisor import restart_retention, worker_pool_lifecycle

        named = restart_retention.prepare_restart_returns(self.root, self.workers.RUNNING, self.workers.PENDING,
                                                          transaction_id="tx-return", quiz_reader=False) if names else set()
        batch = restart_retention.capture_update_returns(
            self.root, self.workers.RUNNING, self.workers.WORKERS, return_ids=named) if captured else None
        assert worker_pool_lifecycle.kill_workers_for_update(
            result_reason="Task interrupted by an owner-requested managed update.", terminal_status="interrupted") == []
        custody_owed.drain()  # the server's driver writes what the exit door owes: this process's calls act no more
        return named, batch

    def boot(self, *, acknowledged=True):
        """The next process: empty tables, the saved queue restored under the receipt the launcher acknowledged."""
        from ouroboros import delegate_recovery

        if acknowledged:
            delegate_recovery._write_restart_transaction(self.root, {
                **delegate_recovery._read_restart_transaction(self.root, "tx-return"),
                "status": "normal_exit_acknowledged", "exit_code": 42})
        self.workers.PENDING[:] = []
        self.workers.RUNNING.clear()
        self.workers.WORKERS.clear()
        self.queue.restore_pending_from_snapshot()
        return self.pending()

    def pending(self):
        return [row for row in self.workers.PENDING if row["id"] == self.id]

    def tick(self):
        """What every assignment pass does before it looks for a carrier."""
        from supervisor import task_admission, worker_assignment

        worker_assignment._tick_parked_work(self.queue)
        with self.queue._queue_lock:
            task_admission.revalidate_project_holds()

    def run(self):
        """The lane gives the returned row to its idle carrier, whose worker body runs it; ``(inputs, sends)``."""
        from ouroboros import loop
        from supervisor import worker_assignment
        from tests.conversation_carrier_support import carry, install_lane_spare

        inputs, sends = [], []

        def model(messages):
            inputs.append(json.loads(json.dumps(messages, default=str)))
            return {"content": None, "tool_calls": [fixture.call("presence_finish", "final", outcome="message", message=fixture.FINAL)]}

        def tool(_task):
            return lambda _ctx, text="": sends.append(text) or "sent"

        Author, scripted = fixture.author(self.root, self.repo, model, [], dict.fromkeys(("room_send", "room_react", "room_work"), tool))
        self.patch.setattr(loop, "call_llm_with_retry", scripted)
        self.patch.setattr("ouroboros.agent.make_agent", lambda **_k: Author())
        self.patch.setattr("ouroboros.owner_wait.rebind_restored_route", lambda *_a, **_k: (None, "max"))  # no fitted plan here
        self.patch.setattr(self.workers, "REPO_DIR", self.repo)
        install_lane_spare(self.workers, 94)  # my human's spare stays theirs
        slot = install_lane_spare(self.workers, 95)
        self.tick()
        assert worker_assignment._assign_returned_turns(self.queue, 10.0, set())
        meta = self.workers.RUNNING[self.id]
        assert (meta["lane"], meta["attempt"]) == ("conversation", 2) and not self.pending()
        assert meta["task"]["_execution_owner"]["kind"] == "presence"
        carrier = self.workers.WORKERS[meta["worker_id"]]
        assert self.poll() == (202, "pending", "queued")  # it runs again under the queue's custody
        carry(self.workers, carrier, Author())
        assert slot.wid in (94, 95)
        return inputs, sends


_SEEN = {  # what the returned author is shown of its own cut attempt, beside the words that came since
    "reaction": "reacted", "half_the_work": "history: nothing earlier",
    "sent_letter": f'delivery delivered for this turn: "{fixture.SENT}"', "before_any_call": fixture.ASKED,
    "ready_answer": "Completion held, nothing was sent: context arrived after this answer was prepared",
}


@pytest.mark.parametrize("ending", fixture.ENDINGS)
def test_a_cut_turn_comes_back_reads_what_came_since_and_answers_once(cut_turn, ending):
    """21 December, about 16:20: an update cut four of Ouroboros's conversations in the middle, nobody was answered.
    The same turn continues from its last saved step: its letter does not go twice, its person hears one answer, and
    at no moment between the kill and that answer does the connector hear that the turn failed."""
    turn = cut_turn(ending)
    assert turn.poll()[:2] == (202, "pending")  # killed, and its row still stands: nothing decided it yet
    turn.write_again()
    named, _ = turn.stop()
    assert turn.id in named and turn.workers.RUNNING[turn.id]["retained_for_boot"]
    assert turn.poll() == (202, "pending", "queued")
    [row] = turn.boot()
    assert row["_attempt"] == 2 and "_presence_run" not in row and turn.poll() == (202, "pending", "queued")
    inputs, sends = turn.run()
    assert len(inputs) == 1 and sends == []  # one look by the mind, no tool of the cut attempt run again
    read = "\n".join(str(message.get("content")) for message in inputs[0])
    assert RESUMED in read and _SEEN[ending] in read and fixture.AGAIN in read
    assert (turn.row["status"], turn.row["task_attempt"]) == ("completed", 2)
    from ouroboros.presence_recovery import retained_work_view
    status, body = retained_work_view(turn.row, turn.id, turn.root)
    assert (status, body["status"], body["text"]) == (200, "completed", fixture.FINAL)


@pytest.mark.parametrize("waited", [False, True], ids=["carried", "awaited-its-carrier"])
def test_an_update_that_failed_after_its_stop_hands_the_turn_back_in_the_same_process(cut_turn, monkeypatch, waited):
    """A turn that still awaited its carrier as the update took its list may be handed one before the stop: the failed
    update knows that process too, else it could never open for work again."""
    from supervisor import conversation_lane, restart_retention

    turn = cut_turn("sent_letter")
    if waited:
        capture, meta = restart_retention.capture_update_returns, turn.workers.RUNNING[turn.id]
        slot = turn.workers.WORKERS[meta["worker_id"]]

        def before_its_carrier(*args, **kwargs):
            meta["worker_id"] = slot.busy_task_id = None
            batch = capture(*args, **kwargs)
            assert batch["rows"][turn.id]["proc"] is None and conversation_lane.hand_to_carrier(meta, slot)
            return batch

        monkeypatch.setattr(restart_retention, "capture_update_returns", before_its_carrier)
    _named, batch = turn.stop(captured=True)
    batch["quiesced"] = True
    assert restart_retention.recover_aborted_update(turn.root, turn.workers.RUNNING, turn.workers.PENDING)
    [row] = turn.pending()
    assert row["_attempt"] == 2 and row["_working_recovery"]["cause"] == "update_aborted" and "_presence_run" not in row
    assert row["metadata"]["presence_request_waits"] is False and turn.poll() == (202, "pending", "queued")
    inputs, sends = turn.run()  # its admission is verified by the ordinary tick, never held for a Resume
    assert len(inputs) == 1 and sends == [] and turn.row["status"] == "completed"


def test_a_returned_turn_that_still_waits_when_the_application_quits_ends_but_a_moved_one_never_goes_unread(cut_turn, monkeypatch):
    """Quit names nothing, so its next boot keeps no correspondent's turn from the queue. A binding that does not answer
    proves no such turn: the row may be my human's Project work under its Pause, which only their Resume may end."""
    from ouroboros import presence_carrier
    from ouroboros.store import StoreBusy

    turn = cut_turn("half_the_work")
    turn.stop()
    assert turn.boot() and turn.queue.persist_queue_snapshot(reason="quit")
    with monkeypatch.context() as gap:
        gap.setattr(presence_carrier, "moved_text_turn_binding", lambda *_a: (_ for _ in ()).throw(StoreBusy("binding")))
        assert turn.boot(acknowledged=False), "an unread binding dropped the row"
    assert turn.boot(acknowledged=False) == [] and turn.poll()[:2] == (200, "failed")


def test_an_unread_binding_at_quit_ends_no_work_my_human_moved_to_a_project(cut_turn, monkeypatch):
    """The same while the turn still ran: the stop keeps its row, and the next start, once it can read the move, holds it
    for Resume. A turn that was not moved ends there."""
    from ouroboros import presence_carrier
    from ouroboros.store import StoreBusy

    for moved in ({"project_id": "project"}, {}):
        turn = cut_turn("half_the_work")
        with monkeypatch.context() as gap:
            gap.setattr(presence_carrier, "moved_text_turn_binding", lambda *_a: (_ for _ in ()).throw(StoreBusy("binding")))
            turn.stop(names=False)
        assert turn.workers.RUNNING[turn.id]["retained_for_boot"], "an unread binding ended the work"
        monkeypatch.setattr(presence_carrier, "moved_text_turn_binding", lambda *_a: moved)
        assert [row["id"] for row in turn.boot(acknowledged=False)] == ([turn.id] if moved else [])


def test_the_owners_restart_lists_a_turn_that_started_while_it_asked_works_about_their_waits(tmp_path, monkeypatch):
    """The Restart copied what runs, then read each work's wait, then closed the door: a message landing in between ran
    outside the list and its answer was lost."""
    from ouroboros import owner_wait, server_restart
    from supervisor import queue as shared_queue
    from tests.conversation_carrier_support import lane_row

    root = tmp_path / "data"
    root.mkdir()
    _queue, workers = fixture.install(root, monkeypatch)
    monkeypatch.setattr(server_restart, "DATA_DIR", root)
    monkeypatch.setitem(server_restart._LAST_RETURN_TX, "id", "tx-owner")
    late = {"id": "presence-late", "type": "presence", "source": "presence", "chat_id": -5, "_is_direct_chat": True,
            "_presence_turn": True, "_execution_owner": {"kind": "presence"}, "metadata": {"presence": {"event": {}}}}

    def asks_about_waits(*_a, **_k):
        lane_row(workers, late, wid=98)
        return set()

    monkeypatch.setattr(owner_wait, "prepare_owner_wait_handoffs", asks_about_waits)
    try:
        returning, _waits = server_restart._prepare_owner_restart_returns(SimpleNamespace(RUNNING=workers.RUNNING))
    finally:
        shared_queue.reopen_queue_returns("owner_restart")
    assert returning == {"presence-late"}


def test_my_humans_stop_ends_a_turn_the_update_keeps_for_the_next_start(cut_turn):
    """Between the kill and the next start nothing runs it: "not active" would forget the Stop, and it would return."""
    from ouroboros.cancel_intents import request_cancel
    from supervisor.task_lifecycle import cancel_task_custody

    turn = cut_turn("half_the_work")
    turn.stop()
    request_cancel(turn.root, turn.id, source="web", requested_by="owner")
    cancel_task_custody(turn.id)
    assert turn.boot() == [] and turn.row["status"] == "cancelled" and turn.poll()[:2] == (200, "cancelled")


def test_a_stop_pressed_before_the_next_start_restored_its_queue_is_not_forgotten(cut_turn, monkeypatch):
    from ouroboros.cancel_intents import active_intent, request_cancel
    from supervisor import queue_publication
    from supervisor.task_lifecycle import cancel_task_custody

    turn = cut_turn("half_the_work")
    turn.stop()
    turn.workers.RUNNING.clear()  # the next process serves already, and its restore is still owed
    turn.workers.WORKERS.clear()
    request_cancel(turn.root, turn.id, source="cli", requested_by="owner")
    with monkeypatch.context() as owed:
        owed.setattr(queue_publication, "saved_queue_blocks_absence", lambda: True)
        cancel_task_custody(turn.id)
    assert active_intent(turn.root, turn.id, strict=True) and turn.boot() == []


def test_a_returned_turn_that_meets_a_spent_budget_ends_as_a_new_one_would(cut_turn, monkeypatch):
    """Nobody in its place could press Resume: held for one, it would read "pending" there for good."""
    from supervisor import state, worker_assignment

    turn = cut_turn("half_the_work")
    turn.stop()
    [row] = turn.boot()
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 0.0)
    monkeypatch.setattr(worker_assignment, "_price_queue_at_limit", lambda *_a, **_k: True)
    monkeypatch.setitem(worker_assignment._PAID_AT_LIMIT, row["id"], True)
    monkeypatch.setattr(turn.workers, "reconstruct_task_cost", lambda *_a, **_k: {"cost_accounting_status": "available", "total_rounds": 2})
    worker_assignment._assign_before_capacity()
    assert turn.pending() == [] and (turn.row["status"], turn.row["reason_code"]) == ("failed", "budget_exhausted")


def test_a_call_that_is_over_holds_no_returned_turn_and_one_that_may_still_act_does(tmp_path, monkeypatch):
    """A dead worker's send and a call whose answer was lost on the way (an MCP server's) never settle: waiting for them
    held the conversation and its slot for good. A lend while the author lives still waits for the second."""
    from ouroboros import tool_custody
    from ouroboros.presence_carrier import _CALL_OVER
    from ouroboros.presence_continuation import _custody_blockers

    reasons = ["owner_ended_effect_unknown", "returned_effect_unconfirmed", "merge_effect_unknown", "local_completion_unknown",
               "local_call_live"]
    monkeypatch.setattr(tool_custody, "retained_tool_custody", lambda *_a, **_k: [{"reason": reason} for reason in reasons])
    held = lambda **over: [row["reason"] for row in _custody_blockers(tmp_path, "t", scope=True, **over)]  # noqa: E731
    assert held(over=_CALL_OVER) == reasons[3:] and held() == reasons[1:]


def test_a_log_that_does_not_answer_leaves_a_gap_in_the_note_and_never_ends_the_turn(tmp_path, monkeypatch):
    from ouroboros import dialogue_store, presence_carrier
    from ouroboros.store import StoreBusy

    monkeypatch.setattr(dialogue_store, "stream_end", lambda *_a, **_k: (_ for _ in ()).throw(StoreBusy("dialogue")))
    task = {"id": "t", "chat_id": -5, "_working_recovery": {"saved_at": "2026-12-22T10:00:00+00:00"}}
    assert presence_carrier._saved_cursor(tmp_path, task, {}, None) == {}


@pytest.mark.parametrize("action", ["finish", "stop"])
def test_nothing_a_cut_turn_had_chosen_ends_it_before_it_reads_what_came_since(monkeypatch, action):
    """The save falls between a batch and the loop reading the end that batch asked for, the author's own stop too: the
    returning loop takes that end first (``drain_before_completion``) and holds it for one round."""
    from ouroboros import loop_completion_schema as schema

    held = []
    monkeypatch.setattr(schema, "hold_selection_for_context", lambda *_a, **kwargs: held.append(kwargs["origin"]))
    live = SimpleNamespace(_presence_returned=True, _completion_selected={"action": action, "answer": "Partial."})
    ctx = SimpleNamespace(messages=[], incoming_messages=None, drive_root=None, task_id="t", event_queue=None,
                          owner_msg_seen=set(), llm_trace={})
    for _round in range(2):
        schema.drain_before_completion(SimpleNamespace(_ctx=live), ctx, pending_candidate=False, drain=lambda *_a, **_k: {})
    assert held == ["selection"]  # once: the next round is the author's own


@pytest.mark.parametrize("task, parked_by", [
    ({"_working_recovery": {"cause": "restart"}, "budget_resumed_at": "2026-12-22T10:00:00+00:00"}, "restart"),
    ({"_seed_return": {"from_attempt": 1}}, "restart"),
    ({"_working_recovery": {"cause": "restart"}, "_budget_pause_resume": {"pause": {}}, "_seed_return": {}}, "pause"),
    ({"budget_resumed_at": "2026-12-22T10:00:00+00:00"}, "pause")],
    ids=["cut_after_an_earlier_resume", "cut_before_any_call", "resumed_from_its_pause", "a_start_the_owner_released"])
def test_what_parked_a_turn_is_the_continuation_it_runs_on(task, parked_by):
    """A ready answer of a turn an update cut is read against what came since, also when my human once resumed it."""
    from ouroboros.presence_carrier import _SavedCarrier

    assert _SavedCarrier({"id": "t", **task}, REPO, None, None, None, None).parked_by == parked_by


def test_a_turn_cut_before_its_first_call_returns_with_its_files(tmp_path):
    from ouroboros.presence_carrier import saved_turn_record

    manifest = [{"ordinal": 0, "status": "staged", "root": "artifact_store", "relpath": "attachments/photo.jpg",
                 "label": "photo.jpg", "mime": "image/jpeg", "is_image": True}]
    metadata = {"presence_event_identity": "id", "presence": {"observed_text": "What is on it?"}}
    seed = {"id": "t", "chat_id": -5, "text": "What is on it?", "metadata": metadata}
    stored = {"task_id": "t", "metadata": metadata, "task_contract": {"attachment_manifest": manifest}}
    record = saved_turn_record(seed, tmp_path, stored=stored)
    assert record["attachment_manifest"] == manifest  # what ``context._build_attachment_image_blocks`` reads
    assert record["text"].startswith("What is on it?\n\n[ATTACHMENTS]\n") and "photo.jpg" in record["text"]
    del stored["task_contract"]["attachment_manifest"]
    assert saved_turn_record(seed, tmp_path, stored=stored)["text"] == "What is on it?"


def test_a_stop_that_returns_nothing_ends_the_turn_as_before(cut_turn):
    """Quit, an application crash and Panic name nothing: nobody in the place could press Resume, so the turn is
    neither returned nor held for one, and its place hears its end."""
    turn = cut_turn("half_the_work")
    turn.stop()
    assert turn.boot(acknowledged=False) == []
    from supervisor.events_budget import budget_hold_fact
    assert not any(budget_hold_fact(row) for row in turn.workers.PENDING)
    assert turn.poll()[:2] == (200, "failed")


def test_a_neighbour_turn_that_runs_first_knows_the_cut_one_is_back(cut_turn):
    from ouroboros.presence_context import _previous_turn_line
    from ouroboros.presence_runner import current_previous_turn

    turn = cut_turn("sent_letter")
    turn.stop()
    turn.boot()
    previous, others = current_previous_turn(turn.root, turn.event.conversation_key)
    line = _previous_turn_line(previous)
    assert f"task {turn.id}" in line and "was cut by the application's restart before its end" in line
    assert fixture.SENT in line and "do not redo its work" in line
    assert others == [{"task_id": turn.id, "status": "running"}]  # and listed as still responsible, as a yielded one is


def test_a_returned_conversation_is_not_counted_among_my_humans_tasks(tmp_path):
    from ouroboros.server_process import restored_queue_parts

    turn = {"id": "presence-1", "type": "presence", "_presence_turn": True, "_is_direct_chat": True, "metadata": {"presence": {}}}
    task = {"id": "task-1", "type": "task", "metadata": {}}
    assert restored_queue_parts(1, [turn], tmp_path) == []
    assert restored_queue_parts(2, [turn, task], tmp_path)[0]["values"] == {"n": 1}
