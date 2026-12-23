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
        root, repo = tmp_path / "data", tmp_path / "repo"
        root.mkdir()
        repo.mkdir()
        _build_harness_repo(repo)
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(REPO),  # this process's own data root, as here
               "OUROBOROS_TASK_REVIEW_MODE": "off", "OUROBOROS_REVIEW_ENFORCEMENT": "advisory", "TOTAL_BUDGET": "10",
               "OUROBOROS_SAFETY_MODE": "off", "MCP_ENABLED": "false"}
        child = subprocess.run([sys.executable, "-m", "tests.presence_cut_turn", str(root), str(repo), ending], cwd=REPO,
                               env=env, text=True, capture_output=True, timeout=180)
        assert child.returncode == 9, child.stdout[-2000:] + child.stderr[-4000:]
        for name in ("OUROBOROS_TASK_REVIEW_MODE", "OUROBOROS_REVIEW_ENFORCEMENT", "OUROBOROS_SAFETY_MODE", "MCP_ENABLED"):
            monkeypatch.setenv(name, env[name])
        return _Turn(root, repo, monkeypatch)

    return cut


class _Turn:
    def __init__(self, root, repo, monkeypatch):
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
        alive = [False]  # its process is the dead child
        slot.proc = SimpleNamespace(pid=2147480097, exitcode=-9, is_alive=lambda: alive[0], join=lambda *_a, **_k: None,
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

    def stop(self, *, captured=False):
        """The returning door: its list, then the worker stop that keeps what it named."""
        from supervisor import restart_retention, worker_pool_lifecycle

        named = restart_retention.prepare_restart_returns(self.root, self.workers.RUNNING, self.workers.PENDING,
                                                          transaction_id="tx-return", quiz_reader=False)
        batch = restart_retention.capture_update_returns(
            self.root, self.workers.RUNNING, self.workers.WORKERS, return_ids=named) if captured else None
        assert worker_pool_lifecycle.kill_workers_for_update(
            result_reason="Task interrupted by an owner-requested managed update.", terminal_status="interrupted") == []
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


def test_an_update_that_failed_after_its_stop_hands_the_turn_back_in_the_same_process(cut_turn):
    from supervisor import restart_retention

    turn = cut_turn("sent_letter")
    _named, batch = turn.stop(captured=True)
    batch["quiesced"] = True
    assert restart_retention.recover_aborted_update(turn.root, turn.workers.RUNNING, turn.workers.PENDING)
    [row] = turn.pending()
    assert row["_attempt"] == 2 and row["_working_recovery"]["cause"] == "update_aborted" and "_presence_run" not in row
    assert row["metadata"]["presence_request_waits"] is False and turn.poll() == (202, "pending", "queued")
    inputs, sends = turn.run()  # its admission is verified by the ordinary tick, never held for a Resume
    assert len(inputs) == 1 and sends == [] and turn.row["status"] == "completed"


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
