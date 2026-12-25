"""What the evolution scheduler enqueues, replaces and refuses, and what assignment dispatches.

Split out of ``tests/test_evolution_state_integrity_v3.py`` by theme: the bare flag with no
campaign, the active campaign with no source, the owner resume that repairs a legacy
source, the transaction attach and its owner-stop recheck, the uncommitted transaction
replaced only when no worker is reaping, and the exact claim assignment must see.
"""

from __future__ import annotations

import json

import pytest
from types import SimpleNamespace

from tests._evolution_state_shared import (
    _CaptureQueue,
    _active_transaction,
)
from tests._bindings import break_bindings, heal_bindings
from tests.worker_pool_support import affirm_ready


def _assignment_case(tmp_path, monkeypatch, task_id="assign-evo"):
    from supervisor import evolution_lifecycle, state, workers

    state.init(tmp_path)
    state.save_state({})  # an initialized install: only explicit init creates state (#1307)
    monkeypatch.setenv("TOTAL_BUDGET", "0")  # no global limit
    pending, running = [], {}
    monkeypatch.setattr(workers, "PENDING", pending)
    monkeypatch.setattr(workers, "RUNNING", running)
    workers.init(tmp_path, tmp_path)
    campaign = evolution_lifecycle.start_evolution_campaign("Improve", source="test")
    state.update_state(lambda live: live.update(
        evolution_mode_enabled=True,
        evolution_owner_stopped=False,
    ))
    tx = evolution_lifecycle.begin_evolution_transaction(task_id, cycle=1, campaign=campaign)
    task = {
        "id": task_id,
        "type": "evolution",
        "text": "Improve",
        "metadata": {"evolution_transaction": dict(tx)},
    }
    pending.append(task)
    inbox, events = _CaptureQueue(), _CaptureQueue()
    worker = affirm_ready(SimpleNamespace(wid=1, busy_task_id=None, reaping=False, in_q=inbox))
    monkeypatch.setattr(workers, "WORKERS", {1: worker})
    monkeypatch.setattr(workers, "get_event_q", lambda: events)
    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
    return workers, task, tx, worker, inbox, events


def test_scheduler_disables_a_bare_flag_without_campaign(tmp_path, monkeypatch):
    from supervisor import queue, state

    state.init(tmp_path)
    queue.init(tmp_path)
    pending = []
    queue.init_queue_refs(pending, {}, {"value": 0})
    live = state.load_state()
    live.update({
        "owner_chat_id": 1,
        "evolution_mode_enabled": True,
        "post_task_autostop": True,
    })
    state.save_state(live)
    sent = []
    monkeypatch.setattr(queue, "send_with_budget", lambda *args, **kwargs: sent.append(args[1]))

    queue.enqueue_evolution_task_if_needed()

    assert pending == []
    assert state.load_state()["evolution_mode_enabled"] is False
    assert state.load_state()["post_task_autostop"] is False
    assert "active campaign authority" in sent[0]
    event = json.loads((tmp_path / "logs" / "events.jsonl").read_text().splitlines()[-1])
    assert event["type"] == "evolution_authority_missing"


def test_a_campaign_that_was_not_read_turns_nothing_off(tmp_path, monkeypatch):
    """One failed open at a tick: Evolution stayed off until somebody started it again, and was said to have no campaign."""
    from pathlib import Path

    from supervisor import evolution_lifecycle, queue, state

    state.init(tmp_path)
    queue.init(tmp_path)
    queue.init_queue_refs([], {}, {"value": 0})
    state.save_state({**state.load_state(), "owner_chat_id": 1})
    assert evolution_lifecycle.start_evolution_campaign("Improve", source="owner")
    state.update_state(lambda live: live.update(evolution_mode_enabled=True, evolution_owner_stopped=False,
                                                post_task_autostop=True))
    sent, stored, real = [], evolution_lifecycle._evolution_campaign_path(), Path.read_text
    monkeypatch.setattr(queue, "send_with_budget", lambda *args, **kwargs: sent.append(args[1]))
    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", lambda self, *a, **k: (_ for _ in ()).throw(OSError("injected"))
                      if self == stored else real(self, *a, **k))
        queue.enqueue_evolution_task_if_needed()
    live = state.load_state()
    assert (live["evolution_mode_enabled"], live["post_task_autostop"], sent) == (True, True, [])
    assert evolution_lifecycle._read_evolution_campaign()["status"] == "active"
    stored.write_text('{"id": "cut', encoding="utf-8")  # damaged for good: off once, and the way out that works is said
    for _ in range(2):
        queue.enqueue_evolution_task_if_needed()
    assert state.load_state()["evolution_mode_enabled"] is False and len(sent) == 1
    assert "state/evolution_campaign.json" in sent[0] and not evolution_lifecycle.start_evolution_campaign("Again", source="owner")
    stored.unlink()
    assert evolution_lifecycle.start_evolution_campaign("Again", source="owner")


def test_scheduler_refuses_active_campaign_without_source(tmp_path, monkeypatch):
    from supervisor import evolution_lifecycle, queue, state

    state.init(tmp_path)
    state.save_state({})  # an initialized install (#1307)
    queue.init(tmp_path)
    queue.init_queue_refs([], {}, {"value": 0})
    campaign = evolution_lifecycle.start_evolution_campaign("Improve", source="test")
    campaign.pop("source")
    assert evolution_lifecycle._write_evolution_campaign(campaign) is True
    live = state.load_state()
    live.update({"owner_chat_id": 1, "evolution_mode_enabled": True})
    state.save_state(live)
    monkeypatch.setattr(queue, "send_with_budget", lambda *a, **k: None)

    queue.enqueue_evolution_task_if_needed()

    assert state.load_state()["evolution_mode_enabled"] is False


def test_owner_resume_repairs_missing_legacy_campaign_source(tmp_path):
    from supervisor import evolution_lifecycle, queue, state

    state.init(tmp_path)
    queue.init(tmp_path)
    campaign = evolution_lifecycle.start_evolution_campaign("Improve", source="test")
    campaign["status"] = "paused"
    campaign.pop("source")
    assert evolution_lifecycle._write_evolution_campaign(campaign) is True

    resumed = evolution_lifecycle.start_evolution_campaign("", source="owner_chat")

    assert resumed["status"] == "active"
    assert resumed["source"] == "owner_chat"


def test_scheduler_does_not_enqueue_when_transaction_attach_fails(tmp_path, monkeypatch):
    from supervisor import evolution_lifecycle, queue, state

    state.init(tmp_path)
    state.save_state({})  # an initialized install (#1307)
    queue.init(tmp_path)
    pending = []
    queue.init_queue_refs(pending, {}, {"value": 0})
    evolution_lifecycle.start_evolution_campaign("Improve", source="test")
    live = state.load_state()
    live.update({"owner_chat_id": 1, "evolution_mode_enabled": True})
    state.save_state(live)
    monkeypatch.setattr(queue, "begin_evolution_transaction", lambda *a, **k: {})
    monkeypatch.setattr(queue, "send_with_budget", lambda *a, **k: None)

    queue.enqueue_evolution_task_if_needed()

    assert pending == []
    assert state.load_state()["evolution_mode_enabled"] is False


def test_transaction_attach_rechecks_owner_stop_under_state_lock(tmp_path):
    from supervisor import evolution_lifecycle, queue, state

    state.init(tmp_path)
    state.save_state({})  # an initialized install (#1307)
    queue.init(tmp_path)
    campaign = evolution_lifecycle.start_evolution_campaign("Improve", source="test")
    live = state.load_state()
    live.update({"evolution_mode_enabled": False, "evolution_owner_stopped": True})
    state.save_state(live)

    tx = evolution_lifecycle.begin_evolution_transaction(
        "too-late", cycle=1, campaign=campaign,
    )

    assert tx == {}
    assert "active_transaction" not in evolution_lifecycle._read_evolution_campaign()


def test_scheduler_replaces_uncommitted_transaction_lost_before_enqueue(tmp_path, monkeypatch):
    from supervisor import evolution_lifecycle, queue, state

    state.init(tmp_path)
    state.save_state({})  # an initialized install (#1307)
    queue.init(tmp_path)
    pending = []
    queue.init_queue_refs(pending, {}, {"value": 0})
    campaign = evolution_lifecycle.start_evolution_campaign("Improve", source="test")
    live = state.load_state()
    live.update({"owner_chat_id": 1, "evolution_mode_enabled": True})
    state.save_state(live)
    lost = evolution_lifecycle.begin_evolution_transaction(
        "lost-before-enqueue", cycle=1, campaign=campaign,
    )
    monkeypatch.setattr(queue, "send_with_budget", lambda *a, **k: None)

    queue.enqueue_evolution_task_if_needed()

    assert len(pending) == 1
    replacement = pending[0]["metadata"]["evolution_transaction"]
    assert replacement["transaction_id"] != lost["transaction_id"]
    stored = evolution_lifecycle._read_evolution_campaign()
    assert stored["active_transaction"]["transaction_id"] == replacement["transaction_id"]
    assert stored["transaction_history"][-1]["abandoned_reason"] == "dispatch_not_persisted"


def test_scheduler_does_not_replace_transaction_while_worker_is_reaping(tmp_path, monkeypatch):
    from supervisor import evolution_lifecycle, queue

    _campaign, tx = _active_transaction(tmp_path, task_id="reaping-evolution")
    pending = []
    queue.init_queue_refs(pending, {}, {"value": 0})
    assert evolution_lifecycle.update_evolution_transaction(
        tx["task_id"], dispatch_status="reaping",
    )
    monkeypatch.setattr(queue, "send_with_budget", lambda *args, **kwargs: None)

    queue.enqueue_evolution_task_if_needed()

    assert pending == []
    stored = evolution_lifecycle._read_evolution_campaign()["active_transaction"]
    assert stored["transaction_id"] == tx["transaction_id"]
    assert stored["dispatch_status"] == "reaping"


def test_timeout_marks_evolution_reaping_before_scheduler_can_replace_it(tmp_path, monkeypatch):
    from supervisor import evolution_lifecycle, queue

    _campaign, tx = _active_transaction(tmp_path, task_id="timeout-evolution")
    pending = []
    running = {
        tx["task_id"]: {
            "task": {
                "id": tx["task_id"],
                "type": "evolution",
                "chat_id": 1,
                "metadata": {"evolution_transaction": dict(tx)},
            },
            "started_at": 1.0,
            "last_heartbeat_at": 1.0,
            "worker_id": 7,
            "attempt": 1,
        }
    }
    queue.init_queue_refs(pending, running, {"value": 0})
    worker = SimpleNamespace(busy_task_id=tx["task_id"], proc=None, reaping=False)
    workers_view = SimpleNamespace(WORKERS={7: worker})
    reaper_jobs = _CaptureQueue()
    monkeypatch.setattr(queue, "FINALIZATION_GRACE_SEC", 0)
    monkeypatch.setattr(queue, "get_task_idle_timeout_sec", lambda: 1)
    monkeypatch.setattr(queue, "get_task_abs_ceiling_sec", lambda: 10)
    monkeypatch.setattr(queue, "_ensure_reaper_started", lambda: None)
    monkeypatch.setattr(queue, "_reap_queue", reaper_jobs)
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": True)
    monkeypatch.setattr(queue, "send_with_budget", lambda *args, **kwargs: None)

    queue._enforce_task_timeouts_locked(
        workers_view, now=1000.0, owner_chat_id=1,
        st={"evolution_mode_enabled": True},
    )

    assert running == {}
    assert worker.reaping is True
    assert len(reaper_jobs.items) == 1
    stored = evolution_lifecycle._read_evolution_campaign()["active_transaction"]
    assert stored["dispatch_status"] == "reaping"

    queue.enqueue_evolution_task_if_needed()
    assert pending == []
    assert evolution_lifecycle._read_evolution_campaign()["active_transaction"][
        "transaction_id"
    ] == tx["transaction_id"]


def test_assignment_dispatches_exact_uncommitted_evolution_claim(tmp_path, monkeypatch):
    workers, task, tx, worker, inbox, events = _assignment_case(tmp_path, monkeypatch)

    workers.assign_tasks()

    [packet] = inbox.items
    running = workers.RUNNING[task["id"]]
    # The handoff's clock sample stays in the worker's packet for ``agent._settle_start_origin``;
    # ``_bind_running`` takes it off the row and records it as ``started_at``.
    dispatched_at = packet["_execution_dispatched_at"]
    assert packet == {**task, "_execution_dispatched_at": dispatched_at}
    assert running["started_at"] == dispatched_at
    assert "_execution_dispatched_at" not in task
    assert "_execution_dispatched_at" not in running["task"]
    # Packet and row share nested metadata, so hold the claim to the fixture's own record.
    assert packet["metadata"]["evolution_transaction"] == tx
    assert worker.busy_task_id == task["id"]
    assert running["task"] == task
    assert events.items == []


def test_assignment_rejects_stale_or_committed_evolution_claim(tmp_path, monkeypatch):
    from ouroboros.task_results import load_task_result
    from ouroboros.terminal_time import terminal_time_fact
    from supervisor import evolution_lifecycle

    workers, task, tx, worker, inbox, events = _assignment_case(tmp_path, monkeypatch)
    observed = "2026-10-10T10:00:00+00:00"
    monkeypatch.setattr("ouroboros.task_results.utc_now_iso", lambda: observed)
    task["metadata"]["evolution_transaction"]["task_id"] = "other-task"

    workers.assign_tasks()

    assert inbox.items == []
    assert workers.RUNNING == {}
    assert worker.busy_task_id is None
    stored = load_task_result(tmp_path, task["id"])
    assert stored["status"] == "cancelled"
    clock = terminal_time_fact(stored)
    assert (clock["source"], clock["occurred_at"]) == ("supervisor_cancel", observed)
    assert not stored.get("started_at") and "cancel_origin" not in stored
    assert stored["reason_code"] == "evolution_authority_missing"
    assert stored["authority_reason"] == "task_mismatch"
    assert events.items[-1]["metadata"]["evolution_transaction"]["task_id"] == "other-task"

    workers, task, tx, _worker, inbox, _events = _assignment_case(
        tmp_path / "committed", monkeypatch, task_id="committed-evo",
    )
    campaign = evolution_lifecycle._read_evolution_campaign()
    assert evolution_lifecycle.record_evolution_commit(
        campaign["id"], tx["transaction_id"], tx["task_id"], "a" * 40,
    )["ok"] is True

    workers.assign_tasks()

    assert inbox.items == []
    assert load_task_result(tmp_path / "committed", task["id"])["authority_reason"] == (
        "transaction_already_committed"
    )


def test_assignment_keeps_invalid_evolution_pending_when_cancel_write_fails(
    tmp_path, monkeypatch,
):
    from supervisor import workers as workers_module

    workers, task, _tx, worker, inbox, events = _assignment_case(tmp_path, monkeypatch)
    task["metadata"]["evolution_transaction"]["task_id"] = "other-task"
    monkeypatch.setattr(
        "ouroboros.task_results.write_task_result",
        lambda *_a, **_k: (_ for _ in ()).throw(OSError("disk full")),
    )

    workers.assign_tasks()

    assert workers_module.PENDING == [task]
    assert worker.busy_task_id is None
    assert inbox.items == []
    assert events.items == []


def test_benchmark_seed_creates_campaign_before_enabling(tmp_path):
    from devtools.benchmarks.common.server_runner import seed_owner_state

    seed_owner_state(tmp_path, evolution_enabled=True)

    state = json.loads((tmp_path / "state" / "state.json").read_text())
    campaign = json.loads((tmp_path / "state" / "evolution_campaign.json").read_text())
    assert campaign["status"] == "active"
    assert campaign["id"]
    assert state["evolution_mode_enabled"] is True


@pytest.fixture
def refused_evolution(tmp_path, monkeypatch):
    """Real producer/admission/campaign, with only money, Git and chat isolated."""
    from supervisor import evolution_lifecycle as evo, git_ops, queue, state

    state.init(tmp_path)
    queue.init(tmp_path)
    queue.init_queue_refs([], {}, {"value": 0})
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path / "repo")
    monkeypatch.setitem(evo._STOP_LATCH, "stopped", False)
    assert state.DRIVE_ROOT == queue.DRIVE_ROOT == git_ops.DRIVE_ROOT == tmp_path
    state.save_state({"owner_chat_id": 1, "evolution_mode_enabled": True, "evolution_owner_stopped": False})
    evo.start_evolution_campaign("Improve", source="owner")
    break_bindings(tmp_path)  # the bindings cannot be read: admission refuses and owes the transaction
    git = {"head": "initial-head", "branch": "ouroboros", "calls": []}

    def capture(args):
        git["calls"].append(args)
        value = "" if "status" in args else git["branch"] if "--abbrev-ref" in args else git["head"]
        return 0, value, ""

    notices = []
    monkeypatch.setattr(git_ops, "git_capture", capture)
    monkeypatch.setattr(queue, "evolution_block_reason", lambda: "")
    monkeypatch.setattr(queue, "budget_remaining", lambda *a, **k: 100000)
    monkeypatch.setattr(queue, "build_evolution_task_text", lambda cycle: f"Improve cycle {cycle}")
    monkeypatch.setattr(queue, "send_with_budget", lambda *a, **k: notices.append(a))
    queue.enqueue_evolution_task_if_needed()
    tx = evo._read_evolution_campaign()["active_transaction"]
    assert tx["admission_refused"]["reason"] == "project_routing_fence_lookup_failed"
    assert not queue.PENDING
    return SimpleNamespace(root=tmp_path, heal=lambda: heal_bindings(tmp_path), git=git, notices=notices, tx=tx)


def test_refused_evolution_retains_identity_history_and_campaign_bytes(refused_evolution):
    from supervisor import evolution_lifecycle as evo, queue

    path = refused_evolution.root / evo.EVOLUTION_CAMPAIGN_FILE
    before, git_calls = path.read_bytes(), list(refused_evolution.git["calls"])
    for _ in range(3):
        queue.enqueue_evolution_task_if_needed()
    assert path.read_bytes() == before
    assert refused_evolution.git["calls"] == git_calls
    assert not queue.PENDING
    assert not refused_evolution.notices


def test_refused_evolution_admits_once_with_fresh_base_and_cycle(refused_evolution):
    from ouroboros.evolution_fingerprint import canonical_objective_fingerprint
    from ouroboros.task_results import load_task_result
    from supervisor import evolution_lifecycle as evo, queue, state

    refused_evolution.git.update(head="intervening-commit", branch="new-branch")
    state.update_state(lambda live: live.update(evolution_cycle=5))
    refused_evolution.heal()
    queue.enqueue_evolution_task_if_needed()
    queue.enqueue_evolution_task_if_needed()
    assert len(queue.PENDING) == 1
    task = queue.PENDING[0]
    tx = task["metadata"]["evolution_transaction"]
    assert task["id"] == refused_evolution.tx["task_id"]
    assert tx["transaction_id"] == refused_evolution.tx["transaction_id"]
    assert (tx["base_head"], tx["base_branch"], tx["cycle"]) == ("intervening-commit", "new-branch", 6)
    assert tx["objective_fp"] == canonical_objective_fingerprint("Improve")
    assert "admission_refused" not in tx
    campaign = evo._read_evolution_campaign()
    assert campaign["active_transaction"] == tx
    assert not campaign.get("transaction_history")
    result = load_task_result(refused_evolution.root, task["id"], strict=True)
    assert result["metadata"]["evolution_transaction"] == tx
    assert state.load_state()["evolution_cycle"] == 6
    evo._cleanup_worktree_after_cycle(tx, task["id"])
    assert tx["cleanup_status"] == "already_clean"
    assert not any("reset" in args or "stash" in args for args in refused_evolution.git["calls"])


def test_definite_evolution_receipt_failure_reuses_same_claim(refused_evolution, monkeypatch):
    from supervisor import evolution_lifecycle as evo, queue, task_admission

    refused_evolution.heal()
    real_write = task_admission.write_task_result
    monkeypatch.setattr(task_admission, "write_task_result", lambda *a, **k: None)
    for _ in range(3):
        queue.enqueue_evolution_task_if_needed()
        assert not queue.PENDING
        campaign = evo._read_evolution_campaign()
        assert not campaign.get("transaction_history")
        assert campaign["active_transaction"]["transaction_id"] == refused_evolution.tx["transaction_id"]
        assert campaign["active_transaction"]["admission_refused"]["reason"] == "scheduled_result_persist_failed"
    monkeypatch.setattr(task_admission, "write_task_result", real_write)
    queue.enqueue_evolution_task_if_needed()
    assert len(queue.PENDING) == 1
    assert queue.PENDING[0]["id"] == refused_evolution.tx["task_id"]


def test_unknown_evolution_receipt_readback_retains_custody(refused_evolution, monkeypatch):
    from supervisor import evolution_lifecycle as evo, queue, state, task_admission

    refused_evolution.heal()
    def cycle_marks():
        live = state.load_state()
        return {key: live[key] for key in ("evolution_cycle", "last_evolution_task_at") if key in live}

    marks_before = cycle_marks()
    def unreadable(*args, **kwargs):
        raise OSError("unreadable receipt")
    monkeypatch.setattr(task_admission, "write_task_result", lambda *a, **k: None)
    monkeypatch.setattr(task_admission, "load_task_result", unreadable)
    queue.enqueue_evolution_task_if_needed()
    assert len(queue.PENDING) == 1
    tx = evo._read_evolution_campaign()["active_transaction"]
    assert "admission_refused" not in tx
    # #2799: neither admitted nor refused, the attempt keeps exactly its transaction's id, held, and is not counted.
    assert (tx["transaction_id"], tx["task_id"]) == (refused_evolution.tx["transaction_id"], queue.PENDING[0]["id"])
    assert queue.PENDING[0]["id"] == refused_evolution.tx["task_id"]
    assert queue.PENDING[0].get(task_admission.ADMISSION_RECEIPT_HOLD), "held: no worker takes it, no restart names it"
    assert cycle_marks() == marks_before
    before = list(refused_evolution.git["calls"])
    queue.enqueue_evolution_task_if_needed()
    assert len(queue.PENDING) == 1 and refused_evolution.git["calls"] == before
    # Out of the queue while its withdrawal is being saved or a Stop that took its row still decides that id, it holds
    # the next pass all the same: no second task and no transaction moved.
    from ouroboros import cancel_intents

    held, active = queue.PENDING.pop(), evo._read_evolution_campaign()["active_transaction"]
    claimed = {held["id"]: {"state": "claimed"}}  # the active intent of a Stop that took its row
    for deciding_fact in ("withdrawal", "stop"):
        with monkeypatch.context() as deciding:
            if deciding_fact == "withdrawal":
                deciding.setitem(queue.WITHDRAWING, held["id"], held[task_admission.ADMISSION_RECEIPT_HOLD])
            else:
                deciding.setattr(cancel_intents, "active_intents", lambda root, **kw: dict(claimed))
            queue.enqueue_evolution_task_if_needed()
        assert not queue.PENDING and evo._read_evolution_campaign()["active_transaction"] == active
        assert refused_evolution.git["calls"] == before and cycle_marks() == marks_before
    # Lost queue state does not turn unknown custody into a reusable claim.
    queue.PENDING.clear()
    queue.enqueue_evolution_task_if_needed()
    assert queue.PENDING[0]["id"] != refused_evolution.tx["task_id"]
    assert evo._read_evolution_campaign()["transaction_history"][-1]["abandoned_reason"] == "dispatch_not_persisted"


def test_evolution_status_reads_unknown_while_its_receipt_is_written(refused_evolution, monkeypatch):
    """#2799: from the moment the new Evolution row is in the queue until its receipt is proved, the real status reader
    (off Q, from another thread, while the receipt write is in progress) names the allocated id as ``state_unknown``,
    never ``queued``; only the proved acceptance reads ``queued``. The reader waits neither for Q nor for the disk."""
    import threading

    from supervisor import queue, task_admission

    refused_evolution.heal()
    write, hold, seen = task_admission.write_task_result, task_admission.ADMISSION_RECEIPT_HOLD, []

    def read_status_during_write(*args, **kwargs):
        if not seen:  # the receipt's own write: Q is held by the admitting thread
            reader = threading.Thread(target=lambda: seen.append((
                queue.get_evolution_status_snapshot(), [dict(row) for row in queue.PENDING])))
            reader.start()
            reader.join(timeout=10)
            assert not reader.is_alive(), "the status reader waited for the admission"
        return write(*args, **kwargs)

    monkeypatch.setattr(task_admission, "write_task_result", read_status_during_write)
    queue.enqueue_evolution_task_if_needed()
    [(during, rows)] = seen
    [row] = queue.PENDING
    assert row["id"] == refused_evolution.tx["task_id"] and [entry["id"] for entry in rows] == [row["id"]]
    assert (during["status"], during["queued_task_id"]) == ("state_unknown", row["id"]), during
    assert rows[0].get(hold), "held from its append"
    after = queue.get_evolution_status_snapshot()
    assert hold not in row and (after["status"], after["queued_task_id"]) == ("queued", row["id"]), after


def test_an_unread_evolution_receipt_counts_its_cycle_once_it_reads_accepted(refused_evolution, monkeypatch):
    """#2799: an Evolution admission whose receipt landed while its answer and readback failed counts no cycle and
    retries nothing; read back unknown again it still counts none. Its kept row is marked like any host producer's
    (``evolution_task_enqueued``): under the live loop the mark only moves the revision, and the loop's next ordinary
    tick saves the held id before its receipt reads. Once its own receipt reads accepted
    (``queue.release_read_receipts``), its transaction's cycle and time are counted as an ordinary admission counts
    them, once, and no second task starts. Until then Evolution's status is ``state_unknown`` naming that row, never
    ``queued``: no worker takes it."""
    from ouroboros import task_results
    from supervisor import evolution_lifecycle as evo, queue, queue_publication, state, task_admission

    refused_evolution.heal()
    write, hold = task_admission.write_task_result, task_admission.ADMISSION_RECEIPT_HOLD

    def saved():  # the last written queue: its pending ids and the transition it published
        path = queue.QUEUE_SNAPSHOT_PATH
        document = json.loads(path.read_text()) if path.exists() else {"pending": [], "reason": ""}
        return [entry["id"] for entry in document["pending"]], document["reason"]

    def landed_unanswered(*args, **kwargs):
        write(*args, **kwargs)
        raise OSError("the receipt write's answer was lost")

    def unreadable(*args, **kwargs):
        raise OSError("receipt unreadable")

    def cycle_marks():
        live = state.load_state()
        return {key: live[key] for key in ("evolution_cycle", "last_evolution_task_at") if key in live}

    marks_before = cycle_marks()
    with monkeypatch.context() as admission:
        admission.setattr(task_admission, "write_task_result", landed_unanswered)
        admission.setattr(task_admission, "load_task_result", unreadable)
        admission.setattr(queue_publication, "tick_publisher_alive", lambda: True)  # the loop publishes marks
        queue.enqueue_evolution_task_if_needed()
    [row] = queue.PENDING
    tx = row["metadata"]["evolution_transaction"]
    assert row.get(hold) and list(queue.UNREAD_RECEIPTS.values()) == [row["id"]] and cycle_marks() == marks_before
    status = queue.get_evolution_status_snapshot()
    assert (status["status"], status["queued_task_id"]) == ("state_unknown", row["id"]), status
    assert saved()[0] == [], "under the live loop the mark only moved the revision"
    with monkeypatch.context() as reading:
        reading.setattr(task_results, "load_task_result", unreadable)
        assert queue.release_read_receipts() == []
        assert queue_publication.publish_queue_changes() is True  # the loop's next ordinary tick, its receipt unread
    assert saved() == ([row["id"]], "evolution_task_enqueued"), "the held id is saved by its own mark"
    assert row.get(hold) and cycle_marks() == marks_before, "unknown counts nothing"
    git_calls = list(refused_evolution.git["calls"])
    assert queue.release_read_receipts() == [row["id"]] and hold not in row
    assert queue.get_evolution_status_snapshot()["status"] == "queued", "confirmed: an ordinary queued cycle"
    counted = cycle_marks()
    assert counted["evolution_cycle"] == tx["cycle"] == int(marks_before.get("evolution_cycle") or 0) + 1
    assert counted["last_evolution_task_at"] != marks_before.get("last_evolution_task_at")
    assert queue.release_read_receipts() == [] and cycle_marks() == counted, "counted once"
    queue.enqueue_evolution_task_if_needed()
    assert queue.PENDING == [row] and refused_evolution.git["calls"] == git_calls, "no second task"
    assert evo._read_evolution_campaign()["active_transaction"]["task_id"] == row["id"]


@pytest.mark.parametrize("control", ["stop", "budget", "tariff_reading", "paused"])
def test_refused_evolution_respects_current_controls(refused_evolution, monkeypatch, control):
    from supervisor import evolution_lifecycle as evo, queue

    if control == "stop":
        assert evo.record_evolution_stop_intent("owner")
    elif control in {"budget", "tariff_reading"}:  # refused by the one question, or its tariff still being read
        monkeypatch.setattr(queue, "budget_remaining", lambda *a, **k: 0)
        monkeypatch.setattr("ouroboros.usage_admission.global_limit_refuses",
                            lambda *_a, **_k: True if control == "budget" else None)
    else:
        evo.pause_evolution_campaign("owner pause")
    refused_evolution.heal()
    before = list(refused_evolution.git["calls"])
    queue.enqueue_evolution_task_if_needed()
    assert not queue.PENDING
    assert refused_evolution.git["calls"] == before
    if control == "stop":
        ended = evo.complete_evolution_campaign("owner stopped")
        assert ended["transaction_history"][-1]["cleanup_status"] == "skipped_never_admitted"
        assert refused_evolution.git["calls"] == before


def test_evolution_starts_on_a_subscription_main_at_the_reached_global_limit(refused_evolution, monkeypatch):
    """A reached global limit refuses paid admission only; the "budget" control above is a paid Main's."""
    from supervisor import queue

    monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::codex=gpt-6-astra")
    monkeypatch.setattr(queue, "budget_remaining", lambda *a, **k: 0)
    monkeypatch.setattr("ouroboros.settings_setup_contract.resolve_total_budget_usd", lambda: 0.0)  # the live limit too
    refused_evolution.heal()
    queue.enqueue_evolution_task_if_needed()
    assert len(queue.PENDING) == 1


def test_evolution_waits_a_tick_while_a_cold_tariff_is_read_off_the_loop(refused_evolution, monkeypatch):
    """The scheduler is a supervisor-loop door: at the reached limit a cold tariff is read on a short-lived thread,
    nothing is scheduled while it is read, and a $0 tariff then schedules the cycle."""
    import threading
    from supervisor import queue
    from tests._usage_store_testing import FREE_TARIFFS, fresh_tariff_reads

    tariffs = fresh_tariff_reads(monkeypatch, FREE_TARIFFS)
    monkeypatch.setenv("OUROBOROS_MODEL", "vendor/free-model")
    monkeypatch.setattr(queue, "budget_remaining", lambda *a, **k: 0)
    monkeypatch.setattr("ouroboros.settings_setup_contract.resolve_total_budget_usd", lambda: 0.0)
    refused_evolution.heal()
    tariffs.gate.clear()
    queue.enqueue_evolution_task_if_needed()
    assert not queue.PENDING
    tariffs.gate.set()
    assert tariffs.settled()
    queue.enqueue_evolution_task_if_needed()
    assert len(queue.PENDING) == 1
    assert [(model, thread) for model, thread, _q in tariffs.reads] == [("vendor/free-model", "pricing-warm")]
    assert threading.current_thread().name != "pricing-warm"


@pytest.mark.parametrize("field,value", [("objective", "Different objective"), ("source", "owner_chat")])
def test_refused_evolution_changed_campaign_does_not_reuse(refused_evolution, field, value):
    from ouroboros.evolution_fingerprint import canonical_objective_fingerprint
    from supervisor import evolution_lifecycle as evo, queue

    campaign = evo._read_evolution_campaign()
    campaign[field] = value
    assert evo._write_evolution_campaign(campaign)
    refused_evolution.heal()
    queue.enqueue_evolution_task_if_needed()
    assert len(queue.PENDING) == 1
    task = queue.PENDING[0]
    assert task["id"] != refused_evolution.tx["task_id"]
    assert task["metadata"]["evolution_transaction"]["objective_fp"] == canonical_objective_fingerprint(campaign["objective"])


@pytest.mark.parametrize("write_outcome", ["refused", "written_then_raised"])
def test_evolution_refresh_write_failure_cannot_expose_stale_base(refused_evolution, monkeypatch, write_outcome):
    from ouroboros.task_results import load_task_result
    from supervisor import evolution_lifecycle as evo, queue

    refused_evolution.heal()
    refused_evolution.git["head"] = "newer-head"
    original_write = evo._write_evolution_campaign
    def fail_preparation(campaign, **kwargs):
        if write_outcome == "written_then_raised":
            original_write(campaign, **kwargs)
            if not campaign["active_transaction"].get("admission_refused"):
                raise OSError("write outcome unavailable")
            return True
        return False
    monkeypatch.setattr(evo, "_write_evolution_campaign", fail_preparation)
    queue.enqueue_evolution_task_if_needed()
    assert not queue.PENDING
    assert load_task_result(refused_evolution.root, refused_evolution.tx["task_id"], strict=True) is None
    tx = evo._read_evolution_campaign()["active_transaction"]
    assert tx["transaction_id"] == refused_evolution.tx["transaction_id"]
    assert tx["admission_refused"]
    monkeypatch.setattr(evo, "_write_evolution_campaign", original_write)
    queue.enqueue_evolution_task_if_needed()
    assert len(queue.PENDING) == 1
    assert queue.PENDING[0]["id"] == refused_evolution.tx["task_id"]
    assert queue.PENDING[0]["metadata"]["evolution_transaction"]["base_head"] == "newer-head"


@pytest.mark.parametrize("change", ["stop", "objective"])
def test_evolution_preparation_rechecks_control_before_receipt(refused_evolution, monkeypatch, change):
    from ouroboros.task_results import load_task_result
    from supervisor import evolution_lifecycle as evo, queue

    refused_evolution.heal()
    original_enqueue = queue.enqueue_task
    def enqueue_then_control(*args, **kwargs):
        admitted = original_enqueue(*args, **kwargs)
        if change == "stop":
            assert evo.record_evolution_stop_intent("owner")
        else:
            campaign = evo._read_evolution_campaign()
            campaign["objective"] = "Changed before receipt"
            assert evo._write_evolution_campaign(campaign)
        return admitted
    monkeypatch.setattr(queue, "enqueue_task", enqueue_then_control)
    queue.enqueue_evolution_task_if_needed()
    assert not queue.PENDING
    assert load_task_result(refused_evolution.root, refused_evolution.tx["task_id"], strict=True) is None
