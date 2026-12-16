"""Synchronous exact Resume meets asynchronous park confirmation on the same real queue."""
from __future__ import annotations

import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros import budget_pause
from ouroboros.control_actor import owner_door
from ouroboros.gateway.tasks import api_task_resume
from ouroboros.queue_observation import load_queue_document
from ouroboros.task_results import load_task_result
from supervisor import budget_resume, events_budget, park_confirmation, queue_publication
from tests._budget_pause_exact_helpers import _install_queue, _parked, _pause

_TID = "ordinary-park"


def _worker_park(root, monkeypatch, workers):
    ctx, _, pause = _pause(root, monkeypatch, task_id=_TID)
    budget_pause.end_dispatch_fence(ctx.task_id)
    task = {"id": _TID, "type": "task", "root_task_id": _TID, "chat_id": 0, "_attempt": 1}
    workers.RUNNING[_TID] = {"task": task, "attempt": 1}
    events_budget.install_exact_budget_pause(workers, _TID, budget_pause.exact_pause_marker(pause)["checkpoint"])
    (pending,) = workers.PENDING
    assert not workers.WORKERS and pending["_park_confirmation"]["source"] == "worker_event"
    assert budget_pause.budget_pause_row(root, _TID)["state"] == budget_pause.STATE_PAUSING
    return pending


def _tick():
    queue_publication.publish_queue_changes()
    assert queue_publication.drain_writer()


@pytest.mark.parametrize("ordering", ["during-observation", "before-grant-cas", "restored-during-observation"])
def test_resume_of_same_park_during_confirmation(tmp_path, monkeypatch, ordering):
    from ouroboros.utils import iter_jsonl_objects

    q, _, workers = _install_queue(tmp_path, monkeypatch)
    queue_publication.tick_publisher_started()
    queue_publication.start_queue_writer()
    entered, release, acknowledged = threading.Event(), threading.Event(), threading.Event()
    record_park = park_confirmation.set_budget_pause
    record = budget_pause.set_budget_pause
    observe = budget_resume.observe_exact_resume
    grant_states = []

    def observe_and_publish(*args, **kwargs):
        observed = observe(*args, **kwargs)  # normal custody observation, no changed facts
        _tick()
        assert "_park_confirmation" not in task and "_park_confirmation_grant" not in task
        assert budget_pause.budget_pause_row(tmp_path, _TID)["state"] == budget_pause.STATE_PAUSED
        return observed

    def delayed_park(root, tid, row, **kwargs):
        entered.set()
        assert release.wait(5), "Resume did not reach its grant CAS"
        try:
            return record_park(root, tid, row, **kwargs)
        finally:
            acknowledged.set()  # before the writer re-takes Q for card publication

    def record_resume(root, tid, row, **kwargs):
        if tid == _TID and row["state"] == budget_pause.STATE_RESUME_GRANTED:
            assert q._queue_lock._is_owned()
            grant_states.append(kwargs["expected_state"])
            release.set()
            assert acknowledged.wait(5), "The writer did not finish the same park CAS"
        return record(root, tid, row, **kwargs)

    try:
        task = _worker_park(tmp_path, monkeypatch, workers)
        pause_id = task["_budget_pause"]["checkpoint"]["pause_id"]
        if ordering != "before-grant-cas":
            if ordering == "restored-during-observation":  # a saved ticket: its source and the grant it names
                task["_park_confirmation"] = task["_park_confirmation"]["source"]
                task["_park_confirmation_grant"] = ""
            monkeypatch.setattr(budget_resume, "observe_exact_resume", observe_and_publish)
        else:
            monkeypatch.setattr(park_confirmation, "set_budget_pause", delayed_park)
            monkeypatch.setattr(budget_pause, "set_budget_pause", record_resume)
            queue_publication.publish_queue_changes()
            assert entered.wait(5), "The writer did not reach park confirmation outside Q"
        app = Starlette(routes=[Route("/api/tasks/{task_id}/resume", api_task_resume, methods=["POST"])])
        app.state.drive_root = tmp_path
        with TestClient(app) as client:
            response = client.post(f"/api/tasks/{_TID}/resume")
        assert response.status_code == 200, response.text
        grant_id = response.json()["grant_id"]
        assert queue_publication.drain_writer()
        if ordering == "before-grant-cas":
            assert grant_states == [budget_pause.STATE_PAUSING, budget_pause.STATE_PAUSED]
        row = budget_pause.budget_pause_row(tmp_path, _TID)
        assert (row["state"], row["pause_id"], row["grant"]["grant_id"]) == (
            budget_pause.STATE_RESUME_GRANTED, pause_id, grant_id)
        assert row["paused_confirmed_at"]
        assert not workers.RUNNING and not workers.WORKERS  # nothing consumed the grant
        (saved,) = load_queue_document(tmp_path, fresh=True)["pending"]
        assert saved["task"]["_budget_pause_resume"]["grant_id"] == grant_id
        assert saved["task"]["_budget_pause"] is None and saved["task"]["_park_confirmation"] is None
        card = load_task_result(tmp_path, _TID, strict=True)
        assert card["resource_limit"]["status"] == "resume_granted", card
        assert not {"_park_confirmation", "_park_confirmation_grant", "_budget_pause"} & set(task)
        # The confirmed park is a historical fact whichever side retired its ticket: one addressed event.
        parked = [event for event in iter_jsonl_objects(tmp_path / "logs" / "events.jsonl")
                  if event.get("type") == "budget_scope_paused" and event.get("pause_id") == pause_id]
        assert len(parked) == 1, parked
        assert (parked[0]["park_state"], parked[0]["chat_id"], parked[0]["root_task_id"]) == (
            budget_pause.STATE_PAUSED, 0, _TID)
        assert not queue_publication.pending_park_activity()
    finally:
        release.set()
        queue_publication.stop_queue_writer()


def test_failed_resume_snapshot_gives_the_original_park_back_to_the_writer(tmp_path, monkeypatch):
    q, _, workers = _install_queue(tmp_path, monkeypatch)
    publish = q.publish_queue_snapshot
    queue_publication.tick_publisher_started()
    queue_publication.start_queue_writer()
    try:
        task = _worker_park(tmp_path, monkeypatch, workers)
        ticket, park = task["_park_confirmation"], task["_budget_pause"]
        pause_id = park["checkpoint"]["pause_id"]
        with monkeypatch.context() as io, owner_door("api_task_resume"):
            io.setattr(q, "publish_queue_snapshot", lambda reason="": (
                False if reason == "budget_exact_resume_granted" else publish(reason=reason)))
            refused = q.resume_budget_paused_task(_TID)
        assert refused["error"] == "snapshot_not_persisted" and "held" not in refused, refused
        assert task["_budget_pause"] is park and task["_park_confirmation"] is ticket
        assert "_budget_pause_resume" not in task and not workers.WORKERS
        assert not queue_publication.pending_park_activity()  # the undone grant superseded nothing
        _tick()
        row = budget_pause.budget_pause_row(tmp_path, _TID)
        assert row["pause_id"] == pause_id and row["state"] == budget_pause.STATE_PAUSED
        assert row["paused_confirmed_at"] and "_park_confirmation" not in task
        assert load_task_result(tmp_path, _TID, strict=True)["resource_limit"]["checkpoint"]["pause_id"] == pause_id
        assert [(event["type"], event["park_state"]) for event in _park_events(tmp_path, pause_id)] == [
            ("budget_scope_paused", budget_pause.STATE_PAUSED)]
    finally:
        queue_publication.stop_queue_writer()


def _park_events(root, pause_id):
    from ouroboros.utils import iter_jsonl_objects

    return [event for event in iter_jsonl_objects(root / "logs" / "events.jsonl")
            if event.get("pause_id") == pause_id
            and event.get("type") in {"budget_scope_paused", "budget_pause_park_superseded"}]


def test_resume_before_the_park_is_confirmed_keeps_its_one_addressed_supersession_notice(tmp_path, monkeypatch):
    """The owner's Resume wins before the writer confirms the park: the grant retires the ticket, and the park's
    Activity notice (superseded, resume_granted) rides the grant's own snapshot; the writer then has nothing to
    confirm and writes no second event."""
    from supervisor.restart_retention import publish_pending_parks

    q, _, workers = _install_queue(tmp_path, monkeypatch)
    queue_publication.tick_publisher_started()
    queue_publication.start_queue_writer()
    try:
        task = _worker_park(tmp_path, monkeypatch, workers)
        pause_id = task["_budget_pause"]["checkpoint"]["pause_id"]
        with owner_door("api_task_resume"):
            granted = q.resume_budget_paused_task(_TID)
        assert granted["ok"], granted
        assert not {"_park_confirmation", "_park_confirmation_grant", "_budget_pause"} & set(task)
        (receipt,) = load_queue_document(tmp_path, fresh=True)["park_activity"]
        assert receipt["event"]["type"] == "budget_pause_park_superseded"
        _tick()
        _tick()
        (notice,) = _park_events(tmp_path, pause_id)
        assert (notice["type"], notice["park_state"], notice["chat_id"], notice["root_task_id"]) == (
            "budget_pause_park_superseded", budget_pause.STATE_RESUME_GRANTED, 0, _TID)
        assert notice["resume_grant_id"] == granted["grant_id"]  # this very press, not whichever grant is current
        row = budget_pause.budget_pause_row(tmp_path, _TID)
        assert row["state"] == budget_pause.STATE_RESUME_GRANTED and not row.get("paused_confirmed_at")
        assert not queue_publication.pending_park_activity()
        # A later boot restores the saved copy of a notice whose Resume stood: kept, and never written twice.
        queue_publication.stop_queue_writer()
        queue_publication.reset()
        assert queue_publication.restore_park_activity([receipt])
        assert publish_pending_parks(q, "park_debt_retry", final=True)
        assert [event["event_id"] for event in _park_events(tmp_path, pause_id)] == [notice["event_id"]]
        assert not queue_publication.pending_park_activity()
    finally:
        queue_publication.stop_queue_writer()


def _saved_resume_supersession(tmp_path, monkeypatch, *, rollback, park=_worker_park):
    """An ordinary Resume retires a not-yet-confirmed park; the barrier can fail after writing its snapshot."""
    q, _, workers = _install_queue(tmp_path, monkeypatch)
    publish, write_alive, barrier = q.publish_queue_snapshot, queue_publication._write_alive, set()

    def resume_barrier(reason=""):
        if reason != "budget_exact_resume_granted":
            return publish(reason=reason)
        barrier.add(threading.get_ident())
        try:
            return publish(reason=reason)
        finally:
            barrier.discard(threading.get_ident())

    def certificate(path, content):  # the barrier's queue.alive, after its snapshot landed
        return False if threading.get_ident() in barrier else write_alive(path, content)

    queue_publication.tick_publisher_started()
    queue_publication.start_queue_writer()
    try:
        task = park(tmp_path, monkeypatch, workers)
        ticket = task["_park_confirmation"]
        pause_id = task["_budget_pause"]["checkpoint"]["pause_id"]
        with monkeypatch.context() as io, owner_door("api_task_resume"):
            if rollback:
                io.setattr(q, "publish_queue_snapshot", resume_barrier)
                io.setattr(queue_publication, "_write_alive", certificate)
            outcome = q.resume_budget_paused_task(_TID)
        if rollback:
            assert outcome["error"] == "snapshot_not_persisted" and "held" not in outcome, outcome
            assert task["_park_confirmation"] is ticket and not queue_publication.pending_park_activity()
        else:
            assert outcome["ok"], outcome
        row = budget_pause.budget_pause_row(tmp_path, _TID)
        assert (row["pause_id"], row["state"]) == (pause_id, (
            budget_pause.STATE_PAUSING if rollback else budget_pause.STATE_RESUME_GRANTED))
        saved = load_queue_document(tmp_path, fresh=True)
        (receipt,), (queued,) = saved["park_activity"], saved["pending"]
        assert (receipt["event"]["type"], receipt["event"]["park_state"]) == (
            "budget_pause_park_superseded", budget_pause.STATE_RESUME_GRANTED)
        # The saved queue looks the same either way: the press took the park. Only the pause row tells them apart.
        first = receipt["event"]["resume_grant_id"]
        assert first == queued["task"]["_budget_pause_resume"]["grant_id"] and not queued["task"]["_park_confirmation"]
        assert row.get("unconfirmed_park_grants") == (None if rollback else [first])
        return q, pause_id, receipt
    finally:
        queue_publication.stop_queue_writer()


def test_a_rolled_back_resume_whose_snapshot_landed_leaves_no_supersession_to_the_next_boot(tmp_path, monkeypatch):
    from supervisor.restart_retention import publish_pending_parks

    q, pause_id, receipt = _saved_resume_supersession(tmp_path, monkeypatch, rollback=True)
    queue_publication.reset()  # the next boot restores the saved debt
    assert queue_publication.restore_park_activity([receipt])  # changed: the false notice is dropped
    assert not queue_publication.pending_park_activity()
    assert publish_pending_parks(q, "park_debt_retry", final=True)
    assert [(event["type"], event["park_state"]) for event in _park_events(tmp_path, pause_id)] == [
        ("budget_scope_paused", budget_pause.STATE_PAUSED)]
    assert not queue_publication.pending_park_activity()


@pytest.mark.parametrize("rollback", [True, False], ids=["rolled-back", "stood"])
def test_unreadable_pause_at_activity_restore_retries_only_the_owed_notice(tmp_path, monkeypatch, rollback):
    from ouroboros import store, store_hot_facts
    from supervisor import workers
    from supervisor.restart_retention import publish_pending_parks

    q, pause_id, receipt = _saved_resume_supersession(tmp_path, monkeypatch, rollback=rollback)
    live, reads = [], []
    monkeypatch.setattr(q, "bridge", SimpleNamespace(push_log=live.append), raising=False)
    event = receipt["event"]
    other = {"type": "budget_scope_paused", "event_id": "neighbour-park-event", "task_id": "neighbour",
             "pause_id": "neighbour-park", "root_task_id": "neighbour", "chat_id": 0}
    read = store_hot_facts.read

    def busy_pause(root, task_id):
        if root == tmp_path and task_id == _TID:
            reads.append((q._queue_lock._is_owned(), store.bounded_wait(store.STORE_WAIT_SEC)))
            raise store.StoreBusy("current store busy: database is locked", reason="contention")
        return read(root, task_id)

    def notices(events):
        return [row for row in events if row.get("event_id") == event["event_id"]]

    with monkeypatch.context() as io:
        io.setattr(store_hot_facts, "read", busy_pause)
        queue_publication.reset()
        assert queue_publication.restore_park_activity([receipt, {"event": other, "not_before": ""}])
        assert reads == [(False, 0)]  # the addressed read got a nonblocking probe off Q
        assert publish_pending_parks(q, "server_shutdown", final=True)
        assert live == _park_events(tmp_path, other["pause_id"]) == [other]
        assert not _park_events(tmp_path, pause_id)
        saved = load_queue_document(tmp_path, fresh=True)["park_activity"]
        assert saved == [receipt]  # keep the original debt, not a replacement event or new format

        queue_publication.reset()
        assert queue_publication.restore_park_activity(saved)
        assert publish_pending_parks(q, "server_shutdown", final=True)
        assert load_queue_document(tmp_path, fresh=True)["park_activity"] == saved
        assert live == [other] and not _park_events(tmp_path, pause_id)

    queue_publication.tick_publisher_started()
    queue_publication.start_queue_writer()
    try:
        _tick()
        _tick()
    finally:
        queue_publication.stop_queue_writer()
    expected = [] if rollback else [event]
    assert notices(live) == notices(_park_events(tmp_path, pause_id)) == expected
    assert not queue_publication.pending_park_activity()
    assert "park_activity" not in load_queue_document(tmp_path, fresh=True)
    if rollback:
        assert budget_pause.budget_pause_row(tmp_path, _TID)["state"] == budget_pause.STATE_PAUSED

    queue_publication.reset()
    assert queue_publication.restore_park_activity(saved)  # a stale copy must not echo the delivered notice
    assert publish_pending_parks(q, "server_shutdown", final=True)
    assert notices(live) == notices(_park_events(tmp_path, pause_id)) == expected
    assert not queue_publication.pending_park_activity() and not workers.RUNNING and not workers.WORKERS


def _sleeping_park(root, monkeypatch, workers):
    from supervisor import state
    from tests.test_model_sleep import _cold_park, _result

    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    _result(root, "peer-a")
    _cold_park(root, monkeypatch, workers, task_id=_TID, senders=["peer-a"])
    (pending,) = workers.PENDING
    return pending


@contextmanager
def _notice_probe_busy(monkeypatch):
    """Only the zero-wait read that judges a recovered notice is busy: the park's and Resume's own reads succeed."""
    from ouroboros import store

    read = park_confirmation.budget_pause_row

    def probe(root, task_id):
        if store.bounded_wait(store.STORE_WAIT_SEC) == 0:
            raise store.StoreBusy("current store busy: database is locked", reason="contention")
        return read(root, task_id)

    with monkeypatch.context() as io:
        io.setattr(park_confirmation, "budget_pause_row", probe)
        yield


def _live_parks(q, monkeypatch, pause_id):
    live = []
    monkeypatch.setattr(q, "bridge", SimpleNamespace(push_log=live.append), raising=False)
    return lambda: [event for event in live if event.get("pause_id") == pause_id
                    and event.get("type") in {"budget_scope_paused", "budget_pause_park_superseded"}]


def _resume_again(q):
    with owner_door("api_task_resume"):
        outcome = q.resume_budget_paused_task(_TID)
    assert outcome["ok"], outcome
    return outcome["grant_id"]


def _assert_granted_without_a_worker(root, pause_id, grant_id):
    from supervisor import workers

    row = budget_pause.budget_pause_row(root, _TID)
    assert (row["state"], row["pause_id"], row["grant"]["grant_id"]) == (
        budget_pause.STATE_RESUME_GRANTED, pause_id, grant_id)
    (task,) = workers.PENDING
    assert task["_budget_pause_resume"]["grant_id"] == grant_id
    assert not workers.RUNNING and not workers.WORKERS and not queue_publication.pending_park_activity()


@pytest.mark.parametrize("second", ["owner", "wake"])
def test_a_later_grant_never_makes_a_rolled_back_resumes_notice_true(tmp_path, monkeypatch, second):
    """The first Resume rolled back; its saved notice stays unjudged across two boots while the pause is confirmed.
    The next grant (the owner's, or a sleep's own wake) replaces the row that refutes it."""
    from supervisor.restart_retention import publish_pending_parks
    from supervisor.sleep_wake import wake_ready_sleepers
    from tests.test_model_sleep import _mail

    q, pause_id, receipt = _saved_resume_supersession(
        tmp_path, monkeypatch, rollback=True, park=_sleeping_park if second == "wake" else _worker_park)
    live = _live_parks(q, monkeypatch, pause_id)
    record, at_grant = budget_pause.set_budget_pause, []

    def observe_grant(root, task_id, row, **kwargs):
        if row["state"] == budget_pause.STATE_RESUME_GRANTED:
            at_grant.append((queue_publication.pending_park_activity(),
                             load_queue_document(root, fresh=True).get("park_activity")))
        return record(root, task_id, row, **kwargs)

    try:
        with _notice_probe_busy(monkeypatch):
            for _boot in range(2):
                queue_publication.reset()
                assert queue_publication.restore_park_activity([receipt])
                assert publish_pending_parks(q, "park_debt_retry", final=True)
                assert load_queue_document(tmp_path, fresh=True)["park_activity"] == [receipt]
            assert budget_pause.budget_pause_row(tmp_path, _TID)["state"] == budget_pause.STATE_PAUSED
            queue_publication.tick_publisher_started()
            queue_publication.start_queue_writer()
            monkeypatch.setattr(budget_pause, "set_budget_pause", observe_grant)
            if second == "wake":
                _mail(tmp_path, _TID, "done", sender="peer-a")
                (outcome,) = wake_ready_sleepers(q, only=_TID)
                assert outcome["ok"], outcome
                grant_id = outcome["grant_id"]
                assert at_grant == [([], None)]  # the proposal's snapshot, before the grant, already lacks the notice
            else:
                grant_id = _resume_again(q)
                assert [owed for owed, _saved in at_grant] == [[]]
            assert "park_activity" not in load_queue_document(tmp_path, fresh=True)
            _tick()
        _tick()  # the store answers again: nothing is left for it to judge
        _tick()
    finally:
        queue_publication.stop_queue_writer()
    parks = _park_events(tmp_path, pause_id)
    assert [(event["type"], event["park_state"]) for event in parks] == [
        ("budget_scope_paused", budget_pause.STATE_PAUSED)]
    assert live() == parks
    _assert_granted_without_a_worker(tmp_path, pause_id, grant_id)


def test_a_second_resume_of_the_same_unconfirmed_park_writes_its_own_notice_once(tmp_path, monkeypatch):
    """The true notice has the false one's event id: it replaces that debt and does not wait for its store read."""
    from supervisor.restart_retention import publish_pending_parks

    q, pause_id, receipt = _saved_resume_supersession(tmp_path, monkeypatch, rollback=True)
    live = _live_parks(q, monkeypatch, pause_id)
    try:
        with _notice_probe_busy(monkeypatch):
            queue_publication.reset()
            assert queue_publication.restore_park_activity([receipt])
            assert q.publish_queue_snapshot(reason="activity_restored")
            assert load_queue_document(tmp_path, fresh=True)["park_activity"] == [receipt]
            assert budget_pause.budget_pause_row(tmp_path, _TID)["state"] == budget_pause.STATE_PAUSING
            queue_publication.tick_publisher_started()
            queue_publication.start_queue_writer()
            grant_id = _resume_again(q)
            (owed,) = load_queue_document(tmp_path, fresh=True)["park_activity"]
            assert owed["event"]["event_id"] == receipt["event"]["event_id"]
            assert owed["event"]["resume_grant_id"] == grant_id != receipt["event"]["resume_grant_id"]
            _tick()
            (notice,) = _park_events(tmp_path, pause_id)  # while the old notice still could not be judged
        _tick()
    finally:
        queue_publication.stop_queue_writer()
    assert (notice["type"], notice["park_state"], notice["event_id"]) == (
        "budget_pause_park_superseded", budget_pause.STATE_RESUME_GRANTED, receipt["event"]["event_id"])
    queue_publication.reset()
    assert queue_publication.restore_park_activity([owed])  # a stale copy of the delivered notice
    assert publish_pending_parks(q, "park_debt_retry", final=True)
    assert live() == _park_events(tmp_path, pause_id) == [notice]
    _assert_granted_without_a_worker(tmp_path, pause_id, grant_id)


def _resume_interrupted_before_its_snapshot(q, monkeypatch, pause_id, owed):
    """The grant is on the pause row; the next start has the queue saved before it, beside that later row."""
    class Interrupted(BaseException):
        pass

    publish = q.publish_queue_snapshot

    def ends_at_the_grants_snapshot(reason=""):
        if reason == "budget_exact_resume_granted":
            raise Interrupted()
        return publish(reason=reason)

    with monkeypatch.context() as io, owner_door("api_task_resume"), pytest.raises(Interrupted):
        io.setattr(q, "publish_queue_snapshot", ends_at_the_grants_snapshot)
        q.resume_budget_paused_task(_TID)
    row = budget_pause.budget_pause_row(q.DRIVE_ROOT, _TID)
    assert (row["pause_id"], row["state"]) == (pause_id, budget_pause.STATE_RESUME_GRANTED)
    assert load_queue_document(q.DRIVE_ROOT, fresh=True).get("park_activity") == owed
    q.PENDING.clear()
    queue_publication.reset()
    return row["grant"]["grant_id"]


def test_later_resumes_interrupted_before_their_snapshot_never_revive_a_rolled_back_notice(tmp_path, monkeypatch):
    """Each later Resume is recorded on the pause row, and the next start reads the queue saved before it, the first
    Resume's false notice included. Whichever grant that row names, it never names the first one's again."""
    from supervisor.restart_retention import publish_pending_parks

    q, pause_id, receipt = _saved_resume_supersession(tmp_path, monkeypatch, rollback=True)
    live = _live_parks(q, monkeypatch, pause_id)
    with _notice_probe_busy(monkeypatch):
        queue_publication.reset()
        assert queue_publication.restore_park_activity([receipt])
        assert publish_pending_parks(q, "park_debt_retry", final=True)
        parks = _park_events(tmp_path, pause_id)
        assert [(event["type"], event["park_state"]) for event in parks] == [
            ("budget_scope_paused", budget_pause.STATE_PAUSED)]
        grants = set()
        for _press in range(2):
            grants.add(_resume_interrupted_before_its_snapshot(q, monkeypatch, pause_id, [receipt]))
            assert q.restore_pending_from_snapshot() == 1
            assert load_queue_document(tmp_path, fresh=True)["park_activity"] == [receipt]  # owed while unreadable
        assert len(grants) == 2
    assert publish_pending_parks(q, "park_debt_retry", final=True)  # the store answers: the retry judges it
    assert not queue_publication.pending_park_activity()
    assert "park_activity" not in load_queue_document(tmp_path, fresh=True)
    queue_publication.reset()
    assert queue_publication.restore_park_activity([receipt])  # a start that reads the row at once drops it there
    assert not queue_publication.pending_park_activity()
    grant_id = _resume_again(q)
    assert grant_id not in grants
    assert publish_pending_parks(q, "park_debt_retry", final=True)
    assert live() == _park_events(tmp_path, pause_id) == parks
    _assert_granted_without_a_worker(tmp_path, pause_id, grant_id)


@pytest.mark.parametrize("stood", [False, True], ids=["rolled-back", "stood"])
def test_a_resume_interrupted_before_its_snapshot_decides_nothing_about_the_first_one(tmp_path, monkeypatch, stood):
    """Two histories of an unconfirmed park meet in one saved queue and one pause row: the first Resume was rolled back,
    or it stood and its grant was revoked unused; then a second one was recorded and ended before its snapshot. The next
    start revokes that second grant in both. Only the first one's own id, kept or gone with its rollback, tells whether
    the saved notice is true; the second one's says nothing about it and earns no notice of its own."""
    from supervisor.restart_retention import publish_pending_parks

    q, pause_id, receipt = _saved_resume_supersession(tmp_path, monkeypatch, rollback=not stood)
    live = _live_parks(q, monkeypatch, pause_id)
    first = receipt["event"]["resume_grant_id"]
    if stood:
        (task,) = q.PENDING
        assert budget_resume.revoke_exact_budget_resume(task, "restart_before_dispatch")
    second = _resume_interrupted_before_its_snapshot(q, monkeypatch, pause_id, [receipt])
    assert q.restore_pending_from_snapshot() == 1
    row = budget_pause.budget_pause_row(tmp_path, _TID)
    assert (row["state"], row["grant"]["grant_id"]) == (budget_pause.STATE_PAUSED, second)
    assert row["grant"]["revoked_at"] and not row.get("paused_confirmed_at")
    assert row["unconfirmed_park_grants"] == [first if stood else second]
    expected = [receipt["event"]] if stood else []
    assert live() == _park_events(tmp_path, pause_id) == expected
    assert not queue_publication.pending_park_activity()
    queue_publication.reset()
    assert queue_publication.restore_park_activity([receipt])  # another start over the older saved queue decides alike
    assert publish_pending_parks(q, "park_debt_retry", final=True)
    grant_id = _resume_again(q)
    assert live() == _park_events(tmp_path, pause_id) == expected
    _assert_granted_without_a_worker(tmp_path, pause_id, grant_id)


@pytest.mark.parametrize("case", ["first", "second", "release-ticket"])
def test_a_resume_whose_snapshot_never_landed_leaves_the_parks_own_event(tmp_path, monkeypatch, case):
    """The saved queue still carries the ticket beside the grant an interrupted press left on the pause row. No snapshot
    took that ticket, so the next start writes the park itself, once, and never that a Resume superseded it."""
    from ouroboros.utils import append_jsonl

    written = []
    try:
        if case == "second":  # the first press was rolled back, and the queue was saved again with the ticket
            q, pause_id, _receipt = _saved_resume_supersession(tmp_path, monkeypatch, rollback=True)
        else:
            q, _, workers = _install_queue(tmp_path, monkeypatch)
            queue_publication.tick_publisher_started()
            queue_publication.start_queue_writer()
            task = _worker_park(tmp_path, monkeypatch, workers)
            pause_id = task["_budget_pause"]["checkpoint"]["pause_id"]
            if case == "release-ticket":  # 7.13 saved the source alone and had written its line, without an event id
                task["_park_confirmation"] = "worker_event"
                written = [{"type": "budget_scope_paused", "task_id": _TID, "pause_id": pause_id,
                            "pause_source": "worker_event", "park_state": budget_pause.STATE_PAUSED}]
                assert append_jsonl(tmp_path / "logs" / "events.jsonl", written[0])
        live = _live_parks(q, monkeypatch, pause_id)
        assert q.publish_queue_snapshot(reason="queue_changed")
        interrupted = _resume_interrupted_before_its_snapshot(q, monkeypatch, pause_id, None)
    finally:
        queue_publication.stop_queue_writer()
    for _boot in range(2):  # the second one also ends before a snapshot without the ticket
        queue_publication.reset()
        q.PENDING.clear()
        assert q.restore_pending_from_snapshot() == 1
        parks = _park_events(tmp_path, pause_id)
        assert live() == ([] if written else parks)
        if written:
            assert parks == written
        else:
            (event,) = parks
            assert (event["type"], event["park_state"], event["pause_source"], event["park_grant_id"]) == (
                "budget_scope_paused", budget_pause.STATE_PAUSING, "worker_event", "")
    row = budget_pause.budget_pause_row(tmp_path, _TID)
    assert (row["state"], row["grant"]["grant_id"]) == (budget_pause.STATE_RESUME_GRANTED, interrupted)
    grant_id = _resume_again(q)  # the next press revokes it and is granted as before
    assert _park_events(tmp_path, pause_id) == parks
    _assert_granted_without_a_worker(tmp_path, pause_id, grant_id)


@pytest.mark.parametrize("case", ["tick", "confirmed", "refused", "granted"])
def test_an_unwritten_rollback_never_makes_its_resume_the_one_that_took_the_park(tmp_path, monkeypatch, case):
    """Neither the snapshot nor the rollback of a press could be written: its grant stays on the pause row beside the
    ticket. The park keeps its one line whatever comes first, the writer's tick, a next press that is refused, or one
    that is granted: its own event, or the notice of the press that did take it."""
    q, _, workers = _install_queue(tmp_path, monkeypatch)
    record = budget_pause.set_budget_pause

    def refuse_rollback(root, task_id, row, **kwargs):
        if kwargs.get("expected_state") == budget_pause.STATE_RESUME_GRANTED:
            raise OSError("read-only file system")
        return record(root, task_id, row, **kwargs)

    def refuse_grant(root, task_id, row, **kwargs):
        if row["state"] == budget_pause.STATE_RESUME_GRANTED:
            raise OSError("read-only file system")
        return record(root, task_id, row, **kwargs)

    def refuse_card(*_args, **_kwargs):
        raise OSError("read-only file system")

    def press(write, **faults):
        with monkeypatch.context() as io, owner_door("api_task_resume"):
            io.setattr(budget_pause, "set_budget_pause", write)
            for name, fault in faults.items():
                io.setattr(q, name, fault)
            return q.resume_budget_paused_task(_TID)

    queue_publication.tick_publisher_started()
    queue_publication.start_queue_writer()
    try:
        task = _worker_park(tmp_path, monkeypatch, workers)
        pause_id = task["_budget_pause"]["checkpoint"]["pause_id"]
        live = _live_parks(q, monkeypatch, pause_id)
        if case == "confirmed":  # the writer confirmed the park and wrote its line; the card it owes keeps the ticket
            with monkeypatch.context() as io:
                io.setattr(park_confirmation, "write_task_result", refuse_card)
                _tick()
            assert budget_pause.budget_pause_row(tmp_path, _TID)["paused_confirmed_at"]
        unsaved = press(refuse_rollback, atomic_write_text=lambda *_args, **_kwargs: False)
        assert (unsaved["error"], unsaved["held"]) == (
            "snapshot_not_persisted", events_budget.HOLD_REVOCATION_UNWRITTEN)
        row = budget_pause.budget_pause_row(tmp_path, _TID)
        assert (row["state"], row["grant"]["grant_id"]) == (budget_pause.STATE_RESUME_GRANTED, unsaved["grant_id"])
        assert task["_park_confirmation"]["source"] == "worker_event"
        if case == "refused":  # it revoked the unwritten grant before the store refused its own
            assert press(refuse_grant)["error"] == "grant_not_recorded"
            row = budget_pause.budget_pause_row(tmp_path, _TID)
            assert row["state"] == budget_pause.STATE_PAUSED and row["grant"]["revoked_at"]
        grant_id = _resume_again(q) if case == "granted" else ""
        _tick()
        (event,) = _park_events(tmp_path, pause_id)
        assert (event["type"], event["park_state"], event.get("resume_grant_id", "")) == {
            "confirmed": ("budget_scope_paused", budget_pause.STATE_PAUSED, ""),
            "granted": ("budget_pause_park_superseded", budget_pause.STATE_RESUME_GRANTED, grant_id),
        }.get(case, ("budget_scope_paused", budget_pause.STATE_PAUSING, ""))
        assert "_park_confirmation" not in task
        grant_id = grant_id or _resume_again(q)
        _tick()
    finally:
        queue_publication.stop_queue_writer()
    assert live() == _park_events(tmp_path, pause_id) == [event]
    _assert_granted_without_a_worker(tmp_path, pause_id, grant_id)


@pytest.mark.parametrize("later", ["revoked", "parked-again", "parked-again-unconfirmed"])
def test_a_notice_of_a_resume_that_stood_survives_a_later_grant(tmp_path, monkeypatch, later):
    """The first grant stood and was revoked unused; another grant id on the row does not undo what it superseded. Nor
    does the same pause parked again under that first grant, confirmed or taken unconfirmed by the next Resume: that is
    another park, with its own one line."""
    from supervisor import workers
    from supervisor.restart_retention import publish_pending_parks

    q, pause_id, receipt = _saved_resume_supersession(tmp_path, monkeypatch, rollback=False)
    live = _live_parks(q, monkeypatch, pause_id)
    (task,) = q.PENDING
    first = task["_budget_pause_resume"]["grant_id"]
    try:
        with _notice_probe_busy(monkeypatch):
            queue_publication.reset()
            assert queue_publication.restore_park_activity([receipt])
            assert budget_resume.revoke_exact_budget_resume(task, "restart_before_dispatch")
            assert publish_pending_parks(q, "park_debt_retry", final=True)
            row = budget_pause.budget_pause_row(tmp_path, _TID)
            assert (row["state"], row["grant"]["grant_id"]) == (budget_pause.STATE_PAUSED, first)
            queue_publication.tick_publisher_started()
            queue_publication.start_queue_writer()
            if later != "revoked":
                # a worker that met the revocation parks the same saved pause (``BudgetPauseRequested``)
                q.PENDING.remove(task)
                q.RUNNING[_TID] = {"task": task, "attempt": 1}
                events_budget.install_exact_budget_pause(workers, _TID, task["_budget_pause"]["checkpoint"])
            if later == "parked-again":
                _tick()
                row = budget_pause.budget_pause_row(tmp_path, _TID)
                assert row["paused_confirmed_at"] and row["grant"]["grant_id"] == first
            grant_id = _resume_again(q)
            assert grant_id != first
            took = [first, grant_id] if later == "parked-again-unconfirmed" else [first]
            assert budget_pause.budget_pause_row(tmp_path, _TID)["unconfirmed_park_grants"] == took
            owed = load_queue_document(tmp_path, fresh=True)["park_activity"]
            assert owed[0] == receipt and [item["event"]["resume_grant_id"] for item in owed] == took
            _tick()
            parks = _park_events(tmp_path, pause_id)  # while the first notice still could not be judged
            assert live() == parks and [(event["type"], event["park_grant_id"]) for event in parks] == {
                "revoked": [], "parked-again": [("budget_scope_paused", first)],
                "parked-again-unconfirmed": [("budget_pause_park_superseded", first)]}[later]
        _tick()
        _tick()
    finally:
        queue_publication.stop_queue_writer()
    assert live() == _park_events(tmp_path, pause_id) == [*parks, receipt["event"]]
    queue_publication.reset()
    assert queue_publication.restore_park_activity([receipt])  # a stale copy must not echo the delivered notice
    assert publish_pending_parks(q, "park_debt_retry", final=True)
    assert live() == _park_events(tmp_path, pause_id) == [*parks, receipt["event"]]
    _assert_granted_without_a_worker(tmp_path, pause_id, grant_id)


def test_owner_resume_during_activity_io_keeps_the_original_receipt(tmp_path, monkeypatch):
    from ouroboros.utils import iter_jsonl_objects
    from supervisor.restart_retention import publish_pending_parks

    q, _, workers = _install_queue(tmp_path, monkeypatch)
    queue_publication.tick_publisher_started()
    queue_publication.start_queue_writer()
    entered, release = threading.Event(), threading.Event()
    observe = budget_resume.observe_exact_resume

    def pause_during_observation(*args, **kwargs):
        observed = observe(*args, **kwargs)
        queue_publication.publish_queue_changes()
        assert entered.wait(5), "the park must reach the journal during Resume observation"
        assert task["_park_confirmation"] is ticket and ticket == before
        assert load_task_result(tmp_path, _TID)["reason_code"] == "budget_paused"
        return observed

    def blocked_append(_path, event, **_kwargs):
        assert event["type"] == "budget_scope_paused"
        entered.set()
        assert release.wait(20), "Resume must not wait for journal I/O"
        return False

    try:
        task = _worker_park(tmp_path, monkeypatch, workers)
        ticket = task["_park_confirmation"]
        before = dict(ticket)
        with monkeypatch.context() as fault, owner_door("api_task_resume"):
            fault.setattr(budget_resume, "observe_exact_resume", pause_during_observation)
            fault.setattr(park_confirmation, "append_jsonl", blocked_append)
            try:
                assert q.resume_budget_paused_task(_TID)["ok"]
                saved = load_queue_document(tmp_path, fresh=True)
                (row,) = saved["pending"]
                assert row["task"]["_budget_pause_resume"] and not row["task"]["_park_confirmation"]
                (receipt,) = saved["park_activity"]
            finally:
                release.set()
            assert queue_publication.drain_writer()
    finally:
        release.set()
        queue_publication.stop_queue_writer()
    queue_publication.reset()
    assert queue_publication.restore_park_activity(saved["park_activity"])
    card = load_task_result(tmp_path, _TID, strict=True)
    assert card["resource_limit"]["status"] == "resume_granted"
    assert publish_pending_parks(q, "park_debt_retry", final=True)
    assert not queue_publication.pending_park_activity()
    assert load_task_result(tmp_path, _TID, strict=True) == card  # historical Activity is not a card replay
    assert [event for event in iter_jsonl_objects(tmp_path / "logs" / "events.jsonl")
            if event.get("event_id") == receipt["event"]["event_id"]] == [receipt["event"]]


def test_boot_restores_neighbour_of_grant_with_null_pause(tmp_path, monkeypatch):
    q, _, _ = _install_queue(tmp_path, monkeypatch)
    task, _ = _parked(tmp_path, monkeypatch, task_id=_TID)
    other, _ = _parked(tmp_path, monkeypatch, task_id="neighbour")
    with owner_door("api_task_resume"):
        assert q.resume_budget_paused_task(_TID)["ok"]
    assert q.publish_queue_snapshot(reason="installed")
    pending = {item["id"]: item["task"] for item in load_queue_document(tmp_path, fresh=True)["pending"]}
    assert pending[_TID]["_budget_pause"] is None and pending[_TID]["_budget_pause_resume"]
    # The saved queue predates the durable revocation. A restart reads both rows.
    from supervisor.budget_resume import revoke_exact_budget_resume
    revoke_exact_budget_resume(task, "restart_before_dispatch")
    q.PENDING.clear()
    assert q.restore_pending_from_snapshot() == 2
    assert {item["id"] for item in q.PENDING} == {_TID, other["id"]}


def test_manual_tree_resume_saves_child_decisions_with_root(tmp_path, monkeypatch):
    from supervisor.owner_pause_control import request_owner_pause
    from tests.test_budget_pause_lineage_restore import (
        CHILD, ROOT, SIBLING, _install, _member_ctx, _owner_park, _sup, _tree,
    )

    q, _, workers = _tree(tmp_path, monkeypatch, sibling=True)
    sup = _sup(tmp_path, q, workers)
    assert request_owner_pause(ROOT, request_id="pause-tree")["ok"]
    child_pause = _owner_park(_member_ctx(tmp_path)[1])
    _install(sup, CHILD, child_pause)
    _install(sup, ROOT, _owner_park(_member_ctx(tmp_path, ROOT, ROOT)[1]))

    with owner_door("api_task_resume"):
        receipt = q.resume_budget_paused_task(ROOT)
    assert receipt["ok"], receipt
    saved = {row["id"]: row["task"] for row in load_queue_document(tmp_path, fresh=True)["pending"]}
    grant_id = receipt["grant_id"]
    assert not saved[ROOT].get("_budget_pause")
    assert saved[ROOT]["_budget_pause_resume"]["grant_id"] == grant_id
    assert saved[CHILD]["_budget_pause"]["checkpoint"]["pause_id"] == child_pause["pause_id"]
    assert saved[SIBLING]["_budget_pause_hold"]["root_grant_id"] == grant_id


def test_a_title_update_at_the_manual_resume_barrier_is_not_assignment(tmp_path, monkeypatch):
    from ouroboros.task_results import STATUS_RUNNING, write_task_result

    q, _, workers = _install_queue(tmp_path, monkeypatch)
    queue_publication.tick_publisher_started()
    queue_publication.start_queue_writer()
    try:
        task = _worker_park(tmp_path, monkeypatch, workers)
        write_task_result(tmp_path, _TID, STATUS_RUNNING, title="Before", ts="2026-01-01T00:00:00Z")
        publish = q.publish_queue_snapshot

        def rename_then_publish(*, reason):
            assert q._queue_lock._is_owned()
            write_task_result(tmp_path, _TID, STATUS_RUNNING, title="After", ts="2026-01-01T00:00:01Z")
            return publish(reason=reason)

        monkeypatch.setattr(q, "publish_queue_snapshot", rename_then_publish)
        with owner_door("api_task_resume"):
            assert q.resume_budget_paused_task(_TID)["ok"]
        card = load_task_result(tmp_path, _TID, strict=True)
        assert card["title"] == "After"
        assert card["status"] == "scheduled" and card["resource_limit"]["status"] == "resume_granted"
        assert task in workers.PENDING and _TID not in workers.RUNNING
    finally:
        queue_publication.stop_queue_writer()


@pytest.mark.parametrize("while_reporting", ["queued", "assignment", "revocation", "journal"])
def test_durable_manual_resume_reporting_does_not_keep_the_queue(tmp_path, monkeypatch, while_reporting):
    from concurrent.futures import ThreadPoolExecutor

    from ouroboros.task_results import STATUS_SCHEDULED, write_task_result
    from supervisor import exact_resume_publication, worker_assignment

    q, _, _ = _install_queue(tmp_path, monkeypatch)
    task, _ = _parked(tmp_path, monkeypatch, task_id=_TID, extra={"drive_root": str(tmp_path)})
    neighbour, _ = _parked(tmp_path, monkeypatch, task_id="neighbour")
    write_task_result(tmp_path, _TID, STATUS_SCHEDULED, resource_limit=task["_budget_pause"])
    entered, release = threading.Event(), threading.Event()
    project, append = exact_resume_publication.project_resume, q.append_jsonl
    q_held = []

    def block():
        q_held.append(q._queue_lock._is_owned())
        entered.set()
        assert release.wait(20), "the test must release the report"

    def project_late(root, row, *args):
        if row is task and while_reporting != "journal":
            block()
        return project(root, row, *args)

    def append_late(path, event, *args, **kwargs):
        if (event.get("type") == "budget_task_explicitly_resumed" and event.get("task_id") == _TID
                and while_reporting == "journal"):
            block()
        return append(path, event, *args, **kwargs)

    def press(task_id):
        with owner_door("api_task_resume"):
            return q.resume_budget_paused_task(task_id)

    monkeypatch.setattr(exact_resume_publication, "project_resume", project_late)
    monkeypatch.setattr(q, "append_jsonl", append_late)
    with ThreadPoolExecutor(max_workers=1) as caller:
        pending = caller.submit(press, _TID)
        try:
            assert entered.wait(10), "the first Resume must reach reporting"
            # The old implementation reaches the same reporting code but still holds Q here.
            assert q_held == [False]
            live_grant = task["_budget_pause_resume"]["grant_id"]
            saved = {row["id"]: row["task"] for row in load_queue_document(tmp_path, fresh=True)["pending"]}
            assert saved[_TID]["_budget_pause_resume"]["grant_id"] == live_grant and not pending.done()
            other = press(neighbour["id"])
            assert other["ok"] and other["grant_id"] != live_grant and not pending.done()
            assert not press(_TID)["ok"]  # a second press cannot mint while the first reply still waits
            if while_reporting == "assignment":
                worker_assignment._mirror_assigned_running_status(task)  # real write before put/consumption
                assert load_task_result(tmp_path, _TID, strict=True)["status"] == "running"
            elif while_reporting == "revocation":
                with q._queue_lock:
                    assert budget_resume.revoke_exact_budget_resume(task, "budget_exhausted_before_dispatch")
        finally:
            release.set()
        answer = pending.result(timeout=10)
    assert answer["ok"] and answer["grant_id"] == live_grant
    result = load_task_result(tmp_path, _TID, strict=True)
    if while_reporting == "assignment":
        assert result["status"] == "running"  # without the owner check the late write rolls it back to scheduled
    elif while_reporting == "revocation":
        assert result["budget_pause"]["state"] == budget_pause.STATE_PAUSED
        assert result["budget_pause"]["grant"]["revoked_at"]
        assert (result.get("resource_limit") or {}).get("grant_id") != live_grant
    else:
        assert result["resource_limit"]["grant_id"] == live_grant


def test_an_overtaken_queue_capture_cannot_attest_its_resume_grant(tmp_path, monkeypatch):
    """A private pre-encoded Resume capture would need proof stronger than the barrier's bool."""
    q, _, _ = _install_queue(tmp_path, monkeypatch)
    task, row = _parked(tmp_path, monkeypatch, task_id=_TID)
    proposed = {"pause_id": row["pause_id"], "grant_id": "proposed", "authority": "explicit_resume"}
    with q._queue_lock:
        task["_budget_pause_resume"] = proposed
        capture = queue_publication._capture("proposed_resume")
        del task["_budget_pause_resume"]  # the live queue (including its pause) never committed this proposal
    # A neighbour's barrier can capture the live rows and get to the writer first.
    neighbour, _ = _parked(tmp_path, monkeypatch, task_id="neighbour")
    assert q.publish_queue_snapshot(reason="neighbour_published") is True
    assert queue_publication._publish(capture) is True  # accepted as superseded, never written
    saved = {item["id"]: item["task"] for item in load_queue_document(tmp_path, fresh=True)["pending"]}
    assert neighbour["id"] in saved and saved[_TID]["_budget_pause_resume"] is None
    assert saved[_TID]["_budget_pause"]["checkpoint"]["pause_id"] == proposed["pause_id"]
