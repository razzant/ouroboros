"""#3787 and #3779: changing one row must not delay unrelated supervisor work."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from queue import Queue
import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros import budget_pause
from ouroboros.gateway.state import copy_activity_inputs
from ouroboros.queue_observation import load_queue_document
from ouroboros.server_liveness import drain_worker_events
from ouroboros.task_results import load_task_result
from ouroboros.utils import utc_now_iso
from supervisor import park_confirmation, queue_publication, queue_schedules, schedule_lifecycle
from tests._budget_pause_exact_helpers import _install_queue, _pause, _supervisor_ctx

_PEER = "3779000000000002"
_PARK = "3779000000000001"


class _WriteGate:
    """Hold only the selected file's real write; caller always releases in finally."""

    def __init__(self, monkeypatch, module, attr, target, held, *, fail=False, reason=""):
        self.entered, self.release = threading.Event(), threading.Event()
        self.writers = []
        write = getattr(module, attr)

        def gated(path, *args, **kwargs):
            if path == target and (not reason or reason in args[0]):
                self.writers.append(threading.current_thread())
                self.entered.set()
                if held:
                    assert self.release.wait(15), f"test did not release {target.name}"
                if fail and len(self.writers) == 1:
                    raise OSError("injected original write refusal")
            return write(path, *args, **kwargs)

        monkeypatch.setattr(module, attr, gated)


def _peer_in_history_inputs(root):
    """Read the in-memory census for the isolated history reader, not a saved snapshot."""
    activity = copy_activity_inputs(root, direct_turns=[], owners_only=True, queue_deadline=0.0)
    return _PEER in {tid for tid, *_ in activity[3]}


@pytest.mark.parametrize("held", [False, True], ids=["ordinary", "slow-write"])
def test_schedule_store_write_does_not_hold_up_history_inputs(tmp_path, monkeypatch, held):
    _, _, workers = _install_queue(tmp_path, monkeypatch)
    workers.RUNNING[_PEER] = {"task": {"id": _PEER, "type": "task"}}
    gate = _WriteGate(monkeypatch, queue_schedules, "atomic_write_json",
                      tmp_path / "state" / "scheduled_tasks.json", held)
    record = {"id": "schedule-3787", "name": "Test only", "timezone": "UTC",
              "trigger": {"type": "once", "run_at": "2099-01-01T00:00:00Z"},
              "task": {"type": "task", "text": "Synthetic scheduled task"}}
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(schedule_lifecycle.upsert_scheduled_task, record, drive_root=tmp_path)
        try:
            assert gate.entered.wait(5), "scheduled_tasks.json write was not reached"
            if held:
                try:
                    progress = _peer_in_history_inputs(tmp_path)
                except RuntimeError as exc:
                    assert str(exc) == "live activity inputs unavailable for the history reader"
                    progress = False
        finally:
            gate.release.set()
        outcome = future.result(timeout=5)
    assert queue_schedules.load_schedule_store(tmp_path)["tasks"] == [
        {key: value for key, value in outcome.items() if key != "audit"}]
    assert len(gate.writers) == 1 and outcome["audit"] == "recorded"
    assert _peer_in_history_inputs(tmp_path), "the same read must work once the write is over"
    if not held:
        progress = True  # no imposed wait: the ordinary write then read is the positive control
    print(f"#3787: held={held}; history inputs available={progress}; schedule written once")
    assert progress, "an unrelated history read returned unavailable while the schedule write was held"


def test_schedule_edits_serialize_behind_the_sidecar_without_holding_queue(tmp_path, monkeypatch):
    q, _, workers = _install_queue(tmp_path, monkeypatch)
    workers.RUNNING[_PEER] = {"task": {"id": _PEER, "type": "task"}}
    schedule = schedule_lifecycle.upsert_scheduled_task(
        {"id": "schedule-3787", "name": "Before", "timezone": "UTC",
         "trigger": {"type": "once", "run_at": "2099-01-01T00:00:00Z"},
         "task": {"type": "task", "text": "Synthetic"}}, drive_root=tmp_path)
    entered, contenders = threading.Event(), []
    acquire = queue_schedules.acquire_exclusive_file_lock

    def observe(path, **kwargs):
        contenders.append(q._queue_lock._is_owned())
        if len(contenders) == 2:
            entered.set()
        return acquire(path, **kwargs)

    patch = schedule_lifecycle.patch_scheduled_task
    with ThreadPoolExecutor(max_workers=2) as executor:
        with queue_schedules.schedule_table_transaction(tmp_path):  # real file lock, held outside both callers
            monkeypatch.setattr(queue_schedules, "acquire_exclusive_file_lock", observe)
            edits = [executor.submit(patch, schedule["id"], fields, reason="test", actor="owner", drive_root=tmp_path)
                     for fields in ({"name": "Edited"}, {"context": "New context"})]
            assert entered.wait(5), "both edits should reach the sidecar without blocking on Q"
            assert contenders == [False, False] and _peer_in_history_inputs(tmp_path)
            assert all(not edit.done() for edit in edits)
            assert queue_schedules.load_schedule_store(tmp_path)["tasks"][0]["name"] == "Before"
        for edit in edits:
            assert edit.result(timeout=5)["audit"] == "recorded"
    (current,) = queue_schedules.load_schedule_store(tmp_path)["tasks"]
    assert current["name"] == "Edited" and current["task"]["context"] == "New context"
    assert current["task"]["text"] == "Synthetic" and current["trigger"] == schedule["trigger"]


@pytest.mark.parametrize("case", ["ordinary", "slow-write", "failed-write"])
def test_pause_snapshot_does_not_delay_next_worker_event(tmp_path, monkeypatch, case):
    q, _, workers = _install_queue(tmp_path, monkeypatch)
    tid = _PARK
    _, _, pause = _pause(tmp_path, monkeypatch, task_id=tid, scope="root")
    budget_pause.end_dispatch_fence(tid)
    task = {"id": tid, "type": "task", "chat_id": 0, "root_task_id": tid, "_attempt": 1}
    workers.RUNNING.update({tid: {"task": task, "worker_id": 0, "attempt": 1},
                            _PEER: {"task": {"id": _PEER, "type": "task"}}})
    workers.WORKERS[0] = SimpleNamespace(busy_task_id=tid)
    ctx = _supervisor_ctx(tmp_path, workers, q, [], [])
    ctx.publish_queue_snapshot = q.publish_queue_snapshot
    errors = []
    ctx.append_jsonl = lambda _, row: errors.append(row)
    heartbeat, confirmed = threading.Event(), threading.Event()
    notices = []

    def observe(event):
        if event["type"] == "task_heartbeat" and event["task_id"] == _PEER:
            heartbeat.set()
        if (event["type"] == "budget_scope_paused" and event["task_id"] == tid
                and event["park_state"] == budget_pause.STATE_PAUSED):
            notices.append(event["park_state"])
            confirmed.set()

    ctx.bridge.push_log = observe
    monkeypatch.setattr("supervisor.message_bus.try_get_bridge", lambda: ctx.bridge)
    gate = _WriteGate(monkeypatch, q, "atomic_write_text", q.QUEUE_SNAPSHOT_PATH, case != "ordinary",
                      fail=case == "failed-write")
    bus = Queue()
    bus.put({**budget_pause.pause_event(task, pause), "worker_id": 0})
    drain_threads = []

    def drain():
        drain_threads.append(threading.current_thread())
        liveness = [time.monotonic(), {}, time.thread_time(), None]
        while drain_worker_events(bus, ctx, liveness, on_restart=lambda *_: pytest.fail("unexpected restart")):
            pass  # A slow handler can consume a pass's budget; take the next pass.
        queue_publication.publish_queue_changes()  # real tick offer, no snapshot stub

    queue_publication.tick_publisher_started()
    queue_publication.start_queue_writer()
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(drain)
            try:
                assert gate.entered.wait(5), "queue_snapshot.json write was not reached"
                if case != "ordinary":
                    assert budget_pause.budget_pause_row(tmp_path, tid)["state"] == budget_pause.STATE_PAUSING
                    assert not confirmed.is_set(), "no paused confirmation before the snapshot is written"
                    assert _peer_in_history_inputs(tmp_path)
                bus.put({"type": "task_heartbeat", "task_id": _PEER, "ts": utc_now_iso()})
                # The next event really arrives after the selected writer began its write.
                later = executor.submit(drain)
                progress = heartbeat.wait(3)
            finally:
                gate.release.set()
            future.result(timeout=5)
            later.result(timeout=5)
        assert queue_publication.drain_writer()
        observed = budget_pause.budget_pause_row(tmp_path, tid)
        if case == "failed-write":
            # A second offer may already have retried; inspect the earliest failure via its receipt as well.
            assert len(gate.writers) >= 1
            if len(gate.writers) == 1:
                assert observed["state"] == budget_pause.STATE_PAUSING and not confirmed.is_set()
            queue_publication.publish_queue_changes()
            assert queue_publication.drain_writer()
            assert len(gate.writers) >= 2
    finally:
        queue_publication.stop_queue_writer()
    assert heartbeat.is_set() and not errors, errors
    assert progress and gate.writers[0] is not drain_threads[0]
    assert confirmed.wait(5), "the park never published its durable confirmation"
    assert notices == [budget_pause.STATE_PAUSED]
    assert budget_pause.budget_pause_row(tmp_path, tid)["state"] == budget_pause.STATE_PAUSED
    assert load_task_result(tmp_path, tid, strict=True)["reason_code"] == "budget_paused"
    (saved,) = load_queue_document(tmp_path)["pending"]
    assert saved["task"]["id"] == tid
    assert saved["task"]["_budget_pause"]["checkpoint"]["pause_id"] == pause["pause_id"]
    print(f"#3779 park: {case}; later heartbeat before release; {len(gate.writers)} writes; one confirmed pause")


@pytest.mark.parametrize("saved", [False, True], ids=["in-memory", "legacy-string"])
def test_park_retries_only_unconfirmed_receipts_and_finishes_on_shutdown(tmp_path, monkeypatch, saved):
    from supervisor import park_confirmation, restart_retention
    from tests.test_model_sleep import _cold_park, _result

    q, _, workers = _install_queue(tmp_path, monkeypatch)
    _result(tmp_path, "peer")
    notices = []
    monkeypatch.setattr("supervisor.message_bus.try_get_bridge", lambda: SimpleNamespace(push_log=notices.append))
    write, read = park_confirmation.set_budget_pause, park_confirmation.budget_pause_row
    reread = set()

    def conflict(root, tid, fields, **kw):
        if tid == _PARK:
            reread.add(tid)
            raise budget_pause.BudgetPauseSuperseded("confirmation changed")
        return write(root, tid, fields, **kw)

    def unavailable(root, tid):
        if tid in reread:
            reread.remove(tid)
            raise OSError("temporary result-store refusal")
        return read(root, tid)

    def tick():
        queue_publication.publish_queue_changes()
        assert queue_publication.drain_writer()
        return queue_publication._STATE["capture_seq"]

    queue_publication.tick_publisher_started()
    queue_publication.start_queue_writer()
    try:
        for tid in (_PARK, _PEER):
            _cold_park(tmp_path, monkeypatch, workers, task_id=tid, senders=["peer"])
        with monkeypatch.context() as blocked:
            blocked.setattr(park_confirmation, "set_budget_pause", conflict)
            blocked.setattr(park_confirmation, "budget_pause_row", unavailable)
            first = tick()
            assert tick() == first  # a clean append needs no extra full snapshot
            assert read(tmp_path, _PARK)["state"] == "pausing" and read(tmp_path, _PEER)["state"] == "paused"
    finally:
        queue_publication.stop_queue_writer()

    by_id = {task["id"]: task for task in q.PENDING}
    task = by_id[_PARK]
    if saved:
        published = load_queue_document(tmp_path, fresh=True)["pending"]
        for item in published:
            by_id[item["id"]]["_park_confirmation"] = item["task"]["_park_confirmation"]
        assert task["_park_confirmation"] == "worker_event"
        complete = read(tmp_path, _PARK)
        seed = {key: value for key, value in complete.items() if key != "source_ref"}
        budget_pause.set_budget_pause(tmp_path, _PARK, seed, expected_state="pausing")
        assert restart_retention.publish_pending_parks(q, "server_shutdown", final=True)
        assert read(tmp_path, _PARK)["state"] == "pausing" and task["_park_confirmation"] == "worker_event"
        budget_pause.set_budget_pause(tmp_path, _PARK, complete, expected_state="pausing")
    assert restart_retention.publish_pending_parks(q, "server_shutdown", final=True)
    assert restart_retention.publish_pending_parks(q, "server_shutdown", final=True)
    for tid in (_PARK, _PEER):
        row = load_task_result(tmp_path, tid, strict=True)
        assert row["status"] == "scheduled" and row["reason_code"] == "model_sleeping"
        assert row["resource_limit"]["checkpoint"]["pause_id"] == read(tmp_path, tid)["pause_id"]
        assert [event["task_id"] for event in notices if event["type"] == "budget_scope_paused"].count(tid) == 1
        assert not by_id[tid].get("_park_confirmation")


def test_restart_waits_for_an_editor_without_owning_the_queue(tmp_path, monkeypatch):
    from supervisor.followup_policy import record_restart, restart_schedule_transaction

    q, _, workers = _install_queue(tmp_path, monkeypatch)
    workers.RUNNING[_PEER] = {"task": {"id": _PEER, "type": "task"}}
    waiting = threading.Event()
    acquire = queue_schedules.acquire_exclusive_file_lock

    def observe(path, *, timeout_sec, **kwargs):
        if timeout_sec > 0 and threading.current_thread().name.startswith("restart-test"):
            assert not q._queue_lock._is_owned()
            waiting.set()
        return acquire(path, timeout_sec=timeout_sec, **kwargs)

    def restart():
        with restart_schedule_transaction(tmp_path):
            assert q._queue_lock._is_owned()
            record_restart(tmp_path)

    monkeypatch.setattr(queue_schedules, "acquire_exclusive_file_lock", observe)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="restart-test") as executor:
        with queue_schedules.schedule_table_transaction(tmp_path):
            future = executor.submit(restart)
            assert waiting.wait(5)
            assert not future.done()
            assert _peer_in_history_inputs(tmp_path)
        future.result(timeout=5)
    assert queue_schedules.load_schedule_store(tmp_path)["followup_restart"]["control_id"]


@pytest.mark.parametrize("tail", ["absent", "partial", "intact-no-newline", "intact-line"])
def test_park_recovers_its_activity_once_without_replacing_a_restart_hold(tmp_path, monkeypatch, tail):
    import json

    from ouroboros.utils import append_jsonl, iter_jsonl_objects
    from supervisor import restart_retention
    from supervisor.events_budget import HOLD_OWNER_RESTART
    from tests.test_model_sleep import _cold_park, _result

    q, _, workers = _install_queue(tmp_path, monkeypatch)
    _result(tmp_path, "peer")
    # Delay this park's snapshot until the saved sleep has its ordinary Restart hold.
    row = _cold_park(tmp_path, monkeypatch, workers, task_id=_PARK, barrier=lambda **_kwargs: False,
                     senders=["peer"])
    (task,) = q.PENDING
    restart_retention.hold_after_stop(task, tmp_path, HOLD_OWNER_RESTART)
    selected_before = load_task_result(tmp_path, _PARK, strict=True)
    path = tmp_path / "logs" / "events.jsonl"
    assert append_jsonl(path, {"type": "previous_complete_row"})

    def lost_ack(log_path, event, **kwargs):
        assert log_path == path and kwargs["lock_held"] is True
        data = json.dumps(event).encode()
        with log_path.open("ab") as handle:
            handle.write({"absent": b"", "partial": data[:len(data) // 2],
                          "intact-no-newline": data, "intact-line": data + b"\n"}[tail])
        return False  # two possible outcomes of an interrupted acknowledgement

    with monkeypatch.context() as blocked:
        blocked.setattr(park_confirmation, "append_jsonl", lost_ack)
        assert restart_retention.publish_pending_parks(q, "server_shutdown", final=True)
    assert "_park_confirmation" not in task
    assert q.publish_queue_snapshot(reason="carry_pending_activity")
    saved = load_queue_document(tmp_path, fresh=True)
    assert saved["pending"][0]["task"]["_park_confirmation"] is None
    assert saved["park_activity"][0]["event"]["pause_id"] == row["pause_id"]
    q.PENDING.clear()
    queue_publication.reset()
    assert q.restore_pending_from_snapshot() == 1
    assert not queue_publication.pending_park_activity()
    card = load_task_result(tmp_path, _PARK, strict=True)
    assert card["resource_limit"] == selected_before["resource_limit"]
    assert card["reason_code"] == selected_before["reason_code"]
    assert budget_pause.budget_pause_row(tmp_path, _PARK)["paused_confirmed_at"]
    (event,) = [e for e in iter_jsonl_objects(path)
                if e.get("type") == "budget_scope_paused" and e.get("pause_id") == row["pause_id"]]
    assert event["status"] == "budget_hold" and not event["auto_resume"]
    assert [e for e in iter_jsonl_objects(path) if e.get("type") == "previous_complete_row"] == [
        {"type": "previous_complete_row"}]


def test_park_journal_indexes_two_tickets_once_and_sees_only_the_new_suffix(tmp_path, monkeypatch):
    import json
    from supervisor.park_confirmation import ParkJournal

    path = tmp_path / "logs" / "events.jsonl"
    path.parent.mkdir()

    def event(task):
        return {"type": "budget_scope_paused", "task_id": task, "pause_id": "own-pause",
                "pause_source": "worker_event", "park_grant_id": "",
                "event_id": f"budget_scope_paused:{task}:own-pause::worker_event"}

    first, second, third = map(event, ("one", "two", "three"))
    legacy = {k: v for k, v in first.items() if k != "event_id"}
    path.write_text(json.dumps(legacy) + "\n" + json.dumps(second) + "\n", encoding="utf-8")
    end = path.stat().st_size
    offsets, scan = [], ParkJournal._scan

    def observed(handle, offset, size, keys, **kwargs):
        offsets.append(offset)
        return scan(handle, offset, size, keys, **kwargs)

    monkeypatch.setattr(ParkJournal, "_scan", staticmethod(observed))
    journal = ParkJournal()
    assert journal.contains(path, first) and journal.contains(path, second)
    assert not journal.contains(path, third) and offsets == [0]
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(third) + "\n")
    assert journal.contains(path, third) and journal.contains(path, first)
    assert offsets == [0, end]


def test_park_journal_revision_is_one_for_a_path_read_and_a_handle_read_on_windows(monkeypatch):
    """CPython 3.12+ on Windows keeps the creation time in ``os.stat``'s ``st_ctime_ns`` and the change time in
    ``os.fstat``'s. The journal compares a path read with the handle read it stored, so a revision built from that
    field never matched once the file was written again, and every lookup rescanned the journal from its start."""
    import functools
    from types import SimpleNamespace

    from ouroboros import utils
    from supervisor.park_confirmation import ParkJournal

    monkeypatch.setattr(utils, "change_stamp_ns", functools.partial(utils.change_stamp_ns, windows=True))
    seen = {"st_dev": 7, "st_ino": 9, "st_size": 321, "st_mtime_ns": 5_000, "st_birthtime_ns": 1_000}
    by_path = ParkJournal._revision(SimpleNamespace(**seen, st_ctime_ns=1_000))
    assert ParkJournal._revision(SimpleNamespace(**seen, st_ctime_ns=5_000)) == by_path  # the handle read
    assert by_path[:3] == (7, 9, 321)  # ``_keys`` reads the file, then its size, by position
    # The guard stays whole: a same-size rewrite, a re-created file and a replaced one are other revisions.
    for field, value in (("st_mtime_ns", 6_000), ("st_birthtime_ns", 2_000), ("st_ino", 10)):
        assert ParkJournal._revision(SimpleNamespace(**{**seen, field: value}, st_ctime_ns=1_000)) != by_path, field


def test_park_journal_distinguishes_repark_grant_and_source_in_rotated_history(tmp_path, monkeypatch):
    import json

    path = tmp_path / "logs" / "events.jsonl"
    path.parent.mkdir()
    archive = tmp_path / "archive"
    archive.mkdir()
    old, fresh = (archive / f"events_{stamp}.jsonl" for stamp in ("20261201T020000", "20261201T030000"))
    event = {"type": "budget_scope_paused", "task_id": _PARK, "pause_id": "same", "pause_source": "worker_event"}
    for segment in (old, fresh):
        segment.write_text(json.dumps(event) + "\n", encoding="utf-8")
    opened, scan = [], park_confirmation.ParkJournal._scan

    def observe(handle, *args, **kwargs):
        opened.append(handle.name)
        return scan(handle, *args, **kwargs)

    monkeypatch.setattr(park_confirmation.ParkJournal, "_scan", staticmethod(observe))
    journal = park_confirmation.ParkJournal()
    first_id = f"budget_scope_paused:{_PARK}:same"
    assert journal.contains(path, {**event, "park_grant_id": "", "event_id": f"{first_id}::worker_event"})
    assert not journal.contains(path, {**event, "pause_source": "restart_during_pausing", "park_grant_id": "",
                                       "event_id": f"{first_id}::restart_during_pausing"},
                                not_before="20261201T025959")
    new = {**event, "park_grant_id": "second", "event_id": f"{first_id}:second:worker_event"}
    assert not journal.contains(path, new, not_before="20261201T025959")
    assert opened == [str(fresh)]
    path.write_text(json.dumps(new) + "\n", encoding="utf-8")
    assert journal.contains(path, new, not_before="20261201T025959")


@pytest.mark.parametrize("meeting", ["kept_listing", "fresh_listing", "new_journal"])
def test_park_journal_scans_a_closed_segment_once_across_a_same_bytes_replacement(tmp_path, monkeypatch, meeting):
    """Compression replaces a closed segment by a same-name, same-bytes file with a new inode, and the chain's listing
    keeps the stat of a name's first listing. Whichever of the two the journal met first (its own index or the
    listing's stat, old or new), a lookup that reaches that member scans its content at most once more and the next
    one opens nothing. The other direction: a member whose bytes changed is scanned again and its new row found."""
    import json
    import os
    import pathlib

    from ouroboros import utils

    path = tmp_path / "logs" / "events.jsonl"
    path.parent.mkdir()
    archive = tmp_path / "archive"
    archive.mkdir()

    def event(task):
        return {"type": "budget_scope_paused", "task_id": task, "pause_id": "own-pause",
                "pause_source": "worker_event", "park_grant_id": "",
                "event_id": f"budget_scope_paused:{task}:own-pause::worker_event"}

    old, middle, newest = (archive / f"events_2026120{n}T000000.jsonl" for n in (1, 2, 3))
    for segment, task in ((old, "old"), (middle, "middle"), (newest, "newest")):
        segment.write_text(json.dumps(event(task)) + "\n", encoding="utf-8")
    path.write_text(json.dumps(event("live")) + "\n", encoding="utf-8")
    scans, opens = [], []
    scan, real_open = park_confirmation.ParkJournal._scan, pathlib.Path.open

    def observed_scan(handle, *args, **kwargs):
        scans.append(pathlib.Path(handle.name).name)
        return scan(handle, *args, **kwargs)

    def observed_open(self, *args, **kwargs):
        opens.append(self.name)
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(park_confirmation.ParkJournal, "_scan", staticmethod(observed_scan))
    monkeypatch.setattr(pathlib.Path, "open", observed_open)
    journal = park_confirmation.ParkJournal()
    assert journal.contains(path, event("old")) and scans.count(old.name) == 1  # warmed: the listing and the index

    before, copy = old.stat().st_ino, tmp_path / "compressed"
    copy.write_bytes(old.read_bytes())
    os.replace(copy, old)
    assert old.stat().st_ino != before
    if meeting == "fresh_listing":  # the listing has the new stat, the journal's index the old revision
        utils._CLOSED_SEGMENTS.clear()
    elif meeting == "new_journal":  # the listing keeps the old stat, this journal indexes the new revision
        journal = park_confirmation.ParkJournal()
    scans.clear()
    assert journal.contains(path, event("old"))
    assert scans.count(old.name) <= 1
    opens.clear()
    assert journal.contains(path, event("old")) and not journal.contains(path, event("absent"))
    assert scans.count(old.name) <= 1 and old.name not in opens, "the second lookup opens nothing of that member"

    scans.clear()
    with real_open(newest, "a", encoding="utf-8") as handle:  # its bytes really changed: another revision
        handle.write(json.dumps(event("late")) + "\n")
    assert journal.contains(path, event("late")) and scans.count(newest.name) == 1


def test_writer_retains_recovery_index_while_one_activity_receipt_retries(tmp_path, monkeypatch):
    from ouroboros.utils import append_jsonl
    from tests.test_model_sleep import _cold_park, _result

    q, _, workers = _install_queue(tmp_path, monkeypatch)
    _result(tmp_path, "peer")
    path = tmp_path / "logs" / "events.jsonl"
    assert append_jsonl(path, {"type": "ordinary_activity"})
    seen, contains = [], park_confirmation.ParkJournal.contains

    def observe(self, *args, **kwargs):
        seen.append(self)
        return contains(self, *args, **kwargs)

    monkeypatch.setattr(park_confirmation.ParkJournal, "contains", observe)
    with monkeypatch.context() as blocked:
        blocked.setattr(park_confirmation, "_append_activity", lambda *_a: False)
        _cold_park(tmp_path, monkeypatch, workers, task_id=_PARK, senders=["peer"], barrier=q.publish_queue_snapshot)
        queue_publication.tick_publisher_started()
        queue_publication.start_queue_writer()
        try:
            for _ in range(3):
                queue_publication.publish_queue_changes()
                assert queue_publication.drain_writer()
            assert len(seen) >= 3 and len(set(seen)) == 1
        finally:
            queue_publication.stop_queue_writer()


def test_a_shutdown_that_settles_a_restored_probe_keeps_its_last_export_rollback_readable(tmp_path, monkeypatch):
    """A restored probe of an unfinished PAUSING park reads only at shutdown. Its located receipt and the export after
    the park settles keep the process-ending form, so the last snapshot is the settled, rollback-readable one; a final
    export with nothing to settle writes once."""
    import json

    from ouroboros.queue_observation import SHARED_KEY
    from supervisor import restart_retention
    from supervisor.work_stop_migration import FORMAT_KEY

    q, _, workers = _install_queue(tmp_path, monkeypatch)
    _pause(tmp_path, monkeypatch, task_id=_PARK)
    budget_pause.end_dispatch_fence(_PARK)
    row = budget_pause.budget_pause_row(tmp_path, _PARK)
    assert row["state"] == budget_pause.STATE_PAUSING and row["source_ref"]
    workers.PENDING.append({  # what a restore leaves for an exact pause saved without its ticket
        "id": _PARK, "type": "task", "chat_id": 0, "root_task_id": _PARK, "_attempt": 1,
        "_budget_pause": budget_pause.exact_pause_marker(row, default_root=_PARK),
        "_park_confirmation": {"source": None}})
    reasons, publish = [], q.publish_queue_snapshot

    def recorded(reason=""):
        reasons.append(reason)
        return publish(reason=reason)

    monkeypatch.setattr(q, "publish_queue_snapshot", recorded)
    assert restart_retention.publish_pending_parks(q, "server_shutdown", final=True)
    confirmed = budget_pause.budget_pause_row(tmp_path, _PARK)
    assert confirmed["state"] == budget_pause.STATE_PAUSED and confirmed["paused_confirmed_at"]
    assert len(reasons) > 1 and set(reasons) == {"server_shutdown"}, reasons
    saved = json.loads(q.QUEUE_SNAPSHOT_PATH.read_text())
    assert saved[FORMAT_KEY] == 1 and SHARED_KEY not in saved
    assert [item["task"]["_park_confirmation"] for item in saved["pending"]] == [None]
    reasons.clear()
    assert restart_retention.publish_pending_parks(q, "server_shutdown", final=True)
    assert reasons == ["server_shutdown"]  # nothing settled: no second write


@pytest.mark.parametrize("reason, ending", [
    ("server_shutdown", "_supervisor_stop"),  # the teardown's export: its stop is set first, its loop may still run
    ("server_shutdown", "_restart_requested"),  # a cleanup's export after a restart exit was requested
    ("pre_restart_exit", None),  # a restart's reversible preparation, taken by the running loop before either flag
    ("server_shutdown", None),  # ...and that preparation's own kill of every door
])
def test_a_late_probe_publication_keeps_the_form_of_the_export_taken_while_the_process_ends(
        tmp_path, monkeypatch, reason, ending):
    """A writer still open after the shutdown's export (the loop outlived the teardown's bounded join) can locate a
    restored probe: once an export was taken while the process ends, that late publication stays embedded and
    rollback-readable. A restart's preparation exports while its loop runs and before either flag: the probe's
    publication keeps today's form, as every ordinary edit does."""
    import json

    from ouroboros import server_process
    from ouroboros.queue_observation import SHARED_KEY
    from supervisor.work_stop_migration import FORMAT_KEY, FORMAT_VERSION

    q, _, workers = _install_queue(tmp_path, monkeypatch)
    _pause(tmp_path, monkeypatch, task_id=_PARK)
    budget_pause.end_dispatch_fence(_PARK)
    row = budget_pause.budget_pause_row(tmp_path, _PARK)
    marker = budget_pause.exact_pause_marker(row, default_root=_PARK)
    probe = {"source": None}
    task = {"id": _PARK, "type": "task", "chat_id": 0, "root_task_id": _PARK, "_attempt": 1,
            "_budget_pause": marker, "_park_confirmation": probe}
    workers.PENDING.append(task)
    flags = {"_supervisor_stop": threading.Event(), "_restart_requested": threading.Event()}
    for name, flag in flags.items():
        monkeypatch.setattr(server_process, name, flag)
    queue_publication.tick_publisher_started()
    queue_publication.start_queue_writer()
    try:
        if ending:
            flags[ending].set()  # before the kill of every door exports
        assert queue_publication.writer_alive()
        assert q.publish_queue_snapshot(reason=reason)
        assert queue_publication.writer_alive()  # this generation's writer was never closed
        # The writer's late entry for this probe, as the tick hands it: no export reason of its own.
        assert park_confirmation.finish_exact_park(q, task, marker, probe, persisted=True)
        assert budget_pause.budget_pause_row(tmp_path, _PARK)["state"] == budget_pause.STATE_PAUSED
        saved = json.loads(q.QUEUE_SNAPSHOT_PATH.read_text())
        if ending:
            assert saved[FORMAT_KEY] == 1 and SHARED_KEY not in saved
        else:
            assert saved[FORMAT_KEY] == FORMAT_VERSION
        assert q.publish_queue_snapshot(reason="ordinary_edit")
        assert json.loads(q.QUEUE_SNAPSHOT_PATH.read_text())[FORMAT_KEY] == FORMAT_VERSION  # edits keep theirs
    finally:
        queue_publication.stop_queue_writer()


@pytest.mark.parametrize("retry_card", [False, True])
def test_a_fresh_unsettled_parks_first_append_reads_no_history(tmp_path, monkeypatch, retry_card):
    """An owner park beside still-running sent work is never confirmed by its park. Its first append is still this
    process's first attempt: no journal or archive scan (a retry here, or a restored ticket, reads them)."""
    from ouroboros.utils import iter_jsonl_objects
    from tests.test_pause_observation_cas import _owner_paused_solo

    scans, contains = [], park_confirmation.ParkJournal.contains

    def observed(self, *args, **kwargs):
        scans.append(args)
        return contains(self, *args, **kwargs)

    monkeypatch.setattr(park_confirmation.ParkJournal, "contains", observed)

    def card_unavailable(*_args, **_kwargs):
        raise OSError("park card store unavailable")

    with monkeypatch.context() as fault:
        if retry_card:
            fault.setattr(park_confirmation, "write_task_result", card_unavailable)
        q, _ = _owner_paused_solo(tmp_path, monkeypatch)
    assert scans == []
    if retry_card:
        from supervisor.restart_retention import publish_pending_parks

        (task,) = q.PENDING
        assert task["_park_confirmation"]
        assert not queue_publication.pending_park_activity()  # Activity was delivered before the card retry
        assert publish_pending_parks(q, "park_card_retry", final=True)
        assert "_park_confirmation" not in task and len(scans) == 1
    (event,) = [e for e in iter_jsonl_objects(tmp_path / "logs" / "events.jsonl")
                if e.get("type") == "budget_scope_paused" and e.get("task_id") == "solo"]
    assert event["park_state"] == budget_pause.STATE_PAUSING
