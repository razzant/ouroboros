"""Real admission consumers: only unsent preparation retries, outside authority locks."""
import contextlib
import datetime
import json
import os
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ouroboros import _usage_wait, owner_pause, queue_observation, store, usage_accounting as ua
from ouroboros.model_wait import task_model_wait_scope
from ouroboros.task_results import write_task_result
from tests._store_journal_shared import exclusive_hold, read_hold, use_journal, write_hold



@pytest.fixture
def root(tmp_path, monkeypatch):
    write_task_result(tmp_path, "root", "running", root_task_id="root")
    monkeypatch.setattr(ua, "_reservation_cost", lambda _request: 0.01)
    return tmp_path


def request(root):
    return ua.AttemptRequest(model="test", provider="test", task_id="root", root_task_id="root",
                             drive_root=root, reservation_usd=0.01)


def publish(root, *, generation="new", fences=()):
    (root / "state/queue_dispatch.json").write_text(json.dumps({
        "generation": generation, "budget_root_fences": list(fences), "members": {}}), encoding="utf-8")
    (root / "state/queue.alive").write_text(json.dumps({"generation": generation}), encoding="utf-8")


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows reader denies deletion through release")
def test_a_living_worker_can_dispatch_after_its_launch_lock_outlives_release(root, monkeypatch, caplog):
    """Another process must respect the recovered hold; Pause still fences its next handoff."""
    from tests._shared import suite_python

    publish(root)
    path = owner_pause._lock_path(root, "root")
    with contextlib.ExitStack() as readers:
        with owner_pause.launch_lock(root, "root"):
            readers.enter_context(path.open("rb"))
        assert path.exists()
        with pytest.raises(owner_pause.LaunchBusy) as busy:
            with owner_pause.launch_lock(root, "root", wait=False):
                pytest.fail("the reader still prevents deletion")
        assert busy.value.reason == "contention"

    with owner_pause.launch_lock(root, "root", wait=False):
        subprocess.run([suite_python(), "-c", """
import sys
from ouroboros import owner_pause
try:
    with owner_pause.launch_lock(sys.argv[1], 'root', wait=False):
        raise AssertionError('two launch holders')
except owner_pause.LaunchBusy as busy:
    assert busy.reason == 'contention'
""", str(root)], check=True, timeout=20)
    assert any(path.name in r.getMessage() and r.levelname == "WARNING" for r in caplog.records)
    monkeypatch.setattr(queue_observation, "_sleep", lambda _: pytest.fail("unexpected pre-send retry"))
    sends = []
    ua.execute_physical_attempt(request(root), lambda: sends.append(1) or "answer",
                                extractor=lambda _r: ({}, 0.1, True))
    assert [row["state"] for row in ua.read_usage_records(root)] == ["settled"]
    owner_pause.install_fence(root, "root", request_id="pause")
    with pytest.raises(Exception, match="owner_pause|paused pending explicit resume"):
        ua.execute_physical_attempt(request(root), lambda: sends.append(2))
    assert sends == [1]


def test_five_original_attempts_resume_after_launch_release_and_stop_respects_legacy(root, monkeypatch, caplog):
    """On Windows keep a real reader open past the release deadline. Only the five original
    callers can recover the file. The same live process without a kernel marker still blocks."""
    from ouroboros import cancel_intents, platform_layer, platform_lock_stamp
    from ouroboros.checkpoint_waits import WAIT_LABELS
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted

    publish(root)
    path = owner_pause._lock_path(root, "root")
    tasks = ["root", "helper1", "helper2", "helper3", "helper4"]
    for child in tasks[1:]:
        write_task_result(root, child, "running", root_task_id="root", parent_task_id="root")
    events = queue.Queue()
    prepared, sent = {}, []

    def execute(task_id):
        deadline = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=30)
        task = {"id": task_id, "root_task_id": "root", "deadline_at": deadline.isoformat()}
        req = replace(request(root), task_id=task_id, parent_task_id="" if task_id == "root" else "root")
        with task_model_wait_scope(task=task, drive_root=root, event_queue=events, worker_slot_held=False):
            return ua.execute_physical_attempt(
                req, lambda: sent.append(ua.last_physical_attempt_capture().attempt_id) or "answer",
                before_dispatch=lambda held: prepared.setdefault(task_id, []).append(held.attempt_id),
                extractor=lambda _r: ({}, 0.01, True))

    with ThreadPoolExecutor(max_workers=5) as pool, contextlib.ExitStack() as readers:
        with owner_pause.launch_lock(root, "root"):
            if sys.platform == "win32":
                readers.enter_context(path.open("rb"))
            jobs = [pool.submit(execute, task_id) for task_id in tasks]
            waiting = set()
            until = time.monotonic() + 15
            while waiting != set(tasks):
                row = events.get(timeout=max(0, until - time.monotonic()))["data"]
                if row["checkpoint_kind"] == "launch_lock_wait" and row["phase"] == "entered":
                    assert row["detail"] == WAIT_LABELS["launch_lock_wait"][0]
                    waiting.add(row["task_id"])
            assert not sent and all(not job.done() for job in jobs)
            assert all(len(prepared[task_id]) == 1 for task_id in tasks)
            started = time.monotonic()
        if sys.platform == "win32":
            assert 1.9 <= time.monotonic() - started < 10
            assert any(r.name == platform_layer.__name__ and "unlink" in r.getMessage() and path.name in r.getMessage()
                       and r.levelname == "WARNING" for r in caplog.records)
            pid, birth, marked = platform_lock_stamp.read(path.read_bytes(), windows=True)
            assert pid == os.getpid() and birth == platform_layer._birth(pid) and birth and marked
            assert not sent and all(not job.done() for job in jobs)
        readers.close()
        assert [job.result(timeout=20) for job in jobs] == ["answer"] * 5
    ids = sorted(values[0] for values in prepared.values())
    assert len(set(ids)) == 5 and sorted(sent) == ids
    assert sorted((row["attempt_id"], row["state"]) for row in ua.read_usage_records(root)) == [
        (attempt, "settled") for attempt in ids]

    # Same live PID and birth, no kernel holder, but an old writer never earned the marker.
    legacy = f"pid={os.getpid()} birth={platform_layer._birth(os.getpid())} ts=0\n".encode()
    with path.open("xb") as file:
        file.write(legacy)
    os.utime(path, (0, 0))
    attempts = []

    def stop_after_two_probes(_seconds):
        attempts.append(path.read_bytes())
        if len(attempts) == 2:
            cancel_intents.request_cancel(root, "root", reason="owner stop", source="http_single")
        assert len(attempts) <= 2

    monkeypatch.setattr(queue_observation, "_sleep", stop_after_two_probes)
    with pytest.raises(PhysicalDispatchInterrupted) as stopped:
        execute("root")
    assert stopped.value.control_reason == "cancelled"
    assert attempts == [legacy, legacy] and path.read_bytes() == legacy and sorted(sent) == ids


@contextlib.contextmanager
def database_reader(root, *, exclusive=False, write=False, money=False, acquire_wait_sec=0.0):
    """A real independent connection; release is controlled by the waiting consumer. It makes
    every other read and write busy (``exclusive``), or the next write (``write``), in the
    store's journal mode, else it holds a read (``tests/_store_journal_shared.py``)."""
    entered, release = threading.Event(), threading.Event()
    errors = []
    path = root / "state" / ("usage.sqlite" if money else "current.sqlite")
    hold = exclusive_hold if exclusive else write_hold if write else read_hold
    def run():
        try:
            with contextlib.closing(hold(path, wait_sec=acquire_wait_sec)) as conn:
                entered.set()
                if not release.wait(8):
                    raise AssertionError("consumer never released its database fixture")
                conn.execute("ROLLBACK")
        except BaseException as exc:
            errors.append(exc)
            entered.set()
    thread = threading.Thread(target=run)
    thread.start()
    assert entered.wait(3 + acquire_wait_sec) and not errors  # the lock may first wait out a reader
    try:
        yield lambda: (release.set(), thread.join(3))
    finally:
        release.set()
        thread.join(3)
        assert not thread.is_alive() and not errors


@pytest.mark.parametrize(("control", "phase"), [("open", "reserve"), ("budget", "dispatch"), ("pause", "reserve")])
def test_contention_retries_same_attempt_against_replaced_authority(root, monkeypatch, phase, control):
    publish(root, generation="old")
    original = ua._check_dispatch_fences
    injected, sends, ids, waits = [], [], [], []
    stage = ["reserve"]
    probes = 0

    def check(scope, drive):
        nonlocal probes
        probes += 1
        if stage[0] == phase and probes > 1 and not injected:
            injected.append(True)
            raise store.StoreBusy("fixture", reason="contention")
        return original(scope, drive)

    def resume(_seconds):
        # Another money writer and Pause publisher can proceed while we wait.
        with ua._locked(root, timeout_sec=0) as view:
            rows = view.attempts()
            ids.extend(row["attempt_id"] for row in rows)
            assert all(row["state"] == "reserved" for row in rows)
        with owner_pause.launch_lock(root, "root", wait=False):
            pass
        waits.append(True)
        publish(root, fences=[{"root_task_id": "root", "status": "active", "fence_id": "budget"}]
                if control == "budget" else ())
        if control == "pause":
            owner_pause.install_fence(root, "root", request_id="pause-during-publication")

    def prepare(held):
        ids.append(held.attempt_id)
        stage[0] = "dispatch"

    monkeypatch.setattr(ua, "_check_dispatch_fences", check)
    monkeypatch.setattr(queue_observation, "_sleep", resume)
    with ua.physical_attempt_limit(1):
        if control == "open":
            assert ua.execute_physical_attempt(request(root), lambda: sends.append(True) or "answer",
                       before_dispatch=prepare, extractor=lambda _r: ({}, 0.1, True)) == "answer"
            assert ua._PHYSICAL_LIMIT.get().used == 1
        else:
            with pytest.raises(Exception, match="owner_pause|paused pending explicit resume"):
                ua.execute_physical_attempt(request(root), lambda: sends.append(True), before_dispatch=prepare)
    assert len(injected) == len(waits) == 1
    assert sends == ([True] if control == "open" else [])
    assert len(set(ids)) <= 1
    rows = ua.read_usage_records(root, final_only=True)
    assert len(rows) <= 1


@pytest.mark.parametrize("control", ["deadline", "cancelled"])
def test_real_control_poll_does_not_wait_for_legacy_sql_latch(root, monkeypatch, control):
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted

    waits = []
    with task_model_wait_scope(task={"id": "root"}, drive_root=root, event_queue=None,
                               worker_slot_held=False) as owner:
        with database_reader(root, exclusive=True):
            def stop(_seconds):
                waits.append(True)
                if control == "deadline":
                    owner.task["deadline_at"] = (datetime.datetime.now(datetime.timezone.utc)
                                                  - datetime.timedelta(seconds=1)).isoformat()
                else:
                    (root / "state/cancel_intents.json").write_text(json.dumps({"schema_version": 1, "intents": {
                        "root": {"task_id": "root", "request_id": "ci-test", "state": "requested"}}}), encoding="utf-8")
            monkeypatch.setattr(queue_observation, "_sleep", stop)
            with pytest.raises(PhysicalDispatchInterrupted) as error:
                ua.execute_physical_attempt(request(root), lambda: pytest.fail("provider sent"))
            assert error.value.control_reason == control
    assert waits == [True]


def test_dispatch_commit_busy_rolls_back_before_waiting_on_root_lock(root, monkeypatch):
    # A held reader makes only a rollback-journal COMMIT busy (a WAL COMMIT waits for no reader):
    # the subject is that journal's, which every install WAL is not proven safe on keeps.
    use_journal(monkeypatch, "PERSIST")
    original_commit = ua.usage_store.Txn.commit
    held = contextlib.ExitStack()
    waits, sends = [], []
    release = [None]

    def commit(txn, **kwargs):
        if kwargs.get("wait_sec") == 0 and release[0] is None:
            release[0] = held.enter_context(database_reader(root, money=True))
        return original_commit(txn, **kwargs)

    def wait(_seconds):
        with owner_pause.launch_lock(root, "root", wait=False):
            pass
        waits.append(True)
        release[0]()

    monkeypatch.setattr(ua.usage_store.Txn, "commit", commit)
    monkeypatch.setattr(queue_observation, "_sleep", wait)
    try:
        ua.execute_physical_attempt(request(root), lambda: sends.append(True) or "answer",
                                    extractor=lambda _r: ({}, 0.1, True))
    finally:
        held.close()
    assert waits == [True] and sends == [True]
    assert [row["state"] for row in ua.read_usage_records(root, final_only=True)] == ["settled"]


def test_an_interruption_after_the_handoff_is_no_proof_that_nothing_was_sent(root, monkeypatch):
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted, physical_attempt_headroom
    from ouroboros.transport_custody import outcome_unknown_on_chain

    now, probes, waits, sends = [100.0], [], [], []
    events = queue.Queue()
    monkeypatch.setattr(_usage_wait, "time", SimpleNamespace(monotonic=lambda: now[0]))
    original_lock = owner_pause.launch_lock

    @contextlib.contextmanager
    def launch_lock(*args, **kwargs):
        capture = ua.last_physical_attempt_capture()
        if capture is not None and capture.state == "dispatched":
            probes.append(capture.attempt_id)
            if len(probes) == 1:
                raise owner_pause.LaunchBusy("contention")
        with original_lock(*args, **kwargs):
            yield
            if len(probes) == 2:
                now[0] += 2  # a Windows reader delays release after the sender was admitted

    def sleep(seconds):
        assert not waits
        [row] = ua.read_usage_records(root)
        assert probes == [row["attempt_id"]] and row["state"] == "dispatched"
        waits.append(seconds)
        now[0] += 3600.0  # a chat turn's submission waits out a long contention

    def send():
        assert owner_pause.model_handed_off(probes[0])
        sends.append(True)
        raise PhysicalDispatchInterrupted("cancelled")

    monkeypatch.setattr(owner_pause, "launch_lock", launch_lock)
    monkeypatch.setattr(queue_observation, "_sleep", sleep)
    with task_model_wait_scope(task={"id": "root", "_is_direct_chat": True}, drive_root=root,
                               event_queue=events, worker_slot_held=False), ua.physical_attempt_limit(1):
        with pytest.raises(PhysicalDispatchInterrupted) as error:
            ua.execute_physical_attempt(request(root), send)
        assert physical_attempt_headroom() == 0

    [row] = ua.read_usage_records(root)
    capture = error.value.physical_attempt_capture
    assert error.value.control_reason == "cancelled"
    assert capture.attempt_id == row["attempt_id"]
    assert capture.state == row["state"] == "unresolved"
    assert outcome_unknown_on_chain(error.value)
    assert probes == [row["attempt_id"]] * 2
    assert [e["data"]["elapsed_sec"] for e in events.queue if e["data"].get("phase") == "ended"] == [3600.0]
    assert waits == [_usage_wait.ACQUISITION_SLICE_SEC]
    assert sends == [True]
    projection = ua.usage_breakdown(root)
    assert projection["physical_calls"] == 1
    assert projection["accounted_usd"] == 0.01


@pytest.mark.parametrize("error", [store.StoreBusy("resource", reason="uninspectable"),
                                   store.StoreLost("lost"), PermissionError("denied")])
def test_noncontention_never_enters_presend_retry(root, monkeypatch, error):
    monkeypatch.setattr(queue_observation, "_sleep", lambda _: pytest.fail("retry on permanent failure"))
    def fail():
        raise error
    with pytest.raises(type(error)) as caught:
        _usage_wait.retry_presend(fail, check=False)
    assert caught.value is error


def test_one_retry_clock_pairs_each_resource_and_defers_only_the_last_end(root, monkeypatch):
    from ouroboros import delegate_custody, delegate_resume
    from ouroboros.usage_ledger import UsageLockUnavailable

    events, now = queue.Queue(), [0]
    money = UsageLockUnavailable(str(root), reason="contention")
    money.rollback_confirmed = True
    busy = store.StoreBusy(str(root), reason="contention")
    with delegate_custody.actor_decision_lock(root, "root"):
        with pytest.raises(owner_pause.LaunchBusy) as actor:
            with delegate_resume._admit_start(root, "root", "id", wait=False):
                pytest.fail("actor lock ignored")
    launch = owner_pause.LaunchBusy("contention")
    errors = iter([launch, launch, busy, money, actor.value, launch, None])

    def attempt():
        if now[0] == 0:
            now[0] += 5  # preparation before the first contention is not a lock wait
        if error := next(errors):
            raise error
        return "admitted"

    def tick(_):
        now[0] += 1

    monkeypatch.setattr(_usage_wait, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(queue_observation, "_sleep", tick)
    generation = _usage_wait.presend_wait_generation()
    with task_model_wait_scope(task={"id": "root"}, drive_root=root, event_queue=events, worker_slot_held=False):
        with contextlib.ExitStack() as boundary:
            assert _usage_wait.retry_presend(attempt, defer_wait_close=boundary) == "admitted"
            assert events.qsize() == 9
            now[0] += 50  # time spent on the admitted effect is excluded
    assert _usage_wait.presend_wait_generation() == generation + 1
    rows = [event["data"] for event in events.queue]
    assert len(rows) == 10 and len({row["episode_id"] for row in rows}) == 5
    assert str(root) not in json.dumps(rows)
    kinds = ["launch_lock_wait", "control_store_wait", "usage_lock_wait", "actor_decision_wait", "launch_lock_wait"]
    for i, kind in enumerate(kinds):
        start, end = rows[2 * i:2 * i + 2]
        assert start["checkpoint_kind"] == end["checkpoint_kind"] == kind
        assert start["episode_id"] == end["episode_id"]
        assert (start["phase"], end["phase"], end["elapsed_sec"]) == ("entered", "ended", 2 if i == 0 else 1)


def test_changing_lock_does_not_extend_an_unowned_deadline(monkeypatch):
    now = 0
    monkeypatch.setattr(_usage_wait, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(_usage_wait, "USAGE_LOCK_TIMEOUT_SEC", 3)
    wait = _usage_wait._PresendWait(check=False)
    wait.delay(owner_pause.LaunchBusy("contention"))
    now = 2
    wait.delay(store.StoreBusy("busy", reason="contention"))
    now = 3
    with pytest.raises(owner_pause.LaunchBusy):
        wait.delay(owner_pause.LaunchBusy("contention"))


@pytest.mark.parametrize("control", ["deadline", "cancelled", "absolute_ceiling"])
def test_model_control_contention_is_visible_and_controlled_on_a_real_budget(root, monkeypatch, control):
    """Another worker keeps this owner's lock for the whole wait: the row, Stop and every clock are read without it."""
    from ouroboros import cancel_intents, model_wait
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted

    events, slices, armed = queue.Queue(), [], []
    held, release, overdue = threading.Event(), threading.Event(), threading.Event()

    def rows():
        return [(e["data"]["checkpoint_kind"], e["data"]["phase"]) for e in events.queue]

    with task_model_wait_scope(task={"id": "root", "execution_timeout_sec": 3600}, drive_root=root,
                               event_queue=events, worker_slot_held=False) as owner:
        # Started two hours ago, all of it one open quota wait: nothing of the one-hour budget is spent.
        owner.started_monotonic -= 7200
        owner.quota_enter("quota", "", now=owner.started_monotonic)

        def hold():
            with owner.lock:
                held.set()
                if not release.wait(20):
                    overdue.set()  # a reader that needs this lock fails below instead of hanging

        def tick(seconds):
            assert not overdue.is_set() and rows() == [("model_control_wait", "entered")]
            slices.append(seconds)
            assert len(slices) <= 2
            if len(slices) == 2:  # the control arrives late, while the lock is still held
                if control == "deadline":
                    owner.task["deadline_at"] = "2000-01-01T00:00:00+00:00"
                elif control == "cancelled":
                    cancel_intents.request_cancel(root, "root", reason="owner stop", source="http_single")
                else:
                    owner.started_monotonic -= 7200

        monkeypatch.setattr(queue_observation, "_sleep", tick)
        holder = threading.Thread(target=hold, daemon=True)
        holder.start()
        token = owner_pause._ADMITTED.set((None, None))
        try:
            assert held.wait(10)
            with (model_wait.execution_deadline_scope(model_wait.monotonic_now() + 600),
                  pytest.raises(PhysicalDispatchInterrupted) as interrupted):
                owner_pause.admitted_again(before_admission=lambda: None, before_arm=lambda: armed.append(True))
            assert interrupted.value.control_reason == control
            assert holder.is_alive() and not overdue.is_set() and not armed
            assert slices == [_usage_wait.ACQUISITION_SLICE_SEC] * 2
            assert rows() == [("model_control_wait", "entered"), ("model_control_wait", "ended")]
            assert len({e["data"]["episode_id"] for e in events.queue}) == 1
        finally:
            owner_pause._ADMITTED.reset(token)
            release.set()
            holder.join(10)
        assert not holder.is_alive()


def test_storebusy_from_the_provider_body_is_never_a_presend_retry(root):
    sends = []
    def send():
        sends.append(True)
        raise store.StoreBusy("an error after sender entry", reason="contention")
    with pytest.raises(store.StoreBusy):
        ua.execute_physical_attempt(request(root), send)
    assert sends == [True]
    assert ua.read_usage_records(root, final_only=True)[0]["state"] == "unresolved"


def test_unconfirmed_rollback_is_not_retried(root, monkeypatch):
    from ouroboros.usage_ledger import UsageLockUnavailable
    error = UsageLockUnavailable("commit outcome unavailable", reason="contention")
    error.rollback_confirmed = False
    monkeypatch.setattr(queue_observation, "_sleep", lambda _: pytest.fail("unconfirmed rollback retried"))
    with pytest.raises(UsageLockUnavailable):
        _usage_wait.retry_presend(lambda: (_ for _ in ()).throw(error), check=False)


@pytest.mark.parametrize("strict", [False, True])
def test_real_review_controller_preserves_busy_probe_without_cancelling_paid_work(root, monkeypatch, strict):
    from types import SimpleNamespace
    from ouroboros import task_results
    from ouroboros.model_wait import TaskModelWait
    from ouroboros.review_operation import ReviewOperation

    parent = TaskModelWait(task={"id": "root"}, drive_root=root, event_queue=None, worker_slot_held=False)
    operation = ReviewOperation(parent=parent, request=SimpleNamespace(
        surface="multi_model_review", retry_key="same"), result_root=root, task_id="root")
    original, reads = task_results.load_task_result, []
    failed = [True]
    def load(*args, **kwargs):
        reads.append(True)
        if failed[0] and len(reads) == 1:
            raise store.StoreBusy("current fact contended", reason="contention")
        return original(*args, **kwargs)
    monkeypatch.setattr(task_results, "load_task_result", load)
    before = operation._checked_at
    if strict:
        with pytest.raises(store.StoreBusy):
            operation.wait.control_reason(strict_current=True)
    else:
        assert operation.wait.control_reason() is None
        assert operation.control_state == "unknown"
    assert operation._checked_at == before and not operation._control
    failed[0] = False
    assert operation.wait.control_reason(strict_current=True) is None
    assert operation.control_state == "" and operation._checked_at > before


def test_q_signature_probe_keeps_unknown_without_waiting_for_the_database(root):
    from supervisor.task_ownership import TaskOwnershipRead
    from supervisor import queue
    reads = TaskOwnershipRead(root)
    reads.load("root")
    with database_reader(root, exclusive=True):
        with queue._queue_lock:
            assert reads.unchanged(["root"]) is False
    assert reads.unchanged(["root"]) is True


def test_resume_fence_uses_existing_hold_outside_the_root_lock(root, monkeypatch):
    from types import SimpleNamespace
    from ouroboros import budget_pause

    fence, _ = owner_pause.install_fence(root, "root", request_id="pause-before-resume")
    ctx = SimpleNamespace(task_id="root", drive_root=root, budget_drive_root=root, task_metadata={})
    usage, held = {}, []
    # Only diagnostic publication is stubbed; the real hold, controls and fence mutation run.
    monkeypatch.setattr(budget_pause, "_publish_hold", lambda *_a, **_k: None)
    with database_reader(root, exclusive=True) as release:
        def resume(_seconds):
            with owner_pause.launch_lock(root, "root", wait=False):
                held.append(True)
            release()
        monkeypatch.setattr(budget_pause.time, "sleep", resume)
        budget_pause._reopen_owner_fence(ctx, usage, fence_id=fence["fence_id"], grant_id="same-grant")
    assert held == [True] and "budget_pause_hold" not in usage
    current = owner_pause.read_fence(root, "root")
    assert current["fence_id"] == fence["fence_id"] and current["state"] == owner_pause.FENCE_RELEASED


def test_owner_pause_install_waits_before_acknowledgement_with_one_request_id(root, monkeypatch):
    waits = []
    with database_reader(root, exclusive=True) as release:
        def available(_seconds):
            with owner_pause.launch_lock(root, "root", wait=False):
                waits.append(True)
            release()
        monkeypatch.setattr(owner_pause.time, "sleep", available)
        fence, created = owner_pause.install_fence(root, "root", request_id="one-owner-action")
    assert waits == [True] and created
    repeated, created = owner_pause.install_fence(root, "root", request_id="one-owner-action")
    assert repeated["fence_id"] == fence["fence_id"] and not created
    assert owner_pause.read_fence(root, "root")["requests"] == {
        "one-owner-action": {"fence_id": fence["fence_id"], "generation": fence["generation"]}}


def test_pause_install_does_not_retry_an_unconfirmed_write(root, monkeypatch):
    from ouroboros import task_store
    error = store.StoreBusy("unknown write outcome", reason="contention")
    error.rollback_confirmed = False
    def unavailable(*_a, **_k):
        raise error
    monkeypatch.setattr(task_store, "patch_document", unavailable)
    monkeypatch.setattr(owner_pause.time, "sleep", lambda _: pytest.fail("uncertain Pause write replayed"))
    with pytest.raises(store.StoreBusy):
        owner_pause.install_fence(root, "root", request_id="uncertain")
    assert owner_pause.read_fence(root, "root") == {}
    with owner_pause.launch_lock(root, "root", wait=False):
        pass


@pytest.mark.parametrize(("bound", "strict"), [("calendar", False), ("logical", True), ("ceiling", False)])
def test_known_stop_keeps_priority_over_expired_clocks(root, monkeypatch, strict, bound):
    from ouroboros import config, model_wait

    (root / "state/cancel_intents.json").write_text(json.dumps({"schema_version": 1, "intents": {
        "root": {"task_id": "root", "request_id": "stop-before-clock", "state": "requested"}}}), encoding="utf-8")
    with task_model_wait_scope(task={"id": "root"}, drive_root=root, event_queue=None,
                               worker_slot_held=False) as owner:
        if bound == "calendar":
            owner.task["deadline_at"] = "2000-01-01T00:00:00+00:00"
        elif bound == "ceiling":
            monkeypatch.setattr(config, "resolve_task_execution_timeout_sec", lambda _task: 0.0)
        with model_wait.execution_deadline_scope(0.0) if bound == "logical" else contextlib.nullcontext():
            assert owner.control_reason(strict_current=strict) == "cancelled"


@pytest.mark.parametrize("strict", [False, True])
def test_graceful_stop_keeps_deadline_and_does_not_become_immediate_cancel(root, strict):
    from ouroboros.cancel_intents import STOP_POLICY_FINALIZE

    (root / "state/cancel_intents.json").write_text(json.dumps({"schema_version": 1, "intents": {
        "root": {"task_id": "root", "request_id": "graceful", "state": "requested",
                 "stop_policy": STOP_POLICY_FINALIZE}}}), encoding="utf-8")
    with task_model_wait_scope(task={"id": "root", "deadline_at": "2000-01-01T00:00:00+00:00"},
                               drive_root=root, event_queue=None, worker_slot_held=False) as owner:
        assert owner.control_reason(strict_current=strict) == "deadline"


@pytest.mark.parametrize("strict", [False, True])
def test_busy_legacy_cancel_read_cannot_hide_an_expired_deadline(root, strict):
    with task_model_wait_scope(task={"id": "root", "deadline_at": "2000-01-01T00:00:00+00:00"},
                               drive_root=root, event_queue=None, worker_slot_held=False) as owner:
        with database_reader(root, exclusive=True):
            assert owner.control_reason(strict_current=strict) == "deadline"


def test_current_cancel_gap_waits_only_for_unsent_work(root):
    with task_model_wait_scope(task={"id": "root"}, drive_root=root, event_queue=None,
                               worker_slot_held=False) as owner:
        with database_reader(root, exclusive=True):
            with pytest.raises(store.StoreBusy):
                owner.control_reason(strict_current=True)
            assert owner.control_reason() is None


def test_custom_control_callback_keeps_its_original_place_after_calendar(root, monkeypatch):
    from ouroboros import config

    calls = []
    def control():
        calls.append(True)
        return "custom_control"
    with task_model_wait_scope(task={"id": "root", "deadline_at": "2000-01-01T00:00:00+00:00"},
                               drive_root=root, event_queue=None, worker_slot_held=False,
                               owner_control=control) as owner:
        assert owner.control_reason(strict_current=True) == "deadline" and not calls
        owner.task.pop("deadline_at")
        monkeypatch.setattr(config, "resolve_task_execution_timeout_sec", lambda _task: 0.0)
        assert owner.control_reason(strict_current=True) == "custom_control" and calls == [True]
