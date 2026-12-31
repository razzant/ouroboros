"""The installation's ownership set and its one bounded stop (ARCHITECTURE §9).

Both custody funnels write ``state/owned_processes.json``; the exit stop reads it (never a
walk), stamps before waiting, confirms through liveness and leaves the unconfirmed rest
stamped for the next start, which retries them before admission under the same bound.
"""
import inspect
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest



def _sleeper():
    from ouroboros.platform_layer import subprocess_new_group_kwargs

    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                            **subprocess_new_group_kwargs())


def _reap(*procs):
    for proc in procs:
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(timeout=10)
        except Exception:
            pass


def _by_id(root):
    from ouroboros import owned_shutdown

    return {entry["record_id"]: entry for entry in owned_shutdown.owned_records(root)}


def _docker_service(root):
    from ouroboros import workspace_executor as executor

    return executor._register_process(root, {
        "record_type": "service", "service_id": "task:svc", "task_id": "task", "name": "svc",
        "executor_type": "docker_exec", "executor_id": "docker", "container_name": "bench",
        "backend_pid": "4242", "host_pid": 0})


def _budget(monkeypatch, seconds):
    from ouroboros import owned_shutdown

    monkeypatch.setattr(owned_shutdown, "_stop_budget_sec", lambda: seconds)


def test_both_funnels_write_the_set(tmp_path):
    from ouroboros import owned_shutdown
    from ouroboros import workspace_executor as executor
    from ouroboros.process_custody import ledger_path, spawn_supervised

    data, drive = tmp_path / "data", tmp_path / "data" / "task_drives" / "t1"
    drive.mkdir(parents=True)
    foreground = _sleeper()
    service = None
    try:
        path = executor._register_process(drive, {"record_type": "foreground", "executor_type": "local",
                                                  "executor_id": "host", "host_pid": foreground.pid})
        service = spawn_supervised([sys.executable, "-c", "import time; time.sleep(60)"], drive_root=drive,
                                   purpose="service:demo", scope="task", owner_task_id="t1",
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
        docker = _docker_service(data)
        records = _by_id(data)
        assert owned_shutdown.owned_processes_path(data).is_file()
        assert not (drive / "state" / owned_shutdown.OWNED_PROCESSES_FILENAME).exists()
        local = records[path.stem]
        assert (local["kind"], local["host_pid"], local["record_path"]) == ("foreground", foreground.pid, str(path))
        assert local["drive_root"] == str(drive.resolve()) and local["stop_requested_at"] is None
        supervised = records[f"pid-{service.pid}"]
        assert (supervised["kind"], supervised["scope"], supervised["owner_task"]) == ("supervised", "task", "t1")
        assert supervised["record_path"] == str(ledger_path(drive.resolve())) and supervised["birth"]
        backend = records[docker.stem]
        assert (backend["kind"], backend["host_pid"]) == ("service", 0)
        assert (backend["container_name"], backend["backend_pid"]) == ("bench", "4242")
        # Ledger rows are still written exactly as before: the set is an addition.
        rows = [json.loads(line) for line in ledger_path(drive).read_text(encoding="utf-8").splitlines()]
        assert [row["pid"] for row in rows] == [service.pid]
        executor._forget_process(path)
        assert path.stem not in _by_id(data) and not path.exists()
    finally:
        _reap(foreground, *([service] if service else []))


def test_a_record_under_a_task_drive_is_stopped_at_exit(tmp_path, monkeypatch):
    from ouroboros import owned_shutdown
    from ouroboros import workspace_executor as executor
    from ouroboros.process_custody import spawn_supervised

    _budget(monkeypatch, 5.0)
    data, drive = tmp_path / "data", tmp_path / "data" / "task_drives" / "t1"
    drive.mkdir(parents=True)
    foreground = _sleeper()
    service = spawn_supervised([sys.executable, "-c", "import time; time.sleep(60)"], drive_root=drive,
                               purpose="service:demo", scope="session", owner_task_id="t1",
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    try:
        executor._register_process(drive, {"record_type": "foreground", "executor_type": "local",
                                           "executor_id": "host", "host_pid": foreground.pid})
        monkeypatch.setattr(os, "walk", lambda *_a, **_k: pytest.fail("the exit never walks data/state"))
        outcome = owned_shutdown.stop_owned_work(data)
        assert outcome["state"] == "completed" and outcome["targets"] == outcome["confirmed"] == 2
        for proc in (foreground, service):
            proc.wait(timeout=10)
        assert _by_id(data) == {}
        assert not list((drive / "state" / "workspace_executor_processes").glob("*.json"))
    finally:
        _reap(foreground, service)


def test_machinery_daemons_and_companions_are_left_to_their_owners(tmp_path, monkeypatch):
    from ouroboros import owned_shutdown
    from ouroboros.process_custody import record_process

    _budget(monkeypatch, 2.0)
    data = tmp_path / "data"
    procs = [_sleeper() for _ in range(3)]
    try:
        for proc, purpose, scope in zip(procs, ("worker:0", "claudexor_daemon", "companion:skill:bot"),
                                        ("session", "daemon", "daemon")):
            record_process(data, pid=proc.pid, cmd="fixture", purpose=purpose, scope=scope)
        outcome = owned_shutdown.stop_owned_work(data)
        assert outcome["targets"] == 0
        assert all(proc.poll() is None for proc in procs)
        kinds = sorted(entry["kind"] for entry in _by_id(data).values())
        assert kinds == ["companion", "supervised", "supervised"]
        assert all(entry["stop_requested_at"] is None for entry in _by_id(data).values())
    finally:
        _reap(*procs)


def test_two_concurrent_stop_callers_run_one_operation(tmp_path, monkeypatch):
    from ouroboros import owned_shutdown

    runs, entered, release = [], threading.Event(), threading.Event()

    def run(root, deadline):
        runs.append(root)
        entered.set()
        release.wait(10)
        return {"state": "completed", "targets": 0, "confirmed": 0, "unconfirmed": [], "elapsed_sec": 0.0}

    monkeypatch.setattr(owned_shutdown, "_run_stop", run)
    results = []
    first = threading.Thread(target=lambda: results.append(owned_shutdown.stop_owned_work(tmp_path)))
    first.start()
    assert entered.wait(10)
    second = threading.Thread(target=lambda: results.append(owned_shutdown.stop_owned_work(tmp_path)))
    second.start()
    time.sleep(0.2)
    assert second.is_alive(), "the second caller joins the running stop instead of returning or starting one"
    release.set()
    first.join(10)
    second.join(10)
    assert len(runs) == 1 and len(results) == 2 and results[0] == results[1]
    assert owned_shutdown.stop_owned_work(tmp_path) == results[0] and len(runs) == 1


def test_a_joiner_waits_only_until_the_shared_deadline(tmp_path, monkeypatch):
    from ouroboros import owned_shutdown

    _budget(monkeypatch, 0.3)
    release = threading.Event()
    monkeypatch.setattr(owned_shutdown, "_run_stop", lambda root, deadline: release.wait(10) and {})
    starter = threading.Thread(target=lambda: owned_shutdown.stop_owned_work(tmp_path))
    starter.start()
    time.sleep(0.05)
    began = time.monotonic()
    assert owned_shutdown.stop_owned_work(tmp_path) == {"state": "in_progress", "joined": True}
    assert time.monotonic() - began < 2.0
    release.set()
    starter.join(10)


def test_an_unconfirmable_stop_stays_stamped_and_returns_at_the_deadline(tmp_path, monkeypatch):
    from ouroboros import owned_shutdown
    from ouroboros import workspace_executor as executor

    _budget(monkeypatch, 0.5)
    data = tmp_path / "data"
    path = _docker_service(data)
    calls, answer = [], threading.Event()

    def stuck_backend(record, *, wait=True):
        calls.append(record["backend_pid"])
        answer.wait(10)  # a Docker CLI that does not answer inside the grace
        return False

    monkeypatch.setattr(executor, "_kill_docker_record", stuck_backend)
    began = time.monotonic()
    try:
        outcome = owned_shutdown.stop_owned_work(data)
        assert time.monotonic() - began < 2.0
    finally:
        answer.set()
    assert outcome["state"] == "unconfirmed" and outcome["unconfirmed"] == [path.stem]
    entry = _by_id(data)[path.stem]
    assert entry["stop_requested_at"] and entry["unconfirmed_since"] and calls == ["4242"]
    assert path.exists()
    rows = (data / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(rows[-1])["type"] == "owned_stop_unconfirmed"


def test_targets_are_stamped_before_any_wait(tmp_path, monkeypatch):
    """A launcher kill inside the stop still leaves the pending stop recorded."""
    from ouroboros import owned_shutdown
    from ouroboros import workspace_executor as executor

    _budget(monkeypatch, 2.0)
    data = tmp_path / "data"
    path = _docker_service(data)
    seen = []

    def observe(record, *, wait=True):
        seen.append(_by_id(data)[path.stem]["stop_requested_at"])
        return False

    monkeypatch.setattr(executor, "_kill_docker_record", observe)
    owned_shutdown.stop_owned_work(data)
    assert seen and seen[0]


@pytest.mark.parametrize("backend_confirms", [True, False])
def test_the_next_start_finishes_a_stamped_stop(tmp_path, monkeypatch, backend_confirms):
    """Both directions: a confirmed stop leaves the set; a still-live one stays recorded and counted."""
    from ouroboros import owned_shutdown
    from ouroboros import workspace_executor as executor

    data = tmp_path / "data"
    path = _docker_service(data)
    assert owned_shutdown.import_inherited_records(data) == 1
    monkeypatch.setattr(executor, "_kill_docker_record", lambda record, *, wait=True: False)
    _budget(monkeypatch, 0.3)
    owned_shutdown.stop_owned_work(data)  # the previous generation could not confirm it
    stamped = _by_id(data)[path.stem]
    assert stamped["unconfirmed_since"]

    _budget(monkeypatch, 1.0)
    attempts = []
    monkeypatch.setattr(executor, "_kill_docker_record",
                        lambda record, *, wait=True: attempts.append(record["id"]) or backend_confirms)
    began = time.monotonic()
    counts = owned_shutdown.finish_unconfirmed_stops(data)
    assert time.monotonic() - began < 3.0 and attempts == [path.stem]
    assert "imported" not in counts and counts["retried"] == 1
    if backend_confirms:
        assert counts["confirmed"] == 1 and counts["unconfirmed"] == 0
        assert path.stem not in _by_id(data) and not path.exists()
    else:
        assert counts["confirmed"] == 0 and counts["unconfirmed"] == 1
        kept = _by_id(data)[path.stem]
        assert kept["unconfirmed_since"] == stamped["unconfirmed_since"] and path.exists()
    row = json.loads((data / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert row["type"] == "owned_stops_finished" and row["retried"] == 1


def test_the_inherited_import_is_running_only_while_its_thread_walks(tmp_path, monkeypatch):
    """What a folder retirer asks before it trusts the set to name an older release's processes: true from the
    start's ``start_inherited_import`` until its thread ends, false before, after, and when the mark already
    stands (no thread is started then)."""
    from ouroboros import owned_shutdown

    data = tmp_path / "data"
    walking, release, real = threading.Event(), threading.Event(), owned_shutdown.import_inherited_records

    def held(root):
        walking.set()
        assert release.wait(30), "the import was never let go"
        return real(root)

    monkeypatch.setattr(owned_shutdown, "import_inherited_records", held)
    assert not owned_shutdown.inherited_import_running()
    thread = owned_shutdown.start_inherited_import(data)
    try:
        assert walking.wait(30) and owned_shutdown.inherited_import_running()
    finally:
        release.set()
        thread.join(30)
    assert not thread.is_alive() and not owned_shutdown.inherited_import_running()
    assert owned_shutdown.start_inherited_import(data) is None and not owned_shutdown.inherited_import_running()


def test_a_crash_mid_stop_is_finished_at_the_next_start(tmp_path, monkeypatch):
    """Killed after the stamp, before any unconfirmed_since: the next start still owns the stop."""
    from ouroboros import owned_shutdown
    from ouroboros import workspace_executor as executor

    _budget(monkeypatch, 5.0)
    data = tmp_path / "data"
    proc = _sleeper()
    try:
        path = executor._register_process(data, {"record_type": "foreground", "executor_type": "local",
                                                  "executor_id": "host", "host_pid": proc.pid})
        assert owned_shutdown.import_inherited_records(data) == 1
        owned_shutdown._stamp(data, "stop_requested_at", owned_shutdown._is_stop_target)
        assert _by_id(data)[path.stem]["unconfirmed_since"] is None and proc.poll() is None
        counts = owned_shutdown.finish_unconfirmed_stops(data)
        assert counts["retried"] == counts["confirmed"] == 1
        proc.wait(timeout=10)
        assert _by_id(data) == {} and not path.exists()
    finally:
        _reap(proc)



def test_a_target_recorded_after_the_stop_began_is_finished_by_the_next_start(tmp_path, monkeypatch):
    """The owner-Restart door stops before the server exits: a process recorded in that window is born
    pending (stamped), never silently missed; a late non-target is never stamped."""
    from ouroboros import owned_shutdown
    from ouroboros import workspace_executor as executor
    from ouroboros.process_custody import record_process

    _budget(monkeypatch, 5.0)
    data = tmp_path / "data"
    assert owned_shutdown.stop_owned_work(data)["targets"] == 0  # this generation's stop is over
    late, machinery = _sleeper(), _sleeper()
    try:
        path = executor._register_process(data, {"record_type": "foreground", "executor_type": "local",
                                                  "executor_id": "host", "host_pid": late.pid})
        record_process(data, pid=machinery.pid, cmd="fixture", purpose="worker:0", scope="session")
        records = _by_id(data)
        assert records[path.stem]["stop_requested_at"]
        assert records[f"pid-{machinery.pid}"]["stop_requested_at"] is None
        assert owned_shutdown.stop_owned_work(data)["targets"] == 0  # joined: no second stop starts
        assert late.poll() is None
        counts = owned_shutdown.finish_unconfirmed_stops(data)  # the next start
        assert counts["retried"] == counts["confirmed"] == 1
        late.wait(timeout=10)
        assert machinery.poll() is None and path.stem not in _by_id(data)
    finally:
        _reap(late, machinery)

@pytest.mark.parametrize("measurable", [True, False])
def test_a_live_process_under_an_unproven_identity_is_never_signalled(tmp_path, monkeypatch, measurable):
    from ouroboros import owned_shutdown
    from ouroboros import workspace_executor as executor
    from ouroboros.process_identity import process_kernel_birth

    _budget(monkeypatch, 0.5)
    data = tmp_path / "data"
    proc = _sleeper()
    try:
        path = executor._register_process(data, {"record_type": "foreground", "executor_type": "local",
                                                  "executor_id": "host", "host_pid": proc.pid})
        record = json.loads(path.read_text(encoding="utf-8"))
        assert record["fingerprint"] == {"start_time_boot": process_kernel_birth(proc.pid)}
        assert record["host_command_sha256"], "an older release without one signals whoever bears the PID"
        record["fingerprint"] = {"start_time_boot": process_kernel_birth(os.getpid())}  # the number names another process
        if not measurable:  # an older release wrote the hash of a command line, or nothing
            del record["fingerprint"]
            record["host_command_sha256"] = "0" * 64
        path.write_text(json.dumps(record), encoding="utf-8")
        monkeypatch.setattr(executor, "_kill_host_pid", lambda *_a, **_kw: pytest.fail("unproven identity signalled"))
        outcome = owned_shutdown.stop_owned_work(data)
        assert proc.poll() is None
        if measurable:
            assert outcome["state"] == "completed" and not path.exists()
            event = json.loads((data / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()[0])
            assert event["outcome"] == "not_ours" and event["record_id"] == path.stem
            assert event["recorded"] == record["fingerprint"] and event["mismatches"] == ["start_time"]
        else:
            assert outcome["unconfirmed"] == [path.stem] and path.exists()
    finally:
        _reap(proc)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows starts another process instead of an exec")
def test_a_recorded_command_that_became_another_program_is_still_ended(tmp_path, monkeypatch):
    """An ``exec`` changes the command line and never the birth. Known by its text, our own command was a stranger by
    then: the exit forgot it and left it running."""
    from ouroboros import owned_shutdown
    from ouroboros import workspace_executor as executor
    from ouroboros.platform_layer import process_command, subprocess_new_group_kwargs

    _budget(monkeypatch, 5)
    data, go = tmp_path / "data", tmp_path / "go"
    proc = subprocess.Popen(["/bin/sh", "-c", 'while [ ! -e "$1" ]; do sleep 0.05; done; exec sleep 60', "sh", str(go)],
                            stdin=subprocess.DEVNULL, **subprocess_new_group_kwargs())
    try:
        path = executor._register_process(data, {"record_type": "foreground", "executor_type": "local",
                                                  "executor_id": "host", "host_pid": proc.pid})
        go.touch()
        deadline = time.monotonic() + 20
        while "sleep 60" != process_command(proc.pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert process_command(proc.pid) == "sleep 60"
        outcome = owned_shutdown.stop_owned_work(data)
        assert outcome["state"] == "completed" and not path.exists()
        assert proc.wait(timeout=10) < 0, "ended by the exit's signal"
    finally:
        _reap(proc)


def test_a_ledgered_process_whose_identity_cannot_be_measured_is_never_signalled(tmp_path, monkeypatch):
    """Retention may keep a row whose start time is unmeasurable (a fresh Windows service); the stop's signal
    needs the explicit stop's measured identity, so such a row stays recorded and its pid is never signalled.
    The measured case is stopped (test_a_record_under_a_task_drive_is_stopped_at_exit)."""
    from ouroboros import owned_shutdown
    from ouroboros import platform_layer
    from ouroboros.process_custody import record_process

    _budget(monkeypatch, 0.5)
    data = tmp_path / "data"
    proc = _sleeper()
    try:
        record_process(data, pid=proc.pid, cmd="fixture", purpose="service:demo", scope="task",
                       owner_task_id="t1", reap_process_group=False)
        record_id = f"pid-{proc.pid}"

        def unmeasured(document):
            fingerprint = document["records"][record_id]["ledger_entry"]["fingerprint"]
            fingerprint.pop("start_time_boot", None)
            fingerprint["start_time"] = ""
            return True

        assert owned_shutdown._update(owned_shutdown.installation_root(data), unmeasured)
        signals = []  # the stop runs on its own threads: record calls, never raise inside them
        for name in ("kill_pid_tree", "kill_process_group_id"):
            monkeypatch.setattr(platform_layer, name, lambda *a, _name=name, **_k: signals.append((_name, a)))
        outcome = owned_shutdown.stop_owned_work(data)
        assert signals == [] and outcome["unconfirmed"] == [record_id] and proc.poll() is None
        assert _by_id(data)[record_id]["unconfirmed_since"]
    finally:
        _reap(proc)


def test_the_shutdown_entry_records_every_pending_stop_before_any_wait(tmp_path, monkeypatch):
    """A door stamps at entry; if the launcher kills the server before the stop itself runs, the
    next start still finds the stop requested and finishes it."""
    from ouroboros import owned_shutdown
    from ouroboros import workspace_executor as executor

    _budget(monkeypatch, 5.0)
    data = tmp_path / "data"
    proc = _sleeper()
    try:
        path = executor._register_process(data, {"record_type": "foreground", "executor_type": "local",
                                                  "executor_id": "host", "host_pid": proc.pid})
        owned_shutdown.begin_owned_stop(data)
        assert _by_id(data)[path.stem]["stop_requested_at"]
        # The launcher's kill: this generation's stop never ran; the next start is a new process.
        monkeypatch.setattr(owned_shutdown, "_GENERATION_STOP", owned_shutdown._Stop())
        counts = owned_shutdown.finish_unconfirmed_stops(data)
        assert counts["retried"] == counts["confirmed"] == 1
        proc.wait(timeout=10)
        assert path.stem not in _by_id(data)
    finally:
        _reap(proc)


def test_the_grace_starts_at_the_first_door_and_no_lock_is_awaited_after_it(tmp_path, monkeypatch):
    """The stop's deadline is the one the first door started; past it the stop takes no fresh lock wait
    (including the unconfirmed-event append) and leaves the target stamped."""
    from ouroboros import owned_shutdown, platform_layer
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.process_custody import ledger_path
    from ouroboros.utils import jsonl_append_lock_path
    from ouroboros import workspace_executor as executor

    _budget(monkeypatch, 1.0)
    data = tmp_path / "data"
    proc = _sleeper()
    lock_path = jsonl_append_lock_path(ledger_path(data))
    log_lock_path = jsonl_append_lock_path(data / "logs" / "supervisor.jsonl")
    held = []
    try:
        path = executor._register_process(data, {"record_type": "foreground", "executor_type": "local",
                                                  "executor_id": "host", "host_pid": proc.pid})
        owned_shutdown.begin_owned_stop(data)  # the grace starts at this door
        first_deadline = owned_shutdown._GENERATION_STOP.deadline
        time.sleep(1.1)  # other owners used the whole grace before the stop runs
        assert first_deadline < time.monotonic()
        for held_path in (lock_path, log_lock_path):
            fd = acquire_exclusive_file_lock(held_path, timeout_sec=1.0)
            assert fd is not None
            held.append((held_path, fd))
        caller = threading.current_thread()
        attempts, deadlines, joins = [], [], []
        run_stop = owned_shutdown._run_stop
        join = threading.Thread.join

        def observe_lock(path, **kwargs):
            fd = acquire_exclusive_file_lock(path, **kwargs)
            if threading.current_thread() is caller:
                attempts.append((path, kwargs.get("timeout_sec", 4.0), fd))
            return fd

        def observe_stop(root, deadline):
            deadlines.append(deadline)
            return run_stop(root, deadline)

        def observe_join(thread, timeout=None):
            if threading.current_thread() is caller and thread.name.startswith("owned-stop-"):
                joins.append(timeout)
            return join(thread, timeout)

        monkeypatch.setattr(platform_layer, "acquire_exclusive_file_lock", observe_lock)
        monkeypatch.setattr(owned_shutdown, "_run_stop", observe_stop)
        monkeypatch.setattr(threading.Thread, "join", observe_join)
        outcome = owned_shutdown.stop_owned_work(data)
        assert outcome["state"] == "unconfirmed" and path.stem in outcome["unconfirmed"]
        assert _by_id(data)[path.stem]["stop_requested_at"]  # the next start retries it
        proc.wait(timeout=10)  # the real child is stopped even while custody stays unconfirmed
        assert deadlines == [first_deadline] and owned_shutdown._GENERATION_STOP.deadline == first_deadline
        assert joins and all(timeout == 0.0 for timeout in joins)
        # Observe the real primitive: disk I/O, logging and scheduling are not lock-wait budgets.
        # The caller stamps twice and appends one event; background cleanup is not joined past expiry.
        assert attempts == [(lock_path, 0.0, None), (lock_path, 0.0, None), (log_lock_path, 0.0, None)]
        rows = (data / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()
        assert json.loads(rows[-1])["type"] == "owned_stop_unconfirmed"
    finally:
        for held_path, fd in reversed(held):
            release_exclusive_file_lock(held_path, fd)
        _reap(proc)


def test_a_registration_under_a_held_custody_lock_is_never_lost(tmp_path, monkeypatch):
    """Another writer holds the custody lock while a launch registers: the entry lands as a lock-free
    pending file, every read sees it, the next update folds it in, and the exit stops the process."""
    from ouroboros import owned_shutdown
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.process_custody import ledger_path
    from ouroboros.utils import jsonl_append_lock_path
    from ouroboros import workspace_executor as executor

    _budget(monkeypatch, 5.0)
    monkeypatch.setattr(owned_shutdown, "_update", lambda root, change, *, timeout_sec=2.0, _real=owned_shutdown._update:
                        _real(root, change, timeout_sec=min(timeout_sec, 0.2)))
    data = tmp_path / "data"
    proc = _sleeper()
    lock_path = jsonl_append_lock_path(ledger_path(data))
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = acquire_exclusive_file_lock(lock_path, timeout_sec=1.0)
    try:
        assert fd is not None
        path = executor._register_process(data, {"record_type": "foreground", "executor_type": "local",
                                                  "executor_id": "host", "host_pid": proc.pid})
        pending = list((data / "state" / owned_shutdown.PENDING_DIRNAME).glob("*.json"))
        assert len(pending) == 1 and path.stem in _by_id(data)  # named while the lock is held
        release_exclusive_file_lock(lock_path, fd)
        fd = None
        outcome = owned_shutdown.stop_owned_work(data)
        assert outcome["state"] == "completed" and outcome["confirmed"] == 1
        proc.wait(timeout=10)
        assert path.stem not in _by_id(data)
        assert not list((data / "state" / owned_shutdown.PENDING_DIRNAME).glob("*.json"))  # folded, then forgotten
    finally:
        if fd is not None:
            release_exclusive_file_lock(lock_path, fd)
        _reap(proc)


def test_a_forget_of_a_pending_registration_does_not_resurrect_it(tmp_path):
    from ouroboros import owned_shutdown

    data = tmp_path / "data"
    entry = {"record_id": "gone", "kind": "foreground", "host_pid": 0, "birth": "b", "drive_root": str(data),
             "record_path": str(data / "missing.json"), "stop_requested_at": None, "unconfirmed_since": None}
    pending_dir = data / "state" / owned_shutdown.PENDING_DIRNAME
    pending_dir.mkdir(parents=True)
    (pending_dir / "gone.x.json").write_text(json.dumps(entry), encoding="utf-8")
    assert "gone" in _by_id(data)
    assert owned_shutdown._forget(data, ["gone"])
    assert "gone" not in _by_id(data) and not list(pending_dir.glob("*.json"))


# --------------------------------------------------------------------------- removals that meet a held lock
# A removal that cannot take the custody lock waits as one ``*.forget`` file beside the pending registrations: every
# read applies it after them, under the guards a locked removal has, and the next locked update folds it.


def _impatient(monkeypatch):
    """A held custody lock gives up quickly."""
    from ouroboros import owned_shutdown

    monkeypatch.setattr(owned_shutdown, "_update", lambda root, change, *, timeout_sec=2.0, _real=owned_shutdown._update:
                        _real(root, change, timeout_sec=min(timeout_sec, 0.2)))


def _waiting(root, pattern="*"):
    from ouroboros import owned_shutdown

    return sorted((root / "state" / owned_shutdown.PENDING_DIRNAME).glob(pattern))


def _stored(root):
    """The document as a locked update last wrote it, without what still waits beside it."""
    from ouroboros import owned_shutdown

    path = owned_shutdown.owned_processes_path(root)
    return json.loads(path.read_text(encoding="utf-8"))["records"] if path.exists() else {}


@pytest.mark.parametrize("registered", ["in the document", "as a pending file"])
def test_a_removal_under_a_held_custody_lock_is_never_lost(tmp_path, monkeypatch, registered):
    """A finished command's forget meets a held lock, its registration stored or itself still waiting: the removal
    lands as one lock-free file, every read leaves the entry out at once, the next locked update of anyone folds it
    and nothing stays waiting. With the lock free a removal writes no file, as before."""
    from ouroboros import launch_custody, owned_shutdown
    from ouroboros import workspace_executor as executor

    _impatient(monkeypatch)
    data = tmp_path / "data"
    other = _docker_service(data)
    path = _docker_service(data) if registered == "in the document" else None
    release = _held_custody_lock(data)
    try:
        if path is None:
            path = _docker_service(data)  # contended: its registration waits as a pending file
        executor._forget_process(path)  # the lock is held: its removal cannot be written into the document
        assert not path.exists()
        [removal] = _waiting(data, "*.forget")
        assert removal.name.startswith(path.stem + ".")
        assert len(_waiting(data, "*.json")) == (0 if registered == "in the document" else 1)
        assert (path.stem in _stored(data)) is (registered == "in the document"), "the document itself is not written yet"
        assert set(_by_id(data)) == {other.stem}
        assert [entry["record_id"] for entry in owned_shutdown.owned_records(data, strict=True)] == [other.stem]
        assert [entry["record_id"] for entry in launch_custody.read_custody(data).records] == [other.stem]
        assert owned_shutdown.executor_record_paths(data, "service") == [other]
    finally:
        release()
    assert owned_shutdown._update(data, lambda document: False)  # any locked update folds what waits
    assert set(_stored(data)) == {other.stem} and _waiting(data) == []
    executor._forget_process(other)  # the lock is free: as before, no file
    assert _stored(data) == {} and _waiting(data) == []


def _ledger_row(pid, birth):
    return {"pid": pid, "pgid": 0, "fingerprint": {"start_time": birth, "cmd_sha256": "c"}, "purpose": "worker:0",
            "scope": "session", "owner_task": "", "session_id": "s"}


def _waiting_by_kind(root, new):
    """The waiting files of one reused id: its ``removal``, the ``new`` row's registration, the ``old`` row's."""
    files = {}
    for path in _waiting(root):
        content = json.loads(path.read_text(encoding="utf-8"))
        files["removal" if path.suffix == ".forget" else "new" if content["ledger_entry"] == new else "old"] = path
    return files


@pytest.mark.parametrize(("newer", "waits"), [
    ("stored", ["removal"]),
    ("waiting", ["new", "removal"]),
    ("waiting", ["removal", "new"]),
    ("stored, beside a waiting copy of the old row", ["removal", "old"]),
    ("waiting beside the old row's waiting registration", ["new", "removal", "old"]),
    ("waiting beside the old row's waiting registration", ["old", "removal", "new"]),
], ids=["stored", "waiting, its name first", "waiting, the removal's name first", "stored beside a waiting old copy",
        "all three waiting, its name first", "all three waiting, the old one's name first"])
def test_a_pending_removal_of_a_reused_pid_never_takes_the_newer_registration(tmp_path, monkeypatch, newer, waits):
    """A ``pid-<n>`` id is reused when the PID is. The old row's removal waits as a pending file while a newer row
    holds the same id: stored before that removal could be written, or itself waiting. The old row may wait beside
    them too, as its own contended registration or as a stop's late stamped copy. ``waits``: the waiting files in
    the order their names sort (random in use, fixed here). In every order, every read and the fold drop the old row
    and keep the newer one, and no copy of the old row is a version of the PID."""
    from ouroboros import owned_shutdown

    _impatient(monkeypatch)
    data = tmp_path / "data"
    pid = 4_000_077  # above any pid a host hands out: nothing here reads or signals a process
    old, new, record_id = _ledger_row(pid, "old birth"), _ledger_row(pid, "new birth"), f"pid-{pid}"
    release = _held_custody_lock(data) if "old row's waiting registration" in newer else None
    assert owned_shutdown.record_ledgered_process(data, old)  # stored, or contended when the lock is held already
    old_copy = _by_id(data)[record_id]
    if newer.startswith("stored"):
        assert owned_shutdown.record_ledgered_process(data, new)
    release = release or _held_custody_lock(data)
    try:
        if "copy of the old row" in newer:
            assert owned_shutdown._write_pending(data, {**old_copy, "stop_requested_at": "t"})  # a stop's late stamp
        assert owned_shutdown.forget_ledgered_rows(data, [old])  # the compaction dropped the old row; the lock is held
        if not newer.startswith("stored"):
            assert record_id not in _by_id(data), "the old row is gone for every reader at once"
            assert owned_shutdown.record_ledgered_process(data, new)  # contended too
        files = _waiting_by_kind(data, new)
        assert sorted(files) == sorted(waits)
        for position, kind in enumerate(waits):
            files[kind].rename(files[kind].with_name(f"{record_id}.{format(position, 'x') * 32}{files[kind].suffix}"))
        versions: list = []
        records = owned_shutdown.owned_records(data, strict=True, pid_versions=versions)
        assert [entry["ledger_entry"] for entry in records] == [new]
        assert old not in [copy["ledger_entry"] for copy in versions], "no copy of the old row is a version of the PID"
        assert _by_id(data)[record_id]["ledger_entry"] == new
    finally:
        release()
    assert owned_shutdown._update(data, lambda document: False)
    assert _stored(data)[record_id]["ledger_entry"] == new and _waiting(data) == []


def test_a_pending_removal_of_one_drive_spares_another_drives_record_under_the_same_id(tmp_path, monkeypatch):
    """The set keeps one record under a ``pid-<n>`` id, whichever drive ledgered it. The removal one drive's compaction
    asked for waits as a pending file: it never takes a record of another drive, even one whose row is identical;
    the removal that drive asks for does."""
    from ouroboros import owned_shutdown

    _impatient(monkeypatch)
    data, drive = tmp_path / "data", tmp_path / "data" / "task_drives" / "t1"
    drive.mkdir(parents=True)
    row, record_id = _ledger_row(4_000_078, "one birth"), "pid-4000078"
    assert owned_shutdown.record_ledgered_process(drive, row)
    release = _held_custody_lock(data)
    try:
        assert owned_shutdown.forget_ledgered_rows(data, [row])  # the installation drive's own ledger dropped such a row
        assert _by_id(data)[record_id]["drive_root"] == str(drive.resolve())
        assert owned_shutdown.forget_ledgered_rows(drive, [row])
        assert record_id not in _by_id(data)
    finally:
        release()
    assert owned_shutdown._update(data, lambda document: False)
    assert _stored(data) == {} and _waiting(data) == []


def test_a_fold_keeps_the_removal_of_a_registration_it_could_not_read(tmp_path, monkeypatch):
    """One open of a waiting registration is refused during a fold (another process holds the file). The fold cannot
    fold that registration, so the removal that names its id waits on with it: folded alone, the registration would
    be put again, here over the newer row of the reused id. Once the file reads again the pair is folded together,
    the old row is gone and the newer one stays; with nothing unread a fold unlinks the removal, as before."""
    from ouroboros import owned_shutdown

    _impatient(monkeypatch)
    data = tmp_path / "data"
    pid = 4_000_079
    old, new, record_id = _ledger_row(pid, "old birth"), _ledger_row(pid, "new birth"), f"pid-{pid}"
    release = _held_custody_lock(data)
    try:
        assert owned_shutdown.record_ledgered_process(data, old)
        assert owned_shutdown.forget_ledgered_rows(data, [old])
        assert owned_shutdown.record_ledgered_process(data, new)
        files = _waiting_by_kind(data, new)
    finally:
        release()
    real_read, refused = pathlib.Path.read_text, [files["old"]]

    def read_text(path, *args, **kwargs):
        if refused and path == refused[0]:
            refused.pop()
            raise PermissionError("another process holds this file")
        return real_read(path, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    assert owned_shutdown._update(data, lambda document: False) and not refused
    assert set(_waiting(data)) == {files["old"], files["removal"]}, "the pair waits; the newer row was folded"
    assert _by_id(data)[record_id]["ledger_entry"] == new, "the old registration reads again and is still taken"
    assert owned_shutdown._update(data, lambda document: False)
    assert _stored(data)[record_id]["ledger_entry"] == new and _waiting(data) == []


@pytest.mark.parametrize("record_file", ["exists and cannot be read", "is gone"])
def test_a_stop_that_cannot_load_a_record_confirms_it_only_when_its_file_is_gone(tmp_path, monkeypatch, record_file):
    """A stop that cannot load a record knows nothing about its command. Only a file that is positively gone leaves
    nothing to stop by, and that entry leaves. A file that exists and cannot be read keeps its entry named and its
    stop unconfirmed, also after a fold, while the command it names still runs: the next start retries it."""
    from ouroboros import owned_shutdown
    from ouroboros import workspace_executor as executor

    _budget(monkeypatch, 60.0)
    data = tmp_path / "data"
    proc = _sleeper()
    try:
        path = executor._register_process(data, {"record_type": "foreground", "executor_type": "local",
                                                  "executor_id": "host", "host_pid": proc.pid})
        entry = _by_id(data)[path.stem]
        if record_file == "is gone":
            path.unlink()
        else:
            path.write_text("{torn", encoding="utf-8")
        confirmed = owned_shutdown._stop_entry(data, entry, time.monotonic() + 60, set())
        assert confirmed is (record_file == "is gone") and proc.poll() is None, "nothing is signalled either way"
        assert owned_shutdown._update(data, lambda document: False)
        assert set(_stored(data)) == (set() if record_file == "is gone" else {path.stem}) and _waiting(data) == []
        if record_file != "is gone":
            outcome = owned_shutdown.stop_owned_work(data)
            assert outcome["state"] == "unconfirmed" and outcome["unconfirmed"] == [path.stem], outcome
            assert _by_id(data)[path.stem]["unconfirmed_since"] and proc.poll() is None
    finally:
        _reap(proc)


@pytest.mark.parametrize("cut", ["a reader between its two reads", "a fold between its two unlinks"])
def test_no_reader_meets_a_pending_registration_without_the_removal_that_followed_it(tmp_path, monkeypatch, cut):
    """A registration and its removal both wait. A lock-free reader has read one of the two files when another
    process folds and deletes both; or a fold is cut after its first unlink. Removals are read first and unlinked
    last, so neither reader names the entry."""
    from ouroboros import owned_shutdown

    data = tmp_path / "data"
    entry = {"record_id": "x", "kind": "foreground", "host_pid": 0, "birth": "b", "drive_root": str(data),
             "record_path": str(data / "x.json"), "stop_requested_at": None, "unconfirmed_since": None}
    assert owned_shutdown._update(data, lambda document: True)  # an existing, empty document
    assert owned_shutdown._write_pending(data, entry)
    assert owned_shutdown._write_pending(data, {"forget": {"x": None}, "drive_root": ""})
    [registration], [removal] = _waiting(data, "*.json"), _waiting(data, "*.forget")
    registration.rename(registration.with_name(f"x.{'0' * 32}.json"))  # by name it sorts first: only its kind decides
    removal.rename(removal.with_name(f"x.{'f' * 32}.forget"))
    waiting = owned_shutdown.PENDING_DIRNAME
    if cut == "a reader between its two reads":
        real_read, folded = pathlib.Path.read_text, []

        def read_then_fold(path, *args, **kwargs):
            text = real_read(path, *args, **kwargs)
            if path.parent.name == waiting and not folded:
                folded.append(path.name)
                assert owned_shutdown._update(data, lambda document: False)  # the other process folds and deletes both
            return text

        monkeypatch.setattr(pathlib.Path, "read_text", read_then_fold)
    else:
        real_unlink, unlinked = pathlib.Path.unlink, []

        def unlink_one(path, *args, **kwargs):
            if path.parent.name == waiting:
                if unlinked:
                    raise OSError("the fold is cut here")
                unlinked.append(path.name)
            return real_unlink(path, *args, **kwargs)

        with monkeypatch.context() as cut_fold:
            cut_fold.setattr(pathlib.Path, "unlink", unlink_one)
            assert owned_shutdown._update(data, lambda document: False) is False
        assert len(_waiting(data)) == 1
    assert "x" not in _by_id(data)
    assert owned_shutdown.owned_records(data, strict=True) == []


@pytest.mark.parametrize("damage", ["torn bytes", "no map of records", "a guard that is no list of rows"])
def test_a_pending_removal_that_cannot_be_read_removes_nothing_and_makes_nothing_unknown(tmp_path, damage):
    """A removal file that cannot be read, or that has no removal's shape, names no process: it removes nothing, no
    strict reader raises over it, ``damaged`` does not name it, and no fold deletes it (it may read again). The same
    bytes under a registration's name are an unknown registration, as before."""
    from ouroboros import owned_shutdown

    data = tmp_path / "data"
    path = _docker_service(data)
    content = {"torn bytes": "{torn", "no map of records": json.dumps({"forget": [path.stem]}),
               "a guard that is no list of rows": json.dumps({"forget": {path.stem: 7}})}[damage]
    unread = data / "state" / owned_shutdown.PENDING_DIRNAME / f"{path.stem}.unread.forget"
    unread.parent.mkdir(parents=True, exist_ok=True)
    unread.write_text(content, encoding="utf-8")

    assert set(_by_id(data)) == {path.stem}
    named: set = set()
    records = owned_shutdown.owned_records(data, strict=True, damaged=named)
    assert [entry["record_id"] for entry in records] == [path.stem] and named == set()
    assert owned_shutdown._update(data, lambda document: False)
    assert set(_stored(data)) == {path.stem} and _waiting(data) == [unread]
    unread.rename(unread.with_suffix(".json"))
    with pytest.raises(ValueError):
        owned_shutdown.owned_records(data, strict=True)
    assert owned_shutdown.owned_records(data, strict=True, only=set(), damaged=named) and named == {path.stem}


@pytest.mark.parametrize("door", ["the next start", "the exit"])
def test_records_whose_file_is_gone_leave_in_one_write_before_any_per_record_stop(tmp_path, monkeypatch, door):
    """A thousand executor entries whose record files are gone (finished commands whose removal was lost) beside one
    live command, every stop already requested. The stop forgets the thousand in ONE write of the set before its first
    per-record step, starts a step for the live record alone, and still ends that one as before."""
    from ouroboros import owned_shutdown
    from ouroboros import workspace_executor as executor

    _budget(monkeypatch, 120.0)
    data = tmp_path / "data"
    proc = _sleeper()
    try:
        live = executor._register_process(data, {"record_type": "foreground", "executor_type": "local",
                                                  "executor_id": "host", "host_pid": proc.pid})
        left = {}
        for index in range(1000):
            path = live.with_name(f"foreground-left{index}.json")  # unlinked when its command ended
            left[path.stem] = owned_shutdown._executor_entry(path, {
                "id": path.stem, "record_type": "foreground", "executor_type": "local", "host_pid": 4_000_000 + index,
                "created_at": "t", "task_id": "t1"})
        assert owned_shutdown._update(data, lambda document: document["records"].update(left) or True)
        owned_shutdown._stamp(data, "stop_requested_at", owned_shutdown._is_stop_target)  # the first door's stamp
        writes, steps, at_first_step = [], [], []
        real_write, real_start = owned_shutdown.atomic_write_json, owned_shutdown._start

        def write(path, *args, **kwargs):
            if pathlib.Path(path).name == owned_shutdown.OWNED_PROCESSES_FILENAME:
                writes.append(path)
            return real_write(path, *args, **kwargs)

        def start(name, fn, results=None):
            if results is None and name != "owned-stop-services":  # a per-record step; the owners publish results
                if not steps:
                    at_first_step.append((len(writes), set(_stored(data))))
                steps.append(name)
            return real_start(name, fn, results)

        monkeypatch.setattr(owned_shutdown, "atomic_write_json", write)
        monkeypatch.setattr(owned_shutdown, "_start", start)
        if door == "the next start":
            counts = owned_shutdown.finish_unconfirmed_stops(data)
            assert (counts["retried"], counts["confirmed"], counts["unconfirmed"]) == (1001, 1001, 0)
        else:
            outcome = owned_shutdown.stop_owned_work(data)
            assert outcome["state"] == "completed" and outcome["targets"] == outcome["confirmed"] == 1001, outcome
        proc.wait(timeout=30)
        assert steps == [f"owned-stop-{live.stem}"], "a step for the record that still has its file, and no other"
        assert at_first_step == [(1, {live.stem})], "the thousand left in one write, before that step"
        assert _by_id(data) == {} and not live.exists() and _waiting(data) == []
    finally:
        _reap(proc)


def test_a_contended_registration_during_the_grace_is_retried_by_the_next_start(tmp_path, monkeypatch):
    """A launch registers after the shutdown door opened, while the custody lock is held: its pending file
    is born stamped, so the next start (a new process with no deadline) still stops it."""
    from ouroboros import owned_shutdown
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.process_custody import ledger_path
    from ouroboros.utils import jsonl_append_lock_path
    from ouroboros import workspace_executor as executor

    _budget(monkeypatch, 5.0)
    monkeypatch.setattr(owned_shutdown, "_update", lambda root, change, *, timeout_sec=2.0, _real=owned_shutdown._update:
                        _real(root, change, timeout_sec=min(timeout_sec, 0.2)))
    data = tmp_path / "data"
    proc = _sleeper()
    lock_path = jsonl_append_lock_path(ledger_path(data))
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    owned_shutdown.begin_owned_stop(data)  # the door is open: this generation is shutting down
    fd = acquire_exclusive_file_lock(lock_path, timeout_sec=1.0)
    try:
        assert fd is not None
        path = executor._register_process(data, {"record_type": "foreground", "executor_type": "local",
                                                  "executor_id": "host", "host_pid": proc.pid})
        [pending] = (data / "state" / owned_shutdown.PENDING_DIRNAME).glob("*.json")
        assert json.loads(pending.read_text(encoding="utf-8"))["stop_requested_at"]
        release_exclusive_file_lock(lock_path, fd)
        fd = None
        monkeypatch.setattr(owned_shutdown, "_GENERATION_STOP", owned_shutdown._Stop())  # the launcher's kill
        counts = owned_shutdown.finish_unconfirmed_stops(data)
        assert counts["retried"] == counts["confirmed"] == 1
        proc.wait(timeout=10)
        assert path.stem not in _by_id(data)
    finally:
        if fd is not None:
            release_exclusive_file_lock(lock_path, fd)
        _reap(proc)


def test_a_later_door_after_the_grace_takes_one_lock_attempt(tmp_path, monkeypatch):
    from ouroboros import owned_shutdown
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.process_custody import ledger_path
    from ouroboros.utils import jsonl_append_lock_path

    _budget(monkeypatch, 0.2)
    data = tmp_path / "data"
    lock_path = jsonl_append_lock_path(ledger_path(data))
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    owned_shutdown.begin_owned_stop(data)  # the first door
    time.sleep(0.3)  # the grace is over
    fd = acquire_exclusive_file_lock(lock_path, timeout_sec=1.0)
    try:
        started = time.monotonic()
        owned_shutdown.begin_owned_stop(data)  # a later door (owner Restart, then the teardown)
        assert time.monotonic() - started < 0.5
    finally:
        release_exclusive_file_lock(lock_path, fd)


def test_a_contended_first_door_still_records_its_stop_requests(tmp_path, monkeypatch):
    """The first door's stamp cannot take the custody lock: the stop requests land as pending files, so
    a launcher kill before the stop runs still leaves the next start a stop to finish."""
    from ouroboros import owned_shutdown
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.process_custody import ledger_path
    from ouroboros.utils import jsonl_append_lock_path
    from ouroboros import workspace_executor as executor

    _budget(monkeypatch, 5.0)
    monkeypatch.setattr(owned_shutdown, "_update", lambda root, change, *, timeout_sec=2.0, _real=owned_shutdown._update:
                        _real(root, change, timeout_sec=min(timeout_sec, 0.2)))
    data = tmp_path / "data"
    proc = _sleeper()
    lock_path = jsonl_append_lock_path(ledger_path(data))
    fd = None
    try:
        path = executor._register_process(data, {"record_type": "foreground", "executor_type": "local",
                                                  "executor_id": "host", "host_pid": proc.pid})
        fd = acquire_exclusive_file_lock(lock_path, timeout_sec=1.0)
        owned_shutdown.begin_owned_stop(data)
        assert _by_id(data)[path.stem]["stop_requested_at"]
        release_exclusive_file_lock(lock_path, fd)
        fd = None
        monkeypatch.setattr(owned_shutdown, "_GENERATION_STOP", owned_shutdown._Stop())  # the launcher's kill
        counts = owned_shutdown.finish_unconfirmed_stops(data)
        assert counts["retried"] == counts["confirmed"] == 1
        proc.wait(timeout=10)
    finally:
        if fd is not None:
            release_exclusive_file_lock(lock_path, fd)
        _reap(proc)


def test_a_pending_registration_is_stamped_durably_by_a_contended_first_door(tmp_path, monkeypatch):
    """Registered while the custody lock was held (a pending file), then the first door is contended too:
    the stamp a read gives that pending entry is persisted, so the next start still finishes the stop."""
    from ouroboros import owned_shutdown
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.process_custody import ledger_path
    from ouroboros.utils import jsonl_append_lock_path
    from ouroboros import workspace_executor as executor

    _budget(monkeypatch, 5.0)
    monkeypatch.setattr(owned_shutdown, "_GENERATION_STOP", owned_shutdown._Stop())
    monkeypatch.setattr(owned_shutdown, "_update", lambda root, change, *, timeout_sec=2.0, _real=owned_shutdown._update:
                        _real(root, change, timeout_sec=min(timeout_sec, 0.2)))
    data = tmp_path / "data"
    proc = _sleeper()
    lock_path = jsonl_append_lock_path(ledger_path(data))
    fd = acquire_exclusive_file_lock(lock_path, timeout_sec=1.0)
    try:
        path = executor._register_process(data, {"record_type": "foreground", "executor_type": "local",
                                                  "executor_id": "host", "host_pid": proc.pid})
        assert list((data / "state" / owned_shutdown.PENDING_DIRNAME).glob("*.json"))
        owned_shutdown.begin_owned_stop(data)
        release_exclusive_file_lock(lock_path, fd)
        fd = None
        monkeypatch.setattr(owned_shutdown, "_GENERATION_STOP", owned_shutdown._Stop())  # the launcher's kill
        assert _by_id(data)[path.stem]["stop_requested_at"]
        counts = owned_shutdown.finish_unconfirmed_stops(data)
        assert counts["retried"] == counts["confirmed"] == 1
        proc.wait(timeout=10)
    finally:
        if fd is not None:
            release_exclusive_file_lock(lock_path, fd)
        _reap(proc)


def test_a_reader_racing_a_fold_still_names_the_pending_registration(tmp_path, monkeypatch):
    """Another process folds a pending file into the document and deletes it while a lock-free reader
    runs: reading pending files before the document keeps the entry visible either way."""
    from ouroboros import owned_shutdown
    import ouroboros.utils as utils

    data = tmp_path / "data"
    entry = {"record_id": "x", "kind": "foreground", "host_pid": 0, "birth": "b", "drive_root": str(data),
             "record_path": str(data / "x.json"), "stop_requested_at": "t", "unconfirmed_since": None}
    assert owned_shutdown._update(data, lambda document: True)  # an existing, empty document
    assert owned_shutdown.owned_processes_path(data).is_file()
    assert owned_shutdown._write_pending(data, entry)
    real_read, folding = utils.read_text_across_replace, []

    def read_then_fold(path, *args, **kwargs):
        old = real_read(path, *args, **kwargs)
        if not folding and pathlib.Path(path).name == owned_shutdown.OWNED_PROCESSES_FILENAME:
            folding.append(1)
            assert owned_shutdown._update(data, lambda document: False)  # the other process folds and deletes
        return old  # this reader saw the document as it was before the fold

    monkeypatch.setattr(utils, "read_text_across_replace", read_then_fold)
    assert "x" in {e["record_id"] for e in owned_shutdown.owned_records(data)}
    assert folding and not list((data / "state" / owned_shutdown.PENDING_DIRNAME).glob("*.json"))


def test_every_shutdown_door_records_its_stop_requests_before_any_wait():
    """Wiring: owner Restart, the lifespan teardown and the emergency exit each call begin_owned_stop
    with their cause before their first wait (deleting any one call or cause fails here)."""
    import inspect

    import server
    from ouroboros import server_restart

    restart = inspect.getsource(server_restart._stop_owned_work)
    assert restart.index('begin_owned_stop(DATA_DIR, cause="owner_restart")') < restart.index("_owned_live_task_ids(") \
        < restart.index("kill_workers(")
    teardown = inspect.getsource(server.lifespan)
    stop_flag = teardown.index("_supervisor_stop.set()  # first")
    door = teardown.index("begin_owned_stop(lifespan_drive_root, cause=server_stop_cause())", stop_flag)
    assert stop_flag < door < teardown.index("supervisor_thread.join(", stop_flag)
    emergency = inspect.getsource(server._emergency_process_cleanup)
    assert emergency.index("begin_owned_stop(DATA_DIR, cause=server_stop_cause())") < emergency.index("kill_workers(")


def test_the_ledger_compaction_forgets_dropped_rows(tmp_path):
    from ouroboros import owned_shutdown
    from ouroboros.process_custody import _read_ledger_records, _rewrite_ledger, record_process

    data = tmp_path / "data"
    live, gone = _sleeper(), _sleeper()
    try:
        for proc in (live, gone):
            record_process(data, pid=proc.pid, cmd="fixture", purpose="worker:0", scope="session")
        _reap(gone)
        _ok, entries, previous = _read_ledger_records(data, strict=False)
        _rewrite_ledger(data, [entry for entry in entries if entry["pid"] == live.pid], previous=previous)
        assert set(_by_id(data)) == {f"pid-{live.pid}"}
        assert owned_shutdown.owned_records(data)[0]["ledger_entry"]["purpose"] == "worker:0"
    finally:
        _reap(live)


def test_an_unchanged_re_record_does_not_rewrite_the_set(tmp_path):
    from ouroboros import owned_shutdown
    from ouroboros.process_custody import record_process

    data = tmp_path / "data"
    proc = _sleeper()
    try:
        record_process(data, pid=proc.pid, cmd="fixture", purpose="worker:0", scope="session")
        stamp = owned_shutdown.owned_processes_path(data).stat().st_mtime_ns
        time.sleep(0.05)
        record_process(data, pid=proc.pid, cmd="fixture", purpose="worker:0", scope="session")
        assert owned_shutdown.owned_processes_path(data).stat().st_mtime_ns == stamp
    finally:
        _reap(proc)


def test_child_drives_map_to_their_installation(tmp_path, monkeypatch):
    from ouroboros import owned_shutdown

    root = tmp_path / "isolated"
    nested = root / "state" / "headless_tasks" / "t1" / "data" / "task_drives" / "t2"
    assert owned_shutdown.installation_root(nested) == root.resolve()
    assert owned_shutdown.installation_root(root / "elsewhere") == (root / "elsewhere").resolve()
    configured = tmp_path / "configured"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(configured))
    assert owned_shutdown.installation_root(configured / "state" / "any" / "nested" / "drive") == configured.resolve()


def test_kill_workers_joins_outside_the_queue_lock(tmp_path, monkeypatch):
    from tests._budget_pause_exact_helpers import _install_queue

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    observed = []

    def join(timeout=None):
        holder = []

        def probe():  # another thread: the queue RLock is reentrant for the joining one
            holder.append(queue._queue_lock.acquire(timeout=1))
            if holder[0]:
                queue._queue_lock.release()

        prober = threading.Thread(target=probe)
        prober.start()
        prober.join(5)
        observed.append((bool(holder and holder[0]), workers.WORKERS[0].reaping))

    proc = SimpleNamespace(pid=4242, is_alive=lambda: False, join=join, terminate=lambda: None)
    workers.WORKERS[0] = SimpleNamespace(wid=0, proc=proc, busy_task_id=None, reaping=False)
    monkeypatch.setattr(workers, "kill_worker_tree", lambda pid, **_k: None)
    monkeypatch.setattr(workers, "_kill_survivors", lambda *_slots: None)
    workers.kill_workers(force=True, archive_service_logs=False, reconcile_delegate_custody=False)
    assert observed == [(True, True)], "joins run outside _queue_lock while the slot is held as reaping"
    assert workers.WORKERS == {}


def test_every_door_joins_the_one_stop_and_the_boot_retry_precedes_launches():
    import server
    from ouroboros import server_restart

    lifespan = inspect.getsource(server.lifespan)
    # The boot coordinator's step list is the order: the owned-stop retry is its first step, every
    # launch (background services, the Host Service, the extension reload) a later one, and the
    # supervisor start waits for the extensions' event behind them.
    steps = lifespan[lifespan.index("    steps = ["):lifespan.index("    start_boot_coordinator(steps")]
    order = [name for name in ("owned_stops", "inherited_records", "services", "host_service", "extensions")
             if f'("{name}", ' in steps]
    assert order == ["owned_stops", "inherited_records", "services", "host_service", "extensions"]
    assert steps.index('("owned_stops", ') < steps.index('("inherited_records", ') < steps.index('("services", ') \
        < steps.index('("host_service", ') < steps.index('("extensions", ')
    from ouroboros import server_boot
    boot_steps = inspect.getsource(server_boot)
    for launch, step in (("auto_start_local_model", "start_background_services"), ("warm_owned_daemon()", "start_background_services"),
                         ("create_host_service_app(", "serve_host_service")):
        assert launch in boot_steps[boot_steps.index(f"def {step}("):], launch
    assert "_reload_extensions(lifespan_drive_root" in lifespan[lifespan.index("def _extensions("):]
    gate = lifespan[lifespan.index("def _after_extensions("):lifespan.index("store_switch.when_ready(")]
    assert gate.index("_await_extensions_ready(body_stop)") < gate.index("start_body()") < gate.index("_start_supervisor_if_needed(settings)")
    teardown = lifespan.split("\n    finally:\n", 1)[1]
    assert teardown.index("kill_workers(") < teardown.index("stop_owned_work(lifespan_drive_root)")
    emergency = inspect.getsource(server._emergency_process_cleanup)
    assert emergency.index("kill_workers(") < emergency.index("stop_owned_work(DATA_DIR)")
    owner = inspect.getsource(server_restart._stop_owned_work)
    assert "_stop_owned_daemon(" not in owner, "Restart keeps the shared engine (owner 3A)"
    assert owner.index("reconcile_orphaned_runs(") < owner.index("stop_owned_work(DATA_DIR)")
    assert "_stop_owned_local_processes" not in inspect.getsource(server)
    assert not hasattr(__import__("ouroboros.workspace_executor").workspace_executor, "_iter_process_records")


def test_set_file_is_one_document_under_the_canonical_state(tmp_path):
    from ouroboros import owned_shutdown

    data = tmp_path / "data"
    _docker_service(data)
    document = json.loads(owned_shutdown.owned_processes_path(data).read_text(encoding="utf-8"))
    assert document["schema_version"] == 1 and isinstance(document["records"], dict)
    assert pathlib.Path(owned_shutdown.owned_processes_path(data)).parent == data / "state"


# --------------------------------------------------------------------------- contended copies of one launch
# A pending registration can be older than what the set already stores for the same launch: written while the
# custody lock was held, folded or replayed after a newer row of that launch was recorded. Controlled identities
# (``_launch_stop_shared``): launch A's leader is gone and its owed child lives, outside its group and marker. What
# custody merges holds on every host, over its real files and file locks; only what a measured stop or a custody
# reader then judges of a process is POSIX's (Windows' ``end_scope`` and ``observe_owned_processes`` measure nothing).
posix_measured_stop = pytest.mark.skipif(os.name == "nt",
                                         reason="the measured stop is POSIX; Windows keeps its native kill")


def _held_custody_lock(root):
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.process_custody import ledger_path
    from ouroboros.utils import jsonl_append_lock_path

    path = jsonl_append_lock_path(ledger_path(root))
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = acquire_exclusive_file_lock(path, timeout_sec=1.0)
    assert fd is not None
    return lambda: release_exclusive_file_lock(path, fd)


def _launch_owing_a_child(tmp_path, monkeypatch):
    from ouroboros import owned_shutdown, process_census
    from ouroboros.utils import append_jsonl
    from tests._launch_stop_shared import _CHILD, _OLD_BIRTH, _controlled, _launch_row

    rows = {_CHILD: process_census._Row(_CHILD, 1, _CHILD, _OLD_BIRTH, 123.0, "alive", set())}
    world = _controlled(tmp_path, monkeypatch, rows)
    monkeypatch.setattr(owned_shutdown, "_update", lambda root, change, *, timeout_sec=2.0, _real=owned_shutdown._update:
                        _real(root, change, timeout_sec=min(timeout_sec, 0.2)))  # a held lock gives up quickly
    a = {"ts": "t0", **_launch_row("t-a")}
    from ouroboros.process_custody import ledger_path

    assert append_jsonl(ledger_path(tmp_path), a)  # A's spawn row; its ownership record is published per test
    return world, rows, a, [{"pid": _CHILD, "birth": _OLD_BIRTH}]


def _a_owes(root):
    """The pids A's ownership record still owes, and its stop request."""
    from ouroboros import owned_shutdown
    from tests._launch_stop_shared import _HEX_A

    [record] = [entry for entry in owned_shutdown.owned_records(root, strict=True)
                if entry["record_id"] == "launch-" + _HEX_A]
    return [item["pid"] for item in record["ledger_entry"].get("known_members") or []], record["stop_requested_at"]


@pytest.mark.parametrize("reader", ["custody selection", pytest.param("body candidate", marks=posix_measured_stop)])
def test_a_reader_never_replays_an_older_pending_copy_of_a_launch_over_its_newer_record(tmp_path, monkeypatch, reader):
    """A lock-free reader lists A's contended registration; before it reads the document, another writer folds and
    deletes that file and A's stop records the child A still owes (``note_owed``). The one selection every custody
    reader starts from must still name that child beside A's older row, and the body candidate's read must hold A."""
    from ouroboros import body_candidate, owned_shutdown, process_custody
    from ouroboros.launch_custody import read_custody
    from tests._launch_stop_shared import _CHILD, _PID

    world, rows, a, owed = _launch_owing_a_child(tmp_path, monkeypatch)
    release = _held_custody_lock(tmp_path)
    assert owned_shutdown.record_ledgered_process(tmp_path, a)  # contended: a pending file
    release()
    real_pending, raced = owned_shutdown._pending_files, []

    def listed_then_raced(root, **kwargs):
        found = real_pending(root, **kwargs)
        if found and not raced:
            raced.append(sorted(path.name for path in found))
            assert owned_shutdown._update(root, lambda document: False)  # folds A's copy and deletes its file
            assert process_custody.note_owed(root, a, owed) is not None  # A's newer row, published at once
        return found

    monkeypatch.setattr(owned_shutdown, "_pending_files", listed_then_raced)
    if reader == "custody selection":
        custody = read_custody(tmp_path, every_drive=True)
        [row] = custody.rows
        assert not row.get("known_members") and not custody.blind and not custody.unknown, "only the set names it yet"
        assert [item["pid"] for item in custody.copies.get(id(row), ())] == [_CHILD], "the older copy replaced nothing"
    else:
        assert body_candidate.live_lineage_processes(tmp_path, "t-a") == [_PID], "its custody is not released"

    assert raced and _CHILD in rows and (world.signals, world.kills, world.native) == ([], [], [])
    assert _a_owes(tmp_path)[0] == [_CHILD]


@pytest.mark.parametrize("then", ["fold", pytest.param("exit stop", marks=posix_measured_stop)])
@pytest.mark.parametrize("order", ["older-name-first", "newer-name-first"])
def test_two_pending_copies_of_a_launch_keep_what_it_owes_in_either_name_order(tmp_path, monkeypatch, order, then):
    """A's registration and its later owed row both meet a held custody lock (another writer takes it between
    ``note_owed``'s ledger append and its publication), so both wait as pending files whose random names decide the
    fold order. Either order keeps A's owed child in the set, and the exit stop then ends it."""
    from ouroboros import owned_shutdown, process_custody
    from tests._launch_stop_shared import _CHILD

    world, rows, a, owed = _launch_owing_a_child(tmp_path, monkeypatch)
    release = _held_custody_lock(tmp_path)
    assert owned_shutdown.record_ledgered_process(tmp_path, a)
    release()
    real_record = owned_shutdown.record_ledgered_process

    def contended(drive_root, entry, **kwargs):
        release = _held_custody_lock(drive_root)
        try:
            return real_record(drive_root, entry, **kwargs)
        finally:
            release()

    monkeypatch.setattr(owned_shutdown, "record_ledgered_process", contended)
    assert process_custody.note_owed(tmp_path, a, owed) is not None
    monkeypatch.setattr(owned_shutdown, "record_ledgered_process", real_record)
    pending = sorted((tmp_path / "state" / owned_shutdown.PENDING_DIRNAME).glob("*.json"))
    assert len(pending) == 2
    for path in pending:  # the random part of each name, set to one of its two possible orders
        newer = bool(json.loads(path.read_text())["ledger_entry"].get("known_members"))
        first = newer == (order == "newer-name-first")
        path.rename(path.with_name(f"{path.name.split('.')[0]}.{('0' if first else 'f') * 32}.json"))

    assert owned_shutdown._update(tmp_path, lambda document: False)  # the next locked update folds both
    assert not list((tmp_path / "state" / owned_shutdown.PENDING_DIRNAME).glob("*.json"))
    assert _a_owes(tmp_path)[0] == [_CHILD], "the set keeps what A owes"
    assert (world.signals, world.kills, world.native) == ([], [], [])
    if then == "exit stop":
        owned_shutdown._stop_records(tmp_path, owned_shutdown.owned_records(tmp_path), time.monotonic() + 5)
        assert _CHILD not in rows and world.native == [], "the exit stop ends it"


@pytest.mark.parametrize("then", ["fold", pytest.param("next start", marks=posix_measured_stop)])
def test_a_contended_stop_request_never_overwrites_a_launchs_newer_owed_row(tmp_path, monkeypatch, then):
    """The first shutdown door meets a held lock, so it stamps each target from a lock-free read through the pending
    protocol (``_stamp``). Between that read and its pending write, A's stop records the child A still owes. The
    folded stamp keeps the child and its stop request, and the next start's retry ends it."""
    from ouroboros import owned_shutdown, process_custody
    from tests._launch_stop_shared import _CHILD

    world, rows, a, owed = _launch_owing_a_child(tmp_path, monkeypatch)
    assert owned_shutdown.record_ledgered_process(tmp_path, a)
    release = _held_custody_lock(tmp_path)
    real_write, written = owned_shutdown._write_pending, []

    def owed_first(root, entry):
        if not written:
            release()
            assert process_custody.note_owed(root, a, owed) is not None  # published while the lock is free
        written.append(entry["record_id"])
        return real_write(root, entry)

    monkeypatch.setattr(owned_shutdown, "_write_pending", owed_first)
    stamped = owned_shutdown._stamp(tmp_path, "stop_requested_at", owned_shutdown._is_stop_target, timeout_sec=0.1)
    assert written and [entry["record_id"] for entry in stamped] == written
    assert owned_shutdown._update(tmp_path, lambda document: False)

    owes, requested = _a_owes(tmp_path)
    assert requested and owes == [_CHILD], "the folded stamp keeps the child and its stop request"
    assert (world.signals, world.kills, world.native) == ([], [], [])
    if then == "next start":
        owned_shutdown.finish_unconfirmed_stops(tmp_path)
        assert _CHILD not in rows and world.native == [], "the next start's retry ends what A owes"


# --- #6017: the set's way out of a ledger row whose removal was lost ---


def test_a_record_whose_ledger_row_is_already_gone_leaves_the_set(tmp_path):
    """#6017: a compaction's removal of the row was lost, so the row is gone for good and no sweep used to start from
    the set to ask about the record again. Where the ledger is swept the set is read too: the recorded birth proves the
    process gone and the record owes no stop, so it leaves."""
    from ouroboros import owned_shutdown

    data = tmp_path / "data"
    pid = 4_000_090  # above any pid this host hands out: nothing here reads or signals a process
    row = _ledger_row(pid, "a birth")
    assert owned_shutdown.record_ledgered_process(data, row)  # the set names it; the ledger holds no row for it
    assert f"pid-{pid}" in _by_id(data)
    assert owned_shutdown.forget_records_of_gone_rows(data) == [f"pid-{pid}"]
    assert f"pid-{pid}" not in _by_id(data)


def test_a_record_whose_ledger_row_survives_stays(tmp_path):
    """A row the ledger still names is the sweep's own path to judge; the set cleanup does not drop its record from
    under that."""
    from ouroboros import owned_shutdown, process_custody
    from ouroboros.utils import append_jsonl

    data = tmp_path / "data"
    pid = 4_000_091
    row = _ledger_row(pid, "a birth")
    assert append_jsonl(process_custody.ledger_path(data), row)  # the ledger still names this key
    assert owned_shutdown.record_ledgered_process(data, row)
    assert owned_shutdown.forget_records_of_gone_rows(data) == []
    assert f"pid-{pid}" in _by_id(data)


@pytest.mark.parametrize("field", ["stop_requested_at", "unconfirmed_since"])
def test_a_record_that_still_owes_a_stop_stays(tmp_path, field):
    """A stop the record owes is retried by the next start, so this sweep does not drop it even with its row gone."""
    from ouroboros import owned_shutdown

    data = tmp_path / "data"
    pid = 4_000_092
    row = _ledger_row(pid, "a birth")
    assert owned_shutdown.record_ledgered_process(data, row)
    record_id = f"pid-{pid}"
    stamped = owned_shutdown._stamp(data, field, lambda entry: entry.get("record_id") == record_id)
    assert [entry["record_id"] for entry in stamped] == [record_id]
    assert owned_shutdown.forget_records_of_gone_rows(data) == []
    assert record_id in _by_id(data)


def test_a_record_whose_process_may_still_run_stays(tmp_path):
    """The recorded birth cannot prove the process gone — the pid is alive and the identity is unmeasured — so the
    record stays: a record that cannot be judged stays."""
    from ouroboros import owned_shutdown

    proc = _sleeper()  # a real live process at the row's pid
    try:
        data = tmp_path / "data"
        row = {"pid": proc.pid, "pgid": 0, "fingerprint": {}, "purpose": "worker:0",
               "scope": "session", "owner_task": "", "session_id": "s"}
        assert owned_shutdown.record_ledgered_process(data, row)
        assert owned_shutdown.forget_records_of_gone_rows(data) == []
        assert f"pid-{proc.pid}" in _by_id(data)
    finally:
        _reap(proc)


def test_another_drives_record_is_not_judged_by_this_sweep(tmp_path):
    """The sweep reads one drive's ledger; a record of another drive's ledger is not judged by it, and stays."""
    from ouroboros import owned_shutdown

    data = tmp_path / "data"
    drive = data / "task_drives" / "t1"
    drive.mkdir(parents=True)
    pid = 4_000_094
    row = _ledger_row(pid, "a birth")
    assert owned_shutdown.record_ledgered_process(drive, row)  # the child drive's record, named by the set
    record_id = f"pid-{pid}"
    assert record_id in _by_id(data)  # installation_root maps the child drive to the parent's set
    assert owned_shutdown.forget_records_of_gone_rows(data) == []  # the parent sweep does not read the child's ledger
    assert record_id in _by_id(data)
    assert owned_shutdown.forget_records_of_gone_rows(drive) == [record_id]  # the child's own sweep judges it
    assert record_id not in _by_id(data)
