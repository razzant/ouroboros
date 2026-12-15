"""What a kept service owes until it is captured, end to end through real processes and real retirement.

A successful capture releases the cached retirement hold; a repeated start of a running launch changes nothing about
its declaration; an owed declaration costs its readers only what is owed; a session scratch holding its outputs waits
for the capture, whichever pass reaches it; a declaration or directory that cannot be read stops the retirement reading
it, deleting nothing; a local launch is one row under the id its declaration names, including on native Windows."""
import json
import os
import sys
import time
from pathlib import Path

import pytest

from ouroboros import (
    headless,
    maintenance,
    maintenance_jobs,
    platform_layer,
    process_custody,
    session_scratch,
    task_custody,
    workspace_executor,
)
from ouroboros.artifacts import registered_task_artifact
from ouroboros.launch_custody import stop_kept_service
from ouroboros.task_results import write_task_result
from ouroboros.tools import kept_service_outputs as kept
from ouroboros.tools import services, shell_outputs
from ouroboros.tools.kept_service_outputs import (
    KeptDeclarationUnreadable,
    capture_kept_service_outputs,
    declaration_path,
    owed_declarations,
    owed_output_hold,
    unconsumed_declaration,
)
from ouroboros.tools.registry import ToolContext
from ouroboros.tools.services import stop_task_services
from ouroboros.workspace_preflight import release_finished_scratch
from tests._cost_meter import CostMeter, tagged
from tests._launch_stop_shared import _PATIENCE, _end, _executor_ctx, write_scripts
from tests._store_shared import seed_result
from tests.test_launch_stop import EXITING_WRITER, _kept_view, _queue_view, _registry, _start_late_writer, _wait_report
from tests.test_session_scratch_release import OVER, _record, _started
from tests.test_session_service_directories import _synthetic_temp_parent  # noqa: F401 -- this run's own scratch

REPORT = b"report written after its task ended\n"
READY = {"log_contains": "READY", "timeout_sec": 20}


def test_capture_completion_releases_the_retirement_walks_cached_hold(tmp_path, monkeypatch):
    registry = _registry(tmp_path, monkeypatch, task_id="producer")
    _started, task_drive, (pid, birth) = _start_late_writer(registry, write_scripts(tmp_path), tmp_path)
    drive, rested, rest = tmp_path / "data", {}, {}
    real_copy = shell_outputs.copy_file_to_task_artifacts

    def walk():
        return headless.prune_task_drives(drive, retention_days=0, now=time.time() + 60,
                                          live=lambda _task: False, rested=rested, rest=rest)

    def refuse(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    try:
        assert [item["lifecycle"] for item in stop_task_services(registry._ctx)] == ["kept"]
        write_task_result(drive, "producer", "completed")
        (tmp_path / "go").write_text("go", encoding="utf-8")
        _wait_report(task_drive)
        (service,) = _kept_view(drive)["services"]
        monkeypatch.setattr(shell_outputs, "copy_file_to_task_artifacts", refuse)
        stopped = stop_kept_service(drive, service["launch_id"], reason="done", actor="owner:test")
        assert stopped["outcome"] == "stopped" and stopped["outputs"]["state"] == "incomplete", stopped
        first = walk()
        assert any(row.get("reason") == "kept_service_capture_owed" for row in first["skipped"]), first
        second = walk()  # the ordinary maintenance consumer may now remember the hold
        monkeypatch.setattr(shell_outputs, "copy_file_to_task_artifacts", real_copy)
        captured = stop_kept_service(drive, service["launch_id"], reason="retry capture", actor="owner:test")
        assert captured["ok"] and captured["outputs"]["state"] == "captured", captured
        artifact = registered_task_artifact(drive, "producer", "report.txt")
        assert Path(artifact["path"]).read_bytes() == b"report written after its task ended\n"
        final = walk()
        print(json.dumps({"before": first, "unchanged": second, "after_capture": final}))
        assert not final["rested"], "the consumed declaration must invalidate an owed-capture rest"
        assert all(row.get("retained") != "kept_service_capture_owed" and
                   row.get("reason") != "kept_service_capture_owed" for row in final["skipped"]), final
    finally:
        monkeypatch.setattr(shell_outputs, "copy_file_to_task_artifacts", real_copy)
        registry.execute("stop_service", {"name": "reporter"})
        _end(pid, birth)


def _writer(tmp_path, name="writer.py"):
    script = tmp_path / name
    script.write_text(EXITING_WRITER, encoding="utf-8")
    return script


def _wait_ended(drive, launch_id):
    deadline = time.monotonic() + _PATIENCE
    while [item["state"] for item in _kept_view(drive)["services"] if item["launch_id"] == launch_id] != ["capture_owed"]:
        assert time.monotonic() < deadline, "its exit was never read as ended"
        time.sleep(0.05)


def test_a_repeated_start_of_a_running_kept_service_keeps_its_declaration_and_its_capture(tmp_path, monkeypatch):
    """The second start of the same name while the launch runs starts nothing (``already_running``): what that
    launch's start declared stands, byte for byte, so after its producer ended and it exited the outside stop captures
    the original report instead of reading ``none_declared`` from an empty declaration."""
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    ctx, workspace = _executor_ctx(tmp_path, task_id="producer")
    (tmp_path / "system").mkdir(exist_ok=True)
    drive, go = tmp_path / "data", tmp_path / "go"
    cmd = [sys.executable, str(_writer(tmp_path)), str(go)]
    first = json.loads(services._start_service(ctx, name="reporter", cmd=cmd, cwd=str(workspace), outputs=["report.txt"],
                                               keep_alive=True, readiness=READY))
    assert first["executor"]["type"] == "local" and "kept_declaration_problem" not in first, first
    (service,) = _kept_view(drive)["services"]
    declaration = declaration_path(drive, "producer", service["launch_id"])
    recorded = declaration.read_bytes()
    assert json.loads(recorded)["outputs"] == ["report.txt"] and json.loads(recorded)["before_outputs"]
    for repeat in ({}, {"outputs": ["decoy.txt"]}):  # outputs omitted, then different ones: the launch started once
        again = json.loads(services._start_service(ctx, name="reporter", cmd=cmd, cwd=str(workspace), keep_alive=True,
                                                   **repeat))
        assert again["note"] == "already_running" and again["outputs"] == ["report.txt"], again
        assert declaration.read_bytes() == recorded, "a repeated start must not rewrite the running launch's declaration"
    assert not declaration_path(drive, "producer", service["launch_id"], owed=False).exists(), "nor write a second one"
    try:
        assert [item["lifecycle"] for item in stop_task_services(ctx)] == ["kept"]
        write_task_result(drive, "producer", "completed")
        _queue_view(drive)
        go.write_text("go", encoding="utf-8")
        _wait_report(workspace, REPORT)
        _wait_ended(drive, service["launch_id"])
        receipt = stop_kept_service(drive, service["launch_id"], reason="collect the report it left", actor="owner:test")
        assert receipt["outcome"] == "not_found" and receipt["ok"] is True, receipt
        assert receipt["outputs"]["state"] == "captured" and receipt["outputs"]["registered"] is True, receipt
        assert Path(registered_task_artifact(drive, "producer", "report.txt")["path"]).read_bytes() == REPORT
        assert not declaration.exists(), "a complete capture consumes it"
    finally:
        services._stop_service(ctx, name="reporter")


def test_ended_kept_service_can_still_save_an_aged_call_wire_output(tmp_path, monkeypatch):
    from ouroboros import maintenance_retirement as retirement, subagent_worktrees, task_status
    from tests.test_server_maintenance_housekeeping import _call_result, _wire

    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    ctx, workspace = _executor_ctx(tmp_path, task_id="producer")
    (tmp_path / "system").mkdir(exist_ok=True)
    drive, go = tmp_path / "data", tmp_path / "go"
    target = _wire(drive, 'producer')
    original = target.read_bytes()
    cmd = [sys.executable, str(_writer(tmp_path)), str(go)]
    started = json.loads(services._start_service(ctx, name="reporter", cmd=cmd, cwd=str(workspace),
                                                 outputs=[str(target)], keep_alive=True, readiness=READY))
    try:
        assert started["executor"]["type"] == "local" and "kept_declaration_problem" not in started, started
        record = workspace_executor._SERVICES["producer:reporter"]
        local_proc = record.local_proc
        assert local_proc is not None and local_proc.pid == int(started['backend_pid'])
        (service,) = _kept_view(drive)["services"]
        launch_id = service["launch_id"]
        assert [item["lifecycle"] for item in stop_task_services(ctx)] == ["kept"]
        _call_result(drive, 'producer')
        go.write_text("go", encoding="utf-8")
        _wait_report(workspace, REPORT)
        assert local_proc.wait(timeout=_PATIENCE) == 0  # reap this child before proving its PID is gone
        _wait_ended(drive, launch_id)
        _queue_view(drive)
        assert subagent_worktrees._task_proven_over(
            'producer', drive, lambda task: task_status.task_has_live_queue_ownership(drive, task))
        assert registered_task_artifact(drive, 'producer', target.name) is None
        assert maintenance.run_job(drive, retirement.JOB)['state'] == 'done'
        assert maintenance_jobs.job(drive, retirement.JOB)['call_wire_waiting'] == ['producer']
        assert target.read_bytes() == original
        receipt = stop_kept_service(drive, launch_id, reason="save call wire output", actor="owner:test")
        assert receipt['outcome'] == 'not_found' and receipt['outputs']['state'] == 'captured', receipt
        assert not declaration_path(drive, 'producer', launch_id).exists()
        assert Path(registered_task_artifact(drive, 'producer', target.name)['path']).read_bytes() == original
        assert maintenance.run_job(drive, retirement.JOB)['state'] == 'done' and target.read_bytes() == original
        assert 'call_wire_waiting' not in maintenance_jobs.job(drive, retirement.JOB)
    finally:
        services._stop_service(ctx, name="reporter")


def test_a_true_new_launch_declares_its_own_outputs_and_the_old_launchs_debt_stands(tmp_path, monkeypatch):
    """A start after the old launch exited is a new launch: its declaration is its own; the old one, still owed, is
    not overwritten and can still be captured."""
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    ctx, workspace = _executor_ctx(tmp_path, task_id="producer")
    (tmp_path / "system").mkdir(exist_ok=True)
    drive, first_go, second_go = tmp_path / "data", tmp_path / "go-1", tmp_path / "go-2"
    script = _writer(tmp_path)
    json.loads(services._start_service(ctx, name="reporter", cmd=[sys.executable, str(script), str(first_go)],
                                       cwd=str(workspace), outputs=["report.txt"], keep_alive=True, readiness=READY))
    (old,) = _kept_view(drive)["services"]
    old_path = declaration_path(drive, "producer", old["launch_id"])
    old_bytes = old_path.read_bytes()
    first_go.write_text("go", encoding="utf-8")
    _wait_report(workspace, REPORT)
    _wait_ended(drive, old["launch_id"])
    new_cmd = [sys.executable, str(script), str(second_go)]
    second = json.loads(services._start_service(ctx, name="reporter", cmd=new_cmd, cwd=str(workspace), keep_alive=True,
                                                outputs=["other.txt"], readiness=READY))
    try:
        assert second.get("note") != "already_running", second
        by_id = {item["launch_id"]: item for item in _kept_view(drive)["services"]}
        new_id = next(launch for launch in by_id if launch != old["launch_id"])
        assert by_id[old["launch_id"]]["state"] == "capture_owed" and old_path.read_bytes() == old_bytes
        assert json.loads(declaration_path(drive, "producer", new_id).read_text(encoding="utf-8"))["outputs"] == ["other.txt"]
    finally:
        second_go.write_text("go", encoding="utf-8")
        services._stop_service(ctx, name="reporter")
    receipt = stop_kept_service(drive, old["launch_id"], reason="the first report", actor="owner:test")
    assert receipt["ok"] is True and receipt["outputs"]["state"] == "captured", receipt
    assert Path(registered_task_artifact(drive, "producer", "report.txt")["path"]).read_bytes() == REPORT


def test_the_kept_readers_cost_what_is_owed_not_the_installations_history(tmp_path):
    """Hot reads (the Runtime fact's inventory and every retirement's gate) enumerate only outstanding declarations:
    finished tasks, their logs and no-output declarations (beside the logs, in child drives too) cost them nothing."""
    from ouroboros.launch_custody import kept_services

    counted = {}
    for history in (3, 60):
        data = tmp_path / f"k{history:03d}"
        for index in range(history):  # what an installation's past leaves behind, on the layouts the old scan walked
            task = f"task-{index:04d}"
            child = data / "state" / "headless_tasks" / task / "data"
            for root in (data, child, data / "task_drives" / task):
                (root / "services" / task).mkdir(parents=True, exist_ok=True)
                (root / "services" / task / "preview.log").write_text("done\n", encoding="utf-8")
                declaration_path(root, task, f"launch-{index:032x}", owed=False).write_text(
                    json.dumps({"schema": 1, "launch_id": f"launch-{index:032x}", "task_id": task, "outputs": []}),
                    encoding="utf-8")
        owed = declaration_path(data, "producer", "launch-" + "a" * 32)
        owed.parent.mkdir(parents=True)
        owed.write_text(json.dumps({"schema": 1, "launch_id": "launch-" + "a" * 32, "task_id": "producer", "cwd": str(data),
                                    "outputs": ["report.txt"], "name": "reporter"}), encoding="utf-8")
        with CostMeter(data) as meter:
            tagged("read", lambda: (owed_declarations(data), kept_services(data),
                                    owed_output_hold(data, data / "task_drives" / "task-0001")))
        counted[history] = meter.snapshot("read")["counts"]
    small, large = counted[3], counted[60]
    for key in ("scandir", "listdir", "dir_entries", "open", "json_loads"):
        assert small.get(key, 0) == large.get(key, 0), (key, small, large)
    assert len(owed_declarations(data)) == 1


def test_one_retirement_pass_reads_the_kept_debts_once(tmp_path, monkeypatch):
    """Every candidate of a pass reads the same selection: the drive walk and the scratch passes' cost is one read of
    what is owed, not one per candidate (the first gate; an actual move re-reads under its own lock)."""
    calls = []
    real = kept.owed_declarations
    monkeypatch.setattr(kept, "owed_declarations", lambda root: calls.append(root) or real(root))
    data = tmp_path / "data"
    outputs = []
    for index in range(3):
        task = f"task-{index}"
        drive = data / "task_drives" / task
        drive.mkdir(parents=True)
        write_task_result(data, task, "completed")
        out = declaration_path(data, task, f"launch-{index:032x}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"schema": 1, "launch_id": f"launch-{index:032x}", "task_id": task, "cwd": str(drive),
                                   "outputs": ["report.txt"]}), encoding="utf-8")
        outputs.append(out)
    settled = headless.prune_task_drives(data, retention_days=0, now=time.time() + 60, live=lambda _task: False)
    assert all(row.get("reason") == "kept_service_capture_owed" for row in settled["skipped"]), settled
    assert len(calls) == 1, "the first gate of every drive shares the pass's one read"
    calls.clear()
    task_custody.remove_custody_trash(data)
    release_finished_scratch(data, OVER)
    assert len(calls) == 2, "one read each, however many entries or notes the pass finds"


def test_owed_outputs_in_an_allocated_scratch_wait_for_their_capture_and_then_release(tmp_path, monkeypatch):
    """A real kept service of an external workspace writes its declared report into the session scratch allocated for
    the task and exits; the task is proven over. The custody pass and the trash remover keep the scratch and its
    record with the visible hold, Storage says why, and the retried capture still has the bytes; only then does the
    next pass release it. The control captures first: release is not delayed by a debt that was paid."""
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    data, scratch = _started(tmp_path)  # task-1's allocated scratch; its row is already terminal
    (tmp_path / "system").mkdir()
    ctx = ToolContext(repo_dir=tmp_path / "system", drive_root=data, task_id="task-1", workspace_root=scratch,
                      workspace_mode="external")
    go = tmp_path / "go"
    started = json.loads(services._start_service(ctx, name="reporter", cmd=[sys.executable, str(_writer(tmp_path)), str(go)],
                                                 cwd=str(scratch), outputs=["report.txt"], keep_alive=True, readiness=READY))
    assert "kept_declaration_problem" not in started and started["cwd_root"] == "active_workspace", started
    (service,) = _kept_view(data)["services"]
    declaration = declaration_path(data, "task-1", service["launch_id"])
    try:
        assert [item["lifecycle"] for item in stop_task_services(ctx)] == ["kept"]
        go.write_text("go", encoding="utf-8")
        _wait_report(scratch, REPORT)
        _wait_ended(data, service["launch_id"])

        # The custody pass over the finished task: nothing is handed to the trash, the hold is said.
        passed = release_finished_scratch(data, OVER)
        assert passed["released"] == [] and passed["errors"] == [], passed
        assert [row["class"] for row in passed["holds"]] == ["kept_service_capture_owed"], passed
        assert (scratch / "report.txt").read_bytes() == REPORT and _record(data).exists()
        records = {row["key"]: row for row in session_scratch.scratch_records(data, OVER)}
        assert records["snap-1"]["hold"] == "kept_service_capture_owed", records

        # The drive's settlement moves the record into the trash whole (this hold is about the scratch, not the
        # drive): the remover keeps the scratch and hands its record to its own entry, the rest of the drive goes.
        settled = task_custody.settle_child_drive(data, "task-1", data / "task_drives" / "task-1", live=OVER,
                                                  admission_rollback=True)
        assert settled["status"] == "removed", settled
        monkeypatch.setattr(maintenance, "JOBS", {"custody_trash": maintenance.JOBS["custody_trash"]})
        assert maintenance.run_job(data, "custody_trash")["state"] == "done"
        job = maintenance_jobs.job(data, "custody_trash")
        [hold] = job["holds"]
        assert hold["class"] == "kept_service_capture_owed" and str(scratch.parent) in hold["example"], hold
        assert (scratch / "report.txt").read_bytes() == REPORT, "the owed bytes outlive the release"
        [entry] = (data / "state" / "custody_trash").iterdir()
        assert entry.name.startswith("task-1+scratch-"), entry

        # The retried capture sees the original bytes, then the debt is paid and the next pass releases the scratch.
        receipt = stop_kept_service(data, service["launch_id"], reason="collect the report", actor="owner:test")
        assert receipt["ok"] is True and receipt["outputs"]["state"] == "captured", receipt
        artifact = registered_task_artifact(data, "task-1", "report.txt")
        assert Path(artifact["path"]).read_bytes() == REPORT and not declaration.exists()
        assert maintenance.run_job(data, "custody_trash")["state"] == "done"
        assert not scratch.exists() and maintenance_jobs.job(data, "custody_trash")["holds"] == []
    finally:
        services._stop_service(ctx, name="reporter")


def test_capturing_first_lets_the_same_scratch_release_at_once(tmp_path, monkeypatch):
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    data, scratch = _started(tmp_path)
    (tmp_path / "system").mkdir()
    ctx = ToolContext(repo_dir=tmp_path / "system", drive_root=data, task_id="task-1", workspace_root=scratch,
                      workspace_mode="external")
    go = tmp_path / "go"
    json.loads(services._start_service(ctx, name="reporter", cmd=[sys.executable, str(_writer(tmp_path)), str(go)],
                                       cwd=str(scratch), outputs=["report.txt"], keep_alive=True, readiness=READY))
    (service,) = _kept_view(data)["services"]
    go.write_text("go", encoding="utf-8")
    _wait_report(scratch, REPORT)
    _wait_ended(data, service["launch_id"])
    receipt = stop_kept_service(data, service["launch_id"], reason="collect it first", actor="owner:test")
    assert receipt["ok"] is True and receipt["outputs"]["state"] == "captured", receipt
    passed = release_finished_scratch(data, OVER)
    assert passed["holds"] == [] and len(passed["released"]) == 1, passed
    assert task_custody.remove_custody_trash(data)["removed"] == 1 and not scratch.exists()
    assert Path(registered_task_artifact(data, "task-1", "report.txt")["path"]).read_bytes() == REPORT


def test_a_local_launch_is_one_row_under_its_declaration_id_and_stops_by_that_id(tmp_path, monkeypatch):
    """The real start, Activity and Stop agree on one id, from two custody records on POSIX or one Job on Windows."""
    from ouroboros.owned_shutdown import owned_records

    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    ctx, workspace = _executor_ctx(tmp_path, task_id="producer")
    (tmp_path / "system").mkdir(exist_ok=True)
    drive = tmp_path / "data"
    cmd = [sys.executable, "-c", f"import pathlib,time; pathlib.Path('report.txt').write_bytes({REPORT!r}); "
                                 "print('READY', flush=True); time.sleep(60)"]
    try:
        started = json.loads(services._start_service(ctx, name="writer", cmd=cmd, cwd=str(workspace),
                                                    outputs=["report.txt"], keep_alive=True, readiness=READY))
        assert started["executor"]["type"] == "local" and started["ready"], started
        record = workspace_executor._SERVICES[started["service_id"]]
        proc, path = record.local_proc, record.durable_record_path
        launch_id = started["launch_id"]
        (service,) = _kept_view(drive)["services"]
        assert service["launch_id"] == launch_id and launch_id.startswith("launch-")
        assert (service["backend"], service["state"], service["pid"]) == ("local_executor", "running", proc.pid)
        declaration = declaration_path(drive, "producer", launch_id)
        assert declaration.is_file() and proc.poll() is None
        if sys.platform == "win32":
            from ouroboros.platform_process_target import held_launch

            assert path is None and held_launch(launch_id) is proc and proc._launch_job.members() > 0
            assert [(entry["kind"], entry["record_id"]) for entry in owned_records(drive)] == [("supervised", launch_id)]
        else:
            assert path is not None and path.is_file()
            assert workspace_executor._recorded_launch(workspace_executor._load_process_record(path))
        receipt = stop_kept_service(drive, launch_id, reason="stop by Activity id", actor="owner:test")
        assert receipt["launch_id"] == launch_id and receipt["outcome"] == "stopped" and receipt["ok"], receipt
        assert proc.poll() is not None, "Stop must prove exit before returning; this child has no request to exit itself"
        assert _kept_view(drive)["services"] == [] and not declaration.exists()
        assert Path(registered_task_artifact(drive, "producer", "report.txt")["path"]).read_bytes() == REPORT
        if sys.platform == "win32":
            assert proc._launch_job.settled
        else:
            assert not path.exists(), "the POSIX executor record was retired too"
    finally:
        services._stop_service(ctx, name="writer")


def test_windows_activity_stop_keeps_legacy_launch_without_job_proof(tmp_path, monkeypatch):
    """A legacy executor-only record still lists its launch, but a Stop must not treat its PID as a Job. Its home
    ledger holds no row of that launch, so no saved count reaches it either: it stays unknown (§9), never signalled."""
    launch_id, pid = "launch-" + "d" * 32, 2**31 - 1  # no OS process represents this fixture
    monkeypatch.setattr(workspace_executor, "IS_WINDOWS", True)
    monkeypatch.setattr(process_custody, "IS_WINDOWS", True)
    monkeypatch.setattr(workspace_executor, "_process_command_sha256", lambda _: "")
    signals = []  # a stop's worker thread would swallow a raise: any native signal fails the last assertion

    def cannot_signal(*args, **_kwargs):
        signals.append(args)

    monkeypatch.setattr(workspace_executor, "_kill_host_pid", cannot_signal)
    monkeypatch.setattr(platform_layer, "kill_pid_tree", cannot_signal)
    monkeypatch.setattr(platform_layer, "kill_process_group_id", cannot_signal)
    path = workspace_executor._register_process(tmp_path, {
        "record_type": "service", "executor_type": "local", "service_id": "producer:legacy", "task_id": "producer",
        "name": "legacy", "host_pid": pid, "keep_alive": True, "scope_marker": "OURO_LAUNCH_SCOPE_" + "d" * 32,
    })
    (service,) = _kept_view(tmp_path)["services"]
    assert service["launch_id"] == launch_id and service["state"] == "unknown"
    receipt = stop_kept_service(tmp_path, launch_id, reason="no Job here", actor="owner:test")
    assert receipt["outcome"] == "not_confirmed" and not receipt["ok"], receipt
    assert receipt["outputs"]["state"] == "not_attempted"
    assert path.exists() and [row["launch_id"] for row in _kept_view(tmp_path)["services"]] == [launch_id]
    assert signals == []


LEGACY_ROW = {"pid": 2**31 - 1, "scope_marker": "OURO_LAUNCH_SCOPE_" + "e" * 32, "purpose": "service:legacy",
              "scope": "session", "owner_task": "producer", "ts": "2026-10-01T00:00:00+00:00"}  # no OS process


def _physical_rows(drive):
    return [json.loads(line) for line in process_custody.ledger_path(drive).read_text(encoding="utf-8").splitlines()]


def _sweep_pass(monkeypatch, home, row, ticks, homes=None):
    """One sweep's (or Update fence's) pass over a launch no server here holds, at this kernel's ``ticks``."""
    from ouroboros import launch_custody
    from ouroboros import platform_process_target as jobs

    monkeypatch.setattr(jobs, "uptime_ms", lambda: ticks)
    return launch_custody._settle_or_anchor(home, row, time.monotonic() + 1.0, {}, {} if homes is None else homes)


@pytest.mark.skipif(sys.platform != "win32", reason="GetTickCount64 is this proof's Windows reading")
def test_this_kernels_tick_count_reads_as_an_ordinary_account_and_never_counts_down():
    """The native reading every saved count and proof rests on: no privilege, no process, no wall clock."""
    from ouroboros import platform_process_target as jobs

    first, second = jobs.uptime_ms(), jobs.uptime_ms()
    assert type(first) is int and type(second) is int and 0 < first <= second < 2**64, (first, second)


def test_a_legacy_kept_row_saves_its_count_once_renews_only_above_twice_and_only_a_smaller_count_settles_it(
        tmp_path, monkeypatch):
    """No PID, session, deadline or wall clock proves a Windows launch ended: its home row keeps a tick count read
    after its birth, a larger one only above twice its largest, and only a later kernel's smaller count settles it."""
    from ouroboros.utils import append_jsonl

    append_jsonl(process_custody.ledger_path(tmp_path), LEGACY_ROW)
    for ticks in (None, 1000, 1000, 1500, 2000, 2001):  # unread saves nothing; equal or up to twice proves nothing
        assert _sweep_pass(monkeypatch, tmp_path, LEGACY_ROW, ticks) is None
    assert [row.get("uptime_ms") for row in _physical_rows(tmp_path)] == [None, 1000, 2001]
    assert {row["ts"] for row in _physical_rows(tmp_path)} == {LEGACY_ROW["ts"]}  # Activity's since: the launch's
    proof = _sweep_pass(monkeypatch, tmp_path, LEGACY_ROW, 2000)  # below its largest sample: a later boot began
    assert proof["windows_job_settled"] is True and proof["uptime_ms"] == 2001 and _physical_rows(tmp_path)[-1] == proof


@pytest.mark.parametrize("saved", [True, "1000", -1, 1.5, 2**64], ids=["bool", "text", "negative", "float", "huge"])
def test_a_malformed_saved_count_is_never_renewed_or_taken_for_a_proof(tmp_path, monkeypatch, saved):
    from ouroboros.utils import append_jsonl

    append_jsonl(process_custody.ledger_path(tmp_path), {**LEGACY_ROW, "uptime_ms": saved})
    for ticks in (0, 2**64 - 1):  # every count ``GetTickCount64`` can return
        assert _sweep_pass(monkeypatch, tmp_path, LEGACY_ROW, ticks) is None
    assert len(_physical_rows(tmp_path)) == 1


def test_a_count_is_never_appended_over_a_row_written_since_its_pass_read_nor_for_a_launch_its_home_lacks(
        tmp_path, monkeypatch):
    """Compare-and-append: a settled row another writer appended after this pass read its home stays last. A launch
    its home ledger does not hold gets no count without a verified executor source: a bare row stays unknown, never
    signalled (§9)."""
    from ouroboros import launch_custody
    from ouroboros.utils import append_jsonl

    settled = {**LEGACY_ROW, "windows_job_settled": True}
    append_jsonl(process_custody.ledger_path(tmp_path), LEGACY_ROW)
    homes = {}
    process_custody.latest_launch_row(tmp_path.resolve(), LEGACY_ROW, homes)  # this pass's one read of its home
    append_jsonl(process_custody.ledger_path(tmp_path), settled)
    assert _sweep_pass(monkeypatch, tmp_path, LEGACY_ROW, 1000, homes) is None
    elsewhere = {**LEGACY_ROW, "scope_marker": "OURO_LAUNCH_SCOPE_" + "f" * 32}
    assert _sweep_pass(monkeypatch, tmp_path, elsewhere, 1000) is None
    assert launch_custody.stop_windows_kept(tmp_path, elsewhere, time.monotonic() + 1.0) is None
    assert _physical_rows(tmp_path) == [LEGACY_ROW, settled]


@pytest.fixture
def windows_legacy_service(tmp_path, monkeypatch):
    from ouroboros import owned_shutdown
    from ouroboros import platform_process_target as jobs

    ticks, signals = [1000], []
    monkeypatch.setattr(jobs, "uptime_ms", lambda: ticks[0])
    monkeypatch.setattr(jobs, "_ENDED_JOBS", frozenset())
    monkeypatch.setattr(jobs, "inside_worker_job", lambda: False)
    monkeypatch.setattr(jobs, "held_launch", lambda _: None)
    monkeypatch.setattr(jobs, "held_launches", lambda: ())
    monkeypatch.setattr(workspace_executor, "IS_WINDOWS", True)
    monkeypatch.setattr(process_custody, "IS_WINDOWS", True)
    monkeypatch.setattr(workspace_executor, "_process_command_sha256", lambda _: "")

    def unexpected_signal(*args, **kwargs):
        signals.append((args, kwargs))  # a shutdown wrapper may catch a signal helper's exception

    monkeypatch.setattr(workspace_executor, "_kill_host_pid", unexpected_signal)
    for owner in (platform_layer, workspace_executor):
        monkeypatch.setattr(owner, "kill_pid_tree", unexpected_signal)
        monkeypatch.setattr(owner, "kill_process_group_id", unexpected_signal)
    monkeypatch.setattr(process_custody, "kill_process_group_id", unexpected_signal)
    monkeypatch.setattr(owned_shutdown, "_exit_proven", lambda _: pytest.fail("a leader alone is not proof"))

    def register(home=tmp_path, *, marker=LEGACY_ROW["scope_marker"], name="legacy"):
        path = workspace_executor._register_process(home, {
            "record_type": "service", "executor_type": "local", "service_id": f"producer:{name}",
            "task_id": "producer", "name": name, "host_pid": LEGACY_ROW["pid"], "keep_alive": True,
            "scope_marker": marker, "host_birth": "win-filetime:1234",
        })
        assert path is not None
        return path, workspace_executor._load_process_record(path)

    yield ticks, register
    assert signals == []


@pytest.mark.parametrize("paired", [True, False], ids=["paired", "executor-only"])
@pytest.mark.parametrize("forked", [False, True], ids=["root", "forked"])
@pytest.mark.parametrize("early", [False, True], ids=["delayed", "early"])
def test_the_windows_full_sweep_preserves_old_kept_service_exit_until_the_update_stop_consumes_it(
        tmp_path, monkeypatch, windows_legacy_service, paired, forked, early):
    """The installation sweep appends to the launch's home; only a sweep of that home compacts it."""
    from ouroboros import owned_shutdown, utils

    ticks, register = windows_legacy_service
    home = tmp_path / "state" / "headless_tasks" / "fixture" / "data" if forked else tmp_path
    path, stored = register(home)
    old = {**workspace_executor._launch_row(stored), "ts": stored["created_at"]}
    launch = process_custody.custody_record_id(old)
    if paired:
        assert utils.append_jsonl(process_custody.ledger_path(home), old)
        assert owned_shutdown.record_ledgered_process(home, old)
    assert process_custody.reap_orphaned_processes(tmp_path) == []
    anchored = {**old, "uptime_ms": 1000}
    history = [old, anchored] if paired and forked else [anchored]
    assert _physical_rows(home) == history
    assert process_custody._read_ledger_strict(home) == (True, [anchored])
    assert process_custody.quiesce_custodied_services(tmp_path, timeout_sec=0) == (False, [f"kept_service:{launch}"])
    assert _physical_rows(home) == history  # same count adds nothing and cannot prove exit
    ticks[0] = 999
    proof_at = "2026-12-14T00:00:00+00:00"
    monkeypatch.setattr(utils, "utc_now_iso", lambda: proof_at)
    proof = {**anchored, "windows_job_settled": True, "ts": proof_at}
    proved_history = history + [proof] if forked else [proof]
    if early:
        assert process_custody.quiesce_custodied_services(tmp_path, timeout_sec=0) == (True, [])
        assert _physical_rows(home) == proved_history
        ticks[0] = 9000  # the early fence must have saved proof; the sweep no longer sees a smaller count
    assert process_custody.reap_orphaned_processes(tmp_path) == []
    assert _physical_rows(home) == proved_history
    readable, latest = process_custody._read_ledger_strict(home)
    assert readable and latest == [proof] and latest[0]["windows_job_settled"] is True
    if forked:
        assert process_custody._read_ledger_strict(tmp_path) == (True, [])  # never copy child proof to root
    assert path.is_file()
    [entry] = owned_shutdown.owned_records(tmp_path)
    assert entry["record_id"] == path.stem and Path(entry["drive_root"]) == home.resolve()
    ticks[0] = 9000  # by now either producer must have saved the proof
    assert process_custody.reap_orphaned_processes(home) == [] and _physical_rows(home) == [proof]
    # Use Update's service stop and ledger fence, both from the installation, even for a forked service.
    [receipt] = services.kill_all_services(tmp_path, wait=True, include_keep_alive=True)
    assert receipt["service_id"] == stored["service_id"] and receipt["state"] == "stopped", receipt
    assert receipt["cleanup_dispatched"] is True and not path.exists()
    assert owned_shutdown.owned_records(tmp_path) == []
    assert process_custody.quiesce_custodied_services(tmp_path, timeout_sec=0) == (True, [])
    assert process_custody.reap_orphaned_processes(home) == [] and _physical_rows(home) == []


@pytest.mark.parametrize("control", ["different-launch", "conflict", "unmarked", "malformed", "read-failed", "write-failed"])
def test_windows_legacy_sweep_and_update_leave_unverified_or_new_service_records_owed(
        tmp_path, monkeypatch, windows_legacy_service, control):
    from ouroboros import owned_shutdown, utils

    ticks, register = windows_legacy_service
    path, stored = register()
    row = workspace_executor._launch_row(stored)
    ledger = process_custody.ledger_path(tmp_path)
    assert utils.append_jsonl(ledger, {**row, "uptime_ms": 1000})
    ticks[0] = 999
    if control == "different-launch":
        newer, new_record = register(marker="OURO_LAUNCH_SCOPE_" + "c" * 32, name="new-service")  # same numeric PID
    elif control == "conflict":
        assert utils.append_jsonl(ledger, {**row, "pid": row["pid"] - 1, "uptime_ms": 1000})
    elif control == "unmarked":
        path.write_text(json.dumps({**stored, "scope_marker": ""}), encoding="utf-8")
        assert utils.append_jsonl(ledger, {**row, "scope_marker": "", "windows_job_settled": True})
    elif control == "malformed":
        path.write_text("{bad json", encoding="utf-8")
    elif control == "read-failed":
        read_text = Path.read_text

        def unreadable(candidate, *args, **kwargs):
            if candidate == path:
                raise PermissionError("executor record is unavailable")
            return read_text(candidate, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", unreadable)
    else:
        append = utils.append_jsonl
        monkeypatch.setattr(utils, "append_jsonl", lambda target, value, **kw: False
                            if target == ledger and value.get("windows_job_settled") is True else append(target, value, **kw))
    assert process_custody.reap_orphaned_processes(tmp_path) == []
    assert process_custody.quiesce_custodied_services(tmp_path, timeout_sec=0)[0] is False
    if control == "different-launch":
        receipts = services.kill_all_services(tmp_path, wait=True, include_keep_alive=True)
        assert {r["name"]: r["state"] for r in receipts} == {"legacy": "stopped", "new-service": "cleanup_pending"}
        assert not path.exists() and workspace_executor._load_process_record(newer) == new_record
        assert {entry["record_id"] for entry in owned_shutdown.owned_records(tmp_path)} == {newer.stem}
        new_launch = process_custody.custody_record_id(workspace_executor._launch_row(new_record))
        assert process_custody.quiesce_custodied_services(tmp_path, timeout_sec=0) == (
            False, [f"kept_service:{new_launch}"])
    else:
        [entry] = owned_shutdown.owned_records(tmp_path)
        assert not owned_shutdown._stop_executor_record(tmp_path, entry, time.monotonic() + 1)
        assert path.exists()
        if control in ("conflict", "write-failed"):
            assert all(r.get("windows_job_settled") is not True for r in _physical_rows(tmp_path))


@pytest.mark.parametrize("torn", [False, True], ids=["whole", "torn"])
def test_a_torn_ledger_line_keeps_every_windows_kept_row_while_the_sweep_still_reaps_the_rest(
        tmp_path, monkeypatch, windows_legacy_service, torn):
    """The sweep reads its own ledger leniently: an ordinary dead row still leaves and unread bytes stay. An unread
    line may be a kept launch's later row, so no kept row leaves past it, a settled one included; the Update fence
    reads strictly (§9)."""
    from ouroboros import utils

    settled = {**LEGACY_ROW, "uptime_ms": 1000, "windows_job_settled": True}
    dead = {"pid": 2**31 - 2, "pgid": 0, "scope": "task", "purpose": "old"}  # no OS process
    asked = []
    for owner in (process_custody, platform_layer):  # a synthetic PID is never asked of this host
        monkeypatch.setattr(owner, "pid_is_alive", lambda pid: asked.append(pid) or False)
    ledger = process_custody.ledger_path(tmp_path)
    for row in (settled, dead):
        assert utils.append_jsonl(ledger, row)
    tail = json.dumps({**LEGACY_ROW, "uptime_ms": 2000}).encode()[:-9] if torn else b""
    with ledger.open("ab") as stream:
        stream.write(tail)
    first_line = ledger.read_bytes().splitlines(keepends=True)[0]
    assert process_custody.reap_orphaned_processes(tmp_path) == []
    assert ledger.read_bytes() == (first_line + tail if torn else b"")
    assert set(asked) <= {dead["pid"], LEGACY_ROW["pid"]}
    assert process_custody.quiesce_custodied_services(tmp_path, timeout_sec=0) == (
        (False, ["custody_ledger:unreadable"]) if torn else (True, []))


def test_reset_and_a_candidates_holds_read_the_sweeps_selection_of_a_forked_executor_only_launch(
        tmp_path, monkeypatch, windows_legacy_service):
    """Reset, a candidate's transfer and its cached hold read the selection the sweep and the Update fence read: an
    indexed executor-only launch of a forked drive is held until its home proves the end, and a conflicting row of
    the same launch holds it again, a cached negative answer included (§9)."""
    from ouroboros import body_candidate
    from ouroboros.utils import append_jsonl
    from supervisor.state_initialization import _process_blockers

    ticks, register = windows_legacy_service
    _path, stored = register(tmp_path / "state" / "headless_tasks" / "fixture" / "data")
    write_task_result(tmp_path, "producer", "completed")

    def holds():  # a candidate is held as unknown (-1), never by a saved PID
        return (_process_blockers(tmp_path), set(body_candidate.live_lineage_processes(tmp_path, "producer")),
                set(body_candidate.lineage_hold_probe(tmp_path)("producer")))

    assert holds() == (["processes_unconfirmed:1"], {-1}, {-1})
    assert process_custody.reap_orphaned_processes(tmp_path) == []  # its home row keeps this kernel's count
    ticks[0] = 999  # a later boot's smaller count: the launch ended
    assert holds() == ([], set(), set())
    probe = body_candidate.lineage_hold_probe(tmp_path)
    assert probe("producer") == []  # this pass keeps its read
    conflict = {**workspace_executor._launch_row(stored), "pid": LEGACY_ROW["pid"] - 1}
    assert append_jsonl(process_custody.ledger_path(tmp_path), conflict)
    assert holds() == (["processes_unconfirmed:2"], {-1}, {-1})
    assert set(probe("producer")) == {-1}  # a negative answer reads the selection again


@pytest.mark.parametrize("conflict", ["owner", "task-scope", "daemon-scope", "none"])
@pytest.mark.parametrize("source", ["executor", "supervised"])
def test_a_kept_launch_its_stores_give_two_owners_is_unknown_to_both_and_a_matching_settled_row_releases_it(
        tmp_path, monkeypatch, windows_legacy_service, source, conflict):
    """Task A's own record (an indexed executor or a supervised copy) and the same home's settled row under the same
    marker naming task B: neither proves the other's launch, so A's and B's candidates, Reset, the Update fence and the
    sweep all keep it unknown. The same settled row naming A settles it for everyone (§9)."""
    from ouroboros import body_candidate, launch_custody, owned_shutdown
    from ouroboros.utils import append_jsonl
    from supervisor.state_initialization import _process_blockers

    _ticks, register = windows_legacy_service
    if source == "executor":
        _path, stored = register()
        launch_row = {**workspace_executor._launch_row(stored), "ts": stored["created_at"]}
    else:
        launch_row = LEGACY_ROW
        assert owned_shutdown.record_ledgered_process(tmp_path, launch_row)
    non_kept = conflict.endswith("-scope")
    owner = "producer" if conflict == "none" else "other"
    selected = {**launch_row, "owner_task": owner, "uptime_ms": 1000, "windows_job_settled": True}
    if non_kept:
        selected["scope"] = conflict.removesuffix("-scope")
        if selected["scope"] == "daemon":  # even if a retained-root reader reports this PID, Reset cannot spare it
            monkeypatch.setattr(process_custody, "spared_daemon_roots", lambda _: {selected["pid"]})
        monkeypatch.setattr(process_custody, "_fingerprint_matches", lambda _: False)
        monkeypatch.setattr(process_custody, "measured_identity_mismatch", lambda _: {})
        monkeypatch.setattr(process_custody, "_service_group_survives_leader", lambda _: False)
        monkeypatch.setattr(platform_layer, "pid_provably_gone", lambda _: True)
        for provider in (process_custody, platform_layer):
            monkeypatch.setattr(provider, "pid_is_alive", lambda _: False)
    ledger = process_custody.ledger_path(tmp_path)
    assert append_jsonl(ledger, selected)
    for task in ("producer", "other"):
        write_task_result(tmp_path, task, "completed")
    launch = process_custody.custody_record_id(launch_row)
    held = {task: set(body_candidate.live_lineage_processes(tmp_path, task)) for task in ("producer", "other")}
    if conflict == "none":
        assert held == {"producer": set(), "other": set()} and _process_blockers(tmp_path) == []
        return
    assert held == {"producer": {-1}, "other": {-1}}  # unknown to both owners, never a saved PID
    assert set(body_candidate.lineage_hold_probe(tmp_path)("producer")) == {-1}
    assert launch_custody.unsettled_rows(tmp_path, {"other"}) == [(selected, "unknown")]
    assert launch_custody.unsettled_rows(tmp_path, {"unrelated"}) == []
    assert _process_blockers(tmp_path) == ["processes_unconfirmed:1"]
    kind = "custody_ownership:unknown" if non_kept else "kept_service"
    before = ledger.read_bytes()
    assert process_custody.quiesce_custodied_services(tmp_path, timeout_sec=0) == (False, [f"{kind}:{launch}"])
    assert process_custody.reap_orphaned_processes(tmp_path) == []
    assert ledger.read_bytes() == before


@pytest.mark.parametrize("state", ["matches", "other-owner", "other-scope", "other-generation",
                                   "missing-stamp", "ledger-unreadable", "unpublished"])
def test_the_passive_held_job_sweep_only_publishes_its_own_stamped_launch(
        tmp_path, monkeypatch, windows_legacy_service, state):
    from types import SimpleNamespace

    from ouroboros import launch_custody, owned_shutdown
    from ouroboros import platform_process_target as jobs
    from ouroboros.utils import append_jsonl

    home = tmp_path.resolve()
    row = {**LEGACY_ROW, "scope_birth": "win-filetime:1234", "server_job": "A", "session_id": "A"}
    launch = process_custody.custody_record_id(row)
    latest = {**row, "uptime_ms": 1000, **{
        "other-owner": {"owner_task": "other"}, "other-scope": {"scope": "task"},
        "other-generation": {"server_job": "B", "session_id": "B"},
    }.get(state, {})}
    ledger = process_custody.ledger_path(home)
    if state != "unpublished":
        assert append_jsonl(ledger, latest)
        assert owned_shutdown.record_ledgered_process(home, latest)
    if state == "ledger-unreadable":
        with ledger.open("ab") as stream:
            stream.write(b"{torn")
    proc = SimpleNamespace(_publication_pending=False, _settlement_published=False,
                           _kept_root=home, _kept_drive=home, _consumer=None,
                           _launch_job=SimpleNamespace(members=lambda: 0, settled=True))
    if state not in ("missing-stamp", "unpublished"):
        proc._ouroboros_custody = row
    held = {launch: proc}
    monkeypatch.setattr(jobs, "_LAUNCHES", held)
    monkeypatch.setattr(jobs, "held_launch", held.get)
    monkeypatch.setattr(jobs, "held_launches", lambda: tuple(held.items()))
    before = ledger.read_bytes() if ledger.exists() else b""
    launch_custody.retire_settled_jobs(home)
    if state == "matches":
        assert [{k: v for k, v in last.items() if k != "ts"} for last in _physical_rows(home)[1:]] == [
            {k: v for k, v in {**latest, "windows_job_settled": True}.items() if k != "ts"}]
        assert held == {} and owned_shutdown.owned_records(home, strict=True) == []
    elif state == "unpublished":
        assert held == {} and not ledger.exists()
    else:
        assert held == {launch: proc} and not proc._settlement_published
        assert ledger.read_bytes() == before and len(owned_shutdown.owned_records(home, strict=True)) == 1


def test_a_windows_launch_whose_home_another_installation_owns_is_owed_and_that_home_is_never_read_or_written(
        tmp_path, monkeypatch, windows_legacy_service):
    """An ownership record copied with this data may name another installation's drive. That ledger would be its
    launch's only proof: it is never read for one here, never locked or written; the launch stays owed (§9)."""
    from ouroboros import install_identity, launch_custody, owned_shutdown
    from supervisor.state_initialization import _process_blockers

    other, own = tmp_path / "other", tmp_path / "own"
    for root in (other, own):
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
        install_identity.initialize_install()
    home = other / "state" / "headless_tasks" / "fixture" / "data"
    ledger = process_custody.ledger_path(home)
    ledger.parent.mkdir(parents=True)
    ledger.write_bytes(json.dumps({**LEGACY_ROW, "uptime_ms": 1000, "windows_job_settled": True}).encode() + b"\n")
    launch, copy = process_custody.custody_record_id(LEGACY_ROW), {k: v for k, v in LEGACY_ROW.items() if k != "ts"}
    owned_shutdown.owned_processes_path(own).write_text(json.dumps({"schema_version": 1, "records": {launch: {
        "record_id": launch, "kind": "supervised", "host_pid": copy["pid"], "birth": "", "purpose": copy["purpose"],
        "scope": "session", "owner_task": "producer", "drive_root": str(home), "record_path": str(ledger),
        "ledger_entry": copy, "stop_requested_at": None, "unconfirmed_since": None}}}), encoding="utf-8")

    def tree():
        return {path: path.read_bytes() if path.is_file() else None for path in other.rglob("*")}

    before, reads, read = tree(), [], process_custody._read_ledger_records
    monkeypatch.setattr(process_custody, "_read_ledger_records",
                        lambda drive, **kw: reads.append(Path(drive).resolve()) or read(drive, **kw))
    custody = launch_custody.read_custody(own, every_drive=True, windows_legacy=True)
    assert [row for row in custody.rows if id(row) in custody.unknown] == [copy] == custody.rows
    assert _process_blockers(own) == ["processes_unconfirmed:1"]
    assert process_custody.reap_orphaned_processes(own) == []
    assert process_custody.quiesce_custodied_services(own, timeout_sec=0) == (False, [f"kept_service:{launch}"])
    assert not launch_custody._append_kept_row(home, copy, {**copy, "uptime_ms": 1}, time.monotonic() + 1.0)
    assert [record["record_id"] for record in owned_shutdown.owned_records(own)] == [launch]
    assert not [path for path in reads if path == other.resolve() or other.resolve() in path.parents]
    assert tree() == before


def test_an_update_fence_held_by_a_kept_service_names_the_owners_next_step_and_its_limit(monkeypatch):
    from ouroboros.gateway import control

    def error(blockers):
        response = control._fence_failure(blockers)
        body = json.loads(response.body)
        assert response.status_code == 409
        assert body["reason"] == "update_writer_fence_blocked"
        assert body["restart_required"] is True and body["blockers"] == blockers
        return body["error"]

    service = "kept_service:launch-" + "a" * 32
    group = "kept_services:unconfirmed: a member runs"
    in_flight = "kept_start_in_flight"
    mixed = [in_flight, service, group]
    monkeypatch.setattr(process_custody, "IS_WINDOWS", False)
    plain = error([service])
    assert "Activity" not in plain and "Restart in Windows" not in plain
    assert error(mixed) == plain
    monkeypatch.setattr(process_custody, "IS_WINDOWS", True)
    held = error([service])
    assert held.startswith(plain)
    assert "Activity › Background, use Stop if offered" in held
    assert "If every affected service is confirmed stopped, restart Ouroboros before retrying" in held
    assert "Otherwise choose Restart in Windows (not Shut down with Fast Startup) and reopen Ouroboros promptly" in held
    assert "can confirm a stop only if the new uptime is below the service's saved uptime" in held
    assert "Other blockers may still keep the operation from completing" in held and error(mixed) == held
    for other in (["custody_service:7"], [in_flight], [group], [in_flight, group]):
        assert error(other) == plain


def test_unreadable_owed_declaration_does_not_release_its_producers_scratch(tmp_path, monkeypatch):
    """A temporary declaration read failure cannot turn an outstanding capture into disposable scratch."""
    data, scratch = _started(tmp_path)
    report = scratch / "report.txt"
    report.write_bytes(REPORT)
    declaration = declaration_path(data, "task-1", "launch-" + "e" * 32)
    declaration.parent.mkdir(parents=True)
    declaration.write_text(json.dumps({"schema": 1, "task_id": "task-1", "outputs": ["report.txt"],
                                        "cwd": str(scratch)}), encoding="utf-8")
    read = Path.read_text

    def unavailable(path, *args, **kwargs):
        if path == declaration:
            raise OSError("temporary declaration read failure")
        return read(path, *args, **kwargs)

    try:
        with monkeypatch.context() as failed_read:
            failed_read.setattr(Path, "read_text", unavailable)
            with pytest.raises(KeptDeclarationUnreadable):
                release_finished_scratch(data, OVER)
            with pytest.raises(KeptDeclarationUnreadable):
                task_custody.remove_custody_trash(data)
            assert report.exists() and report.read_bytes() == REPORT
    finally:
        # This test manufactured the debt and has no live service; retire only this fixture.
        declaration.unlink(missing_ok=True)
        release_finished_scratch(data, OVER)
        task_custody.remove_custody_trash(data)


def _declare_in_outstanding(data, task, launch, body):
    path = declaration_path(data, task, launch)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body) if not isinstance(body, str) else body, encoding="utf-8")
    return path


def _read_fails(context, declaration):
    """Only this declaration's read fails, and only inside ``context``: the temporary case the operations must survive."""
    read = Path.read_text

    def unavailable(path, *args, **kwargs):
        if path == declaration:
            raise OSError("temporary declaration read failure")
        return read(path, *args, **kwargs)

    context.setattr(Path, "read_text", unavailable)


def test_a_kept_service_in_another_tasks_scratch_keeps_its_bytes_while_its_declaration_is_unreadable(tmp_path, monkeypatch):
    """The service runs and writes in another task's allocated scratch, so no owner fact of that scratch names the debt;
    only the declaration does. While it cannot be read the retirement stops at its own error boundary and no source bytes
    are released, in either task's scratch. Readable again, the same launch id captures the original bytes into the
    producer's store with nothing run again, and then the ordinary passes release both scratches."""
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    data, own = _started(tmp_path)
    _other_data, other = _started(tmp_path, task_id="task-2")
    (tmp_path / "system").mkdir()
    ctx = ToolContext(repo_dir=tmp_path / "system", drive_root=data, task_id="task-1", workspace_root=other,
                      workspace_mode="external")
    go = tmp_path / "go"
    started = json.loads(services._start_service(ctx, name="reporter", cmd=[sys.executable, str(_writer(tmp_path)), str(go)],
                                                 cwd=str(other), outputs=["report.txt"], keep_alive=True, readiness=READY))
    assert "kept_declaration_problem" not in started and started["cwd_root"] == "active_workspace", started
    (service,) = _kept_view(data)["services"]
    declaration = declaration_path(data, "task-1", service["launch_id"])
    try:
        assert [item["lifecycle"] for item in stop_task_services(ctx)] == ["kept"]
        go.write_text("go", encoding="utf-8")
        _wait_report(other, REPORT)
        _wait_ended(data, service["launch_id"])
        with monkeypatch.context() as failed_read:
            _read_fails(failed_read, declaration)
            with pytest.raises(KeptDeclarationUnreadable):
                release_finished_scratch(data, OVER)
            with pytest.raises(KeptDeclarationUnreadable):
                task_custody.remove_custody_trash(data)
            view = _kept_view(data)
            assert [(row["launch_id"], row["state"]) for row in view["services"]] == [(service["launch_id"], "capture_owed")]
            assert (other / "report.txt").read_bytes() == REPORT and (own / "env" / "pyvenv.cfg").exists()
            assert _record(data).exists() and _record(data, "task-2").exists(), "neither record was handed on"

        receipt = stop_kept_service(data, service["launch_id"], reason="the declaration reads again", actor="owner:test")
        assert receipt["outcome"] == "not_found" and receipt["ok"] is True, receipt
        assert receipt["outputs"]["state"] == "captured", receipt
        artifact = registered_task_artifact(data, "task-1", "report.txt")
        assert Path(artifact["path"]).read_bytes() == REPORT and not declaration.exists()
        assert len(_kept_view(data)["services"]) == 0, "the capture ran nothing again"
        released = release_finished_scratch(data, OVER)
        assert released["holds"] == [] and released["errors"] == [] and sorted(released["released"]) == sorted(
            [str(_record(data).parent), str(_record(data, "task-2").parent)]), released
        task_custody.remove_custody_trash(data)
        assert not own.exists() and not other.exists()
    finally:
        services._stop_service(ctx, name="reporter")


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="needs a directory the OS refuses this process")
@pytest.mark.parametrize("level", ["outstanding", "producer"])
def test_a_debt_directory_that_cannot_be_listed_stops_the_retirement(tmp_path, level):
    """``Path.glob`` drops a refused directory, so a retirement would read "no debts" and free what they name. The listing
    is strict: each operation stops at its own error boundary with the ``PermissionError`` and the source stays; once it
    can be listed again nothing needs repair and the debt still holds what it names."""
    from ouroboros.tools.services import prune_service_logs

    data, scratch = _started(tmp_path)
    (scratch / "report.txt").write_bytes(REPORT)
    launch = "launch-" + "a" * 32
    declaration = _declare_in_outstanding(data, "producer", launch, {"schema": 1, "launch_id": launch, "task_id": "producer",
                                                                      "cwd": str(scratch), "outputs": ["report.txt"]})
    refused = declaration.parent if level == "producer" else declaration.parent.parent
    refused.chmod(0)
    try:
        for read in (lambda: owed_declarations(data), lambda: unconsumed_declaration(data, launch),
                     lambda: release_finished_scratch(data, OVER), lambda: task_custody.remove_custody_trash(data),
                     lambda: prune_service_logs(data, retention_days=0, now=time.time() + 1)):
            with pytest.raises(PermissionError):
                read()
        assert (scratch / "report.txt").read_bytes() == REPORT and _record(data).exists()
        from ouroboros.launch_custody import kept_services

        view = kept_services(data)
        assert view["complete"] is False and "custody could not be read" in view["note"], view
        receipt = stop_kept_service(data, launch, reason="while it is refused", actor="owner:test")
        assert receipt["outcome"] == "unknown" and "custody could not be read: PermissionError" in receipt["detail"], receipt
    finally:
        refused.chmod(0o700)
    assert [path for path, _declaration in owed_declarations(data)] == [declaration]
    assert unconsumed_declaration(data, launch)[1] == "producer"
    held = release_finished_scratch(data, OVER)
    assert held["released"] == [] and [row["class"] for row in held["holds"]] == ["kept_service_capture_owed"], held
    declaration.unlink()
    assert release_finished_scratch(data, OVER)["released"] == [str(_record(data).parent)]
    task_custody.remove_custody_trash(data)
    assert not scratch.exists()


def test_a_readable_debt_holds_only_what_it_names_and_an_unrelated_scratch_releases(tmp_path):
    """The normal case stays exact: no directory yet is no debt; a readable debt holds the scratch it names, and another
    finished task's scratch goes in the same pass."""
    data, held_scratch = _started(tmp_path)
    assert owed_declarations(data) == []
    _other_data, free = _started(tmp_path, task_id="task-2")
    launch = "launch-" + "b" * 32
    _declare_in_outstanding(data, "task-1", launch, {"schema": 1, "launch_id": launch, "task_id": "task-1",
                                                     "cwd": str(held_scratch), "outputs": ["report.txt"]})
    passed = release_finished_scratch(data, OVER)
    assert passed["released"] == [str(_record(data, "task-2").parent)] and passed["errors"] == [], passed
    assert [row["class"] for row in passed["holds"]] == ["kept_service_capture_owed"], passed
    task_custody.remove_custody_trash(data)
    assert not free.exists() and held_scratch.exists()


def test_an_unreadable_declaration_keeps_a_drive_at_the_settlements_own_error_boundary(tmp_path):
    """The settlement names why it kept the drive; with the declaration gone the same drive settles."""
    data = tmp_path / "data"
    drive = data / "task_drives" / "task-1"
    drive.mkdir(parents=True)
    seed_result(data, "task-1", {"status": "completed"})
    declaration = _declare_in_outstanding(data, "retry-1", "launch-" + "c" * 32, "{ not json")
    settled = task_custody.settle_child_drive(data, "task-1", drive, live=OVER, admission_rollback=True)
    assert settled["status"] == "retained" and settled["reason"] == "custody_error: KeptDeclarationUnreadable", settled
    assert drive.is_dir()
    declaration.unlink()
    settled = task_custody.settle_child_drive(data, "task-1", drive, live=OVER, admission_rollback=True)
    assert settled["reason"] != "custody_error: KeptDeclarationUnreadable", settled


def test_an_unreadable_declaration_keeps_every_copy_its_read_decides(tmp_path, monkeypatch):
    """A delegated snapshot's own proof fails closed; a body candidate's verdict raises to its pass's boundary."""
    from ouroboros import body_candidate, delegate_custody, owner_keep, subagent_worktrees

    data = tmp_path / "data"
    _declare_in_outstanding(data, "task-1", "launch-" + "e" * 32, "{ not json")
    monkeypatch.setattr(subagent_worktrees, "_task_proven_over", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(owner_keep, "is_kept", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(delegate_custody, "custody_log_unreadable", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(delegate_custody, "open_snapshot_ids", lambda *_args, **_kwargs: set())

    for task in ("task-1", "task-2"):  # whoever's copy it is: the debts are not known whole
        entry = {"snapshot_id": f"snap-{task}", "task_id": task, "path": str(tmp_path / f"copy-{task}")}
        assert not subagent_worktrees.snapshot_released(entry, set(), data_dir=data, live=OVER)
    with pytest.raises(KeptDeclarationUnreadable):
        body_candidate._capture_owed({"path": str(tmp_path / "body"), "task_id": "task-2"}, data)


MALFORMED = [
    {"schema": 1, "launch_id": "L", "task_id": "task-1", "outputs": []},  # empty outputs in the outstanding directory
    {"schema": 1, "launch_id": "L", "task_id": "task-1"},  # no outputs, no working directory
    {"schema": 1, "launch_id": "L", "task_id": "task-1", "outputs": ["report.txt"]},  # outputs, no working directory
    {"schema": 1, "launch_id": "L", "task_id": "task-1", "cwd": "/nowhere", "outputs": "report.txt"},  # not a list
    {"schema": 1, "launch_id": "L", "task_id": "task-1", "cwd": 7, "outputs": ["report.txt"]},  # not a path
    ["a", "list"],
]


@pytest.mark.parametrize("malformed", MALFORMED, ids=["empty-outputs", "no-outputs", "no-cwd", "outputs-string", "cwd-number",
                                                      "not-a-mapping"])
def test_anything_malformed_in_the_outstanding_directory_stops_the_retirement_and_stays_owed(tmp_path, malformed):
    """Only a start naming outputs writes this directory, so a mapping there that cannot say what it holds is damage,
    not "owes nothing" (a true no-output declaration lies beside its log): the retirement stops, retention keeps and
    counts it, the inventory lists it and a capture refuses to read it, each by its existing path."""
    from ouroboros.tools.services import prune_service_logs

    data, scratch = _started(tmp_path)
    (scratch / "report.txt").write_bytes(REPORT)
    launch = "launch-" + "f" * 32
    if isinstance(malformed, dict):
        malformed = {**malformed, "launch_id": launch}
    declaration = _declare_in_outstanding(data, "task-1", launch, malformed)
    for read in (lambda: owed_declarations(data), lambda: release_finished_scratch(data, OVER),
                 lambda: task_custody.remove_custody_trash(data)):
        with pytest.raises(KeptDeclarationUnreadable):
            read()
    assert (scratch / "report.txt").read_bytes() == REPORT and declaration.exists() and _record(data).exists()

    assert [row["launch_id"] for row in _kept_view(data)["services"]] == [launch]
    report = prune_service_logs(data, retention_days=0, now=time.time() + 1)
    assert declaration.exists() and report["capture_owed"] == [launch], report
    captured = capture_kept_service_outputs(data, "task-1", launch, actor="owner:test", reason="try the damaged one")
    assert captured["state"] == "unavailable" and declaration.exists(), captured
    declaration.unlink()
    assert release_finished_scratch(data, OVER)["released"] == [str(_record(data).parent)]
    task_custody.remove_custody_trash(data)
    assert not scratch.exists()
