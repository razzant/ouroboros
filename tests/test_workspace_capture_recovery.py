"""Capture-required completion survives custody contention without replaying work."""

import json
import shutil
import subprocess
import sys
import threading
import zipfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import headless, obligations
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.task_status import effective_task_result
from ouroboros.test_evidence import diagnostic_directory, write_record
from tests._store_shared import release_store_handles, result_signature, unreadable_result
from tests._workspace_git import git_repository
from tests.test_terminal_file_boundary import (  # noqa: F401 -- shared finite worker/reaper fixtures
    file_recovery,
    terminal_context,
    worker,
)


@contextmanager
def _busy_custody(root, task_id):
    """Hold the real publication lock in another thread; barriers, no timed race."""
    from ouroboros.task_custody import task_custody_lock

    acquired, release = threading.Event(), threading.Event()
    errors = []

    def hold():
        try:
            with task_custody_lock(root, task_id) as locked:
                assert locked
                acquired.set()
                assert release.wait(60), "custody test did not release its publisher"
        except BaseException as exc:
            errors.append(exc)
            acquired.set()

    thread = threading.Thread(target=hold)
    thread.start()
    try:
        assert acquired.wait(60) and not errors
        yield
    finally:
        release.set()
        thread.join(60)
        assert not thread.is_alive() and not errors


def _consumers(root, task_id, expected):
    """Use the actual tool and HTTP handlers in process, with no listening port."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.tasks import api_task_get, api_tasks_list
    from ouroboros.tools.control_task_results import _wait_for_task

    before = result_signature(root, task_id)
    ctx = SimpleNamespace(task_id="observer", drive_root=root, budget_drive_root=root, task_metadata={})
    answer = _wait_for_task(ctx, task_id, timeout_sec=0)
    assert ("Task wait completed" in answer) is (expected == "completed"), answer
    app = Starlette(routes=[Route("/api/tasks", api_tasks_list), Route("/api/tasks/{task_id}", api_task_get)])
    app.state.drive_root = root
    with TestClient(app) as client:
        listing, detail = client.get("/api/tasks"), client.get(f"/api/tasks/{task_id}")
    assert listing.status_code == detail.status_code == 200
    listed = next(row for row in listing.json()["tasks"] if row["task_id"] == task_id)
    assert listed["status"] == detail.json()["status"] == expected
    assert result_signature(root, task_id) == before, "status consumers must not perform capture"
    evidence = diagnostic_directory(root / "capture-evidence", "workspace-capture")
    with (evidence / "consumers.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"expected": expected, "wait_task": answer,
                                 "task_list": listed, "task_detail": detail.json()}) + "\n")
    print(json.dumps({"consumer_status": expected, "wait": answer.splitlines()[0],
                      "list_status": listed["status"], "detail_status": detail.json()["status"]}))


@pytest.mark.parametrize("kind", ["custody", "mail"])
def test_publication_lock_preserves_os_failure_without_claiming_contention(tmp_path, monkeypatch, kind):
    import errno
    from ouroboros import task_custody
    from tests._shared import full_disk_at

    write_task_result(tmp_path, "lock-owner", "running", result="untouched")
    before = result_signature(tmp_path, "lock-owner")
    lock = getattr(task_custody, f"task_{kind}_lock")
    with monkeypatch.context() as failure:
        full_disk_at(failure, f".{kind}.lock")
        with pytest.raises(task_custody.CustodyBusy) as caught:
            with lock(tmp_path, "lock-owner", timeout_sec=0):
                pytest.fail("the lock was not taken")
        assert caught.value.errno == errno.ENOSPC and "lock-owner" in str(caught.value)
        assert "contention" not in str(caught.value)
    assert result_signature(tmp_path, "lock-owner") == before
    with lock(tmp_path, "lock-owner", timeout_sec=0) as acquired:
        assert acquired


@pytest.fixture
def promoted(worker, file_recovery, tmp_path_factory, monkeypatch):  # noqa: F811
    from ouroboros.agent import OuroborosAgent
    from ouroboros.agent_task_pipeline import _store_task_result
    from supervisor import events, workers
    from supervisor import queue as task_queue
    from tests._budget_pause_exact_helpers import _install_fresh_supervisor_memory

    _install_fresh_supervisor_memory(monkeypatch)
    ctx, slot, pushed, jobs, returned = file_recovery
    root, tid = worker.root, "prepared"
    ctx.DRIVE_ROOT = root
    running = ctx.RUNNING.pop(tid)
    slot.busy_task_id = None
    task_queue.init(root)
    pending = []
    for module in (task_queue, workers):
        monkeypatch.setattr(module, "DRIVE_ROOT", root)
        monkeypatch.setattr(module, "PENDING", pending)
        monkeypatch.setattr(module, "RUNNING", ctx.RUNNING)
    monkeypatch.setattr(workers, "REPO_DIR", root.parent / "repo")
    monkeypatch.setattr(workers, "_broadcast_task_named", lambda *_a: None)
    ctx.PENDING = pending
    ctx.enqueue_task = lambda task: pending.append(task) or task
    ctx.persist_queue_snapshot = lambda **_kw: True
    ctx.load_state = lambda: {"owner_chat_id": 1}
    workspace = git_repository(tmp_path_factory.mktemp("capture-workspace") / "workspace", unborn=True)
    (workspace / "answer.txt").write_text("The completed workspace work.\n", encoding="utf-8")
    fork_attempts = []

    def failed_fork(*args, **kwargs):
        fork_attempts.append(args[1])
        raise OSError("test fork storage unavailable")

    with monkeypatch.context() as promotion:
        promotion.setattr(headless, "prepare_task_drive", failed_fork)
        # Toolchain probing is unrelated; the capture below reads the real unborn Git tree.
        promotion.setattr("ouroboros.workspace_admission.bounded_workspace_preflight",
                          lambda *_a: {"git": {"head": "(unborn)"}})
        admitted = events._handle_promote_chat_to_task({
            "task_id": tid, "routing_token": "capture-admission", "chat_id": 1,
            "objective": "Write the report", "workspace_root": str(workspace),
        }, ctx)
    assert admitted["status"] == "scheduled", admitted
    assert fork_attempts == [tid] and len(pending) == 1
    assert not pending[0].get("drive_root"), "exercise the canonical fallback after fork failure"
    assert not load_task_result(root, tid).get("artifact_status")
    worker.task.clear()
    worker.task.update(pending.pop(), _attempt=3)
    ctx.RUNNING[tid] = running
    slot.busy_task_id = tid
    ctx.RUNNING[tid]["task"] = worker.task
    ctx.RUNNING[tid]["worker_id"] = 0
    ctx.WORKERS.clear()
    ctx.WORKERS[0] = slot
    env = SimpleNamespace(drive_root=root, repo_dir=workspace, drive_path=lambda rel: root / rel)
    OuroborosAgent._persist_running_record(SimpleNamespace(env=env), worker.task)
    obligations.drive_started(root, worker.task)
    _store_task_result(env, worker.task, "Authored answer retained.", {"rounds": 1}, {"tool_calls": []})
    # Post-work has ended; this test starts at its ordinary file-publication boundary.
    write_task_result(root, tid, "completed", root_phase_checkpoint={"post_task_synthesis": "completed"})
    worker.events[:] = [{"type": "task_done", "task_id": tid, "status": "completed"}]
    monkeypatch.setattr(headless, "PUBLICATION_LOCK_SEC", 0)
    return SimpleNamespace(root=root, tid=tid, task=worker.task, worker=worker, ctx=ctx,
                           slot=slot, pushed=pushed, jobs=jobs, returned=returned, workspace=workspace)


def _restart_recovery(root):
    """A fresh interpreter has no RUNNING row, in-memory recovery or DutyRest cache."""
    script = """
import json, sys
from pathlib import Path
from ouroboros import headless, obligations
from ouroboros.startup_task_files import recover_terminal_task_files
from ouroboros.task_results import load_task_result
root = Path(sys.argv[1])
headless.PUBLICATION_LOCK_SEC = 0
captures = []
capture = headless.write_workspace_patch_artifacts
def measured(*args, **kwargs):
    captures.append(str(args[0]))
    return capture(*args, **kwargs)
headless.write_workspace_patch_artifacts = measured
reports = [recover_terminal_task_files(root, set()) for _ in range(2)]
print(json.dumps(dict(reports=reports, captures=captures,
    pending=sorted(obligations.members(root, 'pending_drives')),
    result=load_task_result(root, 'prepared'))))
"""
    run = subprocess.run([sys.executable, "-c", script, str(root)], capture_output=True, text=True, check=True)
    observed = json.loads(run.stdout)
    print(json.dumps({"restart": observed, "stderr": run.stderr}))
    return observed


@pytest.mark.parametrize("recovery", ["health", "restart"])
def test_promoted_fork_failure_busy_stamped_completion_recovers_once(promoted, monkeypatch, recovery):
    from ouroboros.store import close_connections_under
    from supervisor import events, task_reaper

    s = promoted
    original = load_task_result(s.root, s.tid)
    assert not original.get("artifact_status")
    captures = []
    capture = headless.write_workspace_patch_artifacts

    def measured(*args, **kwargs):
        captures.append(args[0])
        return capture(*args, **kwargs)

    monkeypatch.setattr(headless, "write_workspace_patch_artifacts", measured)
    with _busy_custody(s.root, s.tid):
        s.worker.run()
        assert s.worker.calls == [s.tid] and not s.worker.crashes
        frames = [s.worker.output.get_nowait() for _ in range(s.worker.output.qsize())]
        # The pooled worker reports its start phase first; the stamped completion follows it.
        assert [row["type"] for row in frames] == ["direct_turn_phase", "task_done"], frames
        frame = frames[-1]
        assert frame["_files_prepared_attempt"] == 3 and frame["worker_id"] == 0
        for row in frames:
            events.dispatch_event(row, s.ctx)
        _consumers(s.root, s.tid, "running")
        print(json.dumps({"stamped_attempt": frame["_files_prepared_attempt"],
                          "running": sorted(s.ctx.RUNNING), "queued_recovery": s.jobs.qsize(),
                          "pending_drives": sorted(obligations.members(s.root, "pending_drives")),
                          "published_statuses": [row.get("status") for row in s.pushed],
                          "captures": len(captures)}))
        assert s.tid in s.ctx.RUNNING and s.slot.busy_task_id == s.tid
        assert s.jobs.qsize() == 1 and not s.pushed
        assert s.tid in obligations.members(s.root, "pending_drives")
        for _ in range(2):
            task_reaper._recover_terminal_files(s.jobs.get_nowait())
            assert s.returned.empty() and not captures
            task_reaper.retry_terminal_file_recoveries()
            assert s.jobs.qsize() == 1, "only the existing health cadence retries"
        _consumers(s.root, s.tid, "running")
        assert not load_task_result(s.root, s.tid).get("artifact_status")
        if recovery == "restart":
            s.ctx.RUNNING.clear()
            s.ctx.WORKERS.clear()
            s.jobs.get_nowait()  # discard the old process's last in-memory job
            close_connections_under(s.root)
            blocked = _restart_recovery(s.root)
            assert blocked["pending"] == [s.tid] and not blocked["captures"]
            assert all(report["unresolved"] == [s.tid] for report in blocked["reports"])
    if recovery == "restart":
        recovered = _restart_recovery(s.root)
        assert len(recovered["captures"]) == 1
        assert recovered["reports"][0]["recovered"] == [s.tid]
        assert recovered["reports"][1]["recovered"] == [] and recovered["pending"] == []
    else:
        task_reaper._recover_terminal_files(s.jobs.get_nowait())
        events.dispatch_event(s.returned.get_nowait(), s.ctx)
        task_reaper.retry_terminal_file_recoveries()
        assert s.jobs.empty() and len(captures) == 1
        assert s.tid not in s.ctx.RUNNING and s.slot.busy_task_id is None
        assert s.pushed[-1]["status"] == "completed"
    result = load_task_result(s.root, s.tid)
    assert result["artifact_status"] == "ready_with_changes"
    assert result["result"] == original["result"]
    assert result["outcome_axes"]["objective"] == original["outcome_axes"]["objective"]
    assert result["outcome_axes"]["review"] == original["outcome_axes"]["review"]
    assert result.get("accounted_upper_bound_usd") == original.get("accounted_upper_bound_usd")
    patch = headless.task_artifacts_dir(s.root, s.tid) / "workspace.patch"
    assert "+The completed workspace work." in patch.read_text(encoding="utf-8")
    assert s.tid not in obligations.members(s.root, "pending_drives")
    _consumers(s.root, s.tid, "completed")
    assert s.worker.calls == [s.tid], "file recovery never replays the model"
    evidence = diagnostic_directory(s.root / "capture-evidence", "workspace-capture")
    for name in ("workspace.patch", "workspace_patch.json"):
        shutil.copyfile(patch.parent / name, evidence / name)
    write_record(evidence / "capture.json", {"recovery": recovery, "before": original, "after": result,
                 "capture_count": len(recovered["captures"]) if recovery == "restart" else len(captures),
                 "worker_calls": s.worker.calls, "pending_drives": sorted(obligations.members(s.root, "pending_drives"))})


@pytest.mark.parametrize("rested", [False, True])
def test_startup_prepares_addressed_canonical_pending_capture(tmp_path, monkeypatch, rested):
    """Independent negative control: positive readiness alone cannot repair startup."""
    from ouroboros.startup_task_files import recover_terminal_task_files

    task = {"id": "canonical", "workspace_root": str(tmp_path / "missing-workspace")}
    write_task_result(tmp_path, task["id"], "completed", workspace_root=task["workspace_root"],
                      artifact_status="pending", result="Retained answer")
    if rested:
        from ouroboros.startup_task_files import _drive_stamps

        previous = obligations.DutyRest(tmp_path, "drive_recovery", {
            task["id"]: {"drives": _drive_stamps(tmp_path, task["id"])}})
        previous.wait(task["id"], "child_drive_absent", report={"unresolved": False})
        previous.commit()
    monkeypatch.setattr(headless, "PUBLICATION_LOCK_SEC", 0)
    with _busy_custody(tmp_path, task["id"]):
        for _ in range(2):
            report = recover_terminal_task_files(tmp_path, set())
            assert report["unresolved"] == [task["id"]]
            assert task["id"] in obligations.members(tmp_path, "pending_drives")
    report = recover_terminal_task_files(tmp_path, set())
    assert report["recovered"] == [task["id"]]
    row = load_task_result(tmp_path, task["id"])
    assert row["artifact_status"] == "failed", "missing workspace cannot be a successful capture"
    assert row["artifact_error"] and row["result"] == "Retained answer"
    assert row["artifact_bundle"]["status"] == "failed"
    assert recover_terminal_task_files(tmp_path, set())["recovered"] == []
    _consumers(tmp_path, task["id"], "completed")


@pytest.mark.parametrize("artifact_status,ready", [
    (None, False), ("", False), ("pending", False),
])
def test_readers_share_positive_capture_finality(tmp_path, artifact_status, ready):
    task = {"id": "capture", "workspace_root": str(tmp_path / "workspace")}
    raw = write_task_result(tmp_path, task["id"], "completed", workspace_root=task["workspace_root"],
                            artifact_status=artifact_status, result="Authored answer")
    before = result_signature(tmp_path, task["id"])
    assert headless.terminal_task_files_ready(tmp_path, task, raw) is ready
    effective = effective_task_result(tmp_path, raw, materialize_artifacts=False)
    assert (effective["status"] == "completed") is ready
    assert result_signature(tmp_path, task["id"]) == before
    assert load_task_result(tmp_path, task["id"]).get("artifact_status") == raw.get("artifact_status")
    if artifact_status in {"failed", "missing"}:
        from ouroboros.outcomes import artifact_bundle_from_result, normalize_outcome_axes

        assert artifact_bundle_from_result(effective)["status"] == artifact_status
        assert normalize_outcome_axes(effective)["objective"]["status"] != "pass"


@pytest.mark.parametrize("fields", [
    {},
    {"workspace_root": "/unused", "execution_owner": {"kind": "presence"},
     "metadata": {"presence": {"binding_id": "b"}}},
    {"workspace_root": "/unused", "_is_direct_chat": True},
])
def test_no_capture_exceptions_still_require_terminal_source(tmp_path, monkeypatch, fields):
    task = {"id": "exempt", **fields}
    monkeypatch.setattr(headless, "finalize_task_artifacts", lambda *_a: pytest.fail("exempt capture"))
    for status in ("running", "completed"):
        raw = write_task_result(tmp_path, task["id"], status, result="Own answer", **fields)
        prepared = headless.prepare_terminal_task_files(tmp_path, task)
        assert prepared["terminal_source_present"] is (status == "completed")
        assert headless.terminal_task_files_ready(tmp_path, task, raw) is (status == "completed")
        assert effective_task_result(tmp_path, raw, materialize_artifacts=False)["status"] == status
        assert prepared["error"] == "" if status == "completed" else prepared["error"]
        assert not load_task_result(tmp_path, task["id"]).get("artifact_status")


@pytest.mark.parametrize("metadata,direct", [({"presence": {}}, False), ({"presence": {}, "source": "presence"}, True)])
def test_pooled_owner_requires_capture_even_with_presence_origin(tmp_path, metadata, direct):
    raw = write_task_result(tmp_path, "pooled", "completed", workspace_root=str(tmp_path / "workspace"),
                            metadata=metadata, _is_direct_chat=direct, execution_owner={"kind": "pooled"})
    assert not headless.terminal_task_files_ready(tmp_path, {**raw, "id": "pooled"}, raw)
    assert effective_task_result(tmp_path, raw, materialize_artifacts=False)["status"] == "running"


def test_unreadable_terminal_keeps_membership_and_raw_capture_unknown(tmp_path, monkeypatch):
    from ouroboros.startup_task_files import recover_terminal_task_files

    task = {"id": "unreadable", "workspace_root": str(tmp_path / "workspace")}
    write_task_result(tmp_path, task["id"], "completed", workspace_root=task["workspace_root"], artifact_status="future_status")
    obligations.drive_started(tmp_path, task)
    before = result_signature(tmp_path, task["id"])
    with monkeypatch.context() as fault:
        unreadable_result(fault, task["id"], root=tmp_path)
        fault.setattr(headless, "finalize_task_artifacts", lambda *_a: pytest.fail("unreadable source capture"))
        report = headless.prepare_terminal_task_files(tmp_path, task)
        assert report["terminal_source_present"] is None and report["error"]
        assert task["id"] in obligations.members(tmp_path, "pending_drives")
        report = recover_terminal_task_files(tmp_path, set())
        assert report["unresolved"] == [task["id"]] and report["errors"]
    assert result_signature(tmp_path, task["id"]) == before


def test_workspace_free_child_still_exports_memory_after_adoption(tmp_path, monkeypatch):
    child = headless.prepare_task_drive(tmp_path, "memory", "empty")
    write_task_result(child, "memory", "completed", result="Child answer")
    task = {"id": "memory", "drive_root": str(child), "memory_mode": "empty"}
    monkeypatch.setattr(headless, "write_workspace_patch_artifacts", lambda *_a, **_kw: pytest.fail("workspace-free capture"))
    prepared = headless.prepare_terminal_task_files(tmp_path, task)
    assert prepared["error"] == "" and prepared["terminal_source_present"] is True
    assert prepared["result"]["result"] == "Child answer"
    assert headless.terminal_task_files_ready(tmp_path, task, prepared["result"])
    assert (headless.task_artifacts_dir(tmp_path, "memory") / "memory_export.json").is_file()


def test_actual_presence_task_does_not_capture_its_workspace(tmp_path, monkeypatch):
    from ouroboros.presence_runner import _build_task
    from tests.test_presence_runner import _admission, _event

    task = _build_task(_admission(), _event(), drive_root=tmp_path, staged_files=())
    task["workspace_root"] = str(tmp_path / "unused")
    row = write_task_result(tmp_path, task["id"], "completed", **{k: v for k, v in task.items() if k != "id"})
    monkeypatch.setattr(headless, "finalize_task_artifacts", lambda *_a: pytest.fail("inline Presence capture"))
    assert headless.prepare_terminal_task_files(tmp_path, task)["error"] == ""
    assert headless.terminal_task_files_ready(tmp_path, task, row)
    assert effective_task_result(tmp_path, row, materialize_artifacts=False)["status"] == "completed"


def test_startup_leaves_protected_and_unaddressed_history_untouched(tmp_path, monkeypatch):
    """No migration scan. A later write can re-enroll old work for capture of its then-current tree."""
    from ouroboros import store
    from ouroboros.startup_task_files import recover_terminal_task_files

    for tid in ("protected", "historical"):
        write_task_result(tmp_path, tid, "completed", workspace_root=str(tmp_path / "workspace"))
    # Model a row whose old completion already retired membership. Recovery is
    # addressed; a later write can re-enroll this row, but startup does not scan for it.
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("UPDATE tasks SET pending_drive=0 WHERE task_id='historical'")
        txn.delete_row("pending_drives", "historical")
    before = {tid: result_signature(tmp_path, tid) for tid in ("protected", "historical")}
    monkeypatch.setattr(headless, "prepare_terminal_task_files", lambda *_a: pytest.fail("unowned recovery"))
    monkeypatch.setattr("ouroboros.task_results.list_task_results", lambda *_a, **_kw: pytest.fail("history scan"))
    report = recover_terminal_task_files(tmp_path, {"protected"})
    assert report == {"recovered": [], "unresolved": [], "protected": ["protected"], "errors": []}
    assert set(obligations.members(tmp_path, "pending_drives")) == {"protected"}
    assert {tid: result_signature(tmp_path, tid) for tid in before} == before


def test_later_write_reenrolls_history_and_discloses_recovery_time_capture(tmp_path):
    from ouroboros import store
    from ouroboros.startup_task_files import recover_terminal_task_files
    from ouroboros.utils import utc_now_iso

    root, workspace = tmp_path / "data", tmp_path / "workspace"
    git_repository(workspace, unborn=True)
    (workspace / "answer.txt").write_text("The task's original work.\n", encoding="utf-8")
    original = write_task_result(root, "historical", "completed", result="Original answer, unchanged.",
        workspace_root=str(workspace), metadata={"workspace_preflight": {"git": {"head": "(unborn)"}}},
        started_at="2026-01-01T00:00:00Z", completed_at="2026-01-01T00:10:00Z",
        outcome_axes={"execution": {"status": "ok"}, "objective": {"status": "fail"},
                      "review": {"status": "fail", "aggregate_signals": ["FAIL"]}})
    with store.open_store(root, write=True) as txn:
        txn.conn.execute("UPDATE tasks SET pending_drive=0 WHERE task_id='historical'")
        txn.delete_row("pending_drives", "historical")
    assert "historical" not in obligations.members(root, "pending_drives")
    write_task_result(root, "historical", "completed", project_id="later-placement")
    assert "historical" in obligations.members(root, "pending_drives")
    (workspace / "later-unrelated.txt").write_text("Written after that task ended.\n", encoding="utf-8")
    before_capture = utc_now_iso()
    report = recover_terminal_task_files(root, set())
    after_capture = utc_now_iso()
    assert report == {"recovered": ["historical"], "unresolved": [], "protected": [], "errors": []}
    stored = load_task_result(root, "historical")
    assert stored["result"] == original["result"]
    assert stored["outcome_axes"]["objective"] == original["outcome_axes"]["objective"]
    assert stored["outcome_axes"]["review"] == original["outcome_axes"]["review"]
    assert stored["completed_at"] == original["completed_at"]
    artifacts = headless.task_artifacts_dir(root, "historical")
    manifest = json.loads((artifacts / "workspace_patch.json").read_text())
    assert manifest["status"] == "ready_with_changes"
    assert before_capture <= manifest["created_at"] <= after_capture
    assert manifest["created_at"] > stored["completed_at"]
    assert manifest["base_provenance"] == "admission_head"
    assert "Current workspace at capture time" in manifest["base_explanation"]
    assert "later unrelated changes" in manifest["base_explanation"]
    assert "does not attribute authorship" in manifest["base_explanation"]
    assert "later-unrelated.txt" in manifest["untracked_included"]
    assert "+Written after that task ended." in (artifacts / "workspace.patch").read_text(encoding="utf-8")
    assert "historical" not in obligations.members(root, "pending_drives")


@pytest.fixture
def startup_capture(tmp_path, monkeypatch):
    from ouroboros import artifact_directories, workspace_patch_capture
    from tests._workspace_git import git

    root, tid = tmp_path / "data", "recover-once"
    workspace = git_repository(tmp_path / "workspace", unborn=True)
    (workspace / "large.bin").write_bytes(b"old workspace bytes\0" * 16)
    git(workspace, "add", "large.bin")
    task = {"id": tid, "workspace_root": str(workspace), "task_attempt": 1}
    write_task_result(root, tid, "completed", result="Retained answer", artifact_status="pending",
                      workspace_root=str(workspace), task_attempt=1)
    obligations.drive_started(root, task)
    git_calls, zip_calls = [], []
    capture, package = headless.write_workspace_patch_artifacts, artifact_directories._package_directory
    monkeypatch.setattr(workspace_patch_capture, "_PATCH_FILE_REFERENCE_BYTES", 8)
    monkeypatch.setattr(headless, "write_workspace_patch_artifacts",
                        lambda *a, **kw: git_calls.append(a[1]) or capture(*a, **kw))
    monkeypatch.setattr(artifact_directories, "_package_directory",
                        lambda *a, **kw: zip_calls.append(a[5]) or package(*a, **kw))
    return SimpleNamespace(root=root, tid=tid, task=task, workspace=workspace, git=git_calls, zip=zip_calls)


@pytest.mark.parametrize("winner", ["published", "reopened", "cancelled"])
def test_startup_rereads_the_winner_before_opening_the_workspace(startup_capture, monkeypatch, winner):
    from ouroboros import task_custody
    from ouroboros.startup_task_files import recover_terminal_task_files
    from ouroboros.task_store import patch_document

    s = startup_capture
    take_lock, latest = task_custody.task_custody_lock, []

    @contextmanager
    def winner_before_lock(root, task_id, **kwargs):
        if not latest:
            if winner == "published":
                with take_lock(root, task_id, **kwargs) as held:
                    assert held
                    headless._finalize_task_artifacts_locked(root, s.task, task_id)
                row = load_task_result(root, task_id)
                latest.append({item["path"]: Path(item["path"]).read_bytes() for item in row["artifacts"]})
                assert row["artifact_status"] == "ready_with_changes"
                (s.workspace / "large.bin").write_bytes(b"later unrelated bytes\0" * 16)
            else:
                # A row writer wins before startup can obtain custody: do not overwrite its status or bytes.
                changes = ({"task_attempt": 2, "artifact_status": "pending", "status": "running"}
                           if winner == "reopened" else {"status": "cancelled", "artifact_status": "missing"})
                patch_document(root, task_id, lambda row: {**row, **changes})
                latest.append({})
        with take_lock(root, task_id, **kwargs) as held:
            yield held

    monkeypatch.setattr(task_custody, "task_custody_lock", winner_before_lock)
    report = recover_terminal_task_files(s.root, set())
    row = load_task_result(s.root, s.tid)
    assert row["result"] == "Retained answer"
    if winner == "published":
        assert report["recovered"] == [s.tid] and not report["unresolved"]
        assert len(s.git) == len(s.zip) == 1
        assert all(Path(path).read_bytes() == raw for path, raw in latest[0].items())
        archive = next(Path(item["path"]) for item in row["artifacts"] if item["kind"] == "workspace_file_outputs")
        with zipfile.ZipFile(archive) as payload:
            assert payload.read("large.bin") == b"old workspace bytes\0" * 16
        from ouroboros.workspace_capture_result import local_capture

        manifest = headless.current_workspace_manifest(s.root, s.tid, row)
        _, checked, _ = local_capture(s.root, s.tid, effective_task_result(s.root, row), manifest, store_row=row)
        assert checked["status"] == "ready_with_changes" and checked["file_results_carried"] == ["large.bin"]
        _consumers(s.root, s.tid, "completed")
    else:
        assert not s.git and not s.zip
        assert row["status"] == ("running" if winner == "reopened" else "cancelled")
    assert report["unresolved"] == ([s.tid] if winner == "reopened" else [])
    assert (s.tid in obligations.members(s.root, "pending_drives")) is (winner == "reopened")


@pytest.mark.parametrize("source_status,source_attempt", [("completed", 0), ("running", 1)])
def test_startup_requires_its_own_settled_source(startup_capture, monkeypatch, source_status, source_attempt):
    from ouroboros.startup_task_files import recover_terminal_task_files

    s = startup_capture
    child = headless.prepare_task_drive(s.root, s.tid, "empty")
    assert child is not None
    write_task_result(s.root, s.tid, "completed", child_drive_root=str(child))
    write_task_result(child, s.tid, source_status, task_attempt=source_attempt, result="Child source",
                      workspace_root=str(s.workspace))
    monkeypatch.setattr(headless, "write_workspace_patch_artifacts", lambda *a, **kw: pytest.fail("foreign capture"))
    for _ in range(2):  # even after preserving the first pass's late answer and its drive
        report = recover_terminal_task_files(s.root, set())
        assert report["unresolved"] == [s.tid] and not report["recovered"]
        row = load_task_result(s.root, s.tid)
        assert row["task_attempt"] == 1 and row["result"] == "Retained answer"
        assert row["artifact_status"] == "pending"
        assert bool(row.get("late_attempt_results")) is (source_status == "completed")
        assert s.tid in obligations.members(s.root, "pending_drives")


@pytest.mark.parametrize("explicit_debt", [False, True])
def test_startup_uncommitted_capture_is_not_a_receipt(startup_capture, monkeypatch, explicit_debt):
    import errno
    from ouroboros import store
    from ouroboros.startup_task_files import recover_terminal_task_files

    s = startup_capture
    if not explicit_debt:
        with store.open_store(s.root, write=True) as txn:
            txn.delete_row("pending_drives", s.tid)  # the derived flag still names the first save
    write = headless.write_task_result

    def full_disk(root, task_id, status, **fields):
        if "artifact_finalized_at" in fields:
            raise OSError(errno.ENOSPC, "test: publication did not reach the task store")
        return write(root, task_id, status, **fields)

    with monkeypatch.context() as fault:
        fault.setattr(headless, "write_task_result", full_disk)
        report = recover_terminal_task_files(s.root, set())
    assert report["unresolved"] == [s.tid] and not report["recovered"]
    assert len(s.git) == len(s.zip) == 1
    unfinished = load_task_result(s.root, s.tid)
    assert unfinished["artifact_status"] == "pending" and not unfinished.get("artifact_finalized_at")
    with store.open_store(s.root, write=False) as txn:
        debt = txn.get_row("pending_drives", s.tid)
    assert debt["capture_started"] is True and debt.get("capture_only", False) is not explicit_debt
    base = headless.task_artifacts_dir(s.root, s.tid)
    orphan = base / "workspace_patch.json"
    raw = orphan.read_bytes()
    assert json.loads(raw)["status"] == "ready_with_changes"  # a complete manifest alone means nothing
    report = recover_terminal_task_files(s.root, set())
    assert report["recovered"] == [s.tid] and not report["unresolved"]
    assert len(s.git) == len(s.zip) == 2
    row = load_task_result(s.root, s.tid)
    assert headless.current_workspace_manifest(s.root, s.tid, row).parent.parent.resolve() == (base / "captures").resolve()
    assert orphan.read_bytes() == raw
    assert s.tid not in obligations.members(s.root, "pending_drives")


def test_explicit_recapture_needs_a_current_base_pointer_to_rewrite_in_place(startup_capture):
    s = startup_capture
    base = headless.task_artifacts_dir(s.root, s.tid)
    previous = base / "workspace_patch.json"
    previous.write_bytes(b"older manifest, not named by this result\n")
    write_task_result(s.root, s.tid, "completed", artifact_status="ready")
    headless.finalize_task_artifacts(s.root, s.task)
    assert previous.read_bytes() == b"older manifest, not named by this result\n"
    settled = load_task_result(s.root, s.tid)
    assert settled["artifact_status"] == "ready_with_changes"
    assert headless.current_workspace_manifest(s.root, s.tid, settled) != previous


def test_startup_debt_retirement_cannot_use_a_stale_terminal_receipt(tmp_path):
    from ouroboros import store
    from ouroboros.task_store import patch_document

    tid = "reopened-before-retire"
    task = {"id": tid, "workspace_root": str(tmp_path / "workspace"), "task_attempt": 1}
    row = write_task_result(tmp_path, tid, "completed", workspace_root=task["workspace_root"],
                            task_attempt=1, artifact_status="ready_no_changes")
    obligations.drive_started(tmp_path, task)
    with store.open_store(tmp_path, write=False) as txn:
        expected = txn.get_row("pending_drives", tid)
    patch_document(tmp_path, tid, lambda live: {**live, "task_attempt": 2, "status": "running", "artifact_status": "pending"})
    assert not obligations.drive_finished(tmp_path, task, row, recheck=True, expected_debt=expected)
    assert tid in obligations.members(tmp_path, "pending_drives")
    assert load_task_result(tmp_path, tid)["artifact_status"] == "pending"


def test_startup_ready_receipt_cannot_retire_changed_explicit_debt(startup_capture, monkeypatch):
    from ouroboros import store
    from ouroboros.startup_task_files import recover_terminal_task_files

    s = startup_capture
    headless.finalize_task_artifacts(s.root, s.task)
    finish = obligations.drive_finished

    def handoff(root, task, row, **kw):
        obligations.drive_started(root, {**task, "child_drive_root": str(root / "task_drives" / s.tid)})
        return finish(root, task, row, **kw)

    monkeypatch.setattr(obligations, "drive_finished", handoff)
    report = recover_terminal_task_files(s.root, set())
    assert report["unresolved"] == [s.tid]
    with store.open_store(s.root, write=False) as txn:
        assert txn.get_row("pending_drives", s.tid)["child_drive_root"] == str(s.root / "task_drives" / s.tid)
    assert len(s.git) == len(s.zip) == 1


def test_startup_capture_folds_receipt_once_and_late_review_still_revises_it(startup_capture, monkeypatch):
    from ouroboros import subagent_metrics, swarm_receipt, swarm_receipt_sources
    from ouroboros.startup_task_files import recover_terminal_task_files

    s = startup_capture
    initial = swarm_receipt.publish(s.root, s.tid)
    scans, original = [], swarm_receipt_sources.tree_inputs
    monkeypatch.setattr(swarm_receipt_sources, "tree_inputs",
                        lambda *a, **kw: scans.append(a[1]) or original(*a, **kw))
    assert recover_terminal_task_files(s.root, set())["recovered"] == [s.tid]
    assert scans == [s.tid]  # same input starts with a receipt; former prepare + publish folded twice
    assert load_task_result(s.root, s.tid)["swarm_receipt"] == initial
    assert not recover_terminal_task_files(s.root, set())["recovered"] and scans == [s.tid]
    subagent_metrics.publish(s.root, {"task_id": s.tid, "root_task_id": s.tid, "producer_id": "review:late", "actor": {
        "id": "review:late", "task_id": s.tid, "kind": "review", "terminal": True, "end": "2026-10-22T00:00:09Z"}})
    # Late publish has its own suffix and direct refresh paths. The boot budget
    # is above; here the contract is that the late actor reaches the receipt.
    late = load_task_result(s.root, s.tid)["swarm_receipt"]
    assert late["revision"] > initial["revision"]
    assert any(actor["id"] == "review:late" and actor["terminal"] for actor in late["actor_intervals"])


def _legacy_files(s):
    """Produce real legacy files, then model a recovered result whose publication is not recorded."""
    from ouroboros import store
    from ouroboros.task_store import patch_document

    headless.finalize_task_artifacts(s.root, s.task)
    row = load_task_result(s.root, s.tid)
    assert row["artifact_status"] == "ready_with_changes"
    files = {Path(item["path"]): Path(item["path"]).read_bytes() for item in row["artifacts"]}
    assert any(p.suffix == ".zip" for p in files)
    def lose_publication(current):
        for key in ("artifact_status", "artifact_bundle", "artifact_error", "artifact_finalized_at", "artifacts"):
            current.pop(key, None)
        return {**current, "workspace_mode": "external"}

    patch_document(s.root, s.tid, lose_publication)
    with store.open_store(s.root, write=True) as txn:
        txn.delete_row("pending_drives", s.tid)
    assert s.tid in obligations.members(s.root, "pending_drives")  # only the derived flag remains
    (s.workspace / "large.bin").write_bytes(b"not from the earlier work\0" * 20)
    s.git.clear()
    s.zip.clear()
    return files


@pytest.mark.parametrize("child_state", ["canonical", "adopted", "retired", "export_fails"])
def test_startup_shows_older_shared_files_without_certifying_a_capture(startup_capture, monkeypatch, child_state):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.tasks import api_task_artifact, api_task_get
    from ouroboros.startup_task_files import recover_terminal_task_files
    from ouroboros.tools.subagent_integration import _locate_child_patch

    s = startup_capture
    if child_state == "export_fails":
        (s.workspace / "notes.txt").write_bytes(b"text\n")  # below the fixture's file-reference threshold
    previous = _legacy_files(s)
    if child_state != "canonical":
        child = headless.prepare_task_drive(s.root, s.tid, "empty")
        assert child is not None
        write_task_result(child, s.tid, "completed", result="Retained answer", task_attempt=1,
                          workspace_root=str(s.workspace), workspace_mode="external")
        copied = headless.adopt_child_drive(s.root, child, s.tid)
        assert copied["artifact_status"] == "finalizing" and copied["child_status"] == "completed"
        if child_state == "retired":
            assert not copied.get("child_drive_root") and not copied.get("drive_root")
            assert copied["headless_child_drive_root"] == str(child)
            release_store_handles(child)
            shutil.rmtree(child)
    absent = next(path for path in previous if path.name.endswith(".manifest.json"))
    absent.unlink()
    del previous[absent]
    export_failed = child_state == "export_fails"
    with monkeypatch.context() as fault:
        if export_failed:
            def export_fails(*_args):
                raise OSError(f"cannot read {child / 'private-memory'}")
            fault.setattr(headless, "build_memory_export", export_fails)
        assert recover_terminal_task_files(s.root, set())["recovered"] == [s.tid]
    stored = load_task_result(s.root, s.tid)
    assert stored["status"] == "completed" and stored["result"] == "Retained answer"
    assert stored["artifact_status"] == "missing" and "not captured again" in stored["artifact_error"]
    assert ("memory export could not be saved" in stored["artifact_error"]) is export_failed
    assert str(s.root) not in stored["artifact_error"]
    assert not s.git and not s.zip
    assert s.tid not in obligations.members(s.root, "pending_drives")
    with pytest.raises(FileNotFoundError, match="historical captures remain available"):
        headless.current_workspace_manifest(s.root, s.tid, stored)
    ctx = SimpleNamespace(task_id="observer", drive_root=s.root, budget_drive_root=s.root, task_metadata={})
    _, capture, _ = _locate_child_patch(ctx, s.tid)
    assert capture["status"] == "failed" and capture["note"] == stored["artifact_error"]

    app = Starlette(routes=[Route("/api/tasks/{task_id}", api_task_get),
                           Route("/api/tasks/{task_id}/artifacts/{name}", api_task_artifact)])
    app.state.drive_root = s.root
    with TestClient(app) as client:
        url = f"/api/tasks/{s.tid}"
        detail = client.get(url).json()
        assert detail["artifact_bundle"]["status"] == ("failed" if export_failed else "missing")
        assert detail["artifact_error"] == stored["artifact_error"]
        assert detail["workspace_capture"]["status"] == "missing"
        assert not detail["workspace_capture"]["manifest"]
        by_name = {item["name"]: item for item in detail["artifacts"]}
        assert by_name[absent.name]["status"] == "missing"
        assert by_name["workspace_patch.json"]["measured"] is False
        assert client.get(f"{url}/artifacts/{absent.name}").status_code == 404
        for path, raw in previous.items():
            assert by_name[path.name]["kind"] == "workspace_capture_history"
            reply = client.get(f"{url}/artifacts/{path.name}")
            assert reply.status_code == 200 and reply.content == raw
    if export_failed:
        from ouroboros import task_custody

        original = next(path for path in previous if path.name == "workspace_patch.json")
        patch = next(path for path in previous if path.name == "workspace.patch")
        archive = next(path for path in previous if path.suffix == ".zip")
        child_base = headless.task_artifacts_dir(child, s.tid)
        capture_kinds = {item["name"]: item["capture_kind"] for item in stored["artifacts"]
                         if item["kind"] == "workspace_capture_history"}
        new_rows, copies = [], {}
        for path in (original, patch, archive, absent):
            incoming = child_base / path.name
            if path == archive:
                with zipfile.ZipFile(incoming, "w") as zipped:
                    zipped.writestr("child.txt", "A separate result")
            else:
                incoming.write_bytes(b"a separate child manifest" if path == original else b"later " + path.name.encode())
            row = headless._file_artifact(capture_kinds[path.name], incoming)
            if path == archive:
                row["immutable"] = True
            new_rows.append(row)
            copies[task_custody._collision(path, row["sha256"])] = incoming.read_bytes()
        editable = original.with_name("draft.txt")
        editable.write_bytes(b"first draft")
        (child_base / editable.name).write_bytes(b"second draft")
        new_rows.append(headless._file_artifact("task_artifact", child_base / editable.name))
        write_task_result(child, s.tid, "completed", artifacts=new_rows)
        # Repeated adoption of the very same child bytes keeps one address per version.
        for _ in range(2):
            adopted_again = headless.adopt_child_drive(s.root, child, s.tid)
            assert adopted_again["artifact_error"] == stored["artifact_error"]
            assert not any(ref["kind"] == "task_artifact" for ref in adopted_again["child_ref_promotion"]["pending_refs"])
            history = [item["path"] for item in adopted_again["artifacts"] if item.get("kind") == "workspace_capture_history"]
            assert len(history) == len(set(history)) and set(map(str, copies)) <= set(history)
            assert not any(item.get("kind") == "workspace_patch_manifest" for item in adopted_again["artifacts"])
            assert not absent.exists() and editable.read_bytes() == b"second draft"
            assert all(path.read_bytes() == raw for path, raw in (previous | copies).items())

        # The retirement publisher reads the original child names too, even after copy-back.
        plan = task_custody._child_store_plan(s.root.resolve(), child.resolve(), s.tid, adopted_again,
                                            load_task_result(child, s.tid), s.root / "settlement-staging")
        reused = {entry["rel"]: entry for entry in plan}
        for path in copies:
            entry = reused[path.name]
            assert entry["row"] is None and "staged" not in entry and entry["dest_identity"]
        with task_custody.task_custody_lock(s.root, s.tid) as held:
            assert held
            retired = task_custody._publish(s.root.resolve(), s.tid, plan)
            fields = task_custody._custody_fields(adopted_again, child_base.resolve(), retired)
            if fields:
                write_task_result(s.root, s.tid, "completed", **fields)
        _, checked, _ = _locate_child_patch(ctx, s.tid)
        assert checked["status"] == "failed" and checked["note"] == stored["artifact_error"]
        with TestClient(app) as client:
            detail = client.get(url).json()
            assert detail["artifact_bundle"]["status"] == "failed"
            assert detail["workspace_capture"]["status"] == "missing" and not detail["workspace_capture"]["manifest"]
            assert client.get(f"{url}/artifacts/{absent.name}").status_code == 404 and not absent.exists()
            for path, raw in (previous | copies).items():
                response = client.get(f"{url}/artifacts/{path.name}")
                assert response.status_code == 200 and response.content == raw
            assert client.get(f"{url}/artifacts/{original.name}").headers["x-ouroboros-artifact-identity"] == "unmeasured"
    _consumers(s.root, s.tid, "completed")
    write_task_result(s.root, s.tid, "completed", project_id="later-placement")
    assert recover_terminal_task_files(s.root, set())["recovered"] == []
    assert not s.git and not s.zip
    assert all(path.read_bytes() == raw for path, raw in previous.items())

    # Explicit recapture remains legal and its new version does not overwrite legacy files.
    headless.finalize_task_artifacts(s.root, s.task)
    assert len(s.git) == len(s.zip) == 1
    current = load_task_result(s.root, s.tid)
    assert current["artifact_status"] == "ready_with_changes"
    assert headless.current_workspace_manifest(s.root, s.tid, current).parent.parent.name == "captures"
    assert all(path.read_bytes() == raw for path, raw in previous.items())


@pytest.mark.parametrize("reason", ["explicit_debt", "new_attempt", "unknown_workspace_mode", "interrupted_write"])
def test_startup_captures_when_legacy_files_cannot_pay_the_debt(startup_capture, reason):
    from ouroboros import store
    from ouroboros.startup_task_files import recover_terminal_task_files
    from ouroboros.task_store import patch_document

    s = startup_capture
    previous = _legacy_files(s)
    if reason == "explicit_debt":
        obligations.drive_started(s.root, {**s.task, "_phase_generation": "first-handoff"})
    elif reason == "new_attempt":
        patch_document(s.root, s.tid, lambda row: {**row, "artifact_status": "pending", "task_attempt": 2})
    elif reason == "unknown_workspace_mode":
        patch_document(s.root, s.tid, lambda row: {**row, "workspace_mode": ""})
    else:
        with store.open_store(s.root, write=True) as txn:
            obligations.drive_capture_started(txn, s.tid, txn.load(s.tid))
    assert recover_terminal_task_files(s.root, set())["recovered"] == [s.tid]
    assert len(s.git) == len(s.zip) == 1
    assert load_task_result(s.root, s.tid)["artifact_status"] == "ready_with_changes"
    assert all(path.read_bytes() == raw for path, raw in previous.items())


def test_startup_keeps_debt_if_legacy_store_is_unreadable(startup_capture, monkeypatch):
    from ouroboros import workspace_capture_result
    from ouroboros.startup_task_files import recover_terminal_task_files

    s = startup_capture
    previous = _legacy_files(s)
    def unreadable(*_args):
        raise PermissionError("cannot inspect legacy manifest")

    before = result_signature(s.root, s.tid)
    monkeypatch.setattr(workspace_capture_result, "legacy_workspace_materials", unreadable)
    result = recover_terminal_task_files(s.root, set())
    assert result["unresolved"] == [s.tid] and result["recovered"] == []
    assert result_signature(s.root, s.tid) == before and not s.git and not s.zip
    assert s.tid in obligations.members(s.root, "pending_drives")
    assert all(path.read_bytes() == raw for path, raw in previous.items())


@pytest.mark.parametrize("when", ["before_publication", "after_publication"])
def test_startup_gap_cannot_clear_an_explicit_debt_that_appeared_after_selection(startup_capture, monkeypatch, when):
    from ouroboros import workspace_capture_result
    from ouroboros.startup_task_files import recover_terminal_task_files

    s = startup_capture
    previous = _legacy_files(s)
    read = workspace_capture_result.legacy_workspace_materials
    write = headless.write_task_result

    def debt_arrives(*args):
        found = read(*args)
        assert found
        obligations.drive_started(s.root, {**s.task, "_phase_generation": "handoff-during-selection"})
        return found

    def handoff_after_write(*args, **kw):
        row = write(*args, **kw)
        if kw.get("artifact_status") == "missing":
            obligations.drive_started(s.root, {**s.task, "_phase_generation": "handoff-after-publication"})
        return row

    with monkeypatch.context() as race:
        if when == "before_publication":
            race.setattr(workspace_capture_result, "legacy_workspace_materials", debt_arrives)
        else:
            race.setattr(headless, "write_task_result", handoff_after_write)
        report = recover_terminal_task_files(s.root, set())
    assert not s.git and not s.zip
    assert s.tid in obligations.members(s.root, "pending_drives")
    if when == "after_publication":
        assert report["recovered"] == [s.tid]
        assert load_task_result(s.root, s.tid)["artifact_status"] == "missing"
        assert recover_terminal_task_files(s.root, set())["unresolved"] == [s.tid]
        assert s.tid in obligations.members(s.root, "pending_drives")
        assert not s.git and not s.zip and all(path.read_bytes() == raw for path, raw in previous.items())
        return  # even a later startup cannot reuse the gap to settle the independent handoff
    assert report["unresolved"] == [s.tid]
    assert not load_task_result(s.root, s.tid).get("artifact_status")
    assert recover_terminal_task_files(s.root, set())["recovered"] == [s.tid]
    assert len(s.git) == len(s.zip) == 1
    assert all(path.read_bytes() == raw for path, raw in previous.items())


@pytest.mark.parametrize("also_named_canonical", [False, True])
def test_startup_adopts_the_first_answer_even_without_a_canonical_body(tmp_path, also_named_canonical):
    from ouroboros.startup_task_files import recover_terminal_task_files

    root, tid = tmp_path / "data", "only-child-answer"
    child = headless.prepare_task_drive(root, tid, "empty")
    assert child is not None
    workspace = git_repository(tmp_path / "workspace", unborn=True)
    (workspace / "first.txt").write_text("First capture belongs to the child.\n", encoding="utf-8")
    write_task_result(child, tid, "completed", result="Answer only on its own drive", task_attempt=1,
                      workspace_root=str(workspace), workspace_mode="external")
    debt = {"id": tid, "child_drive_root": str(child)}
    if also_named_canonical:
        debt["drive_root"] = str(root)
        other = root / "task_drives" / tid
        other.mkdir(parents=True, exist_ok=True)
        write_task_result(other, tid, "completed", result="Wrong source", task_attempt=2)
    obligations.drive_started(root, debt)
    assert load_task_result(root, tid, strict=True) is None
    assert recover_terminal_task_files(root, set())["recovered"] == [tid]
    settled = load_task_result(root, tid)
    assert settled["artifact_status"] == "ready_with_changes" and settled["task_attempt"] == 1
    assert settled["result"] == "Answer only on its own drive"
    assert any(item["kind"] == "memory_export" for item in settled["artifacts"])


def _busy_store_private_copy(tmp_path, monkeypatch):
    """A completed self_worktree helper whose private copy holds one intact tracked edit."""
    from ouroboros.task_results import write_task_result
    from tests._workspace_git import commit, git, repository

    drive = tmp_path / "data"
    drive.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(drive))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    target = repository(tmp_path / "target")
    (target / "example.py").write_text("def helper():\n    return 1\n", encoding="utf-8")
    commit(target)
    child = tmp_path / "child"  # the helper's private copy
    git(tmp_path, "clone", "-q", str(target), str(child))
    (child / "example.py").write_text("def helper():\n    return 2\n", encoding="utf-8")
    task = {"id": "helper", "parent_task_id": "parent", "workspace_root": str(child),
            "workspace_mode": "self_worktree",
            "task_constraint": {"mode": "acting_subagent", "surface": "self_worktree",
                                "write_root": str(child),
                                "base_sha": git(child, "rev-parse", "HEAD").decode().strip()}}
    write_task_result(drive, "helper", "completed", result="Done",
                      **{key: value for key, value in task.items() if key != "id"},
                      artifact_status="pending")
    return drive, target, child, task


def _parent_sees_the_patch(drive, target, task_id="helper"):
    """What the parent's patch-comparison path can return for the helper."""
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.subagent_integration import _compare_subagent_patches

    ctx = ToolContext(repo_dir=target, drive_root=drive, task_id="parent")
    return _compare_subagent_patches(ctx, [task_id])


@pytest.mark.parametrize("busy_write", ["finalizing_stamp", "artifact_merge"])
def test_transient_store_busy_during_terminal_capture_stays_recoverable(tmp_path, monkeypatch, busy_write):
    """#6782: a transient result-store lock during terminal capture leaves a recoverable
    capture on the same retained copy. The row is never stamped failed, the next preparation
    completes the same capture (no borrowed older patch, no re-run of the author), and the
    parent's comparison path can return the intact edit."""
    from ouroboros import store
    from ouroboros.task_results import load_task_result

    drive, target, child, task = _busy_store_private_copy(tmp_path, monkeypatch)
    real_write = headless.write_task_result
    busy = {"armed": True}

    def write_with_busy_window(*args, **kwargs):
        # The failing store call is the row write inside the capture: ``write_task_result``
        # through ``task_store.patch_document``/``store.update_task`` into ``store.open_store``.
        # The failure record (``strict_existing_dict``) lands after the window: the store is
        # available again when the row is stamped, which is where the permanent failure leaks in.
        carries_artifacts = "artifacts" in kwargs
        armed_slot = (not carries_artifacts) if busy_write == "finalizing_stamp" else carries_artifacts
        if busy["armed"] and armed_slot and not kwargs.get("strict_existing_dict"):
            raise store.StoreBusy("simulated: the result store is busy during capture", reason="contention")
        return real_write(*args, **kwargs)

    monkeypatch.setattr(headless, "write_task_result", write_with_busy_window)
    report = headless.prepare_terminal_task_files(drive, task)
    busy["armed"] = False  # the store is available again before the parent asks

    assert "StoreBusy" in report["error"]
    row = load_task_result(drive, "helper")
    assert row["artifact_status"] != "failed", "a transient lock must not stamp the capture failed"
    assert "StoreBusy" not in str(row.get("artifact_error") or "")
    assert not headless.terminal_task_files_ready(drive, task, row)  # owed: a later pass retries

    report = headless.prepare_terminal_task_files(drive, task)  # the watchdog's next attempt
    assert report["error"] == ""
    row = load_task_result(drive, "helper")
    assert row["artifact_status"] == "ready_with_changes"
    assert headless.terminal_task_files_ready(drive, task, row)
    kinds = {item.get("kind") for item in row.get("artifacts") or []}
    assert {"workspace_patch", "workspace_patch_manifest"} <= kinds
    assert (child / "example.py").read_text(encoding="utf-8") == "def helper():\n    return 2\n"

    compared = _parent_sees_the_patch(drive, target)
    assert "patch status: ready_with_changes" in compared
    assert "return 2" in compared


def test_terminal_capture_without_a_busy_store_publishes_the_patch(tmp_path, monkeypatch):
    """The surviving positive path: the same helper with an available store captures once."""
    from ouroboros.task_results import load_task_result

    drive, target, child, task = _busy_store_private_copy(tmp_path, monkeypatch)
    report = headless.prepare_terminal_task_files(drive, task)
    assert report["error"] == ""
    row = load_task_result(drive, "helper")
    assert row["artifact_status"] == "ready_with_changes"
    assert headless.terminal_task_files_ready(drive, task, row)
    compared = _parent_sees_the_patch(drive, target)
    assert "patch status: ready_with_changes" in compared
    assert "return 2" in compared
