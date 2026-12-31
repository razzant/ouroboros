"""#6350: a start never finishes an ended task's workspace patch on the supervisor loop.

The 249-second stall was one workspace capture -- Git output for untracked files, the
private-key check, the compressed patch -- run by ``startup:task_recovery`` on the loop
thread before it took any work. Startup recovery now names such a task unresolved (the
prune and the orphan reconcile already spare it), lists it under ``report["deferred"]``,
and an off-loop duty finishes exactly what recovery named.
"""
import inspect
import logging

import pytest

from ouroboros import headless, obligations
from ouroboros.startup_task_files import complete_deferred_terminal_files, recover_terminal_task_files
from ouroboros.task_results import load_task_result, write_task_result
from tests._workspace_git import commit, git_repository

TID = "6350-deferred-capture"
_LOG = logging.getLogger("test-6350")


@pytest.fixture
def owed_capture(tmp_path, monkeypatch):
    """A task that ended while the application was stopping, its workspace owing a capture.

    The ended row carries a Git workspace with an untracked file -- the shape whose capture
    stood the supervisor loop still for hundreds of busy-disk seconds (#6350)."""
    root = tmp_path.resolve() / "data"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    workspace = git_repository(root.with_name("shared-git"))
    (workspace / "note.txt").write_text("committed before the end\n", encoding="utf-8")
    commit(workspace)
    (workspace / "after.txt").write_text("written after the end\n", encoding="utf-8")
    write_task_result(root, TID, "completed", result="original answer", workspace_root=str(workspace),
                      workspace_mode="external", task_attempt=1)
    assert TID in obligations.members(root, "pending_drives")
    return root, workspace


def _poison(monkeypatch):
    real = headless.prepare_terminal_task_files

    def never(*args, **kwargs):
        pytest.fail("the startup pass ran the workspace capture itself; it must leave the loop")

    monkeypatch.setattr(headless, "prepare_terminal_task_files", never)
    return real


def test_recovery_names_the_owed_capture_unresolved_and_the_off_loop_duty_finishes_it(owed_capture, monkeypatch):
    root, workspace = owed_capture
    real = _poison(monkeypatch)
    report = recover_terminal_task_files(root, set(), defer_terminal_files=True)
    assert report["recovered"] == [] and report["errors"] == []
    assert report["unresolved"] == [TID]  # the prune and the orphan reconcile already spare it
    (entry,) = report["deferred"]
    assert entry["task_id"] == TID and entry["child_source"] is False
    # The duty, off the loop, finishes exactly what recovery named: the same locked
    # preparation, re-reading the row, its debt and the drive recovery examined.
    monkeypatch.setattr(headless, "prepare_terminal_task_files", real)
    complete_deferred_terminal_files(root, report["deferred"], log=_LOG)
    row = load_task_result(root, TID)
    assert row["result"] == "original answer" and row["artifact_status"]  # the capture was published
    assert headless.terminal_task_files_ready(root, {**row, "id": TID}, row)
    assert TID not in obligations.members(root, "pending_drives")
    assert (workspace / "after.txt").is_file()  # the duty reads the workspace; it never rewrites it


def test_the_startup_recovery_entry_point_defers_the_capture_too(owed_capture, monkeypatch):
    from ouroboros import server_maintenance

    root, _workspace = owed_capture
    _poison(monkeypatch)
    report = server_maintenance._run_startup_task_recovery(
        root, root, skip_live_data=False, prior_worker_pids={}, defer_terminal_files=True)
    assert TID in report["unresolved"] and report["recovered"] == []
    assert [entry["task_id"] for entry in report["deferred"]] == [TID]


def test_the_supervisor_start_defers_the_capture_off_its_loop():
    import server

    source = inspect.getsource(server._run_supervisor)
    assert "defer_terminal_files=True" in source  # the startup:task_recovery phase asks for the deferral
    assert "startup-terminal-files" in inspect.getsource(server._start_deferred_terminal_file_recovery)