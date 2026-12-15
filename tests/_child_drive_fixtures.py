"""Synthetic input and custody fixtures shared by the drive-settlement tests."""
from pathlib import Path
from types import SimpleNamespace

from ouroboros import artifacts, headless, task_custody
from ouroboros.task_results import write_task_result

TASK = "settle1"


def not_live(_task: str) -> bool:
    return False


def _drive(data: Path, kind: str, task: str = TASK) -> Path:
    if kind == "headless":
        return headless.prepare_task_drive(data, task, "empty")
    drive = data / "task_drives" / task
    drive.mkdir(parents=True)
    return drive


def _capture(tmp_path: Path, drive: Path, text: str = "captured report", task: str = TASK) -> dict:
    source = tmp_path / f"source-{len(list(tmp_path.iterdir()))}.txt"
    source.write_text(text, encoding="utf-8")
    return artifacts.copy_file_to_task_artifacts(SimpleNamespace(drive_root=drive, task_id=task), source, immutable=True)


def _cancelled_with_capture(tmp_path: Path, kind: str = "headless"):
    """Cancellation blocks the child's result, not its recorded files."""
    data = tmp_path / "data"
    drive = _drive(data, kind)
    record = _capture(tmp_path, drive)
    write_task_result(drive, TASK, "running", artifacts=[record])
    write_task_result(data, TASK, "cancelled", result="Cancelled.", child_drive_root=str(drive))
    return data, drive, record


def _settle(data, drive, **kwargs):
    return task_custody.settle_child_drive(data, TASK, drive, live=kwargs.pop("live", not_live), **kwargs)


def _pending_foreground(data, monkeypatch, pid, **launch):
    from ouroboros import owned_shutdown, workspace_executor

    def publish(path, record):  # the real row on the lock-free fallback, with no contention needed in the fixture
        entry = owned_shutdown._executor_entry(path, record)
        return owned_shutdown._write_pending(owned_shutdown.installation_root(data), entry)

    monkeypatch.setattr(workspace_executor, "invocation_binding", lambda: {})
    monkeypatch.setattr(workspace_executor, "_process_command_sha256", lambda _pid: "")
    monkeypatch.setattr(owned_shutdown, "record_executor_process", publish)
    return workspace_executor._register_process(data, {
        "record_type": "foreground", "executor_type": "local", "executor_id": "host",
        "task_id": "sibling", "root_task_id": "lead", "host_pid": pid, **launch})
