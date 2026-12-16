"""File-era fixture shared by the store importer and the restart switch tests."""
from __future__ import annotations

import json
import pathlib

from ouroboros import obligations
from ouroboros.store_import import set_file_path
from ouroboros.task_results import task_result_path
from ouroboros.utils import atomic_write_json


def result(task_id: str, status: str = "completed", **fields) -> dict:
    return {"task_id": task_id, "status": status, "ts": "2026-10-10T00:00:00+00:00",
            "updated_at": "2026-10-10T00:00:01+00:00", "_schema_version": 1, **fields}


def write_result(root: pathlib.Path, row: dict) -> pathlib.Path:
    path = task_result_path(root, row["task_id"])
    atomic_write_json(path, row)
    return path


def add_set_member(root: pathlib.Path, name: str, identity: str, facts: dict) -> None:
    """A pre-store root's set FILE (``state/obligations/<name>.json``): importer input only."""
    path = set_file_path(root, name)
    rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    rows[identity] = facts
    atomic_write_json(path, rows)


def fixture_root(tmp_path: pathlib.Path) -> pathlib.Path:
    """Three results (one running with a child drive holding a retry row, whose own child
    drive holds a grandchild row), two set files, one unstamped file (quarantined at
    import) and one id-mismatched file (refused)."""
    root = tmp_path / "data"
    write_result(root, result("root1", "running", parent_task_id=None, root_task_id="root1"))
    write_result(root, result("child1", parent_task_id="root1", root_task_id="root1", delegation_role="child",
                              nested={"k": [1, 2.5, "ü"]}, pause_notices=[{"episode": 1}]))
    write_result(root, result("done1", "failed", superseded_by="done1-retry"))
    atomic_write_json(task_result_path(root, "legacy"), {"task_id": "legacy", "status": "completed"})  # unstamped
    atomic_write_json(task_result_path(root, "mismatch"), result("other"))
    add_set_member(root, "nonterminal", "root1", {"task_id": "root1"})
    add_set_member(root, "pending_drives", "root1", {"task_id": "root1"})
    add_set_member(root, "custody_open", "run:r1", {"task_id": "root1", "custody": "{}"})
    add_set_member(root, "custody_open", "invocation:i1", {"task_id": "root1", "request": {"x": 1}})
    add_set_member(root, "pause_notices", "child1", {"task_id": "child1"})
    for name in obligations.BOOT_SETS:  # every file-era boot classification left every set file behind
        if not set_file_path(root, name).exists():
            atomic_write_json(set_file_path(root, name), {})
    drive = root / "state" / "headless_tasks" / "root1" / "data"
    write_result(drive, result("root1", "completed", retry_task_id="root1-r2"))
    write_result(drive, result("root1-r2", "running"))
    write_result(drive / "task_drives" / "root1-r2", result("root1-r2-sub", "running", parent_task_id="root1-r2"))
    return root
