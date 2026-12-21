"""Both startup publications retain a failed memory export's only source until custody verifies it."""

from contextlib import nullcontext
import errno
import json
from pathlib import Path

import pytest

from ouroboros import headless, obligations, store, task_custody
from ouroboros.startup_task_files import recover_terminal_task_files
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.task_store import patch_document


def _boot_case(tmp_path, monkeypatch, *, history):
    root, tid, workspace = tmp_path.resolve() / "data", "boot-memory", tmp_path / "shared"
    workspace.mkdir()
    fields = {"task_attempt": 1, "workspace_root": str(workspace), "workspace_mode": "external"}
    write_task_result(root, tid, "completed", result="Own answer", **fields)
    child = headless.prepare_task_drive(root, tid, "empty")
    memory = child / "memory" / "scratchpad.md"
    memory.write_bytes(b"Only on the execution drive.\r\nKeep both lines.\n")

    def no_capture(*_args, **_kwargs):
        pytest.fail("neither boot branch nor retirement may capture the workspace again")

    monkeypatch.setattr(headless, "write_workspace_patch_artifacts", no_capture)
    monkeypatch.setattr(headless, "_directory_direct_artifacts", no_capture)
    base = headless.task_artifacts_dir(root, tid)
    child_base = headless.task_artifacts_dir(child, tid) if not history else None
    manifest = (base if history else child_base) / "workspace_patch.json"
    manifest.write_text(json.dumps({"schema_version": 1, "workspace_root": str(workspace),
                                    "status": "ready_no_changes", "patch_size": 0}), encoding="utf-8")
    saved = (base / manifest.name, manifest.read_bytes())
    if history:
        write_task_result(child, tid, "completed", result="Own answer", **fields)
        assert headless.adopt_child_drive(root, child, tid)["artifact_status"] == "finalizing"
    else:
        write_task_result(root, tid, "completed", child_drive_root=str(child))
        write_task_result(child, tid, "completed", result="Own answer", **fields, artifact_status="ready_no_changes",
                          artifacts=[headless._file_artifact("workspace_patch_manifest", manifest)])

    atomic_write = headless.atomic_write_json

    def disk_full(path, *args, **kwargs):
        if Path(path).name.lstrip(".").startswith("memory_export.json"):
            raise OSError(errno.ENOSPC, "test: cannot persist an already built export")
        return atomic_write(path, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(headless, "atomic_write_json", disk_full)
        assert recover_terminal_task_files(root, set())["recovered"] == [tid]
    row = headless.retry_child_task_refs(root, child, tid)
    assert row["child_ref_promotion"]["status"] == "complete"
    assert row["status"] == "completed" and row["result"] == "Own answer"
    assert row["artifact_status"] == ("missing" if history else "ready_no_changes")
    assert row["artifact_bundle"]["status"] == "failed"
    (failed,) = [item for item in row["artifacts"] if item["kind"] == "memory_export"]
    assert failed["status"] == "failed" and not failed.get("path")
    assert saved[0].read_bytes() == saved[1]
    return root, tid, child, memory, saved, row, disk_full


def _settle(root, tid, child):
    return task_custody.settle_child_drive(root, tid, child, live=lambda _: False)


@pytest.mark.parametrize("history", [False, True], ids=["accepted-replica", "historical-gap"])
def test_failed_boot_export_keeps_source_until_a_canonical_copy_survives(tmp_path, monkeypatch, history):
    root, tid, child, memory, (manifest, saved), before, disk_full = _boot_case(tmp_path, monkeypatch, history=history)
    original = memory.read_bytes()
    with monkeypatch.context() as fault:
        fault.setattr(headless, "atomic_write_json", disk_full)
        retained = _settle(root, tid, child)
    assert (retained["status"], retained["reason"]) == ("retained", "memory_export_pending")
    assert memory.read_bytes() == original and manifest.read_bytes() == saved
    assert load_task_result(root, tid)["artifacts"] == before["artifacts"]

    if history:
        # Observe the export's own write before a drive move: it may not pay the independent workspace debt.
        debt = {"task_id": tid, "capture_started": True, "capture_attempt": {"task_attempt": 1}}
        with store.open_store(root, write=True) as txn:
            txn.put_row("pending_drives", tid, debt)
        observed = task_custody.settle_child_drive(root, tid, child, live=lambda _: False, guard=lambda: nullcontext(False))
        assert (observed["status"], observed["reason"]) == ("retained", "generation_closed")
        assert load_task_result(root, tid)["artifact_bundle"]["status"] == "missing" and child.exists()
        with store.open_store(root, write=True) as txn:
            assert txn.get_row("pending_drives", tid) == debt
            txn.delete_row("pending_drives", tid)  # stand-in for the independent owner's decision
    released = _settle(root, tid, child)
    assert released["status"] == "removed", released
    assert not child.exists() and manifest.read_bytes() == saved
    after = load_task_result(root, tid)
    for key in ("status", "result", "artifact_status", "artifact_finalized_at", "task_attempt"):
        assert after.get(key) == before.get(key)
    assert (after.get("artifact_error") or "") == ("The earlier capture could not be linked to this run. "
        "The shared folder was not captured again. Earlier files may be incomplete." if history else "")
    assert after["artifact_bundle"]["status"] == before["artifact_status"]
    (export,) = [item for item in after["artifacts"] if item["kind"] == "memory_export"]
    assert export["status"] == "ready" and export["immutable"]
    written = json.loads(Path(export["path"]).read_bytes())
    # Retention above is byte-exact. The JSON export carries UTF-8 text with universal newlines.
    assert written["task_id"] == tid
    assert written["files"] == {"scratchpad.md": original.decode("utf-8").replace("\r\n", "\n")}
    assert not (manifest.parent / "captures").exists()
    if history:
        with pytest.raises(FileNotFoundError):
            headless.current_workspace_manifest(root, tid, after)
    else:
        assert headless.current_workspace_manifest(root, tid, after) == manifest


@pytest.mark.parametrize("conflict", ["other-attempt", "missing-member"])
def test_failed_boot_export_does_not_certify_a_changed_source(tmp_path, monkeypatch, conflict):
    root, tid, child, memory, (manifest, saved), before, _ = _boot_case(tmp_path, monkeypatch, history=True)
    if conflict == "other-attempt":
        patch_document(root, tid, lambda row: {**row, "task_attempt": 2})
        patch_document(child, tid, lambda row: {**row, "task_attempt": 2})
        memory.write_text("New attempt's private memory.", encoding="utf-8")
        with monkeypatch.context() as probe:
            probe.setattr(headless, "build_memory_export", lambda *_: pytest.fail("foreign attempt read"))
            retained = _settle(root, tid, child)
        assert memory.read_text(encoding="utf-8") == "New attempt's private memory."
    else:
        memory.unlink()  # the directory still exists: no success on an empty replacement export
        retained = _settle(root, tid, child)
    assert (retained["status"], retained["reason"]) == ("retained", "memory_export_source_changed")
    assert child.is_dir() and manifest.read_bytes() == saved
    assert not list(manifest.parent.glob("memory-export-*/memory_export.json"))
    assert load_task_result(root, tid)["artifacts"] == before["artifacts"]


@pytest.mark.parametrize("capture_fails", [False, True], ids=["ready-workspace", "workspace-error"])
def test_first_boot_capture_holds_memory_independently_of_workspace(tmp_path, monkeypatch, capture_fails):
    root, tid, workspace = tmp_path.resolve() / "data", "boot-first-memory", tmp_path / "shared"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    workspace.mkdir()
    child = headless.prepare_task_drive(root, tid, "empty")
    memory = child / "memory" / "scratchpad.md"
    memory.write_text("Only copy of first capture memory.\n", encoding="utf-8")
    original = memory.read_text(encoding="utf-8")
    fields = {"task_attempt": 1, "workspace_root": str(workspace), "workspace_mode": "external"}
    write_task_result(root, tid, "running", child_drive_root=str(child), **fields)
    obligations.drive_started(root, {"id": tid, "drive_root": str(child), "_phase_generation": "first-save"})
    write_task_result(child, tid, "completed", result="Own answer", **fields)
    atomic_write = headless.atomic_write_json

    def disk_full(path, *args, **kwargs):
        if Path(path).name.lstrip(".").startswith("memory_export.json"):
            raise OSError(errno.ENOSPC, "test: cannot persist first boot export")
        return atomic_write(path, *args, **kwargs)

    def capture_fault(*args, **kwargs):
        raise OSError("workspace capture failed independently")

    with monkeypatch.context() as fault:
        fault.setattr(headless, "atomic_write_json", disk_full)
        if capture_fails:
            fault.setattr(headless, "_directory_direct_artifacts", capture_fault)
        assert recover_terminal_task_files(root, set())["recovered"] == [tid]
        before = headless.retry_child_task_refs(root, child, tid)
        assert before["child_ref_promotion"]["status"] == "complete"
        retained = _settle(root, tid, child)
    assert (retained["status"], retained["reason"]) == ("retained", "memory_export_pending")
    assert memory.read_text(encoding="utf-8") == original
    assert tid not in obligations.members(root, "pending_drives")
    row = load_task_result(root, tid)
    assert row["status"] == "completed" and row["result"] == "Own answer"
    assert row["artifact_status"] == ("failed" if capture_fails else "ready")
    assert row["artifact_error"] == ("OSError: workspace capture failed independently" if capture_fails else "")
    assert row["artifact_bundle"]["status"] == "failed"
    (export,) = [item for item in row["artifacts"] if item["kind"] == "memory_export"]
    assert export["status"] == "failed" and not export.get("path")
    assert not recover_terminal_task_files(root, set())["recovered"]
    manifest = headless.current_workspace_manifest(root, tid, row)
    saved = manifest.read_bytes()
    with monkeypatch.context() as proof:
        proof.setattr(headless, "_directory_direct_artifacts", lambda *_a, **_kw: pytest.fail("workspace recapture"))
        assert _settle(root, tid, child)["status"] == "removed"
    after = load_task_result(root, tid)
    assert not child.exists() and manifest.read_bytes() == saved
    for key in ("artifact_status", "artifact_error", "artifact_finalized_at"):
        assert after[key] == row[key]
    assert after["artifact_bundle"]["status"] == row["artifact_status"]
    (export,) = [item for item in after["artifacts"] if item["kind"] == "memory_export"]
    assert json.loads(Path(export["path"]).read_text(encoding="utf-8"))["files"]["scratchpad.md"] == original


def test_failed_boot_export_checks_generation_before_exposing_staged_bytes(tmp_path, monkeypatch):
    root, tid, child, memory, (manifest, _), before, _ = _boot_case(tmp_path, monkeypatch, history=True)
    write = headless._memory_export_artifact

    def newer_attempt(*args, **kwargs):
        prepared = write(*args, **kwargs)
        assert kwargs["staging"].is_file() and not Path(prepared["path"]).exists()
        patch_document(root, tid, lambda row: {**row, "task_attempt": 2})
        return prepared

    monkeypatch.setattr(headless, "_memory_export_artifact", newer_attempt)
    retained = _settle(root, tid, child)
    assert (retained["status"], retained["reason"]) == ("retained", "canonical_changed")
    after = load_task_result(root, tid)
    assert after["task_attempt"] == 2 and after["artifacts"] == before["artifacts"]
    assert memory.is_file() and not list(manifest.parent.glob("memory-export-*/*"))
