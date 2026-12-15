"""Older workspace files survive missing attempt linkage, retries and copyback."""
from hashlib import sha256
import json
import os
from pathlib import Path
import zipfile

import pytest

from ouroboros import headless, obligations, store, task_custody
from ouroboros.startup_task_files import recover_terminal_task_files
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.workspace_capture_result import legacy_workspace_materials
from ouroboros.workspace_file_outputs import UNAPPLIED_FILE_ARTIFACT
from tests import _isolated_copy_shared
from tests._workspace_git import git_repository


copy_case = _isolated_copy_shared.case


def _explicit_debt(root, task_id):
    with store.open_store(root, write=False) as txn:
        return txn.get_row("pending_drives", task_id)


def _product(folder, name, body, kind, *, address=None):
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return {"name": path.name, "path": str(address or path), "kind": kind,
            "size": len(body), "sha256": sha256(body).hexdigest()}


def _manifest(folder, workspace, manifest):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "workspace_patch.json"
    path.write_text(json.dumps({"schema_version": 1, "workspace_root": str(workspace), **manifest}), encoding="utf-8")
    return path


def _older_git_capture(folder, workspace, body):
    patch = _product(folder, "workspace.patch", body, "workspace_patch")
    with zipfile.ZipFile(folder / "earlier.zip", "w") as archive:
        archive.writestr("saved.txt", body)
    member = _product(folder, "earlier.zip", (folder / "earlier.zip").read_bytes(), "workspace_file_outputs")
    inventory = _product(folder, "earlier.manifest.json", b"{}", "workspace_file_outputs_manifest")
    manifest = _manifest(folder, workspace, {"status": "ready_with_changes", "patch_name": "workspace.patch",
                         "patch_size": patch["size"], "sha256": patch["sha256"], "file_outputs": [member, inventory]})
    return {path: path.read_bytes() for path in (manifest, *(Path(row["path"]) for row in (patch, member, inventory)))}


def _client(root):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from ouroboros.gateway.tasks import api_task_artifact, api_task_get

    app = Starlette(routes=[Route("/api/tasks/{task_id}", api_task_get),
                           Route("/api/tasks/{task_id}/artifacts/{name}", api_task_artifact)])
    app.state.drive_root = root
    return TestClient(app)


@pytest.fixture
def saved(tmp_path, monkeypatch):
    root, task_id, workspace = tmp_path / "data", "previous-files", tmp_path / "shared"
    workspace.mkdir()
    row = {"task_attempt": 1, "workspace_root": str(workspace), "workspace_mode": "external"}
    # A live installation has already opened its store before a new split drive is prepared.
    write_task_result(root, task_id, "completed", result="Saved answer", **row)
    child = headless.prepare_task_drive(root, task_id, "empty")
    memory = child / "memory"
    memory.mkdir(exist_ok=True)
    (memory / "scratchpad.md").write_text("Kept working notes", encoding="utf-8")
    write_task_result(child, task_id, "completed", result="Saved answer", **row)
    adopted = headless.adopt_child_drive(root, child, task_id)
    assert adopted.get("headless_child_drive_root") == str(child)
    assert task_id in obligations.members(root, "pending_drives")
    assert _explicit_debt(root, task_id) is None
    store = headless.task_artifacts_dir(root, task_id)
    previous = _older_git_capture(store, workspace, b"earlier patch")
    workspace_writes = []
    def unexpected(*args, **kwargs):
        workspace_writes.append(args)
        raise AssertionError("must not open the mutable workspace for a new capture")
    monkeypatch.setattr(headless, "_directory_direct_artifacts", unexpected)
    monkeypatch.setattr(headless, "write_workspace_patch_artifacts", unexpected)
    return root, child, task_id, store, workspace, previous, workspace_writes


def test_failed_publication_retries_export_without_creating_capture_generation(saved, monkeypatch):
    root, _, task_id, store, workspace, previous, workspace_writes = saved
    version = store / "captures" / ("1" * 32)
    previous.update(_older_git_capture(version, workspace, b"later earlier patch"))
    old_export = store / "memory_export.json"
    old_export.write_bytes(b"old export bytes")
    original = headless.write_task_result
    def refuse(*args, **kwargs):
        if kwargs.get("artifact_status") == "missing":
            raise task_custody.CustodyBusy("injected refusal after materializing the export")
        return original(*args, **kwargs)
    with monkeypatch.context() as fault:
        fault.setattr(headless, "write_task_result", refuse)
        assert recover_terminal_task_files(root, set())["unresolved"] == [task_id]
    assert not workspace_writes
    (unpublished,) = store.glob("memory-export-*/memory_export.json")
    unpublished_bytes = unpublished.read_bytes()
    assert list((store / "captures").iterdir()) == [version]
    assert recover_terminal_task_files(root, set())["recovered"] == [task_id]
    assert recover_terminal_task_files(root, set())["recovered"] == []
    assert not workspace_writes and unpublished.read_bytes() == unpublished_bytes
    result = load_task_result(root, task_id)
    assert result["artifact_status"] == result["artifact_bundle"]["status"] == "missing"
    assert result["result"] == "Saved answer"
    assert len(list(store.glob("memory-export-*/memory_export.json"))) == 2 and old_export.read_bytes() == b"old export bytes"
    with _client(root) as client:
        uri = f"/api/tasks/{task_id}"
        view = client.get(uri).json()
        assert view["workspace_capture"]["manifest"] == ""
        for path, data in previous.items():
            assert client.get(f"{uri}/artifacts/{path.name}", params={"relpath": path.relative_to(store).as_posix()}).content == data
        patch = version / "workspace.patch"
        # Same size, different content: history must still check the producer's expected SHA on a download.
        patch.write_bytes(b"x" * len(previous[patch]))
        assert client.get(f"{uri}/artifacts/workspace.patch", params={"relpath": patch.relative_to(store).as_posix()}).status_code != 200


@pytest.mark.skipif(os.name == "nt", reason="literal backslash is a POSIX filename")
@pytest.mark.parametrize("missing", [False, True], ids=["fixed-save", "missing-version-member"])
def test_boot_reserves_exact_recovery_members_without_current_apply_rights(tmp_path, monkeypatch, missing):
    root, task_id = tmp_path.resolve() / "data", "saved-recovery"
    work = git_repository(tmp_path / "shared", unborn=True)
    literal = work / r"saved\file.bin"
    original = b"retained\0history"
    literal.write_bytes(original)
    base = headless.task_artifacts_dir(root, task_id)
    folder = base / "captures" / ("1" * 32) if missing else base
    rows, manifest = headless.write_workspace_patch_artifacts(work, folder, task={})
    assert manifest["status"] == "ready_no_changes" and manifest["patch_size"] == 0
    [member] = [row for row in rows if row["kind"] == UNAPPLIED_FILE_ARTIFACT]
    path = Path(member["path"])
    manifest_bytes = (folder / "workspace_patch.json").read_bytes()
    if missing:
        path.unlink()
    # Only the legacy ending is known. Boot may address the old save but cannot recapture the shared folder.
    write_task_result(root, task_id, "completed", result="Saved answer", task_attempt=1,
                      workspace_root=str(work), workspace_mode="external")
    assert task_id in obligations.members(root, "pending_drives") and _explicit_debt(root, task_id) is None
    literal.write_bytes(b"!" * len(original))
    monkeypatch.setattr(headless, "write_workspace_patch_artifacts", lambda *a, **kw: pytest.fail("recaptured workspace"))
    assert recover_terminal_task_files(root, set())["recovered"] == [task_id]
    stored = load_task_result(root, task_id)
    assert stored["result"] == "Saved answer" and stored["artifact_status"] == "missing"
    [saved_member] = [row for row in stored["artifacts"] if row["name"] == path.name]
    assert saved_member["kind"] == "workspace_capture_history" and saved_member["capture_kind"] == UNAPPLIED_FILE_ARTIFACT
    assert saved_member["sha256"] == sha256(original).hexdigest()
    assert saved_member["status"] == ("missing" if missing else "ready")
    assert saved_member["size"] == len(original) and saved_member["immutable"] and saved_member["path"] == str(path)

    with _client(root) as client:
        url = f"/api/tasks/{task_id}"
        publication = client.get(url).json()["workspace_capture"]
        assert not publication["manifest"] and not publication["files"]
        address = path.relative_to(base).as_posix()
        args = {"relpath": address}
        assert client.get(f"{url}/artifacts/workspace_patch.json", params={
            "relpath": (folder / "workspace_patch.json").relative_to(base).as_posix()}).content == manifest_bytes
        download = f"{url}/artifacts/{path.name}"
        fetched = client.get(download, params=args)
        if missing:
            assert fetched.status_code == 404
        else:
            assert fetched.status_code == 200 and fetched.content == original
        path.write_bytes(b"!" * len(original))  # cannot satisfy an old address by filling it with a same-size file
        bad = client.get(download, params=args)
        assert bad.status_code == 404 and bad.json()["reason_code"] == "artifact_unverified"


def test_observability_retry_keeps_export_failure_separate_from_missing_capture(saved, monkeypatch):
    from ouroboros.task_store import patch_document

    root, child, task_id, store, _, previous, workspace_writes = saved
    def refuse(*args):
        raise PermissionError("do not show private memory address")
    monkeypatch.setattr(headless, "build_memory_export", refuse)
    assert recover_terminal_task_files(root, set())["recovered"] == [task_id]
    assert not list(store.glob("memory-export-*")) and not (store / "captures").exists()
    child_store = headless.task_artifacts_dir(child, task_id)
    report = _product(child_store, "report.txt", b"additional file", "task_artifact")
    def deferred(row):
        row["artifacts"].append(report)
        row["child_ref_promotion"].update(status="incomplete", pending_refs=[{
            "kind": "history_retention_deferred", "reason": "background_history_retention", "path": str(child)}])
        return row
    patch_document(root, task_id, deferred)
    result = headless.retry_child_task_refs(root, child, task_id)
    assert not workspace_writes and (store / "report.txt").read_bytes() == b"additional file"
    assert result["artifact_status"] == "missing" and result["artifact_bundle"]["status"] == "failed"
    assert all(path.read_bytes() == raw for path, raw in previous.items())
    with _client(root) as client:
        view = client.get(f"/api/tasks/{task_id}").json()
    assert view["workspace_capture"]["status"] == "missing" and view["artifact_bundle"]["status"] == "failed"
    fails = [row for row in view["artifact_bundle"]["artifacts"] if row["kind"] == "memory_export"]
    assert len(fails) == 1 and fails[0]["status"] == "failed"
    assert "memory export could not be saved" in view["artifact_error"] and ".;" not in view["artifact_error"]
    assert "private memory address" not in view["artifact_error"]


def _alias(tmp_path, root):
    link = tmp_path / "configured-data"
    try:
        link.symlink_to(root, target_is_directory=True)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"directory links unavailable: {exc}")
    return link


def test_manifest_members_bind_to_their_own_stores_and_keep_legacy_registered_locations(tmp_path, monkeypatch):
    root, workspace = tmp_path / "data", tmp_path / "workspace"
    workspace.mkdir()
    base = headless.task_artifacts_dir(root, "old-registered")
    alias = _alias(tmp_path, root)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(alias))
    locator = alias / "state/headless_tasks/old-registered/data"
    producer = {"headless_child_drive_root": str(locator), "child_ref_promotion": {"status": "complete", "schema_version": 1}}
    held = _product(base, "registered_outputs/held.txt", b"held bytes", "workspace_registered_output",
                    address=locator / base.relative_to(root) / "registered_outputs/held.txt")
    direct = _product(base, "direct.txt", b"direct legacy bytes", "workspace_registered_output",
                      address=alias / base.relative_to(root) / "direct.txt")
    outside = _product(base, "not-theirs.txt", b"by-name guessing would serve this", "workspace_registered_output",
                       address=tmp_path / "outside" / "not-theirs.txt")
    manifest = {"capture_kind": "directory_direct", "apply_state": "already_applied", "status": "ready",
                "registered_outputs": [held, direct, outside]}
    _manifest(base, workspace, manifest)
    rows = legacy_workspace_materials(alias, alias / base.relative_to(root), workspace, producer)
    assert {Path(row["path"]).relative_to(base).as_posix() for row in rows} == {
        "workspace_patch.json", "direct.txt", "registered_outputs/held.txt"}
    assert not locator.exists(), "the address did not authorize consulting an old child drive"
    assert {row["name"] for row in legacy_workspace_materials(root, base, workspace)} == {"workspace_patch.json", "direct.txt"}
    _manifest(base, workspace, {**manifest, "status": "failed"})
    assert legacy_workspace_materials(root, base, workspace, producer) == []


def test_unreadable_generation_is_not_permission_to_recapture(saved, monkeypatch):
    from ouroboros.confined_files import ConfinedDirectory

    root, _, task_id, store, workspace, _, workspace_writes = saved
    version = "2" * 32
    _older_git_capture(store / "captures" / version, workspace, b"earlier version")
    enter = ConfinedDirectory.child
    def refuse(directory, name):
        if name == version:
            raise PermissionError("version read refused")
        return enter(directory, name)
    monkeypatch.setattr(ConfinedDirectory, "child", refuse)
    result = recover_terminal_task_files(root, set())
    assert result["unresolved"] == [task_id] and not workspace_writes
    assert task_id in obligations.members(root, "pending_drives")


def test_unfinished_first_capture_retry_keeps_registered_partial_bytes(tmp_path, monkeypatch):
    root, task_id, workspace = tmp_path / "data", "unpublished", tmp_path / "shared"
    workspace.mkdir()
    task = {"id": task_id, "workspace_root": str(workspace), "task_attempt": 1}
    write_task_result(root, task_id, "completed", result="Answer", artifact_status="pending",
                      workspace_root=str(workspace), task_attempt=1)
    base = headless.task_artifacts_dir(root, task_id)
    partial = base / "late-files.zip"
    class PublisherDied(BaseException):
        pass
    def capture(work, directory, **kwargs):
        row = _product(directory, partial.name, b"saved first" if directory == base else b"new capture",
                       "workspace_file_outputs")
        if directory == base:
            raise PublisherDied
        manifest = {"status": "ready_with_changes", "file_outputs": [row]}
        _manifest(directory, work, manifest)
        return [row], manifest
    monkeypatch.setattr(headless, "_directory_direct_artifacts", lambda *a, **k: None)
    monkeypatch.setattr(headless, "write_workspace_patch_artifacts", capture)
    with pytest.raises(PublisherDied):
        headless.finalize_task_artifacts(root, task)
    assert partial.read_bytes() == b"saved first" and not (base / "workspace_patch.json").exists()
    assert _explicit_debt(root, task_id)["capture_started"] is True
    headless.finalize_task_artifacts(root, task)
    new = load_task_result(root, task_id)["artifacts"][0]
    assert new["relpath"].startswith("captures/") and Path(new["path"]).read_bytes() == b"new capture"
    assert partial.read_bytes() == b"saved first"


@pytest.mark.parametrize("name", ["workspace.patch", "Workspace.patch"])
def test_copyback_and_settlement_reserve_absent_history_path(tmp_path, monkeypatch, name):
    root, task_id, workspace = tmp_path / "data", "reservation", tmp_path / "shared"
    workspace.mkdir()
    base = headless.task_artifacts_dir(root, task_id)
    alias = _alias(tmp_path, root)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(alias))
    _older_git_capture(base, workspace, b"original")
    path = base / "workspace.patch"
    path.unlink()
    history = legacy_workspace_materials(root, base, workspace)
    for row in history:  # use the late record's configured spelling, not its physical path
        row["path"] = str(alias / Path(row["path"]).relative_to(root))
    write_task_result(root, task_id, "completed", artifact_status="missing", artifacts=history)
    child = headless.prepare_task_drive(root, task_id, "empty")
    source = headless.task_artifacts_dir(child, task_id)
    item = _product(source, name, b"new bytes", "task_artifact")
    current = load_task_result(root, task_id)
    insensitive = (base / "WORKSPACE_PATCH.JSON").is_file()
    expected = (task_custody._collision(path, item["sha256"])
                if name == path.name or insensitive else base / name)
    with task_custody.task_custody_lock(root, task_id) as held:
        assert held
        twice = [headless._copy_child_artifacts_to_parent(root, task_id, child, [item]) for _ in range(2)]
        assert all(Path(row[0]["path"]) == expected for row in twice)
    assert not path.exists() and expected.read_bytes() == b"new bytes"
    expected.unlink()  # force settlement to attempt its own copy, not reuse copyback bytes
    plan = task_custody._child_store_plan(root.resolve(), child.resolve(), task_id, current, {"artifacts": [item]}, tmp_path / "staging")
    with task_custody.task_custody_lock(root, task_id) as held:
        assert held
        (receipt,) = task_custody._publish(root, task_id, plan)
    assert Path(receipt["path"]) == expected and expected.read_bytes() == b"new bytes" and not path.exists()


def test_accepted_capture_retains_its_readable_export_and_reports_failed_new_export(tmp_path, monkeypatch):
    root, task_id = tmp_path / "data", "already-published"
    base = headless.task_artifacts_dir(root, task_id)
    child = headless.prepare_task_drive(root, task_id, "empty")
    manifest = _manifest(base, tmp_path, {"status": "ready_no_changes", "patch_size": 0})
    capture = headless._file_artifact("workspace_patch_manifest", manifest)
    result = {"artifact_status": "ready_no_changes", "artifacts": [capture]}
    retained = _product(base, "memory_export.json", b"existing export", "memory_export")
    with task_custody.task_custody_lock(root, task_id) as held:
        assert held
        assert headless._preserve_memory_export(root, task_id, {**result, "artifacts": [capture, retained]}, child) == {}
        assert retained["sha256"] == sha256((base / "memory_export.json").read_bytes()).hexdigest()
        def refuse(*args):
            raise OSError("simulated failure")
        monkeypatch.setattr(headless, "build_memory_export", refuse)
        fields = headless._preserve_memory_export(root, task_id, result, child)
    assert fields["artifact_status"] == "ready_no_changes" and fields["artifacts"][0] == capture
    assert "artifact_error" not in fields and fields["artifact_bundle"]["status"] == "failed"
    assert fields["artifact_bundle"]["artifacts"][-1]["kind"] == "memory_export"
    assert not (base / "captures").exists()
    assert not list(base.glob("memory-export-*"))


@pytest.mark.parametrize("change", ["before-planning", "before-publication"])
def test_collision_history_reuse_rejects_changed_canonical_bytes(tmp_path, change):
    root, task_id = tmp_path.resolve() / "data", "history-collision"
    base = headless.task_artifacts_dir(root, task_id)
    child = headless.prepare_task_drive(root, task_id, "empty")
    source = headless.task_artifacts_dir(child, task_id)
    incoming = _product(source, "workspace.patch", b"child patch", "workspace_patch")
    beside = task_custody._collision(base / incoming["name"], incoming["sha256"])
    old = _product(base, incoming["name"], b"older patch", "workspace_patch")
    restored = _product(base, beside.name, b"child patch", "workspace_patch")
    row = {"artifacts": headless._capture_history([old, restored]), "artifact_status": "missing"}
    producer = {"artifacts": [incoming]}
    write_task_result(root, task_id, "completed", **row)
    baseline = base / incoming["name"]
    if change == "before-planning":
        beside.write_bytes(b"wrong patch")
        with task_custody.task_custody_lock(root, task_id) as held:
            assert held
            (copy,) = headless._copy_child_artifacts_to_parent(root, task_id, child, [incoming])
        assert copy["copy_status"] == "failed"
        with pytest.raises(task_custody._Retained, match="artifact_identity_conflict"):
            task_custody._child_store_plan(root, child, task_id, row, producer, tmp_path / "stage")
    else:
        plan = task_custody._child_store_plan(root, child, task_id, row, producer, tmp_path / "stage")
        assert len(plan) == 1 and plan[0]["rel"] == beside.name and plan[0]["row"] is None
        # Replacement changes the inode even on filesystems that coarsen timestamps.
        other = base / "different"
        other.write_bytes(b"wrong patch")
        other.replace(beside)
        with task_custody.task_custody_lock(root, task_id) as held:
            assert held
            with pytest.raises(task_custody._Retained, match="destination_changed"):
                task_custody._publish(root, task_id, plan)
    assert baseline.read_bytes() == b"older patch" and beside.read_bytes() == b"wrong patch"


def test_cancelled_in_place_owner_without_manifest_returns_the_existing_refusal(copy_case):
    from ouroboros.delegate_custody import RunCustody
    from ouroboros.delegate_directory import worked_in_place_block
    folder, task = _isolated_copy_shared.admit(copy_case, "native", "parent")
    root = copy_case[2]
    write_task_result(root, "native", "cancelled", artifact_status="missing",
                      **{key: value for key, value in task.items() if key != "id"})
    entry = RunCustody(run_id="cancelled-in-place", task_id="native", route_id="fake", invocation_id="in-place",
                       root_task_id="parent", parent_task_id="parent", execution_root=str(folder), target_root=str(folder),
                       resource_ref={"workspace_kind": "git", "strategy": "in_place"})
    block = worked_in_place_block(root, entry)
    assert block["status"] == "in_place" and "native owner is cancelled" in block["native_capture"]
    assert not (headless.task_artifacts_dir(root, "native", create=False) / "workspace_patch.json").exists()
    assert not load_task_result(root, "native").get("native_capture_pending")
