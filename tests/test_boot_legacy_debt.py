"""Boot preserves attributable files without claiming an older capture for the current run."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from ouroboros import headless, obligations, store, task_custody, workspace_capture_result, workspace_patch_capture
from ouroboros.startup_task_files import recover_terminal_task_files
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.task_status import effective_task_result
from ouroboros.utils import atomic_write_json
from tests._store_shared import release_store_handles
from tests._task_file_http import task_file_client
from tests._workspace_git import commit, git_repository


TID = "boot-legacy-debt"


def _product(path, kind, *, address=None):
    data = (str(path.name) + " recorded bytes").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"path": str(address or path), "name": path.name, "kind": kind,
            "sha256": sha256(data).hexdigest(), "size": len(data)}


def _manifest(path, workspace, status, **fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, {"schema_version": 1, "workspace_root": str(workspace), "status": status, **fields})
    return path


@pytest.fixture
def legacy(tmp_path, monkeypatch):
    root, folder = tmp_path / "data", tmp_path / "shared"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    folder.mkdir()
    write_task_result(root, TID, "completed", result="original answer", workspace_root=str(folder),
                      workspace_mode="external", task_attempt=1)
    base = headless.task_artifacts_dir(root, TID)
    def never(*args, **kwargs):
        pytest.fail("an earlier publication does not authorize capturing today's shared folder")
    monkeypatch.setattr(headless, "write_workspace_patch_artifacts", never)
    monkeypatch.setattr(headless, "_directory_direct_artifacts", never)
    return root, folder, base


def _link(path, target):
    try:
        path.symlink_to(target, target_is_directory=True)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"directory links unavailable: {exc}")
    return path


@pytest.mark.parametrize("case", ["physical", "configured-alias", "failed-direct"])
def test_retired_child_with_failed_legacy_capture_settles_gap_and_keeps_good_products(legacy, monkeypatch, case):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from ouroboros.gateway.tasks import api_task_artifact, api_task_get

    root, folder, base = legacy
    # Same-attempt copyback already recorded an answer and locator, but not a current file receipt.
    child = root / "state/headless_tasks" / TID / "data"
    recorded_folder = folder
    if case == "configured-alias":
        alias = _link(root.with_name("configured-data"), root)
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(alias))
        child = alias / child.relative_to(root)
        recorded_folder = _link(folder.with_name("recorded-name"), folder)
    write_task_result(root, TID, "completed", result="original answer", artifact_status="finalizing",
                      child_status="completed", headless_child_drive_root=str(child),
                      child_ref_promotion={"schema_version": 1, "status": "complete"})
    assert not child.exists()
    if case == "failed-direct":
        good = _product(base / "registered_outputs" / "kept.txt", "workspace_registered_output")
        unheld = {**_product(base / "unheld.txt", "workspace_registered_output"), "status": "missing"}
        manifest_fields = {"capture_kind": "directory_direct", "apply_state": "already_applied",
                           "registered_outputs": [good, unheld]}
    else:
        good = _product(base / "files.zip", "workspace_file_outputs")
        outside = _product(base / "foreign.zip", "workspace_file_outputs", address=folder / "foreign.zip")
        patch = _product(base / "workspace.patch", "workspace_patch")
        manifest_fields = {"patch_size": patch["size"], "sha256": patch["sha256"],
                           "file_outputs": [good, outside]}
    failed = _manifest(base / "workspace_patch.json", recorded_folder, "failed", **manifest_fields,
                       errors=[{"type": "file_capture_failed", "message": "one output failed"}])
    saved = {path: path.read_bytes() for path in base.glob("**/*") if path.is_file()}
    assert recover_terminal_task_files(root, set())["recovered"] == [TID]
    row = load_task_result(root, TID)
    assert row["result"] == "original answer" and effective_task_result(root, row)["status"] == "completed"
    assert row["artifact_status"] == "missing" == row["artifact_bundle"]["status"]
    assert not child.exists()
    good_path = Path(good["path"])
    assert {item["path"] for item in row["artifacts"] if item["kind"] == "workspace_capture_history"} == {
        str(failed.resolve()), str(good_path.resolve())}
    with pytest.raises(FileNotFoundError):
        headless.current_workspace_manifest(root, TID, row)
    assert all(path.read_bytes() == data for path, data in saved.items())
    assert TID not in obligations.members(root, "pending_drives")
    app = Starlette(routes=[Route("/api/tasks/{task_id}", api_task_get),
                           Route("/api/tasks/{task_id}/artifacts/{name}", api_task_artifact)])
    app.state.drive_root = root
    with TestClient(app) as client:
        uri = f"/api/tasks/{TID}"
        assert client.get(uri).json()["workspace_capture"]["manifest"] == ""
        for path in (failed, good_path):
            response = client.get(f"{uri}/artifacts/{path.name}", params={"relpath": path.relative_to(base).as_posix()})
            assert response.status_code == 200 and response.content == saved[path]


def test_old_generations_do_not_hide_usable_history_beside_empty_or_unfinished_versions(legacy):
    root, folder, base = legacy
    versions = base / "captures"
    storage = [base, versions / ("4" * 32)]
    expected = set()
    for target in storage:
        saved = _product(target / "workspace.patch", "workspace_patch")
        manifest = _manifest(target / "workspace_patch.json", folder, "ready_with_changes",
                             patch_size=saved["size"], sha256=saved["sha256"])
        expected.update((str(manifest.resolve()), str(Path(saved["path"]).resolve())))
    (versions / ("1" * 32)).mkdir()
    export = _product(versions / ("2" * 32) / "memory_export.json", "memory_export")
    unknown = _product(versions / ("3" * 32) / "workspace.patch", "workspace_patch")
    assert recover_terminal_task_files(root, set())["recovered"] == [TID]
    row = load_task_result(root, TID)
    assert row["artifact_status"] == "missing"
    assert {item["path"] for item in row["artifacts"] if item["kind"] == "workspace_capture_history"} == expected
    for preserved in (export, unknown):
        assert sha256(Path(preserved["path"]).read_bytes()).hexdigest() == preserved["sha256"]
    assert recover_terminal_task_files(root, set())["recovered"] == []


@pytest.mark.parametrize("directory", [True, False], ids=["directory-direct", "git-file-only"])
def test_prior_file_only_manifest_does_not_make_its_old_paths_readable(legacy, directory):
    root, folder, base = legacy
    old_store = base.with_name("unknown-old-store")
    if directory:
        items = [_product(base / "direct.txt", "user_file", address=old_store / "direct.txt")]
        fields = dict(capture_kind="directory_direct", apply_state="already_applied", before="unknown",
                      complete=False, evidence_extent="registered_outputs_only", registered_outputs=items)
    else:
        items = [_product(base / name, kind, address=old_store / name) for name, kind in (
            ("files.zip", "workspace_file_outputs"), ("files.manifest.json", "workspace_file_outputs_manifest"))]
        fields = dict(patch_size=0, sha256="", file_outputs=items,
                      file_output_changes=[{"path": "file", "before": None, "after": {"kind": "file"}}])
    manifest = _manifest(base / "workspace_patch.json", folder, "ready" if directory else "ready_with_changes", **fields)
    saved = {path: path.read_bytes() for path in base.iterdir() if path.is_file()}
    assert recover_terminal_task_files(root, set())["recovered"] == [TID]
    row = load_task_result(root, TID)
    assert row["artifact_status"] == "missing" and effective_task_result(root, row)["status"] == "completed"
    assert [item["path"] for item in row["artifacts"] if item["kind"] == "workspace_capture_history"] == [str(manifest.resolve())]
    with pytest.raises(FileNotFoundError):
        headless.current_workspace_manifest(root, TID, row)
    assert not old_store.exists() and all(path.read_bytes() == data for path, data in saved.items())
    assert recover_terminal_task_files(root, set())["recovered"] == []


@pytest.mark.parametrize("operation", ["delete", "symlink"])
@pytest.mark.parametrize("interrupted", [False, True], ids=["history-only", "interrupted-save"])
def test_boot_recognizes_manifest_only_git_history_without_paying_debt(tmp_path, monkeypatch, operation, interrupted):
    from ouroboros.tools.subagent_integration import _locate_child_patch

    root = tmp_path.resolve() / "data"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    workspace = git_repository(root.with_name("shared-git"))
    large = workspace / "large.bin"
    large.write_bytes(b"a file too big for a text patch\x00")
    commit(workspace)
    large.unlink()
    if operation == "symlink":
        try:
            large.symlink_to("old-target.bin")
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"file links unavailable: {exc}")
    monkeypatch.setattr(workspace_patch_capture, "_PATCH_FILE_REFERENCE_BYTES", 8)
    task = {"workspace_root": str(workspace), "workspace_mode": "external", "task_attempt": 1}
    base = headless.task_artifacts_dir(root, TID)
    records, manifest = headless.write_workspace_patch_artifacts(workspace, base, task=task)
    assert manifest["status"] == "ready_with_changes" and manifest["patch_size"] == 0 and not manifest["sha256"]
    assert manifest["file_outputs"] == []
    [change] = manifest["file_output_changes"]
    assert change["path"] == large.name
    if operation == "delete":
        assert change["after"] is None
    else:
        assert change["after"]["kind"] == "symlink"
    [old] = [Path(row["path"]) for row in records]
    raw = old.read_bytes()
    # The old writer left the manifest, but the settled result does not bind it to this attempt.
    write_task_result(root, TID, "completed", result="original answer", **task)
    (workspace / "later.txt").write_text("a subsequent change\n", encoding="utf-8")
    if interrupted:
        with store.open_store(root, write=True) as txn:
            obligations.drive_capture_started(txn, TID, txn.load(TID))
    else:
        def never(*args, **kwargs):
            pytest.fail("boot recaptured today's shared Git workspace")

        monkeypatch.setattr(headless, "write_workspace_patch_artifacts", never)
    report = recover_terminal_task_files(root, set())
    assert report["recovered"] == [TID] and not report["unresolved"], report
    row = load_task_result(root, TID)
    assert row["result"] == "original answer" and old.read_bytes() == raw
    if interrupted:
        assert row["artifact_status"] == "ready_with_changes"
        assert headless.current_workspace_manifest(root, TID, row).parent.parent == base / "captures"
        assert not any(item["kind"] == "workspace_capture_history" for item in row["artifacts"])
    else:
        assert row["artifact_status"] == "missing"
        assert [(item["kind"], item["path"]) for item in row["artifacts"]] == [("workspace_capture_history", str(old))]
        ctx = SimpleNamespace(task_id="observer", drive_root=root, budget_drive_root=root, task_metadata={})
        _, view, _ = _locate_child_patch(ctx, TID)
        assert view["status"] == "failed" and not view.get("verified_manifest_path")
        with task_file_client(root) as http:
            url = f"/api/tasks/{TID}"
            detail = http.get(url).json()
            assert detail["status"] == "completed" and not detail["workspace_capture"]["manifest"]
            previous = http.get(f"{url}/artifacts/{old.name}")
            assert previous.status_code == 200 and previous.content == raw
    assert TID not in obligations.members(root, "pending_drives")
    assert not recover_terminal_task_files(root, set())["recovered"]


def test_concurrent_handoff_does_not_get_replaced_by_a_historical_gap(legacy, monkeypatch):
    root, folder, base = legacy
    previous = _manifest(base / "workspace_patch.json", folder, "ready_no_changes", patch_size=0)
    earlier = previous.read_bytes()
    inspect = workspace_capture_result.legacy_workspace_materials
    def handoff_during_selection(*args):
        rows = inspect(*args)
        assert rows
        obligations.drive_started(root, {"id": TID, "_phase_generation": "after-selection"})
        return rows
    monkeypatch.setattr(workspace_capture_result, "legacy_workspace_materials", handoff_during_selection)
    assert recover_terminal_task_files(root, set())["unresolved"] == [TID]
    row = load_task_result(root, TID)
    assert not row.get("artifact_status") and row["result"] == "original answer"
    with store.open_store(root, write=False) as txn:
        assert txn.get_row("pending_drives", TID)["handoff"] == "after-selection"
    assert previous.read_bytes() == earlier


def _adopt_with_lone_patch(root, folder, base, attempt=1, *, handoff=None):
    child = headless.prepare_task_drive(root, TID, "empty")
    assert child is not None
    parent = {"parent_task_id": "boot-parent", "root_task_id": "boot-parent", "delegation_role": "subagent"}
    write_task_result(root, parent["parent_task_id"], "completed")
    if handoff:
        obligations.drive_started(root, {"id": TID, "drive_root": str(child), "_phase_generation": handoff})
    lifecycle = {"artifact_status": "finalizing", "child_status": "completed"} if attempt != 1 else {}
    write_task_result(root, TID, "completed", **parent, **lifecycle)
    write_task_result(child, TID, "completed", result="replica answer", workspace_root=str(folder),
                      workspace_mode="external", task_attempt=attempt, **parent)
    copied = headless.adopt_child_drive(root, child, TID)
    assert copied["headless_child_drive_root"] == str(child)
    assert not copied.get("child_drive_root") and not copied.get("drive_root")
    assert copied["artifact_status"] == "finalizing"
    assert copied["child_ref_promotion"]["status"] == "incomplete"
    patch = base / "workspace.patch"
    patch.write_bytes(b"an earlier incomplete workspace capture")
    return child, patch


def _finish_history_transfer(root, child):
    promotion = headless.retry_child_task_refs(root, child, TID)["child_ref_promotion"]
    assert promotion["status"] == "complete" and not promotion["pending_refs"], promotion
    assert load_task_result(root, TID)["artifact_status"] == "finalizing"


def _retire_adopted_drive(root, child):
    # Reproduce the layout an earlier version left before the first workspace save.
    # Current cleanup keeps this drive, as the live-source case below verifies.
    _finish_history_transfer(root, child)
    release_store_handles(child.parent)
    child.parent.rename(root.parent / "retired-before-upgrade")
    assert not child.exists()


def test_a_current_handoff_finishes_capture_before_its_adopted_drive_retires(legacy, monkeypatch):
    from ouroboros.workspace_file_outputs import _directory_direct_artifacts

    root, folder, base = legacy
    child, patch = _adopt_with_lone_patch(root, folder, base, handoff="current")
    patch.unlink()  # no earlier output in this case
    _finish_history_transfer(root, child)
    held = task_custody.settle_child_drive(root, TID, child, live=lambda _: False)
    assert (held["status"], held["reason"]) == ("retained", "post_work_open"), held
    assert child.is_dir()
    monkeypatch.setattr(headless, "_directory_direct_artifacts", _directory_direct_artifacts)
    report = recover_terminal_task_files(root, set())
    assert report["recovered"] == [TID] and not report["unresolved"], report
    assert load_task_result(root, TID)["artifact_status"] == "ready"
    assert TID not in obligations.members(root, "pending_drives")
    retired = task_custody.settle_child_drive(root, TID, child, live=lambda _: False)
    assert retired["status"] == "removed" and not child.exists(), retired


@pytest.mark.parametrize("kind", ["zip", "registered-output"])
def test_retired_first_capture_does_not_reuse_an_unbound_pre_manifest_address(legacy, monkeypatch, kind):
    from ouroboros.workspace_file_outputs import _directory_direct_artifacts

    root, folder, base = legacy
    child, patch = _adopt_with_lone_patch(root, folder, base)
    patch.unlink()  # the old ZIP/held copy was placed before either top-level capture file
    if kind == "zip":
        path = base / "shared.abcdef12.zip"
        with ZipFile(path, "w") as archive:
            archive.writestr("output.txt", "pre-manifest bytes")
    else:
        path = base / "registered_outputs" / "output.txt"
        _product(path, "workspace_registered_output")
    original = path.read_bytes()
    _retire_adopted_drive(root, child)
    with store.open_store(root, write=True) as txn:
        obligations.drive_capture_started(txn, TID, txn.load(TID))
    monkeypatch.setattr(headless, "_directory_direct_artifacts", _directory_direct_artifacts)
    assert recover_terminal_task_files(root, set())["recovered"] == [TID]
    settled = load_task_result(root, TID)
    assert settled["artifact_status"] == "ready" and not settled.get("workspace_capture_gap")
    assert headless.current_workspace_manifest(root, TID, settled).parent.parent == base.resolve() / "captures"
    assert path.read_bytes() == original and TID not in obligations.members(root, "pending_drives")


@pytest.mark.parametrize("legacy_debt", [False, True], ids=["derived-debt", "legacy-debt"])
def test_retired_own_source_with_only_a_lone_patch_records_gap_without_a_capture(legacy, legacy_debt):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from ouroboros.gateway.tasks import api_task_artifact, api_task_get
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch

    root, folder, base = legacy
    child, patch = _adopt_with_lone_patch(root, folder, base)
    raw = patch.read_bytes()
    if legacy_debt:
        obligations.drive_started(root, {"id": TID, "drive_root": str(child)})
    _retire_adopted_drive(root, child)
    with store.open_store(root, write=False) as txn:
        debt = txn.get_row("pending_drives", TID)
    assert (debt is not None) is legacy_debt
    held = load_task_result(root, TID)
    assert held["result"] == "replica answer" and not held.get("late_attempt_results")
    assert effective_task_result(root, held)["status"] == "running"
    recovery = recover_terminal_task_files(root, set())
    assert recovery["recovered"] == [TID] and not recovery["unresolved"], recovery
    settled = load_task_result(root, TID)
    assert settled["result"] == held["result"] and effective_task_result(root, settled)["status"] == "completed"
    assert settled["artifact_status"] == settled["artifact_bundle"]["status"] == "missing"
    assert settled["workspace_capture_gap"] == "retired_source" and not settled["artifacts"]
    assert not child.exists() and list(base.iterdir()) == [patch] and patch.read_bytes() == raw
    assert (TID in obligations.members(root, "pending_drives")) is legacy_debt
    with pytest.raises(FileNotFoundError):
        headless.current_workspace_manifest(root, TID, settled)
    ctx = SimpleNamespace(task_id="boot-parent", drive_root=root, budget_drive_root=root, task_metadata={})
    assert "INTEGRATE_CAPTURE_FAILED" in _integrate_subagent_patch(ctx, task_id=TID, decision="apply")
    assert list(folder.iterdir()) == []

    app = Starlette(routes=[Route("/api/tasks/{task_id}", api_task_get),
                           Route("/api/tasks/{task_id}/artifacts/{name}", api_task_artifact)])
    app.state.drive_root = root
    with TestClient(app) as client:
        uri = f"/api/tasks/{TID}"
        detail = client.get(uri).json()
        assert detail["status"] == "completed" and detail["workspace_capture_gap"] == "retired_source"
        assert detail["workspace_capture"]["status"] == "missing" and detail["workspace_capture"]["manifest"] == ""
        assert [(row["name"], row["kind"], row["measured"]) for row in detail["artifacts"]] == [
            (patch.name, "task_artifact", False)]
        response = client.get(f"{uri}/artifacts/{patch.name}")
        assert response.content == raw and response.headers["x-ouroboros-artifact-identity"] == "unmeasured"
    again = recover_terminal_task_files(root, set())
    assert not again["recovered"] and again["unresolved"] == ([TID] if legacy_debt else [])
    assert settled == load_task_result(root, TID)
    with store.open_store(root, write=False) as txn:
        assert txn.get_row("pending_drives", TID) == debt
    if legacy_debt:
        child = headless.prepare_task_drive(root, TID, "empty")
        write_task_result(child, TID, "completed", result="Late answer for an older attempt", task_attempt=0)
        updated = headless.adopt_child_drive(root, child, TID)
        assert updated["result"] == settled["result"] and updated["workspace_capture_gap"] == "retired_source"
        assert updated["artifact_status"] == "missing" and updated["late_attempt_results"]
        with store.open_store(root, write=False) as txn:
            assert txn.get_row("pending_drives", TID) == debt


@pytest.mark.parametrize("case", ["handoff", "late-attempt", "unreadable", "incomplete", "damaged-manifest"])
def test_lone_patch_does_not_settle_an_unproven_lost_source(legacy, monkeypatch, case):
    from ouroboros import task_results

    root, folder, base = legacy
    child, patch = _adopt_with_lone_patch(root, folder, base, attempt=0 if case == "late-attempt" else 1)
    raw = patch.read_bytes()
    if case == "incomplete":
        retained = task_custody.settle_child_drive(root, TID, child, live=lambda _: False)
        assert (retained["status"], retained["reason"]) == ("retained", "child_refs_pending"), retained
        assert child.is_dir()
        release_store_handles(child)
        child.rename(root.parent / "unexpectedly-displaced-data")  # not a retirement; only the locator is now absent
        assert not child.exists()
    elif case == "unreadable":
        promotion = headless.retry_child_task_refs(root, child, TID)["child_ref_promotion"]
        assert promotion["status"] == "complete", promotion
        read = task_results.load_task_result
        def denied(drive, *args, **kw):
            if Path(drive).resolve() == child.resolve():
                raise PermissionError("source unreadable, not absent")
            return read(drive, *args, **kw)
        monkeypatch.setattr(task_results, "load_task_result", denied)
    else:
        _retire_adopted_drive(root, child)
        if case == "handoff":
            obligations.drive_started(root, {"id": TID, "drive_root": str(child), "_phase_generation": "unpaid-capture"})
        elif case == "damaged-manifest":
            (base / "workspace_patch.json").write_bytes(b"{incomplete")
    before = load_task_result(root, TID)
    recovery = recover_terminal_task_files(root, set())
    assert not recovery["recovered"] and recovery["unresolved"] == [TID]
    assert load_task_result(root, TID) == before and patch.read_bytes() == raw
    assert TID in obligations.members(root, "pending_drives")
    if case == "incomplete":
        assert not recovery["errors"], recovery
        assert before["artifact_status"] == "finalizing" and not before.get("workspace_capture_gap")
        assert before["child_ref_promotion"]["status"] == "incomplete"


@pytest.mark.parametrize("after", [False, True], ids=["before-publication", "after-publication"])
def test_a_new_handoff_survives_a_gap_with_no_historical_rows(legacy, monkeypatch, after):
    root, folder, base = legacy
    child, patch = _adopt_with_lone_patch(root, folder, base)
    raw = patch.read_bytes()
    _retire_adopted_drive(root, child)
    task = {"id": TID, "drive_root": str(child), "workspace_root": str(folder),
            "workspace_mode": "external", "task_attempt": 1, "_phase_generation": "new-handoff"}
    inspect = workspace_capture_result.legacy_workspace_materials
    write = headless.write_task_result

    def during_selection(*args):
        rows = inspect(*args)
        assert not rows
        obligations.drive_started(root, task)
        return rows

    def after_publication(*args, **kwargs):
        row = write(*args, **kwargs)
        if kwargs.get("workspace_capture_gap") == "retired_source":
            obligations.drive_started(root, task)
        return row

    if after:
        monkeypatch.setattr(headless, "write_task_result", after_publication)
    else:
        monkeypatch.setattr(workspace_capture_result, "legacy_workspace_materials", during_selection)
    report = recover_terminal_task_files(root, set())
    assert report["recovered"] == ([TID] if after else []), report
    assert report["unresolved"] == ([] if after else [TID]), report
    row = load_task_result(root, TID)
    assert row["artifact_status"] == ("missing" if after else "finalizing")
    assert row.get("workspace_capture_gap") == ("retired_source" if after else None)
    assert not obligations.drive_finished(root, task, row)
    assert recover_terminal_task_files(root, set())["unresolved"] == [TID]
    with store.open_store(root, write=False) as txn:
        assert txn.get_row("pending_drives", TID)["handoff"] == "new-handoff"
    assert patch.read_bytes() == raw
