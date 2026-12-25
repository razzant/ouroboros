"""Restart must recover one attributable capture without treating discovery as a producer."""

import json
import shutil
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import headless, obligations, store, store_import
from ouroboros.startup_task_files import recover_terminal_task_files
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.task_status import effective_task_result
from ouroboros.utils import atomic_write_json
from tests._store_shared import release_store_handles
from tests._workspace_git import git, git_repository


TID = "capture-owner"


@pytest.fixture
def capture_case(tmp_path, monkeypatch):
    root = tmp_path / "data"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    work = git_repository(tmp_path / "work", unborn=True)
    (work / "kept.txt").write_text("producer bytes\n", encoding="utf-8")
    return root, work


def _publish_legacy(root, task_id, **fields):
    path = store_import.task_result_path(root, task_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, {"task_id": task_id, "_schema_version": 1, "status": "completed", **fields})


def _capture_fields(work):
    return {"workspace_root": str(work), "workspace_mode": "external", "task_attempt": 1}


@pytest.mark.parametrize("set_source", ["directory", "older-export", "legacy-facts", "handoff", "interrupted-save"])
def test_imported_drive_discovery_is_not_a_handoff(capture_case, monkeypatch, set_source):
    root, work = capture_case
    child = root / "state" / "headless_tasks" / TID / "data"
    child.mkdir(parents=True)
    _publish_legacy(root, TID, result="original answer", **_capture_fields(work),
                    status="completed", headless_child_drive_root=str(child), child_status="completed",
                    child_ref_promotion={"schema_version": 1, "status": "complete"})
    _publish_legacy(child, TID, result="original answer", **_capture_fields(work))
    base = headless.task_artifacts_dir(root, TID)
    legacy = base / "workspace_patch.json"
    files, manifest = headless.write_workspace_patch_artifacts(work, base, task=_capture_fields(work))
    assert manifest["status"] == "ready_with_changes" and manifest["patch_size"] > 0
    previous = {Path(item["path"]): Path(item["path"]).read_bytes() for item in files}
    (work / "kept.txt").write_text("another task has changed the shared workspace\n", encoding="utf-8")
    if set_source in {"older-export", "legacy-facts"}:
        path = store_import.set_file_path(root, "pending_drives")
        path.parent.mkdir(parents=True, exist_ok=True)
        facts = {"task_id": TID, "headless_child_drive_root": str(child)}
        if set_source == "older-export":
            facts["drives"] = [str(child)]
        atomic_write_json(path, {TID: facts})
    assert store_import.ensure_current_store(root)["status"] == "completed"
    if set_source == "handoff":
        obligations.drive_started(root, {"id": TID, "drive_root": str(child), "_phase_generation": "recorded-handoff"})
    elif set_source == "interrupted-save":
        partial = base / "captures" / ("b" * 32) / "workspace.patch"
        partial.parent.mkdir(parents=True)
        partial.write_bytes(b"partial publication without a manifest")
        previous[partial] = partial.read_bytes()
        with store.open_store(root, write=True) as txn:
            obligations.drive_capture_started(txn, TID, txn.load(TID))
    current_capture = set_source in {"handoff", "interrupted-save"}
    with store.open_store(root, write=False) as txn:
        assert obligations.explicit_capture_debt(txn.get_row("pending_drives", TID)) is current_capture
    store_import.export_facts(root)
    path = store_import.set_file_path(root, "pending_drives")
    assert obligations.explicit_capture_debt(json.loads(path.read_text())[TID]) is current_capture
    assert recover_terminal_task_files(root, set())["recovered"] == [TID]
    row = load_task_result(root, TID)
    assert row["artifact_status"] == ("ready_with_changes" if current_capture else "missing")
    assert all(path.read_bytes() == raw for path, raw in previous.items())
    if current_capture:
        assert headless.current_workspace_manifest(root, TID, row).parent.parent == base / "captures"
    else:
        assert {item["path"] for item in row["artifacts"] if item["kind"] == "workspace_capture_history"} == {
            str(path) for path in previous}
    second = recover_terminal_task_files(root, set())
    assert not second["recovered"]
    assert (TID in obligations.members(root, "pending_drives")) is (set_source == "legacy-facts")
    if set_source == "legacy-facts":
        assert second["unresolved"] == [TID]
        assert effective_task_result(root, row)["status"] == "completed"
        with store.open_store(root, write=False) as txn:
            assert txn.get_row("pending_drives", TID) == facts  # neither incompatible legacy writer wins attribution
    if set_source == "directory":
        from ouroboros import task_results

        # A new handoff over the gap is still owed. The unchanged refusal doesn't reread its task body.
        obligations.drive_started(root, {"id": TID, "_phase_generation": "new-handoff"})
        assert recover_terminal_task_files(root, set())["unresolved"] == [TID]
        seen, read = [], task_results.load_task_result
        monkeypatch.setattr(task_results, "load_task_result", lambda *a, **kw: seen.append(a[1]) or read(*a, **kw))
        assert recover_terminal_task_files(root, set())["unresolved"] == [TID] and not seen
        atomic_write_json(legacy, {**json.loads(previous[legacy]), "changed": True})
        assert recover_terminal_task_files(root, set())["unresolved"] == [TID] and seen == [TID]
        assert TID in obligations.members(root, "pending_drives")


def test_canonical_handoff_survives_a_failed_fork(capture_case, monkeypatch):
    root, work = capture_case
    def fork_fault(*_):
        raise OSError("fork did not reach its seed receipt")
    with monkeypatch.context() as fault:
        fault.setattr(headless, "_copy_stable_memory", lambda *a, **kw: fork_fault(*a))
        with pytest.raises(OSError, match="seed receipt"):
            headless.prepare_task_drive(root, TID, "forked")
    orphan = headless.task_state_dir(root, TID) / "data"
    assert orphan.is_dir() and headless.prepared_drive_mode(orphan, TID) is None
    # The promotion continues on the pool drive with no drive_root field.
    obligations.drive_started(root, {"id": TID, **_capture_fields(work), "_phase_generation": "canonical-launch"})
    write_task_result(root, TID, "completed", result="canonical answer", **_capture_fields(work))
    load = headless.load_task_result
    def checked_read(drive, *args, **kw):
        assert Path(drive) != orphan, "discovered fork was never the worker's store"
        return load(drive, *args, **kw)
    monkeypatch.setattr(headless, "load_task_result", checked_read)
    assert recover_terminal_task_files(root, set())["recovered"] == [TID]
    row = load_task_result(root, TID)
    assert row["result"] == "canonical answer" and row["artifact_status"] == "ready_with_changes"
    assert TID not in obligations.members(root, "pending_drives")


@pytest.mark.parametrize("child_state", ["empty", "running", "scheduled", "unreadable"])
def test_legacy_handoff_uses_canonical_answer_only_if_discovered_fork_has_no_result(capture_case, monkeypatch, child_state):
    from ouroboros import task_results

    root, work = capture_case
    obligations.drive_started(root, {"id": TID})  # the old writer saved no execution placement
    write_task_result(root, TID, "completed", result="canonical answer", **_capture_fields(work))
    child = headless.task_state_dir(root, TID) / "data"
    child.mkdir(parents=True)
    if child_state in {"running", "scheduled"}:
        write_task_result(child, TID, child_state, **_capture_fields(work))
    elif child_state == "unreadable":
        original = task_results.load_task_result
        def refused(drive, *args, **kwargs):
            if Path(drive).resolve() == child.resolve():
                raise PermissionError("not an absent child result")
            return original(drive, *args, **kwargs)
        monkeypatch.setattr(task_results, "load_task_result", refused)
    report = recover_terminal_task_files(root, set())
    row = load_task_result(root, TID)
    assert row["result"] == "canonical answer"
    if child_state == "empty":
        assert report["recovered"] == [TID] and TID not in obligations.members(root, "pending_drives")
        assert row["artifact_status"] == "ready_with_changes"
    else:
        assert report["unresolved"] == [TID] and TID in obligations.members(root, "pending_drives")
        assert not row.get("artifact_status")


def test_legacy_child_result_probe_checks_only_the_exact_address(tmp_path, monkeypatch):
    from ouroboros import confined_files

    root = tmp_path.resolve()
    drive = root / "state" / "headless_tasks" / TID / "data"
    drive.mkdir(parents=True)
    results, path = store_import.task_results_dir(drive, create=False), store_import.task_result_path(drive, TID, create=False)
    assert store_import.legacy_child_result_present(root, drive, TID) is False
    assert not results.exists()  # an empty drive is probed, never given a result directory
    results.mkdir()
    assert store_import.legacy_child_result_present(root, drive, TID) is False
    path.write_bytes(b"not a result document")  # present at its address; never parsed, admitted or quarantined
    assert store_import.legacy_child_result_present(root, drive, TID) is True
    assert store_import.legacy_child_result_present(root, drive, TID + "-retry") is False
    assert path.read_bytes() == b"not a result document" and list(results.iterdir()) == [path]

    def refused(self, name="", **_):
        raise PermissionError("an unreadable entry is not an absent result")

    with monkeypatch.context() as fault:
        fault.setattr(confined_files.ConfinedDirectory, "identity", refused)
        with pytest.raises(PermissionError):
            store_import.legacy_child_result_present(root, drive, TID)
    shutil.rmtree(drive)
    with pytest.raises(FileNotFoundError):  # a disappeared drive is not an empty result directory
        store_import.legacy_child_result_present(root, drive, TID)


@pytest.mark.parametrize("sibling", ["empty", "settled", "unreadable", "settles_while_waiting"])
def test_unplaced_canonical_capture_checks_both_discovered_layouts_under_custody(capture_case, monkeypatch, sibling):
    from ouroboros import task_custody, task_results

    root, work = capture_case
    root = root.resolve()
    obligations.drive_started(root, {"id": TID})  # old mark: no handoff generation or selected store
    write_task_result(root, TID, "completed", result="canonical answer", **_capture_fields(work))
    fork = headless.task_state_dir(root, TID) / "data"
    fork.mkdir(parents=True)  # a failed optional fork left the destination only
    scratch = root / headless.TASK_DRIVES_DIR / TID
    scratch.mkdir(parents=True)
    (scratch / "ordinary.txt").write_bytes(b"scratch, not a result")

    lock, read = task_custody.task_custody_lock, task_results.load_task_result
    acquired, probed = False, []

    @contextmanager
    def counted_lock(*args, **kwargs):
        nonlocal acquired
        with lock(*args, **kwargs) as held:
            acquired = held
            try:
                if sibling == "settles_while_waiting" and held and not probed:
                    write_task_result(scratch, TID, "completed", result="late scratch result", **_capture_fields(work))
                yield held
            finally:
                acquired = False

    def counted_read(drive, tid, *, strict=False):
        if Path(drive) in {fork, scratch}:
            assert strict and acquired
            probed.append(Path(drive))
            if sibling == "unreadable" and Path(drive) == scratch:
                raise PermissionError("scratch store cannot attest absence")
        return read(drive, tid, strict=strict)

    if sibling == "settled":
        write_task_result(scratch, TID, "completed", result="scratch result", **_capture_fields(work))
    monkeypatch.setattr(task_custody, "task_custody_lock", counted_lock)
    monkeypatch.setattr(task_results, "load_task_result", counted_read)
    if sibling != "empty":
        monkeypatch.setattr(headless, "write_workspace_patch_artifacts", lambda *a, **kw: pytest.fail("ambiguous producer"))

    result = recover_terminal_task_files(root, set())
    assert probed == [fork, scratch]
    row = read(root, TID, strict=True)
    assert row["result"] == "canonical answer" and not row.get("headless_child_drive_root")
    if sibling == "empty":
        assert result["recovered"] == [TID], result
        assert not result["unresolved"] and TID not in obligations.members(root, "pending_drives")
        manifest = headless.current_workspace_manifest(root, TID, row)
        assert row["artifact_status"] == "ready_with_changes"
        assert b"producer bytes" in (manifest.parent / "workspace.patch").read_bytes()
        assert not recover_terminal_task_files(root, set())["recovered"]
        assert read(root, TID, strict=True) == row
    else:
        assert result["unresolved"] == [TID] and not result["recovered"]
        assert TID in obligations.members(root, "pending_drives") and not row.get("artifact_status")
        assert not (headless.task_artifacts_dir(root, TID, create=False) / "workspace_patch.json").exists()
        scratch_result = read(scratch, TID, strict=True) or {}
        assert scratch_result.get("status") == (None if sibling == "unreadable" else "completed")


@pytest.mark.parametrize("case", ["shared", "isolated", "unreadable", "foreign-attempt"])
def test_retired_adopted_drive_recovers_only_its_own_first_capture(capture_case, monkeypatch, case):
    root, work = capture_case
    child = headless.prepare_task_drive(root, TID, "empty")
    if case == "isolated":
        work = git_repository(work.with_name("isolated"))
        (work / "kept.txt").write_text("isolated producer bytes\n", encoding="utf-8")
    facts = _capture_fields(work)
    if case == "isolated":
        # Self-worktree admission pins the actual copied commit; the unborn marker belongs to other paths.
        facts.update(workspace_mode="self_worktree", task_constraint={"mode": "acting_subagent",
            "surface": "self_worktree", "write_root": str(work), "base_sha": git(work, "rev-parse", "HEAD").decode().strip()})
    write_task_result(root, TID, "completed", result="canonical", **facts)
    write_task_result(child, TID, "completed", result="replica", **{
        **facts, "task_attempt": 0 if case == "foreign-attempt" else 1})
    headless.adopt_child_drive(root, child, TID)
    if case != "unreadable":
        release_store_handles(child)
        shutil.rmtree(child)
    else:
        load = headless.load_task_result
        def unavailable(drive, *args, **kw):
            if Path(drive).resolve() == child.resolve():
                raise PermissionError("child result unavailable, not absent")
            return load(drive, *args, **kw)
        monkeypatch.setattr(headless, "load_task_result", unavailable)
    if case in ("shared", "isolated"):
        alias = root.with_name("configured-link")
        try:
            alias.symlink_to(root, target_is_directory=True)
        except OSError:
            alias = root  # Windows runs the custody path even where symlinks are not granted
        assert recover_terminal_task_files(alias, set())["recovered"] == [TID]
        row = load_task_result(root, TID)
        assert effective_task_result(root, row)["status"] == "completed"
        assert row["artifact_status"] == "ready_with_changes"
        assert recover_terminal_task_files(alias, set())["recovered"] == []
    else:
        monkeypatch.setattr(headless, "write_workspace_patch_artifacts", lambda *a, **kw: pytest.fail("unproven source"))
        assert not recover_terminal_task_files(root, set())["recovered"]
        assert TID in obligations.members(root, "pending_drives")
        if case == "unreadable":
            assert "drive_recovery:" + TID not in obligations.members(root, "duty_rest")


@pytest.mark.parametrize("case", ["exact", "partial-copyback", "bad-bytes", "bad-member", "bad-copied-member"])
def test_boot_keeps_the_published_replica_generation(capture_case, monkeypatch, case):
    root, work = capture_case
    child = headless.prepare_task_drive(root, TID, "empty")
    write_task_result(root, TID, "running", **_capture_fields(work), child_drive_root=str(child), artifact_status="pending")
    write_task_result(child, TID, "completed", result="child answer", **_capture_fields(work))
    headless.finalize_task_artifacts(child, {"id": TID})
    row = load_task_result(child, TID)
    base = headless.task_artifacts_dir(root, TID)
    manifest = next(Path(item["path"]) for item in row["artifacts"] if item["kind"] == "workspace_patch_manifest")
    expected = manifest.read_bytes()
    if case == "partial-copyback":
        manifest.replace(base / manifest.name)
    if case == "bad-bytes":
        manifest.write_bytes(expected.replace(b"kept.txt", b"evil.txt"))  # same size, different digest
    if case in {"bad-member", "bad-copied-member"}:
        member = next(Path(item["path"]) for item in row["artifacts"] if item["kind"] == "workspace_patch")
        if case == "bad-copied-member":
            member = member.replace(base / member.name)
        original = member.read_bytes()
        altered = original.replace(b"producer bytes", b"forged-- bytes")
        assert altered != original and len(altered) == len(original)
        member.write_bytes(altered)  # leave both task row and manifest digests unchanged
    (work / "kept.txt").write_text("unrelated later changes\n", encoding="utf-8")
    monkeypatch.setattr(headless, "write_workspace_patch_artifacts", lambda *a, **kw: pytest.fail("recapture instead of copyback"))
    report = recover_terminal_task_files(root, set())
    stored = load_task_result(root, TID)
    if case.startswith("bad-"):
        assert report["unresolved"] == [TID] and stored["artifact_status"] == "pending"
        assert not any(item["kind"] == "workspace_patch_manifest" for item in stored.get("artifacts", []))
        return
    assert report["recovered"] == [TID]
    assert stored["artifact_status"] == "ready_with_changes" and stored["result"] == "child answer"
    assert (base / manifest.name).read_bytes() == expected
    assert any(item.get("kind") == "memory_export" for item in stored["artifacts"])
    assert b"producer bytes" in (base / "workspace.patch").read_bytes()
    from ouroboros.workspace_capture_result import local_capture

    effective = effective_task_result(root, stored)
    _, receipt, _ = local_capture(root, TID, effective, base / manifest.name, store_row=stored)
    assert receipt["manifest_verified"] and receipt["status"] == "ready_with_changes"


@pytest.mark.parametrize("capture_fails", [False, True])
def test_boot_copyback_coalesces_only_its_second_swarm_fold(capture_case, monkeypatch, capture_fails):
    from ouroboros import subagent_metric_events, subagent_metrics, swarm_receipt, swarm_receipt_sources

    root, work = capture_case
    child = headless.prepare_task_drive(root, TID, "empty")
    write_task_result(root, TID, "running", **_capture_fields(work), child_drive_root=str(child), artifact_status="pending")
    write_task_result(child, TID, "completed", result="child answer", **_capture_fields(work))
    swarm_receipt.publish(root, TID)
    calls, tree_inputs = [], swarm_receipt_sources.tree_inputs
    monkeypatch.setattr(swarm_receipt_sources, "tree_inputs", lambda *a, **kw: calls.append(a[1]) or tree_inputs(*a, **kw))
    write = headless.write_task_result
    def publication(drive, task_id, status, **fields):
        if capture_fails and "artifact_finalized_at" in fields:
            raise OSError("capture publication refused")
        return write(drive, task_id, status, **fields)
    monkeypatch.setattr(headless, "write_task_result", publication)
    report = recover_terminal_task_files(root, set())
    assert report["recovered"] == ([] if capture_fails else [TID])
    assert calls == [TID]
    first = load_task_result(root, TID)["swarm_receipt"]
    assert any(row["task_id"] == TID and row["terminal"] for row in first["actor_intervals"])
    request = SimpleNamespace(surface="code_review", task_id=TID)
    slot = SimpleNamespace(route="api_chat", model="test", slot_id="late-seat", subagent_id="", session_profile="",
                           effort="", processing_preference="")
    actor = SimpleNamespace(outcome={"outcome_id": "later", "operation_id": "review-op", "status": "responded",
                                     "parse": "valid", "transport": "success", "usage_ref": {}},
                            usage={"finished_at": "2026-10-22T00:00:09Z"}, raw_text="Reviewed", duration_sec=0,
                            failure_code="", awaiting_since=None)
    subagent_metric_events.review_execution(request, slot, actor, SimpleNamespace(drive_root=root, budget_drive_root=root))
    # Adoption wrote a journal before any metric cursor existed. Let the real maintenance reader publish the suffix.
    assert subagent_metrics.catch_up(root)
    later = load_task_result(root, TID)["swarm_receipt"]
    assert calls[1:] and later["revision"] > first["revision"]
    assert any(row["id"] == "review:later" for row in later["actor_intervals"])


@pytest.mark.parametrize("new_handoff", [False, True])
def test_stop_during_capture_preparation_does_not_report_an_unpaid_debt_recovered(capture_case, monkeypatch, new_handoff):
    from ouroboros.task_store import patch_document

    root, work = capture_case
    write_task_result(root, TID, "completed", result="canonical", **_capture_fields(work), artifact_status="pending")
    obligations.drive_started(root, {"id": TID, "_phase_generation": "first"})
    def stop_between_reads(*_):
        patch_document(root, TID, lambda current: {**current, "status": "cancelled"})
        if new_handoff:
            obligations.drive_started(root, {"id": TID, "_phase_generation": "new"})
    monkeypatch.setattr(headless, "_in_place_capture_inputs", stop_between_reads)
    monkeypatch.setattr(headless, "write_workspace_patch_artifacts", lambda *a, **kw: pytest.fail("Stop raced before capture"))
    report = recover_terminal_task_files(root, set())
    assert report["unresolved"] == ([TID] if new_handoff else [])
    assert (TID in obligations.members(root, "pending_drives")) is new_handoff
    assert load_task_result(root, TID)["status"] == "cancelled"
