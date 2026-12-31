"""Task-owned current-tree copies across source identity and both apply levels."""
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import subagent_worktrees as trees
from ouroboros.artifacts import task_artifact_dir_path
from ouroboros.tools.subagent_integration import _integrate_subagent_patch
from ouroboros.workspace_copies import is_system_copy
from tests._isolated_copy_shared import admit, case as case, parent_context
from tests._workspace_git import git, publish_capture, seeded_repository


def test_current_staged_unstaged_new_and_binary_inputs_return_only_child_delta(case):
    _, source, data, _ = case
    (source / "a.txt").write_bytes(b"base\nparent staged\n")
    git(source, "add", "a.txt")
    (source / "a.txt").write_bytes(b"base\nparent staged\nparent unstaged\n")
    (source / "new.txt").write_bytes(b"new parent input\n")
    (source / "picture.bin").write_bytes(b"parent\x00image")
    head, index, status = git(source, "rev-parse", "HEAD"), (source / ".git/index").read_bytes(), git(source, "status", "--porcelain")
    folder, task = admit(case, "child", "parent")
    assert not (folder / "system.txt").exists()
    assert (folder / "a.txt").read_bytes() == (source / "a.txt").read_bytes()
    assert (folder / "new.txt").read_bytes() == b"new parent input\n"
    assert (folder / "picture.bin").read_bytes() == b"parent\x00image"
    assert git(source, "rev-parse", "HEAD") == head
    assert (source / ".git/index").read_bytes() == index
    assert git(source, "status", "--porcelain") == status
    assert trees.prune_execution_snapshots(set())["removed"] == []
    assert folder.exists()  # task-owned copy is never delegated-run garbage
    (folder / "a.txt").write_bytes((folder / "a.txt").read_bytes() + b"child\n")
    (folder / "picture.bin").write_bytes(b"child\x00image")
    artifacts, manifest = publish_capture(case[2], task)
    patch = (artifacts / "workspace.patch").read_text(encoding="utf-8")
    assert "+child" in patch and "+parent staged" not in patch and "+parent unstaged" not in patch
    assert "new.txt" not in manifest["untracked_included"]
    assert (source / "picture.bin").read_bytes() == b"parent\x00image"
    result = _integrate_subagent_patch(parent_context(case), task_id="child")
    assert "✅ Integrated" in result, result
    assert (source / "a.txt").read_bytes() == b"base\nparent staged\nparent unstaged\nchild\n"
    assert (source / "picture.bin").read_bytes() == b"child\x00image"
    assert (source / "new.txt").read_bytes() == b"new parent input\n"
    assert git(source, "rev-parse", "HEAD") == head
    assert git(source, "diff", "--cached", "--name-only").splitlines() == [b"a.txt", b"picture.bin"]


@pytest.mark.parametrize("drift", [False, True])
def test_a_result_still_returns_after_its_copy_went_and_git_collected_the_dirty_base(case, monkeypatch, drift):
    """A copy of a dirty source starts from a commit only its own branch holds. Once the copy is retired Git may collect
    it: the capture's own record of that base then proves drift, for the patch and for file results, a new file's
    absence included."""
    _, source, data, _ = case
    monkeypatch.setattr("ouroboros.workspace_patch_capture._PATCH_FILE_REFERENCE_BYTES", 64)
    (source / "data.bin").write_bytes(b"a\x00" * 64)
    git(source, "add", "data.bin")
    git(source, "commit", "-qm", "large file")
    (source / "a.txt").write_bytes(b"base\nparent unstaged\n")
    folder, task = admit(case, "child", "parent")
    (folder / "a.txt").write_bytes(b"base\nparent unstaged\nchild\n")
    (folder / "data.bin").write_bytes(b"b\x00" * 64)
    (folder / "new.bin").write_bytes(b"child\x00image")
    _, manifest = publish_capture(data, task)
    assert {row["path"]: row["before"] is None for row in manifest["file_output_changes"]} == {"data.bin": False, "new.bin": True}
    base = task["workspace_copy"]["baseline_sha"]
    assert trees.prune_orphans(retention_days=0, data_dir=data, live=lambda _task: False)["removed"] == 1 and not folder.exists()
    git(source, "reflog", "expire", "--expire=now", "--all")
    git(source, "gc", "-q", "--prune=now")
    assert subprocess.run(["git", "cat-file", "-e", base], cwd=source, capture_output=True).returncode != 0
    if drift:
        (source / "a.txt").write_bytes(b"base\nparent moved on\n")
    out = _integrate_subagent_patch(parent_context(case), task_id="child")
    assert ("source files changed since copy: a.txt" in out) if drift else ("✅ Integrated" in out), out
    assert "The copy" not in out and ("The patch is retained." in out) is drift, "the copy has gone"
    assert (source / "a.txt").read_bytes() == (b"base\nparent moved on\n" if drift else b"base\nparent unstaged\nchild\n")
    assert (source / "data.bin").read_bytes() == (b"a\x00" if drift else b"b\x00") * 64
    assert (source / "new.bin").exists() is not drift and (drift or (source / "new.bin").read_bytes() == b"child\x00image")


def test_the_recorded_base_of_a_file_result_answers_only_once_git_cannot(case, monkeypatch):
    """While Git can read the base commit, its own answer checks the recorded side; a base it collected is answered by
    the capture's record, which must name the path as the result does."""
    from ouroboros.workspace_file_outputs import file_output_changes, prepare_file_outputs

    _, source, data, _ = case
    monkeypatch.setattr("ouroboros.workspace_patch_capture._PATCH_FILE_REFERENCE_BYTES", 64)
    (source / "data.bin").write_bytes(b"other\x00" * 64)
    git(source, "add", "data.bin")
    git(source, "commit", "-qm", "another base")
    other = git(source, "rev-parse", "HEAD").decode().strip()
    (source / "data.bin").write_bytes(b"a\x00" * 64)
    git(source, "commit", "-qam", "the base")
    folder, task = admit(case, "child", "parent")
    (folder / "data.bin").write_bytes(b"b\x00" * 64)
    published, manifest = publish_capture(data, task)
    rows, recorded = file_output_changes(manifest, published), manifest["baseline_entries"]
    base, gone = task["workspace_copy"]["baseline_sha"], "1" * len(other)
    assert [row["path"] for row in rows] == ["data.bin"] == list(recorded)

    def prepared(baseline, entries):
        with prepare_file_outputs(rows, source, baseline_sha=baseline, baseline_entries=entries) as outputs:
            return outputs.paths

    assert prepared(base, recorded) == prepared(gone, recorded) == ["data.bin"]
    with pytest.raises(ValueError, match="baseline mismatch"):
        prepared(other, recorded)
    for entries in (None, {}):
        with pytest.raises(subprocess.CalledProcessError):
            prepared(gone, entries)


def test_nested_copy_sees_parent_work_and_bubbles_child_delta(case):
    _, source, _, _ = case
    child, child_task = admit(case, "child", "parent")
    (child / "a.txt").write_bytes(b"base\nchild\n")
    grand, grand_task = admit(case, "grand", "child", child)
    assert (grand / "a.txt").read_bytes() == b"base\nchild\n"
    (grand / "a.txt").write_bytes(b"base\nchild\ngrand\n")
    publish_capture(case[2], grand_task)
    child_ctx = parent_context(case, "child", child, child_task)
    out = _integrate_subagent_patch(child_ctx, task_id="grand")
    assert "✅ Integrated" in out, out
    assert (source / "a.txt").read_bytes() == b"base\n"
    publish_capture(case[2], child_task)
    out = _integrate_subagent_patch(parent_context(case), task_id="child")
    assert "✅ Integrated" in out, out
    assert (source / "a.txt").read_bytes() == b"base\nchild\ngrand\n"
    assert trees.remove_worktree(task_id="child")
    assert trees.remove_worktree(task_id="grand")
    assert git(source, "branch", "--list", "subagent/*") == b""


def test_a_folderless_roots_task_drive_copy_reaches_a_worktree_child_and_takes_its_patch_back(case):
    """A root without a project folder keeps its code copy in its own task drive (C11). A worktree child starts from
    it and writes its own copy outside runtime data; the copy's Git records sit in the source's repository while the
    child's copy lives (a worktree entry, a ``subagent/<child>`` branch) and leave when it is retired. The child's
    patch returns into the task drive copy under the root's own write rights. The finished root's drive is held while
    the copy lives (its checkout is linked into the drive's repository) and goes once the copy is retired."""
    from ouroboros.headless import prune_task_drives
    from ouroboros.review_state_custody import source_loan_probe
    from ouroboros.task_custody import settle_child_drive
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.registry import ToolContext

    system, _, data, copies = case
    drive = data / "task_drives" / "parent"
    source = seeded_repository(drive / "candidate", {"a.txt": b"base\n"})
    folder, task = admit(case, "child", "parent", source)
    assert folder.resolve().is_relative_to(copies.resolve()) and not folder.resolve().is_relative_to(data.resolve())
    branches = ("for-each-ref", "--format=%(refname)", "refs/heads/subagent/")
    assert git(source, *branches) == b"refs/heads/subagent/child\n"
    listed = folder.resolve().as_posix().encode()  # Git names worktrees with forward slashes on Windows too
    assert listed in git(source, "worktree", "list", "--porcelain")
    (folder / "a.txt").write_bytes(b"base\nchild\n")
    publish_capture(data, task)
    root = ToolContext(repo_dir=system, drive_root=data, task_id="parent", project_id="folderless",
                       task_metadata={"project_id": "folderless"})
    out = _integrate_subagent_patch(root, task_id="child")
    assert "✅ Integrated" in out, out
    assert (source / "a.txt").read_bytes() == b"base\nchild\n" and git(source, "show", ":a.txt") == b"base\nchild\n"
    write_task_result(data, "parent", "completed", result="Done.", child_drive_root=str(drive))
    held = settle_child_drive(data, "parent", drive, live=lambda _task: False)
    assert held == {"status": "retained", "reason": "copy_source_in_use", "published": 0} and source.is_dir()
    assert source_loan_probe(data)(drive) == "copy_source_in_use"  # the Storage preview offers it as held, too
    rested, rest = {}, {}
    kept = prune_task_drives(data, retention_days=0, live=lambda _task: False, rested=rested, rest=rest)
    assert not kept["pruned"] and drive.is_dir() and "parent" not in rested and rest == {}  # asked again next pass
    assert git(folder, "status", "--porcelain") == b" M a.txt\n"  # the copy's Git link still reads
    assert trees.remove_worktree(task_id="child") and not folder.exists()
    assert git(source, *branches) == b""
    assert listed not in git(source, "worktree", "list", "--porcelain")
    assert source_loan_probe(data)(drive) == ""
    gone = prune_task_drives(data, retention_days=0, live=lambda _task: False, rested=rested, rest=rest)
    assert [row["task_id"] for row in gone["pruned"]] == ["parent"] and not drive.exists()


def test_a_drive_is_held_while_any_copy_names_a_source_in_it_and_unknown_records_hold(case, monkeypatch):
    """The hold names a copy's source in THIS drive, by any record that still depends on it: a grandchild made from the
    child's copy keeps it through its Git directory after the child retired; a copy of a linked worktree there whose
    repository lies outside runtime data, through its checkout (the child's patch returns there, and Git may still run
    or read objects through it: Astra REV3 C3, C4); an older row without a Git store, by its checkout; a spelling of
    another case is the same folder; a delegated row whose checkout and pins are both released holds nothing. Another
    task's drive, a prepared
    layout of the same id, the canonical root and the drives folder stay free. A record that cannot be read now, a
    legacy registry awaiting its import and an unlistable folder hold every drive (unknown, never absent) and are never
    remembered, though one Storage plan reads them once; a record corrupt for good names nothing."""
    from ouroboros import private_copy_read, subagent_worktrees, workspace_copies
    from ouroboros.utils import atomic_write_json
    from ouroboros.review_state_custody import source_lending_hold, source_loan_probe

    _, _, data, _ = case
    drive = data / "task_drives" / "parent"
    source = seeded_repository(drive / "candidate", {"a.txt": b"base\n"})
    child, _task = admit(case, "child", "parent", source)
    admit(case, "grand", "child", child)
    assert trees.remove_worktree(task_id="child") and source_lending_hold(data, drive) == "copy_source_in_use"
    for free in (data / "task_drives" / "other", data / "state" / "headless_tasks" / "parent" / "data"):
        assert workspace_copies.copy_source_hold(data, free) == "" == source_lending_hold(data, free), free
    for never_lent in (data, data / "task_drives"):  # a folder holding drives is no drive: the lending gate skips it
        assert source_lending_hold(data, never_lent) == "", never_lent
    assert trees.remove_worktree(task_id="grand") and source_lending_hold(data, drive) == ""
    linked = data / "task_drives" / "lent" / "linked"  # the live install's one such record: a C15 child, 28.11
    git(case[1], "worktree", "add", "-q", "--detach", str(linked))
    admit(case, "outside-store", "lent", linked)
    assert source_lending_hold(data, linked.parent) == "copy_source_in_use"
    records = data / "state" / "private_copies"

    def record(name, **row):  # written as the copy primitive writes a record: replaced whole, never edited in place
        atomic_write_json(records / f"{name}-000000000000.json", {"path": f"/copies/{name}", **row})

    other = data / "task_drives" / "other"
    record("cased", repo_dir=str(other).upper(), git_dir=str(other / "repo" / ".git").upper())
    assert source_lending_hold(data, other) == "copy_source_in_use"  # one folder, whatever case a record spelled
    record("cased", repo_dir=str(other / "repo"))  # no Git store recorded: its removers use the source checkout
    assert source_lending_hold(data, other) == "copy_source_in_use"
    (records / "cased-000000000000.json").unlink()
    released = {"kind": "delegated_exec", "target_root": str(other), "git_dir": str(other / ".git")}
    record("released", **released, checkout_released=True, pins_released=True)
    assert source_lending_hold(data, other) == ""
    record("released", **released, checkout_released=True)  # its pins still reach the drive's repository
    assert source_lending_hold(data, other) == "copy_source_in_use"
    (records / "released-000000000000.json").unlink()
    (records / "torn-000000000000.json").write_text("{", "utf-8")
    assert workspace_copies.copy_source_hold(data, other) == ""  # corrupt for good: kept and reported by its owner
    real = subagent_worktrees._parse_record
    monkeypatch.setattr(subagent_worktrees, "_parse_record", lambda file: (
        (_ for _ in ()).throw(PermissionError(file)) if file.name.startswith("torn") else real(file)))
    workspace_copies._HELD_LAYOUTS.clear()
    assert workspace_copies.copy_source_hold(data, other) == "copy_records_unreadable"
    reads, read = [], private_copy_read.read_records
    monkeypatch.setattr(private_copy_read, "read_records", lambda folder=None: reads.append(folder) or read(folder))
    probe = source_loan_probe(data)  # one Storage plan over many drives reads the unknown records once
    assert {probe(data / "task_drives" / name) for name in "abc"} == {"copy_records_unreadable"} and len(reads) == 1
    monkeypatch.setattr(private_copy_read, "read_records", read)
    monkeypatch.setattr(subagent_worktrees, "_parse_record", real)
    assert workspace_copies.copy_source_hold(data, other) == ""  # the unknown answer was not remembered
    assert workspace_copies.copy_source_hold(data, other) == ""  # a complete reading is kept for the next check
    with subagent_worktrees._record_lock("/copies/elsewhere", data, op="a maintenance pass's look"):
        assert workspace_copies.copy_source_hold(data, other, fresh=False) == ""  # a lock moves no record
    assert workspace_copies.copy_source_hold(data, other, fresh=False) == ""
    for unknown in (private_copy_read.RecordsRead(unlistable=True), private_copy_read.RecordsRead(import_pending=True)):
        record(f"moved-{len(unknown.rows)}-{unknown.unlistable}")  # the folder moves: the next check reads again
        monkeypatch.setattr(private_copy_read, "read_records", lambda _data, read=unknown: read)
        assert workspace_copies.copy_source_hold(data, other) == "copy_records_unreadable", unknown
        # The unknown answer left no older reading behind for a last check that reuses one.
        assert workspace_copies.copy_source_hold(data, other, fresh=False) == "copy_records_changed", unknown


def test_a_data_root_without_copy_records_is_one_kept_reading(tmp_path, monkeypatch):
    """No copy has been made yet: the absent records folder is kept as an empty reading (Carbon REV2 F2). A
    retirement's last check under the queue lock reads no record: the first record appearing since its first gate makes
    it hold as changed (Astra REV2 C1). A legacy registry restored beside a complete reading is unknown and holds at
    once, whatever the records folder did (Astra REV2 C2)."""
    from ouroboros import private_copy_read, workspace_copies
    from ouroboros.review_state_custody import source_lending_hold, source_loan_probe
    from ouroboros.utils import atomic_write_json

    data = tmp_path / "data"
    x = data / "task_drives" / "x"
    x.mkdir(parents=True)
    assert workspace_copies.copy_source_hold(data, x) == ""
    records = data / "state" / "private_copies"  # the install's first record lands between the two checks
    atomic_write_json(records / "first-000000000000.json", {"path": "/copies/first", "repo_dir": str(tmp_path / "w")})
    real = private_copy_read.read_records
    monkeypatch.setattr(private_copy_read, "read_records", lambda _data: (_ for _ in ()).throw(AssertionError("read")))
    assert workspace_copies.copy_source_hold(data, x, fresh=False) == "copy_records_changed"
    monkeypatch.setattr(private_copy_read, "read_records", real)
    assert workspace_copies.copy_source_hold(data, x) == "" == workspace_copies.copy_source_hold(data, x, fresh=False)
    (data / "state" / "subagent_worktrees.json").write_text("[]", encoding="utf-8")  # the records folder unmoved
    assert source_lending_hold(data, x) == "copy_records_unreadable" == source_loan_probe(data)(x)
    assert workspace_copies.copy_source_hold(data, x, fresh=False) == "copy_records_changed"


def test_a_copy_recorded_while_its_sources_drive_retires_holds_it_and_the_move_reads_no_record(case, monkeypatch):
    """A worktree child's record can land while its parent's drive retires, after the first gate read the records
    (Phase A's work can take long): read again right before Phase B, it holds the drive (Astra REV2 C1). One landing
    while Phase B waits for its guard holds it as changed, decided by a ``stat`` alone: no copy record is read under the
    queue lock. With no copy the drive goes."""
    import contextlib

    from ouroboros import drive_use, private_copy_read, task_custody
    from ouroboros.task_custody import settle_child_drive
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import services
    from ouroboros.utils import atomic_write_json

    _, _, data, _ = case
    drive = data / "task_drives" / "parent"
    (drive / "candidate").mkdir(parents=True)
    write_task_result(data, "parent", "completed", result="Done.", child_drive_root=str(drive))
    late, locked, preserve, read = data / "state" / "private_copies" / "late-000000000000.json", [], (
        services.preserve_drive_service_logs), private_copy_read.read_records

    def publish():
        atomic_write_json(late, {"path": "/copies/late", "repo_dir": str(drive / "candidate"),
                                 "git_dir": str(drive / "candidate" / ".git")})

    def guard(publishing):
        @contextlib.contextmanager
        def held():
            if publishing:
                publish()
            locked.append(True)
            try:
                yield True
            finally:
                locked.clear()
        return held

    monkeypatch.setattr(private_copy_read, "read_records", lambda folder=None: (
        pytest.fail("a copy record read under the queue lock") if locked else read(folder)))
    monkeypatch.setattr(services, "preserve_drive_service_logs", lambda *args: (publish(), preserve(*args))[1])
    held = settle_child_drive(data, "parent", drive, live=lambda _task: False, guard=guard(False))
    assert (held["status"], held["reason"]) == ("retained", "copy_source_in_use") and drive.is_dir()
    monkeypatch.setattr(services, "preserve_drive_service_logs", preserve)
    late.unlink()
    # One that lands after the family is proven moves the records' generation: read again off the lock, it holds.
    changed = settle_child_drive(data, "parent", drive, live=lambda _task: False, guard=guard(True))
    assert (changed["status"], changed["reason"]) == ("retained", "copy_source_in_use") and drive.is_dir()
    # Asked again on the next pass, never laid to rest by a verdict a copy record cannot move (Fable REV3 R3-1).
    assert {"copy_source_in_use", "copy_records_unreadable", "copy_records_changed"} <= task_custody.TRANSIENT_RETENTIONS
    late.unlink()
    # Another work's record that lands while the family is proven is read before Phase B: it holds nothing of this drive.
    observe = drive_use.DriveUse.observe

    def proven_meanwhile(probe, *args):
        if probe.moving:
            atomic_write_json(late, {"path": "/copies/late", "repo_dir": "/elsewhere", "git_dir": "/elsewhere/.git"})
        return observe(probe, *args)

    monkeypatch.setattr(drive_use.DriveUse, "observe", proven_meanwhile)
    gone = settle_child_drive(data, "parent", drive, live=lambda _task: False, guard=guard(False))
    assert gone["status"] == "removed" and not drive.exists() and late.is_file()


@pytest.mark.parametrize("mode", ["light", "advanced", "cyber_pro"])
def test_foreign_copy_uses_foreign_policy_in_every_mode(case, monkeypatch, mode):
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", mode)
    folder, task = admit(case, "child", "parent")
    assert task["workspace_copy"]["source_is_system_repo"] is False
    assert not is_system_copy(parent_context(case, "child", folder, task))
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.process_interpreters import _surface_for
    from ouroboros.tool_access import build_resolved_resource_binding
    from ouroboros.contracts.task_constraint import normalize_task_constraint
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **kw: (True, ""))
    child_ctx = parent_context(case, "child", folder, task)
    registry = ToolRegistry(repo_dir=case[0], drive_root=case[2])
    registry.set_context(child_ctx)
    result = registry.execute("write_file", {"root": "active_workspace", "path": "BIBLE.md", "content": "ordinary foreign project file\n"})
    assert (folder / "BIBLE.md").read_bytes() == b"ordinary foreign project file\n", result
    if mode != "cyber_pro":  # Existing Cyber authority does not preempt the shell.
        blocked = registry.execute("run_command", {"cmd": "git commit -am forbidden"})
        assert "WORKSPACE_GIT_BLOCKED" in str(blocked), blocked
    binding = build_resolved_resource_binding(child_ctx, root="active_workspace", path=".", operation="shell")
    assert _surface_for(child_ctx, binding, normalize_task_constraint(task["task_constraint"])) == "external_workspace"
    publish_capture(case[2], task)
    out = _integrate_subagent_patch(parent_context(case), task_id="child")
    assert "✅ Integrated" in out, out


def test_source_drift_and_wrong_parent_keep_captured_copy(case):
    _, source, _, _ = case
    (source / "a.txt").write_bytes(b"parent uncommitted\n")
    folder, task = admit(case, "child", "parent")
    (folder / "a.txt").write_bytes(b"child\n")
    artifacts, _ = publish_capture(case[2], task)
    (source / "a.txt").write_bytes(b"concurrent parent\n")
    staged = git(source, "ls-files", "--stage", "--", "a.txt")
    out = _integrate_subagent_patch(parent_context(case), task_id="child")
    assert "INTEGRATE_CONFLICT" in out and "changed since copy: a.txt" in out, out
    assert "No file or patch apply was attempted" in out and "The copy and patch are retained" in out, out
    assert "staged=true" in out and "vcs_restore" not in out, out
    assert git(source, "ls-files", "--stage", "--", "a.txt") == staged
    assert (source / "a.txt").read_bytes() == b"concurrent parent\n"
    assert folder.exists() and (artifacts / "workspace.patch").exists()
    wrong = parent_context(case, source=case[0])
    assert "INTEGRATE_TARGET_FORBIDDEN" in _integrate_subagent_patch(wrong, task_id="child", target_root=str(case[0]))


@pytest.mark.parametrize("split", ["staged-and-edited", "staged-and-missing", "file-result", "unmerged"])
def test_a_clean_copy_refuses_a_later_index_split_before_any_write(case, monkeypatch, split):
    if split == "file-result":
        from ouroboros import workspace_patch_capture
        monkeypatch.setattr(workspace_patch_capture, "_PATCH_FILE_REFERENCE_BYTES", 80)
    _, source, _, _ = case
    name = "a.txt"
    if split == "file-result":
        (source / name).write_bytes(b"binary\0" * 16)
        git(source, "add", "--", name); git(source, "commit", "-qm", "file result base")
    before = (source / name).read_bytes()
    child, task = admit(case, "child", "parent")
    assert task["workspace_copy"]["source_index_clean"]
    (child / name).write_bytes(before + b"child edit\n")
    (child / "neighbor.txt").write_bytes(b"child's independent edit\n")
    artifacts, manifest = publish_capture(case[2], task)
    assert bool(manifest.get("file_output_changes")) is (split == "file-result")
    result = artifacts / "workspace.patch"
    saved = result.read_bytes()
    if split == "unmerged":
        _conflict_at(source, name)
    else:
        (source / name).write_bytes(b"owner staged selection\n"); git(source, "add", "--", name)
        if split == "staged-and-missing":
            (source / name).unlink()
        else:
            (source / name).write_bytes(before if split == "file-result" else b"owner working edit\n")
    indexed = (source / ".git/index").read_bytes()
    live = (source / name).read_bytes() if (source / name).exists() else None
    out = _integrate_subagent_patch(parent_context(case), task_id="child")
    assert "INTEGRATE_CONFLICT" in out and name in out and "No file or patch apply was attempted" in out, out
    assert "vcs_restore" not in out and (source / ".git/index").read_bytes() == indexed
    assert not (source / "neighbor.txt").exists()
    assert ((source / name).read_bytes() if (source / name).exists() else None) == live
    assert child.exists() and result.read_bytes() == saved


def _conflict_at(source, path):
    import subprocess

    oid = git(source, "rev-parse", f"HEAD:{path}").strip().decode("ascii")
    rows = f"0 {'0' * len(oid)}\t{path}\n" + "".join(f"100644 {oid} {stage}\t{path}\n" for stage in (1, 2, 3))
    subprocess.run(["git", "update-index", "--index-info"], cwd=source, input=rows.encode("ascii"),
                   check=True, capture_output=True)
    assert len(git(source, "ls-files", "--unmerged", "--", path).splitlines()) == 3


@pytest.mark.parametrize("selection", ["unmerged", "assume-unchanged", "skip-worktree", "intent-to-add"])
def test_plain_copy_preserves_conflict_stages_refuses_hidden_choices_and_stages_intent(case, selection):
    _, source, _, _ = case
    path = "a.txt"
    (source / path).write_bytes(b"work already on disk\n")
    if selection == "unmerged":
        _conflict_at(source, path)
    elif selection == "intent-to-add":
        path = "draft.txt"
        (source / path).write_bytes(b"draft work\n"); git(source, "add", "-N", "--", path)
    else:
        (source / path).write_bytes(b"different index choice\n"); git(source, "add", "--", path)
        git(source, "update-index", "--" + selection, "--", path)
        (source / path).write_bytes(b"work already on disk\n")
    original = (source / path).read_bytes()
    before = git(source, "ls-files", "--stage", "-v", "-z", "--", path)
    child, task = admit(case, "child", "parent")
    assert (child / path).read_bytes() == original
    (child / path).write_bytes(b"child edit\n"); (child / "neighbor.txt").write_bytes(b"neighbor\n")
    publish_capture(case[2], task)
    out = _integrate_subagent_patch(parent_context(case), task_id="child")
    if selection in ("assume-unchanged", "skip-worktree"):
        assert "No file or patch apply was attempted" in out and selection in out and path in out, out
        assert (source / path).read_bytes() == original and not (source / "neighbor.txt").exists()
    else:
        assert "✅ Integrated" in out and (source / path).read_bytes() == b"child edit\n", out
        assert git(source, "show", ":neighbor.txt") == b"neighbor\n"
        if selection == "intent-to-add":
            assert git(source, "show", f":{path}") == b"child edit\n"
            return
        assert f"{path} (unmerged)" in out, out
    assert git(source, "ls-files", "--stage", "-v", "-z", "--", path) == before


@pytest.mark.parametrize("real_edit", [False, True])
def test_copy_only_refuses_a_file_directory_collision_with_a_separate_index_choice(case, real_edit):
    _, source, _, _ = case
    (source / "folder").mkdir()
    name = "folder/old.txt"
    (source / name).write_bytes(b"old\n"); git(source, "add", "--", name); git(source, "commit", "-qm", "old shape")
    if real_edit:
        (source / name).write_bytes(b"prepared version\n"); git(source, "add", "--", name)
    (source / name).unlink(); (source / "folder").rmdir(); (source / "folder").write_bytes(b"new shape\n")
    child, task = admit(case, "child", "parent")
    assert (child / "folder").read_bytes() == b"new shape\n"
    (child / "folder").write_bytes(b"edit to new shape\n"); (child / "neighbor.txt").write_bytes(b"neighbor\n")
    publish_capture(case[2], task)
    before = (source / ".git/index").read_bytes()
    out = _integrate_subagent_patch(parent_context(case), task_id="child")
    if real_edit:
        assert "No file or patch apply was attempted" in out and name in out, out
        assert (source / ".git/index").read_bytes() == before and not (source / "neighbor.txt").exists()
        assert (source / "folder").read_bytes() == b"new shape\n"
    else:
        assert "✅ Integrated" in out and git(source, "show", ":folder") == b"edit to new shape\n", out


@pytest.mark.parametrize("case_kind", ["untouched", "edited", "edited-with-real-drift"])
def test_clean_copy_uses_the_plain_door_only_when_raw_crlf_is_the_only_difference(case, case_kind):
    import os

    _, source, _, _ = case
    raw = b"legacy raw\r\nsecond\r\n"
    a, neighbor = source / "a.txt", source / "neighbor.txt"
    git(source, "config", "core.autocrlf", "false")
    a.write_bytes(raw); neighbor.write_bytes(b"one\n" + b"unchanged\n" * 25 + b"last\n")
    git(source, "add", "--", "a.txt", "neighbor.txt"); git(source, "commit", "-qm", "raw legacy file")
    (source / ".gitattributes").write_bytes(b"/a.txt text eol=lf\n")
    git(source, "add", "--", ".gitattributes"); git(source, "commit", "-qm", "attributes alone")
    seen = a.stat()
    os.utime(a, ns=(seen.st_atime_ns, seen.st_mtime_ns + 10**10))
    assert git(source, "--no-optional-locks", "diff", "--name-only", "HEAD").splitlines() == [b"a.txt"]
    child, task = admit(case, "child", "parent")
    binding = task["workspace_copy"]
    assert binding["source_index_clean"] and binding["target_head"] == binding["baseline_sha"]
    assert (child / "a.txt").read_bytes() == raw
    if case_kind != "untouched":
        (child / "a.txt").write_bytes(b"child\nsecond\n")
    (child / neighbor.name).write_bytes(neighbor.read_bytes().replace(b"last\n", b"child\n"))
    artifacts, _ = publish_capture(case[2], task)
    assert (b"b/a.txt" in (artifacts / "workspace.patch").read_bytes()) == (case_kind != "untouched")
    if case_kind == "edited-with-real-drift":
        neighbor.write_bytes(neighbor.read_bytes().replace(b"one\n", b"owner\n")); git(source, "add", "--", neighbor.name)
    before = (source / ".git/index").read_bytes(), neighbor.read_bytes()
    out = _integrate_subagent_patch(parent_context(case), task_id="child")
    if case_kind == "edited-with-real-drift":
        assert "No file or patch apply was attempted" in out and "a.txt" in out and neighbor.name in out, out
        assert a.read_bytes() == raw and ((source / ".git/index").read_bytes(), neighbor.read_bytes()) == before
    else:
        assert "✅ Integrated" in out, out
        assert git(source, "show", ":neighbor.txt").endswith(b"child\n")
        expected = raw if case_kind == "untouched" else b"child\nsecond\n"
        assert git(source, "show", ":a.txt") == a.read_bytes() == expected


def test_sibling_leaf_snapshot_and_actual_recursion_check(case):
    _, source, data, copies = case
    folder, task = admit(case, "child", "parent")
    leaf = trees.provision_execution_snapshot(target_root=folder, task_id="child", snapshot_id="leaf")
    assert Path(leaf.path).parent == folder.parent
    assert (Path(leaf.path) / "a.txt").read_bytes() == b"base\n"
    with pytest.raises(ValueError, match="overlaps"):
        trees.provision_execution_snapshot(target_root=folder, task_id="nested", snapshot_id="recursive",
                                            worktree_root=folder / "inside", data_dir=data)
    with pytest.raises(ValueError, match="overlaps"):
        trees.provision_worktree(repo_dir=folder, task_id="child", worktree_root=copies, data_dir=data)
    assert (folder / "a.txt").read_bytes() == b"base\n"
    assert (source / "a.txt").read_bytes() == b"base\n"
    assert trees.remove_worktree(task_id="child")
    assert Path(leaf.path).exists()  # shared task id does not select the leaf's row
    assert trees.find_execution_snapshot("leaf") is not None
    assert trees.remove_execution_snapshot("leaf")
    assert git(source, "for-each-ref", "--format=%(refname)", "refs/ouroboros/delegated/") == b""


def test_legacy_copy_keeps_own_body_identity(case):
    folder, task = admit(case, "child", "parent", case[0])
    ctx = parent_context(case, "child", folder, task)
    assert is_system_copy(ctx)
    ctx.task_metadata = {}
    assert is_system_copy(ctx)


def test_task_copy_refusal_never_initializes_plain_folder(case):
    plain = case[1].parent / "plain"
    plain.mkdir()
    with pytest.raises(ValueError, match="not a git working tree"):
        trees.provision_worktree(repo_dir=plain, task_id="plain")
    assert not (plain / ".git").exists()


def test_real_queued_terminal_and_copyback_preserve_source_binding(case, monkeypatch):
    from ouroboros.agent_task_pipeline import _store_task_result
    from ouroboros.headless import copy_child_task_result, finalize_task_artifacts
    from ouroboros.task_results import load_task_result
    from supervisor.task_dispatch import build_scheduled_task_payload

    folder, admitted = admit(case, "child", "parent")
    child_drive = case[2].parent / "child-drive"
    child_drive.mkdir()
    queued = build_scheduled_task_payload({
        "tid": "child", "parent_id": "parent", "desc": "Change the project", "text": "Change it",
        "expected_output": "patch", "role": "builder", "depth": 1,
        "root_task_id": "parent", "delegation_role": "subagent", "memory_mode": "empty",
        "drive_root": str(child_drive), "child_drive_root": str(child_drive),
        "budget_drive_root": str(case[2]), "workspace_root": str(folder),
        "workspace_mode": "self_worktree", "task_constraint": admitted["task_constraint"],
        "workspace_copy": admitted["workspace_copy"],
    })
    assert queued["metadata"]["workspace_copy"] == admitted["workspace_copy"]
    from ouroboros import agent as agent_module
    from ouroboros.agent import Env, OuroborosAgent
    from tests.test_available_subagents_runtime import _api_row, _settings, _snapshot
    import ouroboros.provider_models as provider_models
    queued["configured_subagent"] = _snapshot(_settings(_api_row()), "api-builder")
    monkeypatch.setattr(provider_models, "model_has_credentials", lambda _model: True)
    monkeypatch.setattr(OuroborosAgent, "_log_worker_boot_once", lambda self: None)
    monkeypatch.setattr(agent_module, "build_llm_messages", lambda **kw: ([], {}))
    agent = OuroborosAgent(Env(repo_dir=case[0], drive_root=child_drive))
    actual_ctx, _, _ = agent._prepare_task_context(queued)
    assert actual_ctx.task_metadata["workspace_copy"] == admitted["workspace_copy"]
    assert actual_ctx.active_repo_dir() == folder
    (folder / "a.txt").write_bytes(b"terminal chain\n")
    _store_task_result(SimpleNamespace(drive_root=child_drive), queued, "done", {}, {},
                       loop_outcome={"reason_code": "completed"})
    child_result = load_task_result(child_drive, "child")
    assert child_result["metadata"]["workspace_copy"] == admitted["workspace_copy"]
    copied = copy_child_task_result(case[2], queued)
    assert copied["metadata"]["workspace_copy"] == admitted["workspace_copy"]
    finalize_task_artifacts(case[2], queued)
    out = _integrate_subagent_patch(parent_context(case), task_id="child")
    assert "✅ Integrated" in out, out
    assert (case[1] / "a.txt").read_bytes() == b"terminal chain\n"


def test_apply_exception_is_unknown_and_keeps_copy(case, monkeypatch):
    import ouroboros.tools.subagent_integration as integration
    folder, task = admit(case, "child", "parent")
    (folder / "a.txt").write_bytes(b"changed\n")
    artifacts, _ = publish_capture(case[2], task)
    def broken(*a, **kw):
        raise OSError("lost filesystem answer")
    monkeypatch.setattr(integration, "_locked_apply", broken)
    out = integration._integrate_subagent_patch(parent_context(case), task_id="child")
    assert "INTEGRATE_APPLY_UNKNOWN" in out
    assert folder.exists() and (artifacts / "workspace.patch").exists()


def test_three_way_apply_conflict_with_written_files_is_not_a_clean_refusal(case, monkeypatch):
    from ouroboros.loop_tool_execution import _typed_result_metadata
    from ouroboros.outcomes import reviewable_effect_projection
    from ouroboros.task_finalization import _prior_tool_allows_quota_continue
    from ouroboros.tools import commit_gate
    from ouroboros.tools.registry import ToolRegistry

    system, source, data, _ = case
    folder, task = admit(case, "child", "parent")
    (folder / "a.txt").write_bytes(b"child\n")
    artifacts, _ = publish_capture(data, task)
    (source / "a.txt").write_bytes(b"parent\n")
    (source / "unrelated.txt").write_bytes(b"keep me\n")
    git(source, "add", "a.txt", "unrelated.txt")
    unrelated = git(source, "ls-files", "--stage", "--", "unrelated.txt")

    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    stale = []
    monkeypatch.setattr(commit_gate, "_invalidate_advisory", lambda _ctx, **facts: stale.append(facts))
    registry = ToolRegistry(repo_dir=system, drive_root=data)
    registry.set_context(parent_context(case))
    name = "integrate_subagent_patch"
    result = registry.execute_result(name, {"task_id": "child"})
    assert "INTEGRATE_APPLY_UNKNOWN" in result.text and "Do NOT apply it again" in result.text
    assert "outstanding process" not in result.text
    assert stale == [{"mutation_root": source.resolve(), "changed_paths": ["a.txt"], "source_tool": name}]
    assert (result.status, result.code) == ("blocked", "INTEGRATION_BLOCKED")
    assert result.meta["target_files_changed"] is True and result.meta["files_changed"] is None
    assert result.meta["files_attempted"] == 1
    call = {"tool": name, "is_error": True, **_typed_result_metadata(name, result.text, True, result)}
    assert reviewable_effect_projection({"tool_calls": [call]}, observed_only=True)
    assert not _prior_tool_allows_quota_continue(call)
    assert b"<<<<<<<" in (source / "a.txt").read_bytes() and git(source, "ls-files", "--unmerged", "--", "a.txt")
    assert git(source, "ls-files", "--stage", "--", "unrelated.txt") == unrelated
    assert folder.exists() and (artifacts / "workspace.patch").is_file()


def test_three_way_prewrite_rejection_stays_retryable(case):
    _, source, data, _ = case
    child, task = admit(case, "child", "parent")
    (child / "a.txt").write_bytes(b"child edit\n")
    artifacts, _ = publish_capture(data, task)
    git(source, "rm", "--", "a.txt")
    before = git(source, "ls-files", "--stage", "-z")
    ctx = parent_context(case)
    out = _integrate_subagent_patch(ctx, task_id="child")
    assert "INTEGRATE_CONFLICT" in out and "retry" in out and "Do NOT apply it again" not in out, out
    assert not (source / "a.txt").exists() and git(source, "ls-files", "--stage", "-z") == before
    assert child.is_dir() and (artifacts / "workspace.patch").is_file()
    git(source, "restore", "--source=HEAD", "--staged", "--worktree", "--", "a.txt")
    assert "✅ Integrated" in _integrate_subagent_patch(ctx, task_id="child")


@pytest.mark.parametrize("legacy", [False, True])
def test_three_way_staging_failure_preserves_identical_parent_edit(case, monkeypatch, legacy):
    """The inverse applies cleanly but would undo the parent's identical staged hunk."""
    from ouroboros.tools import patch_staging as staging, subagent_integration as native

    _, source, data, _ = case
    child, task = admit(case, "child", "parent")
    assert task["workspace_copy"]["source_index_clean"]
    contents = b"same change\n"
    (child / "a.txt").write_bytes(contents)
    (child / "new.txt").write_bytes(b"sibling change\n")
    artifacts, manifest = publish_capture(data, task)
    # Git already stages the patch. Fail the REAL later index write: delivering
    # this new path under the target's ignore rules must remove its Git entry.
    exclude = source / ".git" / "info" / "exclude"
    exclude.parent.mkdir(exist_ok=True)  # the test Git world uses an empty template
    with exclude.open("ab") as rules:
        rules.write(b"\nnew.txt\n")
    (source / "a.txt").write_bytes(contents)
    git(source, "add", "a.txt")
    real = staging._git_paths

    def locked(root, args, paths, prefix=b""):
        if args[1:4] == ["update-index", "-z", "--force-remove"] and "new.txt" in paths:
            lock = Path(root) / ".git" / "index.lock"
            lock.write_bytes(b"")
            try:
                return real(root, args, paths, prefix)
            finally:
                lock.unlink()
        return real(root, args, paths, prefix)

    monkeypatch.setattr(staging, "_git_paths", locked)
    ctx = parent_context(case)
    if legacy:  # no recorded patch base: an existing touched path is not a proven reversible preimage
        out = native._apply_to_parent_repo(
            ctx, "child", reason="apply", target_root="", patch_path=artifacts / "workspace.patch",
            manifest_path=artifacts / "workspace_patch.json", manifest={"sha256": manifest["sha256"]},
            child_result={}, child_surface="", file_rows=[], has_patch=True, lineage=None)
    else:
        out = _integrate_subagent_patch(ctx, task_id="child")
    assert "INTEGRATE_APPLY_UNKNOWN" in out and "Do NOT apply it again" in out and "index.lock" in out, out
    assert "patch and index left for inspection" in out and "'a.txt'" in out
    assert (source / "a.txt").read_bytes() == git(source, "show", ":a.txt") == contents
    assert (source / "new.txt").read_bytes() == git(source, "show", ":new.txt") == b"sibling change\n"
    assert child.is_dir() and (artifacts / "workspace.patch").is_file()


@pytest.mark.parametrize("returncode", [0, 1])
def test_patch_exit_does_not_hide_a_working_file_left_behind(case, monkeypatch, returncode):
    import json

    from ouroboros.tools import patch_staging as staging

    _, source, data, _ = case
    child, task = admit(case, "child", "parent")
    (child / "a.txt").unlink()
    (child / "new.txt").write_bytes(b"delivered\n")
    artifacts, _ = publish_capture(data, task)
    real = staging.git_apply
    attempts = []

    def missed_delete(root, patch, flags, **kwargs):
        if "--check" in flags or "--numstat" in flags:
            return real(root, patch, flags, **kwargs)
        attempts.append(flags)
        proc = real(root, patch, [*flags, "--exclude=a.txt"], **kwargs)
        assert proc.returncode == 0 and (root / "a.txt").exists()  # other paths really were written
        proc.returncode = returncode
        return proc

    monkeypatch.setattr(staging, "git_apply", missed_delete)
    out = _integrate_subagent_patch(parent_context(case), task_id="child")
    verdict = json.loads((task_artifact_dir_path(data, "parent") / "subagent_patch_verdict_child.json").read_text())
    assert len(attempts) == 1 and verdict["outcome"] == "apply_unknown" and verdict["applied"] is False, (out, verdict)
    assert "Do NOT apply it again" in out and "✅ Integrated" not in out, out
    assert (source / "a.txt").read_bytes() == b"base\n" and (source / "new.txt").read_bytes() == b"delivered\n"
    assert child.is_dir() and (artifacts / "workspace.patch").is_file()


def test_a_busy_target_is_not_started_and_the_same_result_integrates_later(case, monkeypatch):
    """06.11, both directions: a target another git step holds answers INTEGRATE_NOT_STARTED with no conflict verdict
    and keeps the captured result; once free, the same result integrates."""
    import ouroboros.tools.subagent_integration as integration
    folder, task = admit(case, "child", "parent")
    (folder / "a.txt").write_bytes(b"changed\n")
    artifacts, _ = publish_capture(case[2], task)
    real = integration._locked_apply
    monkeypatch.setattr(integration, "_locked_apply", lambda *a, **kw: {"lock_error": "TimeoutError: held by task other"})
    out = integration._integrate_subagent_patch(parent_context(case), task_id="child")
    assert "INTEGRATE_NOT_STARTED" in out and "the target is busy" in out and "CONFLICT" not in out, out
    assert folder.exists() and (artifacts / "workspace.patch").exists()
    monkeypatch.setattr(integration, "_locked_apply", real)
    out = integration._integrate_subagent_patch(parent_context(case), task_id="child")
    assert "✅ Integrated" in out, out
    assert (case[1] / "a.txt").read_bytes() == b"changed\n"


def ignore_fixture(source, *, dirty):
    """The source ignores .build/ and dist/ yet tracks .build/pinned.cfg; a dirty source also holds the
    parent's own staged and unstaged edit of a.txt, which sends its copy through the working-tree apply."""
    (source / ".gitignore").write_bytes(b".build/\ndist/\n")
    (source / ".build").mkdir()
    (source / ".build" / "pinned.cfg").write_bytes(b"base\n")
    git(source, "add", "-f", "--", ".gitignore", ".build/pinned.cfg")
    git(source, "commit", "-qm", "ignore fixture")
    if dirty:
        (source / "a.txt").write_bytes(b"base\nparent staged\n")
        git(source, "add", "a.txt")
        (source / "a.txt").write_bytes(b"base\nparent staged\nparent unstaged\n")


def index_state(source):
    """Entries, staged diff and what Git reads as modified: a restored entry must not look dirty."""
    return (git(source, "ls-files", "--stage", "-z"), git(source, "diff", "--cached", "--binary"),
            git(source, "diff-files", "--name-only", "-z"))


@pytest.mark.parametrize("dirty", [False, True])  # three-way apply from a clean source, or working-tree apply
@pytest.mark.parametrize("kind", ["tracked_in_ignored_folder", "new_ignored", "ordinary"])
def test_ignored_paths_are_delivered_and_staged_by_index_membership(case, dirty, kind):
    """#2446: a file the source already tracks stages whatever its ignore rules say; a new file they exclude
    is delivered into the tree but kept out of the index and named; the ordinary edit and deletion beside it
    land either way (a three-way apply stages that deletion itself), and the parent's own staged and unstaged
    work stays as it was."""
    import json

    _, source, data, _ = case
    ignore_fixture(source, dirty=dirty)
    child, task = admit(case, "child", "parent")
    (child / "README.txt").write_bytes(b"ordinary contribution\n")
    (child / "BIBLE.md").unlink()
    rel = {"tracked_in_ignored_folder": ".build/pinned.cfg", "new_ignored": "dist/new.bin"}.get(kind)
    if rel:
        (child / rel).parent.mkdir(parents=True, exist_ok=True)
        (child / rel).write_bytes(b"captured contribution\n")
        git(child, "add", "-f", "--", rel)
    _, manifest = publish_capture(case[2], task)
    assert manifest["status"] == "ready_with_changes", manifest
    out = _integrate_subagent_patch(parent_context(case), task_id="child")
    assert "✅ Integrated" in out, out
    assert (source / "README.txt").read_bytes() == b"ordinary contribution\n"
    assert git(source, "show", ":README.txt") == b"ordinary contribution\n"
    assert not (source / "BIBLE.md").exists() and git(source, "ls-files", "--", "BIBLE.md") == b""
    if rel:
        assert (source / rel).read_bytes() == b"captured contribution\n"
    if kind == "tracked_in_ignored_folder":
        assert git(source, "show", ":.build/pinned.cfg") == b"captured contribution\n"
    verdict = json.loads((task_artifact_dir_path(data, "parent") / "subagent_patch_verdict_child.json").read_text())
    if kind == "new_ignored":
        assert git(source, "ls-files", "--", "dist/new.bin") == b""
        assert "3 file(s), 2 staged)" in out and "Delivered, not indexed" in out and "dist/new.bin" in out, out
        assert verdict["unindexed"] == ["dist/new.bin"]
        assert "Changes are staged" not in out and "the files named above are not staged at all" in out, out
    else:
        assert "file(s), staged)" in out and "Delivered, not indexed" not in out and "unindexed" not in verdict, out
        assert "Changes are staged but NOT committed" in out, out
    if dirty:  # the parent's own work: staged blob and unstaged bytes, untouched by the child's result
        assert git(source, "show", ":a.txt") == b"base\nparent staged\n"
        assert (source / "a.txt").read_bytes() == b"base\nparent staged\nparent unstaged\n"


def index_flags(source):
    """The flags Git keeps beside entries (lowercase tag: assume-unchanged, S: skip-worktree) and the
    intent-to-add entries porcelain status reports; read without writing the index."""
    return (git(source, "ls-files", "-v", "-z"),
            git(source, "--no-optional-locks", "status", "--porcelain=v2", "-z", "--untracked-files=no"))


@pytest.mark.parametrize("dirty, flag", [(False, ""), (True, ""), (True, "intent_to_add"),
                                         (False, "skip_worktree")])
def test_a_genuine_index_failure_reverses_the_tree_and_restores_only_its_own_entries(case, monkeypatch, dirty, flag):
    """A real Git index failure while staging (another Git process holds index.lock) still fails the apply,
    which is reversed; exactly the entries the attempt changed return, a three-way apply's own included,
    with the flags Git kept beside them: intent-to-add (a working-tree apply stages its content first),
    assume-unchanged and skip-worktree (staging clears them, a three-way apply rewrites those entries without
    them). The index, the parent's staged and unstaged work and the tree are as they were."""
    import json
    import os
    from ouroboros.tools import patch_staging as staging

    _, source, data, _ = case
    ignore_fixture(source, dirty=dirty)
    if not dirty:
        # The indexed apply already stages new.txt. Its remaining index write removes that
        # entry to respect ignore policy, and a real lock here must still undo the whole apply.
        with (source / ".gitignore").open("ab") as file:
            file.write(b"\nnew.txt\n")
        git(source, "add", "--", ".gitignore")
        git(source, "commit", "-qm", "ignore new output")
    held = "ita.txt" if flag == "intent_to_add" else "BIBLE.md" if flag else ""
    if flag == "intent_to_add":
        (source / held).write_bytes(b"intended\n")
        git(source, "add", "-N", "--", held)
    elif flag:
        git(source, "update-index", f"--{flag.replace('_', '-')}", "--", held)
    if flag == "skip_worktree" and not dirty:
        (source / held).unlink()  # outside a sparse checkout the file is absent
    child, task = admit(case, "child", "parent")
    (child / "a.txt").write_bytes((child / "a.txt").read_bytes() + b"child\n")
    (child / "new.txt").write_bytes(b"child's new file\n")
    if not dirty:
        git(child, "add", "-f", "--", "new.txt")
    if held:
        (child / held).write_bytes(b"edited by the child\n")
    _, manifest = publish_capture(case[2], task)
    assert not held or held in manifest["tracked_changed"] + manifest["untracked_included"], manifest
    os.utime(source / ".gitignore", (946684800, 946684800))  # unrelated, stale in the stat cache: never refreshed
    assert b".gitignore" in git(source, "diff-files", "--name-only").split()
    present = lambda: held and (source / held).exists()  # noqa: E731 (a sparse file stays absent)
    before = index_state(source), index_flags(source), (source / "a.txt").read_bytes(), present()
    real = staging._git_paths

    def locked(target, args, paths, prefix=b""):
        if paths == ["new.txt"] and ("--force-remove" in args or (args[1:2] == ["add"] and "-u" not in args)):
            lock = Path(target) / ".git" / "index.lock"
            lock.write_bytes(b"")
            try:
                return real(target, args, paths, prefix)
            finally:
                lock.unlink()
        return real(target, args, paths, prefix)

    monkeypatch.setattr(staging, "_git_paths", locked)
    out = _integrate_subagent_patch(parent_context(case), task_id="child")
    assert "INTEGRATE_CONFLICT" in out and "did not finish cleanly" in out and "index.lock" in out, out
    assert (index_state(source), index_flags(source), (source / "a.txt").read_bytes(), present()) == before
    assert not (source / "new.txt").exists()
    verdict = json.loads((task_artifact_dir_path(data, "parent") / "subagent_patch_verdict_child.json").read_text())
    assert (verdict["outcome"], verdict["applied"]) == ("conflict", False)
    monkeypatch.setattr(staging, "_git_paths", real)  # the lock is gone: the same captured result now lands
    assert "✅ Integrated" in _integrate_subagent_patch(parent_context(case), task_id="child")
    assert (source / "new.txt").read_bytes() == b"child's new file\n"
    assert git(source, "ls-files", "--", "new.txt") == (b"new.txt\n" if dirty else b"")


@pytest.mark.parametrize("dirty, flag, absent, lands", [
    (True, "assume_unchanged", False, True),  # plain `add -u` skips this silently: unstaged under a "staged" receipt
    (False, "skip_worktree", False, True),  # a present file the index's stat data still matches lands the same way
    (True, "skip_worktree", True, False),  # a working-tree apply has no file to patch
])
def test_a_flagged_entry_really_stages_and_keeps_its_flag(case, dirty, flag, absent, lands):
    """A captured edit of an assume-unchanged or skip-worktree entry reaches the index and the entry keeps its
    flag, or nothing changes and the refusal says so; "staged" is never claimed over unstaged content."""
    _, source, _, _ = case
    ignore_fixture(source, dirty=dirty)
    git(source, "update-index", f"--{flag.replace('_', '-')}", "--", "BIBLE.md")
    if absent:
        (source / "BIBLE.md").unlink()
    tag = {"assume_unchanged": b"h", "skip_worktree": b"S"}[flag]
    child, task = admit(case, "child", "parent")
    (child / "BIBLE.md").write_bytes(b"edited by the child\n")
    (child / "README.txt").write_bytes(b"ordinary\n")
    publish_capture(case[2], task)
    before = index_state(source)
    out = _integrate_subagent_patch(parent_context(case), task_id="child")
    assert git(source, "ls-files", "-v", "--", "BIBLE.md")[:1] == tag
    if not lands:
        assert "INTEGRATE_CONFLICT" in out and "✅" not in out, out
        assert index_state(source) == before and not (source / "README.txt").exists()
        assert (source / "BIBLE.md").exists() != absent
        return
    assert "✅ Integrated" in out and "2 file(s), staged)" in out and "Changes are staged but NOT committed" in out, out
    assert git(source, "show", ":BIBLE.md") == (source / "BIBLE.md").read_bytes() == b"edited by the child\n"
    assert git(source, "show", ":README.txt") == b"ordinary\n"
    if dirty:  # the parent's own work, on an entry the child did not touch
        assert git(source, "show", ":a.txt") == b"base\nparent staged\n"
        assert (source / "a.txt").read_bytes() == b"base\nparent staged\nparent unstaged\n"


def test_a_hidden_local_edit_stages_with_the_entry_the_child_edited(case):
    """A touched entry stages whole, as any touched path with unstaged edits does: the child saw and kept the
    local edit an assume-unchanged flag hid, and that receipt is true because the index holds exactly that."""
    _, source, _, _ = case
    git(source, "update-index", "--assume-unchanged", "--", "BIBLE.md")
    (source / "BIBLE.md").write_bytes(b"project docs\nhidden local edit\n")
    child, task = admit(case, "child", "parent")
    (child / "BIBLE.md").write_bytes((child / "BIBLE.md").read_bytes() + b"child line\n")
    publish_capture(case[2], task)
    out = _integrate_subagent_patch(parent_context(case), task_id="child")
    assert "✅ Integrated" in out and "1 file(s), staged)" in out, out
    assert git(source, "show", ":BIBLE.md") == b"project docs\nhidden local edit\nchild line\n"
    assert git(source, "ls-files", "-v", "--", "BIBLE.md")[:1] == b"h"


@pytest.mark.parametrize("dirty", [False, True])
def test_the_ignore_rules_the_apply_leaves_decide_for_new_paths(case, dirty):
    """Ignore rules are read after the apply: a rule the result adds keeps its new file delivered but unindexed,
    and a rule the result removes lets its new file stage."""
    _, source, _, _ = case
    (source / ".gitignore").write_bytes(b"gone-rule/\n")
    git(source, "add", "--", ".gitignore")
    git(source, "commit", "-qm", "rules")
    if dirty:
        (source / "a.txt").write_bytes(b"base\nparent staged\n")
        git(source, "add", "--", "a.txt")
    child, task = admit(case, "child", "parent")
    (child / ".gitignore").write_bytes(b"added-rule/\n")
    for rel in ("added-rule/a.bin", "gone-rule/b.bin"):
        (child / rel).parent.mkdir()
        (child / rel).write_bytes(b"contribution\n")
    git(child, "add", "-f", "--", "added-rule/a.bin")
    publish_capture(case[2], task)
    out = _integrate_subagent_patch(parent_context(case), task_id="child")
    assert "✅ Integrated" in out and "3 file(s), 2 staged)" in out and "added-rule/a.bin" in out, out
    assert git(source, "show", ":.gitignore") == b"added-rule/\n"
    assert git(source, "show", ":gone-rule/b.bin") == b"contribution\n"
    assert (source / "added-rule/a.bin").read_bytes() == b"contribution\n"
    assert git(source, "ls-files", "--", "added-rule") == b""


@pytest.mark.skipif(__import__("os").name == "nt", reason="NTFS forbids these names")
def test_odd_names_reach_git_literally(case):
    """Paths are literal and NUL-delimited: a glob-shaped name stages itself and never the file its pattern
    matches, whose unstaged edit stays unstaged; a leading colon or a newline stays part of the name, in the
    ignore check too."""
    import json

    _, source, data, _ = case
    (source / ".gitignore").write_bytes(b":ignored*\n")
    (source / "gb.txt").write_bytes(b"base\n")
    git(source, "add", "--", ".gitignore", "gb.txt")
    git(source, "commit", "-qm", "names")
    (source / "gb.txt").write_bytes(b"base\nparent's unstaged edit\n")
    child, task = admit(case, "child", "parent")
    staged = ["g[ab].txt", ":colon.txt", "new\nline.txt"]
    for name in (*staged, ":ignored.txt"):
        (child / name).write_bytes(b"contribution\n")
    git(child, "--literal-pathspecs", "add", "-f", "--", ":ignored.txt")
    publish_capture(case[2], task)
    out = _integrate_subagent_patch(parent_context(case), task_id="child")
    assert "✅ Integrated" in out and "4 file(s), 3 staged)" in out, out
    listed = git(source, "ls-files", "-z").split(b"\0")
    assert all(name.encode() in listed for name in staged) and b":ignored.txt" not in listed
    assert (source / ":ignored.txt").read_bytes() == b"contribution\n"
    assert git(source, "show", ":gb.txt") == b"base\n"
    verdict = json.loads((task_artifact_dir_path(data, "parent") / "subagent_patch_verdict_child.json").read_text())
    assert verdict["unindexed"] == [":ignored.txt"]


@pytest.mark.parametrize("options,refused", [
    ({"directory_strategy": "copy", "scope_paths": ["."]}, True),
    ({"directory_strategy": "direct", "scope_paths": []}, False),
    ({}, False),
])
def test_schedule_git_geometry_fails_before_child_queue_and_keeps_default(case, monkeypatch, options, refused):
    from ouroboros.tools import control
    from ouroboros.tools.control_scheduling import _schedule_task
    from tests.test_available_subagents_runtime import _session_row, _settings

    settings = _settings(_session_row())
    monkeypatch.setattr(control, "load_settings", lambda: settings)
    ctx = parent_context(case)
    out = _schedule_task(ctx, subagent_id="session-builder", objective="Edit project",
                         expected_output="patch", memory_mode="empty", write_surface="self_worktree", **options)
    if refused:
        assert "Directory options apply to ordinary folders" in str(out), out
        assert ctx.pending_events == []
    else:
        assert "queued" in str(out), out
        assert any(evt.get("type") == "schedule_subagent" for evt in ctx.pending_events)


@pytest.mark.parametrize("own_body", [False, True])
def test_real_leaf_start_capture_child_apply_parent_apply(case, monkeypatch, own_body):
    import json
    from ouroboros import delegate_custody as custody
    from ouroboros.gateways import claudexor
    from ouroboros.tools import delegate
    from ouroboros.tools.subagent_integration import _integrate_delegated_patch
    from tests.test_delegated_directory import DirectoryEngine
    from tests._delegated_transport_shared import _transport_snapshot
    from ouroboros import claudexor_daemon, subagent_runtime, subagents

    source = case[0] if own_body else case[1]
    source_name = "system.txt" if own_body else "a.txt"
    folder, task = admit(case, "child", "parent", source)
    ctx = parent_context(case, "child", folder, task)
    monkeypatch.setenv("OUROBOROS_SUBAGENT_HARNESS", "some-route=weak-model:low")
    engine = DirectoryEngine(folder)
    monkeypatch.setattr(claudexor, "ClaudexorGateway", lambda *a, **k: engine)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: engine)
    token = subagent_runtime._EXACT_START_SELECTION.set({"snapshot": _transport_snapshot(subagents.get_subagent_harness())})
    custody._CUSTODY.clear()
    try:
        started = json.loads(delegate._delegate_start(ctx, "Edit the assigned file").text)
    finally:
        subagent_runtime._EXACT_START_SELECTION.reset(token)
    assert started["status"] == "started", started
    wire = engine.posts[0][0]
    execution = Path(wire["execution"]["workspaceRoot"])
    assert execution.parent == folder.parent and execution != folder
    assert wire["scope"]["root"] == str(folder)
    assert (execution / source_name).read_bytes() == (source / source_name).read_bytes()
    (execution / source_name).write_bytes(b"session contribution\n")
    entry = custody._CUSTODY[started["run_id"]]
    entry.settled = True
    assert custody.emit(case[2], custody.SETTLED, {"run_id": entry.run_id, "task_id": "child", "state": "succeeded"})
    capture_result = delegate._capture_terminal_patch(ctx, entry)
    assert capture_result["status"] == "ready_with_changes", capture_result
    assert (folder / source_name).read_bytes() != b"session contribution\n"
    assert (source / source_name).read_bytes() != b"session contribution\n"
    out = _integrate_delegated_patch(ctx, started["run_id"], "apply", "verified")
    assert "✅ Integrated" in out, out
    assert (folder / source_name).read_bytes() == b"session contribution\n"
    assert not execution.exists() and folder.exists()
    publish_capture(case[2], task)
    parent = parent_context(case, source=source)
    if own_body:
        parent.workspace_root = None
        parent.workspace_mode = ""
    out = _integrate_subagent_patch(parent, task_id="child")
    assert "✅ Integrated" in out, out
    assert (source / source_name).read_bytes() == b"session contribution\n"
    custody._CUSTODY.clear()
