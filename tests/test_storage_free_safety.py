"""What the free-space owners must never lose or write: a plain copy's unsaved work, a copy whose
record cannot be read, and any byte during a preview."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from ouroboros import subagent_worktrees as sw
from ouroboros.headless import task_artifacts_dir
from ouroboros.workspace_patch_capture import write_workspace_patch_artifacts
from tests._store_journal_shared import tree_state
from tests._store_shared import seed_result
from tests.test_body_candidate_retention import candidate  # noqa: F401 -- the body fixture
from tests.test_storage_free import _fake_sizer, _group, _init_repo, _join, _owner, _preview, _run
from tests.test_store import document


@pytest.fixture
def copies(tmp_path, monkeypatch):
    root, repo, wtroot = tmp_path / "data", tmp_path / "repo", tmp_path / "wtroot"
    _init_repo(repo)
    root.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(wtroot))
    _fake_sizer(monkeypatch)
    return root, repo, wtroot


def _copy(env, task_id="finished"):
    root, repo, wtroot = env
    handle = sw.provision_worktree(repo_dir=repo, task_id=task_id, worktree_root=wtroot, data_dir=root)
    seed_result(root, task_id, document(task_id, "completed"))
    return handle


def _capture(env, handle, task_id="finished"):
    """The real producer, as the task's end runs it."""
    task = {"id": task_id, "task_constraint": {
        "mode": "acting_subagent", "surface": "self_worktree", "base_sha": handle.base_sha,
        "write_root": handle.path, "parent_only_commit": True, "return_kind": "workspace_patch"}}
    _, manifest = write_workspace_patch_artifacts(Path(handle.path), task_artifacts_dir(env[0], task_id), task=task)
    return manifest


def _prune(env):
    return sw.prune_orphans(data_dir=env[0], worktree_root=env[2], retention_days=0, live=lambda _task: False)


def _git(path, *args):
    return subprocess.run(["git", *args], cwd=str(path), check=True, capture_output=True, text=True).stdout


def _released_ignored(env, task_id="finished"):
    """The Git-ignored entries a released copy's receipt lists, by path with their sizes."""
    from ouroboros import task_source_store as tss

    sources = tss.list_sources(env[0], task_id, category="workspace_residual")
    receipts = [json.loads(tss.get_source_bytes(env[0], task_id, s["path"]).decode("utf-8"))
                for s in sources if s["path"].endswith("/residual_receipt.json")]
    return {item["path"]: item["size"] for receipt in receipts for item in receipt["released_ignored"]}


# A case sets up only what the checkout's filesystem can hold. Win32 holds no settable execute bit (``os.chmod`` there
# toggles the read-only attribute alone), and its file names exclude ``"``, the control characters (newline, tab) and
# ``\`` (the path separator). Linux and macOS run the cases marked here as real modes and names; the cases beside
# them run everywhere.
_NO_EXEC_BIT = pytest.mark.skipif(
    os.name == "nt", reason="Win32 chmod only toggles the read-only attribute, so +x changes no mode")
_POSIX_NAME = pytest.mark.skipif(
    os.name == "nt", reason="Win32 names exclude double quotes and control characters, and a backslash separates paths")


def test_a_copy_with_nothing_unique_goes_without_any_capture(copies):
    handle = _copy(copies)
    assert _prune(copies)["removed"] == 1 and not Path(handle.path).exists()


@pytest.mark.parametrize("rel", [".venv/bin/python", ".cache/inputs/held.txt", "scratch.tmp"])
def test_an_ignored_file_goes_with_the_copy_and_is_listed_in_its_receipt(copies, rel):
    """No name list: whatever Git ignores goes with a finished copy, named with its size in the receipt."""
    handle = _copy(copies)
    path = Path(handle.path)
    (path / ".gitignore").write_text(".venv/\n.cache/\n*.tmp\n", encoding="utf-8")
    assert _capture(copies, handle)["status"] == "ready_with_changes"
    target = path / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"x")
    assert _prune(copies)["removed"] == 1 and not path.exists()
    assert _released_ignored(copies) == {rel: 1}


def test_a_late_write_after_the_first_look_is_captured_by_the_decision_at_the_boundary(copies):
    """The lock-time decision: a file written after the first probe is captured byte-exact before the copy goes."""
    from ouroboros import task_source_store as tss

    handle = _copy(copies)
    path = Path(handle.path)
    (path / "work.txt").write_text("saved\n", encoding="utf-8")
    assert _capture(copies, handle)["status"] == "ready_with_changes"
    late = path / "late.txt"
    calls = []

    def live(_task):
        if not calls:
            late.write_bytes(b"arrived during the pass\n")
        calls.append(1)
        return False

    report = sw.prune_orphans(data_dir=copies[0], worktree_root=copies[2], retention_days=0, live=live)
    assert report["removed"] == 1 and not path.exists()
    sources = tss.list_sources(copies[0], "finished", category="workspace_residual")
    assert any(tss.get_source_bytes(copies[0], "finished", s["path"]) == b"arrived during the pass\n" for s in sources if "/blobs/" in s["path"])
    assert len(calls) >= 2, "the task's end was asked again at the destructive boundary"


def test_a_task_alive_again_at_the_destructive_boundary_keeps_the_copy(copies):
    handle = _copy(copies)
    answers = iter([False])
    report = sw.prune_orphans(data_dir=copies[0], worktree_root=copies[2], retention_days=0,
                              live=lambda _task: next(answers, True))
    assert report["removed"] == 0 and Path(handle.path).is_dir()


def test_an_unreadable_branch_is_kept_though_git_said_no_ref(copies, monkeypatch):
    from ouroboros import workspace_residual as proof

    handle = _copy(copies)
    row = sw._record_at(handle.path, copies[0])
    sw._force_rmtree(Path(handle.path))
    real = sw._git

    def broken(repo, *args, **kwargs):
        done = real(repo, *args, **kwargs)
        return subprocess.CompletedProcess(done.args, 128, b"", b"") if args[0] == "rev-parse" else done

    monkeypatch.setattr(sw, "_git", broken)
    assert proof.plain_copy_verdict(row, copies[0]) == {"remove": True, "keep_branch": True, "reason": "checkout_missing"}


def test_a_copy_whose_capture_failed_stays_whole(copies):
    handle = _copy(copies)
    (Path(handle.path) / "work.txt").write_text("only here\n", encoding="utf-8")
    artifacts = task_artifacts_dir(copies[0], "finished")
    (artifacts / "workspace_patch.json").write_text(json.dumps(
        {"status": "failed", "workspace_root": handle.path, "errors": [{"type": "exception"}]}), encoding="utf-8")
    assert _prune(copies)["removed"] == 0
    assert (Path(handle.path) / "work.txt").read_text(encoding="utf-8") == "only here\n"
    assert sw._record_at(handle.path, copies[0]) is not None


@pytest.mark.parametrize("failure", ["task_result", "patch_manifest"])
@pytest.mark.parametrize("content", ["clean", "ignored_only", "own_work"])
def test_a_failed_capture_holds_only_a_copy_with_work_of_its_own(copies, failure, content):
    """The task's failed capture holds a copy that has non-ignored work: it stays, offered by name for the owner's
    discard. A clean copy goes with nothing to capture; an ignored-only copy goes with its receipt."""
    from ouroboros import workspace_residual as proof

    repo = copies[1]
    (repo / ".gitignore").write_text("*.tmp\n", encoding="utf-8")
    _git(repo, "add", ".gitignore")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "ignore scratch")
    handle = _copy(copies)
    path = Path(handle.path)
    if failure == "task_result":
        seed_result(copies[0], "finished", {**document("finished", "completed"), "artifact_status": "failed"})
    else:
        (task_artifacts_dir(copies[0], "finished") / "workspace_patch.json").write_text(json.dumps(
            {"status": "failed", "workspace_root": handle.path, "errors": [{"type": "exception"}]}), encoding="utf-8")
    if content == "ignored_only":
        (path / "scratch.tmp").write_bytes(b"rebuildable")
    if content == "own_work":
        (path / "work.txt").write_bytes(b"only here\n")
    row = sw._record_at(handle.path, copies[0])
    expected = {"clean": "no_unique_work", "ignored_only": "auto_capture_ready", "own_work": "capture_unproven"}[content]
    assert proof.plain_copy_verdict(row, copies[0])["reason"] == expected
    if content == "own_work":
        offer = proof.discard_offer(row, copies[0], lambda _task: False, sw._resolve_root(copies[2]))
        assert offer["refusal"] == "" and offer["unsaved"] == [("work.txt", len("only here\n"))]
        assert _prune(copies)["removed"] == 0
        assert (path / "work.txt").read_text(encoding="utf-8") == "only here\n"
        return
    assert _prune(copies)["removed"] == 1 and not path.exists()
    if content == "ignored_only":
        assert _released_ignored(copies) == {"scratch.tmp": len(b"rebuildable")}


def test_a_copy_whose_capture_never_ran_stays_whole(copies):
    """Under Fork 2A, finished copy whose capture never ran auto-captures non-ignored work into sources.sqlite before release."""
    from ouroboros import task_source_store as tss

    handle = _copy(copies)
    (Path(handle.path) / "work.txt").write_bytes(b"only here\n")
    assert _prune(copies)["removed"] == 1 and not Path(handle.path).exists()
    sources = tss.list_sources(copies[0], "finished", category="workspace_residual")
    blobs = [s for s in sources if "/blobs/" in s["path"]]
    assert blobs and tss.get_source_bytes(copies[0], "finished", blobs[0]["path"]) == b"only here\n"


def test_a_commit_the_task_made_keeps_its_copy_and_branch_though_the_capture_saw_none(copies):
    """Unique commits stay on the branch ref while the finished checkout is released."""
    handle = _copy(copies)
    path = Path(handle.path)
    (path / "work.txt").write_text("committed\n", encoding="utf-8")
    _git(path, "add", "work.txt")
    _git(path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "work", "--no-verify")
    assert _prune(copies)["removed"] == 1 and not path.exists()
    assert _git(copies[1], "rev-parse", "--verify", f"refs/heads/{handle.branch}").strip()


def test_a_commit_no_branch_holds_returns_from_the_saved_bundle_after_git_collected_the_dirty_base(copies):
    """The copy of a dirty source starts from a commit only its branch holds, and that branch goes with the copy: the
    bundle of a detached commit needs the source's real HEAD alone."""
    (copies[1] / "a.txt").write_bytes(b"the source's own edit\n")
    handle = _copy(copies)
    path = Path(handle.path)
    assert handle.base_sha != handle.target_head
    _git(path, "checkout", "-q", "--detach")
    (path / "work.txt").write_bytes(b"committed\n")
    _git(path, "add", "work.txt")
    _git(path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "work", "--no-verify")
    tip = _git(path, "rev-parse", "HEAD").strip()
    assert _prune(copies)["removed"] == 1 and not _git(copies[1], "branch", "--list", handle.branch)
    _git(copies[1], "reflog", "expire", "--expire=now", "--all")
    _git(copies[1], "gc", "-q", "--prune=now")
    assert subprocess.run(["git", "cat-file", "-e", handle.base_sha], cwd=copies[1], capture_output=True).returncode != 0
    bundle = copies[0].parent / "saved.bundle"
    bundle.write_bytes(next(raw for name, raw in _saved(copies).items() if name.endswith("/commits.bundle")))
    _git(copies[1], "fetch", "-q", str(bundle), "HEAD")
    assert _git(copies[1], "show", f"{tip}:work.txt") == "committed\n"


@pytest.mark.parametrize("held_by", ["project_moved_onto_it", "newer_project_commit"])
def test_a_detached_commit_the_project_already_holds_lets_the_copy_go(copies, held_by):
    """The copy stands on a commit its branch does not name and the project's own branch does: nothing is missing from
    the project, the other work of the copy is saved, and the copy goes like any other."""
    path = Path(_copy(copies).path)
    made_in = path if held_by == "project_moved_onto_it" else copies[1]
    _git(path, "checkout", "-q", "--detach")
    (made_in / "work.txt").write_bytes(b"committed\n")
    _git(made_in, "add", "work.txt")
    _git(made_in, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "work", "--no-verify")
    tip = _git(made_in, "rev-parse", "HEAD").strip()
    _git(copies[1], "merge", "-q", "--ff-only", tip)
    _git(path, "checkout", "-q", "--detach", tip)
    (path / "late.txt").write_bytes(b"not committed\n")
    assert _sweep(copies) == [1, {}] and not path.exists()
    assert b"not committed\n" in _saved(copies).values()


def test_a_copy_one_look_missed_is_never_deleted_without_its_save(copies, monkeypatch):
    """A check that saw no folder saved nothing. If the folder stands when the removal looks again, the pass keeps it
    and names that; the next pass saves it and it goes."""
    path, seen = _working_copy(copies), Path.is_dir
    missed = [path]
    monkeypatch.setattr(Path, "is_dir", lambda self, **kw: False if self in missed and not missed.remove(self) else seen(self, **kw))
    reasons: dict = {}
    report = sw.prune_orphans(data_dir=copies[0], worktree_root=copies[2], retention_days=0, live=lambda _task: False, reasons=reasons)
    assert not missed and (report["removed"], reasons) == (0, {str(path): "changed"})
    assert (path / "new.txt").is_file() and not _saved(copies) and "retiring" not in sw._record_at(path, copies[0])
    assert _prune(copies)["removed"] == 1 and b"the helper's file\n" in _saved(copies).values()


def test_a_file_changed_after_a_good_capture_stays(copies):
    """Edits after capture are auto-captured into sources.sqlite with exact updated bytes before release."""
    from ouroboros import task_source_store as tss

    handle = _copy(copies)
    path = Path(handle.path)
    (path / "work.txt").write_bytes(b"saved\n")
    assert _capture(copies, handle)["status"] == "ready_with_changes"
    stamp = os.stat(path / "work.txt")
    (path / "work.txt").write_bytes(b"later\n")
    os.utime(path / "work.txt", (stamp.st_atime, stamp.st_mtime))
    assert _prune(copies)["removed"] == 1 and not path.exists()
    sources = tss.list_sources(copies[0], "finished", category="workspace_residual")
    assert any(tss.get_source_bytes(copies[0], "finished", s["path"]) == b"later\n" for s in sources if "/blobs/" in s["path"])


def test_an_owner_kept_copy_with_ignored_files_stays_and_each_pass_names_the_owners_keep(copies):
    """The owner's Keep holds a copy whose ignored files would otherwise go; each pass names the Keep."""
    from ouroboros import owner_keep

    handle = _copy(copies)
    path = Path(handle.path)
    (path / ".gitignore").write_text("late.txt\n", encoding="utf-8")
    (path / "work.txt").write_text("saved\n", encoding="utf-8")
    assert _capture(copies, handle)["status"] == "ready_with_changes"
    (path / "late.txt").write_text("ignored\n", encoding="utf-8")
    owner_keep.set_owner_keep(copies[0], "finished", keep=True, source={"basis": "test"})
    for _ in range(2):
        reasons: dict = {}
        assert sw.prune_orphans(data_dir=copies[0], worktree_root=copies[2], retention_days=0, live=lambda _task: False,
                                reasons=reasons)["removed"] == 0
        assert reasons == {handle.path: owner_keep.OWNER_KEEP}, "each pass names the owner's keep"
    assert (path / "late.txt").read_text(encoding="utf-8") == "ignored\n"


@_NO_EXEC_BIT
def test_a_mode_changed_after_a_good_capture_stays(copies):
    """Mode changes after capture are recorded into sources.sqlite manifest before release."""
    from ouroboros import task_source_store as tss

    handle = _copy(copies)
    path = Path(handle.path)
    (path / "tool.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    assert _capture(copies, handle)["status"] == "ready_with_changes"
    (path / "tool.sh").chmod((path / "tool.sh").stat().st_mode | stat.S_IXUSR)
    assert _prune(copies)["removed"] == 1 and not path.exists()
    sources = tss.list_sources(copies[0], "finished", category="workspace_residual")
    m = next(json.loads(tss.get_source_bytes(copies[0], "finished", s["path"]).decode("utf-8"))
             for s in sources if s["path"].endswith("/manifest.json"))
    assert m["files"]["tool.sh"]["mode"] & stat.S_IXUSR


def test_a_saved_patch_whose_bytes_changed_proves_nothing(copies):
    """Corrupted patch bytes trigger fresh auto-capture into sources.sqlite rather than trusting the damaged patch."""
    from ouroboros import task_source_store as tss

    handle = _copy(copies)
    (Path(handle.path) / "work.txt").write_bytes(b"saved\n")
    assert _capture(copies, handle)["status"] == "ready_with_changes"
    patch = task_artifacts_dir(copies[0], "finished") / "workspace.patch"
    patch.write_bytes(patch.read_bytes() + b"\n")
    assert _prune(copies)["removed"] == 1 and not Path(handle.path).exists()
    sources = tss.list_sources(copies[0], "finished", category="workspace_residual")
    assert any(tss.get_source_bytes(copies[0], "finished", s["path"]) == b"saved\n" for s in sources if "/blobs/" in s["path"])


def test_an_ignored_file_the_patch_left_out_goes_with_the_copy_and_is_listed(copies):
    handle = _copy(copies)
    path = Path(handle.path)
    (path / ".gitignore").write_text("secret.txt\n", encoding="utf-8")
    (path / "secret.txt").write_bytes(b"only here\n")
    assert _capture(copies, handle)["status"] == "ready_with_changes"
    assert _prune(copies)["removed"] == 1 and not path.exists()
    assert _released_ignored(copies) == {"secret.txt": len("only here\n")}


def test_a_good_capture_lets_text_links_modes_and_an_edited_binary_go(copies):
    (copies[1] / "tracked.bin").write_bytes(bytes(range(256)) * 8)  # the copy's baseline carries it
    handle = _copy(copies)
    path = Path(handle.path)
    (path / "tracked.bin").write_bytes(bytes(reversed(range(256))) * 8)
    (path / "note.txt").write_text("new\n", encoding="utf-8")
    (path / "tool.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (path / "tool.sh").chmod(0o755)
    (path / "link").symlink_to("note.txt")
    assert _capture(copies, handle)["status"] == "ready_with_changes"
    assert _prune(copies)["removed"] == 1 and not path.exists()
    assert sw._record_at(handle.path, copies[0]) is None


def test_an_untracked_link_pointing_outside_the_copy_is_saved_as_a_link_and_the_copy_goes(copies):
    """The link is the copy's work, its target is not: the capture records the link itself and the copy is released."""
    from ouroboros import task_source_store as tss

    handle = _copy(copies)
    path = Path(handle.path)
    outside = copies[0].parent / "outside.txt"
    outside.write_text("not the copy's\n", encoding="utf-8")
    (path / "away").symlink_to(outside)
    link_text = os.readlink(path / "away")  # the link's own text as the system reads it (Win32: a \\?\ path)
    assert _capture(copies, handle)["status"] == "ready_with_changes"
    assert _prune(copies)["removed"] == 1 and not path.exists()
    manifests = [json.loads(tss.get_source_bytes(copies[0], "finished", s["path"]).decode("utf-8"))
                 for s in tss.list_sources(copies[0], "finished", category="workspace_residual")
                 if s["path"].endswith("/manifest.json")]
    assert [m["files"]["away"] for m in manifests] == [{"type": "symlink", "target": link_text}]
    assert outside.read_text(encoding="utf-8") == "not the copy's\n"


def _big(size=5 * 1024 * 1024 + 1):
    return (b"long line of generated text\n" * (size // 28 + 1))[:size]


def _restored(env, rel):
    """The saved bytes as the integration owner would restore them, from the task's capture alone."""
    import zipfile

    from ouroboros.workspace_file_outputs import file_output_changes

    artifacts = task_artifacts_dir(env[0], "finished")
    manifest = json.loads((artifacts / "workspace_patch.json").read_text(encoding="utf-8"))
    row = next(row for row in file_output_changes(manifest, artifacts) if row["path"] == rel)
    with zipfile.ZipFile(row["archive_path"]) as archive:
        return archive.read(row["member"])


@pytest.mark.parametrize("beside", [True, False], ids=["with_a_patch", "patchless"])
def test_an_untracked_binary_its_verified_file_result_holds_lets_the_copy_go(copies, beside):
    handle = _copy(copies)
    path = Path(handle.path)
    blob = bytes(range(256)) * 8
    (path / "blob.bin").write_bytes(blob)
    if beside:
        (path / "note.txt").write_text("new\n", encoding="utf-8")
    manifest = _capture(copies, handle)
    assert manifest["status"] == "ready_with_changes" and "blob.bin" not in manifest["untracked_included"]
    assert bool(manifest["patch_size"]) is beside
    assert _prune(copies)["removed"] == 1 and not path.exists()
    assert _restored(copies, "blob.bin") == blob


def test_a_large_untracked_file_its_verified_file_result_holds_lets_the_copy_go(copies):
    handle = _copy(copies)
    path = Path(handle.path)
    (path / "generated.txt").write_bytes(_big())
    assert _capture(copies, handle)["file_outputs"]
    assert _prune(copies)["removed"] == 1 and not path.exists()
    assert _restored(copies, "generated.txt") == _big()


def test_a_large_tracked_edit_and_deletion_held_by_file_results_let_the_copy_go(copies, monkeypatch):
    import ouroboros.workspace_patch_capture as capture

    monkeypatch.setattr(capture, "_PATCH_FILE_REFERENCE_BYTES", 1024)
    (copies[1] / "data.bin").write_bytes(b"a" * 4096)
    (copies[1] / "gone.bin").write_bytes(b"b" * 4096)
    handle = _copy(copies)
    path = Path(handle.path)
    (path / "data.bin").write_bytes(b"c" * 4096)
    (path / "gone.bin").unlink()
    manifest = _capture(copies, handle)
    assert {row["path"] for row in manifest["file_output_changes"]} == {"data.bin", "gone.bin"}
    assert _prune(copies)["removed"] == 1 and not path.exists()


def test_a_file_result_edited_after_its_capture_keeps_the_copy(copies):
    """Post-capture file edits auto-capture into sources.sqlite before release."""
    from ouroboros import task_source_store as tss

    handle = _copy(copies)
    path = Path(handle.path)
    (path / "blob.bin").write_bytes(bytes(range(256)) * 8)
    _capture(copies, handle)
    updated = bytes(reversed(range(256))) * 8
    (path / "blob.bin").write_bytes(updated)
    assert _prune(copies)["removed"] == 1 and not path.exists()
    sources = tss.list_sources(copies[0], "finished", category="workspace_residual")
    assert any(tss.get_source_bytes(copies[0], "finished", s["path"]) == updated for s in sources if "/blobs/" in s["path"])


@_NO_EXEC_BIT
def test_a_file_result_whose_mode_changed_after_its_capture_keeps_the_copy(copies):
    from ouroboros import task_source_store as tss

    handle = _copy(copies)
    path = Path(handle.path)
    (path / "blob.bin").write_bytes(bytes(range(256)) * 8)
    _capture(copies, handle)
    (path / "blob.bin").chmod(0o755)
    assert _prune(copies)["removed"] == 1 and not path.exists()
    sources = tss.list_sources(copies[0], "finished", category="workspace_residual")
    m = next(json.loads(tss.get_source_bytes(copies[0], "finished", s["path"]).decode("utf-8"))
             for s in sources if s["path"].endswith("/manifest.json"))
    assert m["files"]["blob.bin"]["mode"] & 0o755 == 0o755


def test_a_file_result_made_read_only_after_its_capture_is_captured_and_released_with_an_ignored_file(copies):
    """A read-only mode change is auto-captured; an ignored file beside it goes with the copy."""
    from ouroboros import workspace_residual as proof

    handle = _copy(copies)
    blob = Path(handle.path) / "blob.bin"
    blob.write_bytes(bytes(range(256)) * 8)
    assert _capture(copies, handle)["status"] == "ready_with_changes"
    row, saved = sw._record_at(handle.path, copies[0]), stat.S_IMODE(blob.stat().st_mode)
    assert proof.plain_copy_verdict(row, copies[0])["remove"] is True
    blob.chmod(0o444)
    try:
        assert stat.S_IMODE(blob.stat().st_mode) != saved
        assert proof.plain_copy_verdict(row, copies[0])["reason"] == "auto_capture_ready"
        (Path(handle.path) / ".gitignore").write_text("keep.env\n", encoding="utf-8")
        (Path(handle.path) / "keep.env").write_bytes(b"TOKEN=1\n")
        assert proof.plain_copy_verdict(row, copies[0])["reason"] == "auto_capture_ready"
        assert _prune(copies)["removed"] == 1 and not blob.exists()
        assert _released_ignored(copies) == {"keep.env": len("TOKEN=1\n")}
    finally:
        if blob.exists():
            blob.chmod(saved)


@pytest.mark.parametrize("damage", ["archive_bytes", "ledger_gone", "member_lies"])
def test_a_file_result_that_cannot_be_read_back_whole_keeps_the_copy(copies, damage, monkeypatch):
    import zipfile
    from ouroboros import task_source_store as tss

    handle = _copy(copies)
    path = Path(handle.path)
    payload = bytes(range(256)) * 8
    (path / "blob.bin").write_bytes(payload)
    manifest = _capture(copies, handle)
    artifacts = task_artifacts_dir(copies[0], "finished")
    archive = next(artifacts / row["name"] for row in manifest["file_outputs"] if row["name"].endswith(".zip"))
    ledger = next(artifacts / row["name"] for row in manifest["file_outputs"] if row["name"].endswith(".json"))
    if damage == "archive_bytes":
        raw = bytearray(archive.read_bytes())
        raw[len(raw) // 2] ^= 0xff
        archive.write_bytes(raw)
    elif damage == "ledger_gone":
        ledger.unlink()
    else:
        with zipfile.ZipFile(archive, "w") as rewritten:
            rewritten.writestr("blob.bin", b"something else")
        for row in manifest["file_outputs"]:
            if row["name"] == archive.name:
                row["sha256"], row["size"] = _artifact_identity(archive)
        (artifacts / "workspace_patch.json").write_text(json.dumps(manifest), encoding="utf-8")
    # Damaged container readback holds fail-closed:
    with monkeypatch.context() as mp:
        mp.setattr(tss, "get_source_bytes", lambda *a, **k: b"corrupt")
        mp.setattr(tss, "verify_source_sha256", lambda *a, **k: False)
        assert _prune(copies)["removed"] == 0 and (path / "blob.bin").is_file()
    # Uncorrupted auto-capture rescues & releases cleanly:
    assert _prune(copies)["removed"] == 1 and not path.exists()


def _artifact_identity(path):
    from ouroboros.artifacts import stream_artifact_file

    measured = stream_artifact_file(path)
    return measured["sha256"], measured["size"]


@pytest.mark.parametrize("rel", [".venv/bin/python", "ignored.log", "scratch.tmp"])
def test_ignored_files_beside_a_saved_file_result_go_with_the_copy_and_are_listed(copies, rel):
    """Ignored files (a ``.venv`` without ``pyvenv.cfg`` too) go with the copy, listed with their sizes."""
    (copies[1] / ".gitignore").write_text(".venv/\n*.log\n*.tmp\n", encoding="utf-8")
    handle = _copy(copies)
    path = Path(handle.path)
    (path / "blob.bin").write_bytes(bytes(range(256)) * 8)
    target = path / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"only here")
    _capture(copies, handle)
    assert _prune(copies)["removed"] == 1 and not path.exists()
    assert _released_ignored(copies) == {rel: len(b"only here")}


POSIX_ONLY_NAMES = ['with\nnewline.txt', 'quo"te.txt', '"leading.txt', 'back\\slash.txt', 'tab\t.txt']
PORTABLE_NAMES = ['space d.txt', 'ю.txt']  # the awkward names a Win32 checkout holds
AWKWARD = [*POSIX_ONLY_NAMES, *PORTABLE_NAMES]
AWKWARD_CASES = [*(pytest.param(name, marks=_POSIX_NAME) for name in POSIX_ONLY_NAMES), *PORTABLE_NAMES]


@pytest.mark.parametrize("names", [pytest.param(AWKWARD, id="every_name", marks=_POSIX_NAME),
                                   pytest.param(PORTABLE_NAMES, id="portable_names")])
def test_every_saved_file_whatever_its_name_is_captured_byte_exact_before_the_copy_goes(copies, names):
    from ouroboros import task_source_store as tss

    handle = _copy(copies)
    path = Path(handle.path)
    for number in range(30):
        (path / f"note{number}.txt").write_text(f"{number}\n", encoding="utf-8")
    for name in names:
        (path / name).write_bytes(f"{name}\n".encode("utf-8"))
    assert _capture(copies, handle)["status"] == "ready_with_changes"
    assert _prune(copies)["removed"] == 1 and not path.exists()
    sources = tss.list_sources(copies[0], "finished", category="workspace_residual")
    m = next(json.loads(tss.get_source_bytes(copies[0], "finished", s["path"]).decode("utf-8"))
             for s in sources if s["path"].endswith("/manifest.json"))
    for name in names:
        assert tss.get_source_bytes(copies[0], "finished", m["files"][name]["blob"]) == f"{name}\n".encode("utf-8")


@pytest.mark.parametrize("name", AWKWARD_CASES)
def test_an_awkwardly_named_file_edited_after_its_capture_still_keeps_the_copy(copies, name):
    from ouroboros import task_source_store as tss

    handle = _copy(copies)
    path = Path(handle.path)
    (path / name).write_text("saved\n", encoding="utf-8")
    (path / "other.txt").write_text("saved\n", encoding="utf-8")
    _capture(copies, handle)
    (path / name).write_bytes(b"edited\n")
    assert _prune(copies)["removed"] == 1 and not path.exists()
    sources = tss.list_sources(copies[0], "finished", category="workspace_residual")
    m = next(json.loads(tss.get_source_bytes(copies[0], "finished", s["path"]).decode("utf-8"))
             for s in sources if s["path"].endswith("/manifest.json"))
    assert tss.get_source_bytes(copies[0], "finished", m["files"][name]["blob"]) == b"edited\n"


def test_a_gone_checkout_goes_but_a_branch_with_commits_stays(copies):
    handle = _copy(copies)
    path = Path(handle.path)
    (path / "work.txt").write_text("committed\n", encoding="utf-8")
    _git(path, "add", "work.txt")
    _git(path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "work", "--no-verify")
    sw._force_rmtree(path)
    assert _prune(copies)["removed"] == 1 and sw._record_at(handle.path, copies[0]) is None
    assert _git(copies[1], "rev-parse", "--verify", f"refs/heads/{handle.branch}").strip()


def test_a_gone_checkout_with_nothing_on_its_branch_takes_the_branch_along(copies):
    handle = _copy(copies)
    sw._force_rmtree(Path(handle.path))
    assert _prune(copies)["removed"] == 1
    assert handle.branch not in _git(copies[1], "branch", "--list")


def test_the_preview_keeps_a_copy_holding_a_nested_repository_out_of_the_free_groups_and_the_run_keeps_it(copies):
    handle, clean = _copy(copies), _copy(copies, "clean")
    _init_repo(Path(handle.path) / "nested")
    owner = _owner({"finished": False, "clean": False})
    view = _preview(owner, copies[0], copies[0].parent)
    group = _group(view, "working_copies")
    assert [item["name"] for item in group["items"]] != [] and group["count"] == 1 and group["in_use"] == 1
    assert _run(owner, copies[0], copies[0].parent, groups=("working_copies",))["run"]["removed"] == 1
    assert Path(handle.path).is_dir() and not Path(clean.path).exists()


# ---- an interrupted removal never saves the remnant over the first save ----------------------

_SWEEP = """
import json, os, pathlib, sys
from ouroboros import subagent_worktrees as sw
data, root, gone = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), json.loads(sys.argv[3])
remove = sw._force_rmtree
def dies(path):  # the process ends inside the removal: after these names, or after the whole tree
    for name in gone or ():
        (path / name).unlink()
    if gone is None:
        remove(path)
    os._exit(9)
if len(sys.argv) > 4:
    sw._force_rmtree = dies
reasons = {}
report = sw.prune_orphans(worktree_root=root, data_dir=data, retention_days=0, live=lambda _: False, reasons=reasons)
print(json.dumps([report["removed"], reasons]))
"""


def _sweep(env, gone=(), *, dies=False):
    """One custody pass in its own process; ``dies`` ends it inside the removal once ``gone`` (None: everything) went."""
    child = subprocess.run([sys.executable, "-c", _SWEEP, str(env[0]), str(env[2]), json.dumps(gone), *(["dies"] if dies else [])],
                           capture_output=True, text=True, timeout=120)
    assert child.returncode == (9 if dies else 0), child.stderr
    return None if dies else json.loads(child.stdout)


def _saved(env, task_id="finished"):
    from ouroboros import task_source_store as tss

    return {row["path"]: tss.get_source_bytes(env[0], task_id, row["path"])
            for row in tss.list_sources(env[0], task_id, category="workspace_residual")}


def _working_copy(env):
    """A finished copy with a tracked edit, an untracked file, an ignored file and an untouched tracked file."""
    (env[1] / "still.txt").write_bytes(b"untouched\n")
    _git(env[1], "add", "still.txt")
    _git(env[1], "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "second file")
    path = Path(_copy(env).path)
    (path / ".gitignore").write_bytes(b"*.tmp\n")
    (path / "a.txt").write_bytes(b"the helper's edit\n")
    (path / "new.txt").write_bytes(b"the helper's file\n")
    (path / "cache.tmp").write_bytes(b"ignored")
    return path


@pytest.mark.parametrize("gone", [(), ("a.txt", "new.txt"), ("link",), ("a.txt", ".gitignore", ".git"), None],
                         ids=["marked", "work_unlinked", "link_unlinked", "git_link_unlinked", "all_unlinked"])
def test_a_removal_cut_off_by_a_process_end_finishes_later_with_the_first_save_byte_identical(copies, gone):
    path = _working_copy(copies)
    if gone == ("link",):  # the one case that needs a symbolic link, which Windows may not grant
        try:
            (path / "link").symlink_to("elsewhere")
        except OSError:
            pytest.skip("this account may not make symbolic links")
    _sweep(copies, gone, dies=True)
    first, row = _saved(copies), sw._record_at(path, copies[0])
    assert row["retiring"] and set(row["retirement"]["saved"]) == {name for name in first if "/blobs/" not in name}
    unmarked = hashlib.sha256(f"{path}:{row['branch']}".encode()).hexdigest()[:12]
    assert not any(unmarked in name for name in first), "a body that ignores the mark saves a remnant elsewhere"
    assert {b"the helper's edit\n", b"the helper's file\n"} <= set(first.values()) and path.exists() is (gone is not None)
    manifest = next(json.loads(raw) for name, raw in first.items() if name.endswith("/manifest.json"))
    assert manifest["files"].get("link") == ({"type": "symlink", "target": "elsewhere"} if gone == ("link",) else None)
    for device in (0, 2):  # the machine restarted meanwhile and numbers its volumes anew
        row["retirement"]["subject"]["checkout"][device] += 1
    sw._put_record(row, copies[0])
    assert _sweep(copies) == [1, {}]
    assert _saved(copies) == first, "the retry saved nothing over the first save"
    assert not path.exists() and sw._record_at(path, copies[0]) is None


@pytest.mark.parametrize("change", ["tracked_edit", "saved_file_edit", "new_file", "new_ignored_file", "mode", "staged", "save_lost"])
def test_an_interrupted_removal_holds_by_name_what_its_first_save_does_not_cover(copies, change):
    """Each way a remnant can differ from the first save: the retry names the hold, deletes nothing and saves nothing;
    Storage shows the same cause and offers the owner's own discard."""
    from ouroboros import task_source_store as tss

    if change == "mode" and os.name == "nt":
        pytest.skip("Win32 holds no execute bit")
    path = _working_copy(copies)
    _sweep(copies, ("a.txt",), dies=True)
    first = _saved(copies)
    if change == "tracked_edit":
        (path / "still.txt").write_bytes(b"written after the save\n")
    elif change == "saved_file_edit":
        (path / "new.txt").write_bytes(b"the helper's FILE\n")
    elif change in ("new_file", "new_ignored_file"):
        (path / ("late.txt" if change == "new_file" else "late.tmp")).write_bytes(b"late")
    elif change == "mode":
        (path / "new.txt").chmod(0o755)
    elif change == "staged":
        _git(path, "add", "new.txt")
    else:
        lost = next(name for name, raw in first.items() if raw == b"the helper's edit\n")
        assert tss.retire_source(copies[0], "finished", lost, reason="test")
        del first[lost]
    cause = "capture_incomplete" if change == "save_lost" else "changed"
    before = {entry.name: entry.lstat().st_mtime_ns for entry in path.iterdir()}
    assert _sweep(copies) == [0, {str(path): cause}]
    assert _saved(copies) == first and {entry.name: entry.lstat().st_mtime_ns for entry in path.iterdir()} == before
    owner = _owner({"finished": False})
    view = _preview(owner, copies[0], copies[0].parent)
    [row] = owner.items(copies[0], view["plan"], "excluded", 0, 10, None)["items"]
    assert (row["reason"], row["cause"], row["availability"]) == ("capture_unproven", cause, "manual_discard")
    assert owner.start(copies[0], copies[1], view["plan"], None, None, manual=[row["id"]], accept_loss=True,
                       version=view["version"])["started"]
    _join(owner)
    assert not path.exists() and _saved(copies) == first


@pytest.mark.parametrize("meanwhile", ["nothing", "edited", "ignored_file", "repacked"])
def test_a_whole_copy_saved_but_never_marked_is_saved_afresh_and_goes(copies, monkeypatch, meanwhile):
    """A pass that ended between the save and the mark unlinked nothing: the tree is whole, so the next pass saves it as
    it stands now, at the same address, and it goes. Only a marked copy answers to its first save."""
    path = _working_copy(copies)
    if meanwhile == "repacked":  # Git may pack the same commits into other bytes once the source was repacked
        _git(path, "checkout", "-q", "--detach")
        for turn in range(4):
            for name in range(18):
                lines = [f"line {line} {line * 7919 % 9973}" for line in range(40 + name)]
                lines[(name * 3 + turn * 7) % 40] = f"edit {name} {turn}"
                (path / f"part{name}.txt").write_text("\n".join(lines), encoding="utf-8")
            _git(path, "add", "-A")
            _git(path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", f"turn {turn}", "--no-verify")
    put = sw._put_record

    def full(row, *args, **kwargs):
        if row.get("retiring"):
            raise OSError(errno.ENOSPC, "no space left for the mark")
        return put(row, *args, **kwargs)

    with monkeypatch.context() as failing:
        failing.setattr(sw, "_put_record", full)
        with pytest.raises(OSError):
            _prune(copies)
    first = _saved(copies)
    assert first and not sw._record_at(path, copies[0]).get("retiring") and (path / "new.txt").is_file()
    if meanwhile == "edited":
        (path / "a.txt").write_bytes(b"another edit\n")
    elif meanwhile == "ignored_file":
        (path / "late.tmp").write_bytes(b"late")
    elif meanwhile == "repacked":
        _git(copies[1], "gc", "-q", "--prune=now")
    assert _sweep(copies) == [1, {}] and not path.exists()
    last = _saved(copies)
    assert last.keys() >= first.keys() and (meanwhile != "nothing" or last == first)
    assert (b"another edit\n" in last.values()) is (meanwhile == "edited")
    assert ("late.tmp" in _released_ignored(copies)) is (meanwhile == "ignored_file")


@pytest.mark.parametrize("moved", [False, True], ids=["unreadable", "project_moved_and_repaired"])
def test_a_copy_whose_identity_cannot_be_measured_still_goes_with_its_save(copies, monkeypatch, moved):
    """The identity serves only a retry. Without it (a busy machine, a project moved and linked again with Git's own
    repair) the whole copy is saved and goes as before: no fault of the reader keeps it for good."""
    from ouroboros import worktree_removal

    path = _working_copy(copies)
    if moved:
        _git(copies[1].rename(copies[1].with_name("moved")), "worktree", "repair", str(path))
    else:
        monkeypatch.setattr(worktree_removal, "candidate_subject", lambda *_args, **_kwargs: (_ for _ in ()).throw(
            OSError(errno.EMFILE, "too many open files")))
    reasons: dict = {}
    assert sw.prune_orphans(data_dir=copies[0], worktree_root=copies[2], retention_days=0, live=lambda _task: False,
                            reasons=reasons)["removed"] == 1 and reasons == {}
    assert not path.exists() and {b"the helper's edit\n", b"the helper's file\n"} <= set(_saved(copies).values())


def test_the_copy_of_a_project_opened_under_another_letter_case_is_measured_too(copies):
    """Git spells the repository as the volume holds it, the record as the owner opened it: one directory, so the copy is
    marked and its interrupted removal finishes, its own Git link gone included."""
    typed = copies[1].with_name("REPO")
    if not typed.exists():
        pytest.skip("this volume tells letter cases apart")
    path = _working_copy((copies[0], typed, copies[2]))
    _sweep(copies, ("a.txt", ".git"), dies=True)
    first = _saved(copies)
    assert sw._record_at(path, copies[0])["git_dir"] == str(typed.resolve() / ".git") and first
    assert _sweep(copies) == [1, {}] and not path.exists() and _saved(copies) == first


@pytest.mark.parametrize("damage", ["none", "row_changed"])
def test_a_save_that_landed_loose_beside_a_damaged_container_finishes_the_removal_too(copies, damage):
    """The store writes loose files where its container is damaged and verifies them there: the retry reads the manifest
    and the receipt from the same place. Other bytes there still hold the copy."""
    from ouroboros import task_source_store as tss

    path = _working_copy(copies)
    container = tss.container_path_for_task(copies[0], "finished")
    container.parent.mkdir(parents=True, exist_ok=True)
    container.write_bytes(b"not a database " * 512)
    _sweep(copies, ("a.txt",), dies=True)
    loose = container.parent.parent / "workspace_residual"
    [manifest] = loose.glob("*/manifest.json")
    first = {file: file.read_bytes() for file in loose.rglob("*") if file.is_file()}
    assert sw._record_at(path, copies[0])["retiring"] and b"the helper's edit\n" in first.values()
    if damage == "row_changed":
        manifest.write_bytes(first[manifest].replace(b"new.txt", b"old.txt"))
        assert _sweep(copies) == [0, {str(path): "capture_incomplete"}] and (path / "new.txt").is_file()
        manifest.write_bytes(first[manifest])
    assert _sweep(copies) == [1, {}] and not path.exists()
    assert {file: file.read_bytes() for file in loose.rglob("*") if file.is_file()} == first


def test_a_repository_that_took_the_place_of_a_released_entry_holds_the_remnant(copies):
    """An ignored entry's receipt holds a size alone, and a folder measures as none: a repository made where an empty
    ignored file stood is held, as it would have been before the save; without it the same remnant goes."""
    path = _working_copy(copies)
    (path / "empty.tmp").write_bytes(b"")
    _sweep(copies, ("a.txt", "empty.tmp"), dies=True)
    _init_repo(path / "empty.tmp")
    assert _sweep(copies) == [0, {str(path): "changed"}] and (path / "empty.tmp" / ".git").is_dir()
    sw._force_rmtree(path / "empty.tmp")
    assert _sweep(copies) == [1, {}] and not path.exists()


def test_the_mark_is_on_disk_by_name_before_the_first_file_goes(copies, monkeypatch):
    """The record's new bytes are synced with its file; its folder is synced too, so a power cut cannot keep the
    deletions and lose the mark that explains them."""
    path, steps = _working_copy(copies), []
    record, remove, sync = sw._record_file(path, copies[0]), sw._force_rmtree, sw.fsync_folder

    def synced(folder):
        steps.append((folder, json.loads(record.read_bytes()).get("retiring")))
        return sync(folder)

    monkeypatch.setattr(sw, "fsync_folder", synced)
    monkeypatch.setattr(sw, "_force_rmtree", lambda target: steps.append("removal") or remove(target))
    assert _prune(copies)["removed"] == 1
    assert steps[:2] == [(record.parent, True), "removal"]


@pytest.mark.parametrize("windows", [True, False])
def test_a_survivors_mode_decides_only_where_the_system_holds_one(tmp_path, monkeypatch, windows):
    """The removal clears a file's read-only flag before it unlinks it. Windows shows that as 0444 turned 0666, so a
    mode says nothing there; elsewhere only the owner's own read and write bits may have been added. Other bytes are a
    change everywhere."""
    from ouroboros import platform_layer, worktree_removal, workspace_file_outputs

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", windows)
    file = tmp_path / "kept.txt"
    file.write_bytes(b"kept")
    side = workspace_file_outputs._side(file)
    saved = {"type": "file", "sha256": side["sha256"], "size": side["size"], "mode": 0o444}

    def survives(mode, **seen):
        monkeypatch.setattr(workspace_file_outputs, "_side", lambda _path: {**side, "mode": mode, **seen})
        return worktree_removal._saved_survivor(file, saved)

    assert survives(0o444) and survives(0o644)
    assert survives(0o666) is survives(0o755) is windows
    assert not survives(0o444, sha256="0" * 64)


@pytest.mark.parametrize("held", ["edited_after_git_link", "nothing_left_to_save"])
def test_the_owner_can_discard_a_held_remnant_whatever_the_removal_already_took(copies, held):
    """The removal may have taken the copy's own Git link, read then through the entry its record names, or every file
    that was not saved elsewhere: what is held is still offered, and goes by the owner's word alone."""
    from ouroboros import task_source_store as tss

    if held == "edited_after_git_link":
        path, cause = _working_copy(copies), "changed"
        _sweep(copies, ("a.txt", ".git"), dies=True)
        (path / "still.txt").write_bytes(b"written after the save\n")
    else:
        path, cause = Path(_copy(copies).path), "capture_incomplete"
        (path / "only.txt").write_bytes(b"the one unsaved file\n")
        _sweep(copies, ("only.txt",), dies=True)
        lost = next(name for name in _saved(copies) if "/blobs/" in name)
        assert tss.retire_source(copies[0], "finished", lost, reason="test")
    first = _saved(copies)
    assert _sweep(copies) == [0, {str(path): cause}]
    owner = _owner({"finished": False})
    view = _preview(owner, copies[0], copies[0].parent)
    [row] = owner.items(copies[0], view["plan"], "manual", 0, 10, None)["items"]
    assert row["cause"] == cause
    unsaved = [item["path"] for item in row["manual"]["not_proven_saved"]]
    assert ("still.txt" in unsaved) is (held == "edited_after_git_link") and path.is_dir()
    assert owner.start(copies[0], copies[1], view["plan"], None, None, manual=[row["id"]], accept_loss=True,
                       version=view["version"])["started"]
    _join(owner)
    assert not path.exists() and sw._record_at(path, copies[0]) is None and _saved(copies) == first


def test_a_callers_own_runner_also_measures_the_identity(copies):
    """A caller that owns its Git waits (Free's Stop) hands its runner to the whole first look, the identity included."""
    from ouroboros import work_domain, workspace_residual as proof

    seen = []

    def run(argv, **options):
        seen.append(argv)
        return work_domain.run(argv, **options)

    path = _working_copy(copies)
    assert proof.plain_copy_verdict(sw._record_at(path, copies[0]), copies[0], prepare=True, run=run)["remove"] is True
    assert any("symbolic-ref" in argv for argv in seen) and any("status" in argv for argv in seen)


@pytest.mark.parametrize("cause", ["record_busy", "record_unreadable"])
def test_a_record_taken_between_the_check_and_the_removal_holds_that_copy_alone(copies, monkeypatch, cause):
    """The removal takes the record lock again after the queue probe: busy or unreadable by then, the copy is held by
    name, as at the first look, and the pass goes on to the next one."""
    import contextlib

    first, second = Path(_copy(copies, "first").path), Path(_copy(copies, "second").path)
    record = sw._record_file(first, copies[0])
    whole, asked = record.read_bytes(), []
    monkeypatch.setattr(sw, "_LOCK_TIMEOUT_SEC", 0.05)

    with contextlib.ExitStack() as meanwhile:
        def live(task):
            asked.append(task)
            if asked.count("first") == 2 and task == "first":  # the probe between the two locks
                if cause == "record_busy":
                    meanwhile.enter_context(sw._record_lock(first, copies[0], op="free"))
                else:
                    record.write_bytes(b"{")
            return False

        reasons: dict = {}
        report = sw.prune_orphans(data_dir=copies[0], worktree_root=copies[2], retention_days=0, live=live, reasons=reasons)
        assert (report["removed"], reasons) == (1, {str(first): cause}) and first.is_dir() and not second.exists()
    record.write_bytes(whole)
    assert _prune(copies)["removed"] == 1 and not first.exists()


def test_the_owners_free_and_the_background_pass_meet_on_one_copy(copies, monkeypatch):
    """Free takes the copy while the pass waits for its record: one removal, one save. A Free stopped midway leaves a
    remnant its own next preview offers and the pass of another process finishes, from the first save."""
    import threading
    from ouroboros.storage_free import _Stopped

    path, remove, passed = _working_copy(copies), sw._force_rmtree, []
    waiting = threading.Event()
    real_lock = sw._record_lock

    def lock(*args, **kwargs):
        if threading.current_thread().name == "background":
            waiting.set()
        return real_lock(*args, **kwargs)

    def background():
        reasons: dict = {}
        passed.append((sw.prune_orphans(data_dir=copies[0], worktree_root=copies[2], retention_days=0,
                                        live=lambda _task: False, reasons=reasons)["removed"], reasons))

    thread = threading.Thread(target=background, name="background")

    def removal(target):
        thread.start()
        assert waiting.wait(30)
        remove(target)

    with monkeypatch.context() as racing:
        racing.setattr(sw, "_record_lock", lock)
        racing.setattr(sw, "_force_rmtree", removal)
        owner = _owner({"finished": False})
        _preview(owner, copies[0], copies[0].parent)
        assert _run(owner, copies[0], copies[0].parent, groups=("working_copies",))["run"]["removed"] == 1
        thread.join(60)
    assert passed == [(0, {str(path): "changed"})] and not path.exists()
    assert b"the helper's edit\n" in _saved(copies).values()

    second = Path(_copy(copies, "stopped").path)
    (second / "a.txt").write_bytes(b"its edit\n")

    def stopped(target):
        (target / "a.txt").unlink()
        raise _Stopped()

    with monkeypatch.context() as stopping:
        stopping.setattr(sw, "_force_rmtree", stopped)
        owner = _owner({"stopped": False})
        _preview(owner, copies[0], copies[0].parent)
        _run(owner, copies[0], copies[0].parent, groups=("working_copies",))
    first = _saved(copies, "stopped")
    assert sw._record_at(second, copies[0])["retiring"] and b"its edit\n" in first.values()
    assert _group(_preview(_owner({"stopped": False}), copies[0], copies[0].parent), "working_copies")["count"] == 1
    assert _sweep(copies) == [1, {}] and _saved(copies, "stopped") == first and not second.exists()


@pytest.mark.parametrize("hold", ["owner_paused", "custody_held", "owed_in_copy", "owed_in_environment", "capture_pending", "marker"])
def test_what_the_owners_discard_refuses_holds_the_automatic_pass_until_it_ends(copies, monkeypatch, hold):
    """The pass, like the discard, leaves a copy its tree's pause, an open run, owed outputs, an unfinished capture or
    a retention marker holds; the same copy goes once that ends."""
    from ouroboros import delegate_custody as custody, owner_pause, test_environment as environment
    from tests._shared import retire_synthetic_retention
    from tests.test_body_candidate_retention import owe

    path, done = _working_copy(copies), document("finished", "completed")
    env = path.with_name(path.name + ".env")
    if hold == "owner_paused":
        state = {"state": "paused"}
        seed_result(copies[0], "finished", {**done, "root_task_id": "the-root"})
        monkeypatch.setattr(owner_pause, "read_fence", lambda _root, task: dict(state) if task == "the-root" else {})
        end, cause = (lambda: state.update(state="released")), "owner_paused"
    elif hold == "custody_held":
        assert custody.record_started(copies[0], custody.RunCustody(run_id="open", task_id="another", target_root=str(path / "sub")))
        end, cause = (lambda: custody.emit(copies[0], custody.SETTLED, {"run_id": "open", "task_id": "another"})), "custody_held"
    elif hold.startswith("owed"):
        declared = owe(copies[0], "another", path if hold == "owed_in_copy" else env)
        end, cause = declared.unlink, "kept_service_capture_owed"
    elif hold == "capture_pending":
        seed_result(copies[0], "finished", {**done, "workspace_root": str(path), "artifact_status": "finalizing"})
        end = lambda: seed_result(copies[0], "finished", {**done, "workspace_root": str(path), "artifact_status": "ready"})  # noqa: E731
        cause = "not_proven_over"
    else:
        (path / "evidence").mkdir()
        assert environment.retain_tree(path / "evidence", "kept by a teardown")
        end = lambda: retire_synthetic_retention(path / "evidence", "kept by a teardown")  # noqa: E731
        cause = "retained_process_environment"

    def sweep():
        reasons: dict = {}
        return sw.prune_orphans(data_dir=copies[0], worktree_root=copies[2], retention_days=0, live=lambda _task: False,
                                reasons=reasons)["removed"], reasons

    assert sweep() == (0, {str(path): cause}) and (path / "new.txt").is_file() and not _saved(copies)
    view = _preview(_owner({"finished": False}), copies[0], copies[0].parent)
    assert _group(view, "working_copies")["count"] == 0, "the preview says what the pass does"
    end()
    assert sweep() == (1, {}) and not path.exists()


@pytest.mark.parametrize("case", ["closed", "bound_then_settled", "executes_elsewhere", "unreadable"])
def test_a_requested_start_that_executes_inside_a_copy_holds_it_until_it_is_bound_or_closed(copies, case):
    """A start that is requested and not yet bound may already have an engine session at work where it executes. A copy
    holding that folder stays, for the automatic pass, Free's preview and the owner's discard alike, until the start is
    closed, or bound and its run settled. A start that executes elsewhere and only names the copy as its target (a review
    of its source) holds nothing, its own task's included; starts that cannot be read hold every copy."""
    from ouroboros import delegate_custody as custody, store, workspace_residual

    path = _working_copy(copies)
    where = copies[2] / "a-review-seat" if case == "executes_elsewhere" else path / "sub"
    assert custody.emit(copies[0], custody.START_REQUESTED, {
        "invocation_id": "inv-1", "task_id": "finished", "request": {"prompt": "x"}, "execution_root": str(where),
        "target_root": str(path)})

    def sweep():
        reasons: dict = {}
        return sw.prune_orphans(data_dir=copies[0], worktree_root=copies[2], retention_days=0, live=lambda _task: False,
                                reasons=reasons)["removed"], reasons

    def offered():
        return _group(_preview(_owner({"finished": False}), copies[0], copies[0].parent), "working_copies")["count"]

    def discard():
        return workspace_residual.discard_offer(sw._record_at(path, copies[0]), copies[0], lambda _task: False,
                                                sw._resolve_root(copies[2]))["refusal"]

    if case == "unreadable":
        with store.open_store(copies[0], write=True) as txn:
            txn.conn.execute("UPDATE obligations SET facts='{torn' WHERE set_name='custody_open'")
        assert sweep() == (0, {str(path): "record_unreadable"}) and (offered(), discard()) == (0, "record_unreadable")
        return
    if case != "executes_elsewhere":
        assert sweep() == (0, {str(path): "custody_held"}) and (path / "new.txt").is_file() and not _saved(copies)
        assert (offered(), discard()) == (0, "custody_held"), "the preview and the discard say what the pass does"
        if case == "closed":
            assert custody.emit(copies[0], custody.START_FAILED, {
                "invocation_id": "inv-1", "task_id": "finished", "definite": True, "error": "refused"})
        else:
            assert custody.record_started(copies[0], custody.RunCustody(
                run_id="run-1", invocation_id="inv-1", task_id="finished", execution_root=str(where)))
            assert sweep() == (0, {str(path): "custody_held"}), "bound: the copy is its run's now"
            assert custody.emit(copies[0], custody.SETTLED, {"run_id": "run-1", "task_id": "finished", "state": "succeeded"})
    assert offered() == 1
    assert sweep() == (1, {}) and not path.exists()


def test_the_environment_beside_a_copy_goes_only_after_the_copy_is_gone(copies, monkeypatch):
    from ouroboros import worktree_removal
    from ouroboros.test_environment import declare_scratch

    path = _working_copy(copies)
    env = path.with_name(path.name + ".env")
    env.mkdir()
    declare_scratch(env, "body-process", owner=json.dumps({"task_id": "finished", "copy": str(path)}))
    remove = sw._force_rmtree
    with monkeypatch.context() as failing:
        failing.setattr(sw, "_force_rmtree", lambda target: None if target == path else remove(target))
        assert _prune(copies)["removed"] == 0
    assert path.is_dir() and env.is_dir()
    monkeypatch.setattr(worktree_removal, "_failed_here", {})
    assert _prune(copies)["removed"] == 1 and not path.exists() and not env.exists()


# ---- unreadable records and a pure preview ---------------------------------------------------


def _unreadable_record_copy(env, task_id="finished"):
    handle = _copy(env, task_id)
    sw._record_file(handle.path, env[0]).write_text("{torn", encoding="utf-8")
    return handle


def test_a_folder_whose_own_record_is_unreadable_is_no_lost_copy(copies):
    handle = _unreadable_record_copy(copies)
    owner = _owner({"finished": False})
    view = _preview(owner, copies[0], copies[0].parent)
    lost = _group(view, "lost_copies")
    assert lost["count"] == 0 and lost["unreadable"] == 1
    assert Path(handle.path).is_dir()


def test_a_run_rechecks_a_record_torn_after_its_preview(copies):
    handle = copies[2] / "dlg_lost-task_0123456789abcdef"
    handle.mkdir(parents=True)
    owner = _owner({"lost-task": False})
    assert _group(_preview(owner, copies[0], copies[0].parent), "lost_copies")["count"] == 1
    sw._record_file(handle, copies[0]).parent.mkdir(parents=True, exist_ok=True)
    sw._record_file(handle, copies[0]).write_text("{torn", encoding="utf-8")
    view = _run(owner, copies[0], copies[0].parent, groups=("lost_copies",))
    assert view["run"]["removed"] == 0 and handle.is_dir()


def test_an_unlistable_records_folder_offers_no_lost_copy(copies, monkeypatch):
    folder = copies[2] / "dlg_lost-task_0123456789abcdef"
    folder.mkdir(parents=True)
    records = sw._records_dir(copies[0])
    records.mkdir(parents=True)
    real = os.listdir
    monkeypatch.setattr(os, "listdir", lambda p=".": (_ for _ in ()).throw(PermissionError(13, "denied"))
                        if Path(p) == records else real(p))
    view = _preview(_owner({"lost-task": False}), copies[0], copies[0].parent)
    assert _group(view, "lost_copies")["count"] == 0 and _group(view, "lost_copies")["unreadable"] == 1


def test_registered_checkout_never_reads_an_unreadable_record_as_no_record(copies):
    from ouroboros.private_copy_read import checkout_registration

    handle = _unreadable_record_copy(copies)
    assert checkout_registration(handle.path, copies[0]) == "unknown"
    assert sw.registered_checkout(handle.path, copies[0]) is True
    assert checkout_registration(copies[2] / "elsewhere", copies[0]) == "absent"
    assert sw.registered_checkout(copies[2] / "elsewhere", copies[0]) is False


def test_the_preview_imports_nothing_reports_nothing_and_never_parses_the_legacy_registry(copies, monkeypatch):
    root, _repo, wtroot = copies
    _unreadable_record_copy(copies)
    known = wtroot / "known"
    known.mkdir(parents=True)
    legacy = sw._legacy_registry_path(root)
    legacy.write_text(json.dumps({"worktrees": [{"path": str(known), "task_id": "known", "branch": ""}]}), encoding="utf-8")
    sw._reported_unreadable.clear()
    before = tree_state(root, mtimes=True)
    before_legacy = legacy.read_bytes()
    with monkeypatch.context() as working:
        working.setattr(sw, "_legacy_entries", lambda _raw: pytest.fail("the preview parsed the legacy registry"))
        view = _preview(_owner({"known": False, "finished": False}), root, root.parent)
    assert tree_state(root, mtimes=True) == before
    assert legacy.read_bytes() == before_legacy and not (root / "logs" / "events.jsonl").exists()
    assert not any(sw._records_dir(root).glob(".legacy-import*"))
    assert _group(view, "lost_copies")["count"] == 0, "a folder the waiting legacy file may name is not offered"

    from ouroboros.private_copy_read import checkout_registration

    assert checkout_registration(known, root) == "absent", "a registration is the copy's own record, nothing else"
    sw.import_legacy_registry(root)  # the startup import
    assert checkout_registration(known, root) == "registered" and not legacy.exists()
    assert _group(_preview(_owner({"known": False, "finished": False}), root, root.parent), "lost_copies")["count"] == 0


def test_a_malformed_legacy_registry_is_archived_at_startup_and_its_folders_are_then_offered_as_unregistered(copies):
    root, _repo, wtroot = copies
    folder = wtroot / "dlg_old-task_0123456789abcdef"
    folder.mkdir(parents=True)
    legacy = sw._legacy_registry_path(root)
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_text("{torn", encoding="utf-8")
    waiting = _preview(_owner({"old-task": False}), root, root.parent)
    assert _group(waiting, "lost_copies")["count"] == 0 and legacy.read_text(encoding="utf-8") == "{torn"
    receipt = sw.import_legacy_registry(root)
    assert (root / receipt["kept"]).read_text(encoding="utf-8") == "{torn" and not legacy.exists()
    assert _group(_preview(_owner({"old-task": False}), root, root.parent), "lost_copies")["count"] == 1


# ---- a body candidate: a name the patch rules leave out proves nothing either ---------------


@pytest.mark.parametrize("rel", [".cache/inputs/held.txt", ".venv/owner_notes.txt", "scratch.tmp"])
def test_a_body_candidate_saves_what_only_a_name_called_disposable_before_it_goes(candidate, rel, monkeypatch):  # noqa: F811
    """A file Git does not ignore but the patch rules leave out (a cache or environment name included) is captured
    byte-exact before the candidate goes; a failed capture keeps the candidate."""
    from ouroboros import task_source_store as tss, workspace_residual

    ctx, data, scratch = candidate
    target = Path(ctx.repo_dir) / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"unique sentinel\n")
    with monkeypatch.context() as failing:
        failing.setattr(workspace_residual, "capture_workspace_to_container",
                        lambda *_a, **_k: (_ for _ in ()).throw(OSError("container unavailable")))
        assert sw.prune_orphans(retention_days=0) == {"removed": 0, "kept": 1}
    assert target.read_text(encoding="utf-8") == "unique sentinel\n" and scratch.is_dir()
    assert sw.prune_orphans(retention_days=0) == {"removed": 1, "kept": 0}
    assert not Path(ctx.repo_dir).exists() and not scratch.exists()
    blobs = {tss.get_source_bytes(data, ctx.task_id, s["path"])
             for s in tss.list_sources(data, ctx.task_id, category="workspace_residual") if "/blobs/" in s["path"]}
    assert b"unique sentinel\n" in blobs


def test_a_clean_body_candidate_and_its_declared_scratch_still_go(candidate):  # noqa: F811
    ctx, data, scratch = candidate
    (scratch / "tmp" / "venv").mkdir(parents=True)
    (scratch / "tmp" / "venv" / "installed").write_bytes(b"disposable")
    assert sw.prune_orphans(retention_days=0) == {"removed": 1, "kept": 0}
    assert not Path(ctx.repo_dir).exists() and not scratch.exists()


def test_a_name_excluded_file_arriving_after_the_verdict_keeps_the_candidate(candidate, monkeypatch):  # noqa: F811
    from ouroboros import body_candidate as body

    ctx, data, _scratch = candidate
    late = Path(ctx.repo_dir) / ".cache" / "late.txt"
    real = body.retention_verdict

    def verdict(*args, **kwargs):
        answer = real(*args, **kwargs)
        late.parent.mkdir(parents=True, exist_ok=True)
        late.write_text("arrived after the verdict\n", encoding="utf-8")
        return answer

    monkeypatch.setattr(body, "retention_verdict", verdict)
    assert sw.prune_orphans(retention_days=0)["removed"] == 0 and late.is_file()


# ---- a saved file's bytes, not its Git form --------------------------------------------------


def _captured_eol_sample(copies, name, raw):
    # The existing a.txt was committed before these rules; leave its Git form alone.
    (copies[1] / ".gitattributes").write_bytes(b"/lf.txt text eol=lf\n/crlf.txt text eol=lf\n")
    handle = _copy(copies)
    path = Path(handle.path)
    sample = path / name
    sample.write_bytes(raw)
    assert _git(path, "status", "--porcelain=v1", "-z", "--ignored", "--untracked-files=all") == f"?? {name}\0"
    assert _capture(copies, handle)["status"] == "ready_with_changes"
    return handle, sample


def test_a_file_whose_bytes_differ_from_its_clean_form_stays(copies):
    from ouroboros import task_source_store as tss

    _, sample = _captured_eol_sample(copies, "crlf.txt", b"one\r\ntwo\r\n")
    assert _prune(copies)["removed"] == 1 and not sample.exists()
    sources = tss.list_sources(copies[0], "finished", category="workspace_residual")
    assert any(tss.get_source_bytes(copies[0], "finished", s["path"]) == b"one\r\ntwo\r\n" for s in sources if "/blobs/" in s["path"])


def test_a_file_whose_bytes_equal_its_clean_form_goes_under_the_same_attributes(copies):
    """A copy whose work the task's own capture already holds is captured like any other (the container keeps the
    same bytes once) and goes."""
    from ouroboros import task_source_store as tss, workspace_residual as proof

    lf = b"one\ntwo\n"
    handle, sample = _captured_eol_sample(copies, "lf.txt", lf)
    row = sw._record_at(handle.path, copies[0])
    verdict = proof.plain_copy_verdict(row, copies[0], prepare=True)
    assert verdict["remove"] is True and verdict["reason"] == "auto_captured_residual"
    sources = tss.list_sources(copies[0], "finished", category="workspace_residual")
    assert any(tss.get_source_bytes(copies[0], "finished", s["path"]) == lf for s in sources if "/blobs/" in s["path"])


@pytest.mark.parametrize("written", [b"hi\r\n", b"hi\r\nthere\r\n"], ids=["phantom", "real-edit"])
def test_a_tracked_file_standing_as_its_baseline_goes_though_its_clean_form_differs(copies, written):
    """The LF regression with a stat-dirty CRLF neighbor: no phantom in the task patch, same retirement path."""
    repo = copies[1]
    (repo / "a.txt").write_bytes(b"hi\r\n")
    _git(repo, "commit", "-q", "--allow-empty", "-am", "crlf")
    seen = (repo / "a.txt").stat()
    os.utime(repo / "a.txt", ns=(seen.st_atime_ns - 10**10, seen.st_mtime_ns - 10**10))
    _git(repo, "update-index", "-q", "--refresh")  # stat-clean, as a world's copy stands: the snapshot keeps the blob
    (repo / ".gitattributes").write_text("*.txt text eol=lf\n", encoding="utf-8")
    handle = _copy(copies)
    path = Path(handle.path)
    (path / "a.txt").write_bytes(written)
    seen = (path / "a.txt").stat()
    os.utime(path / "a.txt", ns=(seen.st_atime_ns, seen.st_mtime_ns + 10**10))  # the stat cache misses: Git reads it
    (path / "lf.txt").write_bytes(b"one\ntwo\n")
    assert _git(path, "--no-optional-locks", "diff", "--name-only", handle.base_sha) == "a.txt\n"
    manifest = _capture(copies, handle)
    assert manifest["status"] == "ready_with_changes" and manifest["untracked_included"] == ["lf.txt"]
    patch = (task_artifacts_dir(copies[0], "finished") / "workspace.patch").read_bytes()
    assert b"diff --git a/lf.txt b/lf.txt" in patch
    assert manifest["tracked_changed"] == (["a.txt"] if written != b"hi\r\n" else [])
    assert (b"diff --git a/a.txt b/a.txt" in patch) == (written != b"hi\r\n")
    assert _prune(copies)["removed"] == 1 and not path.exists()
