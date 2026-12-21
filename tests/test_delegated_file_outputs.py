"""File-only and mixed delegated results cross the actual capture/disposition seam.

A binary or large result rides the B..C patch as a binary diff (no separate file
outputs); the copy's checkout goes once the capture is saved, and the result
commit C keeps the run's bytes until apply or reject. Delivered files stage by the
target's index membership before the apply, and a failed staging is reversed."""

import errno
from hashlib import sha256
import json
import stat
import subprocess
import tempfile
import zipfile
from pathlib import Path

import pytest

from ouroboros import delegate_custody as custody
from ouroboros.subagent_worktrees import find_execution_snapshot
from ouroboros.tools.delegate import _capture_terminal_patch
from ouroboros.tools.subagent_integration import _integrate_delegated_patch
from tests.test_delegated_run_isolation import TestCaptureAndIntegrate as _CaptureFixture, _git, _isolated_entry


@pytest.mark.parametrize("mixed", [False, True])
def test_binary_result_is_applied_staged_and_survives_snapshot_cleanup(tmp_path, monkeypatch, mixed):
    target, ctx, handle = _CaptureFixture()._provisioned(tmp_path, monkeypatch)
    execution = Path(handle.path)
    binary = b"\x00\xff\x01binary-result" * 1000
    (execution / "report.bin").write_bytes(binary)
    if mixed:
        (execution / "tracked.txt").write_text("new result\n")
    entry = _isolated_entry(ctx, target, handle)
    try:
        capture = _capture_terminal_patch(ctx, entry)
        assert capture["status"] == "ready_with_changes", capture
        assert not (target / "report.bin").exists()
        manifest = json.loads(Path(capture["manifest_artifact"]).read_text(encoding="utf-8"))
        assert manifest["file_outputs"] == [] and "GIT binary patch" in Path(capture["patch_artifact"]).read_text()
        assert capture["checkout_released"] is True and not execution.exists()
        result = _integrate_delegated_patch(ctx, entry.run_id, "apply", "accept complete file result")
        assert "✅ Integrated" in result, result
        assert (target / "report.bin").read_bytes() == binary
        assert "report.bin" in _git(target, "diff", "--cached", "--name-only").stdout
        assert find_execution_snapshot(handle.snapshot_id) is None
        assert not execution.exists()
        assert Path(capture["manifest_artifact"]).is_file()
    finally:
        custody._CUSTODY.clear()


def test_binary_destination_concurrent_edit_preserves_both_results(tmp_path, monkeypatch):
    target, ctx, handle = _CaptureFixture()._provisioned(tmp_path, monkeypatch)
    execution = Path(handle.path)
    (execution / "report.bin").write_bytes(b"\x00prepared")
    entry = _isolated_entry(ctx, target, handle)
    try:
        capture = _capture_terminal_patch(ctx, entry)
        (target / "report.bin").write_bytes(b"owner edit")
        result = _integrate_delegated_patch(ctx, entry.run_id, "apply", "")
        assert "INTEGRATE_CONFLICT" in result, result
        assert (target / "report.bin").read_bytes() == b"owner edit"
        # The run's result survives its released checkout as commit C in the target's own Git.
        assert not execution.exists()
        result_blob = subprocess.run(["git", "cat-file", "blob", f"{capture['result_commit']}:report.bin"],
                                     cwd=target, check=True, capture_output=True).stdout
        assert result_blob == b"\x00prepared"
        assert not entry.patch_disposed
        assert Path(capture["manifest_artifact"]).is_file()
    finally:
        custody._CUSTODY.clear()


def test_binary_input_baseline_crosses_real_capture_and_apply(tmp_path, monkeypatch):
    from ouroboros.subagent_worktrees import provision_execution_snapshot
    from tests.test_delegated_run_isolation import _seed_target, _nanny_ctx
    target = _seed_target(tmp_path)
    (target / "report.docx").write_bytes(b"\x00original document")
    ctx = _nanny_ctx(tmp_path, target, monkeypatch)
    handle = provision_execution_snapshot(target_root=target, task_id=ctx.task_id, snapshot_id="binary-input")
    execution = Path(handle.path)
    assert (execution / "report.docx").read_bytes() == b"\x00original document"
    (execution / "report.docx").write_bytes(b"\x00revised document")
    entry = _isolated_entry(ctx, target, handle)
    try:
        capture = _capture_terminal_patch(ctx, entry)
        assert capture["status"] == "ready_with_changes", capture
        result = _integrate_delegated_patch(ctx, entry.run_id, "apply", "revised document")
        assert "✅ Integrated" in result, result
        assert (target / "report.docx").read_bytes() == b"\x00revised document"
        assert not execution.exists()
    finally:
        custody._CUSTODY.clear()


@pytest.mark.parametrize("kind", ["tracked_in_ignored_folder", "new_ignored"])
def test_ignored_paths_are_delivered_and_staged_by_index_membership(tmp_path, monkeypatch, kind):
    """#2446: a run's edit of a file the target tracks under an ignored folder stages; a new file the
    target's ignore rules exclude is delivered, left out of the index and named. Neither reverses the
    ordinary edit beside it, and the target's own staged work stays staged."""
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.subagent_worktrees import provision_execution_snapshot
    from tests.test_delegated_run_isolation import _nanny_ctx, _seed_target

    target = _seed_target(tmp_path)
    (target / ".gitignore").write_text(".build/\ndist/\n", encoding="utf-8", newline="\n")
    (target / ".build").mkdir()
    (target / ".build" / "pinned.cfg").write_text("base\n", encoding="utf-8", newline="\n")
    _git(target, "add", "-f", "--", ".gitignore", ".build/pinned.cfg")
    _git(target, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "rules",
         "--", ".gitignore", ".build/pinned.cfg")
    ctx = _nanny_ctx(tmp_path, target, monkeypatch)
    handle = provision_execution_snapshot(target_root=target, task_id=ctx.task_id, snapshot_id="snapX")
    custody._CUSTODY.clear()
    execution = Path(handle.path)
    (execution / "newfile.py").write_text("print('hi')\n", encoding="utf-8", newline="\n")
    rel = ".build/pinned.cfg" if kind == "tracked_in_ignored_folder" else "dist/new.bin"
    (execution / rel).parent.mkdir(parents=True, exist_ok=True)
    (execution / rel).write_text("run output\n", encoding="utf-8", newline="\n")
    _git(execution, "add", "-f", "--", rel)
    entry = _isolated_entry(ctx, target, handle)
    try:
        assert _capture_terminal_patch(ctx, entry)["status"] == "ready_with_changes"
        out = _integrate_delegated_patch(ctx, entry.run_id, "apply", "")
        assert "✅ Integrated" in out and entry.patch_disposed == "applied", out
        assert (target / rel).read_text(encoding="utf-8") == "run output\n"
        assert _git(target, "show", ":newfile.py").stdout == "print('hi')\n"
        assert _git(target, "show", ":staged.txt").stdout == "staged\n"
        if kind == "tracked_in_ignored_folder":
            assert _git(target, "show", f":{rel}").stdout == "run output\n"
            assert "file(s), staged)" in out and "Delivered, not indexed" not in out, out
            assert "Changes are staged but NOT committed" in out, out
        else:
            assert _git(target, "ls-files", "--", rel).stdout == ""
            assert "Delivered, not indexed" in out and rel in out, out
            assert "Changes are staged" not in out and "the files named above are not staged at all" in out, out
            verdict = json.loads((task_artifact_dir_path(ctx.drive_root, ctx.task_id)
                                  / f"subagent_patch_verdict_run_{entry.run_id}.json").read_text(encoding="utf-8"))
            assert verdict["unindexed"] == [rel]
    finally:
        custody._CUSTODY.clear()


def test_an_assume_unchanged_entry_really_stages_and_keeps_its_flag(tmp_path, monkeypatch):
    """The delegated working-tree apply: plain `add -u` skips this entry silently, which would leave the run's
    edit unstaged under a "staged" receipt."""
    from ouroboros.subagent_worktrees import provision_execution_snapshot
    from tests.test_delegated_run_isolation import _nanny_ctx, _seed_target

    target = _seed_target(tmp_path)
    (target / "flagged.txt").write_text("base\n", encoding="utf-8", newline="\n")
    _git(target, "add", "--", "flagged.txt")
    _git(target, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "flagged", "--", "flagged.txt")
    _git(target, "update-index", "--assume-unchanged", "--", "flagged.txt")
    ctx = _nanny_ctx(tmp_path, target, monkeypatch)
    handle = provision_execution_snapshot(target_root=target, task_id=ctx.task_id, snapshot_id="snapX")
    custody._CUSTODY.clear()
    (Path(handle.path) / "flagged.txt").write_text("run output\n", encoding="utf-8", newline="\n")
    entry = _isolated_entry(ctx, target, handle)
    try:
        assert _capture_terminal_patch(ctx, entry)["status"] == "ready_with_changes"
        out = _integrate_delegated_patch(ctx, entry.run_id, "apply", "")
        assert "✅ Integrated" in out and "file(s), staged)" in out, out
        assert _git(target, "show", ":flagged.txt").stdout == "run output\n"
        assert _git(target, "ls-files", "-v", "--", "flagged.txt").stdout.startswith("h ")
        assert _git(target, "show", ":staged.txt").stdout == "staged\n"
    finally:
        custody._CUSTODY.clear()


@pytest.mark.parametrize("shape", ["lock", "foreign-add", "silent-add", "successful-add-then-foreign-add"])
def test_a_staging_failure_reverses_and_restores_only_the_entries_it_changed(tmp_path, monkeypatch, shape):
    """A real index failure after the apply (another Git process holds index.lock): the tree is reversed and
    exactly the index entries the attempt staged return, so the target's own staged state survives and the
    retry lane stays open."""
    from ouroboros.tools import patch_staging as staging

    target, ctx, handle = _CaptureFixture()._provisioned(tmp_path, monkeypatch)
    execution = Path(handle.path)
    (execution / "newfile.py").write_text("print('hi')\n", encoding="utf-8", newline="\n")
    (execution / "staged.txt").write_text("staged\nby the run\n", encoding="utf-8", newline="\n")
    entry = _isolated_entry(ctx, target, handle)

    def state():
        files = {name: (target / name).read_bytes() for name in ("tracked.txt", "staged.txt")}
        return (_git(target, "ls-files", "--stage").stdout, _git(target, "diff", "--cached").stdout,
                files, (target / "newfile.py").exists())

    real = staging._git_paths

    def locked(root, args, paths, prefix=b""):
        if shape == "silent-add":
            if args[1:3] == ["add", "-u"]:
                return subprocess.CompletedProcess(args, 0, b"", b"")
            return real(root, args, paths, prefix)
        if shape == "successful-add-then-foreign-add" and args[1:3] == ["add", "-u"]:
            done = real(root, args, paths, prefix)
            assert done.returncode == 0, done.stderr
            file = root / "staged.txt"
            observed = file.read_bytes()
            assert _git(root, "show", ":staged.txt").stdout == "staged\nby the run\n"
            file.write_bytes(b"selected around add\n")
            _git(root, "add", "--", "staged.txt")
            file.write_bytes(observed)
            return done
        if args[1:2] == ["add"] and not {"-u", "-N", "--refresh"} & set(args):  # staged.txt is staged by now
            lock = Path(root) / ".git" / "index.lock"
            lock.write_bytes(b"")
            try:
                refused = real(root, args, paths, prefix)
            finally:
                lock.unlink()
            if shape == "foreign-add":  # the other Git wins before the failed command is handed back
                file = root / "staged.txt"
                observed = file.read_bytes()
                file.write_bytes(b"selected around add\n")
                _git(root, "add", "--", "staged.txt")
                file.write_bytes(observed)
                # Windows and nested checkouts can print lengthy diagnostics before the rollback fact.
                refused.stderr = b"index.lock: " + b"long diagnostic " * 40 + (refused.stderr or b"")
            return refused
        return real(root, args, paths, prefix)

    try:
        captured = _capture_terminal_patch(ctx, entry)
        assert captured["status"] == "ready_with_changes"
        before = state()
        monkeypatch.setattr(staging, "_git_paths", locked)
        out = _integrate_delegated_patch(ctx, entry.run_id, "apply", "")
        assert "INTEGRATE_APPLIED_UNSTAGED" in out, out
        if shape in ("foreign-add", "successful-add-then-foreign-add"):
            assert "the index changed" in out and "Do NOT apply it again" in out, out
            if shape == "foreign-add":
                assert "index.lock" in out, out
            assert _git(target, "show", ":staged.txt").stdout == "selected around add\n"
            assert Path(captured["patch_artifact"]).exists() and (target / "newfile.py").exists()
            from ouroboros.artifacts import task_artifact_dir_path
            verdict = task_artifact_dir_path(ctx.drive_root, ctx.task_id) / f"subagent_patch_verdict_run_{entry.run_id}.json"
            assert "the index changed" in verdict.read_text(encoding="utf-8")
            assert "INTEGRATE_DELEGATED_ALREADY_DISPOSED" in _integrate_delegated_patch(ctx, entry.run_id, "apply", "")
            assert _git(target, "show", ":staged.txt").stdout == "selected around add\n"
            return
        cause = "Git did not stage the result" if shape == "silent-add" else "index.lock"
        assert "reversed" in out and cause in out, out
        assert state() == before and entry.patch_disposed == ""
        monkeypatch.setattr(staging, "_git_paths", real)
        out = _integrate_delegated_patch(ctx, entry.run_id, "apply", "")
        assert "✅ Integrated" in out, out
        assert _git(target, "show", ":staged.txt").stdout == "staged\nby the run\n"
    finally:
        custody._CUSTODY.clear()


def test_an_exact_copied_file_compares_the_real_preimage_not_the_filtered_base(tmp_path, monkeypatch):
    from hashlib import sha256
    import zipfile

    from ouroboros import work_domain
    from ouroboros.tools.subagent_integration import _locked_apply
    from tests.test_delegated_run_isolation import _nanny_ctx, _seed_target

    target = _seed_target(tmp_path)
    ctx = _nanny_ctx(tmp_path, target, monkeypatch)
    path, selected, working, delivered = "tracked.txt", b"selection\n", b"selection\r\n", b"child bytes\r\n"
    (target / ".gitattributes").write_bytes(b"*.txt text eol=lf\n")
    file = target / path
    file.write_bytes(selected)
    _git(target, "add", "--", path)
    basis = _git(target, "write-tree").stdout.strip()
    file.write_bytes(working)
    archive = tmp_path / "result.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr(path, delivered)

    def side(data):
        return {"kind": "file", "size": len(data), "sha256": sha256(data).hexdigest(), "mode": file.stat().st_mode & 0o7777}

    row = {"path": path, "before": side(working), "after": side(delivered), "archive_path": archive, "member": path}
    real = work_domain.run

    def no_filter(cmd, **opts):
        assert "--info-only" not in cmd, "neither preparation nor staging needs Git to filter this kept path"
        return real(cmd, **opts)

    monkeypatch.setattr(work_domain, "run", no_filter)
    out = _locked_apply(ctx, target, tmp_path / "no-text.patch", [path], basis,
                        file_changes=[row], file_baseline={path: side(working)})
    assert out["index_preserved"] == {path: "staged version"}, out
    assert _git(target, "show", ":tracked.txt").stdout == selected.decode()
    assert file.read_bytes() == delivered


def _typed_apply(ctx, rid):
    """The registered tool boundary, which builds the typed result a direct helper call would also build."""
    from ouroboros.tools.registry import ToolRegistry

    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    return registry.execute_result("integrate_delegated_patch", {"run_id": rid, "reason": "apply"})


@pytest.mark.parametrize("transport", [False, True])
def test_direct_plain_git_rejection_is_proved_clean_without_a_second_apply(tmp_path, monkeypatch, transport):
    from ouroboros.tools import patch_staging as staging
    from tests.test_delegated_run_isolation import _seed_target

    target = _seed_target(tmp_path)
    index = staging.index_entries(target, ["tracked.txt"])
    existing = b"parent bytes\n"
    (target / "tracked.txt").write_bytes(existing)
    path = tmp_path / "child.patch"
    path.write_bytes(b"--- a/tracked.txt\n+++ b/tracked.txt\n@@ -1,2 +1,2 @@\n-one\n+child\n two\n")
    calls, real = [], staging.git_apply

    def observe(target, path, flags, **options):
        calls.append(flags)
        if transport:
            # Switch only the returned command's domain classification, not the local preimage reader.
            monkeypatch.setattr(staging.work_domain, "is_work", lambda _: True)
            return subprocess.CompletedProcess([], 1, "", "transport failed")
        return real(target, path, flags, **options)

    with monkeypatch.context() as patch:
        patch.setattr(staging, "git_apply", observe)
        result = staging.apply_and_stage(target, path, None, ["tracked.txt"], index, [], three_way=False)
    assert calls == [[]] and result["proc"].returncode == 1
    assert bool(result.get("uncertain")) is transport and bool(result["staging_failure"]) is transport
    assert (target / "tracked.txt").read_bytes() == existing
    assert staging.index_entries(target, ["tracked.txt"]) == index


@pytest.mark.parametrize("marked", [True, False])
def test_delegated_index_read_nonstart_resolves_apply_intent(tmp_path, monkeypatch, marked):
    from ouroboros.delegate_custody_current import run
    from ouroboros.tools import subagent_integration_delegated as delegated

    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    target, ctx, handle = _CaptureFixture()._provisioned(tmp_path, monkeypatch)
    (Path(handle.path) / "tracked.txt").write_bytes(b"child bytes\n")
    entry = _isolated_entry(ctx, target, handle)
    drive = custody.custody_root(ctx)
    issue = RuntimeError("index launcher unavailable")
    if marked:
        issue.process_not_started = True

    def broken(*args):
        assert run(drive, entry.run_id).patch_apply_pending
        raise issue

    try:
        assert custody.record_started(drive, entry)
        assert custody.emit(drive, custody.SETTLED, {"run_id": entry.run_id, "task_id": entry.task_id})
        custody._CUSTODY.clear()
        assert _capture_terminal_patch(ctx, run(drive, entry.run_id))["status"] == "ready_with_changes"
        with monkeypatch.context() as patch:
            patch.setattr(delegated, "index_entries", broken)
            if marked:
                result = _typed_apply(ctx, entry.run_id)
                assert "INTEGRATE_NOT_STARTED" in result.text and str(issue) in result.text
                assert result.meta["process_not_started"] is True and result.meta["target_files_changed"] is False
            else:
                with pytest.raises(RuntimeError, match=str(issue)):
                    _integrate_delegated_patch(ctx, entry.run_id)
        held = run(drive, entry.run_id)
        assert held.patch_apply_pending is not marked and not held.patch_disposed
        assert (target / "tracked.txt").read_bytes() == b"one\ntwo\n"
        if marked:
            assert "✅ Integrated" in _integrate_delegated_patch(ctx, entry.run_id)
            assert (target / "tracked.txt").read_bytes() == b"child bytes\n"
    finally:
        custody._CUSTODY.clear()


@pytest.mark.parametrize("first_confirmed", [True, False])
def test_file_only_failed_apply_reports_only_confirmed_write(tmp_path, monkeypatch, first_confirmed):
    from ouroboros import workspace_file_outputs as files, work_domain
    from ouroboros.delegate_custody_current import run
    from ouroboros.loop_tool_execution import _typed_result_metadata
    from ouroboros.outcomes import reviewable_effect_projection
    from ouroboros.subagent_worktrees import _update_record
    from ouroboros.tools import commit_gate

    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    target, ctx, handle = _CaptureFixture()._provisioned(tmp_path, monkeypatch)
    names = ["first.bin", "second.bin"]
    for name in names:
        (target / name).write_bytes(b"original\0bytes")
        (Path(handle.path) / name).write_bytes(b"child\0bytes")
    _update_record(handle.path, lambda row: {**row, "file_baseline": {name: files._side(target / name) for name in names}},
                   op="test")  # these older copies record the selected files apart from their Git patch
    entry = _isolated_entry(ctx, target, handle)
    drive = custody.custody_root(ctx)
    calls, stale, write = [], [], files.PreparedFileOutputs._write

    def interrupted(self, index, side, suffix):
        calls.append((index, suffix))
        if suffix == "before":
            raise OSError("injected rollback failure")
        write(self, index, side, suffix)
        if not first_confirmed:
            raise work_domain.WorkDomainUnsettled("lost first write outcome")
        (target / names[1]).write_bytes(b"parent edit during the first copy")  # recheck stops before append(1)

    try:
        assert custody.record_started(drive, entry)
        assert custody.emit(drive, custody.SETTLED, {"run_id": entry.run_id, "task_id": entry.task_id})
        custody._CUSTODY.clear()
        capture = _capture_terminal_patch(ctx, run(drive, entry.run_id))
        assert capture["status"] == "ready_with_changes", capture
        manifest = json.loads(Path(capture["manifest_artifact"]).read_bytes())
        assert manifest["patch_size"] == 0 and sorted(row["path"] for row in manifest["file_output_changes"]) == names
        monkeypatch.setattr(files.PreparedFileOutputs, "_write", interrupted)
        monkeypatch.setattr(commit_gate, "_invalidate_advisory", lambda _ctx, **facts: stale.append(facts))
        result = _typed_apply(ctx, entry.run_id)
        meta = result.meta
        assert (meta["target_files_changed"], meta["operation_outcome"], meta["files_changed"],
                meta["disposition_recorded"]) == (True if first_confirmed else None, "unknown", None, False)
        name = "integrate_delegated_patch"
        call = {"tool": name, "is_error": True, **_typed_result_metadata(name, result.text, True, result)}
        assert bool(reviewable_effect_projection({"tool_calls": [call]}, observed_only=True)) is first_confirmed
        assert "Do NOT apply it again" in result.text
        assert (target / names[0]).read_bytes() == b"child\0bytes"
        [preimages] = list(tmp_path.glob("ouroboros-file-results-*/preimages.json"))
        assert str(preimages) in result.text
        if first_confirmed:
            assert "changed during apply: second.bin" in result.text and "injected rollback failure" in result.text
            assert stale == [{"mutation_root": target.resolve(), "changed_paths": names, "source_tool": name}]
            assert calls == [(0, "after"), (0, "before")]
            assert (target / names[1]).read_bytes() == b"parent edit during the first copy"
        else:
            assert "lost first write outcome" in result.text and stale == [] and calls == [(0, "after")]
            assert (target / names[1]).read_bytes() == b"original\0bytes"
        held = run(drive, entry.run_id)
        assert held.patch_apply_pending and not held.patch_disposed
        assert "INTEGRATE_DELEGATED_APPLY_AMBIGUOUS" in _integrate_delegated_patch(ctx, entry.run_id)
    finally:
        custody._CUSTODY.clear()


@pytest.mark.parametrize("channel, fault", [
    ("native", "restore_file"), ("delegated", "restore_file"), ("native", "uncertain_file"),
    ("delegated", "uncertain_file"), ("delegated", "refused_file"), ("native", "refused_first"),
    ("native", "stage_raises"), ("delegated", "stage_raises"), ("delegated", "uncertain_stage"),
    ("delegated", "reverse_raises"), ("native", "index_raises"), ("delegated", "git_refused"),
    ("delegated", "uncertain_git_exit"), ("native", "long_errors"), ("delegated", "long_errors"),
    ("delegated", "kept_index"),
])
def test_integration_discloses_the_actual_rollback_and_keeps_originals_on_failure(tmp_path, monkeypatch, channel, fault):
    """A real mixed apply with a fault at the effect boundary, not just an isolated rollback receipt."""
    from ouroboros import work_domain, workspace_file_outputs as files
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.delegate_custody_current import run
    from ouroboros.subagent_worktrees import provision_execution_snapshot
    from ouroboros.tools import patch_staging as staging, subagent_integration as native
    from tests.test_delegated_run_isolation import _nanny_ctx, _seed_target

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    target = _seed_target(tmp_path)
    originals = {f"disk-{index}.bin": b"before\x00" + bytes([index]) for index in (1, 2)}
    for name, data in originals.items():
        (target / name).write_bytes(data)
    _git(target, "add", "--", *originals)
    _git(target, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "preimages", "--", *originals)
    ctx = _nanny_ctx(tmp_path, target, monkeypatch)
    drive = custody.custody_root(ctx)
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    archive = tmp_path / "changes.zip"
    rows = []
    with zipfile.ZipFile(archive, "w") as zipped:
        for name, data in originals.items():
            after = data.replace(b"before", b"after")
            mode = stat.S_IMODE((target / name).stat().st_mode)
            zipped.writestr(name, after)
            rows.append({"path": name, "archive_path": str(archive), "member": name,
                         "before": {"kind": "file", "size": len(data), "sha256": sha256(data).hexdigest(), "mode": mode},
                         "after": {"kind": "file", "size": len(after), "sha256": sha256(after).hexdigest(), "mode": mode}})
    stage, write, git_apply = staging.stage_applied, files.PreparedFileOutputs._write, staging.git_apply
    calls = []
    stage_error = "index write failed: " + "x" * 800 + " end of stage error"
    rollback_error = "injected full disk: " + "r" * 800 + " end of file rollback error"

    def write_one(self, index, side, suffix):
        calls.append((suffix, index))
        if suffix == "before" and fault == "restore_file":
            raise OSError(errno.ENOSPC, "injected full disk")
        if suffix == "before" and fault == "long_errors":
            raise OSError(errno.ENOSPC, rollback_error)
        if suffix == "after" and ((fault == "refused_file" and index == 1) or fault == "refused_first"):
            raise work_domain.WorkDomainRefused("injected pre-start refusal")
        write(self, index, side, suffix)
        if suffix == "after" and index == 1 and fault == "uncertain_file":
            raise work_domain.WorkDomainUnsettled("confirmation lost after file write")

    def stage_files(*args, **kwargs):
        calls.append("stage")
        assert stage(*args, **kwargs) == ("", [])
        if fault == "kept_index":
            assert "tracked.txt" not in args[1]
            assert _git(target, "show", ":tracked.txt").stdout == "owner commit choice\n"
            assert (target / "tracked.txt").read_bytes() == b"helper delivery\n"
            raise OSError("staging failed after a mixed delivery")
        if fault == "uncertain_stage":
            raise work_domain.WorkDomainUnsettled("confirmation lost after staging")
        if fault == "stage_raises":
            raise OSError("injected staging exception")
        return stage_error, []

    def reverse_or_apply(target, path, flags, **kwargs):
        if fault == "git_refused" and kwargs.get("text") and "--reverse" not in flags:
            raise work_domain.WorkDomainRefused("Git refused before start")
        if "--reverse" in flags:
            check_only = "--check" in flags
            calls.append("reverse-check" if check_only else "reverse")
            if fault in {"reverse_raises", "long_errors"} and not check_only:
                raise OSError("injected reverse exception")
        result = git_apply(target, path, flags, **kwargs)
        if fault == "uncertain_git_exit" and kwargs.get("text"):
            assert result.returncode == 0
            return subprocess.CompletedProcess(result.args, -15, "", "lost exit after writing")
        return result

    def fail_index(*args, **kwargs):
        raise OSError("injected index restore exception")

    if fault == "kept_index":
        (target / "tracked.txt").write_bytes(b"owner commit choice\n")
        _git(target, "add", "--", "tracked.txt")
        (target / "tracked.txt").write_bytes(b"pre-apply working version\n")
    before = _git(target, "ls-files", "--stage", "-z").stdout
    try:
        handle = provision_execution_snapshot(target_root=target, task_id=ctx.task_id, snapshot_id="rollback-files")
        custody._CUSTODY.clear()
        execution = Path(handle.path)
        (execution / "extra.txt").write_bytes(b"a normal patch path\n")
        if fault == "kept_index":
            (execution / "tracked.txt").write_bytes(b"helper delivery\n")
        entry = _isolated_entry(ctx, target, handle)
        if channel == "delegated":
            # The shared fixture only seeds the process memo; this test checks durable apply state.
            assert custody.record_started(drive, entry)
            assert custody.emit(drive, custody.SETTLED, {"run_id": entry.run_id, "task_id": entry.task_id})
            custody._CUSTODY.clear()
            entry = run(drive, entry.run_id)
            assert entry is not None and entry.settled
        captured = _capture_terminal_patch(ctx, entry)
        assert captured["status"] == "ready_with_changes"
        patch_path = Path(captured["patch_artifact"])
        monkeypatch.setattr(files.PreparedFileOutputs, "_write", write_one)
        monkeypatch.setattr(staging, "stage_applied", stage_files)
        monkeypatch.setattr(staging, "git_apply", reverse_or_apply)
        if fault == "index_raises":
            monkeypatch.setattr(staging, "restore_index", fail_index)
        if channel == "native":
            reply = native._apply_to_parent_repo(ctx, "native-child", reason="apply", target_root="",
                                                 patch_path=patch_path, manifest_path=archive, manifest={}, child_result={},
                                                 child_surface="", file_rows=rows, has_patch=fault != "refused_first", lineage=None)
        else:
            monkeypatch.setattr(files, "file_output_changes", lambda *a, **kw: rows)
            if fault in {"git_refused", "uncertain_git_exit", "uncertain_stage"}:
                result = _typed_apply(ctx, entry.run_id)
                from ouroboros.loop_tool_execution import _typed_result_metadata
                from ouroboros.outcomes import reviewable_effect_projection
                from ouroboros.task_finalization import _prior_tool_allows_quota_continue

                name = "integrate_delegated_patch"
                call = {"tool": name, "is_error": True, **_typed_result_metadata(name, result.text, True, result)}
                assert (result.status, result.code) == ("blocked", "INTEGRATION_BLOCKED"), result.text
                assert bool(reviewable_effect_projection({"tool_calls": [call]}, observed_only=True)) == (
                    fault == "uncertain_stage")
                assert _prior_tool_allows_quota_continue(call) == (fault == "git_refused")
                assert result.meta["target_files_changed"] is {
                    "git_refused": False, "uncertain_git_exit": None, "uncertain_stage": True}[fault]
                reply = result.text
            else:
                reply = _integrate_delegated_patch(ctx, entry.run_id, "apply", "")
        manifests = list(tmp_path.glob("ouroboros-file-results-*/preimages.json"))
        if fault in {"refused_first", "refused_file", "stage_raises", "git_refused", "kept_index"}:
            expected = {"refused_first": "No file or patch apply was attempted", "refused_file": "the apply was reversed",
                        "stage_raises": "separate file result(s) rolled back", "git_refused": "INTEGRATE_NOT_STARTED",
                        "kept_index": "staging failed after a mixed delivery"}
            assert expected[fault] in reply, reply
            assert not manifests and not (target / "extra.txt").exists()
            assert all((target / name).read_bytes() == original for name, original in originals.items())
            assert _git(target, "ls-files", "--stage", "-z").stdout == before
            if fault == "kept_index":
                assert "nothing is" in reply.lower() and "stage" in calls
                assert (target / "tracked.txt").read_bytes() == b"pre-apply working version\n"
                assert _git(target, "show", ":tracked.txt").stdout == "owner commit choice\n"
            if fault in {"refused_file", "stage_raises"}:
                assert [call for call in calls if call in ("reverse-check", "reverse")] == [
                    "reverse-check", "reverse-check", "reverse"], calls
            if fault == "refused_first":
                assert calls == [("after", 0)]
            if fault == "refused_file":
                assert ("before", 1) not in calls and ("before", 0) in calls and "stage" not in calls
            if fault == "git_refused":
                assert not calls and "Git refused before start" in reply
            if channel == "delegated":
                held = run(drive, entry.run_id)
                assert held is not None and not held.patch_apply_pending and not held.patch_disposed
            return
        [manifest] = manifests
        predicted = {"restore_file": "injected full disk", "uncertain_file": "confirmation lost after file write",
                     "uncertain_stage": "confirmation lost after staging", "reverse_raises": "injected reverse exception",
                     "index_raises": "injected index restore exception", "uncertain_git_exit": "lost exit after writing",
                     "long_errors": "injected reverse exception"}
        assert predicted[fault] in reply and str(manifest) in reply and "Do NOT apply it again" in reply, reply
        assert "rolled back with the rest" not in reply
        recovered = json.loads(manifest.read_text(encoding="utf-8"))
        assert Path(recovered["target"]) == target.resolve()
        assert {image["path"]: (manifest.parent / image["file"]).read_bytes()
                for image in recovered["preimages"]} == originals
        assert not list(manifest.parent.glob("*.after"))
        if fault == "long_errors":
            subject = "native-child" if channel == "native" else f"run_{entry.run_id}"
            verdict = task_artifact_dir_path(ctx.drive_root, ctx.task_id) / f"subagent_patch_verdict_{subject}.json"
            assert str(verdict) in reply
            evidence = "\n".join(json.loads(verdict.read_bytes())["conflicts"])
            for source in (reply, evidence):
                assert all(text in source for text in (stage_error, rollback_error, predicted[fault], str(manifest)))
        if fault.startswith("uncertain_"):
            # A verified forward Git write may have a read-only inverse check. Uncertainty must stop
            # all subsequent rollback writes, including Git reversal and file restoration.
            assert calls == ([] if fault == "uncertain_git_exit" else
                             ["reverse-check", ("after", 0), ("after", 1)]
                             + (["stage"] if fault == "uncertain_stage" else [])), calls
            if channel == "delegated":
                held = run(drive, entry.run_id)
                assert held is not None and held.patch_apply_pending and not held.patch_disposed
                assert "INTEGRATE_DELEGATED_APPLY_AMBIGUOUS" in _integrate_delegated_patch(ctx, entry.run_id, "apply", "")
        assert (target / "extra.txt").exists() == (fault in {"reverse_raises", "long_errors"} or fault.startswith("uncertain_"))
    finally:
        custody._CUSTODY.clear()


@pytest.mark.parametrize("recorded", [True, False])
def test_a_large_ignored_output_keeps_a_bounded_typed_transfer_and_its_receipt(tmp_path, monkeypatch, recorded):
    """Hundreds of long-named new files the target's ignore rules exclude are delivered unstaged. Whether or not
    the disposition row lands after the transfer, the typed result is published: the operation's own count (not
    the declared list's), the names a receipt shows within the meta bound, a root of any supported length, and the
    verdict keeping every name."""
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.subagent_worktrees import provision_execution_snapshot
    from ouroboros.tools import subagent_integration_delegated as delegated
    from ouroboros.tools.tool_result import _MAX_META_BYTES, ToolResult
    from tests.test_delegated_run_isolation import _nanny_ctx, _seed_target

    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    target = _seed_target(tmp_path)
    (target / ".gitignore").write_text("dist/\n", encoding="utf-8", newline="\n")
    _git(target, "add", "--", ".gitignore")
    _git(target, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "rules", "--", ".gitignore")
    ctx = _nanny_ctx(tmp_path, target, monkeypatch)
    handle = provision_execution_snapshot(target_root=target, task_id=ctx.task_id, snapshot_id="snapX")
    custody._CUSTODY.clear()
    execution = Path(handle.path)
    (execution / "dist").mkdir()
    names = [f"dist/{n:03d}-" + "ignored-build-output-" * 6 + "é.txt" for n in range(300)]  # >60 KiB of names
    for name in names:
        (execution / name).write_text("run output\n", encoding="utf-8", newline="\n")
    _git(execution, "add", "-f", "--", "dist")
    (execution / "tracked.txt").write_text("one\ntwo\nrun edit\n", encoding="utf-8", newline="\n")
    entry = _isolated_entry(ctx, target, handle)
    emit, declared = custody.emit, delegated.declared_capture_paths
    try:
        assert _capture_terminal_patch(ctx, entry)["status"] == "ready_with_changes"
        with monkeypatch.context() as store:  # a declared list that disagrees with the operation's own path set
            store.setattr(delegated, "declared_capture_paths", lambda manifest: [*declared(manifest), "declared-only.txt"])
            if not recorded:
                store.setattr(custody, "emit", lambda root, event, row, **kw: event != custody.PATCH_DISPOSED
                              and emit(root, event, row, **kw))
            result = _typed_apply(ctx, entry.run_id)
        meta = dict(result.meta)
        assert (result.status, meta["target_files_changed"], meta["disposition_recorded"]) == (
            ("ok", True, True) if recorded else ("blocked", True, False)), result.text
        from ouroboros.loop_tool_execution import _typed_result_metadata
        from ouroboros.task_finalization import _prior_tool_allows_quota_continue

        name = "integrate_delegated_patch"
        call = {"tool": name, **_typed_result_metadata(name, result.text, not recorded, result)}
        assert _prior_tool_allows_quota_continue(call)  # disposition and observed file effects are separate
        assert (meta["files_changed"], meta["unindexed_count"]) == (301, 300) and "(301 file(s), 1 staged)" in result.text
        assert Path(meta["target_root"]).resolve() == target.resolve() and "target_root_omitted" not in meta
        assert meta["unindexed"] == names[:len(meta["unindexed"])] and 0 < len(meta["unindexed"]) <= 20
        assert len(json.dumps(meta, ensure_ascii=True, separators=(",", ":"))) <= _MAX_META_BYTES
        assert "300 new file(s) stay unstaged" in result.text and "(+280 more)" in result.text, result.text
        assert all((target / name).is_file() for name in names) and _git(target, "ls-files", "--", "dist").stdout == ""
        assert _git(target, "show", ":tracked.txt").stdout == "one\ntwo\nrun edit\n"
        verdict = json.loads((task_artifact_dir_path(ctx.drive_root, ctx.task_id)
                              / f"subagent_patch_verdict_run_{entry.run_id}.json").read_text(encoding="utf-8"))
        assert verdict["unindexed"] == names  # the durable record keeps the whole list
        typed = delegated._typed_transfer(delegated._transfer_facts("/" + "папка-🙂" * 3000, names, names * 40))
        assert "target_root" not in typed and typed["target_root_omitted"] is True and typed["unindexed_count"] == 12000
        ToolResult("ok", "OK", "", {**typed, "disposition_recorded": True, "native_capture_effect": "unknown",
                                    "verdict_file_recorded": True})  # the worst case still fits the meta bound
    finally:
        custody._CUSTODY.clear()


@pytest.mark.parametrize("recorded", [True, False])
def test_an_unreversed_staging_failure_says_what_is_known_and_what_was_recorded(tmp_path, monkeypatch, recorded):
    """Staging failed and the undo could not finish: the result names the paths the apply reached, says which
    still carry the run's changes is unknown, and reports the disposition exactly as it landed."""
    from ouroboros.tools import patch_staging as staging

    target, ctx, handle = _CaptureFixture()._provisioned(tmp_path, monkeypatch)
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    (Path(handle.path) / "tracked.txt").write_text("one\ntwo\nrun edit\n", encoding="utf-8", newline="\n")
    (Path(handle.path) / "newfile.py").write_text("print('hi')\n", encoding="utf-8", newline="\n")
    entry = _isolated_entry(ctx, target, handle)
    emit = custody.emit
    try:
        assert _capture_terminal_patch(ctx, entry)["status"] == "ready_with_changes"
        with monkeypatch.context() as broken:
            broken.setattr(staging, "stage_applied", lambda *a, **kw: ("index write failed", []))
            broken.setattr(staging, "undo_applied", lambda *a, **kw: (False, "rollback incomplete"))
            if not recorded:
                broken.setattr(custody, "emit", lambda root, event, row, **kw: event != custody.PATCH_DISPOSED
                               and emit(root, event, row, **kw))
            result = _typed_apply(ctx, entry.run_id)
        text, meta = result.text, dict(result.meta)
        assert (result.status, result.code) == ("blocked", "INTEGRATION_BLOCKED"), text
        assert "INTEGRATE_APPLIED_UNSTAGED" in text and "over 2 path(s)" in text and "is not known" in text, text
        assert (meta["target_files_changed"], meta["files_attempted"], meta["files_changed"], meta["disposition_recorded"]
                ) == (True, 2, None, recorded) and "unindexed" not in meta  # an attempt; what remains is unknown
        from ouroboros.loop_tool_execution import _typed_result_metadata
        from ouroboros.task_finalization import _prior_tool_allows_quota_continue

        name = "integrate_delegated_patch"
        assert result.meta["operation_outcome"] == "unknown"
        call = {"tool": name, **_typed_result_metadata(name, result.text, True, result)}
        assert not _prior_tool_allows_quota_continue(call)
        call["tool_result_meta"].pop("operation_outcome")  # resume of an older typed trace
        assert not _prior_tool_allows_quota_continue(call)
        assert ("The run is recorded as applied" in text) == recorded, text
        assert ("could NOT be recorded" in text) == (not recorded), text
        again = _integrate_delegated_patch(ctx, entry.run_id, "apply", "")
        assert ("INTEGRATE_DELEGATED_ALREADY_DISPOSED" if recorded else "INTEGRATE_DELEGATED_APPLY_AMBIGUOUS") in again, again
    finally:
        custody._CUSTODY.clear()
