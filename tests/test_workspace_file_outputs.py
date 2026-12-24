"""File-only and mixed Git results preserve complete bytes and conflict semantics."""
import errno
import logging
import os
import stat
import tempfile
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

import pytest

from ouroboros import workspace_file_outputs as outputs
from ouroboros import workspace_patch_capture as capture
from ouroboros.workspace_file_outputs import (
    file_output_changes,
    prepare_file_outputs,
    verify_file_outputs,
)
from tests._workspace_git import commit, git, publish_capture, repository


@pytest.mark.parametrize("unborn", [False, True])
def test_binary_file_only_result_applies_and_rolls_back_without_touching_index(tmp_path, unborn):
    source = repository(tmp_path / "source", unborn=unborn)
    if unborn:
        target = repository(tmp_path / "target", unborn=True)
    else:
        target = tmp_path / "target"
        git(tmp_path, "clone", str(source), str(target))
    (source / "nested").mkdir()
    (source / "nested" / "answer.bin").write_bytes(b"answer\x00bytes")
    (target / "unrelated.txt").write_text("owner dirty content")
    git(target, "add", "unrelated.txt")
    index_before = git(target, "ls-files", "--stage", "-z")
    _, manifest = capture.write_workspace_patch_artifacts(source, tmp_path / "capture", task={})
    assert manifest["status"] == "ready_with_changes", manifest["errors"]
    assert manifest["patch_size"] == 0
    assert not (tmp_path / "capture" / "workspace.patch").exists()
    rows = file_output_changes(manifest, tmp_path / "capture")
    assert len(rows) == 1 and rows[0]["before"] is None
    with prepare_file_outputs(rows, target, baseline_sha=manifest["base_head"]) as prepared:
        assert prepared.paths == ["nested/answer.bin"]
        prepared.apply()
        assert prepared.verify_applied()
        assert (target / "nested" / "answer.bin").read_bytes() == b"answer\x00bytes"
        prepared.rollback()
    assert not (target / "nested" / "answer.bin").exists()
    assert (target / "unrelated.txt").read_text() == "owner dirty content"
    assert git(target, "ls-files", "--stage", "-z") == index_before


@pytest.mark.parametrize("operation", ["modify", "delete", "symlink"])
def test_tracked_large_changes_have_exact_preimages_and_complete_apply(tmp_path, monkeypatch, operation):
    source = repository(tmp_path / "source")
    original = b"large baseline\x00content"
    (source / "data.bin").write_bytes(original)
    (source / "data.bin").chmod(0o755)
    baseline = commit(source)
    target = tmp_path / "target"
    git(tmp_path, "clone", str(source), str(target))
    index_before = git(target, "ls-files", "--stage", "-z")
    if operation == "modify":
        (source / "data.bin").write_bytes(b"new binary\x00result")
        (source / "data.bin").chmod(0o644)
    elif operation == "delete":
        (source / "data.bin").unlink()
    elif operation == "rename":
        git(source, "mv", "data.bin", "renamed.bin")
    else:
        (source / "data.bin").unlink()
        try:
            (source / "data.bin").symlink_to("other-target.bin")
        except OSError as exc:
            pytest.skip(str(exc))
    monkeypatch.setattr(capture, "_PATCH_FILE_REFERENCE_BYTES", 8)
    _, manifest = capture.write_workspace_patch_artifacts(source, tmp_path / "capture", task={})
    assert manifest["status"] == "ready_with_changes", manifest["errors"]
    assert manifest["patch_size"] == 0
    rows = file_output_changes(manifest, tmp_path / "capture")
    prior = next(row["before"] for row in rows if row["path"] == "data.bin")
    assert prior["size"] == len(original) and prior["sha256"] == sha256(original).hexdigest()
    with prepare_file_outputs(rows, target, baseline_sha=baseline) as prepared:
        prepared.apply()
        assert verify_file_outputs(rows, target)
        if operation == "modify":
            assert (target / "data.bin").read_bytes() == b"new binary\x00result"
            if os.name != "nt":
                assert (target / "data.bin").stat().st_mode & 0o777 == 0o644
        elif operation == "rename":
            assert (target / "renamed.bin").read_bytes() == original
            assert not (target / "data.bin").exists()
        elif operation == "symlink":
            assert (target / "data.bin").is_symlink()
            assert os.readlink(target / "data.bin") == "other-target.bin"
        else:
            assert not (target / "data.bin").exists()
        prepared.rollback()
    assert (target / "data.bin").read_bytes() == original
    assert git(target, "ls-files", "--stage", "-z") == index_before
    assert not git(target, "status", "--porcelain")


def two_file_capture(tmp_path):
    source = repository(tmp_path / "source")
    target = repository(tmp_path / "target")
    for name in ("one.bin", "two.bin"):
        (source / name).write_bytes(name.encode() + b"\x00answer")
    cap_dir = tmp_path / "capture"
    _, manifest = capture.write_workspace_patch_artifacts(source, cap_dir, task={})
    return target, manifest, cap_dir


def test_all_target_paths_checked_before_any_file_apply(tmp_path):
    target, manifest, cap_dir = two_file_capture(tmp_path)
    rows = file_output_changes(manifest, cap_dir)
    with prepare_file_outputs(rows, target) as prepared:
        (target / "two.bin").write_bytes(b"concurrent edit")
        with pytest.raises(ValueError, match="changed before apply"):
            prepared.apply()
    assert not (target / "one.bin").exists()
    assert (target / "two.bin").read_bytes() == b"concurrent edit"


def replaced_file_capture(tmp_path, monkeypatch):
    """A tracked file replaced in the source: the target's copy is the preimage, as a file result."""
    source = repository(tmp_path / "source")
    (source / "data.bin").write_bytes(b"original\x00bytes")
    baseline = commit(source)
    (source / "data.bin").write_bytes(b"new\x00bytes")
    monkeypatch.setattr(capture, "_PATCH_FILE_REFERENCE_BYTES", 8)
    target = tmp_path / "target"
    git(tmp_path, "clone", str(source), str(target))
    _, manifest = capture.write_workspace_patch_artifacts(source, tmp_path / "capture", task={})
    assert manifest["status"] == "ready_with_changes", manifest["errors"]
    return target, file_output_changes(manifest, tmp_path / "capture"), baseline


@pytest.mark.parametrize("raised", [False, True])
def test_unreleased_staging_is_logged_never_raised_over_the_outcome(tmp_path, monkeypatch, caplog, raised):
    target, manifest, cap_dir = two_file_capture(tmp_path)
    rows = file_output_changes(manifest, cap_dir)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))  # own the intentionally retained staging directory

    def busy(_path):
        raise PermissionError(errno.EACCES, "staging busy")

    monkeypatch.setattr(outputs, "force_rmtree", busy)
    refusal = ValueError("refused by the caller")
    outcome = pytest.raises(ValueError, match=str(refusal)) if raised else nullcontext()
    with caplog.at_level(logging.WARNING, logger="ouroboros.workspace_file_outputs"), outcome as caught:
        with prepare_file_outputs(rows, target) as prepared:
            staging = prepared.temporary
            if raised:
                raise refusal
            prepared.apply()
    if raised:
        assert caught.value is refusal
    assert staging.is_dir()
    assert prepared.verify_applied() is not raised
    assert f"File-result staging {staging}" in caplog.text and "PermissionError" in caplog.text
    assert "staging busy" not in caplog.text  # the path and kind only, never what the folder or an error carries


def test_unreleased_postimage_beside_the_recovery_receipt_is_logged_not_raised(tmp_path, monkeypatch, caplog):
    target, rows, baseline = replaced_file_capture(tmp_path, monkeypatch)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    chmod, after = Path.chmod, None

    def refuse_after(self, mode):
        if self == after:
            raise PermissionError(errno.EACCES, "postimage busy")
        return chmod(self, mode)

    with caplog.at_level(logging.WARNING, logger="ouroboros.workspace_file_outputs"), monkeypatch.context() as patch:
        patch.setattr(Path, "chmod", refuse_after)
        with prepare_file_outputs(rows, target, baseline_sha=baseline) as prepared:
            prepared.keep_preimages()
            after = prepared.temporary / "0.after"
    assert after.exists() and prepared.recovery_manifest.is_file()
    assert str(after) in caplog.text and str(prepared.recovery_manifest) in prepared.recovery


def test_locked_local_preimage_takes_the_mode_not_the_source_lock(tmp_path, monkeypatch):
    if not hasattr(os, "chflags") or not hasattr(stat, "UF_IMMUTABLE"):
        pytest.skip("file flags are a BSD property")
    target, rows, baseline = replaced_file_capture(tmp_path, monkeypatch)
    locked = target / "data.bin"
    locked.chmod(0o640)  # the working file's permissions need not equal Git's 0o644
    original_flags = locked.stat().st_flags
    try:
        os.chflags(locked, original_flags | stat.UF_IMMUTABLE)
    except OSError as exc:
        pytest.skip(str(exc))
    try:
        assert locked.stat().st_flags & stat.UF_IMMUTABLE
        with prepare_file_outputs(rows, target, baseline_sha=baseline) as prepared:
            staging, preimage = prepared.temporary, prepared.temporary / "0.before"
            assert preimage.read_bytes() == b"original\x00bytes"
            assert stat.S_IMODE(preimage.stat().st_mode) == 0o640
            assert not preimage.stat().st_flags & stat.UF_IMMUTABLE
        assert locked.stat().st_flags & stat.UF_IMMUTABLE
    finally:
        os.chflags(locked, original_flags)
    assert not staging.exists()
    assert locked.read_bytes() == b"original\x00bytes"


def test_each_target_checked_again_when_an_editor_changes_later_file_during_copy(tmp_path, monkeypatch):
    from ouroboros import artifacts
    target, manifest, cap_dir = two_file_capture(tmp_path)
    rows = file_output_changes(manifest, cap_dir)
    with prepare_file_outputs(rows, target) as prepared:
        original_copy = artifacts.copy_artifact_file
        def copy_with_other_editor(source, destination, **kwargs):
            if Path(destination) == target / "one.bin":
                (target / "two.bin").write_bytes(b"concurrent edit during first copy")
            return original_copy(source, destination, **kwargs)
        monkeypatch.setattr(artifacts, "copy_artifact_file", copy_with_other_editor)
        with pytest.raises(ValueError, match="changed during apply: two.bin"):
            prepared.apply()
        assert prepared.applied == [0] and prepared.write_confirmed is True
        assert (target / "one.bin").read_bytes() == b"one.bin\x00answer"
        assert (target / "two.bin").read_bytes() == b"concurrent edit during first copy"
        prepared.rollback()
    assert not (target / "one.bin").exists()
    assert (target / "two.bin").read_bytes() == b"concurrent edit during first copy"


def test_malformed_side_returns_explicit_value_error(tmp_path):
    target, manifest, cap_dir = two_file_capture(tmp_path)
    manifest["file_output_changes"][0]["before"] = "unobserved"
    with pytest.raises(ValueError, match="no complete identity"):
        file_output_changes(manifest, cap_dir)


def test_corrupt_second_member_never_applies_first_file(tmp_path):
    import zipfile
    from ouroboros.artifacts import stream_artifact_file
    target, manifest, cap_dir = two_file_capture(tmp_path)
    archive = next(row for row in manifest["file_outputs"] if row["kind"] == "workspace_file_outputs")
    with zipfile.ZipFile(cap_dir / archive["name"], "w") as zipped:
        zipped.writestr("one.bin", b"one.bin\x00answer")
        zipped.writestr("two.bin", b"wrong bytes")
    archive.update(stream_artifact_file(cap_dir / archive["name"]))
    rows = file_output_changes(manifest, cap_dir)
    with pytest.raises(OSError, match="verification"):
        with prepare_file_outputs(rows, target):
            pytest.fail("corrupt source must not reach apply")
    assert not (target / "one.bin").exists()
    assert not (target / "two.bin").exists()


def test_rollback_preserves_concurrent_post_apply_edits(tmp_path):
    target, manifest, cap_dir = two_file_capture(tmp_path)
    with prepare_file_outputs(file_output_changes(manifest, cap_dir), target) as prepared:
        prepared.apply()
        (target / "one.bin").write_bytes(b"owner newer version")
        with pytest.raises(ValueError, match="preserved concurrent changes"):
            prepared.rollback()
    assert (target / "one.bin").read_bytes() == b"owner newer version"
    assert not (target / "two.bin").exists()


def test_target_parent_escape_and_incomplete_old_capture_fail_explicitly(tmp_path):
    target, manifest, cap_dir = two_file_capture(tmp_path)
    rows = file_output_changes(manifest, cap_dir)
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (target / "nested").symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(str(exc))
    rows[0]["path"] = "nested/one.bin"
    with pytest.raises(ValueError, match="escapes target"):
        with prepare_file_outputs(rows, target):
            pytest.fail("escaped path")
    del manifest["file_output_changes"]
    with pytest.raises(ValueError, match="baseline unavailable"):
        file_output_changes(manifest, cap_dir)


def test_full_large_payload_is_streamed_through_capture_prepare_and_apply(tmp_path, monkeypatch):
    from ouroboros.artifacts import stream_artifact_file
    source = repository(tmp_path / "source")
    target = repository(tmp_path / "target")
    original_read = Path.read_bytes
    def no_large_read(path):
        assert path.stat().st_size <= 50 * 1024 * 1024, "large file read into one bytes object"
        return original_read(path)
    monkeypatch.setattr(Path, "read_bytes", no_large_read)
    with (source / "large.bin").open("wb") as handle:
        for _ in range(52):
            handle.write(b"\x00payload" * (1024 * 128))
    expected = stream_artifact_file(source / "large.bin")
    cap_dir = tmp_path / "capture"
    _, manifest = capture.write_workspace_patch_artifacts(source, cap_dir, task={})
    assert manifest["status"] == "ready_with_changes", manifest["errors"]
    with prepare_file_outputs(file_output_changes(manifest, cap_dir), target) as prepared:
        prepared.apply()
        assert stream_artifact_file(target / "large.bin") == expected


def test_text_patch_and_file_result_deliver_together_with_explicit_git_staging(tmp_path):
    source = repository(tmp_path / "source")
    (source / "code.txt").write_text("old code\n")
    baseline = commit(source)
    target = tmp_path / "target"
    git(tmp_path, "clone", str(source), str(target))
    (source / "code.txt").write_text("new code\n")
    (source / "answer.bin").write_bytes(b"complete\x00answer")
    cap_dir = tmp_path / "capture"
    _, manifest = capture.write_workspace_patch_artifacts(source, cap_dir, task={})
    assert manifest["status"] == "ready_with_changes" and manifest["patch_size"] > 0
    with prepare_file_outputs(file_output_changes(manifest, cap_dir), target, baseline_sha=baseline) as prepared:
        git(target, "apply", "--index", str(cap_dir / "workspace.patch"))
        prepared.apply()
        git(target, "add", "--", *prepared.paths)
    assert (target / "code.txt").read_text() == "new code\n"
    assert git(target, "show", ":answer.bin") == b"complete\x00answer"
    assert not git(target, "diff", "--name-only")
    assert set(git(target, "diff", "--cached", "--name-only").decode().splitlines()) == {"answer.bin", "code.txt"}


@pytest.mark.skipif(os.name == "nt", reason="literal backslash is a POSIX filename")
@pytest.mark.parametrize("route", ["binary", "size", "attribute", "copied", "received", "tracked", "deleted", "symlink"])
def test_backslash_file_route_keeps_exact_unapplied_postimage(tmp_path, monkeypatch, route):
    from ouroboros.workspace_file_outputs import _side, unapplied_file_artifacts
    from ouroboros.workspace_patch_rules import declared_capture_paths, unapplied_file_rows

    root = repository(tmp_path / "source")
    relative, task = r"a\b", {}
    source = root / relative
    (root / "code.txt").write_text("old\n")
    if route in {"received", "tracked", "deleted", "symlink"}:
        source.write_bytes(b"tracked file old contents")
    if route == "attribute":
        (root / ".gitattributes").write_text("*b -diff\n")
    commit(root)
    if route == "copied":
        source.write_bytes(b"copied input")
        task = {"metadata": {"file_baseline": {relative: _side(source)}}}
    if route == "received":
        task = {"received_file_outputs": {relative: "received"}}
    if route in {"tracked", "deleted", "symlink"}:
        monkeypatch.setattr(capture, "_PATCH_FILE_REFERENCE_BYTES", 12)
    if route == "size":
        monkeypatch.setattr(capture, "_PATCH_MAX_UNTRACKED_FILE_BYTES", 20)
    if route in {"deleted", "symlink"}:
        source.unlink()
        if route == "symlink":
            source.symlink_to("a/b")
    else:
        content = b"binary\x00postimage" if route == "binary" else b"literal postimage\n" * 3
        source.write_bytes(content)
    (root / "a").mkdir()
    (root / "a/b").write_bytes(b"portable\x00file")
    (root / "code.txt").write_text("new\n")
    cap_dir = tmp_path / "capture"
    artifacts, manifest = capture.write_workspace_patch_artifacts(root, cap_dir, task=task)
    assert manifest["status"] == "ready_with_changes" and not manifest["errors"], manifest
    assert manifest["patch_size"] and b"new" in (cap_dir / "workspace.patch").read_bytes()
    assert [row["path"] for row in file_output_changes(manifest, cap_dir)] == ["a/b"]
    assert declared_capture_paths(manifest) == ["a/b", "code.txt"]
    [excluded] = unapplied_file_rows(manifest)
    assert excluded["path"] == relative and "backslash" in excluded["reason"]
    carrier = "tracked_excluded" if route in {"received", "tracked", "deleted", "symlink"} else "untracked_excluded"
    assert excluded in manifest[carrier]
    side = excluded["unapplied_postimage"]
    if route == "deleted":
        assert side is None and not list(unapplied_file_artifacts(manifest))
    elif route == "symlink":
        assert side["kind"] == "symlink" and side["link_target"] == "a/b"
        assert not list(unapplied_file_artifacts(manifest))
    else:
        [held] = [row for row in artifacts if row["kind"] == "workspace_unapplied_file"]
        assert held["name"] == side["name"] and "\\" not in held["name"]
        assert held["sha256"] == sha256(content).hexdigest()
        assert Path(held["path"]).read_bytes() == content


@pytest.mark.parametrize("relative", [r"a\b", "port:file", "device/NUL.txt", "trailing.", "trailing "])
def test_windows_file_output_addresses_refuse_ambiguous_native_spelling(tmp_path, monkeypatch, relative):
    from ouroboros import confined_files, platform_layer
    from ouroboros.workspace_file_outputs import _path

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(confined_files, "IS_WINDOWS", True)
    assert _path(tmp_path, "a/b") == tmp_path / "a/b"
    with pytest.raises(ValueError, match="invalid file-result path"):
        _path(tmp_path, relative)


@pytest.mark.skipif(os.name == "nt", reason="literal backslash is a POSIX filename")
def test_backslash_recovery_io_failure_keeps_capture_failed(tmp_path, monkeypatch):
    import ouroboros.artifacts as artifacts

    root, cap_dir = repository(tmp_path / "source"), tmp_path / "capture"
    (root / r"a\b").write_bytes(b"not\x00portable")
    (root / "regular.txt").write_text("still not a complete capture\n")

    def no_copy(*args, **kwargs):
        raise OSError("cannot save recovery bytes")

    monkeypatch.setattr(artifacts, "copy_artifact_file", no_copy)
    _, manifest = capture.write_workspace_patch_artifacts(root, cap_dir, task={})
    assert manifest["status"] == "failed"
    assert manifest["errors"][0]["type"] == "file_capture_failed"
    assert "cannot save recovery bytes" in manifest["errors"][0]["message"]
    assert not (cap_dir / "workspace.patch").exists()
    assert (root / r"a\b").read_bytes() == b"not\x00portable"


def publish_child_patch(tmp_path, monkeypatch, shape="mixed", *, text_change=None, producer_layout=None, additional=None):
    """Publish the child through ordinary host finalization, registering its exact files."""
    from ouroboros.task_results import load_task_result
    from ouroboros.tools.registry import ToolContext

    drive = tmp_path / "data"
    drive.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(drive))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    target = repository(tmp_path / "target")
    if text_change is not None:
        (target / "answer.txt").write_bytes(text_change[0])
        commit(target)
    child = tmp_path / "child"
    git(tmp_path, "clone", "-q", str(target), str(child))
    task = {"parent_task_id": "parent", "workspace_root": str(child), "workspace_mode": "self_worktree",
            "task_constraint": {"mode": "acting_subagent", "surface": "self_worktree", "write_root": str(child),
                                "base_sha": git(child, "rev-parse", "HEAD").decode().strip()}}
    contents = {}
    if shape != "binary":
        contents["answer.txt"] = text_change[1] if text_change is not None else b"child text\n"
    if shape != "text":
        contents["archive.bin"] = b"\x00child archive"
    for name, data in contents.items():
        (child / name).write_bytes(data)
    for name, data in (additional or {}).items():
        path = child / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    producer = drive
    if producer_layout:
        from ouroboros.task_results import write_task_result

        producer = drive / producer_layout
        producer.mkdir(parents=True)
        task.update(task_attempt=1, started_at="2026-01-01T00:00:01Z")
        write_task_result(drive, "child", "running", **task, child_drive_root=str(producer), artifact_status="pending")
    publish_capture(producer, {"id": "child", **task})
    artifacts = load_task_result(producer, "child")["artifacts"]
    ctx = ToolContext(repo_dir=target, drive_root=drive, task_id="parent")
    return ctx, target, contents, {row["kind"]: row for row in artifacts}


@pytest.mark.skipif(os.name == "nt", reason="literal backslash is a POSIX filename")
@pytest.mark.parametrize("decision", ["apply", "reject", "corrupt"])
def test_backslash_recovery_published_through_disposition_and_drive_retirement(tmp_path, monkeypatch, decision):
    import shutil

    from ouroboros import cli
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch
    from tests._task_file_http import task_file_client, use_cli_http
    from tests._workspace_git import retire_published_capture

    layout = "state/headless_tasks/child/data"
    literal, portable = b"literal\x00", b"portable\x00"
    ctx, target, _, records = publish_child_patch(tmp_path, monkeypatch, "text", producer_layout=layout,
                                                  additional={r"a\b": literal, "a/b": portable})
    recovery = records["workspace_unapplied_file"]["name"]
    write_task_result(ctx.drive_root, "parent", "completed")
    retire_published_capture(ctx.drive_root, ctx.drive_root / layout, "child")
    store = task_artifact_dir_path(ctx.drive_root, "child")
    if decision == "corrupt":
        (store / recovery).write_bytes(portable)
        text = _integrate_subagent_patch(ctx, task_id="child", decision="apply")
        assert "INTEGRATE_CAPTURE_FAILED" in text, text
        assert not git(target, "status", "--porcelain")
        return
    text = _integrate_subagent_patch(ctx, task_id="child", decision=decision, reason="fixture disposition")
    assert recovery in text and "left out of apply" in text, text
    assert not (target / r"a\b").exists()
    if decision == "apply":
        assert "✅ Integrated" in text and git(target, "show", ":a/b") == portable
        assert git(target, "show", ":answer.txt") == b"child text\n"
    else:
        assert "Rejected subagent patch" in text
        assert not git(target, "status", "--porcelain")
    shutil.rmtree(tmp_path / "child")  # neither the execution checkout nor its artifact drive remains
    with task_file_client(ctx.drive_root) as http:
        reader, _ = use_cli_http(monkeypatch, http)
        result = reader.request("GET", "/api/tasks/child")
        assert b"child text" in cli._patch_bytes_from_result(reader, "child", result, strict=True)
        assert reader.get_bytes(f"/api/tasks/child/artifacts/{recovery}") == literal


@pytest.mark.skipif(os.name == "nt", reason="literal backslash is a POSIX filename")
@pytest.mark.parametrize("case", [
    "exact", "disjoint", "alias", "distinct", "hardlink", "unverifiable", "regular_parent",
    "restored_alias", "ambiguous_disjoint", "ambiguous_overlap", "legacy_restored_alias", "legacy_ambiguous_disjoint",
])
def test_native_saved_recovery_path_cannot_also_be_applied(tmp_path, monkeypatch, case):
    import json

    from ouroboros import headless
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.delegate_custody_current import marks
    from ouroboros.task_results import write_task_result
    from ouroboros.task_status import load_effective_task_result
    from ouroboros.tools.join_ledger import _current_child_result_disposition
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch
    from tests._task_file_http import task_file_client, use_cli_http
    from tests._workspace_git import (
        RECOVERY_BYTES, RECOVERY_LITERAL, RECOVERY_READER_REFUSALS, prepare_recovery_reader_target,
        recovery_reader_target, recovery_target_state, restore_recovery_at_git_lock, saved_recovery_capture,
    )

    legacy = case.startswith("legacy_")
    case = case.removeprefix("legacy_")
    code_only = case == "ambiguous_disjoint"
    drive = tmp_path / "data"
    drive.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(drive))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    target, indexed = recovery_reader_target(tmp_path / "target", case)
    source = tmp_path / "child"
    git(tmp_path, "clone", "-q", str(target), str(source))
    base = git(source, "rev-parse", "HEAD").decode().strip()
    binding = None if legacy else {
        "source_root": str(target), "baseline_sha": base, "target_head": base, "source_index_clean": True,
    }
    task = {
        "id": "child", "parent_task_id": "parent", "root_task_id": "parent",
        "delegation_role": "subagent", "workspace_root": str(source),
        "workspace_mode": "self_worktree", **({"metadata": {"workspace_copy": binding}} if binding else {}),
        "task_constraint": {"mode": "acting_subagent", "surface": "self_worktree",
                            "write_root": str(source), "base_sha": base},
    }
    write_task_result(drive, "parent", "running")
    with monkeypatch.context() as old_writer:
        old_writer.setattr(headless, "write_workspace_patch_artifacts",
                           lambda root, folder, **_: saved_recovery_capture(
                               root, folder, overlap=not code_only and case not in {"disjoint", "unverifiable", "regular_parent"},
                               workspace_copy=binding, indexed=indexed, regular_parent=case == "regular_parent",
                               code_only=code_only))
        folder, manifest = publish_capture(drive, task)
    if case == "regular_parent":
        assert manifest["untracked_excluded"][0]["path"] == r"out/a\b"
    recovery = manifest["untracked_excluded"][0]["unapplied_postimage"]["name"]
    prepare_recovery_reader_target(target, indexed, case, monkeypatch)
    refusal = RECOVERY_READER_REFUSALS.get(case)
    git(target, "apply", "--check", "--index", str(folder / "workspace.patch"))
    before = recovery_target_state(target)
    ctx = ToolContext(repo_dir=target, drive_root=drive, task_id="parent")
    verdict = task_artifact_dir_path(drive, "parent") / "subagent_patch_verdict_child.json"
    if case == "restored_alias":
        parked = restore_recovery_at_git_lock(target, indexed, monkeypatch)
    text = _integrate_subagent_patch(ctx, task_id="child")
    if case == "restored_alias":
        assert not parked.exists(), "the preimage was restored at the real target Git lock"
    if refusal:
        assert refusal in text and "workspace.patch" in text and "workspace_patch.json" in text, text
        assert ("injected target directory listing failure" if case == "unverifiable" else repr(indexed)) in text
        assert recovery_target_state(target) == before
        assert not verdict.exists() and not marks(drive, "parent").get("patch_verdicts")
        assert not _current_child_result_disposition(load_effective_task_result(drive, "child"))
        rejected = _integrate_subagent_patch(ctx, task_id="child", decision="reject")
        assert "Rejected subagent patch" in rejected and recovery in rejected, rejected
        assert recovery_target_state(target) == before
        assert json.loads(verdict.read_bytes())["outcome"] == "rejected"
    else:
        assert "✅ Integrated" in text and recovery in text, text
        assert json.loads(verdict.read_bytes())["outcome"] == "applied"
        assert git(target, "show", ":code.txt") == (target / "code.txt").read_bytes() == b"after\n"
        if code_only:
            assert git(target, "diff", "--cached", "--name-only", "-z") == b"code.txt\0"
            assert git(target, "show", f":{indexed}") == before[0][indexed]
            assert (target / "backup.bin").samefile(target / indexed)
        else:
            assert git(target, "show", ":same/path") == (target / "same/path").read_bytes() == b"portable\n"
        if not code_only and indexed == RECOVERY_LITERAL:
            assert git(target, "show", f":{RECOVERY_LITERAL}") == before[0][RECOVERY_LITERAL]
        elif not code_only:
            assert not (target / indexed).exists()
            assert indexed.encode() not in git(target, "ls-files", "-z").split(b"\0")
        assert (target / RECOVERY_LITERAL).read_bytes() == before[0][RECOVERY_LITERAL]
        if case == "regular_parent":
            assert git(target, "show", ":out") == (target / "out").read_bytes() == before[0]["out"] == b"owner file\n"

    assert _current_child_result_disposition(load_effective_task_result(drive, "child")) == (
        "irrelevant" if refusal else "integrated"
    )
    with task_file_client(drive) as http:
        reader, _ = use_cli_http(monkeypatch, http)
        assert reader.get_bytes(f"/api/tasks/child/artifacts/{recovery}") == RECOVERY_BYTES


@pytest.mark.skipif(os.name == "nt", reason="exercises POSIX confined descent")
def test_recovery_overlap_does_not_descend_through_a_symlink(tmp_path):
    from ouroboros.workspace_patch_rules import recovery_overlaps

    root, sibling = tmp_path / "target", tmp_path / "sibling"
    root.mkdir()
    sibling.mkdir()
    (root / "kept").write_bytes(b"target")
    (sibling / "kept").write_bytes(b"sibling")
    (root / "linked").symlink_to(sibling, target_is_directory=True)
    with pytest.raises(OSError):
        recovery_overlaps(root, ["kept"], ["linked/kept"])
    (root / "linked-file").symlink_to(sibling / "kept")
    with pytest.raises(OSError):
        recovery_overlaps(root, ["kept"], ["linked-file/kept"])


@pytest.mark.skipif(os.name == "nt", reason="exercises POSIX confined descent")
def test_recovery_overlap_leaves_file_to_directory_change_to_git(tmp_path):
    from ouroboros.workspace_patch_rules import recovery_overlaps

    (tmp_path / "x").write_bytes(b"tracked preimage\n")
    assert recovery_overlaps(tmp_path, ["kept"], ["x", "x/y"]) == set()


@pytest.mark.skipif(os.name == "nt", reason="literal backslash is a POSIX filename")
def test_recovery_overlap_does_not_guess_an_alias_for_absent_names(tmp_path):
    from ouroboros.tools.patch_staging import index_entries
    from ouroboros.workspace_patch_rules import recovery_overlaps
    from tests._workspace_git import seeded_repository

    root = seeded_repository(tmp_path / "target", {"code.txt": b"before\n"})
    recovery, candidate = r"same\path", r"Same\path"
    for name in (recovery, candidate):
        with pytest.raises(FileNotFoundError):
            (root / name).lstat()
    assert index_entries(root, [recovery, candidate]) == {}
    before = (root / ".git" / "index").read_bytes()
    assert recovery_overlaps(root, [recovery], [candidate]) == set()
    assert (root / ".git" / "index").read_bytes() == before


@pytest.mark.parametrize("parent_state", ["running", "missing", "unreadable"])
def test_captured_patch_does_not_release_drive_until_its_real_parent_ends(tmp_path, monkeypatch, parent_state):
    from ouroboros.task_custody import settle_child_drive
    from ouroboros.task_results import write_task_result
    from tests._store_shared import unreadable_result
    from tests._workspace_git import retire_published_capture

    layout = "state/headless_tasks/child/data"
    ctx, _, _, _ = publish_child_patch(tmp_path, monkeypatch, "text", producer_layout=layout)
    child = ctx.drive_root / layout
    unique = child / "still-used"
    unique.write_bytes(b"work not part of the patch")
    if parent_state != "missing":
        write_task_result(ctx.drive_root, "parent", "running" if parent_state == "running" else "completed")
    with monkeypatch.context() as patch:
        if parent_state == "unreadable":
            unreadable_result(patch, "parent", root=ctx.drive_root)
        hold = "related_work_active" if parent_state == "running" else "related_work_unreadable"
        retire_published_capture(ctx.drive_root, child, "child", expected_hold=hold)
        assert unique.read_bytes() == b"work not part of the patch"
    write_task_result(ctx.drive_root, "parent", "completed")
    assert settle_child_drive(ctx.drive_root, "child", child, live=lambda _: False)["status"] == "removed"


@pytest.mark.parametrize("shape", ["text", "binary", "mixed"])
@pytest.mark.parametrize("decision", ["reject", "apply"])
def test_published_patch_decisions_count_text_and_file_results(tmp_path, monkeypatch, shape, decision):
    import json
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.tools.subagent_integration import _compare_subagent_patches, _integrate_subagent_patch

    ctx, target, contents, records = publish_child_patch(tmp_path, monkeypatch, shape)
    drive = ctx.drive_root
    assert ("workspace_patch" in records) == ("answer.txt" in contents)
    compared = _compare_subagent_patches(ctx, ["child"])
    assert "patch status: ready_with_changes" in compared
    assert ("1 separate file result(s) retained" in compared) == ("archive.bin" in contents)
    assert "EXCLUDED" not in compared and git(target, "status", "--porcelain") == b""
    if shape == "binary" and decision == "reject":
        from ouroboros import cli
        from tests._task_file_http import task_file_client, use_cli_http

        with task_file_client(drive) as http:
            reader, _ = use_cli_http(monkeypatch, http)
            row = reader.request("GET", "/api/tasks/child")
            with pytest.raises(cli.PatchCLIError, match="complete files.*workspace_patch.json"):
                cli._patch_bytes_from_result(reader, "child", row, strict=True)

    out = _integrate_subagent_patch(ctx, task_id="child", decision=decision, reason="selected after comparison")
    verdict = json.loads((task_artifact_dir_path(drive, "parent") / "subagent_patch_verdict_child.json").read_text())
    assert verdict["files"] == sorted(contents)
    assert "EXCLUDED" not in out
    if decision == "reject":
        assert f"{len(contents)} intended path(s), none applied or staged" in out
        assert (verdict["outcome"], verdict["applied"]) == ("rejected", False)
        assert git(target, "status", "--porcelain") == b""
    else:
        assert f"{len(contents)} file(s), staged" in out
        assert ("1 separate file result(s) delivered and staged" in out) == ("archive.bin" in contents)
        assert (verdict["outcome"], verdict["applied"]) == ("applied", True)
        for name, data in contents.items():
            assert git(target, "show", f":{name}") == (target / name).read_bytes() == data


@pytest.mark.parametrize("layout, stage", [
    ("state/headless_tasks/child/data", "before-copyback"), ("task_drives/child", "partial-copyback"),
    ("task_drives/child", "canonical-references"),
])
def test_split_capture_reads_the_published_files_before_copyback(tmp_path, monkeypatch, layout, stage):
    from ouroboros import cli
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.tools.subagent_integration import _compare_subagent_patches, _integrate_subagent_patch
    from tests._task_file_http import task_file_client, use_cli_http

    ctx, target, contents, records = publish_child_patch(tmp_path, monkeypatch, producer_layout=layout)
    canonical = task_artifact_dir_path(ctx.drive_root, "child")
    producer = ctx.drive_root / layout
    requested = "child"
    if stage == "canonical-references":
        row = load_task_result(producer, "child")
        fields = {key: row[key] for key in ("artifacts", "artifact_status", "artifact_bundle", "artifact_finalized_at")}
        write_task_result(ctx.drive_root, "child", "completed", **fields)
        requested = "previous"
        write_task_result(ctx.drive_root, requested, "failed", parent_task_id="parent", superseded_by="child")
    if stage == "partial-copyback":
        previous = Path(records["workspace_patch"]["path"]).read_bytes()
        contents["answer.txt"] = b"later child text\n"
        row = load_task_result(producer, "child")
        (Path(row["workspace_root"]) / "answer.txt").write_bytes(contents["answer.txt"])
        write_task_result(producer, "child", "completed", artifact_status="finalizing")
        publish_capture(producer, {"id": "child"})
        records = {item["kind"]: item for item in load_task_result(producer, "child")["artifacts"]}
        assert records["workspace_patch_manifest"]["relpath"].startswith("captures/")
        assert Path(records["workspace_patch"]["path"]).read_bytes() != previous
        for kind in ("workspace_patch_manifest", "workspace_file_outputs"):
            destination = canonical / records[kind]["relpath"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            Path(records[kind]["path"]).replace(destination)
    expected = Path(records["workspace_patch"]["path"]).read_bytes()
    with task_file_client(ctx.drive_root) as http:
        reader, _ = use_cli_http(monkeypatch, http)
        public = reader.request("GET", f"/api/tasks/{requested}")
        assert public["status"] == "completed" and public["task_id"] == "child"
        assert public["workspace_capture"]["status"] == public["artifact_status"] == "ready_with_changes"
        assert cli._patch_bytes_from_result(reader, requested, public, strict=True) == expected
    assert "+" + contents["answer.txt"].decode().strip() in _compare_subagent_patches(ctx, [requested])
    out = _integrate_subagent_patch(ctx, task_id=requested)
    assert "✅ Integrated" in out, out
    for name, data in contents.items():
        assert git(target, "show", f":{name}") == data
    assert not (canonical / records["workspace_patch"].get("relpath", "workspace.patch")).exists()
    assert load_task_result(ctx.drive_root, "child")["artifact_status"] == (
        "ready_with_changes" if stage == "canonical-references" else "pending")


@pytest.mark.parametrize("case", ["attempt", "start", "other_layout", "reopened", "finalizing", "native_pending", "readonly"])
def test_split_capture_rejects_a_replica_outside_the_current_publication(tmp_path, monkeypatch, case):
    from ouroboros import cli
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.subagent_integration import _compare_subagent_patches, _integrate_subagent_patch
    from tests._task_file_http import task_file_client, use_cli_http

    layout = "retained-copy" if case == "other_layout" else "task_drives/child"
    ctx, target, _, records = publish_child_patch(tmp_path, monkeypatch, producer_layout=layout)
    changes = {
        "attempt": {"task_attempt": 2}, "start": {"started_at": "2026-01-01T01:00:00Z"},
        "other_layout": {}, "finalizing": {"artifact_status": "finalizing"},
        "native_pending": {"native_capture_pending": {"run": {"effect": "unknown"}}},
        "readonly": {"delegation_role": "subagent", "task_constraint": {"mode": "local_readonly_subagent"}},
        "reopened": {"artifacts": [{**records["workspace_patch_manifest"], "kind": "workspace_capture_history"}]},
    }
    write_task_result(ctx.drive_root, "child", "running", **changes[case])
    with task_file_client(ctx.drive_root) as http:
        reader, _ = use_cli_http(monkeypatch, http)
        public = reader.request("GET", "/api/tasks/child")
        assert public["workspace_capture"]["status"] in {"pending", "finalizing"}
        with pytest.raises(cli.PatchCLIError):
            cli._patch_bytes_from_result(reader, "child", public, strict=True)
    assert "+child text" not in _compare_subagent_patches(ctx, ["child"])
    assert "✅" not in _integrate_subagent_patch(ctx, task_id="child")
    assert git(target, "status", "--porcelain") == b""


def test_legacy_file_results_under_ignore_rules_land_beside_the_text_patch(tmp_path, monkeypatch):
    """#2446 on the copy-less legacy integration: the text patch applies with --3way --index and a file result
    the target already tracks under an ignored folder stages; a new file its ignore rules exclude, from the
    text patch or a file result alike, is delivered, kept out of the index and named in the same receipt."""
    import json
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch

    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    target = repository(tmp_path / "target")
    (target / ".gitignore").write_bytes(b".build/\ndist/\n")
    (target / "code.txt").write_bytes(b"old\n")
    (target / ".build").mkdir()
    (target / ".build" / "pinned.bin").write_bytes(b"pinned\x00baseline")
    git(target, "add", "-f", "--", ".build/pinned.bin")
    base = commit(target)
    child = tmp_path / "child"
    git(tmp_path, "clone", "-q", str(target), str(child))
    (child / "code.txt").write_bytes(b"new\n")
    (child / ".build" / "pinned.bin").write_bytes(b"pinned\x00by the child")
    (child / "dist").mkdir()
    (child / "dist" / "new.bin").write_bytes(b"new\x00file result")
    (child / "dist" / "notes.txt").write_bytes(b"n\n")  # small text: it rides the text patch
    git(child, "add", "-f", "--", "dist/new.bin", "dist/notes.txt")
    monkeypatch.setattr(capture, "_PATCH_FILE_REFERENCE_BYTES", 8)
    artifacts = task_artifact_dir_path(data, "child", create=True)
    _, manifest = capture.write_workspace_patch_artifacts(
        child, artifacts, task={"metadata": {"workspace_preflight": {"git": {"head": base}}}})
    assert manifest["status"] == "ready_with_changes" and manifest["patch_size"] > 0, manifest
    assert {row["path"] for row in file_output_changes(manifest, artifacts)} == {".build/pinned.bin", "dist/new.bin"}
    write_task_result(data, "child", "completed", parent_task_id="parent",
                      task_constraint={"mode": "acting_subagent", "surface": "self_worktree"})
    out = _integrate_subagent_patch(ToolContext(repo_dir=target, drive_root=data, task_id="parent"), task_id="child")
    assert "✅ Integrated" in out and "4 file(s), 2 staged)" in out, out
    assert "Delivered, not indexed" in out and "dist/new.bin, dist/notes.txt" in out, out
    assert "dist/new.bin (captured as file-reference artifact) [unstaged]" in out and "EXCLUDED" not in out
    assert "Changes are staged" not in out and "the files named above are not staged at all" in out, out
    assert git(target, "show", ":code.txt") == b"new\n"
    assert git(target, "show", ":.build/pinned.bin") == b"pinned\x00by the child"
    assert (target / "dist" / "new.bin").read_bytes() == b"new\x00file result"
    assert (target / "dist" / "notes.txt").read_text() == "n\n"
    assert git(target, "ls-files", "--", "dist") == b""
    verdict = json.loads((task_artifact_dir_path(data, "parent") / "subagent_patch_verdict_child.json").read_text())
    assert (verdict["outcome"], verdict["unindexed"]) == ("applied", ["dist/new.bin", "dist/notes.txt"])


@pytest.mark.parametrize("failing", ["new_file_add", "flag_remark"])
def test_a_failed_legacy_staging_undoes_text_patch_file_results_and_index(tmp_path, monkeypatch, failing):
    """A real index failure while the copy-less legacy integration stages (another Git process holds
    index.lock), first at a new file's add, then at the last step that marks a staged entry assume-unchanged
    again: the text patch, the file results and every touched index entry and flag go back, the parent's own
    unrelated staged and unstaged work stays as it was, and the same captured result then lands."""
    import json
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import patch_staging as staging
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch

    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    target = repository(tmp_path / "target")
    (target / ".gitignore").write_bytes(b"dist/\n")
    for name, body in (("code.txt", b"old\n"), ("flag.txt", b"flag\n"), ("other.txt", b"base\n")):  # LF on every OS
        (target / name).write_bytes(body)
    (target / "pinned.bin").write_bytes(b"pinned\x00baseline")
    base = commit(target)
    child = tmp_path / "child"
    git(tmp_path, "clone", "-q", str(target), str(child))
    (target / "other.txt").write_bytes(b"base\nparent staged\n")  # the parent's own work, untouched by the child
    git(target, "add", "--", "other.txt")
    (target / "other.txt").write_bytes(b"base\nparent staged\nparent unstaged\n")
    git(target, "update-index", "--assume-unchanged", "--", "flag.txt")
    (child / "code.txt").write_bytes(b"new\n")
    (child / "flag.txt").write_bytes(b"flag2\n")
    # Git already staged the text patch. This exact-file result still needs a real add.
    (child / "fresh.bin").write_bytes(b"fresh\x00file result")
    (child / "pinned.bin").write_bytes(b"pinned\x00by the child")
    (child / "dist").mkdir()
    (child / "dist" / "notes.txt").write_bytes(b"n\n")
    (child / "dist" / "new.bin").write_bytes(b"new\x00file result")
    git(child, "add", "-f", "--", "dist/new.bin", "dist/notes.txt")
    monkeypatch.setattr(capture, "_PATCH_FILE_REFERENCE_BYTES", 8)
    artifacts = task_artifact_dir_path(data, "child", create=True)
    _, manifest = capture.write_workspace_patch_artifacts(
        child, artifacts, task={"metadata": {"workspace_preflight": {"git": {"head": base}}}})
    assert manifest["status"] == "ready_with_changes" and manifest["patch_size"] > 0, manifest
    assert {row["path"] for row in file_output_changes(manifest, artifacts)} == {"pinned.bin", "dist/new.bin", "fresh.bin"}
    write_task_result(data, "child", "completed", parent_task_id="parent",
                      task_constraint={"mode": "acting_subagent", "surface": "self_worktree"})

    def state():
        files = {name: (target / name).read_bytes() if (target / name).exists() else None
                 for name in ("code.txt", "flag.txt", "other.txt", "pinned.bin", "fresh.bin",
                              "dist/notes.txt", "dist/new.bin")}
        return (git(target, "ls-files", "--stage", "-v", "-z"), git(target, "diff", "--cached", "--binary"),
                git(target, "diff-files", "--name-only", "-z"), files)

    before, real, calls, refused_calls = state(), staging._git_paths, [], []

    def locked(root, args, paths, prefix=b""):
        calls.append(args)
        step = (args[1:2] == ["add"] and paths == ["fresh.bin"] if failing == "new_file_add"
                else "--assume-unchanged" in args and paths == ["flag.txt"]
                and sum("--assume-unchanged" in seen for seen in calls) == 1)
        if step:
            lock = Path(root) / ".git" / "index.lock"
            lock.write_bytes(b"")
            try:
                refused = real(root, args, paths, prefix)
                assert refused.returncode and b"index.lock" in refused.stderr
                refused_calls.append(list(paths))
                return refused
            finally:
                lock.unlink()
        return real(root, args, paths, prefix)

    ctx = ToolContext(repo_dir=target, drive_root=data, task_id="parent")
    monkeypatch.setattr(staging, "_git_paths", locked)
    out = _integrate_subagent_patch(ctx, task_id="child")
    assert "INTEGRATE_CONFLICT" in out and "index.lock" in out and "nothing is half-applied" in out, out
    assert "separate file result(s) rolled back" in out and "EXCLUDED" not in out
    assert refused_calls == [["fresh.bin" if failing == "new_file_add" else "flag.txt"]]
    assert state() == before
    verdict = json.loads((task_artifact_dir_path(data, "parent") / "subagent_patch_verdict_child.json").read_text())
    assert (verdict["outcome"], verdict["applied"]) == ("conflict", False)
    monkeypatch.setattr(staging, "_git_paths", real)  # the lock is gone: the same captured result now lands
    out = _integrate_subagent_patch(ctx, task_id="child")
    assert "✅ Integrated" in out and "6 file(s), 4 staged)" in out, out
    assert git(target, "show", ":code.txt") == b"new\n" and git(target, "show", ":fresh.bin") == b"fresh\x00file result"
    assert git(target, "show", ":flag.txt") == b"flag2\n" and git(target, "ls-files", "-v", "--", "flag.txt")[:1] == b"h"
    assert git(target, "show", ":pinned.bin") == b"pinned\x00by the child"
    assert git(target, "ls-files", "--", "dist") == b"" and (target / "dist" / "new.bin").exists()
    assert git(target, "show", ":other.txt") == b"base\nparent staged\n"
    assert (target / "other.txt").read_text() == "base\nparent staged\nparent unstaged\n"


def use_finished_cli_task(monkeypatch, reader):
    """Use the published child for submission. Detail and artifact requests still go through the gateway."""
    from ouroboros import cli

    request = reader.request

    def submitted(method, path, *args, **kwargs):
        if (method, path) == ("POST", "/api/tasks"):
            return {"task_id": "child"}
        return request(method, path, *args, **kwargs)

    monkeypatch.setattr(reader, "request", submitted)
    monkeypatch.setattr(cli, "_client", lambda *a, **kw: reader)
    monkeypatch.setattr(cli, "_await_cost_finality", lambda client, tid, result: result)


def test_cli_gives_a_non_utf8_patch_as_its_own_bytes_on_stdout_and_in_a_file(tmp_path, monkeypatch, capsysbinary):
    from ouroboros import cli
    from tests._task_file_http import task_file_client, use_cli_http

    ctx, _, _, records = publish_child_patch(tmp_path, monkeypatch, "text",
                                            text_change=(b"menu\n", b"caf\xe9\n"))
    record = records["workspace_patch"]
    captured = Path(record["path"]).read_bytes()
    assert b"+caf\xe9\n" in captured and sha256(captured).hexdigest() == record["sha256"]
    output = tmp_path / "export.patch"
    with task_file_client(ctx.drive_root) as http:
        reader, requests = use_cli_http(monkeypatch, http)
        use_finished_cli_task(monkeypatch, reader)
        assert cli.main(["run", "--no-stream", "--patch", "--patch-out", str(output), "fixture"]) == 0
    assert output.read_bytes() == captured
    assert capsysbinary.readouterr().out == captured  # `run --patch > fix.patch` applies
    assert [path for method, path in requests if "/artifacts/" in path] == [
        "/api/tasks/child/artifacts/workspace_patch.json", "/api/tasks/child/artifacts/workspace.patch"]


def test_cli_names_on_stderr_the_files_its_result_does_not_hold(tmp_path, monkeypatch, capsys):
    """The sentence of the card's Files row, for who asked from a terminal: beside the answer or the patch, never in it."""
    from ouroboros import cli
    from tests._task_file_http import task_file_client, use_cli_http

    odd = {} if os.name == "nt" else {"\x1b[2J.env": b"KEY=1\n"}  # a name that would clear the reader's screen
    ctx, _, _, records = publish_child_patch(tmp_path, monkeypatch, "text", additional={
        **odd, ".env": b"KEY=1\n", "out/a.tmp": b"a", "out/b.tmp": b"b", "node_modules/x/index.js": b"x"})
    patch = Path(records["workspace_patch"]["path"]).read_bytes().decode()
    sentence = "Not included in the result: " + "\\x1b[2J.env, " * bool(odd) + ".env, out/*.tmp (2 files). These files are still in the folder.\n"
    with task_file_client(ctx.drive_root) as http:
        reader, _ = use_cli_http(monkeypatch, http)
        use_finished_cli_task(monkeypatch, reader)
        for flags, out in (([], None), (["--patch"], patch)):
            assert cli.main(["run", "--no-stream", *flags, "fixture"]) == 0
            said = capsys.readouterr()
            assert said.err == sentence and "Not included" not in said.out and out in (None, said.out)
        assert cli.main(["run", "--no-stream", "--jsonl", "fixture"]) == 0
        said = capsys.readouterr()  # a program reads the rows themselves
        assert said.err == "" and '"left_out"' in said.out


@pytest.mark.parametrize("status, damage", [
    ("ready", ""), ("ready", "clean"), ("ready_with_changes", "other_missing"),
    ("ready_with_changes", "measured_other_missing"), ("ready_with_changes", "patch_missing"),
    ("ready_with_changes", "manifest_size"), ("ready_with_changes", "measured_manifest"),
    ("ready_with_changes", "duplicate_manifest"),
])
def test_finalized_fixed_name_capture_keeps_its_published_identities(tmp_path, monkeypatch, status, damage):
    import json
    from ouroboros import cli
    from ouroboros.outcomes import artifact_bundle_from_result
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch
    from tests._task_file_http import task_file_client, use_cli_http

    ctx, target, contents, records = publish_child_patch(tmp_path, monkeypatch, "text")
    path = Path(records["workspace_patch_manifest"]["path"])
    manifest = json.loads(path.read_bytes())
    manifest["status"] = status
    fields = ("kind", "name", "path", "workspace_root")
    patch = {k: records["workspace_patch"][k] for k in (*fields, "size", "sha256")}
    if damage == "clean":
        Path(patch["path"]).write_bytes(b"")
        patch.update(size=0, sha256=sha256(b"").hexdigest())
        manifest.update(patch_size=0, sha256=patch["sha256"], untracked_included=[], diffstat="")
        manifest["counts"]["untracked_included"] = 0
    path.write_text(json.dumps(manifest), encoding="utf-8")
    # The old writer published the manifest's byte count and the patch's SHA-256.
    header = {k: records["workspace_patch_manifest"][k] for k in fields}
    header["size"] = path.stat().st_size
    rows = [header, patch]
    if damage == "duplicate_manifest":
        rows.append(dict(header))
    if damage == "measured_other_missing":
        header["sha256"] = sha256(path.read_bytes()).hexdigest()
    if damage.endswith("other_missing"):
        rows.append({"kind": "task_artifact", "name": "missing.txt", "path": str(path.parent / "missing.txt")})
    bundle = artifact_bundle_from_result({"artifacts": rows, "artifact_status": status})
    if damage == "measured_manifest":
        bundle["artifacts"][0]["sha256"] = sha256(path.read_bytes()).hexdigest()
    write_task_result(ctx.drive_root, "child", "completed", artifacts=rows, artifact_status=status, artifact_bundle=bundle)
    captured = Path(patch["path"]).read_bytes()
    if damage == "manifest_size":
        path.write_bytes(path.read_bytes() + b" ")
    if damage == "patch_missing":
        Path(patch["path"]).unlink()
    with task_file_client(ctx.drive_root) as http:
        reader, _ = use_cli_http(monkeypatch, http)
        public = reader.request("GET", "/api/tasks/child")
        if damage.endswith("missing"):
            assert public["artifact_status"] == "missing"
        if damage == "clean":
            assert cli._patch_bytes_from_result(reader, "child", public, strict=False) == b""
            assert "INTEGRATE_NO_CHANGES" in _integrate_subagent_patch(ctx, task_id="child")  # no digest proves this manifest
        elif not damage or damage.endswith("other_missing"):
            assert cli._patch_bytes_from_result(reader, "child", public, strict=True) == captured
            assert "✅ Integrated" in _integrate_subagent_patch(ctx, task_id="child")
            assert (target / "answer.txt").read_bytes() == contents["answer.txt"]
        else:
            with pytest.raises(cli.PatchCLIError):
                cli._patch_bytes_from_result(reader, "child", public, strict=True)
            assert "✅" not in _integrate_subagent_patch(ctx, task_id="child")
            assert git(target, "status", "--porcelain") == b""


def _encode_fixed_git_capture(drive, records, *, historical):
    """Serialize a real text capture using the fixed writer's published fields (41a320cb9bc)."""
    import json
    from ouroboros.artifacts import stream_artifact_file
    from ouroboros.task_results import write_task_result
    from ouroboros.utils import atomic_write_json

    path = Path(records["workspace_patch_manifest"]["path"])
    manifest = json.loads(path.read_bytes())
    assert manifest["status"] in {"ready_no_changes", "ready_with_changes"} and not manifest["errors"]
    assert not manifest["file_outputs"] and not manifest["file_output_changes"]
    if historical:
        keys = ("schema_version", "created_at", "workspace_root", "patch_name", "manifest_name",
                "patch_size", "sha256", "diffstat", "counts", "tracked_changed", "untracked_included",
                "untracked_excluded", "sensitive_blocked", "exclude_rules_version", "diagnostics", "errors")
        manifest = {key: manifest[key] for key in keys}
        manifest["counts"].pop("tracked_excluded")
        manifest["exclude_rules_version"] = 1
    manifest["status"] = "ready"
    patch = path.with_name("workspace.patch")
    if not manifest["patch_size"]:
        patch.write_bytes(b"")  # the fixed writer opened this file even on a clean tree
    measured = stream_artifact_file(patch)
    assert measured["size"] == manifest["patch_size"]
    manifest["sha256"] = measured["sha256"]
    atomic_write_json(path, manifest, trailing_newline=True)
    root = {"workspace_root": manifest["workspace_root"]}
    rows = [
        {**root, "name": patch.name, "path": str(patch), "kind": "workspace_patch", **measured},
        {**root, "name": path.name, "path": str(path), "kind": "workspace_patch_manifest", "size": path.stat().st_size},
    ]
    if not historical:
        rows[1].update(stream_artifact_file(path))
    write_task_result(drive, "child", "completed", artifacts=rows, artifact_status="ready", artifact_bundle=None)


@pytest.mark.parametrize("form, clean, damage", [
    ("current", True, ""), ("current", False, ""), ("fixed", True, ""), ("fixed", False, ""),
    ("malformed", True, ""), ("malformed", False, ""),
    ("fixed", False, "manifest_hash"), ("fixed", False, "patch_size"), ("fixed", True, "conflict"),
])
def test_git_capture_after_drive_retirement(tmp_path, monkeypatch, form, clean, damage):
    from ouroboros import cli
    from ouroboros.artifacts import artifact_record, task_artifact_dir_path
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.subagent_integration import _integrate_subagent_patch, _locate_child_patch
    from tests._store_shared import add_artifact_conflict
    from tests._task_file_http import task_file_client, use_cli_http
    from tests._workspace_git import retire_published_capture

    before, after = b"base\n", b"child\n"
    ctx, target, _, records = publish_child_patch(
        tmp_path, monkeypatch, "text", text_change=(before, before if clean else after),
        producer_layout="state/headless_tasks/child/data")
    child = ctx.drive_root / "state" / "headless_tasks" / "child" / "data"
    expected = b"" if clean else Path(records["workspace_patch"]["path"]).read_bytes()
    if form != "current":
        _encode_fixed_git_capture(child, records, historical=form == "fixed")
    write_task_result(ctx.drive_root, "parent", "completed")
    retire_published_capture(ctx.drive_root, child, "child")
    store = task_artifact_dir_path(ctx.drive_root, "child")
    patch, header = store / "workspace.patch", store / "workspace_patch.json"
    if damage == "manifest_hash":
        raw = header.read_bytes()
        assert raw.endswith(b"\n")
        header.write_bytes(raw[:-1] + b" ")  # same JSON value and length
    elif damage == "patch_size":
        patch.write_bytes(expected + b" ")
    elif damage == "conflict":
        add_artifact_conflict(ctx.drive_root, "child", artifact_record(patch, kind="workspace_patch"))
    _, view, _ = _locate_child_patch(ctx, "child")
    with task_file_client(ctx.drive_root) as http:
        reader, _ = use_cli_http(monkeypatch, http)
        result = reader.request("GET", "/api/tasks/child")
        if form == "malformed" or damage:
            assert view["status"] == "failed"
            with pytest.raises(cli.PatchCLIError):
                cli._patch_bytes_from_result(reader, "child", result, strict=False)
            message = _integrate_subagent_patch(ctx, task_id="child")
            assert "✅" not in message and "has no changes" not in message
            assert (target / "answer.txt").read_bytes() == before
            return
        assert view["status"] == ("ready_no_changes" if clean else "ready_with_changes")
        assert cli._patch_bytes_from_result(reader, "child", result, strict=not clean) == expected
        if clean:
            with pytest.raises(cli.PatchCLIError, match="no changes"):
                cli._patch_bytes_from_result(reader, "child", result, strict=True)
    message = _integrate_subagent_patch(ctx, task_id="child")
    assert message.startswith("OK: child child has no changes to apply." if clean else "✅ Integrated"), message
    assert (target / "answer.txt").read_bytes() == (before if clean else after)


@pytest.mark.parametrize("mismatch", [{"task_id": "another"}, {"task_attempt": 2}])
def test_capture_replica_must_match_task_and_attempt(tmp_path, monkeypatch, mismatch):
    from ouroboros.task_results import load_task_result
    from ouroboros.workspace_capture_result import read_replica

    ctx, _, _, _ = publish_child_patch(tmp_path, monkeypatch, "text", producer_layout="task_drives/child")
    canonical = load_task_result(ctx.drive_root, "child")
    child = ctx.drive_root / "task_drives" / "child"
    _, admitted = read_replica(ctx.drive_root, "child", canonical, child, load_task_result)
    assert admitted == child

    def mismatched_row(drive, task_id):
        return {**load_task_result(drive, task_id), **mismatch}

    _, admitted = read_replica(ctx.drive_root, "child", canonical, child, mismatched_row)
    assert admitted is None


@pytest.mark.parametrize("case", ["published", "size_changed", "unpublished", "pending"])
def test_cli_reads_patch_only_from_the_pre_manifest_finalizer(tmp_path, monkeypatch, case):
    from ouroboros import cli
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.task_results import write_task_result
    from tests._task_file_http import task_file_client, use_cli_http

    path = task_artifact_dir_path(tmp_path, "child", create=True) / "workspace.patch"
    raw = b"diff --git a/a b/a\n"
    path.write_bytes(raw)
    root = str(tmp_path / "work")
    rows = [{"kind": "workspace_patch", "path": str(path), "size": len(raw), "workspace_root": root}]
    lifecycle = {"artifact_status": "pending"} if case == "pending" else {}
    write_task_result(tmp_path, "child", "completed", workspace_root=root,
                      artifacts=[] if case == "unpublished" else rows, **lifecycle)
    if case == "size_changed":
        path.write_bytes(raw + b"more")
    with task_file_client(tmp_path) as http:
        reader, _ = use_cli_http(monkeypatch, http)
        public = reader.request("GET", "/api/tasks/child")
        if case == "published":
            assert cli._patch_bytes_from_result(reader, "child", public, strict=True) == raw
        else:
            with pytest.raises(cli.PatchCLIError):
                cli._patch_bytes_from_result(reader, "child", public, strict=True)


@pytest.mark.parametrize("conflict", [
    "other", "other_with_patch_basename", "other_with_patch_display_name", "workspace_patch_manifest", "workspace_patch",
    "workspace_file_outputs_manifest", "workspace_file_outputs",
])
def test_only_the_current_captures_own_conflict_blocks_its_consumers(tmp_path, monkeypatch, capsys, conflict):
    from ouroboros import cli
    from ouroboros.artifacts import artifact_record, task_artifact_dir_path
    from ouroboros.task_results import load_task_result
    from ouroboros.tools.subagent_integration import _compare_subagent_patches, _integrate_subagent_patch
    from tests._store_shared import add_artifact_conflict
    from tests._task_file_http import task_file_client, use_cli_http

    ctx, target, contents, records = publish_child_patch(tmp_path, monkeypatch)
    drive = ctx.drive_root
    unrelated = conflict.startswith("other")
    if unrelated:
        path = task_artifact_dir_path(drive, "child") / {
            "other": "recipe.md", "other_with_patch_basename": "notes/workspace.patch",
            "other_with_patch_display_name": "saved-workspace.patch",
        }[conflict]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("check the captured result\n", encoding="utf-8")
        record = artifact_record(path)
        if conflict == "other_with_patch_display_name":
            # A retained ordinary copy can keep its original name when its store address changes.
            record["name"] = "workspace.patch"
    else:
        record = records[conflict]
    identities = add_artifact_conflict(drive, "child", record)
    comparison = _compare_subagent_patches(ctx, ["child"])
    with task_file_client(drive) as http:
        reader, requests = use_cli_http(monkeypatch, http)
        public = reader.request("GET", "/api/tasks/child")
        assert public["artifact_bundle"]["status"] == public["artifact_status"] == "failed"
        assert not cli._is_terminal_success(public)
        assert public["workspace_capture"]["status"] == "ready_with_changes"
        use_finished_cli_task(monkeypatch, reader)
        output = tmp_path / "selected.patch"
        assert cli.main(["run", "--no-stream", "--patch-out", str(output), "fixture"]) == 1
        diagnostic = capsys.readouterr().err
        if unrelated:
            assert output.read_bytes() == Path(records["workspace_patch"]["path"]).read_bytes()
            for kind in ("workspace_file_outputs_manifest", "workspace_file_outputs"):
                assert ("HEAD", f"/api/tasks/child/artifacts/{records[kind]['name']}") in requests
        else:
            assert not output.exists()

    out = _integrate_subagent_patch(ctx, task_id="child")
    for shown in (comparison, diagnostic, out):
        assert Path(record["path"]).name in shown and all(digest in shown for digest in identities), shown
    if unrelated:
        assert "+child text" in comparison and "✅ Integrated" in out
        for name, data in contents.items():
            assert git(target, "show", f":{name}") == (target / name).read_bytes() == data
    else:
        assert "+child text" not in comparison and "patch status: failed" in comparison
        assert "INTEGRATE_CAPTURE_FAILED" in out and "has no changes" not in out
        assert git(target, "status", "--porcelain") == b""
        assert not (task_artifact_dir_path(drive, "parent") / "subagent_patch_verdict_child.json").exists()
        if conflict == "workspace_file_outputs":
            rejected = _integrate_subagent_patch(ctx, task_id="child", decision="reject", reason="unavailable file result")
            assert "2 intended path(s), none applied or staged" in rejected
            assert git(target, "status", "--porcelain") == b""
    kept = {row.get("sha256") for row in load_task_result(drive, "child")["artifacts"]
            if row.get("path") == record["path"]}
    assert set(identities) <= kept


@pytest.mark.parametrize("damage", [
    "manifest_bytes", "patch_bytes", "registered_patch_identity", "manifest_missing", "patch_missing",
    "file_outputs_missing", "file_outputs_manifest_missing", "producer_failed", "producer_ready_no_changes",
    "producer_finalizing", "producer_missing", "producer_blank", "history_only",
    "unregistered_workspace_patch_manifest", "unregistered_workspace_patch", "unregistered_workspace_file_outputs",
])
def test_an_invalid_current_capture_never_falls_back_to_saved_bytes(tmp_path, monkeypatch, damage):
    from ouroboros import cli
    from ouroboros.artifacts import artifact_record, task_artifact_dir_path
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.tools.subagent_integration import _compare_subagent_patches, _integrate_subagent_patch
    from tests._store_shared import add_artifact_conflict
    from tests._task_file_http import task_file_client, use_cli_http

    ctx, target, _, records = publish_child_patch(tmp_path, monkeypatch)
    drive = ctx.drive_root
    path = task_artifact_dir_path(drive, "child") / "recipe.md"
    path.write_text("independent artifact\n", encoding="utf-8")
    add_artifact_conflict(drive, "child", artifact_record(path))
    row = load_task_result(drive, "child")
    if damage.startswith("producer_"):
        status = "" if damage == "producer_blank" else damage.removeprefix("producer_")
        write_task_result(drive, "child", "completed", artifact_status=status)
    elif damage.startswith("unregistered_"):
        missing_kind = damage.removeprefix("unregistered_")
        write_task_result(drive, "child", "completed", artifacts=[r for r in row["artifacts"] if r["kind"] != missing_kind])
    elif damage == "history_only":
        history = [{**r, "capture_kind": r["kind"], "kind": "workspace_capture_history"}
                   if r["kind"] in records else r for r in row["artifacts"]]
        write_task_result(drive, "child", "completed", artifacts=history)
    elif damage == "registered_patch_identity":
        updated = [{**r, "sha256": "a" * 64} if r["kind"] == "workspace_patch" else r for r in row["artifacts"]]
        write_task_result(drive, "child", "completed", artifacts=updated)
    else:
        kind = {"manifest": "workspace_patch_manifest", "patch": "workspace_patch",
                "file_outputs": "workspace_file_outputs", "file_outputs_manifest": "workspace_file_outputs_manifest"}[
                    damage.rsplit("_", 1)[0]]
        artifact = Path(records[kind]["path"])
        if damage.endswith("_missing"):
            artifact.unlink()
        else:
            # Whitespace leaves JSON parseable; its published bytes are still different.
            artifact.write_bytes(artifact.read_bytes() + b" ")

    compared = _compare_subagent_patches(ctx, ["child"])
    assert "+child text" not in compared and "patch status: ready_with_changes" not in compared
    with task_file_client(drive) as http:
        reader, _ = use_cli_http(monkeypatch, http)
        public = reader.request("GET", "/api/tasks/child")
        with pytest.raises(cli.CLIError):
            cli._patch_bytes_from_result(reader, "child", public, strict=True)
    out = _integrate_subagent_patch(ctx, task_id="child")
    assert "✅" not in out and "has no changes" not in out and "INTEGRATE_" in out, out
    assert git(target, "status", "--porcelain") == b""
    assert not (task_artifact_dir_path(drive, "parent") / "subagent_patch_verdict_child.json").exists()


def test_cli_checks_file_result_bytes_on_head_without_spooling_them(tmp_path, monkeypatch):
    from ouroboros import artifacts, cli
    from tests._task_file_http import task_file_client, use_cli_http

    ctx, _, _, records = publish_child_patch(tmp_path, monkeypatch)
    archive = records["workspace_file_outputs"]
    verify = artifacts.stream_artifact_file
    sinks = []

    def observe(source, sink=None, *, expected=None):
        if hasattr(source, "fileno") and expected and expected.get("sha256") == archive["sha256"]:
            sinks.append(sink)
        return verify(source, sink, expected=expected)

    monkeypatch.setattr(artifacts, "stream_artifact_file", observe)
    with task_file_client(ctx.drive_root) as http:
        reader, requests = use_cli_http(monkeypatch, http)
        public = reader.request("GET", "/api/tasks/child")
        assert cli._patch_bytes_from_result(reader, "child", public, strict=True)
        assert ("HEAD", f"/api/tasks/child/artifacts/{archive['name']}") in requests
        assert sinks == [None]
        path = Path(archive["path"])
        path.write_bytes(b"x" * path.stat().st_size)
        with pytest.raises(cli.PatchCLIError):
            cli._patch_bytes_from_result(reader, "child", public, strict=True)
        assert sinks == [None, None]


@pytest.mark.parametrize("header, wrong", [
    ("x-ouroboros-artifact-sha256", "a" * 64), ("content-length", "0"),
])
def test_cli_requires_both_verified_headers_before_returning_the_text_patch(tmp_path, monkeypatch, header, wrong):
    from ouroboros import cli
    from tests._task_file_http import task_file_client, use_cli_http

    ctx, _, _, records = publish_child_patch(tmp_path, monkeypatch)
    archive = records["workspace_file_outputs"]
    with task_file_client(ctx.drive_root) as http:
        reader, requests = use_cli_http(monkeypatch, http)
        public = reader.request("GET", "/api/tasks/child")
        request = http.request

        def with_mismatched_header(method, url, **kwargs):
            response = request(method, url, **kwargs)
            if method == "HEAD" and response.request.url.path.endswith("/" + archive["name"]):
                assert response.status_code == 200
                assert response.headers["x-ouroboros-artifact-sha256"] == archive["sha256"]
                assert response.headers["content-length"] == str(archive["size"])
                response.headers[header] = wrong
            return response

        monkeypatch.setattr(http, "request", with_mismatched_header)
        with pytest.raises(cli.PatchCLIError):
            cli._patch_bytes_from_result(reader, "child", public, strict=True)
        assert ("HEAD", f"/api/tasks/child/artifacts/{archive['name']}") in requests
