"""Workspace patch capture and finalization.

Split verbatim out of ``tests/test_headless_cli.py`` by theme. This module
owns ``build_workspace_patch``/``write_workspace_patch_artifacts``: which
files a patch carries, the unborn/invalid HEAD cases, the sensitive-file
vetoes, and the acting-base-sha manifest contract.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import tempfile
import threading
import time
from datetime import datetime

import pytest

from ouroboros.headless import (
    ARTIFACT_STATUS_FAILED,
    ARTIFACT_STATUS_READY_WITH_CHANGES,
    build_workspace_patch,
    finalize_task_artifacts,
    task_artifacts_dir,
    write_workspace_patch_artifacts,
)
from ouroboros.task_results import write_task_result
from ouroboros.utils import utc_now_iso
from ouroboros.workspace_patch_rules import _incidental_lockfile_excludes


from tests._headless_cli_shared import (  # noqa: F401  (autouse fixture applies on import)
    _init_repo_with_file,
    _managed_worker_pool_available,
)
from tests._store_shared import read_result
from tests._workspace_git import commit, git, repository


@pytest.mark.parametrize("fault", [None, "hash-object", "incomplete-raw-ids", "copy-index", "file-capture"])
def test_workspace_capture_elides_only_proven_raw_matches(tmp_path, monkeypatch, fault):
    from ouroboros import artifacts, work_domain

    repo = repository(tmp_path / "repo")
    git(repo, "config", "core.longpaths", "true")
    git(repo, "config", "core.autocrlf", "false")
    phantoms = ["quoted é file.txt", "x" * 140 + ".txt"]
    if os.name != "nt":
        phantoms += ['line\nbreak"with\\slash.txt']
    same = b"alpha\r\n"
    for name in (*phantoms, "real.txt", "staged.txt", "both.txt"):
        (repo / name).write_bytes(same)
    commit(repo)
    (repo / ".gitattributes").write_bytes(b"*.txt text eol=lf\n")
    git(repo, "add", ".gitattributes")
    git(repo, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "attributes alone")
    commit_id = git(repo, "rev-parse", "HEAD").decode().strip()
    for name in phantoms:
        path = repo / name
        seen = path.stat()
        os.utime(path, ns=(seen.st_atime_ns, seen.st_mtime_ns + 10**10))
    (repo / "real.txt").write_bytes(b"changed\r\n")
    git(repo, "add", "--renormalize", "staged.txt")
    (repo / "both.txt").write_bytes(b"index choice\n")
    (repo / "ad.txt").write_bytes(b"new staged bytes\n")
    git(repo, "add", "both.txt", "ad.txt")
    (repo / "both.txt").write_bytes(same)  # MM: working bytes are the base's, the index is not
    (repo / "ad.txt").unlink()  # AD: an absent working file is not a raw match or a new patch entry
    listed = git(repo, "--no-optional-locks", "status", "--porcelain", "-z")
    assert b"MM both.txt\0" in listed and b"AD ad.txt\0" in listed
    before = git(repo, "--no-optional-locks", "diff", "--name-only", "-z", commit_id).decode().split("\0")
    assert set(phantoms) <= set(before), before
    index_path = repo / ".git" / "index"
    index_before = index_path.read_bytes(), index_path.stat().st_mtime_ns
    real_run, real_copy = work_domain.run, work_domain.copy_file
    task = {}
    if fault == "file-capture":
        (repo / "delivered.ignored").write_bytes(b"a separate file result\n")
        task = {"received_file_outputs": {"delivered.ignored": {"run_id": "late"}}}

        def refuse_file_capture(*_a, **_kw):
            raise OSError("fixture file result refused")

        monkeypatch.setattr(artifacts, "copy_directory_to_task_artifacts", refuse_file_capture)
        private_dir = work_domain.private_dir

        def no_diff_index(root, prefix):
            assert prefix != "ouroboros-raw-capture-", "there is no tracked diff to prepare"
            return private_dir(root, prefix)

        monkeypatch.setattr(work_domain, "private_dir", no_diff_index)

    def run(cmd, **kwargs):
        if fault == "hash-object" and "--stdin-paths" in cmd:
            raise subprocess.CalledProcessError(128, cmd, b"", b"fatal: fixture raw read refused")
        if fault == "incomplete-raw-ids" and "--stdin-paths" in cmd:
            return subprocess.CompletedProcess(cmd, 0, b"", b"")  # exit 0 is not a raw observation
        return real_run(cmd, **kwargs)

    def copy_index(source, dest):
        if fault == "copy-index" and "ouroboros-raw-capture-" in str(dest):
            raise PermissionError("fixture private index refused")
        return real_copy(source, dest)

    monkeypatch.setattr(work_domain, "run", run)
    monkeypatch.setattr(work_domain, "copy_file", copy_index)
    out = tmp_path / "capture"
    _, manifest = write_workspace_patch_artifacts(repo, out, task=task)
    patch = out / "workspace.patch"
    if fault:
        assert manifest["diffstat"] == ""
    assert (index_path.read_bytes(), index_path.stat().st_mtime_ns) == index_before
    assert all((repo / name).read_bytes() == same for name in phantoms)
    if fault == "file-capture":
        assert manifest["status"] == ARTIFACT_STATUS_FAILED and not patch.exists()
        assert manifest["errors"] == [{"type": "file_capture_failed", "message": "OSError: fixture file result refused"}]
        assert (repo / "delivered.ignored").read_bytes() == b"a separate file result\n"
    elif fault:
        assert manifest["status"] == ARTIFACT_STATUS_FAILED and not patch.exists()
        error, = manifest["errors"]
        assert error["type"] == ("raw_capture_index_failed" if fault == "copy-index" else "raw_proof_failed")
        diagnostic = "one raw blob ID" if fault == "incomplete-raw-ids" else "fixture"
        assert set(phantoms) <= set(error["paths"]) and diagnostic in error["message"]
    else:
        assert manifest["status"] == ARTIFACT_STATUS_READY_WITH_CHANGES
        assert set(manifest["tracked_changed"]) == {"real.txt", "staged.txt", "both.txt"}
        raw = patch.read_bytes()
        assert raw.count(b"diff --git ") == 3
        assert all(f"b/{name}".encode() in raw for name in manifest["tracked_changed"])


@pytest.mark.skipif(os.name == "nt", reason="literal backslash is a POSIX filename")
@pytest.mark.parametrize("received", [False, True], ids=["binary-recovery", "native-received-recovery"])
def test_a_recovery_only_name_never_sends_its_staged_removal_as_a_git_patch(tmp_path, received):
    from ouroboros.workspace_file_outputs import file_output_changes, unapplied_file_artifacts
    from ouroboros.workspace_patch_rules import unapplied_file_rows

    repo = repository(tmp_path / "repo")
    literal, portable = r"same\path", "code.txt"
    (repo / literal).write_bytes(b"old\x00image")
    (repo / portable).write_bytes(b"before\n")
    commit(repo)
    git(repo, "--literal-pathspecs", "rm", "--cached", "--", literal)
    data = b"new\x00image"
    (repo / literal).write_bytes(data)
    (repo / portable).write_bytes(b"after\n")
    before = (repo / ".git" / "index").read_bytes()
    cap = tmp_path / "capture"
    task = ({"workspace_copy": {"received_git_preimages": {}}, "received_file_outputs": {literal: "return"}}
            if received else {})
    artifacts, manifest = write_workspace_patch_artifacts(repo, cap, task=task)
    assert manifest["status"] == ARTIFACT_STATUS_READY_WITH_CHANGES, manifest
    assert "code.txt" in manifest["diffstat"] and "same" not in manifest["diffstat"]
    assert (cap / "workspace.patch").read_bytes().count(b"diff --git ") == 1
    assert git(repo, "apply", "--numstat", "-z", str(cap / "workspace.patch")) == b"1\t1\tcode.txt\0"
    [entry] = unapplied_file_rows(manifest)
    assert entry["path"] == literal and entry in manifest["tracked_excluded"]
    assert all(row["path"] != literal for row in manifest["untracked_excluded"])
    [saved] = unapplied_file_artifacts(manifest)
    assert [row["name"] for row in artifacts if row["kind"] == saved["kind"]] == [saved["name"]]
    assert (cap / saved["name"]).read_bytes() == data and file_output_changes(manifest, cap) == []
    assert (repo / literal).read_bytes() == data and (repo / ".git" / "index").read_bytes() == before


@pytest.mark.skipif(os.name == "nt", reason="literal backslash is a POSIX filename")
@pytest.mark.parametrize("mode", ["binary-recovery", "native-received-recovery", "unverifiable", "legacy-replay"])
def test_recovery_spelling_only_excludes_the_same_workspace_entry(tmp_path, monkeypatch, mode):
    from ouroboros import workspace_patch_rules as rules
    from ouroboros.workspace_file_outputs import file_output_changes, unapplied_file_artifacts

    repo = repository(tmp_path / "repo")
    old, saved_path, code = repo / r"Same\path", repo / r"same\path", repo / "code.txt"
    old.write_bytes(b"old\x00image")
    code.write_bytes(b"before\n")
    commit(repo)
    git(repo, "--literal-pathspecs", "rm", "--cached", "--", old.name)
    old.unlink()
    saved_bytes = b"new\x00image"
    saved_path.write_bytes(saved_bytes)
    alias = old.exists()
    if alias:
        assert old.samefile(saved_path) and old.name not in os.listdir(repo)
    else:
        old.write_bytes(b"independent\x00edit")
        assert not old.samefile(saved_path) and {old.name, saved_path.name} <= set(os.listdir(repo))
        git(repo, "--literal-pathspecs", "add", "--", old.name)
    code.write_bytes(b"after\n")
    index = repo / ".git" / "index"
    before = index.read_bytes(), index.stat().st_mtime_ns
    raw = git(repo, "--no-optional-locks", "diff", "--name-status", "--no-renames", "-z", "HEAD", "--")
    fields = raw.split(b"\0")
    assert set(zip(fields[::2], fields[1::2])) == {(b"D" if alias else b"M", os.fsencode(old.name)), (b"M", b"code.txt")}

    if mode == "unverifiable":
        def unreadable(root, recovery_paths, candidate_paths):
            assert root.samefile(repo) and set(recovery_paths) == {saved_path.name}
            assert old.name in candidate_paths
            raise PermissionError("fixture: recovery directory unreadable")

        monkeypatch.setattr(rules, "recovery_overlaps", unreadable)
    task = ({"workspace_copy": {"received_git_preimages": {}}, "received_file_outputs": {saved_path.name: "return"}}
            if mode == "native-received-recovery" else {})
    cap = tmp_path / "capture"
    artifacts, manifest = write_workspace_patch_artifacts(
        repo, cap, task=task, legacy_raw_projection=True if mode == "legacy-replay" else None,
    )
    patch = cap / "workspace.patch"
    if mode == "unverifiable":
        assert manifest["status"] == ARTIFACT_STATUS_FAILED and not patch.exists(), manifest
        assert manifest["patch_size"] == 0 and manifest["sha256"] == manifest["diffstat"] == ""
        [error] = manifest["errors"]
        assert (error["type"], error["paths"]) == ("recovery_path_unverifiable", [saved_path.name])
        assert not any(row["kind"] == "workspace_patch" for row in artifacts)
    else:
        assert manifest["status"] == ARTIFACT_STATUS_READY_WITH_CHANGES, manifest
        # The legacy verification projection compares old bytes; it is not a fresh apply offer.
        omit_alias = alias and mode != "legacy-replay"
        stats = {b"1\t1\tcode.txt"}
        paths = {code.name}
        if not omit_alias:
            stats.add(b"-\t-\t" + os.fsencode(old.name))
            paths.add(old.name)
        assert set(git(repo, "apply", "--numstat", "-z", str(patch)).split(b"\0")[:-1]) == stats
        assert set(rules.declared_capture_paths(manifest)) == paths
        assert "code.txt" in manifest["diffstat"] and "same" not in manifest["diffstat"]
        assert ("Same" not in manifest["diffstat"]) is omit_alias
        assert [row["path"] for row in manifest["tracked_excluded"]] == ([old.name] if omit_alias else [])
    [entry] = rules.unapplied_file_rows(manifest)
    assert entry["path"] == saved_path.name and entry in manifest["untracked_excluded"]
    [saved] = unapplied_file_artifacts(manifest)
    assert [row["name"] for row in artifacts if row["kind"] == saved["kind"]] == [saved["name"]]
    assert (cap / saved["name"]).read_bytes() == saved_bytes and file_output_changes(manifest, cap) == []
    assert (index.read_bytes(), index.stat().st_mtime_ns) == before
    assert saved_path.read_bytes() == saved_bytes and code.read_bytes() == b"after\n"
    assert old.read_bytes() == (saved_bytes if alias else b"independent\x00edit")


def test_received_ignored_paths_use_original_basis_and_exactly_one_lane(tmp_path):
    from ouroboros.workspace_file_outputs import file_output_changes

    root = repository(tmp_path / "received")
    (root / ".gitignore").write_text("*.ignored\n")
    (root / "tracked.ignored").write_bytes(b"original\n")
    git(root, "add", "-f", ".gitignore", "tracked.ignored")
    commit(root)
    base = git(root, "rev-parse", "HEAD").decode().strip()
    task = {"metadata": {"workspace_preflight": {"git": {"head": base}}},
            "received_file_outputs": {path: {"run_id": "late"} for path in
                                      ["new.ignored", "tracked.ignored", "gone.ignored"]}}
    (root / "tracked.ignored").write_bytes(b"late\n")
    (root / "new.ignored").write_bytes(b"new\n")
    for index in range(2):
        cap = tmp_path / f"capture-{index}"
        _, manifest = write_workspace_patch_artifacts(root, cap, task=task)
        rows = {row["path"]: row for row in file_output_changes(manifest, cap)}
        assert set(rows) == {"new.ignored", "tracked.ignored"}
        assert rows["new.ignored"]["before"] is None
        assert rows["tracked.ignored"]["before"]["size"] == len(b"original\n")
        assert manifest["patch_size"] == 0
        if index == 0:
            assert git(root, "ls-files", "new.ignored") == b""
            git(root, "add", "-f", "new.ignored")
    (root / "tracked.ignored").write_bytes(b"original\n")
    (root / "new.ignored").unlink()
    _, reverted = write_workspace_patch_artifacts(root, tmp_path / "reverted", task=task)
    assert reverted["status"] == "ready_no_changes" and not reverted.get("file_output_changes")
    (root / "tracked.ignored").unlink()
    (root / "new.ignored").symlink_to("tracked.ignored")
    cap = tmp_path / "deleted-and-link"
    _, manifest = write_workspace_patch_artifacts(root, cap, task=task)
    rows = {row["path"]: row for row in file_output_changes(manifest, cap)}
    assert rows["tracked.ignored"]["after"] is None
    assert rows["new.ignored"]["after"]["kind"] == "symlink" and manifest["patch_size"] == 0


def test_received_paths_with_unavailable_original_base_are_named(tmp_path):
    root = repository(tmp_path / "received")
    task = {"task_constraint": {"mode": "acting_subagent", "surface": "self_worktree", "write_root": str(root),
                                "base_sha": "f" * 40}, "received_file_outputs": {"new.ignored": {"run_id": "late"}}}
    _, manifest = write_workspace_patch_artifacts(root, tmp_path / "capture", task=task)
    assert manifest["status"] == "failed" and manifest["errors"][0]["paths"] == ["new.ignored"]


def test_workspace_patch_includes_tracked_and_untracked_files(tmp_path):
    repo = tmp_path / "repo"
    repository(repo, unborn=True)
    (repo / "tracked.txt").write_text("old\n", encoding="utf-8")
    subprocess.run(["git", "add", "tracked.txt"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.email=t@example.com", "-c", "user.name=T", "commit", "-m", "init"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    (repo / "tracked.txt").write_text("new\n", encoding="utf-8")
    (repo / "new.txt").write_text("hello\n", encoding="utf-8")

    patch = build_workspace_patch(repo)

    assert "diff --git a/tracked.txt b/tracked.txt" in patch
    assert "+new" in patch
    assert "diff --git" in patch and "new.txt" in patch


def test_workspace_patch_lockfile_without_manifest_is_incidental_only_with_code_changes():
    assert _incidental_lockfile_excludes(["package-lock.json"]) == set()
    assert _incidental_lockfile_excludes(["package-lock.json", "package.json", "app.js"]) == set()
    assert _incidental_lockfile_excludes(["package-lock.json", "app.js"]) == {"package-lock.json"}
    assert _incidental_lockfile_excludes(["pkg/poetry.lock", "pkg/module.py"]) == {"pkg/poetry.lock"}


@pytest.mark.parametrize("surface", ["self_worktree", "external_workspace"])
@pytest.mark.parametrize("change,expected", [
    ("member", {"pnpm-lock.yaml"}),
    ("added_member", {"pnpm-lock.yaml"}),
    ("received_member", {"pnpm-lock.yaml"}),
    ("new_lockfile", {"pnpm-lock.yaml"}),
    ("removed_member", {"pnpm-lock.yaml"}),
    ("unrelated_package", {"examples/standalone/pnpm-lock.yaml"}),
    ("incidental_churn", set()),
    ("lockfile_only", {"pnpm-lock.yaml"}),
    ("same_directory", {"pnpm-lock.yaml"}),
])
def test_workspace_patch_keeps_only_pnpm_locks_owned_by_changed_manifests(tmp_path, surface, change, expected):

    repo = repository(tmp_path / "repo")
    package = "no/package.json"
    independent = "examples/standalone/package.json"
    sub_lock = "examples/standalone/pnpm-lock.yaml"
    lockfile = "pnpm-lock.yaml"
    settings = "lockfileVersion: '9.0'\n"
    workspace = settings + "importers:\n  .: {}\n"
    member = "  no: {}\n"
    for rel in (package, independent, "package.json", "app.js"):
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if rel != package or change not in {"added_member", "received_member"}:
            path.write_text("{}\n", encoding="utf-8")
    if change != "new_lockfile":
        (repo / lockfile).write_text(workspace + (member if change != "added_member" else ""), encoding="utf-8")
    # A standalone pnpm project can have its own lock, but the root lock doesn't own it.
    (repo / sub_lock).write_text(settings, encoding="utf-8")
    base = commit(repo)

    (repo / lockfile).write_text(
        workspace + (member if change != "removed_member" else "") + "settings: {}\n", encoding="utf-8")
    changed_manifest = {"member": package, "added_member": package, "new_lockfile": package, "unrelated_package": independent,
                        "same_directory": "package.json"}.get(change)
    if changed_manifest:
        (repo / changed_manifest).write_text('{"dependencies":{"fixture":"1.0.0"}}\n', encoding="utf-8")
    if change == "unrelated_package":
        (repo / sub_lock).write_text(settings + "dependencies: {}\n", encoding="utf-8")
    elif change == "removed_member":
        (repo / package).unlink()
    elif change == "incidental_churn":
        (repo / "app.js").write_text("export default 1;\n", encoding="utf-8")

    constraint = {"mode": "acting_subagent", "surface": surface, "write_root": str(repo), "base_sha": base}
    task = {"task_constraint": constraint}
    if change == "received_member":
        (repo / package).write_text('{"version":"2"}\n', encoding="utf-8")
        (repo / "app.js").write_text("export default 2;\n", encoding="utf-8")
        (repo / sub_lock).write_text(settings + "settings: {}\n", encoding="utf-8")
        task["received_file_outputs"] = {package: {"run_id": "producer"}}
    _artifacts, manifest = write_workspace_patch_artifacts(repo, tmp_path / "capture", task=task)
    assert manifest["status"] == "ready_with_changes", manifest["errors"]
    patch = (tmp_path / "capture" / "workspace.patch").read_text(encoding="utf-8")
    for path in (lockfile, sub_lock):
        assert (f"diff --git a/{path} b/{path}\n" in patch) == (path in expected)
    excluded = {item["path"] for item in manifest["tracked_excluded"] if "incidental lockfile" in item["reason"]}
    if change == "received_member":
        from ouroboros.workspace_file_outputs import file_output_changes

        assert [row["path"] for row in file_output_changes(manifest, tmp_path / "capture")] == [package]
        assert package not in patch and excluded == {sub_lock}
    else:
        assert excluded == ({lockfile} if lockfile not in expected else set())
    assert not any(item.get("reason") == "pnpm_membership_unknown" for item in manifest["diagnostics"])
    if change == "new_lockfile":
        assert lockfile in manifest["untracked_included"]


@pytest.mark.parametrize("version", ["current", "baseline"])
@pytest.mark.parametrize("fault,detail", [
    ("oversize", "metadata limit"),
    ("invalid_yaml", "YAML"),
    ("unreadable", "read"),
])
def test_workspace_patch_retains_lock_when_pnpm_membership_is_unknown(tmp_path, monkeypatch, version, fault, detail):
    from ouroboros import workspace_patch_capture as capture

    root = repository(tmp_path / "repo")
    lock = root / "pnpm-lock.yaml"
    package = root / "client" / "package.json"
    package.parent.mkdir()
    package.write_text("{}\n")
    complete = b"lockfileVersion: '9.0'\nimporters:\n  .: {}\n"
    member = complete + b"  client: {}\n"
    if fault == "oversize":
        member += b"#" + b"x" * capture._LOCKFILE_METADATA_BYTES + b"\n"
    elif fault == "invalid_yaml":
        member += b"broken: [\n"
    lock.write_bytes(member if version == "baseline" else complete)
    base = commit(root)
    lock.write_bytes(member if version == "current" else complete)
    package.write_text('{"version":"2"}\n')

    if fault == "unreadable" and version == "current":
        read = capture.work_domain.read_bytes

        def fail_metadata_read(path, *, limit=None):
            if path == lock and limit == capture._LOCKFILE_METADATA_BYTES + 1:
                raise OSError("could not read current lockfile")
            return read(path, limit=limit)

        monkeypatch.setattr(capture.work_domain, "read_bytes", fail_metadata_read)
    elif fault == "unreadable":
        git_bytes = capture._git_bytes

        def fail_metadata_blob(cmd, cwd, **kwargs):
            if cmd == ["git", "cat-file", "blob", f"{base}:pnpm-lock.yaml"]:
                return b""  # _git_bytes returns empty bytes for a failed read.
            return git_bytes(cmd, cwd, **kwargs)

        monkeypatch.setattr(capture, "_git_bytes", fail_metadata_blob)

    folder = tmp_path / "capture"
    task = {"task_constraint": {"mode": "acting_subagent", "surface": "self_worktree",
                                "write_root": str(root), "base_sha": base}}
    _, manifest = write_workspace_patch_artifacts(root, folder, task=task)
    assert manifest["status"] == "ready_with_changes", manifest["errors"]
    assert not manifest["tracked_excluded"]
    patch = (folder / "workspace.patch").read_bytes()
    assert b"diff --git a/pnpm-lock.yaml b/pnpm-lock.yaml\n" in patch
    assert b"diff --git a/client/package.json b/client/package.json\n" in patch
    notes = [row for row in manifest["diagnostics"] if row.get("reason") == "pnpm_membership_unknown"]
    assert len(notes) == 1 and notes[0]["path"] == lock.name and detail in notes[0]["detail"]


def test_workspace_patch_preserves_lockfile_when_other_changes_are_junk(tmp_path):
    repo = tmp_path / "repo"
    repository(repo, unborn=True)
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    # Version 3: generated output is excluded because the PROJECT declares it,
    # not because a host name rule guesses. Without the .gitignore the dist file
    # would ride the patch and, being a real change beside the lockfile, would
    # also stop the lockfile from reading as incidental.
    (repo / ".gitignore").write_text("dist/\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md", ".gitignore"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.email=t@example.com", "-c", "user.name=T", "commit", "-m", "init"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    (repo / "package-lock.json").write_text('{"lockfileVersion": 3}\n', encoding="utf-8")
    (repo / "dist").mkdir()
    (repo / "dist" / "out.txt").write_text("junk\n", encoding="utf-8")

    _artifacts, manifest = write_workspace_patch_artifacts(repo, tmp_path / "artifacts", task={})
    patch = (tmp_path / "artifacts" / "workspace.patch").read_text(encoding="utf-8")

    assert "package-lock.json" in patch
    assert "dist/out.txt" not in patch
    assert manifest["counts"]["untracked_included"] == 1
    # A git-ignored file is outside the capture universe, so it is not listed
    # as an exclusion either.
    assert manifest["counts"]["untracked_excluded"] == 0


def test_workspace_patch_excludes_binary_junk_and_oversize(tmp_path, monkeypatch):
    """T7 (v6.35.0): the real-usage workspace patch drops untracked build/runtime
    binaries, junk artifacts, and oversize blobs (recorded, not silently lost),
    while keeping real source additions."""
    import ouroboros.workspace_patch_capture as workspace_patch_capture

    repo = tmp_path / "repo"
    repository(repo, unborn=True)
    (repo / "seed.txt").write_text("seed\n", encoding="utf-8")
    subprocess.run(["git", "add", "seed.txt"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.email=t@example.com", "-c", "user.name=T", "commit", "-m", "init"],
        cwd=repo, check=True, capture_output=True,
    )
    # Untracked additions: a real source file (keep), a compiled binary (drop),
    # a redis dump (drop), a declared log (keep), and an oversize text file (drop).
    (repo / "fix.py").write_text("def fixed():\n    return 1\n", encoding="utf-8")
    (repo / "app").write_bytes(b"\x7fELF\x00\x01\x02\x03binary\x00blob")  # compiled binary
    (repo / "dump.rdb").write_bytes(b"REDIS\x00\x01")
    (repo / "run.log").write_text("noise\n", encoding="utf-8")
    (repo / "htmlcov").mkdir()
    (repo / "htmlcov" / "index.html").write_text("<html></html>\n", encoding="utf-8")  # top-level coverage junk
    monkeypatch.setattr(workspace_patch_capture, "_PATCH_MAX_UNTRACKED_FILE_BYTES", 100)
    (repo / "big.txt").write_text("x" * 200, encoding="utf-8")  # 200 bytes > cap; small files pass size

    artifacts, manifest = write_workspace_patch_artifacts(repo, tmp_path / "artifacts", task={})

    assert manifest["exclude_rules_version"] == 5
    excluded = {item["path"]: item["reason"] for item in manifest["untracked_excluded"]}
    assert "binary file" in excluded.get("app", "")
    assert "binary file" in excluded.get("dump.rdb", "") or "junk artifact" in excluded.get("dump.rdb", "")
    assert "run.log" in manifest["untracked_included"]
    assert "run.log" not in excluded
    assert "directory segment: htmlcov" in excluded.get("htmlcov/index.html", "")  # coverage's own report folder
    assert "size cap" in excluded.get("big.txt", "")
    assert "fix.py" in manifest["untracked_included"]
    patch = (tmp_path / "artifacts" / "workspace.patch").read_text(encoding="utf-8")
    assert "fix.py" in patch
    assert "diff --git a/app b/app" not in patch
    assert "dump.rdb" not in patch
    assert "run.log" in patch
    assert "big.txt" not in patch


def test_workspace_patch_supports_unborn_git_worktree(tmp_path):
    repo = tmp_path / "repo"
    repository(repo, unborn=True)
    (repo / "created.txt").write_text("hello\n", encoding="utf-8")

    artifacts, manifest = write_workspace_patch_artifacts(repo, tmp_path / "artifacts", task={})

    assert manifest["status"] == ARTIFACT_STATUS_READY_WITH_CHANGES
    assert manifest["base_is_empty_tree"] is True
    assert manifest["base_head"] == "(unborn)"
    assert manifest["current_head"] == "(unborn)"
    assert any(item["kind"] == "workspace_patch" for item in artifacts)
    patch = (tmp_path / "artifacts" / "workspace.patch").read_text(encoding="utf-8")
    assert "created.txt" in patch
    assert "+hello" in patch
    head = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=repo, capture_output=True)
    assert head.returncode != 0


def test_workspace_patch_supports_unborn_sha256_git_worktree(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    init = subprocess.run(["git", "init", "--object-format=sha256"], cwd=repo, capture_output=True)
    if init.returncode != 0:
        pytest.skip("git does not support sha256 object-format")
    (repo / "created.txt").write_text("hello\n", encoding="utf-8")

    artifacts, manifest = write_workspace_patch_artifacts(repo, tmp_path / "artifacts", task={})

    assert manifest["status"] == ARTIFACT_STATUS_READY_WITH_CHANGES
    assert manifest["base_is_empty_tree"] is True
    assert len(manifest["base_ref"]) == 64
    assert any(item["kind"] == "workspace_patch" for item in artifacts)


def test_the_start_and_the_end_of_a_work_name_a_file_as_it_is_written(tmp_path):
    """The file a work starts from and the summary of what it changed gave a Russian name as digits, cut in the middle."""
    from ouroboros.workspace_preflight import _git_status

    repo = repository(tmp_path / "repo")
    (repo / "отчёт.md").write_bytes(b"one\n")
    commit(repo)
    (repo / "отчёт.md").write_bytes(b"two\n")
    assert _git_status(repo)["status_porcelain"] == [" M отчёт.md"]
    _artifacts, manifest = write_workspace_patch_artifacts(repo, tmp_path / "artifacts", task={})
    assert manifest["diffstat"].startswith(" отчёт.md | "), manifest


def test_workspace_patch_allows_external_workspace_first_commit(tmp_path):
    from ouroboros.workspace_preflight import collect_workspace_preflight, summarize_workspace_preflight

    repo = tmp_path / "repo"
    repository(repo, unborn=True)
    admission = summarize_workspace_preflight(collect_workspace_preflight(repo))
    assert admission["git"]["head_state"] == "unborn"
    (repo / "created.txt").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", "created.txt"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.email=t@example.com", "-c", "user.name=T", "commit", "-m", "first"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    task = {"metadata": {"workspace_preflight": admission}}

    artifacts, manifest = write_workspace_patch_artifacts(repo, tmp_path / "artifacts", task=task)

    assert manifest["status"] == ARTIFACT_STATUS_READY_WITH_CHANGES
    assert manifest["errors"] == []
    assert any(item["kind"] == "workspace_patch" for item in artifacts)


@pytest.mark.parametrize("trouble", ["late", "refused", "the commit itself was not read"])
def test_a_report_that_is_late_or_fails_costs_neither_the_patch_nor_the_truth(tmp_path, monkeypatch, trouble):
    """The status outlasted the cap and took the starting commit with it: a finished work had no patch. And Ouroboros was
    told that a folder nobody looked at is clean. A commit that was not read is still never guessed."""
    from ouroboros import workspace_preflight as report
    from ouroboros.workspace_admission import bounded_workspace_preflight

    repo = tmp_path / "repo"
    _init_repo_with_file(repo)
    seen = lambda: report.render_workspace_preflight_summary(  # noqa: E731
        report.summarize_workspace_preflight(report.collect_workspace_preflight(repo)))
    assert "- git_dirty: False (0 status entries)\n" in seen()
    (repo / "theirs.txt").write_text("not committed\n", encoding="utf-8")
    assert "- git_dirty: True (1 status entries)\n" in seen()
    asked, joined, reached, release = report._git_stdout, threading.Thread.join, threading.Event(), threading.Event()

    def ask(root, cmd, *, timeout):
        if "status" not in cmd:
            return asked(root, cmd, timeout=timeout)
        reached.set()
        return None if trouble == "refused" else release.wait(60) and None

    def join(thread, timeout=None):  # the wait ends while the status is being read, however busy the computer is
        if thread.name == "room-workspace-preflight":
            return joined(thread, 60) if trouble == "refused" else reached.wait(60)
        return joined(thread, timeout)

    monkeypatch.setattr(report, "_git_stdout", ask)
    monkeypatch.setattr(threading.Thread, "join", join)
    if trouble == "the commit itself was not read":
        monkeypatch.setattr(report, "git_head_basis", lambda *_a, **_k: ("", "unknown"))
    summary = bounded_workspace_preflight(repo)
    release.set()
    text = report.render_workspace_preflight_summary(summary)
    assert "- git_dirty: <unknown>\n" in text and ("exceeded 8s cap" in text) is (trouble != "refused")
    assert "- manifests: <none detected>\n" in text and "- tools_on_path: <" not in text, "what was measured is said"
    (repo / "created.txt").write_text("the work's own\n", encoding="utf-8")
    manifest = write_workspace_patch_artifacts(repo, tmp_path / "artifacts", task={"metadata": {"workspace_preflight": summary}})[1]
    assert [error["type"] for error in manifest["errors"]] == (
        ["workspace_base_unknown"] if trouble == "the commit itself was not read" else [])
    assert "<none detected>" not in report.render_workspace_preflight_summary({"error": "nothing was measured"})


def test_workspace_patch_fails_on_invalid_head_not_unborn(tmp_path):
    repo = tmp_path / "repo"
    _init_repo_with_file(repo)
    head_ref = subprocess.run(["git", "symbolic-ref", "--quiet", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    ref_path = repo / ".git" / head_ref
    ref_path.unlink()

    artifacts, manifest = write_workspace_patch_artifacts(repo, tmp_path / "artifacts", task={})

    assert manifest["status"] == ARTIFACT_STATUS_FAILED
    assert any(error["type"] == "git_invalid_head" for error in manifest["errors"])
    assert not any(item["kind"] == "workspace_patch" for item in artifacts)


def test_workspace_patch_manifest_excludes_env_cache_dirs(tmp_path):
    repo = tmp_path / "repo"
    _init_repo_with_file(repo)
    (repo / "new.txt").write_text("hello\n", encoding="utf-8")
    (repo / "node_modules" / "pkg").mkdir(parents=True)
    (repo / "node_modules" / "pkg" / "index.js").write_text("generated\n", encoding="utf-8")
    artifact_dir = tmp_path / "artifacts"

    artifacts, manifest = write_workspace_patch_artifacts(repo, artifact_dir, task={})

    assert manifest["status"] == "ready_with_changes"
    assert "new.txt" in (artifact_dir / "workspace.patch").read_text(encoding="utf-8")
    assert "node_modules" not in (artifact_dir / "workspace.patch").read_text(encoding="utf-8")
    assert manifest["counts"]["untracked_excluded"] == 1
    assert any(item["kind"] == "workspace_patch_manifest" for item in artifacts)


def test_workspace_patch_keeps_project_npmrc_and_tracked_diff(tmp_path):
    """A project npm configuration is ordinary content, not the owner's ~/.npmrc."""
    repo = tmp_path / "repo"
    _init_repo_with_file(repo)
    (repo / "tracked.txt").write_text("new\n", encoding="utf-8")
    (repo / ".npmrc").write_text("registry=https://registry.npmjs.org/\n", encoding="utf-8")
    artifact_dir = tmp_path / "artifacts"

    artifacts, manifest = write_workspace_patch_artifacts(repo, artifact_dir, task={})

    assert manifest["status"] == ARTIFACT_STATUS_READY_WITH_CHANGES
    assert manifest["errors"] == []
    assert manifest["sensitive_blocked"] == []
    assert ".npmrc" in manifest["untracked_included"]
    assert any(item["kind"] == "workspace_patch" for item in artifacts)
    patch_text = (artifact_dir / "workspace.patch").read_text(encoding="utf-8")
    assert "tracked.txt" in patch_text
    assert "registry=https://registry.npmjs.org/" in patch_text


def test_workspace_patch_keeps_public_pem_because_a_suffix_is_not_key_material(tmp_path):
    """A public certificate is ordinary work: the suffix no longer refuses it,
    and nothing is reported as sensitive. Real key material is caught by the
    content check pinned in the next test (owner answer 3=A)."""
    repo = tmp_path / "repo"
    _init_repo_with_file(repo)
    (repo / "tracked.txt").write_text("new\n", encoding="utf-8")
    (repo / "public.pem").write_text("-----BEGIN PUBLIC KEY-----\nAAAA\n-----END PUBLIC KEY-----\n", encoding="utf-8")
    artifact_dir = tmp_path / "artifacts"

    artifacts, manifest = write_workspace_patch_artifacts(repo, artifact_dir, task={})

    assert manifest["status"] == ARTIFACT_STATUS_READY_WITH_CHANGES
    assert manifest["sensitive_blocked"] == []
    assert any(item["kind"] == "workspace_patch" for item in artifacts)
    patch_text = (artifact_dir / "workspace.patch").read_text(encoding="utf-8")
    assert "tracked.txt" in patch_text
    assert "public.pem" in patch_text


def test_workspace_patch_excludes_private_key_material_by_content(tmp_path):
    """An innocently NAMED file whose bytes carry a PEM private-key header is
    excluded on content evidence; the tracked diff still survives (#447)."""
    repo = tmp_path / "repo"
    _init_repo_with_file(repo)
    (repo / "tracked.txt").write_text("new\n", encoding="utf-8")
    (repo / "notes.txt").write_text(
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----\n",
        encoding="utf-8",
    )
    artifact_dir = tmp_path / "artifacts"

    artifacts, manifest = write_workspace_patch_artifacts(repo, artifact_dir, task={})

    assert manifest["status"] == ARTIFACT_STATUS_READY_WITH_CHANGES
    assert {item["path"]: item["reason"] for item in manifest["untracked_excluded"]} == {
        "notes.txt": "private key material (PEM private-key header)"
    }
    assert any(item["kind"] == "workspace_patch" for item in artifacts)
    patch_text = (artifact_dir / "workspace.patch").read_text(encoding="utf-8")
    assert "tracked.txt" in patch_text
    assert "PRIVATE KEY" not in patch_text


def test_workspace_patch_excludes_dependency_cache_without_inventing_secret_evidence(tmp_path):
    repo = tmp_path / "repo"
    _init_repo_with_file(repo)
    (repo / "tracked.txt").write_text("new\n", encoding="utf-8")
    secret = repo / "node_modules" / "pkg" / "service-account.json"
    secret.parent.mkdir(parents=True)
    secret.write_text("TOKEN=secret\n", encoding="utf-8")

    artifacts, manifest = write_workspace_patch_artifacts(repo, tmp_path / "artifacts", task={})

    assert manifest["status"] == ARTIFACT_STATUS_READY_WITH_CHANGES
    assert manifest["counts"]["sensitive_blocked"] == 0
    assert manifest["untracked_excluded"] == [{
        "path": "node_modules/pkg/service-account.json",
        "reason": "env/cache directory segment: node_modules",
    }]
    assert any(item["kind"] == "workspace_patch" for item in artifacts)


def test_workspace_patch_keeps_project_credential_names_and_excludes_dotenv(tmp_path):
    repo = tmp_path / "repo"
    _init_repo_with_file(repo)
    (repo / "tracked.txt").write_text("new\n", encoding="utf-8")
    (repo / "credentials").write_text("secret\n", encoding="utf-8")
    (repo / "prod.env").write_text("SECRET=1\n", encoding="utf-8")
    (repo / "settings.env.local").write_text("SECRET=1\n", encoding="utf-8")
    (repo / ".aws").mkdir()
    (repo / ".aws" / "credentials").write_text("secret\n", encoding="utf-8")
    artifact_dir = tmp_path / "artifacts"

    artifacts, manifest = write_workspace_patch_artifacts(repo, artifact_dir, task={})

    assert manifest["status"] == ARTIFACT_STATUS_READY_WITH_CHANGES
    assert {item["path"] for item in manifest["sensitive_blocked"]} == {
        "prod.env",
        "settings.env.local",
    }
    assert {"credentials", ".aws/credentials"} <= set(manifest["untracked_included"])
    assert any(item["kind"] == "workspace_patch" for item in artifacts)
    patch_text = (artifact_dir / "workspace.patch").read_text(encoding="utf-8")
    assert "SECRET" not in patch_text
    assert "a/credentials b/credentials" in patch_text
    assert ".aws/credentials" in patch_text


def test_workspace_patch_allows_benign_tokenizer_json(tmp_path):
    repo = tmp_path / "repo"
    _init_repo_with_file(repo)
    (repo / "tokenizer.json").write_text("{}\n", encoding="utf-8")

    artifacts, manifest = write_workspace_patch_artifacts(repo, tmp_path / "artifacts", task={})

    assert manifest["status"] == ARTIFACT_STATUS_READY_WITH_CHANGES
    assert manifest["sensitive_blocked"] == []
    assert any(item["kind"] == "workspace_patch" for item in artifacts)


def test_failed_refinalization_drops_stale_workspace_patch_metadata(tmp_path):
    parent = tmp_path / "data"
    repo = tmp_path / "repo"
    parent.mkdir()
    _init_repo_with_file(repo)
    (repo / "tracked.txt").write_text("new\n", encoding="utf-8")
    task = {"id": "task-stale", "workspace_root": str(repo)}
    write_task_result(parent, "task-stale", "completed", workspace_root=str(repo), artifact_status="finalizing")
    finalize_task_artifacts(parent, task)
    result = read_result(parent, "task-stale")
    assert any(item.get("kind") == "workspace_patch" for item in result["artifacts"])

    # A sensitive-shaped file no longer fails the patch (#447); break the HEAD
    # ref instead to force a genuinely FAILED refinalization.
    head_ref = subprocess.run(["git", "symbolic-ref", "--quiet", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    (repo / ".git" / head_ref).unlink()
    finalize_task_artifacts(parent, task)

    result = read_result(parent, "task-stale")
    assert result["artifact_status"] == ARTIFACT_STATUS_FAILED
    assert not any(item.get("kind") == "workspace_patch" for item in result["artifacts"])


def test_workspace_patch_preserves_untracked_paths_with_whitespace(tmp_path):
    repo = tmp_path / "repo"
    _init_repo_with_file(repo)
    leading = repo / " leading.txt"
    nested = repo / "dir with space" / "file name.txt"
    leading.write_text("leading\n", encoding="utf-8")
    nested.parent.mkdir()
    nested.write_text("nested\n", encoding="utf-8")

    _artifacts, manifest = write_workspace_patch_artifacts(repo, tmp_path / "artifacts", task={})

    assert manifest["status"] == "ready_with_changes"
    assert " leading.txt" in manifest["untracked_included"]
    assert "dir with space/file name.txt" in manifest["untracked_included"]
    assert manifest["patch_size"] > 0


def test_finalize_workspace_patch_allows_external_workspace_head_changed(tmp_path):
    parent = tmp_path / "data"
    repo = tmp_path / "repo"
    parent.mkdir()
    _init_repo_with_file(repo)
    old_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    (repo / "tracked.txt").write_text("new\n", encoding="utf-8")
    subprocess.run(["git", "add", "tracked.txt"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=T", "commit", "-m", "move"], cwd=repo, check=True, capture_output=True)
    task = {
        "id": "task-head",
        "workspace_root": str(repo),
        "metadata": {"workspace_preflight": {"git": {"head": old_head}}},
    }
    write_task_result(parent, "task-head", "completed", workspace_root=str(repo), artifact_status="finalizing")

    finalize_task_artifacts(parent, task)

    result = read_result(parent, "task-head")
    assert result["artifact_status"] == ARTIFACT_STATUS_READY_WITH_CHANGES
    manifest = json.loads((task_artifacts_dir(parent, "task-head") / "workspace_patch.json").read_text(encoding="utf-8"))
    assert manifest["errors"] == []


def test_finalize_workspace_patch_exception_manifest_keeps_base_fields(tmp_path, monkeypatch):
    import ouroboros.headless as headless

    parent = tmp_path / "data"
    repo = tmp_path / "repo"
    parent.mkdir()
    _init_repo_with_file(repo)
    task = {"id": "task-exception", "workspace_root": str(repo)}
    write_task_result(parent, "task-exception", "completed", workspace_root=str(repo), artifact_status="finalizing")

    def boom(*_args, **_kwargs):
        raise RuntimeError("artifact failure")

    monkeypatch.setattr(headless, "write_workspace_patch_artifacts", boom)
    headless.finalize_task_artifacts(parent, task)

    result = read_result(parent, "task-exception")
    manifest = json.loads((task_artifacts_dir(parent, "task-exception") / "workspace_patch.json").read_text(encoding="utf-8"))
    assert result["artifact_status"] == ARTIFACT_STATUS_FAILED
    assert manifest["status"] == ARTIFACT_STATUS_FAILED
    assert manifest["base_ref"] == ""
    assert manifest["base_head"] == ""
    assert manifest["base_is_empty_tree"] is False
    assert manifest["current_head"] == ""


def test_workspace_patch_uses_acting_base_sha_without_preflight_metadata(tmp_path):
    repo = tmp_path / "repo"
    _init_repo_with_file(repo)
    base_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    (repo / "tracked.txt").write_text("acting edit\n", encoding="utf-8")
    task = {
        "task_constraint": {
            "mode": "acting_subagent",
            "surface": "self_worktree",
            "base_sha": base_head,
        },
    }

    artifacts, manifest = write_workspace_patch_artifacts(repo, tmp_path / "artifacts", task=task)

    assert manifest["status"] == "ready_with_changes"
    assert manifest["base_ref"] == base_head
    assert manifest["base_head"] == base_head
    assert manifest["current_head"] == base_head
    assert any(item["kind"] == "workspace_patch" for item in artifacts)


@pytest.mark.parametrize("moved", ["committed", "merged", "behind", "sibling", "unborn"])
def test_an_acting_copy_keeps_what_was_committed_on_its_base_and_fails_off_that_line(tmp_path, moved):
    """The patch is measured from the recorded base, so a commit on top of it is in the patch and is disclosed, and so is
    a merge with what it brought. A HEAD behind the base, on another line or unreadable proves no such history: the capture
    fails as it always did."""
    repo = tmp_path / "repo"
    _init_repo_with_file(repo)

    def git(*args):
        return subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=T", *args], cwd=repo,
                              capture_output=True, text=True, check=True).stdout.strip()

    first = git("rev-parse", "HEAD")
    git("commit", "--allow-empty", "-m", "the recorded base")
    base_head = git("rev-parse", "HEAD")
    if moved == "sibling":
        git("reset", "--soft", first)
    if moved == "merged":
        git("checkout", "-q", "-b", "other")
        (repo / "other.txt").write_text("other work\n", encoding="utf-8")
        git("add", "other.txt")
        git("commit", "-m", "other work")
        git("checkout", "-q", "-")
    if moved in ("committed", "merged", "sibling"):
        (repo / "tracked.txt").write_text("committed by child\n", encoding="utf-8")
        git("add", "tracked.txt")
        git("commit", "-m", "child commit")
        if moved == "merged":
            git("merge", "-q", "--no-edit", "other")
    elif moved == "behind":
        git("reset", "--soft", first)
    else:
        git("symbolic-ref", "HEAD", "refs/heads/none")
    (repo / "later.txt").write_text("not committed\n", encoding="utf-8")
    moved_head = "" if moved == "unborn" else git("rev-parse", "HEAD")
    task = {
        "task_constraint": {
            "mode": "acting_subagent",
            "surface": "self_worktree",
            "base_sha": base_head,
        },
    }

    artifacts, manifest = write_workspace_patch_artifacts(repo, tmp_path / "artifacts", task=task)

    assert manifest["base_ref"] == base_head and manifest["current_head"] == moved_head
    if moved in ("committed", "merged"):
        assert manifest["status"] == ARTIFACT_STATUS_READY_WITH_CHANGES and manifest["errors"] == []
        assert (manifest["head_moved"]["baseline"], manifest["head_moved"]["current"]) == (base_head, moved_head)
        patch = (tmp_path / "artifacts" / "workspace.patch").read_text(encoding="utf-8")
        assert "+committed by child" in patch and "+not committed" in patch and ("+other work" in patch) is (moved == "merged")
        return
    assert manifest["status"] == ARTIFACT_STATUS_FAILED and "head_moved" not in manifest
    assert manifest["errors"][-1]["type"] == ("workspace_head_unverified" if moved == "unborn" else "workspace_head_changed")
    assert manifest["errors"][-1]["expected_head"] == base_head
    assert manifest["errors"][-1]["current_head"] == moved_head
    assert not any(item["kind"] == "workspace_patch" for item in artifacts)


def test_an_untracked_symlink_loop_never_fails_the_capture(tmp_path):
    """A link left pointing at itself (a test's ``snapshot.json -> snapshot.json``) cannot be
    resolved. Only a declared scratch path is resolved, and an unresolvable link is no scratch
    file, so the capture goes on and Git keeps the link as a link."""
    import os

    from ouroboros.workspace_patch_capture import SCRATCH_MANIFEST_NAME

    repo = tmp_path / "repo"
    _init_repo_with_file(repo)
    (repo / "kept.txt").write_text("kept\n", encoding="utf-8")
    for folder in (repo, repo / ".review-evidence"):
        folder.mkdir(exist_ok=True)
        os.symlink("snapshot.json", folder / "snapshot.json")
    for name, scratch in (("plain", None), ("scratch", {str(tmp_path / "elsewhere.txt"): "0" * 64})):
        artifacts = tmp_path / name
        if scratch is not None:
            artifacts.mkdir()
            (artifacts / SCRATCH_MANIFEST_NAME).write_text(json.dumps({"scratch": scratch}), encoding="utf-8")
        _, manifest = write_workspace_patch_artifacts(repo, artifacts, task={})
        assert manifest["status"] == ARTIFACT_STATUS_READY_WITH_CHANGES, (name, manifest.get("errors"))
        patch = (artifacts / "workspace.patch").read_text(encoding="utf-8")
        assert "kept.txt" in patch and "new file mode 120000" in patch, name


# --- #2711: the copy's evidence folder is held out of every capture by one name and retained once ---

def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def _evidence_copy(tmp_path, *, tracked_evidence=False):
    """A task's own copy holding a product change and a session's test runs under ``.review-evidence/``."""
    repo = tmp_path / "repo"
    _init_repo_with_file(repo)
    if tracked_evidence:
        (repo / ".review-evidence").mkdir()
        (repo / ".review-evidence" / "keep.txt").write_text("the project's own file\n", encoding="utf-8")
        _git(repo, "add", ".review-evidence")
        _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "tracked evidence")
    head = _git(repo, "rev-parse", "HEAD")
    (repo / "feature.py").write_text("VALUE = 1\n", encoding="utf-8")
    run = repo / ".review-evidence" / "safe-test-evidence" / "run-1"
    run.mkdir(parents=True)
    expected = {".review-evidence/safe-test-evidence/run-1/result.json": b'{"returncode": 0}\r\n',
                ".review-evidence/safe-test-evidence/run-1/trace.bin": b"\x7fELF\x00\x01" + bytes(range(256)) * 8}
    for name, payload in expected.items():
        (repo / name).write_bytes(payload)
    task = {"id": "task-evidence", "workspace_root": str(repo), "metadata": {"workspace_preflight": {"git": {"head": head}}}}
    return repo, task, expected


def _retained_files(summary_path):
    root = pathlib.Path(summary_path).parent / "files"
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def test_the_copys_evidence_folder_is_retained_once_and_held_out_of_the_patch_and_file_outputs(tmp_path):
    """#2711: at task finalization the session's test runs under ``.review-evidence/`` reach the task record once,
    as retained evidence files, never again inside ``workspace.patch`` (text) and a file-outputs zip (binaries);
    a second finalization of the unchanged copy copies nothing again."""
    from ouroboros.workspace_patch_rules import NAMED_EVIDENCE_EXCLUSION
    from ouroboros.workspace_patch_capture import _held_named_evidence

    parent = tmp_path / "data"
    parent.mkdir()
    repo, task, expected = _evidence_copy(tmp_path)
    task["metadata"]["host_evidence"] = "old-evidence"  # stale run metadata cannot rename task evidence
    delegated = "nested/.review-evidence/run/log"
    held, summary = _held_named_evidence(repo, "nested/.review-evidence", set(expected) | {delegated}, set(), None, None)
    assert held == {delegated} and summary is None  # a delegated run still uses its own folder
    write_task_result(parent, task["id"], "completed", workspace_root=str(repo), artifact_status="finalizing")
    finalize_task_artifacts(parent, task)
    result = read_result(parent, task["id"])
    assert result["artifact_status"] == ARTIFACT_STATUS_READY_WITH_CHANGES
    kinds = [row["kind"] for row in result["artifacts"]]
    assert kinds.count("named_evidence_manifest") == 1 and "workspace_file_outputs" not in kinds, kinds
    base = task_artifacts_dir(parent, task["id"])
    manifest = json.loads((base / "workspace_patch.json").read_text(encoding="utf-8"))
    assert {row["path"]: row["reason"] for row in manifest["untracked_excluded"]} == dict.fromkeys(expected, NAMED_EVIDENCE_EXCLUSION)
    assert manifest["untracked_included"] == ["feature.py"] and manifest["file_outputs"] == []
    patch = (base / "workspace.patch").read_text(encoding="utf-8")
    assert "feature.py" in patch and ".review-evidence" not in patch
    evidence = manifest["named_evidence"]
    assert (evidence["status"], evidence["files"], evidence["gaps"]) == ("retained", 2, 0)
    assert _retained_files(evidence["summary_path"]) == expected
    [row] = [row for row in result["artifacts"] if row["kind"] == "named_evidence_manifest"]
    assert row["path"] == evidence["summary_path"] and row["files"] == 2 and row.get("sha256")
    witness = json.loads(pathlib.Path(evidence["summary_path"]).read_text(encoding="utf-8"))["witness"]
    stamps = {path: path.lstat().st_mtime_ns for path in (pathlib.Path(evidence["summary_path"]).parent / "files").rglob("*")}
    finalize_task_artifacts(parent, {**task, **read_result(parent, task["id"])})  # the copy is unchanged
    again = json.loads((base / "workspace_patch.json").read_text(encoding="utf-8"))["named_evidence"]
    assert again["summary_path"] == evidence["summary_path"] and _retained_files(again["summary_path"]) == expected
    assert json.loads(pathlib.Path(again["summary_path"]).read_text(encoding="utf-8"))["witness"] == witness
    assert {path: path.lstat().st_mtime_ns for path in (pathlib.Path(again["summary_path"]).parent / "files").rglob("*")} == stamps
    assert len(list(base.glob("**/named_evidence*"))) == 1  # one copy, never two
    assert [row["kind"] for row in read_result(parent, task["id"])["artifacts"]].count("named_evidence_manifest") == 1



def test_a_baseline_tracked_path_under_the_evidence_name_stays_product_and_is_not_retained(tmp_path):
    """A path the recorded baseline holds there (Git, or a supplied ``file_baseline``) is the project's own:
    edited, it stays in the patch; only a file new since the baseline is evidence (astra R3's reverse test)."""
    from hashlib import sha256

    parent = tmp_path / "data"
    parent.mkdir()
    repo, task, expected = _evidence_copy(tmp_path, tracked_evidence=True)
    (repo / ".review-evidence" / "keep.txt").write_text("the project's own file, edited\n", encoding="utf-8")
    (repo / ".gitignore").write_text("*.csv\n", encoding="utf-8")
    _git(repo, "add", ".gitignore")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "ignore csv")
    task["metadata"]["workspace_preflight"]["git"]["head"] = _git(repo, "rev-parse", "HEAD")
    before = b"a,b\n1,2\n"
    (repo / ".review-evidence" / "supplied.csv").write_bytes(before)  # a copied input under the evidence name
    supplied = {"kind": "file", "size": len(before), "sha256": sha256(before).hexdigest(), "mode": 0o644}
    task["metadata"]["file_baseline"] = {".review-evidence/supplied.csv": supplied}
    (repo / ".review-evidence" / "supplied.csv").write_bytes(before + b"3,4\n")
    write_task_result(parent, task["id"], "completed", workspace_root=str(repo), artifact_status="finalizing")
    finalize_task_artifacts(parent, task)
    base = task_artifacts_dir(parent, task["id"])
    manifest = json.loads((base / "workspace_patch.json").read_text(encoding="utf-8"))
    assert ".review-evidence/keep.txt" in manifest["tracked_changed"]
    assert {row["path"] for row in manifest["untracked_excluded"]} == set(expected)
    assert [row["path"] for row in manifest["file_output_changes"]] == [".review-evidence/supplied.csv"]
    patch = (base / "workspace.patch").read_text(encoding="utf-8")
    assert "edited" in patch and "safe-test-evidence" not in patch
    assert _retained_files(manifest["named_evidence"]["summary_path"]) == expected  # neither product path is evidence


def test_a_failed_evidence_retention_keeps_the_files_in_the_capture(tmp_path, monkeypatch):
    """Never zero copies: when the folder cannot be retained, its files ride the patch and the outputs as before,
    and the manifest says why."""
    from ouroboros import delegate_named_evidence

    parent = tmp_path / "data"
    parent.mkdir()
    repo, task, expected = _evidence_copy(tmp_path)

    def refused(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(delegate_named_evidence, "retain_named_evidence", refused)
    write_task_result(parent, task["id"], "completed", workspace_root=str(repo), artifact_status="finalizing")
    finalize_task_artifacts(parent, task)
    result = read_result(parent, task["id"])
    base = task_artifacts_dir(parent, task["id"])
    manifest = json.loads((base / "workspace_patch.json").read_text(encoding="utf-8"))
    assert manifest["named_evidence"]["status"] == "capture_failed" and "No space left" in manifest["named_evidence"]["error"]
    assert ".review-evidence/safe-test-evidence/run-1/result.json" in manifest["untracked_included"]
    assert ".review-evidence/safe-test-evidence/run-1/trace.bin" in [row["path"] for row in manifest["file_output_changes"]]
    assert "named_evidence_manifest" not in [row["kind"] for row in result["artifacts"]]
    assert not list(base.glob("**/named_evidence*")) and not list(base.glob("**/.named_evidence*"))


def test_a_direct_folders_evidence_folder_is_retained_once_beside_its_direct_capture(tmp_path):
    """#2711 for an ordinary folder (no Git): its direct capture retains the session's new ``.review-evidence/``
    files once, as a copy's capture does, while a supplied ``file_baseline`` path there stays the folder's own;
    a folder with no new evidence retains nothing, and an unchanged one is not copied again."""
    from hashlib import sha256

    parent, folder = tmp_path / "data", tmp_path / "folder"
    (folder / ".review-evidence").mkdir(parents=True)
    parent.mkdir()
    before = b"a,b\n1,2\n"
    (folder / ".review-evidence" / "supplied.csv").write_bytes(before)  # a copied input under the evidence name
    supplied = {"kind": "file", "size": len(before), "sha256": sha256(before).hexdigest(), "mode": 0o644}
    task = {"id": "task-direct", "workspace_root": str(folder), "metadata": {"file_baseline": {".review-evidence/supplied.csv": supplied}}}
    write_task_result(parent, task["id"], "completed", workspace_root=str(folder), artifact_status="finalizing")
    finalize_task_artifacts(parent, task)
    base = task_artifacts_dir(parent, task["id"])
    manifest = json.loads((base / "workspace_patch.json").read_text(encoding="utf-8"))
    assert manifest["capture_kind"] == "directory_direct" and "named_evidence" not in manifest
    assert "named_evidence_manifest" not in [row["kind"] for row in read_result(parent, task["id"])["artifacts"]]
    expected = {".review-evidence/safe-test-evidence/run-1/result.json": b'{"returncode": 0}\r\n'}
    for name, payload in expected.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(payload)
    finalize_task_artifacts(parent, {**task, **read_result(parent, task["id"])})
    manifest = json.loads((base / "workspace_patch.json").read_text(encoding="utf-8"))
    evidence = manifest["named_evidence"]
    assert manifest["capture_kind"] == "directory_direct" and (evidence["status"], evidence["files"]) == ("retained", 1)
    assert _retained_files(evidence["summary_path"]) == expected  # the supplied path is no evidence
    assert [row["kind"] for row in read_result(parent, task["id"])["artifacts"]].count("named_evidence_manifest") == 1
    assert (folder / ".review-evidence" / "supplied.csv").read_bytes() == before and (folder / next(iter(expected))).is_file()
    finalize_task_artifacts(parent, {**task, **read_result(parent, task["id"])})  # the folder is unchanged
    assert json.loads((base / "workspace_patch.json").read_text(encoding="utf-8"))["named_evidence"]["summary_path"] == evidence["summary_path"]
    assert len(list(base.glob("**/named_evidence*"))) == 1  # one copy, never two
    assert [row["kind"] for row in read_result(parent, task["id"])["artifacts"]].count("named_evidence_manifest") == 1
    time.sleep(0.05)  # a later task on the same folder starts after the first one's files were written
    later = {"id": "task-later", "workspace_root": str(folder), "started_at": utc_now_iso()}
    time.sleep(0.05)
    (folder / ".review-evidence" / "later.txt").write_bytes(b"mine\n")
    write_task_result(parent, later["id"], "completed", workspace_root=str(folder), artifact_status="finalizing")
    finalize_task_artifacts(parent, later)
    mine = json.loads((task_artifacts_dir(parent, later["id"]) / "workspace_patch.json").read_text(encoding="utf-8"))["named_evidence"]
    assert _retained_files(mine["summary_path"]) == {".review-evidence/later.txt": b"mine\n"}, "the first task's evidence stays its own"


def _task_start(clock):
    """A task's ``started_at`` after every file written before this call and at or before every file written after
    it, as the product orders them (``workspace_file_outputs._changed_before``: changed before the start when
    ``max(st_ctime_ns, st_mtime_ns)`` is below it). Neither call order nor a pause of assumed length decides that:
    the wall clock and file stamps tick on their own (CPython <= 3.12 reads the wall clock at Windows' ~15.6 ms
    system tick, so a start read just after a write can lie below its stamp; Linux stamps files by the jiffy, so a
    file written just after a start can lie below it). A file just made in ``clock``, outside the folder under
    capture, stands for the files on either side."""
    def written_now():
        handle, name = tempfile.mkstemp(dir=clock)
        os.close(handle)
        info = os.lstat(name)
        return max(info.st_ctime_ns, info.st_mtime_ns)

    def start_ns(started_at):  # as workspace_file_outputs._direct_named_evidence reads it
        return int(datetime.fromisoformat(started_at.replace("Z", "+00:00")).timestamp() * 1e9)

    earlier, deadline = written_now(), time.monotonic() + 5
    started_at = utc_now_iso()
    while start_ns(started_at) <= earlier:
        if time.monotonic() >= deadline:
            raise TimeoutError("the wall clock never passed the files written before the start")
        time.sleep(0.001)
        started_at = utc_now_iso()
    while written_now() < start_ns(started_at):
        if time.monotonic() >= deadline:
            raise TimeoutError("a file written after the start still reads as written before it")
        time.sleep(0.001)
    return started_at


@pytest.mark.parametrize("where", ["root", "entry"])
def test_a_direct_folders_evidence_junction_is_named_and_never_listed(tmp_path, monkeypatch, where):
    """Windows lists a junction as a folder, and ``os.walk`` enters it. A direct capture finds one made in the folder's
    ``.review-evidence/`` by its own lstat and never lists its target: retention records the gap beside the task's new
    ordinary file, while a supplied baseline path and an earlier task's file stay out. A later task finds nothing new
    behind the entry junction it did not make although its target changed; a root junction is named again."""
    from hashlib import sha256

    from tests.test_delegated_verification_scratch import _Junctions, _listed, _through

    parent, folder, outside, clock = tmp_path / "data", tmp_path / "folder", tmp_path / "outside", tmp_path / "clock"
    parent.mkdir()
    folder.mkdir()
    clock.mkdir()
    (outside / "nested").mkdir(parents=True)
    (outside / "nested" / "marker.log").write_bytes(b"not this folder's\n")
    supplied = b"a,b\n1,2\n"
    baseline = {".review-evidence/supplied.csv": {"kind": "file", "size": len(supplied),
                                                   "sha256": sha256(supplied).hexdigest(), "mode": 0o644}}
    if where == "entry":
        (folder / ".review-evidence" / "run-1").mkdir(parents=True)
        (folder / ".review-evidence" / "earlier.log").write_bytes(b"an earlier task's\n")
        (folder / ".review-evidence" / "supplied.csv").write_bytes(supplied)
    task = {"id": "task-direct", "workspace_root": str(folder), "started_at": _task_start(clock),
            "metadata": {"file_baseline": baseline}}
    if where == "root":
        link, files = folder / ".review-evidence", {}
    else:
        (folder / ".review-evidence" / "run-1" / "check.log").write_bytes(b"ran the checks\r\n")
        link, files = folder / ".review-evidence" / "linked-dir", {".review-evidence/run-1/check.log": b"ran the checks\r\n"}
    changes = _Junctions(monkeypatch).make(outside, link)
    listed, gap = _listed(monkeypatch), {"path": link.relative_to(folder).as_posix(), "reason": "evidence_symlink"}
    for current in (task, {"id": "task-later", "workspace_root": str(folder), "started_at": _task_start(clock)}):
        if current is not task:
            (changes / "added.log").write_bytes(b"new behind the junction\n")
        write_task_result(parent, current["id"], "completed", workspace_root=str(folder), artifact_status="finalizing")
        finalize_task_artifacts(parent, current)
        manifest = json.loads((task_artifacts_dir(parent, current["id"]) / "workspace_patch.json").read_text(encoding="utf-8"))
        if current is not task and where == "entry":
            assert "named_evidence" not in manifest, "nothing new: the junction is the earlier task's, its target none"
        else:
            assert "named_evidence" in manifest, "the junction was not named"
            summary = json.loads(pathlib.Path(manifest["named_evidence"]["summary_path"]).read_text(encoding="utf-8"))
            assert summary["gaps"] == [gap] and _retained_files(summary["summary_path"]) == (files if current is task else {})
        assert _through(listed, link) == [], "its target was listed"


def test_machine_patch_ignores_a_projects_textconv_driver(tmp_path):
    """A project may render a binary type for people through ``diff.<driver>.textconv``; the patch
    a parent applies must still carry the bytes, so `git apply --binary` restores the child's file."""
    from ouroboros.workspace_patch_capture import write_workspace_patch_artifacts

    project = tmp_path / "project"
    repository(project, unborn=True)
    table = project / "table.dat"
    before, after = b"\0\x0a\x01abc", b"\0\x0b\x02def"
    table.write_bytes(before)
    (project / ".gitattributes").write_text("*.dat diff=octets\n", encoding="utf-8")
    _git(project, "config", "diff.octets.textconv", "od -An -tx1")
    _git(project, "add", ".")
    _git(project, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base")
    table.write_bytes(after)
    assert "00 0b 02" in " ".join(_git(project, "diff").split()), "the driver is live: a person's diff shows its rendering"
    _, receipt = write_workspace_patch_artifacts(project, tmp_path / "result", task={"id": "child"})
    assert receipt["status"] == "ready_with_changes"
    table.write_bytes(before)
    applied = subprocess.run(["git", "apply", "--binary", str(tmp_path / "result" / "workspace.patch")],
                             cwd=project, capture_output=True, text=True)
    assert applied.returncode == 0 and table.read_bytes() == after, applied.stderr


@pytest.mark.parametrize("activity", ["quiet", "touch", "append"])
def test_public_patch_survives_benign_build_activity(tmp_path, monkeypatch, activity):
    import os
    from ouroboros import config, workspace_patch_capture as capture

    copy, task, _ = _evidence_copy(tmp_path)
    public = copy / "feature.py"
    before = public.stat()
    classify = capture.untracked_binary_verdicts
    monkeypatch.setattr(config, "load_settings", lambda **kw: {"OPENAI_API_KEY": "unused-fixture-value"})

    def during_capture(*args, **kwargs):
        if activity == "touch":
            os.utime(public, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
        elif activity == "append":
            with public.open("a", encoding="utf-8") as stream:
                stream.write("# build complete\\n")
        return classify(*args, **kwargs)

    monkeypatch.setattr(capture, "untracked_binary_verdicts", during_capture)
    out = tmp_path / "out"
    capture.write_workspace_patch_artifacts(copy, out, task=task)
    assert b"feature.py" in (out / "workspace.patch").read_bytes()


@pytest.mark.parametrize("directory", ["node_modules", "__pycache__"])
def test_excluded_path_is_never_opened_for_a_product_patch(tmp_path, monkeypatch, directory):
    from ouroboros import config, review_checking, workspace_patch_capture as capture

    copy, task, _ = _evidence_copy(tmp_path)
    path = copy / directory / "generated.data"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"build output")
    monkeypatch.setattr(config, "load_settings", lambda **kw: {"OPENAI_API_KEY": "unused-fixture-value"})
    open_regular = review_checking._open_regular

    def checked_open(candidate):
        assert candidate != path, "excluded build output must never be scanned for credentials"
        return open_regular(candidate)

    monkeypatch.setattr(review_checking, "_open_regular", checked_open)
    out = tmp_path / "out"
    capture.write_workspace_patch_artifacts(copy, out, task=task)
    assert b"feature.py" in (out / "workspace.patch").read_bytes()


# --- #3747: the untracked files' diffs come from one Git call, byte for byte the per-file command's ---

def _per_file_patch(root, rels, *, before=0):
    """The loop the capture ran until #3747: one ``git diff --no-index`` per untracked path, a separator before each
    once any bytes precede it."""
    from ouroboros.git_observation import host_git_env

    pieces, total = [], before
    for rel in rels:
        if total:
            pieces.append(b"\n")
            total += 1
        done = subprocess.run(["git", "diff", "--no-index", "--binary", "--no-ext-diff", "--no-textconv", "--no-color",
                               "--", os.devnull, rel], cwd=root, capture_output=True, env=host_git_env())
        assert done.returncode in (0, 1), done.stderr
        pieces.append(done.stdout)
        total += len(done.stdout)
    return b"".join(pieces)


def _loose_objects(repo):
    return {path.parent.name + path.name for path in (repo / ".git" / "objects").glob("??/*")}


_EMPTY_BLOB = "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"  # the one object ``add -N`` may write


def _many_objects(repo, count=16400):
    """A store large enough (16 384+ objects) that Git abbreviates object names to 8 hex digits, as the per-file
    command does in an ordinary repository."""
    stream = b"".join(b"blob\ndata %d\n%d\n\n" % (len(b"%d\n" % number), number) for number in range(count))
    subprocess.run(["git", "fast-import", "--quiet"], cwd=repo, input=stream, check=True, capture_output=True)


def _untracked_shapes(root):
    """Every shape the batched diff must print as the per-file command did; returns the entries that command keeps
    (a link, a link to a folder, an untracked nested repository), which an index diff would read otherwise."""
    files = {".gitattributes": b"*.txt text eol=lf\n*.dat filter=upper\n", "text.md": b"one\ntwo\n", "empty": b"",
             "blob.bin": bytes(range(256)) * 4, "run.sh": b"#!/bin/sh\ntrue\n", "a b  c.md": b"spaces\n",
             "naïve-файл.md": b"utf-8\n", "crlf.txt": b"one\r\ntwo\r\n",
             "cleaned.dat": b"lower case\n", "new/deep/file.md": b"deep\n", "tail.md": b"no newline"}
    if os.name != "nt":  # illegal in Win32 file names
        files["odd\nname"] = b"newline in the name\n"
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    (root / "run.sh").chmod(0o755)
    kept = ["vendor/"]
    repository(root / "vendor", unborn=True)  # listed as "vendor/"; the per-file command prints nothing for it
    if os.name != "nt":
        os.symlink("text.md", root / "link")
        os.symlink("new", root / "folder-link")  # the per-file command follows it and compares folder-link/null
        kept += ["link", "folder-link"]
    return kept


@pytest.mark.parametrize("setup", ["base", "unborn", "filemode_false", "mnemonic_prefix", "sparse_index", "large_store",
                                   "workspace_below_top", "ambiguous_prefixes"])
def test_untracked_diffs_from_one_git_call_keep_the_per_file_bytes(tmp_path, setup):
    """Text, empty, binary, executable, link, spaced/non-ASCII/newline names, CRLF under a text attribute, a clean
    filter, a nested folder: the bytes the per-file loop wrote, from one index diff, separators included, and no
    content blob in the project's object store; in a sparse-index repository too (Git crashes reading the private
    index as a sparse one) and with 8-hex object names. Links, a link to a folder and a nested repository keep the
    per-file command (it follows the folder link; it prints nothing for either folder). Below the worktree's top,
    where an attribute above the workspace and the store's size change what that command prints by Git version,
    every path keeps it."""
    from ouroboros import workspace_patch_capture as capture

    repo = repository(tmp_path / "repo", unborn=setup == "unborn")
    git(repo, "config", "filter.upper.clean", "tr a-z A-Z")
    if setup == "filemode_false":
        git(repo, "config", "core.filemode", "false")
    if setup == "mnemonic_prefix":  # the per-file command prints 1/ and 2/ here, an index diff i/ and w/
        git(repo, "config", "diff.mnemonicPrefix", "true")
    if setup == "sparse_index":
        git(repo, "sparse-checkout", "init", "--cone", "--sparse-index")
        git(repo, "sparse-checkout", "set", "new")
    if setup == "large_store":
        _many_objects(repo)
    if setup == "workspace_below_top":  # attributes above the workspace: what the per-file command reads differs by Git
        (repo / ".gitattributes").write_bytes(b"* text=auto\n*.dat ident\n")
    if setup == "ambiguous_prefixes":  # a header that splits two ways ("x- " and "y- ") cannot name its paths
        git(repo, "config", "diff.srcPrefix", "x- ")
        git(repo, "config", "diff.dstPrefix", "y- ")
    root = repo / "work" if setup == "workspace_below_top" else repo
    root.mkdir(exist_ok=True)
    kept = _untracked_shapes(root)
    if setup == "workspace_below_top":  # a CRLF file no workspace-level rule covers: batched, the top's text=auto shows
        (root / "win.md").write_bytes(b"a\r\nb\r\n")
    rels = capture._git_path_list(["git", "ls-files", "-z", "--others", "--exclude-standard"], root)
    stored = _loose_objects(repo)
    expected = _per_file_patch(root, rels, before=len(b"tracked"))
    errors, diagnostics = [], []
    with tempfile.TemporaryFile() as patch:
        patch.write(b"tracked")
        total, unprinted = capture._append_untracked_patches(root, rels, patch, len(b"tracked"), errors=errors,
                                                             diagnostics=diagnostics)
        patch.seek(0)
        written = patch.read()
    assert errors == [] and written == b"tracked" + expected and total == len(written)
    assert sorted(unprinted) == sorted({"vendor/", "folder-link"} & set(rels))  # and these the patch does not hold
    assert b"GIT binary patch" in expected and (b"new file mode 100755" in expected or os.name == "nt")
    if setup == "large_store":
        assert re.search(rb"\nindex 0{8}\.\.[0-9a-f]{8}", expected), "the row abbreviates to 8 hex digits"
    commands = [row.get("command", []) for row in diagnostics if "command" in row]
    per_file = sorted(command[-1] for command in commands if "--no-index" in command)
    if setup in ("workspace_below_top", "ambiguous_prefixes"):
        assert per_file == sorted(rels) and [row["reason"] for row in diagnostics if "reason" in row] == [
            "untracked_patch_batch_unavailable"], diagnostics
    else:
        assert per_file == sorted(kept)
        assert len([command for command in commands if "--ita-invisible-in-index" in command]) == 1
        assert len(commands) == 1 + len(kept), diagnostics
    assert _loose_objects(repo) - stored <= {_EMPTY_BLOB}


def test_a_capture_diffs_its_untracked_files_in_one_git_call(tmp_path):
    """The capture's own patch: the tracked diff, then the untracked files' bytes from one batched command and no
    per-file ``--no-index`` process (the loop that kept #3747's parent waiting 316 s)."""
    repo = repository(tmp_path / "repo")
    (repo / "tracked.md").write_bytes(b"old\n")
    commit(repo)
    (repo / "tracked.md").write_bytes(b"new\n")
    for number in range(12):
        (repo / "src" / f"part-{number}").mkdir(parents=True)
        (repo / "src" / f"part-{number}" / "module.py").write_text(f"VALUE = {number}\n", encoding="utf-8")
    _, manifest = write_workspace_patch_artifacts(repo, tmp_path / "out", task={})
    assert manifest["status"] == ARTIFACT_STATUS_READY_WITH_CHANGES, manifest["errors"]
    assert len(manifest["untracked_included"]) == 12
    tracked = git(repo, "diff", "--binary", "--no-ext-diff", "--no-textconv", "--no-color", manifest["base_ref"], "--")
    patch = (tmp_path / "out" / "workspace.patch").read_bytes()
    assert patch == tracked + _per_file_patch(repo, manifest["untracked_included"], before=len(tracked))
    commands = [row["command"] for row in manifest["diagnostics"] if "command" in row]
    assert not [command for command in commands if "--no-index" in command], "the per-file loop is back"
    assert len(commands) == 2 and "--ita-invisible-in-index" in commands[1], commands


def test_a_file_deleted_after_its_intent_to_add_keeps_the_per_file_answer(tmp_path, monkeypatch):
    """A file removed between ``add -N`` and the diff reads as removed there; the per-file command answers for it
    (nothing, for a path it cannot open), never a deletion of a file the target never had."""
    from ouroboros import workspace_patch_capture as capture

    root = repository(tmp_path / "repo")
    rels = ["a.md", "b.md", "c.md"]
    for rel in rels:
        (root / rel).write_text(f"{rel}\n", encoding="utf-8")
    run_git = capture._git_bytes

    def remove_after_add(cmd, cwd, **options):
        output = run_git(cmd, cwd, **options)
        if "add" in cmd:
            (root / "b.md").unlink()
        return output

    monkeypatch.setattr(capture, "_git_bytes", remove_after_add)
    errors, diagnostics = [], []
    with tempfile.TemporaryFile() as patch:
        capture._append_untracked_patches(root, rels, patch, 0, errors=errors, diagnostics=diagnostics)
        patch.seek(0)
        written = patch.read()
    assert errors == [] and written == _per_file_patch(root, rels)
    assert b"deleted file" not in written and b"b.md" not in written
    assert [row["command"][-1] for row in diagnostics if "--no-index" in row.get("command", [])] == ["b.md"]


def test_a_failed_batched_diff_leaves_every_path_to_the_per_file_command(tmp_path, monkeypatch):
    """A batched diff that fails (or crashes) is never a new failure: its partial output is dropped, an advisory row
    names it, and every untracked path keeps the per-file command, so the capture publishes what the loop did."""
    from ouroboros import workspace_patch_capture as capture

    repo = repository(tmp_path / "repo")
    (repo / "a.md").write_text("a\n", encoding="utf-8")
    (repo / "b.md").write_text("b\n", encoding="utf-8")
    append = capture._append_git_output

    def failing_batch(cmd, cwd, fh, **options):
        if "--ita-invisible-in-index" in cmd:
            fh.write(b"diff --git a/a.md b/a.md\npartial")
            return append([*cmd, "--no-such-option"], cwd, fh, **options)
        return append(cmd, cwd, fh, **options)

    monkeypatch.setattr(capture, "_append_git_output", failing_batch)
    _, manifest = capture.write_workspace_patch_artifacts(repo, tmp_path / "out", task={})
    assert manifest["status"] == ARTIFACT_STATUS_READY_WITH_CHANGES and manifest["errors"] == [], manifest["errors"]
    [advisory] = [row for row in manifest["diagnostics"] if row.get("reason") == "untracked_patch_batch_unavailable"]
    assert advisory["advisory"] and "--ita-invisible-in-index" in advisory["detail"]
    assert sorted(row["command"][-1] for row in manifest["diagnostics"] if "--no-index" in row.get("command", [])) == [
        "a.md", "b.md"]
    assert (tmp_path / "out" / "workspace.patch").read_bytes() == _per_file_patch(repo, ["a.md", "b.md"])


@pytest.mark.skipif(os.name == "nt", reason="an 8.3 short name on Windows")
def test_a_name_add_refuses_leaves_every_path_to_the_per_file_command(tmp_path):
    """``add`` refuses a name Git protects (``git~1``) that the listing still shows: an advisory row, every path by
    the per-file command, the same bytes, no error."""
    from ouroboros import workspace_patch_capture as capture

    root = repository(tmp_path / "repo")
    for rel in ("a.md", "git~1", "z.md"):
        (root / rel).write_text(f"{rel}\n", encoding="utf-8")
    rels = capture._git_path_list(["git", "ls-files", "-z", "--others", "--exclude-standard"], root)
    assert "git~1" in rels
    errors, diagnostics = [], []
    with tempfile.TemporaryFile() as patch:
        capture._append_untracked_patches(root, rels, patch, 0, errors=errors, diagnostics=diagnostics)
        patch.seek(0)
        written = patch.read()
    assert errors == [] and written == _per_file_patch(root, rels)
    assert [row["reason"] for row in diagnostics if "reason" in row] == ["untracked_patch_batch_unavailable"]
    assert sorted(row["command"][-1] for row in diagnostics if "--no-index" in row.get("command", [])) == sorted(rels)
