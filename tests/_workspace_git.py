"""Git repositories for native workspace capture and integration tests, copied from the run's Git worlds.

The plain Git repository a test starts from, unborn or with one empty commit, is a world of its own
(tests/_worlds.py): ``git_repository(tmp_path / name)`` copies it, where ``git init`` and a commit cost two processes.
A repository whose files are fixed is a world too: its build lays it with ``git_repository`` and ``world_git``, and
each test copies it with ``clone_repository``.
"""
import functools
import json
import os
import subprocess
from pathlib import Path

from tests._worlds import clone, world

FIXTURE_AUTHOR = ("user.name=Fixture", "user.email=fixture@example.invalid")


def git(root, *args, env=None):
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, env=env).stdout


def _git_environment() -> dict[str, str]:
    """The run's environment without a test's own Git state (``GIT_DIR``, an author, a date): the first consumer's
    fixtures set it before the build. Configuration stays what tests/conftest.py gives every test: none."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    return env


def _lay_git_repository(folder: Path, *, unborn: bool, identity: bool) -> None:
    env = _git_environment()
    # no sample hooks: a test that wants hooks brings its own template
    git(folder, "init", "-q", "--template=", "-b", "master", env=env)
    if identity:
        for setting in FIXTURE_AUTHOR:
            git(folder, "config", *setting.split("=", 1), env=env)
    if not unborn:
        git(folder, "-c", FIXTURE_AUTHOR[0], "-c", FIXTURE_AUTHOR[1], "-c", "commit.gpgsign=false",
            "commit", "-q", "--allow-empty", "-m", "base", env=env)
    # The world serves the whole run: a stub of subprocess.run in place at the first build fails here, in its own test.
    if not (folder / ".git" / "HEAD").is_file():
        raise RuntimeError("no repository was laid: something stood in for git during the build")


def git_repository(destination: Path, *, unborn: bool = False, identity: bool = False) -> Path:
    """A private Git repository at ``destination``, which must not exist: one empty commit ``base`` by the fixture's
    author on ``master``, or ``unborn``. ``identity`` keeps that author in its configuration for the test's own
    commits. ``master`` is what ``git init`` names a branch where no configuration says otherwise, as in tests.
    Its index holds no entry, so a copy is clean as it lands and needs no Git index refresh. The copy itself is
    ``clone``'s: clonefile on macOS, one ``cp --reflink=auto`` process on Linux, copytree on Windows."""
    key = f"git-{'unborn' if unborn else 'base'}{'-identity' if identity else ''}"
    build = functools.partial(_lay_git_repository, unborn=unborn, identity=identity)
    return clone(world(key, build), destination)


def current_store_files() -> dict[str, bytes]:
    """A commit with every store and both format markers that this body reads."""
    from ouroboros.dialogue_store import THREAD_FORMAT
    from ouroboros.task_source_store import OBSERVABILITY_BLOB_CATEGORY

    return {
        "ouroboros/store.py": b"# facts\n",
        "ouroboros/store_bindings.py": b"# bindings\n",
        "ouroboros/usage_store.py": b"# usage\n",
        "ouroboros/evidence_packs.py": b"# packs\n",
        "ouroboros/dialogue_store.py": f"THREAD_FORMAT = {THREAD_FORMAT!r}\n".encode(),
        "ouroboros/task_source_store.py": f"OBSERVABILITY_BLOB_CATEGORY = {OBSERVABILITY_BLOB_CATEGORY!r}\n".encode(),
    }


def stub_switch_target(monkeypatch, changes=None):
    """Model a complete local tree and report each read. None denotes an absent path."""
    from ouroboros import store_switch

    reads = []
    files = {
        **current_store_files(),
        "BIBLE.md": b"constitution\n",
        "ouroboros/consciousness_transitions.py": b"# wake chain\n",
        "ouroboros/delegate_restart_records.py": b"# restart records\n",
        "supervisor/state_initialization.py": b"def accept_runtime_reset(): pass\n",
        **(changes or {}),
    }

    def read(repo, sha, paths):
        paths = tuple(paths)
        reads.append((repo, sha, paths))
        return {path: files.get(path) for path in paths}

    monkeypatch.setattr(store_switch, "read_target_files", read)
    return reads


def restart_checkout(root: Path, monkeypatch) -> Path:
    """One current checkout, data root and restart transaction for this simulated process."""
    import server
    from ouroboros import server_restart
    from supervisor import git_ops

    repo = git_repository(root / "restart-repo", unborn=True)
    # Bindings without the facts store belong to an older body and would fence new binds.
    (repo / "ouroboros").mkdir()
    for path, marker in current_store_files().items():
        (repo / path).write_bytes(marker)
    commit(repo)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", root)
    monkeypatch.setattr(server_restart, "DATA_DIR", root)
    monkeypatch.setattr(server, "_planned_delegate_restart_transaction_id", "")
    return repo


def _subcommand(args):
    """The git subcommand of ``args``: the first word that is no option (``-c``/``-C`` take a value)."""
    words = iter(args)
    for word in words:
        if word in ("-c", "-C"):
            next(words, None)
        elif not word.startswith("-"):
            return word
    return None


def world_git(root, *args):
    """``git`` in a world's build: the first consumer's own Git state (``GIT_*``, system and global
    configuration) stays out of these build commands; HOME, XDG and TZ are inherited from the caller.
    The world serves the whole run, so a ``commit`` after which HEAD names no commit, because something stood in
    for git at the first build, fails in that test instead of publishing an unborn tree."""
    env = _git_environment()
    out = git(root, *args, env=env)
    if _subcommand(args) == "commit":
        head = git(root, "rev-parse", "--verify", "-q", "HEAD^{commit}", env=env).strip()
        if len(head) not in (40, 64) or head.strip(b"0123456789abcdef"):
            raise RuntimeError("no commit was laid: something stood in for git during the build")
    return out


def repository(root, *, unborn=False):
    """One empty commit ``base`` by Fixture, or ``unborn``."""
    return git_repository(root, unborn=unborn)


def seeded_repository(path, files):
    """One root commit ``fixture`` holding ``files``, over the unborn world that keeps Fixture as the author the
    tests' own later commits read: one world for every file set."""
    git_repository(path, unborn=True, identity=True)
    for name, content in files.items():
        (path / name).write_bytes(content)
    git(path, "add", "-A")
    git(path, "commit", "-qm", "fixture")
    return path


def commit(root):
    git(root, "add", ".")
    git(root, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-m", "files")
    return git(root, "rev-parse", "HEAD").decode().strip()


def capture_manifest_fields(monkeypatch, *, omit=(), **fields):
    """Choose the fixture's manifest fields before the Git writer measures its published bytes."""
    from ouroboros import workspace_patch_capture

    write_json = workspace_patch_capture.atomic_write_json

    def write_manifest(path, manifest, **options):
        for key in omit:
            manifest.pop(key, None)
        manifest.update(fields)
        return write_json(path, manifest, **options)

    monkeypatch.setattr(workspace_patch_capture, "atomic_write_json", write_manifest)


def publish_capture(drive, task, *, ending="completed"):
    """Finish the child and read the manifest at the address its finalizer published."""
    from ouroboros.headless import finalize_task_artifacts
    from ouroboros.task_results import write_task_result

    write_task_result(drive, task["id"], ending, **{k: v for k, v in task.items() if k != "id"})
    records = finalize_task_artifacts(drive, task)
    [path] = [Path(row["path"]) for row in records if row["kind"] == "workspace_patch_manifest"]
    return path.parent, json.loads(path.read_bytes())


RECOVERY_LITERAL = r"same\path"
RECOVERY_BYTES = b"new\x00image"
RECOVERY_BASE = {RECOVERY_LITERAL: b"old\x00image", "code.txt": b"before\n"}
RECOVERY_CASE_NAME = r"Same\path"
RECOVERY_ALIAS_CASES = {"alias", "restored_alias", "ambiguous_disjoint", "ambiguous_overlap"}
RECOVERY_READER_REFUSALS = {
    "exact": "INTEGRATE_RECOVERY_PATH_OVERLAP",
    "alias": "INTEGRATE_RECOVERY_PATH_OVERLAP",
    "restored_alias": "INTEGRATE_RECOVERY_PATH_OVERLAP",
    "ambiguous_overlap": "INTEGRATE_RECOVERY_PATH_UNVERIFIABLE",
    "unverifiable": "INTEGRATE_RECOVERY_PATH_UNVERIFIABLE",
}


def recovery_reader_target(path, case):
    indexed = RECOVERY_CASE_NAME if case in RECOVERY_ALIAS_CASES | {"distinct", "hardlink"} else RECOVERY_LITERAL
    files = {
        indexed: RECOVERY_BASE[RECOVERY_LITERAL], "code.txt": RECOVERY_BASE["code.txt"],
    }
    if case == "regular_parent":
        files["out"] = b"owner file\n"
    target = seeded_repository(path, files).resolve()
    if indexed != RECOVERY_LITERAL:
        insensitive = (target / RECOVERY_LITERAL).is_file()
        if insensitive != (case in RECOVERY_ALIAS_CASES):
            import pytest

            pytest.skip(f"{case} requires a {'case-insensitive' if case in RECOVERY_ALIAS_CASES else 'case-sensitive'} directory")
        assert set(os.listdir(target)) & {indexed, RECOVERY_LITERAL} == {indexed}
        git(target, "config", "core.ignorecase", "true" if insensitive else "false")
    return target, indexed


def prepare_recovery_reader_target(target, indexed, case, monkeypatch):
    if case == "distinct":
        (target / RECOVERY_LITERAL).write_bytes(RECOVERY_BYTES)
    elif case == "hardlink":
        os.link(target / indexed, target / RECOVERY_LITERAL)
        assert (target / indexed).samefile(target / RECOVERY_LITERAL)
    elif case in {"ambiguous_disjoint", "ambiguous_overlap"}:
        os.link(target / indexed, target / "backup.bin")
        assert RECOVERY_LITERAL not in os.listdir(target)
        assert (target / RECOVERY_LITERAL).samefile(target / "backup.bin")
    elif case == "unverifiable":
        from ouroboros.confined_files import ConfinedDirectory, confined_directory

        with confined_directory(target) as held:
            target_id = held.revision()[:2]
        entries = ConfinedDirectory.entries

        def unreadable(directory, *, include_links=False):
            if directory.revision()[:2] == target_id:
                raise PermissionError("injected target directory listing failure")
            return entries(directory, include_links=include_links)

        monkeypatch.setattr(ConfinedDirectory, "entries", unreadable)
    if case in {"hardlink", "ambiguous_disjoint", "ambiguous_overlap"}:
        # link(2) changes ctime. Let Git refresh stat data before the byte-for-byte index check.
        git(target, "update-index", "--refresh")


def restore_recovery_at_git_lock(target, indexed, monkeypatch):
    """The previous holder's rollback restores the preimage before the new reader owns the lock."""
    from ouroboros.tools import git as git_tools

    entry = target / indexed
    parked = target.with_name(target.name + "-rollback-preimage")
    acquire = git_tools._acquire_git_lock
    entry.rename(parked)
    assert not entry.exists() and not (target / RECOVERY_LITERAL).exists()

    def acquire_after_restore(ctx, *args, repo_dir=None, **kwargs):
        lock = acquire(ctx, *args, repo_dir=repo_dir, **kwargs)
        try:
            if repo_dir == target and parked.exists():
                parked.rename(entry)
        except BaseException:
            git_tools._release_git_lock(lock)
            raise
        return lock

    monkeypatch.setattr(git_tools, "_acquire_git_lock", acquire_after_restore)
    return parked


def saved_recovery_capture(source, folder, *, overlap, workspace_copy=None, indexed=RECOVERY_LITERAL,
                           regular_parent=False, code_only=False):
    """Build the old on-disk capture with Git's literal deletion, without today's patch writer."""
    from ouroboros.headless import _file_artifact
    from ouroboros.utils import atomic_write_json
    from ouroboros.workspace_file_outputs import (
        UNAPPLIED_FILE_ARTIFACT, retain_unapplied_file,
    )

    folder.mkdir(parents=True, exist_ok=True)
    base = git(source, "rev-parse", "HEAD").decode().strip()
    recovery_path = RECOVERY_LITERAL
    if regular_parent:
        assert not overlap
        (source / "out").unlink()
        (source / "out").mkdir()
        recovery_path = r"out/a\b"
    else:
        git(source, "--literal-pathspecs", "rm", "--cached", "--", indexed)
        if indexed != RECOVERY_LITERAL:
            (source / indexed).rename(source / RECOVERY_LITERAL)
            assert set(os.listdir(source)) & {indexed, RECOVERY_LITERAL} == {RECOVERY_LITERAL}
    (source / recovery_path).write_bytes(RECOVERY_BYTES)
    (source / "code.txt").write_bytes(b"after\n")
    paths = ["code.txt"]
    if not code_only:
        (source / "same").mkdir()
        (source / "same/path").write_bytes(b"portable\n")
        git(source, "add", "--", "same/path")
        paths.append("same/path")
    if overlap:
        paths.append(indexed)
    patch = folder / "workspace.patch"
    patch.write_bytes(git(source, "--literal-pathspecs", "diff", "--binary", "--no-renames",
                          "--no-ext-diff", "--no-textconv", "--no-color", base, "--", *paths))
    changes = git(source, "apply", "--numstat", "-z", str(patch)).split(b"\0")
    assert {row.split(b"\t", 2)[2] for row in changes if row} == {os.fsencode(p) for p in paths}
    record = _file_artifact("workspace_patch", patch, workspace_root=str(source))
    recovery = retain_unapplied_file(source, recovery_path, folder, present=True)
    manifest = {
        "schema_version": 1, "status": "ready_with_changes", "workspace_root": str(source),
        "base_ref": base, "base_head": base, "current_head": base, "exclude_rules_version": 5,
        "patch_name": patch.name, "manifest_name": "workspace_patch.json",
        "patch_size": record["size"], "sha256": record["sha256"],
        "tracked_changed": paths, "untracked_included": [], "untracked_excluded": [recovery],
        "tracked_excluded": [], "file_output_changes": [], "file_outputs": [], "errors": [],
        **({"workspace_copy": workspace_copy} if workspace_copy else {}),
    }
    path = folder / "workspace_patch.json"
    atomic_write_json(path, manifest, trailing_newline=True)
    records = [
        record,
        _file_artifact("workspace_patch_manifest", path, workspace_root=str(source)),
        _file_artifact(UNAPPLIED_FILE_ARTIFACT, folder / recovery["unapplied_postimage"]["name"], immutable=True),
    ]
    return records, manifest


def recovery_target_state(target):
    paths = (*RECOVERY_BASE, RECOVERY_CASE_NAME, "same/path", "out")
    files = {name: (target / name).read_bytes() if (target / name).is_file() else None for name in paths}
    return files, (target / ".git" / "index").read_bytes()


def retire_published_capture(parent, child, task_id, *, drive_owner=None, expected_hold=""):
    """Copy back an already finalized capture, then ask the real retirer."""
    from ouroboros.headless import copy_child_task_result, retry_child_task_refs
    from ouroboros.task_custody import settle_child_drive
    from ouroboros.task_results import load_task_result, write_task_result

    row = load_task_result(child, task_id)
    write_task_result(parent, task_id, "completed", child_drive_root=str(child),
                      artifact_status=row["artifact_status"], artifact_finalized_at=row["artifact_finalized_at"])
    copy_child_task_result(parent, {"id": task_id, "drive_root": str(child), "workspace_root": row["workspace_root"]})
    retry_child_task_refs(parent, child, task_id)
    settled = settle_child_drive(parent, drive_owner or task_id, child, live=lambda _: False)
    if expected_hold:
        assert settled["status"] == "retained" and settled["reason"] == expected_hold, settled
        assert child.exists()
        return
    assert settled["status"] == "removed", settled
    assert not child.exists()
