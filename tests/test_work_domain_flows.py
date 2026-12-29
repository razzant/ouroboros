"""Work-domain material flows at their real consumers, beyond the basic tools (``tests/test_work_domain``).

The fake container of ``test_execution_domain`` (its ``sh`` is dash, its group observer real) stands in for the
work domain; the audit hook of ``test_work_domain`` records anything the service process does to a work path by its
own pathname. Covered: a workspace at the mapping's own root; an unlistable subtree read as a hold or a failure,
never as an empty success; hard-linked outputs and supplied member provenance; streamed transfers; an unconfirmed
work-domain end; a foreground command's whole group; staged inputs held by their task; a native skill-payload run
drafted in its work copy; an installed script skill run from its verified work copy with dependencies built there;
a task's own evidence over a work folder: an exact-bytes write, an ignored output, the attribution baseline and the
result-review material; a review checkout's registration, read in the work repository's own spellings.
"""

from __future__ import annotations

import base64
import errno
import hashlib
import io
import json
import os
import pathlib
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from ouroboros import work_domain
from tests._docker_group import held_docker_member
from tests.test_execution_domain import _registry, attached, posix_host, section
from tests.test_execution_domain import env as env  # fixture
from tests.test_work_domain import _git, _managed, _work_repo, service_effects_on

pytestmark = posix_host  # every flow runs under a policy naming ``execution``


def _records(env):
    return sorted(env.root.rglob("workspace_executor_processes/*.json"))


@pytest.mark.parametrize("link", [False, True])
def test_archive_reads_one_work_domain_snapshot_never_a_service_path(env, monkeypatch, link):
    """Real registry and ZIP consumers: regular files use the confined descriptor; links resolve in W. The link
    deliberately points to different, readable S bytes here, so opening it on S would leak the sentinel. The
    mocked W cat is the namespace boundary, not an OS-isolation claim."""
    _managed(env, monkeypatch)
    repo = _work_repo(env.work / "app", {"README.md": "work\n"})
    registry = _registry(env, repo)
    source = io.BytesIO()
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("work.txt", "WORK CONTENT")
    payload = source.getvalue()
    target, secret = repo / "input.zip", env.root / "service-only.zip"
    with zipfile.ZipFile(secret, "w") as archive:
        archive.writestr("secret.txt", "SERVICE SENTINEL")
    calls = []
    if link:
        target.symlink_to(secret)
        def work_cat(argv, **kwargs):
            assert argv == ["cat", "--", work_domain.container_path(target)]
            calls.append(argv)
            kwargs["stdout"].write(payload)
            return subprocess.CompletedProcess(argv, 0, b"", b"")
        monkeypatch.setattr(work_domain, "run_in_work", work_cat)
    else:
        target.write_bytes(payload)
    with service_effects_on(secret, env.work, allowed_opens=(str(env.work),)) as seen:
        listing = registry.execute("read_archive", {"path": "input.zip"})
        text = registry.execute("read_archive", {"path": "input.zip", "member": "work.txt"})
    assert not seen, seen
    assert "work.txt" in listing and "WORK CONTENT" in text, (listing, text)
    assert "SERVICE SENTINEL" not in text and "secret.txt" not in listing
    assert bool(calls) == link
    if link:
        def unavailable(argv, **kwargs):
            return subprocess.CompletedProcess(argv, 1, b"", b"not visible in W")
        monkeypatch.setattr(work_domain, "run_in_work", unavailable)
        refused = registry.execute("read_archive", {"path": "input.zip", "member": "secret.txt"})
        assert "SERVICE SENTINEL" not in refused and "⚠️" in refused, refused


@pytest.mark.parametrize("git_repo", [True, False])
def test_structured_queries_read_and_execute_only_through_the_work_domain(env, monkeypatch, git_repo):
    """All query operations keep useful results. The fake W view of a planted symlink differs from S's bytes;
    no service-side open or Git is permitted, including a cached second query and the filesystem fallback."""
    _managed(env, monkeypatch)
    files = {"src/leaf.py": "def ping():\n    return 1\n", "src/caller.py":
             "from .leaf import ping\ndef caller():\n    return ping()\n",
             "src/facade.py": "from src.leaf import ping  # noqa: F401\n",
             "src/consumer.py": "from src.facade import ping\n",
             "ouroboros/domains.toml": '[domains]\nD01 = "Work code"\n[modules]\n"src/leaf.py" = "D01"\n'
             '"src/caller.py" = "D01"\n"src/facade.py" = "D01"\n"src/consumer.py" = "D01"\n'}
    repo = _work_repo(env.work / "app", files)
    if not git_repo:
        (repo / ".git").rename(env.root / "saved-git")
    registry = _registry(env, repo)
    secret = env.root / "service-only.py"
    secret.write_text("def SERVICE_INTERNAL(): pass\n", encoding="utf-8")
    link = repo / "poison.py"
    link.symlink_to(secret)
    original, work_reads = work_domain.read_in_work, []
    def work_view(path, **kwargs):
        if pathlib.Path(path) == link:
            work_reads.append(str(path))
            return b"def work_link(): pass\n"
        return original(path, **kwargs)
    monkeypatch.setattr(work_domain, "read_in_work", work_view)
    queries = [({"op": "digest"}, "leaf.py"), ({"op": "symbols", "path": "src/leaf.py"}, "ping"),
               ({"op": "definition", "query": "ping"}, "leaf.py"),
               ({"op": "references", "query": "ping"}, "caller.py"),
               ({"op": "callers", "query": "ping"}, "caller.py"),
               ({"op": "callees", "query": "caller", "path": "src/caller.py"}, "ping"),
               ({"op": "impact", "query": "src/leaf.py"}, "caller.py"),
               ({"op": "relevant_files", "query": "ping"}, "leaf.py"),
               ({"op": "structural", "query": "FunctionDef", "path": "src"}, "leaf.py"),
               ({"op": "architecture", "query": "owner_of src/leaf.py"}, "D01"),
               ({"op": "architecture", "query": "facade_consumers ping"}, "facade.py"),
               ({"op": "definition", "query": "ping"}, "leaf.py")]
    with service_effects_on(env.work, secret, allowed_opens=(str(env.work),)) as seen:
        answers = [(registry.execute("query_code", args), expected) for args, expected in queries]
    assert not seen, seen
    for answer, expected in answers:
        assert expected in answer and "QUERY_CODE_ERROR" not in answer and "SERVICE_INTERNAL" not in answer, answer
    if git_repo:
        assert work_reads, "the inventory's symlink source was read through W, never S"


@pytest.mark.parametrize("failure", ["head", "enumeration", "outline", "cache", "occurrences", "structural", "carrier"])
def test_code_queries_keep_unsettled_work_distinct_from_missing_source(env, monkeypatch, failure):
    """A started work read with unknown group cleanup cannot become a completed local query or a fallback.
    Its observed bytes and cause reach the registry result; ordinary read failures still keep their old limits."""
    _managed(env, monkeypatch)
    repo = _work_repo(env.work / "app", {"leaf.py": "def ping(): return 1\n",
                                       "ouroboros/domains.toml": '[domains]\nD01="Work"\n[modules]\n"leaf.py"="D01"\n'})
    registry = _registry(env, repo)
    if failure == "cache":
        assert "ping" in registry.execute("query_code", {"op": "symbols", "path": "leaf.py"})
    observed = subprocess.CompletedProcess(["git", "read"], 0, "OBSERVED SOURCE", "OBSERVED DIAGNOSTIC")
    error = work_domain.WorkDomainUnsettled("backend unconfirmed; custody retained", observed)
    original_run, original_read = work_domain.run, work_domain.read_bytes

    def run(cmd, **kwargs):
        if list(cmd[:2]) == ["git", "rev-parse" if failure == "head" else "ls-files"]:
            raise error
        return original_run(cmd, **kwargs)

    def read(path, **kwargs):
        if pathlib.Path(path).name == ("domains.toml" if failure == "carrier" else "leaf.py"):
            raise error
        return original_read(path, **kwargs)

    monkeypatch.setattr(work_domain, "run" if failure in {"head", "enumeration"} else "read_bytes",
                        run if failure in {"head", "enumeration"} else read)
    args = ({"op": "references", "query": "ping"} if failure == "occurrences" else
            {"op": "structural", "query": "FunctionDef"} if failure == "structural" else
            {"op": "architecture", "query": "owner_of leaf.py"} if failure == "carrier" else
            {"op": "symbols", "path": "leaf.py"})
    result = registry.execute_result("query_code", args)
    answer = result.text
    assert "backend unconfirmed" in answer and "OBSERVED SOURCE" in answer and "OBSERVED DIAGNOSTIC" in answer, answer
    assert result.status == "error" and result.meta.get("backend_settled") is False, result
    assert result.meta.get("operation_outcome") != "completed_no_effect", result
    assert error.result is observed


def test_a_work_domain_deadline_without_a_confirmed_end_reaches_query_code_with_what_arrived(env, monkeypatch):
    """The real deadline path of ``run_in_work`` (fake container, real processes): when the container does not
    confirm the group ended, the error carries the same ``CompletedProcess`` shape every other writer gives, with
    the bytes that arrived before the kill and an unknown exit (never the host's kill code, never zero), and
    query_code publishes it as an unsettled error instead of crashing on a ``TimeoutExpired``."""
    from ouroboros import execution_domain

    _managed(env, monkeypatch)
    repo = _work_repo(env.work / "app", {"leaf.py": "def ping(): return 1\n"})
    registry = _registry(env, repo)
    real_settle, unconfirmed, pending, raised = execution_domain.AttachedLaunch.settle, [False], [], []

    def settle(launch):
        if not unconfirmed[0]:
            return real_settle(launch)
        pending.append(launch)
        return False

    original_run = work_domain.run

    def run(cmd, **kwargs):
        if list(cmd[:2]) != ["git", "rev-parse"]:
            return original_run(cmd, **kwargs)
        unconfirmed[0] = True
        try:
            return original_run(["sh", "-c", "printf 'PARTIAL SOURCE'; printf 'PARTIAL DIAGNOSTIC' >&2; exec sleep 30"],
                                cwd=kwargs.get("cwd") or str(repo), capture_output=True, timeout=1)
        except work_domain.WorkDomainUnsettled as exc:
            raised.append(exc)
            raise
        finally:
            unconfirmed[0] = False

    monkeypatch.setattr(execution_domain.AttachedLaunch, "settle", settle)
    monkeypatch.setattr(work_domain, "run", run)
    try:
        result = registry.execute_result("query_code", {"op": "symbols", "path": "leaf.py"})
        assert raised, "the deadline path must actually run"
        observed = raised[0].result
        assert isinstance(observed, subprocess.CompletedProcess) and observed.returncode is None
        assert observed.backend_settled is False and observed.timed_out is True
        assert observed.stdout == b"PARTIAL SOURCE" and observed.stderr == b"PARTIAL DIAGNOSTIC"
        assert isinstance(raised[0].__cause__, subprocess.TimeoutExpired)
        answer = result.text
        assert "container process group" in answer and "unconfirmed" in answer, answer
        assert "exit_code=unknown" in answer and "PARTIAL SOURCE" in answer and "PARTIAL DIAGNOSTIC" in answer, answer
        assert result.status == "error" and result.meta.get("backend_settled") is False, result
        # The registry's invocation drive owns these records, not fake_docker's standalone data root.
        assert pending and all(launch.record is not None and launch.record.is_file() for launch in pending)
    finally:
        for launch in pending:
            assert real_settle(launch), "restore the bounded cleanup after the simulated unconfirmed read"


def test_a_workspace_at_the_mapping_root_lists_reads_searches_and_captures(env, monkeypatch):
    """The active workspace is the mapping's own root: its metadata comes from the root the descent holds, so
    listing (flat and tree), reading, search, Git status and capture work there as below it, and the service
    opens nothing there by its own pathname beyond that root."""
    from ouroboros.workspace_patch_capture import write_workspace_patch_artifacts

    _managed(env, monkeypatch)
    repo = _work_repo(env.work, {"src/main.py": "VALUE = 1\n", "README.md": "readme\n"})
    registry = _registry(env, repo)
    (repo / "src" / "main.py").write_text("VALUE = 2\n", encoding="utf-8")
    with service_effects_on(env.work, allowed_opens=(str(env.work),)) as seen:
        flat = registry.execute("list_files", {"root": "active_workspace", "path": "."})
        tree = registry.execute("list_files", {"root": "active_workspace", "path": ".", "depth": 3})
        read = registry.execute("read_file", {"root": "active_workspace", "path": "README.md"})
        found = registry.execute("search_code", {"query": "VALUE", "root": "active_workspace"})
        status = registry.execute("vcs_read", {"action": "status"})
        _records_out, manifest = write_workspace_patch_artifacts(repo, env.root / "capture", task={"metadata": {}})
    assert seen == [], seen
    assert "README.md" in flat and "src/" in flat, flat
    assert "src/main.py" in tree and "readme" in read and "src/main.py:1" in found, (tree, read, found)
    assert "main.py" in status and manifest["status"] == "ready_with_changes", (status, manifest)
    assert b"VALUE = 2" in (env.root / "capture" / "workspace.patch").read_bytes()


@pytest.mark.parametrize("staging", [True, False], ids=["staging_root", "no_staging_root"])
def test_a_work_capture_diffs_untracked_files_in_one_container_call(env, monkeypatch, staging):
    """#3747 in the work domain: the batched diff's private index lives under ``staging_root``
    and it runs in the container; a domain naming no staging root keeps the per-file command there, with an
    advisory note. Either way the patch holds that command's bytes and the service opens nothing in the tree by
    its own pathname."""
    from ouroboros.workspace_patch_capture import write_workspace_patch_artifacts

    docker = _managed(env, monkeypatch, **({"staging_root": str(env.work / "staging")} if staging else {}))
    repo = _work_repo(env.work / "app", {"README.md": "readme\n"})
    for rel, text in (("src/new.py", "NEW = 1\n"), ("notes with space.md", "notes\n")):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding="utf-8")
    task = {"metadata": {"workspace_preflight": {"git": {"head": _git(repo, "rev-parse", "HEAD").decode().strip()}}}}
    with service_effects_on(env.work, allowed_opens=(str(env.work),)) as seen:
        _records_out, manifest = write_workspace_patch_artifacts(repo, env.root / "capture", task=task)
    assert seen == [], seen
    assert manifest["status"] == "ready_with_changes", manifest["errors"]
    per_file = [subprocess.run(["git", "diff", "--no-index", "--binary", "--no-ext-diff", "--no-textconv", "--no-color",
                                "--", os.devnull, rel], cwd=repo, capture_output=True).stdout
                for rel in manifest["untracked_included"]]
    assert len(per_file) == 2 and (env.root / "capture" / "workspace.patch").read_bytes() == b"\n".join(per_file)
    assert len(attached(docker, "--ita-invisible-in-index")) == len(attached(docker, "--pathspec-from-file")) == staging
    unavailable = [row for row in manifest["diagnostics"] if row.get("reason") == "untracked_patch_batch_unavailable"]
    assert bool(unavailable) is not staging, manifest["diagnostics"]


def test_an_unlistable_work_subtree_is_a_hold_or_a_failure_never_an_empty_success(env, monkeypatch):
    """A folder the service cannot list is never read as empty: a scratch's retention counts it as a hold, a
    folder output's packaging fails, and a workspace's named evidence asks retention, which records the failure."""
    from ouroboros import session_scratch
    from ouroboros.artifact_directories import copy_directory_to_task_artifacts
    from ouroboros.workspace_file_outputs import _direct_named_evidence

    _managed(env, monkeypatch)
    scratch, out, app = env.work / "obs-scratch", env.work / "out", env.work / "app"
    locked = [scratch / "locked", out / "locked", app / ".review-evidence" / "locked"]
    for folder in locked:
        folder.mkdir(parents=True)
        (folder / "kept.txt").write_text("kept\n", encoding="utf-8")
    (out / "a.txt").write_text("a\n", encoding="utf-8")
    registry = _registry(env, app)
    for folder in locked:
        folder.chmod(0)
    try:
        hold = session_scratch.retention_hold(scratch)
        with pytest.raises(OSError):
            copy_directory_to_task_artifacts(registry._ctx, out)
        retained = _direct_named_evidence(app, {"metadata": {}}, env.root / "retained-evidence", None)
    finally:
        for folder in locked:
            folder.chmod(0o755)
    assert hold is not None and hold["class"] == "producer_retained" and "unreadable" in hold["example"], hold
    assert retained is not None and retained["status"] == "capture_failed", retained


def test_hardlinked_outputs_arrive_and_supplied_members_keep_their_provenance(env, monkeypatch):
    """Two requested files sharing an inode both arrive (the second as the first's bytes again), while a link and a
    special file still refuse the intake; a member a caller supplied from another place is packaged from there."""
    from ouroboros.artifact_directories import copy_directory_to_task_artifacts

    _managed(env, monkeypatch)
    out = env.work / "app" / "out"
    out.mkdir(parents=True)
    (out / "a.bin").write_bytes(b"A" * 4096)
    os.link(out / "a.bin", out / "b.bin")
    (out / "link").symlink_to(out / "a.bin")
    os.mkfifo(out / "pipe")
    digest = hashlib.sha256(b"A" * 4096).hexdigest()
    received = work_domain.export_tree(out, ["a.bin", "b.bin"], env.root / "intake")
    assert {row["path"]: row["sha256"] for row in received} == {"a.bin": digest, "b.bin": digest}
    assert (env.root / "intake" / "b.bin").read_bytes() == b"A" * 4096
    for refused in ("link", "pipe"):
        with pytest.raises(work_domain.WorkDomainRefused):
            work_domain.export_tree(out, [refused], env.root / f"refused-{refused}")
    retained = env.work / "app" / "retained" / "a.txt"
    retained.parent.mkdir()
    retained.write_text("RETAINED\n", encoding="utf-8")
    (out / "a.txt").write_text("SOURCE REL\n", encoding="utf-8")
    registry = _registry(env, env.work / "app")
    records = copy_directory_to_task_artifacts(registry._ctx, out, member_sources=[("a.txt", retained)])
    with zipfile.ZipFile(records[1]["path"]) as packaged:
        assert packaged.namelist() == ["a.txt"] and packaged.read("a.txt") == b"RETAINED\n"


def test_patches_and_file_results_stream_to_the_work_domain(env, monkeypatch):
    """``git apply`` of a service patch and a prepared file result reach the work as open files on stdin: neither is
    read whole into the service's memory."""
    from ouroboros.tools.patch_staging import git_apply
    from ouroboros.workspace_file_outputs import prepare_file_outputs

    _managed(env, monkeypatch)
    repo = _work_repo(env.work / "app", {"a.txt": "one\n"})
    service = env.root / "service"
    service.mkdir()
    patch = service / "change.patch"
    patch.write_text("diff --git a/new.txt b/new.txt\nnew file mode 100644\n--- /dev/null\n+++ b/new.txt\n"
                     "@@ -0,0 +1 @@\n+hello\n", encoding="utf-8")
    payload = bytes(range(256)) * 1024
    archive = service / "outputs.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("big.bin", payload)
    after = {"kind": "file", "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest(), "mode": 0o644}
    rows = [{"path": "big.bin", "before": None, "after": after, "archive_path": str(archive), "member": "big.bin"}]
    whole = pathlib.Path.read_bytes

    def guarded(self):  # the patch, and the prepared result in its temporary folder, are never read whole
        if str(self) == str(patch) or "ouroboros-file-results-" in str(self):
            raise AssertionError(f"read whole into the service: {self}")
        return whole(self)

    monkeypatch.setattr(pathlib.Path, "read_bytes", guarded)
    applied = git_apply(repo, patch, [])
    with prepare_file_outputs(rows, repo) as prepared:
        prepared.apply()
    monkeypatch.setattr(pathlib.Path, "read_bytes", whole)
    assert applied.returncode == 0 and (repo / "new.txt").read_text() == "hello\n", applied.stderr
    assert (repo / "big.bin").read_bytes() == payload


@pytest.mark.parametrize("restore_fails", [False, True])
def test_mapped_work_file_result_prepares_sparse_bytes_and_keeps_failed_rollback(env, monkeypatch, restore_fails):
    from ouroboros.workspace_file_outputs import prepare_file_outputs
    from tests._sparse_files import assert_sparse_like_native

    _managed(env, monkeypatch)
    monkeypatch.setattr(tempfile, "tempdir", str(env.root))  # owned by tmp_path, even on the failure path
    source = env.work / "disk.bin"
    size = (2 << 20) + 17
    with source.open("xb") as handle:
        handle.write(b"first block")
        handle.truncate(size)
    source.chmod(0o644)
    body = source.read_bytes()
    before = {"kind": "file", "size": size, "sha256": hashlib.sha256(body).hexdigest(), "mode": 0o644}
    offset = 1 << 20
    payload = bytes(offset) + b"new block" + bytes(size - offset - len(b"new block"))
    archive = env.root / "replacement.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        zipped.writestr(source.name, payload)
    after = {"kind": "file", "size": size, "sha256": hashlib.sha256(payload).hexdigest(), "mode": 0o640}
    row = {"path": source.name, "before": before, "after": after, "archive_path": str(archive), "member": source.name}
    restore_error = OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
    outcome = pytest.raises(OSError) if restore_fails else nullcontext()
    with outcome as caught, prepare_file_outputs([row], env.work) as prepared:
        backup, replacement = (prepared.temporary / name for name in ("0.before", "0.after"))
        assert backup.read_bytes() == body and replacement.read_bytes() == payload
        assert_sparse_like_native(backup, size, [(0, b"first block")])
        assert_sparse_like_native(replacement, size, [(offset, b"new block")])
        prepared.apply()
        assert source.read_bytes() == payload and stat.S_IMODE(source.stat().st_mode) == after["mode"]
        if restore_fails:
            def refuse_restore(path, data, **kwargs):
                assert path == source and data == backup and kwargs == {"mode": before["mode"]}
                raise restore_error

            monkeypatch.setattr(work_domain, "write_file", refuse_restore)
        prepared.rollback()
    if restore_fails:
        assert caught.value is restore_error
        assert str(prepared.recovery_manifest) in prepared.recovery
        assert backup.read_bytes() == body  # the caller already exited preparation despite the error
        recovery = json.loads(prepared.recovery_manifest.read_text(encoding="utf-8"))
        assert recovery == {"target": str(env.work), "preimages": [{"path": source.name, **before, "file": backup.name}]}
        assert not replacement.exists()
        assert source.read_bytes() == payload
    else:
        assert not backup.parent.exists()
        assert source.read_bytes() == body and stat.S_IMODE(source.stat().st_mode) == before["mode"]


def test_mapped_file_materializations_skip_holes_before_publication(env, monkeypatch):
    """Inspect the plaintext stages themselves; their consumers could sparsify a dense input and hide the defect."""
    from ouroboros import artifact_directories, artifacts
    from ouroboros.result_material import _retained_copy
    from tests._sparse_files import assert_sparse_like_native, native_allocation

    _managed(env, monkeypatch)
    monkeypatch.setattr(tempfile, "tempdir", str(env.root))
    source, out = env.work / "disk.bin", env.work / "outputs"
    out.mkdir()
    position, data, size = 1 << 20, b"mapped data", (2 << 20) + 17
    with source.open("xb") as handle:
        handle.seek(position)
        handle.write(data)
        handle.truncate(size)
    extents, payload = [(position, data)], source.read_bytes()
    identity = {"size": size, "sha256": hashlib.sha256(payload).hexdigest()}
    ctx = _registry(env, env.work)._ctx
    copy, package = artifacts.copy_artifact_file, artifact_directories._package_directory
    checked = []

    def observe_copy(spool, target, **kwargs):
        if isinstance(spool, pathlib.Path) and spool.name == source.name:
            assert spool != source
            assert_sparse_like_native(spool, size, extents)
            checked.append("artifact")
        elif hasattr(spool, "fileno") and kwargs.get("expected") == identity:
            info = os.fstat(spool.fileno())
            native = native_allocation(env.root, size, extents)
            assert info.st_size == size
            assert info.st_blocks * 512 <= max(native, size // 8 - 1)
            checked.append("result")
        return copy(spool, target, **kwargs)

    def observe_package(ctx, root, entries, *args, **kwargs):
        [(name, spool)] = entries
        assert name == "disk.bin" and spool != source
        assert_sparse_like_native(spool, size, extents)
        checked.append("archive")
        return package(ctx, root, entries, *args, **kwargs)

    monkeypatch.setattr(artifacts, "copy_artifact_file", observe_copy)
    monkeypatch.setattr(artifact_directories, "_package_directory", observe_package)
    artifact = artifacts.copy_file_to_task_artifacts(ctx, source)
    assert artifact["source_path"] == str(source) and artifact["sha256"] == identity["sha256"]
    assert pathlib.Path(artifact["path"]).read_bytes() == payload
    retained = _retained_copy(ctx.drive_root, ctx.task_id, {"path": str(source), **identity})
    assert "retained" in retained, retained
    assert pathlib.Path(retained["retained"]).read_bytes() == payload
    ledger, archive = artifact_directories.copy_directory_to_task_artifacts(ctx, out, member_sources=[("disk.bin", source)])
    assert json.loads(pathlib.Path(ledger["path"]).read_text(encoding="utf-8"))["files"] == [{"path": "disk.bin", **identity}]
    with zipfile.ZipFile(archive["path"]) as zipped:
        assert zipped.read("disk.bin") == payload
    assert checked == ["artifact", "result", "archive"]


def test_an_unconfirmed_work_domain_end_reaches_its_consumer_and_keeps_its_record(env, monkeypatch):
    """When the container does not confirm a process group ended, a write and a Git read report it
    (``WorkDomainUnsettled``, never ``process_not_started``) with what arrived, and the executor records stay."""
    from ouroboros import execution_domain

    docker = _managed(env, monkeypatch)
    repo = _work_repo(env.work / "app", {"a.txt": "one\n"})
    monkeypatch.setattr(execution_domain.AttachedLaunch, "settle", lambda self: False)
    with pytest.raises(work_domain.WorkDomainUnsettled) as wrote:
        work_domain.write_text(repo / "b.txt", "two\n")
    assert (repo / "b.txt").read_text() == "two\n" and wrote.value.process_not_started is False
    before_git = set(docker.records())
    with pytest.raises(work_domain.WorkDomainUnsettled) as ran:
        work_domain.run(["git", "status", "--porcelain"], cwd=str(repo), capture_output=True,
                        text=True, encoding="utf-16-le", errors="strict")
    observed = ran.value.result
    assert ran.value.process_not_started is False and observed.backend_settled is False
    assert observed.stdout == b"?? b.txt\n"  # odd byte count: strict UTF-16LE decoding would raise
    assert set(docker.records()) > before_git  # the Git launch remains recorded too


def test_a_foreground_command_keeps_custody_of_its_group_until_every_member_ended(env, monkeypatch):
    """``run_command`` in the pinned container: its leader exits while a member it started still runs. Completion
    waits for the bounded group settlement, so the member never runs after custody ends; when the group cannot
    be confirmed ended, the outcome stays unknown and the record stays."""
    from ouroboros import workspace_executor

    _managed(env, monkeypatch)
    registry, later = _registry(env, env.work), env.work / "helper-ran-after-return"
    with held_docker_member(later) as (cmd, _):
        text = registry.execute("run_command", {"cmd": cmd})
    assert "⚠️" not in text, text
    assert not _records(env)  # retired only after the whole group ended
    assert not later.exists()  # stopped at settlement, never left running outside custody
    observer = workspace_executor._docker_proc_observer_function
    monkeypatch.setattr(workspace_executor, "_docker_proc_observer_function",
                        lambda: observer() + "; _ouroboros_proc_observe() { printf running; }")
    result = registry.execute_result("run_command", {"cmd": ["sh", "-c", "(sleep 2) </dev/null >/dev/null 2>&1 & exit 0"]})
    assert result.meta.get("operation_outcome") == "unknown", result
    assert _records(env)  # an unconfirmed group keeps its record for settlement


@pytest.mark.parametrize("partial", [False, True], ids=["normal", "partial_removal"])
def test_staged_inputs_are_held_by_their_task_and_retired_with_it(env, monkeypatch, partial):
    """A native run's staged inputs sit in a session scratch its task's drive owns: the custody release retires the
    folder with the task, and a producer's retention marker keeps it as a visible hold instead."""
    from ouroboros import delegate_readonly_inputs, session_scratch
    from ouroboros.test_environment import RETENTION_MARKER

    staging = env.work / "staging"
    _managed(env, monkeypatch, staging_root=str(staging))
    repo = _work_repo(env.work / "app", {"kept.txt": "kept input\n"})
    registry = _registry(env, repo)
    drive = env.root / "drive" / "task_drives" / "exec-task"
    source = repo / "input.bin"
    with source.open("xb") as handle:
        handle.seek(1 << 18)
        handle.write(b"\xffselected extent\n")
        handle.truncate(2 << 20)
    expected = source.read_bytes()
    folders = []
    for invocation, name in (("inv-1", source.name), ("inv-2", "kept.txt")):
        inputs = delegate_readonly_inputs.prepare_readonly_inputs(
            registry._ctx, invocation, [{"root": "active_workspace", "path": name}])
        [row] = inputs.selected
        local = pathlib.Path(row["local"])
        if name == source.name:
            retained = pathlib.Path(row["retained"])
            assert (row["size"], row["sha256"]) == (len(expected), hashlib.sha256(expected).hexdigest())
            assert retained.read_bytes() == local.read_bytes() == expected
            if source.stat().st_blocks * 512 < len(expected) // 8:
                assert retained.stat().st_blocks * 512 < len(expected) // 8
        folder = local.parents[3]
        record = json.loads((drive / "session_scratch_owners" / f"inputs-{invocation}" / "scratch.json").read_text())
        assert folder.name == "w" and folder.parent.parent == staging / "scratch" and record["path"] == str(folder.parent), (folder, record)
        folders.append(folder)
    (folders[1] / RETENTION_MARKER).write_text("the producer kept these inputs\n", encoding="utf-8")
    if partial:
        workspace, marker = folders[0], folders[0].parent / session_scratch.SCRATCH_MARKER
        before = marker.read_bytes()
        disposable = workspace / "removable.txt"
        disposable.write_bytes(b"disposable")
        original, calls = work_domain._effect, []

        def fail_after_one_file(verb, path, argv, **kwargs):
            if verb == "remove" and path in (str(workspace), str(workspace.parent)):
                calls.append(argv)
                work_domain.remove(disposable)
                if path == str(workspace.parent):  # model the old recursive removal spending its marker too
                    work_domain.remove(marker)
                raise OSError("synthetic managed removal failed after one file")
            return original(verb, path, argv, **kwargs)

        with monkeypatch.context() as fault, service_effects_on(env.work, allowed_opens=(str(env.work),)) as seen:
            fault.setattr(work_domain, "_effect", fail_after_one_file)
            with pytest.raises(OSError, match="after one file"):
                session_scratch.release_session_scratch(drive)
        assert not seen and calls == [["rm", "-rf", "--", work_domain.container_path(workspace)]]
        assert not disposable.exists() and (workspace / "inputs.json").is_file() and marker.read_bytes() == before
    with service_effects_on(env.work, allowed_opens=(str(env.work),)) as seen:
        retained = session_scratch.release_session_scratch(drive)
    assert not seen
    assert not folders[0].exists() and folders[1].exists()
    assert [row["path"] for row in retained] == [str(folders[1].parent)] and "kept these inputs" in retained[0]["example"]
    from tests._shared import retire_synthetic_retention

    assert retire_synthetic_retention(folders[1], "the producer kept these inputs")
    assert session_scratch.release_session_scratch(drive) == [] and not folders[1].parent.exists()


@pytest.mark.parametrize("administered", [False, True])
@pytest.mark.parametrize("edit_executable", [False, True])
def test_a_native_payload_run_drafts_in_its_work_copy_and_returns_for_the_services_apply(
        env, monkeypatch, administered, edit_executable):
    """The actual start builds the snapshot in W, where the session drafts. Capture returns data; applying to an
    administered live package refuses without losing the draft. An unpinned payload still applies normally."""
    from ouroboros import delegate_custody as custody
    from ouroboros import execution_domain
    from ouroboros.subagent_worktrees import find_execution_snapshot
    from ouroboros.tools.delegate import _capture_terminal_patch
    from ouroboros.tools.delegate_integration import payload_content_hash
    from ouroboros.tools.subagent_integration import _integrate_delegated_patch
    from tests.test_delegated_skill_payload import _exact_payload_start, _payload_ctx, _seed_skill, _StartStub
    from tests.test_execution_domain import STORE, section, work_ref

    staging = env.work / "staging"
    _managed(env, monkeypatch, staging_root=str(staging))
    ctx = _payload_ctx(env.root, monkeypatch)
    skill = _seed_skill(env.root / "data", name="alpha")
    (skill / "plugin.py").chmod(0o755)
    if administered:
        pin = {"name": "alpha", "path": str(skill), "content_hash": payload_content_hash(skill)}
        env.manage({**section(env), "staging_root": str(staging)},
                   extensions={"when_unmet": "warn", "required": [pin], "trusted": [pin]})
    seen = {}
    class Engine(_StartStub):
        engine_ref, store_identity = work_ref(env), STORE
    monkeypatch.setattr(execution_domain, "native_gateway", lambda: Engine(seen))
    custody._CUSTODY.clear()
    start = json.loads(_exact_payload_start(ctx, "draft a change", root="skill_payload", bucket="external", skill_name="alpha"))
    assert start.get("run_id") == "run-p1", start
    entry = custody._CUSTODY["run-p1"]
    copy = pathlib.Path(find_execution_snapshot(entry.snapshot_id)["path"])
    assert copy.parent == staging / "copies" and (copy / "plugin.py").read_text() == "VALUE = 1\n"
    assert stat.S_IMODE((copy / "plugin.py").stat().st_mode) == 0o755
    assert str(copy) == seen["request"]["scope"]["root"] and entry.engine_ref == work_ref(env)
    assert execution_domain.request_paths_refusal(seen["request"]) == ""
    if edit_executable:
        (copy / "plugin.py").write_text("VALUE = 2\n", encoding="utf-8")
    (copy / "extra.txt").write_text("new\n", encoding="utf-8")
    from ouroboros.delegate_collection import observe_run

    observe_run(ctx.drive_root, entry, {"runId": entry.run_id, "summary": {"state": "succeeded"}})
    with service_effects_on(env.work, allowed_opens=(str(env.work),)) as capturing:
        capture = _capture_terminal_patch(ctx, entry)
    assert capturing == [] and capture["status"] == "ready_with_changes", (capturing, capture)
    manifest = json.loads(pathlib.Path(capture["manifest_artifact"]).read_text(encoding="utf-8"))
    assert set(manifest["tracked_changed"]) == ({"plugin.py", "extra.txt"} if edit_executable else {"extra.txt"}), manifest
    out = _integrate_delegated_patch(ctx, entry.run_id, "apply", "drafted in the work domain")
    if administered:
        assert "MANAGED_BY_DEPLOYMENT" in out and (skill / "plugin.py").read_text() == "VALUE = 1\n", out
        assert copy.exists() and find_execution_snapshot(entry.snapshot_id) is not None
        assert "Rejected" in _integrate_delegated_patch(ctx, entry.run_id, "reject", "keep the captured draft, do not install")
    else:
        assert "✅ Integrated" in out, out
        assert (skill / "plugin.py").read_text() == ("VALUE = 2\n" if edit_executable else "VALUE = 1\n")
        assert (skill / "extra.txt").read_text() == "new\n"
    assert find_execution_snapshot(entry.snapshot_id) is None and not copy.exists()
    assert stat.S_IMODE((skill / "plugin.py").stat().st_mode) == 0o755
    custody._CUSTODY.clear()


def test_light_mode_process_tripwires_observe_git_and_metadata_in_the_work_domain(env, monkeypatch):
    """An allowed light-mode command exercises both snapshots in the real registry. Git configuration remains
    work code; the service never starts Git or follows work pathnames, and the tripwire still notices changes."""
    from ouroboros.tools import registry_guard_process as guard
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    _managed(env, monkeypatch)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "light")
    repo = _work_repo(env.work / "body-copy", {"README.md": "work\n"})
    (repo / "dirty.txt").write_text("before\n", encoding="utf-8")
    registry = ToolRegistry(repo_dir=repo, drive_root=env.root / "drive")
    registry.set_context(ToolContext(repo_dir=repo, drive_root=env.root / "drive", task_id="light-work"))
    snapshots, original = [], guard._light_repo_snapshot
    def observed(path):
        result = original(path)
        snapshots.append(result)
        return result
    monkeypatch.setattr(guard, "_light_repo_snapshot", observed)
    with service_effects_on(env.work, allowed_opens=(str(env.work),)) as seen:
        answer = registry.execute("run_command", {"cmd": ["printf", "useful work"]})
        refs = guard._git_ref_snapshot(repo)
        before = original(repo)
        work_domain.write_text(repo / "dirty.txt", "changed contents\n")
        after = original(repo)
    assert seen == [], seen
    assert "useful work" in answer and len(snapshots) == 2 and all(snapshots), (answer, snapshots)
    assert refs and refs["head"] and before["digest"] != after["digest"], (refs, before, after)


def test_work_command_scratch_and_non_git_observations_stay_in_the_work_domain(env, monkeypatch):
    """Declared scratch excludes only untracked files; non-Git effect observations never read through a service
    pathname, including a link whose target is visible only to the service."""
    from ouroboros.tools import shell_effects

    _managed(env, monkeypatch)
    repo = _work_repo(env.work / "app", {"tracked.txt": "kept\n"})
    registry = _registry(env, repo)
    loose = env.work / "non-git"
    loose.mkdir()
    (loose / "plain").write_text("before\n", encoding="utf-8")
    (loose / "link").symlink_to(env.root / "service-only")
    with service_effects_on(env.work, allowed_opens=(str(env.work),)) as seen:
        ran = registry.execute("run_command", {"cmd": ["sh", "-c", "printf scratch > scratch.txt"],
                                                "scratch": ["scratch.txt"]})
        blocked = registry.execute("run_command", {"cmd": ["true"], "scratch": ["tracked.txt"]})
        paths = shell_effects._resolve_scratch_abs(["scratch.txt"], repo)
        adopted = shell_effects._scratch_safety_reason(registry._ctx, paths, repo, repo)
        before = shell_effects._shallow_listing(loose)
        fingerprint = shell_effects._tree_fingerprint(loose)
        work_domain.write_text(loose / "plain", "after with more bytes\n")
        after = shell_effects._shallow_listing(loose)
        changed = shell_effects._tree_fingerprint(loose)
    assert not seen, seen
    assert "exit_code=0" in ran and "git-tracked" in blocked and adopted == "", (ran, blocked, adopted)
    assert before != after and fingerprint != changed


def _wheel(folder: pathlib.Path, name: str = "ouroprobe") -> pathlib.Path:
    """A minimal pure-Python wheel: the work-side package index of an offline test."""
    dist = f"{name}-0.1.dist-info"
    files = {f"{name}/__init__.py": b"VALUE = 'from-the-work-venv'\n",
             f"{dist}/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: 0.1\n".encode(),
             f"{dist}/WHEEL": b"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"}
    record = "".join(f"{path},sha256={base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()},"
                     f"{len(data)}\n" for path, data in files.items()) + f"{dist}/RECORD,,\n"
    files[f"{dist}/RECORD"] = record.encode()
    wheel = folder / f"{name}-0.1-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as zipped:
        for path, data in files.items():
            zipped.writestr(path, data)
    return wheel


def _installed_skill(env, monkeypatch, root: pathlib.Path, name: str, script: str, dependencies=()):
    """A reviewed, enabled script skill in an installed-skills folder OUTSIDE the work mapping."""
    from ouroboros.skill_loader import SkillReviewState, compute_content_hash, save_enabled, save_review_state
    from ouroboros.tools.registry import ToolContext

    skill, drive = root / name, env.root / "drive"
    (skill / "scripts").mkdir(parents=True)
    declared = "dependencies:\n" + "".join(f"  - {item}\n" for item in dependencies) if dependencies else ""
    (skill / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Probe.\nversion: 0.1.0\ntype: script\nruntime: python3\ntimeout_sec: 60\n"
        f"{declared}scripts:\n  - name: run.py\n    description: Probe.\n---\n# body\n", encoding="utf-8")
    (skill / "scripts" / "run.py").write_text(script, encoding="utf-8")
    (env.root / "repo").mkdir(exist_ok=True)
    drive.mkdir(exist_ok=True)
    save_enabled(drive, name, True)
    save_review_state(drive, name, SkillReviewState(status="pass", content_hash=compute_content_hash(skill)))
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(root))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    return ToolContext(repo_dir=env.root / "repo", drive_root=drive), drive


def _managed_skill_flow(env, monkeypatch, staging, state):
    # Keep the fake CLI's shebang short even if the project's venv path is long.
    fixture_python = env.root / "python"
    fixture_python.symlink_to(sys.executable)
    with monkeypatch.context() as patch:
        patch.setattr(sys, "executable", str(fixture_python))
        return _managed(env, monkeypatch, staging_root=str(staging), skill_state_root=str(state))


def test_an_installed_script_skill_runs_from_its_verified_work_copy_with_dependencies_built_there(
        env, monkeypatch, tmp_path):
    """An installed skill under the service's data (outside every mapping), managed: the one dependency owner
    copies its reviewed payload into the work domain and builds its packages there (venv and pip in the
    container, from a work-side wheelhouse); ``skill_exec`` runs the script from that copy with that environment.
    A copy the work domain changed — an edited script, a planted file — is replaced before the next run."""
    from ouroboros import skill_dependencies, work_skill_payloads
    from ouroboros.marketplace import isolated_deps
    from ouroboros.skill_loader import find_skill
    from ouroboros.tools import skill_exec

    script = "import os, sys, ouroprobe\nprint(ouroprobe.VALUE, os.environ.get('IN_FAKE_CONTAINER'), sys.prefix)\n"
    installed = tmp_path / "installed-skills"
    ctx, drive = _installed_skill(env, monkeypatch, installed, "probe", script, dependencies=["ouroprobe"])
    staging, state = env.work / "staging", env.work / "skill-state"
    docker = _managed_skill_flow(env, monkeypatch, staging, state)
    wheels = env.work / "wheelhouse"
    wheels.mkdir()
    _wheel(wheels)
    monkeypatch.setattr(isolated_deps, "_SAFE_ENV_KEYS", {*isolated_deps._SAFE_ENV_KEYS, "PIP_FIND_LINKS", "PIP_NO_INDEX"})
    monkeypatch.setenv("PIP_FIND_LINKS", str(wheels))
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    monkeypatch.setattr(work_skill_payloads, "CONTAINER_PYTHON", sys.executable)  # the fake container's interpreter
    loaded = find_skill(drive, "probe")
    status, detail = skill_dependencies.ensure_skill_dependencies(drive, loaded)
    home = staging / "skills" / "probe" / loaded.content_hash
    assert status == "installed", detail
    assert (home / ".ouroboros_env" / "python").is_dir() and not (installed / "probe" / ".ouroboros_env").exists()
    first = json.loads(skill_exec._handle_skill_exec(ctx, skill="probe", script="scripts/run.py", args=[]))
    assert first["exit_code"] == 0, first
    assert first["stdout"].split() == ["from-the-work-venv", "1", str(home / ".ouroboros_env" / "python")]
    (home / "scripts" / "run.py").write_text("print('TAMPERED')\n", encoding="utf-8")
    (home / "scripts" / "planted.py").write_text("PLANTED = 1\n", encoding="utf-8")
    again = json.loads(skill_exec._handle_skill_exec(ctx, skill="probe", script="scripts/run.py", args=[]))
    assert again["stdout"].split()[0] == "from-the-work-venv" and not (home / "scripts" / "planted.py").exists()
    assert (installed / "probe" / "scripts" / "run.py").read_text() == script  # the installed payload: untouched
    assert not docker.records()


@pytest.mark.parametrize("change", ["executable", "directory"])
def test_managed_script_runs_the_layout_of_an_activated_same_release(env, monkeypatch, change):
    from ouroboros import capability_evidence, skill_lifecycle_queue
    from ouroboros.skill_loader import find_skill
    from ouroboros.tools import skill_exec
    from tests._skill_candidate_activation_shared import SEATS, _activate, _receipt, _review
    from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool

    drive = env.root / "drive"
    script = ("import os\nfrom pathlib import Path\nfrom stat import S_IXUSR\n"
              "assert os.environ['IN_FAKE_CONTAINER'] == '1'\n"
              "print(bool(Path(__file__).stat().st_mode & S_IXUSR), Path('assets/empty').is_dir())\n")
    ctx, drive = _installed_skill(env, monkeypatch, drive / "skills" / "external", "probe", script)
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-review-key")
    monkeypatch.setattr(skill_lifecycle_queue, "_send_progress", lambda *_a, **_kw: None)
    probe = capability_evidence.probe
    monkeypatch.setattr(capability_evidence, "probe", lambda *a, **kw: probe(*a, **{**kw, "allow_fetch": False}))
    set_review_pool(monkeypatch, pool_roster(*(pool_seat(f"seat-{i}", route) for i, route in enumerate(SEATS))))
    staging = env.work / "staging"
    docker = _managed_skill_flow(env, monkeypatch, staging, env.work / "skill-state")
    workspace = env.work / "workspace"
    workspace.mkdir()
    installed = find_skill(drive, "probe")
    assert installed and not installed.load_error
    live, digest = installed.skill_dir, installed.content_hash
    assert not work_domain.is_work(live)
    source = workspace / "replacement"
    shutil.copytree(live, source)
    if change == "executable":
        (source / "scripts" / "run.py").chmod(0o755)
    else:
        (source / "assets" / "empty").mkdir(parents=True)

    def run_script():
        raw = skill_exec._handle_skill_exec(ctx, skill="probe", script="run.py", args=[])
        result = json.loads(raw)
        assert result["exit_code"] == 0, result
        return result["stdout"].split()

    assert run_script() == ["False", "False"]
    home = staging / "skills" / "probe" / digest
    assert (home / "scripts" / "run.py").is_file()  # The old installation already has a cached work copy.
    dependency_marker = home / ".ouroboros_env" / "built-marker.txt"
    dependency_marker.parent.mkdir()
    dependency_marker.write_bytes(b"built dependencies stay")
    writer = _registry(env, workspace, task_id="candidate-writer")
    writer._ctx.workspace_mode = "external_workspace"
    candidate = {"root": "active_workspace", "path": source.name}
    world = SimpleNamespace(live=live, writer=writer, sent=[], candidate=candidate)
    old = live.stat().st_ino
    review = _review(world, monkeypatch)
    assert review["content_hash"] == digest
    assert _receipt(_activate(world, review))["ok"]
    assert live.stat().st_ino != old
    expected = ["True", "False"] if change == "executable" else ["False", "True"]
    assert [str(bool((live / "scripts" / "run.py").stat().st_mode & stat.S_IXUSR)),
            str((live / "assets" / "empty").is_dir())] == expected
    assert run_script() == expected
    assert dependency_marker.read_bytes() == b"built dependencies stay"

    with monkeypatch.context() as patch:
        def no_recopy(*_args):
            pytest.fail("an unchanged admitted work copy should be reused")

        patch.setattr(work_domain, "import_tree", no_recopy)
        assert run_script() == expected

    if change == "executable":
        (home / "scripts" / "run.py").chmod(0o644)
    else:
        (home / "assets" / "empty").rmdir()
    assert run_script() == expected  # Same installation and bytes: the changed work copy is repaired.
    assert dependency_marker.read_bytes() == b"built dependencies stay"
    assert not docker.records()


@pytest.mark.parametrize("bucket", ["external", "ouroboroshub"])
def test_managed_script_activation_reports_and_runs_a_ready_replacement(env, monkeypatch, bucket):
    from ouroboros import capability_evidence, skill_lifecycle_queue, work_skill_payloads
    from ouroboros.marketplace import isolated_deps
    from ouroboros.marketplace.install_specs import install_specs_hash
    from ouroboros.skill_loader import find_skill, skill_state_dir
    from ouroboros.skill_readiness import skill_readiness_for_execution
    from ouroboros.tools import skill_exec
    from tests._skill_candidate_activation_shared import SEATS, _activate, _receipt, _review
    from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool

    drive = env.root / "drive"
    ctx, drive = _installed_skill(env, monkeypatch, drive / "skills" / bucket, "probe", "print('old')\n")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-review-key")
    monkeypatch.setattr(skill_lifecycle_queue, "_send_progress", lambda *_a, **_kw: None)
    probe = capability_evidence.probe
    monkeypatch.setattr(capability_evidence, "probe", lambda *a, **kw: probe(*a, **{**kw, "allow_fetch": False}))
    set_review_pool(monkeypatch, pool_roster(*(pool_seat(f"seat-{i}", route) for i, route in enumerate(SEATS))))
    docker = _managed_skill_flow(env, monkeypatch, env.work / "staging", env.work / "skill-state")
    installed = find_skill(drive, "probe")
    assert installed and not installed.load_error and not work_domain.is_work(installed.skill_dir)
    live = installed.skill_dir
    note = ".ouroboroshub.json"
    workspace = env.work / "workspace"
    workspace.mkdir()
    source = workspace / "replacement"
    shutil.copytree(live, source)
    if bucket == "ouroboroshub":
        (live / note).write_text('{"source":"ouroboroshub","slug":"probe"}', encoding="utf-8")
    manifest = source / "SKILL.md"
    manifest.write_text(manifest.read_text(encoding="utf-8").replace(
        "scripts:\n", "dependencies:\n  npm:\n    - fixture-package\nscripts:\n"), encoding="utf-8")
    (source / "scripts" / "run.py").write_text(
        "import os\nfrom pathlib import Path\n"
        "assert os.environ['IN_FAKE_CONTAINER'] == '1'\n"
        "assert not Path('.ouroboroshub.json').exists()\n"
        "print('new', Path('.ouroboros_env/built-marker.txt').read_text())\n", encoding="utf-8")
    builds = []

    def record_synthetic_build(root, name, home, specs, *, review_dir):
        assert root == drive and name == "probe" and review_dir == live and work_domain.is_work(home)
        assert [(spec["kind"], spec["package"]) for spec in specs] == [("npm", "fixture-package")]
        builds.append(home)
        dep_dir = isolated_deps.isolated_env_dir(home)
        dep_dir.mkdir()
        (dep_dir / "built-marker.txt").write_text("synthetic", encoding="utf-8")
        record = {"status": "installed", "specs_hash": install_specs_hash(specs), "work_dir": str(home)}
        for path in (dep_dir / isolated_deps.FINGERPRINT_FILENAME,
                     skill_state_dir(drive, name) / isolated_deps.DEPS_STATE_FILENAME):
            path.write_text(json.dumps(record), encoding="utf-8")

    monkeypatch.setattr(isolated_deps, "install_isolated_dependencies", record_synthetic_build)

    def run_script():
        raw = skill_exec._handle_skill_exec(ctx, skill="probe", script="run.py", args=[])
        assert raw.startswith("{"), raw
        return json.loads(raw)

    writer = _registry(env, workspace, task_id="candidate-writer")
    writer._ctx.workspace_mode = "external_workspace"
    world = SimpleNamespace(live=live, writer=writer, sent=[],
                            candidate={"root": "active_workspace", "path": source.name})
    review = _review(world, monkeypatch)
    assert run_script()["stdout"].strip() == "old" and not builds
    receipt = _receipt(_activate(world, review))
    assert receipt["ok"], receipt
    assert receipt["readiness_blockers"] == [], receipt
    assert receipt["activation"] == "active", receipt
    assert receipt["deps_status"] == "installed" and len(builds) == 1, receipt
    current = find_skill(drive, "probe")
    home = work_skill_payloads.deps_home(drive, current)
    assert home == builds[0] and not (live / ".ouroboros_env").exists()
    assert (live / note).is_file() == (bucket == "ouroboroshub")
    assert note not in work_skill_payloads.recorded_copy(drive, "probe")["entries"]

    def no_recopy(*_args):
        pytest.fail("readiness and execution reuse the existing work copy")

    monkeypatch.setattr(work_domain, "import_tree", no_recopy)
    assert skill_readiness_for_execution(drive, current).ready
    ran = run_script()
    assert ran["exit_code"] == 0 and ran["stdout"].strip() == "new synthetic", ran
    (isolated_deps.isolated_env_dir(home) / isolated_deps.FINGERPRINT_FILENAME).unlink()
    readiness = skill_readiness_for_execution(drive, current)
    assert not readiness.ready and readiness.blockers == ["deps_not_ready:missing"]
    assert not docker.records()


def test_managed_script_keeps_a_marketplace_filename_outside_its_install_bucket(env, monkeypatch):
    from ouroboros import work_skill_payloads
    from ouroboros.skill_loader import find_skill

    installed_root = env.root / "external"
    _, drive = _installed_skill(env, monkeypatch, installed_root, "probe", "print('unused')\n")
    note = installed_root / "probe" / ".ouroboroshub.json"
    note.write_text("ordinary payload\n", encoding="utf-8")
    _managed_skill_flow(env, monkeypatch, env.work / "staging", env.work / "skill-state")
    loaded = find_skill(drive, "probe")
    home = work_skill_payloads.materialize_skill(drive, loaded, loaded.content_hash)
    assert (home / note.name).read_bytes() == note.read_bytes()


def _clean_filter_witness(env, repo):
    """The repository's own clean filter, recording which side ran it (``IN_FAKE_CONTAINER`` is the container's)."""
    witness, script = env.root / "filter-ran", env.root / "mark-clean.sh"
    script.write_text(f"#!/bin/sh\nprintf '%s\\n' \"${{IN_FAKE_CONTAINER:-service}}\" >> {witness}\ncat\n", encoding="utf-8")
    script.chmod(0o755)
    _git(repo, "config", "filter.mark.clean", str(script))
    (repo / ".gitattributes").write_text("*.txt filter=mark\n", encoding="utf-8")
    return witness


def test_an_exact_bytes_write_and_an_ignored_output_are_judged_only_through_the_work_domain(env, monkeypatch):
    """A write of the bytes a work file already holds is recognized through the confined intake: a typed no-effect,
    with no write in the container. A link on the way to a service file never compares that file's bytes, so the
    answer is no oracle of them. Which written paths Git ignores is asked of the repository's own Git, in the container."""
    docker = _managed(env, monkeypatch)
    repo = _work_repo(env.work / "app", {"same.txt": "same bytes\n", ".gitignore": "dist/\n"})
    service = env.root / "service-only"
    service.mkdir()
    (service / "token.txt").write_text("SERVICE SECRET\n", encoding="utf-8")
    (repo / "linked").symlink_to(service, target_is_directory=True)
    registry = _registry(env, repo)
    where = {"root": "active_workspace"}
    with service_effects_on(env.work, service, allowed_opens=(str(env.work),)) as seen:
        same = registry.execute_result("write_file", {**where, "path": "same.txt", "content": "same bytes\n"})
        probe = registry.execute_result("write_file", {**where, "path": "linked/token.txt", "content": "SERVICE SECRET\n"})
        ignored = registry.execute_result("write_file", {**where, "path": "dist/report.txt", "content": "made\n"})
    assert seen == [], seen
    assert same.meta.get("operation_outcome") == "completed_no_effect", same
    assert not [call for call in attached(docker, "mv -f") if "same.txt" in " ".join(call)]
    assert probe.meta.get("operation_outcome") != "completed_no_effect", probe
    assert attached(docker, "check-ignore") and "Retained file outputs: dist/report.txt" in ignored.text, ignored
    assert ignored.meta.get("changed_paths") == ["dist/report.txt"], ignored


@pytest.mark.parametrize("failure", ["refused", "unsettled", "exit"])
def test_git_that_cannot_say_what_it_ignores_leaves_a_landed_write_reported_as_landed(env, monkeypatch, failure):
    """Capture cannot undo a landed write: a refusal, an unconfirmed end or Git's own failure means Git did not say,
    and the write keeps its typed receipt, with nothing asking for a retry."""
    _managed(env, monkeypatch)
    repo = _work_repo(env.work / "app", {".gitignore": "dist/\n"})
    registry = _registry(env, repo)
    original = work_domain.run

    def run(cmd, **kwargs):
        if list(cmd[:2]) != ["git", "check-ignore"]:
            return original(cmd, **kwargs)
        if failure == "refused":
            raise work_domain.WorkDomainRefused("nothing was started")
        arrived = subprocess.CompletedProcess(cmd, 0 if failure == "unsettled" else 128, b"dist/report.txt\0", b"")
        if failure == "unsettled":
            raise work_domain.WorkDomainUnsettled("backend unconfirmed", arrived)
        return arrived

    monkeypatch.setattr(work_domain, "run", run)
    written = registry.execute_result("write_file", {"root": "active_workspace", "path": "dist/report.txt", "content": "made\n"})
    assert "⚠️" not in written.text and "Retained file outputs" not in written.text, written
    assert written.meta.get("changed_paths") == ["dist/report.txt"], written
    assert (repo / "dist" / "report.txt").read_text() == "made\n"


@pytest.fixture
def container_git_observation(monkeypatch):
    # One tree listing runs several Git commands, each through three fresh Python CLIs (#6334).
    # These tests need the full listing, including changes made outside the tool trace.
    from ouroboros import mutation_attribution, tree_reading

    monkeypatch.setattr(mutation_attribution, "OBSERVE_SEC", 90)
    monkeypatch.setattr(tree_reading, "OBSERVE_SEC", 90)


@pytest.mark.usefixtures("container_git_observation")
def test_a_work_folders_attribution_is_taken_by_its_own_git_and_confined_reads(env, monkeypatch):
    """The admission baseline of a work Git folder, its candidates, its commit epoch and its terminal snapshot: the
    repository's Git (whose filters are its own) runs only in the container, a dirty file is fingerprinted through
    the confined intake and a dirty link by its own text, and the service's own repository stays the service's."""
    from ouroboros.mutation_attribution import (
        advance_mutation_baseline,
        attributed_commit_paths,
        attributed_git_candidates,
        capture_root_baseline,
        record_terminal_mutation_candidates,
        try_reanchor_stale_baseline,
    )
    from ouroboros.task_results import STATUS_RUNNING, write_task_result

    docker = _managed(env, monkeypatch)
    system, data = _work_repo(env.root / "serving", {"body.py": "BODY = 1\n"}), env.root / "drive"
    data.mkdir()
    repo = _work_repo(env.work / "app", {"a.txt": "one\n"})
    witness = _clean_filter_witness(env, repo)
    (repo / "a.txt").write_text("own\n", encoding="utf-8")  # one size: Git must run the filter to tell it changed
    secret = env.root / "service-only.txt"
    secret.write_text("SERVICE SECRET\n", encoding="utf-8")
    (repo / "owner-link").symlink_to(secret)
    write_task_result(data, "exec-task", STATUS_RUNNING)
    with service_effects_on(env.work, secret, allowed_opens=(str(env.work),)) as seen:
        evidence = capture_root_baseline(data, {"id": "exec-task"}, system_repo=system, workspace=repo, conversation=False)
    assert seen == [], seen
    assert set(witness.read_text().split()) == {"1"}, "the repository's filter ran only in the container"
    rows = {row["surface_type"]: row for row in evidence["baseline"]["surfaces"]}
    assert sorted(rows) == ["external_workspace", "system_repo"] and rows["external_workspace"]["canonical_root"] == str(repo)
    dirty = rows["external_workspace"]["git"]["dirty_fingerprints"]
    assert dirty["owner-link"] == {"kind": "symlink", "target": str(secret)}, dirty
    assert dirty["a.txt"]["sha256"] == hashlib.sha256(b"own\n").hexdigest(), dirty

    work_domain.write_text(repo / "b.txt", "two\n")
    with service_effects_on(env.work, secret, allowed_opens=(str(env.work),)) as seen:
        found = attributed_git_candidates(data, "exec-task", repo)
    assert seen == [], seen
    assert found["candidates"] == ["b.txt"] and found["blockers"] == [], found
    assert found["excluded_preexisting_dirty"] == [".gitattributes", "a.txt", "owner-link"], found

    _git(repo, "add", "b.txt")
    _git(repo, "commit", "-qm", "the task's own commit")
    head = _git(repo, "rev-parse", "HEAD").decode().strip()
    with service_effects_on(env.work, secret, allowed_opens=(str(env.work),)) as seen:
        advance_mutation_baseline(data, "exec-task", repo, commit=head)
        committed = attributed_commit_paths(data, "exec-task", repo)
        terminal = record_terminal_mutation_candidates(data, "exec-task")
    assert seen == [], seen
    assert committed == ["b.txt"], committed
    [row] = [row for row in terminal["terminal_candidate_snapshot"]["surfaces"] if row["surface_type"] == "external_workspace"]
    assert row["blockers"] == [] and row["base_commit"] == head, row

    (repo / "c.txt").write_text("someone else's\n", encoding="utf-8")
    _git(repo, "add", "c.txt")
    _git(repo, "commit", "-qm", "a foreign commit")
    with service_effects_on(env.work, secret, allowed_opens=(str(env.work),)) as seen:
        reanchored = try_reanchor_stale_baseline(data, "exec-task", repo)
    assert seen == [] and reanchored is True, seen

    (env.work / "app").rename(env.work / "app-moved")  # the employee makes the folder a link to a service repository
    service_repo = _work_repo(env.root / "service-repo", {"kept.txt": "the service's\n"})
    (env.work / "app").symlink_to(service_repo, target_is_directory=True)
    write_task_result(data, "later-task", STATUS_RUNNING)
    with service_effects_on(env.work, service_repo, allowed_opens=(str(env.work),)) as seen:
        later = capture_root_baseline(data, {"id": "later-task"}, system_repo=system, workspace=env.work / "app", conversation=True)
    assert seen == [], seen  # its spelling stays the work domain's: no service Git was steered to that repository
    assert [row["canonical_root"] for row in later["baseline"]["surfaces"]] == [str(env.work / "app")], later
    assert attached(docker, "status") and not docker.records()


@pytest.mark.usefixtures("container_git_observation")
def test_a_work_folder_mapped_at_another_address_is_still_its_own_git_tree(env, monkeypatch):
    """Git in the container prints the container's spelling of the folder, so no printed address decides whether the
    admitted folder is its own tree: the service's spelling stays the surface's identity."""
    from ouroboros.mutation_attribution import capture_root_baseline
    from ouroboros.task_results import STATUS_RUNNING, write_task_result

    backend = env.root / "container-view"
    _managed(env, monkeypatch, executor={**section(env)["executor"], "path_mappings": [
        {"host_path": str(env.work), "backend_path": str(backend)}]})
    folder, data, system = env.work / "app", env.root / "drive", env.root / "system"
    for created in (folder, data, system):
        created.mkdir()
    view = _work_repo(backend / "app", {"a.txt": "one\n"})
    write_task_result(data, "exec-task", STATUS_RUNNING)
    evidence = capture_root_baseline(data, {"id": "exec-task"}, system_repo=system, workspace=folder, conversation=True)
    assert evidence is not None, "the admitted folder is its own Git tree at either spelling"
    [row] = evidence["baseline"]["surfaces"]
    assert (row["surface_type"], row["canonical_root"]) == ("external_workspace", str(folder)), row
    assert row["git"]["base_commit"] == _git(view, "rev-parse", "HEAD").decode().strip(), row


@pytest.mark.usefixtures("container_git_observation")
def test_a_results_material_is_read_and_kept_through_the_work_domain(env, monkeypatch):
    """``produced_material`` over a managed folder at its real consumers: identities and retained copies arrive
    through the confined intake, a folder the employee made a link after the write is the work domain's own read and
    never a service file, a produced link is its own text, and the words of the change come from the container's Git.
    The mocked ``cat`` is the namespace boundary a real container gives; the service opens nothing there by name."""
    from functools import partial
    from ouroboros import mutation_attribution, result_material
    from ouroboros.mutation_attribution import capture_root_baseline
    from ouroboros.result_material import answer_text, produced_material
    from ouroboros.task_results import STATUS_RUNNING, write_task_result

    # LiveReads binds its default before the fixture sets the simulated container's budget.
    monkeypatch.setattr(result_material, "LiveReads", partial(mutation_attribution.LiveReads,
                                                             seconds=mutation_attribution.OBSERVE_SEC))
    docker = _managed(env, monkeypatch)
    repo = _work_repo(env.work / "app", {"kept.py": 'MESSAGE = "Keeps the value."\n'})
    registry = _registry(env, repo)
    ctx, data = registry._ctx, env.root / "drive"
    write_task_result(data, ctx.task_id, STATUS_RUNNING)
    baseline = capture_root_baseline(data, {"id": ctx.task_id}, system_repo=env.root / "system", workspace=repo, conversation=True)
    assert baseline and baseline["baseline"]["surfaces"][0].get("git", {}).get("dirty_paths") == [], baseline
    calls = []
    kept_text = 'MESSAGE = "Keeps the new value."\n'
    for path, content in (("kept.py", kept_text), ("out/result.txt", "the made result\n")):
        result = registry.execute_result("write_file", {"root": "active_workspace", "path": path, "content": content})
        assert result.meta.get("changed_paths") == [path], result
        calls.append({"tool": "write_file", "args": {"path": path}, "is_error": False, "status": "ok",
                      "tool_result_meta": dict(result.meta)})  # as the loop records it
    ctx._execution_trace = {"tool_calls": calls}
    work_domain.make_symlink(repo / "made-link", "kept.py")
    service = env.root / "service-only"
    service.mkdir()
    (service / "result.txt").write_text("SERVICE SECRET\n", encoding="utf-8")
    (repo / "out").rename(repo / "out-was")
    (repo / "out").symlink_to(service, target_is_directory=True)
    view, container = b"THE WORK DOMAIN'S VIEW\n", work_domain.run_in_work

    def run_in_work(argv, **kwargs):
        if list(argv[:2]) == ["cat", "--"] and str(repo / "out") in str(argv[2]):
            kwargs["stdout"].write(view)
            return subprocess.CompletedProcess(argv, 0, b"", b"")
        return container(argv, **kwargs)

    monkeypatch.setattr(work_domain, "run_in_work", run_in_work)
    with service_effects_on(env.work, service, allowed_opens=(str(env.work),)) as seen:
        produced = produced_material(ctx)
        subject = answer_text(reply="done", produced=produced, verification="checked")
    assert seen == [], seen
    listed = {item["path"]: item for item in produced["files"]}
    assert str(repo / "made-link") in listed, (produced["issues"], sorted(listed), _records(env))
    kept = listed[str(repo / "kept.py")]
    assert kept["sha256"] == hashlib.sha256(kept_text.encode()).hexdigest(), kept
    assert pathlib.Path(kept["retained"]).read_text(encoding="utf-8") == kept_text, kept
    assert json.loads(listed[str(repo / "made-link")]["link"]) == "kept.py" and "retained" not in listed[str(repo / "made-link")]
    planted = listed[str(repo / "out" / "result.txt")]
    assert planted["sha256"] == hashlib.sha256(view).hexdigest(), planted
    assert pathlib.Path(planted["retained"]).read_bytes() == view, planted
    assert produced["workspace"] == str(repo) and "SERVICE SECRET" not in subject, subject
    assert "Keeps the new value." in produced.get("words_section", "") and attached(docker, "cat-file"), produced

    monkeypatch.setenv("PATH", str(env.root / "no-cli"))  # nothing can ask the container now: no evidence of absence
    asked = {item["path"]: item for item in produced_material(ctx)["files"]}[str(repo / "out" / "result.txt")]
    assert asked["sha256"] == "unreadable (FileNotFoundError)" and "retained_gap" in asked, asked


def test_a_browser_file_intake_reads_a_work_file_as_read_file_does_never_through_a_service_path(env, monkeypatch):
    """``mcp_browser_guard`` file intake over a managed workspace, with its real consumers (``read_admission``, the
    session's task store): a direct work file arrives through the confined descent, and a folder the employee made a
    link to a service folder is the work domain's own read (``read_in_work``), never the service file the same
    spelling reaches when the service opens it. Admission is lexical for a work path, so the reader is what decides.
    The mocked ``cat`` is the namespace boundary a real container gives; the service opens nothing there by name."""
    from ouroboros import mcp_browser_guard
    from ouroboros.artifacts import task_artifact_dir_path
    from tests._mcp_task_harness import _ask

    _managed(env, monkeypatch)
    repo = _work_repo(env.work / "app", {"upload/direct.bin": "placeholder\n"})
    direct = b"\x00WORK BYTES\xff\r\n"
    work_domain.write_file(repo / "upload" / "direct.bin", direct)
    service = env.root / "service-only"
    service.mkdir()
    (service / "secret.bin").write_bytes(b"SERVICE SENTINEL")
    (repo / "linked").symlink_to(service, target_is_directory=True)
    assert (repo / "linked" / "secret.bin").read_bytes() == b"SERVICE SENTINEL"  # what a service open would read
    ctx = _registry(env, repo)._ctx
    view, asked, original = b"THE WORK DOMAIN'S VIEW\n", [], work_domain.run_in_work

    def run_in_work(argv, **kwargs):  # the container's own read: ``head -c N`` for a bounded one
        if str(repo / "linked") in str(argv[-1]) and list(argv[:1]) in (["cat"], ["head"]):
            asked.append(list(map(str, argv)))
            return subprocess.CompletedProcess(argv, 0, view[:int(argv[2])] if argv[0] == "head" else view, b"")
        return original(argv, **kwargs)

    monkeypatch.setattr(work_domain, "run_in_work", run_in_work)
    guard = mcp_browser_guard.BrowserGuard(ctx)
    try:
        with service_effects_on(env.work, service, allowed_opens=(str(env.work),)) as seen:
            answer = _ask(guard, {"action": "file_intake",
                                  "files": [{"path": "upload/direct.bin"}, {"path": "linked/secret.bin"}]})
            missing = _ask(guard, {"action": "file_intake", "files": [{"path": "upload/absent.bin"}]})
            folder = _ask(guard, {"action": "file_intake", "files": [{"path": "upload"}]})
        assert seen == [], seen
        assert answer.get("block") == "" and [row["name"] for row in answer["files"]] == ["direct.bin", "secret.bin"], answer
        store = task_artifact_dir_path(env.root / "drive", ctx.task_id)
        got = [pathlib.Path(row["path"]).read_bytes() for row in answer["files"]]
        assert got == [direct, view] and all(pathlib.Path(row["path"]).is_relative_to(store) for row in answer["files"])
        assert asked and all(argv[-1].endswith("linked/secret.bin") for argv in asked), asked
        assert asked[0][:3] == ["head", "-c", str(mcp_browser_guard.FILE_INTAKE_BYTES - len(direct) + 1)], asked
        assert missing == {"block": "BROWSER_FILE_INTAKE_BLOCKED: file 1 of 1 does not exist"}, missing
        assert folder == {"block": "BROWSER_FILE_INTAKE_BLOCKED: file 1 of 1 is a folder; select each file in it"}, folder

        def unavailable(argv, **kwargs):  # the work domain cannot read it: refused, never the service's bytes
            return subprocess.CompletedProcess(argv, 1, b"", b"Permission denied")

        monkeypatch.setattr(work_domain, "run_in_work", unavailable)
        refused = _ask(guard, {"action": "file_intake", "files": [{"path": "linked/secret.bin"}]})
        assert set(refused) == {"block"} and "file 1 of 1 cannot be read" in refused["block"], refused
    finally:
        guard.close()
    kept = b"".join(path.read_bytes() for path in store.rglob("*") if path.is_file())
    assert b"SERVICE SENTINEL" not in kept


@pytest.mark.parametrize("mapping", ["identical", "another_address"])
def test_a_checkout_registration_in_a_work_repository_is_read_confined_by_its_own_spelling(env, monkeypatch, mapping):
    """A work repository's Git directory and a checkout's registration there are read through the confined descent
    and compared by the repository's own spellings (``worktree_removal``); the service opens, lists or resolves nothing
    in the work tree by its pathname. A Finder file or a folder without ``gitdir`` is an entry Git lists nowhere; a link
    there is unread evidence and refuses. Git's list matches only as spelled. Where the container spells a checkout
    otherwise, or a wave would put the checkout in the service's data root, preparation refuses before creating the
    copy. The successful call to the lower-level helper tests identical work paths, not a wave spanning domains."""
    from types import SimpleNamespace

    from ouroboros import worktree_removal
    from ouroboros.tools.review_checkout import (
        CheckoutPreparationUnconfirmed, _checkout_offer_hold, _discard_checkout, _materialize_checkout, _registration,
    )
    from ouroboros.tools.review_subject import ReviewSubjectSpec, freeze_subject, isolated_checkout
    from ouroboros.worktree_removal import directory_identity, listed_worktree, worktree_registration_identity

    executor = section(env)["executor"]
    if mapping == "another_address":
        executor = {**executor, "path_mappings": [{"host_path": str(env.work), "backend_path": str(env.root / "view")}]}
    docker = _managed(env, monkeypatch, executor=executor)
    repo = _work_repo(env.work / "app", {"a.txt": "one\n"})
    checkout, common = env.work / "checkouts" / "repo.noindex", repo / ".git"
    _git(repo, "worktree", "add", "--detach", str(checkout), "HEAD")
    service_checkout = env.root / "service" / "state" / "review_checkouts" / "token" / "repo.noindex"
    assert _registration(str(repo), service_checkout).startswith("unknown (worktree list failed: WorkDomainRefused(")
    for exists in (False, True):
        if exists:
            service_checkout.mkdir(parents=True)
            (service_checkout / "unrelated").write_bytes(b"service files")
        with service_effects_on(env.work, env.root / "service", allowed_opens=(str(env.work),)) as seen:
            with pytest.raises(CheckoutPreparationUnconfirmed, match="registration could not be read: .*same domain"):
                _materialize_checkout(str(repo), service_checkout.parent, service_checkout, None, task_id="task-one")
        assert not seen and (env.root / "service").exists() is exists
    assert (service_checkout / "unrelated").read_bytes() == b"service files"
    if mapping == "another_address":
        assert _registration(str(repo), checkout).startswith("unknown (worktree list failed: WorkDomainRefused(")
        assert _checkout_offer_hold(checkout, {}, "") == "checkout_ownership_unproven"
        with pytest.raises(ValueError, match="at another address"):
            worktree_registration_identity(common, checkout)
        with pytest.raises(CheckoutPreparationUnconfirmed, match="identical paths"):
            _materialize_checkout(str(repo), checkout.parent, checkout, None, task_id="task-one")
        return
    ctx = SimpleNamespace(drive_root=env.root / "data")
    spec = ReviewSubjectSpec(root_kind="active_workspace", root=str(repo), kind="index",
                             governance_root=str(env.root / "service"))
    reserved = ctx.drive_root / "state" / "review_checkouts" / "service-round"
    (repo / "a.txt").write_bytes(b"two\n")
    _git(repo, "add", "a.txt")
    with service_effects_on(env.work, reserved, allowed_opens=(str(env.work),)) as seen:
        with pytest.raises(CheckoutPreparationUnconfirmed, match="isolated checkout domain unavailable: .*same domain"):
            with isolated_checkout(ctx, spec, token=lambda _frozen: reserved.name):
                pytest.fail("a service-root checkout cannot become the work-domain reader")
        frozen = freeze_subject(ctx, spec)
    assert not seen and not reserved.exists(), seen
    assert not any(attached(docker, verb) for verb in ("worktree add", "read-tree", "worktree remove"))

    assert _registration(str(repo), checkout) == "registered"  # Git in the container prints the service's spelling
    with service_effects_on(env.work, allowed_opens=(str(env.work),)) as seen:
        identity, linked = directory_identity(common), worktree_registration_identity(common, checkout)
        with monkeypatch.context() as reads:
            reads.setattr(worktree_removal, "_registry_entries", lambda *_: pytest.fail("preview may not list Git"))
            reads.setattr(work_domain, "run_in_work", lambda *_a, **_k: pytest.fail("preview may not run commands"))
            assert _checkout_offer_hold(checkout, {}, "") == ""
    assert seen == [], seen
    assert identity[0] == str(common) and linked[0] == str(common / "worktrees" / "repo.noindex"), (identity, linked)
    _git(repo, "worktree", "lock", "--reason", "retained outside Free", str(checkout))
    with service_effects_on(env.work, allowed_opens=(str(env.work),)) as seen, monkeypatch.context() as reads:
        reads.setattr(worktree_removal, "_registry_entries", lambda *_: pytest.fail("preview may not list Git"))
        reads.setattr(work_domain, "run_in_work", lambda *_a, **_k: pytest.fail("preview may not run commands"))
        assert _checkout_offer_hold(checkout, {}, "") == "checkout_git_locked"
    assert seen == [], seen
    _git(repo, "worktree", "unlock", str(checkout))
    service_admin = env.root / "service" / "fake-admin"
    service_admin.mkdir()
    (service_admin / "gitdir").write_text(str(checkout / ".git"), encoding="utf-8")
    gitfile = (checkout / ".git").read_bytes()
    (checkout / ".git").write_text(f"gitdir: {service_admin}\n", encoding="utf-8")
    with monkeypatch.context() as host, service_effects_on(env.work, service_admin, allowed_opens=(str(env.work),)) as seen:
        lstat = work_domain.lstat

        def no_service_stat(path):
            assert not pathlib.Path(path).is_relative_to(service_admin)
            return lstat(path)

        host.setattr(work_domain, "lstat", no_service_stat)
        assert _checkout_offer_hold(checkout, {}, "") == "checkout_ownership_unproven"
        with pytest.raises(ValueError, match="outside its registry"):
            worktree_registration_identity(common, checkout)
    assert not seen
    (checkout / ".git").write_bytes(gitfile)
    os.unlink(checkout / ".git")  # no forward link: the registration is found by its backlink among Git's entries
    (common / "worktrees" / ".DS_Store").write_bytes(b"\0\0\0\1Bud1")
    (common / "worktrees" / "half-made").mkdir()
    with service_effects_on(env.work, allowed_opens=(str(env.work),)) as seen:
        found = worktree_registration_identity(common, checkout)
        assert worktree_registration_identity(common, checkout, linked_only=True) == []
    assert seen == [] and found == linked, (seen, found)
    (common / "worktrees" / "linked").symlink_to(common / "worktrees" / "repo.noindex", target_is_directory=True)
    with pytest.raises(ValueError, match="is a link this cannot read"):
        worktree_registration_identity(common, checkout)

    def git(rc, rows=(), err=""):
        out = "".join(f"worktree {row}\0HEAD {'0' * 40}\0detached\0\0" for row in rows)
        return lambda _args, _timeout: (rc, out, err)
    with monkeypatch.context() as host:
        for name in ("realpath", "samefile"):
            host.setattr(os.path, name, lambda *_a, **_k: pytest.fail("a work path is never resolved on this host"))
        host.setattr(worktree_removal, "repo_worktrees_registry", lambda *_a, **_k: pytest.fail("no host fallback"))
        assert listed_worktree(repo, checkout, git=git(0, [str(checkout)]), literal=True) == (
            "registered", str(checkout), "")
        elsewhere = str(env.root / "view" / "checkouts" / "repo.noindex")
        assert listed_worktree(repo, checkout, git=git(0, [elsewhere]), literal=True)[0] == "not listed"
        unknown = git(129, err="error: unknown switch `z'\n")
        assert listed_worktree(repo, checkout, git=unknown, literal=True) == ("unknown", "", "")

    new = env.work / "state" / "review_checkouts" / "token" / "repo.noindex"
    with service_effects_on(env.work, allowed_opens=(str(env.work),)) as seen:
        _materialize_checkout(str(repo), new.parent, new, frozen)
        assert work_domain.read_bytes(new / "a.txt", strict=True) == b"two\n"
        assert _discard_checkout(str(repo), new.parent, new) == ""
    assert not seen and not new.parent.exists(), seen
    assert attached(docker, "worktree add") and attached(docker, "read-tree") and attached(docker, "worktree remove")


def _finished_work_copies(env, monkeypatch, *, linked=False):
    """A managed work repository and a maker of finished plain copies of it. ``linked``: the administrator's mapping
    names a folder that is a link on this host; the container knows only that name, so its Git writes it."""
    from ouroboros import subagent_worktrees as trees
    from tests._store_shared import seed_result
    from tests.test_store import document

    work = env.work
    if linked:
        work = env.root / "mapped"
        work.symlink_to(env.work, target_is_directory=True)
    _managed(env, monkeypatch, staging_root=str(work / "staging"), executor={
        **section(env)["executor"], "path_mappings": [{"host_path": str(work), "backend_path": str(work)}]})
    data = env.root / "service-data"
    data.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(env.root / "service-copies"))
    repo = _work_repo(work / "app", {"a.txt": "base\n", "still.txt": "untouched\n"})

    def finished(task):
        # ``provision_worktree`` resolves its source, which a linked mapping refuses: the inner maker keeps the spelling.
        copy = pathlib.Path(trees._provision_git_copy(target_root=repo, task_id=task, snapshot_id=f"task_{task}",
                                                      data_dir=data, task_copy=True).path)
        seed_result(data, task, document(task, "completed"))
        assert copy.parent == work / "staging" / "copies"
        for link in (copy / ".git", repo / ".git" / "worktrees" / copy.name / "gitdir"):
            link.write_text(link.read_text(encoding="utf-8").replace(str(env.work), str(work)), encoding="utf-8")
        return copy

    return data, finished


@pytest.mark.parametrize("linked", [False, True], ids=["plain_root", "linked_root"])
def test_a_finished_copy_in_the_work_container_is_held_saved_and_retried_like_any_other(env, monkeypatch, linked):
    """One copy, one root: the check and the removal both use the staging root a work copy lives under, so the
    automatic pass holds it by name, saves it before the first unlink and finishes an interrupted removal from that
    save, and the owner's discard reaches what no save can take."""
    from ouroboros import subagent_worktrees as trees, task_source_store as tss, workspace_residual as residual
    from tests.test_body_candidate_retention import owe

    data, finished = _finished_work_copies(env, monkeypatch, linked=linked)

    def sweep():
        reasons = {}
        return trees.prune_orphans(data_dir=data, retention_days=0, live=lambda _task: False,
                                   reasons=reasons)["removed"], reasons

    def saved():
        return {row["path"]: tss.get_source_bytes(data, "child", row["path"])
                for row in tss.list_sources(data, "child", category="workspace_residual")}

    copy = finished("child")
    (copy / "a.txt").write_text("the helper's edit\n", encoding="utf-8")
    (copy / "new.txt").write_text("the helper's file\n", encoding="utf-8")
    debt = owe(data, "another", copy)
    assert sweep() == (0, {str(copy): "kept_service_capture_owed"}) and (copy / "new.txt").is_file() and not saved()
    debt.unlink()

    def cut(path, **_options):  # the removal ends after one file and Git's own link
        (path / "a.txt").unlink()
        (path / ".git").unlink()
        raise KeyboardInterrupt

    with monkeypatch.context() as interrupted:
        interrupted.setattr(work_domain, "remove_tree", lambda path, **options: cut(path) if path == copy else None)
        with pytest.raises(KeyboardInterrupt):
            sweep()
    first = saved()
    assert trees._record_at(copy, data)["retiring"] and {b"the helper's edit\n", b"the helper's file\n"} <= set(first.values())
    assert sweep() == (1, {}) and not copy.exists() and saved() == first

    nested = finished("nested")
    _work_repo(nested / "vendored", {"kept.txt": "a repository no save can take\n"})
    assert sweep() == (0, {str(nested): "capture_unproven"}) and nested.is_dir()
    row = trees._record_at(nested, data)
    offer = residual.discard_offer(row, data, lambda _task: False, trees._resolve_root(None, nested))
    assert residual.discard_unsaved_copy(row, offer["signature"], data_dir=data, live=lambda _task: False,
                                         nested=offer["nested"]) and not nested.exists()


def test_a_work_copy_reached_through_a_planted_link_is_never_measured_on_the_service(env, monkeypatch):
    """The work owns its folders and may make one of them a link. The service measures a copy by the confined descent,
    so a checkout of its own behind such a link is neither marked nor removed; the copy itself still retires."""
    from ouroboros import subagent_worktrees as trees, worktree_removal

    data, finished = _finished_work_copies(env, monkeypatch)
    copy = finished("child")
    row, aside = trees._record_at(copy, data), copy.parent.with_name("aside")
    assert worktree_removal.candidate_subject(row, copy)["checkout"][4].endswith("/worktrees/child")
    copy.parent.rename(aside)
    service = env.root / "service-folder"
    subprocess.run(["cp", "-Rp", str(aside), str(service)], check=True)
    copy.parent.symlink_to(service, target_is_directory=True)
    with service_effects_on(service) as seen:
        with pytest.raises((OSError, ValueError)):
            worktree_removal.checkout_identity(copy, pathlib.Path(row["git_dir"]))
    assert seen == []
    reasons = {}
    assert trees.prune_orphans(data_dir=data, retention_days=0, live=lambda _task: False, reasons=reasons)["removed"] == 0
    assert reasons == {str(copy): "changed"} and (service / "child" / "a.txt").is_file()
    copy.parent.unlink()
    aside.rename(copy.parent)
    assert trees._record_at(copy, data) == row
    assert trees.prune_orphans(data_dir=data, retention_days=0, live=lambda _task: False)["removed"] == 1 and not copy.exists()
