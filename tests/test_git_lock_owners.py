"""An ``index.lock`` belongs to whichever process holds it; its age proves nothing.

No reader, retry or boot step removes it: a live writer finishes its own write, and a
step Git refuses returns, in Git's words, as the failed bootstrap or restart it belonged
to (a refused restart abandons the adoption it carried; a failed bootstrap is told in the
owner chat, one line). A replace that Git refused at its first tree step is abandoned as
unapplied, and a Restore whose one reset it refused ends as an aborted update, unrestarted; every
other update refusal keeps the fenced rollback, which runs no destructive command once its
whole target is verified present, so a held lock traps no Update; only stashed owner work
waits, gated, until a start finds Git can apply it. A target that needs an export moves only through
the store switch. Only an index whose content Git reports corrupt is backed up and rebuilt, never
while the lock exists; a rebuild Git refuses puts the original back. Real Git and real writer
processes throughout.
"""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

import supervisor.git_ops as git_ops
from ouroboros.dialogue_store import THREAD_FORMAT

_real_sleep = time.sleep  # the fixtures' own polling; the code under test runs with `_no_retry_sleep`
# A release's dialogue store that reads a thread held by reference: a rollback to its tree resets at once.
DIALOGUE_STORE = f"THREAD_FORMAT = {THREAD_FORMAT!r}\n"


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch):
    """No test here times the retry schedule: `_run_git_resilient`'s pauses between refused
    attempts (one second each) would only add seconds to every refusal."""
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)


def _git(repo, *args, input=None):
    proc = subprocess.run(["git", *args], cwd=repo, input=input, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"fixture git {args!r} failed: {proc.stderr}"
    return proc.stdout.strip()


def _init_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "ouroboros")
    # Real merge/cherry-pick commands need identity too, not only fixture commits.
    for key, value in {"user.name": "Fixture", "user.email": "fixture@example.invalid",
                       "commit.gpgsign": "false"}.items():
        _git(repo, "config", "--local", key, value)
    return repo


def _repo(tmp_path):
    repo = _init_repo(tmp_path)
    (repo / "seed.txt").write_text("committed seed\n", encoding="utf-8")
    _git(repo, "add", "seed.txt")
    _git(repo, "commit", "-qm", "seed")
    return repo


def _backdate(path, seconds=60):
    """Older than any age gate. Windows refuses to re-time a file another process holds
    open; such a lock stays young there, which changes nothing when no age is read."""
    old = time.time() - seconds
    try:
        os.utime(path, (old, old))
    except PermissionError:
        if sys.platform != "win32":
            raise


def _orphan_lock(repo):
    lock = repo / ".git" / "index.lock"
    lock.write_bytes(b"left by a crashed process\n")
    _backdate(lock)
    return lock


@contextlib.contextmanager
def _live_writer(repo):
    """A real ``git update-index`` that holds ``index.lock`` until its stdin closes."""
    blob = _git(repo, "hash-object", "-w", "--stdin", input="first writer payload\n")
    lock = pathlib.Path(_git(repo, "rev-parse", "--path-format=absolute", "--git-path", "index") + ".lock")
    proc = subprocess.Popen(["git", "update-index", "--index-info"], cwd=repo,  # bytes: no CRLF in the path
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    writer = SimpleNamespace(lock=lock, stderr="")

    def finish():
        writer.stderr = proc.communicate(timeout=10)[1].decode("utf-8", "replace")
        return proc.returncode

    writer.finish = finish
    try:
        proc.stdin.write(f"100644 {blob}\tfirst.txt\n".encode())
        proc.stdin.flush()
        deadline = time.monotonic() + 10
        while not lock.exists() and proc.poll() is None and time.monotonic() < deadline:
            _real_sleep(0.01)
        assert lock.exists() and proc.poll() is None, "the fixture writer never took the index lock"
        yield writer
    finally:
        if proc.returncode is None:  # not collected by the test
            proc.kill()
            proc.communicate(timeout=10)


@contextlib.contextmanager
def _lock_after_check(monkeypatch, repo, holder="crashed"):
    from ouroboros.gateway import control

    observed = control._index_lock_precondition
    state = SimpleNamespace(writer=None)
    with contextlib.ExitStack() as stack:
        def check():
            result = observed()
            assert result is None  # the real observation saw no lock
            state.writer = stack.enter_context(_live_writer(repo)) if holder == "live" else None
            state.lock = state.writer.lock if state.writer else _orphan_lock(repo)
            state.inode = state.lock.stat().st_ino
            return result
        monkeypatch.setattr(control, "_index_lock_precondition", check)
        yield state


def _rows(data, kind):
    path = data / "logs" / "supervisor.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return [row for row in map(json.loads, lines) if row.get("type") == kind]


def _worker_env(repo):
    return SimpleNamespace(repo_dir=repo, repo_path=lambda rel: repo / rel)


def test_worker_dirty_check_leaves_a_live_writers_old_lock(tmp_path):
    from ouroboros import agent_startup_checks as checks

    repo = _repo(tmp_path)
    with _live_writer(repo) as writer:
        _backdate(writer.lock)  # older than any age gate
        inode = writer.lock.stat().st_ino
        result, _issues = checks.check_uncommitted_changes(_worker_env(repo))
        assert writer.lock.stat().st_ino == inode
        assert writer.finish() == 0, writer.stderr
    assert result["status"] != checks.UNCHECKED, result
    assert {"seed.txt", "first.txt"} <= set(_git(repo, "ls-files").split())


def test_worker_dirty_check_does_not_refresh_the_index(tmp_path, monkeypatch):
    from ouroboros import agent_startup_checks as checks

    # Production default; the suite's child-environment wrapper would otherwise pin "0".
    monkeypatch.setenv("GIT_OPTIONAL_LOCKS", "1")
    repo = _repo(tmp_path)
    seed = repo / "seed.txt"
    info = seed.stat()
    os.utime(seed, ns=(info.st_atime_ns, info.st_mtime_ns - 10_000_000_000))  # same bytes, stale stat cache
    index = repo / ".git" / "index"
    before = index.read_bytes()

    assert checks.check_uncommitted_changes(_worker_env(repo)) == ({"status": "ok"}, 0)
    assert index.read_bytes() == before, "the worker's status took the optional index lock"


def test_generic_git_capture_leaves_a_live_writers_old_lock(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    blob = _git(repo, "hash-object", "-w", "--stdin", input="contender payload\n")
    with _live_writer(repo) as writer:
        _backdate(writer.lock)
        rc, _out, err = git_ops.git_capture(
            ["git", "update-index", "--add", "--cacheinfo", f"100644,{blob},contender.txt"])
        assert rc != 0 and "index.lock" in err
        assert writer.lock.exists()
        assert writer.finish() == 0, writer.stderr
    entries = set(_git(repo, "ls-files").split())
    assert "first.txt" in entries and "contender.txt" not in entries


@pytest.fixture
def managed_boot(tmp_path, monkeypatch):
    """Real bootstrap -> serialized restart -> safe_restart -> checkout_and_reset -> Git.

    Dependency sync, the import test and remotes are inert."""
    import server

    repo, data = _repo(tmp_path), tmp_path / "data"
    (data / "logs").mkdir(parents=True)
    for name, value in {"REPO_DIR": repo, "DRIVE_ROOT": data, "BRANCH_DEV": "ouroboros",
                        "BRANCH_STABLE": "ouroboros-stable"}.items():
        monkeypatch.setattr(git_ops, name, value)
    monkeypatch.setattr(git_ops, "init", lambda **_kw: None)  # roots pinned above
    monkeypatch.setattr(git_ops, "update_state", lambda mutate, **_kw: mutate({}))
    monkeypatch.setattr(git_ops, "sync_runtime_dependencies", lambda **_kw: (True, "fixture"))
    monkeypatch.setattr(git_ops, "import_test", lambda: {"ok": True})
    for name, value in {"REPO_DIR": repo, "DATA_DIR": data, "_LAUNCHER_MANAGED": True,
                        "_LAUNCHER_MANAGED_REPO_DIR": str(repo)}.items():
        monkeypatch.setattr(server, name, value)
    monkeypatch.setattr(server, "setup_remote_if_configured", lambda *_a: None)
    monkeypatch.setattr(server, "_runtime_branch_defaults", lambda: ("ouroboros", "ouroboros-stable"))
    monkeypatch.setattr(server, "_has_active_evolution_transaction", lambda: False)
    monkeypatch.delenv("OUROBOROS_DISABLE_MANAGED_UPDATES", raising=False)
    monkeypatch.setenv("OUROBOROS_MANAGED_BY_LAUNCHER", "1")  # safe_restart's own read of the launcher's identity
    monkeypatch.setenv("OUROBOROS_MANAGED_REPO_DIR", str(repo))
    return SimpleNamespace(server=server, repo=repo, data=data)


@pytest.mark.parametrize("holder", ["crashed", "live"])
def test_bootstrap_returns_a_refused_checkout_and_keeps_the_lock(managed_boot, holder):
    boot = managed_boot
    head = _git(boot.repo, "rev-parse", "HEAD")
    with contextlib.ExitStack() as stack:
        writer = stack.enter_context(_live_writer(boot.repo)) if holder == "live" else None
        lock = writer.lock if writer else _orphan_lock(boot.repo)
        _backdate(lock)

        ok, message = boot.server._bootstrap_supervisor_repo({}, git_ops)

        assert ok is False and lock.exists()
        assert "git reset --hard HEAD" in message and "index.lock" in message
        assert "no checkout step had changed the working tree" in message  # Git refused the FIRST step
        assert writer is None or writer.finish() == 0
    assert _git(boot.repo, "rev-parse", "HEAD") == head
    assert holder == "crashed" or "first.txt" in _git(boot.repo, "ls-files").split()
    [row] = _rows(boot.data, "checkout_step_failed")
    assert row["reason"] == "bootstrap" and row["returncode"] != 0 and "index.lock" in row["stderr"]


@pytest.mark.parametrize("boot_kind", ["managed_updates_disabled", "local_dev"])
def test_a_held_lock_does_not_fail_a_bootstrap_that_writes_no_index(managed_boot, monkeypatch, boot_kind):
    lock = _orphan_lock(managed_boot.repo)
    if boot_kind == "managed_updates_disabled":
        monkeypatch.setenv("OUROBOROS_DISABLE_MANAGED_UPDATES", "1")
    else:
        monkeypatch.setattr(managed_boot.server, "_LAUNCHER_MANAGED", False)

    ok, message = managed_boot.server._bootstrap_supervisor_repo({}, git_ops)

    assert ok is True, message
    assert lock.exists()


def test_owner_restart_reports_a_refused_checkout_and_does_not_exit(managed_boot, monkeypatch):
    from ouroboros import server_restart

    def must_not_run(*_a, **_kw):
        raise AssertionError("a refused checkout must not proceed to the restart")

    monkeypatch.setattr(server_restart, "_stop_owned_work", must_not_run)
    monkeypatch.setattr(server_restart, "_request_restart_exit", must_not_run)
    with _live_writer(managed_boot.repo) as writer:
        ok, message = server_restart._perform_owner_restart(SimpleNamespace(safe_restart=git_ops.safe_restart))
        assert ok is False and "index.lock" in message
        assert writer.finish() == 0, writer.stderr
    assert "first.txt" in _git(managed_boot.repo, "ls-files").split()


@pytest.mark.parametrize("failing", ["deps", "import"])
def test_an_unmanaged_owner_restart_refuses_before_anything_stops(managed_boot, monkeypatch, failing):
    from ouroboros import server_restart

    def must_not_run(*_a, **_kw):
        raise AssertionError("a refused restart must not stop anything")

    monkeypatch.delenv("OUROBOROS_MANAGED_BY_LAUNCHER")
    monkeypatch.delenv("OUROBOROS_MANAGED_REPO_DIR")
    monkeypatch.setattr(server_restart, "_stop_owned_work", must_not_run)
    monkeypatch.setattr(server_restart, "_request_restart_exit", must_not_run)
    if failing == "deps":
        monkeypatch.setattr(git_ops, "sync_runtime_dependencies", lambda **_kw: (False, "pip exited 1"))
    else:
        monkeypatch.setattr(git_ops, "import_test", lambda: {"ok": False, "returncode": 1, "stderr": "boom"})
    before = _git(managed_boot.repo, "rev-parse", "HEAD"), _git(managed_boot.repo, "status", "--porcelain")

    ok, message = server_restart._perform_owner_restart(SimpleNamespace(safe_restart=git_ops.safe_restart))

    assert ok is False and message.endswith("the checkout was left untouched.")
    assert (_git(managed_boot.repo, "rev-parse", "HEAD"), _git(managed_boot.repo, "status", "--porcelain")) == before


def test_adoption_still_binds_to_a_restart_that_keeps_an_unmanaged_checkout(tmp_path, monkeypatch):
    """Adoption switches at the restart exit (`body_switch`): `safe_restart` only has to leave the tree alone."""
    from ouroboros import body_adoption, body_candidate
    from tests.body_candidate_support import isolate, make_ctx, make_serving, restart_receipt, rich_commit

    serving, data = make_serving(tmp_path), isolate(monkeypatch, tmp_path)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    ctx = make_ctx(serving, data, "root-unmanaged-adoption")
    body_candidate.prepare(ctx)
    cand = rich_commit(ctx.repo_dir)
    body_candidate.record_reviewed_commit(ctx, cand)
    body_adoption.authorize(ctx, cand, reason="adopt it")
    restart_receipt(data, cand, "adopt it")
    for name, value in {"REPO_DIR": serving, "DRIVE_ROOT": data, "BRANCH_DEV": "ouroboros",
                        "BRANCH_STABLE": "ouroboros-stable"}.items():
        monkeypatch.setattr(git_ops, name, value)
    monkeypatch.setattr(git_ops, "sync_runtime_dependencies", lambda **_kw: (True, "fixture"))
    monkeypatch.setattr(git_ops, "import_test", lambda: {"ok": True})
    monkeypatch.setattr(git_ops, "checkout_and_reset", lambda *_a, **_k: pytest.fail("no tree move at this door"))
    head = _git(serving, "rev-parse", "HEAD")

    ok, message = body_adoption.bind_restart(git_ops.safe_restart, data, "adopt it")(
        reason="agent_restart_request", unsynced_policy="rescue_and_block")

    assert ok is True and message.startswith("OK: unmanaged checkout kept")
    assert body_adoption.read(data)["restart_bound"] is True and _git(serving, "rev-parse", "HEAD") == head


def test_a_refused_restart_checkout_abandons_the_authorized_adoption(tmp_path, monkeypatch):
    """`bind_restart` abandons an adoption on a returned refusal; a raised one left it authorized."""
    from ouroboros import body_adoption, body_candidate
    from tests.body_candidate_support import isolate, make_ctx, make_serving, restart_receipt, rich_commit

    serving, data = make_serving(tmp_path), isolate(monkeypatch, tmp_path)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    ctx = make_ctx(serving, data, "root-refused-checkout")
    body_candidate.prepare(ctx)
    cand = rich_commit(ctx.repo_dir)
    body_candidate.record_reviewed_commit(ctx, cand)
    body_adoption.authorize(ctx, cand, reason="adopt it")
    restart_receipt(data, cand, "adopt it")
    for name, value in {"REPO_DIR": serving, "DRIVE_ROOT": data, "BRANCH_DEV": "ouroboros",
                        "BRANCH_STABLE": "ouroboros-stable"}.items():
        monkeypatch.setattr(git_ops, name, value)
    monkeypatch.setenv("OUROBOROS_MANAGED_BY_LAUNCHER", "1")
    monkeypatch.setenv("OUROBOROS_MANAGED_REPO_DIR", str(serving))
    monkeypatch.setattr(git_ops, "sync_runtime_dependencies", lambda **_kw: (True, "fixture"))
    monkeypatch.setattr(git_ops, "import_test", lambda: {"ok": True})
    lock = _orphan_lock(serving)

    ok, message = body_adoption.bind_restart(git_ops.safe_restart, data, "adopt it")(
        reason="agent_restart_request", unsynced_policy="rescue_and_block")

    assert ok is False and "was not armed" in message and "index.lock" in message
    assert body_adoption.read(data) == {} and lock.exists()  # abandoned: archived, no live handoff


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs POSIX modes as a non-root user")
def test_an_unreadable_valid_index_is_reported_not_rebuilt(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    (repo / "staged.txt").write_text("unique staged intent\n", encoding="utf-8")
    _git(repo, "add", "staged.txt")
    index = repo / ".git" / "index"
    original = index.read_bytes()
    index.chmod(0)
    try:
        rc, _out, err = git_ops.git_capture(["git", "status", "--porcelain"])
    finally:
        index.chmod(0o644)

    assert rc != 0 and "index file open failed" in err
    assert index.read_bytes() == original
    assert not list((repo / ".git").glob("index.corrupt.*.bak"))
    assert _git(repo, "diff", "--cached", "--name-only").split() == ["staged.txt"]


def test_a_corrupt_index_beside_a_held_lock_is_left_untouched_by_every_read(tmp_path, monkeypatch):
    """No backup, move or relink while the lock exists (a passive status read used to leave one
    more backup each time); Git's own failure returns, and the repair runs once the lock is gone."""
    repo = _repo(tmp_path)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    index = repo / ".git" / "index"
    index.write_bytes(b"invalid index")
    inode = index.stat().st_ino
    lock = _orphan_lock(repo)

    for _read in range(3):
        rc, out, err = git_ops.git_capture(["git", "status", "--porcelain"])
        assert (rc != 0, out) == (True, "") and "index file smaller than expected" in err
    assert (index.read_bytes(), index.stat().st_ino) == (b"invalid index", inode)
    assert lock.read_bytes() == b"left by a crashed process\n"
    assert not list((repo / ".git").glob("index.corrupt.*.bak"))

    lock.unlink()  # the fixture owner releases it; only an explicit writer repairs
    assert git_ops.git_capture(["git", "reset", "--mixed", "HEAD"], repair_index=True)[0] == 0
    assert _git(repo, "ls-files").split() == ["seed.txt"]
    [backup] = (repo / ".git").glob("index.corrupt.*.bak")
    assert backup.read_bytes() == b"invalid index"


@pytest.mark.parametrize("race", ["lock_taken_before_rebuild", "index_published_before_relink"])
def test_a_rebuild_refused_by_a_lock_taken_meanwhile_never_leaves_a_missing_or_clobbered_index(
        tmp_path, monkeypatch, race):
    """Retrying against the moved-aside index read every tracked file as deleted (a later commit
    recorded an empty tree). Another process takes the lock between the check and the rebuild:
    the original bytes come back beside their backup, and an index that process published in
    the meantime is never replaced."""
    repo = _repo(tmp_path)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    index = repo / ".git" / "index"
    index.write_bytes(b"invalid index")
    published = b"index another writer published"
    real_warning = git_ops.log.warning

    def contender_moves(message, *args, **kwargs):
        if str(message).startswith("Backed up corrupt git index"):
            _orphan_lock(repo)  # Git now refuses the rebuild
            if race == "index_published_before_relink":
                index.write_bytes(published)
        return real_warning(message, *args, **kwargs)

    monkeypatch.setattr(git_ops.log, "warning", contender_moves)
    rc, out, err = git_ops.git_capture(["git", "reset", "--mixed", "HEAD"], repair_index=True)

    assert (rc != 0, out) == (True, "") and "index file smaller than expected" in err  # the original failure
    assert index.read_bytes() == (published if race == "index_published_before_relink" else b"invalid index")
    [backup] = (repo / ".git").glob("index.corrupt.*.bak")
    assert backup.read_bytes() == b"invalid index"


def test_a_malformed_index_is_still_backed_up_and_rebuilt(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    (repo / ".git" / "index").write_bytes(b"invalid index")

    rc, _out, err = git_ops.git_capture(["git", "reset", "--mixed", "HEAD"], repair_index=True)

    assert rc == 0, err
    [backup] = (repo / ".git").glob("index.corrupt.*.bak")
    assert backup.read_bytes() == b"invalid index"
    assert _git(repo, "ls-files").split() == ["seed.txt"]


# --------------------------------------------------------------------------- #
# A UI replace refused before its first tree step is abandoned as unapplied;
# every other refusal keeps the fenced rollback (and names Git's own words).
# --------------------------------------------------------------------------- #
def _commit(repo, message, files=(), delete=()):
    for rel, text in dict(files).items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding="utf-8")
    for rel in delete:
        (repo / rel).unlink()
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture(scope="session")
def replacement_history(tmp_path_factory):
    """Build the common four-commit history once; expose immutable bytes, never its root."""
    repo = _init_repo(tmp_path_factory.mktemp("git-lock-history"))
    root = _commit(repo, "root", {"BIBLE.md": "constitution\n", "ouroboros/store.py": "# store\n",
                                  "ouroboros/usage_store.py": "# usage\n", "ouroboros/dialogue_store.py": DIALOGUE_STORE,
                                  "seed.txt": "seed\n"})
    base = _commit(repo, "owner work", {"local.txt": "owner commit\n"})
    _git(repo, "checkout", "-q", "-b", "official", root)
    target = _commit(repo, "official release", {"official.txt": "release\n"})
    storeless = _commit(repo, "store-less release", delete=("ouroboros/store.py", "ouroboros/dialogue_store.py"))
    _git(repo, "checkout", "-q", "ouroboros")
    (repo / ".git" / git_ops.MANAGED_REPO_META_NAME).write_text(
        json.dumps({"managed_local_branch": "ouroboros"}), encoding="utf-8")
    paths = sorted(repo.rglob("*"))
    directories = tuple(path.relative_to(repo) for path in paths if path.is_dir())
    files = tuple((path.relative_to(repo), path.read_bytes(), path.stat().st_mode & 0o777)
                  for path in paths if path.is_file())
    return base, target, storeless, directories, files


@pytest.fixture
def replace_scene(tmp_path, monkeypatch, replacement_history):
    """The real update doors (``post``; ``apply`` is replace): preflight prepare (rescue, keep ref,
    intent), tx, checkout and the fenced rollback. Only the fetching plan, the worker fence/revival
    and the restart callback are recorded. The local branch carries one owner commit the target
    lacks, so a keep ref is made."""
    from ouroboros.gateway import control
    from supervisor import update_merge

    base, target, storeless, directories, files = replacement_history
    repo = tmp_path / "repo"
    repo.mkdir()
    # Every worktree file AND .git file gets its own inode: no hardlinks,
    # shared object alternates, mutable config/index, refs or lock files.
    for name in directories:
        (repo / name).mkdir(parents=True, exist_ok=True)
    for name, body, mode in files:
        path = repo / name
        path.write_bytes(body)
        path.chmod(mode)
    data = tmp_path / "data"
    (data / "logs").mkdir(parents=True)
    for name, value in {"REPO_DIR": repo, "DRIVE_ROOT": data, "BRANCH_DEV": "ouroboros"}.items():
        monkeypatch.setattr(git_ops, name, value)
    monkeypatch.setattr(git_ops, "update_state", lambda mutate, **_kw: mutate({}))
    monkeypatch.setattr(git_ops, "_managed_update_target", lambda *_a: ("", "", "official"))
    events = {"fenced": [], "respawned": 0, "restarts": []}
    writer_fences = []
    monkeypatch.setattr(control, "_quiesce_repo_writers", lambda _reason: [])
    monkeypatch.setattr(control, "_respawn_workers_after_failed_update",
                        lambda reason="": writer_fences.append(reason) or
                        events.__setitem__("respawned", events["respawned"] + 1))
    real_fenced = control._rollback_fenced_update
    monkeypatch.setattr(control, "_rollback_fenced_update",
                        lambda reason, error, **extra: events["fenced"].append(reason) or real_fenced(reason, error, **extra))
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    app = Starlette(routes=[Route("/api/update/apply", control.api_update_apply, methods=["POST"])])
    app.state.request_restart = lambda **kw: events["restarts"].append(kw)
    scene = SimpleNamespace(repo=repo, data=data, base=base, target=target, storeless=storeless,
                            events=events, writer_fences=writer_fences)

    def post(strategy, to, **plan_fields):
        plan = {"kind": "clean", "available": True, "base_sha": scene.base, "target_sha": to, "target_ref": "official",
                "update_channel": "stable", "local_dirty_count": 0, **plan_fields}
        monkeypatch.setattr(update_merge, "plan_managed_update_merge", lambda **_kw: dict(plan))
        monkeypatch.setattr(git_ops, "_resolve_managed_update_target", lambda *_a: ("official", to, ""))
        with TestClient(app) as client:
            response = client.post("/api/update/apply", json={"strategy": strategy, "confirm_recovery": True,
                                                            "expected_base_sha": scene.base, "expected_target_sha": to})
        return response.status_code, response.json()

    scene.post, scene.apply = post, lambda to: post("replace", to)
    return scene


@pytest.mark.parametrize("case", ["reader", "store", "checkout", "unknown", "different_attempt", "different_pin",
                                  "different_head", "different_branch", "intent_cleanup_failed"])
def test_replace_only_abandons_when_pre_tree_refusal_owns_the_base_and_transaction(replace_scene, monkeypatch, case):
    from ouroboros import store_switch
    from ouroboros.gateway import control
    from ouroboros.gateway.history_reader import reader
    from supervisor import update_merge
    from starlette.responses import JSONResponse

    scene = replace_scene
    local = {"seed.txt": b"unstaged local edit\n", "new.txt": b"untracked local file\n"}
    for name, content in local.items():
        (scene.repo / name).write_bytes(content)
    status_before = _git(scene.repo, "status", "--porcelain")
    token = object()
    reads, rollback = [], []
    monkeypatch.setattr(reader, "prepare_handoff", lambda root: (
        token, "room history server read still in use" if case == "reader" else ""))
    monkeypatch.setattr(reader, "continue_inline", reads.append)
    real_capture = git_ops.git_capture

    def hand_off(root):
        assert root.resolve() == scene.data.resolve()
        status, tx = update_merge.read_update_tx_strict()
        assert status == "valid" and tx["phase"] == "applying_replace"
        if case in {"different_attempt", "different_pin"}:
            key = "attempt_id" if case == "different_attempt" else "target_sha"
            update_merge.write_update_tx({**tx, key: "a different saved operation"})
        if case in {"different_head", "different_branch"}:
            flag = "--verify" if case == "different_head" else "--abbrev-ref"
            monkeypatch.setattr(git_ops, "git_capture", lambda cmd, *a, **kw: (
                (0, "not the pinned base", "") if cmd == ["git", "rev-parse", flag, "HEAD"] else
                real_capture(cmd, *a, **kw)))
        return "synthetic store busy" if case != "checkout" and case != "unknown" else ""

    def checkout(*a, **kw):
        if case == "checkout":
            return store_switch.UnappliedCheckout(False, "synthetic checkout preparation refused")
        if case == "unknown":
            return False, "synthetic checkout may have changed the tree"
        pytest.fail("checkout must not be attempted after a refused handoff")

    monkeypatch.setattr(store_switch, "_hand_off_stores", hand_off)
    monkeypatch.setattr(git_ops, "checkout_and_reset", checkout)
    monkeypatch.setattr(control, "_rollback_fenced_update", lambda reason, *_a, **_kw: (
        rollback.append(reason) or JSONResponse({"rollback_selected": True}, status_code=409)))
    if case == "intent_cleanup_failed":
        monkeypatch.setattr(git_ops, "_clear_update_intent", lambda: False)
    status, body = scene.apply(scene.target)
    assert {name: (scene.repo / name).read_bytes() for name in local} == local
    assert _git(scene.repo, "rev-parse", "HEAD") == scene.base
    assert _git(scene.repo, "rev-parse", "--abbrev-ref", "HEAD") == "ouroboros"
    assert _git(scene.repo, "status", "--porcelain") == status_before
    assert not scene.events["restarts"]
    if case == "unknown":
        assert status == 409 and body["rollback_selected"] and rollback == ["replace_checkout_failed"]
        assert not reads and not scene.writer_fences and update_merge.read_update_tx_strict()[0] == "valid"
        return
    assert reads == [token] and not rollback
    if case not in {"reader", "store", "checkout"}:
        assert status == 500 and body["restart_required"] and not body["rolled_back"]
        assert not scene.writer_fences and update_merge.read_update_tx_strict()[0] == "valid"
        assert git_ops._read_update_intent()["target_sha"] == scene.target
        assert not _rows(scene.data, "managed_update_replace_apply_abandoned")
        return
    assert status == 409 and body["outcome"] == "not_applied" and body["abandoned"] and not body["rolled_back"]
    assert "the update was not applied" in body["error"] and body["reason"] == "replace_checkout_refused"
    assert scene.writer_fences == ["managed_update:replace_recovery"] and scene.events["respawned"] == 1
    assert update_merge.read_update_tx_strict()[0] == "absent" and not git_ops._read_update_intent()
    assert body["rescue"] and _git(scene.repo, "rev-parse", body["keep_branch"]) == scene.base
    [row] = _rows(scene.data, "managed_update_replace_apply_abandoned")
    assert row["head"] == scene.base and row["cause"] == "pre_checkout_refused" and row["attempt_id"]


def test_a_replace_refused_at_its_first_tree_step_by_a_held_lock_is_abandoned_unapplied(replace_scene, monkeypatch):
    """Not a gate_blocked trap: the tx and intent are cleared, writers reopen, Git's refusal is
    named, and the rescue snapshot and keep ref made before the checkout stay (and are reported)."""
    from supervisor import update_merge

    scene = replace_scene
    with _lock_after_check(monkeypatch, scene.repo, "live") as late:
        status, body = scene.apply(scene.target)
        writer, inode = late.writer, late.inode

        outcome = (status, body.get("reason"), body.get("abandoned"), body.get("rolled_back"))
        assert outcome == (409, "replace_not_applied", True, False), body
        assert "index.lock" in body["error"] and "File exists" in body["error"]
        assert scene.events == {"fenced": [], "respawned": 1, "restarts": []}
        assert update_merge.read_update_tx_strict()[0] == "absent" and not git_ops._read_update_intent()
        assert _git(scene.repo, "rev-parse", "HEAD") == scene.base and not (scene.repo / "official.txt").exists()
        assert writer.lock.stat().st_ino == inode
        assert writer.finish() == 0, writer.stderr
    assert "first.txt" in _git(scene.repo, "ls-files").split()
    assert body["keep_branch"] and _git(scene.repo, "rev-parse", body["keep_branch"]) == scene.base  # retained
    assert isinstance(body["rescue"], dict)  # the preflight rescue snapshot is retained and reported
    [row] = _rows(scene.data, "managed_update_replace_apply_abandoned")
    assert row["cause"] == "index_lock_refused" and row["cmd"] == "git reset --hard HEAD" and row["head"] == scene.base


@pytest.mark.parametrize("locked_after", ["git reset --hard HEAD", "git checkout -B"])
def test_a_lock_that_refuses_a_later_tree_step_keeps_the_fenced_rollback(replace_scene, monkeypatch, locked_after):
    """A refusal after an earlier tree step ran proves nothing about the tree: no abandon. The
    fenced rollback then reads its own target: still present after a mere `reset --hard HEAD`
    (rolled back in place), gone once `checkout -B` moved HEAD (the same lock refuses the
    rollback, the transaction stays gate_blocked, and Git restores it once the lock is gone)."""
    from supervisor import update_merge

    scene, real = replace_scene, git_ops._run_git_resilient

    def lock_between_steps(cmd, **kwargs):
        result = real(cmd, **kwargs)
        if " ".join(cmd).startswith(locked_after) and not (scene.repo / ".git" / "index.lock").exists():
            _orphan_lock(scene.repo)  # another process takes the lock between two checkout steps
        return result

    monkeypatch.setattr(git_ops, "_run_git_resilient", lock_between_steps)
    status, body = scene.apply(scene.target)

    assert scene.events["fenced"] == ["replace_checkout_exception"] and "abandoned" not in body
    assert "index.lock" in body["error"] and "earlier checkout steps may already have" in body["error"]
    assert not _rows(scene.data, "managed_update_replace_apply_abandoned")
    if locked_after == "git reset --hard HEAD":
        assert (status, body["rolled_back"]) == (409, True) and "needed no reset/checkout" in body["rollback"]
        assert update_merge.read_update_tx_strict()[0] == "absent" and scene.events["respawned"] == 1
        assert _git(scene.repo, "rev-parse", "HEAD") == scene.base
        return
    assert status == 500 and body["restart_required"] is True  # the same lock refuses the rollback
    assert update_merge.read_update_tx_strict()[1]["phase"] == update_merge.GATE_BLOCKED_PHASE
    assert _git(scene.repo, "rev-parse", "HEAD") == scene.target  # a moved checkout is never called restored
    assert not _rows(scene.data, "managed_update_rolled_back")

    (scene.repo / ".git" / "index.lock").unlink()  # its holder is gone; the next boot's recovery can work
    result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)
    assert result["rolled_back"] is True and _git(scene.repo, "rev-parse", "HEAD") == scene.base
    [row] = _rows(scene.data, "managed_update_rolled_back")
    assert "checkout_already_restored" not in row  # Git did the restoring this time


def test_a_store_switch_deferral_moves_nothing_and_is_untouched_by_a_later_lock(replace_scene, monkeypatch):
    from ouroboros import store_switch
    from supervisor import update_merge

    scene = replace_scene
    with _lock_after_check(monkeypatch, scene.repo, "live") as late:
        status, body = scene.apply(scene.storeless)
        writer = late.writer
        assert (status, body["status"]) == (200, "ok") and scene.events["fenced"] == []
        assert update_merge.read_update_tx_strict()[1]["phase"] == "pending_boot_smoke"
        assert store_switch.read_switch_intent(scene.data)["target_sha"] == scene.storeless
        assert _git(scene.repo, "rev-parse", "HEAD") == scene.base and writer.lock.exists()
        assert writer.finish() == 0, writer.stderr
    assert len(scene.events["restarts"]) == 1


@pytest.mark.parametrize("case", ["every_attempt_refused", "not_a_locking_command",
                                  "repair_between"])
def test_only_a_lock_refusal_on_every_attempt_of_a_locking_command_is_typed(tmp_path, monkeypatch, case):
    from supervisor import git_ops_reset

    repo = _repo(tmp_path)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    owner = tmp_path / "other" if case == "foreign_lock" else repo
    refusal = f"fatal: Unable to create '{owner}/.git/index.lock': File exists.\n\nAnother git process seems to be running"
    results = [(1, "error: unrelated failure")] if case == "mixed_attempts" else []
    results += [(128, refusal)] * (5 - len(results))
    cmd = ["git", "clean", "-fd"] if case == "not_a_locking_command" else ["git", "reset", "--hard", "HEAD"]
    def fake_run(argv, **_kw):
        returncode, stderr = results.pop(0)
        return subprocess.CompletedProcess(argv, returncode, "", stderr)

    monkeypatch.setattr(git_ops_reset, "effective_index_path", lambda *, bounded=False: repo / ".git" / "index")
    monkeypatch.setattr(git_ops_reset.subprocess, "run", fake_run)
    repaired = iter([case == "repair_between"])
    monkeypatch.setattr(git_ops, "_maybe_repair_git_index", lambda *_a, **_k: next(repaired, False))

    with pytest.raises(subprocess.CalledProcessError) as raised:
        git_ops._run_git_resilient(cmd, cwd=str(repo), check=True)

    expected = git_ops_reset.IndexLockRefusal if case == "every_attempt_refused" else subprocess.CalledProcessError
    assert type(raised.value) is expected and results == []
    assert getattr(raised.value, "before_tree_effects", False) is False  # only checkout's first step sets it


@pytest.mark.parametrize("owner_chat", [42, 0])
def test_a_failed_bootstrap_is_told_once_in_the_owner_chat_and_a_deliberate_deferral_is_not(managed_boot, monkeypatch, owner_chat):
    from supervisor import evolution_lifecycle, message_bus, state, update_merge

    sent = []
    monkeypatch.setattr(state, "load_state", lambda: {"owner_chat_id": owner_chat})
    monkeypatch.setattr(message_bus, "send_with_budget", lambda chat, text, **kw: sent.append((chat, text, kw)))
    lock = _orphan_lock(managed_boot.repo)

    ok, message = managed_boot.server._bootstrap_supervisor_repo({}, git_ops)

    assert ok is False and len(sent) == 1
    chat, text, kw = sent[0]
    headline, full = message.split("\n")
    # One owner phrase; Git's own first line and what is known of the tree are the notice's details
    # (DESIGN principle 7). Git's whole output stays in the returned (and logged) message and the
    # checkout_step_failed row.
    assert (chat, kw) == (owner_chat, {"role": "system", "system_type": "startup_notice",
                                       "progress_meta": {"notice": {"code": "startup_bootstrap", "details": headline}}})
    assert text == "Startup could not prepare this code."  # no decorative glyph to strip at render
    assert "index.lock" in headline and "no checkout step had changed the working tree" in headline
    assert full.startswith("Git: fatal: Unable to create")
    [row] = _rows(managed_boot.data, "checkout_step_failed")
    assert full == f"Git: {row['stderr']}"

    sent.clear()
    lock.unlink()
    paused = []
    monkeypatch.setattr(evolution_lifecycle, "disable_evolution_projection", lambda: None)
    monkeypatch.setattr(evolution_lifecycle, "pause_evolution_campaign", lambda *a: paused.append(a))
    head = _git(managed_boot.repo, "rev-parse", "HEAD")
    update_merge.write_update_tx({"phase": "assisted_resolution", "task_id": "resolver",
                                  "pre_update_sha": head, "pre_update_branch": "ouroboros"})
    ok, message = managed_boot.server._bootstrap_supervisor_repo({}, git_ops)
    assert ok is False and "still being resolved" in message and sent == []  # deliberate deferral

    update_merge.clear_update_tx()
    assert managed_boot.server._bootstrap_supervisor_repo({}, git_ops)[0] is True and sent == []

    # A reset blocked during an Evolution transaction kept the owner's files on purpose: not "failed".
    monkeypatch.setattr(managed_boot.server, "_has_active_evolution_transaction", lambda: True)
    (managed_boot.repo / "owner-draft.txt").write_text("unsaved\n", encoding="utf-8")
    ok, message = managed_boot.server._bootstrap_supervisor_repo({}, git_ops)
    assert ok is False and message.startswith("Failed checkout ouroboros: Reset blocked (")
    assert paused[-1] == ("startup_refused", message)
    assert [text for _chat, text, _kw in sent] == ["Startup kept the current files to protect local changes."]
    assert sent[0][2]["progress_meta"]["notice"]["details"] == message.splitlines()[0], "the blocked reset, in its details"
    assert (managed_boot.repo / "owner-draft.txt").exists()


@pytest.mark.parametrize("owner_chat", [None, -5, "not-an-id"])
def test_bootstrap_notice_never_invents_an_owner_address(monkeypatch, owner_chat):
    from ouroboros.server_restart import _noticed_bootstrap
    from supervisor import message_bus, state

    sent = []
    monkeypatch.setattr(state, "load_state", lambda: {"owner_chat_id": owner_chat})
    monkeypatch.setattr(message_bus, "send_with_budget", lambda *a, **kw: sent.append((a, kw)))
    assert _noticed_bootstrap(lambda **kw: (False, "Git refusal"))() == (False, "Git refusal")
    assert sent == []


def test_landed_update_keeps_its_own_boot_authority_after_refused_bootstrap(managed_boot, monkeypatch):
    """Real bootstrap and boot-finalizer consumers; deps/import/native probing and feed refresh are inert.

    A usable supervisor plus the landed update identity must not initiate lock-caused
    rollback. Adoption still observes the unsuccessful bootstrap separately.
    """
    from ouroboros import body_adoption, update_letter
    from supervisor import update_merge

    boot = managed_boot
    head = _git(boot.repo, "rev-parse", "HEAD")
    lock = _orphan_lock(boot.repo)
    ok, message = boot.server._bootstrap_supervisor_repo({}, git_ops)
    assert ok is False and "index.lock" in message
    monkeypatch.setattr(boot.server, "_bootstrap_ok", ok)
    monkeypatch.setattr(boot.server, "_wait_for_supervisor_update_finalize", lambda: True)
    monkeypatch.setattr(git_ops, "compute_managed_update_status", lambda **kw: {})
    monkeypatch.setattr(update_letter, "refresh_after_check", lambda *a, **kw: None)
    monkeypatch.setattr(boot.server, "broadcast_ws_sync", lambda *a: None)
    monkeypatch.setattr(update_merge, "external_host_restart_smoke", lambda: {"ok": True})
    adoption = []
    monkeypatch.setattr(body_adoption, "settle_on_boot", lambda *a, **kw: adoption.append(kw))
    update_merge.write_update_tx({"phase": "pending_boot_smoke", "merge_commit": head,
                                  "pre_update_sha": head, "pre_update_branch": "ouroboros"})

    boot.server._boot_managed_update_tasks()

    assert update_merge.read_update_tx_strict()[0] == "absent"
    assert adoption == [{"supervisor_ready": False}]
    assert lock.read_bytes() == b"left by a crashed process\n"
    assert not _rows(boot.data, "managed_update_rolled_back")
    assert not _rows(boot.data, "managed_update_rollback_after_failed_boot")


def test_deferred_replace_records_git_refusal_after_export_and_retirement(replace_scene, monkeypatch):
    """The store-less target defers checkout until exit; its real owner still owes Git's cause."""
    from ouroboros import store, store_switch
    from ouroboros.store_import import ensure_current_store
    from supervisor import message_bus

    scene = replace_scene
    ensure_current_store(scene.data)
    assert store.store_ready(scene.data)
    status, body = scene.apply(scene.storeless)
    lock = _orphan_lock(scene.repo)  # another writer arrives after the door
    assert status == 200 and body["status"] == "ok"
    outcome = store_switch.run_switch_seam(scene.data, repo_dir=scene.repo)
    assert outcome["status"] == "switch_failed" and "index.lock" in outcome["message"]
    receipt = json.loads((scene.data / store_switch.RECEIPT_REL).read_text(encoding="utf-8"))
    assert receipt["export"]["status"] == "completed" and receipt["retired"]
    assert receipt["switched"]["ok"] is False and "index.lock" in receipt["switched"]["message"]
    assert store_switch.read_switch_intent(scene.data) is None
    assert lock.exists() and _git(scene.repo, "rev-parse", "HEAD") == scene.base
    # The current generation re-imports its completed export; the old intent is not replayed.
    assert store_switch.resume_pending_switch(scene.data, repo_dir=scene.repo)["status"] == "nothing_pending"
    ensure_current_store(scene.data)
    sent = []
    monkeypatch.setattr(message_bus, "send_with_budget", lambda chat, text, **kw: sent.append((chat, text, kw)))
    store_switch.report_outcomes(scene.data, 42)
    assert len(sent) == 1 and "index.lock" in sent[0][2]["progress_meta"]["notice"]["details"]
    assert sent[0][2]["system_type"] == "storage_switch_notice"


# --------------------------------------------------------------------------- #
# An ordinary Update meets a held lock at its first tree step: the fenced rollback
# reads its whole target, finds it present and runs no Git command over it, so the
# core converses and its Restart is no longer deferred (that restart's own reset still
# meets the lock); anything short of that target stays fenced.
# --------------------------------------------------------------------------- #
_LANE_ROLLBACK = {"auto_merge": "merge_apply_failed", "assisted": "assisted_materialize_failed"}


@pytest.fixture
def update_lanes(replace_scene, monkeypatch):
    """Both smart-update lanes through the real door, Git and writer-admission latch; model
    budget, the resolver's boot, the owner-control preload and the smokes are inert."""
    from ouroboros.tools import review_admission
    from supervisor import state, update_merge, worker_chat_lane, workers

    monkeypatch.setattr(workers, "DRIVE_ROOT", replace_scene.data)
    monkeypatch.setattr(workers, "_repo_writer_gate_reason", "")  # restored for the next test
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 10.0)
    monkeypatch.setattr(state, "load_state", lambda: {})
    monkeypatch.setattr(review_admission, "managed_update_wave_estimate", lambda _room: {"type": "wave_fixture"})
    monkeypatch.setattr(update_merge, "ensure_assisted_resolver_ready", lambda *_a, **_k: True)
    monkeypatch.setattr(update_merge, "enqueue_assisted_resolution_task", lambda _tx: True)
    monkeypatch.setattr(worker_chat_lane, "preload_owner_control_path", lambda: None)
    monkeypatch.setattr(update_merge, "update_restart_smoke", lambda: {"ok": True})
    monkeypatch.setattr("supervisor.queue_snapshot.saved_queue_ready", lambda: True)  # no loop in this fixture
    scene = replace_scene

    def post(lane):
        # Give the real late ignore check a Git tree to inspect even when the
        # planning seam simulates the assisted lane.
        fields = ({"merge_commit": scene.target} if lane == "auto_merge"
                  else {"kind": "conflicting", "code_conflict_paths": ["official.txt"],
                        "_ignored_merge_tree": _git(scene.repo, "rev-parse", f"{scene.target}^{{tree}}")})
        return scene.post(lane, scene.target, local_snapshot=scene.base, **fields)

    return post


@pytest.mark.parametrize(("lane", "holder"), [("auto_merge", "live"), ("assisted", "crashed")])
def test_an_update_refused_at_its_first_step_rolls_back_in_place_and_keeps_the_core_usable(
        replace_scene, update_lanes, lane, holder, monkeypatch):
    from ouroboros import server_restart
    from supervisor import update_merge, worker_chat_lane, workers

    scene = replace_scene
    with _lock_after_check(monkeypatch, scene.repo, holder) as late:
        status, body = update_lanes(lane)
        writer, lock, inode = late.writer, late.lock, late.inode

        assert (status, body.get("rolled_back"), body.get("restart_required")) == (409, False, None), body
        assert "index.lock" in body["error"] and "needed no reset/checkout" in body["rollback"]
        assert scene.events["fenced"] == [_LANE_ROLLBACK[lane]] and scene.events["respawned"] == 1
        assert update_merge.read_update_tx_strict()[0] == "absent"
        assert workers.repo_writer_admission_closed() == ""  # writers are admitted again...
        assert worker_chat_lane.owner_conversation_admitted(42)  # ...and so is the owner's Main turn
        assert server_restart._safe_restart_serialized(  # the in-app Restart is no longer deferred
            lambda **_kw: (True, "restarting"), reason="owner_restart", unsynced_policy="rescue_and_reset",
        ) == (True, "restarting")
        assert _git(scene.repo, "rev-parse", "HEAD") == scene.base and not (scene.repo / "official.txt").exists()
        assert lock.stat().st_ino == inode  # nobody removed or replaced the lock
        assert writer is None or writer.finish() == 0, writer.stderr
    assert holder == "crashed" or "first.txt" in _git(scene.repo, "ls-files").split()  # the live write landed
    [row] = _rows(scene.data, "managed_update_rolled_back")
    assert row["checkout_already_restored"] is True and row["pre_update_sha"] == scene.base
    assert row["outcome"] == "not_applied" and row["before_tree_effects"] is True
    assert "index.lock" in row["stderr"]
    assert update_merge.finalize_managed_update_on_boot(supervisor_ready=True)["reason"] == "no pending update"


@pytest.mark.parametrize("lane", ["auto_merge", "assisted"])
def test_a_matching_head_over_a_changed_tree_is_not_taken_for_the_restored_target(
        replace_scene, update_lanes, monkeypatch, lane):
    """HEAD alone proves nothing: a file that appeared beside the held lock keeps the transaction
    gate_blocked with Git's refusal and stays on disk; once the lock is gone, boot recovery rescues
    it and restores the target with Git."""
    from supervisor import update_merge

    scene, real = replace_scene, git_ops.git_capture
    late = scene.repo / "late-edit.txt"

    def edit_and_lock_at_the_first_step(cmd, **kwargs):
        if cmd == ["git", "reset", "--hard", "HEAD"] and not late.exists():
            late.write_text("written while the update ran\n", encoding="utf-8")
            _orphan_lock(scene.repo)
        return real(cmd, **kwargs)

    monkeypatch.setattr(git_ops, "git_capture", edit_and_lock_at_the_first_step)
    status, body = update_lanes(lane)

    assert (status, body["rolled_back"], body["restart_required"]) == (500, False, True), body
    assert body["rollback"].startswith("rollback reset failed before checkout: ") and "index.lock" in body["rollback"]
    assert update_merge.read_update_tx_strict()[1]["phase"] == update_merge.GATE_BLOCKED_PHASE
    assert late.exists() and _git(scene.repo, "rev-parse", "HEAD") == scene.base
    assert not _rows(scene.data, "managed_update_rolled_back")

    monkeypatch.setattr(git_ops, "git_capture", real)
    (scene.repo / ".git" / "index.lock").unlink()
    assert update_merge.finalize_managed_update_on_boot(supervisor_ready=True)["rolled_back"] is True
    [row] = _rows(scene.data, "managed_update_rolled_back")
    assert "checkout_already_restored" not in row and row.get("rescue_path")  # rescued, then Git restored
    assert not late.exists() and _git(scene.repo, "rev-parse", "HEAD") == scene.base


def test_owner_work_beside_a_held_lock_is_refused_before_anything_moves(replace_scene, update_lanes):
    """The shared stash prologue needs the lock first: Git's refusal returns, no transaction is left,
    writers revive and the owner's edit stays where it was."""
    from supervisor import update_merge, workers

    scene = replace_scene
    (scene.repo / "seed.txt").write_text("owner edit in progress\n", encoding="utf-8")
    lock = _orphan_lock(scene.repo)
    status, body = update_lanes("auto_merge")

    assert status == 409 and body["reason"] == "index_lock_present" and body["outcome"] == "not_applied"
    assert update_merge.read_update_tx_strict()[0] == "absent" and scene.events["respawned"] == 0
    assert workers.repo_writer_admission_closed() == "" and scene.events["fenced"] == []
    assert (scene.repo / "seed.txt").read_text(encoding="utf-8") == "owner edit in progress\n"
    assert lock.read_bytes() == b"left by a crashed process\n" and _git(scene.repo, "rev-parse", "HEAD") == scene.base


@pytest.mark.parametrize("lock_at_next_boot", ["released", "still_held"])
def test_owner_work_stashed_before_a_lock_appeared_waits_gated_and_returns_once_git_can_apply_it(
        replace_scene, update_lanes, monkeypatch, lock_at_next_boot):
    """The lock arrives after `git stash push`: the rollback target is present (the stash took the
    owner's edits), but applying the stash needs the lock. The restore does not start, so its
    one-shot marker is not spent on Git's refusal: the work stays in its recorded stash and pin and
    the transaction keeps the writer gate and the in-app Restart closed until a boot finds the lock
    gone, which then restores the work through the same marker owner and finishes the rollback."""
    from ouroboros import server_restart
    from supervisor import update_merge, worker_chat_lane, workers

    scene, real = replace_scene, git_ops.git_capture
    (scene.repo / "seed.txt").write_text("owner edit in progress\n", encoding="utf-8")
    (scene.repo / "draft.txt").write_text("untracked owner draft\n", encoding="utf-8")

    def lock_after_the_stash(cmd, **kwargs):
        result = real(cmd, **kwargs)
        if cmd[:3] == ["git", "stash", "push"] and result[0] == 0:
            _orphan_lock(scene.repo)
        return result

    def held_until_safe():
        tx = update_merge.read_update_tx_strict()[1]
        assert tx["phase"] in {update_merge.GATE_BLOCKED_PHASE, "rolling_back"} and "stash_restore" not in tx
        assert tx["stash_sha"] == stash and _git(scene.repo, "rev-parse", f"rescue-local-{stash[:12]}") == stash
        assert _git(scene.repo, "show", f"{stash}:seed.txt") == "owner edit in progress"
        assert (scene.repo / "seed.txt").read_text(encoding="utf-8") == "seed\n"
        assert not (scene.repo / "draft.txt").exists()
        gate = workers.repo_writer_admission_closed()
        assert gate.startswith("managed_update_tx:") and not worker_chat_lane.conversation_admitted_during_update(gate)
        assert server_restart._safe_restart_serialized(
            lambda **_kw: (True, "restarting"), reason="owner_restart", unsynced_policy="rescue_and_reset")[0] is False
        assert not _rows(scene.data, "managed_update_rolled_back")

    monkeypatch.setattr(git_ops, "git_capture", lock_after_the_stash)
    status, body = update_lanes("auto_merge")
    monkeypatch.setattr(git_ops, "git_capture", real)
    lock = scene.repo / ".git" / "index.lock"
    stash = update_merge.read_update_tx_strict()[1]["stash_sha"]

    assert (status, body["rolled_back"], body["restart_required"]) == (500, False, True), body
    assert "index lock is held" in body["stash_note"] and stash[:12] in body["stash_note"]
    assert "quit and reopen the app" in body["stash_note"] and "git stash apply" not in body["stash_note"]
    held_until_safe()
    if lock_at_next_boot == "still_held":  # every boot that still meets the lock waits the same way
        result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)
        assert result["rolled_back"] is False and "index lock is held" in result["msg"], result
        held_until_safe()
        assert lock.read_bytes() == b"left by a crashed process\n"
    lock.unlink()  # its holder is gone

    result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)
    assert result["rolled_back"] is True and "local changes restored" in result["msg"], result
    [row] = _rows(scene.data, "managed_update_rolled_back")
    assert row["stash_restore_status"] == "restored" and row["checkout_already_restored"] is True
    assert (scene.repo / "seed.txt").read_text(encoding="utf-8") == "owner edit in progress\n"
    assert (scene.repo / "draft.txt").read_text(encoding="utf-8") == "untracked owner draft\n"
    assert update_merge.read_update_tx_strict()[1]["phase"] == update_merge.MARKER_CLEANUP_RETRY_PHASE
    assert update_merge.finalize_managed_update_on_boot(supervisor_ready=True)["finalized"] is True
    monkeypatch.setattr(workers, "_repo_writer_gate_reason", "")  # the restored process's own latch
    assert update_merge.read_update_tx_strict()[0] == "absent" and workers.repo_writer_admission_closed() == ""
    assert _git(scene.repo, "rev-parse", stash) == stash  # an update stash is never dropped automatically
    assert _git(scene.repo, "rev-parse", f"rescue-local-{stash[:12]}") == stash


@pytest.mark.parametrize("lane", ["auto_merge", "assisted"])
def test_without_a_lock_both_update_lanes_still_land(replace_scene, update_lanes, lane):
    from supervisor import update_merge

    scene = replace_scene
    status, body = update_lanes(lane)

    assert scene.events["fenced"] == [] and not _rows(scene.data, "managed_update_rolled_back")
    tx = update_merge.read_update_tx_strict()[1]
    if lane == "auto_merge":
        assert (status, body["status"], body["restarting"], tx["phase"]) == (200, "ok", True, "pending_boot_smoke")
        assert _git(scene.repo, "rev-parse", "HEAD") == scene.target and len(scene.events["restarts"]) == 1
    else:
        assert (status, body["status"], tx["phase"]) == (200, "assisted_started", "assisted_resolution")
        assert _git(scene.repo, "rev-parse", "MERGE_HEAD") == scene.target


# --------------------------------------------------------------------------- #
# A store-less target moves only through the store switch. When the switch failed
# (or was refused), the next boot neither replays it outside the seam nor finalizes
# a target that never booted, whether or not the lock is still held.
# --------------------------------------------------------------------------- #
def _next_boot(scene, monkeypatch):
    """The next process over the same roots: the store's boot door, the managed bootstrap (real
    Git) and the boot finalizer with passing smokes; deps, import test and remotes are inert."""
    import server
    from ouroboros import server_restart, store_switch
    from ouroboros.store_import import ensure_current_store
    from supervisor import update_merge, workers

    store_switch.resume_pending_switch(scene.data, repo_dir=scene.repo)
    ensure_current_store(scene.data)
    monkeypatch.setattr(server_restart, "DATA_DIR", scene.data)  # Restart's preflight sees this same installation
    for name, value in {"REPO_DIR": scene.repo, "DATA_DIR": scene.data, "_LAUNCHER_MANAGED": True,
                        "_LAUNCHER_MANAGED_REPO_DIR": str(scene.repo)}.items():
        monkeypatch.setattr(server, name, value)
    monkeypatch.setattr(server, "setup_remote_if_configured", lambda *_a: None)
    monkeypatch.setattr(server, "_runtime_branch_defaults", lambda: ("ouroboros", "ouroboros-stable"))
    monkeypatch.setattr(server, "_has_active_evolution_transaction", lambda: False)
    monkeypatch.setattr(git_ops, "init", lambda **_kw: None)
    monkeypatch.setattr(git_ops, "sync_runtime_dependencies", lambda **_kw: (True, "fixture"))
    monkeypatch.setattr(git_ops, "import_test", lambda: {"ok": True})
    monkeypatch.setattr(workers, "DRIVE_ROOT", scene.data)
    monkeypatch.setattr(workers, "_repo_writer_gate_reason", "")
    monkeypatch.setattr(update_merge, "update_restart_smoke", lambda: {"ok": True})
    monkeypatch.setattr(update_merge, "external_host_restart_smoke", lambda: {"ok": True})
    booted = server._bootstrap_supervisor_repo({}, git_ops)
    return booted, update_merge.finalize_managed_update_on_boot(supervisor_ready=True)


@pytest.mark.parametrize(("seam", "history", "lock_at_next_boot"), [
    ("switch_failed", "side_release", "released"),
    ("refused", "older_ancestor", "still_held"),
    ("switch_not_performed", "side_release", "released"),
])
def test_a_store_less_target_the_switch_did_not_reach_is_never_replayed_or_finalized(
        replace_scene, monkeypatch, seam, history, lock_at_next_boot):
    from ouroboros import store_switch
    from ouroboros.store_import import ensure_current_store
    from supervisor import message_bus, state, update_merge

    scene = replace_scene
    if history == "older_ancestor":  # a real downgrade: the running checkout descends from the old release
        _git(scene.repo, "checkout", "-q", "-B", "ouroboros", scene.storeless)
        _commit(scene.repo, "the store arrives", {"ouroboros/store.py": "# store\n", "ouroboros/dialogue_store.py": DIALOGUE_STORE})
        scene.base = _commit(scene.repo, "owner work", {"local.txt": "owner commit\n"})
    ensure_current_store(scene.data)
    status, body = scene.apply(scene.storeless)
    lock = _orphan_lock(scene.repo)  # another writer arrives after the door
    assert (status, body["status"]) == (200, "ok"), body
    if seam == "switch_not_performed":  # the process died after the intent was consumed, before its owner ran
        def died(_intent):
            raise KeyboardInterrupt("stopped after consuming the intent")

        with pytest.raises(KeyboardInterrupt):
            store_switch.run_switch_seam(scene.data, repo_dir=scene.repo, owner=died)
    else:
        outcome = store_switch.run_switch_seam(scene.data, repo_dir=scene.repo,
                                               blockers=["worker:42"] if seam == "refused" else ())
        assert outcome["status"] == seam, outcome
    assert git_ops._read_update_intent()["target_sha"] == scene.storeless  # still armed past the restart exit
    if lock_at_next_boot == "released":
        lock.unlink()  # e.g. the owner followed Git's advice before reopening the app
    sent = []
    monkeypatch.setattr(state, "load_state", lambda: {"owner_chat_id": 7})
    monkeypatch.setattr(message_bus, "send_with_budget",
                        lambda _chat, text, **kw: sent.append((kw["system_type"], text + (
                            "\n" + kw["progress_meta"]["notice"].get("details", "") if kw.get("progress_meta") else ""))))

    (ok, message), result = _next_boot(scene, monkeypatch)

    assert _git(scene.repo, "rev-parse", "HEAD") == scene.base  # never the store-less target
    assert ok, message  # the unchanged checkout needs no index write, even with the lock still held
    assert not [row for row in _rows(scene.data, "checkout_step_failed") if row["reason"] == "bootstrap"]
    assert not _rows(scene.data, "managed_update_finalized") and not git_ops._read_update_intent()
    if seam == "refused":  # refused before its owner ran: abandoned, never rolled back (dirty trees: below)
        assert result["abandoned"] is True and result["observed"]["outcome"] == "not_applied", result
        assert not _rows(scene.data, "managed_update_rolled_back")
    else:  # the intent was consumed, so the owner may have run: the rollback stays
        assert (result.get("finalized"), result.get("rolled_back")) == (False, True), result
        [row] = _rows(scene.data, "managed_update_rolled_back")
        assert row["checkout_already_restored"] is True and row["pre_update_sha"] == scene.base
        assert update_merge.read_update_tx_strict()[1]["phase"] == update_merge.MARKER_CLEANUP_RETRY_PHASE
        # The restored generation only clears its handoff; the owner learns the switch did not happen.
        assert update_merge.finalize_managed_update_on_boot(supervisor_ready=True)["finalized"] is True
    assert update_merge.read_update_tx_strict()[0] == "absent"
    store_switch.report_outcomes(scene.data, 7)
    [switch_notice] = [text for kind, text in sent if kind == "storage_switch_notice"]
    words, _sep, details = switch_notice.partition("\n")  # the row's phrase, then its notice's details
    assert "did not happen" in words and "\n" not in details
    assert seam != "switch_failed" or ("index.lock" in details and "Another git process" not in switch_notice)
    startup = [text for kind, text in sent if kind == "startup_notice"]
    assert not startup
    assert lock.exists() is (lock_at_next_boot == "still_held")


@pytest.mark.parametrize("door", ["seam", "restart_exit"])
def test_the_store_switch_itself_still_reaches_a_store_less_target(replace_scene, door):
    """At the restart exit the replace owner's rescue and checkout Git start after the begun stop."""
    from ouroboros import owned_shutdown, store_switch
    from ouroboros.store_import import ensure_current_store

    scene = replace_scene
    ensure_current_store(scene.data)
    assert scene.apply(scene.storeless)[0] == 200
    if door == "restart_exit":  # server._check_restart: the generation's one stop, then the seam
        owned_shutdown.begin_owned_stop(scene.data, cause="restart_requested")
        census = {"worker_exits": {"unconfirmed": []}, "live_children": [],
                  "owned_stop": owned_shutdown.stop_owned_work(scene.data)}
        outcome = store_switch.switch_at_restart(scene.data, scene.repo, census)
    else:
        outcome = store_switch.run_switch_seam(scene.data, repo_dir=scene.repo)
    assert outcome["status"] == "switched", outcome
    assert _git(scene.repo, "rev-parse", "HEAD") == scene.storeless


def _arm_replay(scene, target, **fields):
    from supervisor import update_merge

    update_merge.write_update_tx({"phase": "applying_replace", "pre_update_sha": scene.base,
                                  "pre_update_branch": "ouroboros", "target_sha": target,
                                  "merge_commit": target, "strategy": "replace", **fields})
    git_ops._write_update_intent({"branch": "ouroboros", "target_sha": target})


def _current_replay_target(scene):
    """The shared release predates the task bindings reader."""
    _git(scene.repo, "checkout", "-q", "--detach", scene.target)
    target = _commit(scene.repo, "bindings reader", {"ouroboros/store_bindings.py": "# bindings\n"})
    _git(scene.repo, "checkout", "-q", "ouroboros")
    return target


@pytest.mark.parametrize("restart_first", [False, True])
def test_bootstrap_still_replays_an_armed_intent_whose_target_has_the_store(replace_scene, monkeypatch, restart_first):
    """A refused attempt stays refused even if the target now qualifies for direct replay.
    A new attempt with the same target can still land after a crash before checkout."""
    from ouroboros import store_switch
    from ouroboros.store_import import ensure_current_store
    from supervisor import update_merge

    scene = replace_scene
    scene.target = _current_replay_target(scene)
    ensure_current_store(scene.data)
    _arm_replay(scene, scene.target, phase="pending_boot_smoke", attempt_id="earlier")
    store_switch.record_switch_intent(scene.data, target_sha=scene.target, target_ref="official",
                                      reason="ui_update_apply", door="update_replace", attempt_id="earlier")
    assert store_switch.run_switch_seam(scene.data, repo_dir=scene.repo, blockers=["worker:42"])["status"] == "refused"
    refused = git_ops.checkout_and_reset("ouroboros", reason="owner_restart", unsynced_policy="rescue_and_reset")
    assert not refused[0] and refused.before_tree_effects
    assert git_ops._read_update_intent()["target_sha"] == scene.target
    (ok, message), result = _next_boot(scene, monkeypatch)
    assert ok, message
    assert result["abandoned"] and result["observed"]["attempt_id"] == "earlier", result
    assert _git(scene.repo, "rev-parse", "HEAD") == scene.base

    monkeypatch.setattr(git_ops, "_resolve_managed_update_target", lambda *_a: ("official", scene.target, ""))
    ok, payload = git_ops.prepare_managed_update("replace", expected_base_sha=scene.base,
                                                 expected_target_sha=scene.target)
    assert ok, payload
    update_merge.write_update_tx({"phase": "applying_replace", "pre_update_sha": scene.base,
                                  "pre_update_branch": "ouroboros", "target_sha": scene.target,
                                  "merge_commit": scene.target, "strategy": "replace", "attempt_id": "later"})
    if restart_first:
        assert git_ops.checkout_and_reset("ouroboros", reason="owner_restart", unsynced_policy="rescue_and_reset")[0]
        assert _git(scene.repo, "rev-parse", "HEAD") == scene.target and not git_ops._read_update_intent()

    (ok, message), result = _next_boot(scene, monkeypatch)

    assert ok, message
    assert _git(scene.repo, "rev-parse", "HEAD") == scene.target and result["finalized"] is True, result


@pytest.mark.parametrize("case", ["matching", "attempt_id", "target_sha", "door", "damaged", "missing",
                                  "git_intent_unreadable", "unlaunched_without_intent", "import_failed"])
def test_restart_now_after_a_failed_replace_callback_only_forwards_the_matching_switch(replace_scene, monkeypatch, case):
    from ouroboros import server_restart, store_switch
    from ouroboros.gateway import control
    from ouroboros.store_import import ensure_current_store
    from supervisor import git_ops_reset, update_merge

    scene = replace_scene
    ensure_current_store(scene.data)
    monkeypatch.setattr(control, "_request_restart", lambda _request: False)
    status, body = scene.apply(scene.storeless)
    assert (status, body["status"]) == (200, "restart_required")
    tx = update_merge.read_update_tx_strict()[1]
    pending = scene.data / store_switch.INTENT_REL
    switch = json.loads(pending.read_bytes())
    assert switch["attempt_id"] == tx["attempt_id"] and tx["pre_restart_smoke"] == "pending"
    if case == "missing":
        pending.unlink()
    elif case == "damaged":
        pending.write_bytes(b"{")
    elif case in {"attempt_id", "target_sha", "door"}:
        switch[case] = {"attempt_id": "earlier", "target_sha": scene.target, "door": "ui_rollback"}[case]
        pending.write_text(json.dumps(switch), encoding="utf-8")
    calls = []
    monkeypatch.setattr(server_restart, "DATA_DIR", scene.data)
    monkeypatch.setattr(git_ops, "_is_launcher_managed_repo", lambda: case != "unlaunched_without_intent")
    monkeypatch.setattr(git_ops, "sync_runtime_dependencies", lambda reason: calls.append(reason) or (True, "ok"))
    monkeypatch.setattr(git_ops, "import_test", lambda: calls.append("import") or {"ok": case != "import_failed"})
    with monkeypatch.context() as restart:
        if case in {"git_intent_unreadable", "unlaunched_without_intent"}:
            restart.setattr(git_ops, "_read_update_intent", lambda: {})
        restart.setattr(git_ops_reset, "_tree_step", lambda *_: pytest.fail("checkout before exit"))
        restart.setattr(git_ops_reset, "_recovery_checkout", lambda *_: pytest.fail("fallback over a pending switch"))
        ok, detail = server_restart._safe_restart_serialized(
            git_ops.safe_restart, reason="owner_restart", unsynced_policy="rescue_and_reset")
    assert ok is (case == "matching"), detail
    assert calls == (["owner_restart", "import"] if case in {"matching", "import_failed"} else [])
    assert _git(scene.repo, "rev-parse", "HEAD") == scene.base
    assert git_ops._read_update_intent()["target_sha"] == scene.storeless
    assert update_merge.read_update_tx_strict() == ("valid", tx)
    if case == "damaged":
        snapshot = _local_work(scene.repo)
        before = snapshot()
        rollbacks = _observe_boot_rollback(monkeypatch)
        result = _next_boot(scene, monkeypatch)[1]
        assert not result["finalized"] and "intent" in result["reason"]
        assert not rollbacks and snapshot() == before and pending.read_bytes() == b"{"
        assert update_merge.read_update_tx_strict() == ("valid", tx)
    if ok:
        assert store_switch.read_switch_intent(scene.data) == switch
        census = {"worker_exits": {"unconfirmed": []}, "live_children": [],
                  "owned_stop": {"state": "completed", "unconfirmed": []}}
        result = store_switch.switch_at_restart(scene.data, scene.repo, census, restart_drained=True)
        assert result["status"] == "switched" and _git(scene.repo, "rev-parse", "HEAD") == scene.storeless


@pytest.mark.parametrize("damaged", [False, True])
def test_applying_replace_keeps_the_switch_owner_before_the_phase_write(replace_scene, damaged):
    from ouroboros import store_switch
    from supervisor import update_merge

    scene = replace_scene
    _arm_replay(scene, scene.storeless, attempt_id="applying", pre_restart_smoke="pending")
    store_switch.record_switch_intent(scene.data, target_sha=scene.storeless, target_ref="official",
                                      reason="ui_update_apply", door="update_replace", attempt_id="applying")
    path = scene.data / store_switch.INTENT_REL
    if damaged:
        path.write_bytes(b"{")
    before = path.read_bytes(), update_merge.read_update_tx_strict(), git_ops._read_update_intent()
    result = update_merge.finalize_managed_update_on_boot()
    assert not result["finalized"] and result.get("reason") and not result.get("abandoned")
    assert (path.read_bytes(), update_merge.read_update_tx_strict(), git_ops._read_update_intent()) == before
    assert _git(scene.repo, "rev-parse", "HEAD") == scene.base


@pytest.mark.parametrize(("managed", "stage", "same_commit"), [
    (True, "callback", False), (True, "bootstrap", False), (False, "cleanup", False),
    (True, "callback", True), (False, "cleanup", True),
])
def test_restart_rechecks_a_landed_replace_without_replaying_it(replace_scene, monkeypatch, managed, stage, same_commit):
    from ouroboros import server_restart, store_switch
    from ouroboros.gateway import control
    from supervisor import git_ops_reset, update_merge

    scene = replace_scene
    target = scene.base if same_commit else _current_replay_target(scene)
    if same_commit:
        (scene.repo / "seed.txt").write_bytes(b"owner edit\n")
    monkeypatch.setattr(update_merge, "update_restart_smoke", lambda: {"ok": True})
    monkeypatch.setattr(update_merge, "external_host_restart_smoke", lambda: {"ok": True})
    if stage == "callback":
        monkeypatch.setattr(control, "_request_restart", lambda _request: False)
    status, body = scene.post("replace", target, local_dirty_count=int(same_commit))
    assert status == 200, body
    if stage == "callback":
        assert body["status"] == "restart_required"
    else:
        if stage == "bootstrap":  # bootstrap consumes the Git intent before the supervisor reports readiness
            assert git_ops.checkout_and_reset("ouroboros", reason="bootstrap")[0]
        with monkeypatch.context() as busy:
            busy.setattr(update_merge, "clear_update_tx", lambda: None)
            assert not update_merge.finalize_managed_update_on_boot(supervisor_ready=stage == "cleanup")["finalized"]
    tx = update_merge.read_update_tx_strict()[1]
    intent = git_ops._read_update_intent()
    assert tx["pre_restart_smoke"] == "passed" and bool(intent) == (stage == "callback")
    assert tx["pre_update_dirty_count"] == int(same_commit) and not _git(scene.repo, "status", "--porcelain")
    monkeypatch.setattr(server_restart, "DATA_DIR", scene.data)
    monkeypatch.setattr(git_ops, "_is_launcher_managed_repo", lambda: managed)
    monkeypatch.setattr(git_ops_reset, "_tree_step", lambda *_: pytest.fail("second reset"))
    monkeypatch.setattr(git_ops_reset, "_recovery_checkout", lambda *_: pytest.fail("fallback during Replace"))
    calls = []
    monkeypatch.setattr(git_ops, "sync_runtime_dependencies", lambda reason: calls.append(reason) or (True, "ok"))
    monkeypatch.setattr(git_ops, "import_test", lambda: calls.append("import") or {"ok": False})

    def restart():
        return server_restart._safe_restart_serialized(
            git_ops.safe_restart, reason="owner_restart", unsynced_policy="rescue_and_reset")[0]

    assert not restart()
    monkeypatch.setattr(git_ops, "import_test", lambda: calls.append("import") or {"ok": True})
    assert restart() and update_merge.read_update_tx_strict() == ("valid", tx)
    assert _git(scene.repo, "rev-parse", "HEAD") == target and git_ops._read_update_intent() == intent
    for mismatch in ({"pre_restart_smoke": "pending"}, {"merge_commit": scene.storeless},
                     {"pre_update_sha": target, "pre_update_dirty_count": 0},
                     {"pre_update_sha": target, "pre_update_dirty_count": True}):
        update_merge.write_update_tx({**tx, **mismatch})
        assert not restart()
    update_merge.write_update_tx(tx)
    with monkeypatch.context() as unknown:
        capture = git_ops.git_capture

        def unsettled(cmd, **kwargs):
            if cmd == ["git", "status", "--porcelain"]:
                assert kwargs["timeout"] > 0 and kwargs["require_settled"]
                raise subprocess.SubprocessError("status exit unconfirmed")
            return capture(cmd, **kwargs)

        unknown.setattr(git_ops, "git_capture", unsettled)
        assert not restart()
    merge = scene.repo / ".git" / "MERGE_HEAD"
    merge.write_bytes(b"broken\n")
    assert not restart()
    merge.unlink()
    draft = scene.repo / "draft.txt"
    draft.write_bytes(b"later work")
    assert not restart() and draft.read_bytes() == b"later work"
    assert git_ops._read_update_intent() == intent and calls == ["owner_restart", "import"] * 2
    draft.unlink()
    if intent:
        git_ops._write_update_intent({**intent, "target_sha": scene.target})
    update_merge.write_update_tx({**tx, "target_sha": scene.target, "merge_commit": scene.target,
                                  "pre_update_sha": scene.storeless})
    assert not restart()  # matching records, different HEAD
    update_merge.write_update_tx(tx)
    git_ops._update_intent_marker_path().write_bytes(b"{")
    assert not restart()
    assert git_ops._clear_update_intent()
    store_switch.record_switch_intent(scene.data, target_sha=scene.base, target_ref="old",
                                      reason="owner rollback", door="ui_rollback")
    assert not restart()
    (scene.data / store_switch.INTENT_REL).write_bytes(b"{")
    assert not restart()


@pytest.mark.parametrize("case", ["bindings", "reset"])
def test_applying_replace_replay_cannot_bypass_an_owed_handoff(replace_scene, monkeypatch, case):
    from ouroboros import launch_roots, projects_registry, store_bindings
    from supervisor import git_ops_reset, update_merge

    scene = replace_scene
    target = scene.target if case == "bindings" else _current_replay_target(scene)
    projects_registry.bind_task_to_project(scene.data, "task", "alpha", origin={"absent": "system"})
    _arm_replay(scene, target, attempt_id="applying")
    if case == "reset":
        monkeypatch.setattr(launch_roots, "read_witness", lambda *_: (launch_roots.RESETTING, {}))
    monkeypatch.setattr(git_ops_reset, "_tree_step", lambda *_: pytest.fail("replay bypassed the handoff"))
    monkeypatch.setattr(store_bindings, "export_for_older_body", lambda *_a, **_kw: pytest.fail("export outside the door"))
    ok, message = git_ops.checkout_and_reset("ouroboros", reason="bootstrap")
    assert ok and ("task bindings" if case == "bindings" else "pending Reset") in message
    assert _git(scene.repo, "rev-parse", "HEAD") == scene.base and git_ops._read_update_intent()["target_sha"] == target
    assert update_merge.finalize_managed_update_on_boot()["abandoned"]
    assert list(store_bindings.projection(scene.data)) == ["task"] and not store_bindings.legacy_path(scene.data).exists()


@pytest.mark.parametrize("release", ["current", "before_bindings", "deferred"])
def test_landed_replace_reaches_boot_smoke_with_its_own_readers(replace_scene, monkeypatch, release):
    from ouroboros import store_switch
    from ouroboros.store_import import ensure_current_store
    from supervisor import update_merge

    scene = replace_scene
    target = _current_replay_target(scene) if release == "current" else (
        scene.storeless if release == "deferred" else scene.target)
    ensure_current_store(scene.data)
    monkeypatch.setattr(update_merge, "update_restart_smoke", lambda: {"ok": True})
    assert scene.apply(target)[0] == 200
    if release == "deferred":
        assert store_switch.run_switch_seam(scene.data, repo_dir=scene.repo)["status"] == "switched"
    assert _git(scene.repo, "rev-parse", "HEAD") == target
    assert update_merge.read_update_tx_strict()[1]["pre_restart_smoke"] == (
        "pending" if release == "deferred" else "passed")
    (ok, message), result = _next_boot(scene, monkeypatch)
    assert ok, message
    assert result["finalized"] and _git(scene.repo, "rev-parse", "HEAD") == target
    assert not git_ops._read_update_intent() and update_merge.read_update_tx_strict()[0] == "absent"


def _older_dialogue_target(scene, *, missing=False):
    _git(scene.repo, "checkout", "-q", "--detach", scene.target)
    path = "ouroboros/dialogue_store.py"
    target = (_commit(scene.repo, "before dialogue", delete=(path,)) if missing else
              _commit(scene.repo, "before shared threads", {path: "# inline threads only\n"}))
    _git(scene.repo, "checkout", "-q", "ouroboros")
    return target


@pytest.mark.parametrize("missing", [True, False], ids=["no-dialogue", "inline-threads-only"])
def test_replace_interrupted_before_recording_its_export_never_replays_directly(replace_scene, monkeypatch, missing):
    """The facts reader is present. A crash before switch_or_reset left no refusal to look up."""
    scene = replace_scene
    target = _older_dialogue_target(scene, missing=missing)
    _arm_replay(scene, target)

    (ok, message), result = _next_boot(scene, monkeypatch)

    assert ok, message
    assert result["abandoned"] and result["observed"]["outcome"] == "not_applied", result
    assert _git(scene.repo, "rev-parse", "HEAD") == scene.base
    assert not git_ops._read_update_intent()


@pytest.mark.parametrize("rel", ["ouroboros/dialogue_store.py", "BIBLE.md"])
def test_a_failed_reader_at_exit_keeps_the_original_boot_and_a_new_replace_can_export(replace_scene, monkeypatch, rel):
    """A Git read fails only at exit. At the next boot both commits are complete and the tree is clean."""
    from ouroboros import store_switch
    from ouroboros.store_import import ensure_current_store
    from supervisor import git_ops_reset, update_merge

    scene = replace_scene
    ensure_current_store(scene.data)
    target = _older_dialogue_target(scene)
    assert scene.apply(target)[0] == 200
    attempt = update_merge.read_update_tx_strict()[1]["attempt_id"]
    oid = _git(scene.repo, "rev-parse", f"{target}:{rel}")
    blob = scene.repo / ".git" / "objects" / oid[:2] / oid[2:]
    hidden = blob.rename(scene.repo / ".git" / "unavailable")
    try:
        outcome = store_switch.run_switch_seam(scene.data, repo_dir=scene.repo)
    finally:
        hidden.rename(blob)
    assert (outcome["status"], outcome["reason"]) == ("refused", "target_unreadable")
    assert rel in outcome["message"]
    assert not json.loads((scene.data / store_switch.RECEIPT_REL).read_bytes())["steps"]
    assert store_switch.refused_switch(scene.data, "update_replace", attempt)["target_sha"] == target

    (ok, message), result = _next_boot(scene, monkeypatch)

    assert ok, message
    assert result["abandoned"] and result["observed"] == {
        "outcome": "not_applied", "attempt_id": attempt, "commit": scene.base}, result
    assert _git(scene.repo, "rev-parse", "HEAD") == scene.base
    assert not git_ops._read_update_intent() and update_merge.read_update_tx_strict()[0] == "absent"
    assert scene.apply(target)[0] == 200
    assert store_switch.read_switch_intent(scene.data)["attempt_id"] != attempt
    assert _git(scene.repo, "rev-parse", "HEAD") == scene.base
    monkeypatch.setattr(git_ops_reset, "read_target_files", lambda *_: pytest.fail("late constitution read after export"))
    switched = store_switch.run_switch_seam(scene.data, repo_dir=scene.repo)
    assert switched["status"] == "switched" and switched["needs"]["threads"], switched
    assert _git(scene.repo, "rev-parse", "HEAD") == target


def _local_work(repo):
    """Owner work a Replace refused before its tree must leave as it is: an unstaged edit, a staged file
    and an untracked draft (bytes, owner and mode), the index, HEAD, branch and stash list."""
    (repo / "seed.txt").write_bytes(b"unstaged owner edit\n")
    (repo / "staged.txt").write_bytes(b"staged owner file\n")
    _git(repo, "add", "staged.txt")
    (repo / "draft.txt").write_bytes(b"untracked owner draft\n")
    queries = (("status", "--porcelain"), ("ls-files", "-s"), ("diff", "--cached"), ("rev-parse", "HEAD"),
               ("rev-parse", "--abbrev-ref", "HEAD"), ("stash", "list"))
    return lambda: ({name: ((repo / name).read_bytes(), (repo / name).stat().st_uid, (repo / name).stat().st_mode)
                     for name in ("seed.txt", "staged.txt", "draft.txt")}, [_git(repo, *query) for query in queries])


@pytest.mark.parametrize("damage", ["unreadable", "truncated", "empty_object", "wrong_target"])
def test_an_unreadable_replace_refusal_holds_replay_and_boot_smoke(replace_scene, monkeypatch, damage):
    from ouroboros import store_switch
    from ouroboros.store_import import ensure_current_store
    from supervisor import git_ops_reset, update_merge

    scene = replace_scene
    target = _current_replay_target(scene)  # would qualify for direct replay if the refusal were lost
    ensure_current_store(scene.data)
    _arm_replay(scene, target, phase="pending_boot_smoke", attempt_id="refused")
    tx = update_merge.read_update_tx_strict()
    intent = store_switch.record_switch_intent(scene.data, target_sha=target, target_ref="official",
                                               reason="ui_update_apply", door="update_replace", attempt_id="refused")
    assert store_switch.run_switch_seam(scene.data, repo_dir=scene.repo, blockers=["worker:42"])["status"] == "refused"
    path = store_switch._refused_intent_path(scene.data, "refused")
    original = path.read_bytes()
    if damage == "unreadable":
        path.unlink()
        path.mkdir()  # portable read failure even for a privileged test process
    else:
        path.write_bytes({"truncated": b"{", "empty_object": b"{}",
                          "wrong_target": json.dumps({**intent, "target_sha": scene.base}).encode()}[damage])
    snapshot = _local_work(scene.repo)
    before = snapshot()
    rollbacks = _observe_boot_rollback(monkeypatch)
    monkeypatch.setattr(git_ops_reset, "_tree_step", lambda *_: pytest.fail("checkout over an unreadable refusal"))
    assert not git_ops.checkout_and_reset("ouroboros", reason="owner_restart")[0]
    (ok, detail), outcome = _next_boot(scene, monkeypatch)
    assert ok and "replay skipped" in detail, detail
    assert outcome["finalized"] is False and "refusal" in outcome["reason"]
    assert not rollbacks and snapshot() == before
    assert update_merge.read_update_tx_strict() == tx and git_ops._read_update_intent()["target_sha"] == target
    if damage == "unreadable":
        path.rmdir()
    path.write_bytes(original)
    assert update_merge.finalize_managed_update_on_boot()["abandoned"]
    assert not rollbacks and snapshot() == before


def _target_missing_blob(scene, rel):
    _git(scene.repo, "checkout", "-q", "--detach", scene.target)
    target = _commit(scene.repo, "reader", {rel: "# unavailable blob\n"})
    _git(scene.repo, "checkout", "-q", "ouroboros")
    oid = _git(scene.repo, "rev-parse", f"{target}:{rel}")
    (scene.repo / ".git" / "objects" / oid[:2] / oid[2:]).rename(scene.repo / ".git" / "missing-reader")
    return target


@pytest.mark.parametrize(("missing", "reason", "smoke_ok"), [
    ("ouroboros/store.py", "bootstrap", True),
    ("ouroboros/store_bindings.py", "bootstrap", True),
    ("BIBLE.md", "bootstrap", False),
    ("commit", "bootstrap", True),
    ("tree", "bootstrap", True),
    ("BIBLE.md", "owner_restart", None),
    ("ouroboros/dialogue_store.py", "agent_restart_request", None),
])
def test_bootstrap_skips_only_the_unreadable_replay_and_smokes_the_unchanged_tree(
        replace_scene, monkeypatch, caplog, missing, reason, smoke_ok):
    from supervisor import git_ops_reset, update_merge

    scene = replace_scene
    if missing in ("commit", "tree"):
        target = scene.target
        oid = _git(scene.repo, "rev-parse", f"{target}^{{{missing}}}")
        (scene.repo / ".git" / "objects" / oid[:2] / oid[2:]).rename(scene.repo / ".git" / "missing-object")
    else:
        target = _target_missing_blob(scene, missing)
    _arm_replay(scene, target)
    snapshot, calls = _local_work(scene.repo), []
    before = snapshot()
    monkeypatch.setattr(git_ops, "_is_launcher_managed_repo", lambda: True)
    monkeypatch.setattr(git_ops_reset, "_tree_step", lambda *_: pytest.fail("replay fell through to checkout"))
    monkeypatch.setattr(git_ops_reset, "_recovery_checkout", lambda *_: pytest.fail("fallback over retained work"))
    monkeypatch.setattr(git_ops, "sync_runtime_dependencies", lambda reason: calls.append(reason) or (True, "ok"))
    monkeypatch.setattr(git_ops, "import_test", lambda: calls.append("smoke") or {"ok": smoke_ok, "stderr": "broken"})

    ok, message = git_ops.safe_restart(reason=reason)

    assert ok is bool(smoke_ok), message
    assert "Managed update replay skipped" in caplog.text and target[:12] in message
    assert calls == (["bootstrap", "smoke"] if reason == "bootstrap" else [])
    if smoke_ok is False:
        assert "broken" in message
    assert snapshot() == before and git_ops._read_update_intent()["target_sha"] == target
    assert update_merge.read_update_tx_strict()[1]["phase"] == "applying_replace"
    assert not _rows(scene.data, "managed_update_intent_invalid")


@pytest.mark.parametrize("missing", [True, False], ids=["absent", "empty"])
def test_replay_disarms_a_target_proven_to_have_no_constitution(replace_scene, monkeypatch, missing):
    scene = replace_scene
    _git(scene.repo, "checkout", "-q", "--detach", scene.target)
    target = (_commit(scene.repo, "absent", delete=("BIBLE.md",)) if missing else
              _commit(scene.repo, "empty", {"BIBLE.md": ""}))
    _git(scene.repo, "checkout", "-q", "ouroboros")
    _arm_replay(scene, target)
    snapshot = _local_work(scene.repo)
    before = snapshot()
    monkeypatch.setattr(git_ops, "import_test", lambda: pytest.fail("invalid update was accepted"))

    ok, message = git_ops.safe_restart(reason="bootstrap")

    assert not ok and "invalid" in message and not git_ops._read_update_intent()
    assert snapshot() == before
    [invalid] = _rows(scene.data, "managed_update_intent_invalid")
    assert invalid["cleared"] and invalid["target_sha"] == target


@pytest.mark.parametrize(("door", "rel"), [
    (door, rel) for door in ("ui_rollback", "replace")
    for rel in ("ouroboros/store.py", "ouroboros/store_bindings.py", "supervisor/state_initialization.py")
] + [("vcs_rollback", "ouroboros/delegate_restart_records.py"), ("replace", "BIBLE.md")])
def test_an_unreadable_switch_target_stops_no_work(replace_scene, monkeypatch, door, rel):
    from ouroboros import launch_roots, store_switch
    from ouroboros.gateway import control
    from supervisor import update_merge

    scene = replace_scene
    target = _target_missing_blob(scene, rel)
    if rel == "supervisor/state_initialization.py":
        monkeypatch.setattr(launch_roots, "read_witness", lambda *_: (launch_roots.RESETTING, {}))
    snapshot = _local_work(scene.repo)
    before = snapshot()
    monkeypatch.setattr(control, "_refused_stop", lambda *_: pytest.fail("worker or service stop before qualification"))
    if door == "replace":
        status, body = scene.apply(target)
    else:
        status, body = control.rollback_through_door(target, door=door, request_restart=lambda: pytest.fail("restart"))
        assert body["reason"] == "restore_not_applied"
    assert (status, body["outcome"]) == (409, "not_applied"), body
    assert body["reason"] == ("target_unreadable" if door == "replace" else "restore_not_applied")
    assert rel in body["status"]["details"] and rel not in body["error"]
    assert "could not read the selected version" in body["error"]
    assert not scene.events["fenced"] and not scene.events["restarts"] and not scene.writer_fences
    assert update_merge.read_update_tx_strict()[0] == "absent" and not git_ops._read_update_intent()
    assert store_switch.no_switch_intent(scene.data) and snapshot() == before


@pytest.mark.parametrize("door", ["ui_rollback", "replace"])
def test_a_missing_reset_reader_is_a_proven_incompatibility(replace_scene, monkeypatch, door):
    from ouroboros import launch_roots
    from ouroboros.gateway import control

    scene = replace_scene
    monkeypatch.setattr(launch_roots, "read_witness", lambda *_: (launch_roots.RESETTING, {}))
    monkeypatch.setattr(control, "_refused_stop", lambda *_: pytest.fail("stop during an unfinished Reset"))
    if door == "replace":
        status, body = scene.apply(scene.target)
    else:
        status, body = control.rollback_through_door(scene.target, door=door, request_restart=lambda: pytest.fail("restart"))
    assert (status, body["outcome"], body["reason"]) == (409, "not_applied", "reset_profile_unavailable_in_target")


def test_replace_rechecks_a_new_reset_and_disarms_without_rollback(replace_scene, monkeypatch):
    from ouroboros import launch_roots, store_switch
    from ouroboros.gateway import control
    from supervisor import update_merge

    scene = replace_scene
    snapshot = _local_work(scene.repo)
    before = snapshot()
    read, probes = store_switch.read_target_files, []

    def observe(repo, sha, paths):
        assert sha == scene.target
        probes.extend(paths)
        if "supervisor/state_initialization.py" in paths:
            assert update_merge.read_update_tx_strict()[1]["phase"] == "applying_replace"
            assert git_ops._read_update_intent()["target_sha"] == sha
            raise store_switch.TargetReadError("reset reader unavailable")
        return read(repo, sha, paths)

    def stopped(_reason):
        assert "supervisor/state_initialization.py" not in probes
        assert "ouroboros/store_bindings.py" in probes and "ouroboros/store.py" in probes
        monkeypatch.setattr(launch_roots, "read_witness", lambda *_: (launch_roots.RESETTING, {}))
        return []

    monkeypatch.setattr(store_switch, "read_target_files", observe)
    monkeypatch.setattr(control, "_quiesce_repo_writers", stopped)
    monkeypatch.setattr(git_ops, "checkout_and_reset", lambda *_a, **_kw: pytest.fail("checkout"))
    status, body = scene.apply(scene.target)
    assert status == 409 and body["outcome"] == "not_applied" and body["abandoned"] and not body["rolled_back"]
    assert "reset reader unavailable" in body["status"]["details"] and "reset reader unavailable" not in body["error"]
    assert probes.count("supervisor/state_initialization.py") == 1
    assert probes.count("ouroboros/store_bindings.py") == probes.count("ouroboros/store.py") == 1
    assert scene.events == {"fenced": [], "respawned": 1, "restarts": []} and snapshot() == before
    assert update_merge.read_update_tx_strict()[0] == "absent" and not git_ops._read_update_intent()
    assert store_switch.no_switch_intent(scene.data)


def _observe_boot_tree_doors(monkeypatch):
    """A launcher-managed tree whose two rewriting doors are recorded, never run; Evolution stays out of it."""
    from supervisor import evolution_lifecycle, update_merge

    seen = {"checkouts": [], "rollbacks": []}
    monkeypatch.setattr(git_ops, "_is_launcher_managed_repo", lambda: True)  # a tree bootstrap may reset
    monkeypatch.setattr(git_ops, "checkout_and_reset", lambda *a, **_kw: seen["checkouts"].append(a) or (False, "observer"))
    monkeypatch.setattr(update_merge, "rollback_managed_update_on_boot",
                        lambda reason: seen["rollbacks"].append(reason) or (False, "observer"))
    monkeypatch.setattr(evolution_lifecycle, "disable_evolution_projection", lambda: None)
    monkeypatch.setattr(evolution_lifecycle, "pause_evolution_campaign", lambda *_a: {})
    return seen


@pytest.mark.parametrize("recorded_as", ["clear_only", "gate_blocked_by_7_7"])
def test_a_pre_tree_refusal_whose_cleanup_failed_keeps_local_work_through_the_next_starts(
        replace_scene, monkeypatch, recorded_as):
    """A refused Replace whose update intent could not be removed was read by the next start as a rollback
    order (gate_blocked), resetting a dirty tree. Now bootstrap defers over the clear-only marker and the boot
    finalizer only retries the unlinks, however many starts that takes; a marker 7.7 wrote as gate_blocked
    for the same reason is read the same way."""
    from ouroboros import store_switch
    from ouroboros.gateway.history_reader import reader
    from supervisor import update_merge

    scene, real_clear = replace_scene, git_ops._clear_update_intent
    snapshot = _local_work(scene.repo)
    before = snapshot()
    monkeypatch.setattr(reader, "prepare_handoff", lambda _root: (object(), ""))
    monkeypatch.setattr(reader, "continue_inline", lambda _token: None)
    monkeypatch.setattr(store_switch, "_hand_off_stores", lambda _root: "synthetic store busy")
    monkeypatch.setattr(git_ops, "_clear_update_intent", lambda: False)

    status, body = scene.apply(scene.target)

    assert (status, body["rolled_back"], body["restart_required"]) == (500, False, True), body
    assert scene.events["fenced"] == [] and snapshot() == before
    tx = update_merge.read_update_tx_strict()[1]
    assert (tx["phase"], tx["gate_blocked_reason"]) == (update_merge.MARKER_CLEANUP_RETRY_PHASE,
                                                        "replace_abandon_intent_cleanup_failed")
    if recorded_as == "gate_blocked_by_7_7":
        update_merge.write_update_tx({**tx, "phase": update_merge.GATE_BLOCKED_PHASE})
    seen = _observe_boot_tree_doors(monkeypatch)

    (ok, message), result = _next_boot(scene, monkeypatch)  # the intent still cannot be removed
    assert not ok and "restart was deferred" in message, message
    assert result == {"finalized": False, "reason": "marker cleanup still failing"}, result
    assert git_ops._read_update_intent()["target_sha"] == scene.target and snapshot() == before

    monkeypatch.setattr(git_ops, "_clear_update_intent", real_clear)
    (ok, message), result = _next_boot(scene, monkeypatch)
    assert not ok and "restart was deferred" in message, message  # bootstrap ran first, over the retained marker
    assert result["finalized"] is True and result["observed"]["outcome"] == "not_applied", result
    assert update_merge.boot_outcome_notice(result)["text"] == "The last update was not applied."
    assert update_merge.read_update_tx_strict()[0] == "absent" and not git_ops._read_update_intent()
    assert snapshot() == before and seen == {"checkouts": [], "rollbacks": []}
    assert not _rows(scene.data, "managed_update_rolled_back")


@pytest.mark.parametrize("cleanup", ["cleared", "intent_cleanup_failed"])
def test_a_replace_refused_by_an_earlier_switch_intent_keeps_that_intent_and_local_work(replace_scene, monkeypatch, cleanup):
    """A store-less Replace cannot record its switch over another door's pending one: refused before the
    write, it is abandoned (or held clear-only) instead of rolled back, and the earlier intent stays its own
    door's, byte for byte, to the seam the next boot hands it to."""
    from ouroboros import store_switch
    from supervisor import update_merge

    scene, real_clear = replace_scene, git_ops._clear_update_intent
    snapshot = _local_work(scene.repo)
    store_switch.record_switch_intent(scene.data, target_sha=scene.target, target_ref="official",
                                      reason="owner rollback", door="ui_rollback")
    earlier = (scene.data / store_switch.INTENT_REL).read_bytes()
    before = snapshot()
    if cleanup == "intent_cleanup_failed":
        monkeypatch.setattr(git_ops, "_clear_update_intent", lambda: False)

    status, body = scene.apply(scene.storeless)

    assert scene.events["fenced"] == [] and not scene.events["restarts"] and snapshot() == before
    assert (scene.data / store_switch.INTENT_REL).read_bytes() == earlier
    if cleanup == "cleared":
        assert (status, body["reason"], body["outcome"], body["rolled_back"]) == (
            409, "replace_checkout_refused", "not_applied", False), body
        assert "a switch intent is already recorded" in body["error"]
        assert update_merge.read_update_tx_strict()[0] == "absent" and not git_ops._read_update_intent()
        return
    assert (status, body["rolled_back"]) == (500, False), body
    monkeypatch.setattr(git_ops, "_clear_update_intent", real_clear)
    seen, resumed = _observe_boot_tree_doors(monkeypatch), []
    monkeypatch.setattr(store_switch, "resume_pending_switch",
                        lambda root, **_kw: resumed.append(store_switch.read_switch_intent(root)))

    (ok, message), result = _next_boot(scene, monkeypatch)

    assert resumed == [json.loads(earlier)]  # handed to its own seam, never consumed by the Replace
    assert not ok and "restart was deferred" in message, message
    assert result["finalized"] is True and result["observed"]["outcome"] == "not_applied", result
    assert update_merge.read_update_tx_strict()[0] == "absent" and not git_ops._read_update_intent()
    assert (scene.data / store_switch.INTENT_REL).read_bytes() == earlier
    assert snapshot() == before and seen == {"checkouts": [], "rollbacks": []}


def test_a_pre_tree_refusal_whose_first_tx_unlink_met_a_busy_bootstrap_keeps_local_work_at_the_next_start(
        replace_scene, monkeypatch):
    """The first cleanup removed the intent but the tx unlink met a busy bootstrap transition (``None``): the
    marker stays ``applying_replace``. The next bootstrap blocks over the dirty tree (an active transaction
    selects rescue_and_block; no intent to replay), then the finalizer sees HEAD at the base and abandons."""
    from ouroboros import store_switch
    from ouroboros.gateway.history_reader import reader
    from supervisor import evolution_lifecycle, update_merge

    scene, real_clear_tx = replace_scene, update_merge.clear_update_tx
    snapshot = _local_work(scene.repo)
    before = snapshot()
    monkeypatch.setattr(reader, "prepare_handoff", lambda _root: (object(), ""))
    monkeypatch.setattr(reader, "continue_inline", lambda _token: None)
    monkeypatch.setattr(store_switch, "_hand_off_stores", lambda _root: "synthetic store busy")
    monkeypatch.setattr(update_merge, "clear_update_tx", lambda: None)

    status, body = scene.apply(scene.target)

    assert (status, body["rolled_back"], body["restart_required"]) == (500, False, True), body
    assert update_merge.read_update_tx_strict()[1]["phase"] == "applying_replace" and not git_ops._read_update_intent()
    assert scene.events["fenced"] == [] and snapshot() == before
    monkeypatch.setattr(update_merge, "clear_update_tx", real_clear_tx)
    rollbacks = []
    monkeypatch.setattr(update_merge, "rollback_managed_update_on_boot", lambda reason: rollbacks.append(reason) or (False, "observer"))
    monkeypatch.setattr(evolution_lifecycle, "disable_evolution_projection", lambda: None)
    monkeypatch.setattr(evolution_lifecycle, "pause_evolution_campaign", lambda *_a: {})

    monkeypatch.setattr(git_ops, "_is_launcher_managed_repo", lambda: True)  # bootstrap may reset this tree
    for reason in ("owner_restart", "agent_restart_request"):
        ok, detail = git_ops.safe_restart(reason=reason, unsynced_policy="rescue_and_reset")
        assert not ok and "replay skipped" in detail and snapshot() == before
    (ok, message), result = _next_boot(scene, monkeypatch)  # the real bootstrap checkout door runs

    assert not ok and "Reset blocked (" in message, message
    assert result["abandoned"] is True and result["observed"]["outcome"] == "not_applied", result
    assert update_merge.read_update_tx_strict()[0] == "absent" and not git_ops._read_update_intent()
    assert snapshot() == before and not rollbacks
    assert not _rows(scene.data, "managed_update_rolled_back")


def _observe_boot_rollback(monkeypatch):
    """The boot rollback door recorded, never run; the real bootstrap may reset this launcher-managed tree."""
    from supervisor import evolution_lifecycle, update_merge

    rollbacks = []
    monkeypatch.setattr(update_merge, "rollback_managed_update_on_boot",
                        lambda reason: rollbacks.append(reason) or (False, "observer"))
    monkeypatch.setattr(evolution_lifecycle, "disable_evolution_projection", lambda: None)
    monkeypatch.setattr(evolution_lifecycle, "pause_evolution_campaign", lambda *_a: {})
    monkeypatch.setattr(git_ops, "_is_launcher_managed_repo", lambda: True)
    return rollbacks


@pytest.mark.parametrize("refused_at", ["restart_exit", "next_boot", "restart_exit_then_busy_cleanup",
                                        "restart_exit_progress_unwritten"])
def test_a_deferred_replace_whose_switch_was_refused_before_its_owner_keeps_local_work_through_the_next_start(
        replace_scene, monkeypatch, refused_at):
    """A store-less Replace records its switch intent, naming its attempt, and restarts. The seam refuses that intent
    before any switching owner: an unconfirmed worker stop at the restart exit, or a preflight refusal when the next
    boot resumes it. The next start reads this attempt's set-aside intent and abandons the Replace at its base: the
    bootstrap leaves the dirty tree alone, the rollback is never selected, a first cleanup that met a busy
    bootstrap transition is simply repeated by the start after it, and a progress row that was never written changes
    nothing."""
    from ouroboros import store_switch
    from ouroboros.store_import import ensure_current_store
    from supervisor import update_merge

    scene, real_clear_tx = replace_scene, update_merge.clear_update_tx
    ensure_current_store(scene.data)
    snapshot = _local_work(scene.repo)
    before, owners = snapshot(), []
    monkeypatch.setattr(store_switch, "switching_owner", lambda door, **kw: lambda _intent: owners.append(door) or (False, "x"))

    status, body = scene.apply(scene.storeless)

    assert (status, body["status"], body["restarting"]) == (200, "ok", True), body
    tx, intent = update_merge.read_update_tx_strict()[1], store_switch.read_switch_intent(scene.data)
    assert (tx["phase"], intent["door"], intent["attempt_id"]) == ("pending_boot_smoke", "update_replace", tx["attempt_id"])
    if refused_at == "next_boot":  # this generation stopped before its restart exit ran the seam
        monkeypatch.setattr(store_switch, "_preflight", lambda *_a: "synthetic: less free space than the export needs")
    else:  # server._check_restart's census with one worker exit unconfirmed
        census = {"worker_exits": {"unconfirmed": ["worker:42"]}, "live_children": [],
                  "owned_stop": {"state": "completed", "unconfirmed": []}}
        unwritten, real_progress = refused_at == "restart_exit_progress_unwritten", store_switch._progress
        monkeypatch.setattr(store_switch, "_progress", lambda root, phase, **facts: (_ for _ in ()).throw(
            OSError("synthetic: progress not written")) if unwritten and phase == "refused" else real_progress(root, phase, **facts))
        status = store_switch.switch_at_restart(scene.data, scene.repo, census, restart_drained=True)["status"]
        assert status == ("error" if unwritten else "refused"), status
        monkeypatch.setattr(store_switch, "_progress", real_progress)
        outcomes = (store_switch.read_json_dict(scene.data / store_switch.PROGRESS_REL) or {}).get("outcomes", [])
        assert [row["phase"] for row in outcomes] == ([] if unwritten else ["refused"])
        assert store_switch.refused_switch(scene.data, "update_replace", tx["attempt_id"]) == intent  # set aside, unconsumed
    rollbacks = _observe_boot_rollback(monkeypatch)
    if refused_at == "restart_exit_then_busy_cleanup":
        monkeypatch.setattr(update_merge, "clear_update_tx", lambda: None)
        result = _next_boot(scene, monkeypatch)[1]
        assert result == {"finalized": False, "reason": "bootstrap transition busy; replace marker retained"}, result
        assert update_merge.read_update_tx_strict()[1]["phase"] == "pending_boot_smoke" and not git_ops._read_update_intent()
        monkeypatch.setattr(update_merge, "clear_update_tx", real_clear_tx)

    (ok, message), result = _next_boot(scene, monkeypatch)

    if refused_at == "restart_exit_then_busy_cleanup":
        # With only the transaction left the ordinary dirty-tree gate still blocks reset.
        assert not ok and "Reset blocked (" in message, message
    else:
        assert ok, message  # a refused intent skips the whole checkout, even its branch cleanup
    assert result["abandoned"] is True and result["observed"] == {
        "outcome": "not_applied", "attempt_id": tx["attempt_id"], "commit": scene.base}, result
    assert update_merge.boot_outcome_notice(result)["text"] == "The last update was not applied."
    assert update_merge.read_update_tx_strict()[0] == "absent" and not git_ops._read_update_intent()
    assert snapshot() == before and owners == [] and rollbacks == []
    assert not _rows(scene.data, "managed_update_rolled_back")
    [row] = _rows(scene.data, "managed_update_replace_apply_abandoned")
    assert (row["head"], row["cause"], row["attempt_id"]) == (scene.base, "switch_refused", tx["attempt_id"])


@pytest.mark.parametrize("head", ["read_as_the_target", "unreadable"])
def test_a_refused_replace_off_its_confirmed_base_is_held_never_applied_or_rolled_back(replace_scene, monkeypatch, head):
    """A positively refused switch never turns into an apply or a fresh rollback. When the next boot cannot confirm
    the pinned base (HEAD reads as the target, or does not read at all), the finalizer holds the transaction: no smoke,
    no rollback, nothing written, every file as it was. Git's HEAD reads are a synthetic observer here."""
    from ouroboros import store_switch
    from ouroboros.store_import import ensure_current_store
    from supervisor import update_merge

    scene, smokes, real_capture = replace_scene, [], git_ops.git_capture
    ensure_current_store(scene.data)
    snapshot = _local_work(scene.repo)
    before = snapshot()
    assert scene.apply(scene.storeless)[0] == 200
    tx = update_merge.read_update_tx_strict()[1]
    assert store_switch.run_switch_seam(scene.data, repo_dir=scene.repo, blockers=["worker:42"])["status"] == "refused"
    rollbacks = _observe_boot_rollback(monkeypatch)
    monkeypatch.setattr(update_merge, "update_restart_smoke", lambda: smokes.append("pre_restart") or {"ok": True})
    monkeypatch.setattr(update_merge, "external_host_restart_smoke", lambda: smokes.append("native") or {"ok": True})
    seen_head = (0, scene.storeless, "") if head == "read_as_the_target" else (128, "", "fatal: synthetic unreadable HEAD")
    monkeypatch.setattr(git_ops, "git_capture", lambda cmd, *a, **kw: seen_head if cmd[:2] == ["git", "rev-parse"] and (
        cmd[-1] == "HEAD" and "--abbrev-ref" not in cmd) else real_capture(cmd, *a, **kw))

    result = update_merge.finalize_managed_update_on_boot(supervisor_ready=True)

    assert result == {"reason": "could not confirm the replacement's original checkout"}, result
    assert rollbacks == [] and smokes == [] and snapshot() == before
    assert update_merge.read_update_tx_strict() == ("valid", tx) and git_ops._read_update_intent()["target_sha"] == scene.storeless
    assert not _rows(scene.data, "managed_update_finalized") and not _rows(scene.data, "managed_update_replace_apply_abandoned")


@pytest.mark.parametrize("earlier", ["competing_door", "replace_attempt"])
def test_a_reached_switch_owner_keeps_the_rollback_beside_an_earlier_refusal_of_the_same_target(
        replace_scene, monkeypatch, earlier):
    """The other side of the line. A switch to the same store-less target was refused earlier: another door's intent,
    or an earlier attempt of this Replace (abandoned at its own next start). This attempt then recorded its own switch,
    whose owner the seam did call. That refusal is not this attempt's, and a reached owner may have changed the tree, so
    the next start still selects the rollback (observed here, never run) over the dirty tree."""
    from ouroboros import store_switch
    from ouroboros.store_import import ensure_current_store
    from supervisor import update_merge

    scene, reached, earlier_attempts = replace_scene, [], []
    ensure_current_store(scene.data)
    snapshot = _local_work(scene.repo)
    before = snapshot()
    if earlier == "competing_door":
        store_switch.record_switch_intent(scene.data, target_sha=scene.storeless, target_ref="official",
                                          reason="owner rollback", door="ui_rollback")
    else:
        assert scene.apply(scene.storeless)[0] == 200
        earlier_attempts.append(update_merge.read_update_tx_strict()[1]["attempt_id"])
    assert store_switch.run_switch_seam(scene.data, repo_dir=scene.repo, blockers=["worker:42"])["status"] == "refused"
    if earlier_attempts:
        assert update_merge.finalize_managed_update_on_boot(supervisor_ready=True)["abandoned"] is True
    assert scene.apply(scene.storeless)[0] == 200
    attempt = update_merge.read_update_tx_strict()[1]["attempt_id"]
    outcome = store_switch.run_switch_seam(scene.data, repo_dir=scene.repo, owner=lambda intent: reached.append(
        intent["attempt_id"]) or (False, "synthetic: reached"))
    assert outcome["status"] == "switch_failed" and reached == [attempt] and attempt not in earlier_attempts, outcome
    rollbacks = _observe_boot_rollback(monkeypatch)

    (ok, message), result = _next_boot(scene, monkeypatch)

    assert ok, message  # the finalizer alone decides about rollback after the switching owner ran
    assert rollbacks == ["post_boot_smoke_failed"] and not result.get("abandoned"), result
    assert snapshot() == before
    assert [row["attempt_id"] for row in _rows(scene.data, "managed_update_replace_apply_abandoned")] == earlier_attempts


@pytest.mark.parametrize("reason", ["rollback_restart_pending", "replace_abandon_tx_cleanup_failed"])
def test_other_clear_only_markers_still_unlink_only_the_transaction(tmp_path, monkeypatch, reason):
    from supervisor import update_merge

    monkeypatch.setattr(git_ops, "REPO_DIR", _repo(tmp_path))
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    (tmp_path / "data" / "logs").mkdir(parents=True)
    intents = []
    monkeypatch.setattr(git_ops, "_clear_update_intent", lambda: intents.append(1) or True)
    update_merge.write_update_tx({"phase": update_merge.MARKER_CLEANUP_RETRY_PHASE, "pre_update_sha": "b" * 40,
                                  "gate_blocked_reason": reason, "attempt_id": "a1"})

    assert update_merge.finalize_managed_update_on_boot(supervisor_ready=True)["finalized"] is True
    assert update_merge.read_update_tx_strict()[0] == "absent" and intents == []


@pytest.mark.parametrize(("operation", "held"), [("cherry-pick", False), ("revert", True)])
def test_a_clean_index_with_an_unfinished_operation_is_not_a_finished_rollback(
        replace_scene, update_lanes, held, operation):
    """An empty operation leaves a clean index but a real Git continuation; reset must not be skipped."""
    from supervisor import update_merge

    scene = replace_scene
    if operation == "revert":
        to_reverse = _commit(scene.repo, "second", {"seed.txt": "second\n"})
        _commit(scene.repo, "third", {"seed.txt": "third\n"})
    else:
        _git(scene.repo, "commit", "--allow-empty", "-qm", "empty")
        to_reverse = "HEAD"
    scene.base = _git(scene.repo, "rev-parse", "HEAD")
    result = subprocess.run(["git", "-C", str(scene.repo), operation, to_reverse], capture_output=True)
    assert result.returncode == 1
    if operation == "revert":
        _git(scene.repo, "checkout", "HEAD", "--", "seed.txt")  # resolved to the current tree, not committed
    marker = scene.repo / ".git" / ("CHERRY_PICK_HEAD" if operation == "cherry-pick" else "REVERT_HEAD")
    assert marker.exists() and _git(scene.repo, "status", "--porcelain") == ""
    lock = _orphan_lock(scene.repo) if held else None
    update_merge.write_update_tx({"phase": "gate_blocked", "pre_update_sha": scene.base,
                                  "pre_update_branch": "ouroboros", "target_sha": scene.target})
    ok, message = update_merge.rollback_managed_update(reason="unfinished-operation")
    if held:
        assert not ok, message
        assert marker.exists() and lock.exists()
        assert not _rows(scene.data, "managed_update_rolled_back")
    else:
        assert ok, message
        assert not marker.exists()
        [row] = _rows(scene.data, "managed_update_rolled_back")
        assert not row.get("checkout_already_restored")


@pytest.mark.parametrize("operation", ["cherry-pick", "rebase"])
def test_a_stopped_sequence_or_rebase_denies_only_the_skip_not_the_restored_target(replace_scene, operation):
    """Reset ends an empty cherry-pick or revert but leaves a stopped multi-commit sequence or a
    rebase in place; such a marker forces Git's restore, and the target check after it does not
    require the marker gone (each boot would otherwise fail the same unnamed verification)."""
    from supervisor import update_merge

    scene = replace_scene
    _git(scene.repo, "checkout", "-q", "-b", "side", scene.base)
    _commit(scene.repo, "side one", {"seed.txt": "side\n"})
    picks = [_git(scene.repo, "rev-parse", "HEAD"), _commit(scene.repo, "side two", {"side.txt": "two\n"})]
    _git(scene.repo, "checkout", "-q", "ouroboros")
    pre = _commit(scene.repo, "ours", {"seed.txt": "ours\n"})
    args = ["cherry-pick", *picks] if operation == "cherry-pick" else ["rebase", "side"]
    assert subprocess.run(["git", "-C", str(scene.repo), *args], capture_output=True).returncode != 0
    marker = scene.repo / ".git" / ("sequencer" if operation == "cherry-pick" else "rebase-merge")
    assert marker.is_dir()
    update_merge.write_update_tx({"phase": "gate_blocked", "pre_update_sha": pre,
                                  "pre_update_branch": "ouroboros", "target_sha": scene.target})

    ok, message = update_merge.rollback_managed_update(reason="stopped-operation")

    assert ok, message
    assert _git(scene.repo, "rev-parse", "HEAD") == pre and _git(scene.repo, "status", "--porcelain") == ""
    assert _git(scene.repo, "rev-parse", "--abbrev-ref", "HEAD") == "ouroboros"
    assert marker.is_dir()  # Git's reset left it, as it always did
    [row] = _rows(scene.data, "managed_update_rolled_back")
    assert not row.get("checkout_already_restored")


# --------------------------------------------------------------------------- #
# Restore (the UI button; the agent's vcs_rollback) runs one reset after its keep
# branch and rescue. Git refusing that reset at the held index lock means the reset
# changed nothing: no restart, and the aborted-update readmission decides, under its
# own guards, whether writers return. Every other failure may have moved the tree
# and stays fenced for a restart.
# --------------------------------------------------------------------------- #
@pytest.fixture
def restore_door(tmp_path, monkeypatch):
    """``rollback_through_door`` over real Git, the real repo-mutation lock and the real writer
    gate; draining, killing and pool start are recorded, and saved-work handoff succeeds."""
    from ouroboros import process_custody
    from ouroboros.gateway import control
    from ouroboros.tools import services
    from supervisor import restart_retention, workers

    repo = _init_repo(tmp_path)
    storeless = _commit(repo, "before the store", {"BIBLE.md": "constitution\n", "seed.txt": "storeless\n",
                                                   "ouroboros/usage_store.py": "# usage\n"})
    old = _commit(repo, "the store arrives", {"ouroboros/store.py": "# store\n", "ouroboros/dialogue_store.py": DIALOGUE_STORE,
                                              "seed.txt": "old\n"})
    head = _commit(repo, "owner work", {"seed.txt": "new\n", "new.txt": "new\n"})
    data = tmp_path / "data"
    (data / "logs").mkdir(parents=True)
    for name, value in {"REPO_DIR": repo, "DRIVE_ROOT": data, "BRANCH_DEV": "ouroboros"}.items():
        monkeypatch.setattr(git_ops, name, value)
    monkeypatch.setattr(git_ops, "update_state", lambda mutate, **_kw: mutate({}))
    for name, value in {"DRIVE_ROOT": data, "_repo_writer_gate_reason": "", "RUNNING": {}, "WORKERS": {},
                        "PENDING": []}.items():
        monkeypatch.setattr(workers, name, value)
    monkeypatch.setattr(workers, "BOOT_POOL_STARTED", True)  # this serving boot already started its pool
    events = {"pool": [], "restarts": [], "gate_at_reset": []}
    monkeypatch.setattr(workers, "drain_repo_writers", lambda: [])
    monkeypatch.setattr(workers, "kill_workers_for_update", lambda **_kw: [])
    monkeypatch.setattr(services, "kill_all_services", lambda *_a, **_kw: [])
    monkeypatch.setattr(process_custody, "quiesce_custodied_services", lambda *_a: (True, []))
    monkeypatch.setattr(restart_retention, "_update_returns", {})  # the stop's captured cohort, this test's only
    monkeypatch.setattr(restart_retention, "recover_aborted_update", lambda *_a: True)
    monkeypatch.setattr(workers, "ensure_worker_pool_started", lambda **kw: events["pool"].append(kw) or True)
    real_capture = git_ops.git_capture

    def observed(cmd, **kwargs):
        if cmd[:3] == ["git", "reset", "--hard"]:
            events["gate_at_reset"].append(workers.repo_writer_admission_closed())
        return real_capture(cmd, **kwargs)

    monkeypatch.setattr(git_ops, "git_capture", observed)

    def restore(target, door="ui_rollback"):
        return control.rollback_through_door(
            target, door=door, request_restart=lambda: events["restarts"].append(target) or True)

    return SimpleNamespace(repo=repo, data=data, storeless=storeless, old=old, head=head, events=events,
                           restore=restore)


@pytest.mark.parametrize(("holder", "door"), [("crashed", "ui_rollback"), ("live", "vcs_rollback")])
def test_a_restore_git_refused_at_the_index_lock_returns_writers_without_a_restart(restore_door, holder, door, monkeypatch):
    from supervisor import worker_chat_lane, workers

    scene = restore_door
    with _lock_after_check(monkeypatch, scene.repo, holder) as late:
        status, body = scene.restore(scene.old, door)
        writer, lock, inode = late.writer, late.lock, late.inode

        assert (status, body.get("reason")) == (409, "restore_not_applied") and "restart_required" not in body, body
        assert "index.lock" in body["error"] and "File exists" in body["error"]
        assert scene.events["gate_at_reset"] == ["managed_update:manual_rollback"]  # writers were stopped...
        assert workers.repo_writer_admission_closed() == ""  # ...and are admitted again,
        assert worker_chat_lane.owner_conversation_admitted(42)  # the owner's Main turn too
        assert scene.events["pool"] == [{"allow_disabled_restart": True}] and scene.events["restarts"] == []
        assert _git(scene.repo, "rev-parse", "HEAD") == scene.head
        assert (scene.repo / "seed.txt").read_text(encoding="utf-8") == "new\n"
        assert lock.stat().st_ino == inode  # nobody removed or replaced the lock
        assert writer is None or writer.finish() == 0, writer.stderr
    assert holder == "crashed" or "first.txt" in _git(scene.repo, "ls-files").split()  # the live write landed
    [row] = _rows(scene.data, "checkout_step_failed")
    assert row["reason"] == {"ui_rollback": "ui_rollback", "vcs_rollback": "agent_rollback_tool"}[door]
    assert row["cmd"] == f"git reset --hard {scene.old}" and row["returncode"] == 128 and "index.lock" in row["stderr"]
    assert _git(scene.repo, "rev-parse", row["keep_branch"]) == scene.head  # made before the reset, retained
    assert os.path.isdir(row["rescue_path"])
    assert not _rows(scene.data, "manual_rollback")


@pytest.mark.parametrize("guard", ["update_transaction", "saved_work_handoff"])
def test_a_refused_restore_readmits_writers_only_through_the_aborted_update_guards(restore_door, monkeypatch, guard):
    """The same exact index-lock refusal of the reset, but a readmission guard holds: a durable update
    transaction (the door's entry refuses one, so here it appears while the restore runs) or a stopped
    work handoff that cannot be confirmed. The gate stays shut and no pool starts; the answer still
    describes only the reset, and the transaction stays for its owner."""
    from supervisor import restart_retention, update_merge, workers

    scene = restore_door
    handoffs = []
    monkeypatch.setattr(restart_retention, "recover_aborted_update",
                        lambda *args: handoffs.append(args) or guard != "saved_work_handoff")
    if guard == "update_transaction":
        observed = git_ops.git_capture

        def transaction_appears(cmd, **kwargs):
            if cmd[:3] == ["git", "reset", "--hard"] and not update_merge.active_update_tx():
                update_merge.write_update_tx({"phase": update_merge.GATE_BLOCKED_PHASE, "pre_update_sha": scene.head,
                                              "pre_update_branch": "ouroboros"})
            return observed(cmd, **kwargs)

        monkeypatch.setattr(git_ops, "git_capture", transaction_appears)

    with _lock_after_check(monkeypatch, scene.repo) as late:
        status, body = scene.restore(scene.old)
        lock = late.lock

    assert (status, sorted(body), body["reason"]) == (409, ["error", "reason"], "restore_not_applied"), body
    assert body["error"].startswith("the restore was not applied: Git refused its reset: ")
    assert "index.lock" in body["error"] and scene.events["gate_at_reset"] == ["managed_update:manual_rollback"]
    assert workers.repo_writer_admission_closed() == "managed_update:manual_rollback"  # not reopened
    assert scene.events["pool"] == [] and scene.events["restarts"] == []
    assert _git(scene.repo, "rev-parse", "HEAD") == scene.head and lock.read_bytes() == b"left by a crashed process\n"
    [row] = _rows(scene.data, "checkout_step_failed")
    assert row["cmd"] == f"git reset --hard {scene.old}" and row["returncode"] == 128
    if guard == "update_transaction":
        assert handoffs == []  # the transaction guard holds first
        assert update_merge.read_update_tx_strict()[1]["phase"] == update_merge.GATE_BLOCKED_PHASE  # kept
    else:
        assert [args[0] for args in handoffs] == [scene.data]  # asked once; its refusal kept the gate shut
        assert update_merge.read_update_tx_strict()[0] == "absent"


def test_without_a_lock_the_restore_lands_and_requests_its_restart(restore_door):
    from supervisor import workers

    scene = restore_door
    status, body = scene.restore(scene.old)

    assert (status, body["status"], body["restarting"], body["switch_deferred"]) == (200, "ok", True, False), body
    assert _git(scene.repo, "rev-parse", "HEAD") == scene.old and scene.events["restarts"] == [scene.old]
    assert workers.repo_writer_admission_closed() == "managed_update:manual_rollback"  # the restart follows
    assert scene.events["pool"] == [] and not _rows(scene.data, "checkout_step_failed")
    [row] = _rows(scene.data, "manual_rollback")
    assert row["new_sha"] == scene.old


def test_a_reset_refused_after_it_moved_the_tree_stays_fenced_for_a_restart(restore_door):
    """A held branch-ref lock: Git takes the index lock, rewrites the tree and index, then fails
    to move HEAD. Its message names a lock and HEAD is unchanged, yet the tree moved: no
    readmission, the restart stays required."""
    from supervisor import workers

    scene = restore_door
    (scene.repo / ".git" / "refs" / "heads" / "ouroboros.lock").write_bytes(b"")
    status, body = scene.restore(scene.old)

    assert (status, body["restart_required"]) == (500, True), body
    assert body["error"].startswith("git reset failed: ") and "ouroboros.lock': File exists" in body["error"]
    assert _git(scene.repo, "rev-parse", "HEAD") == scene.head  # HEAD did not move...
    assert (scene.repo / "seed.txt").read_text(encoding="utf-8") == "old\n"  # ...but the tree did
    assert not (scene.repo / "new.txt").exists()
    assert workers.repo_writer_admission_closed() == "managed_update:manual_rollback"
    assert scene.events["pool"] == [] and scene.events["restarts"] == []
    assert not _rows(scene.data, "checkout_step_failed") and not _rows(scene.data, "manual_rollback")


def test_a_deferred_restore_refused_at_the_restart_exit_is_a_recorded_failed_switch(restore_door):
    """The store-less target's seam calls the same Restore owner at the restart exit; Git's typed
    refusal becomes the seam's failed switch in Git's words, never an exception after retirement."""
    from ouroboros import store_switch
    from ouroboros.store_import import ensure_current_store

    scene = restore_door
    ensure_current_store(scene.data)
    status, body = scene.restore(scene.storeless)
    assert (status, body["switch_deferred"]) == (200, True), body
    lock = _orphan_lock(scene.repo)

    outcome = store_switch.run_switch_seam(scene.data, repo_dir=scene.repo)

    assert outcome["status"] == "switch_failed" and "index.lock" in outcome["message"]
    assert "no checkout step had changed the working tree" in outcome["message"].splitlines()[0]
    receipt = json.loads((scene.data / store_switch.RECEIPT_REL).read_text(encoding="utf-8"))
    assert receipt["switched"]["ok"] is False and receipt["switched"]["head"] == scene.head
    assert lock.exists() and _git(scene.repo, "rev-parse", "HEAD") == scene.head


def test_restore_does_not_label_a_repaired_retry_as_an_unchanged_refusal(restore_door, monkeypatch):
    """A corrupt index appears after rescue; a different writer takes the lock after
    a successful rebuild. The final lock error alone cannot certify the whole reset.
    Restore must use one physical attempt, leaving ordinary capture repair unchanged.
    """
    from supervisor import workers

    scene = restore_door
    real_runner = git_ops._run_git_process_bounded  # where Restore's reset and an index rebuild start
    hard_attempts = []
    repairs = []

    def concurrent_index_changes(cmd, **kwargs):
        if cmd[:3] == ["git", "reset", "--hard"]:
            hard_attempts.append(list(cmd))
            if len(hard_attempts) == 1:
                (scene.repo / ".git" / "index").write_bytes(b"broken")
        result = real_runner(cmd, **kwargs)
        if cmd[:3] == ["git", "reset", "--mixed"] and result[0] == 0:
            repairs.append(list(cmd))
            _orphan_lock(scene.repo)
        return result

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", concurrent_index_changes)
    status, body = scene.restore(scene.old)

    assert status == 500 and body["restart_required"], body
    assert "index file smaller than expected" in body["error"]
    assert len(hard_attempts) == 1 and not repairs
    assert (scene.repo / ".git" / "index").read_bytes() == b"broken"
    assert not _rows(scene.data, "checkout_step_failed")
    assert workers.repo_writer_admission_closed() == "managed_update:manual_rollback"
    assert scene.events["pool"] == [] and scene.events["restarts"] == []
