"""Quiescent candidate scratch is classified once, with addressed deletion rechecks; one pass's verdicts read the
kept-output debts once, and each removal reads them fresh."""
import json
import sys
from pathlib import Path

import pytest

from ouroboros import body_candidate as body, subagent_worktrees as wt, test_environment as environment
from ouroboros.task_results import write_task_result
from ouroboros.tools import kept_service_outputs as kept
from tests._shared import retire_synthetic_retention
from tests.body_candidate_support import git, isolate, make_ctx, make_serving


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    serving, data = make_serving(tmp_path), isolate(monkeypatch, tmp_path)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    ctx = make_ctx(serving, data, "scratch-owner")
    body.prepare(ctx)
    env = body.process_environment(ctx, ctx.repo_dir)
    write_task_result(data, ctx.task_id, "completed")
    return ctx, data, Path(env["HOME"]).parent


def count_walks(monkeypatch):
    walked, walk = [], environment.os.walk

    def counted(root, **kwargs):
        if sys._getframe(1).f_globals.get("__name__") != "shutil":  # 3.12+ rmtree walks on Windows
            walked.append(Path(root))
        return walk(root, **kwargs)

    monkeypatch.setattr(environment.os, "walk", counted)
    return walked


def large_tree(root):
    for number in range(200):
        leaf = root / "tmp" / f"branch-{number}" / "cache" / "objects"
        leaf.mkdir(parents=True)
        (leaf / "input").write_bytes(b"disposable")
    return leaf


@pytest.mark.parametrize("stop_at", ["proof", "record", "partial_delete"])
def test_body_retiring_fences_only_a_removal_that_can_have_changed_files(candidate, monkeypatch, stop_at):
    from ouroboros.storage_free import _Stopped
    from ouroboros.work_domain_commands import CommandOwner, own_commands

    ctx, data, _ = candidate
    row = body.find(ctx.task_id, data)
    path = Path(row["path"])
    scratch = path / "partial-fixture.txt"
    scratch.write_text("sole contents", encoding="utf-8")
    stopped, put = [], wt._put_record

    def checkpoint():
        if stopped:
            raise _Stopped()

    def proof(_match, branch):
        if stop_at == "proof":
            stopped.append(True)
        return branch

    def put_record(value, *args, **kwargs):
        put(value, *args, **kwargs)
        if stop_at == "record" and value.get("retiring"):
            stopped.append(True)

    def remove(target, **_options):
        assert stop_at == "partial_delete" and target == path
        scratch.unlink()
        raise _Stopped()

    def no_command(*_args, **_kwargs):
        pytest.fail("this retirement stops before any Git command")

    monkeypatch.setattr(wt, "_put_record", put_record)
    monkeypatch.setattr(wt.work_domain, "remove_tree", remove)
    with own_commands(CommandOwner(checkpoint, lambda: bool(stopped), no_command, no_command)), pytest.raises(_Stopped):
        wt._retire_worktree(row, path.parent, data, "", holds=proof)
    assert path.is_dir() and scratch.is_file() is (stop_at != "partial_delete")
    assert bool(wt._record_at(path, data).get("retiring")) is (stop_at == "partial_delete")
    assert (body.find(ctx.task_id, data) is None) is (stop_at == "partial_delete")


def test_a_stopped_body_proof_does_not_record_capture_incomplete(candidate, monkeypatch):
    from ouroboros.storage_free import _Stopped
    from ouroboros.work_domain_commands import CommandOwner, own_commands

    ctx, data, _ = candidate
    stopped, events = [], []
    row = body.find(ctx.task_id, data)

    def read(_row):
        stopped.append(True)
        return {"readable": False, "error": "final Git result raced Stop"}

    def checkpoint():
        if stopped:
            raise _Stopped()

    monkeypatch.setattr(body, "unique_work", read)
    monkeypatch.setattr(body, "_event", lambda *_args, **kwargs: events.append(kwargs))
    monkeypatch.setattr(body, "live_lineage_processes", lambda *_args: [])
    monkeypatch.setattr(body, "_retained_scratch", lambda *_args, **_kwargs: False)
    with own_commands(CommandOwner(checkpoint, lambda: bool(stopped), None, None)), pytest.raises(_Stopped):
        body.retention_verdict(row, expired=True, data_dir=data)
    assert not events and Path(row["path"]).is_dir()


@pytest.mark.parametrize("unconfirmed", [False, True], ids=["settled", "unconfirmed"])
def test_candidate_preserve_interleaves_with_a_stopped_second_writer(candidate, tmp_path, monkeypatch, unconfirmed):
    """A passed diff-files; B has rebuilt its index from the staged version but stops before refreshing it."""
    import subprocess
    import tempfile

    from ouroboros import work_domain
    from ouroboros.storage_free import _Stopped
    from ouroboros.work_domain_commands import CommandOwner, own_commands

    ctx, data, _ = candidate
    row = body.find(ctx.task_id, data)
    path, rel = Path(row["path"]), "ouroboros/mod_a.py"
    (path / rel).write_bytes(b"staged bytes\n")
    git(path, "add", rel)
    (path / rel).write_bytes(b"worktree bytes\n")
    work = body.unique_work(row)
    indexes, nested, stopped = {}, False, False
    git_env, private_dir = wt._git_env, work_domain.private_dir
    monkeypatch.setattr(body, "live_lineage_processes", lambda *_args: [])

    def allocate(beside, prefix, **options):
        if prefix == "obo-candidate-index-":
            return Path(tempfile.mkdtemp(dir=tmp_path, prefix=prefix))
        return private_dir(beside, prefix, **options)

    def checkpoint():
        if stopped:
            raise _Stopped(unconfirmed=unconfirmed)

    def local(args, **options):
        checkpoint()
        return subprocess.run(args, **options)

    def interleave(cwd, *args, env, **options):
        nonlocal nested, stopped
        if nested and args[:2] == ("add", "-u"):
            indexes["second"] = Path(env["GIT_INDEX_FILE"])
            assert indexes["second"].is_file()  # B already wrote its staged tree
            stopped = True
            checkpoint()
        result = git_env(cwd, *args, env=env, **options)
        if cwd == path and args == ("diff-files", "--quiet") and not indexes:
            assert result.returncode == 0
            indexes["first"] = Path(env["GIT_INDEX_FILE"])
            nested = True
            with own_commands(CommandOwner(checkpoint, lambda: stopped, local, local)), pytest.raises(_Stopped):
                body._preserve(row, work)
            nested = False
        return result

    monkeypatch.setattr(work_domain, "private_dir", allocate)
    monkeypatch.setattr(wt, "_git_env", interleave)
    assert wt.prune_orphans(retention_days=0, data_dir=data) == {"removed": 1, "kept": 0}
    assert not path.exists() and indexes["first"] != indexes["second"]
    assert not indexes["first"].parent.exists() and indexes["second"].is_file() is unconfirmed
    pin = body.PIN_PREFIX + row["candidate_id"]
    serving = Path(row["repo_dir"])
    assert git(serving, "show", f"{pin}:{rel}") == "worktree bytes"
    assert git(serving, "show", f"{pin}^:{rel}") == "staged bytes"
    assert git(serving, "for-each-ref", "--format=%(refname)", body.PIN_PREFIX) == pin


def test_stale_candidate_capture_cannot_replace_the_winners_pin(candidate, monkeypatch):
    """The old capture returns from its final commit-tree after newer work has won the record lock."""
    ctx, data, _ = candidate
    row = body.find(ctx.task_id, data)
    path, rel = Path(row["path"]), "ouroboros/mod_a.py"
    serving, pin = Path(row["repo_dir"]), body.PIN_PREFIX + row["candidate_id"]
    (path / rel).write_bytes(b"stale worktree bytes\n")
    git_env, winners = wt._git_env, []
    monkeypatch.setattr(body, "live_lineage_processes", lambda *_args: [])

    def interleave(cwd, *args, **options):
        result = git_env(cwd, *args, **options)
        if cwd == path and args[0] == "commit-tree" and not winners:
            (path / rel).write_bytes(b"new staged bytes\n")
            git(path, "add", rel)
            (path / rel).write_bytes(b"new worktree bytes\n")
            current = body.find(ctx.task_id, data)
            with monkeypatch.context() as dispatch:
                dispatch.setattr(wt, "_git_env", git_env)
                winner = body.retention_verdict(current, expired=True, data_dir=data)
                # The winner published the pin, then left the checkout in place (Stop before removal).
                with wt._record_lock(path, data, op="test-winner"):
                    assert wt._record_at(path, data) == current
                    assert body.verdict_holds(current, winner, data_dir=data)
                winners.append(git(serving, "rev-parse", pin))
        return result

    monkeypatch.setattr(wt, "_git_env", interleave)
    stale = body.retention_verdict(row, expired=True, data_dir=data)
    assert stale["reason"] == "capture_incomplete" and not stale["remove"]
    assert [git(serving, "rev-parse", pin)] == winners
    assert git(serving, "show", f"{pin}:{rel}") == "new worktree bytes"
    assert git(serving, "show", f"{pin}^:{rel}") == "new staged bytes"
    assert wt.prune_orphans(retention_days=0, data_dir=data)["removed"] == 1
    assert not path.exists() and git(serving, "show", f"{pin}:{rel}") == "new worktree bytes"


@pytest.fixture
def dirty_candidate(candidate, monkeypatch):
    ctx, data, _ = candidate
    row = body.find(ctx.task_id, data)
    path = Path(row["path"])
    rel = "ouroboros/mod_a.py"
    (path / rel).write_bytes(b"staged version\n")
    git(path, "add", rel)
    (path / rel).write_bytes(b"disk version\n")
    for name in ("loose.txt", "scratch.tmp"):
        (path / name).write_bytes(name.encode() + b" first version\n")
    monkeypatch.setattr(body, "live_lineage_processes", lambda *_args: [])
    # The removal double models only the checkout, not its disposable sibling environment.
    monkeypatch.setattr(body, "discard_scratch", lambda _row: None)
    return path, row, data, rel


@pytest.mark.parametrize("interrupted", [False, True], ids=["restart", "stop_mid_remove"])
def test_candidate_retry_preserves_first_pin_and_residual(dirty_candidate, monkeypatch, interrupted):
    import shutil

    from ouroboros import task_source_store, worktree_removal
    from ouroboros.storage_free import _Stopped

    path, row, data, rel = dirty_candidate
    repo, pin = row["repo_dir"], body.PIN_PREFIX + row["candidate_id"]

    def residual_bytes():
        return {src["path"]: task_source_store.get_source_bytes(data, row["task_id"], src["path"])
                for src in task_source_store.list_sources(data, row["task_id"], category="workspace_residual")}

    def partial(target):
        assert target == path
        for name in (rel, "loose.txt", "scratch.tmp"):
            (path / name).unlink()
        if interrupted:
            raise _Stopped()

    with monkeypatch.context() as first:
        first.setattr(wt, "_force_rmtree", partial)
        if interrupted:
            with pytest.raises(_Stopped):
                wt.prune_orphans(retention_days=0, data_dir=data)
        else:
            assert wt.prune_orphans(retention_days=0, data_dir=data) == {"removed": 0, "kept": 1}
    before = residual_bytes()
    saved = git(repo, "rev-parse", pin)
    first_row = wt._record_at(path, data)
    assert (path / ".git").is_file() and first_row["retiring"] and not body.find(row["task_id"], data)
    assert ("removal_failed" in first_row) is not interrupted
    assert b"scratch.tmp first version\n" in before.values()
    if not interrupted:
        monkeypatch.setattr(worktree_removal, "_failed_here", {})

    def remove_remainder(target):
        assert target == path
        shutil.rmtree(target)

    monkeypatch.setattr(wt, "_force_rmtree", remove_remainder)
    assert wt.prune_orphans(retention_days=0, data_dir=data) == {"removed": 1, "kept": 0}
    assert not path.exists() and wt._record_at(path, data) is None
    assert git(repo, "rev-parse", pin) == saved
    assert git(repo, "show", f"{pin}:{rel}") == "disk version"
    assert git(repo, "show", f"{pin}^:{rel}") == "staged version"
    assert git(repo, "show", f"{pin}:loose.txt") == "loose.txt first version"
    assert git(repo, "rev-parse", f"refs/heads/{row['branch']}") == git(repo, "rev-parse", f"{pin}^^")
    assert residual_bytes() == before


@pytest.fixture
def partial_free(dirty_candidate, monkeypatch):
    """Use Free itself to publish the first pin, then leave a synthetic remainder."""
    from ouroboros import worktree_removal
    from ouroboros.storage_free import FreeSpace
    from tests.test_storage_free import _preview, _run

    path, row, data, rel = dirty_candidate
    repo, pin = Path(row["repo_dir"]), body.PIN_PREFIX + row["candidate_id"]
    groups = ("working_copies",)
    owner = FreeSpace(live=lambda _task: False, offered=groups)
    preview = _preview(owner, data, repo, measure=False)
    assert preview["pool"]["count"] == 1

    def partial(target):
        assert target == path
        (path / rel).unlink()
        (path / "scratch.tmp").unlink()

    with monkeypatch.context() as attempt:
        attempt.setattr(wt, "_force_rmtree", partial)
        outcome = _run(owner, data, repo, groups=groups)
    assert path.is_dir() and not (path / rel).exists()
    assert wt._record_at(path, data)["retiring"]
    # A later process rechecks the durable proof even when the previous process's removal failed.
    monkeypatch.setattr(worktree_removal, "_failed_here", {})
    return owner, path, data, repo, pin, rel, outcome


@pytest.mark.parametrize("fresh_work", [False, True], ids=["proven", "fresh_work"])
def test_free_reports_failed_removal_then_offers_only_a_proven_remainder(partial_free, monkeypatch, fresh_work):
    from ouroboros.storage_free_view import request_sentence
    from tests.test_storage_free import _preview, _run

    owner, path, data, repo, pin, rel, outcome = partial_free
    run = outcome["run"]
    assert (outcome["state"], run["failed"], run["kept"], run["removed"]) == ("done", 1, [], 0)
    assert "some files may have been deleted; 1 failed" in request_sentence({"outcome": run})
    record = wt._record_file(path, data).read_bytes()
    saved = git(repo, "rev-parse", pin)
    if fresh_work:
        (path / "new.txt").write_bytes(b"new work since the first removal\n")
    monkeypatch.setattr(body, "unique_work", lambda *_a, **_kw: pytest.fail("a retry must not re-inventory the partial tree"))
    preview = _preview(owner, data, repo, measure=False)
    assert preview["state"] == "ready"
    assert wt._record_file(path, data).read_bytes() == record
    assert git(repo, "rev-parse", pin) == saved
    if fresh_work:
        assert preview["pool"]["count"] == 0
        [kept] = owner.items(data, preview["plan"], "excluded", 0, 10, preview["version"])["items"]
        assert (kept["path"], kept["reason"], kept["availability"]) == (str(path), "changed", "none")
        assert (path / "new.txt").read_bytes() == b"new work since the first removal\n"
    else:
        assert preview["pool"]["count"] == 1
        retry = _run(owner, data, repo, groups=("working_copies",))
        assert (retry["state"], retry["run"]["removed"], retry["run"]["failed"]) == ("done", 1, 0)
        assert not path.exists() and wt._record_at(path, data) is None
    assert git(repo, "rev-parse", pin) == saved
    assert git(repo, "show", f"{pin}:{rel}") == "disk version"
    assert git(repo, "show", f"{pin}^:{rel}") == "staged version"


@pytest.mark.parametrize("missing_exit", [None, "cli", "backend"], ids=["confirmed", "cli_unseen", "backend_unseen"])
def test_stop_owns_git_during_the_remainder_preview(partial_free, monkeypatch, missing_exit):
    import subprocess

    from ouroboros import work_domain
    from tests.test_storage_free import _preview

    owner, path, data, repo, pin, _rel, _outcome = partial_free
    record = wt._record_file(path, data).read_bytes()
    saved = git(repo, "rev-parse", pin)
    location, seen = work_domain._work_location, []

    def locate(cmd, cwd, env):
        if cmd[:2] == ["git", "ls-tree"] and cwd == str(path):
            return cwd
        return location(cmd, cwd, env)

    def read(cmd, *, stop, cwd, **_kw):
        assert cmd[:2] == ["git", "ls-tree"] and cwd == str(path) and not stop()
        operation = owner.projection(data)["operation"]
        assert owner.cancel(operation) and stop()
        seen.append(operation)
        reply = subprocess.CompletedProcess(cmd, 0, b"", b"")
        reply.cli_settled, reply.backend_settled = missing_exit != "cli", missing_exit != "backend"
        return reply

    monkeypatch.setattr(work_domain, "_work_location", locate)
    monkeypatch.setattr(work_domain, "run_in_work", read)
    view = _preview(owner, data, repo, measure=False)
    [operation] = seen
    assert view["state"] == "idle" and view["plan"] is None
    assert view["stop"] == {"operation": operation, "phase": "listing",
                            "state": "exit_unconfirmed" if missing_exit else "stopped"}
    assert path.is_dir() and wt._record_file(path, data).read_bytes() == record
    assert git(repo, "rev-parse", pin) == saved


@pytest.mark.parametrize("change", ["new_file", "ignored_file", "excluded_left", "rewrite", "staged", "branch", "new_checkout",
                                    "missing_link", "missing_pin", "legacy", "keep", "live_process"])
def test_candidate_retry_refuses_unproven_remainder(dirty_candidate, monkeypatch, change):
    from ouroboros import owner_keep, worktree_removal

    path, row, data, rel = dirty_candidate
    repo, pin = row["repo_dir"], body.PIN_PREFIX + row["candidate_id"]

    def partial(target):
        assert target == path
        (path / rel).unlink()
        if change != "excluded_left":
            (path / "scratch.tmp").unlink()

    with monkeypatch.context() as first:
        first.setattr(wt, "_force_rmtree", partial)
        assert wt.prune_orphans(retention_days=0, data_dir=data) == {"removed": 0, "kept": 1}
    saved = git(repo, "rev-parse", pin)
    monkeypatch.setattr(worktree_removal, "_failed_here", {})
    if change == "new_file":
        (path / "new.txt").write_bytes(b"new work after partial removal\n")
    elif change == "ignored_file":
        (path / "local-notes").mkdir()
        (path / "local-notes/notes.txt").write_bytes(b"new ignored work\n")
    elif change == "excluded_left":
        # No Git blob represents this path; don't overwrite the first capture or assume this survivor is safe.
        (path / "scratch.tmp").write_bytes(b"new non-ignored residual\n")
    elif change == "rewrite":
        (path / "ouroboros/mod_b.py").write_bytes(b"new bytes at a previously clean path\n")
    elif change == "staged":
        git(path, "add", "-u", "--", rel)  # new staged state, no new file on disk
    elif change == "branch":
        git(repo, "update-ref", f"refs/heads/{row['branch']}", saved)
    elif change == "new_checkout":
        old = path.with_suffix(".before-replacement")
        path.rename(old)
        path.mkdir()
        (old / ".git").rename(path / ".git")  # even the original live, matching Git link isn't enough
    elif change == "missing_link":
        (path / ".git").unlink()
    elif change == "missing_pin":
        git(repo, "update-ref", "-d", pin, saved)
    elif change == "legacy":
        prior = wt._record_at(path, data)
        prior.pop("retirement", None)
        wt._put_record(prior, data)
    elif change == "keep":
        owner_keep.set_owner_keep(data, row["task_id"], keep=True, source={"basis": "test"})
    else:
        monkeypatch.setattr(body, "live_lineage_processes", lambda *_args: [-1])

    def unexpected(target):
        pytest.fail(f"an unproven remainder reached removal: {target}")

    monkeypatch.setattr(wt, "_force_rmtree", unexpected)
    assert wt.prune_orphans(retention_days=0, data_dir=data) == {"removed": 0, "kept": 1}
    assert path.is_dir() and wt._record_at(path, data)["retiring"]
    assert git(repo, "rev-parse", "--verify", "--quiet", pin, check=False) == ("" if change == "missing_pin" else saved)


def test_candidate_stop_before_deletion_can_capture_new_work(dirty_candidate, monkeypatch):
    import subprocess

    from ouroboros.storage_free import _Stopped
    from ouroboros.work_domain_commands import CommandOwner, own_commands

    path, row, data, rel = dirty_candidate
    repo, pin = row["repo_dir"], body.PIN_PREFIX + row["candidate_id"]
    stopped, put = [], wt._put_record

    def mark(value, *args, **kwargs):
        put(value, *args, **kwargs)
        if value.get("retiring"):
            stopped.append(True)

    def checkpoint():
        if stopped:
            raise _Stopped()

    def git_only(argv, **kwargs):
        assert argv[0] == "git"
        return subprocess.run(argv, **kwargs)

    def unexpected(target):
        pytest.fail(f"Stop did not precede removal of {target}")

    with monkeypatch.context() as stopped_attempt:
        stopped_attempt.setattr(wt, "_put_record", mark)
        stopped_attempt.setattr(wt, "_force_rmtree", unexpected)
        with own_commands(CommandOwner(checkpoint, lambda: bool(stopped), git_only, git_only)), pytest.raises(_Stopped):
            wt.prune_orphans(retention_days=0, data_dir=data)
    saved = git(repo, "rev-parse", pin)
    resumed = body.find(row["task_id"], data)
    assert resumed and "retirement" not in resumed and (path / rel).read_bytes() == b"disk version\n"
    (path / rel).write_bytes(b"new work before any deletion\n")
    assert wt.prune_orphans(retention_days=0, data_dir=data) == {"removed": 1, "kept": 0}
    assert git(repo, "rev-parse", pin) != saved
    assert git(repo, "show", f"{pin}:{rel}") == "new work before any deletion"
    assert git(repo, "show", f"{pin}^:{rel}") == "staged version"


def test_repeated_large_empty_tree_walks_once_then_deletes(candidate, monkeypatch):
    ctx, data, root = candidate
    large_tree(root)
    walks = count_walks(monkeypatch)
    with monkeypatch.context() as hold:
        # Failed unique-work capture keeps the checkout for repeated custody passes.
        hold.setattr(body, "unique_work", lambda row: {"readable": False, "error": "capture unavailable"})
        for _ in range(3):
            assert wt.prune_orphans(retention_days=0) == {"removed": 0, "kept": 1}
    observed = body.find(ctx.task_id, data)["scratch_retention"]["observation"]
    assert observed["retained"] is False and observed["marker"] == ""
    assert walks == [root]
    assert wt.prune_orphans(retention_days=0) == {"removed": 1, "kept": 0}
    assert walks == [root] and not root.exists() and not ctx.repo_dir.exists()


def test_nested_marker_reuses_walk_and_redecides_changed_or_vanished_path(candidate, monkeypatch):
    ctx, data, root = candidate
    first = large_tree(root) / environment.RETENTION_MARKER
    second = root / "tmp" / "branch-0" / environment.RETENTION_MARKER
    first.write_text("synthetic retention\n", encoding="utf-8")
    walks = count_walks(monkeypatch)
    try:
        for _ in range(3):
            assert wt.prune_orphans(retention_days=0) == {"removed": 0, "kept": 1}
        assert walks == [root]
        assert body.find(ctx.task_id, data)["scratch_retention"]["observation"]["marker"] == str(first.relative_to(root))
        first.write_text("changed synthetic retention\n", encoding="utf-8")
        assert wt.prune_orphans(retention_days=0)["removed"] == 0
        assert walks == [root, root]
        second.write_text("another synthetic retention\n", encoding="utf-8")
        first.unlink()
        assert wt.prune_orphans(retention_days=0)["removed"] == 0
        assert body.find(ctx.task_id, data)["scratch_retention"]["observation"]["marker"] == str(second.relative_to(root))
        assert walks == [root] * 3
        second.unlink()
        assert wt.prune_orphans(retention_days=0) == {"removed": 1, "kept": 0}
        assert walks == [root] * 4 and not root.exists()
    finally:
        first.unlink(missing_ok=True)
        second.unlink(missing_ok=True)


@pytest.mark.parametrize("reason", ["owner_not_terminal", "owner_processes_live"])
def test_owner_checks_precede_any_scratch_walk(candidate, monkeypatch, reason):
    ctx, data, root = candidate
    walks = count_walks(monkeypatch)
    monkeypatch.setattr(body, "_recorded_terminal", lambda *args: reason != "owner_not_terminal")
    monkeypatch.setattr(body, "live_lineage_processes", lambda *args: [-1])
    verdict = body.retention_verdict(body.find(ctx.task_id, data), expired=True, data_dir=data)
    assert not verdict["remove"] and verdict["reason"] == reason
    assert not walks and root.exists()


@pytest.mark.parametrize("contents", ["empty", "populated", "late"])
def test_a_pinned_body_copy_with_gitlink_contents_is_kept_and_the_preview_names_it(tmp_path, monkeypatch, contents):
    from ouroboros.storage_free import FreeSpace
    from tests._storage_free_shared import _join

    repo, data = make_serving(tmp_path), isolate(monkeypatch, tmp_path)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    git(repo, "update-index", "--add", "--cacheinfo", f"160000,{git(repo, 'rev-parse', 'HEAD')},vendor")
    git(repo, "commit", "-q", "-m", "body base with gitlink")
    ctx = make_ctx(repo, data, "gitlink-owner")
    body.prepare(ctx)
    write_task_result(data, ctx.task_id, "completed")
    worktree = Path(ctx.repo_dir)
    gitlink = worktree / "vendor"
    gitlink.mkdir(exist_ok=True)
    sentinel = gitlink / "only-copy.txt"
    if contents == "populated":
        sentinel.write_text("not in outer Git\n", encoding="utf-8")
    assert git(worktree, "status", "--porcelain", "--ignore-submodules=all") == ""
    owner = FreeSpace(live=lambda _task: False, offered=("working_copies",))
    assert owner.preview(data, repo)
    _join(owner)
    ready = owner.projection(data)
    plan = ready["plan"]
    assert plan and ready["state"] == "ready"

    def entries(view):
        return owner.items(data, plan, view, 0, 100, None)["items"]

    if contents == "populated":
        [row] = entries("excluded")
        assert (row["cause"], row["cause_path"], row["availability"]) == ("populated_gitlink", "vendor", "none")
        assert not entries("pool") and not entries("manual")
        verdict = body.retention_verdict(body.find(ctx.task_id, data), expired=True, data_dir=data)
        assert not verdict["remove"] and verdict["reason"] == "populated_gitlink"
        assert not owner.start(data, repo, plan, None, [row["id"]])["started"]
    else:
        [row] = entries("pool")
        if contents == "late":
            judge = body.retention_verdict

            def judge_then_write(*args, **kwargs):
                verdict = judge(*args, **kwargs)
                assert verdict["remove"]
                sentinel.write_text("written after the removing verdict\n", encoding="utf-8")
                return verdict

            monkeypatch.setattr(body, "retention_verdict", judge_then_write)
        assert owner.start(data, repo, plan, None, [row["id"]])["started"]
        _join(owner)
    assert worktree.exists() == (contents != "empty")
    if contents != "empty":
        assert sentinel.read_text(encoding="utf-8").strip()


def test_a_body_copy_whose_work_the_preview_cannot_read_is_named_and_kept(tmp_path, monkeypatch):
    """#4854, unknown is not empty: a finished body copy whose own work cannot be read is never offered. The preview
    names it as the retirer keeps it (``capture_incomplete``), and an exact selection of it starts nothing."""
    from ouroboros.storage_free import FreeSpace
    from tests._storage_free_shared import _join

    repo, data = make_serving(tmp_path), isolate(monkeypatch, tmp_path)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    ctx = make_ctx(repo, data, "unread-owner")
    body.prepare(ctx)
    write_task_result(data, ctx.task_id, "completed")
    sentinel = Path(ctx.repo_dir) / "only-copy.txt"
    sentinel.write_text("not in any Git\n", encoding="utf-8")
    monkeypatch.setattr(body, "unique_work", lambda row, **_kwargs: {"readable": False, "error": "OSError: unavailable"})
    owner = FreeSpace(live=lambda _task: False, offered=("working_copies",))
    assert owner.preview(data, repo)
    _join(owner)
    plan = owner.projection(data)["plan"]
    [row] = owner.items(data, plan, "excluded", 0, 100, None)["items"]
    assert (row["reason"], row["cause"], row["availability"]) == ("capture_unproven", "capture_incomplete", "none")
    assert not owner.items(data, plan, "pool", 0, 100, None)["items"]
    assert not owner.start(data, repo, plan, None, [row["id"]])["started"]
    verdict = body.retention_verdict(body.find(ctx.task_id, data), expired=True, data_dir=data)
    assert not verdict["remove"] and verdict["reason"] == "capture_incomplete", "the preview says what the retirer does"
    assert sentinel.read_text(encoding="utf-8").strip()


def test_direct_marker_is_addressed_without_walking(candidate, monkeypatch):
    ctx, data, root = candidate
    marker = root / environment.RETENTION_MARKER
    marker.write_text("synthetic direct retention\n", encoding="utf-8")
    walks = count_walks(monkeypatch)
    try:
        for _ in range(3):
            assert wt.prune_orphans(retention_days=0)["removed"] == 0
        assert not walks and body.find(ctx.task_id, data)
    finally:
        marker.unlink()


def test_unreadable_subtree_stays_retained_until_its_witness_changes(candidate, monkeypatch):
    ctx, data, root = candidate
    blocked = root / "tmp" / "unreadable"
    blocked.mkdir()
    walks = []

    def unreadable(target, *, onerror, **kwargs):
        walks.append(target)
        onerror(PermissionError(13, "synthetic unreadable subtree", str(blocked)))
        return iter(())

    with monkeypatch.context() as denied:
        denied.setattr(environment.os, "walk", unreadable)
        for _ in range(3):
            assert wt.prune_orphans(retention_days=0) == {"removed": 0, "kept": 1}
        assert walks == [root]
        assert body.find(ctx.task_id, data)["scratch_retention"]["observation"]["retained"]
    blocked.touch()  # the addressed directory changed after access was restored
    assert wt.prune_orphans(retention_days=0) == {"removed": 1, "kept": 0}
    assert not root.exists()


@pytest.mark.parametrize("declaration", ["missing", "directory", "symlink"])
def test_unclassified_legacy_environment_is_not_declared_or_deleted(candidate, monkeypatch, declaration):
    ctx, data, root = candidate
    marker = root / environment.SCRATCH_MARKER
    marker.unlink()
    if declaration == "directory":
        marker.mkdir()
    elif declaration == "symlink":
        target = root / "unclassified-declaration"
        target.write_text("body-process\n", encoding="utf-8")
        marker.symlink_to(target)
    sentinel = root / "legacy-source"
    sentinel.write_bytes(b"unknown provenance")
    body.process_environment(ctx, ctx.repo_dir)
    assert not marker.exists() if declaration == "missing" else marker.is_symlink() or marker.is_dir()
    walks = count_walks(monkeypatch)
    for _ in range(3):
        assert wt.prune_orphans(retention_days=0) == {"removed": 0, "kept": 1}
    body.discard_scratch(body.find(ctx.task_id, data))
    assert not walks and sentinel.read_bytes() == b"unknown provenance" and ctx.repo_dir.exists()


def test_late_nested_retention_invalidates_empty_observation_without_a_locked_walk(candidate, monkeypatch):
    ctx, data, root = candidate
    nested = root / "tmp" / "already-present" / "preflight"
    nested.mkdir(parents=True)
    walks = count_walks(monkeypatch)
    row = body.find(ctx.task_id, data)
    verdict = body.retention_verdict(row, expired=True, data_dir=data)
    assert verdict["remove"] and walks == [root]
    assert environment.retain_tree(nested, "synthetic late retention")
    try:
        assert not body.verdict_holds(row, verdict, data_dir=data)
        body.discard_scratch(row)
        assert root.exists() and walks == [root]
        for _ in range(2):
            assert wt.prune_orphans(retention_days=0)["removed"] == 0
        assert walks == [root, root]
    finally:
        retire_synthetic_retention(nested, "synthetic late retention")


def test_new_process_invalidates_quiescent_empty_observation(candidate, monkeypatch):
    ctx, data, root = candidate
    row = body.find(ctx.task_id, data)
    verdict = body.retention_verdict(row, expired=True, data_dir=data)
    assert verdict["remove"]
    body.process_environment(ctx, ctx.repo_dir)
    assert not body.verdict_holds(row, verdict, data_dir=data)
    walks = count_walks(monkeypatch)
    assert wt.prune_orphans(retention_days=0) == {"removed": 1, "kept": 0}
    assert walks == [root]


def test_ownership_change_during_classification_cannot_publish_or_delete(candidate, monkeypatch):
    ctx, data, root = candidate
    row = body.find(ctx.task_id, data)
    walk = environment.retention_markers

    def transfer(target):
        found = walk(target)
        body._update_row(row, lambda entry: entry.update(task_id="new-owner"), data)
        return found

    monkeypatch.setattr(environment, "retention_markers", transfer)
    assert wt.prune_orphans(retention_days=0) == {"removed": 0, "kept": 1}
    current = body.find("new-owner", data)
    assert current and "scratch_retention" not in current
    assert root.exists() and ctx.repo_dir.exists()


def finished_candidates(tmp_path, monkeypatch, count):
    serving, data = make_serving(tmp_path), isolate(monkeypatch, tmp_path)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    contexts = [make_ctx(serving, data, f"owner-{number}") for number in range(count)]
    for ctx in contexts:
        body.prepare(ctx)
        write_task_result(data, ctx.task_id, "completed")
    return data, contexts


def owe(data, task, cwd, **fields):
    launch = "launch-" + task.encode("utf-8").hex().ljust(32, "0")[:32]
    path = kept.declaration_path(data, task, launch)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema": 1, "launch_id": launch, "task_id": task, "cwd": str(cwd),
                                "outputs": ["report.txt"], **fields}), encoding="utf-8")
    return path


def count_debt_reads(monkeypatch):
    calls, real = [], kept.owed_declarations
    monkeypatch.setattr(kept, "owed_declarations", lambda root: calls.append(root) or real(root))
    return calls


def test_the_owner_checks_decode_only_rows_their_columns_cannot_answer(tmp_path, monkeypatch):
    """Whether a copy's owner ended and whether a recorded process belongs to its lineage are asked for each expired
    copy on every custody pass: a stable final row answers from its columns and an owner's stated root from one
    statement, so only a row that states none is decoded (#3399: 7 decodes, 2.5 MB per copy on a live stand)."""
    from types import SimpleNamespace
    from ouroboros import launch_custody, store, task_store

    write_task_result(tmp_path, "cand", "completed", root_task_id="cand")
    write_task_result(tmp_path, "kid", "running", root_task_id="cand", parent_task_id="cand")
    write_task_result(tmp_path, "other", "running", root_task_id="other")
    write_task_result(tmp_path, "unrooted", "running")  # its body states no root: read whole, as before
    # Redirected to kid by a retry: its own stated root is not its effective one, so it is read whole.
    write_task_result(tmp_path, "moved", "failed", root_task_id="other", superseded_by="kid")
    (tmp_path / "ws").mkdir()
    write_task_result(tmp_path, "ws", "completed", root_task_id="ws", workspace_root=str(tmp_path / "ws"),
                      artifact_status="pending")  # still finalizing its workspace: not a stable final
    records = [{"owner_task": owner, "host_pid": pid, "unconfirmed_since": "2026-11-15T00:00:00Z", "record_id": owner}
               for owner, pid in (("kid", 4242), ("other", 4343), ("unrooted", 4444), ("moved", 4545))]
    monkeypatch.setattr(launch_custody, "read_custody", lambda *_a, **_k: SimpleNamespace(
        records=records, rows=[], blind=False, readable=True))
    decoded, materialize = [], store.materialize
    monkeypatch.setattr(store, "materialize", lambda tid, *rest: decoded.append(tid) or materialize(tid, *rest))
    asked, capture = [], task_store.capture
    monkeypatch.setattr(task_store, "capture", lambda conn, sql, *rest: asked.append(sql) or capture(conn, sql, *rest))
    # An owner with no record answers by its absent row: a custody pass at rest asks no body (tests/test_cost_live_set.py).
    assert body._recorded_terminal("gone", tmp_path) is False and not [sql for sql in asked if "task_bodies" in sql]
    assert body._recorded_terminal("cand", tmp_path) is True and decoded == [], "a stable final answers unread"
    assert body._recorded_terminal("kid", tmp_path) is False and decoded == ["kid"], "a running row is read"
    assert body._recorded_terminal("ws", tmp_path) is False and decoded[-1] == "ws", "so is a finalizing one"
    decoded.clear()
    assert body.live_lineage_processes(tmp_path, "cand") == [4242, 4545], "only the lineage's processes hold it"
    assert sorted(decoded) == ["cand", "kid", "moved", "unrooted"], "its own row, the unrooted and redirected owners"


def test_a_pass_of_held_candidates_reads_the_kept_debts_once(tmp_path, monkeypatch):
    """Every verdict shares the first one's read: three candidates held by their debts, however many passes repeat them."""
    data, contexts = finished_candidates(tmp_path, monkeypatch, 3)
    for ctx in contexts:
        owe(data, ctx.task_id, body.find(ctx.task_id, data)["path"])
    calls, reasons = count_debt_reads(monkeypatch), {}
    assert wt.prune_orphans(retention_days=0, reasons=reasons) == {"removed": 0, "kept": 3}
    assert sorted(reasons.values()) == ["kept_service_capture_owed"] * 3 and len(calls) == 1, (reasons, calls)


def test_each_removal_still_reads_the_debts_fresh(tmp_path, monkeypatch):
    """One read for the verdicts, then one per removal at its effect: the removal never trusts the pass's read."""
    data, _contexts = finished_candidates(tmp_path, monkeypatch, 3)
    owe(data, "elsewhere", tmp_path / "unrelated")
    calls = count_debt_reads(monkeypatch)
    assert wt.prune_orphans(retention_days=0) == {"removed": 3, "kept": 0}
    assert len(calls) == 1 + 3, calls


def test_a_debt_declared_after_the_verdicts_keeps_its_candidate(tmp_path, monkeypatch):
    """A kept service declaring outputs in a candidate once the pass has judged it: the effect's fresh read holds it."""
    data, contexts = finished_candidates(tmp_path, monkeypatch, 2)
    rows = {ctx.task_id: body.find(ctx.task_id, data) for ctx in contexts}
    judged, real = [], body.retention_verdict

    def judge(row, **kwargs):
        verdict = real(row, **kwargs)
        judged.append(row)
        if len(judged) == len(contexts):  # every verdict is in, none has been acted on
            owe(data, "late-producer", rows["owner-0"]["path"])
        return verdict

    monkeypatch.setattr(body, "retention_verdict", judge)
    reasons = {}
    assert wt.prune_orphans(retention_days=0, reasons=reasons) == {"removed": 1, "kept": 1}
    assert reasons == {rows["owner-0"]["path"]: "changed"} and Path(rows["owner-0"]["path"]).is_dir(), reasons
    assert not Path(rows["owner-1"]["path"]).exists()


def test_a_damaged_debt_stops_only_a_pass_whose_verdict_reaches_it(tmp_path, monkeypatch):
    """Read when first needed, as before the shared read: a candidate inside retention never asks, an expired one stops
    the pass at its own boundary with nothing deleted."""
    data, contexts = finished_candidates(tmp_path, monkeypatch, 1)
    owe(data, "damaged", tmp_path / "unrelated", outputs="not a list")
    path = body.find(contexts[0].task_id, data)["path"]
    assert wt.prune_orphans(retention_days=30)["removed"] == 0
    with pytest.raises(kept.KeptDeclarationUnreadable):
        wt.prune_orphans(retention_days=0)
    assert Path(path).is_dir() and body.find(contexts[0].task_id, data) is not None


def test_failing_receipt_of_ignored_entries_does_not_keep_a_pinned_candidate(candidate, monkeypatch):
    from ouroboros import workspace_residual

    ctx, data, _root = candidate
    (ctx.repo_dir / ".gitignore").write_text(".cache/\n", encoding="utf-8")
    (ctx.repo_dir / ".cache").mkdir()
    (ctx.repo_dir / ".cache" / "c.bin").write_bytes(b"ignored")
    (ctx.repo_dir / "notes.txt").write_text("unique work\n", encoding="utf-8")
    row = body.find(ctx.task_id, data)
    monkeypatch.setattr(body, "live_lineage_processes", lambda *_args: [])
    verdict = body.retention_verdict(row, expired=True, data_dir=data)
    assert verdict["reason"] == "preserved_on_pin" and verdict["ignored"] == [".cache/c.bin"]

    def refuse(*_a, **_k):
        raise OSError("container unavailable")

    monkeypatch.setattr(workspace_residual, "_put_verified_bytes", refuse)
    assert wt.prune_orphans(retention_days=0) == {"removed": 1, "kept": 0}
    assert not ctx.repo_dir.exists()
    assert git(row["repo_dir"], "show", f"{verdict['pin']}:notes.txt") == "unique work"


def test_an_assume_unchanged_edit_beside_an_ignored_file_is_captured_before_the_candidate_goes(candidate):
    """The candidate's inventory is the residual capture's: an edit its index marks ``assume-unchanged`` is unique work
    kept on the pin, not released with the checkout because only an ignored file stood beside it."""
    from tests.body_candidate_support import git

    ctx, data, _root = candidate
    repo = ctx.repo_dir
    git(repo, "update-index", "--assume-unchanged", "ouroboros/version.py")
    (repo / "ouroboros" / "version.py").write_text("def get_version():\n    return 'edited'\n", encoding="utf-8")
    (repo / "local-notes").mkdir()
    (repo / "local-notes" / "scratch.txt").write_text("ignored\n", encoding="utf-8")
    row = body.find(ctx.task_id, data)
    pin = body.PIN_PREFIX + row["candidate_id"]
    assert wt.prune_orphans(retention_days=0, data_dir=data)["removed"] == 1
    assert not repo.exists()
    assert git(row["repo_dir"], "show", f"{pin}:ouroboros/version.py") == "def get_version():\n    return 'edited'"
