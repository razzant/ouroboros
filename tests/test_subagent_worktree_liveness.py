"""C10: a plain working copy past retention, or a finished helper's released early, goes only with proof its task
is over (the supervisor's liveness probe, a terminal row, no lineage process); a checkout that survives its removal
keeps its record and pin; a record file is written only when its copy changed, and a pass locks only the
records it selected; ``only`` leaves other copies alone."""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ouroboros import body_candidate
from ouroboros import subagent_worktrees as sw, worktree_removal
from ouroboros.platform_layer import _lock_identity
from ouroboros.task_results import write_task_result
from tests._cancel_intents_shared import qenv  # noqa: F401 -- the queue fixture of the accepted-start test


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=str(repo), capture_output=True, text=True, check=True)


def _init_repo(path: pathlib.Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-q")
    _git(path, "config", "user.email", "t@t")
    _git(path, "config", "user.name", "t")
    (path / "a.txt").write_text("hi\n", encoding="utf-8")
    _git(path, "add", "-A")
    _git(path, "commit", "-q", "-m", "init")


@pytest.fixture
def world(tmp_path, monkeypatch):
    repo, data, root = tmp_path / "repo", tmp_path / "data", tmp_path / "wtroot"
    _init_repo(repo)
    data.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(root))
    return repo, data, root


def _copy(world, task_id, *, kind="plain"):
    repo, data, root = world
    if kind == "body":
        return pathlib.Path(body_candidate._provision(repo, task_id, data)["path"])
    return pathlib.Path(sw.provision_worktree(repo_dir=repo, task_id=task_id, worktree_root=root, data_dir=data).path)


def _set(data, task_id=None, **fields):
    """Rewrite the record of every copy (or of ``task_id``'s) with ``fields``."""
    for row in sw._records(data):
        if task_id is None or row.get("task_id") == task_id:
            sw._put_record({**row, **fields}, data)


def _age(data, *, created_at=1.0):
    _set(data, created_at=created_at)


def _prune(world, **kwargs):
    repo, data, root = world
    return sw.prune_orphans(worktree_root=root, data_dir=data, **kwargs)


def _records_state(data):
    """Every record file's name, bytes and mtime: what a pass that changed nothing leaves alone."""
    return sorted((f.name, f.read_bytes(), f.stat().st_mtime_ns)
                  for f in (data / "state" / "private_copies").glob("*.json") if not f.name.startswith("."))


def _lock_held(path, data):
    return bool(_lock_identity(sw._records_dir(data) / "locks" / sw._record_file(path, data).with_suffix(".lock").name))


@pytest.mark.parametrize("retention_days", [7, 0])
def test_an_old_copy_stays_while_its_task_runs_is_pending_unknown_or_unreadable(world, monkeypatch, retention_days):
    """L3, the keeping half: age is a courtesy, never a proof."""
    repo, data, root = world
    cases = {
        "running": ("running", True), "pending": ("", True), "unknown": ("completed", None),
        "unreadable": (None, False), "process": ("completed", False), "done": ("completed", False),
    }
    copies = {name: _copy(world, name) for name in cases}
    for name, (status, _probe) in cases.items():
        if status:
            write_task_result(data, name, status)
    _age(data)
    answers = {name: probe for name, (_status, probe) in cases.items()}
    monkeypatch.setattr(body_candidate, "live_lineage_processes",
                        lambda _root, task_id: [4242] if task_id == "process" else [])

    assert _prune(world, retention_days=retention_days) == {"removed": 0, "kept": 6}, "without a probe nothing goes"
    assert all(path.is_dir() for path in copies.values())
    report = _prune(world, retention_days=retention_days, live=lambda task_id: answers[task_id])
    assert report == {"removed": 1, "kept": 5}, "only the proven-over copy goes"
    assert not copies["done"].exists() and all(path.is_dir() for name, path in copies.items() if name != "done")


@pytest.mark.parametrize("retention_days", [7, 0])
def test_an_old_copy_goes_once_its_task_is_terminal_and_proven_not_live(world, retention_days):
    """L3, the removing half: only the retired copy's record goes."""
    repo, data, root = world
    done, fresh = _copy(world, "done"), _copy(world, "fresh")
    write_task_result(data, "done", "completed")
    write_task_result(data, "fresh", "completed")
    _age(data)
    if retention_days:
        _set(data, "fresh", created_at=9e12)  # inside the wait

    report = _prune(world, retention_days=retention_days, live=lambda _task: False)
    expected = 1 if retention_days else 2
    assert report["removed"] == expected
    assert not done.exists() and fresh.exists() != bool(retention_days) or fresh.exists() == bool(retention_days)
    assert _git(repo, "branch", "--list", "subagent/done*").stdout.strip() == ""
    assert "done" not in {row["task_id"] for row in sw.list_worktrees(data_dir=data)}


def test_a_missing_checkout_keeps_its_row_and_branch_until_ownership_is_proven_over(world, monkeypatch):
    repo, data, root = world
    gone = _copy(world, "gone")
    shutil.rmtree(gone)
    before = _records_state(data)
    for status, answer in (("running", False), ("completed", True), ("completed", None)):
        write_task_result(data, "gone", status)
        assert _prune(world, retention_days=9999, live=lambda _task: answer) == {"removed": 0, "kept": 1}
        assert _records_state(data) == before
        assert _git(repo, "branch", "--list", "subagent/gone*").stdout.strip()
    assert _prune(world, retention_days=9999) == {"removed": 0, "kept": 1}
    with monkeypatch.context() as process:
        process.setattr(body_candidate, "live_lineage_processes", lambda *_args: [4242])
        assert _prune(world, retention_days=9999, live=lambda _task: False) == {"removed": 0, "kept": 1}
    assert _prune(world, retention_days=9999, live=lambda _task: False) == {"removed": 1, "kept": 0}
    assert _git(repo, "branch", "--list", "subagent/gone*").stdout == ""


def test_only_restricts_the_pass_and_an_unchanged_copy_keeps_its_record_untouched(world):
    repo, data, root = world
    first, second = _copy(world, "first"), _copy(world, "second")
    for name in ("first", "second"):
        write_task_result(data, name, "completed")
    _age(data)
    before = _records_state(data)
    assert _prune(world, retention_days=0, live=lambda _task: False, only=["nobody"]) == {"removed": 0, "kept": 2}
    assert _records_state(data) == before, "nothing changed: no record is rewritten"
    assert _prune(world, retention_days=0, live=lambda _task: False, only=["second"]) == {"removed": 1, "kept": 1}
    assert first.is_dir() and not second.exists()
    assert _records_state(data) == [entry for entry in before if entry[0] != sw._record_file(second, data).name]


def _pass_cost(monkeypatch):
    """Count the record locks a pass takes (with the copy each names) and its full listings."""
    counts = {"locked": [], "listings": 0}
    real_lock, real_records = sw._record_lock, sw._records

    def lock(path, *args, **kwargs):
        counts["locked"].append(pathlib.Path(str(path)).name)
        return real_lock(path, *args, **kwargs)

    def records(*args, **kwargs):
        counts["listings"] += 1
        return real_records(*args, **kwargs)

    monkeypatch.setattr(sw, "_record_lock", lock)
    monkeypatch.setattr(sw, "_records", records)
    return counts


@pytest.mark.parametrize(("only", "count"), [
    (None, 100),
    pytest.param(["absent"], 800, id='only1-800'),
    pytest.param(["task-0"], 100, id='only2-100'),
])
def test_a_pass_locks_only_the_records_it_selected_and_rewrites_none(world, monkeypatch, count, only):
    repo, data, root = world
    for i in range(count):
        (root / str(i)).mkdir(parents=True)
        sw._put_record({"task_id": f"task-{i}", "kind": "delegated_exec" if i % 2 else "plain",
                        "path": str(root / str(i)), "created_at": 9e12}, data)
    before = _records_state(data)
    costs = _pass_cost(monkeypatch)
    assert _prune(world, retention_days=7, only=only, live=lambda _: False) == {"removed": 0, "kept": count}
    plain = {str(i) for i in range(0, count, 2)}  # the copies this pass owns; delegated ones are custody's
    expected = plain if only is None else ({"0"} if only == ["task-0"] else set())
    assert sorted(costs["locked"]) == sorted(expected) and costs["listings"] <= 2
    assert _records_state(data) == before


def test_a_selected_old_copy_still_goes_among_many_unrelated_records(world, monkeypatch):
    repo, data, root = world
    path = _copy(world, "selected")
    write_task_result(data, "selected", "completed")
    _age(data)
    unrelated = [{"task_id": f"task-{i}", "kind": "delegated_exec", "path": str(root / str(i))}
                 for i in range(400)]
    for row in unrelated:
        sw._put_record(row, data)
    costs = _pass_cost(monkeypatch)
    assert _prune(world, retention_days=0, only=["selected"], live=lambda _: False) == {"removed": 1, "kept": 400}
    assert set(costs["locked"]) == {path.name} and costs["listings"] <= 2  # its decision, then its removal
    assert not path.exists()
    assert sorted(sw.list_worktrees(data), key=lambda row: row["path"]) == sorted(unrelated, key=lambda row: row["path"])


def test_a_checkout_surviving_its_removal_keeps_its_row_and_is_retried(world, monkeypatch):
    """L5: a forced removal that leaves the directory marks the row instead of forgetting it."""
    repo, data, root = world
    stubborn = _copy(world, "stubborn")
    write_task_result(data, "stubborn", "completed")
    _age(data)
    with monkeypatch.context() as failed:
        failed.setattr(sw, "_force_rmtree", lambda _path: None)  # the removal fails to delete anything
        failed.setattr(sw, "_git_quiet", lambda *_args: None)
        report = _prune(world, retention_days=0, live=lambda _task: False)
    assert report == {"removed": 0, "kept": 1}
    [row] = sw.list_worktrees(data_dir=data)
    assert row["task_id"] == "stubborn" and row["removal_failed"]
    assert stubborn.is_dir()
    assert _git(repo, "branch", "--list", "subagent/stubborn*").stdout.strip(), "the branch is kept with the row"

    # Restore only deletion faults, keeping the fixture's canonical install selected.
    (stubborn / "released").touch()  # a changed identity, no unique work left behind
    (stubborn / "released").unlink()
    assert _prune(world, retention_days=0, live=lambda _task: False) == {"removed": 1, "kept": 0}
    assert not stubborn.exists() and sw.list_worktrees(data_dir=data) == []


def test_remove_worktree_keeps_the_row_when_the_directory_survives(world, monkeypatch):
    repo, data, root = world
    path = _copy(world, "held")
    with monkeypatch.context() as failed:  # restore only the deletion faults: the fixture's install stays selected
        failed.setattr(sw, "_force_rmtree", lambda _path: None)
        failed.setattr(sw, "_git_quiet", lambda *_args: None)
        assert sw.remove_worktree(task_id="held", worktree_root=root, data_dir=data) is False
    [row] = sw.list_worktrees(data_dir=data)
    assert row["removal_failed"] and path.is_dir()
    (path / "released").touch()
    assert sw.remove_worktree(task_id="held", worktree_root=root, data_dir=data) is True
    assert sw.list_worktrees(data_dir=data) == [] and not path.exists()


def test_a_snapshot_surviving_its_removal_keeps_its_row_and_pin_and_only_selects_snapshots(world, monkeypatch):
    repo, data, root = world
    write_task_result(data, "t1", "completed")
    monkeypatch.setattr("supervisor.queue.task_settlement_liveness", lambda _task: False)
    one = sw.provision_execution_snapshot(target_root=repo, task_id="t1", snapshot_id="snapOne", worktree_root=root, data_dir=data)
    two = sw.provision_execution_snapshot(target_root=repo, task_id="t2", snapshot_id="snapTwo", worktree_root=root, data_dir=data)
    reasons = {}
    with monkeypatch.context() as failed:
        failed.setattr(sw, "_force_rmtree", lambda _path: None)
        report = sw.prune_execution_snapshots(set(), worktree_root=root, data_dir=data, only={"snapOne"}, reasons=reasons)
    assert report == {"removed": [], "kept": ["snapOne"]}
    assert reasons == {str(one.path): "other"}
    assert sw.find_execution_snapshot("snapOne", data_dir=data)["removal_failed"]
    assert pathlib.Path(one.path).is_dir() and pathlib.Path(two.path).is_dir()
    assert _git(repo, "rev-parse", "--verify", one.baseline_ref).stdout.strip(), "the pin stays with the row"
    (pathlib.Path(one.path) / "released").touch()
    report = sw.prune_execution_snapshots(set(), worktree_root=root, data_dir=data, only={"snapOne"}, reasons=reasons)
    assert report == {"removed": ["snapOne"], "kept": []} and not reasons
    assert not pathlib.Path(one.path).exists() and pathlib.Path(two.path).is_dir()
    assert sw.find_execution_snapshot("snapTwo", data_dir=data) is not None


@pytest.mark.parametrize("kind", ["plain", "body", "snapshot"])
def test_pruning_locks_only_the_retired_copy_and_preserves_a_concurrent_registration(world, monkeypatch, kind):
    repo, data, root = world
    monkeypatch.setattr("supervisor.queue.task_settlement_liveness", lambda _task: False)
    if kind == "snapshot":
        handle = sw.provision_execution_snapshot(
            target_root=repo, task_id="done", snapshot_id="closed", worktree_root=root, data_dir=data)
        path = pathlib.Path(handle.path)
    else:
        path = _copy(world, "done", kind=kind)
    write_task_result(data, "done", "completed")
    _age(data)
    real_remove, real_drop = sw._force_rmtree, sw._drop_record
    drops, deletions, arrivals = [], [], []

    def remove(checkout):
        assert _lock_held(checkout, data), "a copy's tree goes under its own record lock"
        deletions.append(checkout)
        arrivals.append(_copy(world, "arrived"))  # a real provision interleaves with this deletion
        real_remove(checkout)

    def drop(where, data_dir=None):
        drops.append((pathlib.Path(str(where)), _lock_held(where, data_dir)))
        real_drop(where, data_dir)

    monkeypatch.setattr(sw, "_force_rmtree", remove)
    monkeypatch.setattr(sw, "_drop_record", drop)
    if kind == "snapshot":
        assert sw.prune_execution_snapshots(set(), worktree_root=root, data_dir=data)["removed"] == ["closed"]
    else:
        assert _prune(world, retention_days=0, live=lambda _: False)["removed"] == 1
    assert deletions == [path] and not path.exists()
    assert drops == [(path, True)], "its record is dropped under that same lock"
    assert not _lock_held(arrivals[0], data), "the interleaved provision never waited for it"
    [row] = sw.list_worktrees(data_dir=data)
    assert row["task_id"] == "arrived" and pathlib.Path(row["path"]).is_dir()


def test_snapshot_gc_requires_terminal_task_negative_liveness_and_readable_custody(world, monkeypatch):
    from ouroboros import delegate_custody as custody

    repo, data, root = world
    handle = sw.provision_execution_snapshot(target_root=repo, task_id="owner", snapshot_id="proof",
                                             worktree_root=root, data_dir=data)
    probe, processes = [False], []
    monkeypatch.setattr("supervisor.queue.task_settlement_liveness", lambda _task: probe[0])
    monkeypatch.setattr(body_candidate, "live_lineage_processes", lambda *_args: processes)

    def kept(open_ids=()):
        before = _records_state(data)
        assert sw.prune_execution_snapshots(set(open_ids), worktree_root=root, data_dir=data) == {
            "removed": [], "kept": ["proof"]}
        assert _records_state(data) == before
        assert _git(repo, "rev-parse", handle.baseline_ref).stdout.strip() == handle.baseline_sha

    kept()  # no task record yet: the provisioning window
    write_task_result(data, "owner", "running")
    kept()
    write_task_result(data, "owner", "completed")
    for probe[0] in (True, None):
        kept()
    probe[0] = False
    processes.append(4242)
    kept()
    processes.clear()
    with monkeypatch.context() as unreadable:
        unreadable.setattr(custody, "custody_log_unreadable", lambda _root: True)
        kept()
    with monkeypatch.context() as broken:
        def fail(_task):
            raise OSError("unreadable liveness")
        broken.setattr("supervisor.queue.task_settlement_liveness", fail)
        kept()
    shutil.rmtree(handle.path)
    kept({"proof"})  # missing checkout does not release open custody or its pin
    assert sw.prune_execution_snapshots(set(), worktree_root=root, data_dir=data) == {
        "removed": ["proof"], "kept": []}
    assert _git(repo, "for-each-ref", handle.baseline_ref).stdout == ""


def test_snapshot_gc_rechecks_custody_between_removals(world, monkeypatch):
    from ouroboros import delegate_custody as custody

    repo, data, root = world
    handles = [sw.provision_execution_snapshot(target_root=repo, task_id="done", snapshot_id=name,
                                               worktree_root=root, data_dir=data) for name in ("first", "second")]
    write_task_result(data, "done", "completed")
    monkeypatch.setattr("supervisor.queue.task_settlement_liveness", lambda _task: False)
    real_remove = sw.remove_execution_snapshot

    def remove(snapshot_id, **kwargs):
        removed = real_remove(snapshot_id, **kwargs)
        custody.record_started(data, custody.RunCustody(
            run_id="late-start", task_id="done", snapshot_id="second", execution_root=handles[1].path))
        return removed

    monkeypatch.setattr(sw, "remove_execution_snapshot", remove)
    assert sw.prune_execution_snapshots(set(), worktree_root=root, data_dir=data) == {
        "removed": ["first"], "kept": ["second"]}
    assert not pathlib.Path(handles[0].path).exists() and pathlib.Path(handles[1].path).is_dir()
    assert _git(repo, "rev-parse", handles[1].baseline_ref).stdout.strip() == handles[1].baseline_sha


def test_snapshot_gc_ends_between_snapshots_once_its_pass_is_stopped(world, monkeypatch):
    """``stop`` (the copy-retirement pass's generation token) is asked before each snapshot: a stopped pass leaves
    what it has not reached to the next one, and one that is not stopped releases every snapshot it may."""
    repo, data, root = world
    handles = [sw.provision_execution_snapshot(target_root=repo, task_id="done", snapshot_id=name,
                                               worktree_root=root, data_dir=data) for name in ("first", "second")]
    write_task_result(data, "done", "completed")
    monkeypatch.setattr("supervisor.queue.task_settlement_liveness", lambda _task: False)
    asked = []

    def stopped_after_the_first():
        asked.append(None)
        return len(asked) > 1

    assert sw.prune_execution_snapshots(set(), worktree_root=root, data_dir=data, stop=stopped_after_the_first) == {
        "removed": ["first"], "kept": []}
    assert pathlib.Path(handles[1].path).is_dir() and sw.find_execution_snapshot("second", data) is not None
    assert sw.prune_execution_snapshots(set(), worktree_root=root, data_dir=data, stop=lambda: False) == {
        "removed": ["second"], "kept": []}


@pytest.mark.parametrize("kind", ["plain", "body", "snapshot"])
def test_failed_removal_waits_for_changed_directory_identity_without_rewriting_first_stamp(world, monkeypatch, kind):
    repo, data, root = world
    if kind == "snapshot":
        handle = sw.provision_execution_snapshot(target_root=repo, task_id="done", snapshot_id="stubborn",
                                                 worktree_root=root, data_dir=data)
        path = pathlib.Path(handle.path)
    else:
        path = _copy(world, "done", kind=kind)
    write_task_result(data, "done", "completed")
    _age(data)
    monkeypatch.setattr("supervisor.queue.task_settlement_liveness", lambda _task: False)
    attempts, verdicts, commands = [], [], []
    real_remove, real_verdict, real_git = sw._force_rmtree, body_candidate.retention_verdict, sw._git_quiet
    monkeypatch.setattr(sw, "_force_rmtree", lambda checkout: attempts.append(checkout))

    def verdict(*args, **kwargs):
        verdicts.append(args[0]["path"])
        return real_verdict(*args, **kwargs)

    def git(*args):
        commands.append(args)
        return real_git(*args)

    monkeypatch.setattr(body_candidate, "retention_verdict", verdict)
    monkeypatch.setattr(sw, "_git_quiet", git)

    def prune():
        if kind == "snapshot":
            return sw.prune_execution_snapshots(set(), worktree_root=root, data_dir=data)["removed"]
        return _prune(world, retention_days=0, live=lambda _task: False)["removed"]

    assert not prune() and path.is_dir()
    [first] = sw.list_worktrees(data)
    stamp = first["removal_failed"]
    record = sw._record_file(path, data)
    before, mtime, judged = record.read_bytes(), record.stat().st_mtime_ns, len(verdicts)
    for _ in range(2):
        assert not prune()
        assert record.read_bytes() == before and record.stat().st_mtime_ns == mtime
        assert attempts == [path] and len(verdicts) == judged and commands == []

    (path / "changed").touch()
    (path / "changed").unlink()  # a changed root identity authorizes another attempt, not elapsed time
    assert not prune() and attempts == [path, path]
    assert sw.list_worktrees(data)[0]["removal_failed"] == stamp
    monkeypatch.setattr(sw, "_force_rmtree", real_remove)
    (path / "changed_again").touch()
    (path / "changed_again").unlink()
    assert prune() and not path.exists() and sw.list_worktrees(data) == []


_RETRY_IN_NEW_PROCESS = """
import json, pathlib, sys
from ouroboros import subagent_worktrees as wt
from supervisor import queue
data, root = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
kind, failing = sys.argv[3], sys.argv[4] == "fail"
queue.task_settlement_liveness = lambda _: False
attempts = []
remove = wt._force_rmtree
def attempt(path):
    attempts.append(str(path))
    if not failing:
        remove(path)
wt._force_rmtree = attempt
removed = []
records = data / "state" / "private_copies"
for _ in range(3):
    if kind == "snapshot":
        result = len(wt.prune_execution_snapshots(set(), worktree_root=root, data_dir=data)["removed"])
    else:
        result = wt.prune_orphans(worktree_root=root, data_dir=data, retention_days=0, live=lambda _: False)["removed"]
    removed.append(result)
    state = sorted((f.name, f.read_bytes(), f.stat().st_mtime_ns) for f in records.glob("*.json"))
    if len(removed) == 1:
        first = state
    else:
        assert state == first, "unchanged failure rewrote its record on a later pass"
rows = wt.list_worktrees(data)
print(json.dumps({"attempts": len(attempts), "removed": removed,
                  "stamp": rows[0].get("removal_failed") if rows else None}))
"""


@pytest.mark.parametrize("kind", ["plain", "body", "snapshot"])
def test_a_deep_survivor_retries_once_in_each_new_process(world, monkeypatch, kind):
    repo, data, root = world
    if kind == "snapshot":
        path = pathlib.Path(sw.provision_execution_snapshot(
            target_root=repo, task_id="done", snapshot_id="deep", worktree_root=root, data_dir=data).path)
    else:
        path = _copy(world, "done", kind=kind)
    write_task_result(data, "done", "completed")
    _age(data)
    held = path / "nested" / "deep" / "held.txt"
    held.parent.mkdir(parents=True)
    held.write_text("held by another process")
    monkeypatch.setattr(sw, "_force_rmtree", lambda _: None)
    monkeypatch.setattr("supervisor.queue.task_settlement_liveness", lambda _: False)
    monkeypatch.setattr("ouroboros.workspace_residual.plain_copy_verdict",  # this test's subject is the survivor
                        lambda row, *_a, **_k: {"remove": True, "keep_branch": False, "reason": "no_unique_work", "retirement": {
                            "source_tag": "deep", "keep_branch": False, "saved": {},
                            "subject": worktree_removal.candidate_subject(row, path)}})
    if kind == "snapshot":
        assert sw.prune_execution_snapshots(set(), worktree_root=root, data_dir=data)["removed"] == []
    else:
        assert _prune(world, retention_days=0, live=lambda _: False)["removed"] == 0
    [failed] = sw.list_worktrees(data)
    held.unlink()  # release below the root does not change its saved stat identity
    seen = path.stat()
    assert failed["removal_failed_identity"] == [seen.st_dev, seen.st_ino, seen.st_mtime_ns, seen.st_ctime_ns]

    def restarted(action):
        child = subprocess.run([sys.executable, "-c", _RETRY_IN_NEW_PROCESS, str(data), str(root), kind, action],
                               capture_output=True, text=True, timeout=120)
        assert child.returncode == 0, child.stderr
        return json.loads(child.stdout)

    again = restarted("fail")
    assert again == {"attempts": 1, "removed": [0, 0, 0], "stamp": failed["removal_failed"]}
    assert restarted("remove") == {"attempts": 1, "removed": [1, 0, 0], "stamp": None}
    assert not path.exists() and sw.list_worktrees(data) == []


def _helper(world, lead="running", task=None, **fields):
    """A young plain copy of CHILD, a finished direct child of LEAD (whose row says LEAD), and its record."""
    from tests._store_shared import seed_result
    from tests.test_child_scratch_custody import CHILD, LEAD

    repo, data, root = world
    task = task or CHILD
    seed_result(data, LEAD, {"status": lead})
    seed_result(data, task, {"status": "completed", "parent_task_id": LEAD, "root_task_id": LEAD,
                             "delegation_role": "subagent", "result": f"measured by {task}", **fields})
    path = _copy(world, task)
    return path, next(row for row in sw._records(data) if row["task_id"] == task)


def _ledger(data):
    from ouroboros.task_tree_ledger import tree_ledger_path
    from tests.test_child_scratch_custody import LEAD

    return tree_ledger_path(LEAD, data_root=data)


@pytest.mark.parametrize("case", ["integrated", "irrelevant", "line", "line_continued"])
def test_a_finished_helpers_copy_goes_before_its_term_once_its_exact_result_is_decided_or_its_line_is_over(world, case):
    """Owner 17 Dec (1A): the nearest pass takes it once the parent decided this exact result, the parent still
    running, or once the parent and every Continue successor are proven over; age decides nothing then."""
    from ouroboros.tools.join_ledger import _child_result_sha256
    from ouroboros.task_status import load_effective_task_result
    from tests.test_child_scratch_custody import CHILD, LEAD, NEXT, _continue_lead, _decide

    repo, data, root = world
    path, row = _helper(world, lead="running" if case in ("integrated", "irrelevant") else "completed")
    live = (lambda task: task == LEAD) if case in ("integrated", "irrelevant") else (lambda _task: False)
    if case in ("integrated", "irrelevant"):
        _decide(data, case)
    if case == "line_continued":
        _continue_lead(data, status="completed")
    expected = {"line": ("line", LEAD), "line_continued": ("line", LEAD, NEXT)}.get(
        case, ("decided", _child_result_sha256(load_effective_task_result(data, CHILD))))
    reasons: dict = {}
    assert _prune(world, live=live, reasons=reasons) == {"removed": 1, "kept": 0} and reasons == {}
    assert not path.exists() and sw.list_worktrees(data) == []
    assert worktree_removal.early_release(row, data, live) == expected  # what it went by, from the task facts alone


@pytest.mark.parametrize("executes", ["inside", "elsewhere"])
def test_a_copy_released_before_its_term_stays_while_a_requested_start_executes_inside_it(world, executes):
    """Its line is over, so age holds it no longer; a start its helper requested that is not yet bound may still have an
    engine session at work inside it, and the copy stays (``custody_held``) until that start is closed. A start that
    executes elsewhere and only names the copy as its target holds nothing."""
    from ouroboros import delegate_custody as custody
    from tests.test_child_scratch_custody import CHILD

    repo, data, root = world
    path, _row = _helper(world, lead="completed")
    where = path / "pkg" if executes == "inside" else root / "a-review-seat"
    assert custody.emit(data, custody.START_REQUESTED, {
        "invocation_id": "inv-1", "task_id": CHILD, "request": {"prompt": "x"}, "execution_root": str(where),
        "target_root": str(path)})
    live, reasons = (lambda _task: False), {}
    if executes == "inside":
        assert _prune(world, live=live, reasons=reasons) == {"removed": 0, "kept": 1} and path.is_dir()
        assert reasons == {str(path): "custody_held"}
        assert custody.emit(data, custody.START_FAILED, {
            "invocation_id": "inv-1", "task_id": CHILD, "definite": True, "error": "refused"})
        reasons.clear()
    assert _prune(world, live=live, reasons=reasons) == {"removed": 1, "kept": 0} and reasons == {} and not path.exists()


@pytest.mark.parametrize("bound_first", [False, True], ids=["retired_before_the_reconcile", "bound_before_the_pass"])
def test_a_start_the_engine_accepted_keeps_its_helpers_copy_whichever_pass_runs_first(world, qenv, monkeypatch, bound_first):  # noqa: F811
    """An acting helper started an in-place run in its own copy. Its worker died after the engine accepted the start and
    before STARTED was recorded; the queued retry of the same id was stopped, so the task is cancelled, owes no capture
    and has no local owner: only custody speaks for the session. The copies' pass and the delegated reconcile run on
    cadences of their own, so either may come first. The copy stays in both orders, held by the requested start and then
    by the run the reconcile binds, and nothing the session writes meanwhile is lost with it."""
    import threading

    from ouroboros import cancel_intents, claudexor_daemon, delegate_custody as custody, delegate_directory
    from ouroboros import server_maintenance as sm
    from ouroboros.task_results import load_task_result
    from tests._delegated_transport_shared import _LiveRunStub

    class Accepted(_LiveRunStub):
        """The engine that holds the accepted start: a lookup finds its run, still running; nothing is submitted again."""
        store_identity = "test-engine-store"

        def operations(self):
            return [{"method": "POST", "path": "/v2/runs/lookup"}]

        def lookup_run(self, body, *, idempotency_key):
            assert idempotency_key == "accepted"
            return {"status": "found", "storeId": self.store_identity,
                    "handle": {"jobId": "job", "runId": self.run_id, "state": "running"}}

        def get_run(self, rid, **_kwargs):
            return {"lastSeq": 1, "summary": {"state": "running", "effectiveAccess": "workspace_write"}}

        def start_run(self, *_args, **_kwargs):
            raise AssertionError("an accepted start is looked up, never sent again")

    repo, data, root = world
    engine, task = Accepted("accepted-run"), "acting"
    for name, value in (("DRIVE_ROOT", data), ("QUEUE_SNAPSHOT_PATH", data / "state" / "queue_snapshot.json"),
                        ("INITIALIZED", True), ("_emit_cancel_task_done", lambda *_a, **_k: None)):
        monkeypatch.setattr(qenv.q, name, value)
    monkeypatch.setattr(sm, "DATA_DIR", data)
    monkeypatch.setattr(sm, "_stop_requested", lambda token=None: token is not None and token.is_set())
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda: engine)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: engine)
    path = _copy(world, task)
    _age(data)
    acting = dict(workspace_root=str(path), workspace_mode="self_worktree", parent_task_id="parent", root_task_id="parent",
                  delegation_role="subagent",
                  task_constraint=dict(mode="acting_subagent", surface="self_worktree", write_root=str(path)))
    write_task_result(data, "parent", "running")
    write_task_result(data, task, "running", **acting)
    assert custody.record_start_requested(
        data, task_id=task, invocation_id="accepted", idempotency_key="accepted", route="r", project_id="p",
        project_owned=False, root_task_id="parent", parent_task_id="parent", daemon_store_id=engine.store_identity,
        execution_root=str(path), target_root=str(path), resource_ref=delegate_directory.in_place_ref(),
        request=dict(prompt="edit", primaryHarness="r", model="m", access="workspace_write",
                     execution=dict(workspaceRoot=str(path), delegated=True)))
    write_task_result(data, task, "interrupted")  # the worker died; the retry of the same id waits in the queue
    qenv.q.PENDING.append(dict(id=task, _attempt=2, chat_id=0, drive_root=str(data), **acting))
    cancel_intents.request_cancel(data, task, source="owner", reason="Stop")
    assert qenv.tl.cancel_task_custody(task, deliver=False) == qenv.tl.CANCEL_CANCELLED and not qenv.q.PENDING
    stored = load_task_result(data, task)
    assert stored["status"] == "cancelled" and stored["artifact_status"] == "missing" and not stored.get("native_capture_pending")
    assert qenv.q.task_settlement_liveness(task) is False

    def reconcile():
        custody.reconcile_orphaned_runs(data, {"parent"}, gateway_factory=lambda: engine, observe_pending=lambda: True,
                                        attach_remote=False)

    remove, late = sw.work_domain.remove_tree, []

    def removing(folder, **kwargs):
        if pathlib.Path(folder) == path:  # the session's next write lands while the copy is being removed
            late.append((path / "late.txt").write_text("written by the running session", encoding="utf-8"))
        return remove(folder, **kwargs)

    monkeypatch.setattr(sw.work_domain, "remove_tree", removing)
    if bound_first:
        reconcile()
    writers = delegate_directory.live_direct_writers(data, task, path)
    assert writers == (["run accepted-run"] if bound_first else ["start accepted"])
    sm._prune_worktrees(threading.Event())
    assert path.is_dir() and late == [], "the copy is the accepted session's working directory"
    assert [row["task_id"] for row in sw.list_worktrees(data)] == [task]
    if not bound_first:
        reconcile()
    assert delegate_directory.live_direct_writers(data, task, path) == ["run accepted-run"]
    sm._prune_worktrees(threading.Event())
    assert path.is_dir() and late == [], "bound: the copy is its run's until the run settles"


@pytest.mark.parametrize("ends", [True, False], ids=["the_session_ends", "the_session_does_not_end"])
def test_a_stopped_parked_helpers_session_ends_before_its_folder_is_saved(world, qenv, monkeypatch, ends):  # noqa: F811
    """A helper sleeps while its session edits its copy for hours. The Stop told that session to end only after looking at
    the folder: the edits were in no result, and the look's record held the copy on disk for good. It is told first and
    gets a few seconds. One that does not end leaves no record: the copy's own pass saves the work and frees the folder."""
    from ouroboros import cancel_intents, claudexor_daemon, delegate_custody as custody, delegate_directory
    from ouroboros.headless import task_artifacts_dir
    from ouroboros.task_results import load_task_result
    from supervisor import ended_work_helpers
    from tests._delegated_transport_shared import _LiveRunStub
    from tests.test_delegate_body_collection import terminal

    class Engine(_LiveRunStub):
        def get_run(self, rid, **_kwargs):
            detail = terminal(rid)
            return {**detail, "summary": {**detail["summary"], "state": self.state}}

    repo, data, root = world
    for name, value in (("DRIVE_ROOT", data), ("QUEUE_SNAPSHOT_PATH", data / "state" / "queue_snapshot.json"),
                        ("INITIALIZED", True), ("_emit_cancel_task_done", lambda *_a, **_k: None)):
        monkeypatch.setattr(qenv.q, name, value)
    path, engine, slept = _copy(world, "acting"), Engine("its-session"), []

    def sleep(seconds):  # the engine accepted the cancel; the process ends a moment later, with its last edit made
        slept.append(seconds)
        if ends:
            (path / "last.txt").write_text("the session's last edit\n", encoding="utf-8")
            engine.state = "cancelled"

    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda: engine)
    monkeypatch.setattr(ended_work_helpers, "time", SimpleNamespace(sleep=sleep))  # this wait alone
    acting = dict(workspace_root=str(path), workspace_mode="self_worktree", parent_task_id="parent", root_task_id="parent",
                  delegation_role="subagent",
                  task_constraint=dict(mode="acting_subagent", surface="self_worktree", write_root=str(path),
                                       base_sha=sw._records(data)[0]["base_sha"]))
    write_task_result(data, "parent", "running")
    write_task_result(data, "acting", "running", started_at="2026-12-24T10:00:00+00:00", **acting)
    assert custody.record_started(data, custody.RunCustody(
        run_id="its-session", task_id="acting", route_id="r", invocation_id="start", root_task_id="parent",
        parent_task_id="parent", execution_root=str(path), target_root=str(path),
        resource_ref=delegate_directory.in_place_ref()))
    qenv.q.PENDING.append(dict(id="acting", _attempt=1, chat_id=0, admitted_dispatch="possible", **acting))
    cancel_intents.request_cancel(data, "acting", source="owner", reason="Stop")
    assert qenv.tl.cancel_task_custody("acting", deliver=False) == qenv.tl.CANCEL_CANCELLED
    stored = load_task_result(data, "acting")
    patch = "".join(file.read_text(encoding="utf-8") for file in task_artifacts_dir(data, "acting").rglob("*.patch"))
    assert stored["status"] == "cancelled" and engine.cancels and not stored.get("native_capture_pending"), stored
    if ends:
        assert slept == [1.0] and stored["artifact_status"] == "ready_with_changes", stored
        assert "the session's last edit" in patch
    else:
        assert sum(slept) <= 10 and stored["artifact_status"] == "missing" and not patch, stored
        assert "a session could still be writing" in stored["artifact_error"]


@pytest.mark.parametrize("case", [
    "undecided", "deferred", "older_result", "successor_live", "retry_verdict", "cancelled", "failed", "no_parent",
    "body_candidate", "malformed_line", "malformed_decision", "unreadable_ledger", "unsearchable_ledger",
])
def test_a_finished_helpers_copy_keeps_its_term_on_anything_short_of_its_own_decided_or_closed_work(world, monkeypatch, case):
    """The old term (owner 17 Dec, 2A: a failed or cancelled helper's copy is what a person opens) for a parent still
    deciding, a decision on another result or task, and any ledger row that cannot be read, which never falls back to the
    line's closure. Each keeping case is a young copy the pass leaves unnamed, as before."""
    from tests._store_shared import seed_result
    from tests.test_child_scratch_custody import CHILD, LEAD, NEXT, _continue_lead, _decide

    repo, data, root = world
    over = case not in ("undecided", "deferred", "older_result", "successor_live")  # else the line would end the term
    fields = {"cancelled": {"status": "cancelled", "parent_decision": "cancelled"}, "failed": {"status": "failed"},
              "retry_verdict": {"status": "failed", "superseded_by": "child-2"},
              "no_parent": {"parent_task_id": "", "root_task_id": ""}}.get(case, {})
    path, row = _helper(world, lead="completed" if over else "running", **fields)
    live = (lambda _task: False) if over else (lambda task: task == (NEXT if case == "successor_live" else LEAD))
    if case == "retry_verdict":
        seed_result(data, "child-2", {"status": "completed", "parent_task_id": LEAD, "root_task_id": LEAD,
                                      "delegation_role": "subagent", "result": "the retry's"})
        _decide(data, "integrated", child="child-2")
    elif case in ("cancelled", "deferred", "malformed_line", "unreadable_ledger", "unsearchable_ledger"):
        _decide(data, {"cancelled": "irrelevant", "deferred": "deferred"}.get(case, "integrated"))
    elif case == "older_result":
        _decide(data, "integrated")
        seed_result(data, CHILD, {"status": "completed", "parent_task_id": LEAD, "root_task_id": LEAD,
                                  "delegation_role": "subagent", "result": "measured again, differently"})
    elif case == "successor_live":
        _continue_lead(data, status="running")
    elif case == "body_candidate":
        _decide(data, "integrated")
        row = {**row, "kind": "body_candidate"}
    if case == "malformed_line":
        with _ledger(data).open("ab") as ledger:
            ledger.write(b'{"kind": "decision", "task_id": "lead-1", "payload": \n')
    elif case == "malformed_decision":
        _ledger(data).parent.mkdir(parents=True, exist_ok=True)
        with _ledger(data).open("a", encoding="utf-8") as ledger:  # no rationale: the fold cannot read it as a decision
            ledger.write(json.dumps({"kind": "decision", "task_id": LEAD, "text": "", "payload": {
                "type": "child_result_disposition", "child_task_id": CHILD, "disposition": "integrated",
                "child_result_sha256": "0" * 64}}) + "\n")
    elif case == "unreadable_ledger":
        _ledger(data).unlink()
        _ledger(data).mkdir()  # the path stands, its bytes cannot be read
    elif case == "unsearchable_ledger":  # its folder cannot be searched: the ledger's stat fails, which is no absence
        from ouroboros import task_tree_ledger

        class Unsearchable:
            def stat(self):
                raise PermissionError(13, "Permission denied")

        monkeypatch.setattr(task_tree_ledger, "tree_ledger_path", lambda *_args, **_kwargs: Unsearchable())
    assert worktree_removal.early_release(row, data, live) == ()
    reasons: dict = {}
    if case != "body_candidate":
        assert _prune(world, live=live, reasons=reasons) == {"removed": 0, "kept": 1} and reasons == {}
        assert path.is_dir()


def test_a_decision_changed_between_the_read_and_the_recheck_under_custody_keeps_the_copy(world, monkeypatch):
    """The basis read before custody must be the one read again under it, from recorded facts alone: a later
    ``deferred`` on the same result while the parent runs keeps the copy, named ``changed`` for that pass."""
    from tests.test_child_scratch_custody import LEAD, _decide

    repo, data, root = world
    path, row = _helper(world)
    _decide(data, "integrated")
    real, asked = worktree_removal.early_release, []

    def read(entry, data_root, live, **options):
        basis = real(entry, data_root, live, **options)
        asked.append((options.get("recorded", False), basis[:1]))
        if not options.get("recorded"):
            _decide(data, "deferred")  # the parent changes its mind before the copy's custody is taken
        return basis

    monkeypatch.setattr(worktree_removal, "early_release", read)
    reasons: dict = {}
    assert _prune(world, live=lambda task: task == LEAD, reasons=reasons) == {"removed": 0, "kept": 1}
    assert asked == [(False, ("decided",)), (True, ())] and reasons == {str(path): "changed"} and path.is_dir()


@pytest.mark.parametrize("capture", ["none", "older", "current"])
def test_a_copy_of_uncommitted_work_ends_its_term_on_a_closed_line_only_with_a_capture_that_records_its_base(world, capture):
    """A copy cut from uncommitted work starts at a commit only its own branch holds. A capture older than the recorded
    base needs that commit when a later Continue applies it, so the copy keeps its term until then; a current one goes."""
    from ouroboros.headless import task_artifacts_dir
    from tests.test_child_scratch_custody import CHILD, LEAD

    repo, data, root = world
    path, row = _helper(world, lead="completed")
    _set(data, CHILD, target_head="f" * 40)  # the project's HEAD, which the copy's snapshot base is not
    row = next(entry for entry in sw._records(data) if entry["task_id"] == CHILD)
    if capture != "none":
        manifest = {"status": "ready_with_changes", **({"baseline_entries": {}} if capture == "current" else {})}
        (task_artifacts_dir(data, CHILD) / "workspace_patch.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert worktree_removal.early_release(row, data, lambda _task: False) == (("line", LEAD) if capture == "current" else ())
    assert _prune(world, live=lambda _task: False)["removed"] == (capture == "current") and path.exists() is (capture != "current")


def test_a_stop_ends_the_pass_between_copies(world):
    """Stop or restart ends the background pass before its next copy; the next pass takes the rest."""
    _helper(world, lead="completed")
    _helper(world, lead="completed", task="child-other")
    asked: list = []
    assert _prune(world, live=lambda _task: False, stop=lambda: bool(asked.append(1)) or len(asked) > 1)["removed"] == 1
    assert _prune(world, live=lambda _task: False)["removed"] == 1 and sw.list_worktrees(world[1]) == []
