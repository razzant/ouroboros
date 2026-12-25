"""An existing folder's preparation never waits behind another task's workspace copy, nor a copy behind another
while fewer than ``COPIES_AT_ONCE`` are being made.

Copies and new projects share one lane of the preparation generation, a few at
once; an ``external_workspace`` claim, whose resolver
only validates the folder and pins its HEAD, runs on the second lane, one at a
time with every final admission step. Admission, controls, generation close,
recovery and cleanup keep their meaning on both. Real dispatch, queue maps,
reservations, receipts and real copies held at their snapshot step.
"""
from __future__ import annotations

import collections
import contextlib
import os
import pathlib
import threading
import time

import pytest

from ouroboros import subagent_worktrees as trees
from ouroboros.task_results import STATUS_REQUESTED, STATUS_SCHEDULED
from supervisor import events_subagent_admission as admission
from supervisor import queue
from supervisor import workspace_preparation as prep
from tests.test_workspace_preparation import _WAIT_SEC, spy_provisions
from tests.test_workspace_preparation import env as env
from tests._workspace_git import git, seeded_repository


_COPY_THREAD, _VALIDATION_THREAD = "workspace-preparation", "workspace-preparation-validation"


def wait_for(predicate, what):
    deadline = time.monotonic() + _WAIT_SEC
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(f"timed out waiting for {what}")


def held_validation(monkeypatch, env):
    """Hold every external_workspace resolver at its HEAD read until released."""
    reached, release, executors = threading.Event(), threading.Event(), []
    real_head = admission._external_workspace_head

    def head(path):
        executors.append((threading.current_thread().name, env.gen.on_executor()))
        reached.set()
        assert release.wait(_WAIT_SEC)
        return real_head(path)

    monkeypatch.setattr(admission, "_external_workspace_head", head)
    return reached, release, executors


def test_existing_folder_is_admitted_while_another_task_copy_waits(env, monkeypatch):
    calls = spy_provisions(monkeypatch)
    with env.copy_blocked():
        assert env.dispatch_returns(env.request("slowcopy", root="slow-root"))
        env.wait_phase("slowcopy", "copying")
        assert env.dispatch_returns(env.readonly("readcontrol"))  # a readonly request rides the admission lane
        wait_for(lambda: env.phase("readcontrol") == "admitted", "the readonly child's admission")
        assert env.pending_ids() == ["readcontrol"] and env.row("readcontrol")["status"] == STATUS_SCHEDULED
        assert env.dispatch_returns(env.request("existing", root="fast-root", surface="external_workspace"))
        # The receipt (SCHEDULED, ``admitting``) precedes the put, which retires the marker to ``admitted``.
        wait_for(lambda: env.phase("existing") == "admitted", "the existing folder's admission")
        row = env.row("existing")
        assert row["workspace_preparation"]["phase"] == "admitted"
        assert row["workspace_root"] == str(env.source.resolve()) and "resource" not in row["workspace_preparation"]
        assert env.row("slowcopy")["status"] == STATUS_REQUESTED and env.phase("slowcopy") == "copying"
        assert env.pending_ids() == ["readcontrol", "existing"]
    assert env.gen.wait_idle(_WAIT_SEC)
    assert calls == ["slowcopy"]
    assert sorted(env.pending_ids()) == ["existing", "readcontrol", "slowcopy"]  # each admitted exactly once
    assert all(env.row(tid)["status"] == STATUS_SCHEDULED for tid in ("existing", "readcontrol", "slowcopy"))
    assert queue.ADMISSION_RESERVATIONS == {} and not prep._LIVE


def held_copies(monkeypatch):
    """Hold each task's copy where it starts until its own gate opens; ``started`` lists them in that order."""
    started, gates, real = [], collections.defaultdict(threading.Event), trees.provision_worktree

    def provision(**kwargs):
        started.append(kwargs["task_id"])
        assert gates[kwargs["task_id"]].wait(_WAIT_SEC), "a held copy was never released"
        return real(**kwargs)

    monkeypatch.setattr(trees, "provision_worktree", provision)
    return started, gates


def test_copies_run_side_by_side_up_to_the_limit_and_the_rest_wait_in_arrival_order(env, monkeypatch):
    """A limit of two, four orders: two copies at once, then the third order as the first copy ends, the fourth last.
    A Stop, a Pause and a refusal meanwhile reach only their own copy; each other child is admitted once."""
    from ouroboros import cancel_intents
    from supervisor import workers
    from supervisor.events_budget import _set_root_budget_pause_locked

    env.gen._width[prep.COPY_LANE] = 2
    monkeypatch.setattr(workers, "WORKERS", {})
    started, gates = held_copies(monkeypatch)
    try:
        for tid in ("one", "two", "three", "four"):
            assert env.dispatch_returns(env.request(tid, root=f"r-{tid}"))
        wait_for(lambda: len(started) == 2, "two copies at once")
        assert sorted(started) == ["one", "two"] and env.phase("three") is None and env.phase("four") is None
        cancel_intents.request_cancel(env.data, "one", reason="owner Stop", source="test")
        queue.cancel_task_custody("one")
        with queue._queue_lock:
            _set_root_budget_pause_locked("r-two", {"cause": "owner_pause", "fence_id": "pause-1"})
        gates["one"].set()
        wait_for(lambda: len(started) == 3, "the third order to take the freed place")
        assert started[2] == "three" and env.phase("four") is None
        gates["three"].set()
        wait_for(lambda: len(started) == 4, "the fourth order")
        gates["two"].set()
    finally:
        for tid in ("one", "two", "three", "four"):
            gates[tid].set()
    assert env.gen.wait_idle(_WAIT_SEC)
    assert env.row("one")["status"] == "cancelled" and env.row("two")["reason_code"] == "root_owner_paused"
    assert sorted(env.pending_ids()) == ["four", "three"] and queue.ADMISSION_RESERVATIONS == {} and not prep._LIVE
    assert sorted(entry["task_id"] for entry in trees.list_worktrees()) == ["four", "three"]


def test_closing_while_copies_run_side_by_side_lets_them_return_and_admits_nothing(env, monkeypatch):
    env.gen._width[prep.COPY_LANE] = 2
    started, gates = held_copies(monkeypatch)
    try:
        for tid in ("one", "two", "three"):
            assert env.dispatch_returns(env.request(tid, root=f"r-{tid}"))
        wait_for(lambda: len(started) == 2, "two copies at once")
        prep.close_generation(env.gen)
    finally:
        for tid in ("one", "two", "three"):
            gates[tid].set()
    assert env.gen.wait_idle(_WAIT_SEC)
    assert sorted(started) == ["one", "two"] and env.pending_ids() == [] and not trees.list_worktrees()
    assert {env.row(tid)["reason_code"] for tid in ("one", "two", "three")} == {prep.INTERRUPTED_BY_GENERATION_EXIT}


def test_a_copy_thread_that_cannot_start_beside_a_running_one_leaves_the_order_to_it(env, monkeypatch):
    real_start, starts = threading.Thread.start, []

    def start(thread):
        if thread.name == _COPY_THREAD:
            starts.append(thread)
            if len(starts) == 2:
                raise OSError("thread start failed")
        return real_start(thread)

    monkeypatch.setattr(threading.Thread, "start", start)
    env.gen._width[prep.COPY_LANE] = 2
    started, gates = held_copies(monkeypatch)
    try:
        assert env.dispatch_returns(env.request("one", root="r1")) and env.dispatch_returns(env.request("two", root="r2"))
        gates["one"].set()
        wait_for(lambda: started == ["one", "two"], "the running thread to take the second order")
    finally:
        gates["one"].set(), gates["two"].set()
    assert env.gen.wait_idle(_WAIT_SEC)
    assert sorted(env.pending_ids()) == ["one", "two"]


@pytest.mark.parametrize("admission_thread", ["runs", "cannot_start"])
def test_two_copies_ending_together_share_out_one_child_slot(env, monkeypatch, admission_thread):
    """The parent may have one child and two copies end at once: one is admitted, the other is refused and only its own
    copy goes, also when the admission lane's thread cannot start and each copy's thread runs its own final step."""
    from ouroboros.contracts.task_contract import build_task_contract
    from ouroboros.task_results import write_task_result
    from supervisor import events_schedule_task as schedule

    write_task_result(env.data, "parent", "running", delegation_role="root", root_task_id="root",
                      task_contract=build_task_contract({"delegation_budget": {"max_children": 1}}))
    if admission_thread == "cannot_start":
        real_start = threading.Thread.start

        def start(thread):
            if thread.name == _VALIDATION_THREAD:
                raise OSError("thread start failed")
            return real_start(thread)

        monkeypatch.setattr(threading.Thread, "start", start)
    counted, both, real_count = [], threading.Barrier(2), schedule._direct_child_count

    def count(*args, **kwargs):
        found = real_count(*args, **kwargs)
        counted.append(found)
        with contextlib.suppress(threading.BrokenBarrierError):  # each early count, then each final one, together
            both.wait(_WAIT_SEC if len(counted) <= 2 else 1)
        return found

    monkeypatch.setattr(schedule, "_direct_child_count", count)
    env.gen._width[prep.COPY_LANE] = 2
    assert env.dispatch_returns(env.request("one")) and env.dispatch_returns(env.request("two"))
    assert env.gen.wait_idle(_WAIT_SEC)
    assert counted[:2] == [0, 0], "both copies passed the early check"
    [admitted] = env.pending_ids()
    [refused] = {"one", "two"} - {admitted}
    assert env.row(refused)["reason_code"] == "delegation_rights_max_children"
    assert env.row(refused)["admission_outcome"] == "never_admitted"
    assert [entry["task_id"] for entry in trees.list_worktrees()] == [admitted]
    assert pathlib.Path(env.row(admitted)["workspace_root"]).is_dir()


def test_each_surface_runs_on_its_lane(env, monkeypatch):
    seen = {}
    real = prep._transition

    def transition(drive_root, task_id, token, marker, *, expected):
        if marker["phase"] in {"copying", "admitting"}:
            seen.setdefault(task_id, set()).add((marker["phase"], threading.current_thread().name))
        return real(drive_root, task_id, token, marker, expected=expected)

    monkeypatch.setattr(prep, "_transition", transition)
    for tid, surface in (("copy1", "self_worktree"), ("gen1", "genesis"), ("ext1", "external_workspace")):
        assert env.dispatch_returns(env.request(tid, root=f"r-{tid}", surface=surface))
        assert env.gen.wait_idle(_WAIT_SEC)  # one at a time
    assert env.dispatch_returns(env.readonly("ro1")) and env.gen.wait_idle(_WAIT_SEC)
    # Copies stay on the copy lane; every admission step (the ``admitting`` boundary, the receipt, the
    # put) runs on the admission lane, an existing folder's validation and a readonly child included.
    assert seen == {"copy1": {("copying", _COPY_THREAD), ("admitting", _VALIDATION_THREAD)},
                    "gen1": {("copying", _COPY_THREAD), ("admitting", _VALIDATION_THREAD)},
                    "ext1": {("copying", _VALIDATION_THREAD), ("admitting", _VALIDATION_THREAD)},
                    "ro1": {("admitting", _VALIDATION_THREAD)}}
    assert all(env.row(tid)["status"] == STATUS_SCHEDULED for tid in seen)


def test_closing_the_generation_settles_both_lanes_and_admits_nothing(env, monkeypatch):
    env.gen._width[prep.COPY_LANE] = 1  # one copy at a time: the next order waits its turn
    calls = spy_provisions(monkeypatch)
    reached, release, executors = held_validation(monkeypatch, env)
    try:
        with env.copy_blocked():
            assert env.dispatch_returns(env.request("copy1", root="r1"))
            env.wait_phase("copy1", "copying")
            assert env.dispatch_returns(env.request("copy2", root="r2"))
            assert env.dispatch_returns(env.request("ext1", root="r3", surface="external_workspace"))
            assert reached.wait(_WAIT_SEC), "the existing folder waited behind the held copy"
            assert env.dispatch_returns(env.request("ext2", root="r4", surface="external_workspace"))
            # Queued behind a lane's running job: claimed in memory, nothing written yet.
            assert env.phase("copy2") is None and env.phase("ext2") is None
            assert sorted(claim.task_id for claim in prep._LIVE.values()) == ["copy1", "copy2", "ext1", "ext2"]
            assert executors == [(_VALIDATION_THREAD, True)] and not env.gen.on_executor()
            assert sorted(prep.recover_interrupted_preparations(env.data)["live"]) == ["copy1", "copy2", "ext1", "ext2"]
            prep.close_generation(env.gen)
            release.set()
            wait_for(lambda: not any(claim.task_id.startswith("ext") for claim in prep._LIVE.values()),
                     "the validation lane to settle while the copy is still held")
            assert env.phase("copy1") == "copying"
    finally:
        release.set()
    assert env.gen.wait_idle(_WAIT_SEC)
    assert calls == ["copy1"] and len(executors) == 1  # no queued claim of either lane started its resolver
    for tid in ("copy1", "copy2", "ext1", "ext2"):
        row = env.row(tid)
        assert row["status"] == "failed" and row["reason_code"] == "preparation_interrupted_by_generation_exit"
        assert row["admission_outcome"] == "never_admitted"
    assert env.pending_ids() == [] and queue.ADMISSION_RESERVATIONS == {} and not trees.list_worktrees()
    assert not any(env.gen._threads.values()) and not any(env.gen._jobs.values())


def test_stop_during_existing_folder_validation_beside_a_held_copy_is_never_admitted(env, monkeypatch):
    from ouroboros import cancel_intents
    from supervisor import workers

    monkeypatch.setattr(workers, "WORKERS", {})
    reached, release, _executors = held_validation(monkeypatch, env)
    try:
        with env.copy_blocked():
            assert env.dispatch_returns(env.request("copy1", root="r1"))
            env.wait_phase("copy1", "copying")
            assert env.dispatch_returns(env.request("stopext", root="r2", surface="external_workspace"))
            assert reached.wait(_WAIT_SEC)
            cancel_intents.request_cancel(env.data, "stopext", reason="owner Stop", source="test")
            queue.cancel_task_custody("stopext")
            release.set()
            wait_for(lambda: not any(claim.task_id == "stopext" for claim in prep._LIVE.values()),
                     "the stopped validation to end")
            assert env.row("stopext")["status"] == "cancelled" and "stopext" not in env.pending_ids()
    finally:
        release.set()
    assert env.gen.wait_idle(_WAIT_SEC)
    row = env.row("stopext")
    assert row["status"] == "cancelled" and "admission_outcome" not in row  # never overwritten
    assert env.pending_ids() == ["copy1"] and env.row("copy1")["status"] == STATUS_SCHEDULED
    assert queue.ADMISSION_RESERVATIONS == {}


def test_validation_lane_that_cannot_start_refuses_only_its_own_request(env, monkeypatch):
    real_start = threading.Thread.start

    def cannot_start(thread):
        if thread.name == _VALIDATION_THREAD:
            raise OSError("thread start failed")
        return real_start(thread)

    monkeypatch.setattr(threading.Thread, "start", cannot_start)
    assert env.dispatch_returns(env.request("ext1", root="r1", surface="external_workspace"))
    assert env.dispatch_returns(env.request("copy1", root="r2"))
    assert env.gen.wait_idle(_WAIT_SEC)
    row = env.row("ext1")
    assert row["status"] == "failed" and row["reason_code"] == "preparation_executor_unavailable"
    assert row["admission_outcome"] == "never_admitted"
    assert env.pending_ids() == ["copy1"] and env.row("copy1")["status"] == STATUS_SCHEDULED


def test_stop_while_a_task_copy_is_still_provisioning_frees_it_only_after_it_returns(env, monkeypatch):
    from ouroboros import cancel_intents
    from supervisor import workers

    monkeypatch.setattr(workers, "WORKERS", {})
    parked, release = threading.Event(), threading.Event()
    real_check_out = trees._check_out

    def park_after_checkout(*args, **kwargs):
        real_check_out(*args, **kwargs)
        parked.set()  # recorded and checked out; provisioning has not returned
        assert release.wait(_WAIT_SEC)

    monkeypatch.setattr(trees, "_check_out", park_after_checkout)
    try:
        assert env.dispatch_returns(env.request("half1"))
        assert parked.wait(_WAIT_SEC)
        [entry] = [row for row in trees.list_worktrees() if row.get("task_id") == "half1"]
        copy = pathlib.Path(entry["path"])
        assert (copy / "a.txt").read_bytes() == b"base\n"  # the files are there; the copy is not ready
        assert env.row("half1")["status"] == STATUS_REQUESTED and env.phase("half1") == "copying"
        assert "half1" not in env.pending_ids()
        assert prep.recover_interrupted_preparations(env.data)["live"] == ["half1"]
        assert trees.prune_orphans()["removed"] == 0 and copy.is_dir()  # retention keeps a live copy
        cancel_intents.request_cancel(env.data, "half1", reason="owner Stop", source="test")
        queue.cancel_task_custody("half1")
        assert copy.is_dir()  # Stop never deletes a copy that has not returned
    finally:
        release.set()
    assert env.gen.wait_idle(_WAIT_SEC)
    row = env.row("half1")
    assert row["status"] == "cancelled" and row["workspace_preparation"]["phase"] == "copying"
    assert "half1" not in env.pending_ids() and queue.ADMISSION_RESERVATIONS == {}
    assert not copy.exists() and not [e for e in trees.list_worktrees() if e.get("task_id") == "half1"]


def _overlapping_sources(tmp_path):
    """A data drive inside a runtime folder, a Git copy kept in the scheduling task's own task drive there (the C11
    shape), the system repository and an ordinary folder."""
    runtime, repo, outside = tmp_path / "runtime", tmp_path / "repo", tmp_path / "work"
    data = runtime / "data"
    copy_ = seeded_repository(data / "task_drives" / "parent" / "candidate", {"a.txt": b"base\n"})
    for folder in (repo, outside):
        folder.mkdir(parents=True)
    return runtime, data, copy_, repo, outside


def test_a_worktree_child_copies_from_its_works_own_task_drive_and_other_writers_in_runtime_data_stay_refused(
        tmp_path, monkeypatch):
    """A worktree child's copy source may lie in the scheduling work's own task drive, where a folderless root keeps its
    whole code copy (C11, 27.11: three fixers were refused there): its copy is written outside runtime data and the
    source's HEAD, index and status stay as they were; a parent on its own prepared drive copies from that drive's
    ``task_drives/<id>`` (its running row), and a linked worktree of a repository outside runtime data is admitted
    there too. Every other writing source in runtime data is still refused at the same seam and hears what works, worded
    for the guard's own geometry and carried by its typed reason (Astra rev1 C2): the same copy scheduled by another
    task, the canonical counterpart of a prepared parent's drive, a folder in the own drive whose ``gitdir:`` names
    another task's repository (its Git records would land there), a child working in place in it, a folder holding the
    drive. An address the validator cannot resolve keeps its structured refusal, surrounding spaces keep the hint, a
    source overlapping the system repository keeps its plain refusal, and an ordinary folder outside both is admitted."""
    from types import SimpleNamespace

    from ouroboros import work_domain, workspace_admission
    from ouroboros.workspace_admission import WorkspaceRootError, validate_workspace_root

    runtime, data, copy_, repo, outside = _overlapping_sources(tmp_path)
    for name, value in (("OUROBOROS_DATA_DIR", data), ("OUROBOROS_SUBAGENT_WORKTREE_ROOT", tmp_path / "copies"),
                        ("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "1")):
        monkeypatch.setenv(name, str(value))
    prepared = data / "state" / "headless_tasks" / "forked" / "data"
    ctx = SimpleNamespace(REPO_DIR=repo, DRIVE_ROOT=data, RUNNING={"forked": {"task": {"child_drive_root": str(prepared)}}})

    def admit(surface, path, parent="parent"):
        return admission._resolve_subagent_constraint(
            ctx, tid=f"child-of-{parent}-{pathlib.Path(path).name}", requested_constraint={
                "mode": "acting_subagent", "surface": surface,
                "write_root": path if surface == "external_workspace" else ""},
            workspace_root=path if surface == "self_worktree" else "", workspace_mode="", base_sha="",
            parent_task_id=parent)

    def state():
        return git(copy_, "rev-parse", "HEAD"), (copy_ / ".git" / "index").read_bytes(), git(copy_, "status", "--porcelain")

    before = state()
    _constraint, folder, mode, error = admit("self_worktree", str(copy_))  # the C11 fixers' own path, by its own root
    assert (error, mode) == ("", "self_worktree") and (pathlib.Path(folder) / "a.txt").read_bytes() == b"base\n"
    assert not pathlib.Path(folder).resolve().is_relative_to(data.resolve())  # the child writes outside runtime data
    assert state() == before
    (copy_ / "part").mkdir()  # a folder of that clone is refused with the clone's root, admitted above as a source
    inner = admit("self_worktree", str(copy_ / "part"))[3]
    assert f"workspace_root={copy_.resolve()}, with the subfolder named" in inner and "no writing child takes it" not in inner
    forked = seeded_repository(prepared / "task_drives" / "forked" / "candidate", {"a.txt": b"base\n"})
    assert admit("self_worktree", str(forked), parent="forked")[3] == ""  # its own drive, as its tools address it
    counterpart = seeded_repository(data / "task_drives" / "forked" / "candidate", {"a.txt": b"base\n"})
    assert f"own task drive ({prepared / 'task_drives' / 'forked'})" in admit("self_worktree", str(counterpart), "forked")[3]
    project = seeded_repository(tmp_path / "project", {"a.txt": b"base\n"})
    linked = data / "task_drives" / "parent" / "linked"
    git(project, "worktree", "add", "-q", "--detach", str(linked))
    assert admit("self_worktree", str(linked))[3] == ""  # its Git store is outside runtime data, as any outside source
    other = seeded_repository(data / "task_drives" / "other" / "repo", {"a.txt": b"other\n"})
    spoof = data / "task_drives" / "parent" / "spoof"
    spoof.mkdir()
    (spoof / ".git").write_text(f"gitdir: {other / '.git'}\n", encoding="utf-8")
    foreign = admit("self_worktree", str(spoof))[3]
    assert "keeps its Git directory" in foreign and "since preparing the copy writes the child's Git records" in foreign
    assert "clone the repository into that drive (a clone has its own Git store" in foreign
    assert git(other, "for-each-ref", "--format=%(refname)", "refs/heads/subagent/") == b""  # nothing reached it
    own = data / "task_drives" / "parent"  # read as the copy primitive reads them: a hook-started service's GIT_DIR
    monkeypatch.setenv("GIT_DIR", str(project / ".git"))  # names another repository, never this source's own
    with pytest.raises(WorkspaceRootError, match="keeps its Git directory"):
        validate_workspace_root(spoof, system_repo_dir=repo, drive_root=data, copy_source_area=own)
    assert validate_workspace_root(copy_, system_repo_dir=repo, drive_root=data, copy_source_area=own) == copy_.resolve()
    monkeypatch.delenv("GIT_DIR")
    tricky = data / "task_drives" / "parent" / "a\u2028b"  # a line separator in a name must not hide the common dir
    (tricky / "admin").mkdir(parents=True)
    (tricky / "admin" / "HEAD").write_text("ref: refs/heads/master\n", encoding="utf-8")
    (tricky / "admin" / "commondir").write_text(f"{other / '.git'}\n", encoding="utf-8")
    (tricky / "wt").mkdir()
    (tricky / "wt" / ".git").write_text("gitdir: ../admin\n", encoding="utf-8")
    tricky_refusal = admit("self_worktree", str(tricky / "wt"))[3]  # Windows' root probe reads Git's answer in its
    assert ("keeps its Git directory" if os.name != "nt" else "invalid external workspace") in tricky_refusal  # locale
    assert git(other, "for-each-ref", "--format=%(refname)", "refs/heads/subagent/") == b""
    elsewhere = admit("self_worktree", str(copy_), parent="other")[3]  # the same copy, another task's own drive
    assert ("overlap the Ouroboros data drive. In runtime data a worktree child copies only from this work's own task "
            f"drive ({data / 'task_drives' / 'other'})") in elsewhere and "input_files" in elsewhere
    assert "writes the child's Git records (a worktree entry, a branch, the snapshot commit)" in elsewhere
    orphan = admit("self_worktree", str(copy_), parent="../x")[3]  # no parent work whose own drive answers
    assert "this child has no parent work whose drive answers: start it from a Git copy outside runtime data" in orphan
    with monkeypatch.context() as patched:  # the container resolves a work path, never the service
        patched.setattr(work_domain, "is_work", lambda path: str(path) == "/work/repo")
        patched.setattr(workspace_admission, "folders_overlap", lambda *_a: pytest.fail("a work path resolved here"))
        assert admission._copy_source_area(ctx, "/work/repo", "parent") == ""
    in_place = admit("external_workspace", str(copy_))[3]  # a child writing the root's own copy itself
    assert "overlap the Ouroboros data drive. A child working in place writes this folder itself" in in_place
    assert "write_surface='self_worktree'" in in_place and "input_files" in in_place
    nul = admit("external_workspace", f"{tmp_path}/bad\x00name")[3]  # the exception's own words differ by Python and OS
    assert nul.startswith("Subagent rejected: invalid external workspace: ") and "null" in nul and "input_files" not in nul
    spaced = admission._validate_external_workspace(ctx, f"  {copy_}  ")  # the validator strips them: so does the hint
    assert spaced == in_place == admission._validate_external_workspace(ctx, str(copy_))
    around = admit("external_workspace", str(runtime))[3]
    assert "overlap the Ouroboros data drive. A folder that holds runtime data" in around and "input_files" in around
    assert "prepare_self_change" in around
    assert "A folder that holds runtime data" in admit("self_worktree", str(runtime))[3]  # it holds the own drive too
    assert admit("external_workspace", str(repo / "sub"))[3] == (
        "Subagent rejected: invalid external workspace: workspace_root must not overlap the Ouroboros system repo")
    assert admit("external_workspace", str(outside))[3] == ""


def test_a_delegated_writer_hears_what_works_and_an_investigation_keeps_its_readonly_repair(tmp_path):
    """The delegated folder entry refuses the same sources with the same words for a writer, in the guard's own
    geometry; an evidence-only investigation keeps its one repair, the explicit readonly lowering. Each is a folder
    its validation refused, so the refused start says its working folder was not prepared, an investigation's too."""
    import json
    from types import SimpleNamespace

    from ouroboros.delegate_directory import directory_execution_refusal, prepare_directory_execution
    from ouroboros.workspace_admission import WorkspaceRootError

    runtime, data, _copy, repo, _outside = _overlapping_sources(tmp_path)
    copy_ = data / "task_drives" / "parent" / "plain"  # an ordinary folder: the delegated entry's own case
    copy_.mkdir()
    ctx = SimpleNamespace(repo_dir=repo, drive_root=data, budget_drive_root=data)

    def refusal(path, *, investigation=False):
        with pytest.raises(WorkspaceRootError) as refused:
            prepare_directory_execution(ctx, None, str(path), SimpleNamespace(mode="execute", investigation=investigation),
                                        None, None)
        assert json.loads(directory_execution_refusal(refused.value).text)["workspace_unprepared"] is True, path
        return str(refused.value)

    assert refusal(f" {copy_} ") == refusal(copy_) and "input_files" in refusal(copy_)
    assert refusal(runtime) != refusal(copy_)  # its own geometry: a folder holding the drive is not a copy kept in it
    assert refusal(copy_).startswith("workspace_root must not overlap the Ouroboros data drive. A delegated writer's "
                                     "results land in this folder")
    assert refusal(runtime).startswith("workspace_root must not overlap the Ouroboros data drive. A folder that holds")
    assert refusal(copy_, investigation=True) == (
        "workspace_root must not overlap the Ouroboros data drive; an evidence-only investigation has no private copy "
        "for this folder, so lower this call with access='readonly' to read it in place")
    assert refusal(repo / "sub") == "workspace_root must not overlap the Ouroboros system repo"
