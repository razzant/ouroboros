"""Tests for Fork 2A residual custody, adopt-first recovery, maintenance order, worktree locks, and store switches."""

from __future__ import annotations

import json
import os
import subprocess
import time
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import (
    artifacts,
    body_candidate,
    drive_pruning,
    headless,
    maintenance,
    observability,
    preflight_runner,
    review_checking,
    review_checking_prune as rcp,
    saved_state_retirement as ssr,
    store_switch,
    subagent_worktrees as sw,
    task_custody,
    task_source_export as tse,
    task_source_store as tss,
    task_source_views as tsv,
    test_environment,
    test_evidence,
    workspace_residual as wr,
    worktree_removal,
)
from ouroboros.store import open_store
from ouroboros.task_results import load_task_result
from tests._store_shared import remove_store_tree, seed_result
from tests.test_storage_free import _init_repo


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True, text=True).stdout


def _taskless_preflight(data):
    return {"task_keep": {"root": str(data.resolve()), "task_id": None}}


def test_adopt_first_recovers_unadopted_child_drive_and_respects_budget(tmp_path):
    canonical = tmp_path / "data"
    canonical.mkdir()
    tid = "task-adopt-009a"
    child_drive = canonical / "task_drives" / tid
    child_drive.mkdir(parents=True)

    seed_result(canonical, tid, {"id": tid, "task_id": tid, "status": "completed", "result": ""})
    seed_result(child_drive, tid, {
        "id": tid, "task_id": tid, "status": "completed", "result": "ADOPTED_FROM_CHILD_009A",
        "artifacts": [],
    })

    # Exhausted budget yields transient adoption_deferred (never permanent child_result_unadopted).
    exhausted = task_custody.settle_child_drive(
        canonical, tid, child_drive, live=lambda _t: False,
        adopt_budget={"attempts": 10, "limit": 10, "deadline": time.monotonic() + 30.0},
    )
    assert exhausted["status"] == "retained" and exhausted["reason"] == "adoption_deferred"
    assert "adoption_deferred" in task_custody.TRANSIENT_RETENTIONS

    # With budget available, settle_child_drive auto-adopts, verifies canonical answer, and removes child drive.
    settled = task_custody.settle_child_drive(
        canonical, tid, child_drive, live=lambda _t: False,
        adopt_budget={"attempts": 0, "limit": 10, "deadline": time.monotonic() + 30.0},
    )
    assert settled["status"] == "removed", settled
    assert (load_task_result(canonical, tid) or {}).get("result") == "ADOPTED_FROM_CHILD_009A"


def test_eleven_unadopted_drives_adopt_across_two_passes(tmp_path, monkeypatch):
    monkeypatch.setattr(drive_pruning, "_ADOPT_PER_PASS_LIMIT", 10)
    canonical = tmp_path / "data"
    canonical.mkdir()
    for i in range(11):
        tid = f"task-batch-{i:02d}"
        drive = canonical / "task_drives" / tid
        drive.mkdir(parents=True)
        seed_result(canonical, tid, {"id": tid, "task_id": tid, "status": "completed", "result": ""})
        seed_result(drive, tid, {"id": tid, "task_id": tid, "status": "completed", "result": f"ANS-{i}", "artifacts": []})

    first = headless.prune_task_drives(canonical, live=lambda _t: False, retention_days=0)
    assert len(first["pruned"]) == 10
    second = headless.prune_task_drives(canonical, live=lambda _t: False, retention_days=0)
    assert len(second["pruned"]) == 1
    assert (load_task_result(canonical, "task-batch-10") or {}).get("result") == "ANS-10"


def test_a_drive_whose_adoption_the_pass_never_reached_starts_the_next_pass(tmp_path, monkeypatch):
    """A budget wider than the backlog once wrapped the carried cursor past every drive the pass's adoption allowance
    never reached: with the first publishers busy on every pass, later finished helpers waited forever (review, 18.12).
    Such drives are carried in the layout's rest, and the next pass begins with them, while its allowance is whole."""
    monkeypatch.setattr(drive_pruning, "_ADOPT_PER_PASS_LIMIT", 3)
    canonical = tmp_path / "data"
    canonical.mkdir()
    for i in range(5):
        tid = f"task-wrap-{i:02d}"
        drive = canonical / "task_drives" / tid
        drive.mkdir(parents=True)
        seed_result(canonical, tid, {"id": tid, "task_id": tid, "status": "completed", "result": ""})
        seed_result(drive, tid, {"id": tid, "task_id": tid, "status": "completed", "result": f"ANS-{i}", "artifacts": []})
    real, begun = headless.adopt_child_drive, []

    def busy_publishers(root, drive, task_id, **kwargs):
        begun.append(task_id)
        if task_id in {"task-wrap-00", "task-wrap-01", "task-wrap-02"}:
            raise task_custody.CustodyBusy("another publisher holds the custody lock")
        return real(root, drive, task_id, **kwargs)

    monkeypatch.setattr(headless, "adopt_child_drive", busy_publishers)
    after, pruned, rest, carried = "", [], {}, []
    for _pass in range(3):  # the cursor and the rest go from pass to pass, as the server's pass keeps them on its job row
        report = headless.prune_task_drives(canonical, live=lambda _t: False, retention_days=0,
                                            budget=drive_pruning.DRIVE_SETTLEMENTS_PER_PASS, after=after, rest=rest)
        after = report["cursor"]
        pruned += [row["task_id"] for row in report["pruned"]]
        carried.append(rest.get("untried_adoptions"))
    assert sorted(pruned) == ["task-wrap-03", "task-wrap-04"]
    assert (load_task_result(canonical, "task-wrap-04") or {}).get("result") == "ANS-4"
    assert carried == [["task-wrap-03", "task-wrap-04"], ["task-wrap-01", "task-wrap-02"], None]
    assert begun[3:5] == ["task-wrap-03", "task-wrap-04"], "the second pass begins with the drives the first never reached"


def test_a_pass_whose_adoption_allowance_ran_out_before_its_first_settlement_still_moves_on(tmp_path, monkeypatch):
    """An allowance spent before the pass's first settlement (here every adoption finds it so) must not pin the pass
    to one window, or a healthy drive beyond one budget never gets its turn (review, 18.12). The drives it cannot try
    are carried, within one budget of names; a carried turn that finds the allowance spent costs one attempt, and the
    walk moves on with the rest of the budget: it reaches the healthy drive in the third pass (the cursor that stepped
    back to the untried drive reached it in the fourth)."""
    monkeypatch.setattr(drive_pruning, "_ADOPT_PER_PASS_LIMIT", 0)  # every adoption finds the allowance spent
    canonical = tmp_path / "data"
    canonical.mkdir()
    for i in range(5):
        tid = f"task-spent-{i:02d}"
        drive = canonical / "task_drives" / tid
        drive.mkdir(parents=True)
        seed_result(canonical, tid, {"id": tid, "task_id": tid, "status": "completed", "result": ""})
        seed_result(drive, tid, {"id": tid, "task_id": tid, "status": "completed", "result": f"ANS-{i}", "artifacts": []})
    tail = "task-spent-05"  # its answer is already in the canonical store: it needs no adoption
    (canonical / "task_drives" / tail).mkdir(parents=True)
    seed_result(canonical, tail, {"id": tail, "task_id": tail, "status": "completed", "result": "ANS-5"})
    after, pruned, rest, reached = "", [], {}, []
    for number in range(1, 7):
        report = headless.prune_task_drives(canonical, live=lambda _t: False, retention_days=0, budget=3, after=after,
                                            rest=rest)
        after = report["cursor"]
        pruned += [row["task_id"] for row in report["pruned"]]
        reached += [number] * len(report["pruned"])
        assert rest["untried_adoptions"][0] == "task-spent-00" and len(rest["untried_adoptions"]) <= 3, rest
    assert pruned == [tail] and reached == [3]


def test_slow_selection_spends_no_adoption_allowance_and_a_spent_allowance_still_ends_the_adoptions(tmp_path, monkeypatch):
    """The allowance is charged from the first adoption a pass begins. Selection that outlasts it (the listing takes
    31 s on the gate's clock) leaves the first drive's adoption begun: charged from the start of the pass, a layout
    slow to select had every adoption of every pass refused untried. The bound stands: once a settlement has outlasted
    the allowance the pass begins no further adoption, and the drives it left untried begin the next passes."""
    canonical = tmp_path / "data"
    canonical.mkdir()
    for i in range(3):
        tid = f"task-slow-{i:02d}"
        drive = canonical / "task_drives" / tid
        drive.mkdir(parents=True)
        seed_result(canonical, tid, {"id": tid, "task_id": tid, "status": "completed", "result": ""})
        seed_result(drive, tid, {"id": tid, "task_id": tid, "status": "completed", "result": f"ANS-{i}", "artifacts": []})
    ahead = [0.0]  # the seconds the adoption gate's clock runs ahead of the real one
    monkeypatch.setattr(wr, "time", SimpleNamespace(monotonic=lambda: time.monotonic() + ahead[0]))
    listing, settle, adopt, begun = drive_pruning._drive_names, task_custody.settle_child_drive, headless.adopt_child_drive, []

    def slow_listing(base):
        ahead[0] += 31.0
        return listing(base)

    def slow_settlement(*args, **kwargs):
        outcome = settle(*args, **kwargs)
        ahead[0] += 31.0
        return outcome

    def counted_adoption(root, drive, task_id, **kwargs):
        begun.append(task_id)
        return adopt(root, drive, task_id, **kwargs)

    monkeypatch.setattr(drive_pruning, "_drive_names", slow_listing)
    monkeypatch.setattr(task_custody, "settle_child_drive", slow_settlement)
    monkeypatch.setattr(headless, "adopt_child_drive", counted_adoption)
    after, rest, passes = "", {}, []
    for _pass in range(3):
        report = headless.prune_task_drives(canonical, live=lambda _t: False, retention_days=0,
                                            budget=drive_pruning.DRIVE_SETTLEMENTS_PER_PASS, after=after, rest=rest)
        after = report["cursor"]
        passes.append((list(begun), [row["task_id"] for row in report["pruned"]], rest.get("untried_adoptions")))
    first, second, third = "task-slow-00", "task-slow-01", "task-slow-02"
    assert passes[0] == ([first], [first], [second, third]), "slow selection cost the first adoption, or the bound is gone"
    assert passes[1] == ([first, second], [second], [third]) and passes[2] == ([first, second, third], [third], None)
    assert (load_task_result(canonical, third) or {}).get("result") == "ANS-2"


def test_a_carried_drive_leaves_with_its_folder_its_try_or_its_eligibility(tmp_path, monkeypatch):
    """What a pass carries is the drives whose adoption it did not try, one budget of names at most. A carried drive
    whose folder is gone, whose row is at work again or young again, or whose adoption the next pass tries (here it
    meets a busy publisher: the outcome does not matter) is carried no longer; one the pass again cannot try is.
    A generation that closes inside a carried drive's settlement leaves it its place only while its adoption was not
    begun: a begun one was tried, whatever cut it off. The drives behind it stay carried either way."""
    monkeypatch.setattr(drive_pruning, "_ADOPT_PER_PASS_LIMIT", 0)  # the first pass can try no adoption
    canonical = tmp_path / "data"
    canonical.mkdir()
    names = [f"task-carried-{i:02d}" for i in range(6)]
    for tid in names:
        drive = canonical / "task_drives" / tid
        drive.mkdir(parents=True)
        seed_result(canonical, tid, {"id": tid, "task_id": tid, "status": "completed", "result": ""})
        seed_result(drive, tid, {"id": tid, "task_id": tid, "status": "completed", "result": "ANS", "artifacts": []})
    rest: dict = {}

    def one_pass(after, **stopping):
        return headless.prune_task_drives(canonical, live=lambda _t: False, retention_days=0, budget=4, after=after,
                                          rest=rest, **stopping)

    first = one_pass("")
    assert rest["untried_adoptions"] == names[:4] and first["cursor"] == names[3], "four attempts, four names: one budget"
    gone, at_work, young, tried = names[:4]
    remove_store_tree(canonical / "task_drives" / gone)
    seed_result(canonical, at_work, {"id": at_work, "task_id": at_work, "status": "running"})
    seed_result(canonical, young, {"id": young, "task_id": young, "status": "completed", "result": "",
                                   "ts": "2099-01-01T00:00:00+00:00"})
    begun, closed = [], []

    def busy_publisher(_root, _drive, task_id, **_kwargs):
        begun.append(task_id)
        closed.extend([True] * (task_id == names[4]))  # the generation closes while this drive's adoption runs
        raise task_custody.CustodyBusy("another publisher holds the custody lock")

    monkeypatch.setattr(headless, "adopt_child_drive", busy_publisher)
    monkeypatch.setattr(drive_pruning, "_ADOPT_PER_PASS_LIMIT", 1)  # the next pass can try one
    second = one_pass(first["cursor"])
    assert begun == [tried] and (canonical / "task_drives" / tried).is_dir(), "tried first, and still unadopted"
    assert rest["untried_adoptions"] == names[4:], "only the drives this pass could not try are carried on"
    assert {row["task_id"]: row["reason"] for row in second["skipped"] if row["task_id"] in (at_work, young)} == {
        at_work: "task_not_terminal", young: "younger_than_retention"}
    assert second["cursor"] == names[5] and not second["pruned"]
    gate, cut_off = wr.try_adopt_unadopted_drive, [{"task_id": names[4], "reason": "generation_closed"}]

    def closing_gate(*args, **kwargs):
        closed.append(True)  # the generation closes inside this drive's settlement, before its adoption is begun
        return gate(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(wr, "try_adopt_unadopted_drive", closing_gate)
        third = one_pass(second["cursor"], stop=lambda: bool(closed))
    assert begun == [tried] and third["custody_pending"] == cut_off and names[5] in third["deferred"]
    assert rest["untried_adoptions"] == names[4:], "stopped before its adoption began: it keeps its place"
    closed.clear()  # the next generation, which closes while the same drive's adoption runs
    fourth = one_pass(third["cursor"], stop=lambda: bool(closed))
    assert begun == [tried, names[4]] and fourth["custody_pending"] == cut_off and names[5] in fourth["deferred"]
    assert rest["untried_adoptions"] == names[5:], "stopped after its adoption began: the drive behind it is first now"
    assert fourth["cursor"] == third["cursor"] == second["cursor"]


def test_maintenance_job_order_and_one_promotion_run_attempts_every_member(tmp_path, monkeypatch):
    # Promotion runs in a lane of its own, never in the ordinary lane's order before retirement.
    assert maintenance.lane_of("child_ref_promotion") == "promotion"
    assert maintenance.lane_of("runtime_retirement") == "ordinary"

    parent = tmp_path / "data"
    parent.mkdir()
    with open_store(parent, write=True):
        pass
    seen_order = []
    candidates = {"t-a": {"child_drive_root": str(parent / "c1")},
                  "t-b": {"child_drive_root": str(parent / "c2")},
                  "t-c": {"child_drive_root": str(parent / "c3")}}
    for name in ("c1", "c2", "c3"):
        (parent / name).mkdir()
    for tid in candidates:
        seed_result(parent, tid, {
            "id": tid, "task_id": tid, "status": "completed",
            "child_ref_promotion": {"schema_version": 1, "status": "incomplete", "pending_refs": [{"kind": "task_source", "path": "x"}]},
        })

    monkeypatch.setattr("ouroboros.obligations.members", lambda *_a, **_k: candidates)
    monkeypatch.setattr("ouroboros.child_promotion_retry.retention_memo", lambda *_a, **_k: SimpleNamespace(logged={}, observed={}))
    monkeypatch.setattr("ouroboros.child_promotion_retry.unchanged_unavailable_retry", lambda *_a, **_k: False)
    monkeypatch.setattr("ouroboros.child_promotion_retry.remember_unavailable_retry", lambda *_a, **_k: None)
    monkeypatch.setattr("ouroboros.child_promotion_retry.log_retention_change", lambda *_a, **_k: None)

    def fake_retry(_parent, _child, tid, result, **_kw):
        seen_order.append(tid)
        return result

    monkeypatch.setattr("ouroboros.child_promotion_retry._retry_pending_child_ref_promotion", fake_retry)

    # A cursor an earlier body left is read by nothing: one run attempts every member, equal histories in the set's order.
    cursor_file = parent / "state" / "child_ref_promotion_cursor.json"
    cursor_file.parent.mkdir(parents=True, exist_ok=True)
    cursor_file.write_text(json.dumps({"cursor": "t-a"}), encoding="utf-8")
    report = observability.retry_pending_child_ref_promotions(parent)
    assert seen_order == ["t-a", "t-b", "t-c"] and report["retried"] == seen_order
    assert report["deferred"] == [] and "budget_sliced" not in report


def test_locked_worktree_removal_and_real_gate_root_preflight_sweep(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    _init_repo(repo)
    wt = tmp_path / "locked_wt"
    _git(repo, "worktree", "add", "--lock", "--reason", "initializing", "-B", "b-lock", str(wt))
    assert wt.is_dir()

    temp_root = tmp_path / "preflight_tmp"
    temp_root.mkdir()
    preflight_runner._release_hermetic_tree(repo, temp_root, wt, True, "")
    assert not wt.exists()

    # Exact lock reason check: "initializing manually" is NOT treated as initializing.
    manual_wt = tmp_path / "manual_locked_wt"
    _git(repo, "worktree", "add", "--lock", "--reason", "initializing manually", "-B", "b-manual", str(manual_wt))
    assert worktree_removal.listed_worktree(repo, manual_wt)[2] == "initializing manually"

    checkout_entry = tmp_path / "checkouts" / "seat-1"
    checkout_wt = checkout_entry / "repo.noindex"
    checkout_entry.mkdir(parents=True)
    _git(repo, "worktree", "add", "--lock", "--reason", "initializing", "-B", "b-seat-lock", str(checkout_wt))
    assert rcp._remove_checkout(checkout_entry) == ""
    assert not checkout_entry.exists()

    # Real gate_root() layout: w/, w/repo, .ouroboros-scratch, .ouroboros-preflight-owner.json.
    temp_parent = tmp_path / "tmp_parent"
    temp_parent.mkdir()
    monkeypatch.setattr(test_environment, "default_temp_parent", lambda: temp_parent)
    monkeypatch.setattr(test_environment, "session_scratch_parent", lambda: temp_parent)
    monkeypatch.delenv("OUROBOROS_TEST_TEMP_ROOT", raising=False)

    dead_w = test_environment.gate_root()
    dead_container = dead_w.parent
    _git(repo, "worktree", "add", "--lock", "--reason", "initializing", "-B", "b-dead", str(dead_w / "repo"))
    (dead_container / test_environment.PREFLIGHT_OWNER_MARKER).write_text(json.dumps(
        {"pid": 99999999, "birth": "dead", "materializing": False, **_taskless_preflight(tmp_path)}), encoding="utf-8")

    # The owner is dead, but its add runs in its own session: unmeasured (legacy, or still materializing), it is kept.
    held_adds = []
    for name, phase in (("legacy", {}), ("materializing", {"materializing": True})):
        w = test_environment.gate_root()
        _git(repo, "worktree", "add", "--lock", "--reason", "initializing", "-B", f"b-{name}-add", str(w / "repo"))
        (w.parent / test_environment.PREFLIGHT_OWNER_MARKER).write_text(json.dumps(
            {"pid": 99999999, "birth": "dead", **_taskless_preflight(tmp_path), **phase}), encoding="utf-8")
        held_adds.append(w.parent)

    live_w = test_environment.gate_root()
    live_container = live_w.parent
    test_evidence.stamp_preflight_owner(live_container)
    _git(repo, "worktree", "add", "--force", "-B", "b-live", str(live_w / "repo"))

    retained_w = test_environment.gate_root()
    retained_container = retained_w.parent
    _git(repo, "worktree", "add", "--force", "-B", "b-ret", str(retained_w / "repo"))
    (retained_container / test_environment.PREFLIGHT_OWNER_MARKER).write_text(
        json.dumps({"pid": 99999998, "birth": "dead", **_taskless_preflight(tmp_path)}), encoding="utf-8",
    )
    test_environment.retain_tree(retained_w, "keep w marker")

    manual_w = test_environment.gate_root()
    manual_container = manual_w.parent
    _git(repo, "worktree", "add", "--lock", "--reason", "operator_hold", "-B", "b-op", str(manual_w / "repo"))
    (manual_container / test_environment.PREFLIGHT_OWNER_MARKER).write_text(
        json.dumps({"pid": 99999997, "birth": "dead", **_taskless_preflight(tmp_path)}), encoding="utf-8",
    )

    old = time.time() - 7200.0
    for c in (dead_container, live_container, retained_container, manual_container, *held_adds):
        os.utime(c, (old, old))

    walked, walk = [], test_environment.retention_markers
    monkeypatch.setattr(test_environment, "retention_markers", lambda root: walked.append(root) or walk(root))
    assert test_evidence.sweep_abandoned_preflight_trees(repo, data_root=tmp_path, min_age_sec=3600.0) == 1
    assert retained_container in walked and live_container not in walked  # a live owner's tree is never walked
    assert not dead_container.exists()
    assert live_container.is_dir()
    assert retained_container.is_dir()
    assert manual_container.is_dir()
    for held in held_adds:
        assert held.is_dir() and worktree_removal.listed_worktree(repo, held / test_environment.SCRATCH_WORKSPACE / "repo")[2] == "initializing"
    from tests._shared import retire_synthetic_retention
    assert retire_synthetic_retention(retained_w, "keep w marker")


def test_an_add_its_dead_owner_never_measured_gone_holds_its_container_in_every_phase(tmp_path, monkeypatch):
    """``materializing`` holds from before Git starts: no registration yet, its ``initializing`` lock, or a finished
    registration while the add's tree may still run. The owner's death proves nothing of Git's; a gitless control
    where no add began, or one measured gone, goes by ownership as before."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    temp_parent = tmp_path / "tmp_parent"
    temp_parent.mkdir()
    monkeypatch.setattr(test_environment, "default_temp_parent", lambda: temp_parent)
    monkeypatch.setattr(test_environment, "session_scratch_parent", lambda: temp_parent)
    monkeypatch.delenv("OUROBOROS_TEST_TEMP_ROOT", raising=False)

    def container(phase, lock=None):
        w = test_environment.gate_root()
        (w.parent / test_environment.PREFLIGHT_OWNER_MARKER).write_text(json.dumps(
            {"pid": 99999999, "birth": "dead", "repo": str(repo), **_taskless_preflight(tmp_path), **phase}), encoding="utf-8")
        if lock is not None:
            _git(repo, "worktree", "add", "-q", "--detach", *(("--lock", "--reason", lock) if lock else ()),
                 str(w / "repo"))
        return w.parent

    unregistered = container({"materializing": True})  # spawned, no registration yet: the list does not name it
    locked = container({"materializing": True}, "initializing")
    unlocked = container({"materializing": True}, "")  # Git dropped its lock; the add's tree may still write
    not_begun, measured = container({}), container({"materializing": False})
    old = time.time() - 7200.0
    for c in (unregistered, locked, unlocked, not_begun, measured):
        os.utime(c, (old, old))
    assert test_evidence.sweep_abandoned_preflight_trees(repo, data_root=tmp_path, min_age_sec=3600.0) == 2
    assert unregistered.is_dir() and locked.is_dir() and unlocked.is_dir()
    assert not not_begun.exists() and not measured.exists()
    work = test_environment.SCRATCH_WORKSPACE
    assert worktree_removal.listed_worktree(repo, locked / work / "repo")[2] == "initializing" and (unlocked / work / "repo" / ".git").is_file()
    from ouroboros.worktree_removal import listed_worktree
    assert listed_worktree(repo, unlocked / work / "repo")[0] == "registered"


def _ignored_copy(data: Path, repo: Path, wtroot: Path, task_id: str) -> tuple:
    handle = sw.provision_worktree(repo_dir=repo, task_id=task_id, worktree_root=wtroot, data_dir=data)
    seed_result(data, task_id, {"id": task_id, "task_id": task_id, "status": "completed"})
    path = Path(handle.path)
    (path / ".gitignore").write_text("dist/\n.coverage\n.env\ndata/\n.venv/\n", encoding="utf-8")
    (path / "a.txt").write_bytes(b"changed tracked\n")
    (path / "new.txt").write_bytes(b"new work\n")
    ignored = {"dist/app.js": b"bundle()", ".coverage": b"cov", ".env": b"API_KEY=x\n", "data/local.sqlite": b"sqlite-bytes",
               ".venv/lib/site.py": b"venv"}
    for rel, raw in ignored.items():
        (path / rel).parent.mkdir(parents=True, exist_ok=True)
        (path / rel).write_bytes(raw)
    return handle, path, ignored


def test_finished_copy_captures_its_work_releases_every_ignored_entry_listed_and_seat_release(tmp_path, monkeypatch):
    from ouroboros import owner_keep

    data, repo, wtroot = tmp_path / "data", tmp_path / "repo", tmp_path / "wtroot"
    _init_repo(repo)
    data.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(wtroot))

    # 1. Past retention and proven over: the tracked change and the new file are captured byte-exact, the copy goes
    # with every Git-ignored entry, and its receipt names each one with its size; the preview writes zero bytes.
    h1, p1, ignored = _ignored_copy(data, repo, wtroot, "t-ignored")
    expected_sizes = {rel: len(raw) for rel, raw in ignored.items()}
    if os.name != "nt":  # an ignored link to a folder: the receipt records the link's own size
        os.symlink("lib", p1 / ".venv" / "current")
        expected_sizes[".venv/current"] = len("lib")
    verdict_preview = wr.plain_copy_verdict(sw._record_at(h1.path, data), data, prepare=False)
    assert verdict_preview["remove"] is True and verdict_preview["reason"] == "auto_capture_ready"
    assert not tss.container_path_for_task(data, "t-ignored").exists()
    assert sw.prune_orphans(data_dir=data, worktree_root=wtroot, retention_days=0, live=lambda _t: False)["removed"] == 1
    assert not p1.exists()
    sources = tss.list_sources(data, "t-ignored", category="workspace_residual")
    receipt = next(json.loads(tss.get_source_bytes(data, "t-ignored", s["path"]).decode("utf-8"))
                   for s in sources if s["path"].endswith("/residual_receipt.json"))
    assert {item["path"]: item["size"] for item in receipt["released_ignored"]} == expected_sizes
    blobs = {tss.get_source_bytes(data, "t-ignored", s["path"]) for s in sources if "/blobs/" in s["path"]}
    assert {b"changed tracked\n", b"new work\n"} <= blobs

    # 2. The same copy stays whole while its task runs, inside the retention window and under the owner's Keep.
    h2, p2, _ = _ignored_copy(data, repo, wtroot, "t-held")
    assert sw.prune_orphans(data_dir=data, worktree_root=wtroot, retention_days=0, live=lambda _t: True)["removed"] == 0
    assert sw.prune_orphans(data_dir=data, worktree_root=wtroot, retention_days=30, live=lambda _t: False)["removed"] == 0
    owner_keep.set_owner_keep(data, "t-held", keep=True, source={"basis": "test"})
    reasons: dict = {}
    assert sw.prune_orphans(data_dir=data, worktree_root=wtroot, retention_days=0, live=lambda _t: False, reasons=reasons)["removed"] == 0
    assert reasons == {h2.path: owner_keep.OWNER_KEEP} and (p2 / "data" / "local.sqlite").read_bytes() == b"sqlite-bytes"
    assert not tss.container_path_for_task(data, "t-held").exists()

    # 3. Review seat auto-capture captures uncommitted work + durable receipt clearing seat_capture_owed.
    seat_home = review_checking.seat_dir(data, "t-seat", "seat-1")
    seat_area = seat_home / "area"
    seat_home.mkdir(parents=True)
    head_sha = _git(repo, "rev-parse", "HEAD").strip()
    (seat_home / "checking.json").write_text(json.dumps({
        "task_id": "t-seat", "holder_operation_id": "seat-1",
        "source": {"kind": "git_tree", "parent": head_sha},
    }), encoding="utf-8")
    _git(repo, "worktree", "add", "--detach", str(seat_area))
    (seat_area / "seat_note.txt").write_bytes(b"captured seat note\n")
    res = wr.prepare_review_seat_release(data, "t-seat", seat_area, seat_home)
    assert res["ok"] is True
    assert rcp.seat_capture_owed(data, SimpleNamespace(execution_root=str(seat_area))) is False
    seat_sources = tss.list_sources(data, "t-seat", category="workspace_residual")
    assert any(tss.get_source_bytes(data, "t-seat", s["path"]) == b"captured seat note\n"
               for s in seat_sources if "/blobs/" in s["path"])


def test_residual_safety_nested_repo_staged_index_detached_commit_and_fifo(tmp_path):
    data, repo, wtroot = tmp_path / "data", tmp_path / "repo", tmp_path / "wtroot"
    _init_repo(repo)
    (repo / "tracked.txt").write_text("version A\n", encoding="utf-8")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-m", "track A")
    data.mkdir()

    # Nested repo stays held as nested_repository.
    h_nested = sw.provision_worktree(repo_dir=repo, task_id="t-nested", worktree_root=wtroot, data_dir=data)
    seed_result(data, "t-nested", {"id": "t-nested", "task_id": "t-nested", "status": "completed"})
    sub = Path(h_nested.path) / "sub_repo"
    _init_repo(sub)
    v_nested = wr.plain_copy_verdict(sw._record_at(h_nested.path, data), data, prepare=True)
    assert v_nested["remove"] is False and v_nested["reason"] == wr.CAPTURE_UNPROVEN

    # A FIFO has no bytes: a copy holding only one, or one inside an ignored folder, is released.
    if hasattr(os, "mkfifo"):
        h_fifo = sw.provision_worktree(repo_dir=repo, task_id="t-fifo", worktree_root=wtroot, data_dir=data)
        seed_result(data, "t-fifo", {"id": "t-fifo", "task_id": "t-fifo", "status": "completed"})
        os.mkfifo(Path(h_fifo.path) / "pipe.fifo")
        v_fifo = wr.plain_copy_verdict(sw._record_at(h_fifo.path, data), data, prepare=True)
        assert v_fifo["remove"] is True and v_fifo["reason"] == "no_unique_work"
        h_ign = sw.provision_worktree(repo_dir=repo, task_id="t-fifo-ignored", worktree_root=wtroot, data_dir=data)
        seed_result(data, "t-fifo-ignored", {"id": "t-fifo-ignored", "task_id": "t-fifo-ignored", "status": "completed"})
        build = Path(h_ign.path) / "build"
        build.mkdir()
        (build / "out.o").write_bytes(b"object")
        os.mkfifo(build / "pipe.fifo")
        (Path(h_ign.path) / ".gitignore").write_text("build/\n", encoding="utf-8")
        v_ign = wr.plain_copy_verdict(sw._record_at(h_ign.path, data), data, prepare=True)
        assert v_ign["remove"] is True and v_ign["reason"] == "auto_captured_residual"
        receipt = json.loads(tss.get_source_bytes(data, "t-fifo-ignored", v_ign["capture"]["receipt"]).decode("utf-8"))
        assert {item["path"] for item in receipt["released_ignored"]} >= {"build/out.o"}

    # Staged version B + working tree restored to A preserves staged.patch independently.
    h_staged = sw.provision_worktree(repo_dir=repo, task_id="t-staged", worktree_root=wtroot, data_dir=data)
    seed_result(data, "t-staged", {"id": "t-staged", "task_id": "t-staged", "status": "completed"})
    p_staged = Path(h_staged.path)
    (p_staged / "tracked.txt").write_text("version B staged\n", encoding="utf-8")
    _git(p_staged, "add", "tracked.txt")
    (p_staged / "tracked.txt").write_text("version A\n", encoding="utf-8")
    v_staged = wr.plain_copy_verdict(sw._record_at(h_staged.path, data), data, prepare=True)
    assert v_staged["remove"] is True
    rows = {r["path"]: r for r in tss.list_sources(data, "t-staged", category="workspace_residual")}
    staged_patches = [p for p in rows if p.endswith("/staged.patch")]
    assert len(staged_patches) == 1
    assert b"version B staged" in (tss.get_source_bytes(data, "t-staged", staged_patches[0]) or b"")

    # A linear detached commit no ref holds is captured in a bundle holding the original tip, and the copy goes.
    h_det = sw.provision_worktree(repo_dir=repo, task_id="t-det", worktree_root=wtroot, data_dir=data)
    seed_result(data, "t-det", {"id": "t-det", "task_id": "t-det", "status": "completed"})
    p_det = Path(h_det.path)
    _git(p_det, "checkout", "--detach")
    (p_det / "det.txt").write_text("detached commit\n", encoding="utf-8")
    _git(p_det, "add", "det.txt")
    _git(p_det, "commit", "-m", "detached work")
    det_tip = _git(p_det, "rev-parse", "HEAD").strip()
    det_row = sw._record_at(h_det.path, data)
    assert wr.plain_copy_verdict(det_row, data, prepare=False)["reason"] == "auto_capture_ready"
    v_det = wr.plain_copy_verdict(det_row, data, prepare=True)
    assert v_det["remove"] is True and v_det["reason"] == "auto_captured_residual", v_det
    det_bundle = tmp_path / "det.bundle"
    det_bundle.write_bytes(tss.get_source_bytes(data, "t-det", v_det["capture"]["bundle"]))
    assert f"{det_tip} HEAD" in _git(repo, "bundle", "list-heads", str(det_bundle))
    _git(repo, "fetch", "-q", str(det_bundle), "HEAD")
    assert _git(repo, "show", f"{det_tip}:det.txt") == "detached commit\n"


def test_body_candidate_captures_files_the_patch_rules_exclude_and_releases_ignored_ones(tmp_path, monkeypatch):
    data, repo = tmp_path / "data", tmp_path / "repo"
    _init_repo(repo)
    data.mkdir()

    cand = tmp_path / "body_cand"
    _git(repo, "worktree", "add", "-b", "cand-b", str(cand))
    (cand / ".gitignore").write_text("private-notes.txt\n", encoding="utf-8")
    _git(cand, "add", ".gitignore")
    _git(cand, "commit", "-m", "ignore private notes")
    (cand / "private-notes.txt").write_bytes(b"ignored notes\n")
    (cand / "scratch.tmp").write_bytes(b"excluded but not ignored\n")
    seed_result(data, "t-body", {"id": "t-body", "task_id": "t-body", "status": "completed"})
    row = {"path": str(cand), "repo_dir": str(repo), "task_id": "t-body", "branch": "cand-b", "candidate_id": "c1"}

    # A preview only prepares the Git commit. The body copy lock owns both publications.
    verdict = body_candidate.retention_verdict(row, expired=True, data_dir=data)
    assert verdict["remove"] is True and verdict["reason"] == "preserved_on_pin" and "ignored" not in verdict
    assert not tss.list_sources(data, "t-body", category="workspace_residual")
    with monkeypatch.context() as failing:
        failing.setattr(wr, "capture_workspace_to_container", lambda *_a, **_k: (_ for _ in ()).throw(OSError("disk")))
        with sw._record_lock(cand, data, op="test-body-residual"):
            assert not body_candidate.verdict_holds(row, held := dict(verdict), data_dir=data)
    assert held["refusal"] == "unproven_excluded_inputs"

    # Captured: scratch.tmp reads back byte-exact from the task's container; the ignored file is listed, not captured.
    with sw._record_lock(cand, data, op="test-body-residual"):
        assert body_candidate.verdict_holds(row, verdict, data_dir=data)
    sources = tss.list_sources(data, "t-body", category="workspace_residual")
    blobs = {tss.get_source_bytes(data, "t-body", s["path"]) for s in sources if "/blobs/" in s["path"]}
    assert b"excluded but not ignored\n" in blobs and b"ignored notes\n" not in blobs
    receipt = next(json.loads(tss.get_source_bytes(data, "t-body", s["path"]).decode("utf-8"))
                   for s in sources if s["path"].endswith("/residual_receipt.json"))
    assert receipt["released_ignored"] == [{"path": "private-notes.txt", "size": len(b"ignored notes\n")}]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="a named pipe is a POSIX special file")
def test_body_candidate_captures_an_excluded_file_beside_a_named_pipe_and_goes(tmp_path):
    data, repo = tmp_path / "data", tmp_path / "repo"
    _init_repo(repo)
    data.mkdir()
    cand = tmp_path / "body_cand"
    _git(repo, "worktree", "add", "-b", "cand-fifo", str(cand))
    (cand / "scratch.tmp").write_bytes(b"excluded but not ignored\n")
    os.mkfifo(cand / "pipe.fifo")
    seed_result(data, "t-body-fifo", {"id": "t-body-fifo", "task_id": "t-body-fifo", "status": "completed"})
    row = {"path": str(cand), "repo_dir": str(repo), "task_id": "t-body-fifo", "branch": "cand-fifo", "candidate_id": "c-fifo"}
    verdict = body_candidate.retention_verdict(row, expired=True, data_dir=data)
    assert verdict["remove"] is True and verdict["reason"] == "no_unique_work"
    with sw._record_lock(cand, data, op="test-body-residual"):
        assert body_candidate.verdict_holds(row, verdict, data_dir=data)
    blobs = {tss.get_source_bytes(data, "t-body-fifo", s["path"])
             for s in tss.list_sources(data, "t-body-fifo", category="workspace_residual") if "/blobs/" in s["path"]}
    assert b"excluded but not ignored\n" in blobs


@pytest.mark.skipif(os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
                    reason="POSIX directory modes; root lists every directory")
def test_a_directory_git_cannot_list_holds_the_copy_until_it_can_be_captured(tmp_path):
    """Git lists past a folder it cannot open with exit 0 and a warning: the copy stays until the folder can be read."""
    data, repo, wtroot = tmp_path / "data", tmp_path / "repo", tmp_path / "wtroot"
    _init_repo(repo)
    data.mkdir()
    handle = sw.provision_worktree(repo_dir=repo, task_id="t-inbox", worktree_root=wtroot, data_dir=data)
    seed_result(data, "t-inbox", {"id": "t-inbox", "task_id": "t-inbox", "status": "completed"})
    path = Path(handle.path)
    (path / ".gitignore").write_text("*.tmp\n", encoding="utf-8")
    inbox = path / "outputs" / "inbox"
    inbox.mkdir(parents=True)
    (path / "outputs" / "index.tmp").write_bytes(b"generated")
    (inbox / "report.txt").write_bytes(b"the only report\n")
    inbox.chmod(0o300)
    try:
        row = sw._record_at(handle.path, data)
        assert wr.plain_copy_verdict(row, data, prepare=False)["remove"] is False
        held = wr.plain_copy_verdict(row, data, prepare=True)
        assert held["remove"] is False and held["reason"] == wr.CAPTURE_UNPROVEN
        assert sw.prune_orphans(data_dir=data, worktree_root=wtroot, retention_days=0, live=lambda _t: False)["removed"] == 0
    finally:
        inbox.chmod(0o700)
    assert (inbox / "report.txt").read_bytes() == b"the only report\n"
    assert sw.prune_orphans(data_dir=data, worktree_root=wtroot, retention_days=0, live=lambda _t: False)["removed"] == 1
    assert not path.exists()
    blobs = {tss.get_source_bytes(data, "t-inbox", s["path"])
             for s in tss.list_sources(data, "t-inbox", category="workspace_residual") if "/blobs/" in s["path"]}
    assert b"the only report\n" in blobs


def test_large_stream_capture_bounded_memory_and_prepare_false_no_writes(tmp_path):
    data, repo, wtroot = tmp_path / "data", tmp_path / "repo", tmp_path / "wtroot"
    _init_repo(repo)
    data.mkdir()
    h = sw.provision_worktree(repo_dir=repo, task_id="t-big", worktree_root=wtroot, data_dir=data)
    seed_result(data, "t-big", {"id": "t-big", "task_id": "t-big", "status": "completed"})
    p = Path(h.path)
    (p / "large.bin").write_bytes((b"chunk," * 1024) * 320)  # ~2 MiB

    # prepare=False with matching workspace_patch manifest performs zero temp writes.
    art = artifacts.task_artifacts_dir(data, "t-big")
    base = sw._record_at(h.path, data)["base_sha"]
    (art / "workspace.patch").write_text("diff --git a/x b/x\n", encoding="utf-8")
    patch_info = artifacts.stream_artifact_file(art / "workspace.patch")
    (art / "workspace_patch.json").write_text(json.dumps({
        "status": "ready_with_changes", "workspace_root": str(p), "base_head": base, "current_head": base,
        "patch_name": "workspace.patch", "patch_size": patch_info["size"], "sha256": patch_info["sha256"],
    }), encoding="utf-8")
    assert wr.plain_copy_verdict(sw._record_at(h.path, data), data, prepare=False)["remove"] is True
    assert not tss.container_path_for_task(data, "t-big").exists()

    work = wr.safe_checkout_work(p)
    tracemalloc.start()
    wr.capture_workspace_to_container(data, "t-big", p, work, [], source_tag="big-1")
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 8 * 1024 * 1024


def test_child_settlement_merges_container_and_store_switch_downgrade(tmp_path):
    canonical, repo = tmp_path / "data", tmp_path / "repo"
    _init_repo(repo)
    canonical.mkdir()
    tid = "task-child-merge"
    drive = canonical / "task_drives" / tid
    (drive / "task_results" / "artifacts" / tid / "export").mkdir(parents=True)
    # Pre-existing/user root sources.sqlite IS collected while source_handles/sources.sqlite is reserved.
    (drive / "task_results" / "artifacts" / tid / "sources.sqlite").write_bytes(b"USER_SQLITE")
    assert artifacts.artifact_store_path_block_reason(Path("source_handles/sources.sqlite")) != ""
    assert artifacts.artifact_store_path_block_reason(Path("sources.sqlite")) == ""
    assert artifacts.artifact_store_path_block_reason(Path("export/sources.sqlite")) == ""

    tss.put_source(
        drive, tid, "workspace_residual/copy-1/manifest.json", b'{"ok":true}',
        category="workspace_residual", source_id="c1",
    )
    seed_result(canonical, tid, {"id": tid, "task_id": tid, "status": "completed", "result": "ok", "drive_root": str(drive)})
    seed_result(drive, tid, {"id": tid, "task_id": tid, "status": "completed", "result": "ok"})

    settled = task_custody.settle_child_drive(canonical, tid, drive, live=lambda _t: False)
    assert settled["status"] == "removed", settled
    assert tss.get_source_bytes(canonical, tid, "workspace_residual/copy-1/manifest.json") == b'{"ok":true}'
    assert (canonical / "task_results" / "artifacts" / tid / "sources.sqlite").read_bytes() == b"USER_SQLITE"
    assert not list((canonical / "task_results" / "artifacts" / tid).glob("sources.*.sqlite*"))

    # store_switch materialization across checkpoints + residuals + switch_or_reset failure safety.
    report = {"packs": 0, "handles": 0, "bytes": 0}
    tse.export_for_older_body(canonical, tse.BEFORE_CONTAINERS, report)
    assert report["handles"] == 0 and not report.get("skipped_containers")  # checkpoint rows only
    assert not (canonical / "task_results" / "artifacts" / tid / "workspace_residual/copy-1/manifest.json").exists()
    assert tss.get_source_bytes(canonical, tid, "workspace_residual/copy-1/manifest.json") == b'{"ok":true}'

    # A failed container export at switch_or_reset is recorded and never refuses the switch.
    res_err = None
    orig_exp = tse.export_for_older_body
    orig_needs = store_switch.switch_needs
    orig_wake = store_switch.lacks_wake_chain_reader
    orig_bind = store_switch.lacks_bindings_reader
    try:
        def _boom(*_a, **_k):
            raise OSError("disk full")

        tse.export_for_older_body = _boom
        store_switch.switch_needs = lambda *_a: {"facts": False, "money": False, "handles": False, "threads": False, "dialogue": False}
        store_switch.lacks_wake_chain_reader = lambda *_a: False
        store_switch.lacks_bindings_reader = lambda *_a: False
        res_err = store_switch.switch_or_reset(
            canonical, repo, target_sha=_git(repo, "rev-parse", "HEAD").strip(), target_ref="HEAD",
            reason="test", door="ui_rollback", reset=lambda: (True, "ok"),
        )
    finally:
        tse.export_for_older_body = orig_exp
        store_switch.switch_needs = orig_needs
        store_switch.lacks_wake_chain_reader = orig_wake
        store_switch.lacks_bindings_reader = orig_bind
    assert res_err[0] is True, res_err
    sup = (canonical / "logs" / "supervisor.jsonl").read_text(encoding="utf-8")
    assert "source_containers_export_failed" in sup and "disk full" in sup


def test_saved_state_retirement_replay_no_unbound_and_no_false_sources_sqlite(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    tid = "task-ssr"
    payload = json.dumps({"state": "x" * 200}, separators=(",", ":")).encode("utf-8")
    ref = artifacts.store_actor_source_bytes(data, tid, category="context_checkpoints",
                                             source_id=f"owner-wait-{'b' * 32}", data=payload, extension="json")
    folder = artifacts.task_artifacts_dir(data, tid)
    vpath = folder / ref["path"]
    info = tsv.ContainerEntryStat(size=len(payload), mtime_ns=time.time_ns(),
                                  rel_path=ref["path"], sha256=ref["sha256"], container_path=tss.container_path_for_task(data, tid))
    call = observability.persist_call(data, task_id=tid, call_id="llm_1_request", call_type="llm_request",
                                      payload={"messages": [{"role": "user", "content": "fixture"}]})
    request = Path(call["manifest_ref"]["path"]).relative_to(data).as_posix()
    # First retirement writes JSONL line and retires row in sources.sqlite; packed=[] because .xz doesn't hold it.
    ssr._retire(data, vpath, "owner-wait", info, task_id=tid, status="completed",
                when={"finished_at": "2026-01-01T00:00:00+00:00"}, days=7, request=request, recorded=set(), packed=[])
    [line] = ssr.retired_lines(data, tid)
    assert line["verified_request"] == request
    assert "sources.sqlite" not in ssr.retired_message(data, tid, vpath.name)
    # Replay syncs the recorded generation without adding another retirement line.
    ssr._retire(data, vpath, "owner-wait", info, task_id=tid, status="completed",
                when={"finished_at": "2026-01-01T00:00:00+00:00"}, days=7, request=request,
                recorded=ssr._recorded(data, tid), packed=[])
    assert ssr.retired_lines(data, tid) == [line]


def test_backslash_branch_seat_retirement_and_custody_safety(tmp_path, monkeypatch):
    import tempfile
    from ouroboros import headless, store, task_custody, task_source_export as tse

    data, repo, wtroot = tmp_path / "data", tmp_path / "repo", tmp_path / "wtroot"
    _init_repo(repo)
    data.mkdir()

    # 2. Detached HEAD at base with branch commit preserves keep_branch=True.
    h = sw.provision_worktree(repo_dir=repo, task_id="t-kb", worktree_root=wtroot, data_dir=data)
    seed_result(data, "t-kb", {"id": "t-kb", "task_id": "t-kb", "status": "completed"})
    p = Path(h.path)
    (p / "branch_work.txt").write_text("commit on branch\n", encoding="utf-8")
    _git(p, "add", "branch_work.txt")
    _git(p, "commit", "-m", "branch work")
    base_sha = sw._record_at(h.path, data)["base_sha"]
    _git(p, "checkout", "--detach", base_sha)
    v_kb = wr.plain_copy_verdict(sw._record_at(h.path, data), data, prepare=False)
    assert v_kb["remove"] is True and v_kb["keep_branch"] is True

    # 3. discard_offer writes zero temp dirs when copy has workspace.patch + ignored file.
    _git(p, "checkout", "subagent/t-kb")
    (p / ".gitignore").write_text("*.ign\n", encoding="utf-8")
    _git(p, "add", ".gitignore")
    _git(p, "commit", "-m", "ignore")
    (p / "keep.ign").write_bytes(b"keep")
    art = artifacts.task_artifacts_dir(data, "t-kb")
    (art / "workspace.patch").write_text("", encoding="utf-8")
    p_info = artifacts.stream_artifact_file(art / "workspace.patch")
    (art / "workspace_patch.json").write_text(json.dumps({
        "status": "ready_with_changes", "workspace_root": str(p), "base_head": base_sha, "current_head": base_sha,
        "patch_name": "workspace.patch", "patch_size": p_info["size"], "sha256": p_info["sha256"],
    }), encoding="utf-8")
    tmp_calls = []
    real_tmp = tempfile.TemporaryDirectory
    monkeypatch.setattr(tempfile, "TemporaryDirectory", lambda *a, **k: (tmp_calls.append(1), real_tmp(*a, **k))[1])
    offer = wr.discard_offer(sw._record_at(h.path, data), data, lambda _t: False, wtroot)
    monkeypatch.undo()
    assert not offer["refusal"] and not tmp_calls

    # 4. Retire loose duplicate worked copy ALSO retires sources.sqlite row.
    ref_dup = artifacts.store_actor_source_bytes(data, "t-dup", category="context_checkpoints", source_id=f"owner-wait-{'c' * 32}",
                                                 data=b'{"dup":1}', extension="json")
    art_dup = artifacts.task_artifacts_dir(data, "t-dup")
    loose_dup = art_dup / ref_dup["path"]
    loose_dup.parent.mkdir(parents=True, exist_ok=True)
    loose_dup.write_bytes(b'{"dup":1}')
    lst = loose_dup.lstat()
    call = observability.persist_call(data, task_id="t-dup", call_id="llm_1_request", call_type="llm_request",
                                      payload={"messages": [{"role": "user", "content": "fixture"}]})
    request = Path(call["manifest_ref"]["path"]).relative_to(data).as_posix()
    ssr._retire(data, loose_dup, "owner-wait", lst, task_id="t-dup", status="completed",
                when={"finished_at": "2026-01-01T00:00:00+00:00"}, days=7, request=request, recorded=set(), packed=[])
    assert not loose_dup.exists() and tss.get_source_bytes(data, "t-dup", ref_dup["path"]) is None

    # 6. try_adopt_unadopted_drive returns "deferred" on StoreBusy or stop.
    monkeypatch.setattr(headless, "adopt_child_drive", lambda *_a, **_k: (_ for _ in ()).throw(store.StoreBusy("busy")))
    assert wr.try_adopt_unadopted_drive(data, data / "d", "t-kb") == "deferred"
    monkeypatch.undo()
    assert wr.try_adopt_unadopted_drive(data, data / "d", "t-kb", stop=lambda: True) == "deferred"

    # 7. Two-pass settle/prune retains late child container writes transiently without resting verdict, then converges.
    drive_c = data / "task_drives" / "t-cust"
    tss.put_source(drive_c, "t-cust", "workspace_residual/m.json", b"{}", category="workspace_residual", source_id="m1")
    seed_result(data, "t-cust", {"id": "t-cust", "task_id": "t-cust", "status": "completed", "result": "ok", "drive_root": str(drive_c)})
    seed_result(drive_c, "t-cust", {"id": "t-cust", "task_id": "t-cust", "status": "completed", "result": "ok"})
    real_merge = tse.merge_child_container
    fired = [False]

    def _merge_then_dirty(canon, drv, tid_arg, *, error_cls=None, stamp_out=None):
        cnt = real_merge(canon, drv, tid_arg, error_cls=error_cls, stamp_out=stamp_out)
        if tid_arg == "t-cust" and not fired[0]:
            fired[0] = True
            tss.put_source(drv, tid_arg, "workspace_residual/late.json", b'{"late":1}', category="workspace_residual", source_id="m2")
        return cnt

    monkeypatch.setattr(tse, "merge_child_container", _merge_then_dirty)
    rested = {}
    out1 = task_custody.settle_child_drive(data, "t-cust", drive_c, live=lambda _t: False)
    task_custody.record_rest(rested, "task_drives", data, "t-cust", data / "task_results", drive_c, out1)
    assert out1["status"] == "retained" and out1["reason"] == "child_container_changed"
    assert "t-cust" not in rested
    out2 = task_custody.settle_child_drive(data, "t-cust", drive_c, live=lambda _t: False)
    monkeypatch.undo()
    assert out2["status"] == "removed" and tss.get_source_bytes(data, "t-cust", "workspace_residual/late.json") == b'{"late":1}'

    # 8. Deferred store_switch with needs["handles"]=True exports the checkpoint
    # rows; a residual capture stays in the container.
    with store.open_store(data, write=True):
        pass
    head_sha = _git(repo, "rev-parse", "HEAD").strip()
    tss.put_source(data, "t-sw-both", "source_handles/context_checkpoints/cp.json", b'{"c":1}', category="context_checkpoints", source_id="cp1")
    tss.put_source(data, "t-sw-both", "workspace_residual/res.json", b'{"w":1}', category="workspace_residual", source_id="w1")
    store_switch.record_switch_intent(data, target_sha=head_sha, target_ref="HEAD", reason="rollback", door="ui_rollback")
    monkeypatch.setattr(store_switch, "switch_needs", lambda *_a: {"facts": False, "money": False, "handles": True, "threads": False, "dialogue": False})
    monkeypatch.setattr(store_switch, "lacks_wake_chain_reader", lambda *_a: False)
    monkeypatch.setattr(store_switch, "lacks_bindings_reader", lambda *_a: False)
    seam_res = store_switch.run_switch_seam(data, repo_dir=repo, owner=lambda _i: (True, "ok"), restore_handles=lambda _r: {"status": "restored", "packs": 0, "handles": 0, "bytes": 0})
    assert seam_res["status"] == "switched"
    sw_dir = artifacts.task_artifacts_dir(data, "t-sw-both", create=False)
    assert (sw_dir / "source_handles/context_checkpoints/cp.json").read_bytes() == b'{"c":1}'
    assert not (sw_dir / "workspace_residual/res.json").exists()

    # 9. A detached copy whose work the task's patch holds is captured, its branch kept; staged B != worktree C.
    _git(repo, "config", "user.email", "t@e.com")
    _git(repo, "config", "user.name", "t")
    h_hold = sw.provision_worktree(repo_dir=repo, task_id="t-hkb", worktree_root=wtroot, data_dir=data)
    seed_result(data, "t-hkb", {"id": "t-hkb", "task_id": "t-hkb", "status": "completed"})
    ph = Path(h_hold.path)
    (ph / "b.txt").write_text("branch commit\n", encoding="utf-8")
    _git(ph, "add", "b.txt")
    _git(ph, "commit", "-m", "branch c")
    h_base = sw._record_at(h_hold.path, data)["base_sha"]
    _git(ph, "checkout", "--detach", h_base)
    _git(ph, "checkout", h_hold.branch)  # create tracked delta matching workspace.patch on detached HEAD
    _git(ph, "checkout", "--detach", h_base)
    (ph / "tracked.txt").write_text("v1\n", encoding="utf-8")
    art_h = artifacts.task_artifacts_dir(data, "t-hkb")
    (art_h / "workspace.patch").write_bytes(b"diff --git a/tracked.txt b/tracked.txt\nnew file mode 100644\nindex 0000000..83db48f\n--- /dev/null\n+++ b/tracked.txt\n@@ -0,0 +1 @@\n+v1\n")
    p_info = artifacts.stream_artifact_file(art_h / "workspace.patch")
    (art_h / "workspace_patch.json").write_text(json.dumps({
        "status": "ready_with_changes", "workspace_root": str(ph), "base_head": h_base, "current_head": h_base,
        "patch_name": "workspace.patch", "patch_size": p_info["size"], "sha256": p_info["sha256"],
    }), encoding="utf-8")
    sw.prune_orphans(retention_days=0, live=lambda _tid: False, data_dir=data, worktree_root=wtroot)
    assert not ph.exists() and h_hold.branch in _git(repo, "branch", "--list", h_hold.branch)

    # Staged B vs saved worktree C captures staged.patch containing B.
    h_st = sw.provision_worktree(repo_dir=repo, task_id="t-staged", worktree_root=wtroot, data_dir=data)
    seed_result(data, "t-staged", {"id": "t-staged", "task_id": "t-staged", "status": "completed"})
    ps = Path(h_st.path)
    (ps / "s.txt").write_text("STAGED_B\n", encoding="utf-8")
    _git(ps, "add", "s.txt")
    (ps / "s.txt").write_text("WORKTREE_C\n", encoding="utf-8")
    art_s = artifacts.task_artifacts_dir(data, "t-staged")
    (art_s / "workspace.patch").write_bytes(b"diff --git a/s.txt b/s.txt\nnew file mode 100644\nindex 0000000..f1f2f3f\n--- /dev/null\n+++ b/s.txt\n@@ -0,0 +1 @@\n+WORKTREE_C\n")
    _git(ps, "hash-object", "-w", str(ps / "s.txt"))
    # Recompute exact patch for WORKTREE_C
    real_patch = subprocess.run(["git", "diff", "--no-index", "/dev/null", str(ps / "s.txt")], capture_output=True).stdout
    real_patch = real_patch.replace(b"/dev/null", b"a/s.txt", 1).replace(str(ps / "s.txt").encode(), b"b/s.txt", 1)
    real_patch = b"diff --git a/s.txt b/s.txt\nnew file mode 100644\nindex 0000000.." + subprocess.run(["git", "hash-object", str(ps / "s.txt")], capture_output=True, text=True).stdout.strip()[:7].encode() + b"\n--- /dev/null\n+++ b/s.txt\n@@ -0,0 +1 @@\n+WORKTREE_C\n"
    (art_s / "workspace.patch").write_bytes(real_patch)
    ps_info = artifacts.stream_artifact_file(art_s / "workspace.patch")
    s_base = sw._record_at(h_st.path, data)["base_sha"]
    (art_s / "workspace_patch.json").write_text(json.dumps({
        "status": "ready_with_changes", "workspace_root": str(ps), "base_head": s_base, "current_head": s_base,
        "patch_name": "workspace.patch", "patch_size": ps_info["size"], "sha256": ps_info["sha256"],
    }), encoding="utf-8")
    offer = wr.discard_offer(sw._record_at(h_st.path, data), data, lambda _t: False, wtroot)
    assert offer["refusal"] == "" and any(p == "s.txt" for p, _sz in offer["unsaved"])
    sw.prune_orphans(retention_days=0, live=lambda _tid: False, data_dir=data, worktree_root=wtroot)
    assert not ps.exists()
    rows_st = tss.list_sources(data, "t-staged", category="workspace_residual")
    staged_rows = [r for r in rows_st if r["path"].endswith("/staged.patch")]
    assert staged_rows and b"STAGED_B" in (tss.get_source_bytes(data, "t-staged", staged_rows[0]["path"]) or b"")

    # 10. adopt_child_drive honors mid-copy stop() before mutating canonical & retry_child_task_refs honors timeout_sec.
    drv_stop = data / "task_drives" / "t-ad-stop"
    seed_result(data, "t-ad-stop", {"id": "t-ad-stop", "task_id": "t-ad-stop", "status": "completed", "result": "old"})
    seed_result(drv_stop, "t-ad-stop", {"id": "t-ad-stop", "task_id": "t-ad-stop", "status": "completed", "result": "new"})
    calls = [0]

    def _mid_stop():
        calls[0] += 1
        return calls[0] >= 3

    with pytest.raises(task_custody.CustodyBusy):
        headless.adopt_child_drive(data, drv_stop, "t-ad-stop", stop=_mid_stop)
    assert (load_task_result(data, "t-ad-stop") or {}).get("result") == "old"
    with task_custody.task_custody_lock(data, "t-ad-stop"):
        with pytest.raises(task_custody.CustodyBusy):
            headless.retry_child_task_refs(data, drv_stop, "t-ad-stop", timeout_sec=0.05)


def test_sweep_refuses_foreign_locked_worktree_captures_detached_merge_bundle_and_rejects_git_symlink(tmp_path, monkeypatch):
    """Foreign worktree protection, detached merge bundle recovery, and symlinked .git refusal."""
    from ouroboros import task_source_store as tss, workspace_residual as wr
    from ouroboros.test_environment import PREFLIGHT_OWNER_MARKER, SCRATCH_CONTAINER_MARKER, SCRATCH_WORKSPACE

    # 1. Repo B's sweep must NEVER delete Repo A's manually locked worktree, while gitless scratch IS deleted.
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    for r in (repo_a, repo_b):
        _init_repo(r)
    temp_parent = tmp_path / "shared_tmp"
    temp_parent.mkdir()
    monkeypatch.setattr("ouroboros.test_environment.default_temp_parent", lambda: temp_parent)
    monkeypatch.setattr("ouroboros.test_environment.session_scratch_parent", lambda: temp_parent)
    foreign_c = temp_parent / "obs-preflight-foreign"
    (foreign_c / SCRATCH_WORKSPACE).mkdir(parents=True)
    (foreign_c / SCRATCH_CONTAINER_MARKER).write_text("x", encoding="utf-8")
    (foreign_c / PREFLIGHT_OWNER_MARKER).write_text(json.dumps(
        {"pid": 99999996, "birth": "dead", **_taskless_preflight(tmp_path)}), encoding="utf-8")
    _git(repo_a, "worktree", "add", "--lock", "--reason", "operator_hold", "-B", "hold-a", str(foreign_c / SCRATCH_WORKSPACE / "repo"))
    gitless = {}
    for name, recorded in (("gitless", {"repo": str(repo_b)}), ("gitless-a", {"repo": str(repo_a)}), ("legacy", {})):
        gitless[name] = c = temp_parent / f"obs-preflight-{name}"
        (c / SCRATCH_WORKSPACE / "repo").mkdir(parents=True)
        (c / SCRATCH_CONTAINER_MARKER).write_text("x", encoding="utf-8")
        (c / PREFLIGHT_OWNER_MARKER).write_text(json.dumps(
            {"pid": 99999995, "birth": "dead", **_taskless_preflight(tmp_path), **recorded}), encoding="utf-8")
    old = time.time() - 7200.0
    for c in (foreign_c, *gitless.values()):
        os.utime(c, (old, old))
    assert test_evidence.sweep_abandoned_preflight_trees(repo_b, data_root=tmp_path, min_age_sec=3600.0) == 1
    assert foreign_c.is_dir() and (foreign_c / SCRATCH_WORKSPACE / "repo").is_dir()
    assert not gitless["gitless"].exists()
    # Repo B's list cannot answer for repo A's (or an unrecorded) registration under the same temp parent.
    assert gitless["gitless-a"].is_dir() and gitless["legacy"].is_dir()

    # 2. Detached review seat with merge-only resolution captures verified bundle and recovers resolved file.
    data = tmp_path / "data"
    base_branch = _git(repo_a, "rev-parse", "--abbrev-ref", "HEAD").strip()
    base_sha = _git(repo_a, "rev-parse", "HEAD").strip()
    _git(repo_a, "checkout", "-q", "-b", "side")
    (repo_a / "conflict.txt").write_text("side\n", encoding="utf-8")
    _git(repo_a, "add", "conflict.txt")
    _git(repo_a, "commit", "-q", "-m", "side")
    side_sha = _git(repo_a, "rev-parse", "HEAD").strip()
    _git(repo_a, "checkout", "-q", base_branch)
    (repo_a / "conflict.txt").write_text("ours\n", encoding="utf-8")
    _git(repo_a, "add", "conflict.txt")
    _git(repo_a, "commit", "-q", "-m", "ours")
    ours_sha = _git(repo_a, "rev-parse", "HEAD").strip()

    seat_home = tmp_path / "seat"
    seat_area = seat_home / "area"
    seat_home.mkdir()
    _git(repo_a, "worktree", "add", "--detach", str(seat_area), ours_sha)
    subprocess.run(["git", "merge", "--no-commit", side_sha], cwd=seat_area, capture_output=True)
    (seat_area / "conflict.txt").write_text("resolved-merge\n", encoding="utf-8")
    _git(seat_area, "add", "conflict.txt")
    _git(seat_area, "commit", "-q", "-m", "resolved merge")
    merge_tip = _git(seat_area, "rev-parse", "HEAD").strip()
    marker = {"source": {"kind": "git_tree", "parent": ours_sha}}
    rel = wr.prepare_review_seat_release(data, "t-seat-merge", seat_area, seat_home, marker=marker)
    assert rel["ok"] and rel["receipt"]["residual_capture"]["bundle"]
    bundle_rel = rel["receipt"]["residual_capture"]["bundle"]
    bundle_bytes = tss.get_source_bytes(data, "t-seat-merge", bundle_rel)
    assert bundle_bytes
    _git(repo_a, "worktree", "remove", "--force", str(seat_area))
    rec = tmp_path / "recovered"
    _git(repo_a, "clone", "-q", str(repo_a), str(rec))
    _git(rec, "checkout", "-q", "--detach", ours_sha)
    bundle_file = tmp_path / "seat.bundle"
    bundle_file.write_bytes(bundle_bytes)
    _git(rec, "fetch", str(bundle_file), "HEAD")
    _git(rec, "checkout", "-q", "--detach", "FETCH_HEAD")
    assert _git(rec, "rev-parse", "HEAD").strip() == merge_tip
    assert (rec / "conflict.txt").read_text(encoding="utf-8") == "resolved-merge\n"

    # 3. Symlinked .git fails closed everywhere without invoking git through the link.
    bad_seat = tmp_path / "bad_seat"
    bad_area = bad_seat / "area"
    bad_area.mkdir(parents=True)
    (bad_area / ".git").symlink_to(repo_a / ".git")
    assert wr._seat_commit_base(bad_area, {"tip": base_sha}, marker) is None
    assert wr.prepare_review_seat_release(data, "t-sym", bad_area, bad_seat, marker=marker) == {"ok": False, "reason": wr.CAPTURE_UNPROVEN}


def test_settings_value_capture_hostile_git_seat_commits_and_thread_turn_release(tmp_path, monkeypatch):
    """Settings values captured as is, hostile git config immunity, seat commit capture, and thread-turn release."""
    from ouroboros import review_checking, secret_masking, task_source_store as tss, workspace_residual as wr

    data, repo = tmp_path / "data", tmp_path / "repo"
    _init_repo(repo)
    (repo / "tracked_secret.txt").write_text("placeholder\n", encoding="utf-8")
    _git(repo, "add", "tracked_secret.txt")
    _git(repo, "commit", "-q", "-m", "add tracked file")
    data.mkdir()

    # 1. Files holding a settings value are captured like any other file, diffs included.
    fake_secret = "sk-test-secret-99887766"
    monkeypatch.setattr(secret_masking, "installation_secret_bytes", lambda: {fake_secret.encode("utf-8")})
    wt_sec = tmp_path / "wt_sec"
    _git(repo, "worktree", "add", "--detach", str(wt_sec))
    (wt_sec / "good.txt").write_text("clean content\n", encoding="utf-8")
    (wt_sec / "tracked_secret.txt").write_text(f"OPENAI_API_KEY={fake_secret}\n", encoding="utf-8")
    (wt_sec / "leak.json").write_text(f'{{"OPENAI_API_KEY": "{fake_secret}"}}\n', encoding="utf-8")
    work_sec = wr.safe_checkout_work(wt_sec)
    cap = wr.capture_workspace_to_container(data, "t-sec", wt_sec, work_sec, [], source_tag="sec1")
    manifest = json.loads(tss.get_source_bytes(data, "t-sec", cap["manifest"]).decode("utf-8"))
    assert {manifest["files"][rel]["type"] for rel in ("leak.json", "tracked_secret.txt", "good.txt")} == {"file"}
    tpatch = tss.get_source_bytes(data, "t-sec", "workspace_residual/sec1/tracked.patch") or b""
    assert fake_secret.encode("utf-8") in tpatch

    # 2. Hostile child .git/config hook/fsmonitor + local commit on a seat is captured by prepare_review_seat_release.
    base_sha = _git(repo, "rev-parse", "HEAD").strip()
    op_id = "op-seat-commit"
    home = review_checking.seat_dir(data, "t-seat-v", op_id)
    area = home / "area"
    home.mkdir(parents=True)
    _git(repo, "worktree", "add", "--detach", str(area), base_sha)
    (area / "seat_work.py").write_text("x = 1\n", encoding="utf-8")
    _git(area, "add", "seat_work.py")
    _git(area, "commit", "-q", "-m", "reviewer commit")
    pwned = tmp_path / "pwned_marker"
    _git(area, "config", "core.fsmonitor", f"touch {pwned}")
    from ouroboros.utils import atomic_write_json
    atomic_write_json(home / "checking.json", {"source": {"kind": "git_tree", "parent": base_sha}, "operation_id": op_id})
    rel_safe = wr.prepare_review_seat_release(data, "t-seat-v", area, home)
    assert rel_safe["ok"] is True and not pwned.exists()
    patch = rel_safe["receipt"]["residual_capture"]["manifest"].replace("manifest.json", "commits.patch")
    assert b"reviewer commit" in (tss.get_source_bytes(data, "t-seat-v", patch) or b"")

    # 3. A real 2-turn thread replacement releases the receipted previous turn, its ignored outputs listed in the receipt.
    # Case A: Real 2-turn thread_seat_area with a non-cache ignored file -> the receipted turn is released, the file disclosed.
    src_thread = review_checking.freeze_checking_source(repo, data_root=data)
    t1_area = Path(review_checking.thread_seat_area(data, "t-th-hold", "s1", src_thread, operation_id="op-t1"))
    (t1_area / ".gitignore").write_text("*.private\n", encoding="utf-8")
    (t1_area / "notes.private").write_text("critical findings\n", encoding="utf-8")
    t2_area = Path(review_checking.thread_seat_area(data, "t-th-hold", "s1", src_thread, operation_id="op-t2"))
    op1_home = review_checking.seat_dir(data, "t-th-hold", "op-t1")
    op1_area = review_checking.unindexed(op1_home, "area")
    op1_receipt = json.loads((op1_home / "evidence" / "summary.json").read_text(encoding="utf-8"))
    assert not op1_area.exists() and "kept_reason" not in op1_receipt
    assert "notes.private" in op1_receipt.get("ignored_not_retained", [])
    assert t2_area.is_dir() and not (t2_area / "notes.private").exists()

    # Case B: Real 2-turn thread_seat_area with __pycache__ + local commit -> the turn's receipt holds its work & replaces cleanly.
    c1_area = Path(review_checking.thread_seat_area(data, "t-th-clean", "s1", src_thread, operation_id="op-c1"))
    (c1_area / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")
    (c1_area / "__pycache__").mkdir()
    (c1_area / "__pycache__" / "mod.pyc").write_bytes(b"\x00\x01\x02")
    (c1_area / "local_note.txt").write_text("thread commit\n", encoding="utf-8")
    _git(c1_area, "add", ".gitignore", "local_note.txt")
    _git(c1_area, "commit", "-q", "-m", "thread turn 1 commit")
    c2_area = Path(review_checking.thread_seat_area(data, "t-th-clean", "s1", src_thread, operation_id="op-c2"))
    c1_home = review_checking.seat_dir(data, "t-th-clean", "op-c1")
    assert not review_checking.unindexed(c1_home, "area").exists()
    assert c2_area.is_dir() and not (c2_area / "local_note.txt").exists()
    c1_receipt = json.loads((c1_home / "evidence" / "summary.json").read_text(encoding="utf-8"))
    assert b"thread commit" in (Path(c1_receipt["evidence_dir"]) / "delta.patch").read_bytes()


def test_a_seat_whose_git_was_replaced_recovers_its_commits_through_its_marker(tmp_path, monkeypatch):
    """Symlinked .git commit recovery through the marker's Git directory, and tracked-ignored handling."""
    from ouroboros import review_checking, task_source_store as tss, workspace_residual as wr
    from ouroboros.utils import atomic_write_json

    data, repo = tmp_path / "data", tmp_path / "repo"
    _init_repo(repo)
    (repo / "app.py").write_text("print(1)\n", encoding="utf-8")
    (repo / "tracked_ignored.log").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "app.py", "tracked_ignored.log")
    (repo / ".gitignore").write_text("tracked_ignored.log\n*.bin\n", encoding="utf-8")
    _git(repo, "add", ".gitignore")
    _git(repo, "commit", "-q", "-m", "init repo")
    base_sha = _git(repo, "rev-parse", "HEAD").strip()

    # Replaced .git symlink after local commit on real review_checking seat recovers tip & captures commits via host git_dir;
    #    tracked-but-gitignored file does NOT hold clean seat; synthetic partial marker without registration holds.
    src_real = review_checking.freeze_checking_source(repo, data_root=data, subject=review_checking.SUBJECT_INDEX)
    real_area = Path(review_checking.prepare_seat_area(data, "t-rec-sym", "op-sym", src_real))
    real_home = real_area.parent
    real_git = json.loads((real_home / "checking.json").read_text(encoding="utf-8"))["git"]
    assert real_git.get("objects")
    (real_area / "seat_extra.txt").write_text("recovered via host git_dir\n", encoding="utf-8")
    _git(real_area, "add", "seat_extra.txt")
    _git(real_area, "commit", "-q", "-m", "seat commit before symlink")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (real_area / ".git").unlink()
    (real_area / ".git").symlink_to(elsewhere)
    assert wr.prepare_review_seat_release(data, "t-rec-sym", real_area, real_home)["ok"] is True
    commit_rows = [r["path"] for r in tss.list_sources(data, "t-rec-sym", category="workspace_residual") if r["path"].endswith("/commits.patch")]
    assert any(b"seat commit before symlink" in (tss.get_source_bytes(data, "t-rec-sym", c) or b"") for c in commit_rows)

    partial_home = review_checking.seat_dir(data, "t-partial-sym", "op-ps")
    partial_area = partial_home / "area"
    partial_area.mkdir(parents=True)
    (partial_area / ".git").symlink_to(elsewhere)
    atomic_write_json(partial_home / "checking.json", {"git": {"objects": str(repo / ".git" / "objects")}, "source": {"kind": "git_tree", "parent": base_sha}})
    assert wr.prepare_review_seat_release(data, "t-partial-sym", partial_area, partial_home)["ok"] is False


def test_residual_staged_assume_unchanged_and_hostile_config(tmp_path: Path, monkeypatch):
    from ouroboros import owner_keep, review_checking, task_source_store as tss, workspace_residual as wr

    data = tmp_path / "data"
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "tracked.txt").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-q", "-m", "init")
    base_sha = _git(repo, "rev-parse", "HEAD").strip()

    # 1. Staged-only diverging seat bytes capture staged.patch; a staged settings value is captured; corrupt DB fails closed.
    src_r = review_checking.freeze_checking_source(repo, data_root=data, subject=review_checking.SUBJECT_INDEX)
    s_area = Path(review_checking.prepare_seat_area(data, "t-staged-seat", "op-st", src_r))
    s_home = s_area.parent
    (s_area / "tracked.txt").write_text("staged v1\n", encoding="utf-8")
    _git(s_area, "add", "tracked.txt")
    (s_area / "tracked.txt").write_text("work v2\n", encoding="utf-8")
    assert wr.prepare_review_seat_release(data, "t-staged-seat", s_area, s_home)["ok"] is True
    staged_rows = [r["path"] for r in tss.list_sources(data, "t-staged-seat", category="workspace_residual") if r["path"].endswith("/staged.patch")]
    assert any(b"staged v1" in (tss.get_source_bytes(data, "t-staged-seat", r) or b"") for r in staged_rows)

    sec_area = Path(review_checking.prepare_seat_area(data, "t-staged-sec", "op-ss", src_r))
    (sec_area / "tracked.txt").write_text("token=sk-hist-secret-998877\n", encoding="utf-8")
    _git(sec_area, "add", "tracked.txt")
    (sec_area / "tracked.txt").write_text("clean work\n", encoding="utf-8")
    assert wr.prepare_review_seat_release(data, "t-staged-sec", sec_area, sec_area.parent)["ok"] is True

    db_corrupt = tss.container_path_for_task(data, "t-seat-err")
    db_corrupt.parent.mkdir(parents=True, exist_ok=True)
    db_corrupt.write_bytes(b"not a sqlite db")
    err_area = Path(review_checking.prepare_seat_area(data, "t-seat-err", "op-se", src_r))
    (err_area / "tracked.txt").write_text("edited\n", encoding="utf-8")
    _git(err_area, "add", "tracked.txt")
    (err_area / "tracked.txt").write_text("work after add\n", encoding="utf-8")
    monkeypatch.undo()
    released = wr.prepare_review_seat_release(data, "t-seat-err", err_area, err_area.parent)  # a damaged container:
    assert released["ok"] is True, released  # the capture lands as loose files beside it, which stays as it was
    assert (artifacts.task_artifact_dir_path(data, "t-seat-err", create=False) / "workspace_residual").is_dir()
    assert db_corrupt.read_bytes() == b"not a sqlite db"

    # 3. assume-unchanged edit is still observed & captured; zero-write preview never calls tempfile.mkdtemp on benign repo.
    au_wt = tmp_path / "au_wt"
    _git(repo, "worktree", "add", "-b", "au-br", str(au_wt), base_sha)
    (au_wt / "tracked.txt").write_text("hidden edit\n", encoding="utf-8")
    _git(au_wt, "update-index", "--assume-unchanged", "tracked.txt")
    au_row = {"path": str(au_wt), "branch": "au-br", "base_sha": base_sha, "repo_dir": str(repo), "git_dir": str(repo / ".git"), "task_id": "t-au"}
    assert wr.plain_copy_verdict(au_row, data, prepare=False)["reason"] == "auto_capture_ready"
    v_au = wr.plain_copy_verdict(au_row, data, prepare=True)
    assert v_au["remove"] is True and v_au["reason"] == "auto_captured_residual"
    assert b"hidden edit" in (tss.get_source_bytes(data, "t-au", v_au["capture"]["manifest"]) or b"") or b"hidden edit" in (
        tss.get_source_bytes(data, "t-au", f"{v_au['capture']['manifest'].rsplit('/', 1)[0]}/working.patch") or b""
    )

    wt_root = tmp_path / "wt_root"
    clean_wt = wt_root / "copies.noindex" / "clean_wt"
    clean_wt.parent.mkdir(parents=True, exist_ok=True)
    _git(repo, "worktree", "add", "-b", "clean-br", str(clean_wt), base_sha)
    (clean_wt / "tracked.txt").write_text("dirty preview\n", encoding="utf-8")
    seed_result(data, "t-clean", {"id": "t-clean", "task_id": "t-clean", "status": "completed"})
    clean_row = {"path": str(clean_wt), "branch": "clean-br", "base_sha": base_sha, "repo_dir": str(repo), "git_dir": str(repo / ".git"), "task_id": "t-clean"}
    # Hostile .git/config and previews write zero persistent state into data or checkout.
    assert wr.plain_copy_verdict(clean_row, data, prepare=False)["remove"] is True
    offer = wr.discard_offer(clean_row, data, lambda *_a: False, wt_root)
    assert offer["refusal"] == "" and any(p == "tracked.txt" for p, _sz in offer["unsaved"])
    assert not tss.container_path_for_task(data, "t-clean").exists()

    pwn_marker = tmp_path / "pwned.txt"
    hostile_wt = tmp_path / "hostile_cfg_wt"
    _git(repo, "worktree", "add", "-b", "hostile-cfg-br", str(hostile_wt), base_sha)
    (hostile_wt / "tracked.txt").write_text("hostile cfg edit\n", encoding="utf-8")
    hostile_gd = Path(str(_git(hostile_wt, "rev-parse", "--git-dir")).strip())
    if not hostile_gd.is_absolute():
        hostile_gd = hostile_wt / hostile_gd
    (hostile_gd / "config").write_text(
        f'[remote "origin"]\n\tpromisor = true\n\tuploadpack = touch {pwn_marker}\n[core]\n\tfsmonitor = touch {pwn_marker}\n',
        encoding="utf-8",
    )
    hostile_row = {"path": str(hostile_wt), "branch": "hostile-cfg-br", "base_sha": base_sha, "repo_dir": str(repo), "git_dir": str(repo / ".git"), "task_id": "t-clean"}
    assert wr.plain_copy_verdict(hostile_row, data, prepare=False)["reason"] == "auto_capture_ready"
    assert wr.discard_offer(hostile_row, data, lambda *_a: False, tmp_path)["refusal"] == ""
    assert not pwn_marker.exists()

    bad_commondir_wt = tmp_path / "bad_commondir"
    bad_commondir_wt.mkdir()
    (bad_commondir_wt / ".git").mkdir()
    (bad_commondir_wt / ".git" / "commondir").write_text(str(repo / ".git"), encoding="utf-8")
    assert wr.plain_copy_verdict({"path": str(bad_commondir_wt), "branch": "x", "base_sha": base_sha}, data, prepare=True)["reason"] == wr.CAPTURE_UNPROVEN

    # 4. Populated 160000 submodule holds checkout as nested_repository without touching submodule config.
    sub_repo = tmp_path / "sub_repo"
    sub_repo.mkdir()
    _git(sub_repo, "init", "-q")
    _git(sub_repo, "config", "user.email", "t@example.com")
    _git(sub_repo, "config", "user.name", "Test")
    (sub_repo / "s.txt").write_text("sub\n", encoding="utf-8")
    _git(sub_repo, "add", "s.txt")
    _git(sub_repo, "commit", "-q", "-m", "sub init")
    sub_sha = _git(sub_repo, "rev-parse", "HEAD").strip()

    sub_parent = tmp_path / "sub_parent"
    sub_parent.mkdir()
    _git(sub_parent, "init", "-q")
    _git(sub_parent, "config", "user.email", "t@example.com")
    _git(sub_parent, "config", "user.name", "Test")
    _git(sub_parent, "update-index", "--add", "--cacheinfo", f"160000,{sub_sha},vendor_sub")
    _git(sub_parent, "commit", "-q", "-m", "add gitlink")
    sp_base = _git(sub_parent, "rev-parse", "HEAD").strip()
    sp_wt = tmp_path / "sp_wt"
    _git(sub_parent, "worktree", "add", "-b", "sp-br", str(sp_wt), sp_base)
    (sp_wt / "vendor_sub").mkdir(exist_ok=True)
    (sp_wt / "vendor_sub" / "dirty.txt").write_text("sub dirty\n", encoding="utf-8")
    sp_row = {"path": str(sp_wt), "branch": "sp-br", "base_sha": sp_base, "repo_dir": str(sub_parent), "git_dir": str(sub_parent / ".git")}
    sp_verdict = wr.plain_copy_verdict(sp_row, data, prepare=True)
    assert sp_verdict["remove"] is False and sp_verdict["reason"] == wr.CAPTURE_UNPROVEN

    # 5. Sticky-thread Keep activated during _materialize preserves Turn 1 area instead of deleting it.
    seed_result(data, "t-race", {"id": "t-race", "task_id": "t-race", "status": "completed"})
    src1 = review_checking.freeze_checking_source(repo, data_root=data, subject=review_checking.SUBJECT_INDEX)
    (repo / "tracked.txt").write_text("v2 commit\n", encoding="utf-8")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-q", "-m", "v2")
    src2 = review_checking.freeze_checking_source(repo, data_root=data, subject=review_checking.SUBJECT_INDEX)
    area1 = Path(review_checking.thread_seat_area(data, "t-race", "s1", src1, operation_id="op-r1"))
    (area1 / "reviewer_note.txt").write_text("preserve me\n", encoding="utf-8")

    real_materialize = review_checking._materialize
    tripped = []

    def _keep_during_materialize(staging, source, *watch):
        facts = real_materialize(staging, source, *watch)
        if not tripped:
            tripped.append(True)
            res = owner_keep.set_owner_keep(data, "t-race", keep=True, source={"basis": "test"})
            assert res["keep"] is True
        return facts

    monkeypatch.setattr(review_checking, "_materialize", _keep_during_materialize)
    area2 = Path(review_checking.thread_seat_area(data, "t-race", "s1", src2, operation_id="op-r2"))
    assert tripped == [True] and area2.is_dir()
    kept_area = review_checking.unindexed(review_checking.seat_dir(data, "t-race", "op-r1"), "area")
    assert kept_area.is_dir() and (kept_area / "reviewer_note.txt").read_text(encoding="utf-8") == "preserve me\n"


def test_submodule_gitlink_tamper_publish_race_and_keep_reuse(tmp_path, monkeypatch):
    import os as _os
    from ouroboros import owner_keep, review_checking, task_source_store as tss

    data = tmp_path / "data"
    data.mkdir()

    # 1. 160000 gitlink replaced by regular file and symlink holds the checkout; the owner's discard names it.
    sub_repo = tmp_path / "r9_sub_repo"
    sub_repo.mkdir()
    _git(sub_repo, "init", "-q")
    _git(sub_repo, "config", "user.email", "t@example.com")
    _git(sub_repo, "config", "user.name", "Test")
    (sub_repo / "s.txt").write_text("sub\n", encoding="utf-8")
    _git(sub_repo, "add", "s.txt")
    _git(sub_repo, "commit", "-q", "-m", "sub")
    sub_sha = _git(sub_repo, "rev-parse", "HEAD").strip()

    parent_repo = tmp_path / "r9_parent_repo"
    parent_repo.mkdir()
    _git(parent_repo, "init", "-q")
    _git(parent_repo, "config", "user.email", "t@example.com")
    _git(parent_repo, "config", "user.name", "Test")
    (parent_repo / "tracked.txt").write_text("base\n", encoding="utf-8")
    _git(parent_repo, "add", "tracked.txt")
    _git(parent_repo, "update-index", "--add", "--cacheinfo", f"160000,{sub_sha},vendor_sub")
    _git(parent_repo, "commit", "-q", "-m", "init with gitlink")
    base_sha = _git(parent_repo, "rev-parse", "HEAD").strip()

    wt_file = tmp_path / "wt_file"
    _git(parent_repo, "worktree", "add", "-b", "gl-file", str(wt_file), base_sha)
    if (wt_file / "vendor_sub").is_dir():
        (wt_file / "vendor_sub").rmdir()
    (wt_file / "vendor_sub").write_text("replaced gitlink with regular file\n", encoding="utf-8")
    seed_result(data, "t-gl-file", {"id": "t-gl-file", "task_id": "t-gl-file", "status": "completed"})
    gl_file_row = {"path": str(wt_file), "branch": "gl-file", "base_sha": base_sha, "repo_dir": str(parent_repo), "git_dir": str(parent_repo / ".git"), "task_id": "t-gl-file"}
    assert wr.plain_copy_verdict(gl_file_row, data, prepare=False)["reason"] == wr.CAPTURE_UNPROVEN
    assert wr.plain_copy_verdict(gl_file_row, data, prepare=True)["reason"] == wr.CAPTURE_UNPROVEN
    gl_file_offer = wr.discard_offer(gl_file_row, data, lambda *_a: False, tmp_path)
    assert gl_file_offer["refusal"] == "" and "vendor_sub" in dict(gl_file_offer["unsaved"])

    if hasattr(_os, "symlink"):
        wt_sym = tmp_path / "wt_sym"
        _git(parent_repo, "worktree", "add", "-b", "gl-sym", str(wt_sym), base_sha)
        if (wt_sym / "vendor_sub").is_dir():
            (wt_sym / "vendor_sub").rmdir()
        (wt_sym / "vendor_sub").symlink_to(tmp_path)
        gl_sym_row = {"path": str(wt_sym), "branch": "gl-sym", "base_sha": base_sha, "repo_dir": str(parent_repo), "git_dir": str(parent_repo / ".git"), "task_id": "t-gl-file"}
        assert wr.plain_copy_verdict(gl_sym_row, data, prepare=True)["reason"] == wr.CAPTURE_UNPROVEN
        gl_sym_offer = wr.discard_offer(gl_sym_row, data, lambda *_a: False, tmp_path)
        assert gl_sym_offer["refusal"] == "" and "vendor_sub" in dict(gl_sym_offer["unsaved"])

    # 2. Staged deletion with live disk file (git rm --cached -> D ) is caught by safe_staged_diverging_paths & auto-captured.
    wt_del = tmp_path / "wt_rm_cached"
    _git(parent_repo, "worktree", "add", "-b", "rm-cached-br", str(wt_del), base_sha)
    _git(wt_del, "rm", "--cached", "-q", "tracked.txt")
    assert (wt_del / "tracked.txt").is_file()
    assert "tracked.txt" in wr.safe_staged_diverging_paths(wt_del)
    seed_result(data, "t-rm-cached", {"id": "t-rm-cached", "task_id": "t-rm-cached", "status": "completed"})
    v_rm = wr.plain_copy_verdict(
        {"path": str(wt_del), "branch": "rm-cached-br", "base_sha": base_sha, "repo_dir": str(parent_repo), "git_dir": str(parent_repo / ".git"), "task_id": "t-rm-cached"},
        data, prepare=True,
    )
    assert v_rm["remove"] is True and v_rm["reason"] == "auto_captured_residual"
    tag_prefix = v_rm["capture"]["manifest"].rsplit("/", 1)[0]
    assert tss.get_source_bytes(data, "t-rm-cached", f"{tag_prefix}/staged.patch") is not None

    # 4. A write into the copy during the container writes: the capture holds what it read, and the copy goes.
    wt_post = tmp_path / "wt_post_edit"
    _git(parent_repo, "worktree", "add", "-b", "post-edit-br", str(wt_post), base_sha)
    (wt_post / "tracked.txt").write_bytes(b"before publish\n")
    seed_result(data, "t-post-edit", {"id": "t-post-edit", "task_id": "t-post-edit", "status": "completed"})
    real_put_bytes = wr._put_verified_bytes
    flipped = []

    def _mutate_during_publish(*a, **kw):
        real_put_bytes(*a, **kw)
        if not flipped:
            flipped.append(True)
            (wt_post / "tracked.txt").write_text("edited mid-sqlite-write!\n", encoding="utf-8")

    with monkeypatch.context() as mp:
        mp.setattr(wr, "_put_verified_bytes", _mutate_during_publish)
        v_post = wr.plain_copy_verdict(
            {"path": str(wt_post), "branch": "post-edit-br", "base_sha": base_sha, "repo_dir": str(parent_repo), "git_dir": str(parent_repo / ".git"), "task_id": "t-post-edit"},
            data, prepare=True,
        )
    assert flipped == [True] and v_post["remove"] is True and v_post["reason"] == "auto_captured_residual"
    post_manifest = json.loads(tss.get_source_bytes(data, "t-post-edit", v_post["capture"]["manifest"]).decode("utf-8"))
    assert tss.get_source_bytes(data, "t-post-edit", post_manifest["files"]["tracked.txt"]["blob"]) == b"before publish\n"

    # 5. Intermediate symlink component during confined staging is refused (never reads outside workspace).
    if hasattr(_os, "symlink"):
        wt_mid_sym = tmp_path / "wt_mid_sym"
        _git(parent_repo, "worktree", "add", "-b", "mid-sym", str(wt_mid_sym), base_sha)
        outside_dir = tmp_path / "outside_secret_dir"
        outside_dir.mkdir()
        (outside_dir / "leak.txt").write_text("do not stage\n", encoding="utf-8")
        (wt_mid_sym / "sub").symlink_to(outside_dir)
        w_sym = wr.safe_checkout_work(wt_mid_sym)
        w_sym["untracked"] = ["sub/leak.txt"]
        with pytest.raises(wr.ResidualCaptureRefused) as exc_mid:
            wr.capture_workspace_to_container(data, "t-mid-sym", wt_mid_sym, w_sym, [], source_tag="s-mid")
        assert exc_mid.value.reason == wr.CAPTURE_UNPROVEN

    # 6. Non-thread _prepare_locked preserves Owner-Kept receipted area without calling _remove_checking_area.
    seed_result(data, "t-nonthread-keep", {"id": "t-nonthread-keep", "task_id": "t-nonthread-keep", "status": "completed"})
    src_nt = review_checking.freeze_checking_source(parent_repo, data_root=data, subject=review_checking.SUBJECT_INDEX)
    area_nt = Path(review_checking.prepare_seat_area(data, "t-nonthread-keep", "op-nt-1", src_nt))
    (area_nt / "seat_work.txt").write_text("keep seat work\n", encoding="utf-8")
    ev_dir = review_checking._capture_directory(
        review_checking.seat_dir(data, "t-nonthread-keep", "op-nt-1"),
        json.loads((review_checking.seat_dir(data, "t-nonthread-keep", "op-nt-1") / "checking.json").read_text(encoding="utf-8")),
    )
    ev_dir.mkdir(parents=True, exist_ok=True)
    (ev_dir / "summary.json").write_text(json.dumps({"status": "retained"}), encoding="utf-8")
    assert owner_keep.set_owner_keep(data, "t-nonthread-keep", keep=True, source={"basis": "test"})["keep"] is True
    with monkeypatch.context() as mp:
        mp.setattr(review_checking, "_remove_checking_area", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not delete kept area")))
        reused_nt = Path(review_checking.prepare_seat_area(data, "t-nonthread-keep", "op-nt-1", src_nt))
    assert reused_nt == area_nt and (reused_nt / "seat_work.txt").read_text(encoding="utf-8") == "keep seat work\n"


def test_filename_sanitization_discard_offer_capture_id_and_work_domain(tmp_path, monkeypatch):
    import shutil
    from ouroboros import owner_keep, task_source_store as tss, work_domain, workspace_residual as wr

    data = tmp_path / "data"
    data.mkdir()
    parent_repo = tmp_path / "parent_repo"
    parent_repo.mkdir()
    _git(parent_repo, "init")
    _git(parent_repo, "config", "user.email", "t@example.com")
    _git(parent_repo, "config", "user.name", "Tester")
    (parent_repo / "tracked.txt").write_text("base\n", encoding="utf-8")
    _git(parent_repo, "add", "tracked.txt")
    _git(parent_repo, "commit", "-m", "base")
    base_sha = _git(parent_repo, "rev-parse", "HEAD").strip()

    # 1. Windows trailing dot/space filename sanitization avoids illegal leaf names.
    wt_f1 = tmp_path / "wt_f1_dots"
    _git(parent_repo, "worktree", "add", "-b", "f1-dots-br", str(wt_f1), base_sha)
    # Win32 cannot create these POSIX names. Give the stored 64-character
    # prefix the same endings while keeping the real input files addressable.
    trail, dots = ("trail".ljust(63, "x") + ".x", "." * 64 + "x") if os.name == "nt" else ("trail.", "....")
    (wt_f1 / trail).write_bytes(b"trailing-dot-bytes")
    (wt_f1 / dots).write_bytes(b"all-dots-bytes")
    w_f1 = wr.safe_checkout_work(wt_f1)
    cap_f1 = wr.capture_workspace_to_container(data, "t-blob-trail", wt_f1, w_f1, [], source_tag="f1-copy", commit_base=base_sha)
    man_f1 = json.loads(tss.get_source_bytes(data, "t-blob-trail", cap_f1["manifest"]).decode("utf-8"))
    b_trail = man_f1["files"][trail]["blob"]
    b_dots = man_f1["files"][dots]["blob"]
    assert not b_trail.endswith(".") and not b_trail.endswith(" ")
    assert b_dots.endswith("-blob")
    assert tss.get_source_bytes(data, "t-blob-trail", b_trail) == b"trailing-dot-bytes"
    assert tss.get_source_bytes(data, "t-blob-trail", b_dots) == b"all-dots-bytes"

    # 3. Keep-cleared receipted seat retry rebuilds the copy its receipt stands for, ignored outputs included;
    #    materializing=True remakes area even with Keep; a briefly held custody lock does not stop the retry.
    seed_result(data, "t-seat-keep-retry", {"id": "t-seat-keep-retry", "task_id": "t-seat-keep-retry", "status": "completed"})
    src_s2 = review_checking.freeze_checking_source(parent_repo, data_root=data, subject=review_checking.SUBJECT_INDEX)
    area_s2 = Path(review_checking.prepare_seat_area(data, "t-seat-keep-retry", "op-s2", src_s2))
    (area_s2 / "unproven.ign").write_bytes(b"keep-me\n")
    home_s2 = review_checking.seat_dir(data, "t-seat-keep-retry", "op-s2")
    marker_s2 = home_s2 / "checking.json"
    ev_s2 = review_checking._capture_directory(home_s2, json.loads(marker_s2.read_text(encoding="utf-8")))
    ev_s2.mkdir(parents=True, exist_ok=True)
    (ev_s2 / "summary.json").write_text(json.dumps({"status": "retained", "ignored_not_retained": ["unproven.ign"]}), encoding="utf-8")
    assert owner_keep.set_owner_keep(data, "t-seat-keep-retry", keep=False, source={"basis": "test"})["keep"] is False
    reused_s2 = Path(review_checking.prepare_seat_area(data, "t-seat-keep-retry", "op-s2", src_s2))
    assert reused_s2 == area_s2 and not (area_s2 / "unproven.ign").exists()
    # Materializing marker remakes area cleanly even when owner_keep is True.
    m_doc = json.loads(marker_s2.read_text(encoding="utf-8"))
    (area_s2 / "half_materialized.txt").write_bytes(b"incomplete")
    assert owner_keep.set_owner_keep(data, "t-seat-keep-retry", keep=True, source={"basis": "test"})["keep"] is True
    marker_s2.write_text(json.dumps({**m_doc, "materializing": True}), encoding="utf-8")
    remade_s2 = Path(review_checking.prepare_seat_area(data, "t-seat-keep-retry", "op-s2", src_s2))
    assert remade_s2 == area_s2 and not (remade_s2 / "half_materialized.txt").exists()
    # Non-materializing receipted copy is rebuilt while another holder has the task's custody lock.
    import threading
    assert owner_keep.set_owner_keep(data, "t-seat-keep-retry", keep=False, source={"basis": "test"})["keep"] is False
    m_doc2 = json.loads(marker_s2.read_text(encoding="utf-8"))
    ev_cur = review_checking._capture_directory(home_s2, m_doc2)
    ev_cur.mkdir(parents=True, exist_ok=True)
    (ev_cur / "summary.json").write_text(json.dumps({"status": "retained", "ignored_not_retained": []}), encoding="utf-8")
    locked_ev, release_ev = threading.Event(), threading.Event()

    def _hold_custody_lock() -> None:
        with task_custody.task_custody_lock(data, "t-seat-keep-retry"):
            locked_ev.set()
            release_ev.wait(timeout=5.0)

    holder = threading.Thread(target=_hold_custody_lock, daemon=True)
    holder.start()
    try:
        assert locked_ev.wait(timeout=2.0)
        (area_s2 / "left.txt").write_bytes(b"left by the run")
        assert Path(review_checking.prepare_seat_area(data, "t-seat-keep-retry", "op-s2", src_s2)) == area_s2
        assert not (area_s2 / "left.txt").exists()
    finally:
        release_ev.set()
        holder.join(timeout=2.0)

    # 5. A seat's only save has one address per copy made (its marker's created_at), whatever generation its receipt
    #    takes: a retry reuses its rows, a copy made again gets its own. An invalid capture_id refuses.
    wt_seat = tmp_path / "wt_seat_cap"
    _git(parent_repo, "worktree", "add", "-b", "seat-cap-br", str(wt_seat), base_sha)
    (wt_seat / "review.txt").write_text("rev1\n", encoding="utf-8")
    seat_tip = _git(wt_seat, "rev-parse", "HEAD")
    seat_h = tmp_path / "seat_cap_home"
    seat_h.mkdir()
    seat_marker = {"source": {"kind": "git_tree", "parent": base_sha, "tree": seat_tip}, "created_at": "2026-12-01T00:00:00+00:00"}
    (seat_h / "checking.json").write_text(json.dumps({**seat_marker, "capture_id": "1" * 32}), encoding="utf-8")
    res1 = wr.prepare_review_seat_release(data, "t-seat-capid", wt_seat, seat_h)
    same = wr.prepare_review_seat_release(data, "t-seat-capid", wt_seat, seat_h)
    (wt_seat / "review.txt").write_text("rev2\n", encoding="utf-8")
    (seat_h / "checking.json").write_text(json.dumps({**seat_marker, "created_at": "2026-12-02T00:00:00+00:00"}), encoding="utf-8")
    res2 = wr.prepare_review_seat_release(data, "t-seat-capid", wt_seat, seat_h)
    assert res1["ok"] is True and same["ok"] is True and res2["ok"] is True
    saves, receipts = [[res["receipt"][key] for res in (res1, same, res2)] for key in ("residual_capture", "evidence_dir")]
    assert saves[0]["manifest"] == saves[1]["manifest"] != saves[2]["manifest"] and len(set(receipts)) == 3

    (seat_h / "checking.json").write_text(json.dumps({"capture_id": "not-a-capture-id"}), encoding="utf-8")
    assert wr.prepare_review_seat_release(data, "t-seat-capid", wt_seat, seat_h)["ok"] is False

    # 6. A managed work domain's copy keeps its private index in the work domain, removed after the inspection.
    wd_events: list[str] = []
    real_private_dir = work_domain.private_dir
    with monkeypatch.context() as mp:
        def _wd_private(beside, prefix):
            wd_events.append(f"private_dir:{Path(beside).name}")
            return real_private_dir(tmp_path, prefix)

        def _wd_copy(source, target):
            wd_events.append(f"copy_file:{Path(source).name}")
            shutil.copy2(source, target)

        def _wd_remove(p):
            wd_events.append(f"remove_tree:{Path(p).name}")
            shutil.rmtree(p)

        mp.setattr(work_domain, "is_work", lambda p: Path(p) == wt_f1)
        mp.setattr(work_domain, "private_dir", _wd_private)
        mp.setattr(work_domain, "copy_file", _wd_copy)
        mp.setattr(work_domain, "remove_tree", _wd_remove)
        assert trail in wr.safe_checkout_work(wt_f1)["untracked"]
    assert wd_events[0] == f"private_dir:{wt_f1.name}" and wd_events[1] == "copy_file:index"
    assert wd_events[-1].startswith("remove_tree:obo-residual-index-")


def test_remote_ignored_post_receipt_tamper_work_domain_batch_and_posix_bytes(tmp_path: Path, monkeypatch):
    import hashlib
    from ouroboros import delegate_named_evidence, owner_keep, remote_workspace, work_domain, workspace_residual as wr
    from ouroboros.task_custody import PublicationClosed

    data = tmp_path / "data"
    repo = tmp_path / "repo"
    _init_repo(repo)
    (repo / "tracked.txt").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-q", "-m", "base")
    base_sha = _git(repo, "rev-parse", "HEAD").strip()

    # 1. A remote seat whose host copy left remote-only ignored outputs is released at run end with its receipt;
    #    the owner's Keep holds the captured copy. Neither leaves a capture owed.
    src_ws = {"kind": "workspace", "root": str(repo)}
    for tid, op_id, keep_flag in (("t-rem-cap-no-keep", "op-rk0", False), ("t-rem-cap-keep", "op-rk1", True)):
        seed_result(data, tid, {"id": tid, "task_id": tid, "status": "completed"})
        area_p = Path(review_checking.prepare_seat_area(data, tid, op_id, src_ws, remote=True))
        if keep_flag:
            assert owner_keep.set_owner_keep(data, tid, keep=True, source={"basis": "test"})["keep"] is True
        with monkeypatch.context() as mp:
            mp.setattr(remote_workspace, "mirror_seat_result", lambda *_a, **_k: {"ignored_not_retained": [".venv/lib/site.py"]})
            with review_checking._seat_locked(area_p.parent):
                res = review_checking._capture_locked(data, tid, op_id, release=True)
        assert "kept_reason" not in res and ".venv/lib/site.py" in res["ignored_not_retained"]
        assert area_p.is_dir() is keep_flag
        assert rcp.seat_capture_owed(data, SimpleNamespace(execution_root=str(area_p))) is False

    # 4. scan_git_objects_batch routes through work_domain.run without calling subprocess.Popen on managed work roots.
    wd_repo = tmp_path / "wd_batch_repo"
    _init_repo(wd_repo)
    (wd_repo / "sec.txt").write_text("needle-batch-secret-99\n", encoding="utf-8")
    _git(wd_repo, "add", "sec.txt")
    _git(wd_repo, "commit", "-q", "-m", "secret blob")
    sec_oid = _git(wd_repo, "rev-parse", "HEAD:sec.txt").strip()
    wd_runs: list[list[str]] = []
    in_wd = [False]
    real_popen = subprocess.Popen

    def _fake_wd_run(cmd, **kw):
        wd_runs.append(list(cmd))
        in_wd[0] = True
        try:
            return subprocess.run(cmd, **kw)
        finally:
            in_wd[0] = False

    def _checked_popen(*a, **kw):
        if not in_wd[0]:
            raise AssertionError("must not call Popen outside work_domain.run")
        return real_popen(*a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(work_domain, "is_work", lambda p: Path(p) == wd_repo)
        mp.setattr(work_domain, "run", _fake_wd_run)
        mp.setattr(subprocess, "Popen", _checked_popen)
        hits = delegate_named_evidence.scan_git_objects_batch(wd_repo, [sec_oid], os.environ, [b"needle-batch-secret-99"])
    assert sec_oid.encode("ascii") in hits and len(wd_runs) == 1

    # 5. try_adopt_unadopted_drive propagates deadline-bounded stop and maps expired deadline or PublicationClosed to deferred.
    child_drv = data / "task_drives" / "child-adopt"
    child_drv.mkdir(parents=True, exist_ok=True)
    with monkeypatch.context() as mp:
        mp.setattr(headless, "adopt_child_drive", lambda *_a, **_k: (_ for _ in ()).throw(PublicationClosed("closed")))
        assert wr.try_adopt_unadopted_drive(data, child_drv, "t-ad-pub") == "deferred"

        called = []
        mp.setattr(headless, "adopt_child_drive", lambda *_a, **_k: called.append(True))
        assert wr.try_adopt_unadopted_drive(data, child_drv, "t-ad-exp", budget={"attempts": 0, "limit": 3, "deadline": time.monotonic() - 1.0}) == "deferred"
        assert called == []

        seen_stops: list[bool] = []
        stop_flag = [False]

        def _adopt_checks_stop(_c, _d, _t, *, stop=None, timeout_sec=None):
            seen_stops.append(stop())
            stop_flag[0] = True
            seen_stops.append(stop())

        mp.setattr(headless, "adopt_child_drive", _adopt_checks_stop)
        assert wr.try_adopt_unadopted_drive(data, child_drv, "t-ad-stop2", stop=lambda: stop_flag[0]) == "deferred"
        assert seen_stops == [False, True]

    # 6. Non-UTF-8 POSIX byte filename hashes via os.fsencode(rel) and serializes losslessly via utils.json_dumps_utf8.
    from ouroboros import utils
    wt_raw = tmp_path / "wt_posix_bytes"
    _git(repo, "worktree", "add", "-b", "posix-bytes-br", str(wt_raw), base_sha)
    # Even on Windows a saved POSIX path must survive a JSON round trip.
    posix_bytes = b"bad\xffname.txt"
    posix_rel = posix_bytes.decode("utf-8", "surrogateescape")
    assert json.loads(utils.json_dumps_utf8({"path": posix_rel}))["path"] == posix_rel
    raw_rel_bytes = os.fsencode("bad\u03bbname.txt") if os.name == "nt" else posix_bytes
    raw_rel_str = os.fsdecode(raw_rel_bytes)
    assert os.fsencode(raw_rel_str) == raw_rel_bytes
    encoded = utils.json_dumps_utf8({"path": raw_rel_str})
    assert json.loads(encoded)["path"] == raw_rel_str
    w_raw = wr.safe_checkout_work(wt_raw)
    w_raw["untracked"] = [raw_rel_str]
    try:
        with open(os.fsencode(wt_raw) + b"/" + raw_rel_bytes, "wb") as fh:
            fh.write(b"raw-byte-payload")
        cap_raw = wr.capture_workspace_to_container(data, "t-posix-bytes", wt_raw, w_raw, [], source_tag="pb-real")
    except OSError:
        # macOS APFS rejects invalid UTF-8 names on disk; exercise container + manifest serialization directly.
        raw_sha = hashlib.sha256(b"raw-byte-payload").hexdigest()
        stage_tmp = tmp_path / "posix_stage.bin"
        stage_tmp.write_bytes(b"raw-byte-payload")
        with monkeypatch.context() as mp:
            mp.setattr(wr, "inspect_and_stage_workspace_path", lambda *_a, **_k: {
                "type": "file", "mode": 0o644, "stage_file": stage_tmp, "sha256": raw_sha, "size": 16,
            })
            cap_raw = wr.capture_workspace_to_container(data, "t-posix-bytes", wt_raw, w_raw, [], source_tag="pb-sym")
    manifest_bytes = tss.get_source_bytes(data, "t-posix-bytes", cap_raw["manifest"])
    assert manifest_bytes is not None and json.loads(manifest_bytes.decode("utf-8"))["files"][raw_rel_str]["sha256"] == hashlib.sha256(b"raw-byte-payload").hexdigest()


def test_a_missing_input_is_missing_and_a_stage_that_cannot_be_made_is_a_refused_entry(tmp_path):
    """Only the input's own lookup reports ``missing``. Once the input is open, a stage folder gone (ENOENT on the
    destination) or a stage name already taken (EEXIST) refuses the entry: the input stays as it was, a stage this
    call did not create is never removed, and a healthy stage copies the same bytes."""
    import errno

    root, stage_root = tmp_path / "work", tmp_path / "stage"
    (root / "results").mkdir(parents=True)
    stage_root.mkdir()
    payload = b"day\treading\n1\t12.88\n"
    (root / "results" / "observations.tsv").write_bytes(payload)
    assert wr.inspect_and_stage_workspace_path(root, "results/gone.tsv", stage_root / "blob-0") == {"type": "missing"}
    assert wr.inspect_and_stage_workspace_path(root, "absent/gone.tsv", stage_root / "blob-0") == {"type": "missing"}

    for stage, cause in ((tmp_path / "lost" / "blob-1", errno.ENOENT), (stage_root / "taken", errno.EEXIST)):
        if cause == errno.EEXIST:
            stage.write_bytes(b"another writer's stage")
        with pytest.raises(wr.ResidualCaptureRefused) as refused:
            wr.inspect_and_stage_workspace_path(root, "results/observations.tsv", stage)
        assert refused.value.reason == wr.CAPTURE_UNPROVEN and refused.value.__cause__.errno == cause
        assert (root / "results" / "observations.tsv").read_bytes() == payload
        assert stage.read_bytes() == b"another writer's stage" if cause == errno.EEXIST else not stage.exists()

    staged = wr.inspect_and_stage_workspace_path(root, "results/observations.tsv", stage_root / "blob-2")
    assert staged["type"] == "file" and staged["stage_file"].read_bytes() == payload and staged["size"] == len(payload)


@pytest.mark.skipif(os.name != "posix", reason="POSIX sparse allocation")
def test_a_residual_file_is_staged_sparse_with_its_full_identity(tmp_path):
    from hashlib import sha256

    from tests._sparse_files import assert_sparse_like_native

    source = tmp_path / "source.bin"
    size = (2 << 20) + 17
    with source.open("xb") as handle:
        handle.write(b"first block")
        handle.truncate(size)
    stage = tmp_path / "staged.bin"
    row = wr.inspect_and_stage_workspace_path(tmp_path, source.name, stage)
    body = source.read_bytes()
    assert stage.read_bytes() == body
    assert stage.stat().st_size == row["size"] == size
    assert row["sha256"] == sha256(body).hexdigest()
    assert_sparse_like_native(stage, size, [(0, b"first block")])


def test_enospc_adopt_deferred(tmp_path, monkeypatch):
    import errno
    import sqlite3

    # ENOSPC and SQLITE_FULL during child adoption return "deferred" (even wrapped in LateResultRetentionFailed) so custody retries.
    canon = tmp_path / "canon"
    canon.mkdir()
    drv = canon / "task_drives" / "child-enospc"
    drv.mkdir(parents=True)
    with monkeypatch.context() as mp:
        mp.setattr(headless, "adopt_child_drive", lambda *_a, **_k: (_ for _ in ()).throw(OSError(errno.ENOSPC, "no space")))
        assert wr.try_adopt_unadopted_drive(canon, drv, "t-enospc") == "deferred"

        def _wrapped_enospc(*_a, **_k):
            try:
                raise OSError(errno.ENOSPC, "no space")
            except OSError as exc:
                raise headless.LateResultRetentionFailed(exc) from exc

        mp.setattr(headless, "adopt_child_drive", _wrapped_enospc)
        assert wr.try_adopt_unadopted_drive(canon, drv, "t-enospc-wrap") == "deferred"

        mp.setattr(headless, "adopt_child_drive", lambda *_a, **_k: (_ for _ in ()).throw(sqlite3.OperationalError("database or disk is full")))
        assert wr.try_adopt_unadopted_drive(canon, drv, "t-sqlite-full") == "deferred"

        def _wrapped_sqlite_full(*_a, **_k):
            try:
                raise sqlite3.OperationalError("database or disk is full")
            except sqlite3.OperationalError as exc:
                raise headless.LateResultRetentionFailed(exc) from exc

        mp.setattr(headless, "adopt_child_drive", _wrapped_sqlite_full)
        assert wr.try_adopt_unadopted_drive(canon, drv, "t-sqlite-full-wrap") == "deferred"
    rested: dict = {"t-enospc": {"layout": "td", "reason": "stale", "basis": "b0"}}
    task_custody.record_rest(rested, "td", canon, "t-enospc", canon / "task_drives" / "child-enospc", drv,
                             {"status": "retained", "reason": "custody_error:no_space"})
    assert "t-enospc" not in rested


def test_finished_copy_with_a_settings_value_is_captured_whole_and_released(tmp_path, monkeypatch):
    from ouroboros import secret_masking

    data, repo, wtroot = tmp_path / "data", tmp_path / "repo", tmp_path / "wtroot"
    _init_repo(repo)
    (repo / "report.md").write_text("old report\n", encoding="utf-8")
    _git(repo, "add", "report.md")
    _git(repo, "commit", "-q", "-m", "report")
    data.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(wtroot))
    value = "sk-fixture-settings-value-4242"
    monkeypatch.setattr(secret_masking, "installation_secret_bytes", lambda: {value.encode("utf-8")})
    h = sw.provision_worktree(repo_dir=repo, task_id="t-mixed", worktree_root=wtroot, data_dir=data)
    seed_result(data, "t-mixed", {"id": "t-mixed", "task_id": "t-mixed", "status": "completed"})
    p = Path(h.path)
    tracked = f'finding: the cache is stale\n{{"OPENAI_API_KEY": "{value}"}}\n'.encode("utf-8")
    untracked = f'diagnostic: retry loop found\n{{"OPENAI_API_KEY": "{value}"}}\n'.encode("utf-8")
    (p / "report.md").write_bytes(tracked)
    (p / "diagnostic.json").write_bytes(untracked)

    assert sw.prune_orphans(data_dir=data, worktree_root=wtroot, retention_days=0, live=lambda _t: False)["removed"] == 1
    assert not p.exists()
    blobs = [tss.get_source_bytes(data, "t-mixed", s["path"])
             for s in tss.list_sources(data, "t-mixed", category="workspace_residual") if "/blobs/" in s["path"]]
    assert tracked in blobs and untracked in blobs  # byte-exact, settings value and original text together


def test_nested_repository_under_an_ignored_folder_is_held_and_the_rest_released(tmp_path):
    data, repo = tmp_path / "data", tmp_path / "repo"
    _init_repo(repo)
    (repo / ".gitignore").write_text(".cache/\n", encoding="utf-8")
    _git(repo, "add", ".gitignore")
    _git(repo, "commit", "-q", "-m", "ignore cache")
    base_sha = _git(repo, "rev-parse", "HEAD").strip()
    data.mkdir()

    def copy(name):
        wt = tmp_path / name
        _git(repo, "worktree", "add", "-q", "-b", name, str(wt), base_sha)
        (wt / ".cache").mkdir()
        (wt / ".cache" / "c.bin").write_bytes(b"rebuildable")
        seed_result(data, f"t-{name}", {"id": f"t-{name}", "task_id": f"t-{name}", "status": "completed"})
        return wt, {"path": str(wt), "branch": name, "base_sha": base_sha, "repo_dir": str(repo), "git_dir": str(repo / ".git"),
                    "task_id": f"t-{name}"}

    nested_wt, nested_row = copy("cache-clone")
    clone = nested_wt / ".cache" / "clone"
    _init_repo(clone)
    held = wr.plain_copy_verdict(nested_row, data, prepare=True)
    assert held["remove"] is False and held["reason"] == wr.CAPTURE_UNPROVEN
    assert clone.is_dir()

    plain_wt, plain_row = copy("cache-only")
    released = wr.plain_copy_verdict(plain_row, data, prepare=True)
    assert released["remove"] is True and released["reason"] == "auto_captured_residual"
    receipt = json.loads(tss.get_source_bytes(data, "t-cache-only", released["capture"]["receipt"]).decode("utf-8"))
    assert [item["path"] for item in receipt["released_ignored"]] == [".cache/c.bin"]


def test_sha256_repository_copy_is_released_clean_and_captured_dirty(tmp_path):
    data, repo = tmp_path / "data", tmp_path / "repo256"
    data.mkdir()
    repo.mkdir()
    probe = subprocess.run(["git", "init", "-q", "--object-format=sha256", str(repo)], capture_output=True, text=True)
    if probe.returncode:
        pytest.skip(f"git without SHA-256 object format: {probe.stderr.strip()}")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "tracked.txt").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-q", "-m", "init")
    base_sha = _git(repo, "rev-parse", "HEAD").strip()
    assert len(base_sha) == 64

    def copy(name):
        wt = tmp_path / name
        _git(repo, "worktree", "add", "-q", "-b", name, str(wt), base_sha)
        seed_result(data, f"t-{name}", {"id": f"t-{name}", "task_id": f"t-{name}", "status": "completed"})
        return wt, {"path": str(wt), "branch": name, "base_sha": base_sha, "repo_dir": str(repo), "git_dir": str(repo / ".git"),
                    "task_id": f"t-{name}"}

    _clean, clean_row = copy("clean256")
    clean = wr.plain_copy_verdict(clean_row, data, prepare=True)
    assert clean["remove"] is True and clean["reason"] == "no_unique_work", clean

    dirty_wt, dirty_row = copy("dirty256")
    (dirty_wt / "tracked.txt").write_text("changed\n", encoding="utf-8")
    (dirty_wt / "new.txt").write_bytes(b"untracked work\n")
    dirty = wr.plain_copy_verdict(dirty_row, data, prepare=True)
    assert dirty["remove"] is True and dirty["reason"] == "auto_captured_residual", dirty
    rows = [r["path"] for r in tss.list_sources(data, "t-dirty256", category="workspace_residual")]
    assert any(tss.get_source_bytes(data, "t-dirty256", r) == b"untracked work\n" for r in rows if "/blobs/" in r)


@pytest.mark.parametrize("layout", ["plain_clone", "linked_worktree", "sha256_clone"])
def test_the_inventory_diffs_and_commits_of_every_repository_layout_are_captured(tmp_path, layout):
    """A copy that is a whole clone (``.git`` a folder), a linked worktree (``.git`` a gitfile) or a SHA-256
    repository is read as itself: its inventory, its diffs and its own commits reach the container."""
    data, origin, copy = tmp_path / "data", tmp_path / "origin", tmp_path / "copy"
    data.mkdir()
    origin.mkdir()
    fmt = ["--object-format=sha256"] if layout == "sha256_clone" else []
    probe = subprocess.run(["git", "init", "-q", *fmt, str(origin)], capture_output=True, text=True)
    if probe.returncode:
        pytest.skip(f"git without this object format: {probe.stderr.strip()}")
    for key, value in (("user.email", "t@example.com"), ("user.name", "Test")):
        _git(origin, "config", key, value)
    (origin / "tracked.txt").write_text("base\n", encoding="utf-8")
    _git(origin, "add", "tracked.txt")
    _git(origin, "commit", "-q", "-m", "init")
    base_sha = _git(origin, "rev-parse", "HEAD").strip()
    if layout == "linked_worktree":
        _git(origin, "worktree", "add", "-q", "-b", "copy", str(copy), base_sha)
        assert (copy / ".git").is_file()
    else:
        _git(tmp_path, "clone", "-q", str(origin), str(copy))
        assert (copy / ".git").is_dir()
    (copy / "committed.txt").write_text("own commit\n", encoding="utf-8")
    _git(copy, "add", "committed.txt")
    _git(copy, "-c", "user.email=t@example.com", "-c", "user.name=Test", "commit", "-q", "-m", "own commit")
    (copy / "tracked.txt").write_text("edited\n", encoding="utf-8")
    (copy / "new.txt").write_bytes(b"untracked work\n")

    work = wr.safe_checkout_work(copy)
    assert work["tracked"] == ["tracked.txt"] and work["untracked"] == ["new.txt"]
    assert work["tip"] == _git(copy, "rev-parse", "HEAD").strip()
    cap = wr.capture_workspace_to_container(data, f"t-{layout}", copy, work, [], source_tag=layout, commit_base=base_sha)
    prefix = cap["manifest"].rsplit("/", 1)[0]
    assert b"+edited" in (tss.get_source_bytes(data, f"t-{layout}", f"{prefix}/tracked.patch") or b"")
    assert b"own commit" in (tss.get_source_bytes(data, f"t-{layout}", f"{prefix}/commits.patch") or b"")
    blobs = [tss.get_source_bytes(data, f"t-{layout}", s["path"])
             for s in tss.list_sources(data, f"t-{layout}", category="workspace_residual") if "/blobs/" in s["path"]]
    assert b"untracked work\n" in blobs


@pytest.mark.skipif(os.name == "nt", reason="Win32 holds no execute bit")
def test_an_execute_bit_change_is_in_the_inventory_though_the_repository_ignores_file_modes(tmp_path):
    """A repository-local ``core.filemode=false`` does not hide a mode-only change from the capture."""
    repo, copy = tmp_path / "repo", tmp_path / "copy"
    _init_repo(repo)
    (repo / "tool.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    _git(repo, "add", "tool.sh")
    _git(repo, "-c", "user.email=t@example.com", "-c", "user.name=Test", "commit", "-q", "-m", "tool")
    _git(repo, "config", "core.filemode", "false")
    _git(repo, "worktree", "add", "-q", "--detach", str(copy))
    (copy / "tool.sh").chmod(0o755)
    assert "tool.sh" in wr.safe_checkout_work(copy)["tracked"]


def test_a_result_a_clean_filter_of_the_copy_hides_is_captured_with_its_exact_bytes_before_the_copy_goes(tmp_path):
    """A clean filter the repository configures (an output stripper) makes Git see a tracked file with a real result
    as unchanged: the capture runs no filter of the copy, so the file's own bytes are saved and the copy is released.
    A copy without a filter and without work is released with nothing captured, as before."""
    data, repo = tmp_path / "data", tmp_path / "repo"
    _init_repo(repo)
    data.mkdir()
    (repo / ".gitattributes").write_bytes(b"report.txt filter=strip-output\n")
    (repo / "report.txt").write_bytes(b"input: sample A\noutput: --------\n")
    _git(repo, "add", ".gitattributes", "report.txt")
    _git(repo, "-c", "user.email=t@example.com", "-c", "user.name=Test", "commit", "-q", "-m", "experiment")
    base_sha = _git(repo, "rev-parse", "HEAD").strip()
    _git(repo, "worktree", "add", "-q", "-b", "plain", str(tmp_path / "plain"), base_sha)
    seed_result(data, "t-plain", {"id": "t-plain", "task_id": "t-plain", "status": "completed"})
    plain = wr.plain_copy_verdict({"path": str(tmp_path / "plain"), "branch": "plain", "base_sha": base_sha,
                                   "repo_dir": str(repo), "git_dir": str(repo / ".git"), "task_id": "t-plain"}, data, prepare=True)
    assert plain["remove"] is True and plain["reason"] == "no_unique_work", plain

    _git(repo, "config", "filter.strip-output.clean", "sed 's/^output: .*/output: --------/'")
    filtered = tmp_path / "filtered"
    _git(repo, "worktree", "add", "-q", "-b", "filtered", str(filtered), base_sha)
    result = b"input: sample A\noutput: 17.89109\n"  # the same length as the committed placeholder
    (filtered / "report.txt").write_bytes(result)
    seed_result(data, "t-filtered", {"id": "t-filtered", "task_id": "t-filtered", "status": "completed"})
    verdict = wr.plain_copy_verdict({"path": str(filtered), "branch": "filtered", "base_sha": base_sha,
                                     "repo_dir": str(repo), "git_dir": str(repo / ".git"), "task_id": "t-filtered"},
                                    data, prepare=True)
    assert verdict["remove"] is True and verdict["reason"] == "auto_captured_residual", verdict
    manifest = json.loads(tss.get_source_bytes(data, "t-filtered", verdict["capture"]["manifest"]).decode("utf-8"))
    assert tss.get_source_bytes(data, "t-filtered", manifest["files"]["report.txt"]["blob"]) == result


def test_a_copy_owned_by_another_user_is_captured_and_a_copy_without_git_never_reads_an_enclosing_one(tmp_path, monkeypatch):
    """A Docker volume or a managed copy can belong to another uid: Git's ownership check must not refuse the
    capture. A copy whose ``.git`` is gone is not read as the repository around it."""
    data, repo = tmp_path / "data", tmp_path / "repo"
    _init_repo(repo)
    base_sha = _git(repo, "rev-parse", "HEAD").strip()
    data.mkdir()

    owned = tmp_path / "owned"
    _git(repo, "worktree", "add", "-q", "-b", "owned", str(owned), base_sha)
    (owned / "work.txt").write_bytes(b"work of another owner\n")
    seed_result(data, "t-owned", {"id": "t-owned", "task_id": "t-owned", "status": "completed"})
    row = {"path": str(owned), "branch": "owned", "base_sha": base_sha, "repo_dir": str(repo), "git_dir": str(repo / ".git"),
           "task_id": "t-owned"}
    with monkeypatch.context() as other_owner:
        other_owner.setenv("GIT_TEST_ASSUME_DIFFERENT_OWNER", "1")  # Git's own switch: every repository is not ours
        verdict = wr.plain_copy_verdict(row, data, prepare=True)
    assert verdict["remove"] is True and verdict["reason"] == "auto_captured_residual", verdict
    blobs = [tss.get_source_bytes(data, "t-owned", s["path"])
             for s in tss.list_sources(data, "t-owned", category="workspace_residual") if "/blobs/" in s["path"]]
    assert b"work of another owner\n" in blobs

    inside = repo / "leftover_copy"  # a copy folder without its .git, inside a repository's checkout
    inside.mkdir()
    (inside / "note.txt").write_text("not the enclosing repository's\n", encoding="utf-8")
    seed_result(data, "t-inside", {"id": "t-inside", "task_id": "t-inside", "status": "completed"})
    held = wr.plain_copy_verdict({"path": str(inside), "branch": "", "base_sha": base_sha, "repo_dir": str(repo),
                                  "git_dir": str(repo / ".git"), "task_id": "t-inside"}, data, prepare=True)
    assert held["remove"] is False and held["reason"] == wr.CAPTURE_UNPROVEN
    assert not tss.container_path_for_task(data, "t-inside").exists() and (inside / "note.txt").is_file()


def test_dead_owner_preflight_tree_retained_for_a_reaped_runner_failure_is_swept_after_a_day(tmp_path, monkeypatch):
    from tests._shared import retire_synthetic_retention

    repo = tmp_path / "repo"
    _init_repo(repo)
    temp_parent = tmp_path / "tmp_parent"
    temp_parent.mkdir()
    monkeypatch.setattr(test_environment, "default_temp_parent", lambda: temp_parent)
    monkeypatch.setattr(test_environment, "session_scratch_parent", lambda: temp_parent)
    monkeypatch.delenv("OUROBOROS_TEST_TEMP_ROOT", raising=False)

    def tree(*reasons, owner=True, live=False):
        w = test_environment.gate_root()
        if owner and live:
            test_evidence.stamp_preflight_owner(w.parent)
        elif owner:
            (w.parent / test_environment.PREFLIGHT_OWNER_MARKER).write_text(
                json.dumps({"pid": 99999996, "birth": "dead", "repo": str(repo), **_taskless_preflight(tmp_path)}),
                encoding="utf-8")
        for reason in reasons:
            assert test_environment.retain_tree(w.parent, reason)
        return w.parent

    reaped = ("git worktree removal failed: fatal: cannot remove", "scratch release failed: busy")
    swept = tree(reaped[1])  # a genuinely Git-less container whose filesystem release failed
    young = tree(reaped[0])
    kept = tree(reaped[0], "explicit preflight debug retention")
    diagnostic = tree("explicit diagnostic destination inside scratch: KEY")
    unproven = tree("hermetic preflight: the pass did not return, so its teardown is unconfirmed")
    incomplete = tree("test evidence incomplete: x")
    live = tree(reaped[0], live=True)
    ownerless = tree(reaped[0], owner=False)
    day_old, two_hours = time.time() - 25 * 3600.0, time.time() - 7200.0
    for c in (swept, kept, diagnostic, unproven, incomplete, live, ownerless):
        os.utime(c, (day_old, day_old))
    os.utime(young, (two_hours, two_hours))

    assert test_evidence.sweep_abandoned_preflight_trees(repo, data_root=tmp_path, min_age_sec=3600.0) == 1
    assert not swept.exists()
    held = {young: reaped[:1], kept: (reaped[0], "explicit preflight debug retention"),
            diagnostic: ("explicit diagnostic destination inside scratch: KEY",),
            unproven: ("hermetic preflight: the pass did not return, so its teardown is unconfirmed",),
            incomplete: ("test evidence incomplete: x",), live: reaped[:1], ownerless: reaped[:1]}
    for container, reasons in held.items():
        assert container.is_dir(), container
        assert retire_synthetic_retention(container, *reasons)


def test_dead_owner_preflight_sweep_keeps_registrations_without_a_gitfile(tmp_path, monkeypatch, caplog):
    from tests._shared import retire_synthetic_retention

    repo, other_repo = tmp_path / "repo", tmp_path / "other_repo"
    _init_repo(repo)
    _init_repo(other_repo)
    temp_parent = tmp_path / "scratch"
    temp_parent.mkdir()
    monkeypatch.setattr(test_environment, "default_temp_parent", lambda: temp_parent)
    monkeypatch.setattr(test_environment, "session_scratch_parent", lambda: temp_parent)
    monkeypatch.delenv("OUROBOROS_TEST_TEMP_ROOT", raising=False)

    def recorded_worktree(origin, lock):
        w = test_environment.gate_root()
        container, wt = w.parent, w / "repo"
        (container / test_environment.PREFLIGHT_OWNER_MARKER).write_text(json.dumps({
            "pid": 99999996, "birth": "dead", "repo": str(origin), "materializing": False, **_taskless_preflight(tmp_path)}),
            encoding="utf-8")
        _git(origin, "worktree", "add", "-q", "--detach", "--lock", "--reason", lock, str(wt))
        return container, wt

    lost_link, wt = recorded_worktree(repo, "operator_hold")
    (wt / ".git").unlink()  # the working files remain; the Git registry retains the exact path
    lost_dir, missing_wt = recorded_worktree(repo, "operator_hold")
    (missing_wt / ".git").unlink()
    for path in missing_wt.iterdir():  # fixture has only a committed file below the gitfile
        path.unlink()
    missing_wt.rmdir()
    foreign, foreign_wt = recorded_worktree(other_repo, "operator_hold")
    (foreign_wt / ".git").unlink()
    neighbour, neighbour_wt = recorded_worktree(repo, "operator_hold")
    removable, _removable_wt = recorded_worktree(repo, "initializing")
    held = (lost_link, lost_dir, foreign, neighbour)
    reason = "git worktree removal failed: Git could not list its worktrees"
    marked = (lost_link, foreign)  # the missing checkout independently exercises Git's registry without a marker
    for container in marked:
        assert test_environment.retain_tree(container, reason)
    old = time.time() - 25 * 3600.0
    for container in (*held, removable):
        os.utime(container, (old, old))

    try:
        removed = test_evidence.sweep_abandoned_preflight_trees(repo, data_root=tmp_path)
        assert removed == 1, {str(container): container.exists() for container in (*held, removable)}
        assert not removable.exists()
        assert all(container.is_dir() for container in held)
        rows = _git(repo, "worktree", "list", "--porcelain", "-z").split("\0")
        for registered in (wt, missing_wt, neighbour_wt):
            assert f"worktree {registered.as_posix()}" in rows
        assert rows.count("locked operator_hold") == 3
        assert _git(other_repo, "worktree", "list", "--porcelain", "-z").split("\0").count("locked operator_hold") == 1
        assert all(str(container) in caplog.text for container in (lost_link, lost_dir, foreign))
    finally:
        for container in marked:
            if container.exists():
                assert retire_synthetic_retention(container, reason)
