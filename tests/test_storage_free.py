"""The free-space action (B1-B12 of the storage plan): a pure preview, a run through the existing
retirers with the wait set to zero for the previewed items only, honest removed/kept/deleting."""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import os
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import headless, storage, task_custody
from ouroboros import store as task_store
from ouroboros import subagent_worktrees as sw
from ouroboros.storage_free import FreeSpace
from ouroboros.storage_free_view import kept_view, request_sentence, run_view
from tests._storage_free_shared import _join
from tests._store_journal_shared import held_open, tree_state
from tests._workspace_git import git_repository, world_git
from tests._worlds import clone_repository, world
from tests.test_store import document, publish

OLD = "2026-10-01T00:00:00+00:00"


@pytest.mark.parametrize("generic_cause", ["in_use", None])
def test_exact_cause_breakdown_keeps_the_generic_remainder(generic_cause):
    run = {"items": [SimpleNamespace(key="a", cause="task_live"),
                     SimpleNamespace(key="b", cause=generic_cause)],
           "kept_items": {"a": "in_use", "b": "in_use"}, "kept": {"in_use": 2}}
    assert kept_view(run) == [{"reason": "in_use", "count": 2, "causes": [
        {"cause": "in_use", "count": 1}, {"cause": "task_live", "count": 1}]}]
    run["items"][0].cause = "in_use"
    assert kept_view(run) == [{"reason": "in_use", "count": 2}]


@pytest.mark.parametrize("groups, layouts, left, expected", [
    # A proposal's logical bytes may sit in the sums beside a copy's counted ones: the choice says so even when the
    # proposal, chosen second, was not started (a Stop) or kept (withdrawn), and the removed sum is then the copy's alone.
    # The saved storage_free event's own shape is held by the real runs (test_payload_release, test_storage_free_manual).
    ([], ("delegated", "payload"), "not_started", True),
    ([], ("delegated", "payload"), "kept", True),
    ([], ("delegated", "producer_retained"), None, False),  # copies alone, whatever the plan offered beside them
    (["work_folders"], ("headless",), None, "absent"),  # a group run holds no proposal and says nothing
])
def test_a_run_by_hand_says_whether_a_proposal_is_among_what_it_freed(groups, layouts, left, expected):
    items = [SimpleNamespace(key=f"{layout}:{n}", layout=layout, unreadable=0, cause=None) for n, layout in enumerate(layouts)]
    gone = [item.key for item in (items[:-1] if left else items)]
    kept = {items[-1].key: "changed"} if left == "kept" else {}
    run = {"groups": groups, "selected": len(items), "done": len(gone) + len(kept), "items": items,
           "sizes": {item.key: 10 for item in items}, "kept": {"changed": 1} if kept else {}, "kept_items": kept,
           "failed": [], "free_before": None, "stopped": left == "not_started", "error": None}
    view = run_view(run, (gone, [], []), None, say_payloads=True)
    assert view.get("includes_payloads", "absent") == expected
    assert (view["removed"], view["removed_bytes"], view["not_started"]) == (len(gone), 10 * len(gone), int(left == "not_started"))


def _recent() -> str:
    return datetime.fromtimestamp(time.time() - 3600, tz=timezone.utc).isoformat()


@contextlib.contextmanager
def _guard(stop=None):
    yield not (callable(stop) and stop())


def _drives(root: Path, rows):
    """ROWS: (task_id, layout, status, ts[, probe]) → task rows and empty drives in both layouts."""
    documents, probes = [], {}
    for task_id, layout, status, ts, *rest in rows:
        if layout == "headless":
            drive = headless.prepare_task_drive(root, task_id, "empty")
        else:
            drive = root / "task_drives" / task_id
            drive.mkdir(parents=True, exist_ok=True)
        (drive / "scratch.bin").write_bytes(b"s" * 4096)
        if status:
            documents.append(document(task_id, status, child_drive_root=str(drive), ts=ts))
        probes[task_id] = rest[0] if rest else False
    if task_store.store_path(root).exists():
        _add(root, documents)  # tasks finishing after an earlier batch (after a preview, say)
    else:
        publish(root, *documents)
    return probes


def _add(root: Path, documents) -> None:
    conn = task_store.connect(task_store.store_path(root), task_store.TIER_ENFORCED)
    try:
        conn.execute("BEGIN IMMEDIATE")
        txn = task_store.Txn(conn)
        for row in documents:
            txn.store_task(row)
        task_store.commit(conn)
    finally:
        conn.close()


def _fake_sizer(monkeypatch, *, hold: threading.Event = None):
    """The sizing child in-process: the same walker, the same lines, no subprocess."""
    import ouroboros.startup_historical_audit as audit

    spawned = []

    class Child:
        def __init__(self):
            self.pid, self.killed, self._paths, self._lines, self.returncode = 4242, False, b"", None, None
            self.stdin, self.stdout = self, self

        def write(self, raw):
            self._paths += raw

        def close(self):
            if self._lines is None:
                self._paths.decode("ascii")  # the request is ASCII on the pipe whatever the code page
                paths = [path for path in map(storage._sized_path, self._paths.decode("ascii").split("\n")) if path]
                self._lines = [json.dumps({"event": "size", **row}).encode() + b"\n"
                               for row in storage.size_paths(paths, sleep=lambda _s: None)]
                self._lines.append(b'{"status":"finished","io_priority":"unchanged","paths":%d}\n' % len(paths))

        def readline(self, _limit=0):
            if hold is not None and not hold.is_set() and not self.killed:
                hold.wait(10)
            if self.killed or not self._lines:
                return b""
            return self._lines.pop(0)

        def wait(self):
            self.returncode = -9 if self.killed else 0
            return self.returncode

        def poll(self):  # reaped once waited for; killed, it is gone; still talking, it runs
            return self.returncode if self.returncode is not None else -9 if self.killed else None if self._lines else 0

        def kill(self):
            self.killed = True

    def spawn(data_root, repo_dir, purpose, *, args=(), **popen):
        assert purpose == "storage" and tuple(args) == ("--size-paths",) and popen.get("stdin") is subprocess.PIPE
        assert callable(popen.get("on_spawn")), "published from the spawn (as ``spawn_supervised`` does), not after it returns"
        child = Child()
        spawned.append(child)
        popen["on_spawn"](child)
        return child

    monkeypatch.setattr(audit, "spawn_maintenance_job", spawn)
    return spawned


def _owner(probes, **kwargs):
    return FreeSpace(live=lambda task_id: probes.get(task_id, False), guard=_guard, **kwargs)


def _preview(owner, root, tmp_path, *, measure=True):
    """A preview, then (as the owner's Count sizes) its sizes; ``measure=False`` leaves the list as it is ready: uncounted."""
    assert owner.preview(root, tmp_path) is True
    _join(owner)
    view = owner.projection(root)
    if measure and view["state"] == "ready":
        assert owner.measure(root, tmp_path, view["plan"]) == {"started": True, "reason": ""}
        _join(owner)
        view = owner.projection(root)
    return view


def _group(view, group_id):
    return next(group for group in view["groups"] if group["id"] == group_id)


def _lay_storage_free_repo(folder: Path) -> None:
    repo = git_repository(folder / "repo", unborn=True)
    world_git(repo, "config", "user.email", "t@t")
    world_git(repo, "config", "user.name", "t")
    # Bytes, so the blob is LF on every system: a text write gives CRLF on Windows, and under a later
    # ``text eol=lf`` Git then reads this untouched file as changed (the Windows-only flake of #4501).
    (repo / "a.txt").write_bytes(b"hi\n")
    world_git(repo, "add", "a.txt")
    world_git(repo, "commit", "-qm", "init")


def _init_repo(path: Path) -> None:
    clone_repository(world("storage-free-repo", _lay_storage_free_repo) / "repo", path)


# ------------------------------------------------------------------ B1, B2


def test_preview_lists_finished_not_live_folders_and_copies_and_names_the_rest(tmp_path, monkeypatch):
    root = tmp_path / "data"
    probes = _drives(root, [
        ("done-old", "direct", "completed", OLD), ("done-old", "headless", "completed", OLD),
        ("done-new", "direct", "failed", _recent()), ("running", "direct", "running", OLD, True),
        ("unknown", "headless", "completed", OLD, None), ("rowless", "direct", "", OLD),
    ])
    repo, wtroot = tmp_path / "repo", tmp_path / "wtroot"
    _init_repo(repo)
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(wtroot))
    for task_id in ("copy-done", "copy-live"):
        sw.provision_worktree(repo_dir=repo, task_id=task_id, worktree_root=wtroot, data_dir=root)
    publish_rows = [document("copy-done", "completed"), document("copy-live", "completed")]
    from tests._store_shared import seed_result

    for row in publish_rows:
        seed_result(root, row["task_id"], row)
    probes["copy-live"] = True
    _fake_sizer(monkeypatch)
    owner = _owner(probes)

    view = _preview(owner, root, tmp_path)
    assert view["state"] == "ready" and view["plan"] and view["error"] is None
    folders = _group(view, "work_folders")
    assert {item["id"] for item in folders["items"]} == {"direct:done-old", "headless:done-old", "direct:done-new"}
    assert (folders["count"], folders["inside_wait"], folders["in_use"], folders["unreadable"]) == (3, 1, 2, 1)
    assert folders["bytes_complete"] is True and folders["bytes"] >= 3 * 4096
    assert all(item["bytes"] >= 4096 for item in folders["items"])
    copies = _group(view, "working_copies")
    assert [item["name"] for item in copies["items"]] == ["copy-done"]
    assert [item["id"].rsplit("-", 1)[0] for item in copies["items"]] == ["plain:copy-done"]  # one object, not its task
    assert (copies["count"], copies["in_use"]) == (1, 1)
    assert view["done"] == view["total"] == 4


def test_the_preview_keeps_a_folder_a_continue_still_borrows_in_use(tmp_path, monkeypatch):
    """The retirer's loan gate holds in the preview too: a finished folder a verified Continue's selection lent while one
    of its after-end duties is owed is named in use; a spent loan's folder and an unlent one are offered, and the preview
    forgets nothing. The loan set is read once however many folders it judges: more folders add no loan transaction."""
    from ouroboros import store
    from ouroboros.late_review_marks import OWED_SET
    from ouroboros.review_state_custody import SOURCE_LOANS, source_drive_key

    root = tmp_path / "data"
    lent, spent = root / headless.HEADLESS_TASKS_DIR / "lent" / "data", root / headless.TASK_DRIVES_DIR / "spent"
    probes = _drives(root, [("lent", "headless", "completed", OLD), ("spent", "direct", "completed", OLD),
                            ("free", "direct", "completed", OLD)])
    with store.open_store(root, write=True) as txn:
        txn.put_row(OWED_SET, "synthetic-duty", {"left_review": {"task_id": "synthetic-successor"}, "after_end": True})
        txn.put_row(SOURCE_LOANS, source_drive_key(root, lent)[0], {"duties": ["synthetic-duty"]})
        txn.put_row(SOURCE_LOANS, source_drive_key(root, spent)[0], {"duties": ["synthetic-discharged"]})
    _fake_sizer(monkeypatch)
    reads, real_rows, real_row = [], store.Txn.set_rows, store.Txn.get_row
    monkeypatch.setattr(store.Txn, "set_rows", lambda txn, name: reads.append(("rows", name)) or real_rows(txn, name))
    monkeypatch.setattr(store.Txn, "get_row", lambda txn, name, key: reads.append(("row", name)) or real_row(txn, name, key))

    def judge():
        reads.clear()
        owner = _owner(probes)
        offered = {item["id"] for item in _group(_preview(owner, root, tmp_path), "work_folders")["items"]}
        held = next(group for group in owner._plan["groups"] if group["id"] == "work_folders")["excluded"]
        assert [(item.key, item.cause) for item in held] == [("headless:lent", "review_custody_active")]
        return offered, (reads.count(("rows", SOURCE_LOANS)), reads.count(("row", SOURCE_LOANS)))

    assert judge() == ({"direct:spent", "direct:free"}, (1, 0))
    probes.update(_drives(root, [(f"more-{n}", layout, "completed", OLD) for n, layout in
                                 enumerate(("direct", "headless", "direct", "headless"))]))
    offered, loan_reads = judge()
    assert len(offered) == 6 and loan_reads == (1, 0)
    with store.open_store(root, write=False) as txn:
        assert txn.get_row(SOURCE_LOANS, source_drive_key(root, spent)[0]) == {"duties": ["synthetic-discharged"]}


@pytest.mark.parametrize("failure, cause", [
    (lambda: task_store.StoreBusy("synthetic contention", reason="contention"), "store_busy"),
    (lambda: task_store.StoreLost("synthetic loss"), "review_state_unreadable"),
])
def test_an_unreadable_loan_set_holds_every_folder_after_one_attempt(tmp_path, monkeypatch, failure, cause):
    """A busy or unreadable loan set offers nothing on an unproven gate: each finished folder is named in use under the
    retirer's own reason, after one read of the set, not one per folder."""
    from ouroboros.review_state_custody import SOURCE_LOANS

    root = tmp_path / "data"
    probes = _drives(root, [(f"done-{n}", layout, "completed", OLD) for n, layout in enumerate(("direct", "headless", "direct"))])
    _fake_sizer(monkeypatch)
    attempts, real_rows = [], task_store.Txn.set_rows

    def rows(txn, name):
        if name != SOURCE_LOANS:
            return real_rows(txn, name)
        attempts.append(name)
        raise failure()

    monkeypatch.setattr(task_store.Txn, "set_rows", rows)
    owner = _owner(probes)
    folders = _group(_preview(owner, root, tmp_path), "work_folders")
    held = next(group for group in owner._plan["groups"] if group["id"] == "work_folders")["excluded"]
    assert folders["items"] == [] and [item.cause for item in held] == [cause] * 3 and len(attempts) == 1


def test_preview_is_pure(tmp_path, monkeypatch):
    root = tmp_path / "data"
    probes = _drives(root, [("done", "direct", "completed", OLD), ("helper", "headless", "completed", OLD)])
    _fake_sizer(monkeypatch)
    calls = []
    for module, name in ((task_custody, "settle_child_drive"), (headless, "prune_task_drives"), (headless, "prune_headless_task_drives"),
                         (sw, "prune_orphans"), (sw, "prune_execution_snapshots")):
        monkeypatch.setattr(module, name, lambda *a, _name=name, **k: calls.append(_name))
    from ouroboros import body_candidate, task_results

    monkeypatch.setattr(body_candidate, "retention_verdict", lambda *a, **k: calls.append("retention_verdict"))
    monkeypatch.setattr(task_results, "write_task_result", lambda *a, **k: calls.append("write_task_result"))
    with held_open(task_store.store_path(root)):  # SQLite's journal set-up falls outside: every mtime is a write's
        before = tree_state(root, mtimes=True)

        view = _preview(_owner(probes), root, tmp_path)

        assert view["state"] == "ready" and _group(view, "work_folders")["count"] == 2
        assert calls == []
        assert tree_state(root, mtimes=True) == before
    assert not (root / "logs" / "events.jsonl").exists()


def test_the_preview_reads_a_legacy_row_without_filling_its_retention_projection(tmp_path, monkeypatch):
    """An install upgraded from an older body holds rows with a NULL retention projection: the
    preview classifies them in memory (read-only reader) and writes nothing; the drive pass fills it."""
    from ouroboros import store

    root = tmp_path / "data"
    probes = _drives(root, [("legacy", "direct", "completed", OLD)])

    def projection():
        with store.open_store(root, write=False) as txn:
            return txn.conn.execute("SELECT drive_retention_at FROM tasks WHERE task_id='legacy'").fetchone()[0]

    with store.open_store(root, write=True) as txn:
        txn.conn.execute("UPDATE tasks SET drive_retention_at=NULL WHERE task_id='legacy'")
    assert projection() is None
    _fake_sizer(monkeypatch)
    before = sorted((str(path), path.stat().st_mtime_ns) for path in root.rglob("*"))

    view = _preview(_owner(probes), root, tmp_path)

    folders = _group(view, "work_folders")
    assert (folders["count"], folders["unreadable"], folders["inside_wait"]) == (1, 0, 0), "classified from its body, in memory"
    assert projection() is None, "the preview fills no projection"
    assert sorted((str(path), path.stat().st_mtime_ns) for path in root.rglob("*")) == before
    headless.prune_task_drives(root, retention_days=365, live=lambda _t: False, guard=_guard)
    assert projection() is not None, "the drive pass fills it"


def test_a_folder_the_sizing_cannot_list_keeps_an_unknown_size_never_zero(tmp_path, monkeypatch):
    if os.name == "nt" or os.geteuid() == 0:
        pytest.skip("needs a folder this user cannot list")
    root = tmp_path / "data"
    probes = _drives(root, [("locked", "direct", "completed", OLD), ("open", "direct", "completed", OLD)])
    _fake_sizer(monkeypatch)
    owner = _owner(probes)
    listing = _preview(owner, root, tmp_path, measure=False)
    assert listing["state"] == "ready" and _group(listing, "work_folders")["count"] == 2
    locked = root / "task_drives" / "locked"
    locked.chmod(0)  # custody was readable in Preview; only the subsequent size is unknown
    try:
        assert owner.measure(root, tmp_path, listing["plan"]) == {"started": True, "reason": ""}
        _join(owner)
        view = owner.projection(root)
    finally:
        locked.chmod(0o700)
    folders = _group(view, "work_folders")
    assert view["state"] == "ready" and folders["count"] == 2
    items = {item["id"]: item["bytes"] for item in folders["items"]}
    assert "direct:locked" not in items and items["direct:open"] >= 4096, "an unknown size is never a largest item"
    assert folders["bytes"] == items["direct:open"] and folders["bytes_complete"] is False


# ------------------------------------------------------------- B3, B4, B6, B7


def _run(owner, root, tmp_path, groups=("work_folders",)):
    view = owner.projection(root)
    started = owner.start(root, tmp_path, view["plan"], list(groups))
    assert started == {"started": True, "reason": ""}, started
    _join(owner)
    return owner.projection(root)


def test_the_run_frees_a_folder_inside_the_wait_that_the_ordinary_pass_keeps(tmp_path, monkeypatch):
    root = tmp_path / "data"
    probes = _drives(root, [("fresh", "direct", "completed", _recent())])
    ordinary = headless.prune_task_drives(root, live=lambda _t: False, guard=_guard)
    assert ordinary["skipped"] == [{"task_id": "fresh", "reason": "younger_than_retention"}]
    _fake_sizer(monkeypatch)
    owner = _owner(probes)
    _preview(owner, root, tmp_path)

    view = _run(owner, root, tmp_path)
    assert view["state"] == "done"
    run = view["run"]
    assert (run["selected"], run["done"], run["stopped"], run["error"]) == (1, 1, False, None)
    assert not (root / "task_drives" / "fresh").exists()
    assert run["removed"] + run["deleting"] == 1, run
    assert isinstance(run["free_before"], int) and isinstance(run["free_after"], int)
    rows = [json.loads(line) for line in (root / "logs" / "supervisor.jsonl").read_text().splitlines()]
    assert [(row["type"], row["phase"], row["selected"]) for row in rows] == [("storage_free", "done", 1)]


def test_cancelled_child_ending_the_work_shows_the_same_wait_as_maintenance(tmp_path, monkeypatch):
    monkeypatch.setattr("ouroboros.retention.get_gc_retention_days", lambda: 7)
    root = tmp_path / "data"
    date = _recent()
    probes = _drives(root, [("child", "direct", "", date)])
    _add(root, [document("lead", "completed", ts=OLD, _terminal_observed_at=OLD),
                document("child", "cancelled", ts=date, _terminal_observed_at=date, delegation_role="subagent",
                         parent_task_id="lead", root_task_id="lead")])
    ordinary = headless.prune_task_drives(root, retention_days=7, live=lambda _task: False, guard=_guard)
    assert ordinary["skipped"] == [{"task_id": "child", "reason": "younger_than_retention"}]
    group = _group(_preview(_owner(probes, offered=("work_folders",)), root, tmp_path, measure=False), "work_folders")
    assert (group["count"], group["inside_wait"]) == (1, 1)


def test_the_run_names_the_folders_it_freed_in_its_event(tmp_path, monkeypatch):
    """A drive freed by the owner's run left only counts, so a task's missing folder had no remover on record;
    the event names each folder by its preview id, and a kept folder is never named among them."""
    root = tmp_path / "data"
    probes = _drives(root, [("gone", "direct", "completed", OLD), ("busy", "direct", "completed", OLD)])
    monkeypatch.setattr("ouroboros.server_maintenance.DATA_DIR", root)
    _fake_sizer(monkeypatch)
    owner = _owner(probes)
    _preview(owner, root, tmp_path)
    probes["busy"] = True  # in use again between preview and run
    _run(owner, root, tmp_path)
    rows = [json.loads(line) for line in (root / "logs" / "events.jsonl").read_text().splitlines()]
    report, = [row["report"] for row in rows if row["type"] == "storage_free"]
    assert report["removed_ids"] + report["deleting_ids"] == ["direct:gone"] and report["stuck_ids"] == []
    assert report["kept_ids"] == {"direct:busy": "in_use"}
    assert report["kept_causes"] == {"direct:busy": "task_live"}
    assert report["removed"] + report["deleting"] == 1 and report["kept"] == [{"reason": "in_use", "count": 1, "causes": [{"cause": "task_live", "count": 1}]}]


def test_a_folder_not_previewed_is_untouched_and_a_task_live_again_is_kept(tmp_path, monkeypatch):
    root = tmp_path / "data"
    probes = _drives(root, [("first", "direct", "completed", OLD), ("second", "direct", "completed", OLD)])
    _fake_sizer(monkeypatch)
    owner = _owner(probes)
    _preview(owner, root, tmp_path)
    _drives(root, [("late", "direct", "completed", OLD)])  # finished after the preview
    probes["second"] = True  # in use again between preview and run

    view = _run(owner, root, tmp_path)
    run = view["run"]
    assert not (root / "task_drives" / "first").exists()
    assert (root / "task_drives" / "late").is_dir() and (root / "task_drives" / "second").is_dir()
    assert run["kept"] == [{"reason": "in_use", "count": 1, "causes": [{"cause": "task_live", "count": 1}]}]
    assert run["removed"] + run["deleting"] == 1 and run["selected"] == 2


def test_a_free_run_carries_no_untried_adoption_and_keeps_no_rest(tmp_path, monkeypatch):
    """The run goes through the shared pruner with ``only=``. A folder whose adoption its allowance did not reach is
    kept with that reason and named for no later pass: the run takes its folders in name order whatever a background
    pass carries, and leaves that pass's rest and cursor as they are."""
    from ouroboros import drive_pruning, maintenance_jobs
    from tests._store_shared import seed_result

    def unadopted(names):  # finished folders whose answer is still in the folder alone: each needs adoption
        made = _drives(root, [(name, "direct", "completed", OLD) for name in names])
        for name in names:
            seed_result(root / "task_drives" / name, name, {"status": "completed", "result": f"answer of {name}", "artifacts": []})
        return made

    monkeypatch.setattr(drive_pruning, "_ADOPT_PER_PASS_LIMIT", 1)  # a pass's allowance: one adoption
    root = tmp_path / "data"
    probes = {**_drives(root, [("plain", "direct", "completed", OLD)]), **unadopted(["first", "second"])}
    owner = _owner(probes)
    _preview(owner, root, tmp_path, measure=False)
    run = _run(owner, root, tmp_path)["run"]
    assert run["kept"] == [{"reason": "results_pending", "count": 1, "causes": [{"cause": "adoption_deferred", "count": 1}]}]
    assert owner._run["kept_items"] == {"direct:second": "results_pending"} and run["removed"] + run["deleting"] == 2
    assert not (root / "task_drives" / "first").exists() and not (root / "task_drives" / "plain").exists()
    assert maintenance_jobs.job(root, "drive_settlement") is None, "the run wrote no cursor and no rest"

    unadopted(["fourth", "third"])
    rest = {"untried_adoptions": ["third"], "waiting": ["fourth"]}  # what a background pass keeps for its own next turn
    carried = {key: list(value) for key, value in rest.items()}
    report = headless.prune_task_drives(root, retention_days=0, only=["fourth", "third"], live=lambda _t: False, guard=_guard,
                                        budget=None, progress=lambda _report: None, rest=rest)
    assert [row["task_id"] for row in report["pruned"]] == ["fourth"], "name order: a carried folder has no first turn here"
    assert [(row["task_id"], row["reason"]) for row in report["custody_pending"]] == [("third", "adoption_deferred")]
    assert rest == carried and (root / "task_drives" / "third").is_dir()


def test_free_reads_each_related_result_once_across_work_folder_layouts(tmp_path, monkeypatch):
    from collections import Counter

    from ouroboros import drive_use

    root = tmp_path / "data"
    tasks = [("childa", "direct", "completed", OLD), ("childb", "headless", "completed", OLD)]
    probes = _drives(root, tasks)
    _add(root, [document(task, "completed", ts=OLD, parent_task_id="lead", root_task_id="lead")
                for task, *_ in tasks] + [document("lead", "completed", ts=OLD), document("oldunrelated", "completed", ts=OLD)])
    reads = Counter()
    original = drive_use.load_task_result

    def count(root, tid, **kwargs):
        reads[tid] += 1
        return original(root, tid, **kwargs)

    monkeypatch.setattr(drive_use, "load_task_result", count)
    _fake_sizer(monkeypatch)
    view = _preview(_owner(probes), root, tmp_path)
    assert {item["id"] for item in _group(view, "work_folders")["items"]} == {"direct:childa", "headless:childb"}
    assert reads == {"lead": 1, "childa": 1, "childb": 1}


def test_a_childs_work_folder_and_session_scratch_follow_their_own_holders(tmp_path, monkeypatch):
    """The ordinary execution drive stays with the live work even when its
    disposable session scratch becomes releasable after an exact disposition."""
    from ouroboros import session_scratch, test_environment
    from ouroboros.task_results import write_task_result
    from ouroboros.task_status import load_effective_task_result
    from ouroboros.task_tree_ledger import CHILD_RESULT_DISPOSITION_TYPE, tree_ledger_append
    from ouroboros.tools.join_ledger import _child_result_sha256
    from ouroboros.workspace_preflight import release_finished_scratch, session_service_directories

    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(test_environment, "session_scratch_parent", lambda: temp)  # keep scratch below this test
    root = tmp_path / "data"
    probes = _drives(root, [("child", "direct", "completed", OLD)])
    _add(root, [document("child", "completed", ts=OLD, child_drive_root=str(root / "task_drives" / "child"),
                         parent_task_id="lead", root_task_id="lead", delegation_role="subagent"),
                document("lead", "running")])
    (tmp_path / "copy").mkdir()
    scratch = Path(session_service_directories(None, "full-route", access="full", mode="agent", data_root=root,
                                               drive_root=root, task_id="child", key="snap-1",
                                               execution_root=tmp_path / "copy").scratch)
    (scratch / "snapshot.sqlite").write_bytes(b"frozen for one measurement")
    _fake_sizer(monkeypatch)
    owner = _owner(probes)

    view = _preview(owner, root, tmp_path)
    [held] = next(group for group in owner._plan["groups"] if group["id"] == "work_folders")["excluded"]
    assert held.key == "direct:child" and held.cause == "related_work_active"
    assert not [item for item in _group(view, "work_folders")["items"] if item["id"] == "direct:child"]
    drive = root / "task_drives" / "child"
    scratch_release = release_finished_scratch(root, lambda _task: False)
    assert any(hold["class"] == session_scratch.PARENT_DECISION_PENDING for hold in scratch_release["holds"])
    assert (drive / "scratch.bin").is_file() and (scratch / "snapshot.sqlite").is_file()
    digest = _child_result_sha256(load_effective_task_result(root, "child"))
    assert not tree_ledger_append("lead", "decision", "consumed", task_id="lead", payload={
        "type": CHILD_RESULT_DISPOSITION_TYPE, "child_task_id": "child", "disposition": "integrated",
        "child_result_sha256": digest}, allow_child_result_disposition=True, data_root=root).startswith("⚠️")
    assert release_finished_scratch(root, lambda _task: False)["released"]
    assert task_custody.remove_custody_trash(root)["removed"] == 1 and not scratch.exists()
    assert (drive / "scratch.bin").is_file()
    write_task_result(root, "lead", "completed")
    _preview(owner, root, tmp_path)
    run = _run(owner, root, tmp_path)["run"]
    assert run["removed"] + run["deleting"] == 1 and not drive.exists()


@pytest.mark.parametrize("trash_deleted", [False, True])
def test_a_folder_the_cadence_settled_first_counts_once_and_raises_nothing(tmp_path, monkeypatch, trash_deleted):
    root = tmp_path / "data"
    probes = _drives(root, [("shared", "direct", "completed", OLD)])
    _fake_sizer(monkeypatch)
    owner = _owner(probes)
    _preview(owner, root, tmp_path)
    assert headless.prune_task_drives(root, live=lambda _t: False, guard=_guard)["pruned"][0]["task_id"] == "shared"
    if trash_deleted:
        import shutil

        shutil.rmtree(root / "state" / "custody_trash")

    view = _run(owner, root, tmp_path)
    run = view["run"]
    assert view["state"] == "done" and run["error"] is None
    assert run["removed"] + run["deleting"] == 1 and run["kept"] == []
    assert (run["removed"], run["deleting"]) == ((1, 0) if trash_deleted else (0, 1))


def test_a_kept_folder_names_its_reason_and_the_next_run_frees_it(tmp_path, monkeypatch):
    root = tmp_path / "data"
    probes = _drives(root, [("pending", "direct", "completed", OLD)])
    _fake_sizer(monkeypatch)
    real = task_custody.settle_child_drive
    once = {"left": 1}

    def retained_once(canonical_root, task_id, drive, **kwargs):
        if once["left"]:
            once["left"] -= 1
            report = kwargs.get("report")
            if report is not None:
                report.setdefault("skipped", []).append({"task_id": task_id, "reason": "child_refs_pending"})
            return {"status": "retained", "reason": "child_refs_pending", "published": 0}
        return real(canonical_root, task_id, drive, **kwargs)

    monkeypatch.setattr(task_custody, "settle_child_drive", retained_once)
    monkeypatch.setattr(headless, "settle_child_drive", retained_once, raising=False)
    owner = _owner(probes)
    _preview(owner, root, tmp_path)
    view = _run(owner, root, tmp_path)
    assert view["run"]["kept"] == [{"reason": "results_pending", "count": 1, "causes": [{"cause": "child_refs_pending", "count": 1}]}]
    assert (root / "task_drives" / "pending").is_dir()

    _preview(owner, root, tmp_path)
    view = _run(owner, root, tmp_path)
    assert view["run"]["kept"] == [] and view["run"]["removed"] + view["run"]["deleting"] == 1
    assert not (root / "task_drives" / "pending").exists()


@pytest.mark.parametrize("code, reason", [
    ("unread_mailbox_uncustodied", "results_pending"),  # late mail: the next pass unions and carries it
    ("custody_error: ValueError('torn')", "unreadable_record"),
    ("not_own_drive", "other"),  # a code with no owner-facing group stays "for another reason"
])
def test_the_fail_closed_mailbox_and_call_inventory_codes_name_their_owner_facing_reason(code, reason):
    from ouroboros.storage_free import _reason

    assert _reason(code) == reason


# ------------------------------------------------------------------ B8, B10


def test_a_second_run_while_one_runs_is_refused_and_a_replaced_plan_is_outdated(tmp_path, monkeypatch):
    root = tmp_path / "data"
    probes = _drives(root, [("slow", "direct", "completed", OLD)])
    _fake_sizer(monkeypatch)
    owner = _owner(probes)
    _preview(owner, root, tmp_path)
    plan = owner.projection(root)["plan"]
    assert owner.start(root, tmp_path, "someone-elses-plan", ["work_folders"]) == {"started": False, "reason": "preview_outdated"}
    assert owner.start(root, tmp_path, plan, ["../x"]) == {"started": False, "reason": "unknown_group"}
    assert owner.start(root, tmp_path, plan, []) == {"started": False, "reason": "nothing_selected"}
    assert (root / "task_drives" / "slow").is_dir(), "nothing ran"

    release = threading.Event()
    real = task_custody.settle_child_drive

    def slow(*args, **kwargs):
        assert release.wait(30)
        return real(*args, **kwargs)

    monkeypatch.setattr(task_custody, "settle_child_drive", slow)
    assert owner.start(root, tmp_path, plan, ["work_folders"])["started"] is True
    assert owner.start(root, tmp_path, plan, ["work_folders"]) == {"started": False, "reason": "busy"}
    assert owner.preview(root, tmp_path) is False
    release.set()
    _join(owner)
    assert owner.projection(root)["state"] == "done"
    assert owner.start(root, tmp_path, plan, ["work_folders"]) == {"started": False, "reason": "preview_outdated"}


def test_a_migrating_store_offers_nothing_and_nothing_runs(tmp_path, monkeypatch):
    root = tmp_path / "data"
    probes = _drives(root, [("done", "direct", "completed", OLD)])
    from ouroboros import store, task_store

    def migrating(*_args, **_kwargs):
        raise store.StoreMigrating("upgrading")

    monkeypatch.setattr(task_store, "drive_retention_facts", migrating)
    _fake_sizer(monkeypatch)
    view = _preview(_owner(probes), root, tmp_path)
    folders = _group(view, "work_folders")
    assert (folders["count"], folders["unreadable"]) == (0, 1)
    assert (root / "task_drives" / "done").is_dir()


# ------------------------------------------------------------------- B9


def test_removed_bytes_follow_the_trash_and_the_row_carries_the_same_numbers(tmp_path, monkeypatch):
    free_bytes = {"now": 100}
    monkeypatch.setattr("ouroboros.storage_free._free_bytes", lambda _root: free_bytes["now"])
    root = tmp_path / "data"
    probes = _drives(root, [("gone", "direct", "completed", OLD), ("waiting", "direct", "completed", OLD)])
    _fake_sizer(monkeypatch)
    owner = _owner(probes)
    view = _preview(owner, root, tmp_path)
    sizes = {item["id"]: item["bytes"] for item in _group(view, "work_folders")["items"]}
    requested, first = [], []
    from ouroboros import maintenance

    def request(**asked):
        remaining = sum((root / "task_drives" / name).exists() for name in ("gone", "waiting"))
        if not requested:  # the first wake: what the tray and its outcomes read while the run goes on
            now = owner.projection(root)
            rows = owner.items(root, now["plan"], "outcomes", 0, 500, None)["items"]
            first.append((now["state"], now["done"], now["run"]["done"], now["run"]["deleting"], now["run"]["not_started"],
                          {row["id"]: row["outcome"] for row in rows}))
        requested.append((remaining, asked))

    monkeypatch.setattr(maintenance.child, "request", request)

    view = _run(owner, root, tmp_path)
    run = view["run"]
    assert requested[0][0] == 1 and requested[-1][0] == 0, "wake on the first move, not just when both are gone"
    assert first == [("running", 1, 1, 1, 1, {"direct:gone": "deleting", "direct:waiting": "not_started"})], \
        "the move the lane is woken for is the run's already: the lane may delete it at once, never read as not started"
    assert run["not_started"] == 0 and run["done"] == view["done"] == 2
    assert all(asked == {"lane": "trash"} for _, asked in requested), requested
    assert (run["removed"], run["deleting"]) == (0, 2), "moved aside: the maintenance child has not deleted them yet"
    assert run["deleting_bytes"] == sizes["direct:gone"] + sizes["direct:waiting"] and run["removed_bytes"] == 0
    assert run["free_before"] == run["free_after"] == 100
    # The child deletes one entry; the projection follows the trash on the next read.
    trash = root / "state" / "custody_trash"
    gone = next(entry for entry in trash.iterdir() if entry.name.startswith("gone-"))
    import shutil

    shutil.rmtree(gone)
    free_bytes["now"] = 500
    view = owner.projection(root)
    assert (view["run"]["removed"], view["run"]["deleting"]) == (1, 1)
    assert view["run"]["removed_bytes"] == sizes["direct:gone"] and view["run"]["deleting_bytes"] == sizes["direct:waiting"]
    assert view["run"]["free_before"] == 100 and view["run"]["free_after"] == 500
    row = json.loads((root / "logs" / "supervisor.jsonl").read_text().splitlines()[-1])
    assert (row["type"], row["selected"], row["deleting"], row["removed"]) == ("storage_free", 2, 2, 0)
    assert (row["removed_bytes"], row["deleting_bytes"], row["bytes_complete"]) == (0, sizes["direct:gone"] + sizes["direct:waiting"], True)
    assert row["free_after"] == 100, "the event records completion; the UI reads current free space"


def test_a_move_landing_while_the_trash_is_listed_reads_as_still_deleting(tmp_path, monkeypatch):
    """A projection lists the custody trash while the run still moves folders into it. A folder the run moves after the
    listing began was not in it, which proves nothing about its absence: it reads as still being deleted, never as
    removed; a folder moved before the listing and gone from it is removed. Both progress counters are the ones read
    with the moves so classified: the step that moved it is counted."""
    root = tmp_path / "data"
    probes = _drives(root, [("one", "direct", "completed", OLD), ("two", "direct", "completed", OLD)])
    _fake_sizer(monkeypatch)
    owner = _owner(probes)
    _preview(owner, root, tmp_path)
    view = _run(owner, root, tmp_path)
    assert (view["run"]["removed"], view["run"]["deleting"]) == (0, 2)
    run = owner._run
    real_scan = task_custody.custody_trash_scan

    def as_the_run_stood():  # when the listing began: one moved and counted, still running
        run["moved"].remove("direct:two")
        owner._state, owner._progress, run["done"] = "running", {"done": 1, "total": 2}, 1

    def listed_then_moved(root):
        entries, complete = real_scan(root)
        owner._tick(run, 2, ("direct:two",))  # the run moves it, and counts its step, while the listing is read
        return [(name, identity) for name, identity in entries if not name.startswith(("one-", "two-"))], complete

    monkeypatch.setattr(task_custody, "custody_trash_scan", listed_then_moved)
    as_the_run_stood()
    _, (removed, deleting, stuck) = owner._settled(root, run)
    assert (removed, deleting, stuck) == (["direct:one"], ["direct:two"], []), "only a move the listing could see is judged by it"
    as_the_run_stood()
    view = owner.projection(root)
    assert (view["done"], view["run"]["done"], view["run"]["removed"], view["run"]["deleting"], view["run"]["not_started"]) \
        == (2, 2, 1, 1, 0), "a move shown as deleting is never one its progress has not counted yet"


def test_a_trash_lane_that_cannot_be_asked_never_changes_the_run_or_its_record(tmp_path, monkeypatch):
    """Asking the trash lane to look is a nudge with its own cadence behind it: an ask that fails mid-run or at the end
    leaves the run to settle, record and report exactly as it would."""
    root = tmp_path / "data"
    probes = _drives(root, [("one", "direct", "completed", OLD)])
    owner = _owner(probes)
    _preview(owner, root, tmp_path, measure=False)
    from ouroboros import maintenance

    def refused(**_asked):
        raise RuntimeError("the lane cannot be asked")

    monkeypatch.setattr(maintenance.child, "request", refused)
    view = _run(owner, root, tmp_path)
    assert view["state"] == "done" and (view["run"]["removed"], view["run"]["deleting"]) == (0, 1)
    row = json.loads((root / "logs" / "supervisor.jsonl").read_text().splitlines()[-1])
    assert (row["type"], row["phase"], row["deleting"]) == ("storage_free", "done", 1)


def test_a_drive_pass_that_fails_keeps_every_move_it_made(tmp_path, monkeypatch):
    """The drive pass raises after moving two drives, the second told by no progress call: each move is the run's once,
    before the trash lane is asked, and the failed run says what went; nothing it moved reads as not started."""
    from ouroboros import maintenance

    root = tmp_path / "data"
    probes = _drives(root, [("one", "direct", "completed", OLD), ("two", "direct", "completed", OLD)])
    owner = _owner(probes)
    _preview(owner, root, tmp_path, measure=False)
    asked = []
    monkeypatch.setattr(maintenance.child, "request", lambda **_kw: asked.append(list(owner._run["moved"])))

    def failing(_root, *, only, progress, **_kw):
        report = {"pruned": [{"task_id": "one"}], "skipped": [], "errors": [], "deferred": []}
        progress(report)
        report["pruned"].append({"task_id": "two"})
        raise OSError("the drive listing failed")

    monkeypatch.setattr(headless, "prune_task_drives", failing)
    view = _run(owner, root, tmp_path)
    assert (view["state"], view["run"]["error"], view["run"]["not_started"]) == ("failed", "OSError", 0)
    assert owner._run["moved"] == ["direct:one", "direct:two"] and view["run"]["done"] == view["done"] == 2
    assert asked[:2] == [["direct:one"], ["direct:one", "direct:two"]], "each move is the run's before the lane is asked"


def test_a_drive_moved_whose_record_then_fails_is_one_move_and_one_step(tmp_path, monkeypatch):
    """The pass moves a drive, then fails to write its record: that drive is in its moved rows and its error rows
    alike (``_prune_drives``). It is one move and one step of the progress, never a second move nor more steps than
    drives."""
    from ouroboros import maintenance

    root = tmp_path / "data"
    probes = _drives(root, [("one", "direct", "completed", OLD), ("two", "direct", "completed", OLD)])
    owner = _owner(probes)
    _preview(owner, root, tmp_path, measure=False)
    seen = []
    monkeypatch.setattr(maintenance.child, "request",
                        lambda **_kw: seen.append((owner._progress["done"], list(owner._run["moved"]))))

    def its_record_fails(_root, *, only, progress, **_kw):  # one call tells both rows of "one"
        report = {"pruned": [{"task_id": "one"}], "skipped": [], "deferred": [],
                  "errors": [{"task_id": "one", "error": "OSError: the record was not written"}]}
        report["pruned"].append({"task_id": "two"})
        progress(report)
        return report

    monkeypatch.setattr(headless, "prune_task_drives", its_record_fails)
    view = _run(owner, root, tmp_path)
    assert seen[0] == (2, ["direct:one", "direct:two"]) and view["done"] == view["total"] == view["run"]["done"] == 2
    assert owner._run["moved"] == ["direct:one", "direct:two"]
    assert (view["run"]["failed"], view["run"]["not_started"], view["run"]["removed"] + view["run"]["deleting"]) == (0, 0, 2)


def test_every_drive_the_pass_judged_is_the_runs_once_though_the_listing_then_fails(tmp_path, monkeypatch):
    """The real pass tells each drive's row as it writes it, a kept or a failed one like a moved one: the run has it
    before the next drive is looked at, and before the trash lane is asked. The other layout's listing then fails: what
    was judged stands, once, each with its reason, and only the drive never reached reads as not started."""
    from ouroboros import drive_pruning, maintenance

    root = tmp_path / "data"
    probes = _drives(root, [*((name, "headless", "completed", OLD) for name in ("again", "broken", "moved")),
                            ("never", "direct", "completed", OLD)])
    owner = _owner(probes)
    _preview(owner, root, tmp_path, measure=False)
    _add(root, [document("again", "running", ts=OLD)])  # at work again since the preview: kept before any settlement
    asked, looked = [], []
    monkeypatch.setattr(maintenance.child, "request", lambda **_kw: asked.append(
        (owner._run["done"], dict(owner._run["kept_items"]), list(owner._run["failed"]), list(owner._run["moved"]))))
    listed, looked_at, settle = drive_pruning.drive_candidates, drive_pruning.validate_task_id, task_custody.settle_child_drive

    def failing_listing(base, *args, **kwargs):
        if base.name == headless.TASK_DRIVES_DIR.name:
            looked.append(("never", owner._run["done"]))
            raise OSError("the drive listing failed")
        return listed(base, *args, **kwargs)

    def settled(canonical_root, task_id, drive, **kwargs):
        if task_id == "broken":
            raise RuntimeError("its settlement broke")
        return settle(canonical_root, task_id, drive, **kwargs)

    monkeypatch.setattr(drive_pruning, "drive_candidates", failing_listing)
    monkeypatch.setattr(drive_pruning, "validate_task_id",
                        lambda task_id: looked.append((task_id, owner._run["done"])) or looked_at(task_id))
    monkeypatch.setattr(task_custody, "settle_child_drive", settled)
    view = _run(owner, root, tmp_path)
    assert looked == [("again", 0), ("broken", 1), ("moved", 2), ("never", 3)], "each row is the run's before the next drive"
    assert asked[0] == (3, {"headless:again": "in_use"}, ["headless:broken"], ["headless:moved"])
    run = view["run"]
    assert (view["state"], run["error"], run["done"], run["not_started"], run["failed"], run["deleting"]) == ("failed", "OSError", 3, 1, 1, 1)
    assert run["kept"] == [{"reason": "in_use", "count": 1, "causes": [{"cause": "parent_not_terminal", "count": 1}]}]


@pytest.mark.parametrize("cadence_first", [False, True])
@pytest.mark.parametrize("held", ["direct", "headless"])
def test_two_drives_of_one_task_each_follow_their_own_trash_entry(tmp_path, monkeypatch, held, cadence_first):
    """One task may own a helper and a direct drive. The trash lane deletes one entry and cannot delete the other: each
    folder reads its own outcome, by the entry its move became. One the background moved before the run has no entry
    the run was told of: it is the task's other one."""
    from ouroboros import maintenance, maintenance_retirement

    root, trash = tmp_path / "data", tmp_path / "data" / "state" / "custody_trash"
    probes = _drives(root, [("both", "direct", "completed", OLD), ("both", "headless", "completed", OLD)])
    monkeypatch.setattr(maintenance.child, "request", lambda **_asked: None)
    owner = _owner(probes)
    view = _preview(owner, root, tmp_path, measure=False)
    assert {item["id"] for item in _group(view, "work_folders")["items"]} == {"direct:both", "headless:both"}
    first = {}
    if cadence_first:
        assert headless.prune_task_drives(root, live=lambda _t: False, guard=_guard)["pruned"]
        first = {"direct:both": next(trash.iterdir()).name}
    view = _run(owner, root, tmp_path)
    assert (view["run"]["deleting"], view["run"]["kept"], view["run"]["failed"]) == (2, [], 0)
    told = owner._run["trash"]
    assert set(told) == {"direct:both", "headless:both"} - set(first)
    entries = {**told, **first}
    assert sorted(entries.values()) == sorted(entry.name for entry in trash.iterdir()) and len(set(entries.values())) == 2
    remove = maintenance_retirement._remove_entry

    def one_is_held_open(entry):
        if entry.name == entries[f"{held}:both"]:
            raise PermissionError(13, "a file in it is held open", str(entry))
        remove(entry)

    monkeypatch.setattr(maintenance_retirement, "_remove_entry", one_is_held_open)
    assert maintenance.run_job(root, "custody_trash")["state"] == "failed"
    view = owner.projection(root)
    rows = owner.items(root, view["plan"], "outcomes", 0, 500, None)["items"]
    freed = {"direct": "headless", "headless": "direct"}[held]
    assert {row["id"]: row["outcome"] for row in rows} == {f"{held}:both": "stuck", f"{freed}:both": "removed"}
    assert (view["run"]["removed"], view["run"]["deleting"], view["run"]["stuck"]) == (1, 0, 1)


def test_a_drive_in_the_trash_is_its_entry_whatever_the_pass_says_of_it_later(tmp_path, monkeypatch):
    """The folder is moved, then the interlock fails to close and a late writer makes its old path again: the pass
    writes it kept. Its entry was named at the move, so the run says deleting, then removed, never failed."""
    from ouroboros import maintenance

    root = tmp_path / "data"
    probes = _drives(root, [("late", "direct", "completed", OLD)])
    drive = root / "task_drives" / "late"

    @contextlib.contextmanager
    def fails_to_close(stop=None):
        yield True
        drive.mkdir()
        raise OSError("the interlock did not close")

    monkeypatch.setattr(maintenance.child, "request", lambda **_asked: None)
    owner = FreeSpace(live=lambda task_id: probes.get(task_id, False), guard=fails_to_close)
    _preview(owner, root, tmp_path, measure=False)
    run = _run(owner, root, tmp_path)["run"]
    [entry] = (root / "state" / "custody_trash").iterdir()
    assert drive.is_dir() and owner._run["trash"] == {"direct:late": entry.name}
    assert (run["deleting"], run["failed"], run["kept"]) == (1, 0, [])
    assert task_custody.remove_custody_trash(root)["removed"] == 1
    run = owner.projection(root)["run"]
    assert (run["removed"], run["deleting"], run["failed"]) == (1, 0, 0)


def test_only_the_free_run_is_told_the_entry_a_moved_drive_became(tmp_path):
    """A settlement asked on its own and the background pass answer as they always did: no entry is named."""
    root = tmp_path / "data"
    _drives(root, [("alone", "direct", "completed", OLD), ("cadence", "direct", "completed", OLD)])
    outcome = task_custody.settle_child_drive(root, "alone", root / "task_drives" / "alone", live=lambda _t: False, guard=_guard)
    assert outcome["status"] == "removed" and set(outcome) == {"status", "reason", "published"}
    report = headless.prune_task_drives(root, live=lambda _t: False, guard=_guard)
    assert [row["task_id"] for row in report["pruned"]] == ["cadence"] and "trash" not in report


_REAL_SCANDIR = os.scandir


class _WindowsListing:
    """``os.scandir`` of one folder as Windows hands it out: ``DirEntry.stat`` there carries no inode,
    device or link count, so an identity read from the listing never equals an ``lstat`` of the entry."""

    def __init__(self, path):
        self._listing = _REAL_SCANDIR(path)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self._listing.close()

    def __iter__(self):
        return self

    def __next__(self):
        entry = next(self._listing)
        info = entry.stat(follow_symlinks=False)
        listed = SimpleNamespace(st_mode=info.st_mode, st_size=info.st_size, st_mtime_ns=info.st_mtime_ns,
                                 st_ino=0, st_dev=0, st_nlink=0)
        return SimpleNamespace(name=entry.name, path=entry.path, is_dir=entry.is_dir, is_symlink=entry.is_symlink,
                               stat=lambda follow_symlinks=True: listed)


def _windows_listing_of(monkeypatch, folder):
    """Every ``os.scandir`` of FOLDER returns a Windows-shaped listing; any other folder its real one."""
    monkeypatch.setattr(os, "scandir", lambda path=".": _WindowsListing(path) if isinstance(path, (str, os.PathLike))
                        and Path(path) == folder else _REAL_SCANDIR(path))


def _unreadable_trash_identity(monkeypatch, entry):
    """This pass cannot read ENTRY's identity (a denied or transient ``lstat``); the name is still there."""
    real_lstat, real_path_lstat = os.lstat, Path.lstat

    def unread(path, *args, **kwargs):
        if isinstance(path, (str, os.PathLike)) and Path(path) == entry:
            raise PermissionError(13, "the entry's identity is unreadable", str(path))
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", unread)
    # Path.lstat calls stat(follow_symlinks=False) on supported interpreters, not os.lstat.
    monkeypatch.setattr(Path, "lstat", lambda path: unread(path) if path == entry else real_path_lstat(path))


def test_a_trash_listing_that_cannot_read_an_entry_is_not_a_confirmed_absence(tmp_path, monkeypatch):
    """The name is listed and its identity is not read: an unread identity, never a removal.
    Charging it as absence spawns the child on every tick for a retirement wake that was never lost;
    the entry's own retry look still reaches it, so the job rests here."""
    from ouroboros import maintenance, maintenance_jobs

    root, owner, _released = _stuck_trash_entry(tmp_path, monkeypatch)
    [entry] = list((root / "state" / "custody_trash").iterdir())
    row = maintenance_jobs.job(root, "custody_trash")
    assert entry.name in (row.get("stuck") or {}) or entry.name in (row.get("held") or {}), "the pass recorded it"

    _unreadable_trash_identity(monkeypatch, entry)
    assert "custody_trash" not in maintenance.due(root), "an unread name is no reason to spawn the child"
    assert maintenance_jobs.job(root, "custody_trash").get("stuck") == row.get("stuck"), "the recorded entry stands"
    assert task_custody.custody_trash_entries(root) == [], "the name is there; only its identity is unread"
    assert task_custody.custody_trash_scan(root) == ([(entry.name, None)], True)
    view = owner.projection(root)["run"]
    assert (view["removed"], view["deleting"], view["stuck"], view["not_started"]) == (0, 1, 0, 0)
    assert view["removed_bytes"] == 0



def _stuck_trash_entry(tmp_path, monkeypatch):
    """A freed drive whose trash entry the maintenance child could not remove (a file in it is held
    open): the job records the entry's identity as it saw it, and both the job's due check and the
    run view compare the entry against that very record. The trash folder is listed the way Windows
    lists it (no inode), so an identity read from the listing would never match. Returns the data
    root, the storage owner and the real removal (the hold released)."""
    from ouroboros import maintenance, maintenance_retirement

    root = tmp_path / "data"
    probes = _drives(root, [("gone", "direct", "completed", OLD)])
    _fake_sizer(monkeypatch)
    monkeypatch.setattr(maintenance.child, "request", lambda **_asked: None)
    owner = _owner(probes)
    _preview(owner, root, tmp_path)
    view = _run(owner, root, tmp_path)
    assert (view["run"]["removed"], view["run"]["deleting"], view["run"]["stuck"]) == (0, 1, 0)

    def held_open(entry):
        raise PermissionError(13, "a file in it is held open", str(entry))

    released = maintenance_retirement._remove_entry
    _windows_listing_of(monkeypatch, root / "state" / "custody_trash")
    monkeypatch.setattr(maintenance_retirement, "_remove_entry", held_open)
    assert maintenance.run_job(root, "custody_trash") == {"state": "failed", "items": 0}
    assert "custody_trash" not in maintenance.due(root), "a stuck entry is no reason to spawn the child"
    view = owner.projection(root)
    assert (view["run"]["removed"], view["run"]["deleting"], view["run"]["stuck"]) == (0, 0, 1)
    return root, owner, released


def test_a_stuck_trash_entry_is_retried_whenever_the_child_runs(tmp_path, monkeypatch):
    """A released handle changes neither the entry's inode nor its time (Windows, an antivirus
    scan), so the entry stays honestly stuck and is no reason to spawn the child; the child still
    retries it whenever it runs for another job, and then it is removed."""
    from ouroboros import maintenance, maintenance_jobs, maintenance_retirement

    root, owner, released = _stuck_trash_entry(tmp_path, monkeypatch)
    # Still held: the child's retry walks the entry again but commits nothing (the store does not move,
    # so no job that waits on a store write is re-armed by it).
    revision, row = maintenance._store_facts(root)["revision"], maintenance_jobs.job(root, "custody_trash")
    assert maintenance.run_job(root, "custody_trash") == {"state": "failed", "items": 0}
    assert maintenance._store_facts(root)["revision"] == revision and maintenance_jobs.job(root, "custody_trash") == row
    monkeypatch.setattr(maintenance_retirement, "_remove_entry", released)  # the hold is gone; nothing in the entry changed
    assert "custody_trash" not in maintenance.due(root)
    assert owner.projection(root)["run"]["stuck"] == 1
    assert maintenance.run_job(root, "custody_trash") == {"state": "done", "items": 1}
    view = owner.projection(root)
    assert (view["run"]["removed"], view["run"]["deleting"], view["run"]["stuck"]) == (1, 0, 0)
    assert maintenance.run_job(root, "custody_trash") is None, "an empty trash rests"


def test_a_stuck_entry_removed_just_before_storebusy_still_gets_its_retirement_scheduled(tmp_path, monkeypatch):
    """An unchanged stuck entry leaves no ``retire_owed`` bit, so the pass that finally removes it
    and then loses its retirement wake to StoreBusy leaves no trace in the row: the next pass must
    read the recorded entry's absence from a complete listing, even beside an unreadable identity."""
    import pytest
    from ouroboros import maintenance, maintenance_jobs, maintenance_retirement, session_scratch, store

    root, _owner, released = _stuck_trash_entry(tmp_path, monkeypatch)
    assert maintenance.run_job(root, "custody_trash") == {"state": "failed", "items": 0}  # recorded stuck
    row = maintenance_jobs.job(root, "custody_trash")
    assert row["stuck"]
    monkeypatch.setattr(maintenance_retirement, "_remove_entry", released)  # this attempt removes the entry
    schedule = maintenance_retirement.schedule_in

    def refused(*_args, **_kwargs):
        raise store.StoreBusy("the store did not answer")

    monkeypatch.setattr(maintenance_retirement, "schedule_in", refused)
    with pytest.raises(store.StoreBusy):  # the removal lands; the wake that books retirement does not
        maintenance.run_job(root, "custody_trash")
    row = maintenance_jobs.job(root, "custody_trash")
    assert row["stuck"] and "retire_owed" not in row  # the row still records an entry that is gone
    gone = next(iter(row["stuck"]))
    assert not (root / "state" / "custody_trash" / gone).exists()
    sibling = root / "state" / "custody_trash" / "unread-0123456789ab"
    sibling.mkdir()
    # Its producer holds it. The name still enumerates; only its identity observation fails.
    monkeypatch.setattr(session_scratch, "release_trash_entry", lambda _root, _entry, owed=None, **kwargs: (True, []))
    _unreadable_trash_identity(monkeypatch, sibling)
    monkeypatch.setattr(maintenance_retirement, "schedule_in", schedule)
    assert task_custody.custody_trash_scan(root) == ([(sibling.name, None)], True)
    assert "custody_trash" in maintenance.due(root, lane="trash"), "an unreadable sibling conceals no absence"
    assert maintenance.run_job(root, "custody_trash") == {"state": "failed", "items": 0}
    settled = maintenance_jobs.job(root, "custody_trash")
    assert set(settled["stuck"]) == {sibling.name} and "retire_owed" not in settled
    assert sibling.is_dir()
    wake = maintenance_jobs.job(root, maintenance_retirement.JOB)
    assert wake["next_due"] is not None
    assert "custody_trash" not in maintenance.due(root, lane="trash")
    maintenance.run_job(root, "custody_trash")
    assert maintenance_jobs.job(root, maintenance_retirement.JOB) == wake


def test_a_trash_entry_the_child_could_not_delete_is_stuck_until_it_changes(tmp_path, monkeypatch):
    from ouroboros import maintenance

    root, owner, _released = _stuck_trash_entry(tmp_path, monkeypatch)
    # The entry changed (the owner released a file): the child will retry, so it is deleting again.
    [name] = [entry.name for entry in (root / "state" / "custody_trash").iterdir()]
    (root / "state" / "custody_trash" / name / "released.bin").write_bytes(b"x")
    assert "custody_trash" in maintenance.due(root)
    view = owner.projection(root)
    assert (view["run"]["removed"], view["run"]["deleting"], view["run"]["stuck"]) == (0, 1, 0)
    row = json.loads((root / "logs" / "supervisor.jsonl").read_text().splitlines()[-1])
    assert (row["type"], row["deleting"], row["stuck"]) == ("storage_free", 1, 0)
    # Still held, the retry fails again; it records the entry's new identity, so the job rests instead of
    # spawning the child on every maintenance tick (a state-only write condition would keep the old one).
    from ouroboros import maintenance as maintenance_module
    assert maintenance_module.run_job(root, "custody_trash") == {"state": "failed", "items": 0}
    assert "custody_trash" not in maintenance_module.due(root), "a retried stuck entry is no reason to spawn again"


# ------------------------------------------------------------------- B11


def test_a_closed_generation_stops_the_run_between_settlements(tmp_path, monkeypatch):
    root = tmp_path / "data"
    probes = _drives(root, [("one", "direct", "completed", OLD), ("two", "direct", "completed", OLD)])
    _fake_sizer(monkeypatch)
    owner = _owner(probes)
    _preview(owner, root, tmp_path)
    from ouroboros import server_maintenance

    closed = {"now": False}
    monkeypatch.setattr(server_maintenance, "_stop_requested", lambda *_a, **_k: closed["now"])
    real = task_custody.settle_child_drive

    def settle_then_close(*args, **kwargs):
        outcome = real(*args, **kwargs)
        closed["now"] = True  # a restart lands after the first move
        return outcome

    monkeypatch.setattr(task_custody, "settle_child_drive", settle_then_close)
    from ouroboros import maintenance

    requested = []
    monkeypatch.setattr(maintenance.child, "request", lambda **asked: requested.append(asked))
    view = _run(owner, root, tmp_path)
    assert view["state"] == "stopped" and view["run"]["stopped"] is True
    assert requested and all(asked == {"lane": "trash"} for asked in requested), "what moved before the stop is the trash lane's"
    assert "run stopped" in request_sentence({"actor": "owner", "outcome": view["run"]})
    assert view["run"]["removed"] + view["run"]["deleting"] == 1 and view["run"]["done"] == 1
    assert sum(1 for name in ("one", "two") if (root / "task_drives" / name).is_dir()) == 1, "nothing half-moved"
    row = json.loads((root / "logs" / "supervisor.jsonl").read_text().splitlines()[-1])
    assert row["type"] == "storage_free" and row["phase"] == "stopped"


def test_cancel_during_the_count_keeps_the_list_as_it_was_and_kills_the_sizing_child(tmp_path, monkeypatch):
    root = tmp_path / "data"
    probes = _drives(root, [("done", "direct", "completed", OLD)])
    hold = threading.Event()
    spawned = _fake_sizer(monkeypatch, hold=hold)
    owner = _owner(probes)
    ready = _preview(owner, root, tmp_path, measure=False)
    assert owner.measure(root, tmp_path, ready["plan"]) == {"started": True, "reason": ""}
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and not spawned:
        time.sleep(0.01)
    assert owner.projection(root)["state"] == "measuring" and owner.live_children()
    assert owner.cancel() is True
    hold.set()
    _join(owner)
    assert spawned[0].killed
    view = owner.projection(root)  # the Stop leaves the list as it was: the same plan, uncounted, every choice valid
    assert (view["state"], view["plan"], view["revision"], view["error"]) == ("ready", ready["plan"], 0, None)
    assert view["groups"] == ready["groups"] and view["pool"] == ready["pool"]
    assert owner.cancel() is False
    assert _run(owner, root, tmp_path)["state"] == "done", "Remove goes on from the same list"


def test_stop_never_waits_for_a_request_holding_the_lock(tmp_path, monkeypatch):
    """Panic calls Stop on its own thread before any worker or engine request (``execute_panic_stop``). A page
    request holding the lock (a preview or run being started over a large plan) from the moment the sizing spawn
    returns delays neither the child's publication, nor Stop, nor the kill, and the count settles as stopped."""
    import ouroboros.startup_historical_audit as audit

    root = tmp_path / "data"
    probes = _drives(root, [("done", "direct", "completed", OLD)])
    hold = threading.Event()
    spawned = _fake_sizer(monkeypatch, hold=hold)
    owner = _owner(probes)
    holding, release = threading.Event(), threading.Event()
    fake = audit.spawn_maintenance_job
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    held = []

    def request():
        with owner._lock:
            holding.set()
            assert release.wait(30)

    def spawn_then_a_request_holds_the_lock(*args, **kwargs):
        publish = kwargs["on_spawn"]

        def with_reader(child):
            held.append(pool.submit(request))
            assert holding.wait(10)
            publish(child)

        return fake(*args, **{**kwargs, "on_spawn": with_reader})

    monkeypatch.setattr(audit, "spawn_maintenance_job", spawn_then_a_request_holds_the_lock)
    ready = _preview(owner, root, tmp_path, measure=False)  # the listing spawns nothing
    try:
        assert owner.measure(root, tmp_path, ready["plan"])["started"] is True
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not (spawned and owner._process is spawned[0]):
            time.sleep(0.01)  # the sizing thread publishes the child inside the spawn, with no lock
        assert spawned and owner._process is spawned[0] and owner._lock.locked(), "published while the request holds the lock"
        pool.submit(owner.stop).result(timeout=5)  # blocked direction: Stop returns while the request holds the lock
        assert spawned[0].killed and owner._lock.locked(), "the child is signalled before the request lets go"
    finally:
        release.set()
        hold.set()
        pool.shutdown(wait=True)
    held[0].result()
    _join(owner)
    view = owner.projection(root)  # still-working direction: the stop settles exactly as the owner's Cancel does
    assert (view["state"], view["plan"], view["revision"], view["groups"]) == ("ready", ready["plan"], 0, ready["groups"])
    assert owner.preview(root, tmp_path) is False and owner.cancel() is False, "after Stop nothing starts"
    assert owner.measure(root, tmp_path, ready["plan"]) == {"started": False, "reason": "busy"}


@pytest.mark.parametrize("press", ["stop", "cancel"])
def test_a_stop_or_cancel_reaches_a_sizing_child_spawned_moments_before(tmp_path, monkeypatch, press):
    """Stop or Cancel lands after the sizing child is spawned and before the sizing thread publishes it: the
    publication itself signals that child before the spawn's custody record (published with no lock, so a flag set
    before is seen either way), and the count settles with the list as it was."""
    import ouroboros.startup_historical_audit as audit

    root = tmp_path / "data"
    probes = _drives(root, [("done", "direct", "completed", OLD)])
    hold = threading.Event()
    spawned = _fake_sizer(monkeypatch, hold=hold)
    owner = _owner(probes)
    fake = audit.spawn_maintenance_job

    def spawn_then_press(*args, **kwargs):
        publish = kwargs["on_spawn"]

        def after_stop(child):
            getattr(owner, press)()  # nothing is published yet: this can only set the flag
            assert not child.killed
            publish(child)
            assert child.killed, "signalled inside the publication, before any custody record"

        return fake(*args, **{**kwargs, "on_spawn": after_stop})

    monkeypatch.setattr(audit, "spawn_maintenance_job", spawn_then_press)
    ready = _preview(owner, root, tmp_path, measure=False)
    try:
        assert owner.measure(root, tmp_path, ready["plan"])["started"] is True
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not (spawned and spawned[0].killed):
            time.sleep(0.01)
        # blocked direction: the publication signals the child
        assert spawned and spawned[0].killed, "the sizing thread signals the child it publishes after a press"
    finally:
        hold.set()
    _join(owner)
    view = owner.projection(root)  # still-working direction: the count settles as a Cancel leaves it
    assert (view["state"], view["plan"], view["revision"]) == ("ready", ready["plan"], 0)


def test_the_list_is_ready_with_every_name_and_no_size_and_removing_never_waits_for_one(tmp_path, monkeypatch):
    """Ready is the whole list, names, ids and groups, and nothing is counted. No child
    is spawned, every size and sum is unknown (never 0), each list's version is the plan's revision 0, and Remove
    removes the chosen ids at once; what it moved has no counted size, said so on the wire and in the row."""
    root = tmp_path / "data"
    probes = _drives(root, [("one", "direct", "completed", OLD), ("two", "direct", "completed", OLD)])
    spawned = _fake_sizer(monkeypatch)
    owner = _owner(probes)
    view = _preview(owner, root, tmp_path, measure=False)
    assert (view["state"], view["revision"], view["error"]) == ("ready", 0, None) and not spawned
    folders = _group(view, "work_folders")
    assert (folders["count"], folders["bytes"], folders["bytes_complete"]) == (2, None, False)
    assert [(item["id"], item["bytes"]) for item in folders["items"]] == [("direct:one", None), ("direct:two", None)], \
        "a sample named by id, never ranked by a size"
    assert (view["pool"]["count"], view["pool"]["bytes"], view["pool"]["bytes_complete"]) == (2, None, False)
    page = owner.items(root, view["plan"], "pool", 0, 50, None)
    assert page["version"] == f"{view['plan']}.0" and [row["id"] for row in page["items"]] == ["direct:one", "direct:two"]
    assert all(row["bytes"] is None and row["bytes_complete"] is False for row in page["items"])
    assert owner.start(root, tmp_path, view["plan"], None, items=["direct:one"]) == {"started": True, "reason": ""}
    _join(owner)
    run = owner.projection(root)["run"]
    assert not spawned and (run["selected"], run["removed"] + run["deleting"]) == (1, 1)
    assert (run["deleting_bytes"], run["bytes_complete"]) == (None, False), "moved, its size unknown, never zero"
    assert not (root / "task_drives" / "one").exists() and (root / "task_drives" / "two").is_dir()
    row = json.loads((root / "logs" / "supervisor.jsonl").read_text().splitlines()[-1])
    assert (row["type"], row["deleting"], row["deleting_bytes"], row["bytes_complete"]) == ("storage_free", 1, None, False)


def test_a_count_publishes_the_same_list_as_its_next_revision(tmp_path, monkeypatch):
    """Count sizes keeps the plan and its ids; the sized list is published whole as its next revision, largest first,
    so a page read at the old version answers ``view_changed`` and the reader reads it again from the start."""
    root = tmp_path / "data"
    probes = _drives(root, [("one", "direct", "completed", OLD), ("two", "direct", "completed", OLD)])
    (root / "task_drives" / "two" / "more.bin").write_bytes(b"m" * 8192)
    spawned = _fake_sizer(monkeypatch)
    owner = _owner(probes)
    ready = _preview(owner, root, tmp_path, measure=False)
    before = owner.items(root, ready["plan"], "pool", 0, 50, None)
    assert owner.measure(root, tmp_path, ready["plan"]) == {"started": True, "reason": ""}
    _join(owner)
    view = owner.projection(root)
    assert (view["state"], view["plan"], view["revision"], view["error"]) == ("ready", ready["plan"], 1, None)
    assert len(spawned) == 1 and (view["done"], view["total"]) == (2, 2)
    from ouroboros import storage_free_view

    def unexpected_sort(*_args, **_kwargs):
        pytest.fail("pool page reads must not sort the revision again")

    monkeypatch.setattr(storage_free_view, "sorted", unexpected_sort, raising=False)
    assert owner.items(root, ready["plan"], "pool", 0, 50, before["version"]) == {"error": "view_changed"}
    first = owner.items(root, ready["plan"], "pool", 0, 1, None)
    second = owner.items(root, ready["plan"], "pool", first["next_cursor"], 1, first["version"])
    after = owner.items(root, ready["plan"], "pool", 0, 50, second["version"])
    assert second["next_cursor"] is None and first["items"] + second["items"] == after["items"]
    assert after["version"] == f"{ready['plan']}.1" and [row["id"] for row in after["items"]] == ["direct:two", "direct:one"]
    assert all(row["bytes"] >= 4096 and row["bytes_complete"] for row in after["items"])
    assert (view["pool"]["bytes"], view["pool"]["bytes_complete"]) == (sum(row["bytes"] for row in after["items"]), True)


def test_a_failed_count_keeps_the_list_and_says_why(tmp_path, monkeypatch):
    """A count that fails publishes nothing: the plan and its revision stay, the failure is said, and Remove still
    removes from the same list. Its child, still running when its read failed (no wait on that path), stays in the
    exit census and under the server's Stop until it exits, never under a later Cancel."""
    import ouroboros.startup_historical_audit as audit

    root = tmp_path / "data"
    probes = _drives(root, [("one", "direct", "completed", OLD)])
    spawned = _fake_sizer(monkeypatch)
    fake = audit.spawn_maintenance_job

    def failing(*args, **kwargs):
        child = fake(*args, **kwargs)
        child._lines = [b'{"status":"failed","message":"The disk did not answer."}\n']
        child.poll = lambda: -9 if child.killed else None  # it said it failed and has not exited yet
        return child

    monkeypatch.setattr(audit, "spawn_maintenance_job", failing)
    owner = _owner(probes)
    ready = _preview(owner, root, tmp_path, measure=False)
    assert owner.measure(root, tmp_path, ready["plan"])["started"] is True
    _join(owner)
    view = owner.projection(root)
    assert (view["state"], view["plan"], view["revision"]) == ("ready", ready["plan"], 0)
    assert view["error"] == "The disk did not answer." and view["groups"] == ready["groups"]
    assert owner._process is None and owner.live_children() == spawned and owner.cancel() is False
    view = _run(owner, root, tmp_path)
    assert view["state"] == "done" and view["error"] is None and view["run"]["removed"] + view["run"]["deleting"] == 1
    assert not spawned[0].killed and owner.live_children() == spawned, "the run's own work never ends it"
    owner.stop()
    assert spawned[0].killed and owner.live_children() == []


def test_a_count_child_whose_custody_record_failed_stays_under_stop_until_it_exits(tmp_path, monkeypatch):
    """The spawn publishes the child, then its custody record is refused and the spawn raises with the child not seen to
    exit (its kill unconfirmed): the count fails and keeps the list; the child stays in the exit census and under the
    server's Stop, never under a later operation's Cancel."""
    import ouroboros.startup_historical_audit as audit

    root = tmp_path / "data"
    probes = _drives(root, [("one", "direct", "completed", OLD)])
    spawned = _fake_sizer(monkeypatch)
    fake = audit.spawn_maintenance_job

    def published_then_refused(*args, **kwargs):
        child = fake(*args, **kwargs)
        child.poll = lambda: -9 if child.killed else None
        raise RuntimeError("The count could not be recorded.")

    monkeypatch.setattr(audit, "spawn_maintenance_job", published_then_refused)
    owner = _owner(probes)
    ready = _preview(owner, root, tmp_path, measure=False)
    assert owner.measure(root, tmp_path, ready["plan"])["started"] is True
    _join(owner)
    view = owner.projection(root)
    assert (view["state"], view["revision"], view["error"]) == ("ready", 0, "The count could not be recorded.")
    assert owner._process is None and owner.live_children() == spawned and owner.cancel() is False
    owner.stop()
    assert spawned[0].killed and owner.live_children() == []


def test_a_stop_accepted_as_the_count_ends_keeps_the_list_as_it_was(tmp_path, monkeypatch):
    """Stop takes the lock after the count returned its sizes and before they are published: the publication rechecks
    Stop under the lock, so the accepted Stop wins and the list stays at its revision, uncounted."""
    root = tmp_path / "data"
    probes = _drives(root, [("one", "direct", "completed", OLD)])
    _fake_sizer(monkeypatch)
    owner = _owner(probes)
    ready = _preview(owner, root, tmp_path, measure=False)
    counted = owner._sizes

    def count_then_stop(*args):
        sizes = counted(*args)
        assert sizes and owner.cancel() is True  # the sizes are in hand; nothing is published yet
        return sizes

    monkeypatch.setattr(owner, "_sizes", count_then_stop)
    assert owner.measure(root, tmp_path, ready["plan"])["started"] is True
    _join(owner)
    view = owner.projection(root)
    assert (view["state"], view["plan"], view["revision"], view["error"]) == ("ready", ready["plan"], 0, None)
    assert view["pool"]["bytes"] is None and owner.cancel() is False


def test_a_stopped_count_whose_child_is_not_seen_to_exit_says_so_even_when_the_count_failed(tmp_path, monkeypatch):
    """Stop is accepted while the sizing child talks, the system refuses its kill, and the child then reports a
    failure without exiting (no wait on that path). The count ends as the Stop it accepted, never as a failed count,
    and says its child was not seen to exit: ``exit_unconfirmed``, the list as it was, no error. The child stays in the
    exit census and under the server's Stop until it exits; the next operation's own Stop says ``stopped``."""
    import ouroboros.startup_historical_audit as audit

    root = tmp_path / "data"
    probes = _drives(root, [("one", "direct", "completed", OLD)])
    hold = threading.Event()
    spawned = _fake_sizer(monkeypatch, hold=hold)
    fake, kills, gone = audit.spawn_maintenance_job, [], threading.Event()

    def refused_kill():
        kills.append(1)
        raise PermissionError(1, "Operation not permitted")

    def stubborn(*args, on_spawn, **kwargs):
        def published(child):  # as it is before anyone can press: its report, its refused kill, its exit unseen
            child._lines = [b'{"status":"failed","message":"The disk did not answer."}\n']
            child.kill, child.poll = refused_kill, lambda: 0 if gone.is_set() else None
            on_spawn(child)

        return fake(*args, on_spawn=published, **kwargs)

    monkeypatch.setattr(audit, "spawn_maintenance_job", stubborn)
    owner = _owner(probes)
    ready = _preview(owner, root, tmp_path, measure=False)
    try:
        assert owner.measure(root, tmp_path, ready["plan"])["started"] is True
        _published(owner, spawned)
        operation = owner.projection(root)["operation"]
        assert owner.cancel(operation) is True and kills == [1]
    finally:
        hold.set()
    _join(owner)
    view = owner.projection(root)
    assert (view["state"], view["plan"], view["revision"], view["error"]) == ("ready", ready["plan"], 0, None)
    assert view["stop"] == {"operation": operation, "phase": "measuring", "state": "exit_unconfirmed"}
    assert owner._process is None and owner.live_children() == spawned and owner.cancel() is False
    second_hold = threading.Event()
    second = _fake_sizer(monkeypatch, hold=second_hold)
    try:
        assert owner.measure(root, tmp_path, ready["plan"])["started"] is True
        _published(owner, second)
        later = owner.projection(root)["operation"]
        assert owner.cancel(later) is True and kills == [1], "a later Cancel ends only its own child"
    finally:
        second_hold.set()
    _join(owner)
    assert owner.projection(root)["stop"] == {"operation": later, "phase": "measuring", "state": "stopped"}
    owner.stop()
    assert kills == [1, 1], "the server's Stop still reaches it"
    gone.set()  # it exits at last
    assert owner.live_children() == []


def test_a_count_is_refused_for_another_list_and_while_anything_else_works(tmp_path, monkeypatch):
    root = tmp_path / "data"
    probes = _drives(root, [("one", "direct", "completed", OLD)])
    hold = threading.Event()
    spawned = _fake_sizer(monkeypatch, hold=hold)
    owner = _owner(probes)
    assert owner.measure(root, tmp_path, "none") == {"started": False, "reason": "preview_outdated"}, "no list yet"
    ready = _preview(owner, root, tmp_path, measure=False)
    assert owner.measure(root, tmp_path, "another") == {"started": False, "reason": "preview_outdated"}
    try:
        assert owner.measure(root, tmp_path, ready["plan"])["started"] is True
        assert owner.measure(root, tmp_path, ready["plan"]) == {"started": False, "reason": "busy"}
        assert owner.preview(root, tmp_path) is False, "a preview joins the count"
        assert owner.start(root, tmp_path, ready["plan"], None, items=["direct:one"]) == {"started": False, "reason": "busy"}
    finally:
        hold.set()
    _join(owner)
    assert owner.projection(root)["revision"] == 1 and len(spawned) == 1 and (root / "task_drives" / "one").is_dir()


def test_saved_groups_alone_keep_their_count(tmp_path, monkeypatch):
    """With nothing in the ordinary pool, the saved groups' objects are still counted on request."""
    root, wtroot = tmp_path / "data", tmp_path / "wtroot"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(wtroot))
    root.mkdir()
    _leftovers(root, wtroot)
    spawned = _fake_sizer(monkeypatch)
    owner = _owner({"seat-live": True, "checkout-live": True}, offered=LEFTOVER_GROUPS)
    ready = _preview(owner, root, tmp_path, measure=False)
    listed = [group for group in ready["groups"] if group["count"]]
    assert ready["pool"]["count"] == 0 and listed and all(group["bytes"] is None for group in listed) and not spawned
    assert owner.measure(root, tmp_path, ready["plan"]) == {"started": True, "reason": ""}
    _join(owner)
    view = owner.projection(root)
    counted = [group for group in view["groups"] if group["count"]]
    assert view["revision"] == 1 and len(spawned) == 1 and len(counted) == len(listed)
    assert all(isinstance(group["bytes"], int) and group["bytes"] > 0 and group["bytes_complete"] for group in counted)


class _GitRead:
    """The pins' ``git rev-list --disk-usage`` read: answers at once, or waits until it is killed."""

    git_double, pid, args = True, 7_000_001, ["git", "rev-list"]

    def __init__(self, answer=None, reading=None):
        self.answer, self.reading, self.killed, self.returncode = answer, reading, threading.Event(), None

    def poll(self):
        return -9 if self.killed.is_set() else self.returncode

    def kill(self):
        self.killed.set()

    def communicate(self, timeout=None):
        if self.answer is not None:
            self.returncode = 0
            return self.answer, None
        if self.reading is not None:
            self.reading.set()
        if not self.killed.wait(30 if timeout is None else min(timeout, 30)):
            raise subprocess.TimeoutExpired("git", timeout)
        self.returncode = -9
        return "", None


@pytest.fixture
def git_custody_double(monkeypatch):
    """Containment of these Popen doubles is read explicitly; no simulated identity reaches a native signal."""
    from ouroboros.tools import shell_process as shell

    remains, kill = shell._tree_remains, shell._kill_process_group
    monkeypatch.setattr(shell, "_active_subprocesses", set())
    monkeypatch.setattr(shell, "_tree_remains", lambda child, **kw: getattr(child, "tree_live", child.poll() is None)
                        if getattr(child, "git_double", False) else remains(child, **kw))

    def request(child, **kw):
        if not getattr(child, "git_double", False):
            return kill(child, **kw)
        try:
            child.kill()
        except OSError:
            return False
        return True

    monkeypatch.setattr(shell, "_kill_process_group", request)


def test_stop_ends_a_pins_read_at_once_and_nothing_stays_published(tmp_path, monkeypatch, git_custody_double):
    """The pins' Git read (up to 120 s) is published like the count child: the census names it while it reads, Stop
    kills it at once and the count stops; an answered read gives its size; a read whose custody record failed
    gives no size and leaves nothing published after the tree retires."""
    from ouroboros import process_custody, storage_free

    row = {"snapshot_id": "s", "baseline_ref": "refs/a", "result_ref": "refs/b", "git_dir": str(tmp_path)}
    reads = []

    def record(drive_root, *, pid, cmd, purpose, scope):
        assert purpose == "storage_free_pins" and cmd[:3] == ["git", "rev-list", "--disk-usage"]
        if reads[0].answer == "refused":
            raise RuntimeError("no custody record")

    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_kw: reads[0])
    monkeypatch.setattr(process_custody, "record_process", record)
    reading = threading.Event()
    reads[:] = [_GitRead(reading=reading)]
    owner = _owner({})
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        sizing = pool.submit(owner._pins_size, tmp_path, row)
        assert reading.wait(10) and owner.live_children() == [reads[0]]
        started = time.monotonic()
        owner.stop()  # blocked direction: the read ends at once, not after its 120 s
        with pytest.raises(storage_free._Stopped):
            sizing.result(timeout=5)
        assert time.monotonic() - started < 5 and reads[0].killed.is_set() and owner._process is None
    finally:
        reads[0].kill()
        pool.shutdown(wait=True)
    reads[:] = [_GitRead(answer="1234\n")]  # still-working direction
    owner = _owner({})
    assert owner._pins_size(tmp_path, row) == 1234 and owner._process is None
    reads[:] = [_GitRead(answer="refused")]
    assert owner._pins_size(tmp_path, row) is None and owner._process is None and owner.live_children() == []


@pytest.mark.parametrize("press", ["stop", "cancel"])
def test_a_press_reaches_a_pins_read_inside_its_publication_and_one_before_a_launch_starts_no_reader(
        tmp_path, monkeypatch, press, git_custody_double):
    """Panic or Cancel while a pins read's Popen returns: its publication (``on_spawn``, before the custody record)
    signals the read before its record is written, and the count stops. A press before either reader would launch
    starts neither the Git read nor the count child."""
    import ouroboros.startup_historical_audit as audit
    from ouroboros import process_custody, storage_free

    row = {"snapshot_id": "s", "baseline_ref": "refs/a", "git_dir": str(tmp_path)}
    owner, seen = _owner({}), []

    read = _GitRead(answer="1\n")

    def spawn(*_a, **_kw):
        owner.stop() if press == "stop" else owner._cancel.set()  # the flag Cancel sets for the running count
        return read

    monkeypatch.setattr(subprocess, "Popen", spawn)
    monkeypatch.setattr(process_custody, "record_process", lambda *_a, **_kw: seen.append(read.killed.is_set()))
    with pytest.raises(storage_free._Stopped):
        owner._pins_size(tmp_path, row)
    assert seen == [True] and owner._process is None
    launched = []
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: launched.append(args))
    monkeypatch.setattr(audit, "spawn_maintenance_job", lambda *args, **kwargs: launched.append(args))
    with pytest.raises(storage_free._Stopped):
        owner._pins_size(tmp_path, row)
    with pytest.raises(storage_free._Stopped):
        owner._sizes(tmp_path, tmp_path, [storage_free._Candidate("work_folders", "direct:x", tmp_path / "x", "direct")])
    assert launched == []


@pytest.mark.parametrize("returncode", [0, -9])
def test_a_final_pins_read_observes_stop_even_if_git_returned_normally(tmp_path, monkeypatch, returncode):
    from ouroboros.storage_free import _Stopped

    owner = _owner({})

    def read(_root, cmd, **_options):
        owner._cancel.set()
        return subprocess.CompletedProcess(cmd, returncode, "1200\n", "")

    monkeypatch.setattr(owner, "_read_git", read)
    with pytest.raises(_Stopped) as stopped:
        owner._pins_size(tmp_path, {"git_dir": str(tmp_path), "baseline_ref": "refs/a"})
    assert not stopped.value.unconfirmed


@pytest.mark.parametrize("fails", [False, True], ids=["named", "then_failed"])
def test_a_stop_while_the_requests_list_is_named_runs_nothing_and_says_so(tmp_path, monkeypatch, fails):
    """#3991: the owner's Stop lands while the mind's request still reads the listed objects' names. Nothing is
    published and nothing runs; the receipt and Main say the request stopped. #2648: a listing that fails after it
    accepted the Stop ends as that Stop all the same, never as a failure the pressed Stop never hears the end of."""
    from ouroboros import maintenance_jobs, storage_free

    root = tmp_path / "data"
    probes = _drives(root, [("one", "direct", "completed", OLD)])
    spawned = _fake_sizer(monkeypatch)
    naming, release = threading.Event(), threading.Event()
    named = storage_free._name_items

    def held(*args):
        naming.set()
        assert release.wait(30)
        if fails:
            raise RuntimeError("The disk did not answer.")
        return named(*args)

    monkeypatch.setattr(storage_free, "_name_items", held)
    owner = _owner(probes)
    said = []
    try:
        assert owner.request(root, tmp_path, actor="mind:task-1", request_id="r-1", notify=said.append)["started"]
        assert naming.wait(10)
        naming_view = owner.projection(root)
        assert naming_view["stage"] == "names" and naming_view["plan"] is None
        assert owner.cancel(naming_view["operation"]) is True
        assert owner.projection(root)["stop"] == {"operation": naming_view["operation"], "phase": "listing", "state": "requested"}
    finally:
        release.set()
    _join(owner)
    view = owner.projection(root)
    assert (view["state"], view["plan"], view["run"], view["error"]) == ("idle", None, None, None) and not spawned
    assert view["stop"] == {"operation": naming_view["operation"], "phase": "listing", "state": "stopped"}
    assert (root / "task_drives" / "one").is_dir()
    receipt = maintenance_jobs.job(root, storage_free.REQUEST_JOB)
    assert (receipt["request_id"], receipt["state"], receipt["refusal"]) == ("r-1", "failed", "stopped")
    assert said == ["Free space (mind:task-1): not run, stopped."]


def test_a_stop_between_the_requests_list_and_its_run_keeps_the_list_and_runs_nothing(tmp_path, monkeypatch):
    """#3991: the owner's Stop lands after the request's list is ready and before its run starts: the request's own
    start does not clear that Stop, so nothing runs, and the list stays for the owner to read."""
    from ouroboros import maintenance_jobs, storage_free

    root = tmp_path / "data"
    probes = _drives(root, [("one", "direct", "completed", OLD)])
    _fake_sizer(monkeypatch)
    owner = _owner(probes)
    real_start = owner.start

    def stop_then_start(*args, **kwargs):
        assert owner.cancel() is True  # the request's listing thread is still the one working
        return real_start(*args, **kwargs)

    monkeypatch.setattr(owner, "start", stop_then_start)
    said = []
    assert owner.request(root, tmp_path, actor="mind:task-1", request_id="r-2", notify=said.append)["started"]
    _join(owner)
    view = owner.projection(root)
    assert (view["state"], view["run"]) == ("ready", None) and view["plan"] and (root / "task_drives" / "one").is_dir()
    receipt = maintenance_jobs.job(root, storage_free.REQUEST_JOB)
    assert (receipt["request_id"], receipt["state"], receipt["refusal"]) == ("r-2", "failed", "stopped")
    assert said == ["Free space (mind:task-1): not run, stopped."]


def test_the_listing_reports_examined_copies_and_stops_its_inflight_git_status(tmp_path, monkeypatch, git_custody_double):
    """Use real candidate discovery and an exact Popen stand-in at the blocking read, not a fake whole listing."""
    root, repo, copies = tmp_path / "data", tmp_path / "repo", tmp_path / "copies"
    _init_repo(repo)
    probes = _drives(root, [(name, "direct", "completed", OLD) for name in ("copy-a", "copy-b")])
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(copies))
    for task_id in probes:
        sw.provision_worktree(repo_dir=repo, task_id=task_id, worktree_root=copies, data_dir=root)
    owner = FreeSpace(live=lambda _task: False, guard=_guard, offered=("working_copies",))
    entered, requested, release = threading.Event(), threading.Event(), threading.Event()
    seen = []

    class HeldRead:
        git_double = True
        args = ["git", "status"]
        returncode = None

        def kill(self):
            requested.set()

        def poll(self):
            return self.returncode

        def communicate(self, timeout):
            entered.set()
            if not release.wait(timeout):
                raise subprocess.TimeoutExpired("git", timeout)
            self.returncode = -9 if requested.is_set() else 0
            return b"", b""

    from ouroboros.tools import shell_process

    read, popen = HeldRead(), shell_process.contained_popen

    def one_slow_status(popen_cls, words, **kwargs):
        if words[0] == "git" and "--untracked-files=all" in words:
            seen.append(kwargs["cwd"])
            if len(seen) == 2:
                return read
        return popen(popen_cls, words, **kwargs)

    monkeypatch.setattr(shell_process, "contained_popen", one_slow_status)
    try:
        assert owner.preview(root, repo) and entered.wait(10)
        before = owner.projection(root)
        assert (before["state"], before["stage"], before["done"], before["total"]) == ("listing", "working_copies", 1, 2)
        assert not before["plan"] and owner.live_children() == [read]
        assert not owner.cancel("a-prior-operation") and not requested.is_set()
        assert owner.cancel(before["operation"]) and requested.is_set()
        stopping = owner.projection(root)
        assert stopping["stop"] == {"operation": before["operation"], "phase": "listing", "state": "requested"}
        assert owner.start(root, repo, "not-ready", ["working_copies"])["reason"] == "busy"
    finally:
        release.set()
        _join(owner)
    finished = owner.projection(root)
    assert (finished["state"], finished["plan"], finished["stop"]["state"]) == ("idle", None, "stopped")
    assert owner.live_children() == [] and all(Path(path).is_dir() for path in seen)


def test_mapped_listing_git_stops_in_its_executor_and_discloses_unconfirmed_exit(tmp_path, monkeypatch):
    from ouroboros import work_domain
    from ouroboros.tools.shell_process import CommandStopped

    owner = _owner({})
    entered, settle = threading.Event(), threading.Event()

    def mapped(argv, *, cwd, stop, **kwargs):
        assert cwd == str(tmp_path) and argv[:2] == ["git", "rev-list"]
        entered.set()
        assert settle.wait(10) and stop()
        raise CommandStopped(argv, "", "", exit_observed=False)

    monkeypatch.setattr(work_domain, "_work_location", lambda *_: str(tmp_path))
    monkeypatch.setattr(work_domain, "run_in_work", mapped)
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_k: pytest.fail("mapped Git fell back to the service"))
    monkeypatch.setattr(owner, "_candidates", lambda root: owner._read_git(root, ["git", "rev-list", "HEAD"], cwd=str(tmp_path), timeout=300))
    try:
        assert owner.preview(tmp_path, tmp_path) and entered.wait(10)
        operation = owner.projection(tmp_path)["operation"]
        assert owner.cancel(operation)
        assert owner.projection(tmp_path)["stop"]["state"] == "requested"
    finally:
        settle.set()
        _join(owner)
    view = owner.projection(tmp_path)
    assert view["plan"] is None and view["state"] == "idle"
    assert view["stop"] == {"operation": operation, "phase": "listing", "state": "exit_unconfirmed"}


@pytest.mark.parametrize("trigger", ["timeout", "pipe_error"])
@pytest.mark.parametrize(("backend_exited", "cli_exited"), [(True, True), (True, False), (False, True)])
def test_storage_cancel_during_mapped_git_drain_requires_both_exit_proofs(
        tmp_path, monkeypatch, git_custody_double, trigger, backend_exited, cli_exited):
    """Keep the real Free, work_domain and command-wait transition; only the two physical owners are doubles."""
    from starlette.applications import Starlette
    from starlette.testclient import TestClient

    from ouroboros import execution_domain, maintenance_jobs, process_containment, storage_free, work_domain
    from ouroboros.gateway.storage import storage_routes
    from ouroboros.tools import shell_process

    entered, draining, release = [], threading.Event(), threading.Event()
    clock = SimpleNamespace(now=0.0, monotonic=lambda: clock.now)
    for module in (shell_process, process_containment):
        monkeypatch.setattr(module, "time", clock)

    class CLI(_GitRead):
        def communicate(self, timeout=None):
            if not entered:
                entered.append("wait")
                if trigger == "pipe_error":
                    raise OSError("the CLI's pipe failed")
                clock.now += timeout
                raise subprocess.TimeoutExpired(self.args, timeout, output=b"prefix")
            assert entered == ["wait", "backend"] and self.killed.is_set()
            draining.set()
            assert release.wait(10)
            if cli_exited:
                self.returncode = -9
                return b"prefix", b""
            clock.now += timeout
            raise subprocess.TimeoutExpired(self.args, timeout)

        def poll(self):
            return self.returncode

    cli, owner = CLI(), _owner({})
    launch = SimpleNamespace(argv=["fixture-cli"], env={}, require_cli=lambda: None, adopt=lambda: None,
                             settle=lambda: entered.append("backend") or backend_exited)
    monkeypatch.setattr(execution_domain, "attached_launch", lambda *_a: launch)
    monkeypatch.setattr(work_domain, "_work_location", lambda *_a: str(tmp_path))
    monkeypatch.setattr(work_domain, "container_path", str)
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_kw: cli)
    monkeypatch.setattr(owner, "_candidates", lambda root: owner._read_git(
        root, ["git", "status"], cwd=str(tmp_path), timeout=0.01, capture_output=True))

    said = []
    with TestClient(Starlette(routes=storage_routes(tmp_path, repo_dir=tmp_path, free_owner=owner))) as client:
        try:
            assert owner.request(tmp_path, tmp_path, actor="mind:fixture", request_id="mapped", notify=said.append)["started"]
            assert draining.wait(10)
            operation = client.get("/api/storage").json()["free"]["operation"]
            press = client.post("/api/storage/free/cancel", json={"operation": operation})
            assert press.status_code == 202 and press.json()["free"]["stop"]["state"] == "requested"
        finally:
            release.set()
            _join(owner)
        view = client.get("/api/storage").json()["free"]
    expected = "stopped" if backend_exited and cli_exited else "exit_unconfirmed"
    assert view["state"] == "idle" and view["plan"] is None
    assert view["stop"] == {"operation": operation, "phase": "listing", "state": expected}
    assert maintenance_jobs.job(tmp_path, storage_free.REQUEST_JOB)["stop"] == view["stop"]
    assert ("may still be running" in said[0]) is (expected == "exit_unconfirmed")
    assert (cli in shell_process._active_subprocesses) is not cli_exited


@pytest.mark.parametrize(("route", "ending", "unconfirmed"), [
    ("local", "stop", None),
    ("local", "timeout", "root"),
    ("mapped", "timeout", None),
    ("mapped", "timeout", "tree"),
    ("mapped", "stop", "backend"),
])
def test_storage_git_drain_read_error_uses_the_remaining_root_wait(
        tmp_path, monkeypatch, git_custody_double, route, ending, unconfirmed):
    """A failed second read keeps the interruption and streams; root wait never stands for its tree or backend."""
    from ouroboros import config, execution_domain, process_containment, storage_free, work_domain
    from ouroboros.tools import shell_process

    owner, calls, interruptions = _owner({}), [], []
    cmd = ["git", "status"]
    mapped = route == "mapped"
    stopping = ending == "stop"
    expired = subprocess.TimeoutExpired(cmd, 1, output=b"prefix", stderr=b"diagnostic")
    clock = SimpleNamespace(now=0.0, monotonic=lambda: clock.now)
    for module in (shell_process, process_containment):
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 1)
    monkeypatch.setattr(shell_process, "_panic_requested", False)

    class CLI(_GitRead):
        def communicate(self, *, timeout):
            if not calls:
                calls.append(("read", timeout))
                if stopping:
                    assert owner.cancel()
                clock.now += timeout
                raise expired
            calls.append(("drain", timeout))
            assert self.killed.is_set() and self.poll() is None
            clock.now += 2
            raise OSError("fixture drain failed")

        def wait(self, *, timeout):
            calls.append(("root", timeout))
            if unconfirmed == "root":
                clock.now += timeout
                raise subprocess.TimeoutExpired(self.args, timeout)
            clock.now += 1
            self.returncode = -9
            return self.returncode

        def poll(self):
            return self.returncode

    cli = CLI()
    cli.tree_live = None if unconfirmed == "tree" else False
    launch = SimpleNamespace(argv=["fixture-cli"], env={}, require_cli=lambda: None, adopt=lambda: None,
                             settle=lambda: calls.append(("backend", None)) or unconfirmed != "backend")

    def popen(words, **_kwargs):
        assert words == (launch.argv if mapped else cmd)
        return cli

    def candidates(root):
        try:
            owner._read_git(root, cmd, cwd=str(tmp_path), timeout=10 if stopping else 1, capture_output=True)
        except (storage_free._Stopped, subprocess.TimeoutExpired, work_domain.WorkDomainUnsettled) as exc:
            interruptions.append(exc)
            raise
        pytest.fail("interrupted Git returned a result")

    monkeypatch.setattr(work_domain, "_work_location", lambda *_a: str(tmp_path) if mapped else "")
    monkeypatch.setattr(work_domain, "container_path", lambda _path: "/work")
    monkeypatch.setattr(execution_domain, "attached_launch", lambda *_a: launch)
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(owner, "_candidates", candidates)

    assert owner.preview(tmp_path, tmp_path)
    _join(owner)
    view = owner.projection(tmp_path)
    assert view["plan"] is None and view["run"] is None
    tree_ended = unconfirmed not in ("root", "tree")
    complete = unconfirmed is None
    ended, = interruptions
    if stopping:
        assert view["state"] == "idle" and view["stop"]["state"] == ("stopped" if complete else "exit_unconfirmed")
        assert isinstance(ended, storage_free._Stopped) and ended.unconfirmed is not complete
        cause = ended.__cause__
        assert isinstance(cause, shell_process.CommandStopped)
        assert (cause.output, cause.stderr) == ("prefix", "diagnostic")
        assert cause.local_exit_observed is tree_ended and cause.exit_observed is complete
    elif unconfirmed == "tree":
        assert isinstance(ended, work_domain.WorkDomainUnsettled) and ended.__context__ is expired
        assert ended.__cause__ is expired
        assert ended.result.timed_out and ended.result.backend_settled and not ended.result.cli_settled
        assert (ended.result.stdout, ended.result.stderr) == (b"prefix", b"diagnostic")
    else:
        assert ended is expired and expired.timeout == 1 and expired.exit_observed is complete
        assert (expired.output, expired.stderr) == (b"prefix", b"diagnostic")
    assert (cli not in shell_process._active_subprocesses) is tree_ended
    assert calls == [("read", 1)] + ([("backend", None)] if mapped else []) + [("drain", 5), ("root", 3)]
    assert clock.now == (6 if unconfirmed == "root" else 4)


@pytest.mark.parametrize(("stopped_at", "unseen"), [
    ("mkdir", "backend"), ("sh", "backend"), ("cp", "backend"), ("cp", "cli"), ("cp", ""),
    ("test", "backend"), ("rm", "cli"), ("after-rm", "backend"), ("", ""),
], ids=["create", "index-check", "copy-backend", "copy-cli", "copy-confirmed", "entry-check", "cleanup",
        "cleanup-before-stop", "no-stop"])
def test_private_index_listing_keeps_mapped_command_exit_truth(tmp_path, monkeypatch, stopped_at, unseen):
    """All Git reads succeed. The mapped scratch commands still belong to this listing and its Stop receipt."""
    import errno
    from functools import partial

    from ouroboros import maintenance_jobs, storage_free, work_domain, workspace_residual as residual

    checkout, scratch = tmp_path / "copy", tmp_path / "scratch"
    checkout.mkdir()
    index, entry = checkout / ".git/index", checkout / "entry"
    entered, release = threading.Event(), threading.Event()
    seen, git_reads = [], []
    owner = _owner({})

    def git_ok(_area, *args, **_options):
        git_reads.append(args[0])
        answer = {("rev-parse", "--git-path", "index"): os.fsencode(index),
                  ("rev-parse", "--verify", "-q", "HEAD^{commit}"): b"tip\n",
                  ("ls-files", "-v", "-z"): b"S entry\0"}
        return subprocess.CompletedProcess(args, 0, answer.get(args, b""), b"")

    def confined_metadata(path):
        assert Path(path) in (index, entry)
        raise OSError(errno.EACCES, "this check belongs to the work domain")

    def mapped(argv, *, stop=None, **_options):
        verb = argv[0]
        assert stop == owner._closed and not stop(), "no scratch command starts without a reader or after Stop"
        seen.append(verb)
        if verb == stopped_at:
            entered.set()
            assert release.wait(10) and stop()
        lost = unseen if verb == stopped_at or (stopped_at, verb) == ("after-rm", "rm") else ""
        outcome = subprocess.CompletedProcess(argv, 0, b"file\n" if verb == "sh" else b"", b"")
        outcome.backend_settled, outcome.cli_settled = lost != "backend", lost != "cli"
        return outcome

    monkeypatch.setattr(residual, "_git", git_ok)
    monkeypatch.setattr(work_domain, "work_spelling", lambda path: str(path) if path and (
        Path(path).is_relative_to(checkout) or Path(path).is_relative_to(scratch)) else "")
    monkeypatch.setattr(work_domain, "container_path", str)
    monkeypatch.setattr(work_domain, "staging_path", lambda *parts: str(scratch.joinpath(*parts)))
    monkeypatch.setattr(work_domain, "lstat", confined_metadata)
    monkeypatch.setattr(work_domain, "run_in_work", mapped)

    def candidates(root):
        control = residual.IndexControl(owner._checkpoint, owner._read_work)
        verdict = residual.plain_copy_verdict({"path": str(checkout), "base_sha": "tip"}, root,
                                              run=partial(owner._read_git, root), index_control=control)
        assert verdict == {"remove": True, "keep_branch": False, "reason": "no_unique_work"}
        if stopped_at == "after-rm":  # the cleanup reported unknown exit before the operation received Stop
            assert owner.cancel()
        return []

    monkeypatch.setattr(owner, "_candidates", candidates)
    try:
        assert owner.request(tmp_path, tmp_path, actor="mind:index", request_id="mapped-index", dry_run=True)["started"]
        if stopped_at in ("mkdir", "sh", "cp", "test", "rm"):
            assert entered.wait(10)
            operation = owner.projection(tmp_path)["operation"]
            assert owner.cancel(operation)
            assert owner.projection(tmp_path)["stop"]["state"] == "requested"
    finally:
        release.set()
        _join(owner)
    view, receipt = owner.projection(tmp_path), maintenance_jobs.job(tmp_path, storage_free.REQUEST_JOB)
    order = ["mkdir", "sh", "cp", "test", "rm"]
    assert seen == (order[:order.index(stopped_at) + 1] if stopped_at in order else order)
    assert "rev-parse" in git_reads
    if stopped_at:
        assert view["state"] == "idle" and view["plan"] is None
        assert receipt["stop"] == view["stop"] and view["stop"]["state"] == ("exit_unconfirmed" if unseen else "stopped")
    else:
        assert view["state"] == "ready" and receipt["state"] == "done" and view.get("stop") is None


@pytest.mark.parametrize("phase", ["listing", "running"])
def test_a_mapped_read_unsettled_before_stop_keeps_the_requests_stop_unconfirmed(tmp_path, monkeypatch, phase):
    """A mapped Git read of the mind's request ends before any Stop without its container confirming the group ended
    (``WorkDomainUnsettled``), and a preview reader swallows it as ``_pins_size`` and the copy proofs do. Its executor
    keeps the record for Panic and shutdown; this operation's later Stop, in the listing or in the run the request
    starts from it, says ``exit_unconfirmed`` in the tray, the receipt and Main, with what the run removed. A later
    operation whose own reads settled stops cleanly: the marker was that operation's."""
    from ouroboros import maintenance_jobs, storage_free, work_domain

    root = tmp_path / "data"
    probes = _drives(root, [("one", "direct", "completed", OLD), ("two", "direct", "completed", OLD)])
    monkeypatch.setattr("ouroboros.server_maintenance.DATA_DIR", root)
    _fake_sizer(monkeypatch)

    def unsettled(argv, *, cwd, stop, **kwargs):
        done = subprocess.CompletedProcess(argv, 0, b"", b"")
        done.backend_settled = False  # the container did not confirm: ``work_domain.run`` raises ``WorkDomainUnsettled``
        return done

    probe = ["git", "rev-list", "--count", "unsettled-probe"]
    monkeypatch.setattr(work_domain, "_work_location", lambda cmd, *_: str(tmp_path) if list(cmd) == probe else None)
    monkeypatch.setattr(work_domain, "run_in_work", unsettled)
    owner, swallowed, operation, named = _owner(probes), [], [], storage_free._name_items
    real_drives = owner._free_drives

    def named_after_an_unsettled_read(*args):
        try:
            owner._read_git(root, probe, cwd=str(tmp_path), timeout=300)
        except work_domain.WorkDomainUnsettled as exc:
            swallowed.append(exc)
        if phase == "listing":
            operation.append(owner.projection(root)["operation"])
            assert owner.cancel(operation[0]) is True
        return named(*args)

    def stopped_on_the_way(data_root, listed, run):
        real_drives(data_root, listed[:1], run)  # the first folder goes
        operation.append(owner.projection(root)["operation"])
        assert owner.cancel(operation[0]) is True
        raise storage_free._Stopped()

    monkeypatch.setattr(storage_free, "_name_items", named_after_an_unsettled_read)
    monkeypatch.setattr(owner, "_free_drives", stopped_on_the_way)
    said = []
    assert owner.request(root, tmp_path, actor="mind:task-1", request_id="r-u", notify=said.append)["started"]
    for _ in range(2):  # the request's listing, then the run it starts from that listing
        _join(owner)
    view = owner.projection(root)
    assert len(swallowed) == 1 and view["stop"] == {"operation": operation[0], "phase": phase, "state": "exit_unconfirmed"}
    receipt = maintenance_jobs.job(root, storage_free.REQUEST_JOB)
    assert (receipt["request_id"], receipt["stop"]) == ("r-u", view["stop"])
    if phase == "listing":
        assert (receipt["refusal"], view["run"]) == ("stopped", None)
        assert all((root / "task_drives" / name).is_dir() for name in ("one", "two"))
        assert said == ["Free space (mind:task-1): removal did not start; a cleanup command may still be running after Stop."]
    else:
        assert (receipt["outcome"]["stopped"], view["run"]["stopped"], view["run"]["not_started"]) == (True, True, 1)
        assert view["run"]["removed"] + view["run"]["deleting"] == 1
        sentence, = said
        assert "Stop came before all selected items were processed; a cleanup command may still be running after Stop" in sentence
        assert "run stopped" not in sentence and ("removed 1 (" in sentence or "moved 1 aside (" in sentence), sentence

    def stop_at_names(*args):  # a later operation: no read of its own is unsettled
        assert owner.cancel(owner.projection(root)["operation"]) is True
        return named(*args)

    monkeypatch.setattr(storage_free, "_name_items", stop_at_names)
    assert owner.preview(root, tmp_path)
    _join(owner)
    later = owner.projection(root)["stop"]
    assert later["operation"] != operation[0] and (later["phase"], later["state"]) == ("listing", "stopped")


def test_a_local_listing_git_read_past_its_deadline_is_ended_once_and_read_once(tmp_path, monkeypatch, git_custody_double):
    """The listing's local Git read reaches its deadline and the system refuses its kill: ``communicate_or_stop`` has
    already ended it once and read it for 5 s, so the read neither kills it again nor waits another 5 s. Not seen to
    exit, it stays in the exit census, and the timeout is the caller's to judge."""
    from ouroboros import work_domain

    class Stubborn:
        git_double = True
        args, returncode = ["git", "status"], None

        def __init__(self):
            self.kills, self.waits = 0, []

        def poll(self):
            return None

        def kill(self):
            self.kills += 1
            raise PermissionError(1, "Operation not permitted")

        def communicate(self, timeout=None):
            self.waits.append(timeout)
            if timeout is not None and timeout < 1:
                time.sleep(timeout)  # one slice of the bounded wait; the 5 s read after the end answers at once here
            raise subprocess.TimeoutExpired("git", timeout)

    read = Stubborn()
    monkeypatch.setattr(work_domain, "_work_location", lambda *_: None)
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_k: read)
    owner = _owner({})
    with pytest.raises(subprocess.TimeoutExpired):
        owner._read_git(tmp_path, ["git", "status"], cwd=str(tmp_path), timeout=0.3, capture_output=True)
    assert read.kills == 1 and 4 < read.waits[-1] <= 5 and all(wait < 1 for wait in read.waits[:-1]), read.waits
    assert owner._process is None and owner.live_children() == [read]


@pytest.mark.parametrize("closing", ["stop", "generation"])
def test_a_run_still_being_admitted_is_in_the_census_and_never_starts_once_closed(tmp_path, monkeypatch, closing):
    """Restart reads ``live_children`` after Stop to decide whether the generation is quiet. A Free press still
    checking its selection under the lock (a large plan) is named there by its thread; Stop or a closed generation
    landing meanwhile leaves the run unstarted and the folder in place, while the same press otherwise frees it."""
    from ouroboros import server_process

    root = tmp_path / "data"
    probes = _drives(root, [("done", "direct", "completed", OLD)])
    _fake_sizer(monkeypatch)
    exact = FreeSpace._exact
    inside, release, admitting = threading.Event(), threading.Event(), []

    def checking(plan, items):  # the real selection check under the admission lock
        admitting.append(threading.current_thread())
        inside.set()
        assert release.wait(30)
        return exact(plan, items)

    monkeypatch.setattr(FreeSpace, "_exact", staticmethod(checking))

    def press(close: bool):
        owner = _owner(probes)
        view = _preview(owner, root, tmp_path)
        items = [item["id"] for item in _group(view, "work_folders")["items"]]
        inside.clear()
        release.clear()
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            answer = pool.submit(owner.start, root, tmp_path, view["plan"], None, items=items)
            assert inside.wait(10) and owner._lock.locked()
            census = owner.live_children()
            if close and closing == "stop":
                owner.stop()  # returns at once: the press still holds the lock
            elif close:
                server_process._supervisor_stop.set()  # the lifespan teardown's first step
        finally:
            release.set()
            pool.shutdown(wait=True)
            server_process._supervisor_stop.clear()
        _join(owner)
        return owner, census, answer.result()

    owner, census, answer = press(close=True)  # blocked direction
    assert census == [admitting[-1]], "the thread inside the admission is named"
    assert answer == {"started": False, "reason": "busy"} and owner.projection(root)["state"] == "ready"
    assert (root / "task_drives" / "done").is_dir() and owner.live_children() == []
    owner, census, answer = press(close=False)  # still-working direction: the same press frees the folder
    assert census == [admitting[-1]] and answer == {"started": True, "reason": ""}
    assert owner.projection(root)["state"] == "done" and not (root / "task_drives" / "done").is_dir()


# ------------------------------------------------------------------- B12


def test_working_copies_of_finished_work_are_freed_and_a_running_ones_stays(tmp_path, monkeypatch):
    root = tmp_path / "data"
    repo, wtroot = tmp_path / "repo", tmp_path / "wtroot"
    _init_repo(repo)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(wtroot))
    root.mkdir()
    from tests._store_shared import seed_result

    paths = {}
    for task_id in ("finished", "busy"):
        paths[task_id] = Path(sw.provision_worktree(repo_dir=repo, task_id=task_id, worktree_root=wtroot, data_dir=root).path)
        seed_result(root, task_id, document(task_id, "completed"))
    _fake_sizer(monkeypatch)
    owner = _owner({"finished": False, "busy": True})
    view = _preview(owner, root, tmp_path)
    copies = _group(view, "working_copies")
    assert [item["id"].rsplit("-", 1)[0] for item in copies["items"]] == ["plain:finished"] and copies["in_use"] == 1

    view = _run(owner, root, tmp_path, groups=("working_copies",))
    assert view["state"] == "done"
    assert not paths["finished"].exists() and paths["busy"].is_dir()
    assert view["run"]["removed"] == 1 and view["run"]["kept"] == []
    assert {row["task_id"] for row in sw.list_worktrees(data_dir=root)} == {"busy"}


def test_a_helpers_copy_its_parent_decided_is_eligible_now_in_free_as_in_the_pass(tmp_path, monkeypatch):
    """Free names when the background may take a copy by the pass's own term: now for a finished helper whose running
    parent decided its exact result, the retention days for its undecided sibling. The pass then takes exactly the
    first, and the owner's Free still takes a finished copy whatever its term."""
    from tests._store_shared import seed_result
    from tests.test_child_scratch_custody import LEAD, _decide

    root = tmp_path / "data"
    repo, wtroot = tmp_path / "repo", tmp_path / "wtroot"
    _init_repo(repo)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(wtroot))
    root.mkdir()
    seed_result(root, LEAD, document(LEAD, "running"))
    paths, created = {}, {}
    for task_id in ("decided", "undecided"):
        handle = sw.provision_worktree(repo_dir=repo, task_id=task_id, worktree_root=wtroot, data_dir=root)
        paths[task_id], created[task_id] = Path(handle.path), handle.created_at
        seed_result(root, task_id, {**document(task_id, "completed"), "parent_task_id": LEAD, "root_task_id": LEAD,
                                    "delegation_role": "subagent", "result": task_id})
    _decide(root, "integrated", child="decided")
    _fake_sizer(monkeypatch)
    probes = {LEAD: True}
    owner = _owner(probes)
    pool = owner.items(root, _preview(owner, root, tmp_path)["plan"], "pool", 0, 100, None)["items"]
    eligible = {item["id"].split(":", 1)[1].rsplit("-", 1)[0]: item["eligible_after"] for item in pool}
    assert eligible == {name: datetime.fromtimestamp(created[name] + days * 86400, tz=timezone.utc).isoformat()
                        for name, days in (("decided", 0), ("undecided", 7))}

    assert sw.prune_orphans(data_dir=root, retention_days=7, live=lambda task_id: probes.get(task_id, False))["removed"] == 1
    assert not paths["decided"].exists() and paths["undecided"].is_dir()
    view = _run(owner, root, tmp_path, groups=("working_copies",))
    assert view["state"] == "done" and not paths["undecided"].exists() and sw.list_worktrees(data_dir=root) == []


def test_a_delegated_snapshot_is_offered_only_by_the_retirers_own_proof(tmp_path, monkeypatch):
    """The preview offers exactly what ``prune_execution_snapshots`` would remove, by the one proof
    (``subagent_worktrees.snapshot_released``): a snapshot whose task is proven over with custody
    closed is listed and freed; one whose owner is live, unknown (no task row yet: the provisioning
    window) or whose custody is open is in use, unlisted and untouched by the run."""
    from ouroboros import delegate_custody as custody
    from tests._store_shared import seed_result

    root = tmp_path / "data"
    repo, wtroot = tmp_path / "repo", tmp_path / "wtroot"
    _init_repo(repo)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(wtroot))
    root.mkdir()
    handles = {}
    for task_id in ("over", "live", "unknown", "held"):
        handles[task_id] = sw.provision_execution_snapshot(target_root=repo, task_id=task_id, snapshot_id=f"snap-{task_id}",
                                                           worktree_root=wtroot, data_dir=root)
        if task_id != "unknown":
            seed_result(root, task_id, document(task_id, "completed"))
    custody.record_started(root, custody.RunCustody(run_id="run-held", task_id="held", snapshot_id="snap-held",
                                                    execution_root=handles["held"].path))
    # The run frees by the probe the preview offered by (the owner's), handed to the retirer; the
    # supervisor's own answers unknown here, as it does outside the supervisor process.
    monkeypatch.setattr("supervisor.queue.task_settlement_liveness", lambda _task: None)
    _fake_sizer(monkeypatch)
    owner = _owner({"live": True})
    view = _preview(owner, root, tmp_path)
    copies = _group(view, "working_copies")
    assert [item["id"] for item in copies["items"]] == ["snapshot:snap-over"]
    assert (copies["count"], copies["in_use"], copies["unreadable"]) == (1, 3, 0)

    view = _run(owner, root, tmp_path, groups=("working_copies",))
    assert view["state"] == "done" and (view["run"]["removed"], view["run"]["kept"]) == (1, [])
    assert not Path(handles["over"].path).exists()
    assert all(Path(handles[task_id].path).is_dir() for task_id in ("live", "unknown", "held"))
    assert {row["snapshot_id"] for row in sw.list_worktrees(data_dir=root)} == {"snap-live", "snap-unknown", "snap-held"}


@pytest.mark.parametrize("kind", ["plain", "delegated"])
def test_stop_between_working_copies_leaves_the_rest_and_reports_a_stopped_run(tmp_path, monkeypatch, kind):
    """Each copy is one retirer call with a stop check before it: a Stop that lands while the first
    copy goes leaves the second and third as they were, and the run reports stopped."""
    root = tmp_path / "data"
    repo, wtroot = tmp_path / "repo", tmp_path / "wtroot"
    _init_repo(repo)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(wtroot))
    root.mkdir()
    from tests._store_shared import seed_result

    paths = {}
    for task_id in ("first", "second", "third"):
        if kind == "plain":
            paths[task_id] = Path(sw.provision_worktree(repo_dir=repo, task_id=task_id, worktree_root=wtroot, data_dir=root).path)
        else:
            paths[task_id] = Path(sw.provision_execution_snapshot(target_root=repo, task_id=task_id, snapshot_id=f"snap-{task_id}",
                                                                  worktree_root=wtroot, data_dir=root).path)
        seed_result(root, task_id, document(task_id, "completed"))  # both retirers need the task proven over
    _fake_sizer(monkeypatch)
    owner = _owner({})
    view = _preview(owner, root, tmp_path)
    assert _group(view, "working_copies")["count"] == 3
    retirer = "prune_orphans" if kind == "plain" else "prune_execution_snapshots"
    real, calls = getattr(sw, retirer), []

    def retire_then_stop(*args, **kwargs):
        outcome = real(*args, **kwargs)
        calls.append(list(kwargs.get("only") or kwargs["only_rows"]))
        if len(calls) == 1:
            assert owner.cancel() is True  # Stop lands as the first copy's retirer returns
        return outcome

    monkeypatch.setattr(sw, retirer, retire_then_stop)
    view = _run(owner, root, tmp_path, groups=("working_copies",))
    assert view["state"] == "stopped" and view["run"]["stopped"] is True
    assert len(calls) == 1 and len(calls[0]) == 1, "one copy per retirer call"
    assert (view["run"]["removed"], view["run"]["done"], view["run"]["kept"]) == (1, 1, [])
    assert not paths["first"].exists() and paths["second"].is_dir() and paths["third"].is_dir()
    assert {row["task_id"] for row in sw.list_worktrees(data_dir=root)} == {"second", "third"}


# ------------------------------------------------- G3-G7: leftovers no background pass removes

LEFTOVER_GROUPS = ("review_evidence", "review_checkouts", "lost_copies", "service_folders")


def _seat(root: Path, task_id: str, operation: str, *, area: bool = False, marker: bool = True) -> Path:
    from ouroboros import review_checking as rc

    home = rc.seat_dir(root, task_id, operation)
    (home / "evidence").mkdir(parents=True)
    (home / "evidence" / "summary.json").write_text('{"status": "retained"}', encoding="utf-8")
    (home / "evidence" / "venv.bin").write_bytes(b"v" * 8192)
    if marker:
        (home / "checking.json").write_text(json.dumps({"schema": 1, "task_id": task_id, "operation_id": operation,
                                                        "source": {"kind": "workspace", "root": str(root)}}),
                                            encoding="utf-8")
    if area:
        (home / "area").mkdir()
    return home


def _legacy_review_checkouts(subject: Path, entries, *, leaf="repo"):
    """Before checkout.json each review copy was still a registered, detached Git worktree."""
    _init_repo(subject)
    for entry in entries:
        entry.mkdir(parents=True)
        world_git(subject, "worktree", "add", "--detach", str(entry / leaf), "HEAD")


def _leftovers(root: Path, wtroot: Path):
    """One of each leftover the new groups offer, beside the twin each must keep."""
    from ouroboros.test_evidence import EVIDENCE_RUN_MARKER
    from tests._store_shared import seed_result

    for task_id in ("seat-done", "seat-live", "checkout-live"):
        seed_result(root, task_id, document(task_id, "completed"))
    seats = {"done": _seat(root, "seat-done", "op-1"), "copy": _seat(root, "seat-done", "op-2", area=True),
             "live": _seat(root, "seat-live", "op-1"), "unreadable": _seat(root, "seat-done", "op-3", marker=False)}
    base = root / "state" / "review_checkouts"
    checkouts = {"orphan": base / "orphan", "owned": base / "owned"}
    _legacy_review_checkouts(root.parent / "review-subject", checkouts.values())
    (checkouts["owned"] / "checkout.json").write_text(json.dumps({"schema_version": 1, "task_id": "checkout-live"}),
                                                      encoding="utf-8")
    folders = {"lost": wtroot / "dlg_lost-task_0123456789abcdef", "lost_live": wtroot / "dlg_seat-live_0123456789abcdef",
               "env": wtroot / "dlg_gone_0123456789abcdef.env", "run_done": wtroot / ".test-evidence" / "run-done",
               "run_live": wtroot / ".test-evidence" / "run-live"}
    for folder in folders.values():
        folder.mkdir(parents=True)
        (folder / "f.bin").write_bytes(b"f" * 4096)
    for run in (folders["run_done"], folders["run_live"]):
        (run / EVIDENCE_RUN_MARKER).write_text("test evidence output\n", encoding="utf-8")
    (folders["run_done"] / "result.json").write_text("{}", encoding="utf-8")
    (folders["run_live"] / "owner.json").write_text(json.dumps({"supervisor_pid": os.getpid()}), encoding="utf-8")
    return seats, checkouts, folders


def test_leftover_groups_offer_only_proven_leftovers_and_the_run_frees_exactly_them(tmp_path, monkeypatch):
    """A seat home of a task proven over whose copy is gone, a review checkout no task owns, a folder
    no copy record names, a gone copy's environment and a finished test run are offered and freed;
    a seat that keeps its copy, a live task's seat/checkout/folder, an unreadable marker and a running
    test run are named and stay. Seat homes go through the custody trash, the rest at once."""
    from ouroboros import maintenance

    root = tmp_path / "data"
    repo, wtroot = tmp_path / "repo", tmp_path / "wtroot"
    _init_repo(repo)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(wtroot))
    root.mkdir()
    recorded = Path(sw.provision_worktree(repo_dir=repo, task_id="copy-live", worktree_root=wtroot, data_dir=root).path)
    (recorded.with_name(recorded.name + ".env")).mkdir()  # an environment beside its live copy
    seats, checkouts, folders = _leftovers(root, wtroot)
    probes = {"seat-live": True, "checkout-live": True, "copy-live": True}
    _fake_sizer(monkeypatch)
    owner = _owner(probes)
    view = _preview(owner, root, tmp_path)
    offered = {group["id"]: (sorted(item["id"] for item in group["items"]), group["in_use"], group["unreadable"])
               for group in view["groups"] if group["id"] in LEFTOVER_GROUPS}
    assert offered == {
        "review_evidence": ([f"seat:{seats['done'].name}"], 2, 1),
        "review_checkouts": (["checkout:orphan"], 1, 0),
        "lost_copies": ([f"lost:{sw._record_name(folders['lost'])}"], 1, 0),  # the full path: one name may stand in two roots
        "service_folders": ([f"env:{sw._record_name(folders['env'])}", f"test_run:{sw._record_name(folders['run_done'])}"], 1, 0),
    }
    requested = []
    monkeypatch.setattr(maintenance.child, "request", lambda **asked: requested.append(asked))

    # A real Dashboard offer in an owner-only group still cannot enter the tool's exact pool.
    refused = []
    reply = owner.request(
        root, repo, actor="mind:checkout-test", request_id="54300000000000000000000000000000",
        exact={"action": "remove", "plan_id": view["plan"], "items": ["checkout:orphan"]},
        notify=lambda _: pytest.fail("a refusal must not notify Main"),
        refusal_writer=lambda _root, row: refused.append(row),
    )
    assert reply == {"started": False, "reason": "not_offered"}
    assert [row["refusal"] for row in refused] == ["not_offered"]
    assert checkouts["orphan"].is_dir() and not requested

    view = _run(owner, root, tmp_path, groups=LEFTOVER_GROUPS)
    assert view["state"] == "done" and view["run"]["kept"] == []
    assert requested and all(asked == {"lane": "trash"} for asked in requested), "the seat home's move asks the trash lane"
    assert (view["run"]["removed"], view["run"]["deleting"]) == (4, 1), "the seat home waits in the custody trash"
    assert not seats["done"].exists() and all(seats[name].is_dir() for name in ("copy", "live", "unreadable"))
    [trashed] = list((root / "state" / "custody_trash").iterdir())
    assert trashed.name.startswith(seats["done"].name + "-") and (trashed / "evidence" / "venv.bin").is_file()
    assert not checkouts["orphan"].exists() and checkouts["owned"].is_dir()
    assert not folders["lost"].exists() and folders["lost_live"].is_dir() and recorded.is_dir()
    assert not folders["env"].exists() and recorded.with_name(recorded.name + ".env").is_dir()
    assert not folders["run_done"].exists() and folders["run_live"].is_dir()
    task_custody.remove_custody_trash(root)  # the maintenance child's job
    assert owner.projection(root)["run"]["removed"] == 5


def test_leftover_listing_is_pure_and_a_run_re_checks_each_item(tmp_path, monkeypatch):
    """The listers take no lock and write nothing; a seat whose task came back to life between the
    preview and the run, and a seat a worker holds, are kept with their reasons."""
    from ouroboros import review_checking as rc

    root = tmp_path / "data"
    wtroot = tmp_path / "wtroot"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(wtroot))
    root.mkdir()
    seats, _checkouts, _folders = _leftovers(root, wtroot)
    second = _seat(root, "seat-done", "op-4")
    _fake_sizer(monkeypatch)
    probes = {"seat-live": True, "checkout-live": True}
    owner = _owner(probes)
    with held_open(task_store.store_path(root)):  # SQLite's journal set-up falls outside: every mtime is a write's
        before, outside = tree_state(root, mtimes=True), tree_state(wtroot, mtimes=True)
        view = _preview(owner, root, tmp_path)
        assert tree_state(root, mtimes=True) == before and tree_state(wtroot, mtimes=True) == outside
    from ouroboros import review_checking_prune as rp
    causes = {}
    homes = rp.finished_seat_homes(root, owner._probe(), lambda: False, causes=causes)
    assert causes[seats["copy"]] == "seat_checking" and causes[seats["live"]] == "not_proven_over"
    assert all(home not in causes for home, verdict, _task in homes if verdict == "offer")
    assert _group(view, "review_evidence")["count"] == 2
    probes["seat-done"] = True  # the task is live again: nothing of it goes
    with rc._seat_locked(second):  # a worker holds the other seat
        view = _run(owner, root, tmp_path, groups=("review_evidence",))
    assert sorted((row["reason"], row["count"]) for row in view["run"]["kept"]) == [("busy", 1), ("in_use", 1)]
    assert seats["done"].is_dir() and second.is_dir()


def test_a_seat_home_a_living_copy_names_is_kept_while_an_earlier_turn_beside_it_is_freed(tmp_path, monkeypatch):
    """A finished task's sticky thread still holds its copy, which names its current turn: that turn's home holds the
    copy's receipt. Storage -> Free lists it as kept, with the reason a home that holds its own copy gets, and frees
    the earlier turn's home beside it; a home whose thread's copy is made again between the list and the run is kept
    by the run."""
    from ouroboros import maintenance
    from ouroboros import review_checking as rc
    from tests._store_shared import seed_result

    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setattr(maintenance.child, "request", lambda **_asked: None)
    seed_result(root, "seat-done", document("seat-done", "completed"))

    def marked(home: Path, operation: str, seat: str) -> Path:
        """HOME with a thread turn's marker: the thread's own home and each of its turns' homes carry the same one."""
        home.mkdir(parents=True, exist_ok=True)
        (home / "checking.json").write_text(json.dumps({
            "schema": 1, "task_id": "seat-done", "operation_id": operation, "thread_seat": seat,
            "source": {"kind": "workspace", "root": str(root)}}), encoding="utf-8")
        return home

    def turn(seat: str, operation: str) -> Path:
        return marked(_seat(root, "seat-done", operation), operation, seat)

    critic = marked(rc.seat_dir(root, "seat-done", "thread:plan_review:critic"), "turn-2", "plan_review:critic")
    (critic / "area.noindex").mkdir()  # the thread's copy, naming its current turn
    earlier, current = turn("plan_review:critic", "turn-1"), turn("plan_review:critic", "turn-2")
    second = marked(rc.seat_dir(root, "seat-done", "thread:plan_review:second"), "turn-9", "plan_review:second")
    rejoined = turn("plan_review:second", "turn-9")  # its thread's copy was released: nothing names it now
    _fake_sizer(monkeypatch)
    owner = _owner({}, offered=("review_evidence",))
    view = _preview(owner, root, tmp_path)
    evidence = _group(view, "review_evidence")
    assert sorted(item["id"] for item in evidence["items"]) == sorted(
        f"seat:{home.name}" for home in (earlier, second, rejoined))
    assert (evidence["in_use"], evidence["unreadable"]) == (2, 0)
    kept = {row["id"]: (row["reason"], row.get("cause"))
            for row in owner.items(root, view["plan"], "excluded", 0, 20, None)["items"]}
    assert kept[f"seat:{current.name}"] == kept[f"seat:{critic.name}"] == ("in_use", "seat_checking")
    (second / "area.noindex").mkdir()  # the same turn rejoins before the click: its copy is made again
    run = _run(owner, root, tmp_path, groups=("review_evidence",))["run"]
    assert (run["removed"] + run["deleting"], run["failed"], run["kept"]) == (1, 0, [{"reason": "in_use", "count": 2}])
    assert not earlier.exists() and all(home.is_dir() for home in (current, critic, second, rejoined))
    assert rc._receipt(root, "seat-done", "turn-2")["status"] == "retained"


@pytest.mark.parametrize("state", ["done", "live", "unknown"])
def test_pseudo_owner_seat_homes_use_their_own_proof_in_free(tmp_path, monkeypatch, state):
    """Pseudo owners have no task row: a settled seat run is offered and retired, while a live or unknown
    seat proof remains held even after its copy is gone."""
    from ouroboros import delegate_custody_current as current

    root = tmp_path / state / "data"
    root.mkdir(parents=True)
    task_id = "api_skill_review" if state != "unknown" else "marketplace_install"
    home = _seat(root, task_id, f"op-{state}", area=True)
    area = home / "area"
    marker = json.loads((home / "checking.json").read_text(encoding="utf-8"))
    marker["created_at"] = "2020-01-01T00:00:00+00:00"
    (home / "checking.json").write_text(json.dumps(marker), encoding="utf-8")
    area.rmdir()
    if state == "unknown":
        snapshot = {"runs": {}, "pending": []}
    else:
        snapshot = {"runs": {"run": SimpleNamespace(
            execution_root=str(area), terminal_state="succeeded" if state == "done" else "",
            started_ts=marker["created_at"], window_origin=marker["created_at"], max_seconds=0)}, "pending": []}
    monkeypatch.setattr(current, "task_snapshot", lambda _root, _task_id: snapshot)
    _fake_sizer(monkeypatch)
    owner = _owner({}, offered=("review_evidence",))
    view = _preview(owner, root, tmp_path)
    evidence = _group(view, "review_evidence")
    if state == "done":
        assert [item["id"] for item in evidence["items"]] == [f"seat:{home.name}"] and evidence["in_use"] == 0
        run = _run(owner, root, tmp_path, groups=("review_evidence",))["run"]
        assert run["removed"] + run["deleting"] == 1 and not home.exists()
    else:
        assert evidence["items"] == [] and evidence["in_use"] == 1 and home.is_dir()


@pytest.mark.parametrize("finished_first", [True, False])
def test_each_pseudo_owner_seat_home_is_judged_on_its_own_runs_whatever_the_order(tmp_path, monkeypatch, finished_first):
    """Two Skills-page homes share the pseudo task id but not a proof: the one whose copy's run finished is offered
    and retired, the one whose run is live stays, in either name order; their custody is read once."""
    from ouroboros import delegate_custody_current as current

    root = tmp_path / "data"
    root.mkdir()
    homes = sorted((_seat(root, "api_skill_review", operation, area=True) for operation in ("op-a", "op-b")), key=lambda home: home.name)
    finished, live = homes if finished_first else homes[::-1]
    runs = {}
    for home, state in ((finished, "succeeded"), (live, "")):
        marker = json.loads((home / "checking.json").read_text(encoding="utf-8"))
        marker["created_at"] = "2020-01-01T00:00:00+00:00"
        (home / "checking.json").write_text(json.dumps(marker), encoding="utf-8")
        (home / "area").rmdir()
        runs[home.name] = SimpleNamespace(execution_root=str(home / "area"), terminal_state=state,
                                          started_ts=marker["created_at"], window_origin=marker["created_at"],
                                          max_seconds=0)
    reads = []
    monkeypatch.setattr(current, "task_snapshot", lambda _root, task_id: reads.append(task_id) or {"runs": runs, "pending": []})
    _fake_sizer(monkeypatch)
    owner = _owner({}, offered=("review_evidence",))
    evidence = _group(_preview(owner, root, tmp_path), "review_evidence")
    assert [item["id"] for item in evidence["items"]] == [f"seat:{finished.name}"], "the finished home is offered"
    assert evidence["in_use"] == 1, "the live home stays"
    assert reads == ["api_skill_review"], "one custody read for the pseudo owner"
    run = _run(owner, root, tmp_path, groups=("review_evidence",))["run"]
    assert run["removed"] + run["deleting"] == 1 and not finished.exists() and live.is_dir()


@pytest.mark.parametrize("state", ["readable", "unreadable"])
def test_the_checkout_run_reads_the_review_state_once_and_unknown_custody_keeps_every_checkout(tmp_path, monkeypatch, state):
    """The run's own listing reads the review state, and the markerless fallback one more time, not once per
    checkout; a state that turns unreadable keeps every checkout, named, as the listing would."""
    from ouroboros import review_checking_prune as rp

    root = tmp_path / "data"
    base = root / "state" / "review_checkouts"
    entries = [base / name for name in ("first", "second", "third")]
    subject = tmp_path / "review-subject"
    _legacy_review_checkouts(subject, entries)
    _fake_sizer(monkeypatch)
    owner = _owner({}, offered=("review_checkouts",))
    assert _group(_preview(owner, root, tmp_path), "review_checkouts")["count"] == 3
    real, calls = rp._review_rounds, []

    def counted(data_root):
        calls.append(data_root)
        if state == "unreadable" and len(calls) > 1:
            raise ValueError("the review state changed shape under the run")
        return real(data_root)

    monkeypatch.setattr(rp, "_review_rounds", counted)
    view = _run(owner, root, tmp_path, groups=("review_checkouts",))
    assert view["state"] == "done" and view["run"]["error"] is None
    if state == "readable":
        assert len(calls) == 2 and view["run"]["removed"] == 3 and not any(entry.exists() for entry in entries)
    else:
        assert view["run"]["kept"] == [{"reason": "unreadable_record", "count": 3,
                                       "causes": [{"cause": "review_state_unreadable", "count": 3}]}]
        assert all(entry.is_dir() for entry in entries) and view["run"]["failed"] == 0
    listed = world_git(subject, "worktree", "list", "--porcelain").splitlines()
    assert listed.count(b"detached") == (0 if state == "readable" else len(entries))


@pytest.mark.parametrize("leaf, source_kind", [("repo", "workspace"), ("repo.noindex", "git_tree"),
                                               ("repo.noindex", "directory")])
def test_free_preview_requires_review_checkout_ownership(tmp_path, monkeypatch, leaf, source_kind):
    from ouroboros import worktree_removal
    from ouroboros.tools import review_checkout

    root, subject = tmp_path / "data", tmp_path / "review-subject"
    base = root / "state" / "review_checkouts"
    ready, stale, broken, lent, locked = (base / name for name in ("ready", "stale", "broken", "lent", "locked"))
    _legacy_review_checkouts(subject, (ready, stale, broken, lent, locked), leaf=leaf)
    world_git(subject, "worktree", "lock", "--reason", "retained by Git", str(locked / leaf))
    if leaf == "repo":  # the existing initializing exception for a finished markerless legacy copy
        world_git(subject, "worktree", "lock", "--reason", "initializing", str(ready / leaf))
    worktree_removal.worktree_admin_path(stale / leaf).rename(tmp_path / "detached-admin")
    (worktree_removal.worktree_admin_path(broken / leaf) / "gitdir").unlink()

    record = _seat(root, "seat-live", "op-live", area=True) / "checking.json"
    marker = json.loads(record.read_text(encoding="utf-8"))
    marker["source"] = {"kind": source_kind, "root": str(lent / leaf)}
    record.write_text(json.dumps(marker), encoding="utf-8")

    plain = base / "plain" / leaf / "private.txt"
    plain.parent.mkdir(parents=True)
    plain.write_bytes(b"ordinary file")
    top = base / "ordinary-token" / "private.txt"
    top.parent.mkdir()
    top.write_bytes(b"ordinary token content")
    empty = base / "empty"
    empty.mkdir()
    owner = _owner({"seat-live": True}, offered=("review_checkouts",))
    spawned = _fake_sizer(monkeypatch)

    def no_git_or_walk(*_args, **_kwargs):
        pytest.fail("the preview reads only addressed review-checkout metadata")

    with monkeypatch.context() as reads:
        reads.setattr(worktree_removal, "_registry_entries", no_git_or_walk)
        reads.setattr(review_checkout, "_git_run", no_git_or_walk)
        reads.setattr(review_checkout, "_git_bytes", no_git_or_walk)
        view = _preview(owner, root, tmp_path)

    assert view["state"] == "ready"
    group = _group(view, "review_checkouts")
    assert group["count"] == 2
    assert {item["id"] for item in group["items"]} == {"checkout:ready", "checkout:empty"}
    [sizer] = spawned
    measured = [Path(json.loads(line)).resolve() for line in sizer._paths.decode("ascii").splitlines()]
    assert sorted(measured) == sorted([ready.resolve(), empty.resolve()])
    sizes = {item["id"]: item["bytes"] for item in group["items"]}
    assert sizes["checkout:ready"] > 0 and sizes["checkout:empty"] == 0
    assert (group["bytes"], group["bytes_complete"]) == (sizes["checkout:ready"], True)
    # Excluded from ordinary removal includes copies available through their saved group.
    rows = owner.items(root, view["plan"], "excluded", 0, 20, None)["items"]
    saved = ("saved_group", "advanced_group", None)
    unproven = ("none", "checkout_ownership_unproven", "checkout_ownership_unproven")
    assert len(rows) == 8
    assert {item["id"]: (item["availability"], item["reason"], item.get("cause")) for item in rows} == {
        "checkout:ready": saved, "checkout:empty": saved, "checkout:lent": ("none", "in_use", "seat_checking"),
        "checkout:locked": ("none", "checkout_git_locked", "checkout_git_locked"),
        "checkout:stale": unproven, "checkout:broken": unproven,
        "checkout:plain": unproven, "checkout:ordinary-token": unproven,
    }
    run = _run(owner, root, tmp_path, groups=("review_checkouts",))["run"]
    assert (run["removed"], run["failed"], run["kept"]) == (2, 0, [])
    assert not ready.exists() and not empty.exists()
    assert all((entry / leaf / ".git").is_file() for entry in (stale, broken, lent, locked))
    assert plain.read_bytes() == b"ordinary file" and top.read_bytes() == b"ordinary token content"


@pytest.mark.parametrize("fault", ["missing_root", "unreadable"])
@pytest.mark.parametrize("when, area_leaf", [("preview", "area.noindex"), ("run", "area")])
def test_free_holds_a_review_checkout_when_an_occupied_seat_loses_its_source(tmp_path, monkeypatch, fault, when, area_leaf):
    root, subject = tmp_path / "data", tmp_path / "review-subject"
    entry = root / "state" / "review_checkouts" / "orphan"
    _legacy_review_checkouts(subject, [entry])
    home = _seat(root, "seat-live", "op-live", marker=False)
    record = home / "checking.json"
    owner = _owner({"seat-live": True}, offered=("review_checkouts",))
    # The same home is unreadable but has no checking area yet; it does not block a normal legacy offer.
    first = _preview(owner, root, tmp_path, measure=False)
    assert _group(first, "review_checkouts")["count"] == 1
    (home / area_leaf).mkdir()
    source = {"kind": "workspace", **({"root": str(entry / "repo")} if fault == "unreadable" else {})}
    record.write_text(json.dumps({"schema": 1, "task_id": "seat-live", "source": source}), encoding="utf-8")
    if fault == "unreadable":
        read_text = Path.read_text

        def fail_read(path, *args, **kwargs):
            if path == record:
                raise OSError("seat custody read failed")
            return read_text(path, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", fail_read)
    if when == "preview":
        view = _preview(_owner({"seat-live": True}, offered=("review_checkouts",)), root, tmp_path, measure=False)
        group = _group(view, "review_checkouts")
        assert (group["count"], group["unreadable"], group["items"]) == (0, 1, [])
    else:
        run = _run(owner, root, tmp_path, groups=("review_checkouts",))["run"]
        assert (run["removed"], run["failed"]) == (0, 0)
        assert run["kept"] == [{"reason": "unreadable_record", "count": 1,
                                "causes": [{"cause": "review_state_unreadable", "count": 1}]}]
    assert (entry / "repo" / ".git").is_file() and (home / area_leaf).is_dir()
    assert b"detached" in world_git(subject, "worktree", "list", "--porcelain").splitlines()


@pytest.mark.parametrize("change", ["unlinked_files", "git_lock"])
def test_free_rechecks_a_previewed_review_checkout(tmp_path, change):
    root = tmp_path / "data"
    subject = tmp_path / "review-subject"
    entry = root / "state" / "review_checkouts" / "orphan"
    _legacy_review_checkouts(subject, [entry])
    owner = _owner({}, offered=("review_checkouts",))
    assert _group(_preview(owner, root, tmp_path, measure=False), "review_checkouts")["count"] == 1
    checkout = entry / "repo"
    if change == "git_lock":
        world_git(subject, "worktree", "lock", str(checkout))
        reason, kept_file = "checkout_git_locked", checkout / ".git"
    else:
        checkout.rename(tmp_path / "displaced")
        checkout.mkdir()
        reason, kept_file = "checkout_ownership_unproven", checkout / "f.txt"
        kept_file.write_bytes(b"unrelated")
    before = kept_file.read_bytes()
    run = _run(owner, root, tmp_path, groups=("review_checkouts",))["run"]
    assert (run["removed"], run["failed"]) == (0, 0)
    assert run["kept"] == [{"reason": reason, "count": 1}]
    assert kept_file.read_bytes() == before


def test_lost_checkout_unregister_uses_the_free_owner_after_files_are_gone(tmp_path, monkeypatch):
    from ouroboros.tools.shell_process import CommandStopped

    root, copies = tmp_path / "data", tmp_path / "copies"
    area = copies / "dlg_lost_0123456789abcdef"
    common = tmp_path / "fixture.git"
    admin = common / "worktrees" / "lost"
    admin.mkdir(parents=True)
    area.mkdir(parents=True)
    (area / ".git").write_text(f"gitdir: {admin}\n", encoding="utf-8")
    (admin / "commondir").write_text("../..\n", encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(copies))
    owner = _owner({}, offered=("lost_copies",))
    view = _preview(owner, root, tmp_path, measure=False)
    assert _group(view, "lost_copies")["count"] == 1

    def read(data, cmd, **kwargs):
        assert not area.exists() and data == root and Path(kwargs["cwd"]) == common
        assert cmd[-5:] == ["worktree", "remove", "--force", "--force", str(area)]
        assert "core.hooksPath=" in cmd and "GIT_DIR" not in kwargs["env"]
        with owner._watch_command():
            assert owner.cancel(owner.projection(root)["operation"])
            raise CommandStopped(cmd, "", "", exit_observed=False)

    monkeypatch.setattr(owner, "_read_git", read)
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_kw: pytest.fail("no real Git process in this test"))
    view = _run(owner, root, tmp_path, groups=("lost_copies",))
    assert view["stop"]["state"] == "exit_unconfirmed"
    assert not area.exists() and view["run"]["removed"] == 1 and view["run"]["not_started"] == 0


def test_review_checkout_batch_preserves_results_before_and_at_stop(tmp_path, monkeypatch):
    from ouroboros.storage_free import _Stopped
    from ouroboros.tools import review_checkout

    root = tmp_path / "data"
    base = root / "state" / "review_checkouts"
    entries = [base / name for name in ("a", "b", "c")]
    for entry in entries:
        entry.mkdir(parents=True)
    owner, calls = _owner({}, offered=("review_checkouts",)), []
    _preview(owner, root, tmp_path, measure=False)
    owner._plan["groups"][0]["candidates"].sort(key=lambda item: item.path)

    def remove(entry):
        calls.append(entry)
        entry.rmdir()  # only the empty synthetic checkout
        if entry == entries[1]:
            assert owner.cancel(owner.projection(root)["operation"])
            raise _Stopped()

    monkeypatch.setattr(review_checkout, "_rmdir", remove)
    result = _run(owner, root, tmp_path, groups=("review_checkouts",))
    assert calls == entries[:2] and entries[2].is_dir()
    assert result["state"] == "stopped" and result["run"]["removed"] == 2 and result["run"]["not_started"] == 1


@pytest.mark.parametrize("fault", ["none", "refused", "interrupted", "settled_after_stop", "changed_at_commit"])
def test_result_pins_of_a_finished_writer_without_a_disposition_are_offered_and_dropped(tmp_path, monkeypatch, fault):
    """A writer whose task is over keeps only its two pins once its checkout was released: they are
    offered with the size of what only they reach, and the run drops both while the record and the
    saved patch stay (a later apply is a plain apply, a continuation starts fresh)."""
    from ouroboros import delegate_custody as custody, work_domain
    from ouroboros.delegate_continuation import _adopted_snapshot
    from ouroboros.tools.shell_process import CommandStopped
    from tests._store_shared import seed_result

    root = tmp_path / "data"
    repo, wtroot = tmp_path / "repo", tmp_path / "wtroot"
    _init_repo(repo)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(wtroot))
    root.mkdir()
    handle = sw.provision_execution_snapshot(target_root=repo, task_id="writer", snapshot_id="snap-w",
                                             worktree_root=wtroot, data_dir=root)
    (Path(handle.path) / "a.txt").write_text("changed by the writer\n", encoding="utf-8")
    patch = tmp_path / "saved" / "workspace.patch"
    sw.capture_result_commit("snap-w", patch, data_dir=root)
    assert sw.release_snapshot_checkout("snap-w", worktree_root=wtroot, data_dir=root)
    seed_result(root, "writer", document("writer", "completed"))
    entry = custody.RunCustody(run_id="run-w", task_id="writer", snapshot_id=handle.snapshot_id,
                               execution_root=handle.path, baseline_sha=handle.baseline_sha)
    assert custody.record_started(root, entry)
    _fake_sizer(monkeypatch)
    owner = _owner({})
    view = _preview(owner, root, tmp_path)
    pins = _group(view, "result_pins")
    assert [item["id"] for item in pins["items"]] == ["pins:snap-w"] and pins["items"][0]["bytes"] > 0
    assert _group(view, "working_copies")["count"] == 0, "a released checkout is no working copy"
    subprocess.run(["git", "config", "gc.pruneExpire", "never"], cwd=repo, check=True)
    assert _group(_preview(owner, root, tmp_path), "result_pins")["items"][0]["bytes"] == 0, "that repository drops nothing"
    subprocess.run(["git", "config", "--unset", "gc.pruneExpire"], cwd=repo, check=True)

    before = sw.find_execution_snapshot("snap-w", root)
    real = work_domain.run

    def run(cmd, **kwargs):
        if "update-ref" not in cmd or "--stdin" not in cmd or kwargs.get("local_run") is not None:
            return real(cmd, **kwargs)
        if fault == "refused":
            return subprocess.CompletedProcess(cmd, 1, b"", b"locked ref")
        if fault == "interrupted":
            # Model a process that may have completed some work but has no positive exit receipt.
            real(["git", "update-ref", "-d", before["baseline_ref"], before["baseline_sha"]], cwd=str(repo), check=True)
            with owner._watch_command():
                assert owner.cancel(owner.projection(root)["operation"])
                raise CommandStopped(cmd, "", "", exit_observed=False)
        if fault == "changed_at_commit":
            real(["git", "update-ref", before["result_ref"], before["baseline_sha"], before["result_sha"]], cwd=str(repo), check=True)
        done = real(cmd, **kwargs)
        if fault == "settled_after_stop":
            assert owner.cancel(owner.projection(root)["operation"])
        return done

    with monkeypatch.context() as faults:
        faults.setattr(work_domain, "run", run)
        view = _run(owner, root, tmp_path, groups=("result_pins",))
    if fault in ("refused", "interrupted", "changed_at_commit"):
        assert view["run"]["removed"] == 0 and view["run"]["failed"] == 1 and view["run"]["not_started"] == 0
        assert sw.find_execution_snapshot("snap-w", root) == before
        assert subprocess.run(["git", "show-ref", "--verify", "--quiet", before["result_ref"]], cwd=repo).returncode == 0
        if fault == "interrupted":
            assert view["state"] == "stopped" and view["stop"]["state"] == "exit_unconfirmed"
        if fault == "changed_at_commit":
            retry = subprocess.run(["git", "update-ref", before["result_ref"], before["result_sha"], before["baseline_sha"]], cwd=repo)
            assert retry.returncode == 0
        assert _group(_preview(owner, root, tmp_path, measure=False), "result_pins")["count"] == 1
        view = _run(owner, root, tmp_path, groups=("result_pins",))
    if fault == "settled_after_stop":
        assert view["stop"]["state"] == "stopped" and view["run"]["not_started"] == 0
    assert view["state"] == "done" and (view["run"]["removed"], view["run"]["kept"]) == (1, [])
    refs = subprocess.run(["git", "for-each-ref", "refs/ouroboros/"], cwd=str(repo), capture_output=True, text=True)
    assert refs.stdout == ""
    record = sw.find_execution_snapshot("snap-w", root)
    assert record["pins_released"] and not {"baseline_ref", "result_ref", "result_sha"} & set(record)
    assert "changed by the writer" in patch.read_text(encoding="utf-8")
    snapshot, refusal, detail = _adopted_snapshot(entry, SimpleNamespace(access="workspace_write"))
    assert snapshot is None and refusal == "continuation_snapshot_missing"
    assert "integrate_delegated_patch" in detail
    assert _group(_preview(owner, root, tmp_path), "result_pins")["count"] == 0, "nothing left to offer"


# ---------------------------------------------------------------- routes


def test_free_routes_preview_run_and_cancel(tmp_path, monkeypatch):
    from starlette.applications import Starlette
    from starlette.testclient import TestClient

    from ouroboros.gateway.storage import storage_routes

    root = tmp_path / "data"
    probes = _drives(root, [("done", "direct", "completed", OLD)])
    _fake_sizer(monkeypatch)
    owner = _owner(probes)
    routes = storage_routes(root, repo_dir=tmp_path, free_owner=owner)
    assert {route.path for route in routes} >= {"/api/storage/free/preview", "/api/storage/free", "/api/storage/free/cancel"}
    with TestClient(Starlette(routes=routes)) as client:
        idle = client.get("/api/storage").json()["free"]
        assert idle["state"] == "idle" and idle["groups"] == []
        answer = client.post("/api/storage/free/preview")
        assert answer.status_code == 202 and answer.json()["started"] is True
        _join(owner)
        ready = client.get("/api/storage").json()["free"]
        assert ready["state"] == "ready" and ready["groups"][0]["count"] == 1
        refused = client.post("/api/storage/free", json={"plan": "stale", "groups": ["work_folders"]})
        assert refused.status_code == 202 and refused.json()["started"] is False and refused.json()["reason"] == "preview_outdated"
        malformed = client.post("/api/storage/free", json={"plan": ready["plan"], "groups": "work_folders"})
        assert malformed.json()["started"] is False
        started = client.post("/api/storage/free", json={"plan": ready["plan"], "groups": ["work_folders"]})
        assert started.status_code == 202 and started.json()["started"] is True
        _join(owner)
        done = client.get("/api/storage").json()["free"]
        assert done["state"] == "done" and done["run"]["selected"] == 1
        cancelled = client.post("/api/storage/free/cancel")
        assert cancelled.status_code == 202 and cancelled.json()["free"]["state"] == "done"
        asked = []
        monkeypatch.setattr(owner, "cancel", lambda operation=None: asked.append(operation) or False)
        client.post("/api/storage/free/cancel", json={"operation": "op-1"})
        client.post("/api/storage/free/cancel", json={"operation": None})
        client.post("/api/storage/free/cancel", content=b'{"operation":')
        client.post("/api/storage/free/cancel", json={})
        client.post("/api/storage/free/cancel")
        assert asked == ["op-1", None, None], "only legacy {} or an empty body stops whatever runs"


# ------------------------------------------------------------- admission, Stop and the record (review of the deferred count)


def _refuse_threads(monkeypatch, *states):
    """The system refuses the worker thread of each STATE, as ``Thread.start`` does under resource pressure."""
    start, names = threading.Thread.start, {f"storage-free-{state}" for state in states}

    def refused(thread):
        if thread.name in names:
            raise RuntimeError("can't start new thread")
        return start(thread)

    monkeypatch.setattr(threading.Thread, "start", refused)
    return start


def _published(owner, spawned):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and not (spawned and owner._process is spawned[-1]):
        time.sleep(0.01)
    assert spawned and owner._process is spawned[-1]


@pytest.mark.parametrize("state", ["listing", "measuring", "running"])
def test_a_worker_the_system_refuses_claims_no_work_and_says_why(tmp_path, monkeypatch, state):
    """No thread under resource pressure: nothing claims to list, count or run (no endless spinner, no Stop with
    nothing behind it), the answer says ``start_failed``, nothing is touched, and the next press works."""
    from ouroboros import storage_free

    root = tmp_path / "data"
    probes = _drives(root, [("gone", "direct", "completed", OLD)])
    _fake_sizer(monkeypatch)
    owner = _owner(probes)
    before = None if state == "listing" else _preview(owner, root, tmp_path, measure=state == "running")
    start = _refuse_threads(monkeypatch, state)
    if state == "listing":
        assert owner.preview(root, tmp_path) is False
    elif state == "measuring":
        assert owner.measure(root, tmp_path, before["plan"]) == {"started": False, "reason": "start_failed"}
    else:
        assert owner.start(root, tmp_path, before["plan"], ["work_folders"]) == {"started": False, "reason": "start_failed"}
    view = owner.projection(root)
    assert view["operation"] is None and owner.cancel() is False and owner.live_children() == []
    if state == "listing":
        assert (view["state"], view["plan"], view["error"]) == ("failed", None, storage_free.NOT_STARTED)
    else:  # the list stands, every choice on it still valid
        assert (view["state"], view["plan"], view["version"], view["run"]) == ("ready", before["plan"], before["version"], None)
        assert view["error"] == (storage_free.NOT_STARTED if state == "measuring" else None)
    assert (root / "task_drives" / "gone").is_dir()
    monkeypatch.setattr(threading.Thread, "start", start)
    _preview(owner, root, tmp_path)
    assert _run(owner, root, tmp_path)["state"] == "done" and not (root / "task_drives" / "gone").exists()


@pytest.mark.parametrize("state", ["listing", "running"])
def test_a_requests_worker_the_system_refuses_fails_its_receipt(tmp_path, monkeypatch, state):
    """The mind's request: a listing the system cannot start is refused at once (its receipt says ``start_failed``
    and Main is not told, as for ``busy``); a run it cannot start after the request's own listing fails the receipt,
    Main hears it, and the list stays for the owner. Nothing claims work either way."""
    from ouroboros import maintenance_jobs, storage_free

    root = tmp_path / "data"
    probes = _drives(root, [("gone", "direct", "completed", OLD)])
    _fake_sizer(monkeypatch)
    owner = _owner(probes)
    _refuse_threads(monkeypatch, state)
    said = []
    answer = owner.request(root, tmp_path, actor="mind:task-1", request_id="r-1", notify=said.append)
    assert answer == ({"started": False, "reason": "start_failed"} if state == "listing" else {"started": True, "reason": ""})
    _join(owner)
    receipt = maintenance_jobs.job(root, storage_free.REQUEST_JOB)
    assert (receipt["request_id"], receipt["state"], receipt["refusal"]) == ("r-1", "failed", "start_failed")
    assert ("finished_at" in receipt) is (state == "running")
    assert said == ([] if state == "listing" else ["Free space (mind:task-1): not run, start failed."])
    view = owner.projection(root)
    assert (view["state"], view["operation"]) == ("failed" if state == "listing" else "ready", None)
    assert owner.cancel() is False and (root / "task_drives" / "gone").is_dir()


def test_a_stop_names_its_operation_and_a_late_one_never_reaches_the_next(tmp_path, monkeypatch):
    """``free.operation`` names what lists, counts or runs now, and a Stop that names it stops only that one: a Stop
    sent for a count that has ended lands on the next count as nothing, which goes on and publishes."""
    root = tmp_path / "data"
    probes = _drives(root, [("one", "direct", "completed", OLD)])
    owner = _owner(probes)
    _fake_sizer(monkeypatch)
    ready = _preview(owner, root, tmp_path, measure=False)
    assert (ready["operation"], ready["version"]) == (None, f"{ready['plan']}.0")
    first_hold = threading.Event()
    first = _fake_sizer(monkeypatch, hold=first_hold)
    try:
        assert owner.measure(root, tmp_path, ready["plan"])["started"] is True
        _published(owner, first)
        counting = owner.projection(root)
        operation = counting["operation"]
        assert counting["state"] == "measuring" and isinstance(operation, str) and operation
        assert owner.cancel(operation + "-other") is False and owner.cancel(7) is False and not first[0].killed
        assert owner.cancel(operation) is True and first[0].killed
    finally:
        first_hold.set()
    _join(owner)
    assert owner.projection(root)["revision"] == 0
    second_hold = threading.Event()
    second = _fake_sizer(monkeypatch, hold=second_hold)
    try:
        assert owner.measure(root, tmp_path, ready["plan"])["started"] is True
        _published(owner, second)
        assert owner.projection(root)["operation"] not in (None, operation)
        assert owner.cancel(operation) is False and not second[0].killed, "a late Stop for the count that ended"
    finally:
        second_hold.set()
    _join(owner)
    view = owner.projection(root)
    assert (view["state"], view["revision"], view["operation"], view["version"]) == ("ready", 1, None, f"{ready['plan']}.1")
    assert owner.cancel(operation) is False


def test_a_stop_whose_kill_is_refused_still_settles_as_a_stop(tmp_path, monkeypatch):
    """Stop lands as the sizing child starts and the system refuses to kill it (``PermissionError``): the count ends
    as a Stop when the child does, never as a failed count, and the next Count on the same list runs."""
    import ouroboros.startup_historical_audit as audit

    root = tmp_path / "data"
    probes = _drives(root, [("done", "direct", "completed", OLD)])
    _fake_sizer(monkeypatch)
    owner = _owner(probes)
    fake = audit.spawn_maintenance_job

    def spawn_then_stop(*args, **kwargs):
        child = fake(*args, **kwargs)

        def refused():
            raise PermissionError(1, "Operation not permitted")

        child.kill = refused
        assert owner.cancel() is True  # already published: set the flag even when the kill is refused
        return child

    monkeypatch.setattr(audit, "spawn_maintenance_job", spawn_then_stop)
    ready = _preview(owner, root, tmp_path, measure=False)
    assert owner.measure(root, tmp_path, ready["plan"])["started"] is True
    _join(owner)
    view = owner.projection(root)
    assert (view["state"], view["plan"], view["revision"], view["error"]) == ("ready", ready["plan"], 0, None)
    monkeypatch.setattr(audit, "spawn_maintenance_job", fake)
    assert owner.measure(root, tmp_path, ready["plan"])["started"] is True
    _join(owner)
    assert owner.projection(root)["revision"] == 1


@pytest.mark.parametrize("first_failed", [False, True], ids=["clean", "earlier-failure"])
def test_a_stop_accepted_after_the_runs_last_item_leaves_it_done_and_still_ends(tmp_path, monkeypatch, first_failed):
    """Stop lands once every chosen folder is settled and before the run ends: what was freed stays freed and the run
    is done, never stopped, yet the Stop it accepted ends too (``stopped``, phase ``running``): the page that pressed
    it reads an end, never a Stop left requested."""
    from ouroboros.storage_free_receipts import read_receipt

    root = tmp_path / "data"
    names = ["a-broken", "one"] if first_failed else ["one"]
    probes = _drives(root, [(name, "direct", "completed", OLD) for name in names])
    owner = _owner(probes)
    real, seen, said = owner._free_manual, [], []
    settle = task_custody.settle_child_drive

    def fail_the_first(data, task_id, drive, **options):
        if task_id == "a-broken":
            raise OSError("synthetic folder in use during removal")
        return settle(data, task_id, drive, **options)

    def stop_after_the_last(*args):
        seen.append(owner.projection(root)["operation"])
        assert owner.cancel(seen[0]) is True  # the run is still the one working
        return real(*args)

    monkeypatch.setattr(owner, "_free_manual", stop_after_the_last)
    monkeypatch.setattr(task_custody, "settle_child_drive", fail_the_first)
    assert owner.request(root, tmp_path, actor="mind:test", request_id="late-stop", notify=said.append)["started"]
    _join(owner)  # listing may hand off to a second thread
    _join(owner)
    view = owner.projection(root)
    assert (view["state"], view["run"]["stopped"], view["run"]["not_started"], view["error"]) == ("done", False, 0, None)
    assert view["stop"] == {"operation": seen[0], "phase": "running", "state": "stopped"}
    receipt = read_receipt(root, "late-stop")
    assert receipt["state"] == "done" and receipt["stop"] == view["stop"]
    assert (receipt["outcome"]["failed"], receipt["outcome"]["not_started"], receipt["outcome"]["done"]) == (
        int(first_failed), 0, len(names))
    sentence, = said
    assert "before all selected" not in sentence and ("1 failed" in sentence) is first_failed
    assert not (root / "task_drives" / "one").exists() and owner.cancel(seen[0]) is False
    assert (root / "task_drives" / "a-broken").is_dir() is first_failed


@pytest.mark.parametrize("unseen", ["reported", "in_census"])
def test_a_stopped_run_whose_own_child_was_not_seen_to_exit_never_says_stopped(tmp_path, monkeypatch, unseen):
    """A run's Stop ends ``exit_unconfirmed`` when the retirer's read reports its child unseen, and also when only the
    census still holds a child of this run that was not seen to exit; what was freed before the Stop stays freed."""
    from ouroboros import storage_free

    root = tmp_path / "data"
    probes = _drives(root, [("one", "direct", "completed", OLD), ("two", "direct", "completed", OLD)])
    _fake_sizer(monkeypatch)
    owner = _owner(probes)
    _preview(owner, root, tmp_path)
    real, seen = owner._free_drives, []

    class Unseen:  # a Git read of this run whose kill the system refused: its exit is never seen
        def poll(self):
            return None

        def kill(self):
            raise PermissionError(1, "Operation not permitted")

    def stopped_on_the_way(data_root, listed, run):
        real(data_root, listed[:1], run)  # the first folder goes
        seen.append(owner.projection(root)["operation"])
        assert owner.cancel(seen[0]) is True
        if unseen == "reported":
            raise storage_free._Stopped(unconfirmed=True)
        owner._publish(Unseen())
        owner._release()  # its read ended, its exit unseen: it stays this run's
        raise storage_free._Stopped()

    monkeypatch.setattr(owner, "_free_drives", stopped_on_the_way)
    view = _run(owner, root, tmp_path)
    assert (view["state"], view["run"]["stopped"], view["run"]["not_started"]) == ("stopped", True, 1)
    assert view["run"]["removed"] + view["run"]["deleting"] == 1
    assert len([path for path in (root / "task_drives").iterdir()]) == 1
    assert view["stop"] == {"operation": seen[0], "phase": "running", "state": "exit_unconfirmed"}


@pytest.mark.parametrize("stage,missing", [
    pytest.param(stage, missing, id=f"{stage}-{missing}")
    for stage in ("recheck", "remove", "after_remove", "previous", "last_partial")
    for missing in ("cli", "backend")
] + [pytest.param(stage, None, id=f"{stage}-confirmed") for stage in ("last_partial", "returned", "interrupted")])
def test_stop_tracks_both_exits_through_the_real_copy_recheck_and_remover(tmp_path, monkeypatch, stage, missing):
    """Run the real preview, copy proof and retirer; only filesystem commands and ownership observations are doubles."""
    from ouroboros import body_candidate, work_domain, worktree_removal
    from ouroboros.storage_free_receipts import read_receipt
    from ouroboros.tools.shell_process import CommandStopped

    root, copies, repo = (tmp_path / name for name in ("data", "copies", "repo"))
    names = ("copy-a", "copy-b") if stage == "last_partial" else ("copy-a", "copy-b", "copy-c")
    if missing is None:
        names = ("copy-b",)
    probes = _drives(root, [(name, "direct", "completed", OLD) for name in names])
    repo.mkdir()
    tip = "a" * 40
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(copies))
    monkeypatch.setattr(body_candidate, "live_lineage_processes", lambda *_: [])
    monkeypatch.setattr(worktree_removal, "candidate_subject", lambda *_a, **_kw: {"checkout": "a double: these copies have no Git link"})
    for name in names:
        path = copies / name
        path.mkdir(parents=True)
        sw._put_record({"path": str(path), "repo_dir": str(repo), "task_id": name, "base_sha": tip,
                        "branch": "", "created_at": 1}, root)
    other, first_piece = (copies / "copy-b" / name for name in ("remaining", "deleted-at-stop"))
    if stage in ("last_partial", "returned", "interrupted"):
        for file in (other, first_piece):
            file.write_bytes(b"synthetic directory contents")

    def work_path(path):
        return str(path) if path and any(Path(path).is_relative_to(base) for base in (copies, repo, tmp_path / "tmp")) else ""

    monkeypatch.setattr(work_domain, "work_spelling", work_path)
    monkeypatch.setattr(work_domain, "container_path", str)
    monkeypatch.setattr(work_domain, "staging_path", lambda *parts: str(tmp_path.joinpath(*parts)))
    monkeypatch.setattr(work_domain, "_work_location", lambda _cmd, cwd, _env: str(cwd) if cwd else "")
    monkeypatch.setattr(work_domain, "lstat", os.lstat)
    owner = _owner(probes, offered=("working_copies",))
    active, operations = [], []

    def mapped(argv, *, cwd=None, stop=None, **_options):
        assert callable(stop) and not stop(), "no new mapped command may start after Stop"
        verb, path, out = argv[0], Path(argv[-1]), b""
        if active and stage == "previous" and "--untracked-files=all" in argv and cwd == str(copies / "copy-a"):
            result = subprocess.CompletedProcess(argv, 0, b"", b"")
            result.cli_settled, result.backend_settled = missing != "cli", missing != "backend"
            return result  # failed proof for A, with no Stop yet
        into = (stage in ("recheck", "previous") and "--untracked-files=all" in argv and cwd == str(copies / "copy-b")
                or stage in ("remove", "last_partial", "returned", "interrupted") and verb == "rm" and path == copies / "copy-b"
                or stage == "after_remove" and argv[:3] == ["git", "worktree", "remove"] and path == copies / "copy-b")
        if active and into:
            if stage in ("last_partial", "returned", "interrupted"):
                first_piece.unlink()  # an effect really began, and the folder survived it
            if stage == "returned":
                return subprocess.CompletedProcess(argv, 0, b"", b"")
            operation = owner.projection(root)["operation"]
            assert owner.cancel(operation) and stop()
            operations.append(operation)
            if stage == "interrupted":
                raise CommandStopped(argv, "", "", exit_observed=True)
            result = subprocess.CompletedProcess(argv, 0, b"", b"")
            result.cli_settled = stage == "previous" or missing != "cli"
            result.backend_settled = stage == "previous" or missing != "backend"
            return result
        if verb == "mkdir":
            path.mkdir(parents=True)
        elif verb == "rm":
            path.rmdir()
        elif "--git-path" in argv:
            out = b".git/index\n"
        elif "HEAD^{commit}" in argv:
            out = tip.encode() + b"\n"
        return subprocess.CompletedProcess(argv, 0, out, b"")

    monkeypatch.setattr(work_domain, "run_in_work", mapped)
    # Preserve the class for a cold import of shell_process._RetainedPopen.
    monkeypatch.setattr(subprocess.Popen, "__init__", lambda *_a, **_kw: pytest.fail("no real process in this test"))
    view = _preview(owner, root, repo, measure=False)
    assert view["state"] == "ready" and view["pool"]["count"] == len(names), view
    # Match the acted-on order independent of the registry's enumeration order.
    rows = owner._plan["groups"][0]["candidates"]
    rows.sort(key=lambda item: item.task)
    active.append(True)
    if stage == "returned":
        retire = sw.prune_orphans

        def then_stop(**options):
            result = retire(**options)
            target = copies / "copy-b"
            assert result["removed"] == 0 and options["reasons"][str(target)] == "other"
            assert sw._record_at(target, root)["removal_failed"]
            operation = owner.projection(root)["operation"]
            assert owner.cancel(operation)
            operations.append(operation)
            return result

        monkeypatch.setattr(sw, "prune_orphans", then_stop)
    if missing is None:
        said, inside = [], stage != "returned"
        assert owner.request(root, repo, actor="mind:test", request_id="partial-stop", notify=said.append)["started"]
        _join(owner)
        _join(owner)  # the listing hands the run to a second thread
        finished = owner.projection(root)
        [operation] = operations
        assert finished["stop"] == {"operation": operation, "phase": "running", "state": "stopped"}
        run = finished["run"]
        assert (finished["state"], run["stopped"], run["selected"], run["removed"],
                run["failed"], run["not_started"]) == ("stopped" if inside else "done", inside, 1, 0, 1, 0)
        receipt = read_receipt(root, "partial-stop")
        assert (receipt["state"], receipt["stop"], receipt["outcome"]["stopped"],
                receipt["outcome"]["failed"]) == ("done", finished["stop"], inside, 1)
        assert not first_piece.exists() and other.read_bytes() == b"synthetic directory contents"
        [sentence] = said
        assert ("some files may have been deleted; Stop interrupted an item; 1 failed" if inside
                else "some files may have been deleted; 1 failed") in sentence
        assert ("Stop interrupted" in sentence) is inside and "before all selected" not in sentence
        assert "nothing removed" not in sentence and "may still be running" not in sentence
        return
    finished = _run(owner, root, repo, groups=("working_copies",))
    assert len(operations) == 1, finished
    assert finished["stop"] == {"operation": operations[0], "phase": "running", "state": "exit_unconfirmed"}
    removed, untouched, failed = {"previous": (0, 2, 0), "after_remove": (2, 1, 0), "last_partial": (1, 0, 1)}.get(stage, (1, 1, 1))
    assert finished["state"] == "stopped" and finished["run"]["stopped"]
    assert (finished["run"]["removed"], finished["run"]["not_started"], finished["run"]["failed"]) == (removed, untouched, failed)
    assert (copies / "copy-b").is_dir() is (stage != "after_remove")
    assert (copies / "copy-a").is_dir() is (stage == "previous") and (copies / "copy-c").is_dir() is (stage != "last_partial")
    assert bool(list((tmp_path / "tmp").glob("obo-residual-index-*"))) is (stage in ("recheck", "previous"))
    if stage == "last_partial":
        assert not first_piece.exists() and other.read_bytes() == b"synthetic directory contents"
        assert "Stop interrupted an item" in request_sentence({"outcome": finished["run"], "stop": finished["stop"]})
    if stage == "after_remove":
        assert "removed 2 (" in request_sentence({"outcome": finished["run"], "stop": finished["stop"]})
    if stage == "previous":
        by_path = {Path(row["path"]).name: row["outcome"] for row in owner.items(root, view["plan"], "outcomes", 0, 20, None)["items"]}
        assert by_path == {"copy-a": "kept", "copy-b": "not_started", "copy-c": "not_started"}


@pytest.mark.parametrize("exited", [True, False], ids=["confirmed", "still-owned"])
def test_stop_cleans_a_local_private_index_only_after_its_reader_exits(tmp_path, monkeypatch, caplog, exited):
    from ouroboros import work_domain, workspace_residual as residual
    from ouroboros.tools.shell_process import CommandStopped

    owner = _owner({})
    private = tmp_path / "obo-residual-index-fixture"

    def allocate(*_args, **_options):
        private.mkdir()
        return private

    def git(_path, verb, *_args, **_options):
        out = b".git/index\n" if verb == "rev-parse" else b""
        return subprocess.CompletedProcess([verb], 0, out, b"")

    monkeypatch.setattr(work_domain, "private_dir", allocate)
    control = residual.IndexControl(owner._checkpoint, owner._read_work)
    with pytest.raises(CommandStopped):
        with residual._private_index(tmp_path, {}, read=git, control=control) as env:
            assert Path(env["GIT_INDEX_FILE"]).parent == private
            (private / "index").write_bytes(b"private index bytes")
            owner._cancel.set()
            raise CommandStopped(["git", "status"], "", "", exit_observed=exited)
    assert private.exists() is not exited
    assert (str(private) in caplog.text) is not exited


@pytest.mark.parametrize("stage", ["blocked", "failed", "unconfirmed"])
def test_private_bundle_cleanup_distinguishes_no_command_failure_and_unknown_exit(tmp_path, monkeypatch, caplog, stage):
    from ouroboros import storage_free, work_domain, workspace_residual as residual

    scratch, removed = tmp_path / "private-bundle", []
    monkeypatch.setattr(work_domain, "private_dir", lambda *_a, **_kw: scratch)
    monkeypatch.setattr(work_domain, "is_work", lambda path: path == scratch)

    def checkpoint():
        if stage == "blocked":
            raise storage_free._Stopped()

    def remove(path, **_options):
        removed.append(path)
        if stage == "unconfirmed":
            raise work_domain.WorkDomainUnsettled("cleanup exit unknown")
        raise OSError("permission refused while removing fixture")

    monkeypatch.setattr(work_domain, "remove_tree", remove)
    control = residual.IndexControl(checkpoint, lambda *_a, **_kw: pytest.fail("no real work command"))
    if stage == "blocked":
        with pytest.raises(storage_free._Stopped):
            with residual._private_scratch(tmp_path, "obo-residual-bundle-", control=control):
                pass
    else:
        with residual._private_scratch(tmp_path, "obo-residual-bundle-", control=control):
            pass
    assert removed == ([] if stage == "blocked" else [scratch])
    assert f"Temporary workspace cleanup {'not attempted' if stage == 'blocked' else stage}: {scratch}" in caplog.text


def test_a_pins_read_that_will_not_end_nor_die_never_holds_the_count(tmp_path, monkeypatch, git_custody_double):
    """A Git read past its 120 s whose kill the system refuses: the count goes on without that size after a few
    seconds more at most. The read is no longer the count's, yet not seen to exit: it stays in the exit census and
    under the server's Stop until it exits, and a later count's Cancel ends only that count's own read."""
    from ouroboros import config, process_containment, process_custody, storage_free
    from ouroboros.tools import shell_process

    class Stubborn:
        git_double, pid, args = True, 7_000_001, ["git", "rev-list"]
        returncode = None

        def __init__(self):
            self.waits, self.kills, self.alive = [], 0, True

        def poll(self):
            return None if self.alive else -9

        def kill(self):
            self.kills += 1
            raise PermissionError(1, "Operation not permitted")

        def communicate(self, timeout=None):
            self.waits.append(timeout)
            clock.now += timeout
            raise subprocess.TimeoutExpired("git", timeout)

    read = Stubborn()
    reads = [read]

    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_kw: reads[-1])
    monkeypatch.setattr(process_custody, "record_process", lambda *_a, **_kw: None)
    owner = _owner({})
    row = {"snapshot_id": "s", "baseline_ref": "refs/a", "git_dir": str(tmp_path)}
    clock = SimpleNamespace(now=0.0, monotonic=lambda: clock.now)
    with monkeypatch.context() as timed:
        timed.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 60)
        for module in (shell_process, process_containment):
            timed.setattr(module, "time", clock)
        assert owner._pins_size(tmp_path, row) is None
    assert read.waits == [60, 60, 5] and read.kills == 1 and owner._process is None and owner.live_children() == [read]
    reading, outcome = threading.Event(), []
    reads.append(_GitRead(reading=reading))  # a later count's own read

    def later():
        try:
            outcome.append(owner._pins_size(tmp_path, row))
        except storage_free._Stopped:
            outcome.append("stopped")

    owner._thread, owner._operation = threading.Thread(target=later), "later"
    owner._state = "measuring"
    owner._thread.start()
    try:
        assert reading.wait(10) and owner.live_children() == [reads[-1], read]
        assert owner.cancel("later") is True
    finally:
        reads[-1].kill()
        owner._thread.join(10)
    assert outcome == ["stopped"] and read.kills == 1, "the later Cancel ended its own read only"
    assert owner._process is None and owner.live_children() == [read]
    owner.stop()
    assert read.kills == 2, "the server's Stop still reaches it"
    read.alive = False  # it exits at last
    assert owner.live_children() == []


@pytest.mark.parametrize("tree_live", [True, False])
def test_pins_cancel_uses_the_drain_bound_even_after_the_git_leader_exits(tmp_path, monkeypatch, git_custody_double, tree_live):
    from ouroboros import config, process_containment, process_custody, storage_free
    from ouroboros.tools import shell_process

    owner, waits = _owner({}), []
    clock = SimpleNamespace(now=0.0, monotonic=lambda: clock.now)

    def advance(amount):
        clock.now += amount

    clock.sleep = advance
    for module in (shell_process, process_containment):
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 1)
    monkeypatch.setattr(process_custody, "record_process", lambda *_a, **_kw: None)

    class Pins(_GitRead):
        def communicate(self, timeout):
            waits.append(timeout)
            if len(waits) == 1:
                assert shell_process._active_subprocesses == {self}
                assert owner.cancel("pins")  # the root exits; the pipe may still belong to its tree
                advance(timeout)
            elif not tree_live:
                return "", ""
            else:
                advance(timeout)
            raise subprocess.TimeoutExpired(self.args, timeout)

    child = Pins()
    child.tree_live = tree_live
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_kw: child)
    owner._state, owner._operation, owner._thread = "measuring", "pins", threading.current_thread()
    with pytest.raises(storage_free._Stopped) as stopped:
        owner._pins_size(tmp_path, {"snapshot_id": "s", "baseline_ref": "refs/a", "git_dir": str(tmp_path)})
    assert stopped.value.unconfirmed is tree_live and child.poll() == -9
    assert waits == [1, 5] and clock.now <= 6, "Stop must not wait for the 120 s indexing deadline"
    assert (child in shell_process._active_subprocesses) is tree_live


def test_a_run_whose_moves_are_all_stuck_is_recorded_and_told(tmp_path, monkeypatch):
    """Every moved entry is already stuck when the run ends (the trash lane failed it at once): the run is still
    evidence, its event names the stuck ids, and the sentence for Main says so, never "nothing removed"."""
    from ouroboros.task_custody import custody_trash_scan

    root = tmp_path / "data"
    probes = _drives(root, [("gone", "direct", "completed", OLD)])
    monkeypatch.setattr("ouroboros.server_maintenance.DATA_DIR", root)
    monkeypatch.setattr(FreeSpace, "_survived_trash", staticmethod(lambda trash_root: dict(custody_trash_scan(trash_root)[0])))
    _fake_sizer(monkeypatch)
    owner = _owner(probes)
    _preview(owner, root, tmp_path)
    run = _run(owner, root, tmp_path)["run"]
    assert (run["removed"], run["deleting"], run["stuck"]) == (0, 0, 1)
    rows = [json.loads(line) for line in (root / "logs" / "events.jsonl").read_text().splitlines()]
    report, = [row["report"] for row in rows if row["type"] == "storage_free"]
    assert (report["stuck_ids"], report["removed_ids"], report["deleting_ids"]) == (["direct:gone"], [], [])
    sentence = request_sentence({"actor": "mind:task-1", "outcome": report})
    assert "moved 1 aside but deletion stalled" in sentence and "nothing removed" not in sentence


def test_an_uncounted_run_that_removed_nothing_names_no_size_never_zero(tmp_path, monkeypatch):
    """Remove never waits for Count: a run of an uncounted list that removed nothing leaves its sums unknown, never a
    measured 0 GB; once the list is counted, the same empty sum is a real zero."""
    root = tmp_path / "data"
    probes = _drives(root, [("busy", "direct", "completed", OLD)])
    _fake_sizer(monkeypatch)
    owner = _owner(probes)
    for measure, expected in ((False, (None, None, False)), (True, (0, 0, True))):
        probes["busy"] = False
        _preview(owner, root, tmp_path, measure=measure)
        probes["busy"] = True  # in use again between the list and the run: kept, nothing removed
        run = _run(owner, root, tmp_path)["run"]
        assert (run["removed"], run["deleting"], run["kept"][0]["reason"]) == (0, 0, "in_use")
        assert (run["removed_bytes"], run["deleting_bytes"], run["bytes_complete"]) == expected
