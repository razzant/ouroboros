"""Every server retirer releases what it may and reports what it keeps, in one shape (O5 / O10).

The retirers of disposable planes (``docs/PERSISTENCE.md`` ``[disposable: ...]`` rows, named by
``tests/test_persistence_lifetimes.py::SERVER_RETIRERS``) are each witnessed here in both directions: one
fixture it can release goes (``released``), one it must keep stays and is reported as a typed hold
(``holds: [{class, count, example, since}]``, the engine's ``GcHold`` shape, through
``maintenance_jobs.record_pass`` as its job row); a second identical report writes nothing. A retirer without
a witness here fails the registry test: a remover that is named but never fires is what #2710 looked like.
Isolated roots only; the supervisor's probe is a stub that proves one task absent and one live.
"""
from __future__ import annotations

import copy
import json
import os
import pathlib
from typing import Callable, Dict, List

import pytest

from ouroboros import drive_pass, maintenance_jobs, server_maintenance, store_import
from ouroboros import subagent_worktrees as trees
from ouroboros.maintenance_jobs import record_pass
from tests._store_shared import seed_result
from tests.test_claudexor_runtime_retention import cx  # noqa: F401 -- the engine runtime fixture
from tests.test_session_service_directories import _synthetic_temp_parent  # noqa: F401 -- isolate session scratch parent

WITNESSES: Dict[str, str] = {}  # retirer (dotted) -> the test here that releases one fixture and holds another
OLD = "2026-10-01T00:00:00+00:00"


def witness(dotted: str) -> Callable:
    def bind(test: Callable) -> Callable:
        WITNESSES[dotted] = test.__name__
        return test
    return bind


def _probe(live_task: str):
    return lambda task_id: task_id == live_task


# ---- drive settlement: the custody pass's own hold building (server_maintenance) ----------------------------

@witness("ouroboros.task_custody.settle_child_drive")
def test_drive_settlement_releases_a_settled_drive_and_holds_a_live_one(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    store_import.ensure_current_store(data)
    monkeypatch.setattr(server_maintenance, "DATA_DIR", data)
    monkeypatch.setenv("OUROBOROS_GC_RETENTION_DAYS", "1")
    monkeypatch.setattr("supervisor.queue.task_settlement_liveness", _probe("live"))
    for task in ("done", "live"):
        drive = data / "task_drives" / task
        drive.mkdir(parents=True)
        (drive / "scratch.bin").write_bytes(b"s" * 64)
        seed_result(data, task, {"status": "completed", "ts": OLD, "child_drive_root": str(drive)})

    drive_pass.run_pass(data)
    row = maintenance_jobs.job(data, "drive_settlement")
    assert row["released"] == 1 and not (data / "task_drives" / "done").exists() and (data / "task_drives" / "live").is_dir()
    assert [(hold["class"], hold["count"], hold["example"]) for hold in row["holds"]] == [("task_live", 1, "live")]
    assert row["holds"][0]["since"] == row["pass_at"]

    drive_pass.run_pass(data)
    again = maintenance_jobs.job(data, "drive_settlement")
    assert (again["holds"], again["pass_at"], again["released"]) == (row["holds"], row["pass_at"], 1), \
        "a second pass with the same hold set and nothing released writes no pass"


def test_drive_settlement_does_not_count_a_durable_verdict_twice(tmp_path, monkeypatch):
    """A skipped row already written to the durable verdict map is one hold; a fresh skipped
    row remains one hold, proving the duplicate guard is selective."""
    from ouroboros import headless

    data = tmp_path / "data"
    data.mkdir()
    store_import.ensure_current_store(data)
    monkeypatch.setattr(server_maintenance, "DATA_DIR", data)
    monkeypatch.setattr(drive_pass, "settlement_verdicts",
                        lambda _root: {"held": {"reason": "task_live"}})
    empty = {"pruned": [], "errors": [], "cursor": "", "arrivals": []}
    def headless_report(*args, **kwargs):
        kwargs["rested"]()
        return {**empty, "skipped": [{"task_id": "held", "reason": "task_live"}]}

    def direct_report(*args, **kwargs):
        kwargs["rested"]()
        return {**empty, "skipped": [{"task_id": "fresh", "reason": "store_busy"}]}

    monkeypatch.setattr(headless, "prune_headless_task_drives", headless_report)
    monkeypatch.setattr(headless, "prune_task_drives", direct_report)
    drive_pass.run_pass(data)
    holds = {row["class"]: row["count"] for row in maintenance_jobs.job(data, "drive_settlement")["holds"]}
    assert holds == {"store_busy": 1, "task_live": 1}


def test_drive_settlement_holds_a_busy_read_for_the_next_pass_and_an_unreadable_row_as_unreadable(tmp_path, monkeypatch):
    """A busy store is contention, no fact about the row: the drive is held as ``store_busy`` and that pass
    leaves the layout no rest, so the next pass reads it again and settles it; a row the store cannot serve
    holds its drive as ``task_result_unreadable``."""
    from ouroboros import drive_pruning
    from ouroboros.store import StoreBusy, StoreError

    data = tmp_path / "data"
    data.mkdir()
    store_import.ensure_current_store(data)
    monkeypatch.setattr(server_maintenance, "DATA_DIR", data)
    monkeypatch.setenv("OUROBOROS_GC_RETENTION_DAYS", "1")
    monkeypatch.setattr("supervisor.queue.task_settlement_liveness", _probe("none"))
    for task in ("busy", "torn"):
        drive = data / "task_drives" / task
        drive.mkdir(parents=True)
        seed_result(data, task, {"status": "completed", "ts": OLD, "child_drive_root": str(drive)})
    real, busy = drive_pruning.load_task_result, {"busy"}

    def strict_read(root, task_id, *args, **kwargs):  # the pass's strict row read, which decides eligibility
        if kwargs.get("strict") and task_id in busy:
            raise StoreBusy("contended", reason="lock_timeout")
        if kwargs.get("strict") and task_id == "torn":
            raise StoreError("simulated unreadable row: torn")
        return real(root, task_id, *args, **kwargs)

    monkeypatch.setattr(drive_pruning, "load_task_result", strict_read)
    drive_pass.run_pass(data)
    row = maintenance_jobs.job(data, "drive_settlement")
    assert [(hold["class"], hold["example"]) for hold in row["holds"]] == [("store_busy", "busy"), ("task_result_unreadable", "torn")]
    assert (data / "task_drives" / "busy").is_dir()
    assert row["rest"]["direct"] == {"waiting": ["busy", "torn"]}, "retry both drives without a resting basis"
    busy.clear()  # the contention passed
    drive_pass.run_pass(data)
    row = maintenance_jobs.job(data, "drive_settlement")
    assert not (data / "task_drives" / "busy").exists() and row["released"] == 1
    assert [(hold["class"], hold["example"]) for hold in row["holds"]] == [("task_result_unreadable", "torn")]


def test_drive_settlement_reads_its_cursor_and_untried_adoptions_back_and_an_unchanged_pass_writes_nothing(tmp_path, monkeypatch):
    """The walk's cursor and the drives a pass left with their adoption untried are the ``drive_settlement`` row, and a
    pass reads nothing else of the one before it (a restart loses neither): it begins with the first carried drive,
    then walks on from the cursor. A pass that moves neither and holds what the row holds writes no row and no event."""
    from ouroboros import drive_pruning, headless, task_custody

    data = tmp_path / "data"
    data.mkdir()
    store_import.ensure_current_store(data)
    monkeypatch.setattr(server_maintenance, "DATA_DIR", data)
    monkeypatch.setenv("OUROBOROS_GC_RETENTION_DAYS", "1")
    monkeypatch.setattr("supervisor.queue.task_settlement_liveness", _probe("none"))
    monkeypatch.setattr(drive_pruning, "_ADOPT_PER_PASS_LIMIT", 1)  # a pass begins one adoption
    begun = []

    def busy_publisher(_root, _drive, task_id, **_kwargs):
        begun.append(task_id)
        raise task_custody.CustodyBusy("another publisher holds the custody lock")

    monkeypatch.setattr(headless, "adopt_child_drive", busy_publisher)
    for task in ("a", "b", "c"):  # finished, the answer still in the drive alone: each needs adoption
        drive = data / "task_drives" / task
        drive.mkdir(parents=True)
        seed_result(data, task, {"status": "completed", "ts": OLD, "result": ""})
        seed_result(drive, task, {"status": "completed", "result": f"answer of {task}", "artifacts": []})

    def kept():
        row = maintenance_jobs.job(data, "drive_settlement")
        return row["cursor"]["direct"], row["rest"]["direct"]

    drive_pass.run_pass(data)
    assert begun == ["a"] and kept() == ("c", {"untried_adoptions": ["b", "c"]})
    drive_pass.run_pass(data)
    assert begun == ["a", "b"], "the pass begins with the drive the row carried first"
    assert kept() == ("a", {"untried_adoptions": ["c", "a"]}), "c waits first; the walk went on from c and met a"
    monkeypatch.setattr(drive_pruning, "_ADOPT_PER_PASS_LIMIT", 0)  # no adoption can begin: the list comes to stand
    for _pass in range(2):  # c finds the allowance spent, a waits behind it, the walk meets b; then the same hold again
        drive_pass.run_pass(data)
    assert kept() == ("b", {"untried_adoptions": ["c", "a", "b"]})
    events = data / "logs" / "events.jsonl"
    row, logged = maintenance_jobs.job(data, "drive_settlement"), events.read_bytes()
    drive_pass.run_pass(data)
    assert maintenance_jobs.job(data, "drive_settlement") == row and events.read_bytes() == logged, "an unchanged pass wrote"
    assert begun == ["a", "b"] and all((data / "task_drives" / task).is_dir() for task in ("a", "b", "c"))


# The pass's event names what each layout released and kept; its young drives (the retention rule, not a hold)
# are one count per layout, so the row does not grow with them (#3237).
YOUNG = "younger_than_retention"
CLOCK = "2026-11-14T12:00:00.000001+00:00"


def _root(tmp_path: pathlib.Path, name: str) -> pathlib.Path:
    root = tmp_path / name
    root.mkdir()
    store_import.ensure_current_store(root)
    return root


def _layout(name: str, young: int, **fields) -> Dict:
    """A layout's report shaped as ``drive_pruning._prune_drives`` returns it: ``young`` young drives interleaved with
    the drives the event keeps naming (a live one, a retained verdict with its reason, one not terminal)."""
    not_terminal = "parent_not_terminal" if name == "headless" else "task_not_terminal"
    named = [{"task_id": f"{name}-held", "reason": "task_live"},
             {"task_id": f"{name}-rested", "reason": "custody_unchanged", "retained": "child_result_unadopted"},
             {"task_id": f"{name}-running", "reason": not_terminal, "status": "running"}]
    rows, third = [{"task_id": f"{name}-young-{index}", "reason": YOUNG} for index in range(young)], young // 3
    return {"retention_days": 7, "scanned": 1500, "pruned": [], "errors": [], "deferred": [f"{name}-later"],
            "skipped": [*rows[:third], named[0], *rows[third:2 * third], named[1], *rows[2 * third:], named[2]],
            "cursor": f"{name}-cursor", "rested": False, "arrivals": [f"{name}-new"],
            "custody_pending": [{"task_id": f"{name}-rested", "reason": "child_result_unadopted"}], **fields}


def _drive_pass(root: pathlib.Path, monkeypatch, headless_report: Dict, direct_report: Dict) -> List[bytes]:
    """One real ``drive_pass.run_pass`` (holds, job row, ``record_pass``, events.jsonl) over two stubbed
    layout reports at a fixed clock; the drive settlement event lines written so far, raw."""
    from ouroboros import headless

    def walking(report: Dict) -> Callable:
        def prune(*_args, **kwargs):
            kwargs["rested"]()  # a pass that walks decodes the retained verdicts
            return report
        return prune

    monkeypatch.setattr(maintenance_jobs, "utc_now_iso", lambda *_a, **_k: CLOCK)
    monkeypatch.setattr(drive_pass, "settlement_verdicts", lambda _root: {
        "headless-rested": {"reason": "child_result_unadopted"}, "direct-rested": {"reason": "child_result_unadopted"}})
    monkeypatch.setattr(headless, "prune_headless_task_drives", walking(headless_report))
    monkeypatch.setattr(headless, "prune_task_drives", walking(direct_report))
    drive_pass.run_pass(root)
    path = root / "logs" / "events.jsonl"
    lines = path.read_bytes().splitlines() if path.exists() else []
    return [line for line in lines if json.loads(line)["type"] == "headless_task_drive_prune"]


def test_drive_settlement_event_counts_its_young_drives_and_keeps_every_other_fact(tmp_path, monkeypatch):
    """Each layout in the event keeps every field as its prune returned it and every kept drive named, in order (a
    retained verdict with its ``retained``), and names no young drive; the prune's own reports stay as they
    were, so the holds and the job row are judged from the whole of them."""
    root = _root(tmp_path, "data")
    headless_report = _layout("headless", 7)
    direct_report = _layout("direct", 2, pruned=[{"task_id": "direct-gone", "path": "/drives/direct-gone"}],
                            errors=[{"task_id": "direct-torn", "error": "OSError: torn"}])
    before = copy.deepcopy([headless_report, direct_report])
    [line] = _drive_pass(root, monkeypatch, headless_report, direct_report)
    assert [headless_report, direct_report] == before, "the prune's own reports are not changed"
    event, row = json.loads(line), maintenance_jobs.job(root, "drive_settlement")
    for name, original, young in (("headless", headless_report, 7), ("direct", direct_report, 2)):
        logged = event["report"][name]
        assert list(logged) == [*original, "younger_than_retention_count"] and logged["younger_than_retention_count"] == young
        assert logged["skipped"] == [item for item in original["skipped"] if item["reason"] != YOUNG]
        assert {key: value for key, value in logged.items() if key not in ("skipped", "younger_than_retention_count")} == \
            {key: value for key, value in original.items() if key != "skipped"}
    assert b'"reason": "younger_than_retention"' not in line and b"-young-" not in line
    assert (event["released"], event["holds"], event["errors"]) == (row["released"], row["holds"], row["errors"])
    assert [(hold["class"], hold["count"]) for hold in row["holds"]] == [
        ("child_result_unadopted", 2), ("parent_not_terminal", 1), ("task_live", 2), ("task_not_terminal", 1)]
    assert row["released"] == 1 and row["errors"] == ["direct-torn: OSError: torn"]


def test_drive_settlement_event_does_not_grow_with_its_young_drives(tmp_path, monkeypatch):
    """Passes alike but for 0, 1, 100 or 1000 young drives per layout write rows that differ only in the count's
    digits (each young drive used to add its own entry); a report without a ``skipped`` list gets none."""
    lines = {young: _drive_pass(_root(tmp_path, f"young-{young}"), monkeypatch, _layout("headless", young),
                                _layout("direct", young))[-1] for young in (0, 1, 100, 1000)}

    def counts(event: Dict) -> List[int]:  # each layout's count, taken out of the row
        return [event["report"][name].pop("younger_than_retention_count") for name in ("headless", "direct")]

    none = json.loads(lines[0])
    assert counts(none) == [0, 0]
    for young, line in lines.items():
        event = json.loads(line)
        assert counts(event) == [young, young] and event == none, "the rows differ only in the count"
        assert len(line) - len(lines[0]) == 2 * (len(str(young)) - 1), "and only by its digits"
    bare = {"pruned": [], "errors": [], "cursor": "", "arrivals": []}
    [line] = _drive_pass(_root(tmp_path, "bare"), monkeypatch, bare, _layout("direct", 0))
    assert json.loads(line)["report"]["headless"] == {**bare, "younger_than_retention_count": 0}


def test_drive_settlement_event_is_written_when_it_was_before(tmp_path, monkeypatch):
    """Counting young drives leaves the rest law as it was: a pass whose only change is how many drives are young
    writes nothing; a new hold or an error writes the event."""
    root = _root(tmp_path, "data")
    assert len(_drive_pass(root, monkeypatch, _layout("headless", 100), _layout("direct", 3))) == 1, "the first pass"
    assert len(_drive_pass(root, monkeypatch, _layout("headless", 1000), _layout("direct", 0))) == 1, "only young drives moved"
    busy = _layout("headless", 1000)
    busy["skipped"].append({"task_id": "headless-busy", "reason": "store_busy"})
    assert len(_drive_pass(root, monkeypatch, busy, _layout("direct", 0))) == 2, "a new hold"
    torn = _layout("direct", 0, errors=[{"task_id": "direct-torn", "error": "OSError: torn"}])
    assert len(_drive_pass(root, monkeypatch, busy, torn)) == 3, "an error"
    assert len(_drive_pass(root, monkeypatch, busy, _layout("direct", 0))) == 3, "nothing new"


# ---- private copies ---------------------------------------------------------------------------------------------

@witness("ouroboros.subagent_worktrees.prune_orphans")
def test_copy_retirement_releases_a_finished_copy_and_holds_a_live_one(tmp_path, monkeypatch):
    from tests.test_store import document
    from tests.test_storage_free import _init_repo

    root, repo, wtroot = tmp_path / "data", tmp_path / "repo", tmp_path / "wtroot"
    _init_repo(repo)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(wtroot))
    root.mkdir()
    store_import.ensure_current_store(root)
    paths = {}
    for task in ("done", "live", "nested", "stuck"):
        paths[task] = trees.provision_worktree(repo_dir=repo, task_id=task, worktree_root=wtroot, data_dir=root).path
        seed_result(root, task, document(task, "completed"))
    _init_repo(pathlib.Path(paths["nested"]) / "vendored")  # work no capture can take
    remove = trees._force_rmtree
    monkeypatch.setattr(trees, "_force_rmtree", lambda path: None if str(path) == paths["stuck"] else remove(path))

    def swept():
        reasons: Dict[str, str] = {}
        report = trees.prune_orphans(worktree_root=wtroot, data_dir=root, retention_days=0, live=_probe("live"), reasons=reasons)
        holds = maintenance_jobs.Holds()
        for path, reason in sorted(reasons.items()):
            holds.note(reason, path)
        return report["removed"], holds

    released, holds = swept()
    assert released == 1 and not pathlib.Path(paths["done"]).exists() and pathlib.Path(paths["live"]).is_dir()
    # The copies' proof is one predicate (terminal row, negative probe, no lineage process): its hold is that predicate's name.
    # A copy kept for its work is named too, and a removal that failed stays named while this process does not try again.
    named = [("capture_unproven", 1, str(paths["nested"])), ("not_proven_over", 1, str(paths["live"])), ("other", 1, str(paths["stuck"]))]
    assert [(row["class"], row["count"], row["example"]) for row in holds.rows()] == named
    first = record_pass(root, "copy_retirement", maintenance_jobs.pass_report(released, holds))
    assert first["released"] == 1 and [row["class"] for row in first["holds"]] == [row[0] for row in named]
    released, holds = swept()
    assert (released, [(row["class"], row["count"], row["example"]) for row in holds.rows()]) == (0, named)
    assert record_pass(root, "copy_retirement", maintenance_jobs.pass_report(0, holds)) is None


def _own_generation_only(monkeypatch) -> None:
    """Only a pass's own token closes it here (another test's stop of the process does not)."""
    monkeypatch.setattr(server_maintenance, "_stop_requested", lambda stop_event=None: stop_event is not None and stop_event.is_set())


def _events(root: pathlib.Path, kind: str) -> List[Dict]:
    path = root / "logs" / "events.jsonl"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()] if path.exists() else []
    return [row for row in rows if row["type"] == kind]


def test_a_stopped_copy_retirement_pass_keeps_its_rows_holds_and_records_only_what_it_released(tmp_path, monkeypatch):
    """A generation closed mid-walk ends the pass between copies. What it did not reach is still held: the job row keeps
    its holds and their ``since``; a release made before the stop is recorded; a pass stopped before it released
    anything writes nothing, no row and no event after its generation closed. A pass that is not stopped records as
    before."""
    import threading

    from tests.test_store import document
    from tests.test_storage_free import _init_repo

    root, repo, wtroot = tmp_path / "data", tmp_path / "repo", tmp_path / "wtroot"
    _init_repo(repo)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(wtroot))
    root.mkdir()
    store_import.ensure_current_store(root)
    monkeypatch.setattr(server_maintenance, "DATA_DIR", root)
    monkeypatch.setattr("supervisor.queue.task_settlement_liveness", lambda task_id: task_id.startswith("z-live"))
    _own_generation_only(monkeypatch)

    def copy(task: str) -> pathlib.Path:
        path = trees.provision_worktree(repo_dir=repo, task_id=task, worktree_root=wtroot, data_dir=root).path
        seed_result(root, task, document(task, "completed"))
        trees._update_record(path, lambda row: {**row, "created_at": 1.0}, root, op="test")  # past any retention term
        return pathlib.Path(path)

    def row() -> Dict:
        return maintenance_jobs.job(root, "copy_retirement")

    live = [copy("z-live-1"), copy("z-live-2")]
    server_maintenance._prune_worktrees(threading.Event())
    whole = row()
    assert (whole["released"], whole["held"], [(hold["class"], hold["count"]) for hold in whole["holds"]]) == (
        0, 2, [("not_proven_over", 2)]) and len(_events(root, "subagent_worktree_prune")) == 1

    closed = threading.Event()
    closed.set()
    server_maintenance._prune_worktrees(closed)
    assert row() == whole and len(_events(root, "subagent_worktree_prune")) == 1, "stopped before its first copy: nothing written"

    class ClosesAfterOneCopy:
        asked = 0

        def is_set(self) -> bool:
            self.asked += 1
            return self.asked > 1

    server_maintenance._prune_worktrees(ClosesAfterOneCopy())
    assert row() == whole and len(_events(root, "subagent_worktree_prune")) == 1, "one of two held copies judged: both still held"

    first, second = copy("a-done-1"), copy("a-done-2")
    closing, remove = threading.Event(), trees._force_rmtree
    monkeypatch.setattr(trees, "_force_rmtree", lambda path: (remove(path), closing.set())[0])
    server_maintenance._prune_worktrees(closing)
    assert closing.is_set() and not first.exists() and second.is_dir() and all(path.is_dir() for path in live)
    stopped = row()
    assert stopped["released"] == 1 and len(_events(root, "subagent_worktree_prune")) == 2, "the release before the stop is recorded"
    assert (stopped["held"], stopped["holds"]) == (2, whole["holds"]), "the copies it did not reach are still held, since when they were"

    monkeypatch.setattr(trees, "_force_rmtree", remove)
    server_maintenance._prune_worktrees(threading.Event())
    assert not second.exists() and (row()["released"], row()["held"], row()["holds"]) == (1, 2, whole["holds"])


# ---- the ready copies new ones are cloned from (macOS) ------------------------------------------------------------

@pytest.fixture
def ready_copies(tmp_path, monkeypatch):
    """Two ready copies as the pass meets them: a copy of ``used``'s repository stands, none of ``left``'s does."""
    from ouroboros.ready_copy import READY
    from ouroboros.unindexed import COPIES

    root, copies = _root(tmp_path, "data"), tmp_path.resolve() / "wtroot" / COPIES
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))  # its own registry of copies: another test's record is no hold here
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(copies.parent))
    monkeypatch.setattr(server_maintenance, "DATA_DIR", root)
    monkeypatch.setattr("supervisor.queue.task_settlement_liveness", _probe("none"))
    _own_generation_only(monkeypatch)
    for name in ("left", "used"):
        common = tmp_path / name / ".git"
        (common / "worktrees" / "copy").mkdir(parents=True)
        (common / "worktrees" / "copy" / "gitdir").write_text(f"{copies / name / '.git'}\n", encoding="utf-8")
        (copies / READY / name / "whole" / "files").mkdir(parents=True)
        (copies / READY / name / "lock").touch()
        (copies / READY / name / "current").write_text(
            json.dumps({"folder": "whole", "tree": "t", "common": str(common)}), encoding="utf-8")
    (copies / "used").mkdir()
    (copies / "used" / ".git").touch()
    return root, copies / READY


posix = pytest.mark.skipif(os.name != "posix", reason="Windows lets nobody rename a folder that holds an open lock")


@posix
@witness("ouroboros.ready_copy.retire_ready_copies")
def test_the_copy_pass_releases_a_ready_copy_nobody_needs_and_holds_one_its_copies_stand_beside(ready_copies):
    import threading

    root, homes = ready_copies
    server_maintenance._prune_worktrees(threading.Event())
    row = maintenance_jobs.job(root, "copy_retirement")
    assert [entry.name for entry in homes.iterdir()] == ["used"] and row["released"] == 1
    assert [(hold["class"], hold["count"], hold["example"]) for hold in row["holds"]] == [
        ("copy_source_in_use", 1, str(homes / "used"))]
    assert [event["released"] for event in _events(root, "subagent_worktree_prune")] == [1]
    server_maintenance._prune_worktrees(threading.Event())
    assert maintenance_jobs.job(root, "copy_retirement") == row and len(_events(root, "subagent_worktree_prune")) == 1


@posix
def test_a_copy_pass_stopped_among_the_ready_copies_records_what_went_and_keeps_its_rows_holds(ready_copies):
    root, homes = ready_copies
    before = record_pass(root, "copy_retirement", maintenance_jobs.pass_report(0, [{"class": "task_live", "count": 3, "example": "x"}]))

    class ClosesAfterOne:
        asked = 0

        def is_set(self) -> bool:
            self.asked += 1
            return self.asked > 2  # before a ready copy is looked at, and before its folder goes
    server_maintenance._prune_worktrees(ClosesAfterOne())
    row = maintenance_jobs.job(root, "copy_retirement")
    assert [entry.name for entry in homes.iterdir()] == ["used"]
    assert (row["released"], row["holds"]) == (1, before["holds"]), "what the pass did not reach is still held"


# The data folder the whole battery shares, as tests/conftest.py set it before any test ran (#6924): a record one
# test leaves there reaches the tests of the same worker that do not point ``OUROBOROS_DATA_DIR`` elsewhere.
_SHARED_DATA_DIR = pathlib.Path(os.environ["OUROBOROS_DATA_DIR"]) if os.environ.get("OUROBOROS_DATA_DIR") else None


@pytest.mark.skipif(_SHARED_DATA_DIR is None, reason="a live-data run has no data folder of its own to share")
def test_a_copy_record_another_test_left_in_the_shared_data_folder_is_no_hold_for_the_ready_copies_pass(
        tmp_path, ready_copies):
    """#6924 — ``_prune_worktrees`` calls ``prune_orphans`` without a data dir: it reads copy records from
    ``OUROBOROS_DATA_DIR``, the folder the whole battery shares unless a test points the variable elsewhere. A record
    an earlier test left there became one more hold in the first ready-copy test and used up a turn of the second's
    stop. The ``ready_copies`` fixture points the variable at its own root; this test leaves the record the issue's
    reproduction leaves — in the folder the battery shares — and proves the pass's own walk never reads it."""
    from tests.test_storage_free import _init_repo

    root, _ = ready_copies
    assert pathlib.Path(os.environ["OUROBOROS_DATA_DIR"]) == root, "the fixture points the registry at its own root"
    records = trees._records_dir(_SHARED_DATA_DIR)
    standing = {file.name for file in records.glob("*.json")}
    repo, stray_root = tmp_path / "repo", tmp_path.resolve() / "left-behind"
    _init_repo(repo)
    stray = trees.provision_worktree(repo_dir=repo, task_id="left-behind",
                                     worktree_root=stray_root, data_dir=_SHARED_DATA_DIR)
    stray_folder = pathlib.Path(stray.path)
    try:
        assert "left-behind" in [row.get("task_id") for row in trees.list_worktrees(_SHARED_DATA_DIR)], \
            "the record stands in the shared registry, where this test's own root never looks for it"
        reasons: Dict[str, str] = {}
        report = trees.prune_orphans(live=_probe("none"), reasons=reasons, stop=lambda: False)
        assert (report["removed"], report["kept"], reasons) == (0, 0, {}), \
            "the walk reads the test's own registry: the stray record is no hold and takes no turn of its stop"
        assert stray_folder.is_dir(), "the stray copy itself stays where it stands"
    finally:
        for file in records.glob("*.json"):
            if file.name not in standing:
                file.unlink(missing_ok=True)
        trees._force_rmtree(stray_folder)  # best-effort: the record above is what the battery shares


# ---- review checkouts --------------------------------------------------------------------------------------------

@witness("ouroboros.review_checking_prune.prune_review_checkouts")
def test_review_checkout_prune_releases_a_settled_seat_and_holds_an_open_run(tmp_path, monkeypatch):
    from ouroboros import review_checking_prune as rp
    from ouroboros.startup_migrations import prepare_startup_state
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.review_subject import ReviewSubjectSpec, checkout_token, isolated_checkout
    from tests.test_review_checking_prune import _custody
    from tests.test_review_checkout_retirement import _repo
    from tests.test_review_checkout_lifecycle import _frozen, _seat
    from types import SimpleNamespace

    root, source = _frozen(tmp_path)
    done, running = _seat(root, source, "op-done"), _seat(root, source, "op-running")
    store_import.ensure_current_store(root)
    _custody(monkeypatch, running=[running], settled=[done])

    prepare_startup_state(root)
    repo, system = _repo(tmp_path / "checkout-subject"), _repo(tmp_path / "checkout-system")
    ctx = SimpleNamespace(repo_dir=str(system), drive_root=str(root), task_id="", task_metadata=None)
    spec = ReviewSubjectSpec(root_kind="active_workspace", root=str(repo), kind="base..head", base="HEAD~1",
                             head="HEAD", governance_root=str(system), surface="change")

    def retained(task_id):
        retry_key = f"review:{task_id}"
        ctx.task_id = task_id
        with isolated_checkout(ctx, spec, retain=lambda: {"seats": ["late seat"]},
                               token=lambda _identity: checkout_token(retry_key, task_id=task_id)) as frozen:
            entry = pathlib.Path(frozen.checkout).parent
        write_task_result(root, task_id, "completed", result="done")
        return entry

    checkout_done = retained("checkout-done")
    checkout_running = retained("checkout-running")
    live_checkouts = {"checkout-running"}
    report = rp.prune_review_checkouts(root, live_checkouts)
    assert report["released"] == 1 and not done.exists() and running.is_dir()
    assert report["checkouts_removed"] == 1 and not checkout_done.exists() and checkout_running.is_dir()
    assert [(hold["class"], hold["count"]) for hold in report["holds"]] == [("run_open", 1), ("task_live", 1)]
    first = record_pass(root, "review_checkout_prune", report, event="review_checkout_prune")
    assert first["released"] == 1 and first["holds"][0]["class"] == "run_open" and first["holds"][1]["class"] == "task_live"
    second = rp.prune_review_checkouts(root, live_checkouts)
    assert record_pass(root, "review_checkout_prune", second, event="review_checkout_prune") is None, \
        "nothing released, the same hold: silent"
    assert "partial" not in second, "every checkout was judged"
    from ouroboros import review_checking as rc
    with rc._seat_locked(running.parent):  # a worker holds a seat: its pass judges no checkout
        busy = rp.prune_review_checkouts(root, live_checkouts)
    assert busy["partial"] is True and checkout_running.is_dir()
    assert record_pass(root, "review_checkout_prune", busy, event="review_checkout_prune") is None
    assert maintenance_jobs.job(root, "review_checkout_prune")["holds"] == first["holds"], \
        "the checkouts' holds stand while a pass could not judge them"


# ---- session scratch ----------------------------------------------------------------------------------------------

@witness("ouroboros.workspace_preflight.release_finished_scratch")
def test_session_scratch_release_releases_a_finished_tasks_scratch_and_holds_a_live_tasks(tmp_path):
    from ouroboros.workspace_preflight import release_finished_scratch
    from tests.test_session_scratch_release import _started

    data, finished = _started(tmp_path, task_id="task-done")
    _, live = _started(tmp_path, task_id="task-live", key="snap-2")
    store_import.ensure_current_store(data)
    report = release_finished_scratch(data, _probe("task-live"))
    assert len(report["released"]) == 1 and [hold["class"] for hold in report["holds"]] and report["errors"] == []
    assert report["holds"][0]["count"] == 1 and "task-live" in report["holds"][0]["example"]
    first = record_pass(data, "session_scratch_release", report, event="session_scratch_release")
    assert first["released"] == 1 and len(first["holds"]) == 1
    second = release_finished_scratch(data, _probe("task-live"))
    assert second["released"] == [] and second["holds"] == report["holds"]
    assert record_pass(data, "session_scratch_release", second, event="session_scratch_release") is None


def test_a_stopped_scratch_release_pass_keeps_its_rows_holds_and_records_only_what_it_released(tmp_path, monkeypatch):
    """The same law for the scratch release: stopped between tasks, its row keeps the holds it did not reach and their
    ``since``, records a release made before the stop, and writes nothing when it released nothing."""
    import threading

    from ouroboros import workspace_preflight
    from tests.test_session_scratch_release import _record, _started

    data, _ = _started(tmp_path, task_id="task-z-live")
    store_import.ensure_current_store(data)
    monkeypatch.setattr(server_maintenance, "DATA_DIR", data)
    monkeypatch.setattr("supervisor.queue.task_settlement_liveness", _probe("task-z-live"))
    _own_generation_only(monkeypatch)

    def row() -> Dict:
        return maintenance_jobs.job(data, "session_scratch_release")

    server_maintenance._release_finished_scratch(threading.Event())
    whole = row()
    assert (whole["released"], whole["held"], len(whole["holds"])) == (0, 1, 1) and len(_events(data, "session_scratch_release")) == 1

    closed = threading.Event()
    closed.set()
    server_maintenance._release_finished_scratch(closed)
    assert row() == whole and len(_events(data, "session_scratch_release")) == 1, "stopped before its first task: nothing written"

    _started(tmp_path, task_id="task-a-done", key="snap-2")
    _started(tmp_path, task_id="task-b-done", key="snap-3")
    closing, retire = threading.Event(), workspace_preflight._retire_record
    monkeypatch.setattr(workspace_preflight, "_retire_record", lambda *args, **kwargs: (retire(*args, **kwargs), closing.set())[0])
    server_maintenance._release_finished_scratch(closing)
    assert closing.is_set() and not _record(data, "task-a-done", "snap-2").exists() and _record(data, "task-b-done", "snap-3").is_file()
    stopped = row()
    assert stopped["released"] == 1 and len(_events(data, "session_scratch_release")) == 2, "the release before the stop is recorded"
    assert (stopped["held"], stopped["holds"]) == (1, whole["holds"]), "the task it did not reach still holds its scratch, since when it did"

    monkeypatch.setattr(workspace_preflight, "_retire_record", retire)
    server_maintenance._release_finished_scratch(threading.Event())
    assert not _record(data, "task-b-done", "snap-3").exists() and (row()["released"], row()["held"], row()["holds"]) == (1, 1, whole["holds"])


# ---- engine program copies --------------------------------------------------------------------------------------

@witness("ouroboros.claudexor_runtime_retention.prune_unpinned_runtimes")
def test_engine_runtime_prune_releases_an_unpinned_archive_and_holds_a_tree_it_could_not_remove(cx, tmp_path, monkeypatch):  # noqa: F811
    from ouroboros import claudexor_runtime_retention as retention, force_remove

    root = cx
    store_import.ensure_current_store(tmp_path)
    monkeypatch.setattr(force_remove, "force_rmtree", lambda *_a, **_k: None)  # a tree the platform keeps open
    report = retention.prune_unpinned_runtimes()
    assert "claudexor-3.9.0.tar.gz" in report["removed"] and report["released"] == len(report["removed"]) >= 1
    assert [hold["class"] for hold in report["holds"]] == ["removal_failed"] and report["holds"][0]["count"] >= 1
    assert "survived its removal" in report["holds"][0]["example"] and report["errors"] == []
    assert not (root / "cache" / "claudexor-3.9.0.tar.gz").exists()
    first = record_pass(tmp_path, "engine_runtime_prune", report, event="engine_runtime_prune")
    assert first["released"] == report["released"] and first["holds"][0]["class"] == "removal_failed"
    assert record_pass(tmp_path, "engine_runtime_prune", {**report, "released": 0, "removed": []}, event="engine_runtime_prune") is None


# ---- passes that judged part of their plane, or threw ----------------------------------------------------

def test_drive_settlement_evidence_at_rest_reports_every_retained_verdict(tmp_path, monkeypatch):
    """Both layouts at rest decode no verdicts; a pass that is evidence all the same (the first to return after one that
    threw) reads them before it writes, so its holds are the retained drives' verdicts, never the part it looked at."""
    from ouroboros import headless

    data = tmp_path / "data"
    data.mkdir()
    store_import.ensure_current_store(data)
    monkeypatch.setattr(server_maintenance, "DATA_DIR", data)
    verdicts = {"a": {"reason": "child_result_unadopted"}, "b": {"reason": "child_result_unadopted"}}
    monkeypatch.setattr(drive_pass, "settlement_verdicts", lambda _root: dict(verdicts))
    rested = lambda *args, **kwargs: {"pruned": [], "errors": [], "skipped": [], "cursor": "", "arrivals": [], "rested": True}  # noqa: E731
    monkeypatch.setattr(headless, "prune_headless_task_drives", rested)
    monkeypatch.setattr(headless, "prune_task_drives", rested)
    maintenance_jobs.record_threw(data, "drive_settlement", OSError("the last pass"))
    drive_pass.run_pass(data)
    row = maintenance_jobs.job(data, "drive_settlement")
    assert [(hold["class"], hold["count"]) for hold in row["holds"]] == [("child_result_unadopted", 2)] and row["held"] == 2
    del verdicts["b"]  # one retained drive went: the next evidence reads the verdicts as they stand now
    maintenance_jobs.record_threw(data, "drive_settlement", OSError("the last pass"))
    drive_pass.run_pass(data)
    assert [(hold["class"], hold["count"]) for hold in maintenance_jobs.job(data, "drive_settlement")["holds"]] == [
        ("child_result_unadopted", 1)]


def test_a_retirer_pass_that_throws_leaves_a_fact_until_one_returns(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    store_import.ensure_current_store(data)
    monkeypatch.setattr(server_maintenance, "DATA_DIR", data)
    monkeypatch.setattr(trees, "prune_orphans", lambda **_kwargs: (_ for _ in ()).throw(OSError("store moved")))
    server_maintenance._prune_worktrees()
    row = maintenance_jobs.job(data, "copy_retirement")
    assert row["last_error"]["class"] == "OSError", "the throw is on the retirer's row, not only in a debug log"
    monkeypatch.setattr(trees, "prune_orphans", lambda **_kwargs: {"removed": [], "kept": []})
    server_maintenance._prune_worktrees()
    row = maintenance_jobs.job(data, "copy_retirement")
    assert "last_error" not in row and row["state"] == "done", "a pass that returns clears it"


def test_every_witness_names_a_test_of_this_module():
    for dotted, name in WITNESSES.items():
        assert name.startswith("test_") and callable(globals()[name]), dotted
    assert len(WITNESSES) == 6
