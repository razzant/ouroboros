"""The owner's explicit discard of a finished copy no capture holds: only by exact id with the loss accepted,
re-judged at the effect, and unreachable from the pool, the saved groups and every background pass."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from ouroboros import body_candidate as body
from ouroboros import owner_keep, owner_pause, storage, task_custody, test_environment as environment
from ouroboros import subagent_worktrees as sw
from ouroboros.gateway.storage import storage_routes
from ouroboros.headless import task_artifacts_dir
from ouroboros.task_results import load_task_result
from tests._shared import retire_synthetic_retention
from tests._store_shared import seed_result
from tests._workspace_git import git_repository
from tests.test_storage_free import _fake_sizer, _join, _owner, _preview, _run
from tests.test_storage_free_safety import _capture, _copy, _git, _prune, _released_ignored, copies  # noqa: F401 -- the plain copies fixture
from tests.test_session_service_directories import _synthetic_temp_parent  # noqa: F401 -- keep scratch below the isolated root
from tests.test_store import document

KEEP = {"basis": "test"}
REASON = "evidence a failed teardown kept"


def _held(env, task_id="finished", rel="work.bin"):
    """A finished copy whose task's own capture is recorded as failed, so no capture holds the file ``rel`` it made."""
    handle = _copy(env, task_id)
    path = Path(handle.path)
    _capture(env, handle, task_id)
    seed_result(env[0], task_id, {**document(task_id, "completed"), "artifact_status": "failed"})
    target = path / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"only here")
    return handle, path, target


def _ready(env, probes=None):
    owner = _owner({"finished": False, **(probes or {})})
    _preview(owner, env[0], env[0].parent)
    return owner


def _page(owner, env, view="manual"):
    return owner.items(env[0], owner.projection(env[0])["plan"], view, 0, 500, None)


def _discard(owner, env, ids=None, accept=True):
    """The owner's discard as the page sends it: the ids, the acceptance and the version the loss was read at."""
    view = owner.projection(env[0])
    ids = [row["id"] for row in _page(owner, env)["items"]] if ids is None else ids
    answer = owner.start(env[0], env[1], view["plan"], None, None, manual=ids, accept_loss=accept, version=view["version"])
    _join(owner)
    return answer


def _outcome(owner, env):
    [row] = _page(owner, env, "outcomes")["items"]
    return row["outcome"], row["reason"]


def _kept_for(owner, env, path, reason):
    assert _discard(owner, env) == {"started": True, "reason": ""}
    assert path.is_dir() and _outcome(owner, env) == ("kept", reason)
    assert owner.projection(env[0])["run"]["failed"] == 0


# ---- what is offered, and to whom --------------------------------------------------------------------


def test_an_unproven_copy_is_listed_with_its_exact_loss_and_counted_apart_from_the_pool(copies):  # noqa: F811
    _handle, path, _target = _held(copies)
    owner = _ready(copies)
    pool = owner.projection(copies[0])["pool"]
    assert pool["count"] == 0 and pool["manual"]["count"] == 1 and pool["manual"]["bytes"] > 0
    assert pool["excluded"] == [{"reason": "capture_unproven", "count": 1, "manual_count": 1}]
    [row] = _page(owner, copies)["items"]
    assert row["path"] == str(path) and row["reason"] == "capture_unproven"
    assert row["manual"] == {"not_proven_saved_count": 1, "not_proven_saved_bytes": 9, "not_proven_saved": [{"path": "work.bin", "bytes": 9}],
                             "omitted_count": 0, "keeps_commits": False}
    [excluded] = _page(owner, copies, "excluded")["items"]
    assert excluded["availability"] == row["availability"] == "manual_discard" and "manual" not in excluded


def test_availability_says_how_each_listed_object_can_go(copies):  # noqa: F811
    (copies[2] / "copies.noindex").mkdir(parents=True)
    (copies[2] / "dlg_lost-task_0123456789abcdef").mkdir()
    _copy(copies, "clean")
    _held(copies)
    held_kept = _copy(copies, "kept")
    (Path(held_kept.path) / "scratch.tmp").write_bytes(b"x")
    owner_keep.set_owner_keep(copies[0], "kept", keep=True, source=KEEP)
    live = _copy(copies, "live")
    (Path(live.path) / "scratch.tmp").write_bytes(b"x")
    owner = _ready(copies, {"live": True, "clean": False, "kept": False, "lost-task": False})
    assert {row["availability"] for row in _page(owner, copies, "pool")["items"]} == {"ordinary"}
    seen = {Path(row["path"]).name: row["availability"] for row in _page(owner, copies, "excluded")["items"]}
    assert seen == {"finished": "manual_discard", "live": "none", "kept": "none", "dlg_lost-task_0123456789abcdef": "saved_group"}
    assert owner.projection(copies[0])["pool"]["manual"]["count"] == 1
    assert {Path(row["path"]).name: row["reason"] for row in _page(owner, copies, "excluded")["items"]}["kept"] == "owner_keep"


@pytest.mark.skipif(os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
                    reason="a POSIX mode-000 file is unreadable only to a non-root user")
def test_the_loss_list_of_a_held_copy_names_its_whole_work_a_saved_file_result_included(copies):  # noqa: F811
    """The owner's loss list is the copy's own inventory: a path the task's file result already holds is listed too
    (an over-statement, never an under-statement)."""
    handle = _copy(copies)
    path = Path(handle.path)
    (path / "blob.bin").write_bytes(bytes(range(256)) * 8)
    _capture(copies, handle)
    (path / "scratch.txt").write_bytes(b"x")
    locked = path / "locked.bin"
    locked.write_bytes(b"xy")
    locked.chmod(0)  # a file the capture cannot read among the paths to capture holds the copy
    try:
        [row] = _page(_ready(copies), copies)["items"]
    finally:
        locked.chmod(0o600)
    assert row["reason"] == "capture_unproven"
    assert [entry["path"] for entry in row["manual"]["not_proven_saved"]] == ["blob.bin", "locked.bin", "scratch.txt"]


@pytest.mark.skipif(os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
                    reason="a POSIX mode-000 file is unreadable only to a non-root user")
def test_an_unreadable_regular_file_is_offered_by_name_and_goes_at_the_owners_discard(copies):  # noqa: F811
    handle = _copy(copies)
    path = Path(handle.path)
    locked = path / "unreadable.bin"
    locked.write_bytes(b"secret")
    locked.chmod(0)
    try:
        assert _prune(copies)["removed"] == 0 and locked.exists()
        owner = _ready(copies)
        assert owner.projection(copies[0])["pool"]["count"] == 0
        [row] = _page(owner, copies)["items"]
        assert row["path"] == str(path) and row["reason"] == "capture_unproven"
        assert row["manual"]["not_proven_saved"] == [{"path": "unreadable.bin", "bytes": len(b"secret")}]
        assert _discard(owner, copies) == {"started": True, "reason": ""}
        assert not path.exists()
    finally:
        if locked.exists():
            locked.chmod(0o600)


def test_only_the_largest_paths_are_named_and_the_count_stays_whole(copies):  # noqa: F811
    _handle, path, _target = _held(copies)
    for number in range(60):
        (path / f"s{number:02}.tmp").write_bytes(b"x" * (number + 1))
    [row] = _page(_ready(copies), copies)["items"]
    manual = row["manual"]
    assert manual["not_proven_saved_count"] == 61 and len(manual["not_proven_saved"]) == 50 and manual["omitted_count"] == 11
    assert manual["not_proven_saved"][0] == {"path": "s59.tmp", "bytes": 60}


def test_a_copy_with_no_capture_at_all_is_offered_and_all_its_work_is_named(copies):  # noqa: F811
    handle = _copy(copies)
    seed_result(copies[0], "finished", {**document("finished", "completed"), "artifact_status": "failed"})
    (Path(handle.path) / "work.txt").write_text("only here\n", encoding="utf-8")
    [row] = _page(_ready(copies), copies)["items"]
    assert [entry["path"] for entry in row["manual"]["not_proven_saved"]] == ["work.txt"]


def test_nothing_else_reaches_it(copies, monkeypatch):  # noqa: F811
    """Not the background, not the ordinary pool, not a whole group, and nothing unchecked by default."""
    _handle, path, target = _held(copies)
    assert _prune(copies)["removed"] == 0
    owner = _ready(copies)
    [row] = _page(owner, copies)["items"]
    assert owner.start(copies[0], copies[1], owner.projection(copies[0])["plan"], None, [row["id"]]) == {"started": False, "reason": "not_offered"}
    assert _run(owner, copies[0], copies[0].parent, groups=("working_copies", "lost_copies", "service_folders"))["run"]["removed"] == 0
    assert target.read_bytes() == b"only here" and path.is_dir()


def _producer_retained(tmp_path, marker_words):
    """A finished task's session scratch whose producer marked a tree inside it: its record ends as a
    ``producer_retained`` handoff in the custody trash. Returns the data root and the scratch."""
    from tests.test_session_scratch_release import _started
    from ouroboros.workspace_preflight import release_finished_scratch

    data, scratch = _started(tmp_path)
    nested = scratch / "held" / "run.noindex"
    nested.mkdir(parents=True)
    assert environment.retain_tree(nested, marker_words)
    assert release_finished_scratch(data, lambda _task: False)["released"]
    assert task_custody.remove_custody_trash(data)["holds"][0]["class"] == "producer_retained"
    return data, scratch


def test_a_producer_retained_handoff_is_manual_loss_acceptance_and_not_the_ordinary_pool(tmp_path, monkeypatch):
    """A marked handoff is named with the producer's words; the owner's explicit discard removes its marker
    and hands exactly that entry to the maintenance child (its identity touched, the child asked), deleting
    nothing on Free's thread, so another settled entry waits for the child too; an ordinary item press
    cannot reach it, and a handoff its producer marks again before the child runs reads as kept."""
    from tests.test_session_scratch_release import _started
    from ouroboros import maintenance
    from ouroboros.workspace_preflight import release_finished_scratch

    data, scratch = _started(tmp_path)
    nested = scratch / "held" / "run.noindex"
    nested.mkdir(parents=True)
    marker_words = "producer kept this evidence for inspection"
    assert environment.retain_tree(nested, marker_words)
    assert release_finished_scratch(data, lambda _task: False)["released"]
    monkeypatch.setattr(maintenance, "JOBS", {"custody_trash": maintenance.JOBS["custody_trash"]})
    assert maintenance.run_job(data, "custody_trash") == {"state": "done", "items": 0}
    [entry] = (data / "state" / "custody_trash").iterdir()
    other = data / "state" / "custody_trash" / "other-0123456789ab"  # a settled drive the child has not reached
    (other / "work").mkdir(parents=True)
    held_identity, requests = [entry.stat().st_ino, entry.stat().st_mtime_ns], []
    assert maintenance.run_job(data, "custody_trash") == {"state": "done", "items": 1} and not other.exists()
    (other / "work").mkdir(parents=True)
    assert maintenance.due(data) == ["custody_trash"]  # the unrelated new entry; the held one alone rests
    monkeypatch.setattr(maintenance.child, "request", lambda **_asked: requests.append(1))

    _fake_sizer(monkeypatch)
    owner = _owner({}, offered=("service_folders",))
    _preview(owner, data, data.parent)
    plan = owner.projection(data)
    assert plan["pool"]["count"] == 0 and plan["pool"]["manual"]["count"] == 1
    [row] = _page(owner, (data, data.parent))["items"]
    assert row["availability"] == "manual_discard" and row["name"] == "task-1", "named by its task, the marker said once below"
    assert row["kind"] == "scratch", "it is the session scratch its run kept, never an other item"
    assert row["manual"]["producer_retained"] and marker_words in row["manual"]["loss"]
    assert owner.start(data, data.parent, plan["plan"], None, [row["id"]]) == {"started": False, "reason": "not_offered"}
    assert _discard(owner, (data, data.parent), [row["id"]]) == {"started": True, "reason": ""}
    assert not (nested / environment.RETENTION_MARKER).exists() and requests, "the owner's acceptance, then the child"
    assert scratch.is_dir() and entry.is_dir() and (other / "work").is_dir(), "Free's thread deletes nothing"
    assert [entry.stat().st_ino, entry.stat().st_mtime_ns] != held_identity, "a touched entry makes the job due"
    run = owner.projection(data)["run"]
    assert (run["deleting"], run["removed"], run["failed"]) == (1, 0, 0)
    assert environment.retain_tree(nested, marker_words)  # its producer marks it again before the child runs
    assert maintenance.run_job(data, "custody_trash") == {"state": "done", "items": 1} and not other.exists()
    run = owner.projection(data)["run"]
    assert (run["deleting"], run["stuck"]) == (0, 1), "a handoff marked again is kept, not still being deleted"
    assert retire_synthetic_retention(nested, marker_words)
    assert maintenance.run_job(data, "custody_trash") == {"state": "done", "items": 1}
    assert not scratch.exists() and not any((data / "state" / "custody_trash").iterdir())
    run = owner.projection(data)["run"]
    assert (run["deleting"], run["removed"], run["stuck"]) == (0, 1, 0)


@pytest.mark.parametrize("handoff", ["original", "busy", "split"])
def test_a_marked_record_still_in_its_moved_drive_is_freed_as_that_exact_entry(tmp_path, monkeypatch, handoff):
    """Before the custody-trash pass splits a settled drive, a marked scratch's record still sits in the moved drive's
    own entry (``<task>-<token>``, named by its task): the discard tracks that exact entry, deleting while it exists,
    never removed early by the task's name. Once a split since the preview has moved the record to an entry of its
    own, the stale discard removes no marker and says the item changed; a concurrent split keeps the marker too."""
    from ouroboros import maintenance, store
    from tests.test_session_scratch_release import OVER, _started

    data, held = _started(tmp_path)
    assert environment.retain_tree(held, REASON)
    try:
        assert task_custody.settle_child_drive(data, "task-1", data / "task_drives" / "task-1", live=OVER,
                                               admission_rollback=True)["status"] == "removed"
        [entry] = (data / "state" / "custody_trash").iterdir()
        assert not entry.name.startswith("task-1+scratch-"), "still the moved drive's entry"
        monkeypatch.setattr(maintenance.child, "request", lambda **_asked: None)
        _fake_sizer(monkeypatch)
        owner = _owner({}, offered=("service_folders",))
        _preview(owner, data, data.parent)
        [row] = _page(owner, (data, data.parent))["items"]
        assert (row["id"], row["name"]) == (f"producer_retained:{entry.name}", "task-1")
        if handoff == "busy":
            with store.name_lock(data, "custody_trash.lock", timeout_sec=0):
                assert _discard(owner, (data, data.parent), [row["id"]])["started"]
                assert [item["reason"] for item in owner.projection(data)["run"]["kept"]] == ["busy"]
            assert (held / environment.RETENTION_MARKER).is_file()
            return
        if handoff == "split":
            assert task_custody.remove_custody_trash(data)["holds"][0]["class"] == "producer_retained"
            assert not entry.exists(), "the record moved to an entry of its own"
        assert _discard(owner, (data, data.parent), [row["id"]]) == {"started": True, "reason": ""}
        run = owner.projection(data)["run"]
        if handoff == "split":
            assert (held / environment.RETENTION_MARKER).is_file() and [kept["reason"] for kept in run["kept"]] == ["changed"]
            return
        assert not (held / environment.RETENTION_MARKER).exists() and entry.is_dir()
        assert (run["deleting"], run["removed"]) == (1, 0), "its own entry is still there"
        assert task_custody.remove_custody_trash(data)["removed"] == 1 and not entry.exists() and not held.exists()
        run = owner.projection(data)["run"]
        assert (run["deleting"], run["removed"]) == (0, 1)
    finally:
        if (held / environment.RETENTION_MARKER).exists():
            assert retire_synthetic_retention(held, REASON)


@pytest.mark.parametrize("after", ["keep", "pending", "unread", "gone"])
def test_a_discarded_child_scratch_handed_on_held_is_never_reported_removed(tmp_path, monkeypatch, after):
    """A child's marked scratch discarded from its moved drive's entry: when a late Keep or its parent's pending
    decision holds it, the remover hands its record to an entry of its own and the original entry vanishes while
    the files stay. That is stuck, its size never credited; a scratch it cannot read now stays deleting; only
    a scratch really gone counts as removed, with its size."""
    from ouroboros import maintenance, work_domain
    from ouroboros.workspace_preflight import SESSION_SCRATCH_DIRNAME
    from tests.test_child_scratch_custody import CHILD, _child, _decide, _queue, _record

    data, scratch = _child(tmp_path)
    nested, container = scratch / "held" / "run.noindex", scratch.parent
    nested.mkdir(parents=True)
    assert environment.retain_tree(nested, REASON)
    try:
        source, entry = _record(data, CHILD).parent, data / "state" / "custody_trash" / f"{CHILD}-0123456789ab"
        (entry / SESSION_SCRATCH_DIRNAME).mkdir(parents=True)
        source.rename(entry / SESSION_SCRATCH_DIRNAME / source.name)
        _queue(data)
        monkeypatch.setattr(maintenance.child, "request", lambda **_asked: None)
        _fake_sizer(monkeypatch)
        owner = _owner({}, offered=("service_folders",))
        _preview(owner, data, data.parent)
        [row] = _page(owner, (data, data.parent))["items"]
        assert row["id"] == f"producer_retained:{entry.name}" and row["bytes"] > 0
        assert _discard(owner, (data, data.parent), [row["id"]]) == {"started": True, "reason": ""}
        assert not (nested / environment.RETENTION_MARKER).exists() and _outcome(owner, (data, data.parent))[0] == "deleting"
        if after in ("keep", "unread"):
            owner_keep.set_owner_keep(data, CHILD, keep=True, source=KEEP)
        if after != "pending":
            _decide(data, "integrated")
        report = task_custody.remove_custody_trash(data)
        assert not entry.exists(), "the original entry is gone in every case"
        if after == "gone":
            assert report["removed"] == 1 and not container.exists()
        else:
            [handoff] = (data / "state" / "custody_trash").iterdir()
            assert handoff.name.startswith(f"{CHILD}+scratch-") and scratch.is_dir(), "its record handed on, files held"
        if after == "unread":
            real = work_domain.lstat

            def unreadable(path):
                if Path(path) == container:
                    raise PermissionError(path)  # unknown, never taken for absence
                return real(path)

            monkeypatch.setattr(work_domain, "lstat", unreadable)
        expected = {"keep": "stuck", "pending": "stuck", "unread": "deleting", "gone": "removed"}[after]
        assert _outcome(owner, (data, data.parent))[0] == expected
        run = owner.projection(data)["run"]
        counts = {"removed": (1, 0, 0), "stuck": (0, 1, 0), "deleting": (0, 0, 1)}[expected]
        assert (run["removed"], run["stuck"], run["deleting"]) == counts
        assert run["removed_bytes"] == (row["bytes"] if expected == "removed" else 0), "held bytes are never credited"
    finally:
        if (nested / environment.RETENTION_MARKER).exists():
            assert retire_synthetic_retention(nested, REASON)


def test_a_producer_retained_handoff_is_sized_by_the_scratch_it_holds(tmp_path, monkeypatch):
    """The handoff entry is a few KB of record; the owner frees the scratch it holds, so that is its size and the
    by-hand fact's, and the row names the scratch, while a work folder beside it keeps its own folder's size. The
    preview reads only the trash's records for it, judging no running task's scratch hold."""
    from ouroboros import session_scratch
    from tests.test_session_scratch_release import _started
    from tests.test_storage_free import _group

    data, scratch = _producer_retained(tmp_path, REASON)
    (scratch / "held" / "blob.bin").write_bytes(b"x" * 262_144)
    assert scratch.name == session_scratch.SCRATCH_WORKSPACE
    container = scratch.parent
    assert (container / session_scratch.SCRATCH_MARKER).is_file()
    (container / "owner-note.bin").write_bytes(b"m" * 65_536)  # the released allocation includes bytes beside w/
    _started(tmp_path, task_id="task-2", status="running")  # a task whose own scratch record stays in its drive
    judged = []
    real_hold = session_scratch.task_hold
    monkeypatch.setattr(session_scratch, "task_hold", lambda *args: judged.append(args[1]) or real_hold(*args))
    _fake_sizer(monkeypatch)
    owner = _owner({}, offered=("work_folders", "service_folders"))
    try:
        plan = _preview(owner, data, data.parent)
        assert judged == [], "the preview keeps trash rows only: no task's scratch hold is judged for them"
        assert session_scratch.scratch_records(data) and judged == ["task-2"], "the ordinary listing still judges it"
        [row] = _page(owner, (data, data.parent))["items"]
        measured = lambda path: sum(part["bytes"] for part in storage.size_paths([str(path)], sleep=lambda _s: None))  # noqa: E731
        assert [Path(path).resolve() for path in row["manual"]["paths"]] == [container.resolve()]
        assert row["bytes"] == measured(container) > measured(scratch) > measured(Path(row["path"])), \
            "the whole allocation it holds, including its marker and sibling bytes, not its workspace or entry"
        assert plan["pool"]["manual"] == {"count": 1, "bytes": row["bytes"], "bytes_complete": True, "retained": 1}
        [folder] = _group(plan, "work_folders")["items"]
        assert folder["bytes"] == measured(data / "task_drives" / "task-1"), "an ordinary item keeps its own folder's size"
    finally:
        assert retire_synthetic_retention(scratch / "held" / "run.noindex", REASON)


def test_a_producer_retained_handoff_beside_a_result_pin_leaves_the_pin_offered(tmp_path, monkeypatch):
    """Under the default offered groups a marked scratch handoff and a finished writer's result pins are
    listed together: the handoff in the manual form, the pins in their own group."""
    from ouroboros import delegate_custody as custody
    from tests.test_storage_free import _group, _init_repo

    data, scratch = _producer_retained(tmp_path, REASON)
    repo, wtroot = tmp_path / "repo", tmp_path / "wtroot"
    _init_repo(repo)
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(wtroot))
    handle = sw.provision_execution_snapshot(target_root=repo, task_id="writer", snapshot_id="snap-w",
                                             worktree_root=wtroot, data_dir=data)
    (Path(handle.path) / "a.txt").write_text("changed by the writer\n", encoding="utf-8")
    sw.capture_result_commit("snap-w", tmp_path / "saved" / "workspace.patch", data_dir=data)
    assert sw.release_snapshot_checkout("snap-w", worktree_root=wtroot, data_dir=data)
    seed_result(data, "writer", document("writer", "completed"))
    custody.record_started(data, custody.RunCustody(run_id="run-w", task_id="writer", snapshot_id="snap-w",
                                                    execution_root=handle.path))
    _fake_sizer(monkeypatch)
    owner = _owner({})
    try:
        view = _preview(owner, data, data.parent)
        assert [item["id"] for item in _group(view, "result_pins")["items"]] == ["pins:snap-w"], "the handoff hides no pin"
        assert view["pool"]["manual"]["count"] == 1, "the handoff stays the owner's explicit discard"
    finally:
        assert retire_synthetic_retention(scratch / "held" / "run.noindex", REASON)


@pytest.mark.parametrize("ids,accept,reason", [
    ([], True, "nothing_selected"), ([1], True, "unknown_item"), (["nope"], True, "unknown_item")])
def test_a_refused_request_touches_nothing(copies, ids, accept, reason):  # noqa: F811
    _handle, path, target = _held(copies)
    owner = _ready(copies)
    assert _discard(owner, copies, ids, accept) == {"started": False, "reason": reason}
    assert target.is_file() and path.is_dir() and owner.projection(copies[0])["state"] == "ready"


def test_an_id_of_another_list_and_a_second_form_are_refused(copies):  # noqa: F811
    _held(copies)
    other = _copy(copies, "live")
    owner = _ready(copies, {"live": True})
    good = [row["id"] for row in _page(owner, copies)["items"]]
    plan = owner.projection(copies[0])["plan"]
    assert len(good) == 1 and Path(other.path).is_dir()
    live = next(row["id"] for row in _page(owner, copies, "excluded")["items"] if row["id"] not in good)
    assert _discard(owner, copies, [*good, live]) == {"started": False, "reason": "not_offered"}
    for form in ({"items": good}, {"groups": ["working_copies"]}):
        answer = owner.start(copies[0], copies[1], plan, form.get("groups"), form.get("items"), manual=good, accept_loss=True)
        assert answer == {"started": False, "reason": "selection_conflict"}


# ---- the effect, and what survives it ----------------------------------------------------------------


def test_the_discard_removes_exactly_that_copy_and_keeps_every_saved_fact(copies):  # noqa: F811
    handle, path, _target = _held(copies)
    _other, other_path, other_target = _held(copies, "second")
    owner = _ready(copies, {"second": False})
    chosen = next(row["id"] for row in _page(owner, copies)["items"] if row["path"] == str(path))
    artifacts = task_artifacts_dir(copies[0], "finished")
    saved = sorted(file.name for file in artifacts.iterdir())
    assert _discard(owner, copies, [chosen]) == {"started": True, "reason": ""}
    assert not path.exists() and sw._record_at(handle.path, copies[0]) is None
    assert _outcome(owner, copies) == ("removed", None)
    assert other_target.read_bytes() == b"only here" and other_path.is_dir()
    assert saved and sorted(file.name for file in artifacts.iterdir()) == saved
    assert load_task_result(copies[0], "finished")["status"] == "completed"
    run = owner.projection(copies[0])["run"]
    assert (run["removed"], run["selected"], run["groups"]) == (1, 1, [])
    assert run["includes_payloads"] is False, "copies alone: the counted size is theirs"


@pytest.mark.parametrize("stage", ["proof", "unregister", "last_unregister", "returned"])
def test_discard_stop_keeps_the_addressed_result_at_the_deletion_boundary(copies, monkeypatch, stage):  # noqa: F811
    from ouroboros import workspace_residual
    from ouroboros.storage_free_view import request_sentence
    from ouroboros.tools.shell_process import CommandStopped

    monkeypatch.setattr(body, "live_lineage_processes", lambda *_args: [])
    _, path, unique = _held(copies)
    _, other, other_unique = _held(copies, "second")
    owner = _ready(copies, {"second": False})
    group = next(group for group in owner._plan["groups"] if group["id"] == "working_copies")
    group["excluded"].sort(key=lambda item: item.path != path)
    chosen = [row["id"] for row in _page(owner, copies)["items"]
              if stage in ("proof", "unregister") or row["path"] == str(path)]
    operations, real = [], owner._read_git

    def read(root, cmd, **kwargs):
        boundary = "status" in cmd if stage == "proof" else cmd[:3] == ["git", "worktree", "remove"]
        if not boundary:
            return real(root, cmd, **kwargs)
        operation = owner.projection(root)["operation"]
        operations.append(operation)
        if stage != "proof":
            assert owner.cancel(operation)
        with owner._watch_command():
            assert stage == "proof" and owner.cancel(operation)
            raise CommandStopped(cmd, "", "", exit_observed=True)

    monkeypatch.setattr(owner, "_read_git", read)
    if stage == "returned":
        discard = workspace_residual.discard_unsaved_copy

        def partial(target):
            assert Path(target) == path
            unique.unlink()

        def then_stop(*args, **kwargs):
            result = discard(*args, **kwargs)
            assert result is False and sw._record_at(path, copies[0])["removal_failed"]
            operation = owner.projection(copies[0])["operation"]
            assert owner.cancel(operation)
            operations.append(operation)
            return result

        monkeypatch.setattr(sw, "_force_rmtree", partial)
        monkeypatch.setattr(workspace_residual, "discard_unsaved_copy", then_stop)
    assert _discard(owner, copies, chosen)["started"]
    view = owner.projection(copies[0])
    assert view["stop"] == {"operation": operations[0], "phase": "running", "state": "stopped"}
    run = view["run"]
    assert (run["removed"], run["not_started"], run["failed"]) == {
        "proof": (0, 2, 0), "unregister": (1, 1, 0), "last_unregister": (1, 0, 0), "returned": (0, 0, 1),
    }[stage]
    assert view["state"] == ("stopped" if stage in ("proof", "unregister") else "done")
    assert unique.is_file() is (stage == "proof")
    assert other.is_dir() and other_unique.read_bytes() == b"only here"
    if stage == "returned":
        assert path.is_dir() and run["stopped"] is False and _outcome(owner, copies)[0] == "failed"
        sentence = request_sentence({"outcome": run, "stop": view["stop"]})
        assert "some files may have been deleted; 1 failed" in sentence and "Stop interrupted" not in sentence


def test_the_discard_leaves_a_record_of_what_was_lost(copies, monkeypatch):  # noqa: F811
    from ouroboros import server_maintenance

    _held(copies)
    owner = _ready(copies)
    [row] = _page(owner, copies)["items"]
    events = []
    monkeypatch.setattr(server_maintenance, "_prune_event", lambda *args, **kwargs: events.append(kwargs["report"]))
    _discard(owner, copies)
    assert events[0]["manual_discards"] == {row["id"]: {"unsaved_count": 1, "unsaved_bytes": 9}}
    assert row["id"] in events[0]["removed_ids"] and "includes_payloads" not in events[0]


def test_commits_on_its_branch_stay_with_the_branch(copies):  # noqa: F811
    handle = _copy(copies)
    seed_result(copies[0], "finished", {**document("finished", "completed"), "artifact_status": "failed"})
    path = Path(handle.path)
    (path / "work.txt").write_text("committed\n", encoding="utf-8")
    _git(path, "add", "work.txt")
    _git(path, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "work")
    tip = _git(path, "rev-parse", "HEAD").strip()
    (path / "scratch.tmp").write_bytes(b"x")
    owner = _ready(copies)
    [row] = _page(owner, copies)["items"]
    assert row["manual"]["keeps_commits"] is True
    assert _discard(owner, copies)["started"] and not path.exists()
    assert _git(copies[1], "rev-parse", f"refs/heads/{handle.branch}").strip() == tip


def test_commits_alone_lose_nothing_and_the_branch_stays(copies):  # noqa: F811
    handle = _copy(copies)
    seed_result(copies[0], "finished", {**document("finished", "completed"), "artifact_status": "failed"})
    path = Path(handle.path)
    (path / "work.txt").write_text("committed\n", encoding="utf-8")
    _git(path, "add", "work.txt")
    _git(path, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "work")
    tip = _git(path, "rev-parse", "HEAD").strip()
    owner = _ready(copies)
    [row] = _page(owner, copies)["items"]
    assert row["manual"]["not_proven_saved_count"] == 0 and row["manual"]["keeps_commits"] is True
    assert _discard(owner, copies)["started"] and not path.exists()
    assert _git(copies[1], "rev-parse", f"refs/heads/{handle.branch}").strip() == tip


def test_a_branch_with_no_commits_of_its_own_goes_with_the_copy(copies):  # noqa: F811
    handle, path, _target = _held(copies)
    owner = _ready(copies)
    assert _discard(owner, copies)["started"] and not path.exists()
    assert subprocess.run(["git", "show-ref", "--verify", "--quiet", f"refs/heads/{handle.branch}"], cwd=copies[1]).returncode != 0


def test_a_detached_head_with_its_own_commits_is_not_offered(copies):  # noqa: F811
    handle = _copy(copies)
    path = Path(handle.path)
    (path / "work.txt").write_text("committed\n", encoding="utf-8")
    _git(path, "add", "work.txt")
    _git(path, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "work")
    _git(path, "checkout", "-q", "--detach")
    _git(path, "branch", "-f", handle.branch, handle.base_sha)
    assert _page(_ready(copies), copies)["total"] == 0


def test_a_nested_repository_is_offered_by_name_and_size_and_goes_only_at_the_owners_discard(copies):  # noqa: F811
    """No capture saves a repository inside a copy: the automatic pass keeps holding it, and the owner's discard names
    it, untracked or under an ignored folder, with the bytes it holds."""
    beside = Path(_copy(copies).path)
    nested = git_repository(beside / "vendor", unborn=True)
    (nested / "f").write_text("x", encoding="utf-8")
    subprocess.run(["git", "add", "f"], cwd=nested, check=True)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "own history"], cwd=nested, check=True)
    under_ignored = Path(_copy(copies, "ignored-nested").path)
    (under_ignored / ".gitignore").write_text("build/\n", encoding="utf-8")
    inner = git_repository(under_ignored / "build" / "dep", unborn=True)
    (inner / "f").write_text("x", encoding="utf-8")
    subprocess.run(["git", "add", "f"], cwd=inner, check=True)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "own history"], cwd=inner, check=True)
    assert _prune(copies)["removed"] == 0
    owner = _ready(copies, {"ignored-nested": False})
    named = {row["path"]: {entry["path"].rstrip("/"): entry["bytes"] for entry in row["manual"]["not_proven_saved"]}
             for row in _page(owner, copies)["items"]}
    assert set(named) == {str(beside), str(under_ignored)}, named
    assert "vendor" in named[str(beside)] and "build/dep" in named[str(under_ignored)], named
    assert named[str(beside)]["vendor"] > 0 and named[str(under_ignored)]["build/dep"] > 0, named
    assert _discard(owner, copies)["started"] and not beside.exists() and not under_ignored.exists()


def _written(target: Path, data: bytes, mode: str = "wb") -> None:
    """Bytes on disk before anything counts them: the count and the discard then read the same allocation."""
    with target.open(mode) as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _vendored(path: Path, name: str = "vendor") -> Path:
    """A repository of its own inside the copy, with one committed file: no capture saves it."""
    vendor = git_repository(path / name, unborn=True)
    _written(vendor / "lib.bin", b"v" * 4096)
    subprocess.run(["git", "add", "lib.bin"], cwd=vendor, check=True)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "own history"], cwd=vendor, check=True)
    return vendor


def _loss(owner, env):
    [row] = _page(owner, env)["items"]
    return row, {entry["path"].rstrip("/"): entry["bytes"] for entry in row["manual"]["not_proven_saved"]}


def test_a_repository_inside_a_copy_is_named_at_once_and_only_its_counted_bytes_can_be_discarded(copies, monkeypatch):  # noqa: F811
    """The listing names a repository inside a copy without walking it: no size, the copy not offered yet
    (``not_offered``), the pool owing a count (``needs_count``). Count sizes it whole; discarding those bytes needs the
    version they were read at, and bytes that changed since keep the copy although the copy's own signature (which
    reads the folder's entry, not what is inside it) did not move."""
    from ouroboros import workspace_residual as wr

    path = Path(_copy(copies).path)
    vendor = _vendored(path)
    (path / "work.bin").write_bytes(b"only here")
    walked, walk = [], storage.size_paths

    def recorded(paths, **kwargs):
        walked.extend(paths)
        return walk(paths, **kwargs)

    monkeypatch.setattr(storage, "size_paths", recorded)
    owner = _owner({"finished": False})
    listed = _preview(owner, copies[0], copies[0].parent, measure=False)
    assert not any(str(vendor) in walked_path for walked_path in walked), "the listing never walks it"
    row, loss = _loss(owner, copies)
    assert loss == {"vendor": None, "work.bin": 9} and row["manual"]["not_proven_saved_bytes"] is None
    folders = {entry["path"].rstrip("/"): entry.get("folder") for entry in row["manual"]["not_proven_saved"]}
    assert folders == {"vendor": True, "work.bin": None} and row["manual"]["folder_count"] == 1, \
        "the folder says so on its own row, a file says nothing (a copy without one sends no folder_count, as above)"
    assert row["manual"]["needs_count"] is True and listed["pool"]["manual"]["needs_count"] == 1
    assert _discard(owner, copies) == {"started": False, "reason": "not_offered"} and path.is_dir()

    assert owner.measure(copies[0], copies[0].parent, listed["plan"])["started"] is True
    _join(owner)
    counted = owner.projection(copies[0])
    row, loss = _loss(owner, copies)
    assert loss["vendor"] >= 4096 and row["manual"]["not_proven_saved_bytes"] == loss["vendor"] + 9
    assert "needs_count" not in row["manual"] and "needs_count" not in counted["pool"]["manual"]
    for version in (None, listed["version"]):  # a page that sends none, and the page read before the count
        assert owner.start(copies[0], copies[1], counted["plan"], None, None, manual=[row["id"]], accept_loss=True,
                           version=version) == {"started": False, "reason": "view_changed"}

    def signature():
        record = sw._record_at(str(path), copies[0])
        return wr.discard_offer(record, copies[0], lambda _task: False, sw._resolve_root(copies[2]))["signature"]

    before = signature()
    _written(vendor / "lib.bin", b"w" * 300_000, "ab")
    assert signature() == before, "the copy's own signature does not see inside the folder"
    _kept_for(owner, copies, path, "changed")
    assert (vendor / "lib.bin").stat().st_size == 304_096

    _preview(owner, copies[0], copies[0].parent)  # a new list, counted: the bytes it names are what a discard accepts
    assert _discard(owner, copies) == {"started": True, "reason": ""} and not path.exists()


@pytest.mark.parametrize("case", ("files", "empty-dirs", "skipped-entries", "short-folders"))
def test_discard_stop_interrupts_the_nested_size_walk_before_removal(copies, monkeypatch, case):  # noqa: F811
    """Stop interrupts the real recheck even when the progress clock never advances."""
    from stat import S_IFLNK

    from ouroboros import work_domain

    path = Path(_copy(copies).path)
    vendors = [_vendored(path, f"vendor-{i}") for i in range(3 if case == "short-folders" else 1)]
    entries = set()
    if case != "short-folders":
        tail = vendors[0] / "stop-test-tail"
        tail.mkdir()
        for i in range(3):
            entry = tail / f"stop-test-entry-{i}"
            if case == "empty-dirs":
                entry.mkdir()
            else:
                entry.touch()
            entries.add(entry.name)

    _fake_sizer(monkeypatch)
    owner = _ready(copies)
    row, loss = _loss(owner, copies)
    assert all(loss[vendor.name] > 0 for vendor in vendors) and not row["manual"].get("needs_count")
    record = sw._record_at(path, copies[0])
    assert record
    named_roots = {str(vendor) for vendor in vendors}
    real_roots = {os.path.realpath(vendor) for vendor in vendors}
    walk, listing_stat, open_root = storage.size_paths, storage._listing_stat, storage._open_root
    seen, opened, completed, stops = [], [], [], []

    def press_stop():
        stops.append(owner.cancel(owner.projection(copies[0])["operation"]))

    def observe_entry(entry, directory_fd):
        info = listing_stat(entry, directory_fd)
        if entry.name in entries:
            seen.append(entry.name)
            if len(seen) == 1:
                press_stop()
            if case == "skipped-entries":
                return SimpleNamespace(st_mode=S_IFLNK)  # real skip branch without Windows symlink privileges
        return info

    def observe_root(base, parts):
        if not parts and base in real_roots:
            opened.append(base)
        return open_root(base, parts)

    def observe_walk(paths, **kwargs):
        if len(paths) != 1 or paths[0] not in named_roots:
            return walk(paths, **kwargs)

        def after_size(_row):
            if case == "short-folders" and not completed:
                press_stop()  # first short walk is done; discard's recheck still owes the next two

        result = walk(paths, **{**kwargs, "clock": lambda: 0.0, "sleep": lambda _: None, "each": after_size})
        completed.append(paths[0])
        return result

    remove_tree = work_domain.remove_tree

    def remove(target, **options):
        assert target != path, "no checkout removal may start after Stop inside its proof"
        return remove_tree(target, **options)

    monkeypatch.setattr(storage, "_listing_stat", observe_entry)
    monkeypatch.setattr(storage, "_open_root", observe_root)
    monkeypatch.setattr(storage, "size_paths", observe_walk)
    monkeypatch.setattr(work_domain, "remove_tree", remove)
    read_git, git_errors = owner._read_git, []

    def observe_git(root, cmd, **options):
        try:
            result = read_git(root, cmd, **options)
        except Exception as exc:  # The discard may turn this into a generic refusal before the walk (#6264).
            git_errors.append((cmd, repr(exc), getattr(exc, "exit_observed", None)))
            raise
        if result.returncode:
            git_errors.append((cmd, result.returncode, (result.stderr or "")[:500]))
        return result

    monkeypatch.setattr(owner, "_read_git", observe_git)
    assert _discard(owner, copies)["started"]
    assert stops == [True], (git_errors, _outcome(owner, copies))
    assert opened == [os.path.realpath(vendors[0])]
    if case == "short-folders":
        assert completed == [str(vendors[0])]
    else:
        assert len(seen) == 1 and not completed
    assert _outcome(owner, copies) == ("not_started", None)
    view = owner.projection(copies[0])
    assert (view["state"], view["stop"]["state"], view["run"]["failed"]) == ("stopped", "stopped", 0)
    assert all((vendor / "lib.bin").read_bytes() == b"v" * 4096 for vendor in vendors)
    assert sw._record_at(path, copies[0]) == record


@pytest.mark.skipif(os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
                    reason="POSIX directory modes; root lists every directory")
def test_a_count_that_could_not_read_all_of_the_folder_keeps_it_waiting_for_the_next_count(copies):  # noqa: F811
    """A count that could not read all of a repository inside the copy names no bytes for it (a partial number would
    understate the loss): the copy stays not offered, and the next Count on the same list, reading it whole, offers it."""
    path = Path(_copy(copies).path)
    locked = _vendored(path) / "locked"
    locked.mkdir()
    _written(locked / "secret.bin", b"s" * 4096)
    owner = _owner({"finished": False})
    listed = _preview(owner, copies[0], copies[0].parent, measure=False)
    locked.chmod(0o300)
    try:
        assert owner.measure(copies[0], copies[0].parent, listed["plan"])["started"] is True
        _join(owner)
    finally:
        locked.chmod(0o700)
    counted = owner.projection(copies[0])
    row, loss = _loss(owner, copies)
    assert counted["revision"] == 1 and counted["pool"]["manual"]["needs_count"] == 1 and loss["vendor"] is None
    assert row["manual"]["needs_count"] is True and row["manual"]["not_proven_saved_bytes"] is None
    assert _discard(owner, copies) == {"started": False, "reason": "not_offered"} and path.is_dir()
    assert owner.measure(copies[0], copies[0].parent, listed["plan"])["started"] is True, "Count again, the same list"
    _join(owner)
    row, loss = _loss(owner, copies)
    assert owner.projection(copies[0])["revision"] == 2 and "needs_count" not in row["manual"] and loss["vendor"] >= 8192
    assert _discard(owner, copies) == {"started": True, "reason": ""} and not path.exists()


@pytest.mark.skipif(os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
                    reason="POSIX directory modes; root lists every directory")
def test_a_folder_git_cannot_list_is_named_as_what_holds_the_copy(copies):  # noqa: F811
    path = Path(_copy(copies).path)
    inbox = path / "outputs" / "inbox"
    inbox.mkdir(parents=True)
    (inbox / "report.txt").write_bytes(b"the only report\n")
    inbox.chmod(0o300)
    try:
        owner = _ready(copies)
        [row] = [row for row in _page(owner, copies, "excluded")["items"] if row["path"] == str(path)]
    finally:
        inbox.chmod(0o700)
    assert (row["reason"], row["cause"], row["cause_path"].rstrip("/")) == (
        "capture_unproven", "unlistable_directory", "outputs/inbox"), row
    assert row["availability"] == "none"


def test_a_bare_repository_under_an_ignored_folder_is_held_and_a_lone_head_file_is_released(copies):  # noqa: F811
    """Git lists a bare repository file by file; its own layout (HEAD beside objects/ and refs/) still holds the copy."""
    bare_copy = Path(_copy(copies, "bare-nested").path)
    (bare_copy / ".gitignore").write_text("build/\n", encoding="utf-8")
    source = git_repository(copies[2].parent / "bare-source", unborn=True)
    (source / "result.txt").write_text("only in the bare repository\n", encoding="utf-8")
    subprocess.run(["git", "add", "result.txt"], cwd=source, check=True)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "own history"], cwd=source, check=True)
    subprocess.run(["git", "clone", "-q", "--bare", str(source), str(bare_copy / "build" / "up.git")], check=True)
    head_only = Path(_copy(copies, "head-file").path)
    (head_only / ".gitignore").write_text("build/\n", encoding="utf-8")
    (head_only / "build").mkdir()
    head = b"ref: refs/heads/main\n"
    (head_only / "build" / "HEAD").write_bytes(head)
    owner = _owner({"bare-nested": False, "head-file": False})
    view = _preview(owner, copies[0], copies[0].parent, measure=False)
    for revision in (0, 1):
        if revision:
            assert owner.measure(copies[0], copies[0].parent, view["plan"])["started"]
            _join(owner)
        assert owner.projection(copies[0])["revision"] == revision
        assert _page(owner, copies)["total"] == 0 and any(
            row["reason"] == "capture_unproven" and row["path"] == str(bare_copy) for row in _page(owner, copies, "excluded")["items"])
    assert _prune(copies)["removed"] == 1
    assert (bare_copy / "build" / "up.git" / "HEAD").is_file() and not head_only.exists()
    assert _released_ignored(copies, "head-file") == {"build/HEAD": len(head)}


def test_a_delegated_snapshot_is_never_offered(copies):  # noqa: F811
    root, repo, wtroot = copies
    handle = sw.provision_execution_snapshot(target_root=repo, task_id="finished", snapshot_id="snap", worktree_root=wtroot, data_dir=root)
    seed_result(root, "finished", document("finished", "completed"))
    (Path(handle.path) / "scratch.tmp").write_bytes(b"x")
    assert _page(_ready(copies), copies)["total"] == 0


def test_a_folder_standing_where_a_tracked_file_was_is_one_loss_counted_once(copies):  # noqa: F811
    """Git names the file that is gone and each file now under its name. The loss names that folder once, with all it
    holds, and waits for Count like any folder; what is inside is neither listed nor counted beside it, a neighbour
    whose name merely begins the same is. The discard still checks every path: an edit inside, of the same size,
    keeps the copy."""
    path = Path(_copy(copies).path)
    inside = path / "a.txt"
    inside.unlink()
    inside.mkdir()
    for name in ("one.bin", "two.bin"):
        _written(inside / name, b"1" * 4096)
    _written(path / "a.txt-beside", b"beside")  # sorts between the folder and its files
    owner = _owner({"finished": False})
    listed = _preview(owner, copies[0], copies[0].parent, measure=False)
    row, loss = _loss(owner, copies)
    assert loss == {"a.txt": None, "a.txt-beside": 6} and row["manual"]["not_proven_saved_count"] == 2
    assert row["manual"]["not_proven_saved"][0] == {"path": "a.txt", "bytes": None, "folder": True}
    assert (row["manual"]["folder_count"], row["manual"]["needs_count"]) == (1, True)
    assert _discard(owner, copies) == {"started": False, "reason": "not_offered"} and inside.is_dir()

    assert owner.measure(copies[0], copies[0].parent, listed["plan"])["started"] is True
    _join(owner)
    row, loss = _loss(owner, copies)
    assert loss["a.txt"] == storage.size_paths([str(inside)])[0]["bytes"] >= 8192
    assert row["manual"]["not_proven_saved_bytes"] == loss["a.txt"] + 6 and "needs_count" not in row["manual"]
    _written(inside / "one.bin", b"2" * 4096)
    _kept_for(owner, copies, path, "changed")

    _preview(owner, copies[0], copies[0].parent)
    assert _discard(owner, copies) == {"started": True, "reason": ""} and not path.exists()


def test_a_repository_standing_where_a_tracked_file_was_deleted_is_one_loss_not_two(copies):  # noqa: F811
    """Git spells it twice, ``a.txt`` (the staged deletion, its name on disk again) and ``a.txt/`` (the repository).
    The row is read as sent: ``_loss`` drops the slash and would fold two entries into one."""
    from ouroboros import workspace_residual as wr

    path = Path(_copy(copies).path)
    _git(path, "rm", "-q", "a.txt")
    repository = _vendored(path, "a.txt")
    work = wr.safe_checkout_work(path)
    assert (work["tracked"], work["untracked"]) == (["a.txt"], ["a.txt/"]), "both spellings reach the offer"
    [row] = _page(_ready(copies), copies)["items"]
    held = storage.size_paths([str(repository)])[0]["bytes"]
    assert row["manual"]["not_proven_saved"] == [{"path": "a.txt", "bytes": held, "folder": True}]
    keys = ("not_proven_saved_count", "folder_count", "not_proven_saved_bytes")
    assert [row["manual"][key] for key in keys] == [1, 1, held]


def test_two_spellings_of_one_folder_are_one_loss_on_any_filesystem(copies, monkeypatch):  # noqa: F811
    """Injected Git spellings ``vendored/`` and ``VENDORED/`` (nothing is staged or cloned here): one folder on a
    case-insensitive volume, two on a case-sensitive one. The offer follows what the disk says, walks each distinct
    folder once and lists nothing inside either spelling."""
    from ouroboros import workspace_residual as wr

    handle = _copy(copies)
    path = Path(handle.path)
    lower, upper = path / "vendored", path / "VENDORED"
    lower.mkdir()
    upper.mkdir(exist_ok=True)
    same = upper.samefile(lower)
    _written(lower / "lib.bin", b"v" * 4096)
    _written(upper / ("lib.bin" if same else "other.bin"), b"u" * 4096 if same else b"o" * 100)  # an uppercase child exists either way
    work = wr.safe_checkout_work(path)
    work = {**work, "tracked": [*work["tracked"], "vendored"], "untracked": [
        *work["untracked"], "VENDORED/", "vendored/lib.bin", "VENDORED/lib.bin", "VENDORED/other.bin"]}
    walked = []
    real_size = storage.size_paths
    monkeypatch.setattr(storage, "size_paths", lambda paths, *a, **k: (walked.extend(paths), real_size(paths, *a, **k))[1])
    monkeypatch.setattr(wr, "_discard_refusal", lambda *_: "")
    offer = wr.discard_offer(sw._record_at(handle.path, copies[0]), copies[0], lambda _: False, copies[2], work=work)
    assert offer["refusal"] == ""
    names = sorted(name for name, _size in offer["unsaved"] if name.lower().startswith("vendored"))
    assert names == (["VENDORED"] if same else ["VENDORED", "vendored"])  # the first spelling in sort order stands for the folder
    assert set(offer["nested"]) == set(names) and sorted(walked) == sorted(str(path / name) for name in names), "each folder walked once"
    held = {name: real_size([str(path / name)])[0]["bytes"] for name in names}
    assert {name: size for name, size in offer["unsaved"] if name in held} == held
    assert offer["unsaved_bytes"] == sum(size for _name, size in offer["unsaved"])


# ---- the preview no longer stands -----------------------------------------------------------------


@pytest.mark.parametrize("change", ["new_file", "new_empty_folder", "removed"])
def test_any_write_since_the_preview_keeps_the_copy_as_changed(copies, change):  # noqa: F811
    _handle, path, target = _held(copies)
    owner = _ready(copies)
    if change == "new_file":
        (path / "late.txt").write_text("arrived\n", encoding="utf-8")
    elif change == "new_empty_folder":
        (path / "late").mkdir()
    elif change == "edit_same_size":
        target.write_bytes(b"ONLY HERE")
    elif change == "saved_file_edited":
        (path / "note.txt").write_text("other\n", encoding="utf-8")
    elif change == "staged":
        _git(path, "add", "note.txt")
    elif change == "commit":
        _git(path, "add", "note.txt")
        _git(path, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "late")
    else:
        target.unlink()
    _kept_for(owner, copies, path, "changed")
    assert sw._record_at(path, copies[0]) is not None


def test_a_record_rewritten_since_the_preview_keeps_the_copy_as_changed(copies):  # noqa: F811
    handle, path, target = _held(copies)
    owner = _ready(copies)
    sw._put_record({**sw._record_at(handle.path, copies[0]), "task_id": "someone-else"}, copies[0])
    _kept_for(owner, copies, path, "changed")
    assert target.read_bytes() == b"only here"


def test_an_unreadable_record_keeps_the_copy(copies):  # noqa: F811
    handle, path, _target = _held(copies)
    owner = _ready(copies)
    sw._record_file(handle.path, copies[0]).write_text("{", encoding="utf-8")
    _kept_for(owner, copies, path, "unreadable_record")


def test_a_record_lock_or_custody_held_by_another_is_busy(copies, monkeypatch):  # noqa: F811
    import threading

    handle, path, _target = _held(copies)
    owner = _ready(copies)
    monkeypatch.setattr(sw, "_LOCK_TIMEOUT_SEC", 0.2)
    entered, leave = threading.Event(), threading.Event()

    def hold():
        with sw._record_lock(handle.path, copies[0], op="test"):
            entered.set()
            leave.wait(30)

    thread = threading.Thread(target=hold)
    thread.start()
    assert entered.wait(10)
    try:
        _kept_for(owner, copies, path, "busy")
    finally:
        leave.set()
        thread.join(10)


def test_custody_taken_during_the_removal_is_busy(copies):  # noqa: F811
    import threading

    _handle, path, _target = _held(copies)
    owner = _ready(copies)
    entered, leave = threading.Event(), threading.Event()

    def hold():
        with task_custody.task_custody_lock(copies[0], "finished"):
            entered.set()
            leave.wait(30)

    thread = threading.Thread(target=hold)
    thread.start()
    assert entered.wait(10)
    try:
        _kept_for(owner, copies, path, "busy")
    finally:
        leave.set()
        thread.join(10)


# ---- keep, live, pause, custody, evidence ------------------------------------------------------------


def test_a_kept_task_is_not_offered_and_a_keep_after_the_preview_holds(copies):  # noqa: F811
    _handle, path, _target = _held(copies)
    owner = _ready(copies)
    assert _page(owner, copies)["total"] == 1
    assert owner_keep.set_owner_keep(copies[0], "finished", keep=True, source=KEEP)["keep"] is True
    _kept_for(owner, copies, path, "owner_keep")
    assert _page(_ready(copies), copies)["total"] == 0


def test_a_live_task_is_not_offered_and_one_live_again_after_the_preview_stays(copies):  # noqa: F811
    _handle, path, _target = _held(copies)
    assert _page(_ready(copies, {"finished": True}), copies)["total"] == 0
    assert _page(_ready(copies, {"finished": None}), copies)["total"] == 0
    probes = {"finished": False}
    owner = _owner(probes)
    _preview(owner, copies[0], copies[0].parent)
    assert _page(owner, copies)["total"] == 1
    probes["finished"] = True
    _kept_for(owner, copies, path, "in_use")


def test_a_task_running_again_or_with_a_live_process_stays(copies, monkeypatch):  # noqa: F811
    _handle, path, _target = _held(copies)
    owner = _ready(copies)
    seed_result(copies[0], "finished", document("finished", "running"))
    _kept_for(owner, copies, path, "in_use")
    seed_result(copies[0], "finished", document("finished", "completed"))
    monkeypatch.setattr(body, "live_lineage_processes", lambda *_args: [4242])
    assert _page(_ready(copies), copies)["total"] == 0


@pytest.mark.parametrize("state", ["requested", "paused"])
def test_a_paused_tree_is_not_offered_and_a_pause_after_the_preview_holds(copies, monkeypatch, state):  # noqa: F811
    _handle, path, _target = _held(copies)
    seed_result(copies[0], "finished", {**document("finished", "completed"), "root_task_id": "the-root", "artifact_status": "failed"})
    owner = _ready(copies)
    assert _page(owner, copies)["total"] == 1
    monkeypatch.setattr(owner_pause, "read_fence", lambda _root, task: {"state": state} if task == "the-root" else {})
    _kept_for(owner, copies, path, "in_use")
    assert _page(_ready(copies), copies)["total"] == 0


def test_a_released_pause_does_not_refuse(copies, monkeypatch):  # noqa: F811
    _held(copies)
    monkeypatch.setattr(owner_pause, "read_fence", lambda _root, _task: {"state": "released"})
    assert _page(_ready(copies), copies)["total"] == 1


def _held_run(**facts):
    return {"run": SimpleNamespace(**{"task_id": "other", "snapshot_task_id": "", "execution_root": "", "target_root": "",
                                       "settled": True, **facts})}


@pytest.mark.parametrize("facts", [{"task_id": "finished"}, {"execution_root": "HERE"}, {"target_root": "HERE/sub"}])
def test_a_held_delegated_run_on_the_task_or_inside_the_copy_stays(copies, monkeypatch, facts):  # noqa: F811
    from ouroboros import delegate_custody_current as current

    _handle, path, _target = _held(copies)
    owner = _ready(copies)
    assert _page(owner, copies)["total"] == 1
    bound = {key: value.replace("HERE", str(path)) for key, value in facts.items()}
    monkeypatch.setattr(current, "held_runs", lambda _root, *_narrowed: _held_run(**bound))
    _kept_for(owner, copies, path, "in_use")


def test_a_held_run_of_another_task_elsewhere_does_not_refuse(copies, monkeypatch):  # noqa: F811
    from ouroboros import delegate_custody_current as current

    _held(copies)
    monkeypatch.setattr(current, "held_runs", lambda _root, *_narrowed: _held_run(execution_root="/elsewhere/copy"))
    assert _page(_ready(copies), copies)["total"] == 1


def test_unreadable_custody_refuses(copies, monkeypatch):  # noqa: F811
    from ouroboros import delegate_custody_current as current

    def unreadable(_root):
        raise OSError("no")

    _handle, path, _target = _held(copies)
    owner = _ready(copies)
    monkeypatch.setattr(current, "held_runs", unreadable)
    _kept_for(owner, copies, path, "unreadable_record")


def test_retention_inside_the_copy_or_its_environment_is_never_discarded(copies):  # noqa: F811
    _handle, path, target = _held(copies)
    held = path / "kept-evidence"
    held.mkdir()
    assert environment.retain_tree(held, REASON)
    assert _page(_ready(copies), copies)["total"] == 0
    assert retire_synthetic_retention(held, REASON)
    env_root = path.with_name(path.name + ".env")
    (env_root / "tmp").mkdir(parents=True)
    owner_env = env_root / environment.SCRATCH_MARKER
    owner_env.write_text("body-process\n", encoding="utf-8")
    assert environment.retain_tree(env_root / "tmp", REASON)
    assert _page(_ready(copies), copies)["total"] == 0
    assert target.is_file() and retire_synthetic_retention(env_root / "tmp", REASON)


def test_evidence_retained_after_the_preview_stays_with_its_reason(copies):  # noqa: F811
    _handle, path, _target = _held(copies)
    owner = _ready(copies)
    held = path / "kept-evidence"
    held.mkdir()
    (held / ".gitkeep").write_text("", encoding="utf-8")
    assert environment.retain_tree(held, REASON)
    _kept_for(owner, copies, path, "retained_evidence")
    assert (held / environment.RETENTION_MARKER).is_file() and retire_synthetic_retention(held, REASON)


def test_the_plan_holds_only_the_listed_paths_with_the_whole_count_and_bytes(copies):  # noqa: F811
    from ouroboros.storage_free_view import UNSAVED_LISTED

    path, total = Path(_copy(copies).path), UNSAVED_LISTED + 10
    seed_result(copies[0], "finished", {**document("finished", "completed"), "artifact_status": "failed"})
    for number in range(total):
        (path / f"scratch-{number:03}.tmp").write_bytes(b"x" * (number + 1))
    owner = _ready(copies)
    [row] = _page(owner, copies)["items"]
    manual = row["manual"]
    assert (manual["not_proven_saved_count"], manual["omitted_count"]) == (total, 10)
    assert manual["not_proven_saved_bytes"] == sum(range(1, total + 1))
    assert [entry["bytes"] for entry in manual["not_proven_saved"]] == list(range(total, 10, -1))
    [held] = [item for group in owner._plan["groups"] for item in group["excluded"] if item.manual]
    assert len(held.manual["unsaved"]) == UNSAVED_LISTED, "the plan keeps no path it will never show"


# ---- the wire --------------------------------------------------------------------------------------


def test_the_routes_page_the_list_and_require_the_acceptance(copies):  # noqa: F811
    _handle, path, _target = _held(copies)
    owner = _ready(copies)
    client = TestClient(Starlette(routes=storage_routes(copies[0], repo_dir=copies[1], free_owner=owner)))
    plan = owner.projection(copies[0])["plan"]
    page = client.get("/api/storage/free/items", params={"plan": plan, "view": "manual"}).json()
    assert page["view"] == "manual" and page["total"] == 1
    ids = [row["id"] for row in page["items"]]
    refused = client.post("/api/storage/free", json={"plan": plan, "manual": ids})
    assert refused.json()["started"] is False and refused.json()["reason"] == "loss_not_accepted" and path.is_dir()
    stale = client.post("/api/storage/free", json={"plan": plan, "manual": ids, "accept_loss": True, "version": f"{plan}.9"})
    assert stale.json()["started"] is False and stale.json()["reason"] == "view_changed" and path.is_dir()
    # A page that sends no version still discards a copy with no folder inside it: its loss never waited for a count.
    accepted = client.post("/api/storage/free", json={"plan": plan, "manual": ids, "accept_loss": True})
    assert accepted.status_code == 202 and accepted.json()["started"] is True
    _join(owner)
    assert not path.exists()
