"""A timeout's ending row in the one view of what a process holds (``worker_pool_lifecycle.occupied_rows``).

R -> A -> B -> C, D a sibling of A: B timed out, so its row left RUNNING and its slot carries it until the reaper
proves the end. C is still found through B, by Wrap up and a cascade on A alike, and stopped once; B stays a fenced
link and never takes a second stop, intent or wake. Every reader of the tree (ancestry, the admission fence, owner
Pause, the writer census, coop checkpoints, Project deletion) sees B until that end is proven, and the active cap
never counts it. In-memory doubles only: no process, signal, git or network.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

WARM = {"state": "waiting", "reason": "owner_pause"}


@pytest.fixture
def tree(tmp_path, monkeypatch):
    from supervisor import queue, task_lifecycle, workers

    pending: list = []
    running: dict = {}
    for module in (queue, workers):
        monkeypatch.setattr(module, "DRIVE_ROOT", tmp_path)
        monkeypatch.setattr(module, "PENDING", pending)
        monkeypatch.setattr(module, "RUNNING", running)
    monkeypatch.setattr(workers, "WORKERS", {})
    monkeypatch.setattr(queue, "BUDGET_ROOT_FENCES", {})
    monkeypatch.setattr(task_lifecycle, "CANCELLED_ROOT_FENCES", {})
    monkeypatch.setattr(task_lifecycle, "_ACTIVE_CASCADE_FENCES", {})
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": None)
    monkeypatch.setattr(queue, "append_jsonl", lambda *_args, **_kwargs: None)
    return SimpleNamespace(root=tmp_path, pending=pending, running=running, queue=queue, workers=workers,
                           lifecycle=task_lifecycle)


def _task(task_id, parent=""):
    return {"id": task_id, "root_task_id": "R", "parent_task_id": parent} if parent else {"id": task_id}


def _run(tree, task_id, parent="", **meta):
    tree.running[task_id] = {"task": _task(task_id, parent), "worker_id": 1, **meta}
    return tree.running[task_id]


def _ending(tree, wid, task, **meta):
    """The hard timeout's shape (``queue_timeouts``): the row left RUNNING and the slot carries it, reaping."""
    row = {"task": dict(task), "worker_id": wid, **meta}
    tree.workers.WORKERS[wid] = tree.workers.Worker(wid=wid, proc=None, in_q=None, busy_task_id=task["id"],
                                                    reaping=True, detached_row=row)
    return tree.workers.WORKERS[wid]


def _proven(tree, slot):
    """The reaper's own step once the captured process is proven ended: the slot gives up that task and row."""
    from supervisor.task_reaper import _release_timeout_slot

    _release_timeout_slot({"worker": slot, "meta": slot.detached_row}, tree.queue)
    assert slot.busy_task_id is None and slot.detached_row is None


def _r_a_b_c(tree):
    for task_id, parent in (("R", ""), ("A", "R"), ("C", "B"), ("D", "R")):
        _run(tree, task_id, parent)
    return _ending(tree, 2, _task("B", "A"))


def test_the_view_reads_an_ending_row_over_a_running_attempt_of_its_id_and_copies(tree):
    """RUNNING rows first, then the ending rows; an earlier attempt still ending wins over a later RUNNING one of its
    id (only ``RUNNING[id] is row`` reads as that attempt). A single id's links read RUNNING without a slot walk."""
    from supervisor.worker_pool_lifecycle import occupied_row, occupied_rows

    later = _run(tree, "X", "R", owner_wait=WARM)
    earlier = _ending(tree, 3, _task("X", "R")).detached_row
    ending_only = _ending(tree, 4, _task("B", "A")).detached_row
    with tree.queue._queue_lock:
        view = occupied_rows(tree.running)
        assert list(view) == ["X", "B"] and view["X"] is earlier and view["B"] is ending_only
        assert occupied_row("X", tree.running) is later and occupied_row("B", tree.running) is ending_only
        assert occupied_row("Z", tree.running) is None
    assert tree.running == {"X": later}


def test_an_ending_row_keeps_its_tree_linked_until_its_reaper_proves_the_end(tree):
    """Before, C's chain stopped at B, gone from RUNNING: A's descendants and the admission fence of a cancelled A
    missed C and a grandchild C schedules. Through B's ending row both find them; D, A's sibling, stays outside.
    Once B's end is proven the link leaves with the row."""
    from supervisor.queue_transitions import _live_descendants_locked

    b = _r_a_b_c(tree)
    grandchild = {"id": "E", "root_task_id": "R", "parent_task_id": "C"}
    tree.lifecycle.CANCELLED_ROOT_FENCES["A"] = "2026-12-14T00:00:00Z"

    def seen():
        with tree.queue._queue_lock:
            rows = [(row["task_id"], row["status"]) for row in _live_descendants_locked(tree.queue, "A")]
            return (rows, tree.queue._is_descendant_of(tree.running["C"]["task"], "A"),
                    tree.lifecycle.root_cancellation_fenced(grandchild, "R"),
                    tree.queue._is_descendant_of(tree.running["D"]["task"], "A"))

    assert seen() == ([("C", "running"), ("B", "ending")], True, True, False)
    _proven(tree, b)
    assert seen() == ([], False, False, False)


@pytest.mark.parametrize("b_ends", ["later", "at_c_intent", "at_c_custody"])
def test_wrap_up_on_a_stops_c_through_ending_b_once_and_never_stops_b(tree, monkeypatch, b_ends):
    """The owner's Wrap up on A (``owner_stop._settle_descendants_hard``): C, captured through B under Q, takes its
    own durable intent and custody even when B's reaper proves its end in between. B is fenced only (its reaper ends
    it), and A's tree reads settled once that end is proven, never before. Before: C was never captured and a later
    Wrap up settled A over a running C."""
    from ouroboros import cancel_intents
    from supervisor.owner_stop import _settle_descendants_hard

    b = _r_a_b_c(tree)
    intents, custody = [], []

    def mint(_drive, task_id, **_kwargs):
        intents.append(task_id)
        if b_ends == "at_c_intent":
            _proven(tree, b)

    def take(task_id, **_kwargs):
        custody.append(task_id)
        if b_ends == "at_c_custody":
            _proven(tree, b)
        tree.running.pop(task_id, None)
        return tree.queue.CANCEL_CANCELLED

    monkeypatch.setattr(cancel_intents, "request_cancel", mint)
    monkeypatch.setattr(tree.queue, "cancel_task_custody", take)
    settled = _settle_descendants_hard(tree.queue, "A")
    assert (intents, custody) == (["C"], ["C"]) and set(tree.running) == {"R", "A", "D"}
    assert {"A", "B", "C"} <= set(tree.lifecycle.CANCELLED_ROOT_FENCES)
    assert not {"R", "D"} & set(tree.lifecycle.CANCELLED_ROOT_FENCES)
    if b_ends == "later":
        assert settled is False, "B's process may still write: A's tree is not settled while B ends"
        _proven(tree, b)
        settled = _settle_descendants_hard(tree.queue, "A")
        assert (intents, custody) == (["C"], ["C"]), "nothing is stopped twice"
    assert settled is True


def test_a_cascade_keeps_a_refusal_whose_link_ended_between_sweeps(tree, monkeypatch):
    """A cascade on A: C, captured through ending B, refuses custody while B's reaper proves its end; X, a queued
    child of A, refuses once and is taken by the next sweep. The shorter graph no longer captures C, yet its refusal
    stays open and the cascade answers False. Before: the sweep that took X dropped C's refusal and answered True.
    B takes no intent or custody; D is untouched."""
    from ouroboros import cancel_intents
    from supervisor import owner_stop

    b = _r_a_b_c(tree)
    tree.pending.append(_task("X", "A"))
    intents, custody = [], []

    def take(task_id, **_kwargs):
        custody.append(task_id)
        if task_id == "C":
            _proven(tree, b)
            return tree.queue.CANCEL_FAILED
        if task_id == "X" and custody.count("X") == 1:
            return tree.queue.CANCEL_FAILED
        tree.running.pop(task_id, None)
        tree.pending[:] = [row for row in tree.pending if row["id"] != task_id]
        return tree.queue.CANCEL_CANCELLED

    monkeypatch.setattr(cancel_intents, "request_cancel", lambda _drive, task_id, **_kw: intents.append(task_id))
    monkeypatch.setattr(tree.queue, "cancel_task_custody", take)
    for name, fake in (("_record_cascade_scope", lambda *_a: None), ("_active_intent", lambda *_a, **_k: {}),
                       ("_stop_open_tree_runs", lambda *_a: None), ("_settled_status", lambda *_a: ""),
                       ("task_subtree_is_live", lambda *_a, **_k: False)):
        monkeypatch.setattr(tree.lifecycle, name, fake)
    monkeypatch.setattr(owner_stop, "graceful_summary_suppressed", lambda *_a: True)
    assert tree.lifecycle.cancel_task_by_id("A") is False
    assert custody == ["C", "X", "A", "X"] and intents == ["C", "X", "X"]
    assert set(tree.running) == {"R", "C", "D"} and tree.pending == []


@pytest.mark.parametrize("existing_stop", [False, True], ids=["new-child-intent", "prior-child-intent"])
def test_wrap_up_keeps_a_live_refusal_after_its_ending_bridge_leaves(tree, monkeypatch, existing_stop):
    """Real intent/claim and watchdog owners; only process settlement is a double. The shorter graph loses C,
    but an earlier sweep proved it belongs to A. A waits through C's RUNNING and ending shapes, then arms once."""
    from ouroboros import cancel_intents as ci
    from ouroboros.task_results import write_task_result
    from supervisor import owner_stop, task_reaper, worker_pool_lifecycle

    q, lifecycle = tree.queue, tree.lifecycle
    b = _r_a_b_c(tree)
    c = tree.workers.WORKERS[3] = tree.workers.Worker(wid=3, proc=None, in_q=None, busy_task_id="C")
    tree.running["C"]["worker_id"] = c.wid
    d = tree.running["D"]
    for tid, parent in (("A", "R"), ("B", "A"), ("C", "B"), ("D", "R")):
        write_task_result(tree.root, tid, "running", root_task_id="R", parent_task_id=parent,
                          delegation_role="subagent")
    attempted, controls = [], []
    monkeypatch.setattr(q, "FINALIZATION_GRACE_SEC", 120.0)
    monkeypatch.setattr(q, "get_task_abs_ceiling_sec", lambda: None)
    monkeypatch.setattr(owner_stop, "_child_result_projection", lambda *_a, **_kw: "")
    monkeypatch.setattr(task_reaper, "request_finalization_grace",
                        lambda _drive, tid, _reason, **kw: controls.append(tid) or kw["control_msg_id"])

    def must_not_signal(*_args, **_kw):
        pytest.fail("physical processes must not be touched by this test")

    for name in ("kill_worker_tree", "stop_worker_job", "join_worker"):
        monkeypatch.setattr(worker_pool_lifecycle, name, must_not_signal)
    custody = q.cancel_task_custody

    def take(task_id, **kwargs):
        assert task_id == "C", "the ending bridge and the sibling must never enter custody"
        attempted.append((task_id, kwargs.get("deliver", True)))
        return custody(task_id, **kwargs)

    def refuse(task_id, worker, _meta, *, intent, **_kwargs):
        assert task_id == "C" and worker is c and c.reaping
        assert intent["state"] == ci.INTENT_CLAIMED and intent["task_id"] == "C"
        if b.detached_row is not None:
            _proven(tree, b)
        lifecycle._restore_custody(task_id, worker=worker)
        lifecycle._release_intent_claim(q, task_id, error="fake process still alive", intent=intent)
        return q.CANCEL_FAILED

    monkeypatch.setattr(q, "cancel_task_custody", take)
    monkeypatch.setattr(lifecycle, "_finish_captured_running", refuse)
    prior = ci.request_cancel(tree.root, "C", source="other_stop", requested_by="earlier") if existing_stop else None
    wrap = ci.request_cancel(tree.root, "A", scope=ci.SCOPE_CASCADE, requested_stop_policy=ci.STOP_POLICY_FINALIZE)
    now = owner_stop._requested_ts(wrap)
    assert owner_stop.sweep_owner_stop_hold(q, "A", wrap, now=now)
    assert b.detached_row is None and b.busy_task_id is None
    assert attempted == [("C", False)] and controls == []
    child = ci.active_intent(tree.root, "C")
    assert child["requested_by"] == ("earlier" if existing_stop else "A")
    if prior:
        assert child["request_id"] == prior["request_id"] != wrap["request_id"]

    assert lifecycle.sweep_cancel_intents(now=now + 11) == {"C": q.CANCEL_FAILED, "A": owner_stop.OWNER_STOP_HOLDING}
    assert attempted == [("C", False), ("C", True)] and controls == []
    with q._queue_lock:
        c.reaping, c.detached_row = True, tree.running.pop("C")  # a timeout claims the same C slot
    assert lifecycle.sweep_cancel_intents(now=now + 22)["A"] == owner_stop.OWNER_STOP_HOLDING
    assert controls == []
    _proven(tree, c)
    write_task_result(tree.root, "C", "failed", reason_code="deadline")
    assert lifecycle.sweep_cancel_intents(now=now + 33)["A"] == owner_stop.OWNER_STOP_HOLDING
    assert lifecycle.sweep_cancel_intents(now=now + 44)["A"] == owner_stop.OWNER_STOP_HOLDING
    assert controls == ["A"] and tree.running["D"] is d
    assert "_owner_stop_unsettled" not in tree.running["A"]
    assert "D" not in lifecycle.CANCELLED_ROOT_FENCES and ci.active_intent(tree.root, "B") is None


@pytest.mark.parametrize("first_exit", ["bridge-first", "leaf-first", "bridge-during-first-pass",
                                        "bridge-before-first-pass", "bridge-after-intent",
                                        "bridge-after-intent-leaf-detaches-first"])
def test_wrap_up_waits_for_both_already_ending_descendants(tree, monkeypatch, first_exit):
    """Timeouts detach B and C under Q. Losing the bridge B at any handoff cannot deliver Wrap up early to A.

    E is ending under A's sibling D. Sharing R with C does not give E a hold over A.
    """
    from ouroboros import cancel_intents as ci
    from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, _mailbox_path, mail_records
    from ouroboros.task_results import write_task_result
    from supervisor import owner_stop, queue_timeouts, task_reaper, worker_pool_lifecycle

    q, lifecycle = tree.queue, tree.lifecycle
    _run(tree, "R")
    a, sibling = _run(tree, "A", "R"), _run(tree, "D", "R")
    for tid, parent in (("A", "R"), ("B", "A"), ("C", "B"), ("D", "R"), ("E", "D")):
        write_task_result(tree.root, tid, "running", root_task_id="R", parent_task_id=parent,
                          delegation_role="subagent")
    children = (("B", "A"), ("C", "B"))
    if first_exit == "bridge-after-intent-leaf-detaches-first":
        children = children[::-1]
    slots = {}
    for wid, (tid, parent) in enumerate((*children, ("E", "D")), start=2):
        meta = _run(tree, tid, parent, worker_id=wid, started_at=1.0, finalization_requested_at=100.0)
        meta["task"]["deadline_at"] = "1970-01-01T00:01:40Z"
        slots[tid] = tree.workers.WORKERS[wid] = tree.workers.Worker(wid=wid, proc=None, in_q=None, busy_task_id=tid)
    b, c, e = (slots[tid] for tid in ("B", "C", "E"))

    def confirm_exit(slot):
        tid = slot.busy_task_id
        task_reaper._release_timeout_slot(jobs_by_id[tid], q)
        assert slot.busy_task_id is None and slot.detached_row is None
        write_task_result(tree.root, tid, "failed", reason_code="deadline")

    def must_not_stop(*_args, **_kwargs):
        pytest.fail("Wrap up must not take custody or signal a process in this tree")

    notices, jobs = [], []
    monkeypatch.setattr(tree.workers, "get_event_q", lambda: SimpleNamespace(put=notices.append))
    monkeypatch.setattr(owner_stop, "_child_result_projection", lambda *_a, **_kw: "")
    monkeypatch.setattr(q, "FINALIZATION_GRACE_SEC", 120.0)
    monkeypatch.setattr(q, "get_task_abs_ceiling_sec", lambda: None)
    monkeypatch.setattr(q, "get_task_idle_timeout_sec", lambda: 600.0)
    monkeypatch.setattr(q, "cancel_task_custody", must_not_stop)
    for name in ("kill_worker_tree", "stop_worker_job", "join_worker"):
        monkeypatch.setattr(worker_pool_lifecycle, name, must_not_stop)
    monkeypatch.setattr(q, "_ensure_reaper_started", lambda: None)
    monkeypatch.setattr(q, "_reap_queue", SimpleNamespace(put=jobs.append))
    monkeypatch.setattr(queue_timeouts, "record_execution_close", lambda *_a: None)
    with q._queue_lock:
        queue_timeouts._enforce_task_timeouts_locked(tree.workers, 221.0, 0, {})
    assert [job["task_id"] for job in jobs] == [*slots]
    jobs_by_id = {job["task_id"]: job for job in jobs}
    assert all(slot.detached_row is jobs_by_id[tid]["meta"] for tid, slot in slots.items())

    if first_exit in ("bridge-before-first-pass", "bridge-during-first-pass"):
        sweep = lifecycle._cancel_subtree_sweep

        def sweep_at_release(*args, **kwargs):
            if first_exit == "bridge-before-first-pass" and b.detached_row is not None:
                # The reaper wins between the initial episode lookup and the sweep's locked census.
                confirm_exit(b)
            outcome = sweep(*args, **kwargs)
            if first_exit == "bridge-during-first-pass" and b.detached_row is not None:
                # The real sweep captured and fenced both slots; the reaper now wins the race to the next census.
                assert {"B", "C"} <= set(lifecycle.CANCELLED_ROOT_FENCES)
                confirm_exit(b)
            return outcome

        monkeypatch.setattr(lifecycle, "_cancel_subtree_sweep", sweep_at_release)

    wrap = ci.request_cancel(tree.root, "A", scope=ci.SCOPE_CASCADE, requested_stop_policy=ci.STOP_POLICY_FINALIZE)
    now = owner_stop._requested_ts(wrap)
    control_id = owner_stop.owner_stop_control_id(wrap)

    released_before_handler = first_exit in ("bridge-after-intent", "bridge-after-intent-leaf-detaches-first")
    if released_before_handler:
        confirm_exit(b)  # The durable request was accepted, but its handler has not run yet.

    def controls():
        return [(tid, row["msg_id"]) for tid in ("R", "A", "B", "C", "D", "E")
                for row in mail_records(_mailbox_path(tree.root, tid)) if row.get("kind") == KIND_FINALIZE_NOW]

    assert owner_stop.sweep_owner_stop_hold(q, "A", wrap, now=now)
    assert controls() == [] and notices == [], "the initial pass must not arm before both exits"
    if released_before_handler or first_exit == "bridge-before-first-pass":
        assert not {"B", "C"} & lifecycle.CANCELLED_ROOT_FENCES.keys(), "timeout lineage is only a wait witness"
    first, last = (c, b) if first_exit == "leaf-first" else (b, c)
    if first_exit in ("bridge-first", "leaf-first"):
        confirm_exit(first)
    assert first.detached_row is None and last.detached_row is not None
    held = {"A": owner_stop.OWNER_STOP_HOLDING}
    assert lifecycle.sweep_cancel_intents(now=now + 11) == held
    assert controls() == [] and notices == [], "the watchdog must wait for the still-occupied slot"

    confirm_exit(last)
    assert lifecycle.sweep_cancel_intents(now=now + 22) == held
    assert lifecycle.sweep_cancel_intents(now=now + 33) == held
    assert controls() == [("A", control_id)] and [notice["task_id"] for notice in notices] == ["A"]
    assert a["finalization_control_msg_id"] == control_id
    assert "_owner_stop_unsettled" not in a
    assert set(ci.active_intents(tree.root)) == {"A"}
    assert tree.running["D"] is sibling and e.busy_task_id == "E" and e.detached_row is jobs_by_id["E"]["meta"]
    assert not {"D", "E"} & lifecycle.CANCELLED_ROOT_FENCES.keys()


def test_owner_pause_books_read_an_ending_member_as_running_and_never_warm(tree, tmp_path):
    """The Pause books (``_members_locked``: the tree's census, its signature and the settling pass) read an ending
    member as running and never saved warm, whatever wait its row carried or however a later attempt of its id is
    parked; a RUNNING member keeps its own meta. An ending root names its tree's drive. Before, the books read
    RUNNING only, so a tree whose last writer was ending read answered."""
    from supervisor.owner_pause_control import _members_locked, _root_drive, warm_paused_member

    _run(tree, "R")
    _run(tree, "M", "R", owner_wait=WARM)
    _run(tree, "X", "R", owner_wait=WARM)
    ending = [_ending(tree, 3, _task("E", "R"), owner_wait=WARM), _ending(tree, 4, _task("X", "R")),
              _ending(tree, 5, {"id": "S", "budget_drive_root": str(tmp_path / "elsewhere")})]

    def warm():
        with tree.queue._queue_lock:
            return {task_id: warm_paused_member(meta) for task_id, meta in _members_locked(tree.queue, {"R"})["R"]}

    assert warm() == {"R": False, "M": True, "X": False, "E": False}
    assert _root_drive(tree.queue, "S") == tmp_path / "elsewhere"
    for slot in ending:
        _proven(tree, slot)
    assert warm() == {"R": False, "M": True, "X": True}
    assert _root_drive(tree.queue, "S") == tmp_path


def test_the_writer_census_names_an_id_whose_earlier_attempt_still_ends(tree):
    """Continue, Resume and Pause admit over one writer census. A later attempt of an id parked warm is saved, but
    while the earlier attempt's row ends its process may write: the id holds as a running member until that end is
    proven (as before this view, whose RUNNING-first form would have hidden it)."""
    from supervisor.tree_census import conflicting_writers

    _run(tree, "X", "R", owner_wait=WARM)
    earlier = _ending(tree, 3, _task("X", "R"))
    held = {"kind": "running_member", "task_id": "X"}

    def census():
        return conflicting_writers(tree.queue, "R", drive_root=tree.root, owner_pause_fence_id="pause")

    assert held in census()
    _proven(tree, earlier)
    assert held not in census()


def test_coop_checkpoints_wait_for_an_ending_member_that_the_active_cap_never_counts(tree, tmp_path, monkeypatch):
    """Both coop triggers and the off-loop revalidation read the tree through the view: an ending subagent, and for
    the quiescence trigger the root's own ending row, keep a settled root's pile uncommitted until its reaper proves
    the end; the active-subagent cap counts only its own maps. Before, the pile was committed under a writer."""
    import ouroboros.coop_checkpoint as coop_commit
    from ouroboros.task_results import write_task_result
    from supervisor import events_coop_checkpoint as coop

    write_task_result(tmp_path, "q9-root", "failed", reason_code="budget_exhausted", title="Pile")
    child = {"id": "child", "root_task_id": "q9-root", "parent_task_id": "q9-root", "delegation_role": "subagent"}
    helper = _ending(tree, 6, {**child, "id": "helper"})
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, PENDING=[], RUNNING={})
    spawn, spawned, commits = coop._spawn_coop_checkpoint, [], []

    def commit(_drive, _root, *, title="", has_live_tree_tasks=False):
        commits.append(has_live_tree_tasks)
        return []

    monkeypatch.setattr(coop, "_spawn_coop_checkpoint", lambda _ctx, _root, *, title, trigger: spawned.append(trigger))
    monkeypatch.setattr(coop_commit, "checkpoint_commit_coop_roots", commit)

    def triggers():
        coop._maybe_checkpoint_coop_on_tree_quiescence(ctx, child, "child")
        coop._checkpoint_coop_roots_on_root_done(ctx, {"id": "q9-root"}, "q9-root")

    triggers()
    spawn(ctx, "q9-root", title="Pile", trigger="tree_quiescence").join(timeout=30)
    assert spawned == [] and commits == [True]
    assert coop._active_subagent_count("q9-root", ctx.PENDING, ctx.RUNNING) == 0
    _proven(tree, helper)
    triggers()
    spawn(ctx, "q9-root", title="Pile", trigger="tree_quiescence").join(timeout=30)
    assert spawned == ["tree_quiescence", "root_done"] and commits == [True, False]
    root = _ending(tree, 7, {"id": "q9-root"})
    coop._maybe_checkpoint_coop_on_tree_quiescence(ctx, child, "child")
    assert spawned == ["tree_quiescence", "root_done"]
    assert coop._tree_live(ctx, "q9-root", root_too=True) and not coop._tree_live(ctx, "q9-root")
    _proven(tree, root)
    coop._maybe_checkpoint_coop_on_tree_quiescence(ctx, child, "child")
    assert spawned == ["tree_quiescence", "root_done", "tree_quiescence"]


def test_project_deletion_waits_for_an_ending_writer_and_never_cascades_it(tree, tmp_path, monkeypatch):
    """A bound root whose row a timeout took (``w``) may still write into the room until its reaper proves the end.
    The deletion cascades only its live child (an ending row is never a cascade root or a second stop) and
    tombstones once that end is proven, inside its bounded wind-down. Before, the room was tombstoned at once."""
    import time

    from ouroboros import cancel_intents
    from ouroboros.projects_registry import (begin_project_deletion, bind_task_to_project, create_project,
                                             get_reserved_project)
    from supervisor import queue_transitions

    project = create_project(tmp_path, "q9-room", name="Room")
    bind_task_to_project(tmp_path, "w", "q9-room", origin={"absent": "system"})
    writer = _ending(tree, 8, {"id": "w", "root_task_id": "w"})
    tree.running["wc"] = {"task": {"id": "wc", "root_task_id": "w", "parent_task_id": "w"}, "worker_id": 1}
    cascaded, intents, waits = [], [], []

    def wind_down(seconds):
        waits.append((seconds, get_reserved_project(tmp_path, "q9-room")["lifecycle"]))
        _proven(tree, writer)

    monkeypatch.setattr(tree.queue, "cancel_task_by_id",
                        lambda task_id: cascaded.append(task_id) or tree.running.pop(task_id, None) is not None)
    monkeypatch.setattr(cancel_intents, "request_cancel", lambda _drive, task_id, **_kw: intents.append(task_id))
    monkeypatch.setattr(queue_transitions, "task_has_live_ownership", lambda *_a, **_k: True)
    monkeypatch.setattr(queue_transitions, "_broadcast_projects_changed", lambda *_a: None)
    assert sorted(queue_transitions._live_project_task_ids(tmp_path, "q9-room")) == ["w", "wc"]
    assert queue_transitions._live_project_task_ids(tmp_path, "q9-room", roots_only=True) == ["wc"]
    begin_project_deletion(tmp_path, "q9-room")
    monkeypatch.setattr(time, "sleep", wind_down)
    queue_transitions.run_project_deletion(tmp_path, "q9-room", project["chat_id"])
    assert (cascaded, intents) == (["wc"], ["wc"])
    assert waits == [(queue_transitions._WIND_DOWN_SLEEP_SEC, "deleting")]
    assert get_reserved_project(tmp_path, "q9-room")["lifecycle"] == "tombstoned"
