"""A sleep is its actor's wait, never a stop of its tree.

Driven through the real consumers: the sleep's arming and both of its censuses (``model_sleep``),
the exact park (``budget_pause``) and the supervisor's install, the launch gate every member's
tool, model and run start passes (``owner_pause.launch_admission``), the assignment chooser with
its tree-scoped folder lane (``project_lease.lane_holders``), the sleep-wake pass and its grant,
and the queue snapshot's restore. A cold root's children start and run; its tree keeps the lane
while they live and a foreign root working in that folder waits; the owner's Pause still holds them.
A delegated engine run that writes a folder itself keeps it for its tree until custody proves its end (#6932).
Each guard is shown firing beside the case it lets through.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests._budget_pause_exact_helpers import (
    IN_PLACE, _delegated, _fast_hold, _idle_worker, _install_queue, _loop_ctx, _quiet_external, _supervisor_ctx, cold_park,
)

DIRECT = {"workspace_kind": "directory", "strategy": "direct"}


def _folder(root) -> str:
    """The room's folder every work here writes in: the lane a sleeping tree keeps (``project_lease``)."""
    folder = root / "room-folder"
    folder.mkdir(exist_ok=True)
    return str(folder)


def _task(root, task_id, *, tree="", status="running", project="room", **stored):
    """A root (no ``tree``) or ``tree``'s subagent working in the room's folder: its stored result and the task
    its queue row carries. A subagent here writes that folder in place, as its admitted constraint says (a
    read-only one keeps its tree no lane, ``project_lease._reads_only``)."""
    from ouroboros.task_results import write_task_result

    lineage = ({"root_task_id": tree, "parent_task_id": tree, "delegation_role": "subagent"} if tree
               else {"root_task_id": task_id})
    write_task_result(root, task_id, status, chat_id=0, project_id=project, **lineage, **stored)
    writes = {"task_constraint": {"mode": "acting_subagent", "surface": "external_workspace",
                                  "write_root": _folder(root)}} if tree else {}
    return {"id": task_id, "type": "task", "chat_id": 0, "_attempt": 1, "project_id": project,
            "workspace_root": _folder(root), "workspace_mode": "external", **writes,
            "budget_drive_root": str(root), **lineage, **({} if status == "running" else {"admitted_dispatch": "none"})}


def _run(workers, task):
    workers.RUNNING[task["id"]] = {"task": task, "worker_id": None, "attempt": 1}
    return task


def _launch(root, task_id, tree):
    """One member launch through the gate its tool calls, model sends and run starts share."""
    from ouroboros.owner_pause import launch_admission

    with launch_admission(SimpleNamespace(task_id=task_id, root_task_id=tree, drive_root=root)):
        return True


def _eligible(queue, workers, task):
    from supervisor.worker_assignment import _candidate_ineligible

    return not _candidate_ineligible(queue, task, 5.0, list(workers.RUNNING.values()))


def _writing(root, workers, task_id, tree):
    """A running native child in the middle of a write: its tool call is handed off and unreturned."""
    return _run(workers, _task(root, task_id, tree=tree, launch_handoffs={"op-1": {"tool": "write_file"}}))


def _admission(rows):
    """Each queued row's Project basis and the restore hold over it, if any."""
    return {task["id"]: (task.get("_project_admission"), task.get("_project_admission_restore_hold"))
            for task in rows}


def test_a_cold_roots_writing_child_runs_and_a_foreign_root_in_its_folder_waits(tmp_path, monkeypatch):
    from ouroboros.owner_pause import OwnerPauseRefused
    from ouroboros.project_lease import lane_holders

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _run(workers, _task(tmp_path, "root"))
    _writing(tmp_path, workers, "kid", "root")
    queued_kid = _task(tmp_path, "kid-2", tree="root", status="scheduled")
    foreign, foreign_kid = _task(tmp_path, "foreign", status="scheduled"), _task(
        tmp_path, "foreign-kid", tree="foreign", status="scheduled")
    workers.PENDING.extend([queued_kid, foreign, foreign_kid])
    cold_park(tmp_path, monkeypatch, workers, queue, "root", tasks=["kid"])
    assert list(workers.RUNNING) == ["kid"] and workers.PENDING[-1]["_budget_pause"]["reason"] == "sleep"
    lane = ("folder", _folder(tmp_path))
    assert lane_holders(workers.RUNNING.values(), workers.PENDING) == {
        lane: {"root"}, lane + ("acting",): {"root"}}, "the running in-place writer acts for its tree"
    assert _launch(tmp_path, "kid", "root"), "the sleeping root fences no launch of its child"
    with pytest.raises(OwnerPauseRefused, match="model_sleep"):
        _launch(tmp_path, "root", "root")  # its own sleep still fences the sleeper's own late launch
    assert _eligible(queue, workers, queued_kid), "a child of the sleeping tree starts under its lane"
    assert not _eligible(queue, workers, foreign), "a foreign root in the folder waits for that lane"
    assert not _eligible(queue, workers, foreign_kid), "so does a child of another tree"
    workers.RUNNING.pop("kid")
    workers.PENDING.remove(queued_kid)  # the tree's members ended: a sleep alone keeps no lane
    assert lane_holders(workers.RUNNING.values(), workers.PENDING) == {}
    assert _eligible(queue, workers, foreign) and _eligible(queue, workers, foreign_kid)


def test_a_parent_sleeps_cold_beside_running_and_queued_children_and_they_start(tmp_path, monkeypatch):
    from ouroboros import model_sleep
    from tests.worker_pool_support import affirm_ready

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    _run(workers, _task(tmp_path, "root"))
    _writing(tmp_path, workers, "kid-run", "root")
    workers.PENDING.append(_task(tmp_path, "kid-queued", tree="root", status="scheduled"))
    pause = cold_park(tmp_path, monkeypatch, workers, queue, "root", tasks=["kid-run", "kid-queued"])
    assert pause["reason"] == "sleep" and pause["sleep"]["tasks"] == ["kid-run", "kid-queued"]
    sent = []
    workers.WORKERS[0] = affirm_ready(SimpleNamespace(wid=0, busy_task_id=None, reaping=False,
                                                      in_q=SimpleNamespace(put=lambda task: sent.append(dict(task)))))
    workers.assign_tasks()
    assert [task["id"] for task in sent] == ["kid-queued"], "the queued child starts while its parent sleeps"
    assert {"kid-queued", "kid-run"} <= set(workers.RUNNING)
    # Only what no live row of the tree carries still holds a cold sleep, and only the sleep that releases the
    # tree's folder lane: a root's that holds one, held by an ENDED child's open handoff.
    _task(tmp_path, "other", project="other-room")
    _task(tmp_path, "other-kid", tree="other", status="failed", project="other-room",
          launch_handoffs={"op-1": {"tool": "x"}})
    other, _limit = _loop_ctx(tmp_path, "other")
    other.task_metadata = {"root_task_id": "other", "project_id": "other-room"}
    other.workspace_root, other.workspace_mode = _folder(tmp_path), "external"  # the lane its cold sleep releases
    with pytest.raises(model_sleep.ColdSleepBlocked, match="member_custody other-kid"):
        model_sleep.request_sleep(other, model_sleep.selectors(other, wake_after_sec=60), model_sleep.MODE_COLD)
    # A helper of that tree, or a root with no folder, releases no lane: the sibling's leftover is the sibling's.
    _task(tmp_path, "other-helper", tree="other", project="other-room")
    helper, _limit = _loop_ctx(tmp_path, "other-helper")
    helper.task_metadata = {"root_task_id": "other", "parent_task_id": "other", "project_id": "other-room"}
    assert model_sleep.request_sleep(helper, model_sleep.selectors(helper, wake_after_sec=60),
                                     model_sleep.MODE_COLD)["reason"] == "sleep_armed"
    other.workspace_root, other.workspace_mode = None, ""
    assert model_sleep.request_sleep(other, model_sleep.selectors(other, wake_after_sec=60),
                                     model_sleep.MODE_COLD)["reason"] == "sleep_armed"


def test_at_one_worker_a_parents_unnamed_wait_on_its_queued_child_frees_the_worker_for_it(tmp_path, monkeypatch):
    """Owner Q2=A at C=1, through the public tool: while the parent runs, the queued child waits for the one
    worker; ``wait_task(timeout_sec=600)`` with no named mode sleeps cold, the park releases that worker and the
    child starts on it (an in-slot wait, the old default, kept the worker the child needed)."""
    import json

    from ouroboros import budget_pause as bp
    from ouroboros.tools.control_task_results import _wait_for_task
    from supervisor.events_budget import install_exact_budget_pause
    from tests.worker_pool_support import affirm_ready

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    _run(workers, _task(tmp_path, "root"))
    workers.PENDING.append(_task(tmp_path, "kid", tree="root", status="scheduled"))
    sent = []
    workers.WORKERS[0] = affirm_ready(SimpleNamespace(wid=0, busy_task_id="root", reaping=False,
                                                      in_q=SimpleNamespace(put=lambda task: sent.append(dict(task)))))
    assert list(workers.WORKERS) == [0], "one installed slot; the fixed pool never starts another"
    workers.assign_tasks()
    assert sent == [], "the running parent holds the one worker"
    ctx, limit = _loop_ctx(tmp_path, "root")
    ctx.task_metadata = {"root_task_id": "root"}
    _fast_hold(monkeypatch, bp)
    _quiet_external(monkeypatch, bp)
    armed = json.loads(_wait_for_task(ctx, "kid", timeout_sec=600))
    assert armed["reason"] == "sleep_armed" and armed["mode"] == "cold" and "kept_process" not in armed, armed
    try:
        with pytest.raises(bp.BudgetPauseRequested) as raised:
            bp.enter_cold_sleep(limit)
    finally:
        bp.end_dispatch_fence("root")
    install_exact_budget_pause(_supervisor_ctx(tmp_path, workers, queue, [], []), "root",
                               bp.exact_pause_marker(raised.value.pause)["checkpoint"])
    workers.WORKERS[0].busy_task_id = None  # the parked parent's worker is free
    workers.assign_tasks()
    assert [task["id"] for task in sent] == ["kid"], "the queued child starts on the one worker its parent left"


def test_the_owners_pause_of_the_tree_still_holds_a_sleeping_roots_members(tmp_path, monkeypatch):
    from ouroboros import owner_pause
    from ouroboros.owner_mailbox import write_owner_message
    from supervisor.events_budget import budget_resume_dispatch_allowed
    from supervisor.sleep_wake import wake_ready_sleepers

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    _run(workers, _task(tmp_path, "root"))
    _writing(tmp_path, workers, "kid", "root")
    _run(workers, _task(tmp_path, "napper", tree="root"))
    workers.PENDING.append(_task(tmp_path, "kid-queued", tree="root", status="scheduled"))
    cold_park(tmp_path, monkeypatch, workers, queue, "napper", tree="root")  # beside its running root and sibling
    cold_park(tmp_path, monkeypatch, workers, queue, "root", tasks=["kid"])
    napper = next(task for task in workers.PENDING if task["id"] == "napper")
    assert write_owner_message(tmp_path, "come back", "napper", msg_id="napper-wake")
    owner_pause.install_fence(tmp_path, "root", request_id="owner")
    vetoed = {row["task_id"]: row for row in wake_ready_sleepers(queue)}
    assert vetoed["napper"].get("veto") == "owner_pause", vetoed
    for member in ("kid", "kid-queued"):
        with pytest.raises(owner_pause.OwnerPauseRefused, match="owner_pause"):
            _launch(tmp_path, member, "root")
    owner_pause.release_fence(tmp_path, "root", reason="owner_resume")
    woke = {row["task_id"]: row for row in wake_ready_sleepers(queue)}
    assert woke["napper"]["ok"] is True, woke
    assert budget_resume_dispatch_allowed(queue, napper) is True, "a sleeping root does not hold its child's wake"
    assert _eligible(queue, workers, napper) and _launch(tmp_path, "kid", "root") and _launch(tmp_path, "kid-queued", "root")


def test_a_restart_keeps_a_cold_roots_lane_and_its_live_children(tmp_path, monkeypatch):
    from ouroboros.project_lease import folder_file_ids, lane_holders
    from ouroboros.projects_registry import create_project, project_admission_view
    from supervisor.events_budget import budget_hold_fact
    from tests.worker_pool_support import affirm_ready

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    create_project(tmp_path, "room", name="Room")
    # Each row is admitted to its registered room, and restore keeps that basis. A saved row without one waits
    # held, never starting (``test_project_assignment_layer``).
    basis = project_admission_view(tmp_path, "room", frozen=True)
    for task in (_task(tmp_path, "root"), _task(tmp_path, "kid", tree="root", status="scheduled"),
                 _task(tmp_path, "foreign", status="scheduled")):
        assert not queue.enqueue_task(task, project_admission=basis).get("_admission_blocked"), task["id"]
    sent = []  # the root is first in the queue: the one worker launches it, marking its dispatch; the rest wait
    workers.WORKERS[0] = affirm_ready(SimpleNamespace(wid=0, busy_task_id=None, reaping=False,
                                                      in_q=SimpleNamespace(put=lambda task: sent.append(dict(task)))))
    workers.assign_tasks()
    assert [task["id"] for task in sent] == ["root"] and list(workers.RUNNING) == ["root"]
    cold_park(tmp_path, monkeypatch, workers, queue, "root", tasks=["kid"])
    admitted = {task_id: (basis, None) for task_id in ("root", "kid", "foreign")}
    assert _admission(workers.PENDING) == admitted
    assert queue.persist_queue_snapshot(reason="before_update")  # an update or crash: no owner Restart or Panic
    workers.PENDING[:] = []
    assert queue.restore_pending_from_snapshot() == 3
    rows = {task["id"]: task for task in workers.PENDING}
    assert _admission(workers.PENDING) == admitted, "restore keeps each basis: no legacy stamp, no Project hold"
    assert rows["root"]["_budget_pause"]["reason"] == "sleep" and budget_hold_fact(rows["root"]) is None
    # Unacknowledged queued work waits for an explicit Resume (the restart's own rule, untouched here);
    # the sleeping root's tree keeps its lane across the restart all the same.
    folder = _folder(tmp_path)
    alias = {("directory", identity): {"root"} for identity in folder_file_ids([folder]).values()}
    assert lane_holders(workers.RUNNING.values(), workers.PENDING) == {("folder", folder): {"root"}, **alias}
    for task_id in ("kid", "foreign"):
        assert queue.resume_budget_paused_task(task_id)["ok"], task_id
    assert _eligible(queue, workers, rows["kid"]) and _launch(tmp_path, "kid", "root")
    assert not _eligible(queue, workers, rows["foreign"]), "a foreign root in the folder still waits"
    workers.PENDING.remove(rows["kid"])
    assert _eligible(queue, workers, rows["foreign"]), "once the tree has no live member the lane is free"


@pytest.mark.parametrize("author, ref", [("helper", IN_PLACE), ("helper", DIRECT), ("root", DIRECT), ("gone", IN_PLACE)],
                         ids=["helper-git", "helper-folder", "root-folder", "gone-git"])
def test_a_delegated_writer_keeps_its_folder_after_its_author_stopped_running(tmp_path, monkeypatch, author, ref):
    """#6932: an engine run goes on writing a folder while its author sleeps, or after its row left the queue. Another
    tree waits for that folder until custody proves the run's end, and its card is told whose it is; the run's own
    tree and work in another folder start."""
    from supervisor import dispatch_choice

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    shared, other, roots = _folder(tmp_path), tmp_path / "other-folder", tmp_path / "roots-folder"
    other.mkdir(), roots.mkdir()
    writer, tree = ("kid", "root") if author == "helper" else ("root", "")
    if tree:  # it writes a folder of its own, its root another one
        _run(workers, {**_task(tmp_path, "root"), "workspace_root": str(roots)})
    _run(workers, _task(tmp_path, writer, tree=tree))
    prove_its_end = _delegated(tmp_path, writer, shared, ref, tree="root")  # started while its author works
    if author == "gone":
        workers.RUNNING.pop(writer)
    else:
        cold_park(tmp_path, monkeypatch, workers, queue, writer, tree=tree, keeps_runs=True)
    workers.PENDING += [_task(tmp_path, "foreign", status="scheduled"),
                        {**_task(tmp_path, "elsewhere", status="scheduled"), "workspace_root": str(other)}]
    sent = []
    _idle_worker(workers, sent)
    workers.assign_tasks()
    assert [task["id"] for task in sent] == ["elsewhere"], "the writer's folder is taken, another one is not"
    with queue._queue_lock:
        assert dispatch_choice.lane_waits() == {"foreign": {
            "lane": "folder", "task_id": "root", "project_id": "" if author == "gone" else "room", "folder": shared}}
    assert _eligible(queue, workers, _task(tmp_path, "sibling", tree="root", status="scheduled")), "its own tree goes on"
    assert not _eligible(queue, workers, _task(tmp_path, "foreign-kid", tree="foreign", status="scheduled"))
    assert prove_its_end()
    workers.WORKERS[0].busy_task_id = None
    workers.assign_tasks()
    assert [task["id"] for task in sent] == ["elsewhere", "foreign"]


@pytest.mark.parametrize("root", ["gone", "a chat turn"])
def test_a_writing_helper_keeps_its_folder_whatever_became_of_its_root(tmp_path, monkeypatch, root):
    """#6932: a helper goes on after its root ended, or works for a chat turn, which holds no lane. The folder it writes
    in place stays its tree's before it starts a run there, for it may at any moment, and after it left one at work."""
    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    if root == "a chat turn":
        _run(workers, {**_task(tmp_path, "root"), "_is_direct_chat": True})
        workers.RUNNING["root"]["lane"] = "conversation"
    _run(workers, _task(tmp_path, "kid", tree="root"))
    workers.PENDING.append(_task(tmp_path, "foreign", status="scheduled"))
    sent = []
    _idle_worker(workers, sent)
    workers.assign_tasks()
    assert sent == []
    prove_its_end = _delegated(tmp_path, "kid", _folder(tmp_path), IN_PLACE, tree="root")
    workers.RUNNING.pop("kid")
    workers.assign_tasks()
    assert sent == []
    assert prove_its_end()
    workers.assign_tasks()
    assert [task["id"] for task in sent] == ["foreign"]


def test_a_chat_turn_sent_to_the_background_waits_for_any_delegated_writer_in_its_rooms_folder(tmp_path, monkeypatch):
    """#6932: whoever asked for the run, gone from the queue or not, and by whatever path the run names the folder. The
    turn itself names it only by its room."""
    from supervisor import dispatch_choice

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    shared = _folder(tmp_path)
    prove_its_end = _delegated(tmp_path, "author", f"{shared}/../room-folder", DIRECT)
    turn = {**_task(tmp_path, "turn", status="scheduled"), "workspace_root": "", "workspace_mode": "",
            "_is_direct_chat": True, "detached_at": 1.0,
            "_project_admission": {"project_id": "room", "project": {"id": "room", "working_dir": shared}}}
    workers.PENDING.append(turn)
    assert dispatch_choice.choose(queue, 5.0, ()) == []
    with queue._queue_lock:
        assert dispatch_choice.lane_waits() == {
            "turn": {"lane": "folder", "task_id": "author", "project_id": "", "folder": shared}}
    assert prove_its_end()
    assert dispatch_choice.choose(queue, 5.0, ()) == [turn]


def test_a_payers_custody_is_read_wherever_a_row_names_it_and_its_damage_holds_only_its_own_work(tmp_path, monkeypatch):
    """#6932: a run is recorded on the drive its author pays from, which a row may name only in its metadata. Its writer
    counts there, also once no row names that drive. While that custody cannot be read, only the work it pays waits."""
    from ouroboros import delegate_custody_current
    from supervisor import dispatch_choice, worker_assignment

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(worker_assignment, "_PAID_AT_LIMIT", {"paid": False})  # its payer has the money
    shared, payer = _folder(tmp_path), tmp_path / "payer"
    payer.mkdir()
    _run(workers, {**_task(payer, "author"), "workspace_root": "", "workspace_mode": "", "budget_drive_root": "",
                   "metadata": {"budget_drive_root": str(payer)}})
    prove_its_end = _delegated(payer, "author", shared, IN_PLACE)
    foreign = _task(tmp_path, "foreign", status="scheduled")
    workers.PENDING.append(foreign)
    assert dispatch_choice.choose(queue, 5.0, ()) == []
    workers.RUNNING.pop("author")
    assert dispatch_choice.choose(queue, 5.0, ()) == []
    assert prove_its_end()
    assert dispatch_choice.choose(queue, 5.0, ()) == [foreign]
    paid = _task(payer, "paid", status="scheduled")  # it works in a folder of its own
    workers.PENDING.append(paid)
    assert dispatch_choice.choose(queue, 5.0, (), limit=2) == [foreign, paid]
    real = delegate_custody_current.open_direct_work

    def unreadable(root, seen=None):
        if root == payer:
            raise OSError("custody unreadable")
        return real(root, seen)

    monkeypatch.setattr(delegate_custody_current, "open_direct_work", unreadable)
    assert dispatch_choice.choose(queue, 5.0, (), limit=2) == [foreign]


def test_a_full_pool_goes_on_naming_the_writer_a_work_waits_for_and_reads_its_custody_once(tmp_path, monkeypatch):
    """A full pool still names each waiter's blocker. Alias changes need no custody reparse."""
    from ouroboros import delegate_custody_current, project_lease
    from supervisor import dispatch_choice

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    shared, desk = _folder(tmp_path), tmp_path / "desk"
    desk.mkdir()
    _run(workers, {**_task(tmp_path, "author", project="writers"), "workspace_root": str(desk)})
    alias, third = str(tmp_path / "alias"), str(tmp_path / "third")
    ids = {shared: (1, 2), alias: (1, 2), third: (1, 2)}

    def read_id(path):
        assert not queue._queue_lock._is_owned()
        return ids.get(str(path))

    monkeypatch.setattr("ouroboros.workspace_admission.directory_file_id", read_id)
    prove_its_end = _delegated(tmp_path, "author", alias, IN_PLACE)
    workers.PENDING.extend([
        _task(tmp_path, "foreign", status="scheduled"),
        {**_task(tmp_path, "later", status="scheduled"), "workspace_root": third},
    ])
    _idle_worker(workers, [])
    workers.WORKERS[0].busy_task_id = "author"
    calls = []

    def counted(owner, name):
        real = getattr(owner, name)
        monkeypatch.setattr(owner, name, lambda *args: calls.append(name) or real(*args))

    def waits():
        workers.assign_tasks()
        with queue._queue_lock:
            return dispatch_choice.lane_waits()

    counted(delegate_custody_current, "_decode_all")
    counted(project_lease, "writer_rows")
    blocker = {"lane": "folder", "task_id": "author", "project_id": "writers"}
    said = {"foreign": {**blocker, "folder": shared}, "later": {**blocker, "folder": third}}
    assert [waits() for _tick in range(4)] == [said] * 4
    ids[alias] = (1, 3)
    assert not waits()
    ids[shared] = (1, 3)
    assert waits() == {"foreign": said["foreign"]}
    ids[shared], ids[third] = ids[third], ids[shared]
    assert waits() == {"later": said["later"]}
    assert calls == ["_decode_all", "writer_rows"]
    assert prove_its_end()
    calls.clear()
    assert waits() == {} and calls == ["_decode_all", "writer_rows"]


def test_only_a_run_or_start_that_may_write_the_folder_itself_holds_it(tmp_path, monkeypatch):
    """A reader, a private copy, another computer's folder and another folder hold nothing here. A start nobody answered
    yet does, by whatever path it names the folder, until custody drops it."""
    from ouroboros import delegate_custody as custody

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    shared = _folder(tmp_path)
    (tmp_path / "other-folder").mkdir()
    _delegated(tmp_path, "author", shared, {}, run_id="reader")
    _delegated(tmp_path, "author", shared, {"workspace_kind": "git", "strategy": "copy"}, run_id="copy")
    _delegated(tmp_path, "author", tmp_path / "other-folder", IN_PLACE, run_id="elsewhere")
    _delegated(tmp_path, "author", shared, DIRECT, run_id="remote", engine_ref={"kind": "remote", "connection": "box"})
    sent = []
    _idle_worker(workers, sent)

    def assign(task_id):
        workers.PENDING.append(_task(tmp_path, task_id, status="scheduled"))
        workers.assign_tasks()
        workers.RUNNING.clear()
        workers.WORKERS[0].busy_task_id = None
        return [task["id"] for task in sent]

    assert assign("first") == ["first"]
    assert custody.emit(tmp_path, custody.START_REQUESTED, {
        "task_id": "author", "root_task_id": "author", "invocation_id": "unanswered", "request": {"prompt": "work"},
        "target_root": f"{shared}/../room-folder", "execution_root": f"{shared}/../room-folder", "resource_ref": DIRECT})
    assert assign("second") == ["first"], "whether the engine took this start is not known"
    assert custody.emit(tmp_path, custody.START_FAILED, {
        "task_id": "author", "invocation_id": "unanswered", "definite": True, "error": "refused"})
    workers.assign_tasks()
    assert [task["id"] for task in sent] == ["first", "second"]


def test_unreadable_custody_holds_only_the_work_that_wants_a_folder(tmp_path, monkeypatch):
    from ouroboros import delegate_custody_current, project_lease

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    folderless = {**_task(tmp_path, "folderless", status="scheduled"), "workspace_root": "", "workspace_mode": ""}
    workers.PENDING += [_task(tmp_path, "writer", status="scheduled"), folderless]
    sent = []
    _idle_worker(workers, sent)

    def unreadable(_root, _seen=None):
        raise OSError("custody unreadable")

    with monkeypatch.context() as broken:
        broken.setattr(delegate_custody_current, "open_direct_work", unreadable)
        workers.assign_tasks()
        assert [task["id"] for task in sent] == ["folderless"]
        workers.WORKERS[0].busy_task_id = None
        workers.assign_tasks()
        assert len(sent) == 1, "nothing proves the folder free yet"
        assert project_lease._WRITERS[""]["error"] is True  # a traceback would keep all preceding failures alive
    workers.assign_tasks()
    assert [task["id"] for task in sent] == ["folderless", "writer"], "one good reading is enough"
