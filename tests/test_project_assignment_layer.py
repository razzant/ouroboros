"""Where a task's Project comes from at each admission: never a room a later move gave its lineage.

A crash retry of a running row reads its own room alone: it keeps the absence its host admission attested or the
room it was admitted in, an ancestor bound since changes nothing, its own binding since refuses that absence; a row
with neither mark gets none minted, and a room its lineage names since refuses it. A saved row with no basis keeps
only its own room, never a lineage's or intent's, and waits held as unproven, never read as Main work. A subagent
prepared for one room is refused at its final admission, never re-glued, if its lineage moved in between; its put
and a move take the placement lock in turn, so a move is in its read or waits for its row; prepared for none, no
hint gives it one. A place's independent follow-up carries no room default contradicting its place's scope, nor its
helpers.
Real queue, crash readmission, restore, scheduling and revalidation over synthetic rooms; an inert worker receives
nothing.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ouroboros import projects_registry as registry
from ouroboros.project_admission import ASSIGNMENT_UNPROVEN
from ouroboros.task_results import load_task_result
from supervisor import queue, workers
from tests._bindings import load_bindings, save_bindings
from tests._store_shared import seed_result
from tests.test_moved_root_child_room import _schedule, _tree
from tests.test_project_hold_recovery import accepted, restore_unreadable, worker
from tests._helper_owner_words_shared import _supervisor
from tests.test_swarm_host_admission import host  # noqa: F401

MOVED = {"absent": "mid_task_no_origin"}
UNPROVEN = "Held: original Project not recorded."


def _rooms(root):
    for pid in ("target", "moved"):
        if not registry.get_project(root, pid):
            registry.create_project(root, pid, name=pid)
    seed_result(root, "anc", {"status": "running", "type": "task", "delegation_role": "root"})


def _unscoped(host):  # noqa: F811
    """A row its host admission attested unscoped: its launching task ``anc`` was in no room then."""
    admitted = queue.enqueue_task({"id": "w", "type": "task", "chat_id": 0, "text": "work",
                                   "metadata": {"origin_task_id": "anc"}})
    assert not admitted.get("_admission_blocked"), admitted
    assert admitted["_project_scope_none"] is True and not admitted.get("project_id")
    host.pending.clear()  # it runs, then its worker dies
    return admitted


def _in_room(host):  # noqa: F811
    """A row its host admitted in room ``target`` with that room's basis, launched by ``anc`` (in no room)."""
    admitted = queue.enqueue_task({"id": "w", "type": "task", "chat_id": 0, "text": "work", "project_id": "target",
                                   "_project_admission": registry.project_admission_view(host.root, "target",
                                                                                         frozen=True),
                                   "metadata": {"origin_task_id": "anc"}})
    assert not admitted.get("_admission_blocked"), admitted
    assert admitted["project_id"] == "target" and "_project_scope_none" not in admitted
    host.pending.clear()
    return admitted


@pytest.mark.parametrize(("mark", "bound"), [("absent", None), ("absent", "ancestor"), ("absent", "own"),
                                             ("none", None), ("none", "ancestor"), ("room", "ancestor")])
def test_a_crash_retry_reads_its_own_room_alone_and_an_ancestor_moved_since_changes_nothing(
        host, monkeypatch, mark, bound):  # noqa: F811
    """Moving the task that launched it proves nothing about this row: readmitted, it keeps the absence its host
    attested or the room it was admitted in. Its own binding since refuses the absence it was admitted with. A row
    with neither mark (from before attested absence) gets none minted, and a room its lineage names since refuses
    it: its scope was never recorded, so it is neither Main work nor that room's."""
    from supervisor import worker_health

    _rooms(host.root)
    row = _in_room(host) if mark == "room" else _unscoped(host)
    if mark == "none":
        row.pop("_project_scope_none")
    if bound:
        registry.bind_task_to_project(host.root, "anc" if bound == "ancestor" else "w", "moved", origin=MOVED)
    # Its worker died: the reaper's own readmission of the same RUNNING row (no process; the job is current).
    meta = {"task": row, "attempt": 1}
    workers.RUNNING["w"] = meta
    monkeypatch.setattr(worker_health, "_dead_job_is_current", lambda job: job["meta"] is meta)
    job = {"worker": SimpleNamespace(proc=SimpleNamespace(pid=None)), "task_id": "w", "meta": meta}

    again = worker_health._readmit_crash_retry(job, queue, row, 1)
    assert "w" not in workers.RUNNING
    if bound == "own" or (mark, bound) == ("none", "ancestor"):
        assert again["_admission_blocked"] == "project_routing_fence_changed" and host.pending == []
    else:
        room = "target" if mark == "room" else ""
        assert not again.get("_admission_blocked"), again
        assert again.get("_project_scope_none") is (True if mark == "absent" else None)
        assert again.get("project_id", "") == room
        assert (again.get("_project_admission") or {}).get("project_id", "") == room
        assert [task["id"] for task in host.pending] == ["w"]


def test_an_ordinary_admission_never_takes_a_callers_absence_mark(host):  # noqa: F811
    _rooms(host.root)
    registry.bind_task_to_project(host.root, "anc", "moved", origin=MOVED)
    admitted = queue.enqueue_task({"id": "fresh", "type": "task", "chat_id": 0, "text": "work",
                                   "metadata": {"origin_task_id": "anc"}, "_project_scope_none": True})
    assert not admitted.get("_admission_blocked") and admitted["project_id"] == "moved"
    assert "_project_scope_none" not in admitted


@pytest.mark.parametrize("source", ["lineage", "intent"])
@pytest.mark.parametrize("own", [False, True])
def test_a_saved_row_without_a_basis_keeps_only_its_own_room_and_never_starts(
        host, tmp_path, monkeypatch, own, source):  # noqa: F811
    from ouroboros.task_status import effective_task_result
    from supervisor.events_budget import HOLD_SAVED_WORK, budget_hold_fact, hold_budget_row

    row = accepted(host, tmp_path)
    _rooms(host.root)
    # A row from before bases and attested absence existed; another room, bound since or inherited, names it now.
    for key in ("_project_admission", "project_id", "_project_scope_none"):
        row.pop(key, None)
    if source == "lineage":
        registry.bind_task_to_project(host.root, "anc", "moved", origin=MOVED)
        row.setdefault("metadata", {})["origin_task_id"] = "anc"
    else:
        row.setdefault("metadata", {})["resource_intent"] = {"kind": "room_default", "project_id": "moved"}
    bindings = load_bindings(host.root)
    bindings["bindings"].pop("held", None)
    save_bindings(host.root, bindings)
    if own:
        registry.bind_task_to_project(host.root, "held", "target", origin=MOVED)  # its own earlier record
    assert queue.persist_queue_snapshot()
    host.pending.clear()
    queue.restore_pending_from_snapshot()
    [restored] = host.pending
    assert restored["_project_admission_restore_hold"]["reason"] == ASSIGNMENT_UNPROVEN
    if own:  # its own room, recorded as recaptured: never the other one, and no proof to start on
        assert restored["project_id"] == "target"
        assert restored["_project_admission"]["project_id"] == "target"
        assert restored["_project_admission"]["legacy_basis"] is True
    else:  # no room at all: neither the other one nor Main's work
        assert not restored.get("project_id") and restored.get("_project_admission") is None

    sent = worker(host, monkeypatch)
    hold_budget_row(restored, reason=HOLD_SAVED_WORK, result_root=host.root)  # the separate pause a Quit leaves
    assert budget_hold_fact(restored)["reason"] == HOLD_SAVED_WORK
    workers.assign_tasks()
    assert not sent
    answer = queue.resume_budget_paused_task("held")
    assert answer["ok"] and answer["message"].startswith(f"Resume accepted. {UNPROVEN} Nothing on record proves")
    held = next(task for task in host.pending if task["id"] == "held")
    assert budget_hold_fact(held) is None  # the pause is lifted; the Project hold is not
    for _ in range(2):
        workers.assign_tasks()
    held = next(task for task in host.pending if task["id"] == "held")
    assert not sent and held["_project_admission_restore_hold"]["reason"] == ASSIGNMENT_UNPROVEN
    assert held.get("project_id") in (("target",) if own else (None, ""))
    assert queue.persist_queue_snapshot()
    detail = effective_task_result(host.root, load_task_result(host.root, "held"), materialize_artifacts=False)
    assert detail["execution_observation"]["dispatch"] == "held"


def test_an_invalid_saved_carrier_is_unproven_not_a_read_retried(host, tmp_path, monkeypatch):  # noqa: F811
    accepted(host, tmp_path)
    path, original = restore_unreadable(host)
    row = host.pending[0]
    row["_project_admission"]["frozen"] = "yes"  # damaged: no reread of the registry repairs it
    path.write_bytes(original)
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    assert not sent and row["_project_admission_restore_hold"]["reason"] == ASSIGNMENT_UNPROVEN


@pytest.mark.parametrize("moved", [False, True])
def test_a_subagents_final_admission_rereads_the_lineage_it_was_prepared_for(host, moved):  # noqa: F811
    _rooms(host.root)
    for tid in ("parent", "root"):
        seed_result(host.root, tid, {"status": "running", "type": "task", "delegation_role": "root"})
    registry.bind_task_to_project(host.root, "root", "target", origin=MOVED)  # a farther ancestor's room
    # What preparation read (``_admitted_child_project``): parent, its retry ids, its parent, root; ``parent``
    # is unbound, so the nearest bound identity is ``root``.
    lineage = ["parent", "root"]
    basis = registry.project_admission_view(host.root, "target", frozen=True)
    if moved:  # between preparation and Q: the first binding of the until then unbound parent, to another room
        registry.bind_task_to_project(host.root, "parent", "moved", origin=MOVED)

    admitted = queue.enqueue_task({"id": "kid", "type": "task", "chat_id": 0, "text": "child work",
                                   "project_id": "target", "_project_admission": basis,
                                   "_prepared_lineage": lineage})
    assert "_prepared_lineage" not in admitted  # a private marker, never stored
    if moved:
        assert admitted["_admission_blocked"] == "project_routing_fence_changed"
        assert admitted["_admission_never_admitted"] is True and admitted["_project_id"] == "target"
        assert host.pending == []
    else:
        assert not admitted.get("_admission_blocked") and admitted["project_id"] == "target"


@pytest.mark.parametrize("first", ["move", "put"])
@pytest.mark.parametrize("initial_room", ["", "target"], ids=["main", "project"])
def test_a_childs_put_and_a_move_of_its_lineage_take_the_placement_lock_in_turn(host, monkeypatch, first, initial_room):  # noqa: F811
    """A new child's final put takes the placement lock, then its own fresh read of the bindings, then Q
    (``enqueue_subagent_with_scheduled_result``); a placement takes the same lock, then binds off Q
    (``move_task_to_project``). A move holding the lock first is in the put's read: the child prepared for the old
    room is refused under Q after its receipt, never admitted. A move begun while the put holds the lock waits for
    its row: the child is admitted in the room it was prepared for, and the move binds after it. Real receipt, queue
    and placement in two threads on synthetic rooms."""
    import contextlib
    import threading

    from ouroboros import project_placement
    from ouroboros.project_placement import move_task_to_project, placement_basis
    from supervisor import task_admission

    _rooms(host.root)
    for tid in ("parent", "root"):
        seed_result(host.root, tid, {"status": "running", "type": "task", "delegation_role": "root"})
    child = {"id": "kid", "type": "task", "chat_id": 0, "text": "child work", "_prepared_lineage": ["parent", "root"]}
    if initial_room:
        registry.bind_task_to_project(host.root, "root", initial_room, origin=MOVED)
        child.update(project_id=initial_room, _project_admission=registry.project_admission_view(host.root, initial_room, frozen=True))
    monkeypatch.setattr("supervisor.message_bus.get_bridge", lambda: SimpleNamespace(broadcast=lambda _frame: None))
    entered, release, order, outcome, errors = (threading.Event(), threading.Event(), [], [], [])
    real_place, real_read = project_placement._place, queue.bindings_before_q

    def place(*args, **kwargs):  # the move, inside the placement lock
        order.append("move")
        if first == "move":
            entered.set()
            release.wait(10)
        return real_place(*args, **kwargs)

    @contextlib.contextmanager
    def read(root=None, **kwargs):
        if kwargs.get("fresh"):  # the put's own read, inside the placement lock
            order.append("put")
            if first == "put":
                entered.set()
                release.wait(10)
        with real_read(root, **kwargs):
            yield

    def run(step):
        try:
            outcome.append(step())
        except Exception as exc:  # noqa: BLE001 -- reported by the assertion below
            errors.append(exc)

    monkeypatch.setattr(project_placement, "_place", place)
    monkeypatch.setattr(queue, "bindings_before_q", read)
    move = threading.Thread(target=run, args=(lambda: move_task_to_project(
        host.root, "parent", "elsewhere", origin=MOVED, basis=placement_basis(host.root, "parent", "elsewhere"),
        running=workers.RUNNING, pending=workers.PENDING, initiated_by="owner"),))
    put = threading.Thread(target=run, args=(lambda: task_admission.enqueue_subagent_with_scheduled_result(
        host.ctx, dict(child), result_fields={"chat_id": 0}, admitted_task_contract={}, admitted_depth_provenance={},
        direct_child_count=0, pending_ref=host.pending),))
    early, late = (move, put) if first == "move" else (put, move)
    early.start()
    assert entered.wait(10)
    late.start()
    late.join(0.5)
    assert late.is_alive() and order == [first], "the other waits for the placement lock, before any read"
    release.set()
    early.join(10)
    late.join(10)
    assert not errors and not early.is_alive() and not late.is_alive(), errors
    assert order == ([first, "put"] if first == "move" else [first, "move"])
    assert registry.project_binding_for_task(host.root, "parent", strict=True)["project_id"] == "elsewhere"
    admitted = next(row for row in outcome if isinstance(row, tuple))[0]
    assert load_task_result(host.root, "kid")["delegation_admission"]["status"] == "accepted"  # its receipt, first
    if first == "move":
        assert admitted["_admission_blocked"] == "project_routing_fence_changed" and host.pending == []
        assert admitted["_admission_never_admitted"] is True and admitted["_admission_receipt"]
    else:
        assert not admitted.get("_admission_blocked") and (admitted.get("project_id") or "") == initial_room
        assert [row["id"] for row in host.pending] == ["kid"] and (host.pending[0].get("project_id") or "") == initial_room
        if not initial_room:
            assert host.pending[0]["_project_scope_none"] is True


def test_a_child_prepared_for_no_room_is_admitted_with_none_whatever_its_hint(host):  # noqa: F811
    """An older place follow-up ran unscoped while keeping its origin's room default; its helper, prepared for no
    room (``_admitted_child_project``), is admitted with none: that hint never chooses a room at the queue."""
    _rooms(host.root)
    admitted = queue.enqueue_task({"id": "kid", "type": "task", "chat_id": 0, "text": "child work",
                                   "metadata": {"resource_intent": {"kind": "room_default", "project_id": "target"}},
                                   "_prepared_lineage": ["follow-up"]})
    assert not admitted.get("_admission_blocked"), admitted
    assert not admitted.get("project_id") and admitted.get("_project_admission") is None
    assert admitted["_project_scope_none"] is True and [task["id"] for task in host.pending] == ["kid"]


@pytest.mark.parametrize(("room", "intent"), [
    ("", {"kind": "system_repo"}),  # an unscoped child: the stale hint never rides; its parent's folder does
    ("moved", {"kind": "room_default", "project_id": "moved"}),  # a child of a moved tree: its own room's default
    ("target", {"kind": "room_default", "project_id": "target"})])  # the room the hint names: unchanged
def test_an_inherited_room_default_names_the_childs_own_room_or_none(tmp_path, room, intent):
    from ouroboros.tools.control_scheduling import _schedule_resource_intent
    from ouroboros.tools.registry import ToolContext

    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="follow-up", current_chat_id=7,
                      task_metadata={}, project_id="")
    inherited = {"resource_intent": {"kind": "room_default", "project_id": "target"}}
    assert _schedule_resource_intent(ctx, inherited, "", {"source": "system_repo"}, room) == intent


@pytest.mark.parametrize(("caller", "inherited", "room", "folder", "intent"), [
    # Work acting for a place, with no choice of its own: no intent, whatever it inherits or where its room moved.
    ("place", {}, "", "", {}),
    ("place", {}, "moved", "", {}),
    ("place", {"kind": "room_default", "project_id": "target"}, "moved", "", {}),
    ("ceiling", {"kind": "room_default", "project_id": "target"}, "", "", {}),
    # Its own choice stands: a folder it gives, an explicit intent it carries, of any kind but a room default.
    ("place", {"kind": "explicit_none"}, "moved", "", {"kind": "explicit_none"}),
    ("place", {"kind": "system_repo"}, "", "", {"kind": "system_repo"}),
    ("place", {"kind": "room_default", "project_id": "target"}, "", "given", {"kind": "explicit_resource", "root": "given"}),
    # A real scratch makes the child folderless, as other work's default always did.
    ("ceiling", {}, "room-a", "", {"kind": "explicit_none"}),
    ("work", {}, "room-a", "", {"kind": "explicit_none"}),
    ("work", {"kind": "explicit_none"}, "", "", {"kind": "explicit_none"}),
])
def test_a_place_without_its_own_choice_gives_its_child_no_folder_intent(tmp_path, caller, inherited, room, folder,
                                                                          intent):
    from ouroboros.tools.control_scheduling import _schedule_resource_intent
    from ouroboros.tools.registry import ToolContext

    metadata = {"resource_intent": dict(inherited)} if inherited else {}
    carrier = {"place": {"presence_binding_authority": {"binding_id": "mail-room"}}}.get(caller, {})
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="parent", current_chat_id=7,
                      task_metadata={**carrier, **metadata}, project_id=room)
    if caller == "ceiling":
        ctx.task_contract = {"capability_ceiling": {"tools": ["schedule_subagent"]}}
    assert _schedule_resource_intent(ctx, metadata, folder, {"source": "system_repo"}, room) == intent


@pytest.mark.parametrize(("case", "inherited", "room", "folder", "intent", "scratch"), [
    ("place-own", {}, "", False, {}, False),
    ("place-moved", {"kind": "room_default", "project_id": "target"}, "moved", False, {}, False),
    ("place-explicit-none", {"kind": "explicit_none"}, "moved", False, {"kind": "explicit_none"}, False),
    ("place-folder", {}, "", True, "folder", False),
    ("work-scratch", {}, "room-a", False, {"kind": "explicit_none"}, True),
    ("work-system-repo", {}, "", False, {"kind": "system_repo"}, False),
    # In an installed package no work is done in the program's folder: every child without a folder has its scratch.
    ("package-place-own", {}, "", False, {"kind": "explicit_none"}, True),
    ("package-place-explicit-none", {"kind": "explicit_none"}, "moved", False, {"kind": "explicit_none"}, True),
    ("package-place-folder", {}, "", True, "folder", False),
    ("package-work", {}, "", False, {"kind": "explicit_none"}, True),
], ids=["place-own", "place-moved", "place-explicit-none", "place-folder", "work-scratch", "work-system-repo",
        "package-place-own", "package-place-explicit-none", "package-place-folder", "package-work"])
def test_the_receipt_says_where_a_childs_selected_file_and_lineage_land_as_its_start_prepares_them(
        tmp_path, monkeypatch, case, inherited, room, folder, intent, scratch):
    """The child's own reader (``receiving_reader``, as its worker builds it) and its first read-only start
    (``prepare_readonly_inputs``) with one fictitious allowed file: inside its own scratch, outside its folder, or no
    automatic staging at all. The scheduling receipt's ``folder`` and ``inputs_outside`` say the same; in a checkout a
    place's child has no scratch whatever its intent says, so its receipt promises no lineage copy, while in an
    installed package it has one like any child without a folder."""
    from ouroboros import launch_roots
    from ouroboros.delegate_readonly_inputs import prepare_readonly_inputs, receiving_reader, schedule_selected_inputs
    from ouroboros.dialogue_provenance import PRESENCE_BINDING_AUTHORITY_KEY, presence_binding_authority_metadata
    from ouroboros.helper_receipt import scheduled_folderless, task_result_line
    from ouroboros.tool_access import folderless_scratch_dir
    from ouroboros.tools.control_scheduling import _schedule_receipt_facts, _schedule_resource_intent
    from tests.test_delegated_skill_payload import _payload_ctx

    ctx = _payload_ctx(tmp_path, monkeypatch)

    def from_package(patch):
        package = tmp_path / "site-packages" / launch_roots.PACKAGE_FOLDER
        (package / "ouroboros").mkdir(parents=True, exist_ok=True)
        (package / "ouroboros" / "launch_roots.py").write_text("# installed by a wheel\n", encoding="utf-8")
        patch.setattr(launch_roots, "__file__", str(package / "ouroboros" / "launch_roots.py"))
        return package

    if case.startswith("package"):
        ctx.repo_dir = ctx.system_repo_dir = from_package(monkeypatch)
    drive = tmp_path / "data" / "task_drives" / ctx.task_id
    drive.mkdir(parents=True)
    (drive / "brief.md").write_bytes(b"A fictitious brief.\n")
    rows = schedule_selected_inputs(ctx, [{"root": "task_drive", "path": "brief.md"}], "child")  # retained before
    given = ""
    if folder:
        (tmp_path / "given").mkdir()
        given = str(tmp_path / "given")
    ctx.project_id = room
    ctx.task_metadata.update({"resource_intent": dict(inherited)} if inherited else {})
    if "place" in case:
        ctx.task_metadata[PRESENCE_BINDING_AUTHORITY_KEY] = {"binding_id": "mail-room"}
    chosen = _schedule_resource_intent(ctx, ctx.task_metadata, given, {"source": "system_repo"}, room)
    assert chosen == ({"kind": "explicit_resource", "root": given} if intent == "folder" else intent)
    child = receiving_reader(ctx, workspace_root=given, child_task_id="child", resource_intent=chosen, project_id=room)
    assert (folderless_scratch_dir(child, create=False) is not None) is scratch  # its start's own cwd, or none
    selected = prepare_readonly_inputs(child, "inv-selected", None, rows)
    lineage = prepare_readonly_inputs(child, "inv-lineage")
    carriers = [row["carrier"] for row in selected.selected]
    assert carriers == (["scope"] if scratch else ["outside_scope_path"])
    assert bool(selected.scope_root) is bool(lineage.scope_root) is scratch
    if not scratch:  # no automatic staging: nothing is made or registered for it
        assert lineage.selected == [] and lineage.sources == () and lineage.lineage is None
    place_bound = PRESENCE_BINDING_AUTHORITY_KEY in presence_binding_authority_metadata(
        ctx.task_metadata, task_contract=ctx.task_contract)  # as the scheduling event carries it
    for chosen_files, staged in ((rows, selected), ([], lineage)):
        facts = _schedule_receipt_facts({"resource_intent": chosen, "workspace_root": given, "task_ids": ["child"],
                                         "input_files": chosen_files, "place_bound": place_bound},
                                        "agent_session", "")
        assert facts["folder"].startswith("none, folderless") is scratch, facts["folder"]
        assert facts["folder"].startswith(f"workspace_root={given}") is bool(given)
        assert facts["inputs_outside"] == sum(row["carrier"] == "outside_scope_path" for row in staged.selected or ())
        assert ("task/artifact lineage" in facts["folder"]) is (scratch and not chosen_files)
        result = {"resource_intent": chosen, "metadata": child.task_metadata, "prepared_input_files": chosen_files,
                  "scheduled_folderless": scheduled_folderless(given, chosen, place_bound),  # as the requested row
                  "configured_subagent": {"route": {"kind": "agent_session"}}}
        line = task_result_line(result)
        assert ("outside the session's folder" in line) is bool(facts["inputs_outside"])
        if case.startswith("place") and chosen_files:  # the same saved row, read by an installed program
            unmarked = {key: value for key, value in result.items() if key != "scheduled_folderless"}
            with monkeypatch.context() as patch:
                from_package(patch)
                assert task_result_line(result) == line
                assert "outside the session's folder" in task_result_line(unmarked)  # the checkout's rule


def test_a_child_refused_at_its_final_admission_stays_never_admitted_in_its_prepared_room(tmp_path, monkeypatch):
    from supervisor import events

    repo, drive = _tree(tmp_path, bound_to="")
    answer, event, _prepared = _schedule(monkeypatch, repo, drive, scope="room-a")
    assert event["project_id"] == "room-a", answer
    supervisor, carried = _supervisor(drive), []

    def moved_under_q(task):  # the queue's own refusal shape (the test above), after a move during the put
        carried.append(list(task.get("_prepared_lineage") or []))
        registry.bind_task_to_project(drive, "parent", "room-b", origin=MOVED)
        refused = {key: value for key, value in task.items() if key != "_prepared_lineage"}
        return {**refused, "_admission_blocked": "project_routing_fence_changed", "_admission_detail": "moved",
                "_project_id": task.get("project_id", ""), "_admission_never_admitted": True}

    supervisor.enqueue_task = moved_under_q
    supervisor.RUNNING.update({"parent": {"task": {"id": "parent", "root_task_id": "parent", "project_id": "room-a"}}})
    events._handle_schedule_task(event, supervisor)
    assert supervisor.PENDING == [] and "parent" in carried[0]
    stored = load_task_result(drive, event["task_id"])
    assert stored["admission_outcome"] == "never_admitted"
    assert stored["reason_code"] == "project_routing_fence_changed"
    assert stored.get("project_id") in ("", None, "room-a")  # never re-glued to the room it moved to
    assert supervisor.RUNNING["parent"]["task"]["project_id"] == "room-a"  # the parent's attempt is untouched


@pytest.mark.parametrize("carrier", ["work-acting-for-a-place", "retained-legacy-ceiling"])
@pytest.mark.parametrize(("intent", "rides"), [
    pytest.param({"kind": "room_default", "project_id": "room-x"}, False, id="room_default-dropped"),
    pytest.param({"kind": "explicit_none"}, True, id="explicit_none-kept")])
def test_a_places_independent_follow_up_carries_no_room_default_against_its_scope(tmp_path, carrier, intent, rides):
    from tests.test_presence_private_start import CARRIERS, _carrying
    from tests.test_schedule_followup import _followup

    ctx = _carrying(tmp_path, carrier)
    folder = tmp_path / "place-folder"
    folder.mkdir()
    workspace = {"root": str(folder), "mode": "external"}  # the folder its place chose, frozen by value
    ctx.task_contract["workspace"] = dict(workspace)
    ctx.task_metadata["resource_intent"] = dict(intent)  # inherited from the work it continues

    out = _followup(ctx, destination="place")
    assert out.startswith("FOLLOWUP_SCHEDULED"), out
    [row] = queue.list_scheduled_tasks(ctx.drive_root)["tasks"]
    metadata, contract = row["task"]["metadata"], row["task"]["task_contract"]
    assert ("resource_intent" in metadata) is rides and not row["task"].get("project_id")
    assert {key: metadata[key] for key in CARRIERS[carrier][0]} == CARRIERS[carrier][0]  # its place's carrier
    assert contract["workspace"] == workspace
    assert contract.get("capability_ceiling") == CARRIERS[carrier][1].get("capability_ceiling")
