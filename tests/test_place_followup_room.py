"""A Presence place's new firing keeps the scope its place chose; only proven owner work joins a room.

A place's own root (its turn, promoted root or follow-up) acts for the place: an inherited resource intent and
its origin's room never give it a Project, and its folder stays the one its place chose. Its children and the
owner's related work read their lineage like any work: an old follow-up ``_adopt_relation`` proves the owner's
joins the room its birth facts name, frozen off Q, its folder unchanged. A republished accepted occurrence keeps
what it was accepted with, an attested absence of a Project too, also when a later repair proves it the owner's work
after its origin moved, and a held one is checked against the folder its own receipt froze. Real scheduler ticks
over synthetic rooms and records; nothing launches or is sent.
"""

from __future__ import annotations

import copy

import pytest

from ouroboros import projects_registry as registry
from ouroboros.project_admission import task_project_membership
from ouroboros.task_results import load_task_result
from tests.test_presence_own_work import _ceiling, _presence, presence_ceiling_payload
from tests.test_presence_related_owner_work import AUTHORITY, DOOR, RELATION, _old_root
from tests.test_presence_related_owner_work import q as _q
from tests.test_schedule_occurrence import _row

q = _q  # the real scheduler's queue fixture, requested by name
MOVED = {"absent": "mid_task_no_origin"}
ROOM = {"kind": "room_default", "project_id": "room-x"}
LINEAGE = {"origin_task_id": "origin", "origin_root_task_id": "origin-root"}


@pytest.mark.parametrize(("metadata", "fields", "room"), [
    ({**AUTHORITY, "resource_intent": ROOM, **LINEAGE}, {}, ("", False)),  # acting for its place
    ({"presence": _presence(), "resource_intent": ROOM, **LINEAGE}, {}, ("", False)),  # a speaker's own turn
    ({**AUTHORITY, **LINEAGE}, {"id": "own", "root_task_id": "own"}, ("room-own", True)),  # its own binding
    ({**AUTHORITY, "resource_intent": ROOM}, {"project_id": "room-x"}, ("room-x", True)),  # its explicit room
    ({**AUTHORITY, **LINEAGE}, {"parent_task_id": "root", "root_task_id": "root",  # a place's child
                                "delegation_role": "subagent"}, ("room-root", True)),
    ({**RELATION, **LINEAGE}, {}, ("room-origin", True)),  # the owner's related work
    ({**AUTHORITY, **LINEAGE}, DOOR, ("room-origin", True)),  # an old late-answer root: the owner's too
    (LINEAGE, {}, ("room-origin", True)),  # ordinary work
])
def test_one_membership_reading_keeps_only_a_places_own_roots_out_of_inherited_rooms(metadata, fields, room):
    bindings = {"origin": {"project_id": "room-origin"}, "origin-root": {"project_id": "room-origin"},
                "root": {"project_id": "room-root"}, "own": {"project_id": "room-own"}}
    task = {"id": "firing", "root_task_id": "firing", **fields, "metadata": copy.deepcopy(metadata)}
    assert task_project_membership(None, task, bindings_snapshot=bindings) == room


def _place_followup(q, folder, origin, *, intent=None, ceiling=True):
    """The follow-up a place's root registered (``followup._register_followup``): its carrier and contract ride by
    value and no Project is chosen; ``intent`` is the resource intent it inherited from its origin."""
    metadata = {**AUTHORITY, "origin_task_id": origin, "origin_root_task_id": origin, "work_kind": "owner",
                **({"resource_intent": intent} if intent else {})}
    contract = {"workspace": {"root": str(folder), "mode": "external"},
                **({"capability_ceiling": presence_ceiling_payload(_ceiling())} if ceiling else {})}
    _row(q, "s1", metadata=metadata, task={"type": "task", "text": "continue s1", "chat_id": 42,
                                           "metadata": metadata, "task_contract": contract})


def _fire(q):
    q.queue.check_scheduled_tasks()
    q.queue.check_scheduled_tasks()
    assert len(q.pending) == 1, [(r["id"], r.get("hold")) for r in q.queue.list_scheduled_tasks(q.root)["tasks"]]
    return q.pending[0]


def _folders(q, tmp_path):
    place, room = tmp_path / "place", tmp_path / "room"
    place.mkdir()
    room.mkdir()
    registry.create_project(q.root, "room-x", name="Room", working_dir=str(room))
    return place


@pytest.mark.parametrize("inherited", ["intent", "origin"])
def test_a_places_follow_up_keeps_its_places_scope_and_folder(q, tmp_path, inherited):
    place = _folders(q, tmp_path)
    _old_root(q.root, "acting-root", door=False)  # the place's own root that registered it
    if inherited == "origin":
        registry.bind_task_to_project(q.root, "acting-root", "room-x", origin=MOVED)
    _place_followup(q, place, "acting-root", intent=ROOM if inherited == "intent" else None)

    task = _fire(q)
    assert task["metadata"]["presence_binding_authority"] == AUTHORITY["presence_binding_authority"]
    assert not task.get("project_id") and "_project_admission" not in task and task["_project_scope_none"] is True
    assert task["workspace_root"] == str(place)
    stored = load_task_result(q.root, task["id"])
    assert not stored.get("project_id") and "_project_admission" not in stored
    assert not registry.project_binding_for_task(q.root, task["id"], strict=True)


def test_an_old_follow_up_proven_the_owners_work_joins_its_origins_room_and_keeps_its_folder(q, tmp_path):
    place = _folders(q, tmp_path)
    _old_root(q.root, "old-root")  # an old late-answer root: the owner door's stamp beside the binding authority
    registry.bind_task_to_project(q.root, "old-root", "room-x", origin=MOVED)
    _place_followup(q, place, "old-root", ceiling=False)

    task = _fire(q)
    assert task["metadata"]["presence_binding_relation"] == RELATION["presence_binding_relation"]
    assert "presence_binding_authority" not in task["metadata"]
    basis = task["_project_admission"]
    assert task["project_id"] == basis["project_id"] == "room-x"
    assert basis["frozen"] is True and not basis.get("legacy_basis")
    assert registry.validate_project_admission(basis) == basis
    assert task["workspace_root"] == str(place)  # the folder its place chose, never the room's


def _related_followup(q, folder, origin):
    """A follow-up the owner's related work registered: it carries its relation and the folder it chose by value,
    and names no Project: its room is its lineage's (``resolve_resource``)."""
    from ouroboros.task_results import write_task_result

    write_task_result(q.root, origin, "running", chat_id=42, delegation_role="root", root_task_id=origin,
                      metadata=dict(RELATION))
    _row(q, "s1", intent={"kind": "explicit_resource", "root": str(folder)},
         metadata={**RELATION, "origin_task_id": origin, "origin_root_task_id": origin, "work_kind": "owner"})


@pytest.mark.parametrize("carrier", ["converted", "related-work"])
@pytest.mark.parametrize("race", ["moved-after-its-preparation", "placement-lock-held"])
def test_a_new_owner_claim_waits_a_pass_and_is_admitted_in_the_room_its_source_names_then(q, tmp_path, monkeypatch,
                                                                                          race, carrier):
    """A new claim proven the owner's work (an old follow-up converted here, or related work carrying its relation)
    read its room off every lock. A move from Main into a room committed before its admission takes the placement
    lock is read there, from the origin's bindings; a lock another placement holds never stalls the automatic pass.
    Either way the same claim waits a pass with no row, receipt or hold, keeping only a fork its folder made, lent
    again to the same folder and Project only (the real ``prepare_task_drive`` calls, never its path, which is the same
    for one task id, say so); the next pass admits it once, in the room its origin names then, and the assignment
    history it freezes names that room."""
    from ouroboros import headless
    from ouroboros.schedule_contract import SCHEDULE_PLACE
    from supervisor import schedule_occurrence as occurrences
    from supervisor.queue_schedules import automatic_acquisitions
    from tests.test_schedule_occurrence import _rows

    place = _folders(q, tmp_path)
    if carrier == "converted":
        _old_root(q.root, "old-root")
        _place_followup(q, place, "old-root", ceiling=False)
    else:
        _related_followup(q, place, "old-root")
    reads_room = "_owner_work_room" if carrier == "converted" else "resolve_resource"
    tried, forks, real_fork = [], [], headless.prepare_task_drive

    def fork(parent, task_id, memory_mode, project_id=""):  # the real preparation, each call recorded
        forks.append((task_id, project_id))
        return real_fork(parent, task_id, memory_mode, project_id=project_id)

    monkeypatch.setattr(headless, "prepare_task_drive", fork)
    with monkeypatch.context() as patch:
        if race == "moved-after-its-preparation":
            real = getattr(occurrences, reads_room)

            def then_moved(*args, **kwargs):
                held = real(*args, **kwargs)
                registry.bind_task_to_project(q.root, "old-root", "room-x", origin=MOVED)
                return held

            patch.setattr(occurrences, reads_room, then_moved)
            q.queue.check_scheduled_tasks()
        else:
            registry.bind_task_to_project(q.root, "old-root", "room-x", origin=MOVED)

            class Held:  # another placement holds the lock its admission is ordered by
                def acquire(self, blocking=True):
                    tried.append(blocking)
                    return False

            patch.setattr(registry, "origin_claim_lock", Held)
            with automatic_acquisitions():
                q.queue.check_scheduled_tasks()
            assert tried == [False]
    row = _rows(q)["s1"]
    claimed = row["occurrence"]["task_id"]
    kept = [item["task"] for key, item in occurrences._DEFERRED.items() if key[2] == claimed]
    assert q.pending == [] and not row.get("hold") and len(kept) == (carrier == "related-work")
    assert "schedule_admission" not in (load_task_result(q.root, claimed) or {})

    task = _fire(q)
    assert task["id"] == claimed and task["project_id"] == task["_project_admission"]["project_id"] == "room-x"
    assert task["workspace_root"] == str(place)
    receipt = load_task_result(q.root, claimed)["schedule_admission"]
    assert receipt["token"] == row["occurrence"]["token"]
    for frozen in (task["metadata"], receipt["task"]["metadata"]):  # the recipient its history was read for
        assert frozen[SCHEDULE_PLACE] == ["42", "room-x"]
    prepared = [project for task_id, project in forks if task_id == claimed]
    if carrier == "converted":  # a place's row forks nothing for its claim (its resource decision binds no folder)
        assert prepared == []
    elif race == "placement-lock-held":  # same folder and room on both passes: the kept fork is lent, not made again
        assert prepared == ["room-x"]
    else:  # a fork made for the room before the move is not lent to the room the claim was admitted in
        assert len(prepared) == 2 and prepared[0] != "room-x" and prepared[1] == "room-x", prepared


@pytest.mark.parametrize("failure", ["contention", "unreadable"])
def test_a_room_that_cannot_be_read_again_waits_a_pass_when_busy_and_is_held_with_its_reason_otherwise(
        q, tmp_path, monkeypatch, failure):
    """A new owner claim's room read again at its admission: contention there is a pass's wait, never a hold; any
    other failure is the hold its preparation would give (its reason, retried later as any hold), never a probe
    repeated each pass with none."""
    from ouroboros import project_admission
    from tests.test_schedule_occurrence import _rows

    place = _folders(q, tmp_path)
    _old_root(q.root, "old-root")
    registry.bind_task_to_project(q.root, "old-root", "room-x", origin=MOVED)
    _place_followup(q, place, "old-root", ceiling=False)
    error = TimeoutError("the bindings are held") if failure == "contention" else ValueError(
        "Project binding is unavailable")
    if failure == "contention":
        error.reason = "contention"
    real = project_admission.task_project_membership

    def reread(*args, **kwargs):  # only the reread with no snapshot of its own: the admission's
        if kwargs.get("bindings_snapshot") is None:
            raise error
        return real(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(project_admission, "task_project_membership", reread)
        q.queue.check_scheduled_tasks()
    row = _rows(q)["s1"]
    assert q.pending == [] and "schedule_admission" not in (load_task_result(q.root, row["occurrence"]["task_id"]) or {})
    if failure == "unreadable":
        assert (row["hold"]["reason"], row["hold"]["detail"]) == ("registry_unreadable", "Project binding is unavailable")
        return
    assert not row.get("hold")
    task = _fire(q)
    assert task["id"] == row["occurrence"]["task_id"] and task["project_id"] == "room-x"


@pytest.mark.parametrize("failure", ["contention", "unreadable"])
def test_related_works_first_room_lookup_waits_a_pass_when_busy_and_is_held_with_its_reason_otherwise(
        q, tmp_path, monkeypatch, failure):
    """The owner's related work reads its lineage's room while it is prepared (``resolve_resource``): contention there
    leaves the same claim, unheld and with no receipt, for the next pass, which admits it once; any other failure is
    the hold that explains it."""
    from tests.test_schedule_occurrence import _rows

    place = _folders(q, tmp_path)
    _related_followup(q, place, "old-root")
    registry.bind_task_to_project(q.root, "old-root", "room-x", origin=MOVED)
    error = TimeoutError("the bindings are held") if failure == "contention" else ValueError(
        "Project binding is unavailable")
    if failure == "contention":
        error.reason = "contention"

    def unread(*_args, **_kwargs):
        raise error

    with monkeypatch.context() as patch:
        patch.setattr(registry, "task_project_membership", unread)
        q.queue.check_scheduled_tasks()
    row = _rows(q)["s1"]
    claimed, token = row["occurrence"]["task_id"], row["occurrence"]["token"]
    assert q.pending == [] and "schedule_admission" not in (load_task_result(q.root, claimed) or {})
    if failure == "unreadable":
        assert (row["hold"]["reason"], row["hold"]["detail"]) == ("registry_unreadable", "Project binding is unavailable")
        return
    assert not row.get("hold")
    task = _fire(q)
    assert task["id"] == claimed and task["project_id"] == "room-x" and task["workspace_root"] == str(place)
    assert load_task_result(q.root, claimed)["schedule_admission"]["token"] == token


@pytest.mark.parametrize("room", ["room-x", "room-later"])
def test_a_republished_occurrence_keeps_the_assignment_it_was_accepted_with(q, tmp_path, monkeypatch, room):
    """Accepted while a room was read for it (an earlier body), its frozen receipt publishes it again unchanged; so
    does one accepted under an id that no room had (``room-later``) and that a room took since."""
    place = _folders(q, tmp_path)
    _old_root(q.root, "acting-root", door=False)
    _place_followup(q, place, "acting-root", intent=ROOM)
    with monkeypatch.context() as earlier:
        earlier.setattr(registry, "task_project_membership", lambda *_a, **_k: (room, room == "room-x"))
        accepted = copy.deepcopy(_fire(q))
    assert accepted["project_id"] == room and accepted["_project_admission"]["legacy_basis"] is True
    assert bool(accepted["_project_admission"]["project"]) is (room == "room-x")
    q.pending.clear()  # its queue row did not survive a restart
    if room == "room-later":
        registry.create_project(q.root, room)

    q.queue.check_scheduled_tasks()
    [again] = q.pending
    for key in ("id", "project_id", "_project_admission", "workspace_root", "workspace_mode"):
        assert again.get(key) == accepted.get(key), key
    assert load_task_result(q.root, again["id"])["schedule_admission"]["token"] == (
        accepted["metadata"]["schedule_occurrence"]["token"])


def test_an_occurrence_accepted_with_no_project_is_republished_so_after_its_origin_moved(q, tmp_path):
    """Ordinary work reads its origin's room when it is first admitted. Accepted while that origin had none (an
    attested absence), its frozen receipt publishes it again with that absence after the origin moved into a room:
    the host's own readmission (``queue.host_readmission``) reads the row's own room alone."""
    from ouroboros.task_results import write_task_result

    _folders(q, tmp_path)
    write_task_result(q.root, "origin", "completed", chat_id=42, delegation_role="root", root_task_id="origin")
    _row(q, "s1", intent={"kind": "explicit_none"}, metadata={"origin_task_id": "origin", "origin_root_task_id": "origin"})
    accepted = copy.deepcopy(_fire(q))
    assert accepted["_project_scope_none"] is True and not accepted.get("project_id")
    q.pending.clear()  # its queue row did not survive a restart
    registry.bind_task_to_project(q.root, "origin", "room-x", origin=MOVED)  # the origin moved since

    q.queue.check_scheduled_tasks()
    [again] = q.pending
    assert again["id"] == accepted["id"] and again["_project_scope_none"] is True
    assert not again.get("project_id") and "_project_admission" not in again
    assert again.get("workspace_root") == accepted.get("workspace_root")
    assert not load_task_result(q.root, again["id"]).get("project_id")


@pytest.mark.parametrize("path", ["republished", "queued"])
def test_an_accepted_follow_up_proven_the_owners_work_after_its_origin_moved_keeps_what_it_was_accepted_with(
        q, tmp_path, path):
    """Accepted as its place's own work (an attested absence of a Project, its place's folder) before its origin read
    as the owner's or moved into a room: the relation repair moves only the carrier (#2482). Republished from its
    frozen receipt or repaired in the queue, it takes neither the room its origin is in now nor that room's folder,
    drive, marks or ceiling."""
    import supervisor.schedule_occurrence as occurrences

    place = _folders(q, tmp_path)
    _old_root(q.root, "old-root")  # an old late-answer root: read now, it proves the owner's related work
    with pytest.MonkeyPatch.context() as earlier:  # the previous body accepted it before the relation existed
        earlier.setattr(occurrences, "_origin_relation", lambda *_a, **_k: {})
        _place_followup(q, place, "old-root", ceiling=False)
        accepted = copy.deepcopy(_fire(q))
    assert accepted["metadata"]["presence_binding_authority"] == AUTHORITY["presence_binding_authority"]
    assert accepted["_project_scope_none"] is True and not accepted.get("project_id")
    registry.bind_task_to_project(q.root, "old-root", "room-x", origin=MOVED)  # its origin moved since
    if path == "republished":
        q.pending.clear()  # its queue row did not survive a restart

    q.queue.check_scheduled_tasks()
    [again] = q.pending
    stored = load_task_result(q.root, again["id"])
    for row in (again, stored["schedule_admission"]["task"]):
        assert row["metadata"]["presence_binding_relation"] == RELATION["presence_binding_relation"]
        assert "presence_binding_authority" not in row["metadata"]
        for key in ("id", "chat_id", "project_id", "_project_admission", "_project_scope_none", "workspace_root",
                    "workspace_mode", "memory_mode", "drive_root", "child_drive_root", "budget_drive_root",
                    "task_contract"):
            assert row.get(key) == accepted.get(key), key
    assert stored["schedule_admission"]["dispatch"] == "none" and not stored.get("project_id")
    assert not registry.project_binding_for_task(q.root, again["id"], strict=True)
    from ouroboros.project_facts import resolve_project_id

    with pytest.MonkeyPatch.context() as worker:  # the scope its worker reads from the row it is handed (``agent``)
        worker.setattr("ouroboros.config.DATA_DIR", q.root)
        assert resolve_project_id(again) == ""  # its attested absence, never a Project its place's folder implies
        legacy = {key: value for key, value in again.items() if key != "_project_scope_none"}
        assert resolve_project_id(legacy).startswith("proj_")  # a row without the mark keeps its folder's scope


@pytest.mark.parametrize("scoped", [False, True])
@pytest.mark.parametrize("same", [True, False])
def test_a_held_occurrence_is_checked_against_the_folder_its_own_receipt_froze(q, tmp_path, scoped, same):
    """The receipt writer keeps an occurrence's folder only in its frozen row. When a lookup that failed at restart
    is read again, the row is compared with that folder of this occurrence's own receipt, for a room and for an
    attested absence alike: the same folder releases it, another is a changed assignment."""
    from supervisor.task_admission import revalidate_project_holds

    place = _folders(q, tmp_path)
    if scoped:  # an old follow-up proven the owner's work joins its origin's room
        _old_root(q.root, "old-root")
        registry.bind_task_to_project(q.root, "old-root", "room-x", origin=MOVED)
        _place_followup(q, place, "old-root", ceiling=False)
    else:  # a place's own follow-up: its host attested no Project
        _old_root(q.root, "acting-root", door=False)
        _place_followup(q, place, "acting-root", intent=ROOM)
    task = _fire(q)
    assert (task.get("project_id") == "room-x") is scoped and (task.get("_project_scope_none") is True) is not scoped
    stored = load_task_result(q.root, task["id"])
    assert not stored.get("workspace_root")  # nested only
    assert stored["schedule_admission"]["task"]["workspace_root"] == task["workspace_root"] == str(place)
    if not same:
        other = tmp_path / "other"
        other.mkdir()
        task["workspace_root"] = str(other)
    task["_project_admission_restore_hold"] = {"reason": "project_routing_fence_lookup_failed", "detail": "busy"}

    revalidate_project_holds()
    if same:
        assert "_project_admission_restore_hold" not in task and "_terminalization_retry" not in task
    else:
        assert task["_terminalization_retry"]["trigger"] == "project_routing_fence_changed"
        assert task["_project_admission_restore_hold"]["reason"] == "project_routing_fence_changed"
