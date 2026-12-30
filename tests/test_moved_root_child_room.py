"""A subagent scheduled after its root moved to another Project is prepared and admitted for that Project.

A move binds the moved root alone (``project_placement``): the parent's running row, its worker's scope
(``ctx.project_id``) and its current attempt keep the room they started in. A child scheduled now reads its
lineage's nearest binding once, before its drive and inputs are prepared; admission refuses it as never admitted
if that room changed since, and a parent's legacy basis (a room the queue recaptured) proves no admission for
new work, nor does an absence it recorded. A parent gone from RUNNING gives its lineage (its root included) and
its room (a positive id, or an absence its host attested) from its own record alone, never from the request's
root. With no binding in that lineage, the room the parent is in (its running scope, or a room its record names)
is the only one its child is admitted to, none included. Real ``schedule_subagent`` and supervisor admission on
synthetic rooms; nothing launches.
"""

from __future__ import annotations

import pytest

from ouroboros import projects_registry as registry
from ouroboros.task_results import load_task_result
from ouroboros.tools.registry import ToolContext
from tests._shared import configure_test_subagent
from tests._store_shared import seed_result
from tests._helper_owner_words_shared import _supervisor
from tests.test_subagent_role_texts import _env

MOVED = {"absent": "mid_task_no_origin"}  # the origin a move without a chat message records


def _tree(tmp_path, *, bound_to="room-b"):
    """A running root ``parent`` with a running child ``kid``; ``parent`` (only) is bound to ``bound_to``: the room
    a move put it in, or the room it started in."""
    repo, drive, _ = _env(tmp_path)
    for pid in ("room-a", "room-b"):
        registry.create_project(drive, pid, name=pid)
    seed_result(drive, "parent", {"status": "running", "type": "task", "delegation_role": "root"})
    seed_result(drive, "kid", {"status": "running", "type": "task", "delegation_role": "subagent",
                               "parent_task_id": "parent", "root_task_id": "parent"})
    if bound_to:
        registry.bind_task_to_project(drive, "parent", bound_to, origin=MOVED)
    return repo, drive


def _schedule(monkeypatch, repo, drive, *, scope="", by="parent", lineage=None):
    """``schedule_subagent`` from ``by``'s running worker, whose scope is still ``scope``; returns
    (its answer, the event it emitted or None, the rooms its child drive was prepared for)."""
    from ouroboros.tools import control_scheduling
    from ouroboros.tools.control import _schedule_task

    prepared, real = [], control_scheduling.prepare_task_drive

    def spy(root, tid, mode, project_id=""):
        prepared.append(project_id)
        return real(root, tid, mode, project_id=project_id)

    monkeypatch.setattr(control_scheduling, "prepare_task_drive", spy)
    metadata = {"root_task_id": "parent", **(lineage or {})}
    if by == "kid":
        metadata.update(parent_task_id="parent", delegation_role="subagent")
    ctx = ToolContext(repo_dir=repo, drive_root=drive, task_id=by, current_chat_id=7,
                      task_metadata=metadata, project_id=scope)
    answer = _schedule_task(ctx, subagent_id=configure_test_subagent(monkeypatch), objective="Check the ledger",
                            expected_output="Findings", memory_mode="forked")
    events = [event for event in ctx.pending_events if event.get("type") == "schedule_subagent"]
    return answer, (events[0] if events else None), prepared


def _admit(drive, event, *, by="parent", running=None):
    from supervisor import events

    supervisor = _supervisor(drive)
    lineage = {"parent_task_id": "parent", "root_task_id": "parent"} if by == "kid" else {"root_task_id": "parent"}
    supervisor.RUNNING.update({by: {"task": {"id": by, **lineage, **(running or {})}}})
    events._handle_schedule_task(event, supervisor)
    return supervisor


@pytest.mark.parametrize("by", ["parent", "kid"])
@pytest.mark.parametrize("scope", ["", "room-a"])
def test_a_child_scheduled_after_the_move_is_prepared_and_admitted_for_the_new_room(tmp_path, monkeypatch, by, scope):
    repo, drive = _tree(tmp_path)
    admitted = registry.project_admission_view(drive, "room-a", frozen=True) if scope else None
    running = {"project_id": scope, **({"_project_admission": admitted} if admitted else {})}
    before = dict(running)

    answer, event, prepared = _schedule(monkeypatch, repo, drive, scope=scope, by=by)
    assert event is not None, answer
    assert event["project_id"] == "room-b" and prepared == ["room-b"]

    supervisor = _admit(drive, event, by=by, running=running)
    [task] = supervisor.PENDING
    assert task["project_id"] == "room-b"
    basis = task["_project_admission"]
    assert basis["project_id"] == "room-b" and basis["frozen"] is True and not basis.get("legacy_basis")
    assert registry.validate_project_admission(basis) == basis
    # The parent's current attempt keeps what it started with; the move bound its root alone.
    assert {key: supervisor.RUNNING[by]["task"].get(key) for key in before} == before
    assert not registry.project_binding_for_task(drive, task["id"], strict=True)
    assert not registry.project_binding_for_task(drive, "kid", strict=True)


def test_a_main_turns_default_helper_keeps_the_system_repository_after_its_root_moved(tmp_path, monkeypatch):
    """A Main turn at work in the system repository by default schedules a read-only helper after its root moved: the
    helper joins the moved room and keeps its parent's folder by name (``system_repo``), so its default is never the
    room's scratch; it stays read-only."""
    from ouroboros.tool_access_roots import folderless_scratch_dir
    from ouroboros.tool_capabilities import LOCAL_READONLY_SUBAGENT_MODE

    repo, drive = _tree(tmp_path)
    answer, event, prepared = _schedule(monkeypatch, repo, drive, scope="")
    assert event is not None and event["project_id"] == "room-b" and prepared == ["room-b"], answer
    assert event["resource_intent"] == {"kind": "system_repo"}
    assert event["task_constraint"]["mode"] == LOCAL_READONLY_SUBAGENT_MODE
    child = ToolContext(repo_dir=repo, drive_root=drive, task_id=event["task_id"], current_chat_id=7,
                        task_metadata={"resource_intent": event["resource_intent"]}, project_id="room-b")
    assert folderless_scratch_dir(child, create=False) is None
    without = ToolContext(repo_dir=repo, drive_root=drive, task_id=event["task_id"], current_chat_id=7,
                          task_metadata={}, project_id="room-b")
    assert folderless_scratch_dir(without, create=False) is not None  # what the helper's default was without it


@pytest.mark.parametrize("scope", ["", "room-a"])
def test_an_unmoved_lineage_keeps_its_workers_scope(tmp_path, monkeypatch, scope):
    repo, drive = _tree(tmp_path, bound_to=scope)
    admitted = registry.project_admission_view(drive, "room-a", frozen=True) if scope else None

    answer, event, prepared = _schedule(monkeypatch, repo, drive, scope=scope)
    assert event is not None, answer
    assert event["project_id"] == scope and prepared == [scope]
    supervisor = _admit(drive, event, running={"project_id": scope,
                                               **({"_project_admission": admitted} if admitted else {})})
    [task] = supervisor.PENDING
    assert task.get("project_id", "") == scope
    assert task.get("_project_admission") == (admitted or None)  # the parent's own admission, unchanged


@pytest.mark.parametrize("labels", [
    {"original_task_id": "parent"},
    {"timeout_retry_from": "parent"},
    {"original_task_id": "parent", "timeout_retry_from": "parent"},
], ids=["original-only", "timeout-only", "matching-labels"])
def test_client_retry_labels_do_not_move_a_helper_to_another_project(tmp_path, monkeypatch, labels):
    """The API admits an unbound root in room-a. Its metadata names an unrelated task bound to room-b."""
    repo, drive = _tree(tmp_path)
    metadata = {"root_task_id": "caller", "delegation_role": "root", **labels}
    answer, event, prepared = _schedule(monkeypatch, repo, drive, by="caller", scope="room-a", lineage=metadata)
    assert event is not None and event["project_id"] == "room-a" and prepared == ["room-a"], answer

    supervisor = _admit(drive, event, by="caller", running={
        "project_id": "room-a", "root_task_id": "caller", "delegation_role": "root", "metadata": metadata})
    [task] = supervisor.PENDING
    assert task["project_id"] == task["_project_admission"]["project_id"] == "room-a"
    assert task["_prepared_lineage"] == ["caller"]


@pytest.mark.parametrize(("retry_from", "room", "expected"), [
    ("previous", "room-b", ["retry", "previous", "parent"]),
    ("other", "room-a", ["retry", "parent"]),
], ids=["root-retry", "conflicting-names"])
def test_only_a_confirmed_root_retry_follows_the_previous_attempt(tmp_path, monkeypatch, retry_from, room, expected):
    repo, drive = _tree(tmp_path, bound_to="room-a")
    registry.bind_task_to_project(drive, "previous", "room-b", origin=MOVED)
    lineage = {"root_task_id": "parent", "delegation_role": "root",
               "original_task_id": "previous", "timeout_retry_from": retry_from}
    # The worker's saved record carries the host-written retry names; preparation reads it.
    seed_result(drive, "retry", {"status": "running", "type": "task", **lineage})
    answer, event, prepared = _schedule(monkeypatch, repo, drive, by="retry", lineage=lineage)
    assert event is not None and event["project_id"] == room and prepared == [room], answer

    supervisor = _admit(drive, event, by="retry", running=lineage)
    [task] = supervisor.PENDING
    assert task["project_id"] == task["_project_admission"]["project_id"] == room
    assert task["_prepared_lineage"] == expected


def test_a_restored_root_retry_ignores_client_retry_labels_after_it_leaves_running(tmp_path, monkeypatch):
    """A paused historical root retry restored by Resume keeps its saved lineage.

    Its saved record names only the logical root (the previous attempt), while the worker's metadata carries
    client-written retry names for another room. A helper is prepared from it, then the parent leaves RUNNING.
    Preparation and admission must agree on the saved Project, and only the physical parent (the retry itself)
    is a progress ancestor.
    """
    repo, drive = _tree(tmp_path, bound_to="room-b")
    registry.bind_task_to_project(drive, "previous", "room-b", origin=MOVED)
    registry.bind_task_to_project(drive, "other", "room-a", origin=MOVED)
    seed_result(drive, "retry", {
        "status": "running", "type": "task", "delegation_role": "root",
        # The saved record names the previous attempt as the logical root and nothing else.
        "root_task_id": "previous",
    })
    metadata = {"root_task_id": "previous", "delegation_role": "root",
               "original_task_id": "other", "timeout_retry_from": "other"}
    answer, event, prepared = _schedule(monkeypatch, repo, drive, by="retry", scope="room-b",
                                       lineage=metadata)
    assert event is not None, answer
    assert event["project_id"] == "room-b" and prepared == ["room-b"], answer

    # The parent leaves RUNNING: admission reads only its saved record.
    from supervisor import events

    supervisor = _supervisor(drive)
    events._handle_schedule_task(event, supervisor)
    [task] = supervisor.PENDING
    assert task["project_id"] == task["_project_admission"]["project_id"] == "room-b"
    assert task["_prepared_lineage"] == ["retry", "previous"]
    assert "other" not in task["_prepared_lineage"]
    assert task["_progress_ancestors"] == ("retry",)
    assert "other" not in task["_progress_ancestors"]


def test_a_worker_with_an_unreadable_saved_task_ignores_client_retry_labels(tmp_path, monkeypatch):
    """A worker whose saved task cannot be read must not fall back to client-written metadata retry labels.

    The worker is a restored root retry: its saved record names only the logical root (previous, room-b)
    and no predecessor, while its metadata carries client-written retry names for another room (other,
    room-a). With the saved row unreadable, preparation must still use the worker's own root, and admission
    (the parent now leaves RUNNING) must agree from the saved record, with only the physical parent as
    progress ancestor.
    """
    repo, drive = _tree(tmp_path, bound_to="room-b")
    registry.bind_task_to_project(drive, "previous", "room-b", origin=MOVED)
    registry.bind_task_to_project(drive, "other", "room-a", origin=MOVED)
    seed_result(drive, "retry", {
        "status": "running", "type": "task", "delegation_role": "root",
        # The saved record names the logical root (previous) and no predecessor itself.
        "root_task_id": "previous",
    })
    metadata = {"root_task_id": "previous", "delegation_role": "root",
               "original_task_id": "other", "timeout_retry_from": "other"}

    real_load = load_task_result
    state = {"fail": True}

    def guarded(root, task_id, *args, **kwargs):
        if str(task_id) == "retry" and state["fail"]:
            raise OSError("the saved task is unreadable")
        return real_load(root, task_id, *args, **kwargs)

    monkeypatch.setattr("ouroboros.task_results.load_task_result", guarded)
    answer, event, prepared = _schedule(monkeypatch, repo, drive, by="retry", scope="room-b",
                                       lineage=metadata)
    assert event is not None, answer
    assert event["project_id"] == "room-b" and prepared == ["room-b"], answer
    state["fail"] = False

    # The parent leaves RUNNING: admission reads only its saved record.
    from supervisor import events

    supervisor = _supervisor(drive)
    events._handle_schedule_task(event, supervisor)
    [task] = supervisor.PENDING
    assert task["project_id"] == task["_project_admission"]["project_id"] == "room-b"
    assert task["_prepared_lineage"] == ["retry", "previous"]
    assert "other" not in task["_prepared_lineage"]
    assert task["_progress_ancestors"] == ("retry",)
    assert "other" not in task["_progress_ancestors"]


def test_a_running_root_retry_admission_uses_its_running_row_not_the_saved_one(tmp_path, monkeypatch):
    """A parent still RUNNING decides its room from its running row: its saved record is not read, so a stale
    saved retry cannot redirect admission, and its client metadata labels are not used either."""
    repo, drive = _tree(tmp_path, bound_to="room-b")
    registry.bind_task_to_project(drive, "previous", "room-b", origin=MOVED)
    registry.bind_task_to_project(drive, "other", "room-a", origin=MOVED)
    # Prep reads the saved row (the parent is not running yet) and follows its saved logical root.
    seed_result(drive, "retry", {
        "status": "running", "type": "task", "delegation_role": "root",
        "root_task_id": "previous",
    })
    metadata = {"root_task_id": "previous", "delegation_role": "root",
               "original_task_id": "other", "timeout_retry_from": "other"}
    answer, event, prepared = _schedule(monkeypatch, repo, drive, by="retry", scope="room-b",
                                       lineage=metadata)
    assert event is not None, answer
    assert event["project_id"] == "room-b" and prepared == ["room-b"], answer

    # The parent is now RUNNING in room-b. Its saved record is replaced with one pointing at room-a, and any
    # read of it would fail loudly: admission must use the running row, not the saved one.
    seed_result(drive, "retry", {
        "status": "running", "type": "task", "delegation_role": "root",
        "root_task_id": "other",
    })
    real_load = load_task_result

    def guarded(root, task_id, *args, **kwargs):
        if str(task_id) == "retry":
            raise AssertionError("admission read the saved parent while it was RUNNING")
        return real_load(root, task_id, *args, **kwargs)

    monkeypatch.setattr("ouroboros.task_results.load_task_result", guarded)
    stale_running = {"project_id": "room-b", "root_task_id": "previous", "delegation_role": "root",
                    "metadata": metadata}
    supervisor = _admit(drive, event, by="retry", running=stale_running)
    [task] = supervisor.PENDING
    assert task["project_id"] == task["_project_admission"]["project_id"] == "room-b"
    assert task["_prepared_lineage"] == ["retry", "previous"]
    assert "other" not in task["_prepared_lineage"]
    assert task["_progress_ancestors"] == ("retry",)


def test_a_parents_legacy_basis_is_no_admission_for_new_work(tmp_path, monkeypatch):
    """A parent readmitted after the move (a crash retry) runs in the moved room on the basis the queue recaptured."""
    repo, drive = _tree(tmp_path)
    recaptured = {**registry.project_admission_view(drive, "room-b", frozen=True), "legacy_basis": True}

    _answer, event, _prepared = _schedule(monkeypatch, repo, drive, scope="room-b")
    supervisor = _admit(drive, event, running={"project_id": "room-b", "_project_admission": recaptured})
    [task] = supervisor.PENDING
    basis = task["_project_admission"]
    assert basis["project_id"] == "room-b" and not basis.get("legacy_basis") and basis is not recaptured


@pytest.mark.parametrize(("created", "bound"), [(True, True), (True, False), (False, False)])
def test_a_parents_recorded_absence_is_no_basis_to_lend(tmp_path, monkeypatch, created, bound):
    """An API task started in a scope no room had yet. A new helper is new work: it is admitted on what the registry
    says of that scope now, a room created since included, whether or not its lineage was placed into it. The running
    parent keeps its own lease. Lent the old absence, the queue's final guard would refuse every helper it asks for."""
    import copy

    repo, drive = _tree(tmp_path, bound_to="")
    absent = registry.project_admission_view(drive, "room-n", allow_unregistered=True, frozen=True)
    assert absent["project"] is None
    if created:
        registry.create_project(drive, "room-n", name="room-n")
    if bound:
        registry.bind_task_to_project(drive, "parent", "room-n", origin=MOVED)
    lease = copy.deepcopy(absent)

    answer, event, prepared = _schedule(monkeypatch, repo, drive, scope="room-n")
    assert event is not None and event["project_id"] == "room-n" and prepared == ["room-n"], answer
    supervisor = _admit(drive, event, running={"project_id": "room-n", "_project_admission": absent})
    [task] = supervisor.PENDING
    basis = task["_project_admission"]
    assert task["project_id"] == basis["project_id"] == "room-n" and not basis.get("legacy_basis")
    assert (basis["project"] or {}).get("id") == ("room-n" if created else None)
    assert basis == registry.project_admission_view(drive, "room-n", allow_unregistered=True, frozen=True)
    assert supervisor.RUNNING["parent"]["task"]["_project_admission"] == lease  # the parent's own lease, intact


def test_a_parent_gone_from_running_gives_its_lineage_from_its_own_record(tmp_path):
    """The stored parent is a subagent. Neither its retry labels nor the request's root can choose the room."""
    from types import SimpleNamespace

    from supervisor.events_schedule_task import _admitted_child_project

    _repo, drive = _tree(tmp_path)
    registry.bind_task_to_project(drive, "kid-1", "room-a", origin=MOVED)
    seed_result(drive, "kid-2", {"status": "running", "type": "task", "delegation_role": "subagent",
                                 "parent_task_id": "parent", "root_task_id": "parent",
                                 "original_task_id": "kid-1", "timeout_retry_from": "kid-1"})
    event = {"project_id": "room-b", "original_task_id": "other", "timeout_retry_from": "other", "root_task_id": "other"}
    project_id, basis, refusal, lineage, ancestors = _admitted_child_project(
        event, SimpleNamespace(RUNNING={}, DRIVE_ROOT=drive), None, "kid-2")
    assert refusal is None and project_id == basis["project_id"] == "room-b"
    assert lineage == ["kid-2", "parent"]
    assert ancestors == ("kid-2", "parent")


@pytest.mark.parametrize(("record", "named", "refused"), [
    (None, "room-a", False),  # no record: the request's root (bound to room-b) never names the room
    ("sparse", "room-a", False),  # a record that only lacks a room proves no scope
    ("unscoped", "room-a", True),  # its host attested none: a room named for its child is another
    ("unscoped", "", False),
    ("own", "room-a", True),  # its own assigned room is another
    ("basis", "room-a", True),  # so is its basis's
    ("own", "room-b", False)])
def test_a_parent_gone_from_running_names_its_room_by_its_own_record_alone(tmp_path, record, named, refused):
    """The parent's attempt left RUNNING before its child's admission: what its record holds, read strictly,
    decides the room (a positive id, its own or its basis's, or an absence its host attested); a record lacking one
    proves nothing, and the request's root never stands in for a record."""
    from types import SimpleNamespace

    from supervisor.events_schedule_task import _admitted_child_project

    _repo, drive = _tree(tmp_path, bound_to="")
    seed_result(drive, "elsewhere", {"status": "running", "type": "task", "delegation_role": "root"})
    registry.bind_task_to_project(drive, "elsewhere", "room-b", origin=MOVED)
    facts = {"sparse": {}, "unscoped": {"_project_scope_none": True}, "own": {"project_id": "room-b"},
             "basis": {"_project_admission": registry.project_admission_view(drive, "room-b", frozen=True)}}
    if record is not None:
        seed_result(drive, "gone", {"status": "running", "type": "task", "delegation_role": "subagent",
                                    **facts[record]})
    project_id, basis, refusal, lineage, _ancestors = _admitted_child_project(
        {"project_id": named, "root_task_id": "elsewhere"}, SimpleNamespace(RUNNING={}, DRIVE_ROOT=drive), None, "gone")
    assert "elsewhere" not in lineage and lineage[0] == "gone" and (record is not None or lineage == ["gone"])
    if refused:
        assert refusal[0] == "project_routing_fence_changed" and basis is None
        return
    assert refusal is None and project_id == named
    assert (basis or {}).get("project_id", "") == named


@pytest.mark.parametrize("recorded", ["absent", "registered", "legacy"])
@pytest.mark.parametrize("bound", [False, True])
def test_a_parent_gone_from_running_lends_its_recorded_basis_as_a_running_one_does(tmp_path, recorded, bound):
    """The parent left RUNNING before its child's admission; its stored record keeps the basis it was admitted on.
    The child inherits that record for the same room exactly as from a running row: a registered basis is lent as it
    was, while an absence it recorded and a legacy stamp are no basis to lend (a fresh read of the room)."""
    from types import SimpleNamespace

    from supervisor.events_schedule_task import _admitted_child_project

    _repo, drive = _tree(tmp_path, bound_to="")
    own = (registry.project_admission_view(drive, "room-n", allow_unregistered=True, frozen=True)
           if recorded == "absent" else registry.project_admission_view(drive, "room-a", frozen=True))
    own = {**own, "legacy_basis": True} if recorded == "legacy" else own
    room = own["project_id"]
    registry.create_project(drive, "room-n", name="room-n")  # a room of the recorded absent id, created since
    if bound:
        registry.bind_task_to_project(drive, "parent", room, origin=MOVED)
    seed_result(drive, "gone", {"status": "completed", "type": "task", "delegation_role": "subagent",
                                "parent_task_id": "parent", "root_task_id": "parent",
                                "project_id": room, "_project_admission": own})

    project_id, basis, refusal, _lineage, _ancestors = _admitted_child_project(
        {"project_id": room}, SimpleNamespace(RUNNING={}, DRIVE_ROOT=drive), None, "gone")
    assert refusal is None and project_id == basis["project_id"] == room and not basis.get("legacy_basis")
    fresh = registry.project_admission_view(drive, room, frozen=True)
    assert basis == (own if recorded == "registered" else fresh)


def _parent_elsewhere(drive, where, event, room):
    """Admit ``event`` with its parent running in ``room``, or gone from RUNNING with its record naming ``room``."""
    from supervisor import events

    if where == "running":
        admitted = registry.project_admission_view(drive, room, frozen=True) if room else None
        return _admit(drive, event, running={"project_id": room, **({"_project_admission": admitted} if room else {})})
    seed_result(drive, "parent", {"status": "running", "type": "task", "delegation_role": "root", "project_id": room})
    supervisor = _supervisor(drive)
    events._handle_schedule_task(event, supervisor)
    return supervisor


def _refused(drive, supervisor, event):
    assert supervisor.PENDING == []
    stored = load_task_result(drive, event["task_id"])
    assert stored["admission_outcome"] == "never_admitted"
    assert stored["reason_code"] == "project_routing_fence_changed"
    assert not registry.project_binding_for_task(drive, event["task_id"], strict=True)


@pytest.mark.parametrize("where", ["running", "stored"])
@pytest.mark.parametrize("named", ["", "room-b", "room-a"])
def test_a_child_is_admitted_only_to_the_room_its_parent_is_in_when_no_binding_names_one(tmp_path, monkeypatch,
                                                                                          where, named):
    """The parent works in room-a and no binding of its lineage names a room (its root's bind failed, say): a request
    naming no room or another one (an older producer, a request carrying another id) is refused before anything is
    admitted, whether the parent still runs or left RUNNING with its record; the room it is in admits it."""
    repo, drive = _tree(tmp_path, bound_to="")
    answer, event, prepared = _schedule(monkeypatch, repo, drive, scope="room-a")
    assert event is not None and event["project_id"] == "room-a" and prepared == ["room-a"], answer
    event = {**event, "project_id": named}

    supervisor = _parent_elsewhere(drive, where, event, "room-a")
    if named != "room-a":
        _refused(drive, supervisor, event)
        return
    [task] = supervisor.PENDING
    basis = task["_project_admission"]
    assert task["project_id"] == basis["project_id"] == "room-a" and basis["project"]["id"] == "room-a"
    assert not basis.get("legacy_basis") and registry.validate_project_admission(basis) == basis


@pytest.mark.parametrize("where", ["running", "stored"])
def test_a_root_the_request_names_never_chooses_the_childs_room(tmp_path, monkeypatch, where):
    """The request names the root of another tree, bound to room-b, and that room: the lineage read is the parent's
    own (its running row or record names its root, or it is one), so the room its parent is in decides."""
    repo, drive = _tree(tmp_path, bound_to="")
    seed_result(drive, "elsewhere", {"status": "running", "type": "task", "delegation_role": "root"})
    registry.bind_task_to_project(drive, "elsewhere", "room-b", origin=MOVED)
    answer, event, _prepared = _schedule(monkeypatch, repo, drive, scope="room-a")
    assert event is not None and event["root_task_id"] == "parent", answer
    event = {**event, "root_task_id": "elsewhere", "project_id": "room-b"}

    _refused(drive, _parent_elsewhere(drive, where, event, "room-a"), event)


@pytest.mark.parametrize("named", ["", "room-a"])
def test_a_main_parents_helper_is_admitted_with_no_room_and_refused_a_room_it_names(tmp_path, monkeypatch, named):
    """A parent running in Main with no bound lineage: its ordinary helper is admitted with no room; a request naming
    a room for it is refused (its producer, reading the same scope, names none)."""
    repo, drive = _tree(tmp_path, bound_to="")
    answer, event, prepared = _schedule(monkeypatch, repo, drive, scope="")
    assert event is not None and event["project_id"] == "" and prepared == [""], answer
    event = {**event, "project_id": named}

    supervisor = _parent_elsewhere(drive, "running", event, "")
    if named:
        _refused(drive, supervisor, event)
        return
    [task] = supervisor.PENDING
    assert not task.get("project_id") and task.get("_project_admission") is None


def test_a_room_changed_after_preparation_refuses_the_child_before_admission(tmp_path, monkeypatch):
    from ouroboros.headless import task_state_dir

    repo, drive = _tree(tmp_path, bound_to="")
    answer, event, prepared = _schedule(monkeypatch, repo, drive, scope="room-a")
    assert event["project_id"] == "room-a" and prepared == ["room-a"], answer
    registry.bind_task_to_project(drive, "parent", "room-b", origin=MOVED)  # moved between the two steps

    supervisor = _admit(drive, event, running={"project_id": "room-a"})
    assert supervisor.PENDING == []
    stored = load_task_result(drive, event["task_id"])
    assert stored["admission_outcome"] == "never_admitted"
    assert stored["reason_code"] == "project_routing_fence_changed"
    assert "scheduling it again prepares it for the current one" in stored["result"]
    assert not (task_state_dir(drive, event["task_id"]) / "data").exists()


def test_an_unreadable_binding_refuses_the_child_before_anything_is_prepared(tmp_path, monkeypatch):
    from ouroboros import store_bindings

    repo, drive = _tree(tmp_path)

    def unreadable(_root):
        raise OSError("bindings store unreadable")

    monkeypatch.setattr(store_bindings, "projection", unreadable)
    answer, event, prepared = _schedule(monkeypatch, repo, drive, scope="room-a")
    assert event is None and prepared == []
    assert "TOOL_ADMISSION_UNAVAILABLE" in answer and "nothing was prepared" in answer
