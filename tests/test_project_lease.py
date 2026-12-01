"""Multi-project lease + registry + chat-id policy (v6.32.0)."""

from __future__ import annotations
import pathlib

import pytest

from ouroboros.contracts.chat_id_policy import (
    PROJECT_CHAT_ID_MIN,
    WEB_UI_CHAT_ID,
    is_a2a_chat_id,
    is_project_chat_id,
    project_chat_id,
)
from ouroboros.project_lease import candidate_is_leasable, running_project_ids


def _task(project_id="", role="", tid="t1"):
    task = {"id": tid, "type": "task"}
    if project_id:
        task["project_id"] = project_id
    if role:
        task["delegation_role"] = role
    return task


def _meta(task):
    """Production RUNNING value shape: meta dict wrapping the task."""
    return {"task": task, "worker_id": 0, "last_heartbeat_at": 1.0}


def test_running_project_ids_counts_top_level_scoped_tasks_only():
    # Mix the PRODUCTION meta shape (workers.py RUNNING values) with bare task
    # dicts — running_project_ids must unwrap meta and still count both.
    running = [
        _meta(_task("alpha")),               # production shape
        _task("beta"),                       # bare task dict
        _meta(_task("", tid="plain")),       # unscoped: no lane
        _meta(_task("gamma", role="subagent")),  # swarm member: no lease of its own
        {**_meta(_task("delta")), "lane": "conversation"},  # a room's reply turn answers beside its work
        "garbage",
        None,
    ]
    assert running_project_ids(running) == {"alpha", "beta"}


def test_running_project_ids_unwraps_production_meta_shape():
    """Regression for the inert-lease bug: RUNNING.values() are meta dicts."""
    running = {"t1": _meta(_task("racer"))}.values()
    ids = running_project_ids(running)
    assert ids == {"racer"}
    assert candidate_is_leasable(_task("racer", tid="t2"), ids) is False


def test_candidate_is_leasable_matrix():
    leased = {"alpha"}
    # Unscoped tasks never serialize.
    assert candidate_is_leasable(_task(""), leased) is True
    # A second writer for a leased project waits.
    assert candidate_is_leasable(_task("alpha"), leased) is False
    # A different project proceeds in parallel.
    assert candidate_is_leasable(_task("beta"), leased) is True
    # The leased project's OWN subagents must not deadlock the swarm.
    assert candidate_is_leasable(_task("alpha", role="subagent"), leased) is True


def test_the_lane_is_its_trees_while_a_sleeping_root_waits_on_live_members():
    """A sleep is its actor's wait: its tree keeps the lane its live children write under (``lane_holders``)."""
    from ouroboros.project_lease import lane_holders

    sleep = {"reason": "sleep", "sleep": {}}
    root = {**_task("alpha", tid="root"), "root_task_id": "root", "_budget_pause": sleep}
    kid = {**_task("alpha", role="subagent", tid="kid"), "root_task_id": "root"}
    foreign = {**_task("alpha", tid="foreign"), "root_task_id": "foreign"}
    foreign_kid = {**_task("alpha", role="subagent", tid="f-kid"), "root_task_id": "foreign"}
    holders = lane_holders([_meta(kid)], [root, foreign, foreign_kid])
    assert holders == {"alpha": {"root"}}, "a running child keeps its sleeping root's lane"
    assert candidate_is_leasable(kid, set(), holders=holders), "its own tree's lane admits it"
    assert not candidate_is_leasable(foreign, set(), holders=holders)
    assert not candidate_is_leasable(foreign_kid, set(), holders=holders), "another tree's child waits too"
    woken = {**{k: v for k, v in root.items() if k != "_budget_pause"}, "_budget_pause_resume": {"pause": sleep}}
    assert lane_holders([], [woken, kid]) == {"alpha": {"root"}}, "woken, not yet started: a queued child keeps it"
    assert lane_holders([], [root, foreign]) == {}, "nothing of its tree alive: the sleep alone keeps nothing"
    assert candidate_is_leasable(foreign, set(), holders={}) and candidate_is_leasable(foreign_kid, set(), holders={})
    assert lane_holders([_meta(kid)], [{**root, "_budget_pause": {"reason": "owner"}}]) == {}, "a Pause keeps its rule"
    assert lane_holders([_meta(foreign)], []) == {"alpha": {"foreign"}}
    assert lane_holders([{**_meta(foreign), "lane": "conversation"}], []) == {}
    # A released tree takes its lane back only once it is free, never beside another tree: no two trees wait
    # on each other. Of two sleeping trees whose members are all queued, the first queued keeps it.
    taken = lane_holders([_meta(foreign)], [root, kid])
    assert taken == {"alpha": {"foreign"}} and not candidate_is_leasable(kid, set(), holders=taken)
    other = {**_task("alpha", tid="other"), "root_task_id": "other", "_budget_pause": sleep}
    other_kid = {**_task("alpha", role="subagent", tid="o-kid"), "root_task_id": "other"}
    first = lane_holders([], [root, kid, other, other_kid])
    assert first == {"alpha": {"root"}} and candidate_is_leasable(kid, set(), holders=first)
    assert not candidate_is_leasable(other_kid, set(), holders=first)


def _in(project, tid, folder="", *, role="", root="", **fields):
    """A queue row of ``project`` working in the recorded external ``folder``."""
    task = {**_task(project, role=role, tid=tid), "root_task_id": root or tid, **fields}
    if folder:
        task.update(workspace_root=folder, workspace_mode="external")
    return task


def test_one_recorded_folder_is_one_lane_whichever_room_starts_work_in_it():
    """Owner 15.11.2026: independent pooled work in one external folder waits its turn across rooms."""
    from ouroboros.project_lease import folder_projects, lane_holders, lane_wait

    shared = "/work/shared"
    writer = _in("p", "p1", shared)
    newcomer, elsewhere = _in("q", "q1", shared), _in("q", "q2", "/work/other")
    running = [_meta(writer)]
    holders, leased = lane_holders(running, [newcomer, elsewhere]), running_project_ids(running)
    assert holders == {"p": {"p1"}, ("folder", shared): {"p1"}, ("folder", shared, "acting"): {"p1"}}
    assert not candidate_is_leasable(newcomer, leased, holders=holders), "another room's work in the folder waits"
    assert candidate_is_leasable(elsewhere, leased, holders=holders), "another folder runs beside it"
    # The previous exclusions stay: a helper, unscoped work and a room's conversation turn neither hold nor wait.
    assert candidate_is_leasable(_in("q", "kid", shared, role="subagent", root="q9"), leased, holders=holders)
    assert candidate_is_leasable(_in("", "plain", shared), leased, holders=holders)
    assert lane_holders([{**_meta(_in("p", "turn", shared)), "lane": "conversation"}], []) == {}
    # The chooser's next pick sees the first one at once: a selected row joins what holds lanes.
    picked = [{"task": newcomer}]
    assert not candidate_is_leasable(_in("r", "r1", shared), running_project_ids(picked),
                                     holders=lane_holders(picked, [])), "the first selected row holds the folder"
    # A pending move counts the folder its readmission selects, never the one it still records.
    moving = _in("r", "r2", "/work/old", _placement_folder=shared)
    assert not candidate_is_leasable(moving, leased, holders=holders)
    assert candidate_is_leasable({**moving, "_placement_folder": ""}, leased, holders=holders)
    # The wait names the holder and its room; a free folder names nobody. Nothing is written on the row.
    before = dict(newcomer)
    assert lane_wait(newcomer, holders, folder_projects(running + [newcomer])) == {
        "lane": "folder", "task_id": "p1", "project_id": "p", "folder": shared}
    assert folder_projects([writer, {**writer, "project_id": "later"}])[("p1", shared)] == "p", "the first row wins"
    assert lane_wait(newcomer, lane_holders([], [newcomer]), folder_projects([newcomer])) == {} and newcomer == before


def test_a_queued_root_names_the_tree_keeping_its_projects_lane_first_and_nothing_else_ever():
    """Owner 21.11.2026 («5A»): the queue stays as it is, and a waiting root says behind which work it stands now.
    The Project's lane is the nearer cause; the folder's names a holder of another Project. Never a helper, unscoped
    work or the row's own tree (``project_lease.lane_wait``, pure: it changes no row)."""
    from ouroboros.project_lease import folder_projects, lane_holders, lane_wait

    shared = "/work/shared"
    writer, sibling = _in("p", "p1", shared), _in("p", "p2", shared)
    running = [_meta(writer)]
    holders = lane_holders(running, [sibling])
    assert not candidate_is_leasable(sibling, running_project_ids(running), holders=holders)
    rows = running + [sibling]
    behind_p1 = {"lane": "project", "task_id": "p1", "project_id": "p"}
    assert lane_wait(sibling, holders, folder_projects(rows)) == behind_p1, "its Project's lane first"
    assert lane_wait(_in("p", "p3"), holders, folder_projects(rows)) == behind_p1
    assert lane_wait(_in("p", "p3"), {"p": {"zz", "aa", "p3"}}, {})["task_id"] == "aa", "the first in sorted order"
    assert lane_wait(sibling, lane_holders([], [sibling]), folder_projects([sibling])) == {}, "the holder left: nobody"
    for row in (_in("p", "kid", shared, role="subagent", root="q9"), _in("", "plain", shared),
                _in("p", "p1-retry", root="p1")):
        assert lane_wait(row, holders, folder_projects(rows)) == {}, row["id"]
    turn = [{**_meta(writer), "lane": "conversation"}]
    assert lane_wait(sibling, lane_holders(turn, [sibling]), folder_projects(turn + [sibling])) == {}, \
        "a conversation turn holds none"
    assert "_lane_wait" not in sibling and "lane_wait" not in sibling


def test_earlier_holders_of_one_folder_never_lock_each_other_and_a_newcomer_waits_for_all():
    """Two trees that already held one folder (cold: asleep beside a live helper) take turns; a new one waits."""
    from ouroboros.project_lease import lane_holders

    shared, sleep = "/work/shared", {"reason": "sleep", "sleep": {}}

    def woken(row):
        return {**{k: v for k, v in row.items() if k != "_budget_pause"}, "_budget_pause_resume": {"pause": sleep}}

    first, second = _in("p", "t1", shared, _budget_pause=sleep), _in("q", "t2", shared, _budget_pause=sleep)
    helpers = [_meta(_in("p", "t1-kid", role="subagent", root="t1")), _meta(_in("q", "t2-kid", role="subagent", root="t2"))]
    newcomer = _in("r", "t3", shared)
    holders = lane_holders(helpers, [first, second, newcomer])
    assert holders[("folder", shared)] == {"t1", "t2"} and ("folder", shared, "acting") not in holders
    assert not candidate_is_leasable(newcomer, set(), holders=holders), "a newcomer waits for every holder"
    back = woken(first)
    holders = lane_holders(helpers, [back, second, newcomer])
    assert candidate_is_leasable(back, set(), holders=holders), "a returning holder never waits for one only cold"
    acting = helpers + [_meta(back)]
    holders = lane_holders(acting, [woken(second), newcomer])
    assert not candidate_is_leasable(woken(second), running_project_ids(acting), holders=holders), \
        "the other holder's return waits while the first acts in the folder"
    assert not candidate_is_leasable(newcomer, running_project_ids(acting), holders=holders)


def test_a_tree_with_only_queued_members_takes_its_lanes_back_together_or_not_at_all(monkeypatch):
    """A sleeping root whose members are only queued keeps its Project's and its folder's lanes together: never a free
    folder while another tree holds its Project, which would stop another room's work it cannot start itself.
    Accepted cold custody keeps every lane it held, as before."""
    from ouroboros import sleep_custody
    from ouroboros.project_lease import lane_holders

    shared, sleep = "/work/shared", {"reason": "sleep", "sleep": {}}
    asleep = _in("p", "t1", shared, _budget_pause=sleep)
    its_kid = _in("p", "t1-kid", role="subagent", root="t1")
    project_writer, newcomer = _meta(_in("p", "x1")), _in("r", "n1", shared)
    held = lane_holders([project_writer], [asleep, its_kid, newcomer])
    assert held == {"p": {"x1"}}, "its Project is another tree's: it keeps no lane at all"
    assert candidate_is_leasable(newcomer, {"p"}, holders=held), "the free folder starts another room's work"
    assert not candidate_is_leasable(its_kid, {"p"}, holders=held), "its own queued member still waits for the Project"
    free = lane_holders([], [asleep, its_kid, newcomer])
    assert free == {"p": {"t1"}, ("folder", shared): {"t1"}}, "with both free it takes both back"
    assert not candidate_is_leasable(newcomer, set(), holders=free) and candidate_is_leasable(its_kid, set(), holders=free)
    real = sleep_custody.carrier_receipt
    monkeypatch.setattr(sleep_custody, "carrier_receipt", lambda task: {"retains_project_lane": True}
                        if task.get("id") == "t1" else real(task))
    kept = lane_holders([project_writer], [asleep, newcomer])
    assert kept["p"] == {"x1", "t1"} and kept[("folder", shared)] == {"t1"}, "accepted custody keeps what it held"


def test_project_chat_id_policy():
    assert is_project_chat_id(WEB_UI_CHAT_ID) is False
    assert is_project_chat_id(-5) is False
    cid = project_chat_id("my-game")
    assert cid >= PROJECT_CHAT_ID_MIN
    assert is_project_chat_id(cid) is True
    assert is_a2a_chat_id(cid) is False
    # Deterministic and id-sensitive.
    assert project_chat_id("my-game") == cid
    assert project_chat_id("other") != cid
    # Empty scope falls back to the main chat.
    assert project_chat_id("") == WEB_UI_CHAT_ID


def test_registry_create_idempotent_and_summary(tmp_path):
    from ouroboros.projects_registry import (
        create_project,
        get_project,
        list_projects,
        projects_summary,
    )

    entry = create_project(tmp_path, "racer", name="Cyber Racer")
    assert entry["id"] == "racer"
    assert "status" not in entry  # statuses removed (v6.33.0)
    assert entry["chat_id"] == project_chat_id("racer")

    again = create_project(tmp_path, "racer", name="ignored on existing")
    assert again["name"] == "Cyber Racer"
    assert len(list_projects(tmp_path)) == 1

    rows = projects_summary(tmp_path)
    assert rows and rows[0]["id"] == "racer" and rows[0]["chat_id"] == entry["chat_id"]
    assert "status" not in rows[0]
    assert get_project(tmp_path, "missing") is None


def test_registry_reconcile_registers_existing_stores_never_prunes(tmp_path):
    from ouroboros.projects_registry import create_project, list_projects, reconcile_projects

    create_project(tmp_path, "kept")
    (tmp_path / "projects" / "legacy-store" / "knowledge").mkdir(parents=True)

    added = reconcile_projects(tmp_path)

    assert added == 1
    ids = {p["id"] for p in list_projects(tmp_path)}
    assert ids == {"kept", "legacy-store"}
    # Second run is a no-op (idempotent) and nothing is pruned.
    assert reconcile_projects(tmp_path) == 0
    assert {p["id"] for p in list_projects(tmp_path)} == ids


_GHOST_ID = "proj_deadbeef1234"
_TOMB_ID = "proj_deadtomb0001"


def _store(drive_root, project_id):
    """Materialize the on-disk shape project_facts creates for a project store."""
    (drive_root / "projects" / project_id / "knowledge").mkdir(parents=True)


def _empty_legacy_registry(drive_root):
    from ouroboros.utils import atomic_write_json

    atomic_write_json(drive_root / "state" / "projects.json", {"projects": []})


def _write_bindings(drive_root, rows):
    """Write the durable task->project binding rows directly (``tests._bindings``).

    bind_task_to_project would CREATE the registry row it binds to, which is
    exactly the state these tests must not have: the guard only matters for a
    store whose registry row is missing.
    """
    from tests._bindings import save_bindings

    save_bindings(drive_root, {"bindings": rows})


def _read_bindings(drive_root):
    from tests._bindings import load_bindings

    return load_bindings(drive_root)["bindings"]


def _binding(project_id, task_id="t-1"):
    return {
        "task_id": task_id,
        "project_id": project_id,
        "project_chat_id": project_chat_id(project_id),
        "bound_at": "2026-08-26T00:00:00Z",
        "origin_absent": "post_hoc_unresolved",
    }


def test_reconcile_skips_workspace_derived_store_without_a_binding(tmp_path):
    """A proj_<hash> store minted by project_facts for a workspace path is not a
    project room: with no durable binding it must never become a sidebar row."""
    from ouroboros.projects_registry import list_projects, reconcile_projects

    _empty_legacy_registry(tmp_path)
    _store(tmp_path, _GHOST_ID)

    assert reconcile_projects(tmp_path) == 0
    assert list_projects(tmp_path) == []
    # Idempotent: the ghost is skipped again on the next 300s tick, never pruned.
    assert reconcile_projects(tmp_path) == 0
    assert (tmp_path / "projects" / _GHOST_ID / "knowledge").is_dir()


def test_reconcile_registers_workspace_derived_store_with_a_binding(tmp_path):
    from ouroboros.projects_registry import list_projects, reconcile_projects

    _empty_legacy_registry(tmp_path)
    _store(tmp_path, _GHOST_ID)
    _write_bindings(tmp_path, {"t-1": _binding(_GHOST_ID)})

    assert reconcile_projects(tmp_path) == 1
    assert {p["id"] for p in list_projects(tmp_path)} == {_GHOST_ID}


def test_reconcile_still_registers_named_store_beside_a_skipped_ghost(tmp_path):
    from ouroboros.projects_registry import list_projects, reconcile_projects

    _empty_legacy_registry(tmp_path)
    _store(tmp_path, "legacy-store")
    _store(tmp_path, _GHOST_ID)

    assert reconcile_projects(tmp_path) == 1
    assert {p["id"] for p in list_projects(tmp_path)} == {"legacy-store"}


def test_bound_and_named_stores_do_not_recreate_a_lost_registry(tmp_path):
    from ouroboros.projects_registry import _registry_path, list_projects, reconcile_projects

    _store(tmp_path, _GHOST_ID)
    _store(tmp_path, "legacy-store")
    _write_bindings(tmp_path, {"t-1": _binding(_GHOST_ID)})
    assert reconcile_projects(tmp_path) == 0
    assert not _registry_path(tmp_path).exists() and list_projects(tmp_path) == []
    assert _read_bindings(tmp_path)["t-1"] == _binding(_GHOST_ID)
    assert (tmp_path / "projects" / "legacy-store" / "knowledge").is_dir()


def test_reconcile_never_prunes_existing_rows_while_skipping_a_ghost(tmp_path):
    """Function contract: reconcile only ever ADDS. A pass that skips a ghost
    must leave every pre-existing row untouched."""
    from ouroboros.projects_registry import create_project, list_projects, reconcile_projects

    create_project(tmp_path, "kept", name="Kept Project")
    _store(tmp_path, _GHOST_ID)

    assert reconcile_projects(tmp_path) == 0
    rows = list_projects(tmp_path)
    assert [p["id"] for p in rows] == ["kept"]
    assert rows[0]["name"] == "Kept Project"


def test_reconcile_survives_malformed_binding_rows(tmp_path):
    from ouroboros.projects_registry import list_projects, reconcile_projects

    _empty_legacy_registry(tmp_path)
    _store(tmp_path, "legacy-store")
    _store(tmp_path, _GHOST_ID)
    _store(tmp_path, "proj_00000000cafe")
    _write_bindings(tmp_path, {
        "t-str": "not-a-dict",
        "t-noid": {"task_id": "t-noid", "bound_at": "2026-08-26T00:00:00Z"},
        "t-null": {"task_id": "t-null", "project_id": None},
        # A list whose string spelling sanitizes to a real id cannot vouch for it.
        "t-list": {"task_id": "t-list", "project_id": ["proj_00000000cafe"]},
        "t-ok": _binding(_GHOST_ID, task_id="t-ok"),
    })

    assert reconcile_projects(tmp_path) == 2
    assert {p["id"] for p in list_projects(tmp_path)} == {"legacy-store", _GHOST_ID}


def test_reconcile_leaves_a_tombstoned_workspace_store_tombstoned(tmp_path):
    """A binding and the owner's store survive deletion alongside the registry tombstone."""
    from ouroboros.projects_registry import (
        PROJECT_TOMBSTONED,
        begin_project_deletion,
        complete_project_deletion,
        create_project,
        list_projects,
        list_reserved_projects,
        reconcile_projects,
    )

    create_project(tmp_path, _TOMB_ID)
    _store(tmp_path, _TOMB_ID)
    _write_bindings(tmp_path, {"t-tomb": _binding(_TOMB_ID, task_id="t-tomb")})
    begin_project_deletion(tmp_path, _TOMB_ID)
    assert reconcile_projects(tmp_path) == 0
    assert list_reserved_projects(tmp_path)[0]["lifecycle"] == "deleting"
    complete_project_deletion(tmp_path, _TOMB_ID)

    # The binding survived the deletion (nothing removed it).
    assert _read_bindings(tmp_path)["t-tomb"]["project_id"] == _TOMB_ID

    assert reconcile_projects(tmp_path) == 0
    assert list_projects(tmp_path) == []
    reserved = {p["id"]: p["lifecycle"] for p in list_reserved_projects(tmp_path)}
    assert reserved == {_TOMB_ID: PROJECT_TOMBSTONED}


def test_legacy_store_cannot_take_a_reserved_chat_id(tmp_path, monkeypatch):
    """Such a shelf never registers, and seeing so every tick never takes the writer lock back for a scan."""
    from ouroboros import projects_registry as registry

    registry._save(tmp_path, {"projects": [{
        "id": "reserved", "chat_id": project_chat_id("legacy-store"), "lifecycle": "tombstoned", "cognition": {},
    }]})
    _store(tmp_path, "legacy-store")
    path = registry._registry_path(tmp_path)
    original = path.read_bytes()
    real_scan, writer_free = registry.unregistered_project_stores, []

    def scan_while_probing(drive_root, rows):
        writer_free.append(_writer_free(drive_root))
        return real_scan(drive_root, rows)

    monkeypatch.setattr(registry, "unregistered_project_stores", scan_while_probing)
    assert registry.reconcile_projects(tmp_path) == 0
    assert path.read_bytes() == original
    assert writer_free == [True]


@pytest.mark.parametrize("source", ["healthy_without_row", "exact_copy", "missing_copy"])
def test_reconcile_recovers_a_marked_real_room_with_its_name(tmp_path, source):
    """A legacy import gets a new incarnation. A certified whole-registry restore keeps the original."""
    from ouroboros import projects_registry as registry
    from ouroboros.project_facts import project_id_from_display_name
    from ouroboros.projects_registry import (
        _registry_witness_path, create_project, list_projects, reconcile_projects,
    )

    pid = project_id_from_display_name("динозавры")
    assert pid.startswith("proj_")
    born = create_project(tmp_path, pid, name="динозавры")["created_at"]
    _store(tmp_path, pid)
    # One tick with the row alive stamps the marker into the existing store.
    assert reconcile_projects(tmp_path) == 0
    assert (tmp_path / "projects" / pid / ".project.json").is_file()

    prior = registry.project_admission_view(tmp_path, pid, frozen=True)
    if source == "healthy_without_row":
        registry._save(tmp_path, {"projects": []})
        assert reconcile_projects(tmp_path) == 1
    else:
        registry._registry_path(tmp_path).unlink()
        if source == "missing_copy":
            _registry_witness_path(tmp_path).unlink()
        assert reconcile_projects(tmp_path) == 0
        if source == "missing_copy":
            assert not registry._registry_path(tmp_path).exists()
            with pytest.raises(FileNotFoundError):
                registry.project_admission_view(tmp_path, pid)
            return
    rows = list_projects(tmp_path)
    assert [p["id"] for p in rows] == [pid]
    assert rows[0]["name"] == "динозавры" and rows[0]["origin"] == "owner" and rows[0]["created_at"] == born
    if source == "exact_copy":
        assert rows[0]["routing_incarnation"] == prior["project"]["routing_incarnation"]
    else:
        assert rows[0]["routing_incarnation"] != prior["project"]["routing_incarnation"]
        with pytest.raises(registry.ProjectAdmissionError, match="changed"):
            with registry.project_admission_guard(tmp_path, prior):
                pytest.fail("A legacy import cannot authorize old prepared work")


def test_marker_maintenance_never_mkdirs_and_skips_reconcile_origin(tmp_path):
    """Only a registered owner-created room with an existing store receives a historical marker."""
    from ouroboros.projects_registry import create_project, reconcile_projects

    create_project(tmp_path, "fileless", name="File-less room")
    _store(tmp_path, "legacy-store")

    assert reconcile_projects(tmp_path) == 1  # legacy-store, origin=reconcile

    assert not (tmp_path / "projects" / "fileless").exists()
    assert not (tmp_path / "projects" / "legacy-store" / ".project.json").exists()


def test_marker_follows_a_rename_on_the_next_tick(tmp_path):
    """The registered room's existing store follows a rename on the next maintenance tick."""
    import json

    from ouroboros.projects_registry import create_project, reconcile_projects, update_project

    create_project(tmp_path, _GHOST_ID, name="Before")
    _store(tmp_path, _GHOST_ID)
    reconcile_projects(tmp_path)
    update_project(tmp_path, _GHOST_ID, name="After")
    reconcile_projects(tmp_path)

    marker = json.loads(
        (tmp_path / "projects" / _GHOST_ID / ".project.json").read_text(encoding="utf-8")
    )
    assert marker["name"] == "After"


def test_unreadable_bindings_skip_only_legacy_registration_and_the_markers_are_still_repaired(tmp_path):
    """The reconcile pass reads the bindings only to decide whether a legacy store registers: while they cannot be
    read now that decision is skipped for the pass (no store registers) and the due marker repairs still run."""
    import json

    from ouroboros.projects_registry import create_project, reconcile_projects, update_project
    from tests._bindings import break_bindings, heal_bindings, save_bindings

    create_project(tmp_path, _GHOST_ID, name="Before")
    _store(tmp_path, _GHOST_ID)
    reconcile_projects(tmp_path)
    update_project(tmp_path, _GHOST_ID, name="After")
    save_bindings(tmp_path, {"bindings": {}})
    break_bindings(tmp_path)
    reconcile_projects(tmp_path)
    marker = json.loads((tmp_path / "projects" / _GHOST_ID / ".project.json").read_text(encoding="utf-8"))
    assert marker["name"] == "After", "the marker repair ran though the bindings could not be read"
    heal_bindings(tmp_path)


def _writer_free(drive_root) -> bool:
    """Whether another thread could take the registry writer lock at once, right now."""
    import threading

    from ouroboros import project_registry_recovery as recovery, projects_registry as registry

    free = []

    def probe():
        try:
            with recovery.writer_lock(registry._registry_path(drive_root), timeout=0):
                free.append(True)
        except TimeoutError:
            free.append(False)

    prober = threading.Thread(target=probe)
    prober.start()
    prober.join(10)
    return free == [True]


def test_marker_upkeep_reads_every_store_with_the_registry_writer_free(tmp_path, monkeypatch):
    """The pass reads the stores outside the writer lock, so a room edit is never held behind them."""
    from ouroboros import projects_registry as registry

    registry.create_project(tmp_path, _GHOST_ID, name="Room")
    _store(tmp_path, _GHOST_ID)
    registry.reconcile_projects(tmp_path)  # stamps the marker: nothing is due on the next tick
    real_read, writer_free = registry._read_store_marker, []

    def read_while_probing(store_dir):
        writer_free.append(_writer_free(tmp_path))
        return real_read(store_dir)

    monkeypatch.setattr(registry, "_read_store_marker", read_while_probing)
    assert registry.reconcile_projects(tmp_path) == 0
    assert writer_free == [True]


def test_deleted_room_stays_dead_even_after_registry_file_loss(tmp_path):
    """The exact registry includes its tombstone, and the owner's memory survives deletion."""
    from ouroboros.projects_registry import (
        begin_project_deletion,
        complete_project_deletion,
        create_project,
        list_projects,
        reconcile_projects,
    )

    create_project(tmp_path, _TOMB_ID, name="Dead Room")
    _store(tmp_path, _TOMB_ID)
    reconcile_projects(tmp_path)  # stamps the marker while the row is ACTIVE
    assert (tmp_path / "projects" / _TOMB_ID / ".project.json").is_file()

    begin_project_deletion(tmp_path, _TOMB_ID)
    complete_project_deletion(tmp_path, _TOMB_ID)
    assert not (tmp_path / "projects" / _TOMB_ID / ".project.json").exists()
    assert (tmp_path / "projects" / _TOMB_ID / "knowledge").is_dir()  # memory preserved

    (tmp_path / "state" / "projects.json").unlink()  # registry catastrophe
    assert reconcile_projects(tmp_path) == 0
    assert list_projects(tmp_path) == []


def test_one_unwritable_store_does_not_abort_the_reconcile(tmp_path):
    """One failed marker write leaves the next store eligible for registration."""
    import os

    from ouroboros.projects_registry import create_project, list_projects, reconcile_projects

    create_project(tmp_path, "sealed", name="Sealed")
    _store(tmp_path, "sealed")
    _store(tmp_path, "legacy-store")
    os.chmod(tmp_path / "projects" / "sealed", 0o555)
    try:
        assert reconcile_projects(tmp_path) == 1  # legacy-store still registers
        assert {p["id"] for p in list_projects(tmp_path)} == {"sealed", "legacy-store"}
    finally:
        os.chmod(tmp_path / "projects" / "sealed", 0o755)


def test_journal_and_workpad_roundtrip(tmp_path, monkeypatch):
    import types

    # Scope the project store to tmp_path WITHOUT importlib.reload(config): a
    # reload permanently rebinds ouroboros.config.DATA_DIR for the rest of the
    # pytest process (monkeypatch restores only the env var, not the reloaded
    # module), polluting later tests. project_facts reads config.DATA_DIR at call
    # time, so monkeypatch.setattr (auto-restored) is sufficient and isolated.
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    from ouroboros.tools import project_journal as pj

    ctx = types.SimpleNamespace(project_id="racer", task_id="t-9", drive_root=tmp_path)
    tools = {t.name: t for t in pj.get_tools()}

    out = tools["journal_write"].handler(ctx, kind="start", text="Bootstrapping the racer")
    assert out.startswith("OK:")
    out = tools["journal_write"].handler(ctx, kind="bogus", text="x")
    assert "TOOL_ARG_ERROR" in out
    listing = tools["journal_read"].handler(ctx)
    assert "Bootstrapping the racer" in listing and "START" in listing

    assert tools["workpad_write"].handler(ctx, content="## plan\n- wheels").startswith("OK:")
    assert "wheels" in tools["workpad_read"].handler(ctx)

    digest = pj.journal_tail_digest("racer")
    assert "Bootstrapping the racer" in digest

    # Unscoped ctx without explicit id refuses honestly.
    bare = types.SimpleNamespace(project_id="", task_id="t", drive_root=tmp_path)
    assert "no project scope" in tools["journal_write"].handler(bare, kind="note", text="x")


@pytest.mark.parametrize("failure", ["torn_temp_write", "failed_replace"])
def test_a_failed_workpad_replacement_keeps_the_whole_previous_page(tmp_path, monkeypatch, failure):
    """#1854: a replacement that dies mid-write or at the swap leaves the complete
    previous page and says so; it never exposes an empty or torn page or a stray temp.
    Beside the page only its lock and its history journal (whose row names the version that did not land)."""
    import errno
    import os
    import types

    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    from ouroboros.project_facts import project_workpad_path
    from ouroboros.tools import project_journal as pj

    ctx = types.SimpleNamespace(project_id="racer", task_id="t-9", drive_root=tmp_path)
    assert pj._workpad_write(ctx, "## old plan\n- wheels\n").startswith("OK:")

    real_write_bytes = pathlib.Path.write_bytes

    def torn_write(self, data):
        real_write_bytes(self, data[:5])  # the first bytes land, then the disk fills
        raise OSError(errno.ENOSPC, "No space left on device")

    def failed_replace(src, dst):
        raise OSError(errno.EIO, "I/O error")

    with monkeypatch.context() as patched:
        if failure == "torn_temp_write":
            patched.setattr(pathlib.Path, "write_bytes", torn_write)
        else:
            patched.setattr(os, "replace", failed_replace)
        failed = pj._workpad_write(ctx, "## new plan\n- engine\n")
    assert failed.startswith("⚠️ TOOL_ERROR: replace_failed") and "keeps its previous bytes" in failed, failed
    assert project_workpad_path("racer").read_bytes() == b"## old plan\n- wheels\n"
    assert pj._workpad_read(ctx).endswith("\n\n## old plan\n- wheels\n")
    beside = ["workpad.md", "workpad.md.lock", "workpad_history.jsonl"]
    assert sorted(p.name for p in project_workpad_path("racer").parent.iterdir()) == beside

    assert pj._workpad_write(ctx, "## new plan\n- engine\n").startswith("OK:")
    assert project_workpad_path("racer").read_bytes() == b"## new plan\n- engine\n"
    assert sorted(p.name for p in project_workpad_path("racer").parent.iterdir()) == beside


def test_stale_tombstone_marker_is_swept_by_the_next_reconcile_tick(tmp_path, monkeypatch):
    """The next tick retries a failed tombstone marker removal, including for older readers."""
    from ouroboros.projects_registry import (
        begin_project_deletion,
        complete_project_deletion,
        create_project,
        list_projects,
        reconcile_projects,
    )

    create_project(tmp_path, _TOMB_ID, name="Sticky Marker")
    _store(tmp_path, _TOMB_ID)
    reconcile_projects(tmp_path)
    marker = tmp_path / "projects" / _TOMB_ID / ".project.json"
    assert marker.is_file()

    real_unlink = pathlib.Path.unlink
    def _failing_unlink(self, *a, **k):
        if self.name == ".project.json":
            raise OSError("transient")
        return real_unlink(self, *a, **k)
    monkeypatch.setattr(pathlib.Path, "unlink", _failing_unlink)
    begin_project_deletion(tmp_path, _TOMB_ID)
    complete_project_deletion(tmp_path, _TOMB_ID)
    assert marker.is_file(), "unlink failed; the stale marker survived deletion"
    monkeypatch.setattr(pathlib.Path, "unlink", real_unlink)

    reconcile_projects(tmp_path)  # the sweep retries the removal
    assert not marker.exists()
    try:
        marker.symlink_to(tmp_path / "gone")  # a dangling link a restore left is still a marker to retire
    except OSError:  # this user cannot make links on this platform
        pass
    else:
        reconcile_projects(tmp_path)
        assert not marker.is_symlink()
    (tmp_path / "state" / "projects.json").unlink()
    assert reconcile_projects(tmp_path) == 0
    assert list_projects(tmp_path) == []
