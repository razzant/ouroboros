"""Folder lanes + registry + chat-id policy (v6.32.0; a lane is a shared folder only since #4538)."""

from __future__ import annotations
import pathlib
import subprocess

import pytest

from ouroboros.contracts.chat_id_policy import (
    PROJECT_CHAT_ID_MIN,
    WEB_UI_CHAT_ID,
    is_a2a_chat_id,
    is_project_chat_id,
    project_chat_id,
)
from ouroboros.project_lease import (
    folders_to_refresh,
    candidate_is_leasable,
    folder_projects,
    lane_folder,
    lane_holders,
    lane_wait,
    wait_folders,
)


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


def _in(project, tid, folder="", *, role="", root="", **fields):
    """A queue row of ``project`` working in the recorded external ``folder``. A subagent here writes, in ``folder``
    or in its own copy, as the acting constraint its admission gave it says; a reader is built apart (its tools
    resolve read-only, ``project_lease._reads_only``)."""
    task = {**_task(project, role=role, tid=tid), "root_task_id": root or tid}
    if role == "subagent":
        task["task_constraint"] = _acting(folder)
    task.update(fields)
    if folder:
        task.update(workspace_root=folder, workspace_mode="external")
    return task


def _acting(folder=""):
    """The constraint admission gives a writing child: in place in ``folder``, else in its own copy."""
    return ({"mode": "acting_subagent", "surface": "external_workspace", "write_root": folder} if folder
            else {"mode": "acting_subagent", "surface": "self_worktree"})


def test_a_running_top_level_row_holds_its_folders_lane_whatever_its_room_or_scope():
    """Owner 08.12.2026 (#4538): works wait for each other only over a shared folder, so the Project no longer
    matters. The production RUNNING meta shape and a bare task dict both hold; a Project's work with no folder and a
    room's conversation turn hold none. A helper holds the folder it writes in place for its tree, whatever became of
    its root: it may still start a delegated writer there (#6932)."""
    shared, other = "/work/shared", "/work/other"
    running = [
        _meta(_in("alpha", "a1", shared)),  # production shape
        _in("", "plain", other),  # a bare dict, unscoped: its folder is its lane all the same
        _meta(_in("beta", "b1")),  # a Project's work with no folder: no lane
        _meta(_in("alpha", "kid", shared, role="subagent", root="z1")),  # its root is gone from the queue
        {"task": _in("alpha", "next", other, role="subagent", root="z1"), "lane": "project"},  # its launch only claimed
        {**_meta(_in("delta", "turn", "/work/turn")), "lane": "conversation"},  # answers beside the room's work
        "garbage",
        None,
    ]
    assert lane_holders(running, []) == {
        ("folder", shared): {"a1", "z1"}, ("folder", shared, "acting"): {"a1", "z1"},
        ("folder", other): {"plain", "z1"}, ("folder", other, "acting"): {"plain", "z1"}}


def test_the_production_running_shape_keeps_a_second_writer_out_of_its_folder():
    """Regression for the inert-lease bug: RUNNING.values() are meta dicts."""
    holders = lane_holders({"t1": _meta(_in("racer", "t1", "/work/racer"))}.values(), [])
    assert holders[("folder", "/work/racer")] == {"t1"}
    assert candidate_is_leasable(_in("racer", "t2", "/work/racer"), holders) is False


def test_works_wait_for_each_other_only_over_a_shared_folder():
    """#4538 both ways at the lane's own seam: two folderless roots of one Project both start; a second root in one
    recorded folder waits and its wait names the first; another folder runs beside it. The holder's own helpers
    never deadlock its swarm; another tree's queued helper waits for the folder its tree works in, its own recorded
    one or, in a copy, the one its admission inherited (Neon's catch: the Project's lane used to hide it)."""
    shared = "/work/shared"
    folderless = lane_holders([_meta(_in("alpha", "a1"))], [])
    assert folderless == {} and candidate_is_leasable(_in("alpha", "a2"), folderless), "no shared folder: both start"
    writer, second = _in("alpha", "w1", shared), _in("alpha", "w2", shared)
    holders = lane_holders([_meta(writer)], [second])
    assert not candidate_is_leasable(second, holders), "one recorded folder: the second waits"
    assert lane_wait(second, holders, folder_projects([writer, second])) == {
        "lane": "folder", "task_id": "w1", "project_id": "alpha", "folder": shared}
    assert candidate_is_leasable(_in("alpha", "w3", "/work/other"), holders), "another folder runs beside it"

    def copy_kid(tid, root):
        return {**_task("beta", role="subagent", tid=tid), "root_task_id": root, "workspace_root": f"/copies/{tid}",
                "workspace_mode": "self_worktree", "task_constraint": _acting(),
                "metadata": {"resource_intent": {"kind": "explicit_resource", "root": shared}}}

    for own in (_in("alpha", "w1-kid", shared, role="subagent", root="w1"), copy_kid("w1-copy", "w1")):
        assert candidate_is_leasable(own, holders), own["id"]
    for foreign in (_in("beta", "f-kid", shared, role="subagent", root="f1"), copy_kid("f-copy", "f1")):
        assert not candidate_is_leasable(foreign, holders), foreign["id"]
        assert lane_wait(foreign, holders, {}) == {}, "a helper waits with its tree and names nobody"


def test_a_read_only_helper_waits_for_no_folder_and_a_writing_one_waits_for_its_trees():
    """A read-only helper writes nothing, so no folder keeps it waiting, the one it reads included: two trees whose
    helpers read each other's folders both start (no deadlock between their waiting roots), as does a reader in its
    tree's folder that another tree now holds and one on an in-place checkout. A writing helper of another tree, in
    place or in a copy of the held folder, still waits for it; one of the holding tree starts (Neon's catch)."""
    from ouroboros import project_lease

    readonly = {"mode": "local_readonly_subagent", "allow_enable": False, "allow_review": False}

    def kid(tid, tree, folder, mode, constraint, intent=None):
        return {"id": tid, "type": "task", "root_task_id": tree, "parent_task_id": tree, "delegation_role": "subagent",
                "workspace_root": folder, "workspace_mode": mode, "task_constraint": constraint,
                "metadata": {"resource_intent": intent or {"kind": "explicit_resource", "root": folder}}}

    f, g = "/work/project-f", "/work/project-g"
    holders = lane_holders([_meta(_in("pf", "x", f)), _meta(_in("pg", "y", g))], [])
    for reader in (kid("x-reader", "x", g, "read_only", readonly), kid("y-reader", "y", f, "read_only", readonly)):
        assert wait_folders(reader) == () and candidate_is_leasable(reader, holders), reader["id"]
    inherits = kid("x-inherits", "x", f, "external", readonly)  # x's root slept cold and z took its folder
    assert candidate_is_leasable(inherits, lane_holders([_meta(_in("pz", "z", f))], [])), "it reads beside z"
    body = kid("x-body", "x", "", "", readonly, {"kind": "system_repo"})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(project_lease, "_SERVING_BODY", ["/srv/body"])
        assert candidate_is_leasable(body, lane_holders([_meta({**_in("", "b1"), "metadata": {
            "resource_intent": {"kind": "system_repo"}}})], [])), "an in-place reader waits for no checkout"
    writer = {"mode": "acting_subagent", "surface": "external_workspace", "write_root": g}
    copier = {"mode": "acting_subagent", "surface": "self_worktree"}
    for foreign in (kid("x-writes-g", "x", g, "external_workspace", writer),
                    kid("x-copies-g", "x", "/copies/x-copy", "self_worktree", copier, {"kind": "explicit_resource",
                                                                                       "root": g})):
        assert wait_folders(foreign) == (g,) and not candidate_is_leasable(foreign, holders), foreign["id"]
        assert lane_wait(foreign, holders, {}) == {}, "a helper waits with its tree and names nobody"
    assert candidate_is_leasable(kid("y-writes-g", "y", g, "external_workspace", writer), holders), "its own tree's"


def test_a_read_only_helper_neither_keeps_nor_takes_back_its_sleeping_roots_folder():
    """Astra r2 #4: a read-only helper holds and needs no lane, so, running or queued, it neither keeps nor takes back
    its sleeping root's folder. Two cold roots in F while B's helper writes F in place: A's reader starts, and A's
    returning root waits for B before and after it does. A writing helper still keeps its root's lane as before."""
    shared, sleep = "/work/shared", {"reason": "sleep", "sleep": {"any_mail": True}}
    lane = ("folder", shared)
    acting = lane + ("acting",)
    a, b = _in("pa", "a", shared, _budget_pause=sleep), _in("pb", "b", shared, _budget_pause=sleep)
    back = {**{k: v for k, v in a.items() if k != "_budget_pause"}, "_budget_pause_resume": {"pause": sleep}}
    writer = _in("pb", "b-writer", shared, role="subagent", root="b")
    reader = _in("pa", "a-reader", shared, role="subagent", root="a", task_constraint={
        "mode": "local_readonly_subagent", "allow_enable": False, "allow_review": False})
    before = lane_holders([_meta(writer)], [back, b, reader])
    assert before == {lane: {"b"}, acting: {"b"}} and not candidate_is_leasable(back, before), "B keeps F: A's root waits"
    assert candidate_is_leasable(reader, before), "the reader waits for no folder"
    after = lane_holders([_meta(writer), _meta(reader)], [back, b])
    assert after == {lane: {"b"}, acting: {"b"}} and not candidate_is_leasable(back, after), "A's running reader keeps A nothing"
    assert lane_holders([_meta(reader)], [a]) == {}, "a reader alone keeps its sleeping root nothing"
    assert lane_holders([], [a, reader]) == {}, "nor does a queued one take it back"
    third, a_writer = _in("pc", "c", shared), _in("pa", "a-writer", shared, role="subagent", root="a")
    kept = lane_holders([_meta(a_writer)], [a, third])
    assert kept == {lane: {"a"}, acting: {"a"}} and not candidate_is_leasable(third, kept), "a live writer keeps the lane"
    assert lane_holders([], [a, a_writer]) == {lane: {"a"}}, "and a queued one takes it back once it is free"


def test_a_child_reads_only_as_its_tools_resolve_by_its_frozen_profile_or_a_missing_constraint():
    """Astra r2 #6: the lane's read-only test is the one execution binds (``tool_access_roots.task_tool_profile``): a
    restored delegated row with no valid constraint, read-only to its tools and to the profile the queue freezes,
    starts beside a foreign holder of its input folder whether or not its profile was frozen yet, and a row bound
    read-only reads only whatever its constraint asks. An admitted acting child of another tree still waits."""
    from ouroboros.tool_access_roots import freeze_tool_profile, task_tool_profile

    shared = "/work/selected"
    holders = lane_holders([_meta(_in("pz", "holder", shared))], [])
    restored = {"id": "child", "type": "task", "root_task_id": "other", "parent_task_id": "other",
                "delegation_role": "subagent", "workspace_root": shared, "workspace_mode": "read_only",
                "metadata": {"resource_intent": {"kind": "explicit_resource", "root": shared}}}
    assert candidate_is_leasable(restored, holders), "it reads its input folder beside the holder"
    frozen = dict(restored)
    assert freeze_tool_profile(frozen) == "local_readonly_subagent", "as the restore's admission binds it"
    assert candidate_is_leasable(frozen, holders)
    assert task_tool_profile(restored) == "local_readonly_subagent" and "tool_profile" not in restored, "read only"
    copier = {**restored, "workspace_root": "/copies/child", "workspace_mode": "self_worktree",
              "task_constraint": _acting()}
    assert not candidate_is_leasable(copier, holders), "an admitted acting child waits"
    assert freeze_tool_profile(dict(copier)) == "acting_subagent" and wait_folders(copier) == (shared,)
    assert candidate_is_leasable({**copier, "tool_profile": "local_readonly_subagent"}, holders), "bound read-only"


def test_a_writing_child_in_place_waits_for_its_folder_and_its_trees_each_held_by_another_tree():
    """Astra r2 #7: a writing helper waits for every shared folder it writes, each by the same rule (a tree already
    holding it waits only for those acting in it): a child writing a subfolder in place still waits for a foreign
    holder of its tree's folder, and one writing a foreign holder's folder in place waits for it; free folders, or
    folders its own tree holds, admit it. A copy-only or read-only helper keeps its wait."""
    tree, sub, other = "/work/tree", "/work/tree/sub", "/work/other"

    def child(tid, write_root, mode="external_workspace", constraint=None):
        return {"id": tid, "type": "task", "root_task_id": "t", "parent_task_id": "t", "delegation_role": "subagent",
                "workspace_root": write_root, "workspace_mode": mode,
                "task_constraint": _acting(write_root) if constraint is None else constraint,
                "metadata": {"resource_intent": {"kind": "explicit_resource", "root": tree}}}

    in_sub, in_other = child("in-sub", sub), child("in-other", other)
    copy_only = child("copy", "/copies/copy", "self_worktree", _acting())
    reader = child("reader", sub, "external", {"mode": "local_readonly_subagent"})
    foreign_tree = lane_holders([_meta(_in("pf", "f", tree))], [])
    assert not candidate_is_leasable(in_sub, foreign_tree), "its tree's folder is held by another tree"
    assert not candidate_is_leasable(copy_only, foreign_tree) and candidate_is_leasable(reader, foreign_tree)
    foreign_other = lane_holders([_meta(_in("pf", "f", other))], [])
    assert not candidate_is_leasable(in_other, foreign_other), "the folder it writes in place is held"
    assert candidate_is_leasable(copy_only, foreign_other) and candidate_is_leasable(in_sub, foreign_other)
    own = lane_holders([_meta(_in("pt", "t", tree))], [])
    for row in (in_sub, in_other, copy_only, reader):
        assert candidate_is_leasable(row, own) and candidate_is_leasable(row, {}), row["id"]
    beside = {("folder", tree): {"t", "f"}}  # its tree already holds the folder beside another, cold, holder
    assert candidate_is_leasable(in_sub, beside), "holding it, it waits only for those acting in it"
    assert not candidate_is_leasable(in_sub, {**beside, ("folder", tree, "acting"): {"f"}})
    assert wait_folders(in_sub) == (sub, tree) and wait_folders(in_other) == (other, tree)
    assert wait_folders(copy_only) == (tree,) and wait_folders(reader) == ()


def test_a_grandchild_writing_its_trees_folder_in_place_from_a_childs_copy_waits_for_its_foreign_holder(
        tmp_path, monkeypatch):
    """Astra r2 #7 through the real scheduling tool and the supervisor's admission: an acting child in its private
    copy P schedules a grandchild that writes the tree's folder F in place. The admitted row's intent root is P and its
    write root F, so it waits for F first: a foreign holder of F keeps it queued; F free or its own tree's admits it."""
    from ouroboros import config
    from ouroboros.contracts.task_constraint import TaskConstraint
    from ouroboros.projects_registry import create_project
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.control import _schedule_task
    from ouroboros.tools.registry import ToolContext
    from supervisor import events
    from tests._shared import configure_test_subagent
    from tests._helper_owner_words_shared import _supervisor
    from tests.test_subagent_role_texts import _env

    repo, drive, _state = _env(tmp_path)
    folder, private = tmp_path / "shared", tmp_path / "copy"
    folder.mkdir()
    private.mkdir()
    create_project(drive, "room", working_dir=str(folder))
    chosen = configure_test_subagent(monkeypatch)
    monkeypatch.setattr(config, "get_allow_mutative_subagents", lambda *_a, **_k: True)
    monkeypatch.setenv("OUROBOROS_MAX_SUBAGENT_DEPTH", "5")
    write_task_result(drive, "parent", "running", root_task_id="tree", parent_task_id="tree",
                      delegation_role="subagent", project_id="room")
    parent = ToolContext(repo_dir=repo, drive_root=drive, task_id="parent", task_depth=1, current_chat_id=7,
                         project_id="room", workspace_root=private, workspace_mode="self_worktree",
                         task_constraint=TaskConstraint(mode="acting_subagent", surface="self_worktree",
                                                        write_root=str(private)),
                         task_metadata={"root_task_id": "tree", "parent_task_id": "tree",
                                        "delegation_role": "subagent", "project_id": "room"})
    answer = _schedule_task(parent, subagent_id=chosen, objective="Update the Project files",
                            expected_output="An updated file", memory_mode="empty",
                            write_surface="external_workspace", write_root=str(folder))
    assert len(parent.pending_events) == 1, answer
    host = _supervisor(drive)
    host.REPO_DIR = repo
    events._handle_schedule_task(parent.pending_events[0], host)
    assert len(host.PENDING) == 1, (answer, host.sent)
    grandchild = host.PENDING[0]
    assert grandchild["workspace_root"] == grandchild["task_constraint"]["write_root"] == str(folder)
    assert grandchild["metadata"]["resource_intent"]["root"] == str(private)
    root = {"id": "tree", "root_task_id": "tree", "project_id": "room", "workspace_root": str(folder),
            "workspace_mode": "external"}
    asleep = {**root, "_budget_pause": {"reason": "sleep", "sleep": {"any_mail": True}}}
    writer = {"id": "writer", "project_id": "room", "workspace_root": str(folder), "workspace_mode": "external"}
    assert not candidate_is_leasable(grandchild, lane_holders([writer], [asleep, grandchild])), "F's holder keeps it"
    assert candidate_is_leasable(grandchild, lane_holders([root], [grandchild])), "its own tree holds F"
    assert candidate_is_leasable(grandchild, lane_holders([], [grandchild])), "F free"
    assert wait_folders(grandchild) == (str(folder), str(private))


@pytest.mark.parametrize("mode", ["external", "read_only", "self_worktree", "External"])
def test_a_top_level_rows_lane_is_the_root_its_tools_bind_whatever_the_mode_string(mode):
    """The lane folder is read from the row only (#4538), and it is the root a top-level row's tools bind to:
    ``ToolContext.is_workspace_mode`` binds any non-empty mode beside a root, and ``/api/tasks`` takes a free mode
    string, so two such roots in one folder still take turns. No mode, no folder; a writing subagent's own copy or
    focus is its own, its in-place folder is the shared one (its tree's folder is the one it also waits for), and a
    child with no valid constraint reads only, as its tools resolve it."""
    row = {**_in("p", "r1"), "workspace_root": "/work/shared", "workspace_mode": mode}
    assert lane_folder(row) == "/work/shared"
    holders = lane_holders([_meta(row)], [])
    assert not candidate_is_leasable({**row, "id": "r2", "root_task_id": "r2"}, holders), "a second root waits"
    assert lane_folder({**row, "workspace_mode": ""}) == ""
    helper = {**row, "id": "k1", "root_task_id": "other", "delegation_role": "subagent"}
    assert wait_folders({**helper, "task_constraint": _acting("/work/shared")}) == (
        ("/work/shared",) if mode == "external" else ())
    assert wait_folders(helper) == (), "no valid constraint: it reads only"


def test_explicit_system_repo_roots_wait_for_the_checkout_only_where_body_work_edits_it_in_place(tmp_path, monkeypatch):
    """On an install with no Git body (an image without it) two roots admitted with an explicit ``system_repo``
    intent write one serving checkout, so the second waits and names the first; on a Git install each authors a
    task-owned candidate and both start. The fact is read once per process; an unknown probe is not in place."""
    from ouroboros import body_candidate, project_lease

    def body_root(tid, role="", root=""):  # a helper here writes a copy of the checkout
        return {**_task("", role=role, tid=tid), "root_task_id": root or tid,
                "metadata": {"resource_intent": {"kind": "system_repo"}},
                **({"task_constraint": _acting()} if role == "subagent" else {})}

    first, second = body_root("b1"), body_root("b2")
    git_body, wheel_body = tmp_path / "git-body", tmp_path / "wheel-body"
    git_body.mkdir()
    wheel_body.mkdir()
    subprocess.run(["git", "init", "-q", str(git_body)], check=True)
    assert project_lease.note_serving_body(git_body) == ""
    holders = lane_holders([_meta(first)], [second])
    assert holders == {} and candidate_is_leasable(second, holders), "a Git install: both start"

    monkeypatch.setattr(project_lease, "_SERVING_BODY", [None])
    in_place = project_lease.note_serving_body(wheel_body)
    assert in_place == str(wheel_body.resolve()) and project_lease.note_serving_body(git_body) == in_place
    holders = lane_holders([_meta(first)], [second])
    assert not candidate_is_leasable(second, holders), "in place: the second waits"
    assert lane_wait(second, holders, folder_projects([first, second])) == {
        "lane": "folder", "task_id": "b1", "project_id": "", "folder": in_place}
    assert lane_folder(_task("", tid="unstated")) == "", "no explicit intent, no lane: a disclosed residual"
    assert candidate_is_leasable(body_root("b1-kid", "subagent", "b1"), holders), "its own tree's helper starts"
    assert not candidate_is_leasable(body_root("b2-kid", "subagent", "b2"), holders), "another tree's helper waits"

    monkeypatch.setattr(project_lease, "_SERVING_BODY", [None])
    monkeypatch.setattr(body_candidate, "_serving_worktree", lambda _repo: (_ for _ in ()).throw(OSError("probe")))
    assert project_lease.note_serving_body(wheel_body) == "" and lane_holders([_meta(first)], [second]) == {}


def test_the_lane_is_its_trees_while_a_sleeping_root_waits_on_live_members():
    """A sleep is its actor's wait: its tree keeps the lane of the folder its live children write in
    (``lane_holders``); another tree's root or child in that folder waits."""
    shared, sleep = "/work/shared", {"reason": "sleep", "sleep": {}}
    lane, acting = ("folder", shared), ("folder", shared, "acting")
    root = _in("alpha", "root", shared, _budget_pause=sleep)
    kid = _in("alpha", "kid", shared, role="subagent", root="root")
    foreign = _in("alpha", "foreign", shared)
    foreign_kid = _in("alpha", "f-kid", shared, role="subagent", root="foreign")
    holders = lane_holders([_meta(kid)], [root, foreign, foreign_kid])
    assert holders == {lane: {"root"}, acting: {"root"}}, "the in-place writer acts in its sleeping root's lane"
    assert candidate_is_leasable(kid, holders), "its own tree's lane admits it"
    assert not candidate_is_leasable(foreign, holders)
    assert not candidate_is_leasable(foreign_kid, holders), "another tree's child waits too"
    woken = {**{k: v for k, v in root.items() if k != "_budget_pause"}, "_budget_pause_resume": {"pause": sleep}}
    assert lane_holders([], [woken, kid]) == {lane: {"root"}}, "woken, not yet started: a queued child keeps it"
    asleep, restarted = {**kid, "_budget_pause": sleep}, {**kid, "_budget_pause_hold": {"reason": "saved_work_hold"}}
    assert lane_holders([], [root, asleep]) == {lane: {"root"}}, "or asleep: it may wake"
    assert lane_holders([], [root, restarted]) == {lane: {"root"}}, "or queued through a restart"
    for held in ({**kid, "_budget_pause": {"reason": "owner"}},  # a Pause, an app stop, saved work it cannot go on from
                 {**asleep, "_budget_pause_hold": {"reason": "saved_sleep_recovery"}},
                 {**kid, "_budget_pause": {**sleep, "refusal": {"reason": "pause_source_missing"}}}):
        assert lane_holders([], [root, held]) == {}, f"only a Resume brings this member back there: {held}"
    assert lane_holders([], [root, foreign]) == {}, "nothing of its tree alive: the sleep alone keeps nothing"
    assert candidate_is_leasable(foreign, {}) and candidate_is_leasable(foreign_kid, {})
    paused = {**root, "_budget_pause": {"reason": "owner"}}
    assert lane_holders([], [paused, kid]) == {}, "a Pause keeps its rule"
    assert lane_holders([_meta(kid)], [paused]) == holders, "and its helper at work the folder it writes in"
    assert lane_holders([_meta(foreign)], []) == {lane: {"foreign"}, acting: {"foreign"}}
    assert lane_holders([{**_meta(foreign), "lane": "conversation"}], []) == {}
    # A released tree takes its lane back only once it is free, never beside another tree: no two trees wait
    # on each other. Of two sleeping trees whose members are all queued, the first queued keeps it.
    taken = lane_holders([_meta(foreign)], [root, kid])
    assert taken == {lane: {"foreign"}, acting: {"foreign"}} and not candidate_is_leasable(kid, taken)
    other = _in("alpha", "other", shared, _budget_pause=sleep)
    other_kid = _in("alpha", "o-kid", shared, role="subagent", root="other")
    first = lane_holders([], [root, kid, other, other_kid])
    assert first == {lane: {"root"}} and candidate_is_leasable(kid, first)
    assert not candidate_is_leasable(other_kid, first)


def test_a_delegated_writer_holds_its_folder_and_acts_there_for_its_tree(monkeypatch):
    """#6932: an open engine run that writes a folder itself counts there as its tree's running writer does, whether or
    not the queue still lists its author (``read_writers`` keeps the reading ``lane_holders`` counts)."""
    from ouroboros import project_lease

    shared = "/work/shared"
    lane = ("folder", shared)

    def writing(*trees):
        monkeypatch.setitem(project_lease._WRITERS, "", {"stamp": None, "error": None, "rows": [
            {"root_task_id": tree, "workspace_root": shared, "workspace_mode": "external"} for tree in trees]})

    writing("a")
    holders = lane_holders([], [])
    assert holders == {lane: {"a"}, lane + ("acting",): {"a"}, lane + ("moved",): {"a"}}
    assert candidate_is_leasable(_in("p", "a", shared), holders), "its author comes back to it"
    assert candidate_is_leasable(_in("p", "a-kid", shared, role="subagent", root="a"), holders)
    assert not candidate_is_leasable(_in("p", "b", shared), holders)
    # A tree that only keeps the folder, asleep beside a helper working in a copy, comes back to it once nobody writes.
    back = _in("p", "b", shared, _budget_pause_resume={"pause": {"reason": "sleep"}})
    copier = _meta(_in("p", "b-kid", role="subagent", root="b"))
    assert not candidate_is_leasable(back, lane_holders([copier], [back]))
    writing("a", "b")  # two trees that already write there: neither adds a writer, nor does a third
    assert not any(candidate_is_leasable(_in("p", tree, shared), lane_holders([], [])) for tree in "abc")
    writing()
    assert candidate_is_leasable(back, lane_holders([copier], [back]))


def test_a_chat_turn_taken_to_the_background_keeps_its_rooms_folder_from_the_next_work():
    """In its chat a turn answers beside the room's work. Taken to the background it goes on writing in the same folder,
    which only its admission names, and the next background work waits for it. It waits for none itself and stops
    nobody already at work there, their helpers included: one of them may be waiting for its end, or it for theirs. So
    asleep, warm or cold, it holds nothing; its helper at work does. A room with no folder has nothing to keep."""
    shared = "/work/shared"
    turn = {**_task("p", tid="t1"), "root_task_id": "t1", "_is_direct_chat": True,
            "_project_admission": {"project_id": "p", "project": {"id": "p", "working_dir": shared}}}
    moved, work = {**turn, "detached_at": 1.0}, _in("p", "r1", shared)
    assert lane_holders([{**_meta(turn), "lane": "conversation"}], [work]) == {}
    holders = lane_holders([_meta(moved)], [work])
    assert not candidate_is_leasable(work, holders)
    assert lane_wait(work, holders, folder_projects([_meta(moved), work])) == {
        "lane": "folder", "task_id": "t1", "project_id": "p", "folder": shared}, "the person sees whom it waits for"
    assert wait_folders(moved) == () and candidate_is_leasable(moved, lane_holders([_meta(work)], [moved]))
    copier = _in("p", "k2", role="subagent", root="r1", metadata={"resource_intent": {"kind": "explicit_resource", "root": shared}})
    assert candidate_is_leasable(copier, lane_holders([_meta(work), _meta(moved)], [copier])), "a helper of the work already there"
    warm = {**_meta(moved), "owner_wait": {"state": "waiting"}}
    assert candidate_is_leasable(work, lane_holders([warm], [work])), "it may be waiting for this very work"
    asleep = {**moved, "_budget_pause": {"reason": "sleep"}}
    helper = _in("p", "k1", shared, role="subagent", root="t1")
    assert candidate_is_leasable(work, lane_holders([], [asleep, {**helper, "_budget_pause": {"reason": "sleep"}}, work]))
    assert not candidate_is_leasable(work, lane_holders([_meta(helper)], [asleep, work]))
    folderless = {**moved, "_project_admission": {"project_id": "p", "project": {"id": "p", "working_dir": ""}}}
    folderless["_conversation_prepare"] = {"project": turn["_project_admission"]}
    assert lane_holders([_meta(folderless)], [work]) == {}, "No folder supersedes the opening folder"


def test_two_chat_turns_taken_to_the_background_write_in_their_room_one_after_the_other():
    """Two long requests in one Project's chat, both taken to the background: the second goes on when the first is no
    longer at work in the room's folder, and its helper neither, and its card says whom it waits for. A first turn that
    sleeps or waits, for my human or for this very turn, keeps nobody out, so neither waits for the other without end."""
    shared = "/work/shared"

    def turn(tid, folder=shared):
        return {**_task("p", tid=tid), "root_task_id": tid, "_is_direct_chat": True, "detached_at": 1.0,
                "_project_admission": {"project_id": "p", "project": {"id": "p", "working_dir": folder}}}

    first, second = turn("t1"), turn("t2")

    def behind(running, *pending, who=second):
        holders = lane_holders(running, [*pending, who])
        wait = lane_wait(who, holders, folder_projects([*running, *pending, who]))
        assert candidate_is_leasable(who, holders) is not bool(wait)
        return wait and (wait["task_id"], wait["project_id"], wait["folder"])

    waiting, asleep = {"owner_wait": {"state": "waiting"}}, {**first, "_budget_pause": {"reason": "sleep"}}
    helper = _in("p", "k1", shared, role="subagent", root="t1")
    assert behind([_meta(first)]) == behind([{"task": first}]) == ("t1", "p", shared), "at work, or chosen a moment ago"
    assert behind([_meta(helper)], asleep) == behind([_meta(helper), {**_meta(first), **waiting}]) == ("t1", "p", shared)
    assert not behind([{**_meta(first), **waiting}]) and not behind([], asleep)
    assert not behind([{**_meta(helper), **waiting}], asleep), "its helper may be waiting for this turn too"
    assert behind([_meta(second)], who=first) == ("t2", "p", shared), "the first, back from its sleep"
    assert not behind([_meta(_in("p", "r1", shared))]), "a work that was there beside it in the chat"
    assert not behind([_meta(first)], who=turn("t3", "/work/other")) and not behind([_meta(first)], who=turn("t4", ""))
    assert [folders for _row, folders in folders_to_refresh(
        [_meta(first)], [{**second, "_folder_file_ids": {shared: (1, 2)}}])] == [(shared,), (shared,)]


def test_one_recorded_folder_is_one_lane_whichever_room_starts_work_in_it():
    """Owner 15.11.2026: independent pooled work in one external folder waits its turn across rooms, and since
    #4538 whatever its scope."""
    shared = "/work/shared"
    writer = _in("p", "p1", shared)
    newcomer, elsewhere = _in("q", "q1", shared), _in("q", "q2", "/work/other")
    running = [_meta(writer)]
    holders = lane_holders(running, [newcomer, elsewhere])
    assert holders == {("folder", shared): {"p1"}, ("folder", shared, "acting"): {"p1"}}
    assert not candidate_is_leasable(newcomer, holders), "another room's work in the folder waits"
    assert candidate_is_leasable(elsewhere, holders), "another folder runs beside it"
    assert not candidate_is_leasable(_in("", "plain", shared), holders), "unscoped work in the folder waits too"
    assert not candidate_is_leasable(_in("q", "kid", shared, role="subagent", root="q9"), holders), "so does a helper"
    assert lane_holders([{**_meta(_in("p", "turn", shared)), "lane": "conversation"}], []) == {}, "a turn holds none"
    # The chooser's next pick sees the first one at once: a selected row joins what holds lanes.
    picked = [{"task": newcomer}]
    assert not candidate_is_leasable(_in("r", "r1", shared), lane_holders(picked, [])), "the first selected row holds"
    # A pending move counts the folder its readmission selects, never the one it still records.
    moving = _in("r", "r2", "/work/old", _placement_folder=shared)
    assert not candidate_is_leasable(moving, holders)
    assert candidate_is_leasable({**moving, "_placement_folder": ""}, holders)
    # The wait names the holder and its room; a free folder names nobody. Nothing is written on the row.
    before = dict(newcomer)
    assert lane_wait(newcomer, holders, folder_projects(running + [newcomer])) == {
        "lane": "folder", "task_id": "p1", "project_id": "p", "folder": shared}
    assert folder_projects([writer, {**writer, "project_id": "later"}])[("p1", shared)] == "p", "the first row wins"
    assert lane_wait(newcomer, lane_holders([], [newcomer]), folder_projects([newcomer])) == {} and newcomer == before


def test_a_queued_root_names_the_tree_keeping_its_folder_and_nothing_else_ever():
    """Owner 21.11.2026 («5A»), for folders only since #4538: a waiting root says behind which work it stands now,
    whatever its own scope, and a sibling of the same Project with no shared folder waits for nothing. Never a
    helper, the row's own tree or a conversation turn (``project_lease.lane_wait``, pure: it changes no row)."""
    shared = "/work/shared"
    writer, sibling = _in("p", "p1", shared), _in("p", "p2", shared)
    running = [_meta(writer)]
    holders = lane_holders(running, [sibling])
    assert not candidate_is_leasable(sibling, holders)
    rows = running + [sibling]
    behind_p1 = {"lane": "folder", "task_id": "p1", "project_id": "p", "folder": shared}
    assert lane_wait(sibling, holders, folder_projects(rows)) == behind_p1
    assert lane_wait(_in("", "u1", shared), holders, folder_projects(rows)) == behind_p1, "whatever the row's scope"
    assert lane_wait(sibling, holders, {}) == {**behind_p1, "project_id": ""}, "a holder whose room is unknown"
    assert lane_wait(_in("p", "p3"), holders, folder_projects(rows)) == {}, "no shared folder: nothing to wait for"
    assert candidate_is_leasable(_in("p", "p3"), holders)
    assert lane_wait(_in("p", "p4", shared), {("folder", shared): {"zz", "aa"}}, {})["task_id"] == "aa", \
        "the first in sorted order"
    assert lane_wait(sibling, lane_holders([], [sibling]), folder_projects([sibling])) == {}, "the holder left: nobody"
    for row in (_in("p", "kid", shared, role="subagent", root="q9"), _in("p", "p1-retry", shared, root="p1")):
        assert lane_wait(row, holders, folder_projects(rows)) == {}, row["id"]
    turn = [{**_meta(writer), "lane": "conversation"}]
    assert lane_wait(sibling, lane_holders(turn, [sibling]), folder_projects(turn + [sibling])) == {}, \
        "a conversation turn holds none"
    assert "_lane_wait" not in sibling and "lane_wait" not in sibling


def test_earlier_holders_of_one_folder_never_lock_each_other_and_a_newcomer_waits_for_all():
    """Two trees that already held one folder (cold: asleep beside a live helper) take turns; a new one waits."""
    shared, sleep = "/work/shared", {"reason": "sleep", "sleep": {}}

    def woken(row):
        return {**{k: v for k, v in row.items() if k != "_budget_pause"}, "_budget_pause_resume": {"pause": sleep}}

    first, second = _in("p", "t1", shared, _budget_pause=sleep), _in("q", "t2", shared, _budget_pause=sleep)
    helpers = [_meta(_in("p", "t1-kid", role="subagent", root="t1")), _meta(_in("q", "t2-kid", role="subagent", root="t2"))]
    newcomer = _in("r", "t3", shared)
    holders = lane_holders(helpers, [first, second, newcomer])
    assert holders[("folder", shared)] == {"t1", "t2"} and ("folder", shared, "acting") not in holders
    assert not candidate_is_leasable(newcomer, holders), "a newcomer waits for every holder"
    back = woken(first)
    holders = lane_holders(helpers, [back, second, newcomer])
    assert candidate_is_leasable(back, holders), "a returning holder never waits for one only cold"
    acting = helpers + [_meta(back)]
    holders = lane_holders(acting, [woken(second), newcomer])
    assert not candidate_is_leasable(woken(second), holders), "the other holder's return waits while the first acts"
    assert not candidate_is_leasable(newcomer, holders)
    writer = _in("p", "t1-kid", shared, role="subagent", root="t1")
    holders = lane_holders([_meta(writer), helpers[1]], [first, woken(second)])
    assert not candidate_is_leasable(woken(second), holders), "a cold hold never outranks a live in-place writer"


def test_a_tree_with_only_queued_members_takes_its_folder_back_only_once_it_is_free(monkeypatch):
    """A sleeping root whose members are only queued keeps no lane while another tree holds its folder, and takes it
    back once the folder is free, the first queued tree first, so no two trees wait on each other. Accepted cold
    custody keeps the lane it held, as before."""
    from ouroboros import sleep_custody

    shared, sleep = "/work/shared", {"reason": "sleep", "sleep": {}}
    lane = ("folder", shared)
    asleep = _in("p", "t1", shared, _budget_pause=sleep)
    its_kid = _in("p", "t1-kid", shared, role="subagent", root="t1")
    writer, newcomer = _meta(_in("r", "x1", shared)), _in("r", "n1", shared)
    held = lane_holders([writer], [asleep, its_kid, newcomer])
    assert held == {lane: {"x1"}, lane + ("acting",): {"x1"}}, "another tree holds its folder: it keeps none"
    assert not candidate_is_leasable(its_kid, held) and not candidate_is_leasable(newcomer, held)
    free = lane_holders([], [asleep, its_kid, newcomer])
    assert free == {lane: {"t1"}}, "with its folder free it takes it back"
    assert not candidate_is_leasable(newcomer, free) and candidate_is_leasable(its_kid, free)
    real = sleep_custody.carrier_receipt
    monkeypatch.setattr(sleep_custody, "carrier_receipt", lambda task: {"retains_project_lane": True}
                        if task.get("id") == "t1" else real(task))
    kept = lane_holders([writer], [asleep, newcomer])
    assert kept[lane] == {"x1", "t1"}, "accepted custody keeps what it held"


def _volume(monkeypatch, root, insensitive):
    """Spellings of one unmade folder in ``root`` (as written there, in lower case, in upper case) on a simulated
    volume (``project_lease.folder_spellings`` reads ``workspace_admission.kept_path``): a case-insensitive one keeps
    the first spelling for all three; on a case-sensitive one each spelling is a folder of its own."""
    from ouroboros import workspace_admission

    kept = root / "Shared"
    monkeypatch.setattr(workspace_admission, "kept_path", lambda path: kept
                        if insensitive and str(path).casefold() == str(kept).casefold() else path)
    return str(kept), str(root / "shared"), str(root / "SHARED")


def _spelled(row):
    """``row`` as the chooser keeps it after its off-Q read (``dispatch_choice._screen``, then ``_decide``)."""
    from ouroboros.project_lease import keep_spellings, read_spellings

    keep_spellings(row, read_spellings(row))
    return row


@pytest.mark.parametrize("insensitive", [True, False], ids=["case-insensitive", "case-sensitive"])
def test_one_folder_in_two_spellings_is_one_lane_where_its_volume_reads_them_as_one(tmp_path, monkeypatch,
                                                                                    insensitive):
    """#5153: two roots and another tree's writing helper record one folder in two spellings. On a case-insensitive
    volume the folder is one, so the second waits for the first whichever spelling either records, and its wait names
    the holder's room and its own string; on a case-sensitive one they are two folders and run side by side. A row
    compares its folder as its volume spells it only once it was read (``read_spellings``, off Q): unread, it compares
    its string as before, so no blanket case fold ever glues two names."""
    upper, lower, shout = _volume(monkeypatch, tmp_path, insensitive)
    for held, other in ((upper, lower), (lower, upper)):
        writer = _spelled(_in("p", "p1", held))
        second, helper = _spelled(_in("q", "q1", other)), _spelled(_in("q", "k1", other, role="subagent", root="q9"))
        holders = lane_holders([_meta(writer)], [second, helper])
        assert candidate_is_leasable(second, holders) is not insensitive, (held, other)
        assert candidate_is_leasable(helper, holders) is not insensitive, "so does another tree's writing helper"
        assert lane_wait(second, holders, folder_projects([writer, second])) == ({
            "lane": "folder", "task_id": "p1", "project_id": "p", "folder": other} if insensitive else {})
        assert (second["workspace_root"], lane_folder(second)) == (other, other), "it keeps the string it binds"
    holders = lane_holders([_meta(_spelled(_in("p", "p1", lower)))], [])
    assert not candidate_is_leasable(_in("r", "r1", lower), holders), "unread, the holder's own string waits"
    assert candidate_is_leasable(_in("r", "r2", upper), holders) is not insensitive, "as the volume spells it"
    assert candidate_is_leasable(_in("r", "r3", shout), holders), "an unread spelling is no evidence"


def test_a_queued_tree_never_takes_back_its_folder_while_another_tree_holds_it_in_another_spelling(tmp_path,
                                                                                                   monkeypatch):
    """#5153 for a sleeping tree whose members are only queued (``lane_holders``): another tree running in its folder
    under another spelling holds it, so the sleeper keeps none and its helper waits; with the folder free, the tree
    takes it back, under both names."""
    (upper, lower, _shout), sleep = _volume(monkeypatch, tmp_path, True), {"reason": "sleep", "sleep": {}}
    asleep = _spelled(_in("p", "t1", lower, _budget_pause=sleep))
    its_kid = _spelled(_in("p", "t1-kid", lower, role="subagent", root="t1"))
    held = lane_holders([_meta(_spelled(_in("r", "x1", upper)))], [asleep, its_kid])
    assert held == {("folder", upper): {"x1"}, ("folder", upper, "acting"): {"x1"}}, "the folder is x1's"
    assert not candidate_is_leasable(its_kid, held)
    free = lane_holders([], [asleep, its_kid])
    assert free == {("folder", lower): {"t1"}, ("spelling", upper): {"t1"}}
    assert candidate_is_leasable(its_kid, free) and not candidate_is_leasable(_spelled(_in("r", "x2", upper)), free)


def test_a_rows_spelling_is_its_last_reading_and_never_names_another_folder(tmp_path, monkeypatch):
    """A row keeps only what its last off-Q read found (``keep_spellings``): a folder its volume spells as written
    leaves nothing on the row, a restore reads every kept row again (``spell_folders``) instead of trusting an
    earlier process's reading, and a row whose folder changed (a pending move) is compared by its new string, never by
    the old folder's spelling (``same_folder``)."""
    from ouroboros.project_lease import keep_spellings, same_folder, spell_folders

    (upper, lower, _shout), other = _volume(monkeypatch, tmp_path, True), str(tmp_path / "other")
    row = _spelled(_in("p", "p1", lower))
    assert row["_folder_spellings"] == {lower: upper} and same_folder(row, lower, upper)
    assert not same_folder(row, lower, other) and "_folder_spellings" not in _spelled(_in("p", "p2", upper))
    holders = lane_holders([_meta(_in("q", "q1", upper))], [])
    assert not candidate_is_leasable(row, holders)
    assert candidate_is_leasable({**row, "_placement_folder": other}, holders), "its new folder, by its own string"
    stale = {**_in("p", "p3", other), "_folder_spellings": {other: upper}}  # an earlier process's reading
    assert not candidate_is_leasable(stale, holders)
    spell_folders([stale])
    assert "_folder_spellings" not in stale and candidate_is_leasable(stale, holders), "read again, it is its own"
    keep_spellings(row, {lower: lower})
    assert "_folder_spellings" not in row and candidate_is_leasable(row, holders)


def test_two_spellings_of_one_real_folder_share_a_lane_only_where_this_volume_reads_them_as_one(tmp_path, monkeypatch):
    """Use the test volume's actual lookup. Disable kept spelling to exercise stat-based comparison on it."""
    import os

    from ouroboros import workspace_admission
    from ouroboros.project_lease import spell_folders

    monkeypatch.setattr(workspace_admission, "kept_path", lambda path: path)
    made, swapped = tmp_path / "Shared", tmp_path / "sHARED"
    made.mkdir()
    insensitive = swapped.exists() and os.path.samefile(made, swapped)
    if not insensitive:
        swapped.mkdir()  # a case-sensitive volume: a second folder of that name
    first, second = _in("p", "p1", str(made)), _in("q", "q1", str(swapped))
    spell_folders([first, second])
    holders = lane_holders([_meta(first)], [second])
    assert candidate_is_leasable(second, holders) is not insensitive
    assert lane_wait(second, holders, folder_projects([first, second])) == ({
        "lane": "folder", "task_id": "p1", "project_id": "p", "folder": str(swapped)} if insensitive else {})


def test_a_restored_waiting_tree_and_both_writer_paths_use_current_file_ids(tmp_path, monkeypatch):
    from ouroboros import workspace_admission
    from ouroboros.project_lease import spell_folders

    original, alias, other = map(str, (tmp_path / "Shared", tmp_path / "sHARED", tmp_path / "elsewhere"))
    identities = {original: (2, 10), alias: (2, 10), other: (3, 10)}  # same inode across devices is not enough
    monkeypatch.setattr(workspace_admission, "kept_path", lambda path: path)
    monkeypatch.setattr(workspace_admission, "directory_file_id", lambda path: identities.get(str(path)))
    asleep = _in("p", "p1", original, _budget_pause={"reason": "sleep"})
    own_kid = _in("p", "p-kid", original, role="subagent", root="p1")
    direct = _in("q", "q-kid", alias, role="subagent", root="q1")
    inherited = _in("r", "r-kid", other, role="subagent", root="r1",
                    metadata={"resource_intent": {"kind": "explicit_resource", "root": alias}})
    spell_folders([asleep, own_kid, direct, inherited])
    holders = lane_holders([], [asleep, own_kid])
    assert candidate_is_leasable(own_kid, holders)
    assert not candidate_is_leasable(direct, holders)
    assert not candidate_is_leasable(inherited, holders)
    assert candidate_is_leasable(_in("s", "s1", other, _folder_file_ids={other: identities[other]}), holders)

    del identities[original]  # a restore must not use the old reading to claim a currently different directory
    spell_folders([asleep, own_kid])
    assert candidate_is_leasable(direct, lane_holders([], [asleep, own_kid]))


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
