"""One-writer lanes: a shared working folder's (multi-project, v6.32.0; folders only since #4538).

Pure functions the assignment pass (``supervisor/dispatch_choice``, ``worker_assignment``) reads under the
queue lock: a PENDING task skips this pass while another tree holds the lane of the folder it works in. Works
wait for each other only when they share a working folder, whichever room or scope each belongs to (owner,
08.12.2026): the folder a row records (its Project's, or one chosen for it), or Ouroboros's own checkout where
body work edits it in place. Works with no shared folder run at the same time; one that needs another sees it
among its running works and can wait for it itself. Spending limits are not a lane's concern.

Only top-level rows hold a lane, as their tree's (``lane_holders``): a subagent's tree holds it through its root,
so a swarm never deadlocks against itself, and a queued writing subagent of another tree waits for every shared
folder it writes, the one it writes in place and the one its tree works in (``wait_folders``); a read-only one, as
its tools resolve it, writes nothing, so it waits for none and keeps none for its tree. A conversation-lane turn (an
owner's room turn, a wake, a Presence body) holds none: it answers beside the room's work, so a Resume or Continue
it grants starts at once.

A lane compares the string a row records, as admission normalized it: the ``workspace_root`` its tools bind to
(a pending move's ``_placement_folder`` stands for the one its readmission selects), else, for a row admitted with
an explicit ``system_repo`` intent on an install whose body work edits the serving checkout in place (no Git body:
``body_candidate._serving_worktree``), that checkout as this process read it once, outside the queue lock
(``note_serving_body``; unread or unknown is not in place). No filesystem, registry or history read happens under
the lock, and folders never nest. Task-owned roots (body candidates on a Git install, acting children's copies,
folderless scratch) and read-only focuses hold none. It orders background starts; it promises no protection
against every file race. Work that picks the serving checkout mid-run holds no lane for it (disclosed): an unscoped
root that defaults to the system repository on an in-place install, Cyber Pro's explicit ``in_place`` choice on a
Git install, and a folderless project root writing ``root="system_repo"`` on an in-place install.
"""

from __future__ import annotations

import pathlib
from typing import Any, Dict, Iterable, Set

from ouroboros.task_carrier import LANE_CONVERSATION

_SERVING_BODY: list = [None]  # this process's one reading (``note_serving_body``): the checkout, "" or None (unread)


def note_serving_body(repo_dir: Any) -> str:
    """The folder body work in place shares, read once per process outside the queue lock: the serving checkout
    ``repo_dir``, spelled as admission spells a folder, when Git reads it as no working tree at all (a wheel or
    image install edits it in place), else ``""`` (a Git body: its roots author task-owned candidates). A refused or
    failed probe is unknown, so not in place. The supervisor reads it where it learns its checkout (``workers.init``);
    a worker at its first lane read (``native_task_wait.tree_folder_waits``). Later calls keep the first reading."""
    if _SERVING_BODY[0] is None and repo_dir:
        from ouroboros.body_candidate import _serving_worktree

        try:
            in_place = _serving_worktree(repo_dir) is False
        except Exception:
            in_place = False
        _SERVING_BODY[0] = str(pathlib.Path(repo_dir).expanduser().resolve(strict=False)) if in_place else ""
    return _SERVING_BODY[0] or ""


def serving_body() -> str:
    """This process's reading of the in-place serving checkout (``note_serving_body``), ``""`` when none."""
    return _SERVING_BODY[0] or ""


def _as_task(item: Any) -> Any:
    """Unwrap the supervisor RUNNING meta shape ({"task": {...}, ...}) to the
    task dict; pass a bare task dict through unchanged."""
    if isinstance(item, dict) and isinstance(item.get("task"), dict):
        return item["task"]
    return item


def _task_project_id(task: Any) -> str:
    task = _as_task(task)
    if not isinstance(task, dict):
        return ""
    return str(task.get("project_id") or "").strip()


def _is_lane_occupant(task: Any) -> bool:
    """A top-level row may hold a lane, whatever its room or scope; a subagent never does."""
    task = _as_task(task)
    return isinstance(task, dict) and str(task.get("delegation_role") or "") != "subagent"


def _tree(task: Any) -> str:
    """The tree a row belongs to: its logical root (a root's retry keeps the original id)."""
    task = _as_task(task)
    return str(task.get("root_task_id") or task.get("id") or "") if isinstance(task, dict) else ""


def recorded_folder(task: Dict[str, Any]) -> str:
    """The shared root a row's tools bind to: a top-level row's ``workspace_root`` beside any mode, as
    ``ToolContext.is_workspace_mode`` binds it (every door but ``/api/tasks``'s free string records ``external``); a
    subagent's only where it works in place, ``external`` or ``external_workspace`` mode (its copies, genesis projects
    and read-only focuses are task-owned). A pending move reads its kept folder here too
    (``project_placement.placement_folder``)."""
    mode = str(task.get("workspace_mode") or "").strip()
    bound = mode in ("external", "external_workspace") or bool(mode) and _is_lane_occupant(task)
    return str(task.get("workspace_root") or "") if bound else ""


def _intent(task: Dict[str, Any]) -> Dict[str, Any]:
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    return metadata["resource_intent"] if isinstance(metadata.get("resource_intent"), dict) else {}


def _body_lane(task: Dict[str, Any]) -> str:
    """The in-place serving checkout for a row admitted with an explicit ``system_repo`` intent, else ``""``."""
    return serving_body() if _intent(task).get("kind") == "system_repo" else ""


def lane_folder(task: Any) -> str:
    """The shared folder whose lane a top-level row holds, as its row records it, else ``""``: its external folder
    (a pending move's projection ``_placement_folder``, ``project_placement.placement_folder``, stands for the one its
    readmission will select), else the in-place serving checkout its explicit ``system_repo`` intent works in."""
    task = _as_task(task)
    if not _is_lane_occupant(task):
        return ""
    folder = str(task.get("_placement_folder") or "") if "_placement_folder" in task else recorded_folder(task)
    return folder or _body_lane(task)


def _reads_only(task: Any) -> bool:
    """A subagent whose tools resolve to the read-only preset as execution binds them
    (``tool_access_roots.task_tool_profile``: its frozen ``tool_profile``, else its constraint, else the read-only floor
    of a child with no valid one): it writes nothing, so it waits for no folder and keeps none for its tree."""
    from ouroboros.tool_access_roots import task_tool_profile

    task = _as_task(task)
    return (isinstance(task, dict) and not _is_lane_occupant(task)
            and task_tool_profile(task) == "local_readonly_subagent")


def wait_folders(task: Any) -> tuple:
    """The folders ``task`` waits for before it starts, the one it is shown by first: a top-level row's own lane
    (``lane_folder``). A subagent holds none. A read-only one (``_reads_only``) writes nothing, so it waits for no
    folder, the one it reads included. A writing one waits for every shared folder it writes: the one it writes in
    place (``recorded_folder``), then its tree's, the one its admission inherited from the work that scheduled it (an
    ``explicit_resource`` intent's root), else the in-place checkout an inherited ``system_repo`` intent names."""
    task = _as_task(task)
    if not isinstance(task, dict):
        return ()
    if _is_lane_occupant(task):
        return tuple(filter(None, (lane_folder(task),)))
    if _reads_only(task):
        return ()
    intent = _intent(task)
    inherited = str(intent.get("root") or "") if intent.get("kind") == "explicit_resource" else ""
    return tuple(dict.fromkeys(filter(None, (recorded_folder(task), inherited or _body_lane(task)))))


def _lanes(task: Any) -> tuple:
    """The lane a top-level row holds, ``(("folder", path),)``, else ``()``."""
    folder = lane_folder(task)
    return (("folder", folder),) if folder else ()


def _asleep(task: Dict[str, Any]) -> bool:
    """Parked in its own model sleep, or granted back from it and not started yet."""
    marker = task.get("_budget_pause") or (task.get("_budget_pause_resume") or {}).get("pause")
    return isinstance(marker, dict) and marker.get("reason") == "sleep"


def lane_holders(running: Iterable[Any], pending: Iterable[Any]) -> Dict[tuple, Set[str]]:
    """The trees (root ids) holding each folder's lane, ``("folder", path)``; the caller holds the queue lock. A
    running top-level row holds its folder's lane, and ``("folder", path, "acting")`` names the trees whose running,
    claimed or chosen row is in that folder now. A queued one keeps its lane while its tree lives: its accepted cold
    custody, or, asleep (a sleep is its wait), a running or claimed member. A tree whose members are only queued
    takes back together or not at all its lanes and every folder its queued writing members wait for, the first queued
    such tree first: only when no other tree holds any of them, so a tree that released its lanes takes them back only
    once all are free, and no two trees wait on each other (two sleeping trees whose helpers write each other's folders
    take turns). A read-only helper (``_reads_only``) holds and needs no lane, so, running or queued, it neither keeps nor
    takes back its tree's."""
    from ouroboros.sleep_custody import carrier_receipt

    running, pending = list(running or ()), [task for task in pending or () if isinstance(task, dict)]
    holders: Dict[tuple, Set[str]] = {}
    for item in running:
        if not (isinstance(item, dict) and item.get("lane") == LANE_CONVERSATION):
            for lane in _lanes(item):
                holders.setdefault(lane, set()).add(_tree(item))
                holders.setdefault(lane + ("acting",), set()).add(_tree(item))
    sleepers = [task for task in pending if _lanes(task)
                and (_asleep(task) or carrier_receipt(task).get("retains_project_lane"))]
    acting = {_tree(item) for item in running if not _reads_only(item)}
    queued, needs, returning = {}, {}, []  # returning: queued-only trees, in order
    for task in pending if sleepers else ():
        if not _reads_only(task):
            queued.setdefault(_tree(task), set()).add(str(task.get("id") or ""))
            needs.setdefault(_tree(task), {}).update((("folder", folder), None) for folder in wait_folders(task))
    for task in sleepers:
        tree = _tree(task)
        if carrier_receipt(task).get("retains_project_lane") or tree in acting:
            for lane in _lanes(task):
                holders.setdefault(lane, set()).add(tree)
        elif queued.get(tree, set()) - {str(task.get("id") or "")}:
            returning.append((tree, tuple(dict.fromkeys(_lanes(task) + tuple(needs.get(tree, ()))))))
    for tree, lanes in returning:
        if not any(lane in holders for lane in lanes):
            holders.update((lane, {tree}) for lane in lanes)
    return holders


def _folder_holders(candidate: Any, holders: Dict[tuple, Set[str]]) -> Set[str]:
    """The other trees ``candidate`` waits for in the folders it waits on (``wait_folders``), each read alone. A tree
    that does not hold a folder waits for every holder of it, a cold one included; one already holding it (a sleeper
    returning, a member of its tree) waits only for those acting in it now, never for another merely cold holder, so
    earlier holders of one folder never lock each other."""
    tree, blockers = _tree(candidate), set()
    for folder in wait_folders(candidate):
        held = holders.get(("folder", folder), set())
        others = held - {tree}
        blockers |= others & holders.get(("folder", folder, "acting"), set()) if tree in held else others
    return blockers


def candidate_is_leasable(candidate: Dict[str, Any], holders: Dict[tuple, Set[str]]) -> bool:
    """True when ``candidate`` may be assigned now under the one-writer rule: never beside another tree that holds
    the folder it waits on (``lane_holders``, ``_folder_holders``)."""
    return not _folder_holders(candidate, holders or {})


def folder_projects(rows: Iterable[Any]) -> Dict[tuple, str]:
    """Each ``(tree, lane folder)`` of the queue's rows (RUNNING metas or tasks) to that tree's Project (``""`` for
    none), the first row first: the Project a folder wait names its holder by (``lane_wait``), built once per read."""
    projects: Dict[tuple, str] = {}
    for row in map(_as_task, rows or ()):
        folder = lane_folder(row)
        if folder:
            projects.setdefault((_tree(row), folder), _task_project_id(row))
    return projects


def lane_wait(candidate: Dict[str, Any], holders: Dict[tuple, Set[str]], projects: Dict[tuple, str]) -> Dict[str, Any]:
    """The tree that keeps top-level ``candidate`` out of its folder's lane now, ``{lane: "folder", task_id,
    project_id, folder}`` (the holder's Project from ``projects``, ``folder_projects``), else ``{}``; reads and
    changes nothing. The first blocker in sorted order; a subagent waits with its tree and names nobody."""
    if not _is_lane_occupant(candidate):
        return {}
    blockers = sorted(_folder_holders(candidate, holders))
    if not blockers:
        return {}
    folder = lane_folder(candidate)
    return {"lane": "folder", "task_id": blockers[0], "project_id": projects.get((blockers[0], folder), ""),
            "folder": folder}


def task_lane_project_state(running: Any, pending: Any, tid: Any) -> dict:
    """Scope and exact carrier (including absence) for a conversion rollback.

    Walks the same RUNNING map and PENDING list as ``mark_task_project``, so the two
    can never disagree about where a task's in-memory scope lives. The caller MUST
    hold the queue lock from this read through the mark. Carrier values are replaced,
    never mutated, so the saved evidence remains the original preparation's."""
    key = str(tid or "")
    if not key:
        return {}
    meta = running.get(key) if hasattr(running, "get") else None
    rtask = _as_task(meta) if isinstance(meta, dict) else None
    if isinstance(rtask, dict):
        return {k: rtask[k] for k in ("project_id", "_project_admission") if k in rtask}
    for item in (pending or ()):
        ptask = _as_task(item)
        if isinstance(ptask, dict) and str(ptask.get("id") or "") == key:
            return {k: ptask[k] for k in ("project_id", "_project_admission") if k in ptask}
    return {}


def mark_task_project(running: Any, pending: Any, tid: Any, pid: Any, *, authority: str = "",
                      project: dict | None = None, restore: dict | None = None) -> bool:
    """Mark PENDING work only, under Q, after its durable binding commits.

    RUNNING owns its old execution lease until it leaves that execution. Folder
    and admission evidence are refreshed together at its next assignment.
    """
    key = str(tid or "")
    scope = str(pid or "").strip()
    if not key or (not scope and authority != "binding"):
        return False
    rows = []
    if hasattr(running, "get") and running.get(key) is not None:
        return False
    for item in (pending or ()):
        ptask = _as_task(item)
        if isinstance(ptask, dict) and str(ptask.get("id") or "") == key:
            rows.append(ptask)
    if authority != "binding" and any(
        str(row.get("project_id") or "").strip() not in ("", scope) for row in rows
    ):
        return False
    updated = False
    if project is not None:
        from ouroboros.project_admission import project_admission_basis, validate_project_admission

        basis = validate_project_admission(project_admission_basis(scope, project, frozen=True))
    for row in rows:
        row["project_id"] = scope
        if restore is not None:
            for field in ("project_id", "_project_admission"):
                row.pop(field, None)
                if field in restore:
                    row[field] = restore[field]
        elif project is not None:
            row["_project_admission"] = basis
            row.pop("_project_scope_none", None)
        updated = True
    return updated


__all__ = [
    "candidate_is_leasable",
    "folder_projects",
    "lane_folder",
    "lane_holders",
    "lane_wait",
    "mark_task_project",
    "note_serving_body",
    "recorded_folder",
    "serving_body",
    "task_lane_project_state",
    "wait_folders",
]
