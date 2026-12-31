"""One-writer lanes: a shared working folder's (multi-project, v6.32.0; folders only since #4538).

Pure functions the assignment pass (``supervisor/dispatch_choice``, ``worker_assignment``) reads under the
queue lock: a PENDING task skips this pass while another tree holds the lane of the folder it works in. Works
wait for each other only when they share a working folder, whichever room or scope each belongs to (owner,
08.12.2026): the folder a row records (its Project's, or one chosen for it), or Ouroboros's own checkout where
body work edits it in place. Works with no shared folder run at the same time; one that needs another sees it
among its running works and can wait for it itself. Spending limits are not a lane's concern.

Lanes belong to trees (``lane_holders``): a writing subagent waits for its in-place folder and its tree's folder
(``wait_folders``). A live in-place writer keeps its actual folder for its tree while it runs, its root moved, gone or
a chat turn. A delegated run that writes a folder itself keeps it for its tree until custody proves the run's end,
whatever its author does meanwhile: asleep, paused, stopped or gone (``read_writers``).
A read-only subagent waits for none and keeps none. A conversation-lane turn (an
owner's room turn, a wake, a Presence body) holds none: it answers beside the room's work, so a Resume or Continue
it grants starts at once. Taken to the background it keeps the works that start later out of its room's folder while
it is at work there. It waits for none of those that were there beside it in its chat, for one of them may be waiting
for it; another turn taken there from the chat it does wait for, or for a helper of one, while either is at work, and
for a delegated run that writes there, whoever asked for it. What waits or sleeps, warm or cold, keeps no such turn
out, so no two of them wait for each other.

A held lane uses the folder a row's tools bind to. A pending move's ``_placement_folder`` is what it waits for
at readmission, not what the sleeping tree holds. Without an external folder, an explicit ``system_repo`` intent
holds the serving checkout only on an in-place (non-Git) install, as read once off Q (``note_serving_body``).
Rows share a lane by recorded name, the volume's
kept spelling, or an observed directory file ID (#5153, including volumes that preserve the caller's spelling).
The chooser reads file IDs off Q, refreshing previously compared rows and lane holders before using them again;
an unreadable ID is no alias proof. After the claim, the admission lane reads the delegated writers and both
sides' aliases afresh. Readmission binds only a folder the chooser prepared (``spellings_read``). The
row's own path stays what its tools bind and its wait names. These comparisons do no I/O under Q and folders
never nest. Task-owned roots (body candidates on a Git install, acting children's copies,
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
_SPELLINGS = "_folder_spellings"  # on a row: {folder string: that folder's physical spelling} (``keep_spellings``)
_FILE_IDS = "_folder_file_ids"  # in memory only; not a queue/restore authority
_WRITERS: Dict[str, Dict[str, Any]] = {}  # drive: the chooser's last reading of its delegated writers
_UNREAD = ("unread",)  # the ``lane_holders`` key that names the drives whose last reading failed


def note_serving_body(repo_dir: Any) -> str:
    """The folder body work in place shares, read once per process outside the queue lock: the serving checkout
    ``repo_dir``, spelled as admission spells a folder, when Git reads it as no working tree at all (an image without
    Git edits it in place), else ``""`` (a Git body: its roots author task-owned candidates; an installed package: no
    one edits it). A refused or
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
    """A top-level row, eligible for the root's lane and its public wait projection."""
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
    placement = task.get("_placement_folder")  # publication encodes an unset field as null, not as an empty move
    folder = recorded_folder(task) if placement is None else str(placement)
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


def wants_folder(task: Any) -> bool:
    """Whether ``task`` starts only when a folder's lane lets it; a turn returning to its chat waits for none."""
    from supervisor.conversation_lane import resumes_on_lane

    return not resumes_on_lane(task) and bool(wait_folders(task) or moved_turn_room(task))


def _admitted_room(task: dict) -> str:
    """The folder of the room a top-level row was last admitted to (its move's, ``mark_task_project``), else ``""``."""
    admitted = task.get("_project_admission") if _is_lane_occupant(task) else None
    room = admitted.get("project") if isinstance(admitted, dict) else None
    return str(room.get("working_dir") or "").strip() if isinstance(room, dict) else ""


def may_want_folder(task: dict) -> bool:
    """``wants_folder``, or a queued root whose room has a folder: a move just made takes that folder's lane only once
    the chooser looks at the row. A detached turn may still need its room choice."""
    return wants_folder(task) or bool(_admitted_room(task)) or needs_turn_project(task)


def folder_spellings(folders: Iterable[str]) -> Dict[str, str]:
    """Off the queue lock (it reads the filesystem): each folder string, and the path admission resolves it to, to
    that folder's physical spelling: resolved, then as its volume keeps it (``workspace_admission.kept_path``: on
    macOS the case and Unicode form stored on disk; elsewhere the resolved path). A failed read keeps the string;
    ``folder_file_ids`` covers aliases for which the OS kept spelling is not available."""
    from ouroboros.workspace_admission import kept_path

    spelled: Dict[str, str] = {}
    for folder in filter(None, folders or ()):
        try:
            resolved = pathlib.Path(folder).expanduser().resolve(strict=False)
            spelled[folder] = spelled[str(resolved)] = str(kept_path(resolved))
        except (OSError, RuntimeError, ValueError):
            spelled.setdefault(folder, folder)
    return spelled


def folder_file_ids(folders: Iterable[str]) -> dict[str, tuple[int, int]]:
    """Off Q: at most one stat per distinct address. An absent, unreadable or unidentifiable path has no ID."""
    from ouroboros.workspace_admission import directory_file_id

    return {name: identity for name in dict.fromkeys(filter(None, folders))
            if (identity := directory_file_id(pathlib.Path(name))) is not None}


def read_spellings(task: Any) -> Dict[str, str]:
    """Off the queue lock: ``folder_spellings`` of each folder ``task``'s lane may read before the chooser looks
    again: those it waits for, and a top-level row's recorded one and its admitted room's (a pending move's
    selection, ``project_placement.placement_folder``; readmission binds that room's folder resolved)."""
    task = _as_task(task)
    if not isinstance(task, dict):
        return {}
    folders = list(wait_folders(task))
    if _is_lane_occupant(task):
        folders += [recorded_folder(task), _admitted_room(task), moved_turn_room(task)]
    return folder_spellings(dict.fromkeys(folders))


def keep_spellings(task: Dict[str, Any], spelled: Dict[str, str]) -> None:
    """Under the queue lock or before a row is queued: the row's reading of its folders (``read_spellings``),
    replacing an earlier one. A pending move (``_placement_folder``) keeps all of it, folders read as written too: its
    readmission binds only a folder this reading holds (``spellings_read``). Any other row keeps the folders its
    volume spells otherwise, none when all read as written. A lane reads only the entry of the string the row names
    now, so a changed folder is never compared by another folder's spelling."""
    moving = "_placement_folder" in task
    kept = {folder: physical for folder, physical in (spelled or {}).items() if moving or physical != folder}
    if kept:
        task[_SPELLINGS] = kept
    else:
        task.pop(_SPELLINGS, None)


def spellings_read(task: Any) -> Dict[str, str]:
    """``task``'s last reading (``keep_spellings``): each folder string read off the lock, to its physical spelling;
    ``{}`` for none. A pending move's holds every folder it read, so a folder missing from it was not read."""
    task = _as_task(task)
    spelled = task.get(_SPELLINGS) if isinstance(task, dict) else None
    return dict(spelled) if isinstance(spelled, dict) else {}


def spell_folders(rows: Iterable[Any]) -> None:
    """Read each row's folders afresh, off Q: on restore, or on demand for a native wait's possible holders."""
    reads = [(task, read_spellings(task)) for task in rows or () if isinstance(task, dict)]
    file_ids = folder_file_ids(name for _, spelled in reads for name in spelled)
    for task, spelled in reads:
        keep_spellings(task, spelled)
        keep_file_ids(task, spelled, file_ids)


def keep_file_ids(task: dict, folders: Iterable[str], file_ids: dict) -> None:
    """Replace, never union, the file IDs for this row's exact names. A failed repeat read clears the old fact."""
    kept = {folder: file_ids[folder] for folder in folders if folder in file_ids}
    if kept:
        task[_FILE_IDS] = kept
    else:
        task.pop(_FILE_IDS, None)


def without_folder_observations(task: dict) -> dict:
    """The row without its process-local folder observations, for publication and legacy snapshot reads."""
    return {key: value for key, value in task.items() if key not in (_SPELLINGS, _FILE_IDS)}


def folders_to_refresh(running: Iterable[Any], pending: Iterable[Any]) -> Iterable[tuple[dict, tuple]]:
    """Under Q: addresses to re-observe before using a file ID in the next chooser pass. Running/claimed and
    sleeping roots may hold lanes; already compared pending writers may be waiting behind them or be ready now."""
    from supervisor.conversation_lane import resumes_on_lane

    running, pending = list(running), list(pending)
    sleepers = _sleepers(pending)
    for item in running:
        if folder := _running_folder(item) or moved_turn_room(item):
            yield _as_task(item), (folder,)
    for row in pending:
        if isinstance(row, dict) and not resumes_on_lane(row):
            held = sleepers.get(id(row), (None, "", False))[1]
            if held or _FILE_IDS in row or _SPELLINGS in row:
                folders = tuple(dict.fromkeys(filter(None, (*wait_folders(row), moved_turn_room(row), held))))
                yield row, folders


def refresh_folders(queue: Any, observed: list, *, waiting: Iterable[dict]) -> None:
    """Read each address once. Recheck changed spellings too: a link can move while its row waits."""
    if waiting:
        known = {id(row) for row, folders in observed if folders}
        observed.extend((row, wait_folders(row) or (moved_turn_room(row),)) for row in waiting if id(row) not in known)
    names = dict.fromkeys(name for _, folders in observed for name in folders if name)
    aliases = names if waiting else dict.fromkeys(
        name for row, folders in observed for name in folders if (row.get(_SPELLINGS) or {}).get(name, name) != name)
    spelled = folder_spellings(aliases) if aliases else {}
    file_ids = folder_file_ids(names)
    with queue._queue_lock:
        for row, folders in observed:
            keep_file_ids(row, folders, file_ids)
            if not row.get("_launch_claim") and any(name in spelled for name in folders):
                keep_spellings(row, {name: spelled[name] for name in folders if name in spelled})


def writer_rows(runs: dict, starts: Iterable[dict]) -> list:
    """These delegated runs and unanswered starts that may still write a folder of this computer themselves
    (``delegate_directory.direct_writers``), each as a row of its author's tree naming that folder."""
    from ouroboros.delegate_directory import direct_writers
    from ouroboros.execution_domain import is_remote_ref, recorded_ref

    return [{"root_task_id": record.get("root_task_id") or record.get("task_id"),
             "workspace_root": folder, "workspace_mode": "external"}
            for _name, record, folder in direct_writers(runs, starts)
            if folder and not is_remote_ref(recorded_ref(record))]


def read_writers(queue: Any, *, keep: bool = False) -> Dict[str, Dict[str, Any]]:
    """Who may write a folder through a delegated run (``writer_rows``): a reading ``{stamp, rows, error}`` of the
    custody on the pool's own drive (``""``), on every other a listed row pays from (``_payer``) and on any that last
    named a writer, whether or not a row still names it. Q is taken only to copy or keep. The reading waits for no
    lock. Unchanged custody reuses the rows, but a mount can change without a custody write. A drive that cannot
    answer keeps its last rows beside its ``error`` (``candidate_is_leasable``); another install's is never read.
    ``keep`` is the chooser's, on its one thread: every look at the lanes counts what it kept (``lane_holders``).
    A launch reads for itself alone."""
    from ouroboros.delegate_custody_current import open_direct_work
    from ouroboros.install_identity import StoreForeign
    from ouroboros.store import acquisition_budget

    pool, readings = str(queue.DRIVE_ROOT), {}
    with queue._queue_lock:
        drives = {"", *map(_payer, (*queue.RUNNING.values(), *queue.PENDING))} - {pool}
        drives.update(drive for drive, last in _WRITERS.items() if last["rows"])
        known = {drive: _WRITERS.get(drive) or {"stamp": None, "rows": ()} for drive in drives}
    for drive, last in known.items():
        try:
            with acquisition_budget(0):
                stamp, runs, starts = open_direct_work(pathlib.Path(drive or pool), last["stamp"])
            rows = last["rows"] if runs is None else writer_rows(runs, starts)
            if rows and queue._queue_lock._is_owned():
                # An inline launch can reuse the chooser's observation only for the same writers.
                if runs is not None and rows != [without_folder_observations(row) for row in last["rows"]]:
                    raise RuntimeError("Delegated writers changed since the off-lock folder check")
                rows = last["rows"]
            elif rows:
                # The stamp covers custody, never a symlink target. Leave the chooser's copy alone.
                if runs is None:
                    rows = [dict(row) for row in rows]
                spell_folders(rows)
            readings[drive] = {"stamp": stamp, "rows": rows, "error": None}
        except StoreForeign:
            continue
        except Exception as unread:
            readings[drive] = {**last, "error": unread}
    if keep:
        with queue._queue_lock:
            _WRITERS.clear()
            # A traceback here would retain this frame and every preceding failed reading.
            _WRITERS.update({drive: {**read, "error": True if read["error"] is not None else None}
                             for drive, read in readings.items()})
    return readings


def _payer(item: Any) -> str:
    """The drive whose custody records a row's delegated runs (``usage_origin.payer_root``), ``""`` for the pool's."""
    from ouroboros.usage_origin import payer_root

    task = _as_task(item)
    return str(payer_root(task, "")) if isinstance(task, dict) else ""


def _names(task: Any, folder: str) -> tuple:
    """``folder`` as ``task`` names it, then its physical spelling where the row's reading gives another one."""
    task = _as_task(task)
    spelled = task.get(_SPELLINGS) if isinstance(task, dict) else None
    physical = str(spelled.get(folder) or folder) if isinstance(spelled, dict) and folder else folder
    return tuple(dict.fromkeys((folder, physical)))


def _keys(task: Any, folder: str) -> tuple:
    """Match either role of a pathname, and only file ID to file ID."""
    names = tuple((kind, name) for name in _names(task, folder) for kind in ("folder", "spelling"))
    return names + _file_key(task, folder)


def _file_key(task: Any, folder: str) -> tuple:
    row = _as_task(task)
    identity = (row.get(_FILE_IDS) or {}).get(folder) if isinstance(row, dict) else None
    return (("directory", identity),) if identity else ()


def same_folder(task: Any, folder: str, other: str) -> bool:
    """Whether two folder strings name one lane under the task's observed spelling and file ID evidence."""
    return folder == other or bool(set(_keys(task, folder)) & set(_keys(task, other)))


def _lanes(task: Any, folder: str) -> tuple:
    """A held folder and its spelling and file ID keys, else ``()``."""
    if not folder:
        return ()
    return (("folder", folder),) + tuple(("spelling", name) for name in _names(task, folder)[1:]) + _file_key(task, folder)


def _asleep(task: Dict[str, Any]) -> bool:
    """Parked in its own model sleep, or granted back from it and not started yet."""
    marker = task.get("_budget_pause") or (task.get("_budget_pause_resume") or {}).get("pause")
    return isinstance(marker, dict) and marker.get("reason") == "sleep"


def _wakes_by_itself(task: Dict[str, Any]) -> bool:
    """Asleep, and neither a stop that waits for a Resume nor a refusal of its saved work keeps it so: the wake pass
    returns no other (``sleep_wake``)."""
    from ouroboros.work_stop import continuation_refusal, held_for_release

    return _asleep(task) and not held_for_release(task) and not continuation_refusal(task)


def _sleepers(pending: Iterable[Any]) -> dict[int, tuple[dict, str, bool]]:
    """Pooled sleepers by row identity: the row, its actual folder, and accepted cold custody."""
    from ouroboros.sleep_custody import carrier_keeps_custody
    from supervisor.conversation_lane import resumes_on_lane

    observed = {}
    for task in pending:
        if _is_lane_occupant(task) and (task.get("_budget_pause") or task.get("_budget_pause_resume")):
            cold = carrier_keeps_custody(task, project_lane=True)
            if (cold or _asleep(task)) and not resumes_on_lane(task):
                observed[id(task)] = (task, recorded_folder(task) or _body_lane(task), cold)
    return observed


def sleeping_folder(task: dict) -> str:
    """A sleeper's execution folder, irrespective of a pending move's destination."""
    return _sleepers((task,)).get(id(task), (None, "", False))[1]


def _pooled(item: Any) -> bool:
    return not isinstance(item, dict) or item.get("lane") != LANE_CONVERSATION


def _detached_project(task: dict) -> str:
    from ouroboros.workspace_admission import room_lens_applies

    if not _is_lane_occupant(task) or not task.get("_is_direct_chat"):
        return ""
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    if not (task.get("detached_at") or metadata.get("detached_at")) or not room_lens_applies(task):
        return ""
    return _task_project_id(task)


def needs_turn_project(task: dict) -> bool:
    """A detached turn whose worker could still fall back to the room's current folder."""
    from ouroboros.project_admission import admitted_folder

    pid = _detached_project(task)
    return bool(pid) and admitted_folder(task.get("_project_admission"), pid) is None


def moved_turn_room(task: Any) -> str:
    """The folder to compare now. The chooser prepares a missing choice before launch."""
    return detached_room_choice(task) or ""


def detached_room_choice(task: Any) -> str | None:
    """None only for an unresolved detached Project turn. A bound choice, even No folder, precedes the opening."""
    from ouroboros.project_admission import admitted_folder
    from supervisor.conversation_lane import PREPARE_KEY

    task = _as_task(task)
    if not (pid := _detached_project(task)):
        return ""
    folder = admitted_folder(task.get("_project_admission"), pid)
    if folder is None and isinstance(seed := task.get(PREPARE_KEY), dict):
        folder = admitted_folder(seed.get("project"), pid)
    return folder


def _at_work(item: Any) -> bool:
    """In the pool and not waiting on its own process (a question, a warm sleep, a wait in its slot)."""
    from supervisor.pool_admission import waits_on_its_process

    return _pooled(item) and not waits_on_its_process(item)


def _running_folder(item: Any) -> str:
    """The root's running/claimed/selected lane, or the actual shared path a live child can write: it may still start a
    delegated writer there, whatever became of its root."""
    if not _pooled(item):
        return ""
    if _is_lane_occupant(item):
        return lane_folder(item)
    task = _as_task(item)
    return recorded_folder(task) if isinstance(task, dict) and not _reads_only(task) else ""


def _hold_writer(holders: Dict[tuple, Set[str]], item: Any, folder: str) -> None:
    tree = _tree(item)
    for lane in _lanes(item, folder):
        holders.setdefault(lane, set()).add(tree)
        holders.setdefault(lane + ("acting",), set()).add(tree)


def add_chosen_root(holders: Dict[tuple, Set[str]], task: dict, rebuild_on: set[str]) -> bool:
    """Extend this Q hold's projection after a leasable root was chosen. Its folder was free under every
    alias, so no queued tree loses its turn. A writing child or a tree with other claims needs a fresh projection."""
    if _reads_only(task):
        return True  # neither holds a folder nor makes a sleeping tree a writer
    tree = _tree(task)
    if not _is_lane_occupant(task) or tree in rebuild_on:
        return False
    _hold_writer(holders, task, lane_folder(task))
    rebuild_on.add(tree)
    return True


def lane_holders(running: Iterable[Any], pending: Iterable[Any], *, reacquire: bool = True,
                 rebuild_on: set[str] | None = None,
                 writers: Dict[str, Dict[str, Any]] | None = None) -> Dict[tuple, Set[str]]:
    """The trees (root ids) holding each folder's lane and its spelling or file ID aliases (``_lanes``); the
    caller holds the queue lock.
    Running roots, in-place writers and every tree's delegated writers (``writers``: a launch's own ``read_writers``,
    else what the chooser kept) hold their actual folders. The separate ``"acting"`` key names running, claimed, chosen
    or delegated writers for arbitration between already held lanes, ``"moved"`` whom a chat turn taken to the
    background waits for: the trees at work of others (``moved_turn_room``) and delegated writers. A queued root keeps
    its execution folder for accepted cold custody or while asleep with a running or claimed member. A tree whose
    members are only queued takes its lanes back together or not at all, once one that is not parked, or that sleeps
    and may wake by itself (``_wakes_by_itself``), waits beside the sleeper, the first queued such tree first: only when
    no other tree holds any of them, so a tree that released its lanes takes them back only once all are free. Two
    sleeping trees whose helpers write in place into each other's folders wait for each other until a wake, a Stop or a
    Resume of one of them (disclosed: reserving helpers' folders as well cost parked writers their wake sources). A
    read-only helper neither keeps nor takes back its tree's lane. ``reacquire=False`` reports only current holders;
    native waits can find a live tree's held path without resolving aliases for the rest of the queue. For
    ``add_chosen_root``, fill ``rebuild_on`` with trees whose selection can also affect a sleeper, a live writer or a
    moved turn."""
    running, pending = list(running or ()), [task for task in pending or () if isinstance(task, dict)]
    holders: Dict[tuple, Set[str]] = {}
    sleepers = _sleepers(pending)
    moved = {_tree(item) for item in (*running, *pending) if moved_turn_room(item)}
    for item in running:
        folder, room = _running_folder(item), moved_turn_room(item) if _at_work(item) else ""
        _hold_writer(holders, item, folder)
        for lane in _lanes(item, room):  # never ``"acting"``: the trees already there go on
            holders.setdefault(lane, set()).add(_tree(item))
        for lane in _lanes(item, room or folder) if _tree(item) in moved and _at_work(item) else ():
            holders.setdefault(lane + ("moved",), set()).add(_tree(item))
    for drive, reading in (_WRITERS if writers is None else writers).items():
        for row in reading["rows"]:
            for lane in _lanes(row, row["workspace_root"]):
                for key in (lane, lane + ("acting",), lane + ("moved",)):
                    holders.setdefault(key, set()).add(_tree(row))
        if reading["error"] is not None:
            holders.setdefault(_UNREAD, set()).add(drive)
    acting = {_tree(item) for item in running if not _reads_only(item)}
    if rebuild_on is not None:
        rebuild_on.update(acting, moved, (_tree(task) for task, _, _ in sleepers.values()))
    queued, returning = {}, []  # returning: queued-only trees, in order
    for task in pending if sleepers and reacquire else ():
        if not _reads_only(task) and (_wakes_by_itself(task) or not isinstance(task.get("_budget_pause"), dict)):
            queued.setdefault(_tree(task), set()).add(str(task.get("id") or ""))
    for task, folder, cold in sleepers.values():
        if not folder:
            continue
        tree = _tree(task)
        if cold or tree in acting:
            for lane in _lanes(task, folder):
                holders.setdefault(lane, set()).add(tree)
        elif queued.get(tree, set()) - {str(task.get("id") or "")}:
            returning.append((tree, task, folder))
    for tree, task, folder in returning:
        if not any(key in holders for key in _keys(task, folder)):
            holders.update((lane, {tree}) for lane in _lanes(task, folder))
    return holders


def _folder_holders(candidate: Any, holders: Dict[tuple, Set[str]]) -> Set[str]:
    """The other trees ``candidate`` waits for in the folders it waits on (``wait_folders``), each read alone. A tree
    that does not hold a folder waits for every holder of it, a cold one included; one already holding it (a sleeper
    returning, a member of its tree) waits only for those acting in it now, never for another merely cold holder, so
    earlier holders of one folder never lock each other. A chat turn taken to the background waits in its room's folder
    for the others taken there and their helpers, at work, and for delegated writers (``"moved"``)."""
    tree, blockers = _tree(candidate), set()
    for folder in wait_folders(candidate):
        keys = _keys(candidate, folder)
        held = set().union(*(holders.get(key, ()) for key in keys))
        acting = set().union(*(holders.get(key + ("acting",), ()) for key in keys))
        others = held - {tree}
        blockers |= others & acting if tree in held else others
    for key in _keys(candidate, room) if (room := moved_turn_room(candidate)) else ():
        blockers |= holders.get(key + ("moved",), set()) - {tree}
    return blockers


def candidate_is_leasable(candidate: Dict[str, Any], holders: Dict[tuple, Set[str]]) -> bool:
    """True when ``candidate`` may be assigned now under the one-writer rule: never beside another tree that holds
    the folder it waits on (``lane_holders``, ``_folder_holders``), nor into any while the custody on the pool's drive
    or on the one it pays from cannot be read. Another payer's damage holds only that payer's rows."""
    holders = holders or {}
    unread = holders.get(_UNREAD) or ()
    return not _folder_holders(candidate, holders) and not (
        unread and wants_folder(candidate) and ("" in unread or _payer(candidate) in unread))


def folder_projects(rows: Iterable[Any]) -> Dict[tuple, str]:
    """Map each ``(tree, lane path or file ID)`` to its first row's Project for ``lane_wait`` attribution, and
    ``(tree,)`` to its root's, else its first row's: a delegated run may write a folder no listed row of it names."""
    projects: Dict[tuple, str] = {}
    for item in rows or ():
        row = _as_task(item)
        if isinstance(row, dict) and (_is_lane_occupant(row) or (_tree(row),) not in projects):
            projects[(_tree(row),)] = _task_project_id(row)
        folders = ((lane_folder(row), sleeping_folder(row), moved_turn_room(row)) if _is_lane_occupant(row)
                   else (recorded_folder(row),) if isinstance(row, dict) and not _reads_only(row) else ())
        for folder in folders:
            for _kind, identity in _lanes(row, folder):
                projects.setdefault((_tree(row), identity), _task_project_id(row))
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
    folder = lane_folder(candidate) or moved_turn_room(candidate)  # its own string, whichever spelling the holder records
    named = [(blockers[0], identity) for _, identity in _keys(candidate, folder) if (blockers[0], identity) in projects]
    return {"lane": "folder", "task_id": blockers[0],
            "project_id": projects[named[0]] if named else projects.get((blockers[0],), ""), "folder": folder}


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
                      project: dict | None = None, restore: dict | None = None, bound_at: str | None = None) -> bool:
    """Mark PENDING work only, under Q, after its durable binding commits.

    RUNNING owns its old execution lease until it leaves that execution. Folder
    and admission evidence are refreshed together at its next assignment. A
    repeat of the same binding does not replace an already admitted basis.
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
    from ouroboros.project_placement import applied_placement
    from ouroboros.sleep_custody import carrier_keeps_custody

    updated = False
    if project is not None:
        from ouroboros.project_admission import project_admission_basis, validate_project_admission

        basis = validate_project_admission(project_admission_basis(scope, project, frozen=True))
    for row in rows:
        if authority == "binding" and (row.get("_launch_claim") or carrier_keeps_custody(row, project_lane=True)
                                       or bound_at and applied_placement(row) == bound_at):
            continue  # a claim, a retained carrier or the applied stamp already owns this execution
        row["project_id"] = scope
        if row.get("_presence_turn"):
            row.pop("_execution_owner", None)  # a returned conversation turn: this Project's work now, in its slot and folder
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
    "add_chosen_root",
    "candidate_is_leasable",
    "folder_projects",
    "folder_spellings",
    "keep_spellings",
    "lane_folder",
    "lane_holders",
    "lane_wait",
    "mark_task_project",
    "may_want_folder",
    "needs_turn_project",
    "note_serving_body",
    "read_spellings",
    "read_writers",
    "refresh_folders",
    "recorded_folder",
    "same_folder",
    "serving_body",
    "sleeping_folder",
    "spell_folders",
    "spellings_read",
    "task_lane_project_state",
    "wait_folders",
    "wants_folder",
    "writer_rows",
]
