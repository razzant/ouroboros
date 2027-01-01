"""Thin per-project journal/workpad tools (multi-project, v6.32.0).

The journal is the project's durable milestone memory (start / blocked /
checkpoint / done / note rows); the workpad is a free-form scratch page. Both
live in the per-project store (``data/projects/<id>/``), which generic data
tools cannot reach (``project_store_access_block``) — these scoped tools are
the only write path, exactly like project knowledge.

Tools resolve the project from the CURRENT task's durable placement; an
explicit ``project_id`` argument lets the main-chat agent annotate a specific
project (e.g. when curating from the штаб).
"""

from __future__ import annotations

import hashlib
import json
import logging
import pathlib
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Tuple

from ouroboros.dialogue_provenance import is_presence_task, presence_caller_binding
from ouroboros.focus import normalize_focus
from ouroboros.project_facts import (
    explicit_project_id_ok,
    placed_project_id,
    project_journal_path,
    project_reflections_path,
    project_workpad_path,
    sanitize_project_id,
)
from ouroboros.memory_texts import edit_properties
from ouroboros.project_naming import CONTINUE_TITLE_PREFIX
from ouroboros.task_carrier import inline_execution
from ouroboros.tools.project_journal_reader import journal_page, journal_tail_digest
from ouroboros.tools.registry import ToolContext, ToolEntry
from ouroboros.tools.tool_result import ToolResult, _publish_tool_result, completed_local_read
from ouroboros.utils import append_jsonl, utc_now_iso

log = logging.getLogger(__name__)

_JOURNAL_KINDS = ("start", "checkpoint", "blocked", "done", "note")
# journal_read's closed sources: the milestone journal, or the project's reflection-log
# rows (historical automatic reflections and host rows). Generic file tools refuse the
# store's path; one reaching either log by another spelling takes this reader's scope.
_READ_SOURCES = {"journal": project_journal_path, "reflections": project_reflections_path}
_JOURNAL_LEAVES = frozenset(reader("x").name.casefold() for reader in _READ_SOURCES.values())
_MAX_TEXT_CHARS = 4000


def _actor_facts(ctx: ToolContext) -> tuple[Dict[str, Any], Dict[str, Any], bool, str, str]:
    """``(metadata, task view, is a child, delegation_role, root_task_id)`` as the host admitted this actor."""
    metadata = getattr(ctx, "task_metadata", {})
    metadata = metadata if isinstance(metadata, dict) else {}
    contract = getattr(ctx, "task_contract", {})
    contract = contract if isinstance(contract, dict) else {}
    lineage = contract.get("lineage") if isinstance(contract.get("lineage"), dict) else {}
    task = {"metadata": metadata, "task_contract": contract,
            "_presence_turn": bool(metadata.get("_presence_turn") or getattr(ctx, "_presence_turn", False)),
            "_presence_origin": getattr(ctx, "_presence_origin", None)}
    parent_task_id = str(lineage.get("parent_task_id") or metadata.get("parent_task_id") or "").strip()
    delegation_role = str(lineage.get("delegation_role") or metadata.get("delegation_role") or "").strip()
    root_task_id = str(lineage.get("root_task_id") or metadata.get("root_task_id") or "").strip()
    return metadata, task, bool(parent_task_id) or delegation_role == "subagent", delegation_role, root_task_id


def _scope_authority(ctx: ToolContext) -> tuple[str, Dict[str, Any]]:
    metadata, task, child, delegation_role, root_task_id = _actor_facts(ctx)
    if is_presence_task(task) or presence_caller_binding(ctx) is not None:  # a speaker, or acting for its binding
        return "presence", metadata
    if child:
        return "child", metadata
    # Root markers are host admission facts. A drive path or a missing metadata
    # object is not evidence of root authority: test-shaped fallbacks here used
    # to let an arbitrary scoped actor read another project's journal.
    root = bool(getattr(ctx, "is_direct_chat", False)) or delegation_role == "root" or bool(root_task_id)
    return ("root" if root else "scoped"), metadata


def _admitted_continuation(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """The Continue record the host's admission stamped on this root, naming its work; ``{}`` for any other root."""
    continuation = metadata.get("continuation") if isinstance(metadata.get("continuation"), dict) else {}
    author = metadata.get("objective_author") if isinstance(metadata.get("objective_author"), dict) else {}
    admitted = (str(continuation.get("work_id") or "").strip() and isinstance(continuation.get("admission"), dict)
                and author.get("kind") == "continuation"
                and author.get("predecessor_task_id") == continuation.get("predecessor_task_id"))
    return continuation if admitted else {}


def _focus_root(ctx: ToolContext) -> pathlib.Path:
    metadata = getattr(ctx, "task_metadata", {})
    metadata = metadata if isinstance(metadata, dict) else {}
    return pathlib.Path(str(metadata.get("budget_drive_root") or getattr(ctx, "budget_drive_root", "") or getattr(ctx, "drive_root", "")))


def _place_work(ctx: ToolContext) -> bool:
    """An independent work a confirmed place started, never the turn that answers there (it carries its event's identity).
    Focus-only: its other journal scopes stay those of work acting for a binding."""
    from ouroboros.tool_access_roots import scoped_read_actor

    return scoped_read_actor(ctx) == "place" and not _actor_facts(ctx)[0].get("presence_event_identity")


def may_publish_focus(ctx: ToolContext) -> bool:
    """Whether this actor's focus line is its own to publish: an independent root, a place's work included
    (``_place_work``), never a child or a place's answering turn (``_update_focus``'s rule; its one exception, a
    Project-bound inline speaker, is Presence).
    The round's facts name an absent line only for such an actor in the pool (a live direct turn answers in chat)."""
    return _scope_authority(ctx)[0] == "root" or _place_work(ctx)


def _project_scope(ctx: ToolContext, explicit: Any, *, write: bool = False, journal: bool = True) -> tuple[str, str, str]:
    """``(project id, refusal, its code)``: the project this actor may read (``write``: write), or the refusal and
    the code it is published with (``TOOL_ARG_ERROR`` for a malformed scope, ``ACCESS_BLOCKED`` for a project
    this actor may not use), so a caller never re-reads the kind from the text."""
    malformed = "TOOL_ARG_ERROR", "⚠️ TOOL_ARG_ERROR: "
    own_value = placed_project_id(ctx)
    if own_value not in (None, "") and not isinstance(own_value, str):
        return "", malformed[1] + "current project scope is malformed", malformed[0]
    if explicit not in (None, "") and not isinstance(explicit, str):
        return "", malformed[1] + "project_id is malformed", malformed[0]
    own_raw = str(own_value or "").strip()
    requested_raw = str(explicit or "").strip()
    own = sanitize_project_id(own_raw) if own_raw else ""
    if requested_raw and not explicit_project_id_ok(requested_raw):
        return "", malformed[1] + "project_id is malformed", malformed[0]
    requested = sanitize_project_id(requested_raw) if requested_raw else ""
    if requested_raw and not requested:
        return "", malformed[1] + "project_id is malformed", malformed[0]
    if own_raw and not own:
        return "", malformed[1] + "current project scope is malformed", malformed[0]
    if journal and not write:
        from ouroboros.tool_access_roots import scoped_read_actor

        reads_any = scoped_read_actor(ctx) in {"root", "place"}
    else:  # The workpad and project writes keep their existing authority.
        authority, _metadata = _scope_authority(ctx)
        reads_any = authority == "root" or (authority == "presence" and not write)
    if own and requested and requested != own:
        if write:
            return "", "⚠️ TOOL_FORBIDDEN: foreign project writes are refused; write only the current project", "ACCESS_BLOCKED"
        if not reads_any:
            return "", "⚠️ TOOL_FORBIDDEN: this actor may read only its current project", "ACCESS_BLOCKED"
        return requested, "", ""
    if requested and not own and not reads_any:
        return "", "⚠️ TOOL_FORBIDDEN: restricted actors may not access a foreign project", "ACCESS_BLOCKED"
    return own or requested, "", ""


def _resolve_project_id(ctx: ToolContext, explicit: Any, *, write: bool = False, journal: bool = True) -> tuple[str, str]:
    """``(project id, refusal text)``: ``_project_scope`` without the refusal's code."""
    pid, refusal, _code = _project_scope(ctx, explicit, write=write, journal=journal)
    return pid, refusal


def _authorized_project_id(ctx: ToolContext, explicit: Any) -> str:
    """Compatibility resolver for the current scope (read semantics)."""
    return _resolve_project_id(ctx, explicit, write=False)[0]


def journal_resource_read_refusal(ctx: ToolContext, target: pathlib.Path, *, data_roots=None) -> str:
    """Apply the typed reader's decision to either journal at its resolved store address.

    The store address is derived exactly as the producer writes it (one source for the
    prefix and leaf names), and the comparison with the addressed object uses one
    filesystem-identity rule, so a parent folder spelled differently (an alias, a
    case difference) still locates the same journal, while a physically separate
    copy outside the store never matches. An identity that cannot be observed is
    neither a match nor a confirmed difference: the remaining candidates are still
    compared, and only when no candidate matched while at least one comparison
    stayed unobservable does the guard refuse rather than decide. Bounded to the
    one addressed object; no tree walks."""
    if target.name.casefold() not in _JOURNAL_LEAVES:
        return ""
    from ouroboros.config import DATA_DIR
    from ouroboros.confined_files import same_store_object
    from ouroboros.project_facts import addressed_store_project_candidates
    from ouroboros.tools.core_secret_paths import runtime_data_roots

    roots = runtime_data_roots(ctx) if data_roots is None else data_roots
    unobservable = False
    for project in addressed_store_project_candidates(target):
        for data_root in roots:
            for reader in _READ_SOURCES.values():
                source = data_root / reader(project).relative_to(DATA_DIR)
                try:
                    same = same_store_object(target, source, strict=True)
                except OSError:  # an unobservable comparison is not a mismatch; a later candidate may still match
                    unobservable = True
                    continue
                if not same:
                    continue
                try:
                    return _project_scope(ctx, project, write=False)[1]
                except (OSError, ValueError, RuntimeError):
                    return "⚠️ TOOL_FORBIDDEN: this actor's project scope could not be resolved"
    if unobservable:
        return ("⚠️ TOOL_FORBIDDEN: this journal-shaped object's store identity could not be "
                "observed, so this actor's project scope cannot be applied to it")
    return ""


def _append_row(pid: str, row: Dict[str, Any]) -> bool:
    """Append one journal row and touch its project; ``False``, touching nothing, when the write was not confirmed:
    the row may then be missing, cut short or whole but for its line end, and the next row closes that line first.
    Each row waits for the log's append lock and is refused without it, so none lands inside one still being written."""
    try:
        if not append_jsonl(project_journal_path(pid), row, ensure_record_boundary=True, require_lock=True):
            return False
    except OSError:  # its folder or lock path could not be prepared, so nothing was appended
        log.warning("journal append not prepared for project %s", pid, exc_info=True)
        return False
    try:
        from ouroboros.config import DATA_DIR
        from ouroboros.projects_registry import touch_project

        # Registry lives on the CANONICAL data dir (like project_journal_path),
        # not a forked child drive — touching ctx.drive_root would scatter
        # stray projects.json files onto subagent worktrees.
        touch_project(pathlib.Path(DATA_DIR), pid)
    except Exception:
        log.debug("journal touch_project failed", exc_info=True)
    return True


def _journal_write(ctx: ToolContext, kind: str, text: str, project_id: str = "") -> str:
    pid, scope_error = _resolve_project_id(ctx, project_id, write=True)
    if scope_error:
        return scope_error + " (journal_write)"
    if not pid:
        return ("⚠️ TOOL_ARG_ERROR (journal_write): no project scope — this task is not "
                "project-scoped and no explicit project_id was given.")
    kind_norm = str(kind or "note").strip().lower()
    if kind_norm not in _JOURNAL_KINDS:
        return f"⚠️ TOOL_ARG_ERROR (journal_write): kind must be one of {_JOURNAL_KINDS}"
    body = str(text or "").strip()
    if not body:
        return "⚠️ TOOL_ARG_ERROR (journal_write): text is required"
    # The journal is durable cognitive memory — never silently slice a stored
    # entry. Reject over-limit writes (same contract as workpad_write) so the
    # agent shortens the milestone or moves detail to the workpad/knowledge.
    if len(body) > _MAX_TEXT_CHARS:
        return (f"⚠️ TOOL_ARG_ERROR (journal_write): entry exceeds {_MAX_TEXT_CHARS} chars "
                f"({len(body)}) — a journal entry is a milestone note; keep it short and "
                "move long detail to workpad_write or knowledge_write.")
    recorded = _append_row(pid, {
        "ts": utc_now_iso(),
        "kind": kind_norm,
        "text": body,
        "task_id": str(getattr(ctx, "task_id", "") or ""),
    })
    if not recorded:
        return (f"⚠️ TOOL_ERROR (journal_write): the append to journal[{pid}] was not confirmed, so the entry may be "
                f"missing, cut short or already there. Look with journal_read(project_id='{pid}') before writing it "
                "again; earlier entries are unchanged.")
    return f"OK: journal[{pid}] += {kind_norm} entry ({len(body)} chars)."


def append_journal_milestone(
    project_id: str, kind: str, text: str, task_id: str = "", extra: dict | None = None,
) -> bool:
    """Append a host milestone. Excess text stays available through the task's reader."""
    pid = sanitize_project_id(project_id)
    row = _milestone(pid, kind, text, task_id, extra)
    if not pid or not row:
        return False
    recorded = _append_row(pid, row)
    if not recorded:
        log.warning("append_journal_milestone: %s row not confirmed (project=%s, task=%s)", row["kind"], pid, task_id)
    return recorded


def _milestone(pid, kind, text, task_id="", extra=None):
    raw_kind = str(kind or "").strip().lower()
    kind_norm = raw_kind or "note"
    if kind_norm not in _JOURNAL_KINDS:
        # Fail LOUD but never LOSE the entry: an explicitly-passed unknown kind is a caller
        # bug worth surfacing, yet the milestone must still be durably recorded (as a note)
        # rather than silently dropped. (An omitted/empty kind defaults to note quietly.)
        log.warning(
            "append_journal_milestone: unknown kind %r recorded as 'note' (project=%s, task=%s)",
            raw_kind, pid, str(task_id or ""),
        )
        kind_norm = "note"
    body = str(text or "").strip()
    if not body:
        return False
    if len(body) > _MAX_TEXT_CHARS:
        keep = _MAX_TEXT_CHARS - 80
        body = body[:keep] + f"… [+{len(body) - keep} chars; full text in this task's task_results]"
    return {
        "ts": utc_now_iso(),
        "kind": kind_norm,
        "text": body,
        "task_id": str(task_id or ""),
        # Optional typed payload (e.g. the work-location row's path/sha facts);
        # the reserved row keys always win.
        **{k: v for k, v in dict(extra or {}).items()
           if k not in {"ts", "kind", "text", "task_id"}},
    }


def _record_work_location(project_id: str, task: dict, *, append=None) -> None:
    """Record off-registry workspaces so later tasks can find them. The optional revision is the preflight head."""
    meta = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    workspace = str(task.get("workspace_root") or meta.get("workspace_root") or "").strip()
    if not workspace:
        return
    registered = ""
    try:
        from ouroboros.config import DATA_DIR
        from ouroboros.projects_registry import get_project

        options = {"strict": True, "dialogue_facts": False} if append else {}
        root = task.get("budget_drive_root") if append else None
        registered = str((get_project(pathlib.Path(root or DATA_DIR), sanitize_project_id(project_id), **options)
                          or {}).get("working_dir") or "").strip()
    except Exception:
        if append:
            raise
        log.debug("work-location registry lookup failed", exc_info=True)
    try:
        same = bool(registered) and (
            pathlib.Path(registered).resolve(strict=False)
            == pathlib.Path(workspace).resolve(strict=False)
        )
    except (OSError, ValueError):
        same = registered == workspace
    if same:
        return
    preflight = meta.get("workspace_preflight") if isinstance(meta.get("workspace_preflight"), dict) else {}
    git = preflight.get("git") if isinstance(preflight.get("git"), dict) else {}
    sha = str(git.get("head") or "").strip()
    (append or append_journal_milestone)(
        project_id,
        "note",
        f"work lives at {workspace}" + (f" @ {sha}" if sha else ""),
        task_id=str(task.get("id") or ""),
        extra={"type": "work_location", "path": workspace, "sha": sha,
               "registered_working_dir": registered},
    )


def record_project_last_result(project_id: str, task_id: str, drive_root: Any) -> None:
    """A room turn and a pooled root both advance the room's pointer. A split result may still await copy-back."""
    if drive_root is None or not str(task_id or "").strip() or not str(project_id or "").strip():
        return
    try:
        from ouroboros.projects_registry import update_project

        update_project(drive_root, project_id, last_task_result_id=str(task_id))
    except Exception:
        log.debug("project last-task-result pointer update failed", exc_info=True)


def completion_note(axes: dict) -> tuple[str, str]:
    """The journal kind and execution word shared by a live finish and recovery."""
    from ouroboros.outcomes import EXECUTION_BEST_EFFORT, EXECUTION_OK

    status = str((axes.get("execution") or {}).get("status") or "unknown")
    return ("done" if status in (EXECUTION_OK, EXECUTION_BEST_EFFORT) else "blocked"), status


def record_task_finalization(
    project_id: str, task: dict, *, kind: str, exec_status: str,
    drive_root: Any = None,
) -> None:
    """A live completion is best effort per milestone. Only roots can be offered as predecessors."""
    is_root = not str(task.get("parent_task_id") or "").strip() and task.get("delegation_role") != "subagent"
    _finalization_notes(project_id, task, kind, exec_status, is_root)
    if is_root:
        record_project_last_result(project_id, str(task.get("id") or ""), drive_root)


def _finalization_notes(project_id, task, kind, exec_status, is_root, append=None):
    """Name the assignment by its title or first line and refer to the task for the complete source."""
    tid = str(task.get("id") or "")
    try:
        from ouroboros.projects_registry import task_presentation_name

        name = task_presentation_name(task, {"objective": task.get("text")}, fallback="")
        reader = (f" Result: get_task_result(task_id='{tid}'); assignment: "
                  f"get_task_result(task_id='{tid}', authority_fields=['objective'])." if tid else "")
        text = f"Task finished ({exec_status}){': ' + name if name else ''}.{reader}"
        (append or append_journal_milestone)(project_id, kind, text, task_id=tid)
    except Exception:
        if append:
            raise
        log.debug("project journal task-done entry failed", exc_info=True)
    try:
        _record_work_location(project_id, task, append=append)
    except Exception:
        if append:
            raise
        log.debug("project journal work-location entry failed", exc_info=True)
    if is_root:
        try:
            mirror_tree_coordination_to_journal(
                project_id, str(task.get("root_task_id") or tid), task_id=tid, append=append,
            )
        except Exception:
            if append:
                raise
            log.debug("project journal swarm-coordination mirror failed", exc_info=True)


def publish_project_letters(root, stored, letters):
    """Publish the placed root's notes and pointer under its terminal publication lock."""
    from ouroboros import store
    from ouroboros.obligations import PROJECT_LETTERS
    from ouroboros.projects_registry import update_project
    from ouroboros.task_custody import fence_publication

    tid, pid = stored["task_id"], letters["placement"]["project_id"]

    def save(position=None):
        nonlocal letters
        fence_publication()
        with store.open_store(root, write=True, wait_sec=0) as txn:
            if (txn.get_row(PROJECT_LETTERS, tid) != letters or
                    txn.row(tid, "status", "ts", "project_id") != (letters["status"], letters["ts"], pid)):
                raise store.StoreError("Project result changed during publication")
            if position is None:
                txn.delete_row(PROJECT_LETTERS, tid)
            else:
                letters = {**letters, "journal": position}
                txn.put_row(PROJECT_LETTERS, tid, letters)

    if not letters["direct"]:
        position = letters.get("journal")
        if position is None:
            rows = []

            def collect(*args, **kwargs):
                rows.append(_milestone(*args, **kwargs))

            kind, status = completion_note(stored.get("outcome_axes") or {})
            _finalization_notes(pid, {**stored, "id": tid, "budget_drive_root": root}, kind, status, True, collect)
        else:
            rows = position["rows"]  # even a changed folder or tree cannot change a started append
        from ouroboros.config import DATA_DIR
        path = pathlib.Path(root) / project_journal_path(pid).relative_to(DATA_DIR)
        _resume_journal(path, rows, position, save)
    fence_publication()
    update_project(root, pid, last_task_result_id=tid, recovered_result_at=letters["ts"], lock_wait_sec=0,
                   **({} if letters["direct"] else {"last_active_at": letters["ts"]}))
    save()


def _resume_journal(path, rows, position, save):
    """Save the exact adjacent rows and offset under the append lock before the first write.
    After an unconfirmed append, only this prefix can have landed. Another writer can
    append after it, so save a fresh offset for the remainder before continuing.
    """
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.utils import jsonl_append_lock_path

    path.parent.mkdir(parents=True, exist_ok=True)
    lock = jsonl_append_lock_path(path)
    fd = acquire_exclusive_file_lock(lock, timeout_sec=0, stale_sec=10.0, owner_aware_stale=True)
    if fd is None:
        raise TimeoutError("Project journal is busy")
    try:
        index = 0
        with path.open("a+b") as source:
            end = source.seek(0, 2)
            if position is not None:
                offset = position["offset"]
                if offset > end:
                    raise OSError("Project journal shorter than its saved position")
                source.seek(offset)
                for expected in rows:
                    line = source.readline()
                    if line == b"\n":  # append_jsonl closed an unfinished previous line
                        line = source.readline()
                    try:
                        if json.loads(line) != expected:
                            break
                    except ValueError:
                        break
                    index += 1
        if index < len(rows):
            save({"offset": end, "rows": rows[index:]})
            for row in rows[index:]:
                if not append_jsonl(path, row, ensure_record_boundary=True, lock_held=True):
                    raise OSError("Project journal append unconfirmed")
    finally:
        release_exclusive_file_lock(lock, fd)


_TREE_MIRROR_KINDS = {
    # task-tree ledger kind -> durable journal kind. Only the high-signal coordination
    # survives: attention beacons + interface contracts. The low-signal coordination
    # (fact/note/decision) and routine progress (milestone/partial_finding) are NOT
    # mirrored — the journal stays a curated durable record, not a tree echo.
    "blocker": "blocked",
    "question": "note",
    "interface_contract": "note",
    "contract": "note",
}


def _labelled_pieces(label: str, text: str) -> List[str]:
    """A note as journal-sized pieces with the label beside each piece's text (#6668 defect 16).
    The label in front used to take a long note over the journal's limit, so the generic
    over-limit guard sliced its end and pointed the reader at task_results, which does not
    hold a mirrored helper note. A short note stays one labelled row; a long one spans
    consecutive labelled rows, its end kept in the journal instead of lost behind a notice."""
    budget = max(64, _MAX_TEXT_CHARS - len(label))  # a pathological label degrades, never crashes the mirror
    if len(text) <= budget:
        return [label + text]
    return [label + text[start:start + budget] for start in range(0, len(text), budget)]


def mirror_tree_coordination_to_journal(project_id: str, root_id: str, task_id: str = "", *, append=None) -> None:
    """At root completion, preserve attention beacons and contracts before ledger retirement."""
    pid = sanitize_project_id(project_id)
    rid = str(root_id or "").strip()
    append = append or append_journal_milestone
    if not pid or not rid:
        return
    try:
        from ouroboros.task_tree_ledger import tree_ledger_rows
        rows = tree_ledger_rows(rid)
    except Exception:
        log.debug("Swarm mirror could not read ledger", exc_info=True)
        append(pid, "note", f"[swarm mirror gap] ({rid}): the coordination ledger "
                                 "could not be read at root completion; entries were not mirrored.", task_id=task_id)
        return
    for r in rows:
        kind = str(r.get("kind") or "").strip().lower()
        journal_kind = _TREE_MIRROR_KINDS.get(kind)
        if not journal_kind:
            continue
        text = str(r.get("text") or "").strip()
        if not text:
            continue
        who = str(r.get("role") or "") or str(r.get("task_id") or "")[:8]
        label = f"[swarm {kind}] ({who}): "
        for piece in _labelled_pieces(label, text):
            append(pid, journal_kind, piece, task_id=task_id)


@completed_local_read
def _journal_read(
    ctx: ToolContext,
    project_id: str = "",
    limit: int = 30,
    offset: int = 0,
    snapshot: str = "",
    source: str = "journal",
) -> str:
    source = "journal" if source in (None, "") else source  # an empty value asks for the default
    if not isinstance(source, str) or source not in _READ_SOURCES:
        return (f"⚠️ TOOL_ARG_ERROR (journal_read): source={source!r} is not one of "
                f"{sorted(_READ_SOURCES)}; omit it for the journal.")
    pid, scope_error = _resolve_project_id(ctx, project_id, write=False)
    if scope_error:
        return scope_error + " (journal_read)"
    if not pid:
        return ("⚠️ TOOL_ARG_ERROR (journal_read): no project scope — this task is not "
                "project-scoped and no explicit project_id was given.")
    try:
        take = max(1, min(int(limit or 30), 200))
    except (TypeError, ValueError):
        take = 30
    try:
        skip = max(0, int(offset or 0))
    except (TypeError, ValueError):
        skip = 0
    page = journal_page(_READ_SOURCES[source](pid), pid, source, take=take, skip=skip,
                        snapshot=str(snapshot or "").strip().lower())
    return page if not page.startswith("JOURNAL_READ_SNAPSHOT_CHANGED") else _publish_tool_result(ctx, ToolResult(
        status="error", code="TOOL_REPORTED_FAILURE", text=page))  # a refused cursor


def _workpad_page(ctx: ToolContext, project_id: Any = "") -> Tuple[str, Optional[bytes], str]:
    """``(project id, the page's exact bytes or None when it has none, refusal)``: one byte capture of the page,
    under its workpad scope, never translated or stripped."""
    pid, scope_error = _resolve_project_id(ctx, project_id, journal=False)
    if scope_error:
        return "", None, scope_error + " (workpad_read)"
    if not pid:
        return "", None, "⚠️ TOOL_ARG_ERROR (workpad_read): no project scope."
    path = project_workpad_path(pid)
    try:
        return pid, (path.read_bytes() if path.is_file() else None), ""
    except OSError as exc:
        return pid, None, f"⚠️ TOOL_ERROR (workpad_read): {exc}"


def _empty_workpad(pid: str) -> str:
    return f"(workpad for project {pid} is empty)"


@completed_local_read
def _workpad_read(ctx: ToolContext, project_id: str = "") -> str:
    pid, raw, refusal = _workpad_page(ctx, project_id)
    if refusal:
        return refusal
    if raw is None:
        return _empty_workpad(pid) + " workpad_write creates it; there is no revision yet."
    try:
        page = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return f"⚠️ TOOL_ERROR (workpad_read): the page is not UTF-8 ({exc.reason})"
    return (f"revision={hashlib.sha256(raw).hexdigest()} (project {pid}'s workpad, {len(page)} chars; the page "
            "follows exactly)\n\n" + page)


def _workpad_write(ctx: ToolContext, content: Optional[str] = None, project_id: str = "", mode: str = "overwrite",
                   expected_revision: Optional[str] = None, old_str: Optional[str] = None,
                   new_str: Optional[str] = None, edits: Optional[list] = None, version: Optional[str] = None,
                   reason: Optional[str] = "") -> str:
    """Write the project's page through the plain-text editor (``memory_texts``): overwrite, edit or revert, its
    history row first beside the page."""
    from ouroboros.memory_texts import workpad_source, write_text
    from ouroboros.tools.tool_result import ToolResult, _publish_tool_result

    pid, scope_error, code = _project_scope(ctx, project_id, write=True)
    if scope_error or not pid:
        return _publish_tool_result(ctx, ToolResult(
            status="blocked" if code == "ACCESS_BLOCKED" else "error", code=code or "TOOL_ARG_ERROR",
            text=(scope_error or "⚠️ TOOL_ARG_ERROR (workpad_write): no project scope.") + (
                " (workpad_write)" if scope_error else "")))
    metadata = getattr(ctx, "task_metadata", {}) or {}
    return write_text(ctx, workpad_source(pid), content=content, mode=mode, expected_revision=expected_revision,
                      old_str=old_str, new_str=new_str, edits=edits, version=version, reason=reason,
                      source_type=str((metadata if isinstance(metadata, dict) else {}).get("delegation_role") or "task"))


def _offered_work_name(metadata: Dict[str, Any], work_name: Any, turn: bool) -> Tuple[str, str, str]:
    """``(work id, cleaned name, "")``, ``("", "", why it is ignored)``, or all empty when none was offered. The work
    is the one this root's own admission recorded, so no caller can name another."""
    if not str(work_name or "").strip():
        return "", "", ""
    continuation = {} if turn else _admitted_continuation(metadata)
    if not continuation:
        return "", "", "only a Continue of existing work names it"
    from ouroboros.project_naming import continued_work_name

    name = continued_work_name(work_name)
    return (str(continuation["work_id"]), name, "") if name else ("", "", "it is empty after cleanup")


def _bound_project(root: Any, task_id: str) -> str:
    """This task's own durable Project binding; an unreadable registry binds nothing here."""
    from ouroboros.projects_registry import project_id_for_task

    try:
        return project_id_for_task(root, task_id, strict=True)
    except Exception:
        log.debug("focus project binding unreadable for %s", task_id, exc_info=True)
        return ""


def _update_focus(ctx: ToolContext, text: str, work_name: Any = "", source_ref: Any = None) -> str:
    """Publish one short authored focus onto this live root's existing records. ``source_ref`` is an older call's
    argument (``_hidden_legacy_params``): accepted, never read."""
    metadata = getattr(ctx, "task_metadata", {})
    metadata = metadata if isinstance(metadata, dict) else {}
    task_contract = getattr(ctx, "task_contract", {})
    task_contract = task_contract if isinstance(task_contract, dict) else {}
    task = {"metadata": metadata, "task_contract": task_contract,
            "_presence_turn": bool(getattr(ctx, "_presence_turn", False)),
            "_presence_origin": getattr(ctx, "_presence_origin", None)}
    authority, _ = _scope_authority(ctx)
    task_id = str(getattr(ctx, "task_id", "") or "").strip()
    canonical = _focus_root(ctx)
    # A live inline Presence speaker a move bound to a Project is that Project's work: its focus is
    # dated context there, never authority, a new principal or speech outside (``presence_turn_is_live``).
    inline = bool(authority == "presence" and is_presence_task(task) and task_id
                  and metadata.get("presence_event_identity") and not metadata.get("parent_task_id")
                  and _bound_project(canonical, task_id))
    if not inline and (authority != "root" or is_presence_task(task)) and not _place_work(ctx):
        return "⚠️ TOOL_FORBIDDEN (update_focus): only an independent project/root task may publish focus"
    if not task_id:
        return "⚠️ TOOL_ARG_ERROR (update_focus): task_id is required"
    from ouroboros.presence_runner import presence_turn_is_live
    from ouroboros.task_results import STATUS_RUNNING, load_task_result, write_task_result

    # The current carrier owns liveness; ``is_direct_chat`` keeps the origin after
    # continue_in_background hands the same work to the pool. A bound inline Presence
    # author is live by its own runner, never by the direct registry.
    direct = inline_execution(ctx) and not inline
    attempt_owner = metadata.get("_execution_owner")

    def _live(row: Dict[str, Any]) -> bool:
        """RUNNING and, for a pooled attempt, still the one the row names: a new attempt rebinds it."""
        recorded = row.get("execution_owner")
        superseded = (isinstance(attempt_owner, dict) and attempt_owner.get("kind") == "pooled"
                      and isinstance(recorded, dict) and recorded != attempt_owner)
        return str(row.get("status") or "") == STATUS_RUNNING and not superseded

    if inline and not presence_turn_is_live(task_id, drive_root=canonical):
        return "⚠️ FOCUS_TASK_NOT_LIVE (update_focus): the current Presence turn is no longer live"
    if direct:
        try:
            from supervisor.workers import direct_chat_turn
            if direct_chat_turn(task_id) is None:
                return "⚠️ FOCUS_TASK_NOT_LIVE (update_focus): the current direct turn is no longer live"
        except Exception:
            return "⚠️ FOCUS_TASK_NOT_LIVE (update_focus): the current direct turn is no longer live"
    else:
        current = load_task_result(canonical, task_id)
        if isinstance(current, dict) and not _live(current):
            return "⚠️ FOCUS_TASK_NOT_LIVE (update_focus): the current task is no longer live"
    try:
        focus = normalize_focus(text, task_id=task_id)
    except ValueError as exc:
        return f"⚠️ TOOL_ARG_ERROR (update_focus): {exc}. Nothing was published; an earlier line stays as it was."

    def _project(current: Dict[str, Any], fields: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not _live(current):
            return None
        prior = current.get("focus")
        if prior:
            from ouroboros.focus import compact_focus
            prior_focus = compact_focus(prior)
            if prior_focus and str(prior_focus.get("authored_at") or "") >= str(focus.get("authored_at") or ""):
                return None
        return fields

    work_id, offered, naming_refused = _offered_work_name(metadata, work_name, direct or inline)
    named = ""

    def _claim_name(txn: Any, _current: Dict[str, Any], document: Dict[str, Any]) -> Dict[str, Any]:
        """The focus write ``_project`` just accepted for the live attempt and the name land in one transaction."""
        nonlocal named, naming_refused
        from ouroboros.project_naming import adopt_continued_work_name

        named, naming_refused = adopt_continued_work_name(txn, work_id, offered)
        return {**document, "suggested_name": f"{CONTINUE_TITLE_PREFIX}{named[:80]}"} if named else document

    # A direct turn is owned by the live ingress actor rather than the queue.
    # Hold its existing admission lock across the liveness check and the locked
    # result write, then require the same actor projection to accept the stamp.
    lock = getattr(ctx, "owner_message_admission_lock", None) if direct or inline else None
    guard = lock if lock is not None else nullcontext()
    try:
        with guard:
            if direct:
                from supervisor.workers import direct_chat_turn, stamp_direct_chat_turn
                if direct_chat_turn(task_id) is None:
                    return "⚠️ FOCUS_TASK_NOT_LIVE (update_focus): the current direct turn is no longer live"
            if inline and not presence_turn_is_live(task_id, drive_root=canonical):
                return "⚠️ FOCUS_TASK_NOT_LIVE (update_focus): the current Presence turn is no longer live"
            current = load_task_result(canonical, task_id)
            if not isinstance(current, dict) or not _live(current):
                return "⚠️ FOCUS_TASK_NOT_LIVE (update_focus): the current task is no longer live"
            stored = write_task_result(canonical, task_id, STATUS_RUNNING, focus=focus, _field_projector=_project,
                                       _last_word=_claim_name if offered else None)
            if not isinstance(stored, dict) or not _live(stored):
                return "⚠️ FOCUS_TASK_NOT_LIVE (update_focus): the current task is no longer live"
            if stored.get("focus") != focus:
                return "⚠️ FOCUS_STALE (update_focus): a newer focus already exists"
            if direct:
                if not stamp_direct_chat_turn(task_id, focus=focus):
                    return "⚠️ FOCUS_PROJECTION_UNAVAILABLE (update_focus): the direct turn projection rejected the focus"
    except Exception:
        log.debug("focus persistence failed", exc_info=True)
        return "⚠️ TOOL_ERROR (update_focus): live focus could not be persisted"
    event_queue = getattr(ctx, "event_queue", None)
    if event_queue is not None:
        try:
            event_queue.put_nowait({"type": "task_focus_updated", "task_id": task_id, "focus": focus})
        except Exception:
            log.debug("focus projection event failed", exc_info=True)
            # The durable task-result write succeeded, but the fast projection
            # notification did not.  Do not claim a fully published update:
            # callers may retry, while peer_roster independently reconciles
            # the durable carrier on its next read.
            return ("⚠️ FOCUS_PROJECTION_UNAVAILABLE (update_focus): focus was stored, "
                    "but the live projection notification could not be queued")
        if named:  # the first record's card and this one's, where either is open; a reload reads the records
            for target, shown in ((work_id, named), (task_id, str(stored.get("suggested_name") or ""))):
                try:  # the work's name is now its authored title, so its card never shows a closing line for it
                    event_queue.put_nowait({"type": "task_named", "task_id": target, "suggested_name": shown,
                                            **({"title": named} if target == work_id else {})})
                except Exception:
                    log.debug("work name event failed for %s", target, exc_info=True)
    receipt = f"OK: focus[{task_id}] updated (authored_at={focus['authored_at']})."
    if named:
        return f"{receipt} Work name set: {named!r}."
    return f"{receipt} work_name ignored: {naming_refused}." if naming_refused else receipt


setattr(_update_focus, "_hidden_legacy_params", ("source_ref",))


def get_tools() -> List[ToolEntry]:
    common = {
        "project_id": {
            "type": "string",
            "description": "Explicit project id (defaults to the current task's project scope).",
            "default": "",
        },
    }
    return [
        ToolEntry(
            "update_focus",
            {
                "name": "update_focus",
                "description": (
                    "Optionally publish one short line about this live root's work, the place for routine "
                    "progress. Your context facts repeat "
                    "its dated text as working thought, never an owner directive; revise it when your focus changes. "
                    "OTHER live roots see it, and the owner reads it under the work's name, while this task is "
                    "unsettled (waits included), until replaced; "
                    "after settlement it is history. It is task-scoped, not a project-level record; "
                    "journal/workpad writes do not publish it and nothing refreshes it."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "Short focus text (<=280 chars)."},
                        "work_name": {"type": "string", "description": (
                            "Only when your Continue work order says the work has no name yet: a short name of its "
                            "subject that stays across Continues, never its status. The answer says if it was taken.")},
                    },
                    "required": ["text"],
                },
            },
            _update_focus,
            timeout_sec=15,
        ),
        ToolEntry(
            "journal_write",
            {
                "name": "journal_write",
                "description": (
                    "Append a milestone entry to the current project's durable journal, the "
                    "project's long-term memory of its progress: it survives restarts, and later work here starts "
                    "with its latest entries in view. Writing it sends nobody a message."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "kind": {"type": "string", "enum": list(_JOURNAL_KINDS)},
                        "text": {"type": "string", "description": "Milestone text (<=4000 chars)."},
                        **common,
                    },
                    "required": ["kind", "text"],
                },
            },
            lambda ctx, kind, text, project_id="": _journal_write(ctx, kind, text, project_id),
            timeout_sec=15,
        ),
        ToolEntry(
            "journal_read",
            {
                "name": "journal_read",
                "description": (
                    "Read the tail of the current project's journal (newest last). source='reflections' "
                    "pages the project's reflection log instead: dated rows earlier versions' automatic "
                    "post-task reviews wrote, and late review settlements, each whole."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "source": {
                            "type": "string",
                            "enum": sorted(_READ_SOURCES),
                            "default": "journal",
                            "description": "journal (default) or reflections.",
                        },
                        "limit": {"type": "integer", "default": 30, "description": "Max entries (<=200)."},
                        "offset": {
                            "type": "integer",
                            "default": 0,
                            "description": "Number of newer entries already consumed.",
                        },
                        "snapshot": {
                            "type": "string",
                            "default": "",
                            "description": "Stable cursor returned by the preceding page.",
                        },
                        **common,
                    },
                },
            },
            lambda ctx, limit=30, offset=0, snapshot="", project_id="", source="journal": _journal_read(
                ctx, project_id, limit, offset, snapshot, source,
            ),
            timeout_sec=15,
        ),
        ToolEntry(
            "workpad_read",
            {
                "name": "workpad_read",
                "description": ("Read the current project's free-form workpad page exactly, after its revision "
                                "line (expected_revision for workpad_write). Its earlier versions: "
                                "memory_read(source='workpad')."),
                "parameters": {"type": "object", "properties": dict(common)},
            },
            lambda ctx, project_id="": _workpad_read(ctx, project_id),
            timeout_sec=15,
        ),
        ToolEntry(
            "workpad_write",
            {
                "name": "workpad_write",
                "description": (
                    "Write the current project's workpad: first what the matter is for, in my human's words where "
                    "given, then plans, links and state (durable facts "
                    "belong in knowledge_write, history in journal_write). Change parts with mode='edit': "
                    "edits=[{old_str, new_str}, ...] (or one old_str with content), each old_str exact text found "
                    "once in the revision I read, all or none; mode='overwrite' (default) replaces the whole page "
                    "with content; mode='revert' puts back version=<revision>. expected_revision (shown under the "
                    "resident page and by workpad_read) is required for edit and revert; an overwrite without it "
                    "still lands, and replacing a version this task did not write answers with a warning. A stale "
                    "revision writes nothing and returns what changed since. reason is kept in the page's history. "
                    "The receipt states the page's size (it enters every request of its project whole), what it "
                    "replaced and the calls that read it (memory_read(source='workpad:<project id>', version=...)) "
                    "and put it back."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        **edit_properties(
                            "page", "The current revision (under the resident page, workpad_read's, a receipt's "
                            "or refusal's); empty creates a missing page only."),
                        **common,
                    },
                    "required": [],
                },
            },
            lambda ctx, content=None, project_id="", mode="overwrite", expected_revision=None, old_str=None,
            new_str=None, edits=None, version=None, reason="": _workpad_write(
                ctx, content, project_id, mode, expected_revision, old_str, new_str, edits, version, reason),
            timeout_sec=15,
        ),
    ]


__all__ = ["get_tools", "journal_tail_digest"]
