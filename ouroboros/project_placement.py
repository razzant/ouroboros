"""Move one work's room now, and its execution resources at readmission.

The immutable binding owns placement. Queue rows own writer leases; changing a
running row cannot acquire a lease and must never change its folder underneath it.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic
from typing import Any, Callable

log = logging.getLogger(__name__)

# Q owns these transient facts. A move invalidates just its id in the readers whose off-Q observation can
# precede its commit, even if a same-id row replaces the one that was queued. No revision or historical index.
_PLACING: set = set()
_READERS: dict = {}
_READ = ContextVar("placement_read", default=None)

# A restored mount need not change the Project registry. Reprobe off Q, not on every tick or new chat admission.
_PREPARING_RETRY_SEC = 2.0
PROJECT_FOLDER_WAIT_LABEL = "Waiting for the Project folder"


@contextmanager
def placement_read(drive_root: Any, *, fresh: bool = False):
    """Enrol before reading bindings off Q; nested reuse inherits the same invalidations."""
    from supervisor.queue import _queue_lock

    root = str(drive_root)
    prior = _READ.get()
    if not fresh and prior is not None and prior[0] == root:
        yield
        return
    read = (root, set())
    with _queue_lock:
        _READERS[id(read)] = read
    token = _READ.set(read)
    try:
        yield
    finally:
        _READ.reset(token)
        with _queue_lock:
            _READERS.pop(id(read), None)


def placement_blocked(drive_root: Any, task: dict) -> bool:
    """Under Q: only this task's physical launch waits for a move or a later binding read."""
    root, task_id = str(drive_root), str(task.get("id") or "")
    read = _READ.get()
    return ((root, task_id) in _PLACING
            or read is not None and read[0] == root and task_id in read[1])


def _finish_placement(key: tuple) -> None:
    """Under Q, even an uncertain store outcome retires old observations, never replays a bind."""
    for root, changed in _READERS.values():
        if root == key[0]:
            changed.add(key[1])
    _PLACING.discard(key)


def submit_project_write(job: Callable[[], None], *, on_stopped: Callable[[], None] | None = None) -> bool:
    """Run a host Project write without blocking event delivery or the physical dispatch lane."""
    from supervisor.workspace_preparation import PROJECT_WRITE_LANE, current_generation

    generation = current_generation()
    if generation is not None:
        def while_current():
            if current_generation() is generation and not generation.closed():
                job()
            elif on_stopped is not None:
                on_stopped()

        return not generation.closed() and generation.submit(while_current, PROJECT_WRITE_LANE)
    from threading import Thread

    try:  # a standalone host may not have armed a pool generation
        Thread(target=job, name=PROJECT_WRITE_LANE, daemon=True).start()
    except RuntimeError:
        return False
    return True


# The one sentence of each typed refusal that leaves the work in Main: the 409 ``error`` the card's toast shows as
# written (``work_portal.js`` only picks its translation key), so client and server never carry two texts.
NAMING_REFUSALS = {
    "project_name_source_unavailable": "This work couldn't be named automatically, so it stayed in Main.",
    "project_name_unavailable": "The naming model gave no title, so the work stayed in Main. "
                                "Press Turn into project to try again.",
    "project_naming_route_unavailable": "The model that names projects has no usable connection, so the work stayed in "
                                        "Main. Check Light in Settings › Models, then press Turn into project to try again.",
    "project_naming_route_confirmation": "The naming model's connection is a private server awaiting your confirmation, "
                                         "so the work stayed in Main. Confirm the connection in "
                                         "Settings › Accounts and keys, then press Turn into project.",
    "project_naming_route_upgrade": "The naming model's local server is too old to keep the whole conversation, so the "
                                    "work stayed in Main. Update that server, then press Turn into project.",
    "project_naming_route_engine_scope": "The naming model's server engine is not confirmed for Light's jobs, so nothing "
                                         "was sent there and the work stayed in Main. Confirm Light for that engine in "
                                         "Settings › Claudexor engines, then press Turn into project.",
    "continuation_pending": "This Continue is still being admitted, so it stayed in Main. "
                            "Press Turn into project again in a moment.",
    "continuation_family_too_long": "This work couldn't be named automatically, so it stayed in Main.",
}


def _work_binding(drive_root: Any, task_id: str, episodes: tuple[str, ...] = ()) -> dict:
    from ouroboros.projects_registry import project_binding_for_task

    for tid in (task_id, *episodes):
        if binding := project_binding_for_task(drive_root, tid, strict=True):
            return binding
    return {}


def conversion_destination(task_id: str, requested: str = "", *, named: bool = False) -> tuple[str, bool]:
    """``(project_id, default)``: the room id a work's conversion uses and whether it is the work's own default.

    The server owns the default: ``task-<task_id>`` while that already is a valid id (the established short
    default), else a bounded id derived from the whole task id, so a long Continue episode id has one stable
    destination. No ``id`` (the canonical request) or the default itself is default (it may join the work's room), and
    so is the id older browsers sent with no ``name``: truncated and lowercased, it can name another work's room, so
    the whole-id default replaces it. Any other id, or that older id beside a ``name``, is the caller's explicit
    destination, kept as sent. A task bound already keeps its binding whatever the destination."""
    import hashlib
    import re

    from ouroboros.project_facts import explicit_project_id_ok, sanitize_project_id

    short = f"task-{task_id}"
    default = short if explicit_project_id_ok(short) else (
        f"{sanitize_project_id(short)[:51].rstrip('-.')}-{hashlib.sha256(task_id.encode('utf-8')).hexdigest()[:12]}")
    seed = re.sub(r"^-+|-+$", "", re.sub(r"[^a-z0-9_.-]+", "-", task_id.lower()))
    older = (f"task-{seed}" if seed else "")[:64]  # the id older browsers sent, without a name, for a task id
    own = not requested or requested == default or (requested == older and not named)
    return (default if own else requested), own


def placement_basis(drive_root: Any, task_id: str, project_id: str, *, episodes: tuple[str, ...] = (),
                    name: str = "") -> dict:
    """Capture the destination before transport or asynchronous project naming."""
    from ouroboros.projects_registry import project_admission_view

    bound = _work_binding(drive_root, task_id, episodes).get("project_id")
    if not bound and not project_id and name:
        from ouroboros.project_admission import named_project_view

        return named_project_view(drive_root, name)
    return project_admission_view(drive_root, bound or project_id, allow_unregistered=not bound)


def is_main_room_record(record: Any, *, drive_root: Any = None, project_chat_ids: Any = ()) -> bool | None:
    """True when ``record`` lives in canonical Main (Web chat 1, non-reserved owner room, or
    colliding Telegram DM not addressed to the Project); False for Project/Place/hidden/A2A rooms."""
    from collections.abc import Mapping
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.dialogue_store import OWNER_ROOMS

    chat = record.get("chat_id") if isinstance(record, Mapping) else None
    if not isinstance(chat, int) or isinstance(chat, bool):
        return None
    if chat == WEB_UI_CHAT_ID:
        return True
    if not OWNER_ROOMS[0] <= chat <= OWNER_ROOMS[1]:
        return False
    if chat not in project_chat_ids:
        return True
    if drive_root is None:
        return False
    from ouroboros.main_room_state import _is_colliding_telegram_dm_task

    meta = record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {}
    return _is_colliding_telegram_dm_task(
        drive_root, chat, meta.get("source") or record.get("source"),
        meta.get("client_message_id") or record.get("client_message_id"),
        meta.get("reply_to") or record.get("reply_to"),
        record.get("origin_message_ref") or meta.get("origin_message_ref"),
        frozenset(project_chat_ids),
    )


def convertible_to_project(
    record: Any, *, main_room: bool | None = None, bound: bool = False, drive_root: Any = None,
    check_binding: bool = True, strict: bool = False,
) -> bool:
    """Single server truth for the Main card's 1-click ``Turn into project`` control (and row menu).

    True iff ``record`` is an unbound Main root that is not a Place/Presence turn, own-clock/focus
    wake, or scheduled run, AND positively holds a 1-click naming source matching ``_prepare_conversion``
    (explicit ``title``, matched ``model_coined_name``, valid ``origin_message_ref``, or API admission;
    for a verified Continue successor when ``drive_root`` is supplied, Episode 1's naming authority).
    A strict display read propagates proof failures so they cannot be retained as a negative observation.
    """
    from collections.abc import Mapping

    if bound or main_room is False or not isinstance(record, Mapping):
        return False
    metadata = record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {}
    if (str(record.get("delegation_role") or metadata.get("delegation_role") or "").strip().lower() == "subagent"
            or record.get("parent_task_id") or metadata.get("parent_task_id") or record.get("subagent_task_id")):
        return False
    if record.get("project_id") or metadata.get("project_id"):
        return False
    chat = record.get("chat_id")
    if main_room is None and isinstance(chat, int) and not isinstance(chat, bool) and chat <= 0:
        return False
    from ouroboros.consciousness_authority import is_focus_wake, is_own_clock_wake
    from ouroboros.dialogue_provenance import is_presence_task
    from ouroboros.project_dialogue import owner_message_ref_is_valid
    from ouroboros.project_naming import CONTINUE_TITLE_PREFIX
    from ouroboros.projects_registry import PROJECT_NAME_MAX
    from ouroboros.subagent_messages import place_origin
    from ouroboros.task_finalization import schedule_report_run

    if (record.get("place_origin") or place_origin(metadata) or place_origin(record)
            or is_presence_task(record) or is_presence_task({"metadata": metadata})):
        return False
    if (is_own_clock_wake(metadata) or is_focus_wake(metadata)
            or schedule_report_run(record) or metadata.get("schedule_occurrence") or record.get("schedule_name")):
        return False
    task_id = str(record.get("task_id") or record.get("id") or "").strip()
    is_continuation = bool(metadata.get("continuation") or record.get("continuation_admission"))
    if task_id and drive_root is not None:
        try:
            if check_binding:
                seen_ids: set[str] = set()
                for cand in (task_id, record.get("parent_task_id"), record.get("root_task_id"), record.get("original_task_id")):
                    cid = str(cand or "").strip()
                    if cid and cid not in seen_ids:
                        seen_ids.add(cid)
                        if _work_binding(drive_root, cid).get("project_id"):
                            return False
            if is_continuation or record.get("continued_by"):
                from supervisor.continuation_admission import verified_work_episodes

                episodes = verified_work_episodes(drive_root, task_id, strict=strict)
                if len(episodes) > 1 and _work_binding(drive_root, task_id, episodes).get("project_id"):
                    return False
                if episodes and episodes[0] != task_id:
                    from ouroboros.task_results import load_task_result

                    first_rec = load_task_result(drive_root, episodes[0], strict=strict)
                    if isinstance(first_rec, Mapping):
                        return convertible_to_project(first_rec, main_room=main_room, bound=bound)
                    return False
        except Exception:
            if strict:
                raise
            return False
    title = record.get("title")
    if (isinstance(title, str) and title.strip() and len(title.strip()) <= PROJECT_NAME_MAX
            and not (is_continuation and title.lstrip().startswith(CONTINUE_TITLE_PREFIX))):
        return True
    coined = record.get("model_coined_name")
    if (isinstance(coined, str) and coined.strip() and len(coined.strip()) <= PROJECT_NAME_MAX
            and coined == record.get("suggested_name")):
        return True
    ref = record.get("origin_message_ref") or metadata.get("origin_message_ref")
    if owner_message_ref_is_valid(ref):
        snap = metadata.get("origin_message_snapshot")
        if isinstance(snap, Mapping) and snap.get("placeholder_text"):
            from ouroboros.chat_uploads import stored_refs

            return any(
                item.get("name") and (item.get("upload") or item.get("sha256")) and not item.get("unavailable")
                for item in stored_refs(snap.get("attachments"))
            )
        return True
    api_receipt = record.get("api_admission") if "api_admission" in record else metadata.get("api_admission")
    if api_receipt is not None:
        return isinstance(api_receipt, Mapping) and api_receipt.get("status") == "accepted"
    if (metadata.get("work_kind") == "owner"
            and (record.get("_admission_token") or metadata.get("source") == "api_task")):
        return True
    return False


def had_main_delivery(record: Any) -> bool:
    """True when ``record`` holds direct or historical evidence of a Main message or published Main quiz."""
    from collections.abc import Mapping

    if not isinstance(record, Mapping):
        return False
    if record.get("main_message_sent") is True:
        return True
    contacts = record.get("owner_contacts")
    if isinstance(contacts, Mapping):
        for entry in contacts.values():
            if isinstance(entry, Mapping) and entry.get("registration_refused") is not True:
                return True
    quizzes = record.get("owner_quiz")
    if isinstance(quizzes, Mapping):
        for block in quizzes.values():
            if not isinstance(block, Mapping):
                continue
            pub = block.get("publication_chat_id")
            if ((pub == 1 or (block.get("presence_contact") and pub in (None, 1)))
                    and str(block.get("state") or "") in {"open", "answered", "closed", "expired_terminal"}):
                return True
    return False


_had_main_delivery = had_main_delivery


def card_role_meta(
    record: Any, *, main_room: bool | None = None, bound: bool = False, drive_root: Any = None,
    check_binding: bool = True,
) -> dict:
    """Read-time card facts projected onto history rows and live frames beside ``initiator_meta``."""
    if not isinstance(record, dict):
        return {}
    facts: dict = {
        "convertible_to_project": convertible_to_project(
            record, main_room=main_room, bound=bound, drive_root=drive_root, check_binding=check_binding,
        )
    }
    if had_main_delivery(record):
        facts["main_message_sent"] = True
    return facts


def live_card_origin_meta(task: Any = None, metadata: Any = None) -> dict:
    """Immutable origin/schedule facts plus live-only ``convertible_to_project`` for first narration/tool frames.

    Emits ``convertible_to_project`` only when definitively known from task/metadata (never guessing ``False``
    for untitled direct Main turns or ``True`` for unverified non-Web rooms); ``message_bus.send_with_budget``
    strips ``convertible_to_project`` before persisting rows to disk.
    """
    from collections.abc import Mapping
    from ouroboros.consciousness_authority import is_focus_wake, is_own_clock_wake
    from ouroboros.dialogue_provenance import is_presence_task
    from ouroboros.subagent_messages import initiator_meta, place_origin
    from ouroboros.task_finalization import schedule_report_run

    tmap = dict(task) if isinstance(task, Mapping) else {}
    tmeta = tmap.get("metadata") if isinstance(tmap.get("metadata"), Mapping) else {}
    mmap = {**tmeta, **(dict(metadata) if isinstance(metadata, Mapping) else {})}
    merged = {**tmap, "metadata": mmap}
    out = dict(initiator_meta(merged))
    sched = str(merged.get("schedule_name") or mmap.get("schedule_name") or "").strip()
    if sched:
        out["schedule_name"] = sched
    bound = bool(merged.get("project_id") or mmap.get("project_id"))
    subagent = bool(
        str(merged.get("delegation_role") or mmap.get("delegation_role") or "").strip().lower() == "subagent"
        or merged.get("parent_task_id") or mmap.get("parent_task_id") or merged.get("subagent_task_id")
    )
    definitely_non_convertible = (
        bound or subagent or bool(out.get("place_origin")) or bool(place_origin(mmap))
        or is_presence_task(merged) or is_presence_task({"metadata": mmap})
        or is_own_clock_wake(mmap) or is_focus_wake(mmap)
        or schedule_report_run(merged) or bool(mmap.get("schedule_occurrence")) or bool(sched)
    )
    if definitely_non_convertible:
        out["convertible_to_project"] = False
    else:
        chat = merged.get("chat_id")
        web_or_unscoped = chat is None or (isinstance(chat, int) and not isinstance(chat, bool) and chat == 1)
        if web_or_unscoped and convertible_to_project(merged, main_room=True, bound=False):
            out["convertible_to_project"] = True
    return out


def move_task_to_project(drive_root: Any, task_id: str, project_id: str, *, name: str = "",
                         origin: dict, basis: dict, running: Any, pending: Any,
                         initiated_by: str = "mind", automatic_name: bool = False,
                         naming_refusal: str = "", adopt_work_room: bool = False, settings: dict | None = None,
                         chosen_from: str = "") -> dict:
    """The mind and owner button share this binding-first placement transaction. ``settings``: ``create_project``'s;
    ``chosen_from``: the name that chose the room, for a work that has none yet; the registry compares it again."""
    from ouroboros.projects_registry import origin_claim_lock
    from ouroboros.project_lease import mark_task_project
    from supervisor.queue import _queue_lock, persist_queue_snapshot

    from ouroboros.store_bindings import prepare

    prepare(drive_root)  # the bindings' schema and any first-touch import, before Q and the registry lock
    with origin_claim_lock():
        episodes = ()
        if adopt_work_room and not _work_binding(drive_root, task_id):
            from supervisor.continuation_admission import verified_work_episodes

            # Read task records off Q. Other conversions serialize here, so a newly
            # bound sibling wins even if this request prepared before it was admitted.
            try:
                episodes = verified_work_episodes(drive_root, task_id)
            except ValueError as exc:
                naming_refusal = getattr(exc, "reason", "project_name_source_unavailable")
        key = (str(drive_root), task_id)
        with _queue_lock:
            _PLACING.add(key)
        dirty = False
        try:
            project, binding, bound, renamed, pid = _place(
                drive_root, task_id, project_id, name, origin, basis, initiated_by, automatic_name,
                naming_refusal, episodes, settings, chosen_from)
            # Keep the handoff fenced until the *current* Preparing row has its tuple, or its own retry owns it.
            # A row can enter or be replaced while the registry write or resource validation is in flight.
            while True:
                with _queue_lock:
                    seed = _unstarted_turn(running, task_id)
                    if seed is None or not binding.get("placement_admission"):
                        dirty = mark_task_project(running, pending, task_id, pid, authority="binding", project=project,
                                                  bound_at=binding.get("bound_at"))
                        _finish_placement(key)
                        break
                    original = seed["task"]
                    if applied_placement(original) == binding["bound_at"]:
                        _finish_placement(key)
                        break  # repeating a placement never re-admits a tuple this attempt already owns
                    seed_input = {**original, "metadata": dict(original.get("metadata") or {})}
                try:
                    turn = _prepare_current_turn(drive_root, seed_input, binding)
                except (OSError, ValueError, RuntimeError) as exc:
                    log.warning("Placement of %s committed; its Preparing row still needs readmission", task_id,
                                exc_info=True)
                    turn, failure = None, exc
                with _queue_lock:
                    if _unstarted_turn(running, task_id) is not seed or seed["task"] is not original:
                        continue
                    if int(seed.get("attempt") or 1) > 1:
                        seed["_unpublished"] = True  # an earlier crash-retry barrier saved the pre-move tuple
                    if turn is None:
                        seed["_placement_retry"] = binding["bound_at"]
                        seed["_placement_retry_after"] = monotonic() + _PREPARING_RETRY_SEC
                        _note_folder_wait(seed, failure)
                    else:
                        _apply_placement(original, binding, *turn)
                        _clear_placement_retry(seed)
                    dirty = True
                    _finish_placement(key)
                    break
        finally:
            with _queue_lock:
                if key in _PLACING:
                    _finish_placement(key)
    if dirty:
        try:
            persist_queue_snapshot(reason="project_placement")
        except Exception:
            log.warning("Placement committed; queue snapshot write failed", exc_info=True)
    from ouroboros.project_handoff import enqueue_project_handoff, handoff_identity

    receipt = enqueue_project_handoff(drive_root, task_id, source_ref=origin.get("ref"))
    if project.get("created") and initiated_by == "mind":
        from ouroboros.project_dialogue import announce_project_started

        announce_project_started(drive_root, project, task_id)
    try:
        from supervisor.message_bus import get_bridge

        get_bridge().broadcast({"type": "projects_changed", "project_id": pid, "chat_id": project.get("chat_id")})
    except Exception:
        log.debug("Placement committed; live project notification unavailable", exc_info=True)
    return {"status": "delivered", "project_id": pid, "chat_id": project.get("chat_id"),
            "reason": "renamed" if renamed else ("created" if project.get("created") else "attached"),
            "project": project, "binding": binding, "adopted": bool(bound),
            "handoff_receipt": receipt, "handoff_id": handoff_identity(pid, task_id, origin.get("ref"))}


def _stored_title(name: str) -> str:
    """Shorten a title for a bound rename or creation by explicit id."""
    from ouroboros.project_naming import clean_model_title
    from ouroboros.projects_registry import PROJECT_NAME_MAX

    if len(name) <= PROJECT_NAME_MAX:
        return name
    return clean_model_title(name, max_len=PROJECT_NAME_MAX) or name[:PROJECT_NAME_MAX]


def _place(drive_root, task_id, project_id, name, origin, basis, initiated_by, automatic_name, naming_refusal, episodes,
           settings, chosen_from):
    """Order room/binding writes under the origin lock; never hold Q through this transaction."""
    from ouroboros.project_facts import active_project_name_key, has_project_name_fallback, project_name_key
    from ouroboros.projects_registry import (
        PROJECT_NAME_MAX, _validated_origin, bind_task_to_project, create_project, get_project, project_chat_id,
        project_admission_basis, project_admission_guard, update_project,
    )

    winner = _work_binding(drive_root, task_id, episodes)
    bound = winner.get("project_id") or ""
    pid = bound or project_id
    adopting = bool(automatic_name and bound and (basis.get("project_id") != pid or basis["project"] is None))
    if adopting and winner.get("task_id") == task_id and winner.get("placement_admission"):
        # This exact task bound meanwhile: what its binding admitted is the basis, so the guard still refuses a room
        # changed since, and a fresh read never stands in for that admission.
        basis = winner["placement_admission"]
    elif basis.get("project_id") != pid or adopting:
        # A verified sibling's room, joined now: its fence is read fresh here, under the placement lock, and the final
        # guard honors any later change or deletion. Its own ``placement_admission`` is that binding's history.
        basis = placement_basis(drive_root, task_id, pid, episodes=episodes)
    _validated_origin(origin, (basis.get("project") or {}).get("chat_id", project_chat_id(pid)))
    renamed = False
    if bound:
        with project_admission_guard(drive_root, basis):
            project = get_project(drive_root, bound, strict=True)
            if not automatic_name and name:
                retry = len(name) > PROJECT_NAME_MAX and project_name_key(name) == active_project_name_key(project)
                name = _stored_title(name)
                # Explicitly naming the fallback makes it a real name, even when its text stays the same.
                renamed = not retry and (name != project.get("name") or has_project_name_fallback(project))
            if renamed:
                project = update_project(drive_root, bound, name=name)
    else:
        if naming_refusal and basis["project"] is None:
            from ouroboros.project_admission import ProjectAdmissionError

            raise ProjectAdmissionError(naming_refusal, NAMING_REFUSALS.get(naming_refusal, naming_refusal))
        project = create_project(drive_root, pid, name=name if chosen_from else _stored_title(name), origin=initiated_by,
                                 admission_basis=basis, chosen_from=chosen_from, settings=settings)
        if basis["project"] is None:
            basis = project_admission_basis(pid, project)
    binding = bind_task_to_project(drive_root, task_id, pid, project.get("chat_id"), origin=origin,
                                   admission_basis=basis, execution_readmission=True,
                                   chosen_from="" if bound else chosen_from)
    return project, binding, bound, renamed, pid


def _unstarted_turn(running: Any, task_id: str) -> dict | None:
    from ouroboros.task_carrier import LANE_CONVERSATION

    meta = running.get(task_id) if hasattr(running, "get") else None
    return (meta if meta and meta.get("lane") == LANE_CONVERSATION and meta.get("worker_id") is None
            and not meta.get("_inline_bind") and not meta.get("_terminal_file_recovery") else None)


def _prepare_moved_turn(drive_root: Any, task: dict, project: dict) -> tuple:
    """Resolve the committed move's resource off Q, before handing the unstarted turn to a carrier."""
    from ouroboros.workspace_admission import WorkspaceRootError, validate_project_workspace
    from supervisor import workers

    pinned, body = keeps_own_resource(drive_root, task)
    workspace = {"root": str(task.get("workspace_root") or ""), "mode": str(task.get("workspace_mode") or "")}
    if not pinned:
        try:
            folder = validate_project_workspace(project.get("working_dir"), system_repo_dir=workers.REPO_DIR,
                                                drive_root=drive_root)
        except (OSError, RuntimeError) as exc:
            raise WorkspaceRootError("The Project folder could not be verified.") from exc
        workspace = {"root": str(folder or ""), "mode": "external" if folder else ""}
    return workspace, body


def _prepare_current_turn(drive_root: Any, task: dict, binding: dict) -> tuple:
    """Off Q, while this turn cannot be handed out: admit the bound room's current folder, not the binding's old
    default. After the folder probe, the last committed registry read orders readmission with folder changes.
    Applying that tuple still requires the same Preparing row under Q; a subsequent folder choice is for new work."""
    from ouroboros.project_admission import project_admission_basis, project_admission_guard

    with project_admission_guard(drive_root, {**binding["placement_admission"], "frozen": True}) as project:
        workspace, body = _prepare_moved_turn(drive_root, task, project)
    with project_admission_guard(drive_root, project_admission_basis(binding["project_id"], project)):
        return project, workspace, body


def _note_folder_wait(meta: dict, failure: Exception) -> None:
    """Under Q: the current lane row's display fact, never a saved admission or a Stop."""
    from ouroboros.workspace_admission import WorkspaceRootError

    if isinstance(failure, WorkspaceRootError):
        meta.setdefault("_placement_folder_wait", {
            "reason": "project_folder_unavailable", "label": PROJECT_FOLDER_WAIT_LABEL,
            "detail": "Restore the Project folder or select a usable one. Ouroboros checks again automatically.",
        })
    else:
        meta.pop("_placement_folder_wait", None)  # a later admission failure need not concern the folder


def _clear_placement_retry(meta: dict) -> None:
    for key in ("_placement_retry", "_placement_retry_after", "_placement_folder_wait"):
        meta.pop(key, None)


def retry_preparing_placement(drive_root: Any, running: dict, meta: dict) -> None:
    """Retry only this Preparing row's already committed move; never recompute an executing turn's resource."""
    from supervisor.queue import _queue_lock, bindings_before_q, persist_queue_snapshot

    with _queue_lock:
        task = meta["task"]
        task_id = str(task["id"])
        bound_at = meta.get("_placement_retry")
        if not bound_at or _unstarted_turn(running, task_id) is not meta:
            return
    try:
        with bindings_before_q(drive_root):
            binding = pending_placement(drive_root, task)
            if binding.get("bound_at") != bound_at:
                return
            try:
                turn = _prepare_current_turn(drive_root, task, binding)
            except (OSError, ValueError, RuntimeError) as exc:
                turn, failure = None, exc
            with _queue_lock:
                if (_unstarted_turn(running, task_id) is not meta or meta["task"] is not task
                        or meta.get("_placement_retry") != bound_at or placement_blocked(drive_root, task)):
                    return
                if turn is None:
                    _note_folder_wait(meta, failure)
                    return
                _apply_placement(task, binding, *turn)
                _clear_placement_retry(meta)
        persist_queue_snapshot(reason="project_placement")
    except (OSError, ValueError, RuntimeError):
        log.debug("Preparing placement still unavailable for %s", task_id, exc_info=True)


def submit_preparing_placement_retry(drive_root: Any, running: dict, meta: dict) -> None:
    """Join the existing off-loop Project lane; a tick never runs a filesystem probe or waits for it."""
    from supervisor.queue import _queue_lock

    with _queue_lock:
        if (not meta.get("_placement_retry") or meta.get("_placement_retry_active")
                or monotonic() < meta.get("_placement_retry_after", 0.0)):
            return
        meta["_placement_retry_active"] = True

    def release():
        with _queue_lock:
            if meta.get("_placement_retry"):
                meta["_placement_retry_after"] = monotonic() + _PREPARING_RETRY_SEC
            meta.pop("_placement_retry_active", None)

    def retry():
        try:
            retry_preparing_placement(drive_root, running, meta)
        finally:
            release()

    if not submit_project_write(retry, on_stopped=release):
        release()


def applied_placement(task: dict) -> Any:
    """The binding stamp already applied to this task, including the metadata-only saved form."""
    return task.get("placement_applied_at") or (task.get("metadata") or {}).get("placement_applied_at")


def pending_placement(drive_root: Any, task: dict, *, bindings_snapshot: dict | None = None) -> dict:
    """Read the move this pending attempt has not consumed; never consult siblings."""
    from ouroboros.projects_registry import project_binding_for_task
    from ouroboros.store_bindings import projection

    if task.get("delegation_role") == "subagent":
        return {}
    binding = project_binding_for_task(  # the slim map holds its facts: one revision read, or the operation's own
        drive_root, str(task.get("id") or ""), strict=True,
        bindings_snapshot=projection(drive_root) if bindings_snapshot is None else bindings_snapshot) or {}
    return binding if binding.get("placement_admission") and applied_placement(task) != binding.get("bound_at") else {}


def execution_placement(drive_root: Any, task: dict, *, binding: dict | None = None,
                        bindings_snapshot: dict | None = None) -> dict:
    """The move this handoff can apply. Accepted cold custody keeps the exact parked execution's tuple and lane; a
    granted warm return keeps the folder and contract its runs were proved by (``sleep_custody.returns_warm``).
    The binding still owns dialogue routing and remains unconsumed for a later readmission without either.
    This does not authorize a return: the chooser and put still require their own live continuation checks."""
    from ouroboros.project_admission import ProjectAdmissionError
    from ouroboros.sleep_custody import carrier_keeps_custody, carrier_receipt, returns_warm

    binding = pending_placement(drive_root, task, bindings_snapshot=bindings_snapshot) if binding is None else binding
    if binding:
        if carrier_receipt(task).get("retains_project_lane") or returns_warm(task):
            return {}
        if carrier_keeps_custody(task, project_lane=True):
            raise ProjectAdmissionError("project_routing_fence_lookup_failed", "The retained Project lane cannot be verified.")
    return binding


def retained_placement(drive_root: Any, task: dict, binding: dict, pause: dict, *, snapshot: tuple[dict, bool]) -> bool:
    """Validate the deferred move against the very pause that proved the exact grant. No second read under Q."""
    from ouroboros.project_admission import project_admission_guard
    from ouroboros.sleep_custody import accepted_receipt, carrier_receipt

    tid = str(task["id"])
    handoff = task["_budget_pause_resume"]
    raw = ((handoff.get("pause") or {}).get("external_custody"), pause.get("external_custody"))
    if any(item is not None and not isinstance(item, dict) for item in raw):
        raise ValueError("The retained Project lane receipt is unreadable.")
    if not any(item and item.get("retains_project_lane") for item in raw):
        return False
    durable, carried = accepted_receipt(tid, pause), carrier_receipt(task)
    if (durable.get("retains_project_lane") is not True or carried != durable
            or durable["binding"]["task_attempt"] != task.get("_attempt")):
        raise ValueError("The retained Project lane cannot be verified.")
    with project_admission_guard(drive_root, {**binding["placement_admission"], "frozen": True}, snapshot=snapshot) as room:
        if not room or (room["id"], room["chat_id"]) != (binding["project_id"], binding["project_chat_id"]):
            raise ValueError("The retained work's destination Project cannot be verified.")
    return True


def placement_folder(drive_root: Any, task: dict, project: dict | None, *, own: bool | None = None) -> str:
    """The folder a moved work's readmission selects, as its lane reads it until then (``project_lease.lane_folder``):
    its own recorded one when it keeps its resource (``own``, else ``keeps_own_resource``: an explicit folder or
    opt-out, or body work; read as the lane reads a top-level row, any mode beside a root:
    ``project_lease.recorded_folder``), else the room's recorded one (``project``: that room's registry row)."""
    from ouroboros.project_lease import recorded_folder

    if keeps_own_resource(drive_root, task)[0] if own is None else own:
        return recorded_folder(task)
    return str((project or {}).get("working_dir") or "").strip()


_OWN = "_placement_own"  # memory only: {bound_at, kind[, own, body]}, a moved row's ``keeps_own_resource`` for its move


def _resource_basis(task: dict, binding: dict) -> dict:
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    return {"bound_at": binding.get("bound_at"), "kind": (metadata.get("resource_intent") or {}).get("kind")}


def known_resource(task: dict, binding: dict) -> tuple[bool, bool] | None:
    """``keeps_own_resource`` for this row's move as memory knows it, reading nothing; None when only the copy
    records can say. An intent decides it unless body work may hold it (none, ``system_repo``); then the answer
    read for this move and intent rides on the row (``settle_resource``, readmission). A queued root adds no
    candidate: only the root prepares its own (``body_candidate._refusal_before_prepare`` refuses its helpers), and
    readmission reads the records again at the launch, so one retired meanwhile moves the lane there."""
    basis = _resource_basis(task, binding)
    if basis["kind"] not in (None, "", "system_repo"):
        return basis["kind"] in {"explicit_resource", "explicit_none"}, False
    carried = task.get(_OWN)
    if isinstance(carried, dict) and "own" in carried and {key: carried.get(key) for key in basis} == basis:
        return bool(carried["own"]), bool(carried.get("body"))
    return None


def pending_resource(task: dict) -> dict | None:
    """The move and intent whose ``keeps_own_resource`` the chooser reads off Q (``dispatch_choice._screen``) before
    it decides the row, else None; until then the row's folder lane is provisionally none."""
    carried = task.get(_OWN)
    if not isinstance(carried, dict) or "own" in carried:
        return None
    return {key: carried.get(key) for key in ("bound_at", "kind")}


def settle_resource(task: dict, basis: dict, own: bool, body: bool) -> bool:
    """Under Q: the answer read off Q for ``basis``, if the row still awaits that one; its folder lane then follows
    from the room's row its refresh admitted (``_project_admission``), reading nothing. Whether it settled."""
    if pending_resource(task) != basis:
        return False
    task[_OWN] = {**basis, "own": own, "body": body}
    task["_placement_folder"] = placement_folder(None, task, (task.get("_project_admission") or {}).get("project"),
                                                 own=own)
    return True


def queued_lane_folders(drive_root: Any, task: dict, *, bindings_snapshot: dict | None = None) -> tuple[tuple, str | None]:
    """Off Q: a queued row's ordinary lanes and, separately, a detached turn's room (None if unresolved).
    Only the latter may run beside a native sleeper in that folder. A pending move
    selects an ordinary workspace at readmission, unless execution stays pinned."""
    from ouroboros.project_lease import detached_room_choice, wait_folders
    from ouroboros.projects_registry import get_project
    from ouroboros.sleep_custody import carrier_keeps_custody, returns_warm

    task = {key: value for key, value in task.items() if key != "_placement_folder"}
    if not (carrier_keeps_custody(task, project_lane=True) or returns_warm(task)):
        if binding := pending_placement(drive_root, task, bindings_snapshot=bindings_snapshot):
            moved = {**task, "project_id": binding["project_id"]}
            room = get_project(drive_root, binding["project_id"], strict=True)
            return wait_folders({**moved, "_placement_folder": placement_folder(drive_root, moved, room)}), ""
    return wait_folders(task), detached_room_choice(task)


def refresh_pending_placement(drive_root: Any, task: dict, *, binding: dict | None = None,
                              lane: bool = False) -> bool:
    """Refresh a pending move's room identity before selection, keeping folder access unchanged.

    ``lane`` (the chooser's stat read, ``worker_assignment._candidate_ineligible``): the folder lane meanwhile reads
    ``_placement_folder``, the folder this work's readmission will select, so the chooser waits for the folder it
    will work in. Memory decides it (``known_resource``) or it is none until the chooser read the copy records off
    Q (``pending_resource``): nothing is read for it under Q. The queue snapshot carries it to the publication's
    readers. Enqueue, restore, admission and readmission refresh identity only."""
    from ouroboros.dialogue_provenance import is_presence_task
    from ouroboros.project_admission import project_admission_basis, project_admission_guard
    from ouroboros.sleep_custody import returns_warm

    try:
        move = pending_placement(drive_root, task) if binding is None else binding
        binding = execution_placement(drive_root, task, binding=move)
        move_chat = False
        if not binding:
            task.pop("_placement_folder", None)
            task.pop(_OWN, None)
            if not (move and returns_warm(task)):
                return True
            binding, lane = move, False
            # No execution move follows this return. The conversation joins its bound room now, keeping the
            # original opening and saved answer interval. Presence still speaks in its source chat.
            metadata = task["metadata"] = task.get("metadata") or {}
            move_chat = task.get("_is_direct_chat") and not (
                is_presence_task(task) or metadata.get("presence_event_identity"))
            # Unbound work without a folder or intent was in the body, not the room's folder or scratch.
            if not (task.get("workspace_root") or (metadata.get("resource_intent") or {}).get("kind")):
                metadata["resource_intent"] = {"kind": "system_repo"}
        with project_admission_guard(drive_root, {**binding["placement_admission"], "frozen": True}) as project:
            if move_chat:
                task["chat_id"] = binding["project_chat_id"]
            task["project_id"] = binding["project_id"]
            task["_project_admission"] = project_admission_basis(binding["project_id"], project, frozen=True)
            task.pop("_project_scope_none", None)
            if lane:
                answer = known_resource(task, binding)
                if answer is None:
                    task[_OWN] = _resource_basis(task, binding)  # the chooser reads it off Q (``pending_resource``)
                task["_placement_folder"] = "" if answer is None else placement_folder(drive_root, task, project,
                                                                                       own=answer[0])
        return True
    except Exception:
        log.warning("Pending placement cannot be readmitted for %s", task.get("id"), exc_info=True)
        return False


def keeps_own_resource(drive_root: Any, task: dict) -> tuple[bool, bool]:
    """``(pinned, body)``: whether readmission leaves this moved work's resource alone, and whether as body work.

    Placement changes the room's default, never a separately selected resource: an explicit
    folder or opt-out, or the candidate of body work. The registry holds that candidate when a
    restart dropped a direct actor's binding, or before a Continue inherits it (prepare).
    Unpinned work takes the room's folder as it stands at that boundary (``project_folder`` names it)."""
    from ouroboros.body_candidate import continuation_predecessor, find

    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    kind = (metadata.get("resource_intent") or {}).get("kind")
    owner = str(metadata.get("root_task_id") or task.get("root_task_id") or task.get("id") or "")
    body = kind in (None, "", "system_repo") and any(
        find(lineage, drive_root, strict=True) for lineage in (owner, continuation_predecessor(task)) if lineage)
    return body or kind in {"explicit_resource", "explicit_none"}, body


def prepare_moved_workspace(drive_root: Any, task: dict, *, repo_dir: Any) -> tuple[str, str, str] | None:
    """Off Q: validate the target read by the chooser, including any Git alias not named by the room."""
    from ouroboros.workspace_admission import validate_project_workspace

    if "_placement_folder" not in task:
        return None
    room = (task.get("_project_admission") or {}).get("project") or {}
    requested = str(room.get("working_dir") or "").strip()
    if (task.get(_OWN) or {}).get("own") or _resource_basis(task, {}).get("kind") in {
            "explicit_resource", "explicit_none"}:
        return None
    if not requested:
        return "", "", ""  # a checked choice of no folder is not a missing check
    try:
        resolved = validate_project_workspace(requested, system_repo_dir=repo_dir, drive_root=drive_root)
    except (OSError, RuntimeError, ValueError) as exc:
        return requested, "", str(exc)
    return requested, str(resolved or ""), ""


def readmit_placement(drive_root: Any, task: dict, *, running: Any, pending: Any, writers: dict | None = None,
                      apply: bool = True) -> bool:
    """Under Q, wait for the lane of the folder the selected resource works in before changing execution resources.

    ``running``: what holds lanes now, RUNNING with the launches claimed beside it
    (``worker_assignment._started_projection``); a mapping is read by its values. ``writers``: who writes there through
    a delegated run (``project_lease.lane_holders``). A claim does not ``apply`` the move: the row then holds the folder
    it moves to, and its launch, which reads those writers itself, applies it or leaves it to a later pass.
    It binds a folder only as the chooser read it off Q for this row (#5153, ``project_lease.spellings_read``): one its
    room chose after that read leaves the row as it was for the next pass to read. The chooser also validates a moved
    Git root off Q, where it can compare the directory Git reports even if its spelling was not known before Git
    answered."""
    from ouroboros.project_lease import (
        candidate_is_leasable, keep_spellings, lane_holders, recorded_folder, spellings_read,
    )
    from ouroboros.workspace_admission import WorkspaceRootError
    from supervisor.conversation_lane import resumes_on_lane

    binding = execution_placement(drive_root, task)
    if not binding:
        for field in ("_placement_folder", "_placement_workspace_check", _OWN):
            task.pop(field, None)
        return True
    running = list(running.values() if hasattr(running, "values") else running or ())
    holders = lane_holders(running, pending, writers=writers)
    # My human's returned turn takes no folder lane, as on its lane (``resumes_on_lane``) and as a fresh turn; pooled
    # work waits for the folder the resource below selects, whichever room holds it.
    pooled = not resumes_on_lane(task)
    # Reserve only what the chooser prepared. The launch alone revalidates both
    # the work's own resource and the current generation of its destination.
    if apply and not refresh_pending_placement(drive_root, task, binding=binding):
        return False
    admitted = task.get("_project_admission") or {}
    project = admitted.get("project")
    resource = keeps_own_resource(drive_root, task) if apply else known_resource(task, binding)
    if resource is None or admitted.get("project_id") != binding["project_id"] or not project:
        return False
    pinned, body = resource
    task[_OWN] = {**_resource_basis(task, binding), "own": pinned, "body": body}  # the chooser's next pass reads it
    reading = spellings_read(task)  # its folders as the chooser read them off Q before it chose this row
    workspace = {"root": str(task.get("workspace_root") or ""), "mode": str(task.get("workspace_mode") or "")}
    requested = str(project.get("working_dir") or "").strip()
    prepared = task.get("_placement_workspace_check")
    unread = not pinned and (prepared is None or prepared[0] != requested)
    if not (pinned or unread):
        _, folder, error = prepared
        if error:
            raise WorkspaceRootError(error)
        workspace = {"root": folder, "mode": "external" if folder else ""}
    selected = recorded_folder({**task, "workspace_root": workspace["root"], "workspace_mode": workspace["mode"]})
    ready = not (unread or selected and selected not in reading or pooled and not candidate_is_leasable(
        {**task, "_placement_folder": selected}, holders))
    if ready and apply:
        _apply_placement(task, binding, project, workspace, body)
        keep_spellings(task, reading)  # now as any row keeps it: the folders its volume spells otherwise
    else:  # only the next destination, never the sleeping tree's held execution folder
        task["_placement_folder"] = placement_folder(drive_root, task, project, own=pinned)
    return ready


def _apply_placement(task: dict, binding: dict, project: dict, workspace: dict, body: bool) -> None:
    """Apply the complete execution tuple under Q; a pooled caller already proved the selected folder's lease."""
    from ouroboros.project_admission import project_admission_basis

    metadata = task.setdefault("metadata", {})
    for field in ("_placement_folder", "_placement_workspace_check", _OWN, "_project_scope_none"):
        task.pop(field, None)
    # A Presence turn keeps its source conversation's chat id: every room reader resolves its binding first.
    task.update(project_id=binding["project_id"], chat_id=task.get("chat_id") if metadata.get(
                    "presence_event_identity") else project.get("chat_id"),
                workspace_root=workspace["root"], workspace_mode=workspace["mode"],
                _project_admission=project_admission_basis(binding["project_id"], project, frozen=True),
                placement_applied_at=binding["bound_at"])
    contract = task.get("task_contract") or metadata.get("task_contract")
    if isinstance(contract, dict):
        task["task_contract"] = {**contract, "workspace": workspace}
    metadata["placement_applied_at"] = binding["bound_at"]
    if isinstance(metadata.get("task_contract"), dict):
        metadata["task_contract"] = task["task_contract"]
    if body and not (metadata.get("resource_intent") or {}).get("kind") and not workspace["root"]:
        # Never replace body work with a room lens or scratch; children and follow-ups inherit the label.
        metadata["resource_intent"] = {"kind": "system_repo"}
    metadata.pop("_project_room_dir", None)
    metadata.pop("_project_room_note", None)


def append_placement_notice(ctx: Any, messages: list) -> bool:
    """One host fact per durable move, including owner-button moves of a live actor."""
    from ouroboros.tool_access import canonical_data_root
    from ouroboros.projects_registry import project_binding_for_task, get_project

    try:
        binding = project_binding_for_task(canonical_data_root(ctx), str(ctx.task_id or ""), strict=True) or {}
        if not binding.get("placement_admission"):
            return False
        applied = (getattr(ctx, "task_metadata", None) or {}).get("placement_applied_at") == binding["bound_at"]
        marker = f"[PROJECT_{'EXECUTION' if applied else 'PLACEMENT'} {binding['bound_at']}]"
        if getattr(ctx, "_seen_project_placement", "") == marker:
            return False
        if not any(marker in str(message.get("content") or "") for message in messages):
            project = get_project(canonical_data_root(ctx), binding["project_id"], strict=True) or {}
            if applied:
                active = getattr(ctx, "active_repo_dir", None)
                folder = active() if callable(active) else getattr(ctx, "workspace_root", None) or getattr(ctx, "repo_dir", None)
                resources = f"Readmission has completed. This execution's working folder is {folder}. "
            else:
                resources = ("The current execution keeps its folder and writer lease; readmission at the next "
                             "execution boundary selects the room's default unless an explicit resource or code candidate is retained. ")
            messages.append({"role": "user", "content": (
                f"{marker} This work ({ctx.task_id}) now lives in {project.get('name') or binding['project_id']} "
                f"(project_id={binding['project_id']}). Routing, journal and knowledge use this room now. "
                f"{resources}Knowledge is not automatically reloaded.")})
        ctx._seen_project_placement = marker
        return True
    except Exception:
        log.debug("Placement notice unavailable at this boundary", exc_info=True)
        return False
