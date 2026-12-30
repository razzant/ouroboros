"""What waits on the owner in Main, projected from addressed canonical obligations.

The ``owner_questions`` set is the store's flag over task documents, never copies
of questions or another decision lifecycle. Polling reads only its members and the
existing live task/wait owners, including children. Main's waiting pill counts these
questions and actions and reaches their cards in the feed; it never mounts a copy from
here. An incomplete read is disclosed so consumers retain known cards without enabling
stale answer controls.
"""
from __future__ import annotations

import json
import logging
from typing import Any

log = logging.getLogger(__name__)

# Explicit public activity keys copied into a ``main_attention`` row (never raw storage spreads).
_ATTENTION_ACTIVITY_KEYS = frozenset({
    "activity_id", "chat_id", "project_id", "project_name", "client_message_id",
    "kind", "phase", "started_at", "task_attempt", "turn_phase", "executor", "carrier",
    "task_name", "suggested_name", "title", "run_title", "last_line", "last_line_at", "tool_calls",
    "detached", "place_origin", "status", "outcome_axes", "reason_code",
    "cancel_origin", "finalization_recovery", "terminal_origin",
    "delegated_runs_unreconciled", "root_phase_checkpoint",
    "timeout_retry_from", "original_task_id",
    "root_task_id", "parent_task_id", "delegation_role", "subagent_name",
    "owner_wait", "required_question", "required_question_unavailable",
    "project_admission_hold", "pause_cause", "pause_reason", "pause_by",
    "stop", "refusal", "live", "finishing_reviews", "late_work",
    "can_resume", "close_expired", "deadline_expired", "cancelable",
    "presence_pause", "model_activity", "context_attempt",
    "model", "reasoning_effort", "use_local", "lead", "processing", "last_resume",
})


def _project_at(rooms, chat, project_ids=None):
    """Check the routing of just this reserved chat, including a room the task was born in. A census's
    ``project_ids`` (chat to Project id) only finds the prepared row at once; it proves no routing, nor, without
    the reservations behind it, that nobody reserves the chat."""
    from ouroboros.project_admission import routed_reservation

    if type(chat) is not int or chat <= 0:
        return None
    if project_ids is None or rooms.reserved is None:
        rows = rooms.home_reservations(chat)
    else:
        rows = [rooms.reserved[project_ids[chat]]] if chat in project_ids else []
    return routed_reservation(rooms.root, chat, rows=rows)


def _bound_project(rooms, task_id, *hints, project_ids=None):
    chat = rooms(task_id, *hints)
    if chat == 0:
        return None
    project = _project_at(rooms, chat, project_ids)
    if project is None:
        raise ValueError("Resolved room is missing from the prepared registry")
    return project


def _asked_in_main(task_id: str, quizzes: dict) -> bool:
    """Whether an ordinary question here is proven published in chat 1, which a legacy Project can reserve."""
    from ouroboros.owner_quiz import proven_publication
    from ouroboros.presence_owner_contact import private_main_contact

    return any(proven_publication(block) == 1 and not private_main_contact(block, task_id)
               for block in quizzes.values())


def _placed_questions(task_id: str, quizzes: dict, place: tuple | None, *, main_project: dict | None = None) -> dict:
    """Each question's display room. ``place`` is its task's Project (None if unbound) and own facts
    from the strict room rule. Without proof of either, context and delivery cannot put it in a room.
    ``main_project`` is the legacy Project that reserves chat 1, if any: it holds a hidden author's
    question published there, as history shows it (``_question_project_chat``).

    A private Presence question's room is Main, its address; the Project its work lives in shows the
    same row (``room_membership.row_rooms``) and is named in ``also_project_ids`` when the room rule
    proves it. Unreadable authority leaves that Project unproven, never Main."""
    from ouroboros.owner_quiz import proven_publication
    from ouroboros.presence_owner_contact import private_main_contact

    project, own = place or (None, {})
    placed = {}
    for qid, block in quizzes.items():
        placed[qid] = {"state": "unknown"}
        if not isinstance(block, dict) or block.get("quiz_id") != qid:
            continue
        if private_main_contact(block, task_id):
            placed[qid] = {"state": "known", "chat_id": 1, "project_id": "",
                           **({"also_project_ids": [project["id"]]} if project else {})}
            continue
        if not own:
            continue
        home, display = project, project["chat_id"] if project else own.get("chat_id")
        # Hidden authors have no display room until THIS quiz's recorded Main publication.
        if display == 0:
            home, display = main_project, 1 if proven_publication(block) == 1 else None
        if type(display) is int:
            placed[qid] = {"state": "known", "chat_id": display, "project_id": home["id"] if home else ""}
    return placed


def question_display_rooms(drive_root: Any, task_id: str, quizzes: Any, *, rooms=None, project_ids=None) -> dict:
    """Use the census's prepared room proof, or read only this detail's task and ancestors. Supplied
    ``rooms`` bring the reservations they were prepared with: nothing is read again for them here, and
    without any (never needed, or an unreadable registry) only a question whose room needs one is unknown."""
    from ouroboros.project_admission import reserved_rooms
    from ouroboros.projects_registry import RoomResolver

    if not isinstance(quizzes, dict) or not quizzes:
        return {}
    place = main_project = None
    try:
        if rooms is None or (rooms.reserved is None and project_ids is None and rooms._selected is None):
            # A hidden author's rooms alone need no registry; its question published in Main does.
            reader = (lambda root: {p["id"]: p for p in reserved_rooms(root)}) if _asked_in_main(task_id, quizzes) else None
            rooms = RoomResolver.for_tasks(drive_root, [task_id], read_reserved=reader)
        project, own = _bound_project(rooms, task_id, project_ids=project_ids), rooms.lineage(task_id)
        if project is None and own.get("chat_id") == 0 and _asked_in_main(task_id, quizzes):
            main_project = _project_at(rooms, 1, project_ids)
        place = project, own
    except Exception:
        log.debug("question display room unavailable for %s", task_id, exc_info=True)
    return _placed_questions(task_id, quizzes, place, main_project=main_project)


def addressed_question_rooms(drive_root: Any, task_id: str, quizzes: Any) -> dict:
    """The ``question_rooms`` of a task's detail and of its one-question read (``task_decision.question_response``): each
    known room also names its card's ``row_address``, the row a Reply quotes (CLIENT_CONTRACT §5). Opening a copy or the
    row menu's first gesture on one asks here, the one read that also seeks a current card published before cards were
    named (``published_question_addresses``)."""
    from ouroboros.chat_references import published_question_addresses
    from ouroboros.owner_quiz import proven_publication, quiz_needs_retention

    rooms = question_display_rooms(drive_root, task_id, quizzes)
    known = {qid: quizzes[qid] for qid, room in rooms.items() if room.get("state") == "known"}
    found = published_question_addresses(drive_root, [(task_id, qid, proven_publication(b)) for qid, b in known.items()],
                                         legacy={(task_id, qid) for qid, b in known.items()
                                                 if quiz_needs_retention(b, (task_id, qid))})
    return {qid: {**room, "row_address": found[(task_id, qid)]} if (task_id, qid) in found else room
            for qid, room in rooms.items()}


def effective_question_rooms(drive_root: Any, task_id: str, data: dict, quizzes: Any) -> dict:
    """``addressed_question_rooms`` of the effective result ``data`` read for ``task_id``. After a retry its questions
    are the physical retry's: that id names their room, private contact and card. A retry whose record does not state
    the id it was read by places none."""
    from ouroboros.task_results import validate_task_id

    if hops := data.get("retry_lineage"):
        try:
            task_id = validate_task_id(data.get("task_id"))
            if task_id != hops[-1]["retry_task_id"]:
                raise ValueError("Retry record states another task id")
        except (LookupError, TypeError, ValueError):
            log.debug("question asker unproven after a retry of %s", task_id, exc_info=True)
            return {qid: {"state": "unknown"} for qid in quizzes} if isinstance(quizzes, dict) else {}
    return addressed_question_rooms(drive_root, task_id, quizzes)


def _native_question(task_id: str, quiz_id: str, block: dict, owner_wait: Any) -> dict:
    """Main's own question is already its native card in Main: its identity, text, lifecycle and the wait facts its
    rows say (a list names it by its words, a room's question row words it as the card does), as a Project's pointer
    carries them, a secret request's facts too; the rest of its form stays with the card."""
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.owner_quiz import secret_facts
    from ouroboros.project_dialogue import owner_wait_projection

    question = str(block.get("question") or "")
    row = {"task_id": task_id, "quiz_id": quiz_id, "chat_id": WEB_UI_CHAT_ID, "native": True,
           "quiz_state": str(block.get("state") or "open"), "ts": str(block.get("asked_at") or ""),
           **({"question": question} if question else {}), **secret_facts(block),
           **owner_wait_projection(quiz_id, owner_wait, block)}
    if block.get("wait_for_answer") is True:
        row["wait_for_answer"] = True
    return row


def human_required_model_wait(row: dict, attempt: int) -> bool:
    """Use this live owner's revision-bound action fact, never classify labels."""
    return (row.get("state") == "waiting" and row.get("task_attempt") == attempt
            and isinstance(row.get("revision"), int) and not isinstance(row["revision"], bool)
            and row["revision"] > 0 and row.get("requires_owner_action") is True)


def owner_actions(activity: dict) -> tuple[dict, bool]:
    """One live owner's owner-required model waits and explicit Resume: Main's attention rule, which the work
    projection's ``turn`` shares (gateway/work_status.py). A parked row runs no wait loop, so its waits offer
    nothing; Resume is the census's own explicit-Resume rule (``can_resume``)."""
    phase = activity.get("phase")
    attempt = int(activity.get("task_attempt") or 1)
    current = {} if phase in {"budget_paused", "budget_pausing"} else activity.get("model_waits") or {}
    from ouroboros.deployment_policy import served_waits

    waits = served_waits({key: row for key, row in current.items()
                          if isinstance(row, dict) and human_required_model_wait(row, attempt)})
    from ouroboros.work_stop import activity_stop_view

    view = activity_stop_view(activity)
    # A stop that ends by itself may offer a Resume door all the same: a technical one, or the month's money.
    manual = (view["pause_cause"] != "authority" or view["stop"].get("auto_resume") is False) \
        and not view["stop"].get("returns_on")
    return waits, (phase in {"budget_paused", "budget_pausing"} and not activity.get("live")
                   and view["resumable"] and manual and activity.get("can_resume") is True)


def question_waits(row: dict) -> bool:
    """Whether a current question still waits on the owner: it is unanswered, whether its task waits, went on with
    an assumption or has ended, or its Project answer was left undelivered by a restart, which only the owner can
    remove. Main's pill counts by this rule and every room's turn follows it (``work_status.place_questions``), so a
    room is the owner's turn exactly while the pill counts something of that room. Browser twin:
    question_presentation.js ``questionWaits`` (web/tests/fixtures/question_presentation_parity.json pins both)."""
    if row.get("quiz_state") in {"open", "expired_terminal"}:
        return True
    delivery = row.get("question_delivery") if isinstance(row.get("question_delivery"), dict) else {}
    return bool(row.get("project_id") and row.get("quiz_state") == "answered" and delivery.get("state") == "owed"
                and delivery.get("reason_code") == "late_answer_delivery_unknown" and delivery.get("dismissed") is not True)


def _question_sources(drive_root: Any, candidates: dict) -> dict:
    """Read the existing display views in one batch, retaining strict member gaps."""
    from ouroboros.task_results import _admit_stored, load_task_result, validate_task_id
    from ouroboros.task_store import display_documents

    documents, sources = None, {}
    try:
        documents = display_documents(drive_root, candidates)
    except Exception:
        # One damaged member must not hide healthy questions beside its gap.
        log.debug("Main question batch unavailable; reading per task", exc_info=True)
    for task_id in candidates:
        try:
            result = (json.loads(documents[task_id]) if documents is not None
                      else load_task_result(drive_root, task_id, strict=True))
            if not result:
                raise ValueError("question source missing")
            _admit_stored(result, validate_task_id(task_id), strict=True, noun="task result authority")
            if not isinstance(result.get("owner_quiz") or {}, dict):
                raise ValueError("owner_quiz is not an object")
            sources[task_id] = result
        except Exception:
            sources[task_id] = None
            log.debug("Main question source unavailable: %s", task_id, exc_info=True)
    return sources


# What this one measurement decided of a census row that could offer its owner an action (``main_decisions_snapshot``'s
# ``verdicts``): ``OFFERED`` (a ``main_attention`` row, in its proven room), ``ELSEWHERE`` (another room's work, one
# this measurement does not cover) or ``UNCONFIRMED`` (its room could not be proven: a gap, never an offer).
OFFERED, ELSEWHERE, UNCONFIRMED = "offered", "elsewhere", "unconfirmed"


def main_decisions_snapshot(drive_root: Any, activities: list[dict], bindings: dict,
                            *, activities_complete: bool = True, bindings_complete: bool = True,
                            verdicts: dict | None = None, recovery_rooms: dict | None = None,
                            expired: frozenset = frozenset()) -> dict:
    """Return complete current question forms and existing human recovery controls.

    ``verdicts`` is an out-parameter (as the census's ``decision_owners``): task id to what this measurement decided
    of that row's owner action, ``{"state": OFFERED, "room": <chat id>, "waits": {...}, "resume": bool}`` (the one
    address and availability ``main_attention`` carries), ``{"state": ELSEWHERE}`` or ``{"state": UNCONFIRMED}``. The
    work projection places its owner turn by it, so a room's amber and Main's pill never answer from two reads.
    ``recovery_rooms`` maps requested Panic member IDs to optional room fields from the same authority;
    an unresolved label never drops an already observed hold or supplies a Resume decision.
    ``expired`` names parks whose hard deadline passed while the census withheld their Close: their row says
    ``deadline_expired`` with the Stop the census already allows, never a token, Resume or hold write.

    Project lookup uses the complete registry, including archived/deleting rows;
    a sidebar display limit never changes destination or visibility authority.
    Question documents share the existing display batch; questions and attention
    rows share ONE strict room resolver, warmed in batched generations (never a
    per-row lineage read) and given this one strict registry snapshot (never a registry
    parse per bound task). A failed batch keeps the strict per-member read and its gaps.
    """
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.obligations import members
    from ouroboros.owner_quiz import proven_publication, quiz_needs_retention
    from ouroboros.project_dialogue import project_question_pointer
    from ouroboros.projects_registry import RoomResolver, list_reserved_projects

    questions, attention = [], []
    gaps, action_gaps = [], []
    verdicts = {} if verdicts is None else verdicts
    native_rooms_known = bindings_complete
    questions_complete, attention_complete = bindings_complete, activities_complete and bindings_complete
    if not bindings_complete:
        gaps.append({"reason": "task_bindings_unavailable"})
        action_gaps.append({"reason": "task_bindings_unavailable"})
    registry = None  # the one strict read of every reserved row, lent to the room resolver
    try:
        projects = {str(row["id"]): row for row in list_reserved_projects(drive_root, strict=True)}
        projects_by_chat = {int(row["chat_id"]): row for row in projects.values() if row.get("chat_id")}
        registry = projects
    except Exception:
        log.debug("Main decisions Project registry unavailable", exc_info=True)
        projects, projects_by_chat = {}, {}
        native_rooms_known = questions_complete = attention_complete = False
        gaps.append({"reason": "project_registry_unavailable"})
        action_gaps.append({"reason": "project_registry_unavailable"})
    try:
        candidates = members(drive_root, "owner_questions")
    except Exception:
        log.debug("Main question obligations unavailable", exc_info=True)
        candidates = {}
        questions_complete = False
        gaps.append({"reason": "question_index_unavailable"})
    sources = _question_sources(drive_root, candidates)
    rooms = None  # one strict bindings snapshot; never turn unreadable ancestry into unbound
    try:
        # Missing/damaged sources have no lineage proof to cache (including after repair).
        if readable := [tid for tid, source in sources.items() if source is not None]:
            rooms = RoomResolver(drive_root, strict=True, reserved=registry)
            rooms.warm(readable)
    except Exception:
        rooms = None
        log.debug("Main question rooms unavailable", exc_info=True)
    project_ids = {chat: row["id"] for chat, row in projects_by_chat.items()}
    published_in = {}  # each current question's proven publication chat
    for task_id in candidates:
        try:
            result = sources[task_id]
            if result is None:
                raise ValueError("question source missing")
            quizzes = result.get("owner_quiz") or {}
            if rooms is None:
                raise ValueError("question room unavailable")
            proof = question_display_rooms(drive_root, task_id, quizzes, rooms=rooms,
                                           project_ids=project_ids)
            unplaced = False  # one gap for this task; its private question still has its room in Main
            for quiz_id, block in quizzes.items():
                if not quiz_needs_retention(block, (task_id, quiz_id)):
                    continue
                published = proven_publication(block)
                if published is None:
                    questions_complete = False
                    gaps.append({"reason": "publication_address_unknown", "task_id": task_id, "quiz_id": quiz_id})
                    continue  # sending/migration binds an address BEFORE any exposure
                published_in[(task_id, str(quiz_id))] = published
                room = proof.get(quiz_id) or {}
                if room.get("state") != "known":
                    unplaced = True
                    continue
                project = projects.get(room["project_id"])
                if not project:
                    if room.get("chat_id") == WEB_UI_CHAT_ID and not room.get("project_id"):
                        questions.append(_native_question(task_id, quiz_id, block, result.get("owner_wait")))
                    continue  # another known room; contextual project_id creates no mirror or gap
                pointer = project_question_pointer(
                    {"task_id": task_id, "quiz_id": quiz_id}, block, project,
                    result.get("owner_wait"),
                )
                if pointer:
                    questions.append(pointer)
                else:
                    questions_complete = False
                    gaps.append({"reason": "question_form_unavailable", "task_id": task_id, "quiz_id": quiz_id})
            if unplaced:
                raise ValueError("question room unavailable")
        except Exception:
            questions_complete = False
            gaps.append({"reason": "question_source_unavailable", "task_id": task_id})
            log.debug("Main question source unavailable: %s", task_id, exc_info=True)
    # Main's counter and a waiting work's ``required_question`` can show a Project question before any history page:
    # each names its card's row as published, one lookup for both (chat_references.name_question_copies).
    copies = [row for row in questions if row.get("system_type") == "project_question_pointer"]
    copies += [row["required_question"] for row in activities if isinstance(row.get("required_question"), dict)]
    if copies:
        from ouroboros.chat_references import name_question_copies
        name_question_copies(drive_root, [(row, published_in.get((str(row.get("task_id") or ""),
                                                                   str(row.get("quiz_id") or "")))) for row in copies])

    def bound_chat(activity):
        nonlocal rooms
        if rooms is None:
            rooms = RoomResolver(drive_root, strict=True, reserved=registry)
        return rooms.bindings and rooms(activity["activity_id"], activity.get("parent_task_id"),
                                        activity.get("root_task_id"))

    # Warm the same strict snapshot for attention and the requested recovery labels, not every live row.
    if native_rooms_known:
        offered = set(recovery_rooms or ())
        for activity in activities:
            phase = activity.get("phase")
            parked = phase in {"budget_paused", "budget_pausing"}
            if str(activity.get("activity_id") or "") and phase != "unknown" and (
                    ({} if parked else activity.get("model_waits") or {}) or parked and (
                        activity.get("can_resume") or activity.get("close_expired") or activity["activity_id"] in expired)):
                offered.add(str(activity["activity_id"]))
        if offered:
            try:
                if rooms is None:
                    rooms = RoomResolver(drive_root, strict=True, reserved=registry)
                rooms.warm(offered)
            except Exception:
                rooms = None
                log.debug("Main attention rooms unavailable", exc_info=True)
    for activity in activities:
        task_id = str(activity.get("activity_id") or "")
        chat_id = activity.get("chat_id")
        scoped = projects.get(str(activity.get("project_id") or ""))
        project = None
        if not task_id:
            continue
        if native_rooms_known and recovery_rooms is not None and task_id in recovery_rooms:
            try:
                bound = bound_chat(activity)
                actual = projects_by_chat[bound] if bound else projects_by_chat.get(chat_id)
                if actual:
                    recovery_rooms[task_id] = {"project_id": str(actual["id"]), "chat_id": actual["chat_id"]}
                elif type(chat_id) is int:
                    recovery_rooms[task_id] = {"chat_id": chat_id}  # an admitted chat never inherits its lease ID
            except Exception:
                log.debug("Panic recovery room unavailable for %s", task_id, exc_info=True)
        nested = bool({str(activity.get(key) or "") for key in ("parent_task_id", "root_task_id")} - {"", task_id})
        if scoped:
            if chat_id is not None and chat_id not in (WEB_UI_CHAT_ID, scoped.get("chat_id")):
                verdicts[task_id] = {"state": ELSEWHERE}
                continue  # a contextual Project ID does not address another room's work to its owner
            # The Project ID a census row carries is a SCOPE, and a scope is not a room: only that ID
            # agreeing with the row's own room address (or no address claim at all) makes it one. A row
            # addressed to Main stays Main's whatever registered Project its scope names: that ID can be
            # the folder this Main work leases, not where its owner's decisions live. Even a matching
            # room address is provisional: the strict room rule below confirms or replaces both. While the
            # bindings cannot be read that rule cannot run, and a nested row's room is only what the census
            # re-homed from the nearest live row it holds: an ended ancestor's later conversion is unseen
            # by it, so no action is offered there. A row with no ancestry has no such conversion to miss.
            if chat_id != WEB_UI_CHAT_ID and (native_rooms_known or not nested):
                project = scoped
        elif type(chat_id) is not int or chat_id != WEB_UI_CHAT_ID:
            verdicts[task_id] = {"state": ELSEWHERE}
            continue
        # A quiz-bound owner_wait is represented by that exact question above.
        # Other model wait IDs and a Resume remain independent decisions, even
        # when parallel work in this same task also has a required quiz. An
        # unknown phase already marks the census incomplete. A parked row runs
        # no wait loop and a pausing one stops at its boundary (an owner Pause
        # interrupts a pre-dispatch wait: ``TaskModelWait.pre_dispatch_pause``),
        # so neither offers a wait action; Resume follows the row's release rule.
        phase = activity.get("phase")
        if phase == "unknown":
            continue
        attempt = int(activity.get("task_attempt") or 1)
        parked = phase in {"budget_paused", "budget_pausing"}
        current_waits = {} if parked else activity.get("model_waits") or {}
        close = activity.get("close_expired") if parked else None
        withheld = parked and not close and task_id in expired  # ``expired``: a census-withheld Close; Stop only
        offers = bool(current_waits or close or withheld or parked and activity.get("can_resume"))
        placed = {}  # the room fields the strict rule proves against the row's own census address
        if not project and (not native_rooms_known or not offers):
            if offers:  # Main's own row whose room the strict rule cannot run for: no room, so no offer
                verdicts[task_id] = {"state": UNCONFIRMED}
            continue
        # Main's address with a scope that is not its room: a lane ID no registered room has, or that
        # room's own ID for a folder this Main work only leases
        # (``worker_promotion._admit_promoted_workspace`` → ``project_scope_admission``). Either way
        # the ID alone neither shows the row in Main nor proves the task left. A room address is
        # provisional too: the census re-homes a nested row from the nearest LIVE owner row it holds
        # (its parent's, else its root's), which can skip an ended intermediate ancestor's durable
        # binding. The strict room rule decides both: the nearest explicit binding on task→parent→…,
        # then root, else the row's own admitted registered chat; 0 keeps the address the row brought.
        # A binding the census did not apply makes the row that registered Project's; unreadable
        # bindings or ancestry, and a binding to a Project the registry lacks, stay a gap.
        if native_rooms_known and offers:
            try:
                if bound := bound_chat(activity):
                    resolved = projects_by_chat[bound]
                    if resolved is not project or bound != chat_id:
                        placed = {"project_id": str(resolved["id"]), "chat_id": resolved["chat_id"]}
                    project = resolved
                elif not project and activity.get("project_id"):
                    placed = {"project_id": ""}  # Main's own row points at no Project
            except Exception:
                attention_complete = False
                action_gaps.append({"reason": "action_room_unknown", "task_id": task_id})
                verdicts[task_id] = {"state": UNCONFIRMED}
                continue
        for key, row in current_waits.items():
            if (isinstance(row, dict) and row.get("state") == "waiting"
                    and row.get("task_attempt") == attempt
                    and (not isinstance(row.get("requires_owner_action"), bool)
                         or not isinstance(row.get("revision"), int)
                         or isinstance(row.get("revision"), bool) or row["revision"] < 1)):
                attention_complete = False
                action_gaps.append({"reason": "model_wait_action_unknown", "task_id": task_id, "wait_id": key})
        # The census owner derived can_resume from the row's release rule: own
        # Pause, an unheld sleep and a self-reconciling hold stay quiet.
        waits, can_resume = owner_actions(activity)
        if not waits and not can_resume and not close and not withheld:
            continue
        from ouroboros.work_stop import activity_stop_view, refusal_view, stop_view
        cause = activity_stop_view(activity)["pause_cause"]
        # The one address this row's action stands at: the room the strict rule proved, else the row's own (a Project
        # scope with no room address stands at that Project's room, Main's own row at Main's).
        room = placed.get("chat_id", chat_id)
        if type(room) is not int:
            room = project.get("chat_id") if project else WEB_UI_CHAT_ID
        verdicts[task_id] = {"state": OFFERED, "room": room, "waits": frozenset(waits), "resume": bool(can_resume)}
        projected = {key: value for key, value in activity.items() if key in _ATTENTION_ACTIVITY_KEYS}
        if "stop" in projected:
            projected["stop"] = stop_view(projected["stop"])
        if "refusal" in projected:
            projected["refusal"] = refusal_view(projected["refusal"])
        attention.append({**projected, **placed, "task_id": task_id,
                          "project_name": (project.get("name") or "Project") if project else "",
                          "model_waits": waits, "can_resume": can_resume,
                          "cancelable": activity.get("cancelable") is True,
                          "attention_reason": (cause if cause in {"budget", "restart"} else "resume")
                          if can_resume else "deadline_expired" if close or withheld else "model_access"})
    questions.sort(key=lambda row: (str(row.get("ts") or ""), row["task_id"], row["quiz_id"]))
    return {"current_questions": questions, "current_questions_complete": questions_complete,
            "current_questions_gaps": gaps,
            "main_attention": attention, "main_attention_complete": attention_complete,
            "main_attention_gaps": action_gaps}
