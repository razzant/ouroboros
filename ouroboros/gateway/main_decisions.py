"""What waits on the owner in Main, projected from addressed canonical obligations.

The ``owner_questions`` set is the store's flag over task documents, never copies
of questions or another decision lifecycle. Polling reads only its members and the
existing live task/wait owners, including children. Main's waiting pill counts these
questions and actions and reaches their cards in the feed; it never mounts a copy from
here, and Main's short update counts the same reading (``read_current_questions``). An
incomplete read is disclosed so consumers retain known cards without enabling stale
answer controls.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from typing import Any

from ouroboros.project_dialogue import question_for_display
from ouroboros.store_binding_rows import InvalidBinding, binding_address

log = logging.getLogger(__name__)

_PARKED = {"budget_paused", "budget_pausing"}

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


def _bound_project(rooms, task_id, *hints, project_ids=None, admitted=True):
    chat = rooms(task_id, *hints) if admitted else rooms(task_id, *hints, admitted=False)
    if chat == 0:
        return None
    project = _project_at(rooms, chat, project_ids)
    if project is None:
        raise ValueError("Resolved room is missing from the prepared registry")
    return project


def _room_read_failed(exc):
    """Retry failed reads at the same revision. Only a known value defect lasts until a write."""
    from ouroboros.project_admission import InvalidRoomRoute

    return not isinstance(exc, (InvalidBinding, InvalidRoomRoute))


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
    try:
        if rooms is None or (rooms.reserved is None and project_ids is None and rooms._selected is None):
            # A hidden author's rooms alone need no registry; its question published in Main does.
            reader = (lambda root: {p["id"]: p for p in reserved_rooms(root)}) if _asked_in_main(task_id, quizzes) else None
            rooms = RoomResolver.for_tasks(drive_root, [task_id], read_reserved=reader)
    except Exception:
        log.debug("question display room unavailable for %s", task_id, exc_info=True)
        rooms = None
    return CurrentQuestions(rooms=rooms).display_rooms(task_id, quizzes, project_ids=project_ids)


def addressed_question_rooms(drive_root: Any, task_id: str, quizzes: Any) -> dict:
    """The ``question_rooms`` of a task's detail and of its one-question read (``task_decision.question_response``): each
    known room also names its card's ``row_address``, the row a Reply quotes (CLIENT_CONTRACT §5). Opening a copy or the
    row menu's first gesture on one asks here, the one read that also seeks a current card published before cards were
    named (``published_question_addresses``). Addresses that cannot be read now are absent, never guessed."""
    from ouroboros.chat_references import published_question_addresses
    from ouroboros.owner_quiz import proven_publication, quiz_needs_retention

    rooms = question_display_rooms(drive_root, task_id, quizzes)
    known = {qid: quizzes[qid] for qid, room in rooms.items() if room.get("state") == "known"}
    try:
        found = published_question_addresses(
            drive_root, [(task_id, qid, proven_publication(b)) for qid, b in known.items()],
            legacy={(task_id, qid) for qid, b in known.items() if quiz_needs_retention(b, (task_id, qid))})
    except Exception:
        log.debug("question card addresses unavailable for %s", task_id, exc_info=True)
        found = {}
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


def _readable_delivery(block: dict) -> bool:
    """Legacy blocks can omit delivery facts. Malformed ones prove neither absence nor a failed read."""
    delivery = block.get("delivery", {})
    return isinstance(delivery, dict) and all(isinstance(delivery.get(key, ""), str) for key in ("kind", "state"))


def _finite_question(row: dict) -> bool:
    """Check only what reaches the strict state encoder, including nested materials and secret facts."""
    pending = list(row.values())
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
        elif isinstance(value, float) and not math.isfinite(value):
            return False
    return True


def _native_question(task_id: str, quiz_id: str, block: dict, owner_wait: Any) -> dict:
    """Main's own question is already its native card in Main: its identity, text, lifecycle and the wait facts its
    rows say (a list names it by its words, a room's question row words it as the card does), as a Project's pointer
    carries them, a secret request's facts too; the rest of its form stays with the card."""
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.owner_quiz import secret_facts
    from ouroboros.project_dialogue import owner_wait_projection

    question = str(block.get("question") or "")
    row = {"task_id": task_id, "quiz_id": quiz_id, "chat_id": WEB_UI_CHAT_ID, "native": True,
           "quiz_state": block["state"], "ts": str(block.get("asked_at") or ""),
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
    current = {} if phase in _PARKED else activity.get("model_waits") or {}
    from ouroboros.deployment_policy import served_waits

    waits = served_waits({key: row for key, row in current.items()
                          if isinstance(row, dict) and human_required_model_wait(row, attempt)})
    from ouroboros.work_stop import activity_stop_view

    view = activity_stop_view(activity)
    # A stop that ends by itself may offer a Resume door all the same: a technical one, or the month's money.
    manual = (view["pause_cause"] != "authority" or view["stop"].get("auto_resume") is False) \
        and not view["stop"].get("returns_on")
    return waits, (phase in _PARKED and not activity.get("live")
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


@dataclass
class CurrentQuestions:
    """One observation. Only the public rows and gaps leave the gateway."""

    projects: dict | None = None
    rooms: Any = None
    rows: list = field(default_factory=list)
    gaps: list = field(default_factory=list)
    copies: list = field(default_factory=list)  # (pointer, its own witnessed publication chat)
    unread: bool = False
    _bindings_only: Any = field(default=None, init=False, repr=False)

    def prepare(self, root, asked):
        """Require all reservations, even on an empty or failed SQLite selection. Never retry a failed registry."""
        from ouroboros.project_admission import reserved_rooms
        from ouroboros.project_registry_recovery import InvalidProjectRegistry
        from ouroboros.projects_registry import RoomResolver

        attempted = self.projects is not None

        def registry(root):
            nonlocal attempted
            attempted = True
            try:
                self.projects = {row["id"]: row for row in reserved_rooms(root)}
            except Exception as exc:
                log.debug("Main decisions Project registry unavailable", exc_info=True)
                self.unread |= not isinstance(exc, (InvalidProjectRegistry, json.JSONDecodeError, UnicodeDecodeError))
                self.gaps.insert(0, {"reason": "project_registry_unavailable"})
                return {}  # no usable destinations; isolate this walk below
            return self.projects

        if asked:
            try:
                self.rooms = RoomResolver.for_tasks(root, asked, reserved=self.projects, read_reserved=registry)
            except Exception:
                log.debug("Main decision rooms unavailable", exc_info=True)
                self.unread = True
        if not attempted:
            registry(root)
        if self.projects is None:
            self._bindings_only, self.rooms = self.rooms, None  # never lend an empty chat index as proof

    def place(self, task_id, *, actor_chat=None, project_ids=None):
        if self._bindings_only is not None:
            # With no usable destinations the strict walk rejects every explicit binding,
            # including an ancestor's. Only an unbound task admitted in Main can stand.
            try:
                own = self._bindings_only.lineage(task_id)
                return (None, own) if own.get("chat_id") == 1 and self._bindings_only(task_id) == 0 else None
            except ValueError:
                return None  # the registry gap already accounts for this withheld room
            except Exception:
                log.debug("Main question binding unavailable: %s", task_id, exc_info=True)
                self.unread = True
                return None
        if self.rooms is not None:
            try:
                project = _bound_project(self.rooms, task_id, project_ids=project_ids)
                own = self.rooms.lineage(task_id)
                if project is None and own.get("chat_id") is None:
                    # Only a live wait may supply an address missing from an older task.
                    project = _project_at(self.rooms, actor_chat)
                return project, own
            except Exception as exc:
                log.debug("Main question room unavailable: %s", task_id, exc_info=True)
                self.unread |= _room_read_failed(exc)
        return None

    def display_rooms(self, task_id, quizzes, *, project_ids=None, actor_chat=None):
        """A legacy reservation of chat 1 applies to the published question, never to its hidden author."""
        place = self.place(task_id, project_ids=project_ids, actor_chat=actor_chat)
        main_project = None
        if place and place[0] is None and place[1].get("chat_id") == 0 and _asked_in_main(task_id, quizzes):
            try:
                main_project = _project_at(self.rooms, 1, project_ids)
            except Exception as exc:
                log.debug("Question's Main reservation unavailable: %s", task_id, exc_info=True)
                self.unread |= _room_read_failed(exc)
                place = None
        return _placed_questions(task_id, quizzes, place, main_project=main_project)


def _one_wait() -> Any:
    """One shared store wait for all the reads of an answer: past it each still tries once, without waiting."""
    from ouroboros import store
    from ouroboros.store_access import acquisition_until

    return acquisition_until(store.acquisition_deadline(store.STORE_WAIT_SEC))


def _question_documents(drive_root: Any) -> dict:
    """The set's members with their question fields, from one snapshot (``task_store.question_documents``).

    A failed batch is read once more, whole: members read apart from their documents could miss a question
    published between the two reads while another was delivered, and pass for a complete list."""
    from ouroboros.task_store import QuestionIndexUnavailable, question_documents

    try:
        return question_documents(drive_root)
    except QuestionIndexUnavailable:
        raise
    except Exception:
        log.debug("Main question batch unavailable; reading it once more", exc_info=True)
        return question_documents(drive_root)


def question_map(task_id: str, document: dict) -> dict:
    """Admit the question projection, not the task for execution. ``record_asked`` can write
    its own map before the task has a status. The field reader rejects explicit nulls."""
    from ouroboros.task_results import _admit_stored

    quizzes = document.get("owner_quiz")
    if document.get("status") is None:
        if document.get("task_id") != task_id or not isinstance(quizzes, dict):
            raise ValueError("Unconfirmed question record")
    else:
        _admit_stored(document, task_id, strict=True, noun="task result authority")
    if quizzes is not None and not isinstance(quizzes, dict):
        raise ValueError("Invalid question map")
    return quizzes or {}


def _current_fields(task_id: str, document: Any) -> tuple:
    """Return candidates, owner wait, task completeness and the ids of damaged forms.
    Keep identified damage for room proof even when it is the task's only candidate."""
    from ouroboros.owner_quiz import quiz_needs_retention
    from ouroboros.task_results import validate_task_id

    try:
        quizzes = question_map(validate_task_id(task_id), document)
        wait = {} if document.get("owner_wait") is None else document["owner_wait"]
        kept, damaged, whole = {}, set(), isinstance(wait, dict)
        for qid, raw in quizzes.items():
            if not isinstance(qid, str) or not qid.strip() or not isinstance(raw, dict) or raw.get("quiz_id") != qid:
                whole = False
                continue
            try:
                block = question_for_display(raw)
                if block is not None and _readable_delivery(block):
                    if quiz_needs_retention(block, (task_id, qid)):
                        kept[qid] = block
                    continue
            except Exception:
                log.debug("Main question block unavailable: %s %s", task_id, qid, exc_info=True)
            kept[qid] = raw
            damaged.add(qid)
        return kept, wait, whole, damaged
    except Exception:
        log.debug("Main question source unavailable: %s", task_id, exc_info=True)
        return {}, None, False, set()


def read_current_questions(drive_root: Any, projects: dict | None = None, *, readers: Any = ()) -> CurrentQuestions:
    """One projection of the owner_questions set for /api/state and Main's counts. Read members
    with their documents, then bindings with ancestry, then reservations unless Main lent its map.
    A damaged member leaves a gap beside the sound ones. A failed read also prevents reuse."""
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.owner_quiz import proven_publication
    from ouroboros.project_dialogue import project_question_pointer
    from ouroboros.task_store import QuestionIndexUnavailable

    current = CurrentQuestions(projects)
    with _one_wait():
        try:
            documents = _question_documents(drive_root)
        except Exception as exc:
            log.debug("Main question documents unavailable", exc_info=True)
            documents, current.unread = {}, True
            current.gaps.append({"reason": "question_index_unavailable" if isinstance(exc, QuestionIndexUnavailable)
                                 else "question_source_unavailable"})
        fields = {tid: _current_fields(tid, document) for tid, document in documents.items()}
        current.prepare(drive_root, [*(tid for tid, (quizzes, _, _, _) in fields.items() if quizzes), *readers])

    for task_id, (quizzes, owner_wait, whole, damaged) in fields.items():
        placed = current.display_rooms(task_id, quizzes) if quizzes else {}
        for quiz_id, block in quizzes.items():
            room, chat = placed[quiz_id], proven_publication(block)
            key = {"task_id": task_id, "quiz_id": quiz_id}
            if chat is None and quiz_id not in damaged:
                current.gaps.append({"reason": "publication_address_unknown", **key})
                continue
            if room["state"] != "known":
                whole = False
                continue
            if quiz_id in damaged:
                current.gaps.append({"reason": "question_form_unavailable", **key})
                continue
            project = current.rooms.reserved[room["project_id"]] if room["project_id"] else None
            if project is None and room["chat_id"] != WEB_UI_CHAT_ID:
                continue  # another known room; contextual project_id creates no mirror or gap
            try:
                row = (_native_question(task_id, quiz_id, block, owner_wait) if project is None else
                       project_question_pointer(key, block, project, owner_wait))
            except Exception:
                log.debug("Main question unreadable: %s %s", task_id, quiz_id, exc_info=True)
                current.unread = True
                row = None
            if row and _finite_question(row):
                current.rows.append(row)
                if project:
                    current.copies.append((row, chat))
            else:
                current.gaps.append({"reason": "question_form_unavailable", **key})
        if not whole:
            current.gaps.append({"reason": "question_source_unavailable", "task_id": task_id})
    current.rows.sort(key=lambda row: (str(row.get("ts") or ""), row["task_id"], row["quiz_id"]))
    return current


def activity_questions(root, details, current=None):
    """Finish the census rows, including waits whose answers have already left owner_questions.
    Their publication proof travels with the exact waited block, independent of today's room."""
    from ouroboros.owner_quiz import proven_publication
    from ouroboros.project_dialogue import project_question_pointer
    from ouroboros.task_activity_facts import enrich_activity

    if current is None:  # standalone census, without the list of current decisions
        current = CurrentQuestions()
        current.prepare(root, [row["activity_id"] for row, _ in details if row.get("owner_wait")])
    for activity, facts in details:
        try:
            enrich_activity(activity, facts, current.projects or {})
            wait, quiz = facts.get("owner_wait", {}), facts.get("quiz", {})
            if not (qid := wait.get("quiz_id")):
                continue
            tid = activity["activity_id"]
            pointer = None
            if quiz and not facts.get("private") and _readable_delivery(quiz):
                room = current.display_rooms(tid, {qid: quiz}, actor_chat=activity.get("chat_id"))[qid]
                if room.get("project_id"):
                    pointer = project_question_pointer({"task_id": tid, "quiz_id": qid, "wait_for_answer": True},
                                                       quiz, current.rooms.reserved[room["project_id"]], wait)
            if pointer and _finite_question(pointer):
                activity["required_question"] = pointer
                current.copies.append((pointer, proven_publication(quiz)))
                continue
        except Exception:
            log.debug("Required-question activity detail unavailable", exc_info=True)
            current.unread = True
        activity["required_question_unavailable"] = True


# What this one measurement decided of a census row that could offer its owner an action (``main_decisions_snapshot``'s
# ``verdicts``): ``OFFERED`` (a ``main_attention`` row, in its proven room), ``ELSEWHERE`` (another room's work, one
# this measurement does not cover) or ``UNCONFIRMED`` (its room could not be proven: a gap, never an offer).
OFFERED, ELSEWHERE, UNCONFIRMED = "offered", "elsewhere", "unconfirmed"


def _action_offer(activity: dict, expired: frozenset) -> tuple:
    """``(waits, close, withheld, offers)``: what a census row may ask its owner, before its room is proven.

    A quiz-bound owner_wait is represented by that exact question. Other model wait IDs and a Resume remain
    independent decisions, even when parallel work in this same task also has a required quiz. A parked row runs
    no wait loop and a pausing one stops at its boundary (an owner Pause interrupts a pre-dispatch wait:
    ``TaskModelWait.pre_dispatch_pause``), so neither offers a wait action; Resume follows the row's release rule.
    ``withheld``: a Close the census withheld (``expired``), its Stop only."""
    parked = activity.get("phase") in _PARKED
    waits = {} if parked else activity.get("model_waits") or {}
    close = activity.get("close_expired") if parked else None
    withheld = parked and not close and str(activity.get("activity_id") or "") in expired
    return waits, close, withheld, bool(waits or close or withheld or parked and activity.get("can_resume"))


def _carries_binding(rooms, activity):
    """Only an exact address taken from a binding can follow that Project to a new chat.
    Check the census's possible sources (``work_projection.durable_binding``) in the prepared selection."""
    for key in ("activity_id", "parent_task_id", "root_task_id"):
        if (tid := activity.get(key)) and (row := rooms.recorded_binding(tid)):
            return binding_address(row) == (activity["project_id"], activity["chat_id"])
    return False


def main_decisions_snapshot(drive_root: Any, activities: list[dict], bindings: dict,
                            *, activities_complete: bool = True, bindings_complete: bool = True,
                            verdicts: dict | None = None, recovery_rooms: dict | None = None,
                            expired: frozenset = frozenset(), question_reads: dict | None = None) -> dict:
    """Return complete current question forms and existing human recovery controls.

    ``verdicts`` is an out-parameter (as the census's ``decision_owners``): task id to what this measurement decided
    of that row's owner action, ``{"state": OFFERED, "room": <chat id>, "waits": {...}, "resume": bool}`` (the one
    address and availability ``main_attention`` carries), ``{"state": ELSEWHERE}`` or ``{"state": UNCONFIRMED}``. The
    work projection places its owner turn by it, so a room's amber and Main's pill never answer from two reads.
    ``recovery_rooms`` maps requested Panic member IDs to optional room fields from the same authority;
    an unresolved label never drops an already observed hold or supplies a Resume decision.
    ``expired`` names parks whose hard deadline passed while the census withheld their Close: their row says
    ``deadline_expired`` with the Stop the census already allows, never a token, Resume or hold write.
    ``question_reads`` carries the census's rows and wait facts for placement here, and ``unread``
    once a read here or there failed, so that this answer is not the last word of its revision.

    Project lookup uses the complete registry, including archived/deleting rows;
    a sidebar display limit never changes destination or visibility authority.
    Questions and attention rows share one reading (``read_current_questions``): ONE strict
    registry snapshot, read even when nothing waits, and ONE strict room rule prepared for every
    row asked here (never a lineage read or a registry parse per row), within one store wait.
    """
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.gateway.work_projection import WorkBindings
    from ouroboros.project_admission import routed_reservation

    census = bindings if isinstance(bindings, WorkBindings) else None
    verdicts = {} if verdicts is None else verdicts
    reads = {} if question_reads is None else question_reads
    unaddressed = reads.pop("unaddressed", ())
    details = reads.pop("details", ())
    # A wait may live only in the unread handoffs. Check its room just as for a live offer.
    missing_waits = {row["activity_id"] for row, facts in details
                     if facts.get("unavailable") and row.get("phase") not in _PARKED}
    readers = [row["activity_id"] for row, _ in details if row.get("owner_wait")]
    for activity in activities if bindings_complete else ():
        task_id = str(activity.get("activity_id") or "")
        if task_id and (task_id in (recovery_rooms or ()) or activity.get("phase") != "unknown"
                        and (task_id in missing_waits or _action_offer(activity, expired)[-1])):
            readers += [str(activity[key]) for key in ("activity_id", "parent_task_id", "root_task_id") if activity.get(key)]
    with _one_wait():
        current = read_current_questions(drive_root, readers=readers)
        activity_questions(drive_root, details, current)
        if current.copies:
            from ouroboros.chat_references import name_question_copies
            try:
                name_question_copies(drive_root, current.copies)
            except Exception:  # the questions stand without an address, never with a guessed one
                log.debug("Main question addresses unavailable", exc_info=True)
                current.unread = True
    if current.unread or not bindings_complete:
        reads["unread"] = True
    projects = current.projects or {}
    native_rooms_known = bindings_complete and current.projects is not None
    gaps = [] if bindings_complete else [{"reason": "task_bindings_unavailable"}]
    attention, action_gaps = [], list(gaps)
    if current.projects is None:
        action_gaps.append({"reason": "project_registry_unavailable"})
    gaps += current.gaps

    def action_project(activity, *, admitted=True):
        """Return the proven Project, None to keep the live address, or raise if the read failed."""
        if current.rooms is None:
            raise ValueError("task rooms unavailable")
        return _bound_project(current.rooms, activity["activity_id"], activity.get("parent_task_id"),
                              activity.get("root_task_id"), admitted=admitted)

    for activity in activities:
        task_id = str(activity.get("activity_id") or "")
        chat_id = activity.get("chat_id")
        if chat_id == 0 and task_id in unaddressed:
            chat_id = None  # no binding replaced the census's wire default
        scoped = projects.get(str(activity.get("project_id") or ""))
        if not task_id:
            continue
        if native_rooms_known and recovery_rooms is not None and task_id in recovery_rooms:
            try:
                actual = action_project(activity) or _project_at(current.rooms, chat_id)
                if actual:
                    recovery_rooms[task_id] = {"project_id": str(actual["id"]), "chat_id": actual["chat_id"]}
                elif type(chat_id) is int:
                    recovery_rooms[task_id] = {"chat_id": chat_id}  # an admitted chat never inherits its lease ID
            except Exception as exc:
                if _room_read_failed(exc):
                    reads["unread"] = True
                log.debug("Panic recovery room unavailable for %s", task_id, exc_info=True)
        # Main work can lease a Project's folder. Its scope alone never supplies a room.
        main = type(chat_id) is int and chat_id == WEB_UI_CHAT_ID
        possible_project = chat_id is None or type(chat_id) is int and chat_id > 0
        # The live census skips ended ancestors. Only the strict walk can exclude their moves.
        nested = bool({str(activity.get(key) or "") for key in ("parent_task_id", "root_task_id")} - {"", task_id})
        check_pair = current.projects is not None and chat_id is not None and activity.get("project_id")
        if check_pair and not scoped and current.rooms is None and not nested and bindings_complete:
            # An unread ancestor may override this pair. The census can identify its own
            # binding, never offer the action in the absence of the strict reader.
            check_pair = census is not None and _carries_binding(census, activity)
        if not main and (not possible_project or not (scoped or check_pair)):
            # ELSEWHERE keeps the original chat's turn. An unread move can be its only link to a Project.
            unplaced = census is not None and task_id in census.unplaced
            uncertain = possible_project and (unplaced or current.projects is None and activity.get("project_id"))
            verdicts[task_id] = {"state": UNCONFIRMED if uncertain else ELSEWHERE}
            continue
        if activity.get("phase") == "unknown":
            continue  # it already marks the census incomplete
        current_waits, close, withheld, offers = _action_offer(activity, expired)
        if not offers and task_id not in missing_waits:
            continue
        mismatch = not main and chat_id is not None and (not scoped or chat_id != scoped["chat_id"])
        # Without bindings only a root at its registered address stands. A different
        # chat may be the Project's old address, not proof of another room's turn.
        if not native_rooms_known and (main or nested or mismatch or chat_id is None):
            verdicts[task_id] = {"state": UNCONFIRMED}
            continue
        try:
            # A root must carry the exact old binding. A helper may instead have inherited
            # a provisional pair. Never let a reassigned chat stand in for a real move.
            if mismatch and not nested and current.rooms is not None and not _carries_binding(current.rooms, activity):
                verdicts[task_id] = {"state": ELSEWHERE}
                continue
            project = action_project(activity, admitted=not mismatch) if native_rooms_known else None
            if mismatch and project is None:
                verdicts[task_id] = {"state": ELSEWHERE}
                continue
            if project is None and not main:
                if chat_id is None:
                    raise InvalidBinding("A Project scope alone supplies no action address")
                project = routed_reservation(drive_root, chat_id, rows=[scoped])
                if project is None:
                    raise ValueError("Unconfirmed Project address")
        except Exception as exc:
            if _room_read_failed(exc):
                reads["unread"] = True
            action_gaps.append({"reason": "action_room_unknown", "task_id": task_id})
            verdicts[task_id] = {"state": UNCONFIRMED}
            continue
        if task_id in missing_waits:
            action_gaps.append({"reason": "model_wait_action_unknown", "task_id": task_id})
            if not offers:
                continue
        placed = {}
        if project:
            placed = {"project_id": project["id"], "chat_id": project["chat_id"]}
        elif activity.get("project_id"):
            placed = {"project_id": ""}  # Main's own row points at no Project
        attempt = int(activity.get("task_attempt") or 1)
        for key, row in current_waits.items():
            if (isinstance(row, dict) and row.get("state") == "waiting"
                    and row.get("task_attempt") == attempt
                    and (not isinstance(row.get("requires_owner_action"), bool)
                         or not isinstance(row.get("revision"), int)
                         or isinstance(row.get("revision"), bool) or row["revision"] < 1)):
                action_gaps.append({"reason": "model_wait_action_unknown", "task_id": task_id, "wait_id": key})
        # The census owner derived can_resume from the row's release rule: own
        # Pause, an unheld sleep and a self-reconciling hold stay quiet.
        waits, can_resume = owner_actions(activity)
        if not waits and not can_resume and not close and not withheld:
            continue
        from ouroboros.work_stop import activity_stop_view, refusal_view, stop_view
        cause = activity_stop_view(activity)["pause_cause"]
        room = placed.get("chat_id", chat_id)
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
    return {"current_questions": current.rows, "current_questions_complete": not gaps,
            "current_questions_gaps": gaps,
            "main_attention": attention, "main_attention_complete": activities_complete and not action_gaps,
            "main_attention_gaps": action_gaps}
