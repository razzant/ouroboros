"""One accepted owner Reply: decide who answers, without creating another owner row."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from ouroboros.room_reader import dispatch_held, drains_mail, owner_visible_reader
from ouroboros.store import StoreError

log = logging.getLogger(__name__)
_LINEAGE = ("metadata", "root_task_id", "parent_task_id", "delegation_role", "original_task_id", "timeout_retry_from")
RETURN_TOOL = "send_user_message"  # how an addressed work answers in its source room (``open_work_reply_ids``)


@dataclass
class WorkReply:
    outcome: str  # delivered, fallback (no append), or unconfirmed (do not execute twice)
    target: str = ""  # the work's one physical attempt now (a retry chain's leaf), never a predecessor's id
    task: dict = field(default_factory=dict)
    room: int = 0
    reason: str = ""
    quote: dict = field(default_factory=dict)
    logical: str = ""  # its logical root: the key of its Stop, Pause and acceptance fence, its descendants' root
    observer_exclusions: tuple[str, ...] = ()  # known card, root and attempt IDs; exclusion only, never routing proof


def answered_elsewhere(text, reply) -> bool:
    """An addressed Reply never spends the room's pick, and neither does a host command."""
    from ouroboros.owner_commands import read_command

    return (isinstance(reply, dict) and "work_task_id" in reply) or bool(read_command(text).name)


def letter_author(reply) -> str:
    """The foreground turn whose letter this accepted Reply quotes, when acceptance left it the room's ordinary input
    (``chat_references._outgoing_reply_work``); "" for any other Reply. The words are that turn's alone: its own next
    words where it reads this very chat, else by its address (``server_owner_routing._address_work_reply``)."""
    from ouroboros.peer_letter_reply import captured

    return str(reply.get("task_id") or "") if captured(reply) and reply.get("ordinary") is True else ""


def letter_author_away(task) -> bool:
    """The letter's foreground author is still at work but has parked or detached. Stop can leave the pause on file."""
    from ouroboros.budget_pause import LIVE_PAUSE_STATES, saved_budget_pause
    from ouroboros.task_status import SETTLED_STATUSES

    return task.get("status") not in SETTLED_STATUSES and bool(
        task.get("detached_at") or saved_budget_pause(task).get("state") in LIVE_PAUSE_STATES)


def letter_author_reads(root, reply) -> bool:
    """Whether that turn takes words now, its first result saved or not, in whichever chat of my human's it runs (its
    letter's row names it): they are its alone, so they choose neither the room's model nor its recipient for a file."""
    from ouroboros.chat_chain import parse_address
    from ouroboros.conversation_lease import OWNER_CONVERSATION, author_intake_accepting
    from ouroboros.task_results import load_task_result

    author = letter_author(reply)
    if not author:
        return False
    if author_intake_accepting(root, author, f"{OWNER_CONVERSATION}{parse_address(reply['row_address'])['chat_id']}"):
        return True
    # A turn can park or detach during the long read. A pause is saved before intake closes.
    # Dispatch rechecks the actual recipient under its mail lock.
    return letter_author_away(load_task_result(root, author, strict=True) or {})


def _live_task(ctx, tid, pending=None):
    """The live physical row. A census may lend its pending index; admission reads the queue again."""
    from supervisor.workers import direct_chat_turn, get_direct_chat_agent

    if meta := getattr(ctx, "RUNNING", {}).get(tid):
        return meta.get("task", meta), meta, True
    waiting = (pending.get(tid) if pending is not None else
               next((row for row in getattr(ctx, "PENDING", ()) if row.get("id") == tid), None))
    if waiting is not None:
        return waiting, waiting, False
    if direct := direct_chat_turn(tid):
        return direct, get_direct_chat_agent(tid), True
    return {}, None, False


def _task(ctx, tid):
    from ouroboros.task_results import load_task_result

    live = _live_task(ctx, tid)
    return live if live[0] else (load_task_result(ctx.DRIVE_ROOT, tid, strict=True) or {}, None, False)


def _host_quote(ctx, source_ref, accepted, reply):
    from ouroboros.owner_relay import captured_selection, owner_quote, owner_row_source, quotable_owner_row
    from ouroboros.project_dialogue import resolve_owner_message_source

    row = accepted or resolve_owner_message_source(ctx.DRIVE_ROOT, source_ref)
    if not (row and row.get("source") == "web" and owner_row_source(row)[0] == source_ref
            and (saved := row.get("reply_to")) and all(saved.get(k) == reply.get(k) for k in ("address", "work_task_id"))
            and quotable_owner_row(row, ctx.DRIVE_ROOT)):
        return {}
    if selection := captured_selection(ctx.DRIVE_ROOT, row, reply):
        row = {**row, "_owner_reply_target": selection}
    return owner_quote(ctx.DRIVE_ROOT, row)


def _room(resolver, tid, task):
    """The room a work answers in now: its nearest Project binding (a move included), else the chat it was born in."""
    return int(resolver(tid) or task.get("chat_id") or 0)


def _admissible(ctx, room, task, reply):
    """Main and an active Project hold my human's works, whoever began them. The work's own owner door (``run_origin``'s
    ``owner_ingress``: never an intake key, a transport or a number) is required when following an ordinary letter to
    its author, and when delivering a letter Reply outside Main or an active Project (e.g. to a Telegram-opened work)."""
    from ouroboros.dialogue_provenance import run_origin
    from ouroboros.peer_letter_reply import captured
    from ouroboros.project_admission import reserved_project_for_chat

    letter = bool(captured(reply))
    opened = run_origin(task)["owner_ingress"]
    if room <= 0 or (letter and reply.get("ordinary") is True and not opened):
        return False
    if room == 1:
        return True
    project = reserved_project_for_chat(ctx.DRIVE_ROOT, room)
    return project.get("lifecycle") == "active" if project else letter and opened


def recorded_reply_place(binding: dict) -> list | None:
    """Normalize a door's already recorded recipient, without resolving a current room."""
    room = str(binding.get("chat_id") or "")
    project = binding.get("project_id") or ""
    if room == "1" and not project:
        return [room, ""]
    if room.isascii() and room.isdecimal() and int(room) > 1 and isinstance(project, str) and project:
        return [room, project]
    return None


def received_place(root, task_id) -> list | None:
    """The active Project's ``[room, project]`` or Main's ``["1", ""]`` at Reply intake; ``None`` if unproved."""
    from ouroboros.project_admission import reserved_project_for_chat
    from ouroboros.projects_registry import RoomResolver

    try:
        resolver = RoomResolver(root, strict=True)
        room = resolver(task_id)
        if room == 0:  # no resolved Project does not make this work Main
            return ["1", ""] if resolver.lineage(task_id).get("chat_id") == 1 else None
        project = reserved_project_for_chat(root, room)
    except Exception:  # an unread binding proves no place; it never fails the caller
        log.debug("Room of %s unreadable for a Reply's place", task_id, exc_info=True)
        return None
    pid = project.get("id")
    active = project.get("lifecycle") == "active" and project.get("chat_id") == room
    return [str(room), pid] if active and isinstance(pid, str) and pid else None


_ANCESTOR_HOPS = 64  # integrity bound: a corrupted parent chain never makes one Reply read without limit


def _lineage_of(read, tid):
    """TID's typed lineage from the caller's row reader, None when nothing records it."""
    from ouroboros.task_results import resolve_task_lineage

    task = read(tid)
    return resolve_task_lineage(tid, **{key: task.get(key) for key in _LINEAGE}) if task else None


def _logical_root(read, lineage):
    """The logical root of the card whose ``lineage`` this is, "" when an old row's ancestry proves none.

    A root, a retry attempt and a child that records its root answer from ``root_task_id``. An old nested child names
    only its parent: its parents' own rows are followed until one records its root or is one, and the root so found
    must have a root's row. A parent with no row, a cycle, a chain past the bound or a top that is no root proves
    nothing: no addressee is guessed from a nearer ancestor."""
    walked = set()
    while not lineage["is_root_task"] and lineage["root_task_id"] == lineage["task_id"]:
        walked.add(lineage["task_id"])
        parent = lineage["parent_task_id"]
        if not parent or parent in walked or len(walked) > _ANCESTOR_HOPS:
            return ""
        if not (lineage := _lineage_of(read, parent)):
            return ""
    root = lineage["root_task_id"]
    if not walked:
        return root
    found = _lineage_of(read, root)
    return root if found and found["is_root_task"] else ""


def _recipient_lineage(ctx, quoted):
    """The card's proved logical root and the start of its physical retry lookup; neither proves a room."""
    def read(tid):
        return _task(ctx, tid)[0]

    if not (lineage := _lineage_of(read, quoted)):
        return "", ""
    logical = _logical_root(read, lineage)
    return logical, quoted if lineage["is_root_task"] else logical


def _recipient(ctx, quoted):
    from ouroboros.cancel_intents import _validated_single_cancel_target

    logical, start = _recipient_lineage(ctx, quoted)
    if not logical:
        return "", "", {}, None, False
    tid = _validated_single_cancel_target(ctx.DRIVE_ROOT, start)
    return logical, tid, *_task(ctx, tid)


def accepted_reply_attachment_route(root, quoted, attachments, *, reply=None):
    """Pin a Reply's original to its actual work at row acceptance, never during mail delivery."""
    from types import SimpleNamespace

    from ouroboros.cancel_intents import CancelIntentLineageIndeterminate
    from ouroboros.projects_registry import RoomResolver
    from ouroboros.route_choice import route_settings_view
    from ouroboros.tools.vision_media_recipient import addressed_media_route
    from supervisor import queue

    if not quoted or route_settings_view() is None:
        return None
    ctx = SimpleNamespace(DRIVE_ROOT=root, RUNNING=queue.RUNNING, PENDING=queue.PENDING)
    try:
        _, tid, task, carrier, _ = _recipient(ctx, quoted)
        if carrier is not None and owner_visible_reader(task) and _admissible(
                ctx, _room(RoomResolver(root, strict=True), tid, task), task, reply):
            return addressed_media_route(task, tid, attachments, root)
    except (OSError, StoreError, ValueError, CancelIntentLineageIndeterminate):
        log.debug("Reply attachment recipient could not be confirmed", exc_info=True)
    return None


def _reading(task, drive_root):
    """Same Consciousness Off/Panic gate as dispatch: held autonomous work keeps words as context."""
    from supervisor.consciousness_carriers import autonomous_work_enabled

    return "reading" if autonomous_work_enabled(task, drive_root) else "paused"


def _state(ctx, tid, logical, task, drive, carrier, running, *, observer=False, recipient_ids=frozenset()):
    """``reading`` | ``paused`` | ``not_reading`` for the physical attempt TID under its logical root's controls.

    An explicit Reply reads further than ordinary room intake: a queued or woken row and a running handoff with
    no intake fact of its own yet (preparing) take it at their first drain; an unheld cold sleep wakes for it. This
    handoff's positive final close (the loop's last drain, or its end before the stored result), a crashed writer's
    standing open fact, a settled result, a sealed answer, a Stop or an executor with no mail loop read nothing. A park
    leaves no fact (``conversation_lease.root_intake``) and is judged by its own durable pause row until the row is
    parked; a close or dead writer of an EARLIER handoff of the same attempt (a preserved wait's, before its next put)
    proves nothing: that attempt prepares again. An owner Pause, a hold, money, Consciousness Off/Panic over autonomous
    work (``autonomous_work_enabled``) or a park other than an unheld sleep keep the words for the work's later drain
    while the source room answers. A Project observer that will share with its tree gets no ordinary queued row;
    its logical tree must agree with the canonical retry authority. A proved attempt of the addressee is no observer,
    even when that proof arrives too late for addressed delivery."""
    from ouroboros.budget_pause import STATE_PAUSED, STATE_PAUSING, budget_pause_row, exact_pause_marker
    from ouroboros.cancel_intents import CancelIntentLineageIndeterminate, _validated_retry_root, cancel_pending
    from ouroboros.conversation_lease import author_intake_accepting, author_intake_closed, author_intake_stale, task_attempt
    from ouroboros.owner_mailbox import mailbox_drain_ended
    from ouroboros.owner_pause import fence_closed, read_fence
    from ouroboros.room_reader import unheld_cold_sleep
    from supervisor.queue import ACCEPTANCE_FENCES
    from supervisor.queue_transitions import budget_pause_fact

    if carrier is None or not drains_mail(task):
        return "not_reading"
    try:
        alias, attempts = _validated_retry_root(ctx.DRIVE_ROOT, tid, task_hint=task)
    except CancelIntentLineageIndeterminate:
        return "not_reading"  # a Stop that may cover this attempt is never escaped
    if (observer and logical != (alias or tid)) or (attempts and not recipient_ids.isdisjoint(attempts)):
        return "not_reading"
    if any(cancel_pending(ctx.DRIVE_ROOT, key) for key in {tid, alias} - {""}):
        return "not_reading"
    if fence_closed(read_fence(ctx.DRIVE_ROOT, logical)) or dispatch_held(task):
        return "paused"
    if (ACCEPTANCE_FENCES.get(logical) or {}).get("status") == "sealed" or mailbox_drain_ended(drive, tid):
        return "not_reading"
    fences = getattr(ctx, "BUDGET_ROOT_FENCES", None)
    if not running and unheld_cold_sleep(drive, tid, task, fences=fences, canonical=ctx.DRIVE_ROOT):
        return _reading(task, ctx.DRIVE_ROOT)
    if budget_pause_fact(task, fences) is not None:
        return "paused"
    if not running:
        return "not_reading" if observer or task.get("_terminalization_retry") else _reading(task, ctx.DRIVE_ROOT)
    attempt = (carrier.get("attempt") if isinstance(carrier, dict) else None) or task_attempt(task)
    # A park of this attempt is durable before its loop leaves (``BudgetPauseRequested``), and the loop drains no
    # more, open fact or not, until the supervisor parks the row (``install_exact_budget_pause``): judged as that row
    # will be, an unheld sleep or detach takes the words and any other park keeps them as context. A granted, consumed
    # or older attempt's pause is no park of this handoff.
    pause = budget_pause_row(task.get("budget_drive_root") or ctx.DRIVE_ROOT, tid)
    if pause.get("state") in (STATE_PAUSING, STATE_PAUSED) and pause.get("task_attempt") == attempt:
        parked = {**task, "_budget_pause": exact_pause_marker(pause, default_root=str(task.get("root_task_id") or tid))}
        return _reading(task, ctx.DRIVE_ROOT) if unheld_cold_sleep(drive, tid, parked, fences=fences, canonical=ctx.DRIVE_ROOT) else "paused"
    handoff = str(carrier.get("phase_generation") or "") if isinstance(carrier, dict) else ""
    if author_intake_accepting(drive, tid, attempt=attempt):
        return _reading(task, ctx.DRIVE_ROOT)
    # Not accepting: this handoff's positive final close (the loop's last drain, or its end before the stored result),
    # or a crashed writer's open fact nobody drains again — both read nothing. No fact of this handoff at all is
    # preparing, which takes the Reply at its first drain.
    if (author_intake_closed(drive, tid, "", attempt=attempt, handoff=handoff)
            or author_intake_stale(drive, tid, attempt=attempt, handoff=handoff)):
        return "not_reading"
    return _reading(task, ctx.DRIVE_ROOT)


def letter_readers(ctx, tid: str) -> list:
    """``(attempt, logical root)`` of each work a host letter to TID may reach, in order: itself, then whoever a Reply to
    its card would (a helper's root, an ended attempt's retry). A lineage that cannot be read now raises; one that
    proves nobody names only TID."""
    from ouroboros.cancel_intents import CancelIntentLineageIndeterminate, _validated_single_cancel_target

    logical, start = _recipient_lineage(ctx, tid)
    try:
        heir = _validated_single_cancel_target(ctx.DRIVE_ROOT, start) if start else ""
    except CancelIntentLineageIndeterminate as exc:
        if isinstance(exc.__cause__, StoreError):
            raise exc.__cause__
        heir = ""
    return [(tid, logical or tid), *([(heir, logical)] if heir and heir != tid else [])]


def mail_letter(ctx, tid: str, logical: str, letter: str, *, states=("reading", "paused"), **facts) -> str:
    """Write one host LETTER into TID's mailbox while TID is in one of STATES, by the rule a Reply is admitted by, asked
    under that mail lock (never the queue lock): ``taken``; ``not_reading`` when it has no live row or is in another
    state, and nothing is written into the drive of an ended work; ``later`` when neither is proved now (a busy lock)."""
    from ouroboros.owner_mailbox import write_task_message
    from supervisor.queue_timeouts import _task_drive_for_task

    def home(task):
        return _task_drive_for_task(task, tid, canonical=ctx.DRIVE_ROOT)

    task, carrier, _running = _live_task(ctx, tid)
    if carrier is None:
        return "not_reading"
    drive, seen = home(task), []

    def admit() -> bool:
        task, carrier, running = _live_task(ctx, tid)
        seen.append(_state(ctx, tid, logical, task, drive, carrier, running)
                    if carrier is not None and home(task) == drive else "not_reading")
        return seen[0] in states

    if write_task_message(drive, letter, tid, admit=admit, **facts):
        return "taken"
    return "not_reading" if seen and seen[0] not in states else "later"


# States whose work keeps the words as context while the source room answers.
_CONTEXT_STATES = ("paused", "cannot_answer")


def _recipient_state(ctx, tid, logical, task, drive, carrier, running):
    """``_state`` for the one that must answer: a work that would read but withholds its return tool
    (``send_user_message``, by name, unconditionally) is ``cannot_answer``: the room answers and the work keeps the
    words as context, as a paused one does. Other readers hear it as context and need no return tool (``_reads_in``)."""
    from ouroboros.consciousness_authority import task_disabled_tools

    state = _state(ctx, tid, logical, task, drive, carrier, running)
    return "cannot_answer" if state == "reading" and RETURN_TOOL in task_disabled_tools(task) else state


def reply_media_route(_root, _task, tid, _refs, _reply, accepted):
    """Foreground and addressed delivery carry only the accepted row's pin for this exact physical recipient."""
    pin = (accepted or {}).get("_attachment_route")
    return dict(pin) if isinstance(pin, dict) and pin.get("task_id") == tid else None


def route_work_reply(ctx, reply, source_ref, accepted):
    """A proven non-reader falls back; a possibly written relay never does.

    The queue row selects the reader, not an authorization to append. Recheck its
    attempt, room and controls under the same mail lock as the reader's final close.
    A sleep's grant still goes through the ordinary owner pause/custody vetoes.
    The accepted words are quoted whatever happens to their destination: the source
    room's readers still hear them. A letter's ordinary Reply names its author the
    same way (``letter_author``), behind that turn's own owner door (``_admissible``).
    """
    from ouroboros.cancel_intents import CancelIntentLineageIndeterminate, _validated_single_cancel_target
    from ouroboros.owner_relay import ROUTED_BY_HEAD, RelayWriteUnconfirmed, write_relay
    from ouroboros.projects_registry import RoomResolver
    from supervisor.queue_timeouts import _task_drive_for_task

    try:
        quote = _host_quote(ctx, source_ref, accepted, reply)
    except (OSError, StoreError, ValueError):
        log.debug("Accepted Reply could not be quoted", exc_info=True)
        quote = {}
    author = letter_author(reply)
    quoted = str(reply.get("work_task_id") or author)
    unresolved = WorkReply("fallback", reason="unresolved", quote=quote,
                           observer_exclusions=(quoted,) if quoted else ())
    if not quoted:
        return unresolved
    try:
        logical, start = _recipient_lineage(ctx, quoted)
        if not logical:
            return unresolved
        unresolved.observer_exclusions += (logical,)
        tid = _validated_single_cancel_target(ctx.DRIVE_ROOT, start)
        unresolved.observer_exclusions += (tid,)
        task, live, running = _task(ctx, tid)
        if not owner_visible_reader(task):
            return unresolved
        room = _room(RoomResolver(ctx.DRIVE_ROOT, strict=True), tid, task)
        if not _admissible(ctx, room, task, reply):
            return unresolved
        drive = _task_drive_for_task(task, tid, canonical=ctx.DRIVE_ROOT)
        state = _recipient_state(ctx, tid, logical, task, drive, live, running)
    except (OSError, StoreError, ValueError, CancelIntentLineageIndeterminate):
        log.debug("Exact Reply destination could not be proved", exc_info=True)
        return unresolved
    result = WorkReply("fallback", tid, task, room, state, quote, logical, observer_exclusions=(quoted,))
    if not quote or state == "not_reading":
        return result

    def still_reading():
        """The row as it stands under the mail lock, on the same mailbox: a running work parked meanwhile (a cold
        sleep, a Pause) or dispatched again is judged as it is now, never refused for having moved."""
        nonlocal state, room, live
        current, carrier, current_running = _task(ctx, tid)
        if (carrier is None or not owner_visible_reader(current)
                or _task_drive_for_task(current, tid, canonical=ctx.DRIVE_ROOT) != drive):
            state = "not_reading"
            return False
        live, room = carrier, _room(RoomResolver(ctx.DRIVE_ROOT, strict=True), tid, current)  # a move while it waited
        state = (_recipient_state(ctx, tid, logical, current, drive, carrier, current_running)
                 if _admissible(ctx, room, current, reply) else "not_reading")
        return state == "reading"

    args = dict(note="", quotes=[quote], chat_id=int(source_ref["chat_id"]), teller_task_id="",
                canonical_root=ctx.DRIVE_ROOT, client_surface=accepted.get("client_surface") if accepted else None)
    relay_id = f"work-reply:{source_ref['row_sha256']}"
    pin = reply_media_route(ctx.DRIVE_ROOT, task, tid, None, reply, quote.get("owner_row"))
    try:
        entry, fresh = write_relay(drive, tid, relay_id=relay_id, work_reply=True, admit=still_reading,
                                   attachment_route=pin, **args)
    except RelayWriteUnconfirmed:
        log.warning("Addressed Reply mailbox outcome unconfirmed for %s", tid, exc_info=True)
        result.outcome, result.room = "unconfirmed", room
        return result
    except (OSError, StoreError, ValueError):
        log.warning("Could not admit addressed Reply to %s", tid, exc_info=True)
        result.room, result.reason = room, "unresolved"
        return result
    result.room = room
    if entry:
        result.outcome = "delivered"
        if fresh:
            _note_owner_mail(logical, live)
    else:
        result.reason = state
        if state in _CONTEXT_STATES:
            try:
                write_relay(drive, tid, relay_id=f"handled:{relay_id}", **args,
                            host_carried={"went_to": ROUTED_BY_HEAD, "handled_by_source_room": True})
            except (OSError, StoreError, ValueError):
                log.warning("Could not retain the contextual Reply for %s work %s", state, tid, exc_info=True)
    return result


def owner_message_landed(fence) -> bool:
    """New owner words reached a root: its active acceptance fence (``supervisor.queue.ACCEPTANCE_FENCES``, the
    caller holds that lock) counts them, so its seal revises instead of closing over them. True when it moved."""
    if not isinstance(fence, dict) or str(fence.get("status") or "") != "active":
        return False
    fence["owner_message_generation"] = int(fence.get("owner_message_generation") or 0) + 1
    return True


def _note_owner_mail(logical, carrier):
    from supervisor.queue import ACCEPTANCE_FENCES, _queue_lock, persist_queue_snapshot

    lock = None if isinstance(carrier, dict) else getattr(carrier, "_owner_message_admission_lock", None)
    if lock is not None:  # an inline turn counts its own generation, as a direct delivery does
        with lock:
            carrier._owner_message_generation = int(getattr(carrier, "_owner_message_generation", 0) or 0) + 1
        return
    with _queue_lock:  # never under the recipient's mail lock
        changed = owner_message_landed(ACCEPTANCE_FENCES.get(logical))
    if not changed:
        return
    try:
        persist_queue_snapshot(reason="acceptance_fence_owner_message")
    except (OSError, StoreError):
        log.warning("Addressed Reply was saved; queue generation publication failed", exc_info=True)


def _reader_project(resolver, tid, logical, task, *, admitted_on_gap=False):
    """Current binding wins over admission. Only observers of an already proved room may use admission on a gap."""
    from ouroboros.projects_registry import project_binding_for_task

    admitted = str(task.get("project_id") or "")
    try:
        bindings = resolver.bindings
        for key in dict.fromkeys((tid, logical)):
            if bound := project_binding_for_task(resolver.root, key, strict=True, bindings_snapshot=bindings):
                return bound["project_id"]
    except (OSError, StoreError, ValueError) as exc:
        if not admitted_on_gap or not admitted:
            raise
        log.warning("Reply observer %s: %s reading binding; checking admitted Project %s", tid, type(exc).__name__, admitted)
    return admitted


def _observer_projects(root, source_room, source_project, delivery):
    """Read only the two possible Project appearances, keeping the source proof if a mirror read fails."""
    from ouroboros.project_admission import reserved_project_for_chat, reserved_rooms
    from ouroboros.projects_registry import RoomResolver
    from ouroboros.room_membership import read_room_fact, row_rooms

    resolver = RoomResolver(root, strict=True)
    if not source_project and delivery.room in (0, 1):
        return resolver, {}, set()

    def unavailable(exc):
        log.warning("Reply Project appearance partly unavailable", exc_info=exc)

    if not (rows := read_room_fact(reserved_rooms, root, on_unreadable=unavailable)):
        return resolver, {}, set()
    resolver = RoomResolver(root, strict=True, reserved={row["id"]: row for row in rows})
    requested = {source_room: source_project} if source_project else {}
    if delivery.room not in (0, 1, source_room):
        pid = read_room_fact(_reader_project, resolver, delivery.target, delivery.logical, delivery.task,
                             on_unreadable=unavailable)
        if pid:
            requested[delivery.room] = pid
    seen = row_rooms(source_room, delivery.quote["owner_row"], {row["chat_id"] for row in rows}, resolver,
                     on_unreadable=unavailable)
    projects = {}
    for room in requested.keys() & seen:
        project = read_room_fact(lambda: reserved_project_for_chat(root, room, rows=rows), on_unreadable=unavailable)
        if (project and project.get("id") == requested[room]
                and project.get("lifecycle") == "active" and "closed" not in project):
            projects[project["id"]] = room
    trees = set(projects) if delivery.outcome == "delivered" else (
        projects.keys() & {source_project} if delivery.outcome == "fallback" else set())
    return resolver, projects, trees


def _reads_in(ctx, tid, audience, *, main, recipient_ids, pending=None):
    """The current reader's Project/room, tree, drive and carriage class, or none. Only an unheld cold Project
    observer can share while pending. Reuse the addressed Reply's controls, not its need for a return tool."""
    from ouroboros.install_identity import require_owned_root, require_task_roots
    from ouroboros.task_results import resolve_task_lineage
    from supervisor.queue_timeouts import _task_drive_for_task

    task, carrier, running = _live_task(ctx, tid, pending)
    if carrier is None or not owner_visible_reader(task):
        return None
    lineage = resolve_task_lineage(tid, **{key: task.get(key) for key in _LINEAGE})
    if not lineage["is_root_task"]:
        return None
    logical, root = lineage["root_task_id"], ctx.DRIVE_ROOT
    if logical in recipient_ids:
        return None  # an alternate physical attempt is not an independent observer
    resolver, projects, trees = audience
    pid = _reader_project(resolver, tid, logical, task, admitted_on_gap=bool(projects))
    if pid:
        if pid not in projects:
            return None
        room = projects[pid]
    elif main and int(task.get("chat_id") or 0) == 1:
        room = 1
    else:
        return None
    project_copy = pid in trees
    if not running and (not project_copy or task.get("_terminalization_retry")):
        return None
    drive = _task_drive_for_task(task, tid, canonical=root)
    if pid:
        require_task_roots(task)
        drive = require_owned_root(drive)
    state = _state(ctx, tid, logical, task, drive, carrier, running, observer=bool(pid), recipient_ids=recipient_ids)
    return (pid, room, logical, drive, project_copy) if state == "reading" else None


FALLBACK_RULE = (
    "This room answers the owner's Reply. Read the quoted work's saved result or notes "
    "when available. The work did not receive this as an active turn; preserve its controls."
)


def work_reply_fallback(delivery) -> dict:
    """Minimal host facts for the source room answering an addressed fallback."""
    facts = {"target": delivery.target, "state": delivery.reason, "rule": FALLBACK_RULE}
    if delivery.target:
        facts["reader"] = {
            "tool": "get_task_result",
            "arguments": {"task_id": delivery.target, "include_authority": True},
        }
    return facts


def _quoted_reply(reply_target, reply_reference):
    from ouroboros.peer_letter_reply import is_key, readable_reference

    for source in (reply_target, reply_reference):
        if isinstance(source, dict) and str(source.get("address") or "").strip():
            if is_key(source["address"]):
                return readable_reference(source["address"]) or {"letter_part_unavailable": True}
            return {"address": str(source["address"]).strip()}
    return {}


def append_fallback_context(messages, fallback, *, reply_target=None, reply_reference=None):
    """Deliver minimal fallback facts once to an existing open owner turn as host context."""
    from ouroboros.context_budget import REPLY_CITATION_KIND, bound_host_row

    payload = {"rule": FALLBACK_RULE, **fallback}
    if quote := _quoted_reply(reply_target, reply_reference):
        payload["reply_to"] = quote
    messages.append(bound_host_row(
        REPLY_CITATION_KIND,
        "[Work Reply fallback] " + json.dumps(payload, ensure_ascii=False, sort_keys=True),
    ))


def carry_reply_context(ctx, roots, source_room, delivery, *, source_project="", exclude=()):
    """One quiet copy per observer: Project trees hear confirmed delivery or the source Project's accepted fallback.
    Recheck the same audience and reader under the append lock. Only a fresh append carries outside the lock."""
    from ouroboros.owner_mailbox import PROJECT_REPLY_CONTEXT
    from ouroboros.owner_relay import ROUTED_BY_HEAD, carry_at_receipt, write_relay
    from ouroboros.projects_registry import RoomResolver
    from ouroboros.server_routing_context import admitted_project_roots

    if not delivery.quote or delivery.quote["source"]["chat_id"] != source_room:
        return
    quote, root = delivery.quote, ctx.DRIVE_ROOT
    source, main = quote["source"], 1 in (source_room, delivery.room)
    if delivery.outcome == "fallback":
        host_carried = {"went_to": ROUTED_BY_HEAD, "handled_by_source_room": True, "context_only": True}
    else:
        host_carried = {"went_to": delivery.target, "context_only": True,
                        **({"delivery_unconfirmed": True} if delivery.outcome == "unconfirmed" else {})}

    audience = _observer_projects(root, source_room, source_project, delivery)
    resolver, projects, trees = audience
    if roots.gap and projects:
        rows = admitted_project_roots(ctx, set(projects))
        log.warning("Reply %s: live roots unreadable (%s); checking %d admitted Project candidates",
                    source["address"], roots.gap, len(rows))
    else:
        rows = roots.rows()
    pending = {task.get("id"): task for task in getattr(ctx, "PENDING", ()) if isinstance(task, dict)}
    recipient_ids = {delivery.target, delivery.logical, *delivery.observer_exclusions} - {""}
    if trees and not delivery.logical and len(delivery.observer_exclusions) == 1:
        # The full recipient read failed before it could prove the root. Read the card's indexed lineage once
        # for exclusion only; it neither chooses an answerer nor adds an appearance of the Reply.
        try:
            lineage = _lineage_of(resolver.lineage, delivery.observer_exclusions[0])
            if lineage and (addressed_root := _logical_root(resolver.lineage, lineage)):
                recipient_ids.add(addressed_root)
        except (OSError, StoreError, ValueError):
            log.debug("Could not prove the addressed tree for Reply %s", source["address"], exc_info=True)
    seen = recipient_ids | {str(tid) for tid in (exclude or ()) if tid}
    for row in rows:
        tid = row["task_id"]
        might_read = (row.get("status") == "running" and (roots.gap or row.get("room_reader"))
                      or trees and row.get("status") == "pending")
        if tid in seen or not might_read or row.get("inline_presence"):
            continue
        seen.add(tid)
        try:
            if not (reader := _reads_in(ctx, tid, audience, main=main, recipient_ids=recipient_ids, pending=pending)):
                continue
            pid, _, logical, drive, project_copy = reader

            def admit():
                current = (_observer_projects(root, source_room, source_project, delivery) if pid else
                           (RoomResolver(root, strict=True), {}, set()))
                return _reads_in(ctx, tid, current, main=main, recipient_ids=recipient_ids) == reader

            _, fresh = write_relay(drive, tid, relay_id=f"context:{source['address']}", note="", quotes=[quote],
                                   chat_id=source_room, teller_task_id="", canonical_root=root, admit=admit,
                                   host_carried={**host_carried, **({PROJECT_REPLY_CONTEXT: True} if project_copy else {})})
            if fresh and project_copy:
                carry_at_receipt(root, tid, [quote], went_to=host_carried["went_to"], tree=logical)
        except Exception:
            log.warning("Could not carry addressed Reply context to %s", tid, exc_info=True)


def verified_relay_rows(root, entry: dict, accounts_by_root: dict | None = None):
    """Yield ``(index, row, source_root, address)`` for each host-verified owner row of relay ``entry``."""
    from ouroboros.owner_relay import owner_row_address, quotable_owner_row
    from ouroboros.owner_words import owner_place_accounts

    accounts = accounts_by_root if accounts_by_root is not None else {}
    fallback_root = entry.get("relay_canonical_root") or root
    rows = entry.get("owner_rows") if isinstance(entry.get("owner_rows"), list) else []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        source_root = row.get("_owner_source_root") or fallback_root
        key = str(source_root)
        if key not in accounts:
            accounts[key] = owner_place_accounts(source_root)
        if quotable_owner_row(row, source_root, accounts=accounts[key]):
            yield index, row, source_root, owner_row_address(row)


def _unread_work_reply(root, entry, *, accounts_by_root: dict, open_ids):
    """Return ``(relay_id, retained, held_rows)`` for one host-verified active ``work_reply`` row, else ``None``."""
    if (not isinstance(entry, dict) or entry.get("kind") != "relay_entry"
            or entry.get("work_reply") is not True or entry.get("host_carried")):
        return None
    relay = entry.get("relay")
    rid = relay.get("relay_id") if isinstance(relay, dict) else None
    if not isinstance(rid, str) or not rid or rid != rid.strip() or rid in open_ids:
        return None
    from ouroboros.chat_chain import _row_chat_id
    from ouroboros.contracts.chat_id_policy import is_a2a_chat_id
    from ouroboros.owner_relay import _held_copy, retained_relay

    delivered, held, first_row = set(), {}, None
    for index, row, source_root, address in verified_relay_rows(root, entry, accounts_by_root):
        if first_row is None:
            first_row = (row, address)
        delivered.add(index)
        held[address] = {**_held_copy(row, source_root), "carried": {"went_to": "", "work_reply": True}}
    if not delivered:
        return None
    retained = retained_relay(entry, delivered)
    if not isinstance(retained, dict) or not retained:
        return None
    source = retained.get("source") if isinstance(retained.get("source"), dict) else {}
    chat_id, address = source.get("chat_id"), source.get("address")
    if (retained.get("relay_id") != rid or type(chat_id) is not int or chat_id <= 0 or is_a2a_chat_id(chat_id)
            or not isinstance(address, str) or not address or address != address.strip()
            or chat_id != _row_chat_id(first_row[0]) or address != first_row[1]):
        return None
    retained["work_reply"] = True
    return rid, retained, held


def _read_drive_acks(drive, task_id: str) -> tuple[set[str], bool]:
    from ouroboros.owner_mailbox import acknowledged_task_message_ids

    status: dict[str, bool] = {}
    try:
        acked = acknowledged_task_message_ids(drive, task_id, _read_status=status)
    except (OSError, UnicodeError, ValueError):
        return set(), False
    return acked, bool(status.get("complete"))


def _exact_key(entry: dict) -> str:
    exact = entry.get("_exact_row")
    return exact if isinstance(exact, str) else json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def unread_work_replies(root, task_id: str, live_by_drive, unread_rows, *,
                        owner_rows=(), unread_complete: bool = True, open_relays=None, gaps=None):
    """Return ``(open_relays, held_owner_messages)`` for unread committed direct Replies of ``task_id``.

    Reads ``.acks.jsonl`` only for live drives holding an actual host-verified direct ``work_reply`` not already in
    ``open_relays``. Combines live and retained evidence by exact-row identity: an intact live ACK closes that exact
    row even when grow-only ``unread_mailbox`` kept it; an incomplete/unreadable ACK (or an incomplete
    ``unread_mailbox`` capture for a retained-only direct Reply) records the existing mailbox gap instead of treating
    it as definitively closed or definitively unread."""
    from ouroboros.task_custody import UNREAD_MAIL_KINDS

    open_ids = set(open_relays) if isinstance(open_relays, dict) else set()
    accounts_by_root: dict = {}
    classified: dict[str, tuple | None] = {}

    def classify(entry):
        if not isinstance(entry, dict):
            return None, ""
        key = _exact_key(entry)
        if key not in classified:
            classified[key] = _unread_work_reply(root, entry, accounts_by_root=accounts_by_root, open_ids=open_ids)
        return classified[key], key

    rank = {"unread": 0, "unclassified": 1, "acked": 2}
    live_state: dict[str, str] = {}
    live_order: list[str] = []
    for drive, entries in live_by_drive:
        seen_ids: set[str] = set()
        candidates: list[tuple[str, str, bool]] = []
        for entry in entries:
            if not isinstance(entry, dict) or str(entry.get("kind") or "owner_text") not in UNREAD_MAIL_KINDS:
                continue
            mid = str(entry.get("msg_id") or "")
            first = bool(mid) and mid not in seen_ids
            if mid:
                seen_ids.add(mid)
            found, key = classify(entry)
            if found is not None:
                candidates.append((key, mid, first))
        if not candidates:
            continue
        acked, complete = _read_drive_acks(drive, task_id) if any(first for _, _, first in candidates) else (set(), True)
        for key, mid, first in candidates:
            state = "acked" if (first and mid in acked) else "unclassified" if (first and not complete) else "unread"
            if key not in live_state:
                live_order.append(key)
                live_state[key] = state
            elif rank[state] > rank[live_state[key]]:
                live_state[key] = state

    relays, held = {}, {}

    def record(key: str):
        rid, retained, held_rows = classified[key]
        relays.setdefault(rid, retained)
        for addr, held_row in held_rows.items():
            held.setdefault(addr, held_row)

    for key in live_order:
        if live_state[key] == "unclassified":
            if gaps is not None:
                gaps.append("owner_mailbox_unreadable")
        elif live_state[key] == "unread":
            record(key)

    seen_retained: set[str] = set()
    for entry in unread_rows:
        found, key = classify(entry)
        if found is None or key in live_state or key in seen_retained:
            continue
        seen_retained.add(key)
        if not unread_complete:
            if gaps is not None:
                gaps.append("owner_mailbox_capture_incomplete")
        else:
            record(key)

    if not unread_complete and gaps is not None:
        for entry in owner_rows:
            found, key = classify(entry)
            if found is not None and key not in live_state and key not in seen_retained:
                gaps.append("owner_mailbox_capture_incomplete")
                break
    return relays, held
