"""Where one owner message goes.

Attachment staging into the addressed task's artifact store, the single
unambiguous mailbox delivery, the typed bubble-free routing receipt, and the
dispatch that hands everything else to the decision lane. The ``/evolve off``
stop transaction lives here too: it is the one owner command whose effect is a
message-time transaction rather than a process-lifecycle change.
"""

from __future__ import annotations

import base64
import os
import pathlib
import sqlite3
import threading
import uuid
from functools import partial
from typing import Any, Callable, Dict, Optional

from ouroboros.owner_mailbox import MailboxWriteUnconfirmed
from ouroboros.room_membership import reply_chat
from ouroboros.room_reader import RoomMembers, ordinary_bindings, ordinary_reader
from ouroboros.server_process import log
from ouroboros.task_results import new_task_id
from ouroboros.unanswered_owner_mail import settle_after_receipt
from ouroboros.server_routing_context import (
    RootSnapshot,
    _decision_turn_metadata,
    _late_input_author,
    addressable_roots,
    admitted_project_roots,
    _reserved_project_for_chat,
    _root_results_exist,
    _routing_projects,
    _scoped_task_metadata,
)


def _stage_mailbox_attachments(
    ctx: Any,
    task_drive: pathlib.Path,
    task_id: str,
    task_metadata: Any,
    image_data: Any = None,
) -> tuple[str, list, str]:
    """Stage one routed turn's files into the existing task artifact store.

    Returns ``(attachment_note, staged_manifest, rendered_report)`` — the manifest is kept so a
    refused admission (the cancel-pending re-check inside the mailbox
    transaction) can remove exactly the files this call staged (GR2-9).
    """
    metadata = task_metadata if isinstance(task_metadata, dict) else {}
    uploads = list(metadata.get("chat_attachment_uploads") or [])
    temp_source: Optional[pathlib.Path] = None
    if image_data and not uploads:
        # Non-Web transports may carry an inline image rather than an uploaded
        # path. Materialise it only long enough for the canonical staging helper
        # to copy it into the addressed task's artifact store.
        try:
            raw = base64.b64decode(str(image_data[0] or ""), validate=True)
            if raw and len(raw) <= 50 * 1024 * 1024:
                mime = str(image_data[1] or "image/jpeg").lower()
                suffix = ".png" if "png" in mime else ".webp" if "webp" in mime else ".jpg"
                temp_source = pathlib.Path(ctx.DRIVE_ROOT) / "uploads" / f"routed-{uuid.uuid4().hex}{suffix}"
                temp_source.parent.mkdir(parents=True, exist_ok=True)
                with temp_source.open("xb") as handle:
                    handle.write(raw)
                    handle.flush()
                    os.fsync(handle.fileno())
                uploads.append({"path": str(temp_source), "label": "owner image"})
        except Exception:
            log.warning("Unable to stage routed inline image for task %s", task_id, exc_info=True)
    try:
        if not uploads:
            return "", [], ""
        from ouroboros.artifacts import attachment_manifest_projection, stage_task_attachments
        from ouroboros.gateway.tasks import _render_attachment_lines

        manifest = stage_task_attachments(task_drive, task_id, uploads)
        authority = attachment_manifest_projection(task_drive, task_id, manifest)
        return mailbox_attachment_note(authority), manifest, _render_attachment_lines(authority)
    finally:
        if temp_source is not None:
            try:
                temp_source.unlink(missing_ok=True)
            except OSError:
                log.debug("Unable to remove routed attachment staging source", exc_info=True)


def mailbox_attachment_note(authority: Any) -> str:
    """The note an owner letter carries for its staged files, from its typed manifest projection (``authority``:
    ``attachment_manifest`` and any ``attachment_manifest_ref``, as the mailbox entry keeps them) through the one
    renderer; a file never received is the host's delivery fact instead (``chat_uploads.attachment_delivery_block``)."""
    from ouroboros.chat_uploads import delivery_manifest_rows
    from ouroboros.gateway.tasks import _render_attachment_lines

    authority = {key: authority[key] for key in ("attachment_manifest", "attachment_manifest_ref")
                 if isinstance(authority, dict) and key in authority}
    rows = authority.get("attachment_manifest") or []
    if failures := delivery_manifest_rows(rows):
        authority = {**authority, "attachment_manifest": [row for row in rows if row not in failures]}
    staged = _render_attachment_lines(authority) if authority else ""
    return f"\n\n[ATTACHMENTS]\n{staged}\n[END_ATTACHMENTS]" if staged else ""


def _start_order(row: Dict[str, Any]) -> tuple:
    """Heads of one thread in start order; the task id breaks an equal start."""
    try:
        started = float(row.get("started_at") or 0.0)
    except (TypeError, ValueError):
        started = 0.0
    return started, str(row.get("task_id") or "")


def _reader_window():
    """Share one short store deadline across a selection outside admission locks."""
    from time import monotonic
    from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
    from ouroboros.store_access import acquisition_until

    return acquisition_until(monotonic() + ACQUISITION_SLICE_SEC)


def _carriage_tree(root, tid: str, logical: str) -> str:
    """Keep the physical scope unless the recorded retry chain confirms this attempt owns the tree."""
    from ouroboros.owner_pause import root_actor
    from ouroboros.store import acquisition_budget

    if not logical or logical == tid:
        return tid
    with acquisition_budget(0):
        return logical if root_actor(root, logical, tid) else tid


def _carry_project_room_context(ctx, chat_id, project_id, ingress_chat, client_message_id, roots, routed_to, *,
                                reply=None, source_ref=None, delivery_unconfirmed=False, accepted_row=None):
    """A move wins. Otherwise require the admitted Project and its opening conversation.
    A binding outage leaves native candidates for a fresh check under each mail lock."""
    from ouroboros import store
    from ouroboros.extension_late_result import restricted_return
    from ouroboros.owner_relay import carry_room_context
    from ouroboros.project_admission import ProjectAdmissionError, lineage_project
    from ouroboros.room_reader import _unbound_member, drains_mail
    from ouroboros.work_reply import _live_task

    root = ctx.DRIVE_ROOT
    rows = admitted_project_roots(ctx, {project_id}) if roots.gap else roots.rows()
    if not roots.gap:
        from ouroboros.conversation_lease import author_intake_accepting, author_intake_open

        # An author between drains at the census may now be reading again.
        rows = [row for row in rows if not row.get("inline_presence")]
        rows.extend({"task_id": tid, "inline_presence": True, "status": state}
                    for tid, local, state in roots._presence if state == "running"
                    and (author_intake_open if local else author_intake_accepting)(root, tid))
    pending = {t["id"]: t for t in getattr(ctx, "PENDING", ()) or () if t.get("id")}
    candidates = {}
    for row in rows:
        tid = row["task_id"]
        if tid == routed_to or tid in candidates:
            continue
        try:
            if row.get("inline_presence"):
                task = {}
            else:
                task = row if roots.gap else _live_task(ctx, tid, pending)[0]
                if not task or not drains_mail(task) or restricted_return(task):
                    continue
            candidates[tid] = row, task, (tid, str(task.get("root_task_id") or tid))
        except Exception:
            log.warning("Cannot identify room observer %s for %s", tid, client_message_id, exc_info=True)

    def admit(tid):
        # A failed read cannot rule out a move since the native admission.
        pair = candidates[tid][2]
        with store.acquisition_budget(0):
            try:
                current = lineage_project(root, pair, bindings_snapshot=ordinary_bindings(root, set(pair)))
            except (store.StoreError, sqlite3.Error, OSError, ValueError):
                log.warning("Owner row %s: binding unavailable at delivery to %s", client_message_id, tid)
                return False
            return current == project_id if current else tid in native

    members, native = [], set()
    if candidates:
        keys = {key for _, _, pair in candidates.values() for key in pair}
        with _reader_window():
            try:
                bindings = ordinary_bindings(root, keys, observers=True)
            except (store.StoreError, sqlite3.Error, OSError, ValueError) as exc:
                bindings = None
                log.warning("Owner row %s: bindings unavailable (%s), selecting admitted candidates",
                            client_message_id, type(exc).__name__)
            for tid, (row, task, pair) in candidates.items():
                try:
                    if bindings is not None and (bound := lineage_project(root, pair, bindings_snapshot=bindings)):
                        if bound != project_id:
                            continue
                    elif task.get("project_id") == project_id and _unbound_member(
                            root, tid, task, chat_id, project_id, running=getattr(ctx, "RUNNING", {}).get(tid)):
                        native.add(tid)
                    else:
                        continue
                    members.append({**row, "root_task_id": _carriage_tree(root, tid, pair[1]),
                                    **{k: task[k] for k in ("drive_root", "child_drive_root") if k in task}})
                except (OSError, store.StoreError, sqlite3.Error, ProjectAdmissionError, ValueError, TypeError):
                    log.warning("Owner row %s: cannot confirm room observer %s", client_message_id, tid, exc_info=True)
    if roots.gap:
        log.warning("Owner row %s of room %s: the room's live roots could not be read (%s); checking %d live "
                    "candidate(s) admitted to Project %s", client_message_id, chat_id, roots.gap, len(members), project_id)
    if members:
        carry_room_context(root, ingress_chat, client_message_id, members, routed_to, reply=reply, admit=admit,
                           source_ref=source_ref, delivery_unconfirmed=delivery_unconfirmed, accepted_row=accepted_row)


def _ordinary_room_reader(ctx: Any, row: dict) -> bool:
    """A root that reads this room's words: no restricted return, no executor without a mail loop (``/review``)."""
    from ouroboros.extension_late_result import restricted_return
    from ouroboros.room_reader import drains_mail

    tid = str(row["task_id"])
    running = getattr(ctx, "RUNNING", {}).get(tid) or {}
    if running:
        task = running.get("task") or running
        return drains_mail(task) and not restricted_return(task)
    return not any(
        restricted_return(task) for task in getattr(ctx, "PENDING", ()) if str(task.get("id") or "") == tid)


def _opened_by_note(ctx: Any, row: dict) -> bool:
    running = getattr(ctx, "RUNNING", {}).get(str(row["task_id"])) or {}
    return bool((running.get("task") or {}).get("admission_author"))


def _sent_as_new_work(task_metadata: Any) -> bool:
    """My human's web words accepted as new work on their room's model (``message_ingress.new_work_choice``): their
    own turn starts on what that acceptance assigned (``worker_chat_lane._seed_task``), so no work already running
    reads them as its input."""
    from ouroboros.route_choice import new_work_carriers

    return isinstance(task_metadata, dict) and bool(new_work_carriers(task_metadata.get("new_work")))


def _route_project_chat_to_running_task(
    ctx: Any,
    chat_id: int,
    message: str,
    client_message_id: str = "",
    *,
    task_metadata: Any = None,
    image_data: Any = None,
    thread_of: str = "",
    roots: Optional[RootSnapshot] = None,
    note: Optional[Dict[str, Any]] = None,
    from_connector: bool = False,
    accepted_row: Optional[dict] = None,
    decided_project_id: Optional[str] = None,
) -> str:
    """Deliver ordinary room input to its sole live reader, under admission locks.

    Queued or paused roots remain explicit tell_task targets, never implicit
    readers, but for my human's words a closed door saved (``room_reader.is_reading``).
    Zero or several readers starts a fresh head in this room; the model chooses whether to relay, move, detach, answer or start work. A late
    answer or a press on a finished author's card (``thread_of``: that author)
    reads only a head that a late answer or press of the same author started,
    in a Project or Main, the earliest of several: one author's late input is
    one thread. No other reader receives it. Words sent as new work (``_sent_as_new_work``) reach no reader
    either: they start their own turn. A connector's message (``from_connector``) passes by a turn an agent's note
    opened, which answers in the app alone (``chat_references.program_turn``), where its sender would not see it.
    ``roots``: the message's one root snapshot.
    """
    try:
        if not thread_of:
            if _sent_as_new_work(task_metadata):
                return ""
            if decided_project_id is None:
                reserved = _reserved_project_for_chat(ctx, chat_id)
                decided_project_id = reserved["id"] if reserved.get("lifecycle") == "active" else ""
            if not decided_project_id:
                return ""
        roots = roots if roots is not None else addressable_roots(ctx)
        if not thread_of:
            return _ordinary_input(ctx, roots, chat_id, decided_project_id, message, client_message_id,
                                   task_metadata, image_data, note, from_connector, accepted_row)
        steerable = [row for row in roots.rows(chat_id)
                     if row.get("room_reader") and row.get("late_input_of") == thread_of
                     and _ordinary_room_reader(ctx, row) and not (from_connector and _opened_by_note(ctx, row))
                     and not (note and row.get("status") == "pending")]  # a saved opening reads my human's words alone
        if not steerable:
            return ""
        return _deliver_to_reader(ctx, min(steerable, key=_start_order), message, client_message_id,
                                  task_metadata=task_metadata, image_data=image_data, note=note,
                                  accepted_row=accepted_row)
    except MailboxWriteUnconfirmed:
        raise  # an append began unconfirmed: its reader may hold the words, so no turn of their own starts
    except Exception:
        log.warning("Cannot select a reader for chat %s", chat_id, exc_info=True)
    return ""


def _owner_turn_key(ctx: Any, row: Dict[str, Any], meta: Any, chat_id: int, local=False) -> str:
    """``owner:<chat>`` when ROW's confirmed direct turn reads ordinary input of this chat.

    The lane's host facts (its admission barrier landed, no live call's reservation)
    and the task's original carrier address identify it. Ordinary room intake excludes moved turns."""
    from ouroboros.conversation_lease import OWNER_CONVERSATION, owner_conversation_key
    from ouroboros.projects_registry import project_chat_for_task
    from ouroboros.store import StoreError
    from supervisor.conversation_lane import conversation_row

    if (row.get("inline_presence") or not conversation_row(meta)
            or meta.get("_unpublished") or meta.get("_inline_bind") or meta.get("retained_for_boot")):
        return ""  # nor does one a stop killed and keeps for the next start
    task = meta.get("task") or {}
    if (task.get("admission_author") or {}).get("late_report_ref"):
        return ""  # a subsequent owner message keeps its own full conversation authority
    key = owner_conversation_key(task)
    if key != f"{OWNER_CONVERSATION}{int(chat_id or 0)}":
        return ""
    if local:
        return key  # RoomMembers already checked the move, and checks it again at append.
    try:  # a turn bound to a Project room, or one whose room cannot be read now, takes no implicit intake
        return "" if project_chat_for_task(ctx.DRIVE_ROOT, str(row["task_id"]), strict=True) else key
    except StoreError:
        return ""


def _owner_turn_closed(row: Dict[str, Any], meta: Any, key: str) -> bool:
    """Whether ROW, my human's own turn of this chat (``key``: its ``_owner_turn_key``, ``meta``: its RUNNING row),
    has a final drain that already read last: its own fact for the attempt RUNNING names is closed
    (``conversation_lease.author_intake_closed``). It finishes what it holds and reads no more words. No fact, an
    unreadable or foreign one, or another attempt's proves nothing."""
    from ouroboros.conversation_lease import author_intake_closed
    from supervisor.queue import _task_drive_for_task

    tid = str(row["task_id"])
    return author_intake_closed(_task_drive_for_task(meta["task"], tid), tid, key,
                                attempt=int(meta.get("attempt") or 1), handoff=str(meta.get("phase_generation") or ""))


def _route_main_followup(
    ctx: Any,
    chat_id: int,
    message: str,
    client_message_id: str = "",
    *,
    task_metadata: Any = None,
    image_data: Any = None,
    roots: Optional[RootSnapshot] = None,
    note: Optional[Dict[str, Any]] = None,
    from_connector: bool = False,
    accepted_row: Optional[dict] = None,
) -> str:
    """Main's ordinary input reaches the one turn reading this conversation.
    An agent's note (``note``: its row's recorded author and address) reaches the same turn the same way, as an
    agent's note (``_deliver_to_reader``).

    One author per conversation: a clarification typed while that turn still awaits its carrier or prepares must not
    start a second author acting on the same request. Candidates are direct turns of this chat
    (``_owner_turn_key``: the conversation lane with owner or note admission, no Project
    binding, not a wake, a call, Presence or detached work) and still read (``_owner_turn_closed``); exactly one
    candidate takes the words, none or several leave them their own turn. A wake, a call or background work beside
    the turn holds no ``owner:<chat>`` conversation and is no candidate: skipping it is a cut by the row's kind, never
    a choice among readers. From its confirmed admission the turn takes them only under its durable intake for the
    attempt judged (``conversation_lease.owner_conversation_key``), which its final drain closes under the same mail
    lock, and never once its result settled: no settled-result check alone orders words against a loop in another
    process. A definite refusal or undeliverable row gets its own turn; an unconfirmed possible delivery never does.
    Words sent as new work (``_sent_as_new_work``) start their own turn too. Connectors pass by turns an agent's note
    opened, as in a Project (``_route_project_chat_to_running_task``). A Reply to a letter has one candidate, the turn
    that wrote it (``work_reply.letter_author``), beside other readers too: refused here, it follows that turn by its
    address (``_address_work_reply``), and none of them takes its place. ``roots``: the message's one root snapshot."""
    from ouroboros.work_reply import letter_author

    try:
        roots = roots if roots is not None else addressable_roots(ctx)
        if roots.gap or (not note and _sent_as_new_work(task_metadata)):
            return ""
        told = task_metadata if isinstance(task_metadata, dict) else {}
        fallback, author = told.get("work_reply_fallback"), letter_author(told.get("reply_reference"))
        if not (author or fallback):
            return _ordinary_input(ctx, roots, chat_id, "", message, client_message_id,
                                   task_metadata, image_data, note, from_connector, accepted_row)
        excluded = str(fallback.get("target") or "") if isinstance(fallback, dict) else ""
        running = getattr(ctx, "RUNNING", {})
        owner_turns = [(row, meta, key) for row in roots.rows(chat_id)
                       if row.get("room_reader") and str(row.get("task_id") or "") != excluded
                       and author in ("", str(row.get("task_id") or ""))
                       and not (from_connector and _opened_by_note(ctx, row))
                       for meta in (running.get(str(row["task_id"])),)
                       for key in (_owner_turn_key(ctx, row, meta, chat_id),)
                       if key and not _owner_turn_closed(row, meta, key)]
        if not owner_turns and not note and not author:  # an unopened turn cannot have written a letter
            owner_turns = [(row, None, "") for row in roots.rows(chat_id) if row.get("room_reader")
                           and row.get("status") == "pending" and not row.get("project_id")
                           and str(row.get("task_id") or "") != excluded]
        if len(owner_turns) != 1:
            return ""
        row, meta, key = owner_turns[0]
        return _deliver_to_reader(ctx, row, message, client_message_id, task_metadata=task_metadata,
                                  image_data=image_data, owner=(key, meta), note=note,
                                  accepted_row=accepted_row)
    except MailboxWriteUnconfirmed:
        raise
    except Exception:
        log.warning("Cannot select a Main reader for chat %s", chat_id, exc_info=True)
    return ""


def _mail_input(message: str, row: Any) -> tuple[str, Optional[dict]]:
    """An accepted row lends its exact words and private witness; legacy mail retains its transport text."""
    from ouroboros.owner_mailbox import accepted_mail_words
    from supervisor.message_ingress import AcceptedIngressRow

    if isinstance(row, AcceptedIngressRow):
        return accepted_mail_words(row), {"root": str(row.root), "row": dict(row)}
    return message, None


class _Reader:
    """A particular handoff, captured before staging. Its actor lock, if any, precedes mail."""

    def __init__(self, ctx, row, meta, task, key=""):
        from ouroboros.conversation_lease import task_attempt, task_handoff
        from supervisor.active_activity import get_direct_activity_registry

        self.row, self.meta, self.task, self.key = row, meta, task, key
        self.tid = row["task_id"]
        self.logical = str(task.get("root_task_id") or self.tid)
        self.pending = row.get("status") == "pending"
        self.attempt = int((meta or {}).get("attempt") or task_attempt(task))
        self.handoff = str((meta or {}).get("phase_generation") or task_handoff(task))
        self.budget = pathlib.Path(task.get("budget_drive_root") or ctx.DRIVE_ROOT)
        self.activity = get_direct_activity_registry().get(self.tid) if row.get("direct_chat") else None
        self.agent = self.activity.actor if self.activity is not None else self.actor(ctx)
        self.lock = getattr(self.agent, "_owner_message_admission_lock", None)
        self.remote = bool(row.get("inline_presence")) and self.lock is None
        if row.get("direct_chat") and self.lock is None:
            raise ValueError("Direct actor changed during selection")
        self.stamp = self._stamp()

    def actor(self, ctx):
        if self.row.get("inline_presence"):
            from ouroboros.conversation_lease import presence_author_agent
            return presence_author_agent(ctx.DRIVE_ROOT, self.tid)
        if self.row.get("direct_chat"):
            from supervisor.workers import get_direct_chat_agent
            return get_direct_chat_agent(self.tid)
        return None

    def _stamp(self):
        from ouroboros.conversation_lease import owner_conversation_key
        from ouroboros.extension_late_result import restricted_return
        from ouroboros.task_carrier import execution_kind, execution_owner, is_live_call

        meta = self.meta or {}
        owner = execution_owner(self.task)
        return (meta.get("attempt"), meta.get("phase_generation"), meta.get("worker_id"), meta.get("executor"),
                meta.get("lane"), execution_kind(self.task), owner.get("lane"), owner.get("executor"),
                owner.get("pid"), owner.get("task_attempt"), owner_conversation_key(self.task),
                is_live_call(self.task), restricted_return(self.task), bool(self.task.get("admission_author")),
                *(self.task.get(k) for k in ("id", "root_task_id", "parent_task_id", "delegation_role", "type",
                                             "project_id", "chat_id", "_project_scope_none", "_attempt",
                                             "_phase_generation", "budget_drive_root", "child_drive_root", "drive_root")))

    def current(self, ctx):
        live = getattr(ctx, "RUNNING", {}).get(self.tid)
        if live is not self.meta or self.task.get("id", self.tid) != self.tid or self._stamp() != self.stamp:
            return False
        author = self.row.get("late_input_of")
        if author and _late_input_author(self.task).get("late_input_of") != author:
            return False
        if self.lock is not None and not (
                getattr(self.agent, "_owner_message_admission_lock", None) is self.lock
                and getattr(self.agent, "_busy", False) and getattr(self.agent, "_accepting_owner_messages", False)
                and getattr(self.agent, "_current_task_id", None) == self.tid):
            return False
        if self.activity is not None:
            # A direct turn without a queue row carries its own room in the
            # actor's metadata. Recheck the facts direct_chat_turn captured.
            metadata = getattr(self.agent, "_current_task_metadata", None) or {}
            if (self.activity.actor is not self.agent
                    or self.activity.execution and self.activity.execution.ended_at is not None
                    or getattr(self.agent, "_current_chat_id", None) != reply_chat(self.task)
                    or live is None and (metadata.get("project_id") or "") != self.task.get("project_id")
                    or float(getattr(self.agent, "_task_started_ts", 0) or 0) != self.row.get("started_at")):
                return False
        if live is None:
            return self.pending or self.lock is not None or self.remote
        return (not self.pending and (live.get("task") or live) is self.task
                and not (live.get("_unpublished") or live.get("_inline_bind") or live.get("retained_for_boot")))

    def admitted(self, ctx):
        """Last, lock-free checks: the same actor and issuance, still admitted."""
        from ouroboros.room_reader import dispatch_held
        from supervisor import queue
        from supervisor.conversation_lane import saved_opening
        from supervisor.queue_transitions import budget_pause_fact

        # Check queue membership only for the selected opening. Scanning the
        # pending queue for each of its peers would make admission quadratic.
        if self.pending and (not saved_opening(self.task)
                             or not any(t is self.task for t in getattr(ctx, "PENDING", ()))):
            return False
        return (self.current(ctx) and not dispatch_held(self.task)
                and budget_pause_fact(self.task, getattr(ctx, "BUDGET_ROOT_FENCES", None)) is None
                and (queue.ACCEPTANCE_FENCES.get(self.logical) or {}).get("status") != "sealed")

    def takes_mail(self, *, final=False):
        from ouroboros.conversation_lease import author_intake_accepting, author_intake_closed, author_intake_stale

        if self.pending:
            return True
        if self.remote:
            return author_intake_accepting(self.drive, self.tid)
        if self.key and final:  # Main opens before admission. Missing evidence cannot admit, or remove a rival.
            return author_intake_accepting(self.drive, self.tid, self.key, attempt=self.attempt)
        handed = {"attempt": self.attempt, "handoff": self.handoff}
        return not (author_intake_closed(self.drive, self.tid, self.key, **handed)
                    or not self.key and author_intake_stale(self.drive, self.tid, **handed))


def _reading(ctx, readers, *, confirming=None):
    """Only the prepared readers' controls, in batches. Pause belongs to the budget root,
    settlement and final drain to the execution drive. A failed observation aborts the choice."""
    from ouroboros.budget_pause import STATE_PAUSED, STATE_PAUSING, budget_pause_row
    from ouroboros.cancel_intents import read_active_intents
    from ouroboros.room_reader import is_reading
    from ouroboros.store_hot_facts import read_ahead, serving
    from ouroboros.task_results import STATUS_CANCEL_REQUESTED
    from ouroboros.task_status import SETTLED_STATUSES
    from ouroboros.task_store import task_drive_status
    from supervisor import queue

    if not readers:
        return []
    root = pathlib.Path(ctx.DRIVE_ROOT)
    keys = {key for r in readers for key in (r.tid, r.logical)}
    stored = task_drive_status(root, keys)
    drives = {}
    for r in readers:
        own = str(r.task.get("child_drive_root") or r.task.get("drive_root") or "").strip()
        drive = root if r.lock is not None or r.remote else pathlib.Path(own or stored.get(r.tid, ("", ""))[1] or root)
        if getattr(r, "drive", drive) != drive:
            raise ValueError("Room reader changed drive")
        r.drive = drive
        drives.setdefault(drive, []).append(r.tid)
    statuses = {d: stored if d == root else task_drive_status(d, ids) for d, ids in drives.items()}
    controls = read_ahead((r.budget, key) for r in readers for key in (r.tid, r.logical))
    stops, unseen = read_active_intents(root)
    if unseen is None or not keys.isdisjoint(unseen):
        raise ValueError("The readers' Stop requests cannot be confirmed")
    active = []
    with serving(controls, strict=True):
        for r in readers:
            if any(k in stops or stored.get(k, ("", ""))[0] == STATUS_CANCEL_REQUESTED for k in (r.tid, r.logical)):
                continue
            if (queue.ACCEPTANCE_FENCES.get(r.logical) or {}).get("status") == "sealed":
                continue
            if not is_reading(r.drive, r.tid, r.task, running=not r.pending, canonical=r.budget,
                              fences=getattr(ctx, "BUDGET_ROOT_FENCES", None),
                              drain_ended=statuses[r.drive].get(r.tid, ("", ""))[0] in SETTLED_STATUSES):
                continue
            pause = budget_pause_row(r.budget, r.tid)
            if pause.get("state") in (STATE_PAUSING, STATE_PAUSED) and pause.get("task_attempt") == r.attempt:
                continue
            if r is confirming or r.takes_mail():
                active.append(r)
    return active


def _ordinary_input(ctx, roots, chat, project, message, client_id, metadata, image, note, connector, accepted):
    """No choice by chat number or by omission. An unavailable reader leaves the decision to a fresh turn."""
    from supervisor.conversation_lane import saved_opening

    # Before staging, one short wait across all readers. Under mail we never wait for a store.
    with _reader_window():
        room = RoomMembers(ctx, roots, chat, project, delivery=True, note=bool(note), connector=connector)
        if room.gap:
            return ""
        readers = []
        for row in room.rows:
            tid = row["task_id"]
            task, meta = room.tasks[tid], room.running.get(tid)
            if (not ordinary_reader(task, meta, connector=connector, presence_author=row.get("inline_presence"),
                                    project_call=bool(project and row.get("direct_chat")))
                    or row.get("status") == "pending" and (note or not saved_opening(task))):
                continue
            key = ""
            if not project and row.get("status") != "pending":
                key = _owner_turn_key(ctx, row, meta, chat, True)
                if not key:
                    continue
            readers.append(_Reader(ctx, row, meta, task, key))
        active = _reading(ctx, readers)
        if not project and any(r.key for r in active):
            # Main only joins a saved opening if no answering turn reads.
            # New saved openings cannot displace that turn while mail waits.
            room.include_saved = False
            readers = [r for r in readers if r.key]
            active = [r for r in active if r.key]
    if len(active) != 1 or active[0].tid in room.unlisted:
        return ""
    reader = active[0]

    return _deliver_to_reader(ctx, reader.row, message, client_id, task_metadata=metadata, image_data=image,
                              note=note, accepted_row=accepted, reader=reader, room=room, readers=readers)


def _original_recipient(root, task_metadata: Any, task: Dict[str, Any], tid: str, accepted_row: Any) -> Optional[dict]:
    """A foreground letter author needs the same media check as an addressed one."""
    from ouroboros.work_reply import letter_author, reply_media_route

    told = task_metadata if isinstance(task_metadata, dict) else {}
    reply = told.get("reply_reference")
    if letter_author(reply) != tid:
        return told.get("_attachment_route")
    return reply_media_route(root, task, tid, (accepted_row or {}).get("attachments"), reply, accepted_row)


def _deliver_to_reader(
    ctx: Any,
    candidate: Dict[str, Any],
    message: str,
    client_message_id: str,
    *,
    task_metadata: Any,
    image_data: Any,
    owner: tuple = ("", None),
    note: Optional[Dict[str, Any]] = None,
    accepted_row: Optional[dict] = None,
    reader: Optional[_Reader] = None,
    room: Optional[RoomMembers] = None,
    readers: tuple | list = (),
) -> str:
    """Return the id on confirmation, "" on refusal, or raise on an unconfirmed possible delivery.

    A letter or late input already names its one reader. Ordinary words and notes need
    the same sole reader before staging and at append. Only owner words move the seal.
    """
    from ouroboros.artifacts import remove_staged_attachments
    from ouroboros.cancel_intents import cancel_pending
    from ouroboros.owner_mailbox import PROVENANCE_AGENT_NOTE, write_owner_message, write_task_message
    from ouroboros.project_dialogue import routing_target_label
    from ouroboros.store import acquisition_budget
    from ouroboros.work_reply import owner_message_landed
    from supervisor import queue

    tid = str(candidate["task_id"])
    md = task_metadata if isinstance(task_metadata, dict) else {}
    message_written, unconfirmed_write = False, None
    staged_manifest, changed = [], False
    try:
        if reader is None:
            key, original = owner
            meta = getattr(ctx, "RUNNING", {}).get(tid)
            if key and meta is not original:
                return ""
            if meta:
                task = meta.get("task") or meta
            elif candidate.get("direct_chat"):
                from supervisor.workers import direct_chat_turn

                task = direct_chat_turn(tid)
            else:
                task = next((t for t in getattr(ctx, "PENDING", ()) if t.get("id") == tid), candidate)
            if not task or not ordinary_reader(task, meta, connector=False):
                return ""
            reader = _Reader(ctx, candidate, meta, task, key)
            readers = [reader]
            with _reader_window():
                if not _reading(ctx, readers):
                    return ""
        task_obj, drive = reader.task, reader.drive
        # The receipt resolves an ordinary reader's name with its admitted room in one read.
        target_label = "" if room is not None else routing_target_label(
            ctx.DRIVE_ROOT, "mailbox_delivery", tid, task=task_obj,
            project_id=str(task_obj.get("project_id") or ""),
            fallback="" if reader.key or reader.pending else "Task",
        )
        # GR2-9: do not stage into a task already being stopped. A later refusal
        # removes only this message's staged files after both locks are released.
        with acquisition_budget(0):
            if not reader.admitted(ctx) or cancel_pending(ctx.DRIVE_ROOT, tid):
                return ""
        attachment_note, staged_manifest, attachment_report = _stage_mailbox_attachments(
            ctx, drive, tid, task_metadata, image_data)
        msg_id = f"{client_message_id}:{tid}" if client_message_id else None
        if not note:
            words, origin_row = _mail_input(message, accepted_row)
            pin = _original_recipient(ctx.DRIVE_ROOT, md, task_obj, tid, accepted_row)

        def admit():
            # After staging, then inside mail: no Q, no actor lookup or lock.
            # A move into this room can change the choice without changing any
            # queue row. The last drain closes intake under the same mail lock.
            with acquisition_budget(0):
                if _reading(ctx, readers, confirming=reader) != [reader]:
                    return False
                if reader.key and _owner_turn_key(ctx, candidate, reader.meta, int(task_obj["chat_id"]),
                                                   room is not None) != reader.key:
                    return False
                if not reader.takes_mail(final=True):
                    return False
                if room is not None:
                    # Order this admission at the final keyed placement read. Even a writer
                    # in a different process can have moved the work during the intake probe.
                    placements = room.current_bindings(ctx)
                    if not room.still_current(ctx, placements) or not all(r.current(ctx) for r in readers):
                        return False
                return reader.admitted(ctx)

        if room is not None and (staged_manifest or image_data or md.get("chat_attachment_uploads")) and not admit():
            return ""
        if reader.actor(ctx) is not reader.agent:
            return ""
        if reader.lock is not None:
            reader.lock.acquire()
        try:
            if not reader.current(ctx):
                return ""
            try:
                if note:
                    message_written = write_task_message(
                        drive, message, tid, source_task_id="", provenance=PROVENANCE_AGENT_NOTE,
                        msg_id=msg_id, agent_note=note, admit=admit, raise_on_unconfirmed=True)
                else:
                    strict = bool(md.get("work_reply_fallback"))
                    message_written = write_owner_message(
                        drive, words + attachment_note, tid, msg_id=msg_id, client_message_id=client_message_id,
                        origin_message_ref=md.get("origin_message_ref"), origin_message_row=origin_row,
                        origin_suppressed=md.get("origin_suppressed") is True,
                        client_surface=(dict(md["client_surface"]) if isinstance(md.get("client_surface"), dict) else None),
                        attachment_manifest=staged_manifest or None, attachment_route=pin,
                        late_answer=md.get("late_answer"), card_press=md.get("card_press"),
                        reply_reference=md.get("reply_reference"), work_reply_fallback=md.get("work_reply_fallback"),
                        raise_on_unconfirmed=strict, require_absent_on_failure=not strict, admit=admit)
            except MailboxWriteUnconfirmed as exc:
                unconfirmed_write = exc
            if not (message_written or unconfirmed_write):
                return ""
            # An inconclusive readback can hide input the seal needs to recheck.
            if not note and (message_written or unconfirmed_write.row_visible is not False):
                if reader.lock is not None:
                    agent = reader.agent
                    agent._owner_message_generation = int(getattr(agent, "_owner_message_generation", 0) or 0) + 1
                else:
                    with queue._queue_lock:  # after mail, even for the saved opening
                        changed = owner_message_landed(queue.ACCEPTANCE_FENCES.get(reader.logical))
        finally:
            if reader.lock is not None:
                reader.lock.release()
        if changed:
            queue.persist_queue_snapshot(reason="acceptance_fence_owner_message")
    except Exception:
        log.warning("Mailbox follow-up to %s raised", tid, exc_info=True)
    finally:
        if staged_manifest and not (message_written or unconfirmed_write):
            try:
                remove_staged_attachments(staged_manifest)
            except Exception:
                log.warning("Staged-attachment cleanup failed for %s", tid, exc_info=True)
    # Bookkeeping cannot unsend a readable or possibly readable entry.
    if message_written or unconfirmed_write:
        md["_routing_target_label"] = target_label
        md["_routing_target"] = task_obj
        # Only ordinary input proved a room here. An empty Project is a positive decision.
        md["_routing_project_id"] = room.project if room is not None else None
        if staged_manifest:
            md["_attachment_manifest"] = [dict(item) for item in staged_manifest if isinstance(item, dict)]
            md["_attachment_report"] = attachment_report
    if unconfirmed_write:
        raise unconfirmed_write
    return tid if message_written else ""


def _owner_evolution_stop(ctx: Any, chat_id: int, *, said: bool = False) -> str | tuple[str, str, dict]:
    """The ``/evolve off`` stop transaction; returns the final status wording, or with ``said`` the owner
    command's reply: that wording under its mark, the terminal status the reply always carried (``completed``:
    the stop's own report, complete or not, is a settled answer — an empty status would leave the owner's
    submission and the operation views reading it as still open), and its notice.

    Cancels live evolution work BEFORE the terminal campaign close:
    ``complete_evolution_campaign`` runs the per-cycle worktree cleanup, which
    skips while a task still holds the shared worktree — so the running cycle
    must be gone first. PENDING evolution tasks go through the SAME durable
    intent + typed custody (GR2-13); the old in-place prune left them with no
    intent, no terminal result and no ``task_done``, and a stop with still-live
    leftovers was declared clean.
    """
    from supervisor.events_runtime_controls import _owner_evolution_stop_controls

    # The control half first (#1307): latch, durable campaign stop intent, state flags —
    # none of them waits for cancellation and none skips another's failure.
    persistence, values = _owner_evolution_stop_controls("disabled via owner chat")
    stop_incomplete = False
    try:
        from supervisor.evolution_lifecycle import evolution_stop_notices
        from supervisor.queue import stop_evolution_tasks
        from ouroboros.post_task_evolution import drop_pending_request

        # Fast path: drop any queued post-task promotion so it cannot re-arm on
        # the next boot tick (the evolution_owner_stopped flag is the durable backstop).
        try:
            drop_pending_request(ctx.DRIVE_ROOT)
        except Exception:
            log.warning("Pending evolution request could not be dropped; cancellation still attempted", exc_info=True)
        stopped = stop_evolution_tasks("disabled via owner chat")
        ctx.sort_pending()
        ctx.persist_queue_snapshot(reason="evolve_off")
        stop_lines, stop_incomplete = evolution_stop_notices(stopped)
        for line, meta in stop_lines:
            ctx.send_with_budget(chat_id, line, role="system", system_type="evolution_notice", progress_meta=meta)
    except Exception:
        log.warning("Evolution stop transaction failed", exc_info=True)
        stop_incomplete = True
    try:
        from supervisor.evolution_lifecycle import complete_evolution_campaign

        if stop_incomplete:
            # GR3-3: an INCOMPLETE stop must not close the campaign — a terminal
            # "stopped" over still-live evolution work declares a clean ending
            # that did not happen. The campaign stays open; the durable
            # evolution_owner_stopped flag already blocks new cycles, and the
            # owner-stop backstop (supervisor/events.py, on the live task's own
            # settle) closes the campaign once nothing is live.
            log.warning(
                "Evolution stop is incomplete; campaign left open for the "
                "settle-time owner-stop backstop",
            )
        else:
            # Terminal close (not a resumable pause): /evolve start mints a FRESH
            # campaign rather than resurrecting this one.
            complete_evolution_campaign("disabled via owner chat", status="stopped")
    except Exception:
        log.warning("Failed to update evolution campaign state", exc_info=True)
    template = ("OFF, but the stop is INCOMPLETE. The tasks named above were not stopped, and the campaign closes when "
                "they end." if stop_incomplete else "stopped.") + (
                " Ouroboros starts no new one by itself until you start a campaign.") + persistence
    if said:
        from ouroboros.server_control import command_line

        return command_line("🧬 ", "completed", "evolution_campaign_off", "Evolution campaign: " + template, **values)
    return template.format(**values)


def _record_routing_receipt(
    bridge: Any,
    ctx: Any,
    *,
    chat_id: int,
    client_message_id: str,
    action: str,
    target: str = "",
    target_label: str = "",
    status: str,
    persist: bool = True,
    options: Optional[list] = None,
    reason: str = "",
    detail: str = "",
    attachment_manifest: Optional[list] = None,
    task: Optional[Dict[str, Any]] = None,
    work_reply: Any = None,
    unnamed_label: str = "Task",
    notice_transport: Optional[Dict[str, Any]] = None,
    source_ref: Optional[Dict[str, Any]] = None,
    source_snapshot: Optional[Dict[str, Any]] = None,
    accepted_row: Optional[Dict[str, Any]] = None,
    origin_suppressed: bool = False,
    ingress_unkept: bool = False,
    from_note: bool = False,
) -> None:
    """Emit a typed bubble-free ack and optionally persist its presentation state.

    The fields are the supervisor receipts' own (``_routing_receipt_fields``, #968),
    read once, written then sent; ``task`` is the live work the words reached, as a
    relay names it. The send does not wait on the row: a landed delivery's authority
    is the mailbox it already wrote, so a lost annotation still reaches the owner
    live instead of leaving the message undelivered or Sending. The ack of an agent's
    note (``from_note``) reaches the app alone: no connector sent it.
    """
    from ouroboros.project_dialogue import ROUTING_RECEIPT_FIELDS
    from supervisor.events_project_routing import _routing_receipt_fields

    event = {"chat_id": chat_id, "client_message_id": client_message_id, "relay_target": task,
             "source_ref": source_ref, "origin_message_snapshot": source_snapshot, "origin_suppressed": origin_suppressed}
    if accepted_row:
        event["quotes"] = [{"owner_row": accepted_row, "source": {"client_message_id": client_message_id}}]
    fields = _routing_receipt_fields(
        ctx, event, action=action, target=target, target_label=target_label, status=status,
        reason=reason, options=options, attachment_manifest=attachment_manifest, unnamed_label=unnamed_label,
        work_reply=work_reply,
    )
    if client_message_id and not origin_suppressed and not ingress_unkept and "source_row_address" not in fields:
        from ouroboros.chat_chain import format_address, row_address
        from ouroboros.dialogue_store import annotation_sources
        from ouroboros.project_dialogue import owner_message_ref_is_valid, resolve_owner_message_source
        from ouroboros.store import StoreError

        try:
            if source_ref is None:
                if source := annotation_sources(ctx.DRIVE_ROOT, [client_message_id]).get((chat_id, client_message_id)):
                    fields["source_row_address"] = source[1]
            elif (owner_message_ref_is_valid(source_ref) and not source_ref.get("row_sha256")
                  and (source_ref["chat_id"], source_ref["client_message_id"]) == (chat_id, client_message_id)):
                if row := resolve_owner_message_source(ctx.DRIVE_ROOT, source_ref):
                    fields["source_row_address"] = format_address(row_address(row))
        except (OSError, StoreError):
            log.debug("Legacy routing annotation source unavailable", exc_info=True)
    # Only a resolved source can paint a bubble, or the by-value ref of this very message when its ingress says its
    # best-effort write kept no row (``ingress_unkept``, ``message_ingress.record_inbound_message``): the bubble its
    # sender just sent, by client id, no address invented. A ref that only matches room and client id proves neither.
    # Legacy durable receipts may remain unplaced for history import.
    by_value = (ingress_unkept and isinstance(source_ref, dict) and not source_ref.get("row_sha256")
                and (source_ref.get("chat_id"), source_ref.get("client_message_id")) == (chat_id, client_message_id))
    paired_unplaced = bool(notice_transport) and not fields.get("source_row_address")
    if paired_unplaced:
        fields["source_row_address"] = ""  # a transport notice, not a row annotation
    live_id = client_message_id if fields.get("source_row_address") or (by_value and not paired_unplaced) else ""
    if persist and not origin_suppressed and not paired_unplaced and (source_ref is None or live_id):
        try:
            from ouroboros.chat_annotations import addressed_chat_annotations
            from ouroboros.project_dialogue import append_chat_annotation
            from ouroboros.unanswered_owner_mail import UNANSWERED

            written = append_chat_annotation(
                ctx.DRIVE_ROOT, client_message_id, source_chat_id=chat_id, reason=reason, detail=detail,
                **{key: value for key, value in fields.items() if key in ROUTING_RECEIPT_FIELDS},
            )
            if not written and action == "mailbox_delivery" and fields.get("source_row_address"):
                settled = addressed_chat_annotations(ctx.DRIVE_ROOT, message_ids={client_message_id}).get(
                    (chat_id, client_message_id, fields["source_row_address"])) or {}
                if settled.get("action") == action and settled.get("status") == UNANSWERED and settled.get("target") == target:
                    return  # keep its newer fact; a merely busy journal still gets the live acceptance ack
        except Exception:
            log.debug("Routing annotation append failed", exc_info=True)
    try:
        ack = getattr(bridge, "send_routing_ack", None)
        if callable(ack):
            from supervisor.events_project_routing import _routing_notice_ack_fields

            # The same carrier fact the supervisor's receipt writer states (#966).
            notice_event = event if notice_transport else {**event, "client_message_id": live_id}
            notice = _routing_notice_ack_fields(ctx, notice_event, fields, notice_transport=notice_transport)
            ack(chat_id, client_message_id=live_id, **fields, **notice, **({"local_only": True} if from_note else {}))
        else:
            broadcast = getattr(bridge, "broadcast", None)
            if callable(broadcast):
                broadcast({"type": "message_annotation", "annotation_type": "routing_ack", "chat_id": int(chat_id or 0),
                           "client_message_id": live_id, **fields, "suppress_bubble": True})
    except Exception:
        log.debug("Routing receipt broadcast failed", exc_info=True)


def _settle_refused(ctx: Any, chat_id: int, client_message_id: str, reason: str) -> None:
    """Record the already-decided refusal; the delivery duty retries only its indexed write, never the notice."""
    from ouroboros import custody_owed, dialogue_store
    from ouroboros.project_dialogue import routing_refusal_cause
    from ouroboros.store import StoreBusy, StoreMigrating, acquisition_budget

    root = pathlib.Path(ctx.DRIVE_ROOT)
    cause = routing_refusal_cause("project_route", "project_unavailable", reason)
    record = partial(dialogue_store.refuse_dispatch, root, chat_id, client_message_id, cause)
    try:
        with acquisition_budget(0):
            record()  # a retained progress retry can hold the store without an active slot
    except (StoreBusy, StoreMigrating):
        # The one registry keeps it by its exact key and root: the delivery duty retries the write
        # at its own cadence, and the supervisor's exit door (``drain_owed_refusals``) gives it
        # one last zero-wait attempt after the writer closes (AC4).
        custody_owed.owe(("owner_routing_refusal", root.resolve(), chat_id, client_message_id), record,
                         label=f"owner_routing_refusal:{chat_id}:{client_message_id}")
    except Exception:
        log.warning("Refused owner message %s could not be recorded as ended", client_message_id, exc_info=True)


def _is_decided_refusal(key: Any) -> bool:
    """One of this process's decided owner-routing refusals, by its exact key (root, chat, message)."""
    return isinstance(key, tuple) and key[:1] == ("owner_routing_refusal",)


def drain_owed_refusals(*, may_start: Callable[[], bool] | None = None) -> int:
    """The supervisor's exit door after the dialogue writer has closed: one zero-wait attempt per
    still-owed decided refusal, the only owed custody facts that door owns. The owner-facing cause
    lives only in this process, so a record left unwritten would make the next host report the
    operation as lost instead of failed with the issued reason. ``may_start`` is the door's own
    remaining-grace check, asked before each record's attempt: once it says no, that record's new
    store operation never starts and it stays owed to its ordinary drivers (no timer, no second
    registry). Other drivers' facts stay owed to the delivery duty's ordinary drain; the notice was
    sent when the refusal was decided and never repeats. Returns how many custody facts remain owed."""
    from ouroboros import custody_owed
    from ouroboros.store import acquisition_budget

    def own_and_allowed(key: Any) -> bool:
        return _is_decided_refusal(key) and (may_start is None or may_start())

    with acquisition_budget(0):
        return custody_owed.drain(only=own_and_allowed)


def _agent_note(incoming: Dict[str, Any], origin_ref: Any) -> Dict[str, Any]:
    """An agent's note (its accepted row's recorded author, ``server`` reads it before any command): ``{author,
    row_address}`` and any ``reply_reference`` named ingress already resolved (never supplied to the mailbox as
    authority), else ``{}``. Such a message is routed as any of its room's, but under an agent's name: it carries
    no owner-door stamp, invented or real (its own turn is an ordinary conversation turn whose host-only
    ``admission_author`` says what opened it), reaches a running reader as an agent's note, and is never carried down
    a tree as my human's words."""
    from ouroboros.chat_chain import format_address

    author, meta = incoming.get("declared_author") or {}, incoming.get("task_metadata") or {}
    reply, routing = meta.get("reply_reference"), meta.get("agent_note_routing") or {}  # routing: the host's own tie
    origin = {**(meta.get("agent_note_origin") or {}), **({"_tied": routing["candidates"]} if routing.get("candidates") else {})}
    return {"author": author, "row_address": format_address(origin_ref) if (origin_ref or {}).get("row_sha256") else "",
            **({"reply_reference": reply} if reply else {}), **({"origin": origin} if origin else {})} if author else {}


def _deliver_late_live(ctx: Any, root: pathlib.Path, binding: dict, tid: str, text: str, ref: str,
                       note: dict) -> str:
    """One addressed append, ordered with this attempt's final drain. Ambiguous appends never move to another turn."""
    from ouroboros.conversation_lease import author_intake_accepting
    from ouroboros.extension_late_result import current_target
    from ouroboros.owner_mailbox import PROVENANCE_AGENT_NOTE, write_task_message
    from ouroboros.room_reader import is_reading
    from ouroboros.store import acquisition_budget
    from supervisor.queue_timeouts import _task_drive_for_task

    running = ctx.RUNNING.get(tid)
    if not running or running.get("_unpublished") or running.get("_inline_bind"):
        return ""
    task = running.get("task") or {}
    drive = _task_drive_for_task(task, tid, canonical=root)
    attempt = int(running.get("attempt") or 1)
    may_have_written = False

    def admits() -> bool:  # called under the SAME mailbox lock as the loop's close
        nonlocal may_have_written
        with acquisition_budget(0):
            may_have_written = (ctx.RUNNING.get(tid) is running
                                and author_intake_accepting(drive, tid, attempt=attempt)
                                and is_reading(drive, tid, task, running=True, canonical=root,
                                               fences=getattr(ctx, "BUDGET_ROOT_FENCES", None))
                                and current_target(root, binding) == tid)
        return may_have_written

    if write_task_message(drive, text, tid, source_task_id="", provenance=PROVENANCE_AGENT_NOTE,
                          msg_id=f"{ref}:{tid}", agent_note={**note, "late_report_ref": ref,
                          "late_reader_attempt": attempt}, admit=admits):
        return "handed_off"
    return "unconfirmed" if may_have_written else ""


def _late_result_handoff(ctx: Any, root: pathlib.Path, chat_id: int, ref: str, text: str, note: dict) -> str:
    from ouroboros.extension_late_result import (
        LateResultUnavailable, LateResultWaiting, binding_for_report, current_source, return_turn_metadata,
    )
    from ouroboros.store import StoreBusy, StoreMigrating, acquisition_budget

    binding = binding_for_report(root, ref)
    if binding["chat_id"] != chat_id:
        raise LateResultUnavailable("source room changed")
    note = {**note, "late_result_origin": binding["task_id"]}
    def source():
        try:
            with acquisition_budget(0):
                return current_source(root, binding)
        except (StoreBusy, StoreMigrating) as exc:
            raise LateResultWaiting("source read is temporarily unavailable") from exc

    target, rows = source()
    if target:
        if outcome := _deliver_late_live(ctx, root, binding, target, text, ref, note):
            return outcome
        target, rows = source()
        if target:
            # A still-running task may be between its closed intake and its terminal record. An exact
            # retry may use the finished path; no other reader or fresh allowance may take this letter.
            raise LateResultWaiting("source is not reading yet")
    try:
        with acquisition_budget(0):
            metadata = {"client_message_id": ref, **return_turn_metadata(root, binding, rows, settling=ctx.RUNNING)}
    except (StoreBusy, StoreMigrating) as exc:
        raise LateResultWaiting("source allowance is temporarily unavailable") from exc
    if binding["project_id"]:
        metadata["project_id"] = binding["project_id"]
    meta = ctx.handle_chat_direct(chat_id, text, None, task_metadata=metadata,
                                  admission_author={**note, "late_report_ref": ref})
    return "handed_off" if meta and not meta.get("_unpublished") else "unconfirmed"


def _route_late_result(ctx: Any, chat_id: int, ref: str, text: str, note: dict, *, claim: str) -> None:
    """Settle only this dispatcher claim; a definite deferral keeps the original named obligation."""
    from ouroboros import dialogue_store
    from ouroboros.extension_late_result import (LateResultUnavailable, LateResultWaiting, binding_for_report,
                                                project_handoff, record_handoff)
    from ouroboros.process_custody import current_custody_session_id
    from ouroboros.store import StoreBusy, StoreMigrating, acquisition_budget
    from supervisor.message_ingress import LATE_RESULT_DISPATCHER

    root = pathlib.Path(ctx.DRIVE_ROOT)
    process = current_custody_session_id()
    if not claim:
        return  # an unbound legacy event cannot take a fresh handoff
    try:
        try:
            with acquisition_budget(0):
                facts = dialogue_store.dispatch_facts(root, chat_id, ref) or {}
        except (StoreBusy, StoreMigrating):
            record_handoff(root, ref, {"claim": claim, "process": process, "dispatcher": LATE_RESULT_DISPATCHER}, "defer")
            return  # no handoff was attempted; the exact retry may project this decision
        if (facts.get("dispatcher"), facts.get("state"), facts.get("process"), facts.get("claim")) != (
                LATE_RESULT_DISPATCHER, "dispatched", process, claim):
            return
        decision = binding_for_report(root, ref).get("handoff") or {}
        if decision.get("claim") == facts["claim"]:
            project_handoff(root, chat_id, ref, decision)
            return
        if decision and decision.get("outcome") != "defer":
            return  # only a proven no-effect claim can lead to another dispatch
        try:
            outcome = _late_result_handoff(ctx, root, chat_id, ref, text, note)
        except LateResultWaiting:
            outcome = "defer"
        except LateResultUnavailable:
            outcome = "saved"
        except (OSError, ValueError, RuntimeError):
            log.warning("Unconfirmed late result handoff %s", ref, exc_info=True)
            outcome = "unconfirmed"
        project_handoff(root, chat_id, ref, record_handoff(root, ref, facts, outcome))
    except (StoreBusy, StoreMigrating):
        return  # a recorded decision rejoins through the same report, never another handoff
    except (OSError, ValueError, RuntimeError):
        log.warning("Late result %s could not record its handoff outcome", ref, exc_info=True)


def _transport_client_surface(metadata, incoming, chat_id, source):
    """Stamp the channel for a real non-web owner message without replacing its surface. A synthetic A2A chat
    (negative id) is machine traffic: no owner sent it, so it never wears an owner client fact."""
    from ouroboros.contracts.chat_id_policy import is_a2a_chat_id

    if source == "web" or is_a2a_chat_id(chat_id) or isinstance(metadata.get("client_surface"), dict):
        return metadata
    received = {"received_at": str(incoming["received_at"])} if incoming.get("received_at") else {}
    return {**metadata, "client_surface": {"channel": source, **received}}


def _address_work_reply(ctx: Any, reply: Dict[str, Any], origin_ref: Dict[str, Any], accepted_row: Optional[dict],
                        task_metadata: Dict[str, Any]) -> Any:
    """Deliver an accepted Reply to the work it names, by that work's address (``work_reply.route_work_reply``). A
    fallback leaves its facts in ``task_metadata`` for the turn that answers here.

    The addressed work answers; its tree hears the Reply now as any row that reached the work: each live member's mail
    (the work's drain catch-up writes the same bytes) and each open session of the tree, under the logical root a
    retry's helpers and their sessions record. No other work is woken."""
    from ouroboros.work_reply import route_work_reply, work_reply_fallback

    delivery = route_work_reply(ctx, reply, origin_ref, accepted_row)
    if delivery.outcome == "fallback":
        task_metadata["work_reply_fallback"] = work_reply_fallback(delivery)
        return delivery
    if delivery.outcome == "delivered":
        from ouroboros.owner_relay import carry_held_at_receipt

        carry_held_at_receipt(ctx.DRIVE_ROOT, delivery.target, lambda: delivery.quote["owner_row"], reply=reply,
                              tree=delivery.logical)
    return delivery


def _route_owner_message(bridge: Any, ctx: Any, incoming: Dict[str, Any]) -> None:
    """Route one non-command owner message through the canonical decision lane."""
    chat_id = int(incoming["chat_id"])
    text = str(incoming.get("text") or "")
    image_caption = str(incoming.get("image_caption") or "")
    client_message_id = str(incoming.get("client_message_id") or "")
    origin_ref = incoming.get("origin_message_ref") or None
    origin_suppressed = origin_ref is None
    task_metadata = dict(incoming.get("task_metadata") or {})
    accepted_row = incoming.get("accepted_source_row") or None  # from record_inbound_message, never from task metadata
    note = _agent_note(incoming, origin_ref)
    if note and (accepted_row or {}).get("late_report_sha256"):
        _route_late_result(ctx, chat_id, client_message_id, text, note,
                           claim=str(task_metadata.get("_late_dispatch_claim") or ""))
        return
    unkept = incoming.get("origin_unkept") is True  # the ingress's own fact: no row was kept for these words
    source_snapshot = incoming.get("origin_message_snapshot") or {}
    image_data = incoming.get("image_data")
    task_constraint = incoming.get("task_constraint")
    # A process-local value minted by the authenticated call door, after
    # canonical message acceptance. JSON/API metadata cannot construct it.
    realtime_turn = task_metadata.pop("_realtime_turn", None)
    if realtime_turn is not None:
        from ouroboros.live_conversation import LiveConversationTurn

        if not isinstance(realtime_turn, LiveConversationTurn):
            raise ValueError("invalid call authority")
    # The owner bot's accepted Reply carries the room the host decided once (``chat_references.telegram_reply_room``):
    # a Project opens this message's own turn there, an unavailable target is refused, never sent to Main.
    reply_ref = task_metadata.get("reply_reference")
    telegram_room = (incoming.get("source") == "skill:telegram" and task_metadata.get("_host_operation") is True
                     and isinstance(reply_ref, dict) and reply_ref.get("telegram_room_chat_id", 0) != 0)
    ingress_chat = chat_id  # the owner's row, its receipts and refusals stay in the conversation he wrote in
    receipt = partial(
        _record_routing_receipt, bridge, ctx, chat_id=ingress_chat, client_message_id=client_message_id,
        source_ref=origin_ref, source_snapshot=source_snapshot, origin_suppressed=origin_suppressed,
        accepted_row=accepted_row, ingress_unkept=unkept, from_note=bool(note),
    )
    from ouroboros.chat_references import TURN_ADDRESS, decided_reply_address, telegram_chat_row

    physical = not telegram_room and telegram_chat_row(incoming.get("source"), chat_id, client_message_id)
    task_metadata.pop("work_reply_fallback", None)  # host-only; never supplied by ingress metadata
    if not telegram_room:  # only an exact Reply's own turn carries the address its acceptance gave it
        task_metadata.pop(TURN_ADDRESS, None)
    decided_project = {}
    if telegram_room:
        from ouroboros.project_admission import reserved_project_for_chat

        room = reply_ref["telegram_room_chat_id"]
        confirmed_transport = decided_reply_address(accepted_row or {})
        try:
            if type(room) is int and room > 0:
                decided_project = reserved_project_for_chat(ctx.DRIVE_ROOT, room)
        except (OSError, ValueError):
            pass
        if decided_project.get("lifecycle") != "active":
            receipt(action="project_route", status="project_unavailable", reason="reply_target_unavailable",
                    notice_transport=confirmed_transport)
            _settle_refused(ctx, ingress_chat, client_message_id, "reply_target_unavailable")
            return
        if confirmed_transport and not task_metadata.get(TURN_ADDRESS):
            task_metadata[TURN_ADDRESS] = confirmed_transport
        chat_id = room
    from ouroboros.contracts.task_constraint import normalize_task_constraint

    normalized_constraint = normalize_task_constraint(task_constraint)
    if normalized_constraint and (
        normalized_constraint.mode == "skill_repair"
        or (normalized_constraint.mode == "normal" and (normalized_constraint.skill_name or normalized_constraint.payload_root))
    ):
        # An explicit selected-skill development request already asks for a
        # managed task. Preserve its source/caller facts while ordinary promotion
        # validates the payload and records the admitted revision.
        from supervisor.events import _handle_promote_chat_to_task, _notify_host_initiated_refusal

        task_id = new_task_id()
        event = {
            "type": "promote_chat_to_task",
            "task_id": task_id,
            "routing_token": uuid.uuid4().hex,
            "objective": text or image_caption or (incoming.get("origin_message_snapshot") or {}).get("placeholder_text", ""),
            "chat_id": chat_id,
            "client_message_id": client_message_id,
            "task_constraint": task_constraint,
            "routed_from_main": True,
            # The host issued this promote (skill card), so no model turn waits on
            # the receipt: a refusal is told to the owner by ONE typed System row
            # from the promote handler, in the chat the owner wrote in.
            "host_initiated": True,
        }
        metadata = task_metadata if isinstance(task_metadata, dict) else {}
        if telegram_room:
            from ouroboros.chat_references import reply_transport_from_metadata

            event["project_id"] = decided_project["id"]
            if transported := reply_transport_from_metadata(ctx.DRIVE_ROOT, metadata):
                event[TURN_ADDRESS] = transported
        if isinstance(metadata.get("client_surface"), dict):
            event["client_surface"] = dict(metadata["client_surface"])
        if isinstance(metadata.get("ui_control"), dict):
            # My human pressed a control and the host wrote this request: the press rides the task as its
            # own fact (enable authority for this repair, ``skill_lifecycle_actions``), the words as the host's.
            event["ui_control"] = dict(metadata["ui_control"])
            event["objective_author"] = {"kind": "ui_control", "control": str(metadata["ui_control"].get("name") or "")}
        if isinstance(metadata.get("presence"), dict) and metadata["presence"]:
            event["presence"] = dict(metadata["presence"])
            event["task_contract"] = dict(metadata.get("task_contract") or {})
        if isinstance(origin_ref, dict) and origin_ref:
            event["source_ref"] = origin_ref
            event["source_text"] = str(incoming.get("log_text") or "")
            if incoming.get("origin_message_snapshot"):
                event["origin_message_snapshot"] = incoming["origin_message_snapshot"]
            if metadata.get("chat_attachment_uploads"):
                event["attachment_uploads"] = metadata["chat_attachment_uploads"]
        else:
            event["origin_suppressed"] = True
        try:
            _handle_promote_chat_to_task(event, ctx)
        except Exception:
            log.warning("Direct skill-repair promotion failed", exc_info=True)
            # Minted OUTSIDE the handler, so its publication boundary never saw it.
            _notify_host_initiated_refusal(ctx, event, {
                "status": "needs_manual_target",
                "reason": "repair_promotion_failed",
                "task_id": task_id,
            })
        # A landed repair publishes no row: the receipt under the owner's message and
        # the task's own card carry it. A refusal is told by the promote handler's
        # typed System row (host_initiated) plus that receipt.
        return
    try:  # the owner bot's own chat id is a Telegram address, never a room's: only a decided Reply leaves it
        reserved_project = decided_project if telegram_room or physical or chat_id <= 1 else _reserved_project_for_chat(ctx, chat_id)
    except (OSError, ValueError) as exc:
        if incoming.get("bound_external_owner") is not True:
            receipt(action="project_route", status="project_unavailable",
                    reason="project_routing_fence_lookup_failed", detail=str(exc))
            return
        # The bridge matched the stored owner pair at ingress; an unreadable room registry
        # cannot take away that Main conversation. A Project Reply was resolved separately above.
        reserved_project = {}
    project_id = (
        str(reserved_project.get("id") or "")
        if reserved_project.get("lifecycle") == "active"
        else ""
    )
    refused = "project_unavailable" if reserved_project and not project_id else ""
    # A note outside Main was addressed to a Project. Deleted since then, it leaves the note no room, and Main is never
    # its stand-in; closed since then, it stays closed: only my human's own words reopen it.
    if note and chat_id != 1 and not project_id:
        refused = "project_unavailable"
    elif note and "closed" in reserved_project:
        refused = "project_routing_fence"
    if refused:  # the accepted row stays, its receipt says why nothing started
        receipt(action="project_route", status="project_unavailable", reason=refused,
                target=str(reserved_project.get("id") or ""))
        return
    # An owner message never wakes consciousness (owner decision В13): Main answers it itself.
    task_metadata = _scoped_task_metadata(project_id, task_metadata)
    task_metadata["client_message_id"] = client_message_id
    if not note:
        task_metadata["work_kind"] = "owner"
    task_metadata.pop("origin_message_snapshot", None)
    task_metadata.pop("origin_message_ref", None)
    task_metadata.pop("origin_suppressed", None)
    # The turn's origin identity rides UNCONDITIONALLY (not only when the
    # decision lane runs): a bare direct turn with no projects/roots yet — the
    # first-ever project creation — must still carry it so promote/route/bind
    # receive the ref by value.
    if isinstance(origin_ref, dict) and origin_ref and not note:
        task_metadata = {
            **(task_metadata or {}),
            "origin_message_ref": origin_ref,
            "origin_message_text": "" if source_snapshot.get("placeholder_text") else str(incoming.get("log_text") or ""),
            **({"origin_message_snapshot": source_snapshot} if source_snapshot else {}),
        }
    elif not note:
        # A suppressed (never-logged) message has a DESIGNED absence of origin;
        # downstream binders must not classify it as a producer bug.
        task_metadata = {**(task_metadata or {}), "origin_suppressed": True}
    if isinstance(task_metadata.get("ui_control"), dict):
        # A press composed these words: the act stamped the turn, the words stay the host's (never initial_user).
        task_metadata["objective_author"] = {"kind": "ui_control", "control": str(task_metadata["ui_control"].get("name") or "")}
    from ouroboros.contracts.chat_id_policy import is_a2a_chat_id as _is_a2a

    _ingress_source = str(incoming.get("source") or "web")
    task_metadata = _transport_client_surface(task_metadata, incoming, chat_id, _ingress_source)
    from ouroboros.card_store import late_press_ref
    from ouroboros.owner_quiz import late_answer_ref

    late, press = task_metadata.get("late_answer"), task_metadata.get("card_press")
    thread_of = (late_answer_ref(late) or late_press_ref(press) or {}).get("task_id", "")
    reply = raw_reply if isinstance(raw_reply := task_metadata.get("reply_reference"), dict) else {}
    from ouroboros.work_reply import carry_reply_context, letter_author

    owner_reply = (_ingress_source == "web" and realtime_turn is None and (chat_id == 1 or bool(project_id))
                   and not (note or late or press or task_constraint or _is_a2a(chat_id))  # owner words only
                   and isinstance(origin_ref, dict) and bool(origin_ref.get("row_sha256")))
    # A letter's Reply is its author's alone. Main offers it first as that turn's own next words, below; a Project
    # goes by address at once, as it does for every other Reply to that author.
    letter = letter_author(reply) if owner_reply and not _sent_as_new_work(task_metadata) else ""
    addressed = owner_reply and ("work_task_id" in reply or bool(letter and project_id))
    routed_to_task, unnamed_label, delivery_status = "", "Task", "delivered"
    roots = addressable_roots(ctx)
    delivery, work_fallback = None, False
    if addressed:
        delivery = _address_work_reply(ctx, reply, origin_ref, accepted_row, task_metadata)
        work_fallback = delivery.outcome == "fallback"
        if not work_fallback:
            routed_to_task, delivery_status = delivery.target, delivery.outcome
    # A live call's admitted turn keeps the room it was opened in; it never re-routes. The owner bot's exact
    # Reply is answered by its own turn: no running work, here or in his chat, reads it as its input. The Project's
    # other live roots hear it as context, as any word of that room, read from the chat he wrote it in; none of them
    # is chosen to answer it, and its delivery address stays its own turn's.
    if telegram_room:
        if project_id and not press and not origin_suppressed and not note:  # an agent's note is no owner context
            _carry_project_room_context(ctx, chat_id, project_id, ingress_chat, client_message_id, roots, "",
                                        reply=task_metadata.get("reply_reference"), source_ref=origin_ref,
                                        accepted_row=accepted_row)
    elif not addressed and realtime_turn is None and ((project_id and not late) or thread_of):
        try:
            routed_to_task = _route_project_chat_to_running_task(
                ctx, chat_id, text or image_caption, client_message_id,
                task_metadata=task_metadata, image_data=image_data, thread_of=thread_of, roots=roots, note=note,
                from_connector=_ingress_source != "web", accepted_row=accepted_row, decided_project_id=project_id)
        except MailboxWriteUnconfirmed as exc:  # as in Main below: saved, maybe read, never handed to a second turn
            routed_to_task, delivery_status = exc.task_id, "unconfirmed"
        # The room's other live roots hear my human's words as context, whichever return routed them, a late answer
        # included; a card press (a typed act) or an agent's note (inv. 26) reaches only its own reader, never as words.
        if project_id and not press and not origin_suppressed and not note:
            _carry_project_room_context(ctx, chat_id, project_id, chat_id, client_message_id, roots,
                                        routed_to_task, reply=task_metadata.get("reply_reference"), source_ref=origin_ref,
                                        delivery_unconfirmed=delivery_status == "unconfirmed", accepted_row=accepted_row)
    elif (not addressed or work_fallback) and realtime_turn is None and not (project_id or late or press or task_constraint):
        # Main: my human's next words reach the one turn already answering them in this chat, else their own turn.
        try:
            routed_to_task = _route_main_followup(
                ctx, chat_id, text or image_caption, client_message_id,
                task_metadata=task_metadata, image_data=image_data, roots=roots, note=note,
                from_connector=_ingress_source != "web", accepted_row=accepted_row)
        except MailboxWriteUnconfirmed as exc:
            routed_to_task, delivery_status = exc.task_id, "unconfirmed"
        if letter and not routed_to_task:
            # A proven refusal: its author sleeps, detached, moved or runs in another chat of my human's by now. The
            # Reply follows it by address; a proven non-reader leaves it its own turn, and nobody beside it is told.
            followed = _address_work_reply(ctx, reply, origin_ref, accepted_row, task_metadata)
            if followed.outcome != "fallback":
                delivery, routed_to_task, delivery_status = followed, followed.target, followed.outcome
        unnamed_label = ""  # its turn named nothing yet: the receipt says saved, never a placeholder name
    # An unconfirmed fallback write leaves it unproven that a turn took the Reply: nobody is told the room handles it.
    if delivery is not None and not (work_fallback and delivery_status == "unconfirmed"):
        carry_reply_context(ctx, roots, ingress_chat, delivery, source_project=project_id,
                            exclude=(routed_to_task,) if work_fallback and routed_to_task else ())
    if routed_to_task:
        # A direct Reply reached its own tree above (reconciled by owner_mailbox.member_carriage).
        # An ordinary reader, including one taking a fallback, gets my human's words here, never a note (inv. 26).
        work_reply = None if work_fallback else delivery
        if not origin_suppressed and not note and delivery_status == "delivered" and work_reply is None:
            from ouroboros.owner_relay import carry_row_at_receipt

            # Ordinary mail follows its admitted reader. A Reply handled here keeps its own scope.
            target = task_metadata.get("_routing_target") or {}
            tree = routed_to_task if work_fallback or letter else _carriage_tree(
                ctx.DRIVE_ROOT, routed_to_task, str(target.get("root_task_id") or routed_to_task))
            carry_row_at_receipt(ctx.DRIVE_ROOT, routed_to_task, chat_id, client_message_id, tree=tree,
                                 reply=task_metadata.get("reply_reference"), source_ref=origin_ref, accepted_row=accepted_row)
        # Use the same presentation as an addressed Reply, without changing who hears the message.
        if work_reply is None and (project := task_metadata.get("_routing_project_id")) is not None:
            from ouroboros.work_reply import WorkReply

            work_reply = WorkReply(delivery_status, routed_to_task, task_metadata["_routing_target"], chat_id,
                                   project_id=project)
        receipt(
            action="mailbox_delivery", chat_id=chat_id,
            target=routed_to_task, target_label=str(task_metadata.get("_routing_target_label") or ""),
            status=delivery_status, reason="mailbox_write_unconfirmed" if delivery_status == "unconfirmed" else "",
            detail=str(task_metadata.get("_attachment_report") or ""),
            attachment_manifest=list(task_metadata.get("_attachment_manifest") or []),
            task=task_metadata.get("_routing_target"), unnamed_label=unnamed_label, work_reply=work_reply)
        settle_after_receipt(ctx, routed_to_task, client_message_id, delivery_status, origin_ref, bridge=bridge)  # #5099
        return

    project_window = None if project_id else _routing_projects(ctx.DRIVE_ROOT, foreground=True)
    # Probe the root index only when nothing else calls for a decision, including an unknown list.
    if ("work_reply_fallback" in task_metadata or project_window is None or project_window[1] != 0
            or roots.rows() or roots.gap or _root_results_exist(ctx)):
        task_metadata = _decision_turn_metadata(ctx, chat_id, client_message_id, task_metadata, roots,
                                                decided_project_id=project_id, foreground=True, project_window=project_window)

    if realtime_turn is not None:
        # A live call keeps a thread of this process (``executor=inline_call``): its host port is process-local.
        threading.Thread(target=ctx.handle_chat_direct, args=(chat_id, text or image_caption, image_data),
                         kwargs={"task_constraint": task_constraint, "task_metadata": task_metadata,
                                 "realtime_turn": realtime_turn}, daemon=True).start()
        return
    # The conversation lane's admission: the RUNNING row and the start receipt here, the
    # turn's body in a carrier process (owner decision 1A). No thread per owner turn.
    ctx.handle_chat_direct(chat_id, text or image_caption, image_data,
                           task_constraint=task_constraint, task_metadata=task_metadata,
                           **({"admission_author": note} if note else {}))
