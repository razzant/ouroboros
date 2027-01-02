"""Structural reader facts shared by room intake and addressed question answers.

Of queued work only a saved owner opening reads ordinary room input.
A live actor waiting for its own answer is still reading; on the question
path so is an unheld cold sleep, which web room intake never treats as a reader.
A place conversation's own work differs (owner's choice): new text there ends its
ordinary wait, a cold sleep's included. No delivery here releases an owner, budget,
restored-process or project admission hold.
"""
from __future__ import annotations

from pathlib import Path

# The dispatcher's own holds on a row (``worker_assignment._candidate_ineligible``; an unknown cancel authority from
# restore, which ``workers`` resolves before any dispatch; a host admission's undecided receipt,
# ``task_admission.ADMISSION_RECEIPT_HOLD``): no drain comes while one stands. Money, saved pauses and continuation
# refusals are ``budget_pause_fact``'s. Readers name no hold key of their own.
DISPATCH_HOLDS = ("_owner_hold", "_project_admission_restore_hold", "_cancel_intent_authority_hold",
                  "_admission_receipt_hold")


def dispatch_held(task) -> bool:
    return any(task.get(key) for key in DISPATCH_HOLDS)


def owner_visible_reader(task):
    """An owner work may take a browser Reply; calls, external actors, a late result's local return
    (``extension_late_result.restricted_return``) and Presence-bound or ceiling-bound work keep their own intake. The
    record decides (``presence_task_binding``): an old owner root carries its door beside its binding authority at top
    level and stays the owner's, a lost carrier under a ceiling does not."""
    from ouroboros.dialogue_provenance import is_presence_task, presence_task_binding
    from ouroboros.extension_late_result import restricted_return
    from ouroboros.task_carrier import EXECUTOR_INLINE_CALL, carrier_executor, execution_kind

    return bool(task and not (task.get("parent_task_id") or task.get("delegation_role") == "subagent"
        or is_presence_task(task) or execution_kind(task) == "presence" or presence_task_binding(task) is not None
        or carrier_executor(task) == EXECUTOR_INLINE_CALL or restricted_return(task)))


def drains_mail(task) -> bool:
    """False for an executor with no tool loop: a deep self-review (``/review``, ``agent._handle_task_scoped``) never
    drains its mailbox, so no word written there is ever read."""
    return str(task.get("type") or "").lower() != "deep_self_review"


def is_reading(root, task_id: str, task: dict, *, running: bool, fences=None, drain_ended=None, canonical=None) -> bool:
    """``drain_ended``: the caller's own read of the actor's settlement, else read here. ``root`` is the actor's
    drive (its mailbox, its settlement); ``canonical`` the data root whose owner Pause governs it, when they differ.
    Of queued work only my human's saved opening reads (``conversation_lane.saved_opening``): with its first call."""
    if not running:
        from supervisor.conversation_lane import saved_opening
        if not saved_opening(task):
            return False
    if dispatch_held(task):
        return False
    from ouroboros.owner_mailbox import mailbox_drain_ended
    from ouroboros.owner_pause import fence_closed, read_fence
    from supervisor.queue_transitions import budget_pause_fact
    if budget_pause_fact(task, fences) is not None:
        return False
    if fence_closed(read_fence(canonical or root, str(task.get("root_task_id") or task_id))):
        return False
    return not (mailbox_drain_ended(root, task_id) if drain_ended is None else drain_ended)


def _unbound_member(root, tid, task, chat, project, *, possible=False, running=None):
    """A workspace can give a private turn the Project's id, even on Continue.
    Without a move the opening conversation must also agree."""
    from ouroboros.consciousness_authority import wake_cause
    from ouroboros.conversation_lease import author_intake_accepting, owner_conversation_key, task_attempt
    from ouroboros.project_admission import host_unscoped, validate_project_admission
    from ouroboros.room_membership import reply_chat
    from ouroboros.schedule_contract import scheduled_run

    admitted = task.get("project_id")
    if admitted and admitted != project:
        return False
    address = reply_chat(task)
    if address is None:
        return possible  # a new rival without a confirmed address cannot be ruled out
    if address != chat:
        return False
    if "_project_admission" in task:
        basis = validate_project_admission(task["_project_admission"])
        if basis["project"] is None:
            return False  # a folder scope with no registered room at admission
        if basis["project_id"] != admitted or basis["project"]["chat_id"] != chat:
            raise ValueError("Conflicting Project admission")
    if chat == 1 or host_unscoped(task):
        return not project
    meta = task.get("metadata") or {}
    if not admitted and (task.get("type") == "evolution" or task.get("actor_id") == "scheduler"
            or task.get("schedule_admission") or task.get("schedule_name") or task.get("schedule_id") or scheduled_run(meta)
            or wake_cause(meta) or not owner_visible_reader(task)):
        return False
    if possible:
        return True  # an unseen legacy opener could belong here. Never fetch it inside mail.
    from ouroboros.room_membership import OpeningUnavailable, opening_predecessor, private_owner_turn

    if not admitted and meta.get("project_id"):
        raise OpeningUnavailable("Project metadata alone cannot establish the admission")
    private = private_owner_turn(root, tid, chat, task, {}, reserved_project_id=project or None)
    # A direct turn's computed key alone says nothing about its legacy room.
    # A suppressed opening may have only the host's actual Main admission.
    if (not private and meta.get("origin_suppressed")
            and not (meta.get("source") or task.get("source") or meta.get("client_surface")
                     or meta.get("origin_message_ref") or task.get("origin_message_ref") or opening_predecessor(task))
            and (key := owner_conversation_key(task))):
        from supervisor.conversation_lane import saved_opening

        drive = task.get("child_drive_root") or task.get("drive_root") or root
        attempt = (running or {}).get("attempt") or task_attempt(task)
        saved = running is None and saved_opening(task)
        if not saved and not author_intake_accepting(drive, tid, key, attempt=attempt):
            raise OpeningUnavailable("Unconfirmed owner opening")
        private = True
    return private == (not project)


def ordinary_reader(task, meta, *, connector, presence_author=False, project_call=False):
    """A Project call drains typed mail too. Only its accepting direct actor
    can take a write. A queue row alone can at most signal a rival."""
    from ouroboros.extension_late_result import restricted_return
    from ouroboros.task_carrier import execution_kind, is_live_call

    return (not (meta and (meta.get("_unpublished") or meta.get("_inline_bind") or meta.get("retained_for_boot")))
            and not task.get("parent_task_id") and task.get("delegation_role") != "subagent"
            and (presence_author or execution_kind(task) != "presence")
            and drains_mail(task) and not restricted_return(task)
            and (not is_live_call(task) or project_call and execution_kind(task) == "direct")
            and not (connector and task.get("admission_author")))


def _queue_readers(running, pending, *, project, connector, fences):
    """Physical rows that could compete with the roster for ordinary input.
    A Presence lane row is not its author. Only the roster supplies moved authors.
    A post-work root still in RUNNING needs the same settlement check as any other."""
    from ouroboros.conversation_lease import owner_conversation_key
    from supervisor import queue
    from supervisor.conversation_lane import conversation_row, saved_opening
    from supervisor.queue_transitions import budget_pause_fact

    def eligible(task, meta=None):
        logical = task.get("root_task_id") or task.get("id")
        return (not dispatch_held(task) and ordinary_reader(task, meta, connector=connector, project_call=bool(project and meta))
                and budget_pause_fact(task, fences) is None
                and (queue.ACCEPTANCE_FENCES.get(logical) or {}).get("status") != "sealed")

    for tid, meta in running.items():
        task = meta.get("task") or meta
        if eligible(task, meta) and (project or conversation_row(meta) and owner_conversation_key(task)):
            yield tid, task
    for task in pending:
        if saved_opening(task) and eligible(task):
            yield task["id"], task


def ordinary_bindings(root, keys, *, observers=False):
    """A fresh keyed read. An unimported move cannot prove a native admission still applies.
    Isolate bad rows for passive copies or when a proven closed author can be skipped.
    A strict lookup of the damaged key still fails."""
    from ouroboros import store, store_bindings

    store_bindings.require_independent_read()
    legacy = store_bindings.legacy_present(root)
    with store.open_store(root, write=False) as txn:
        selected = store_bindings.display_rows_in(txn, keys, legacy=legacy)
    return selected.slim(isolate_errors=observers)


def _accepting(actor, tid):
    """A saved handle can reveal a rival without taking its lock. Only
    the selected actor's own locked check can admit a write."""
    return (getattr(actor, "_owner_message_admission_lock", None) is not None
            and getattr(actor, "_busy", False) and getattr(actor, "_accepting_owner_messages", False)
            and getattr(actor, "_current_task_id", None) == tid)


class RoomMembers:
    """One local view of the global roster, including roots moved since its chat hints were made.

    The roster owns the list and order. Only the queue or actor supplies admission evidence.
    Read all its current bindings together. Remember which moves affect this room, so the
    final check needs just those keys, never an opening lookup or another actor's lock.
    """

    def __init__(self, ctx, roots, chat, project, *, delivery=False, note=False, connector=False):
        from ouroboros.conversation_lease import presence_author_agent
        from ouroboros.room_membership import InvalidOpeningRecord, OpeningUnavailable, reply_chat
        from ouroboros.task_carrier import is_live_call
        from supervisor.workers import direct_chat_turn, get_direct_chat_agent

        self.root, self.chat, self.project = ctx.DRIVE_ROOT, chat, project
        self.rows, self.tasks, self.keys = [], {}, {}
        self.unlisted = set()
        self.gap = roots.gap
        if self.gap:
            return
        self.running = dict(getattr(ctx, "RUNNING", {}))
        pending = {task["id"]: task for task in list(getattr(ctx, "PENDING", ()) or ()) if task.get("id")}
        rows = roots.rows(None)
        listed = {row["task_id"]: row for row in rows}
        self.presence = {tid: presence_author_agent(self.root, tid) if local else None
                         for tid, local, _ in roots._presence} if project else {}
        self.calls = {}
        if delivery or project:
            # The roster can predate a second author or a newly saved opening. Include
            # those keys in the same placement read. They can prevent a guess, never win it.
            self.options = dict(project=project, connector=connector)
            self.include_saved = not note
            self.admissions = {}
            for tid, task in self._candidates(ctx, self.running, pending.values()):
                if is_live_call(task):
                    actor = self.calls[tid] = get_direct_chat_agent(tid)
                    if not _accepting(actor, tid):
                        if tid in listed:
                            listed[tid]["room_reader"] = False
                        continue
                    if not listed.get(tid, {}).get("direct_chat"):
                        self.unlisted.add(tid)  # its actor was absent from the census
                self.admissions[tid] = self._admission(task)
                status = "running" if tid in self.running else "pending"
                if tid not in listed:
                    self.unlisted.add(tid)
                    rows.append({"task_id": tid, "status": status})
                elif listed[tid].get("status", status) != status:
                    self.unlisted.add(tid)
                    listed[tid]["status"] = status
        if delivery:
            # Discard definite non-readers before resolving a legacy opening.
            # A release, dispatch or saved opening will reappear in _changes.
            rows = [row for row in rows if row["task_id"] in self.admissions or row.get("inline_presence")
                    or row.get("direct_chat") and row["task_id"] not in self.running]
        hinted = None
        for row in rows:
            tid = row["task_id"]
            meta = self.running.get(tid)
            task = (meta.get("task") or meta) if meta else pending.get(tid)
            if task is None and row.get("direct_chat"):
                task = direct_chat_turn(tid)
            self.tasks[tid] = task or ({"id": tid, **row} if row.get("inline_presence") else row)
            self.keys[tid] = (tid, str((task or {}).get("root_task_id") or tid))
        self.keys.update((tid, (tid,)) for tid in self.presence)
        self._open_intakes = {}
        self.bound = self._bindings(self.keys)
        if any(self.bound[tid] == project for tid in self.presence if tid not in listed):
            self.gap = "RoomMembershipUnconfirmed"
        for row in rows:
            tid = row["task_id"]
            if bound := self.bound[tid]:
                here = bound == project
            elif row.get("inline_presence"):
                continue  # only a current move can place a Presence author in this room
            elif delivery and row.get("room_reader") is False:
                # A durable Pause can lift independently of the queue. Let
                # the two control reads count a return only as a possible rival.
                self.unlisted.add(tid)
                here = (self.tasks[tid].get("project_id") in (None, "", project)
                        and reply_chat(self.tasks[tid]) in (None, chat))
            elif reply_chat(self.tasks[tid]) is None:
                if hinted is None:
                    hinted = {item["task_id"] for item in roots.rows(chat)}
                admitted = self.tasks[tid].get("project_id")
                # A live task with no address cannot disprove membership. For a
                # departed task the remaining roster row has only its chat hints.
                if (project and admitted == project) or (not admitted and (
                        self.tasks[tid] is not row or tid in hinted or delivery or tid in self.unlisted)):
                    self.gap = "RoomMembershipUnconfirmed"
                continue
            else:
                try:
                    here = _unbound_member(self.root, tid, self.tasks[tid], chat, project, possible=tid in self.unlisted,
                                           running=self.running.get(tid))
                except (OpeningUnavailable, InvalidOpeningRecord) as exc:
                    if not delivery:
                        self.gap = type(exc).__name__
                        continue
                    # Only the two intake checks know whether this handoff
                    # is still closed. An unproved rival can never win.
                    self.unlisted.add(tid)
                    here = True
            if here:
                if tid in self.unlisted and (not delivery or tid in self.calls):
                    self.gap = "RoomMembershipUnconfirmed"
                    continue
                self.rows.append({**row, "project_id": project, **({"chat_id": chat} if "chat_id" in row else {})})

    def _candidates(self, ctx, live, waiting):
        return _queue_readers(live, waiting if self.include_saved else (),
                              fences=getattr(ctx, "BUDGET_ROOT_FENCES", None), **self.options)

    @staticmethod
    def _admission(task):
        from ouroboros.room_membership import reply_chat

        pid, chat = task.get("project_id"), reply_chat(task)
        basis = task.get("_project_admission")
        room = basis.get("project") if isinstance(basis, dict) else None
        # Recording the already chosen room on a direct turn's first step is not a move.
        matches = "_project_admission" not in task or (
            isinstance(room, dict) and room.get("id") == basis.get("project_id") == pid and room.get("chat_id") == chat)
        return pid, chat, task.get("root_task_id"), task.get("_project_scope_none"), matches

    def _bindings(self, keys):
        from ouroboros.conversation_lease import presence_intake
        from ouroboros.project_admission import lineage_project

        def gate(tid):
            actor = self.presence[tid]
            if actor is None:
                return presence_intake(self.root, tid)
            # The flag can change twice within this probe. Never pair an
            # earlier revision with the flag from a later closed interval.
            revision = getattr(actor, "_presence_intake_revision", None)
            accepting = _accepting(actor, tid)
            if getattr(actor, "_presence_intake_revision", None) is not revision:
                return None
            return revision, accepting

        # Two authors can take turns reading. Each closed interval must span
        # the same placement read. An open author may have closed during the
        # separate reader checks: compare its publication across them too.
        ids = {key for pair in keys.values() for key in pair}
        before = {tid: gate(tid) for tid in self.presence}
        bindings = ordinary_bindings(self.root, ids, observers=bool(before)) if ids else {}
        placed = {}
        for tid, pair in keys.items():
            changed = False
            if tid in before and tid in bindings:
                fact = before[tid]
                if fact is None or fact != gate(tid):
                    changed = True
                elif not fact[1]:
                    placed[tid] = ""  # even a damaged binding is irrelevant while closed
                    continue
                else:
                    changed = self._open_intakes.setdefault(tid, fact) != fact
            placed[tid] = lineage_project(self.root, pair, bindings_snapshot=bindings)
            if changed and placed[tid] == self.project:
                self.gap = "RoomMembershipUnconfirmed"
                placed[tid] = ""
        return placed

    def _changes(self, ctx):
        live = dict(getattr(ctx, "RUNNING", {}))
        # Inline executors are bound to their RUNNING row before registration.
        # A new helper, an unrelated room or queue order alone cannot change a reader.
        waiting = list(getattr(ctx, "PENDING", ()) or ()) if self.include_saved else ()
        for tid, task in self._candidates(ctx, live, waiting):
            if tid in self.calls and self.running.get(tid) is live.get(tid) and not _accepting(self.calls[tid], tid):
                continue
            if (self.tasks.get(tid) is not task or self.running.get(tid) is not live.get(tid)
                    or self._admission(task) != self.admissions.get(tid)):
                yield tid, task

    def current_bindings(self, ctx):
        """One batch, including a possible rival that appeared while we staged."""
        extra = {tid: (tid, str(task.get("root_task_id") or tid)) for tid, task in self._changes(ctx)}
        keys = {**self.keys, **extra} if extra else self.keys
        return keys, self._bindings(keys)

    def still_current(self, ctx, placements):
        """Only memory after the last intake read. No unseen key can prove a sole reader."""
        if self.gap:
            return False
        keys, now = placements
        members = {row["task_id"] for row in self.rows}

        def could_join(tid, task):
            if now[tid]:
                return now[tid] == self.project
            return tid not in self.presence and task is not None and _unbound_member(
                self.root, tid, task, self.chat, self.project, possible=True)

        for tid, old in self.bound.items():
            if now[tid] == old:
                continue
            if tid in members:
                if now[tid] != self.project:
                    return False
            elif could_join(tid, self.tasks.get(tid)):
                return False
        for tid, task in self._changes(ctx):
            if tid in members or keys.get(tid) != (tid, str(task.get("root_task_id") or tid)):
                return False
            if could_join(tid, task):
                return False
        return True


def unheld_cold_sleep(root, task_id: str, task: dict, *, fences=None, canonical=None) -> bool:
    """A cold sleep, or its own grant awaiting a worker, under no hold, owner Pause or money pause.

    Its question mail wakes it through sleep readiness, whose vetoes still apply;
    a sleep pause without selectors waits for Resume like any interrupted pause.
    """
    pause = task.get("_budget_pause")
    if not isinstance(pause, dict):
        grant = task.get("_budget_pause_resume")
        pause = grant.get("pause") if isinstance(grant, dict) else None
    if not isinstance(pause, dict) or pause.get("reason") != "sleep" or not isinstance(pause.get("sleep"), dict):
        return False
    if dispatch_held(task):
        return False
    from ouroboros.owner_mailbox import mailbox_drain_ended
    from ouroboros.owner_pause import fence_closed, read_fence
    from ouroboros.work_stop import continuation_refusal
    from supervisor.queue_transitions import budget_pause_fact
    # Ignore the sleep itself for the fence check, but keep the refusal it can carry.
    if continuation_refusal(task):
        return False
    if budget_pause_fact({k: v for k, v in task.items() if k != "_budget_pause"}, fences) is not None:
        return False  # a hold, or a money fence over its tree
    if fence_closed(read_fence(canonical or root, str(task.get("root_task_id") or task_id))):
        return False
    return not mailbox_drain_ended(root, task_id)


def _published_fences(document: dict) -> dict:
    if document.get("_snapshot_invalid") or any(not isinstance(document.get(key, []), list) for key in ("running", "pending")):
        raise OSError("the published queue cannot be read")
    return {str(row.get("root_task_id") or ""): row for row in document.get("budget_root_fences") or [] if isinstance(row, dict)}


def conversation_works(root, conversation_key: str, binding_ids) -> list:
    """Every live root answering this exact conversation for these bindings, reading or not, each with
    the drive its mailbox lives on: ``{task_id, task, drive, running, attempt, root, fences}`` (``attempt``: the
    dispatcher's published attempt of a running row).

    Read from the published queue document, so a Host and a focus's own worker see the same set without
    the queue lock; every door rechecks ``work_reads`` under that work's mail lock. A snapshot that cannot
    be read proves no absence and raises ``OSError`` (the transport retries; a listing says it is unknown).
    """
    from ouroboros.conversation_lease import root_conversation_key
    from ouroboros.dialogue_provenance import presence_record_binding
    from ouroboros.queue_observation import load_queue_document
    from supervisor.queue_timeouts import _task_drive_for_task

    bindings = {str(item) for item in binding_ids if item}
    if not conversation_key or not bindings:
        return []
    document = load_queue_document(root)
    fences = _published_fences(document)
    works = []
    for running, rows in ((True, document.get("running") or []), (False, document.get("pending") or [])):
        for row in rows:
            task = row.get("task") if isinstance(row, dict) else None
            task_id = str(row.get("id") or "") if isinstance(row, dict) else ""
            if (task_id and isinstance(task, dict) and presence_record_binding(task) in bindings
                    and root_conversation_key(task) == conversation_key):
                works.append({"task_id": task_id, "task": task, "running": running, "root": root, "fences": fences,
                              "attempt": int(row.get("attempt") or 1) if running else None,
                              "drive": _task_drive_for_task(task, task_id, canonical=Path(root))})
    return works


def _controlled(work: dict) -> bool:
    """Stop, owner Pause, a hold or money: what governs the work on the canonical root, never its own drive."""
    from ouroboros.cancel_intents import cancel_pending

    task_id, task, root = work["task_id"], work["task"], work["root"]
    if cancel_pending(root, task_id):
        return True
    if work["running"]:
        return not is_reading(work["drive"], task_id, task, running=True, fences=work["fences"], canonical=root)
    return not unheld_cold_sleep(work["drive"], task_id, task, fences=work["fences"], canonical=root)


def work_reads(work: dict, conversation_key: str) -> bool:
    """Whether this live root takes its conversation's new text now: the dispatcher's current attempt's loop with
    its own durable intake open (no open fact — preparing, or a final close left standing — reads nothing), or an
    unheld cold sleep, whose vetoes still decide its wake. Queued, cancelling, held, owner-paused and money-paused
    work reads nothing and resumes for nothing."""
    from ouroboros.conversation_lease import author_intake_accepting

    if _controlled(work):
        return False
    return not work["running"] or author_intake_accepting(work["drive"], work["task_id"], conversation_key,
                                                          attempt=work["attempt"])


def work_reads_now(work: dict, conversation_key: str, binding_ids) -> bool:
    """Admission's own read, run inside the work's mail lock: its row as published NOW (attempt, holds, fences), never
    the census that chose it. Only as current as the last publication: a dispatcher's change not yet published is unseen."""
    current = next((row for row in conversation_works(work["root"], conversation_key, binding_ids)
                    if row["task_id"] == work["task_id"]), None)
    return current is not None and current["drive"] == work["drive"] and work_reads(current, conversation_key)


def lent_author_reads(root, author: str, conversation_key: str, binding_ids) -> bool:
    """An author of this conversation parked for its review or private question whose mail wakes it now. All are positive
    facts: its stack's witness (a cold turn with no live author has none), its open intake, its RUNNING row naming this
    conversation and a real yield, and no Stop, owner Pause, hold or money over it. Local and remote alike."""
    from ouroboros.conversation_lease import author_intake_accepting, live_presence_roots
    from ouroboros.dialogue_provenance import presence_record_binding
    from ouroboros.task_results import load_task_result

    if (author not in {fact["task_id"] for fact in live_presence_roots(root)["roots"]}
            or not author_intake_accepting(root, author, conversation_key)):
        return False
    row = load_task_result(root, author, strict=True) or {}
    continued = row.get("presence_continuation") if isinstance(row.get("presence_continuation"), dict) else {}
    if (row.get("status") != "running" or not continued.get("lent_at") or continued.get("conversation_key") != conversation_key
            or presence_record_binding(row) not in {str(item) for item in binding_ids if item}):
        return False
    return not lent_author_controlled(root, author)


def lent_author_controlled(root, author: str) -> bool:
    """Stop, owner Pause, a hold or money over a yielded author: it takes nothing, and nothing stands in for it."""
    from ouroboros.cancel_intents import cancel_pending
    from ouroboros.queue_observation import load_queue_document
    from ouroboros.task_results import load_task_result

    if cancel_pending(root, author):
        return True
    row = load_task_result(root, author, strict=True) or {}
    return not is_reading(root, author, {**row, "id": author}, running=True, fences=_published_fences(load_queue_document(root)))


def lent_authors(root, conversation_key: str, exclude: str = "") -> list:
    """The conversation's yielded authors by its own pointer (``open_turns``): candidates only, read by ``lent_author_reads``."""
    from ouroboros.presence_runner import current_previous_turn

    previous, open_turns = current_previous_turn(Path(root), conversation_key, exclude_task_id=exclude)
    named = [str(previous["task_id"])] if (previous or {}).get("continuing") and previous.get("task_id") else []
    return list(dict.fromkeys(item for item in [*named, *(str(row["task_id"]) for row in open_turns if row.get("status") == "running")]
                              if item != exclude))


def work_not_reading_now(work: dict) -> bool:
    """A running, uncontrolled root whose loop is not reading this moment: preparing, or past its final close.
    Its conversation's new text is not plain-heard for that (``place_intake``); queued or controlled work is."""
    return bool(work["running"]) and not _controlled(work)
