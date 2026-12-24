"""My human's words a turn took and ended without finishing (#5099): the receipt under them, and the view's fact.

The words already stand in the dialogue store. When the root that a ``mailbox_delivery`` receipt names is truly
terminal and did not finish with its own final answer, that receipt moves once, by compare-and-append bound to its
row, target and open status, to ``unanswered`` with the reason the result records: the turn ended before reading the
words, my human ended it (``task_finalization.owner_ended``: Stop, Wrap up), or it ended before finishing. A model
final (``terminal_origin`` ``model_final``) is a finished turn, an adopted ``finalization_incomplete`` answer
included: whether its sentences answered the words is the mind's judgment, never the host's (BIBLE P5); only a
direct Reply to this work, which its own return alone answers, can be left by one. A record superseded by another
attempt keeps its receipt (current retries reuse the id and end under it). Each surface shows the sentence under the
message (``send_routing_ack``); the next view of any room holding the row adds one host fact under it
(``annotate_unanswered_words``). Nothing is copied, resent or started.

Candidates come from the result's own mail custody (``owner_mailbox``, ``unread_mailbox``) by each row's own identity
(message id, row address and room), never a journal scan or a bare reused id; unread is claimed only for a row the
custody holds unread. A read ordinary row is answered by a live text of this turn whose stored row names its address
(``answers_owner_rows``: the rows ``loop_messages.owner_reply_owed`` owed when it went live, from
``owner_delivery._answering``); a text stored without that fact after the row (deferred, Presence, older)
leaves it unknown, and no time or order stands in for the fact. A direct Reply is answered only by its own saved
``relay-return:<relay_id>`` row; while that return waits in the owed outbox nothing is claimed. Unreadable history or
an unplaceable row is no claim. Settlement runs at ``task_done`` (with the live bus, after the turn's release from
``RUNNING`` and its stored result), at mailbox settlement before its unlink (``task_custody.settle_task_mailbox``:
the task-done cleanup and the inline post-work cleanup (``agent_task_pipeline``) pass their live bus; the off-loop
and boot sweeps pass none — a crash repeats it) and when a
receipt for the exact row is written after that release (``settle_after_receipt``).

A negative receipt says the turn's answers are past; only a settlement that can see every one of them may write it.
The turn's own texts to my human ride ``send_message`` events the supervisor's single consumer dispatches in FIFO
order, ahead of that same turn's ``task_done`` (``agent_task_pipeline`` appends both), so the ``task_done``
settlement — the one dispatch ordered past the answers it judges — may always write. Every other caller runs off that
consumer — the ingress's late binding included: nothing orders it behind the turn's queued answers, a health or
cancel pass can leave ``RUNNING`` before they were dispatched — and for those the bus's own delivery membership is
the addressed witness (``_answers_may_still_be_queued``): a send of this turn whose ``answers_owner_rows`` names a row
is counted from its put until the consumer's per-event receipt releases it — queued and mid-dispatch alike, for
``drain`` empties the lanes before dispatch, so no depth is a proof — alongside the producer's own liveness
(``producer_may_send`` over ``task_settlement_liveness``: a live or unprovable producer may still send; a caller
under a custody or mail lock reads that verdict ahead of the lock, for its probe asks the queue lock Phase B also
takes). With the producer proven past and no such send outstanding, the off-consumer settlement may write; with one
outstanding, or either probe unobservable — a bus that should serve but cannot be reached is unknown, never quiet —
the receipt stays owed (None, as a declined receipt: the mailbox stays, the next pass repeats it, and what the late
binding defers is the ``task_done`` settlement's own work, still riding behind the answers). No timer,
marker, journal or scan is added: the delivery membership and the liveness probe are the existing facts, and another
work's traffic never decides this one.
Only the process serving this root's live queue (``supervisor.queue.owns_live_queue``) writes a negative receipt: its
own retry buffer and its bus's delivery membership are the answers' whole in-flight state. A maintenance child, a
worker or a standalone process reads what is saved, never that nothing more is coming: its settlement is owed (None)
and the server's mailbox sweep or drive settlement repeats it. The ``task_done`` settlement is the lane's own consumer,
past the producer, and still waits on that membership: a send the lane put back for a busy room stays outstanding
until its retry's dispatch returns, so a queued answer is never judged absent. A text whose sender could not read
where it lands carries ``answers_owner_rows`` ``None`` and reads like a copy without the fact: unknown. One unreadable
witness (a busy store) is owed the same way; an unplaceable row, a history not imported without gaps, or a page of this
turn's own rows past the read bound (a retry reads the same bound) is no claim, as before.
"""
from __future__ import annotations

import json
import logging
import pathlib
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional

log = logging.getLogger(__name__)

UNANSWERED = "unanswered"
TURN_ENDED_UNREAD = "turn_ended_unread"
TURN_STOPPED = "turn_stopped_before_finishing"
TURN_ENDED = "turn_ended_before_finishing"
TURN_FINISHED_UNREPLIED = "turn_finished_without_reply"
_OPEN = frozenset({"delivered", "read", "unconfirmed"})  # a receipt a later ending may still settle
_LIVE_TEXT_KINDS = frozenset({None, "", "proactive_message", "relay_reply", "main_notice"})
_LIVE_WITNESS_LIMIT = 2000  # this turn's own chat rows read once; a full page claims nothing — a retry reads the same bound
_UNKNOWN: Dict[str, Any] = {}  # this turn's saved answers could not be read


def producer_may_send(task_id: str) -> bool:
    """Read liveness before acquiring custody or mail locks (the probe takes the queue lock). An unknown
    producer may still send. With no supervisor in this process there is no dispatch to wait for."""
    from supervisor import queue as supervisor_queue

    if not getattr(supervisor_queue, "INITIALIZED", False):
        return False  # nothing serves this context: no producer to accept a send, no consumer to owe one
    try:
        return supervisor_queue.task_settlement_liveness(task_id) is not False
    except Exception:
        return True  # the probe could not prove the producer past


def _queue_owner(root: Any) -> bool:
    """Whether THIS process serves the live queue of ``root`` (``supervisor.queue.owns_live_queue``: initialized here,
    this pid, not a worker, this drive): the one whose retry buffer and bus membership are the whole in-flight state of
    the answers. Any other process, or an unreadable verdict, is not: its silence proves nothing."""
    from supervisor import queue as supervisor_queue

    try:
        return bool(supervisor_queue.owns_live_queue(root))
    except Exception:
        return False


def _answers_may_still_be_queued(task_id: str, may_send: Optional[bool] = None, *, root: Any = None,
                                 lane: bool = False) -> bool:
    """Whether one of this turn's own answers to my human may still reach the store: its producer is not proven past
    (``producer_may_send`` — a live or unprovable producer may still send, its own process buffer included; a
    caller that read the verdict ahead of a custody or mail lock passes it as ``may_send``, because the probe
    asks the supervisor's queue lock), or one of its ``answers_owner_rows``-bearing ``send_message`` events is still
    queued for the consumer or inside its dispatch (the delivery membership's derived task key,
    ``answers_delivery_outstanding`` — counted from the put until the consumer's per-event receipt, so a batch
    ``drain`` took out of its lanes but has not dispatched still counts, and no depth is read; that read takes only
    the bus's own mutex, no queue or custody lock). False only when both are past, or nothing serves this context at
    all (boot, a process without one). A bus that served this generation and is now lost is UNKNOWN, never quiet —
    the settlement repeats on a later pass; a process where no bus was ever attached held nothing queued. Another
    work's traffic never decides this one: the probe is scoped to the
    task. Only the queue's serving process may answer False (``_queue_owner``); the lane is that process's own
    consumer, so it skips the owner read."""
    from supervisor import queue as supervisor_queue

    if not lane and not _queue_owner(root):
        return True  # this process does not serve the queue: the server's own pass settles what it only holds
    if not getattr(supervisor_queue, "INITIALIZED", False):
        return False  # boot, a standalone process: nothing is in flight
    if may_send is None:
        may_send = False if lane else producer_may_send(task_id)  # the lane is past the producer; else the queue lock
    if may_send:
        return True  # a live or unprovable producer may still send its answer
    from supervisor import progress_delivery, workers

    try:
        bus = workers.get_event_q(create=False)
    except workers.EventBusLost:
        return True  # a bus that served this generation is gone: unknown, never quiet — the next pass repeats
    except Exception:
        return False  # no bus was ever attached in this process: nothing was ever queued for a consumer here
    from supervisor.event_observation import answers_delivery_outstanding

    return (answers_delivery_outstanding(bus, task_id) is not False
            or progress_delivery.awaiting_owner_answer(root, task_id))  # observe the bus before its local successor


def unanswered_reason(result: Dict[str, Any], unread: bool, *, reply: bool = False) -> str:
    """Why a terminal turn left words it held unanswered, from its own record; "" when it finished with its own
    final answer over them. ``unread``: its custody holds the words unread (unknown custody is not unread); ``reply``:
    they are a direct Reply to this work, which only its own return answers, never a local final. A legacy
    ``completed`` row may predate ``terminal_origin`` (a valid legacy state, an adopted finalization-incomplete
    answer included: ``task_finalization``): absence alone never reads as an ended turn — tracked unread and a typed
    ending still do."""
    from ouroboros.task_finalization import TERMINAL_ORIGIN_MODEL_FINAL, owner_ended
    from ouroboros.task_results import STATUS_COMPLETED

    if unread:
        return TURN_ENDED_UNREAD
    if result.get("terminal_origin") == TERMINAL_ORIGIN_MODEL_FINAL:
        return TURN_FINISHED_UNREPLIED if reply else ""
    if not result.get("terminal_origin") and str(result.get("status") or "") == STATUS_COMPLETED:
        return ""  # legacy completed without the field: whether its sentences answered is the mind's judgment
    return TURN_STOPPED if owner_ended(result) else TURN_ENDED


def _held(custody: Any, task_id: str = "") -> Dict[tuple, Dict[str, Any]]:
    """The owner rows one mail custody holds, each by its own identity ``(client_message_id, address)`` the routing
    receipt is keyed on: an owner row by its ingress ``origin_message_ref``, a direct Reply (``work_reply``) by its
    quoted source with its relay (``{relay_id, chat_id}``); each with its room (``chat_id``). A row whose identity the
    custody does not keep is no claim. ``direct``: the custody's own keyed acceptance of these words for this
    work — the direct delivery's stable id (``<client id>:<task>``, ``_deliver_to_reader``) or an addressed
    Reply (``work_reply``) — the one fact that may stand where the first receipt was never written."""
    from ouroboros.chat_chain import format_address

    found: Dict[tuple, Dict[str, Any]] = {}
    for line in custody.get("rows") or () if isinstance(custody, dict) else ():
        try:
            entry = json.loads(line)
        except (TypeError, ValueError):
            continue
        relay = entry.get("relay") if isinstance(entry, dict) else None
        if isinstance(relay, dict) and entry.get("work_reply") is True:
            for quote in relay.get("quotes") or ():
                source = quote.get("source") if isinstance(quote, dict) else None
                if isinstance(source, dict) and source.get("client_message_id") and source.get("address"):
                    found[(str(source["client_message_id"]), str(source["address"]))] = {
                        "relay_id": str(relay.get("relay_id") or ""), "chat_id": source.get("chat_id"),
                        "row_sha256": source.get("row_sha256"), "direct": True}
            continue
        ref = entry.get("origin_message_ref") if isinstance(entry, dict) else None
        if isinstance(ref, dict) and entry.get("client_message_id") and ref.get("row_sha256"):
            try:
                direct = (entry.get("msg_id") == f"{entry['client_message_id']}:{task_id}" and task_id
                          and not any(entry.get(name) for name in ("origin_suppressed", "late_answer", "card_press", "agent_note")))
                found[(str(entry["client_message_id"]), format_address(ref))] = {
                    "chat_id": ref.get("chat_id"), "direct": bool(direct)}
            except (KeyError, TypeError, ValueError):
                continue
    return found


def _reply_may_stand(root: pathlib.Path, address: str, relay: Dict[str, Any]) -> Optional[bool]:
    """Whether this turn's one answer to my human's direct Reply may stand: the same witness that keeps a second answer
    from being sent (``terminal_outbox.answer_stands`` over ``control_runtime.first_answer_recorded``): saved in
    history, or owed, exhausted or delivered in the keyed outbox, or history not provably complete from the Reply on
    (``None`` doubt: no claim, never an eternal retry). Only a proven absence there is no answer; a busy store
    (``retry_busy``) is owed — the next pass repeats the witness — never read as answered or absent."""
    from ouroboros.terminal_outbox import answer_stands
    from ouroboros.tools.control_runtime import first_answer_recorded

    relay_id, did = str(relay.get("relay_id") or ""), f"relay-return:{relay.get('relay_id')}"
    try:
        recorded = first_answer_recorded(root, did, relay.get("chat_id"), relay_id, address,
                                         str(relay.get("row_sha256") or ""), retry_busy=True)
        return True if recorded is not False else answer_stands(root, did, {"recorded": recorded})
    except Exception:
        log.warning("Whether %s answered its Reply is unreadable: nothing is claimed", did, exc_info=True)
        return None


def _answer_witness(root: pathlib.Path, task_id: str, room: int, client_id: str, address: str) -> Optional[Dict[str, Any]]:
    """What this turn's saved texts to my human say they answered for the row ``address`` names: ``covered``, the exact
    addresses their ``answers_owner_rows`` name (``owner_delivery._answering``), from history and from this process's
    rows still waiting for their save (``dialogue_retry.held_rows``); ``unstamped``, whether any such text lacks that
    fact (an older, foreign or sender-unread copy), which leaves every row it might answer unknown. No order or time
    stands in for the fact; only the sending task's own rows are read, so a tree's child chatter never crowds them out
    (a copy without the fact may have answered a row the turn read wherever it was saved: no lower bound). None: no
    claim (the row is not where its receipt placed it, the history from it on is not imported without gaps, or this
    turn's own rows fill the read bound — a retry would read the same bound, so unlike a busy store it is never owed).
    ``_UNKNOWN``: unreadable now — owed, never an absence."""
    from ouroboros import dialogue_retry, dialogue_store
    from ouroboros.chat_chain import format_address
    from ouroboros.owner_relay import owner_row_source

    try:
        entry = dialogue_store.accepted_row(root, room, client_id)
        if entry is None or format_address(owner_row_source(entry.row)[0]) != address:
            return None  # another row stands under the id here: not the row this receipt names
        coverage = dialogue_store.range_coverage(root, "chat", lower=int(entry.seq))
    except Exception:
        log.warning("Row %s of room %s unreadable: whether its words were answered stays unknown", client_id, room,
                    exc_info=True)
        return _UNKNOWN
    if not (coverage.get("imported") and not coverage.get("gaps")):
        return None  # a witness missing from an incomplete history is not absent
    try:
        rows = dialogue_retry.held_rows(root, "chat")  # first: a drain saves a row before it leaves the buffer
        # (dialogue_retry.drain appends, then pops), so what this snapshot misses is already in the store below;
        # the reverse order could miss one row by both — saved after the store read, drained before the buffer read
        saved = [entry.row for entry in dialogue_store.probe_rows(
            root, "chat", [("task_id", task_id)], limit=_LIVE_WITNESS_LIMIT, newest_first=False)]
    except Exception:
        log.warning("History of %s unreadable: whether its words were answered stays unknown", task_id, exc_info=True)
        return _UNKNOWN
    if len(saved) >= _LIVE_WITNESS_LIMIT:
        return None  # this turn's own texts fill the bound: like a history not read whole, no claim — a retry reads the
        # same bound, so the caller may retire once its source custody is verified; a busy store above stays owed
    rows.extend(saved)
    found: Dict[str, Any] = {"covered": set(), "unstamped": False}
    for row in rows:
        if not (isinstance(row, dict) and row.get("direction") == "out" and str(row.get("task_id") or "") == task_id
                and row.get("role") != "system" and (row.get("system_type") or row.get("type")) in _LIVE_TEXT_KINDS
                and not any(row.get(key) for key in ("is_progress", "host_fact", "text_placeholder", "relay"))
                and str(row.get("text") or "").strip()):
            continue
        if isinstance(row.get("answers_owner_rows"), list):
            found["covered"].update(str(address) for address in row["answers_owner_rows"])
        else:
            found["unstamped"] = True
    return found


def settle_unanswered_owner_words(drive_root: Any, task_id: str, *, bridge: Any = None,
                                  only: Optional[Iterable[tuple]] = None,
                                  result: Optional[Dict[str, Any]] = None, lane: bool = False,
                                  may_send: Optional[bool] = None) -> Optional[int]:
    """Move the receipts of words this ended root left unanswered; returns how many moved, or None when one could
    not be written now (the journal declined it, a store or journal could not be written, or — off the event lane —
    one of the turn's own accepted answers may still be queued for the consumer or inside its dispatch, or its
    producer is not proven past; never a newer
    act on the row): a custody owner then keeps its mailbox so the settlement repeats. Never raises; idempotent under
    the journal's compare-and-append. ``bridge``: the live bus that carries each moved receipt to every surface;
    ``only``: the ``(message id, row address)`` a just-written receipt names (the ingress's late binding); ``result``:
    the caller's saved terminal row, read otherwise; ``lane``: the supervisor's ``task_done`` dispatch has passed the
    producer in FIFO, but a requeued answer still keeps settlement owed;
    ``may_send``: under custody or mail locks pass the pre-lock boolean from ``producer_may_send``. Omit it only
    where the settlement can acquire the queue lock for that read itself."""
    from ouroboros.store import StoreError

    try:
        return _settle(pathlib.Path(drive_root), str(task_id or ""), bridge, only, result, lane, may_send)
    except (OSError, StoreError):
        log.warning("Owner words left unanswered by %s could not be settled now; the next pass repeats",
                    task_id, exc_info=True)
        return None  # a store or journal that cannot be written right now is retryable, never a settled absence
    except Exception:
        log.warning("Owner words left unanswered by %s could not be settled", task_id, exc_info=True)
        return 0


def owner_words_closed(drive_root: Any, task_id: str, ask: Any, *, result: Optional[Dict[str, Any]] = None) -> bool:
    """Whether the words this ended work left unanswered have their receipts now. Only the process that serves the queue
    may write one (``_queue_owner``): a pass that runs apart from it asks it (ASK, ``drive_pass``) for a work whose
    receipt its own call left owed."""
    if settle_unanswered_owner_words(drive_root, task_id, result=result) is not None:
        return True
    return ask is not None and ask(task_id) is not None


def settle_after_receipt(ctx: Any, task_id: str, client_message_id: str, status: str, source_ref: Any, *,
                         bridge: Any = None) -> int:
    """The ingress's late binding, after it wrote a ``mailbox_delivery`` receipt for the row ``source_ref`` names:
    only for a turn already gone from ``RUNNING``. The ingress is NOT the event lane's consumer — nothing orders this
    binding behind the turn's own queued answers (a health or cancel pass can leave ``RUNNING`` before they were
    dispatched) — so it writes under the off-lane gate like any other pass, and a receipt it cannot prove past stays
    owed to the settlements that are: the turn's own ``task_done`` dispatch rides the lane after its answers and
    settles them there, and the mailbox settlement before its unlink repeats whatever remains. A receipt without its
    row's address binds nothing."""
    from ouroboros.chat_chain import format_address

    if status not in {"delivered", "unconfirmed"} or not task_id or task_id in (getattr(ctx, "RUNNING", None) or {}):
        return 0
    try:
        address = format_address(source_ref)
    except (KeyError, TypeError, ValueError):
        return 0
    return settle_unanswered_owner_words(ctx.DRIVE_ROOT, task_id, bridge=bridge,
                                         only={(str(client_message_id), address)}) or 0


def _named_answer_debt(root, task_id):
    """Preserve a named answer's possible coverage across handoff, without calling an unconfirmed word answered."""
    from ouroboros.terminal_outbox import FIRST_SEND_UNCONFIRMED, _mapping_rows, _read_registry
    from supervisor.progress_delivery import unconfirmed_owner_answers

    local = unconfirmed_owner_answers(root, task_id)
    data = _read_registry(root)
    pending = _mapping_rows(data, "pending", strict=True).values()
    uncertain = [row for row in _mapping_rows(data, "exhausted", strict=True).values()
                 if isinstance(row, dict) and row.get("reason") == FIRST_SEND_UNCONFIRMED]
    uncertain.extend(local)

    def coverage(rows):
        addresses = set()
        for row in rows:
            if not (isinstance(row, dict) and row.get("task_id") == task_id and row.get("role") != "system"
                    and not row.get("is_progress") and row.get("system_type") in _LIVE_TEXT_KINDS and row.get("text")):
                continue
            meta = row.get("progress_meta")
            if isinstance(meta, dict) and "answers_owner_rows" in meta:
                stamp = meta["answers_owner_rows"]
                if not isinstance(stamp, list):
                    return None  # the producer could not bound which words this exact send answered
                addresses.update(item for item in stamp if isinstance(item, str))
        return addresses

    return coverage(pending), coverage(uncertain)


def _settle(root: pathlib.Path, task_id: str, bridge: Any, only: Optional[Iterable[tuple]],
            result: Optional[Dict[str, Any]], lane: bool, may_send: Optional[bool]) -> Optional[int]:
    from ouroboros.chat_annotations import ROUTING_RECEIPT_FIELDS, addressed_chat_annotations, append_chat_annotation
    from ouroboros.project_dialogue import routing_refusal_cause
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result

    if result is None:
        result = load_task_result(root, task_id) if task_id else None
    if (not isinstance(result, dict) or result.get("status") not in _TRULY_TERMINAL_STATUSES
            or result.get("superseded_by") or str(result.get("retry_task_id") or task_id) != task_id):
        return 0  # still working, or another attempt's record
    unread = _held(result.get("unread_mailbox"), task_id)  # keyed acceptance needs the id, and a non-root's unread
    # row has no owner_mailbox copy: the projection itself unions in, never a re-parse of it
    held = {**_held(result.get("owner_mailbox"), task_id), **unread}
    if only is not None:
        wanted = set(only)
        held = {key: value for key, value in held.items() if key in wanted}
    ids = {client_id for client_id, _address in held}
    if not ids:
        return 0
    may_write = not _answers_may_still_be_queued(task_id, may_send, root=root, lane=lane)
    moved, declined, owed = 0, False, False
    named_debt = None
    annotated = addressed_chat_annotations(root, message_ids=ids)
    # A row whose first receipt was never written (the journal was busy when routing sent its live ack) stands
    # nowhere yet: the custody's keyed acceptance may open it, under the same compare, when nothing is there.
    bound = {(client_id, address) for _room, client_id, address in annotated}
    candidates = list(annotated.items())
    candidates += [((own["chat_id"], client_id, address), None) for (client_id, address), own in held.items()
                   if own.get("direct") and (client_id, address) not in bound]
    for (room, client_id, address), row in candidates:
        own = held.get((client_id, address))
        if own is None or type(room) is not int or own.get("chat_id") != room:
            continue  # another row under a reused id or room, or a receipt no longer this turn's to settle
        if row is None:
            if not own.get("direct"):
                continue  # only the keyed direct acceptance stands in for a receipt that was never written
        elif (row.get("action") != "mailbox_delivery" or str(row.get("target") or "") != task_id
                or row.get("status") not in _OPEN):
            continue  # a receipt no longer this turn's to settle
        if not (reason := unanswered_reason(result, (client_id, address) in unread, reply=bool(own.get("relay_id")))):
            continue
        if not may_write:
            declined = True  # a negative receipt while an answer may still be on its way, or from a process that
            continue  # cannot see it: owed, not written now (and no history read under the mail lock for it)
        if own.get("relay_id"):
            stands = _reply_may_stand(root, address, own)
            if stands is None:
                owed = True  # its outbox or history is unreadable now: the next pass reads it
                continue
            if stands:
                continue  # its one answer to this Reply is saved, owed, or not provably absent
        else:
            if named_debt is None:
                try:
                    named_debt = _named_answer_debt(root, task_id)
                except (OSError, ValueError):
                    named_debt = (None, set())  # a missing read is not absence of a named answer
            answers = _answer_witness(root, task_id, room, client_id, address)
            if answers is _UNKNOWN:
                owed = True  # the store is busy now: the next pass reads it
                continue
            if answers is None:
                continue  # not the addressed row here, a history not imported without gaps, or the read bound: no claim
            if address in answers["covered"]:
                continue  # a saved text of this turn names this row (it wins over custody's unread)
            if answers["unstamped"]:
                continue  # a saved text may have answered it despite a missing ACK; another pass adds no evidence
            pending, uncertain = named_debt
            if pending is None or address in pending:
                owed = True
                continue
            if uncertain is None or address in uncertain:
                continue  # a closed, unresolved first send is never a negative answering receipt
        if row is None:
            from supervisor.events_project_routing import _routing_project_address

            fields = _routing_project_address(SimpleNamespace(DRIVE_ROOT=root), task_id, "delivered")
        else:
            fields = {key: row[key] for key in ROUTING_RECEIPT_FIELDS if key in row}
        fields.update(status=UNANSWERED, source_row_address=address, action="mailbox_delivery", target=task_id,
                      cause=routing_refusal_cause("mailbox_delivery", UNANSWERED, reason))
        latest = {"action": "mailbox_delivery", "target": task_id}
        if not append_chat_annotation(root, client_id, source_chat_id=room, reason=reason,
                                      detail=str((row or {}).get("detail") or ""), require_latest_status=_OPEN,
                                      require_latest_fields=latest, require_latest_absent=row is None, **fields):
            if row is None:
                declined = True  # the journal was busy: the insert stays owed, like any declined write
                continue
            now = addressed_chat_annotations(root, message_ids={client_id}).get((room, client_id, address)) or {}
            declined = declined or (now.get("status") in _OPEN and all(now.get(k) == v for k, v in latest.items()))
            continue  # settled already or a newer act on this row; a declined write (lock, disk) is retried
        moved += 1
        if bridge is not None:
            from supervisor.events_project_routing import _publish_routing_ack

            _publish_routing_ack(SimpleNamespace(DRIVE_ROOT=root, bridge=bridge),
                                 {"chat_id": room, "client_message_id": client_id}, fields)
    return None if declined or owed else moved


def unanswered_facts(root: Any, keys: Iterable[tuple]) -> Dict[tuple, str]:
    """``{(message id, row address): host fact}`` for those of my human's rows whose receipt says the turn that took
    them ended without finishing, from one receipt read (``chat_annotations.page_receipts``, which never fails a
    page). The address names the chat the row was written in, so a Main row a Project shows wears its own fact."""
    from ouroboros.chat_annotations import page_receipts

    wanted = set(keys)
    found: Dict[tuple, str] = {}
    receipts = page_receipts(root, {client_id for client_id, _address in wanted}) if wanted else {}
    for (_room, client_id, address), row in receipts.items():
        if (client_id, address) in wanted and (fact := _fact_line(row)):
            found[(client_id, address)] = fact
    return found


def annotate_unanswered_words(root: Any, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Under each of my human's rows (``memory_view._spoken`` items) whose turn ended without finishing, one host fact
    line naming that turn (``unanswered_facts``); the words stay as written. Returns ``items``."""
    owner = {}
    for item in items:
        client_id = str(item.get("ref") or "").partition(" / ")[2]
        if item.get("owner_side") and client_id and item.get("address") and not item.get("again"):
            owner.setdefault((client_id, str(item["address"])), []).append(item)
    for key, fact in unanswered_facts(root, owner).items():
        for item in owner[key]:
            item["line"] += fact
    return items


def annotate_unanswered_project_words(root: Any, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The same host fact under my human's sealed project words (``owner_words.project_words`` rows, whose ``ref``
    names their client id and their ``address`` their row — the same one-receipt read the open rows' fact reuses);
    the words and their dated fold (``short``) stay as written. Returns ``rows``."""
    owner = {}
    for row in rows:
        if row.get("address") and (client_id := str(row.get("ref") or "").partition(" / ")[2]):
            owner[(client_id, str(row["address"]))] = row
    for key, fact in unanswered_facts(root, owner).items():
        owner[key]["line"] += fact
    return rows


def unanswered_row_facts(root: Any, kept: List[Any], texts: List[str]) -> List[str]:
    """The same fact under my human's rows in one ``memory_read(rows=true)`` page (``kept``: its ``(address, row,
    pos)`` entries, ``texts`` their rendered lines). Returns ``texts``."""
    from ouroboros.chat_chain import format_address

    owner = {}
    for index, entry in enumerate(kept):
        if entry[1].get("direction") == "in" and entry[1].get("client_message_id"):
            try:
                owner[(str(entry[1]["client_message_id"]), format_address(entry[0]))] = index
            except (KeyError, TypeError, ValueError):
                continue
    for key, fact in unanswered_facts(root, owner).items():
        texts[owner[key]] += fact
    return texts


def _fact_line(receipt: Dict[str, Any]) -> str:
    """The host fact naming the turn and its receipt's own stored cause verbatim (``routing_refusal_cause``, the
    canonical sentence): no second grammar contract, so a wording change can never silently drop the fact.
    Returns "" for any other row."""
    cause = str(receipt.get("cause") or "") if receipt.get("action") == "mailbox_delivery" and receipt.get(
            "status") == UNANSWERED else ""
    return f"\n  [Host fact: Turn {receipt.get('target')}. {cause}.]" if cause else ""
