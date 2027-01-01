"""Holds back an answer until the progress sent before it has arrived.

Process-local part of terminal delivery: a fixed cut of earlier progress.

The delivery duty owns the continuation. The outbox still owns a registered
envelope and its clock; refused handoffs keep their exact volatile bytes.
This state uses the sender's physical claim and never locks around I/O.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from ouroboros import dialogue_retry
from ouroboros.store import StoreError, acquisition_budget
from ouroboros.terminal_outbox import (
    FIRST_SEND_UNCONFIRMED, TERMINAL_MESSAGE_ID, _delivered_rows, _dispatch_attempts, _mapping_rows, _read_registry,
    exhausted_answer_disposition, keep_closed_child_ending,
)
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)

LOCK = threading.Lock()
UNSTAMPED = object()


def lineage_for(event: dict, stamped=UNSTAMPED) -> tuple[str, ...] | None:
    """Use host lineage only. A missing address is dependent, never a new room guess."""
    if stamped is UNSTAMPED:
        from supervisor.event_observation import progress_lineage

        return progress_lineage(event, barrier=True)
    return tuple(stamped) if stamped is not None else None


def delivery_key(root: Any, event: dict) -> tuple[dialogue_retry.DialogueRoot | str, str]:
    from supervisor.message_bus import bound_dialogue_root

    return bound_dialogue_root(root) if root else "", str(event.get("delivery_id") or "")


def _token(event: dict) -> str:
    return str(event.get("terminal_projection_token") or "")


@dataclass
class Fence:
    probe: dict
    lineage: tuple[str, ...] | None
    through: int
    slot: Any
    source_root: dialogue_retry.DialogueRoot
    envelope: dict | None = field(repr=False)
    # False: a first send still available; True: possible effects; None: ordinary replay only.
    first_entered: bool | None
    predecessor: dialogue_retry.ProgressTicket | None = field(default=None, repr=False, compare=False)
    transport_failed: bool = False
    # The live producer can add this stamp after registering its exact words (a relay return).
    # Keep only owner, destination, byte identity and the original stamp beside the insured row.
    answer_stamp: tuple[str, Any, bytes, Any] | None = field(default=None, repr=False)
    taken: bool = False  # an untouched shutdown tail can transfer custody, never enter the sender here
    child: tuple[dict, Any] | None = field(default=None, repr=False)  # durable handoff and its local continuation
    closed: bool = False  # only a child projection remains; the answer has no send right here
    ancestors: tuple[str, ...] = ()  # an attached child ending precedes these tasks' terminal answers

    def covered(self, row: dict) -> dict:
        if self.answer_stamp is None:
            return row
        task, room, digest, coverage = self.answer_stamp
        meta = row.get("progress_meta")
        if meta is not None and not isinstance(meta, dict):
            return row
        meta = meta or {}
        if ("answers_owner_rows" in meta or row.get("task_id") != task or row.get("chat_id") != room
                or _text_digest(row) != digest):
            return row
        return {**row, "progress_meta": {**meta, "answers_owner_rows": coverage}}

    def waiting(self) -> bool:
        if _after_child_ending(self.source_root, self.probe, self):
            return True  # the child's notice, summary and Done come first; that publication wakes this answer
        held = self.slot() if self.slot is not None else 0
        if held is None:
            return True
        cut = max(self.through, held)
        ticket = self.predecessor
        if ticket is not None and ticket[1] <= cut and dialogue_retry.predecessor_still_retained(ticket):
            return True  # this exact older row is still owed; later offers cannot change that fact
        ticket = dialogue_retry.progress_predecessor(self.source_root, self.lineage, through=cut)
        self.predecessor = ticket
        return ticket is not None


_fences: dict[tuple[dialogue_retry.DialogueRoot, str, str], Fence] = {}
# Inert only: an outbox refusal must not renew a spent right or drop its last copy.
# Each delivery pass retries an unsaved disposition once at zero wait, with or without
# a durable row (a refused registration leaves none); the exit handoff is the last chance.
_unconfirmed: dict[tuple[dialogue_retry.DialogueRoot, str, str], dict | None] = {}


def _after_child_ending(drive, event: dict, own: Fence | None = None) -> bool:
    """An ancestor's own terminal answer follows the attached child endings of its tree, until they publish."""
    task = str(event.get("task_id") or "")
    match = TERMINAL_MESSAGE_ID.fullmatch(str(event.get("delivery_id") or ""))
    if not task or match is None or match.group("task") != task:
        return False  # unrelated controls, rows and other trees keep their own order
    with LOCK:
        return any(fence is not own and fence.child is not None and task in fence.ancestors
                   and fence.source_root == drive for fence in _fences.values())


def _text_digest(row: dict) -> bytes:
    return hashlib.sha256(str(row.get("text") or "").encode("utf-8")).digest()


def has_held() -> bool:
    """A cheap empty fast path; a new fence requests its own drain."""
    return bool(_fences)


def holds_answer(root: Any, delivery_id: str, *, family: bool = False) -> bool:
    """The serving process's fence for an id or family, after the bus releases its copy."""
    name, did = delivery_key(root, {"delivery_id": delivery_id})
    with LOCK:
        if family:
            return any(drive == name and not token and key.rpartition(":")[0] == did
                       for drive, key, token in _fences)
        return (name, did, "") in _fences


def holds_task_terminal(root: Any, task_id: str) -> bool:
    """A local terminal continuation still owns ordering; a registered debt alone is no live receipt."""
    name, _ = delivery_key(root, {})
    with LOCK:
        return any(drive == name and not token and (match := TERMINAL_MESSAGE_ID.fullmatch(did)) is not None
                   and match.group("task") == task_id for drive, did, token in _fences)


def held_terminal_answers(root: Any) -> set[tuple[str, int | None]]:
    """One installation's live terminal continuations for a passive display read, without envelopes."""
    if not has_held():
        return set()
    name, _ = delivery_key(root, {})
    with LOCK:
        return {(match.group("task"), fence.probe.get("task_attempt"))
                for (drive, did, token), fence in _fences.items()
                if drive == name and not token and (match := TERMINAL_MESSAGE_ID.fullmatch(did)) is not None}


def awaiting_owner_answer(root: Any, task_id: str) -> bool:
    """The existing bus membership hands on to this task's live named fence, not to other tasks here."""
    name, _ = delivery_key(root, {})
    with LOCK:
        return any(drive == name and fence.answer_stamp is not None and fence.answer_stamp[0] == task_id
                   for (drive, _, _token), fence in _fences.items())


def unconfirmed_owner_answers(root: Any, task_id: str) -> tuple[dict, ...]:
    """Only when the durable disposition could not be saved, keep the unresolved answer's coverage visible."""
    name, _ = delivery_key(root, {})
    with LOCK:
        return tuple(event for (drive, _, _token), event in _unconfirmed.items()
                     if drive == name and event is not None and event.get("task_id") == task_id)


def hold(key: tuple[dialogue_retry.DialogueRoot, str], event: dict, pending: dict, lineage, *, root: Any,
         force: bool = False) -> bool:
    """Keep the cut, or force a volatile hold for a proven pre-effect refusal of an original send."""
    from supervisor.event_observation import outstanding_answers_task
    from supervisor.message_bus import bound_dialogue_root
    from supervisor.progress_writer import capture_progress_predecessor

    token = _token(event)
    index = (*key, token)
    with LOCK:
        if index in _fences or index in _unconfirmed:
            return True  # a later copy cannot renew the cut or acquire the first send
    ids = lineage_for(event, lineage)
    source_root = bound_dialogue_root(root)
    slot = capture_progress_predecessor(source_root, ids)  # a live slot may transfer into R between the two reads
    predecessor = dialogue_retry.progress_predecessor(source_root, ids)
    through = predecessor[1] if predecessor is not None else 0
    from ouroboros.task_finalization import PROJECT_ROOM_ADDRESS

    needs_address = event.get("address") == PROJECT_ROOM_ADDRESS and event.get("chat_id") is None
    if slot is None and not through and not force and not needs_address and not _after_child_ending(source_root, event):
        return False
    insured = bool(pending) and _token(pending) == token
    first = False if is_first_original(event, pending) else None
    owner = outstanding_answers_task(event)
    stamp = ((owner, event.get("chat_id"), _text_digest(event), deepcopy(event["progress_meta"]["answers_owner_rows"]))
             if owner else None)
    probe = {name: event[name] for name in ("task_id", "delivery_id", "terminal_projection_token", "chat_id")
             if name in event}
    if type(attempt := event.get("task_attempt")) is int and attempt >= 0:
        probe["task_attempt"] = attempt
    # A handoff may write the outbox much later. Keep the host-authored notice's original owing time.
    probe["ts"] = event.get("ts") or utc_now_iso()
    fence = Fence(probe, ids, through, slot, source_root, None if insured else deepcopy(event),
                  first_entered=first, predecessor=predecessor, answer_stamp=stamp)
    with LOCK:
        _fences.setdefault(index, fence)
    if not fence.first_entered:
        dialogue_retry.request_drain()
    return True


def is_first_original(event: dict, pending: dict) -> bool:
    """Registration alone spends nothing; a recorded replay or transport failure moves the clock's owner."""
    return not event.get("_delivery_replay") and not pending.get("transport_failed") and _dispatch_attempts(pending) == 0


def follow_child_answer(root, task_id, delivery_id, ending, publish, *, ancestors=()) -> bool:
    """Attach to the exact attempt's held final, without I/O or taking a second progress cut.

    This exact final's first send may already have closed here with an unknown effect: the same
    continuation then waits on a closed fence for that disposition, with no send right."""
    attempt = ending.get("task_attempt")
    prefix = f"final:{task_id}:"
    if (type(attempt) is not int or attempt < 0 or
            (delivery_id and not (delivery_id.startswith(prefix) and TERMINAL_MESSAGE_ID.fullmatch(delivery_id)))):
        return False
    if not (has_held() or delivery_id and _unconfirmed):
        return False
    name, did = delivery_key(root, {"delivery_id": delivery_id})
    with LOCK:
        if did:
            index = (name, did, "")
            fence = _fences.get(index)
            spent = _unconfirmed.get(index)  # None once saved: the registry row then answers for its attempt
            if fence is None and index in _unconfirmed and (spent is None or spent.get("task_attempt") == attempt):
                probe = {"task_id": task_id, "delivery_id": did, "chat_id": ending.get("chat_id"),
                         "task_attempt": attempt, "ts": utc_now_iso()}
                fence = _fences[index] = Fence(probe, None, 0, None, name, None, first_entered=True, closed=True)
        else:
            # File recovery can rebuild task_done after the worker sent F but before it sent the id in task_done.
            matches = [item for (drive, key, token), item in _fences.items()
                       if drive == name and not token and key.startswith(prefix)
                       and TERMINAL_MESSAGE_ID.fullmatch(key)  # custody and Wrap up are separate deliveries
                       and (item.probe.get("task_id"), item.probe.get("task_attempt")) == (task_id, attempt)]
            fence = matches[0] if len(matches) == 1 else None
        if fence is None or (fence.probe.get("task_id"), fence.probe.get("task_attempt")) != (task_id, attempt):
            return False
        if fence.child is None:
            fence.child = (ending, publish)  # a duplicate task_done cannot install another publication
            fence.ancestors = tuple(ancestors)
    dialogue_retry.request_drain()
    return True


def _close(index) -> None:
    """Under LOCK: terminal transport custody can retire before its attached child ending."""
    fence = _fences.get(index)
    if fence is not None and fence.child is not None:
        fence.closed = True
    else:
        _fences.pop(index, None)


def forget(key: tuple[dialogue_retry.DialogueRoot, str], event: dict) -> None:
    """A positive acknowledgement retires this publication only."""
    with LOCK:
        _close((*key, _token(event)))


def retain_taken_tail(root: Any, events) -> None:
    """Borrow the untouched ordinary-stop envelopes before waiting for the serving duty to leave."""
    from supervisor.event_observation import outstanding_answers_task

    name, _ = delivery_key(root, {})
    for event in events:
        did, token = str(event.get("delivery_id") or ""), _token(event)
        if not did or event.get("type") != "send_message" or event.get("_delivery_replay"):
            continue
        owner = outstanding_answers_task(event)
        relay_coverage = did.startswith("relay-return:") and event.get("system_type") == "relay_reply" and owner
        if not (TERMINAL_MESSAGE_ID.fullmatch(did) or token or relay_coverage):
            continue
        stamp = ((owner, event.get("chat_id"), _text_digest(event), deepcopy(event["progress_meta"]["answers_owner_rows"]))
                 if owner else None)
        index = (name, did, token)
        with LOCK:
            if index in _unconfirmed:
                continue  # this untouched copy cannot supersede the already attempted one
            prior = _fences.get(index)
            if prior is not None:
                prior.answer_stamp = prior.answer_stamp or stamp
                continue  # preserve the first cut, the in-flight claimant and any returned send
            _fences[index] = Fence(event, None, 0, None, name, event, first_entered=True,
                                   answer_stamp=stamp, taken=True)


def _snapshot(root: Any, *, unsaved=False) -> tuple[tuple[tuple[dialogue_retry.DialogueRoot, str], Fence], ...]:
    from supervisor.message_bus import bound_dialogue_root

    name = bound_dialogue_root(root)
    with LOCK:
        return tuple(((drive, did), fence) for (drive, did, _), fence in _fences.items()
                     if (drive == name or fence.source_root == name)
                     and (not unsaved or fence.envelope is not None or fence.answer_stamp is not None
                          or fence.transport_failed or fence.child is not None))


def take_ready_fences(root: Any, considered: set) -> list[Fence]:
    """One early look per ready fence in the caller's drain; no delivery or retry authority."""
    ready = []
    for key, fence in _snapshot(root):
        identity = (*key, _token(fence.probe))
        if not fence.closed and identity not in considered and fence.first_entered is not True and not fence.waiting():
            considered.add(identity)
            ready.append(fence)
    return ready


def unsaved_count(root: Any) -> int:
    """Count volatile envelopes, including disclosures not saved at the failed first send."""
    name, _ = delivery_key(root, {})
    with LOCK:
        uncertain = sum(drive == name and event is not None for (drive, _, _token), event in _unconfirmed.items())
    return len(_snapshot(root, unsaved=True)) + uncertain


def wake_ready(root: Any, delivery_id: str = "") -> None:
    """Called on predecessor release, not on each refused registration or an idle tick."""
    if _fences and any((not delivery_id or key[1] == delivery_id) and
                       (fence.closed or not fence.first_entered and not fence.waiting())
           for key, fence in _snapshot(root)):
        dialogue_retry.request_drain()


def _disposition(registry: dict, event: dict) -> tuple[str, dict]:
    did, token = event["delivery_id"], _token(event)
    if not token and (did in _delivered_rows(registry, strict=True)
                      or did in _mapping_rows(registry, "answer_bindings", strict=True)):
        return "delivered", {}
    for state in ("exhausted", "superseded", "pending"):
        rows = _mapping_rows(registry, state, strict=True)
        if did not in rows:
            continue
        row = rows[did]
        if not isinstance(row, dict):
            raise ValueError("Malformed terminal delivery row")
        if _token(row) == token:
            return state, {**row, "delivery_id": did}
        if state == "pending":
            return "other_publication", {}
    return "absent", {}


def _probe(root: Any, event: dict) -> tuple[str, dict]:
    from ouroboros.terminal_projection import main_delivery_current, main_delivery_recorded
    from supervisor import terminal_delivery as td

    token = _token(event)
    try:
        if token:
            task = str(event.get("task_id") or "")
            if main_delivery_recorded(root, event["delivery_id"], task_id=task, publication_token=token):
                return "delivered", {}
            if not main_delivery_current(root, task, token):
                return "withdrawn", {}
        return _disposition(td._read_registry(root), event)
    except Exception:
        return "unavailable", {}  # an unreadable outbox is not proof of an unsent/withdrawn delivery


def _registered(key: tuple[dialogue_retry.DialogueRoot, str], fence: Fence, state: str, row: dict) -> None:
    """Drop the volatile copy only on a positive ownership transfer or closed disposition."""
    if state == "pending":
        stamp = fence.answer_stamp
        transferred = fence.covered(row) is row
        with LOCK:
            if not fence.first_entered or row.get("emitted"):
                fence.envelope = None
            if transferred and fence.answer_stamp is stamp:
                fence.answer_stamp = None
            if row.get("transport_failed"):
                fence.transport_failed = False
    elif state in ("delivered", "withdrawn") or (state in ("exhausted", "superseded")
            and (row.get("emitted") or not (fence.envelope or {}).get("emitted"))):
        forget(key, fence.probe)


def _handoff(key: tuple[dialogue_retry.DialogueRoot, str], fence: Fence, *, may_send=None, shutdown=False) -> tuple[str, dict]:
    from supervisor import terminal_delivery as td

    event = fence.envelope
    returned = bool((event or {}).get("emitted"))
    drive = key[0].path
    # A returned send is evidence already. Its exact-token mutation rechecks the registry under the lock.
    state, row = ("unavailable", {}) if returned else _probe(drive, fence.probe)
    covered = fence.covered(row)
    ending = fence.child[0] if fence.child is not None else None
    if ending is not None and state == "pending" and row.get("task_attempt") != ending["task_attempt"]:
        forget(key, fence.probe)
        return "other_publication", {}  # this other attempt's pending row cannot be sent by the child's fence
    # The locator also names the ancestors whose own answers follow this ending (``follow_saved_ending``).
    child = {**ending, "ancestors": list(fence.ancestors)} if shutdown and ending is not None else None
    if (returned or (event is not None and state == "absent" and fence.first_entered is False)
            or (state == "pending" and (child is not None or covered is not row
                                        or fence.transport_failed and not row.get("transport_failed")))):
        observed: dict = {}
        transfer = fence.covered({**covered, **(event or {}), "ts": fence.probe["ts"], "delivery_deferred": True,
                                  **({"child_completion": child} if child is not None else {}),
                                  **({"transport_failed": True} if fence.transport_failed else {})})
        td.register_pending_delivery(drive, transfer,
                                     observed=observed, may_send=may_send, **({"existing_only": True} if event is None else {}))
        if "state" in observed:
            state, row = observed["state"], {}
        elif "registry" in observed:
            try:
                state, row = _disposition(observed["registry"], fence.probe)
            except ValueError:
                state, row = "unavailable", {}
        elif not returned:  # a failed non-receipt handoff still needs a disposition to decide who owns the send
            state, row = _probe(drive, fence.probe)
    if child is not None and state == "pending" and row.get("child_completion") == child:
        with LOCK:
            fence.child = None  # the exact outbox row now owns the restart continuation
    elif child is not None and state == "absent" and fence.envelope is None:
        forget(key, fence.probe)  # ordinary exit can save the unknown ending; the missing F cannot be replayed
    elif child is not None and fence.ancestors and state in ("delivered", "exhausted", "superseded"):
        # F closed before the ending its named ancestors follow published: its answer binding or closed row keeps it.
        keep_closed_child_ending(drive, key[1], str(fence.probe.get("task_id") or ""), child, frame=fence.probe)
    _registered(key, fence, state, row)
    return state, row


def handoff_volatile(root: Any, active: set, *, deadline=None, saving=None, wait_sec: float = 0.0) -> int:
    """One register-only pass after normal shutdown quiesces producers. No transport."""
    from supervisor import terminal_delivery as td

    def allowed() -> bool:
        return saving() if saving is not None else deadline is None or time.monotonic() < deadline

    def budget() -> float:
        return wait_sec if deadline is None or not wait_sec else min(wait_sec, max(0.0, deadline - time.monotonic()))

    for key, fence in _snapshot(root, unsaved=True):
        if not allowed():
            break
        with LOCK:
            if key in active or _fences.get((*key, _token(fence.probe))) is not fence:
                continue
            active.add(key)
        try:
            if not allowed():
                break
            with acquisition_budget(budget()):
                if not fence.taken or (fence.envelope or {}).get("emitted"):
                    _handoff(key, fence, may_send=lambda: False, shutdown=True)
                else:
                    event = {**fence.covered(fence.probe), **({"transport_failed": True} if fence.transport_failed else {})}
                    relay = key[1].startswith("relay-return:")
                    observed: dict = {}
                    if not td.register_pending_delivery(key[0].path, event, observed=observed,
                                                        may_send=lambda: False, existing_only=relay):
                        continue
                    state = observed.get("state")
                    if state is None:
                        state, _ = _disposition(observed["registry"], event)
                    if state in ("delivered", "withdrawn", "pending", "exhausted", "superseded") or relay and state == "absent":
                        forget(key, fence.probe)
        finally:
            with LOCK:
                active.discard(key)
    name, _ = delivery_key(root, {})
    with LOCK:
        stranded = tuple(index for index, event in _unconfirmed.items() if index[0] == name and event is not None)
    for index in stranded:
        if not allowed():
            break
        with acquisition_budget(budget()):
            persist_unconfirmed(index)
    return unsaved_count(root)


def _replayable(root: Any, row: dict, sent: bool, *, may_send=None) -> bool:
    from supervisor import terminal_delivery as td

    if row.get("terminal_projection_token") or sent:
        return True
    attempts = td._dispatch_attempts(row)
    if attempts is None or ((attempts or row.get("transport_failed")) and not td._replay_due(row)):
        return False
    if attempts >= td._PENDING_MAX_REPLAYS:
        td._retire_exhausted(root, [row], may_send=may_send)
        return False
    return True


def buffered_offer(key, event: dict) -> Fence | None:
    """Offer exact returned evidence, or the first right after a proved direct refusal, to a matching copy."""
    with LOCK:
        fence = _fences.get((*key, _token(event)))
        if fence is None or fence.taken or fence.closed:
            return None
        if (fence.envelope or {}).get("emitted"):
            return fence  # the caller compares the envelope to the queued copy, before any receipt work
        if (not event.get("_delivery_replay") and fence.first_entered is False and fence.slot is None
                and not fence.through and fence.probe.get("chat_id") is not None
                and all(fence.probe.get(name) == event.get(name) for name in ("task_id", "task_attempt", "chat_id"))):
            return fence  # a forced pre-effect hold, not a progress or address cut
    return None


def prepare(key: tuple[dialogue_retry.DialogueRoot, str], fence: Fence, remembered, *, may_send=None) -> tuple[dict, bool] | None:
    """Only the physical claimant may transfer or continue a held envelope."""
    with LOCK:
        if fence.taken or fence.closed or _fences.get((*key, _token(fence.probe))) is not fence:
            return None
    if fence.envelope is not None and fence.envelope.get("emitted"):
        return dict(fence.envelope), True  # repairs the known send even without a readable registry
    drive = key[0].path
    state, row = _handoff(key, fence, may_send=may_send)
    if state in ("exhausted", "superseded") and row.get("emitted"):
        return {**row, "_delivery_replay": True}, False  # the retained send needs only its receipt
    if state == "pending":
        from supervisor.terminal_supersession import filter_schedule_report_debt

        sent = bool(row.get("emitted") or remembered(row) is not None)
        if not sent and (fence.first_entered is True or fence.waiting()):
            return None
        if fence.transport_failed and not (sent or row.get("transport_failed")):
            return None  # do not renew a first send or move the existing retry clock before custody confirms
        if not sent and row.get("terminal_projection_token") and row.get("transport_failed"):
            forget(key, fence.probe)  # its canonical retry owner keeps the clock
            return None
        if row.get("chat_id") is None:
            from supervisor.terminal_delivery import _address_project_rows

            addressed = _address_project_rows(drive, [row])
            if not addressed or addressed[0].get("chat_id") is None:
                return None
            row = addressed[0]
        if not filter_schedule_report_debt(drive, [row], may_send=may_send):
            return None  # preserve the original addressing and report rules
        row = fence.covered(row)
        if not sent and fence.first_entered is False and is_first_original({}, row):
            return row, True  # an insured first send needs no write to the replay counter
        if _replayable(drive, row, sent, may_send=may_send):
            return {**row, "_delivery_replay": True}, False
    elif state == "absent":
        event = fence.envelope
        if event is None:
            forget(key, fence.probe)  # already transferred, and this fresh registry proved it no longer owed
        elif fence.first_entered is False and not fence.waiting():
            from ouroboros.task_finalization import PROJECT_ROOM_ADDRESS
            from supervisor.terminal_delivery import _project_delivery_room, _record_event

            ready = {**event, "ts": fence.probe["ts"]}
            if ready.get("address") == PROJECT_ROOM_ADDRESS and ready.get("chat_id") is None:
                room = _project_delivery_room(drive, ready)
                if room is None:
                    return None
                if room == 0:
                    _record_event(drive, {"type": "terminal_delivery_withdrawn", "task_id": fence.probe.get("task_id"),
                                           "delivery_id": key[1], "detail": "its run lives in no Project room"},
                                  live=may_send is None or may_send())
                    forget(key, fence.probe)
                    return None
                ready.pop("address")
                ready["chat_id"] = room
            return ready, True
    return None


def enter_first(fence: Fence) -> None:
    """Consume the physical claimant's first-send right before a send with possible effects."""
    with LOCK:
        fence.first_entered = True


def restore_first(fence: Fence) -> None:
    """The claimant proved no effect. Keep the same cut and let the ordinary sweep recover it."""
    with LOCK:
        fence.first_entered = False


def preserve_receipt(key, event: dict, emitted: dict, *, may_send=None) -> dict:
    """Retain an exact returned send (first or replay) until the outbox or its ACK takes custody."""
    if not key[0]:
        return emitted
    index = (*key, _token(event))
    with LOCK:
        fence = _fences.get(index)
        if fence is None:
            probe = {**event, "ts": event.get("ts") or utc_now_iso()}
            fence = _fences[index] = Fence(probe, None, 0, None, key[0], None, first_entered=True)
        if prior := (fence.envelope or {}).get("emitted"):
            emitted = prior
        else:
            fence.envelope = {**event, "emitted": emitted}
        fence.first_entered = True  # this continuation is now receipt-only, including for a charged replay
    _handoff(key, fence, may_send=may_send)
    dialogue_retry.request_drain()
    return emitted


def note_transport_failure(key, event: dict, pending: dict, lineage, *, may_send=None) -> None:
    """Only an insured post-storage error transfers the first right to the ordinary retry clock."""
    hold(key, event, pending, lineage, root=key[0], force=True)
    with LOCK:
        fence = _fences[(*key, _token(event))]
        fence.transport_failed = True
        if fence.taken:
            return  # an older in-flight attempt returned during shutdown; the tail still owns only the save
        fence.first_entered = None
    _handoff(key, fence, may_send=may_send)


def persist_unconfirmed(index) -> bool:
    from ouroboros.terminal_outbox import retain_unconfirmed_first
    from supervisor.terminal_delivery import _disclose_exhausted_delivery

    with LOCK:
        event = _unconfirmed.get(index)
    if event is None:
        return False
    saved, mark, evicted = retain_unconfirmed_first(index[0].path, event)
    if not saved:
        return False
    with LOCK:
        _unconfirmed[index] = None  # retain only the exact identity, including during later read failure
    if mark is not None:
        _disclose_exhausted_delivery(index[0].path, mark, reason=FIRST_SEND_UNCONFIRMED, may_send=lambda: False)
    for row in evicted:
        _disclose_exhausted_delivery(index[0].path, row, reason="outbox_capacity", may_send=lambda: False)
    return True


def close_unconfirmed(key, event: dict) -> None:
    """The right was spent with an unknown effect; no longer an active continuation."""
    index = (*key, _token(event))
    with LOCK:
        _close(index)
        _unconfirmed[index] = event
    persist_unconfirmed(index)


def first_send_unconfirmed(key, event: dict, *, durable: bool = False) -> bool:
    index = (*key, _token(event))
    with LOCK:
        if index in _unconfirmed:
            return True
    if not durable:
        return False
    try:
        state, row = _disposition(_read_registry(key[0].path), event)
    except (OSError, ValueError):
        return False  # the established uninsured live path still gets its first chance; a local hold wins above
    return state == "exhausted" and row.get("reason") == FIRST_SEND_UNCONFIRMED  # returned sends repair via their own envelope


def refused_before_effect(error: Exception, *, sending: bool, is_progress: bool) -> bool:
    if not sending or (isinstance(error, StoreError) and getattr(error, "before_room_send", False) is True):
        return True  # the sender stamps the strict binding refusal before touching any row or transport
    # A required chat append wraps its StoreError once. A bare StoreError later in the sender
    # (or the cause of MessageTransportError) can instead describe work after the chat row landed.
    failure = error if is_progress else error.__cause__ if type(error) is RuntimeError else None
    return isinstance(failure, StoreError) and getattr(failure, "rollback_confirmed", None) is True


def child_delivery_disposition(registry: dict, event: dict, *, root: Any = None) -> dict | None:
    """Only this final and physical attempt can state sending or exhaustion on a child's card.

    An exhausted copy is named only after the root's byte check against ``root``; without it, unverified."""
    state, row = _disposition(registry, event)
    did, attempt = event["delivery_id"], event["task_attempt"]
    if state == "delivered":
        row = (_mapping_rows(registry, "answer_bindings", strict=True).get(did)
               or _mapping_rows(registry, "receipts", strict=True).get(did) or {})
    exact = row.get("task_id") == event.get("task_id") and type(row.get("task_attempt")) is int and row["task_attempt"] == attempt
    if exact and state == "pending":
        return None
    if exact and state == "exhausted":
        return exhausted_answer_disposition(root, did, row, registry)
    return {} if exact and state == "delivered" else {"state": "unknown"}


def finish_child_endings(root, active, *, may_send=None, saving=None) -> None:
    """The existing delivery duty (or ordinary in-budget exit) continues only closed local endings."""
    endings = [(key, fence) for key, fence in _snapshot(root) if fence.closed and fence.child is not None]
    allowed = saving or may_send
    if not endings or allowed is not None and not allowed():
        return
    try:
        registry = _read_registry(root)
    except (OSError, ValueError):
        log.debug("Child ending still owes a readable outbox disposition", exc_info=True)
        return
    released = False
    for key, fence in endings:
        if allowed is not None and not allowed():
            break
        index = (*key, _token(fence.probe))
        with LOCK:
            if (key in active or _fences.get(index) is not fence or fence.child is None
                    or saving is None and _unconfirmed.get(index) is not None):
                continue  # an unsaved unknown first send speaks after this same duty saves its disposition
            _, publish = fence.child
            active.add(key)
        try:
            disposition = child_delivery_disposition(registry, fence.probe, root=root)
            if disposition is not None and publish(disposition, may_send=may_send, saving=saving):
                with LOCK:
                    _fences.pop(index, None)
                released = True
        except Exception:
            log.debug("Child ending %s remains owed", fence.probe["task_id"], exc_info=True)
        finally:
            with LOCK:
                active.discard(key)
    if released and has_held():
        dialogue_retry.request_drain()  # an ancestor's answer held behind this ending may continue


def follow_saved_ending(root, delivery_id: str, row: dict, *, closed: bool = False) -> None:
    """After Restart, a saved locator puts its child ending back ahead of the named ancestors' own answers.

    It installs the local continuation before the pass that reads it sends anything. A pending F's exact final
    continues as an ordinary replay without a first-send right. A closed F (its receipt's answer binding, an
    exhausted or superseded row) keeps no send right: only the ending remains. Either way the outbox disposition
    publishes the ending, as in one process; a published card or a readable other attempt releases it."""
    child = row.get("child_completion")
    # A host receipt names no attempt: its binding's locator keeps the one of the frame it records (``child_binding``).
    attempt = row.get("task_attempt", child.get("final_attempt")) if isinstance(child, dict) else None
    if not (isinstance(child, dict) and type(attempt) is int and child.get("task_attempt") == attempt
            and isinstance(ancestors := child.get("ancestors"), list) and ancestors):
        return  # an older locator names no ancestors, another attempt's holds none: its ending continues as before
    from supervisor.events_task_done import complete_saved_child_ending

    name, did = delivery_key(root, {"delivery_id": delivery_id})
    probe = {key: row[key] for key in ("task_id", "terminal_projection_token", "chat_id") if key in row}
    probe.update(delivery_id=did, task_attempt=attempt, ts=row.get("ts") or utc_now_iso())
    publish = partial(complete_saved_child_ending, root, str(row.get("task_id") or ""), child)
    fence = Fence(probe, None, 0, None, name, None, first_entered=True if closed else None, child=(child, publish),
                  closed=closed, ancestors=tuple(ancestors))
    index = (name, did, _token(row))
    with LOCK:
        if index not in _fences and index not in _unconfirmed:
            _fences[index] = fence  # this process's own fence or spent first send keeps its state


def replay(ctx, rows: list, *, hints: set, active: set, remembered, send, resume, settle, may_send=None) -> list[str]:
    """One continuation pass; an absent or stale sweep never erases a first envelope."""
    from supervisor.event_observation import delivery_outstanding

    root = ctx.DRIVE_ROOT
    name, _ = delivery_key(root, {})
    present = {(name, row["delivery_id"]) for row in rows}
    insured = {(name, row["delivery_id"], _token(row)): row for row in rows
               if not row.get("exhausted_at") and not row.get("superseded_at")}
    for row in rows:  # a pending F, or a closed one whose returned send still needs its receipt (``_kept_send_facts``)
        closed = bool(row.get("exhausted_at") or row.get("superseded_at"))
        follow_saved_ending(root, row["delivery_id"], row, closed=closed)
    fences = {(*key, _token(fence.probe)): fence for key, fence in _snapshot(name) if not fence.closed}
    with LOCK:
        hints.difference_update(key for key in hints - present if key[0] == name)
        hinted = set(hints)
        receipt_repairs = {index for index, fence in fences.items() if (fence.envelope or {}).get("emitted")}
    continued = []
    sent = {(row["delivery_id"], _token(row)) for row in rows
            if (isinstance(fact := row.get("emitted"), dict) and fact
                and fact.get("terminal_projection_token", "") == _token(row)) or remembered(row) is not None}
    for index, fence in fences.items():
        if index in receipt_repairs or index[1:] in sent:
            receipt_repairs.add(index)
            if resume(fence):
                continued.append(index[1])
    for row in sorted(rows, key=lambda row: (row["delivery_id"], _token(row)) not in sent):
        key = (name, row["delivery_id"])
        index = (*key, _token(row))
        returned = index[1:] in sent
        if index in fences or (not returned and first_send_unconfirmed(key, row)):
            row["delivery_deferred"] = True  # never dispatch from this stale sweep snapshot
            if index not in fences and index in insured and (may_send is None or may_send()):
                with LOCK:
                    retry = key not in active and _unconfirmed.get(index) is not None
                if retry:
                    with acquisition_budget(0):
                        saved = persist_unconfirmed(index)
                    if saved and (may_send is None or may_send()):
                        settle(row)
            continue
        # A held original can leave just its returned-send fact in the outbox.
        if not (returned or row.get("delivery_deferred") or key in hinted):
            continue
        with LOCK:
            if key in active:
                continue
        if not returned and row.get("transport_failed") and row.get("terminal_projection_token"):
            row["delivery_deferred"] = False  # canonical Main keeps its own retry clock
            with LOCK:
                hints.discard(key)
            continue
        row["delivery_deferred"] = True
        if (delivery_outstanding(ctx.EVENT_Q, key[1]) is False
                and (returned or may_send is None or may_send())
                and _replayable(root, row, returned, may_send=may_send) and send(row)):
            continued.append(key[1])
    # A refused registration leaves no row above. Its disposition and independent rows are saved here, never its send.
    with LOCK:
        stranded = [(index, event) for index, event in _unconfirmed.items()
                    if index[0] == name and event is not None and index not in insured and index not in fences
                    and index[:2] not in active]
    for index, event in stranded:
        if may_send is not None and not may_send():
            break
        with acquisition_budget(0):
            saved = persist_unconfirmed(index)
        if saved and (may_send is None or may_send()):
            settle(event)
    behind = []
    for index, fence in fences.items():
        if index in receipt_repairs:
            continue
        if _after_child_ending(fence.source_root, fence.probe, fence):
            behind.append((index, fence))  # its tree's child ending publishes first, below
            continue
        row = insured.get(index)
        if (row is not None and fence.envelope is None and fence.covered(row) is row
                and not (fence.transport_failed and not row.get("transport_failed")) and fence.waiting()):
            continue  # one sweep read is enough until the cut releases or a receipt/transfer needs the claimant
        if resume(fence):
            continued.append(index[1])
    finish_child_endings(root, active, may_send=may_send)
    for index, fence in behind:
        if not _after_child_ending(fence.source_root, fence.probe, fence) and resume(fence):
            continued.append(index[1])
    return continued


def claim_early_exception_delivery(root: Any, drive_root: Any, task: dict, stored: dict,
                                   event_queue: Any, answer_delivery: dict, *, quiet: bool = False) -> bool:
    """Claim the one keyed error final of an early loop exception that died before registering or sending."""
    from ouroboros.task_finalization import TERMINAL_ORIGIN_HOST_NOTICE, UNREGISTERED_FINAL_DELIVERY
    from ouroboros.task_store import patch_document
    from ouroboros.terminal_projection import _unregistered_id
    from ouroboros.terminal_time import (
        displaced_handoff, ending_attempt, held_result, same_attempt_witness, same_drive,
        source_task_attempt, superseded_attempt, terminal_time_fact,
    )
    from supervisor import terminal_delivery
    from supervisor.log_addressing import TurnEventQueue

    task_id = str(task.get("id") or "")
    attempt = source_task_attempt(task)
    owner = task.get("_execution_owner")
    expected_tt = terminal_time_fact(stored)

    def same_owner(candidate: Any) -> bool:
        if owner is None and candidate is None:
            return True
        return isinstance(owner, dict) and same_attempt_witness(owner, candidate)

    def same_time(row: dict) -> bool:
        raw = row.get("terminal_time")
        if not (isinstance(raw, dict) and type(raw.get("v")) is int and raw.get("v") == 1):
            return False
        fact = terminal_time_fact(row)
        return (fact["source"] == "executor_terminal" and fact["occurred_at"] == expected_tt["occurred_at"]
                and same_attempt_witness(expected_tt["attempt"], fact["attempt"]))

    def undecided(row: dict) -> bool:
        row_attempt = source_task_attempt(row, recovered=True)
        return (row.get("status") == "failed" and row.get("reason_code") == "task_exception"
                and row.get("terminal_origin") == TERMINAL_ORIGIN_HOST_NOTICE and "completion_observations" not in row
                and type(row_attempt) is int and row_attempt == attempt
                and not held_result(row) and not superseded_attempt(row, attempt)
                and ending_attempt(task, row, root) is not None and same_owner(row.get("execution_owner"))
                and _unregistered_id(task_id, row) is None and same_time(row))

    def handoff_ok(txn: Any, row: dict, doc: dict) -> dict | None:
        nonlocal claimed
        if same_drive(txn.root, root) and displaced_handoff(task, row, txn.root, txn=txn):
            return None
        claimed = True
        return doc

    if (not task_id or type(attempt) is not int or attempt < 0
            or displaced_handoff(task, stored, root) or not undecided(stored)):
        return False
    claimed = False
    key = answer_delivery.get(UNREGISTERED_FINAL_DELIVERY) if isinstance(answer_delivery, dict) else None
    did = key.get("delivery_id") if isinstance(key, dict) else None
    no_reply_owed = quiet or type(task.get("chat_id")) is not int or task["chat_id"] <= 0
    valid_key = (not no_reply_owed
                 and isinstance(did, str) and did.startswith(f"final:{task_id}:") and did.count(":") == 2
                 and type(key.get("task_attempt")) is int and key["task_attempt"] == attempt)
    receipts = terminal_delivery.terminal_answer_receipts(root, task_id)
    if receipts.get("registry") == "unreadable":
        return False  # §5.1: an outbox read failure never proves absence
    clear_only = (no_reply_owed or receipts.get("state") in {"owed", "delivered", "exhausted"}
                  or bool(receipts.get("unverified_delivery_ids")))
    if not clear_only and (not valid_key or not isinstance(event_queue, TurnEventQueue)
                           or event_queue.task_id != task_id or event_queue.handed_final):
        return False

    def decide(row: dict) -> dict | None:
        nonlocal claimed
        claimed = False
        if not undecided(row):
            return None
        result = dict(row)
        if clear_only:
            result.pop(UNREGISTERED_FINAL_DELIVERY)
        else:
            result[UNREGISTERED_FINAL_DELIVERY] = key
        return result

    try:
        patch_document(drive_root, task_id, decide, last_word=handoff_ok)
    except (StoreError, OSError):
        log.warning("Could not record the early exception delivery decision for %s", task_id, exc_info=True)
        return False
    return claimed and not clear_only
