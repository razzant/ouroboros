"""The routing family of ``POST /api/decisions`` — clicks on saved legacy pickers.

The card binds an owner's click before handing it to the ordinary supervisor
handler. The deterministic dispatch token identifies a receipt, not another
permission to send. Steer replays read that act only; a missing receipt can
hide an in-flight or possibly written relay. A promotion replay keeps its
identity. A reopened card keeps every New task request that was refused, or that boot
proved never started: a replay of one hears that answer again and starts nothing. If the
card kept none (an older version's never did), the next press hears it and moves the card
to a new token, out of every old copy's reach. A new press gets a new identity and leaves
the refused record, saved or still owed by a busy store, as it is; only a failed id lookup
settled nothing, so its saved start goes on for the same words. A New task press saves its
intent before its claim shows, so a stop between them leaves boot a card to give back.
Confirmed dispatches close the original token under the claim's request id so a later click
reads or loses to its actual outcome; an outcome lands only in order after its own claim row.
A write that does not land answers with the card the journal holds.
A reopened card is also sent to the open windows; the supervisor reopens on a refusal
its click's waiter no longer reads (``settle_picker_refusal``), and admits a queued New task
copy only while its claim is still the card's newest act (``picker_claim_superseded``).
One gateway thread at a time owns a picker's window from reading its claims through the
queue handoff or its reopen; the receipt waits settle outside that slot.
"""

from __future__ import annotations

import hashlib
import logging
import pathlib
import secrets
import threading
from queue import Full
from typing import Any, Dict, Tuple

from ouroboros.promotion_intent import PICKER_DEBT
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)

_DISPATCHABLE = {"steer_task", "new_task_in_project"}
_STEER_CONFIRMED = {"delivered", "read"}
_DISPATCH_REFUSED = {"rejected", "needs_manual_target"}
# A claim of this version: "press-" keeps the option's original dispatch identity, "retry-" has one of its own. Older
# versions left claims untagged: those keep the original too, and their cards kept no refused request.
_PRESS_CLAIM_PREFIX, _RETRY_CLAIM_PREFIX = "press-", "retry-"

# Keep a promotion replay from dispatching while the first caller can still
# reopen its visible claim as unsent. Durable arbitration stays in the journal.
_PICKER_DISPATCH_LOCK = threading.Lock()
_PICKERS_DISPATCHING: set[tuple[pathlib.Path, str, str]] = set()
# A steer claim proved never handed off whose reopen did not land: only its own request's replay can free it, so
# that replay retries the reopen before claiming again. Process memory, as the window above.
_UNSENT_STEER_CLAIMS: set[tuple[pathlib.Path, str, str, str]] = set()


def parse_routing_decision_id(decision_id: str) -> Tuple[str, str]:
    """``routing:{client_message_id}:{routing_token}`` → (cmid, token)."""
    parts = str(decision_id or "").split(":")
    if len(parts) < 3 or parts[0] != "routing" or not parts[1] or not parts[-1]:
        return "", ""
    return ":".join(parts[1:-1]), parts[-1]


def _derived_identity(client_message_id: str, token: str, option_index: int, claim_id: str = "") -> Tuple[str, str]:
    """A retry's recorded claim alone distinguishes it from the original, even if the old result becomes unreadable."""
    suffix = f":{claim_id}" if claim_id.startswith(_RETRY_CLAIM_PREFIX) else ""
    seed = f"{client_message_id}:{token}:{int(option_index)}{suffix}".encode("utf-8")
    dispatch_token = hashlib.sha256(seed + b":token").hexdigest()
    task_id = hashlib.sha256(seed + b":task").hexdigest()[:16]
    return dispatch_token, task_id


# The card's original is not among the readable rows of a history holding an unread line.
_ORIGIN_GAP = "_origin_gap"


def _origin_message(
    drive_root: pathlib.Path, client_message_id: str, room=None, *, address=None,
) -> Dict[str, Any]:
    """Recover the owner's ORIGINAL message row by client_message_id.

    The picker transports the owner's exact ingress bytes to the chosen
    destination (the same rule the steer tool follows: a paraphrase must
    never replace the owner's text). A saved address binds the exact row;
    a missing or mismatched addressed row never falls back to a client-id lookup.
    Without an address, only rows carrying this id are read.
    A card written before receipts named their room (``room`` None) is placed by the one readable owner row
    with its id. Two distinct readable rows with one id are told apart by nothing the card saved, and an unread
    line hides only itself: while no single readable row answers, the card stays open."""
    if address:
        from ouroboros.chat_chain import _row_chat_id, resolve_row

        row, _ = resolve_row(drive_root, address)
        if (row and _row_chat_id(row) == room and row.get("direction") == "in"
                and row.get("client_message_id") == client_message_id):
            return row
        return {}

    from ouroboros import dialogue_store as ds
    from ouroboros.project_dialogue import unique_inbound_message

    target = str(client_message_id or "")
    if not target:
        return {}
    try:
        if room is None:
            room = ds.annotation_rooms(drive_root, [target]).get(target)
        found = unique_inbound_message(drive_root, {room}, target) if room is not None else None
        if found:
            return found
        ds.require_imported(drive_root, "chat")
        if ds.range_coverage(drive_root, "chat")["gaps"]:
            return {_ORIGIN_GAP: "the original message is not among its readable rows"}
    except ds.StoreError:
        raise
    except Exception:
        log.debug("origin-message lookup failed for %s", client_message_id, exc_info=True)
    return {}


def _options(row):
    return row["options"] if isinstance(row.get("options"), list) else []


def _recorded_option(row, prefix):
    reason = str(row.get("reason") or "")
    if reason.startswith(prefix):
        try:
            return int(reason[len(prefix):])
        except ValueError:
            pass
    return None


def _picker_state(drive_root, message, token):
    """Separate the card's authority from the dispatch receipt written for its winning option."""
    from ouroboros.chat_annotations import latest_picker_annotation

    room, latest, prior = latest_picker_annotation(drive_root, message, token)
    if latest.get("routing_token") == token:
        return room, latest, latest
    # The claimed option's own receipt: a steer's, or a promotion's, which the picker routes from the card.
    act = {"steer_task": "steer_task", "route_to_project": "new_task_in_project"}.get(latest.get("action"))
    if prior.get("routing_token") != token or not prior.get("source_row_address") or not act:
        return room, {}, latest
    if prior.get("status") == "dispatch_pending":
        index = _recorded_option(prior, "claimed_option:")
        options = _options(prior)
        if (index is None or not 0 <= index < len(options) or not isinstance(options[index], dict)
                or options[index].get("action") != act):
            return room, {}, latest
        claim_id = str(prior.get("claim_id") or "") if act == "new_task_in_project" else ""
    elif act == "steer_task" and prior.get("action") == "steer_task" and prior.get("status") in _STEER_CONFIRMED:
        index = _recorded_option(prior, "answered_option:")
        if index is None or prior.get("target") != latest.get("target"):
            return room, {}, latest
        claim_id = ""
    else:
        return room, {}, latest
    if latest.get("routing_token") != _derived_identity(message, token, index, claim_id)[0]:
        return room, {}, latest
    # A read may arrive even after closing. It still belongs to the same answer.
    return room, ({**prior, "status": "read"}
                  if prior.get("status") in _STEER_CONFIRMED and latest.get("status") == "read" else prior), latest


def _answered(decision_id, status, index, *, duplicate=False):
    return 200, {"ok": True, "decision_id": decision_id, "state": "answered", "dispatched": status,
                 **({"answered_index": index} if index is not None else {}),
                 **({"duplicate": True} if duplicate else {})}


def _unconfirmed(decision_id, reason="confirmation_timeout", *, steer):
    """``state``: the card gives way to its receipt line. A steer's always does; a New task's once it is only queued
    (the wait ended with nothing recorded): its receipt or its reopened card comes live, and another click adds nothing."""
    return 503, {"ok": False, "error": "dispatch_unconfirmed", "decision_id": decision_id, "reason": reason,
                 **({"state": "unconfirmed"} if steer or reason == "confirmation_timeout" else {})}


def _rejected(decision_id, action, outcome):
    from ouroboros.project_dialogue import routing_refusal_cause

    reason = str(outcome.get("reason") or outcome["status"])
    return 409, {"ok": False, "error": "dispatch_rejected", "decision_id": decision_id, "state": "open",
                 "reason": reason, "cause": routing_refusal_cause(action, "needs_manual_target", reason, None)}


def _unavailable(decision_id, exc, *, steer):
    return 503, {"ok": False, "error": "dispatch_unavailable", "decision_id": decision_id,
                 "detail": f"{type(exc).__name__}: {exc}", **({"state": "open"} if steer else {})}


def _record_picker(drive_root, message, source, token, action, status, **fields):
    from ouroboros.project_dialogue import append_chat_annotation
    from ouroboros.store import StoreError

    try:
        return append_chat_annotation(drive_root, message, **source, routing_token=token,
                                      action=action, status=status, **fields)
    except (OSError, StoreError, ValueError):
        log.debug("picker outcome append failed", exc_info=True)
        return False


def _publish_card(broadcast, room, message, row):
    """Send an open card to the windows, as its saved row reads, after any refusal frame of its dispatch: a window
    whose click response was lost, or whose card that refusal's receipt replaced, can pick again. WebSocket only:
    the numbered list for other transports was recorded with the original card."""
    from ouroboros.chat_annotations import ROUTING_RECEIPT_FIELDS

    if broadcast is None:
        from supervisor.message_bus import try_get_bridge

        broadcast = getattr(try_get_bridge(), "broadcast", None)
    if not callable(broadcast):
        return
    try:
        broadcast({"type": "message_annotation", "annotation_type": "routing_ack", "chat_id": int(room or 0),
                   "client_message_id": message, "suppress_bubble": True, "ts": utc_now_iso(),
                   **{key: row[key] for key in ROUTING_RECEIPT_FIELDS if row.get(key) not in (None, "")}})
    except Exception:
        log.debug("reopened picker publish failed for %s", message, exc_info=True)


def _open_card(drive_root, message, source, token, card, *, broadcast=None, **order):
    """Save the card open under ``token`` and send it to the windows. ``order``: what its row must follow."""
    card = {**card, "action": "route_decision", "status": "needs_manual_target"}
    if not _record_picker(drive_root, message, source, token, **card, **order):
        return False
    _publish_card(broadcast, source["source_chat_id"], message, {**card, **source, "routing_token": token})
    return True


def _reopen_claim(drive_root, message, source, token, proof, refusal, *, refused=None, unsent=False, broadcast=None):
    """Reopen the card only in order after its exact claim (``picker_claim``), never over a later choice. A sent
    steer's refusal must follow that claim; ``unsent``: its writer proves nothing was handed off, so the same request
    may try again. ``refused``: what answers this New task press (its refusal, or boot's proof that it never started),
    which the card then keeps for its request. An older version's claim is not kept: the card lost the requests refused
    before it, so its next press must still be told apart from their copies (``_press_identity``)."""
    if refused is not None:
        proof = {**proof, "settled": refused.get("status") in {"rejected", "not_started"}}
        if proof["claim_id"].startswith((_PRESS_CLAIM_PREFIX, _RETRY_CLAIM_PREFIX)):
            refusal = {**refusal, "refused_requests": [*(refusal.get("refused_requests") or []), {
                "request": proof["detail"], "option": proof["reason"],
                "reason": str(refused.get("reason") or refused.get("status") or "")}]}
    return _open_card(drive_root, message, source, token, refusal, broadcast=broadcast,
                      picker_claim={**proof, "unsent": True} if unsent else proof)


def _claim_row(token, proof):
    """The exact claim row an outcome of this click must follow."""
    return {"routing_token": token, "status": "dispatch_pending", "detail": proof["detail"], "reason": proof["reason"],
            "claim_id": proof["claim_id"]}


def _recorded(drive_root, message, source, token, decision_id, proof, *, steer, claimed=True, outcome=None):
    """Answer with the card the journal holds when a conditional write did not land. ``claimed`` False: the claim's
    compare-and-append (a busy journal included), so this click wrote and sent nothing; else this claim's closing or
    reopen, or its wait, met another act. ``outcome``: this claim's own refusal, when read. Nothing is sent."""
    from ouroboros.project_dialogue import chat_annotation_receipt
    from ouroboros.store import StoreError

    outcome = outcome or {}
    try:
        room, receipt, latest = _picker_state(drive_root, message, token)
    except (OSError, StoreError) as exc:
        if not claimed:  # nothing of this click landed: a retry reads the card again
            return _unavailable(decision_id, exc, steer=False)
        return _unconfirmed(decision_id, "routing_receipt_unavailable", steer=steer)
    status = str(receipt.get("status") or "")
    if not receipt:
        return 409, {"ok": False, "error": "decision_superseded", "decision_id": decision_id,
                     "state": "superseded", "latest_status": str(latest.get("status") or "")}
    if status == "needs_manual_target":
        if not claimed:
            return _unavailable(decision_id, TimeoutError("the card's journal was busy; nothing was claimed"),
                                steer=steer)
        # Reopened after this claim by its refusal's other reader (the supervisor, or a replay of this request).
        if outcome.get("status") not in _DISPATCH_REFUSED:
            try:
                outcome = chat_annotation_receipt(drive_root, message, proof["dispatch_token"], source_chat_id=room,
                                                  source_row_address=source["source_row_address"])
            except (OSError, StoreError):
                outcome = {}
        if outcome.get("status") not in _DISPATCH_REFUSED:
            outcome = {"status": "needs_manual_target"}
        return _rejected(decision_id, "steer_task" if steer else "route_to_project", outcome)
    if status == "dispatch_pending":
        if not claimed or (receipt.get("detail"), receipt.get("reason")) != (proof["detail"], proof["reason"]):
            return 409, {"ok": False, "error": "dispatch_in_flight", "decision_id": decision_id, "state": "pending"}
        # A refusal of this very claim whose reopen did not land: the same request's receipt-only replay reopens
        # it, so the card stays. Any other wait may hide a steer already handed to its reader.
        refused = outcome.get("status") in _DISPATCH_REFUSED and receipt.get("claim_id", "") == proof["claim_id"]
        return _unconfirmed(decision_id, "routing_receipt_unavailable", steer=steer and not refused)
    if receipt.get("detail") == proof["detail"]:
        return _answered(decision_id, status, _recorded_option(receipt, "answered_option:"), duplicate=True)
    return 409, {"ok": False, "error": "decision_closed", "decision_id": decision_id,
                 "state": "answered", "dispatched": status}


def _unclaimed(drive_root, message, source, token, proof, refusal, decision_id, exc, *, steer):
    """The claim's append raised, perhaps after its row landed. Nothing was handed off: only the row this click
    wrote (its ``claim_id``) reopens under the lock, and another click's claim, an identical one included, stays."""
    from ouroboros.store import StoreError

    if _reopen_claim(drive_root, message, source, token, proof, refusal, unsent=True):
        return _unavailable(decision_id, exc, steer=steer)
    try:
        _, receipt, _ = _picker_state(drive_root, message, token)
    except (OSError, StoreError):
        return _unconfirmed(decision_id, "routing_receipt_unavailable", steer=steer)
    if receipt.get("status") == "needs_manual_target":  # the claim never landed
        return _unavailable(decision_id, exc, steer=steer)
    if (receipt.get("status"), receipt.get("detail"), receipt.get("reason"), receipt.get("claim_id", "")) == (
            "dispatch_pending", proof["detail"], proof["reason"], proof["claim_id"]):
        if steer:  # this unsent claim landed and stays: its request's replay retries the reopen
            _UNSENT_STEER_CLAIMS.add((drive_root, message, token, proof["claim_id"]))
            return _unavailable(decision_id, exc, steer=False)
        return _unconfirmed(decision_id, "routing_receipt_unavailable", steer=False)
    return 409, {"ok": False, "error": "dispatch_in_flight", "decision_id": decision_id, "state": "pending"}


def _picker_event(drive_root, origin, message, dispatch_token, derived_task_id, chosen, manifest, effort, comment):
    """Translate the validated option and retained owner row onto the existing supervisor queue."""
    from ouroboros.chat_chain import row_address
    from ouroboros.chat_uploads import upload_specs
    from ouroboros.owner_relay import origin_snapshot, owner_quote, owner_row_source

    text = str(origin.get("text") or "")
    picker_note = f"[Owner picker comment] {comment}" if comment else ""
    evt: Dict[str, Any] = {
        "routing_token": dispatch_token, "chat_id": row_address(origin)["chat_id"], "client_message_id": message,
        "attachment_uploads": upload_specs(origin, drive_root) if origin.get("attachments") else
                              [dict(row) for row in (manifest or []) if isinstance(row, dict)],
        "ts": utc_now_iso(),
        "source_ref": owner_row_source(origin)[0],
        "origin_message_snapshot": origin_snapshot(origin, drive_root),
        "source_text": text,
    }
    if isinstance(origin.get("client_surface"), dict) and origin.get("client_surface"):
        evt["client_surface"] = dict(origin["client_surface"])
    if chosen["action"] == "steer_task":
        evt.update(type="steer_task", target_task_id=str(chosen.get("task_id") or ""),
                   # The owner's click relays the verified quote with its authority; the note is only his comment.
                   # The room veto reads the lane of this source (Main sees every root).
                   message=picker_note, quotes=[owner_quote(drive_root, origin)], issuer={"kind": "owner_turn"})
    else:
        # The act wears the route label regardless of source chat. The host, not a model turn, tells a refusal.
        evt.update(type="promote_chat_to_task", task_id=derived_task_id,
                   objective=f"{text}\n\n{picker_note}" if picker_note else text,
                   project_id=str(chosen.get("project_id") or ""), routed_from_main=True, host_initiated=True)
        if effort:
            evt["reasoning_effort"] = effort
    return evt


def _settle_steer(drive_root, message, source, token, decision_id, chosen, proof, refusal, option_index, *, replay):
    from ouroboros.routing_wait import wait_for_routing_annotation
    from ouroboros.store import StoreError

    try:
        outcome = wait_for_routing_annotation(drive_root, message, proof["dispatch_token"], **source,
                                              timeout_sec=0 if replay else None, after=_claim_row(token, proof))
    except (OSError, StoreError):
        return _unconfirmed(decision_id, "routing_receipt_unavailable", steer=True)
    refused = {}
    if (outcome.get("routing_token") == proof["dispatch_token"] and outcome.get("action") == "steer_task"
            and outcome.get("target") == proof["target"]):
        status = outcome["status"]
        if status in _STEER_CONFIRMED:
            read = {}
            closed = _record_picker(drive_root, message, source, token, "steer_task", status,
                                    target=proof["target"],
                                    target_label=str(chosen.get("label") or chosen.get("title") or chosen.get("project_name") or ""),
                                    detail=proof["detail"], reason=f"answered_option:{option_index}",
                                    picker_claim=proof, retained_read=read)
            if closed:
                return _answered(decision_id, "read" if read else "delivered", option_index, duplicate=replay)
        elif status in _DISPATCH_REFUSED:
            if _reopen_claim(drive_root, message, source, token, proof, refusal):
                return _rejected(decision_id, "steer_task", outcome)
            refused = outcome
        elif status == "unconfirmed":
            return _unconfirmed(decision_id, str(outcome.get("reason") or "confirmation_timeout"), steer=True)
    elif outcome:  # the wait's own timeout, or a receipt this steer did not write
        return _unconfirmed(decision_id, steer=True)
    # The closing or reopen did not land, or another act followed the claim: the supervisor reopened the card after
    # this refusal, or a competing recovery closed it. Read back the winner; do not enqueue.
    return _recorded(drive_root, message, source, token, decision_id, proof, steer=True, outcome=refused)


def _settle_promotion(drive_root, message, token, decision_id, option_index, evt, source, chosen, proof, refusal):
    from ouroboros.project_dialogue import ROUTING_DESTINATION_FIELDS, chat_annotation_receipt
    from ouroboros.routing_wait import wait_for_promotion_admission
    from ouroboros.store import StoreError

    task_id, dispatch_token = evt["task_id"], evt["routing_token"]
    try:
        # The admission record is final for its token; the refusal receipt counts only after this claim.
        outcome = wait_for_promotion_admission(drive_root, task_id, dispatch_token, client_message_id=message,
                                               after=_claim_row(token, proof), **source)
    except (OSError, StoreError):
        return _unconfirmed(decision_id, "routing_receipt_unavailable", steer=False)
    if not outcome:  # another act followed the claim
        return _recorded(drive_root, message, source, token, decision_id, proof, steer=False)
    # A start the saved queue has is accepted, even if the line that should say so was not written.
    status = "scheduled" if outcome.get("queue_snapshot_persisted") is True else str(outcome.get("status") or "unconfirmed")
    if status in _DISPATCH_REFUSED or status == "not_started":  # not_started: proved never admitted, final
        if _reopen_claim(drive_root, message, source, token, proof, refusal, refused=outcome):
            return _rejected(decision_id, "route_to_project", outcome)
        return _recorded(drive_root, message, source, token, decision_id, proof, steer=False, outcome=outcome)
    if status != "scheduled":
        return _unconfirmed(decision_id, str(outcome.get("reason") or "confirmation_timeout"), steer=False)
    # The admitted root reports its actual effort, not the card's request.
    effort = ""
    if evt.get("reasoning_effort"):
        from ouroboros.task_results import load_task_result

        try:
            effort = str((load_task_result(drive_root, task_id) or {}).get("reasoning_effort") or "")
        except Exception:
            log.debug("admitted effort read failed for %s", task_id, exc_info=True)
    try:
        try:
            landed = chat_annotation_receipt(drive_root, message, dispatch_token)
        except OSError:  # keep the confirmed admission even without its navigation fields
            landed = {}
        _record_picker(drive_root, message, source, token, "promote_chat_to_task", status,
                       target=str(chosen.get("project_id") or ""),
                       target_label=str(chosen.get("label") or chosen.get("title") or chosen.get("project_name") or ""),
                       detail=proof["detail"], reason=f"answered_option:{option_index}", reasoning_effort=effort,
                       picker_claim=proof, **{key: landed[key] for key in ROUTING_DESTINATION_FIELDS if key in landed})
    except Exception:
        log.debug("promotion closing annotation failed", exc_info=True)
    code, payload = _answered(decision_id, status, option_index)
    return code, {**payload, "task_id": task_id, **({"reasoning_effort": effort} if effort else {})}


def _owe_claim(drive_root, evt, claim_id):
    """On an open card only: ``{}`` when this press may use the option's original identity, else the admission in its way.
    An unsettled intent (an unsent press, or a lookup failure before the queue put, which may have left an admitting stub)
    is prepared again under this claim for boot give-back, unless this press says something else (its comment). A start
    recorded as refused or never started, or held by a restart, admits nothing more. What is in the way stays intact."""
    from ouroboros.promotion_intent import start_held
    from ouroboros.routing_wait import is_own_admission_stub
    from ouroboros.task_results import write_task_result

    def prepare(current, _incoming):
        admission = current.get("promotion_admission") or {}
        if (not is_own_admission_stub(current, evt["routing_token"]) or admission.get("phase") not in {"prepared", "admitting"}
                or {**(current.get("promotion_intent") or {}), "ts": ""} != {**evt, "ts": ""}):
            return None
        prepared = {**admission, "phase": "prepared", "claim_id": claim_id}
        prepared.pop("admission_started_at", None)
        return {"status": "requested", "promotion_admission": prepared}

    stored = write_task_result(drive_root, evt["task_id"], "requested", strict_existing_dict=True,
                               _field_projector=prepare) or {}
    admission = stored.get("promotion_admission") or {}
    if admission.get("routing_token") != evt["routing_token"] or admission.get("claim_id") == claim_id:
        return {}
    return admission if admission.get("status") in {"emitted", "rejected", "not_started"} or start_held(stored) else {}


def _press_identity(drive_root, evt, token, option_index, proof, refused):
    """Settle in ``evt`` and ``proof`` which identity a New task press starts under: the option's original one while only
    failed lookups refused it (they settled nothing), else a fresh one. Returns the refusal that stops the press instead:
    that start was refused or never began, and the card kept no request of it, so this POST may be a copy of that one."""
    from ouroboros.project_dialogue import chat_annotation_receipt

    message = evt["client_message_id"]
    old = {} if refused else chat_annotation_receipt(drive_root, message, evt["routing_token"])
    if old.get("status") in _DISPATCH_REFUSED:
        return old
    # A refusal the card keeps has spent the original identity, even while a busy store still owes its record.
    # An unreadable record proves nothing about its id: after that refusal the record itself decides.
    if all(row.get("reason") == "task_id_lookup_failed" for row in refused):
        old = _owe_claim(drive_root, evt, proof["claim_id"])
        if not old:
            return {}
        if not refused and old["status"] != "emitted":  # emitted: an unsent press with other words, which settled nothing
            return old
    claim_id = _RETRY_CLAIM_PREFIX + secrets.token_hex(8)
    evt["routing_token"], evt["task_id"] = _derived_identity(message, token, option_index, claim_id)
    proof.update(dispatch_token=evt["routing_token"], claim_id=claim_id)
    return {}


def _dispatch_picker(drive_root, evt, source, token, refusal, proof, decision_id, *, steer, replay):
    """Only failure proved before this claim's first queue handoff reopens the card. A lost queue response, or a
    promotion replay that fails before its own handoff while the first may be in flight, leaves the claim pending."""
    from multiprocessing.reduction import ForkingPickler
    from supervisor.workers import get_event_q

    attempting = False
    try:
        ForkingPickler.dumps(dict(evt))
        if not steer:
            # Only the queued copy names its exact claim (``picker_claim_superseded``): the durable intent that a
            # re-pick of this option compares stays the same.
            evt["picker_claim"] = {**_claim_row(token, proof), **source}
        queue = get_event_q()
        attempting = True
        queue.put_nowait(dict(evt))
        return None
    except Exception as exc:
        log.warning("routing decision dispatch failed", exc_info=True)
        if attempting and not isinstance(exc, Full):
            # A failed response from the queue cannot tell whether it took the event.
            return _unconfirmed(decision_id, "queue_handoff_unconfirmed", steer=steer)
        if replay:  # promotions only: a steer replay reads its receipt and sends nothing
            return _unavailable(decision_id, exc, steer=False)
        message = evt["client_message_id"]
        if not _reopen_claim(drive_root, message, source, token, proof, refusal, unsent=True) and steer:
            # Nothing reached the queue, but the claim stays: its request's replay retries the reopen.
            _UNSENT_STEER_CLAIMS.add((drive_root, message, token, proof["claim_id"]))
            return _unavailable(decision_id, exc, steer=False)
        return _unavailable(decision_id, exc, steer=steer)


def handle_routing_decision(
    drive_root: pathlib.Path, *, request_id: str, decision_id: str,
    option_index: int, comment: str = "",
) -> Tuple[int, Dict[str, Any]]:
    """Execute or reconcile one picker choice; returns (http_status, payload)."""
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.project_dialogue import append_chat_annotation
    from ouroboros.settings_scales import EFFORT_SCALE
    from ouroboros.store import StoreError, StoreMigrating

    message, token = parse_routing_decision_id(decision_id)
    if not message or not token:
        return 400, {"ok": False, "error": "malformed_decision_id", "decision_id": decision_id}
    key = (drive_root, message, token)
    with _PICKER_DISPATCH_LOCK:
        if key in _PICKERS_DISPATCHING:
            return 409, {"ok": False, "error": "dispatch_in_flight", "decision_id": decision_id, "state": "pending"}
        _PICKERS_DISPATCHING.add(key)
    try:
        room, receipt, latest = _picker_state(drive_root, message, token)
        if receipt.get("status") == "dispatch_pending" and _free_not_started(drive_root, message, token, room, receipt):
            room, receipt, latest = _picker_state(drive_root, message, token)
        if not receipt:
            return 409, {"ok": False, "error": "decision_superseded", "decision_id": decision_id,
                         "state": "superseded", "latest_status": str(latest.get("status") or "")}
        status = str(receipt.get("status") or "")
        request = f"request:{request_id}"
        same_request = receipt.get("detail") == request
        replay = status == "dispatch_pending"
        if replay:
            if not same_request:
                return 409, {"ok": False, "error": "dispatch_in_flight", "decision_id": decision_id, "state": "pending"}
            if type(option_index) is not int or receipt.get("reason") != f"claimed_option:{option_index}":
                return 409, {"ok": False, "error": "request_option_mismatch", "decision_id": decision_id, "state": "pending"}
        elif status != "needs_manual_target":
            if same_request:
                return _answered(decision_id, status, _recorded_option(receipt, "answered_option:"), duplicate=True)
            return 409, {"ok": False, "error": "decision_closed", "decision_id": decision_id,
                         "state": "answered", "dispatched": status}
        options = _options(receipt)
        if type(option_index) is not int or not 0 <= option_index < len(options):
            return 400, {"ok": False, "error": "option_out_of_range", "decision_id": decision_id}
        chosen = options[option_index] if isinstance(options[option_index], dict) else {}
        action = str(chosen.get("action") or "")
        if action not in _DISPATCHABLE:
            return 400, {"ok": False, "error": "option_not_dispatchable", "decision_id": decision_id, "action": action}
        steer = action == "steer_task"
        refused = [] if steer or replay else [row for row in receipt.get("refused_requests") or [] if isinstance(row, dict)
                                              and row.get("option") == f"claimed_option:{option_index}"]
        if told := next((row for row in refused if row.get("request") == request), None):
            # This very press was answered: it starts nothing, and a window that still holds it gets the card again.
            _publish_card(None, room, message, receipt)
            return _rejected(decision_id, "route_to_project", {**told, "status": "rejected"})
        try:
            origin = _origin_message(drive_root, message, room, address=receipt.get("source_row_address"))
        except ValueError:
            origin = {}  # a malformed recorded address identifies no owner row
        except StoreError as exc:
            error = "history_importing" if isinstance(exc, StoreMigrating) else "history_unavailable"
            if replay and steer:
                return _unconfirmed(decision_id, error, steer=True)
            return 503, {"ok": False, "error": error, "decision_id": decision_id, "state": "open", "reason": str(exc)}
        if not str(origin.get("text") or "").strip():  # emptiness check only; dispatch carries the verbatim words
            if replay and steer:
                return _unconfirmed(decision_id, "origin_text_unavailable", steer=True)
            return 409, {"ok": False, "error": "origin_text_unavailable", "decision_id": decision_id, "state": "open",
                         "reason": (f"The history holds an unread line, so {origin[_ORIGIN_GAP]}. "
                                    "You can send a new request naming the intended work."
                                    if _ORIGIN_GAP in origin else "the original message could not be recovered")}
        physical = row_address(origin)
        source = {"source_chat_id": physical["chat_id"], "source_row_address": format_address(physical)}
        claim_id = str(receipt.get("claim_id") or "") if replay else _PRESS_CLAIM_PREFIX + secrets.token_hex(8)
        dispatch_token, derived_task_id = _derived_identity(message, token, option_index, claim_id)
        proof = {"dispatch_token": dispatch_token, "detail": request, "reason": f"claimed_option:{option_index}",
                 "claim_id": claim_id, **({"target": str(chosen.get("task_id") or "")} if steer else {})}
        # A steer starts no root, but the original card's effort survives if reopened.
        effort = str(receipt.get("reasoning_effort") or "")
        effort = effort if effort in EFFORT_SCALE else ""
        refusal = {"options": options, "attachment_manifest": receipt.get("attachment_manifest"),
                   "reasoning_effort": effort, "refused_requests": receipt.get("refused_requests")}
        unsent = (drive_root, message, token, claim_id)
        if steer and replay and unsent in _UNSENT_STEER_CLAIMS:  # never handed off: reopen, then claim and send anew
            if not _reopen_claim(drive_root, message, source, token, proof, refusal, unsent=True):
                return _unavailable(decision_id, TimeoutError("the unsent claim could not be reopened yet"), steer=False)
            _UNSENT_STEER_CLAIMS.discard(unsent)
            replay, proof["claim_id"] = False, _PRESS_CLAIM_PREFIX + secrets.token_hex(8)
        if not (steer and replay):
            evt = _picker_event(drive_root, origin, message, dispatch_token, derived_task_id, chosen,
                                refusal["attachment_manifest"], effort, comment)
            if not steer:
                from ouroboros.promotion_intent import prepare_promotion_intent

                try:
                    if not replay and (old := _press_identity(drive_root, evt, token, option_index, proof, refused)):
                        # No copy made on the old token can start anything once the card stands under a new one.
                        _open_card(drive_root, message, source, secrets.token_hex(16), {**refusal, "refused_requests": None},
                                   require_latest_status={"needs_manual_target"}, require_latest_token={token})
                        return _rejected(decision_id, "route_to_project", old)
                    # Saved before its claim shows: from then on boot can prove this press never started and give it back.
                    prepare_promotion_intent(drive_root, evt, claim_id=proof["claim_id"])
                except Exception as exc:  # nothing claimed: the card stays open
                    log.warning("routing decision intent was not saved", exc_info=True)
                    return _unavailable(decision_id, exc, steer=False)
            if not replay:
                # Claim BEFORE the side effect; the original token is still the latest open card under the append lock.
                try:
                    claimed = append_chat_annotation(drive_root, message, **source, action="route_decision",
                                                     status="dispatch_pending", routing_token=token, detail=request,
                                                     reason=proof["reason"], claim_id=proof["claim_id"],
                                                     require_latest_status={"needs_manual_target"},
                                                     require_latest_token={token}, **refusal)
                except (OSError, StoreError) as exc:
                    return _unclaimed(drive_root, message, source, token, proof, refusal, decision_id, exc, steer=steer)
                if not claimed:  # the compare lost, or the journal was busy: report what it holds
                    return _recorded(drive_root, message, source, token, decision_id, proof, steer=steer, claimed=False)
            failure = _dispatch_picker(drive_root, evt, source, token, refusal, proof, decision_id, steer=steer, replay=replay)
            if failure is not None:
                return failure
    finally:
        with _PICKER_DISPATCH_LOCK:
            _PICKERS_DISPATCHING.remove(key)
    if steer:
        return _settle_steer(drive_root, message, source, token, decision_id, chosen, proof, refusal, option_index, replay=replay)
    return _settle_promotion(drive_root, message, token, decision_id, option_index, evt, source, chosen, proof, refusal)


def settle_picker_refusal(drive_root, client_message_id: str, fields: Dict[str, Any], broadcast=None) -> None:
    """The supervisor saved and sent a refusal receipt (``fields``). When it refused a card's claimed option, reopen
    the card in order after that exact claim, as the click's waiter would, and send it after the refusal's ACK, so a
    window whose click response timed out, was lost, or came back without the options can pick again; a card already
    reopened is sent again. The reopen keeps every rule of ``_settle_picker_claim``. Never raises."""
    dispatch_token = str(fields.get("routing_token") or "")
    if not (client_message_id and dispatch_token and fields.get("action") in {"steer_task", "route_to_project"}):
        return
    try:
        _settle_refusal(pathlib.Path(drive_root), str(client_message_id), dispatch_token, broadcast)
    except Exception:
        log.debug("picker refusal settlement failed for %s", client_message_id, exc_info=True)


def _claim_settlement(room, receipt, dispatch_token):
    """The (source, proof, refusal) that reopen a pending claim ``receipt`` after its own outcome, as its waiter would."""
    options = _options(receipt)
    index = _recorded_option(receipt, "claimed_option:")  # ``_picker_state`` matched it to this claim
    proof = {"dispatch_token": dispatch_token, **{key: str(receipt.get(key) or "") for key in
                                                  ("detail", "reason", "claim_id")},
             **({"target": str(options[index].get("task_id") or "")}
                if options[index].get("action") == "steer_task" else {})}
    refusal = {"options": options, "attachment_manifest": receipt.get("attachment_manifest"),
               "reasoning_effort": str(receipt.get("reasoning_effort") or ""),
               "refused_requests": receipt.get("refused_requests")}
    return {"source_chat_id": room, "source_row_address": str(receipt.get("source_row_address") or "")}, proof, refusal


def _free_not_started(drive_root, message, token, room, receipt):
    """Reopen a pending New task claim proved never admitted (``rejected`` or ``not_started`` under its own token:
    final, no admission can begin after it). Its queued copy may have been
    dropped unread (``picker_claim_superseded``) with no refusal. That proof answers the claim's request, so a copy of
    it starts nothing either. An unreadable result frees nothing."""
    from ouroboros.task_results import load_task_result

    index, options = _recorded_option(receipt, "claimed_option:"), _options(receipt)
    if index is None or not 0 <= index < len(options) or not isinstance(options[index], dict) or (
            options[index].get("action") != "new_task_in_project"):
        return False
    dispatch_token, task_id = _derived_identity(message, token, index, str(receipt.get("claim_id") or ""))
    try:
        admission = (load_task_result(drive_root, task_id) or {}).get("promotion_admission") or {}
    except Exception:
        log.debug("promotion admission unreadable for %s", task_id, exc_info=True)
        return False
    if admission.get("status") not in {"not_started", "rejected"} or admission.get("routing_token") != dispatch_token:
        return False
    source, proof, refusal = _claim_settlement(room, receipt, dispatch_token)
    return _reopen_claim(drive_root, message, source, token, proof, refusal, refused=admission)


def _settle_refusal(drive_root, message, dispatch_token, broadcast):
    from ouroboros.chat_annotations import latest_picker_annotation

    room, newest, prior = latest_picker_annotation(drive_root, message, dispatch_token)
    card = prior if newest.get("routing_token") == dispatch_token else newest
    token = str(card.get("routing_token") or "")
    if card.get("action") != "route_decision" or token in {"", dispatch_token}:
        return
    room, receipt, latest = _picker_state(drive_root, message, token)
    if receipt.get("status") == "dispatch_pending" and latest.get("routing_token") == dispatch_token:
        source, proof, refusal = _claim_settlement(room, receipt, dispatch_token)
        if _reopen_claim(drive_root, message, source, token, proof, refusal, broadcast=broadcast,
                         refused=None if "target" in proof else latest):  # a steer's replay may send again
            return
        room, receipt, latest = _picker_state(drive_root, message, token)
    if receipt.get("status") == "needs_manual_target" and receipt.get("routing_token") == token and _options(receipt):
        _publish_card(broadcast, room, message, receipt)


def picker_claim_superseded(drive_root, evt: Dict[str, Any]) -> str:
    """Why a card's queued New task copy admits nothing: "superseded" when it met a later act on its card,
    "claim_unreadable" when the journal could not be read twice; "" admits. Each copy the gateway hands off names its
    exact claim (``picker_claim``); once that claim is no longer the newest act on its source (this dispatch's
    receipt, a reopened card, another choice or another act followed it), the supervisor admits nothing for the copy.
    So a same-request replay's twin, or a copy behind a reopened card, has no second effect and sends no second
    receipt. An unreadable claim is not proof of either: nothing is admitted, the claim stays pending, and boot
    reconciliation of its prepared intent (``reconcile_picker_intents``) gives the card back. An event without the
    name keeps its ordinary admission."""
    claim = evt.get("picker_claim")
    if not isinstance(claim, dict):
        return ""
    from ouroboros.chat_annotations import latest_picker_annotation

    fields = {key: value for key, value in claim.items() if key != "source_chat_id"}
    for attempt in (1, 2):  # one fresh read again before giving up: a transient failure must not drop the copy
        try:
            room, newest, _ = latest_picker_annotation(pathlib.Path(drive_root), str(evt.get("client_message_id") or ""),
                                                       str(fields.get("routing_token") or ""))
            break
        except Exception:
            if attempt == 2:
                log.warning("picker claim unreadable for %s; nothing admitted, its claim stays pending",
                            evt.get("task_id"), exc_info=True)
                return "claim_unreadable"
    if room != claim.get("source_chat_id") or any(newest.get(key, "") != value for key, value in fields.items()):
        log.info("a later act on the card answered queued promotion %s; nothing admitted", evt.get("task_id"))
        return "superseded"
    return ""


def picker_refusal_guard(evt: Dict[str, Any], status: str) -> Dict[str, Any]:
    """A queued New task copy's refusal receipt lands only while its exact claim is still the card's newest act,
    compared under the append lock: once the click's waiter reopened the card or another choice followed, that late
    refusal is obsolete and writes nothing, so it never supersedes the newer act. A legacy claim without an id
    requires the newest act to have none either (None), so it can never match a newer claim's id."""
    claim = evt.get("picker_claim")
    if not isinstance(claim, dict) or status not in {"needs_manual_target", "rejected"}:
        return {}
    return {"require_latest_fields": {key: (value or None) if key == "claim_id" else value
                                      for key, value in claim.items() if key != "source_chat_id"}}


def reconcile_picker_intents(drive_root, *, protected: set) -> dict:
    """Boot reconciliation of prepared promotion intents, then give back pending cards with a recorded refusal or
    ``not_started``. The debt (``PICKER_DEBT``: task id and the exact claim id prepared with the intent) is
    written in the same transaction as that verdict and retired only once settled (``_give_back``): an unreadable
    journal or a busy lock leaves it for the next boot, which reads only those ids, never failed results at large."""
    from ouroboros import obligations
    from ouroboros.promotion_intent import reconcile_promotion_intents

    report = reconcile_promotion_intents(drive_root, protected=protected, debt=PICKER_DEBT)
    try:
        debts = obligations.members(drive_root, PICKER_DEBT)
    except Exception:
        log.warning("picker give-back debts unreadable; the next boot retries them", exc_info=True)
        return report
    for task_id, facts in debts.items():
        if task_id in protected:
            continue
        try:
            if _give_back(drive_root, task_id, str(facts.get("claim_id") or "")):
                obligations.remove(drive_root, PICKER_DEBT, task_id)
        except Exception:
            log.warning("picker card of not-started %s was not given back; the next boot retries", task_id,
                        exc_info=True)
    return report


def _give_back(drive_root, task_id, claim_id) -> bool:
    """Settle one debt: True once the card reopened under the locked compare, or the readable journal's newest act on
    the intent's own physical source (``source_ref``) is not the exact owed claim (its ``claim_id``, under the
    identity its press derived from that very claim): another act, a newer claim of the same option included, keeps
    the card. A legacy intent without a claim id frees only a claim without one.
    An unreadable result or journal raises; an absent result or a busy lock returns False: the debt stays."""
    from ouroboros.chat_annotations import addressed_chat_annotations, latest_picker_annotation, routing_source_address
    from ouroboros.task_results import load_task_result

    stored = load_task_result(drive_root, task_id, strict=True)
    if not isinstance(stored, dict):
        return False  # absent: the debt stays
    intent = stored.get("promotion_intent") or {}
    message, dispatch_token, room = (str(intent.get("client_message_id") or ""),
                                     str(intent.get("routing_token") or ""), intent.get("chat_id"))
    address = routing_source_address(intent.get("source_ref"), room, message) if message else ""
    if not (dispatch_token and address):
        return True
    claim = addressed_chat_annotations(drive_root, message_ids={message}).get((room, message, address)) or {}
    if claim.get("routing_token") == dispatch_token and claim.get("status") in {*_DISPATCH_REFUSED, "unconfirmed"}:
        # The process stopped between the refusal's own annotation and the card's conditional reopen, or a busy store
        # left this start unconfirmed before its record became final.
        _, _, claim = latest_picker_annotation(drive_root, message, dispatch_token)
        if claim.get("source_row_address") != address:
            return True
    token, index = str(claim.get("routing_token") or ""), _recorded_option(claim, "claimed_option:")
    if not (claim.get("status") == "dispatch_pending" and str(claim.get("claim_id") or "") == claim_id
            and index is not None and token != dispatch_token
            and _derived_identity(message, token, index, claim_id) == (dispatch_token, task_id)):
        return True
    return _free_not_started(drive_root, message, token, room, claim)


__all__ = ["handle_routing_decision", "parse_routing_decision_id", "picker_claim_superseded", "picker_refusal_guard",
           "reconcile_picker_intents", "settle_picker_refusal"]
