"""``card:{card_id}:{action_id}`` — the owner's press on a living card (``POST /api/decisions``).

A press on a host-drawn control (a card's ``action`` or ``form``) is the owner's act.
Each press is its own submission, idempotent on ``request_id``, and names the card
``revision`` it was drawn from: a press on a card that changed since (a kept copy, a
stale page) answers 409 ``card_stale`` instead of reaching whatever control now has
that id. An action declaring ``once: true`` keeps only its first press (a later one
answers 409 with the winner). The card store records the press first, then it is
delivered: into the authoring task's mailbox as a ``card_input`` frame while that task
lives, else its admitted Continue successor's (a paused, held or queued one keeps it until
it continues and reads it: ``awaiting_recipient_read``; no hold is released), else as the
owner's own message in the card's chat (``deliver_as_owner_message``, the late-quiz path)
— the pressed label and the form's values (only those recorded as independently entered,
``entered``, can supply the owner's words), as a reply to the card's
row, typed ``card_press`` so it follows its author's thread like a late answer: the head an
earlier late answer or press of that author started, else a fresh one, never another
task's reader. Recovery of an owed press uses its original ``request_id``. If a mailbox write
may have landed, recovery checks that recipient instead of routing the press to another reader.
"""

from __future__ import annotations

import json
import logging
import math
import pathlib
import threading
from typing import Any, Dict, List, Optional, Tuple

from ouroboros.card_store import owner_press_text
from ouroboros.gateway._helpers import run_sync_to_completion

log = logging.getLogger(__name__)

_FIELDS = frozenset({"request_id", "decision_id", "values", "revision", "entered", "recover"})
_MAX_FIELDS = 50
_MAX_VALUE_CHARS = 4000
_MAX_VALUES_BYTES = 64 * 1024
_DELIVERY_LOCK = threading.Lock()
_DELIVERING: set[tuple[pathlib.Path, str, str]] = set()


def card_input_frame(record: Dict[str, Any], label: str, values: Optional[Dict[str, Any]], *, author: str = "",
                     entered: Any = None, known_kind: bool = True) -> str:
    """The host-authored frame its reader reads; the press is the owner's, the words are the host's.
    ``author`` names the task that showed the card when the reader is another task. A button names whose text its
    label is. A form reports its full values and the fields recorded as independently entered (``entered``,
    ``None`` when the press does not say; ``answer_facts``)."""
    from ouroboros.answer_facts import card_label_fact, card_values_fact

    card = f"the card «{record.get('title') or ''}» that task {author} showed" if author else \
        f"your card «{record.get('title') or ''}»"
    text = f"[Card input] The owner pressed «{label}» on {card} (card {record['card_id']})."
    if record.get("form_title"):
        text += f" Form: {record['form_title']}."
    if values is not None:
        return f"{text} {card_values_fact(values, entered)}\nValues:\n" + json.dumps(values, ensure_ascii=False, indent=1)
    if not known_kind:
        return f"{text} The accepted record does not establish the control's kind or the owner's wording."
    return f"{text} {card_label_fact(author)}"


def _stored_press(root: Any, ref: Any) -> Tuple[Optional[Dict[str, str]], Dict[str, Any], Dict[str, Any]]:
    """``(press, card, stored press)`` for typed late-press provenance; empty rows when it cannot be read."""
    from ouroboros.card_store import find_submission, late_press_ref, load_card

    press = late_press_ref(ref)
    if press is None:
        return None, {}, {}
    record = load_card(root, press["card_id"]) or {}
    return press, record, find_submission(record, press["request_id"]) or {}


def card_press_model_text(root: Any, ref: Any, owner_words: str) -> str:
    """What a head reads for a finished author's card: the stored press, or its display text labelled as data."""
    from ouroboros.card_store import resolve_press_snapshot

    press, record, row = _stored_press(root, ref)
    if press is None:
        return owner_words
    snap = resolve_press_snapshot(press.get("submission"), row)
    if snap is None:
        return (f"[Card input] The accepted submission on task {press['task_id']}'s card is unavailable. "
                f"The stored display text does not establish the owner's wording:\n{owner_words}")
    return card_input_frame({**record, "card_id": press["card_id"], "title": snap["title"],
                             "form_title": snap.get("form_title")},
                            snap["label"], snap["values"] if snap.get("form") else None, author=press["task_id"],
                            entered=snap.get("entered"), known_kind=snap.get("form") is not None)


def _checked_values(raw: Any, action: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], str]:
    """``(values, "")`` or ``(None, reason)``: form fields only, JSON scalars, bounded."""
    if raw is None:
        return None, ""
    if action["kind"] != "form":
        return None, "values belong to a form action"
    if not isinstance(raw, dict) or len(raw) > _MAX_FIELDS:
        return None, f"values must be an object of at most {_MAX_FIELDS} fields"
    unknown = sorted(set(raw) - set(action.get("fields") or ()))
    if unknown:
        return None, f"values name fields the form does not have: {', '.join(map(str, unknown))}"
    for key, value in raw.items():
        if isinstance(value, str):
            if len(value) > _MAX_VALUE_CHARS:
                return None, f"value of {key!r} is longer than {_MAX_VALUE_CHARS} characters"
        elif not (value is None or isinstance(value, bool)
                  or (isinstance(value, (int, float)) and math.isfinite(value))):
            return None, f"value of {key!r} must be text, a finite number, a boolean or null"
    if len(json.dumps(raw, ensure_ascii=False).encode("utf-8")) > _MAX_VALUES_BYTES:
        return None, f"values exceed {_MAX_VALUES_BYTES} bytes"
    return dict(raw), ""


def _checked_entered(raw: Any, values: Optional[Dict[str, Any]], action: Dict[str, Any]) -> Tuple[Optional[List[str]], str]:
    """``(entered, "")`` or ``(None, reason)``: the submitted fields recorded as independently entered (#3769).

    The caller validates this only when the member is present. An empty list says no field was recorded as independent, not
    that no editing happened. The accepted revision limits names to its enabled typing fields. The revision's
    current default cannot establish the origin of a draft the client already held."""
    if action["kind"] != "form":
        return None, "entered belongs to a form action"
    if not isinstance(raw, list) or len(raw) > _MAX_FIELDS or not all(isinstance(name, str) for name in raw):
        return None, f"entered must be a list of at most {_MAX_FIELDS} field names"
    submitted = values or {}
    missing = sorted(set(raw) - submitted.keys())
    if missing:
        return None, f"entered names fields with no submitted value: {', '.join(missing)}"
    typed = set(action.get("typed_fields") or ())
    return [name for name in dict.fromkeys(raw)
            if name in typed and isinstance(submitted[name], str) and submitted[name].strip()], ""


def _deliver(drive_root: pathlib.Path, record: Dict[str, Any], submission: Dict[str, Any],
             source: str) -> Tuple[str, str, Optional[Dict[str, Any]]]:
    """Route one press at a time and return the card snapshot from the delivery update, when available."""
    from ouroboros.card_store import find_submission, load_card, mark_delivery, press_wait

    card_id, request_id = record["card_id"], submission["request_id"]
    key = (drive_root.resolve(), card_id, request_id)
    with _DELIVERY_LOCK:
        if key in _DELIVERING:
            return "owed", "card_delivery_in_flight", None
        _DELIVERING.add(key)
    try:
        record = load_card(drive_root, card_id) or {}
        submission = find_submission(record, request_id)
        if submission is None:
            return "owed", "card_delivery_failed", None
        delivery = str(submission.get("delivered") or "owed")
        if delivery != "owed":
            return delivery, press_wait(submission), record
        delivery, reason = (("delivered", "") if submission.get("read_at")  # a retained pre-pin read receipt
                            else _route_press(drive_root, record, submission, source))
        if delivery != "owed" or reason == "mailbox_write_failed":
            # A clean refusal removes the pin so the same request can try again. Other owed outcomes keep it.
            saved = mark_delivery(drive_root, card_id, request_id, delivery, reason if delivery != "owed" else "")
            return delivery, reason, saved or None
        return delivery, reason, None
    finally:
        with _DELIVERY_LOCK:
            _DELIVERING.remove(key)


def _retained_card_mail(root: pathlib.Path, recipient: str, drive: pathlib.Path, msg_id: str,
                        press: Dict[str, Any], delivery: Dict[str, Any]) -> bool:
    """A retired recipient's exact letter can prove placement, never consumption or absence."""
    from ouroboros.card_store import late_press_ref
    from ouroboros.owner_mailbox import KIND_CARD_INPUT
    from ouroboros.question_answers import mail_store_key
    from ouroboros.task_results import load_task_result
    from ouroboros.task_status import SETTLED_STATUSES

    if not (key := mail_store_key(root, recipient, drive)):
        return False
    result = load_task_result(root, recipient, strict=True) or {}
    captured = result.get("owner_mailbox") or {}
    if (result.get("status") not in SETTLED_STATUSES or not isinstance(captured, dict)
            or not isinstance(stores := captured.get("stores"), list) or key not in stores
            or not isinstance(rows := captured.get("rows"), list)):
        return False
    expected = json.dumps(late_press_ref(press), sort_keys=True)
    for raw in rows:
        try:
            row = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if (isinstance(row, dict) and row.get("kind") == KIND_CARD_INPUT and row.get("msg_id") == msg_id
                and row.get("card_delivery") == delivery
                and json.dumps(row.get("card_press"), sort_keys=True) == expected):
            return True
    return False


def _route_press(drive_root: pathlib.Path, record: Dict[str, Any], submission: Dict[str, Any],
                 source: str) -> Tuple[str, str]:
    """``(delivery, reason)`` for one recorded press: ``delivered`` into its author's, else its admitted
    Continue successor's, mailbox (``awaiting_recipient_read`` while that one reads no mail now),
    ``forwarded`` or ``owed``; a press the owner's ingress already accepted converges there."""
    from ouroboros.card_store import (acknowledge_press, mark_delivery, pin_mailbox_delivery, press_snapshot,
                                      publication_address, restore_publication)
    from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID, is_a2a_chat_id
    from ouroboros.gateway.task_decision import _mail_holder, deliver_as_owner_message
    from ouroboros.install_identity import StoreForeign
    from ouroboros.owner_mailbox import (KIND_CARD_INPUT, MailboxWriteUnconfirmed, mail_read_state, mailbox_holds,
                                         write_owner_message)
    from ouroboros.question_answers import admitted_successor, reading_recipient
    from ouroboros.store import StoreError, acquisition_budget
    from supervisor import message_bus, queue as q
    from supervisor.workers import get_direct_chat_agent

    card_id, request_id = str(record["card_id"]), str(submission["request_id"])
    label = str(submission.get("label") or submission["action_id"])
    card = {**record, "title": submission.get("title", record.get("title")), "form_title": submission.get("form_title")}
    # A press goes to the author of the card it was pressed on, also when it is retried after a replace.
    task_id = str(submission.get("task_id", record.get("task_id")) or "")
    press = {"card_id": card_id, "request_id": request_id, "task_id": task_id, "submission": press_snapshot(submission)}
    card_delivery = {"card_id": card_id, "request_id": request_id, "canonical_root": str(drive_root)}
    snapshot = press["submission"]
    publication = submission.get("publication", record)
    chat_id = publication.get("publication_chat_id", publication.get("chat_id"))
    client_id = f"card_input:{card_id}:{request_id}"
    if "mailbox_target" in submission:
        # The previous reader may have finished and its mailbox may already be retired.
        # An absent or unreadable row now cannot authorize another delivery.
        target = submission["mailbox_target"]
        recipient, drive = target["recipient"], pathlib.Path(target["drive"])
        if mail_read_state(drive, recipient, client_id) is True:
            acknowledge_press(drive_root, card_id, request_id, recipient=recipient)
            return "delivered", ""
        if mailbox_holds(drive, recipient, client_id):
            waits = _mail_holder(recipient)[1] == "task_not_reading"
            return "delivered", "awaiting_recipient_read" if waits else ""
        if _mail_holder(recipient)[0] is None and _retained_card_mail(drive_root, recipient, drive, client_id,
                                                                    press, card_delivery):
            return "delivered", ""
        return "owed", "mailbox_write_unconfirmed"
    # A press the owner's ingress already accepted keeps that one effect: its retry converges there.
    accepted = message_bus.accepted_chat_message(drive_root, chat_id, client_id) if type(chat_id) is int else None
    # The author, else its admitted Continue successor: whichever lives holds the press, as for an answer.
    recipient, holder = reading_recipient(drive_root, task_id, _mail_holder) if task_id and not accepted else ("", None)
    attempted = set()
    while holder is not None and recipient not in attempted:
        attempted.add(recipient)
        agent = get_direct_chat_agent(recipient)
        drive = drive_root if agent is not None else q._task_drive_for_task(holder, recipient)
        text = card_input_frame(card, label, snapshot["values"] if snapshot.get("form") else None,
                                author="" if recipient == task_id else task_id, entered=snapshot.get("entered"),
                                known_kind=snapshot.get("form") is not None)
        # Store the target outside the queue/admission lock. Recheck task and drive inside it, before append.
        if not pin_mailbox_delivery(drive_root, card_id, request_id, recipient=recipient, drive=drive):
            return "owed", "card_delivery_failed"
        # Room intake's admission owner: no mailbox write after the recipient's final drain closed.
        with getattr(agent, "_owner_message_admission_lock", None) or q._queue_lock:
            try:
                task, reason = _mail_holder(recipient)
                original_drive = task is not None and (agent is not None or q._task_drive_for_task(task, recipient) == drive)
            except (OSError, StoreError):
                log.warning("Card press recipient could not be rechecked: %s", recipient, exc_info=True)
                return "owed", "mailbox_write_failed"
            if original_drive:
                # Paused, held or queued: the press waits for it like an answer does, and its read settles the wait.
                waits = reason == "task_not_reading"
                try:
                    confirmed = write_owner_message(
                        drive, text, recipient, msg_id=client_id, kind=KIND_CARD_INPUT, card_press=press,
                        card_delivery=card_delivery,
                        require_absent_on_failure=True,
                    )
                except StoreForeign:  # the ownership gate refuses before touching the mailbox
                    return "owed", "mailbox_write_failed"
                except MailboxWriteUnconfirmed as exc:
                    if exc.row_visible is not True:
                        return "owed", "mailbox_write_unconfirmed"
                    # The write receipt was lost; the readable row is separate evidence of placement.
                else:
                    if not confirmed:
                        return "owed", "mailbox_write_failed"
                return "delivered", "awaiting_recipient_read" if waits else ""
        mark_delivery(drive_root, card_id, request_id, "owed")  # no mailbox append began
        if task is not None:  # this reader moved to a different drive before admission
            return "owed", "mailbox_write_failed"
        # It ended before admission: follow its admitted Continue under that one's own lock, as an answer does.
        recipient, holder = reading_recipient(drive_root, admitted_successor(drive_root, recipient), _mail_holder)
    if type(chat_id) is not int or is_a2a_chat_id(chat_id) or chat_id == HIDDEN_CHAT_ID:
        return "owed", "card_chat_unanswerable"
    # The owner's bubble holds their words; replying to the card's row tells the model which card they answered.
    if accepted:
        address = (accepted.get("reply_to") or {}).get("address", "")  # retry the acceptance's original target
    else:
        try:
            with acquisition_budget(0):
                address = publication_address(drive_root, publication, exact=True)
            saved = None
            if not address and publication.get("publication_pending"):
                address, saved = restore_publication(drive_root, record, publication)
        except (StoreError, OSError, ValueError):
            return "owed", "card_publication_unavailable"
        if not address and publication.get("publication_pending"):
            return "owed", "card_publication_unavailable"
        if saved is not None:
            try:
                from ouroboros.gateway.chat_receipts import announce

                announce(drive_root, saved, publication["publication_pending"])
            except Exception:
                log.debug("Recovered card publication receipt was not announced", exc_info=True)
    # No living holder: the typed press follows its author's thread in routing, the way a late answer does.
    metadata = {**({"reply_to": address} if address else {}),
                **({"card_press": press} if task_id else {})}
    forwarded, reason = deliver_as_owner_message(drive_root, chat_id, owner_press_text(submission.get("bubble_label") or label, submission.get("values")),
                                                 client_id, source=source, task_metadata=metadata or None)
    return ("forwarded", "") if forwarded else ("owed", reason or "late_answer_delivery_unknown")


def _refused(message: str, status: int, **extra: Any) -> Tuple[int, Dict[str, Any]]:
    return status, {"error": message, **extra}


def _stale(decision_id: str, card_id: str, current: int) -> Tuple[int, Dict[str, Any]]:
    """The card changed after it was drawn: the press is refused, never moved to today's control."""
    return 409, {"ok": False, "error": "card_stale", "reason_code": "card_stale", "decision_id": decision_id,
                 "card_id": card_id, "revision": current}


async def answer_card_decision(drive_root: pathlib.Path, body: Dict[str, Any], *, source: str = "web") -> Tuple[int, Dict[str, Any]]:
    """Record and deliver one press; ``(status, DecisionResponse)``. The caller checked ``request_id``."""
    import asyncio

    from ouroboros.card_store import (CardStoreError, find_submission, load_card, press_wait,
                                      record_submission)
    from ouroboros.contracts.plugin_api import ExtensionRegistrationError
    from ouroboros.extension_ui_validation import validate_card_components

    if any(key not in _FIELDS for key in body):
        return _refused("a card decision accepts only {request_id, decision_id, revision?, values?, entered?, recover?}", 400,
                        reason_code="unexpected_fields")
    request_id, decision_id = str(body["request_id"]).strip(), str(body["decision_id"]).strip()
    parts = decision_id.split(":", 2)
    if len(parts) != 3 or not parts[1] or not parts[2]:
        return _refused("malformed card decision_id (expected card:{card_id}:{action_id})", 400,
                        reason_code="malformed_decision_id")
    recover = "recover" in body
    if recover and (body["recover"] is not True or "values" in body or "entered" in body):
        return _refused("card recovery needs recover=true and takes no new values or entered fields", 400,
                        reason_code="card_recovery_invalid")
    revision = body.get("revision")
    if (not recover or "revision" in body) and (type(revision) is not int or revision < 1):
        return _refused("a card press names the revision of the card it was drawn from (a positive integer)", 400,
                        reason_code="revision_required")
    _family, card_id, action_id = parts
    record = load_card(drive_root, card_id)
    if record is None:
        return _refused("card not found", 404, reason_code="card_not_found")
    action: Dict[str, Any] = {"label": action_id}
    values: Optional[Dict[str, Any]] = None
    entered: Optional[List[str]] = None
    # Both explicit recovery and a legacy retry we found may only rejoin, including if the row is pruned
    # before record_submission takes the lock. The current card never supplies a replacement body for either.
    recorded_only = recover or find_submission(record, request_id) is not None
    if not recorded_only:
        if int(record.get("revision") or 1) != revision:
            return _stale(decision_id, card_id, int(record.get("revision") or 1))
        try:
            actions = validate_card_components(record.get("components"))["actions"] if record.get("kind") == "components" else {}
        except ExtensionRegistrationError:
            actions = {}
        if action_id not in actions:
            return _refused(f"card {card_id} has no action {action_id!r}", 404, reason_code="action_not_found")
        action = actions[action_id]
        values, problem = _checked_values(body.get("values"), action)
        if problem:
            return _refused(problem, 400, reason_code="values_invalid")
        if "entered" in body:
            entered, problem = _checked_entered(body["entered"], values, action)
            if problem:
                return _refused(problem, 400, reason_code="values_invalid")
        if action["kind"] == "form" and values is None:
            values = {}  # an accepted form with no supplied values is still a form
    try:
        outcome = await asyncio.to_thread(record_submission, drive_root, card_id, request_id=request_id,
                                          action_id=action_id, label=action["label"], values=values,
                                          entered=entered, once=bool(action.get("once")), revision=revision, recover=recorded_only,
                                          form_title=action.get("form_title", ""), bubble_label=action.get("bubble_label", ""))
    except CardStoreError as exc:
        return _refused(str(exc), 404, reason_code=exc.code)
    except (OSError, TimeoutError) as exc:
        return _refused(f"the press could not be recorded: {exc}", 503, reason_code="card_write_failed")
    if "stale" in outcome:
        return _stale(decision_id, card_id, int(outcome["stale"]))
    if "winner" in outcome:
        winner = outcome["winner"]
        wait = press_wait(winner)
        return 409, {"ok": False, "error": "card_action_once", "decision_id": decision_id, "reason_code": "card_action_once",
                     "winner": {"request_id": str(winner.get("request_id") or ""), "at": str(winner.get("at") or ""),
                                "delivery": str(winner.get("delivered") or "owed"), **({"reason_code": wait} if wait else {})}}
    submission, record = outcome["submission"], outcome["record"]
    delivery, reason = str(submission.get("delivered") or "owed"), press_wait(submission)
    state = record
    if delivery == "owed":
        try:
            delivery, reason, state = await run_sync_to_completion(_deliver, drive_root, record, submission, source)
        except Exception:
            log.warning("Card press delivery remains owed for %s", card_id, exc_info=True)
            delivery, reason, state = "owed", "card_delivery_failed", None
        if reason == "awaiting_recipient_read" or (state is None and delivery == "owed" and reason != "card_delivery_in_flight"):
            # A reader may settle the wait after mark_delivery and before this reply. Keep the commit on read failure.
            try:
                state = await asyncio.to_thread(load_card, drive_root, card_id) or state
            except OSError:
                log.warning("Card press state could not be reread for %s", card_id, exc_info=True)
        current = find_submission(state or {}, request_id) or {}
        if current.get("delivered") in {"delivered", "forwarded"}:
            delivery, reason = current["delivered"], press_wait(current)  # a concurrent read may have settled it
        elif delivery == "owed":
            reason = press_wait(current) or reason
    if state:
        try:
            from supervisor.card_delivery import send_card_state
            from supervisor.message_bus import get_bridge

            send_card_state(get_bridge(), state)
        except Exception:
            log.debug("card_state broadcast failed for %s", card_id, exc_info=True)
    record = state or record  # the accepted revision still belongs in the response, not in a stale broadcast
    payload = {"ok": True, "decision_id": decision_id, "request_id": request_id, "duplicate": bool(outcome["duplicate"]),
               "delivery": delivery, "card_id": card_id, "revision": int(record.get("revision") or 1)}
    if outcome["duplicate"]:
        # A retry or recovery rejoins the recorded press, it does not carry a new body (#7020): name the values that
        # press was recorded with, so the surface shows the submission that was actually sent, not a later draft.
        if submission.get("values") is not None:
            payload["values"] = submission["values"]
        if isinstance(submission.get("entered"), list):
            payload["entered"] = submission["entered"]
    if delivery == "owed":
        return 202, {**payload, "reason_code": reason}
    return 200, {**payload, "reason_code": reason} if reason else payload


__all__ = ["answer_card_decision", "card_input_frame", "card_press_model_text", "owner_press_text"]
