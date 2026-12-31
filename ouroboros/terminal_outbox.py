"""Durable terminal-outbox records, shared by delivery and one-time startup migrations.

Transport and chat disclosure belong to supervisor. This owner keeps delivered,
pending and retired payloads under the same registry lock; retirement proves no send.
"""
from __future__ import annotations

import hashlib
import json
import logging
import pathlib
import re
from typing import Any, Dict, List, Optional

from ouroboros.finalization_timing import without_finalization_timing
from ouroboros.utils import update_json_locked, utc_now_iso

log = logging.getLogger(__name__)

_SCHEMA_VERSION = 4
_REGISTRY_CAP = 512
# Owe before enqueue, retire only on confirmed delivery; at capacity keep the
# newest pending rows and retain older ones under their exhausted disposition.
PENDING_CAP = 64

# The three families a task's terminal MESSAGE takes: the model final, the Stop/reap
# salvage receipt (``cancel:<tid>:<request_id>``, CF-04) and a cascade root's digest
# (``cascade:<root>:<request_id>``). Exactly three parts, so a ``:custody_notice`` /
# ``:terminal_incident`` suffix, the Main mirror (``project-completion:``) and every
# other row are never the answer. The Done gate reads debt through THIS family set.
TERMINAL_MESSAGE_ID = re.compile(r"(?:final|cancel|cascade):(?P<task>[^:]+):(?P<episode>[^:]+)")
FIRST_SEND_UNCONFIRMED = "first_send_unconfirmed"


def delivery_id_for(task_id: str, text: str) -> str:
    """Stable terminal identity: ``final:<tid>:<sha256[:16]>``.

    Callers hash task/status framing and core answer, excluding mutable custody
    disclosures. Replay can refresh those notes without owing a second answer."""
    digest = hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()[:16]
    return f"final:{task_id}:{digest}"


class InvalidAnswerSource(ValueError):
    """A ref or its readable bytes disagree with the sender's exact receipt."""


def transfer_resume_notice(root, task, row, report):
    """Pass one accepted frame to the outbox before retiring its drive. Only a fresh debt needs a live put."""
    from ouroboros.store import StoreError, acquisition_budget
    from ouroboros.task_custody import CustodyBusy
    from ouroboros.task_store import patch_document
    from supervisor.terminal_delivery import register_pending_delivery

    frame = row["resume_notice"]
    tid = row["task_id"]
    if task is not None and task.get("_phase_generation") != row["execution_handoff"]:
        return row  # another Resume won, possibly with the very same delivery id
    standing = {"unless_answered": tid}
    with acquisition_budget(0):
        if not register_pending_delivery(root, frame, standing=standing, observed={}):
            raise CustodyBusy(f"Resume notice of {tid} still awaits the outbox")

    def retire(current):
        if any(current.get(k) != row[k] for k in ("execution_handoff", "execution_owner", "resume_notice")):
            return None
        return {k: v for k, v in current.items() if k != "resume_notice"}

    try:
        with acquisition_budget(0):
            updated = patch_document(root, tid, retire)
    except StoreError as exc:
        raise CustodyBusy(f"Resume notice of {tid} awaits acknowledgement") from exc
    if "state" not in standing:
        report["resume_notice"] = frame
    return updated


def stop_withdrawn(root: Any, event: dict) -> bool:
    """The completed task won against this provisional Stop, not against its sent receipt."""
    did, task = str(event.get("delivery_id") or ""), str(event.get("task_id") or "")
    if not task or not did.startswith(f"cancel:{task}:") or did.count(":") != 2:
        return False
    from ouroboros.store import acquisition_budget, published_transactions
    from ouroboros.task_results import load_task_result

    with acquisition_budget(0), published_transactions():  # also used under the outbox lock
        result = load_task_result(root, task, strict=True) or {}
    receipt = result.get("cancel_receipt")
    if receipt is not None and not isinstance(receipt, dict):
        raise ValueError("Malformed Stop receipt")
    return result.get("status") == "completed" and (receipt or {}).get("delivery_id") != did


def _stop_episode_delivery_id(drive_root: Any, task_id: str) -> str:
    """CF-04: retain ``cancel:<tid>:<request_id>`` across settle and delivery.

    Replay may clear pending before publication; the retained task receipt or
    outcome keeps that episode. No recorded Stop keeps the ordinary fallback.
    """
    tid = str(task_id or "")
    try:
        from ouroboros.cancel_intents import active_intent

        rid = str((active_intent(pathlib.Path(drive_root), tid) or {}).get("request_id") or "")
        if rid:
            return f"cancel:{tid}:{rid}"
    except Exception:
        log.debug("stop-episode intent read failed for %s", tid, exc_info=True)
    try:
        data = _read_registry(drive_root)
        prefix = f"cancel:{tid}:"
        owed = [
            (str(row.get("registered_at") or ""), did)
            for did, row in _mapping_rows(data, "pending").items()
            if isinstance(row, dict) and did.startswith(prefix)
        ]
        if owed:
            return max(owed)[1]
    except Exception:
        log.debug("stop-episode owed-row read failed for %s", tid, exc_info=True)
    try:
        from ouroboros.task_results import load_task_result

        stored = load_task_result(pathlib.Path(drive_root), tid, strict=True) or {}
        receipt = stored.get("cancel_receipt")
        did = str(receipt.get("delivery_id") or "") if isinstance(receipt, dict) else ""
        if did.startswith(f"cancel:{tid}:"):
            return did
        origin = stored.get("cancel_origin")
        rid = str(origin.get("request_id") or "") if isinstance(origin, dict) else ""
        if rid:
            return f"cancel:{tid}:{rid}"
    except Exception:
        log.debug("stop-episode retained identity read failed for %s", tid, exc_info=True)
    return ""


def withdraw_stop_episode(drive_root: Any, task_id: str) -> bool:
    """Completion won: the Stop's provisional ``cancel:`` salvage is no longer owed.

    Running custody owes its salvage before the terminal write; when the monotonic
    guard keeps the worker's own completed row instead, that undelivered row (and
    its undelivered receipt block) would hold the Done card and later replay a
    false "was stopped" message. A delivered id is history and stays.
    """
    from ouroboros.task_store import patch_document

    tid = str(task_id or "")
    did = _stop_episode_delivery_id(pathlib.Path(drive_root), tid)
    if not did.startswith(f"cancel:{tid}:"):
        return True

    def _mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        delivered = _delivered_rows(current, strict=True)
        pending = _mapping_rows(current, "pending", strict=True)
        if did not in pending or did in delivered:
            return None
        pending.pop(did)
        return _registry_document(current, delivered, pending)

    def _drop_receipt(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        receipt = row.get("cancel_receipt") if isinstance(row, dict) else None
        if not isinstance(receipt, dict) or receipt.get("delivery_id") != did or "delivered_chat_id" in receipt:
            return None
        return {key: value for key, value in row.items() if key != "cancel_receipt"}

    try:
        update_json_locked(_registry_path(drive_root), _mutate, strict_existing_dict=True)
        patch_document(pathlib.Path(drive_root), tid, _drop_receipt)
        return True
    except Exception:
        log.warning("stop-episode withdrawal failed for %s", did, exc_info=True)
        return False


def model_answer_receipt_identity(receipt: dict) -> tuple[str, str, str, int] | None:
    """Only the native model-final sender, with both of its room observations, can bind a delivery."""
    tid, did, digest = (receipt.get(key) for key in ("task_id", "delivery_id", "text_sha256"))
    attempt, room = receipt.get("task_attempt"), receipt.get("chat_id")
    if (receipt.get("basis") == "send_handler_returned" and receipt.get("terminal_origin") == "model_final"
            and isinstance(tid, str) and tid and isinstance(digest, str) and len(digest) == 64
            and did == f"final:{tid}:{digest[:16]}" and type(attempt) is int and attempt >= 0
            and type(room) is type(receipt.get("resolved_chat_id")) is int and room == receipt["resolved_chat_id"] >= 0):
        return tid, did, digest, attempt
    return None


def exact_sender_fields(record: dict, attempt: Any) -> dict:
    """An exact native sender's receipt fields beside its bytes, for the frame's producing ``attempt``: the model
    final's attempt and origin (``model_answer_receipt_identity``), and, for that attempt, its decided end
    (``task_finalization.ended_by_event``) beside a model final or a stamped host notice or salvage, which recovery
    keeps while the source is unreadable and which the readable bytes must repeat (``read_emitted_answer``). A host
    receipt never gains the attempt that would bind model bytes."""
    from ouroboros.task_finalization import HOST_AUTHORED_TERMINAL_ORIGINS

    ended, origin = record.get("ended_by"), record["terminal_origin"]
    end = ({"ended_by": dict(ended)} if isinstance(ended, dict) and type(attempt) is int and attempt >= 0
           and type(ended.get("task_attempt")) is int and ended["task_attempt"] == attempt else {})
    if "task_attempt" in record:
        return {"task_attempt": attempt, "terminal_origin": origin, **end}
    return {"terminal_origin": origin, **end} if end and origin in HOST_AUTHORED_TERMINAL_ORIGINS else {}


def emitted_answer_record(delivery_id: str, task_id: str, text: str, emitted: dict) -> tuple[dict, dict]:
    """One returned terminal send's retained source (``read_emitted_answer`` confirms it) and its sender's receipt
    fields (``exact_sender_fields``): exact text, actual room, the sender's room choice, its producing attempt and
    that attempt's validated decided end alone."""
    record = {"delivery_id": delivery_id, "task_id": task_id, "chat_id": int(emitted["chat_id"]),
              "text": text, "sent_at": emitted.get("sent_at") or utc_now_iso(), "basis": "send_handler_returned",
              **{key: str(emitted.get(key) or "") for key in ("format", "role", "system_type", "terminal_origin")}}
    # A Presence root's final keeps its conversation's own delivery (``registered_answer``).
    record.update({key: dict(emitted[key]) for key in ("routing", "presence_delivery")
                   if isinstance(emitted.get(key), dict)})
    if isinstance(emitted.get("terminal_record"), str):
        record["terminal_record"] = emitted["terminal_record"]
    if type(resolved := emitted.get("resolved_chat_id")) is type(emitted["chat_id"]) is int:
        record["resolved_chat_id"] = resolved
    attempt = emitted.get("task_attempt")
    if (type(attempt) is int and attempt >= 0
            and not emitted.get("is_progress") and not record["system_type"] and record["role"] != "system"):
        record["task_attempt"] = attempt
    sender = exact_sender_fields({**record, "ended_by": emitted.get("ended_by")},
                                 None if emitted.get("is_progress") else attempt)
    if "ended_by" in sender:
        record["ended_by"] = sender["ended_by"]
    return record, sender


def read_emitted_answer(root: Any, task_id: str, receipt: dict) -> dict:
    """The addressed source confirms the receipt. A read failure propagates separately from a mismatch."""
    from ouroboros.artifacts import read_actor_source_bytes

    ref = receipt.get("source_ref")
    sent_at = receipt.get("sent_at")
    if (not isinstance(ref, dict) or ref.get("task_id") not in (None, task_id)
            or not isinstance(sent_at, str) or not sent_at):
        raise InvalidAnswerSource("terminal answer source lacks its owner or send time")
    try:
        raw = read_actor_source_bytes(root, task_id, ref)
    except ValueError as exc:
        raise InvalidAnswerSource("terminal answer source failed integrity verification") from exc
    except Exception as exc:
        raise OSError("terminal answer source is not readable") from exc
    try:
        record = json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise InvalidAnswerSource("terminal answer source is not a UTF-8 JSON record") from exc
    keys = ("task_id", "delivery_id", "chat_id", "sent_at", "basis", "resolved_chat_id", "task_attempt")
    if not isinstance(record, dict) or any(
            type(record.get(key)) is not type(receipt.get(key)) or record.get(key) != receipt.get(key)
            for key in keys):
        raise InvalidAnswerSource("terminal answer source does not name this receipt")
    text = record.get("text")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest() if isinstance(text, str) else ""
    if (record.get("task_id") != task_id or record.get("basis") != "send_handler_returned"
            or not digest or receipt.get("text_sha256") != digest or receipt.get("text_chars") != len(text)
            or ("terminal_origin" in receipt and receipt["terminal_origin"] != record.get("terminal_origin"))
            or (record.get("terminal_origin") == "model_final" and record.get("terminal_record", text) != text)
            or ("ended_by" in receipt and receipt["ended_by"] != record.get("ended_by"))):
        raise InvalidAnswerSource("terminal answer source describes different words or provenance")
    return record


def registered_answer(root: Any, task_id: str, *, attempt: int | None = None, registry: Any = None) -> dict:
    """Outbox custody, never result prose. Unknown evidence still refuses a second generation. ``registry`` is the
    caller's one shared read; where it proves no answer, an owed ID without a readable row is a reading gap."""
    from ouroboros.project_completion_facts import recorded_attempt
    from ouroboros.task_finalization import HOST_AUTHORED_TERMINAL_ORIGINS
    from supervisor.terminal_delivery import terminal_answer_receipts

    def decided(source):
        # The registered decided end (``task_finalization.ended_by_event``) counts only for this exact attempt.
        ended = source.get("ended_by")
        ended = ended.get("cause") if isinstance(ended, dict) and attempt is not None and ended.get(
            "task_attempt") == attempt and type(ended.get("task_attempt")) is int else None
        return {"ended_by": ended} if isinstance(ended, str) and ended else {}

    def carried(source, basis):
        delivery = source.get("presence_delivery")
        return {"basis": basis, "delivery_id": str(source.get("delivery_id") or ""),
                "text": str(source.get("terminal_record") or source.get("text") or ""),
                "terminal_origin": str(source.get("terminal_origin") or ""),
                **({"presence_delivery": dict(delivery)} if isinstance(delivery, dict) else {}),
                **decided(source),
                **({"preserved_path": str(source["preserved_path"])} if source.get("preserved_path") else {})}

    def witness(did, basis="delivered"):
        return {"basis": basis, "text": "", "delivery_id": did, "terminal_origin": ""}

    receipts = terminal_answer_receipts(root, task_id, **({"registry": registry} if registry is not None else {}))
    if receipts.get("registry") == "unreadable":
        return witness("", "unreadable")
    unverified = [str(did) for did in receipts.get("unverified_delivery_ids", ())]
    unverified_outbox = {}
    for basis in ("owed", "exhausted"):
        for event in sorted(receipts[basis], key=lambda item: str(item.get("registered_at") or ""), reverse=True):
            if event.get("terminal_origin") == "model_final":
                meta = event.get("progress_meta")
                producer = recorded_attempt(event)
                if producer is None and isinstance(meta, dict):
                    producer = recorded_attempt(meta)
                text = event.get("text")
                if ((attempt is not None and producer != attempt) or not isinstance(text, str)
                        or event.get("task_id") != task_id or event["delivery_id"] != delivery_id_for(task_id, text)
                        or event.get("terminal_record", text) != text):
                    # Even when the bytes cannot be attributed to this attempt, the host
                    # must not rerun the prompt or turn this unsent row into a send witness.
                    if not unverified_outbox:
                        unverified_outbox = witness(event["delivery_id"], basis)
                    continue
            return carried(event, basis)
    for receipt in sorted(receipts["delivered"], key=lambda item: str(item.get("sent_at") or ""), reverse=True):
        did = receipt["delivery_id"]
        unverified.append(did)
        identity = model_answer_receipt_identity(receipt)
        if "task_attempt" in receipt and attempt is not None and receipt["task_attempt"] != attempt:
            continue  # don't even open another attempt's words
        try:
            record = read_emitted_answer(root, task_id, receipt)
        except InvalidAnswerSource:
            continue
        except OSError:
            if identity and identity[0] == task_id:
                # Keep this exact receipt selected, with the end its sender recorded beside it. The addressed outbox
                # binding, not a new send, will retry the source.
                return {**witness(did), **decided(receipt),
                        "source_pending": {"ref": receipt["source_ref"], "text_sha256": identity[2]}}
            if (receipt.get("basis") == "send_handler_returned" and receipt.get("task_id") == task_id
                    and receipt.get("terminal_origin") in HOST_AUTHORED_TERMINAL_ORIGINS
                    and re.fullmatch(rf"final:{re.escape(task_id)}:[0-9a-f]{{16}}", did) and (end := decided(receipt))):
                return {**witness(did), **end}  # a host notice's or salvage's decided end alone: no words, no retry
            continue
        if record.get("terminal_origin") == "model_final" and not identity:
            continue  # legacy or malformed sender evidence proves no selected model answer
        return carried(record, "delivered")
    if registry is not None and set(receipts["owed_delivery_ids"]).difference(
            row["delivery_id"] for row in receipts["owed"]):
        return witness("", "unreadable")  # no answer above, and a debt nobody can read
    return unverified_outbox or (witness(unverified[-1]) if unverified else {})


def recovered_answer_identity(row: dict, recovery: dict) -> tuple[str, str, str, int] | None:
    """The exact recovered model answer that a sender receipt can prove; a send given up on can still return."""
    from ouroboros.project_completion_facts import recorded_attempt

    text, tid = row.get("result"), row.get("task_id")
    if (row.get("status") != "failed" or row.get("reason_code") != "finalization_incomplete"
            or recovery.get("answer") not in ("owed", "exhausted", "delivered") or not tid):
        return None
    did, attempt = recovery.get("delivery_id"), recovery.get("attempt")
    if type(attempt) is not int or recorded_attempt(row) != attempt:
        return None
    pending = row.get("_recovered_answer_source")
    if (isinstance(pending, dict) and isinstance(pending.get("ref"), dict) and isinstance(pending.get("text_sha256"), str)
            and not row.get("terminal_origin") and text == row.get("terminal_host_notice")):
        # No unverified words on the row: recovery already selected this receipt and its own source.
        return tid, did, pending["text_sha256"], attempt
    if (row.get("terminal_origin") != "model_final" or not isinstance(text, str) or not text
            or did != delivery_id_for(tid, text)):
        return None
    return tid, did, hashlib.sha256(text.encode("utf-8")).hexdigest(), attempt


def attachment_answer_record(event: dict) -> dict:
    """The public file receipt bound to the selected answer, for recovery without an outbox row."""
    return {"delivery_id": event["delivery_id"], "task_attempt": event.get("task_attempt"),
            "attachment_access": event["progress_meta"]["attachment_access"]}


def stored_answer_attachment_meta(row: dict, task_id: str) -> dict:
    """Project only the current authored answer's exact receipt; retained results can outlive their attempt."""
    from ouroboros.attachment_access_rows import stored
    from ouroboros.terminal_time import source_task_attempt
    from supervisor.terminal_delivery import delivery_id_for

    receipt = row.get("answer_attachment_receipt")
    if (row.get("terminal_origin") == "model_final" and isinstance(receipt, dict)
            and receipt.get("task_attempt") == source_task_attempt(row, recovered=True)
            and isinstance(text := row.get("result"), str) and receipt.get("delivery_id") == delivery_id_for(task_id, text)
            and (access := stored(receipt.get("attachment_access")))):
        return {"attachment_access": access}
    return {}


def mirrored_attachment_meta(row: dict, emitted_row: dict | None) -> dict:
    """The emitted row owns its receipt; absent, the selected result can name the same answer's receipt."""
    from ouroboros.attachment_access_rows import stored

    if emitted_row is None:
        return stored_answer_attachment_meta(row, row["task_id"])
    access = stored(emitted_row.get("attachment_access"))
    return {"attachment_access": access} if access else {}


def delivered_answer_row(root, task_id: str, answer_id: str, *, kept_copy: bool) -> dict | None:
    """One uniquely saved final by delivery id, never a custody companion or a row across an import gap."""
    from ouroboros import dialogue_store as ds

    key = f"final:{task_id}:" if kept_copy else answer_id
    with ds.transaction(root, write=False) as conn:
        found = conn.execute("SELECT seq, json_extract(body, '$.delivery_id') FROM dialogue INDEXED BY dialogue_task WHERE "
                             "stream='chat' AND task_id=? AND substr(json_extract(body, '$.delivery_id'), 1, ?)=? "
                             "AND instr(substr(json_extract(body, '$.delivery_id'), ?), ':')=0 LIMIT 2",
                             (task_id, len(key), key, len(key) + 1)).fetchall()
        # Pending imports can still contain another copy; evaluate in the same snapshot as the lookup.
        missing = "" if len(found) > 1 else ds._unimported(conn, root, "chat", 0, ds._bound(None))
    ds._raise_unimported(missing)
    seq = found[0][0] if len(found) == 1 and found[0][1] == answer_id else None
    return None if seq is None else ds.rows_at(root, "chat", [seq])[seq].row


def matches_recovered_receipt(item: dict, identity: tuple[str, str, str, int], row: dict) -> bool:
    pending = row.get("_recovered_answer_source")
    return (model_answer_receipt_identity(item) == identity
            and (pending is None or pending.get("ref") == item.get("source_ref")))


def recovered_final_already_sent(row: dict, event: dict) -> bool:
    """Use the saved current-attempt receipt even after outbox eviction; neither another room nor an unknown is proof."""
    from ouroboros.project_completion_facts import projected_delivery

    sent = projected_delivery(row)
    return (isinstance(sent, dict) and sent.get("state") == "delivered"
            and type(sent.get("chat_id")) is int and sent["chat_id"] > 0
            and sent["chat_id"] == event.get("chat_id") and sent.get("delivery_id") == event["delivery_id"])


def reconcile_recovered_answer_bindings(root: Any, bindings: dict[str, dict], *, may_send=None) -> None:
    """Apply already-sent evidence without needing publication readiness or re-entering the sender: a recovered
    answer's binding, or the sending an author's finish's card states (``finish_receipt_owed``, #3418). A receipt is
    retired once applied or checked inapplicable; a reading that failed now keeps it for the next pass."""
    from ouroboros.install_identity import require_task_roots
    from ouroboros.task_results import load_task_result
    from ouroboros.terminal_projection import (
        _settled, _unbound_identity, bind_recovered_answer_delivery, finish_receipt_owed,
    )

    applied = {}
    for did, receipt in bindings.items():
        if not isinstance(receipt, dict) or not (tid := receipt.get("task_id")):
            continue  # malformed debt is not proof or authority to remove it
        try:
            if isinstance(child := receipt.get("child_completion"), dict):
                from supervisor.events_task_done import complete_saved_child_ending
                from supervisor.progress_delivery import follow_saved_ending

                follow_saved_ending(root, did, receipt, closed=True)  # the ancestors it names wait until it publishes
                disposition = {} if receipt.get("task_attempt") == child.get("task_attempt") else {"state": "unknown"}
                if complete_saved_child_ending(root, tid, child, disposition, may_send=may_send):
                    applied[did] = receipt
                continue  # this receipt binds a child's projection, not a recovered root answer
            current = load_task_result(root, tid, strict=True) or {}
            if not _settled(current):
                continue  # normal finalization or adoption may still write the terminal result
            require_task_roots(current)
            fact = {**receipt, "delivery_id": did}
            current = bind_recovered_answer_delivery(root, current, receipts={"delivered": [fact]})
            identity = _unbound_identity(current)
            if identity is not None and matches_recovered_receipt(fact, identity, current):
                continue
            if identity is None and finish_receipt_owed(root, tid, current, fact):
                continue  # its card's marker still reads it from the registry
            applied[did] = receipt
        except InvalidAnswerSource:
            applied[did] = receipt  # checked and different, not merely unavailable at this tick
        except Exception:
            log.debug("Recovered answer binding still owed for %s", did, exc_info=True)
    if applied:
        try:
            retire_answer_bindings(root, applied)
        except Exception:
            log.debug("Recovered answer binding retirement deferred", exc_info=True)


def exhausted_answer_disposition(root: Any, did: str, row: Dict[str, Any], registry: Any = None) -> Dict[str, Any]:
    """A child's retained give-up as the root's ``exhausted_delivery`` states it. A pointer is weighed against the
    task's other retained answers (``registry``: an outbox already read) and names at most that one copy file."""
    from ouroboros.project_completion_facts import exhausted_delivery
    from supervisor.terminal_delivery import terminal_answer_receipts

    tid = str(row.get("task_id") or "")
    receipt, others = {**row, "delivery_id": did}, []
    if row.get("preserved_path"):
        receipts = terminal_answer_receipts(root, tid, registry=None if registry is None else lambda: registry)
        others = [item for item in receipts["exhausted"] if item["delivery_id"] != did]
    return exhausted_delivery(root, tid, receipt, [receipt, *others], row.get("chat_id"))


def reconcile_retired_child_endings(root: Any, closed, *, may_send=None) -> None:
    """An exhausted/superseded F from a Restart still owns its exact child's summary."""
    from ouroboros.store import bounded_wait
    from supervisor.events_task_done import complete_saved_child_ending
    from supervisor.progress_delivery import follow_saved_ending

    applied = {}
    for state, did, row in closed:
        child = row["child_completion"]
        try:
            follow_saved_ending(root, did, row, closed=True)  # the ancestors it names wait until it publishes
            disposition = {"state": "unknown"}
            if state == "exhausted" and row.get("task_attempt") == child.get("task_attempt"):
                disposition = exhausted_answer_disposition(root, did, row)
            if complete_saved_child_ending(root, row["task_id"], child, disposition, may_send=may_send):
                applied[state, did] = row
        except Exception:
            log.debug("Child summary for closed delivery %s remains owed", did, exc_info=True)
    if not applied:
        return

    def retire(current):
        kept = {state: _mapping_rows(current, state, strict=True) for state, _ in applied}
        changed = False
        for (state, did), row in applied.items():
            if kept[state].get(did) == row:
                kept[state][did] = {key: value for key, value in row.items() if key != "child_completion"}
                changed = True
        if changed:
            return _registry_document(current, _delivered_rows(current, strict=True),
                                      _mapping_rows(current, "pending", strict=True), **kept)
        return None

    try:
        update_json_locked(_registry_path(root), retire, strict_existing_dict=True, timeout_sec=bounded_wait(4.0))
    except Exception:
        log.debug("Closed child projection receipt retirement deferred", exc_info=True)


def child_binding(base: dict, child: dict, frame: Any) -> dict:
    """F's answer binding beside its child-ending locator. A sender's receipt that names no attempt (a host one,
    ``exact_sender_fields``) lends the locator its ``frame``'s attempt as ``final_attempt``: after Restart
    ``follow_saved_ending`` orders the named ancestors by it as by a model receipt's own, while the card's delivery
    proof still reads the receipt alone (``child_delivery_disposition``). A binding without a receipt gains none."""
    attempt = frame.get("task_attempt") if isinstance(frame, dict) else None
    if (base.get("basis") == "send_handler_returned" and "task_attempt" not in base
            and type(attempt) is int and attempt >= 0):
        child = {**child, "final_attempt": attempt}
    return {**base, "child_completion": child}


def keep_closed_child_ending(root: Any, did: str, task_id: str, child: dict, *, frame: dict | None = None) -> None:
    """Ordinary exit after F's own send closed, before its exact child's ending published: the locator stays
    beside the closed F as a Restart-lent one does (``register_delivery``), on its answer binding (built from its
    receipt and the held ``frame``, ``child_binding``) or its exhausted or superseded row. A pending F, a kept
    locator or a malformed entry stays as it is."""
    from ouroboros.store import bounded_wait

    def keep(current: dict) -> dict | None:
        delivered, pending = _delivered_rows(current, strict=True), _mapping_rows(current, "pending", strict=True)
        bindings = _mapping_rows(current, "answer_bindings", strict=True)
        if did in pending:
            return None  # the handoff transfers a pending F's own locator
        if did in delivered or did in bindings:
            binding = bindings[did] if did in bindings else _mapping_rows(current, "receipts", strict=True).get(did)
            if did in bindings and (not isinstance(binding, dict) or "child_completion" in binding):
                return None
            base = binding if isinstance(binding, dict) else {"task_id": task_id}
            bindings[did] = child_binding(base, child, frame)
            return _registry_document(current, delivered, pending, answer_bindings=bindings)
        for state in ("exhausted", "superseded"):
            rows = _mapping_rows(current, state, strict=True)
            row = rows.get(did)
            if isinstance(row, dict) and not row.get("terminal_projection_token") and "child_completion" not in row:
                rows[did] = {**row, "child_completion": child}
                return _registry_document(current, delivered, pending, **{state: rows})
        return None

    try:
        update_json_locked(_registry_path(root), keep, strict_existing_dict=True, timeout_sec=bounded_wait(4.0))
    except Exception:  # the volatile ending still tries to publish before exit
        log.debug("Child ending locator beside closed delivery %s not saved", did, exc_info=True)


def _registry_path(drive_root: Any) -> pathlib.Path:
    root = pathlib.Path(drive_root) / "state"
    root.mkdir(parents=True, exist_ok=True)
    return root / "terminal_deliveries.json"


def _mapping_rows(current: Dict[str, Any], key: str, *, strict: bool = False) -> Dict[str, Any]:
    """Missing/None mappings mean empty; strict mutations preserve malformed forensic bytes."""
    value = current.get(key)
    if isinstance(value, dict):
        return dict(value)
    if strict and value is not None:
        raise ValueError(f"terminal-delivery registry '{key}' is malformed (not an object)")
    return {}


def _registry_document(current: Dict[str, Any], rows: List[str], pending: Dict[str, Any],
                       *, received: tuple[str, dict] | None = None,
                       **maps: Dict[str, Any]) -> Dict[str, Any]:
    """Keep the receipts, exhausted (replay/capacity limit) and superseded payloads not passed in ``maps``
    untouched. Answer bindings are active obligations, not bounded receipt history."""
    document = {"schema_version": _SCHEMA_VERSION, "delivered": rows[-_REGISTRY_CAP:], "pending": pending}
    for key in ("receipts", "exhausted", "superseded"):
        value = maps[key] if key in maps else _mapping_rows(current, key, strict=True)
        if value:
            document[key] = dict(list(value.items())[-_REGISTRY_CAP:])
    bindings = maps["answer_bindings"] if "answer_bindings" in maps else _mapping_rows(
        current, "answer_bindings", strict=True)
    if received is not None and received[1].get("terminal_origin") == "model_final":
        bindings.setdefault(*received)
    if bindings:
        document["answer_bindings"] = bindings
    return document


def retire_answer_bindings(root: Any, applied: dict[str, dict]) -> None:
    """Remove only addressed obligations whose exact evidence was applied or found inapplicable."""
    from ouroboros.store import bounded_wait

    def mutate(current: dict) -> dict | None:
        bindings = _mapping_rows(current, "answer_bindings", strict=True)
        remaining = {did: receipt for did, receipt in bindings.items() if applied.get(did) != receipt}
        if remaining == bindings:
            return None
        return _registry_document(current, _delivered_rows(current, strict=True),
                                  _mapping_rows(current, "pending", strict=True), answer_bindings=remaining)

    update_json_locked(_registry_path(root), mutate, strict_existing_dict=True, timeout_sec=bounded_wait(4.0))


def _read_registry(drive_root: Any) -> Dict[str, Any]:
    from ouroboros.utils import read_json_strict

    return read_json_strict(pathlib.Path(drive_root) / "state" / "terminal_deliveries.json") or {}


def answered_registry(drive_root: Any) -> Dict[str, Any]:
    """``_read_registry`` for whoever can ask again: any failure but a damaged file is no answer yet, also a "no such
    file" of a link whose volume is away (a list never written reads as empty)."""
    from ouroboros.utils import JsonDamaged

    try:
        return _read_registry(drive_root)
    except JsonDamaged:
        raise
    except Exception as exc:
        raise OSError("the terminal delivery registry cannot answer now") from exc


def _delivered_rows(current: Dict[str, Any], *, strict: bool = False) -> List[str]:
    """Read delivered ids; strict reads reject malformed containers or entries.

    Mutators refuse corruption without overwriting the file. Fail-soft readers
    keep only a valid list; corruption disclosure belongs to their caller."""
    delivered = current.get("delivered")
    if isinstance(delivered, list):
        if strict and any(not isinstance(item, str) for item in delivered):
            raise ValueError("terminal-delivery registry 'delivered' holds non-string entries")
        return [str(item) for item in delivered]
    if strict and delivered is not None:
        raise ValueError("terminal-delivery registry 'delivered' is malformed (not a list)")
    return []


def answer_stands(drive_root: Any, delivery_id: str, standing: Optional[Dict[str, Any]]) -> bool:
    """Whether these words would meet an answer already standing, so that they are never shown. With ``standing`` (a
    work Reply's one answer, registered once): history records it or cannot rule it out, or the outbox keeps the id in
    any disposition. Without it (any other answer under this id): the id is delivered, so the supervisor suppresses
    this copy; a pending or exhausted one may still send it. An unlocked read for a caller that skips work on words
    never shown (#4927's diagram repair), as strict as registration's own and in its order
    (``supervisor.terminal_delivery.register_pending_delivery``): a delivered id is read first, then every map and the
    owed row the registration reads; whatever it would refuse raises, never reading as no answer, and the locked
    registration still decides."""
    current = _read_registry(drive_root)
    if delivery_id in _delivered_rows(current, strict=True):
        return True
    pending = _mapping_rows(current, "pending", strict=True)
    exhausted, superseded = (_mapping_rows(current, key, strict=True) for key in ("exhausted", "superseded"))  # both
    kept = delivery_id in exhausted or delivery_id in superseded
    if standing is not None and (kept or isinstance(pending.get(delivery_id), dict)
                                 or standing.get("recorded", False) is not False):
        return True
    if not kept and delivery_id in pending and not isinstance(pending[delivery_id], dict):
        raise ValueError(f"terminal-delivery registry pending row for {delivery_id} is malformed")
    if not kept and delivery_id not in pending:  # a new owed row's document keeps these maps as they are
        for key in ("receipts", "answer_bindings"):
            _mapping_rows(current, key, strict=True)
    return False


def _dispatch_attempts(row: Dict[str, Any]) -> Optional[int]:
    """Prospective budget only: absence records no new entries; invalid is unknown."""
    value = row.get("dispatch_attempts", 0)
    return value if type(value) is int and value >= 0 else None


def _exhausted_row(row: Dict[str, Any], *, reason: str) -> Dict[str, Any]:
    """The registry's exhausted disposition of one owed row: its payload plus how it ended."""
    return {**row, "exhausted_at": utc_now_iso(), "reason": reason,
            "attempts": _dispatch_attempts(row) if "dispatch_attempts" in row else None,
            "attempts_basis": "recorded_replay_dispatch_entries", "preserved_path": ""}


def owe_bundled_rows(event: dict, delivered, pending, exhausted, superseded) -> None:
    """Transfer independent card rows under their own ids in the parent's locked disposition."""
    from supervisor.events_chat_delivery import bundled_rows

    for row in bundled_rows(event)[1]:
        did = row.get("delivery_id")
        if did and did not in delivered and not any(did in marks for marks in (pending, exhausted, superseded)):
            pending[did] = owed_row(row)


def retain_unconfirmed_first(root: Any, event: dict) -> tuple[bool, dict | None, list[dict]]:
    """Close the spent first send and owe its independent rows in the same registry write."""
    from ouroboros.store import bounded_wait

    did, token = event["delivery_id"], event.get("terminal_projection_token")
    mark, evicted = None, []

    def mutate(current):
        nonlocal mark
        mark = None
        evicted.clear()
        delivered = _delivered_rows(current, strict=True)
        pending, exhausted, superseded = (_mapping_rows(current, key, strict=True)
                                         for key in ("pending", "exhausted", "superseded"))
        if any(did in rows and not isinstance(rows[did], dict) for rows in (pending, exhausted, superseded)):
            raise ValueError("Malformed terminal delivery")
        row = pending.get(did, exhausted.get(did, superseded.get(did)))
        if row is not None and (row.get("terminal_projection_token") != token or row.get("emitted")
                                or row.get("reason") == FIRST_SEND_UNCONFIRMED):
            return None  # a different publication, positive send evidence, or the same recorded disposition
        if not token and (did in delivered or did in superseded):
            return None
        payload = pending.pop(did, row or owed_row(event))
        if coverage := answer_coverage_update(event, payload):
            payload = {**payload, **coverage}
        mark = exhausted[did] = _exhausted_row(payload, reason=FIRST_SEND_UNCONFIRMED)
        owe_bundled_rows({**payload, **event}, delivered, pending, exhausted, superseded)
        evicted.extend(evict_over_cap(pending, exhausted))
        return _registry_document(current, delivered, pending, exhausted=exhausted)

    try:
        update_json_locked(_registry_path(root), mutate, strict_existing_dict=True, timeout_sec=bounded_wait(4.0))
    except Exception:
        log.warning("Unconfirmed first delivery %s could not be recorded", did, exc_info=True)
        return False, None, []
    return True, {**mark, "delivery_id": did} if mark is not None else None, evicted


def answer_coverage_update(event: dict, existing: dict) -> dict:
    """One producer's later stamp can supplement its registered words, not a different delivery's words."""
    incoming = event.get("progress_meta")
    if (not isinstance(incoming, dict) or "answers_owner_rows" not in incoming
            or not event.get("task_id") or event.get("is_progress") or event.get("role") == "system"
            or any(event.get(key) != existing.get(key) for key in ("task_id", "chat_id", "text"))):
        return {}
    meta = existing.get("progress_meta") or {}
    if not isinstance(meta, dict) or "answers_owner_rows" in meta:
        return {}
    stamp = incoming["answers_owner_rows"]
    return {"progress_meta": {**meta, "answers_owner_rows": stamp}} if stamp is None or isinstance(stamp, list) else {}


def owed_row(event: Dict[str, Any]) -> Dict[str, Any]:
    """A newly owed row: the event's exact bytes, when it was owed and (Main aside) a fresh dispatch allowance."""
    row = {**without_finalization_timing(event), "registered_at": utc_now_iso()}
    if not event.get("terminal_projection_token"):
        row["dispatch_attempts"] = 0
    row.pop("type", None)
    return row


def stop_as_owed(root: Any, event: Dict[str, Any]) -> Dict[str, Any] | None:
    """A Stop receipt built again under its id is sent as first owed: that row's time, room, words, notice and
    Wrap up row. Its replay then repeats the send it follows and finds that send's chat row, never stores a second one.
    With nothing owed return the build. None means unknown: keep saved details, but never delay a live send."""
    if event.get("system_type") != "cancel_receipt":
        return event
    from ouroboros.owner_stop_receipt import EVENT_FIELD

    try:
        registry = _read_registry(root)
        did = event.get("delivery_id")
        owed = (_mapping_rows(registry, "pending", strict=True).get(did)
                or _mapping_rows(registry, "exhausted", strict=True).get(did))
    except (OSError, ValueError):
        return None
    if not isinstance(owed, dict):
        return event
    sent = ("ts", "chat_id", "text", "progress_meta", EVENT_FIELD)  # what the sender reads of a Stop's own build
    projected = {**event, **{key: owed[key] for key in sent if key in owed}}
    if "progress_meta" not in owed and projected.get("text") != event.get("text"):
        projected.pop("progress_meta", None)  # a rebuild can name only the same English, never different owed words
    return projected


def evict_over_cap(pending: Dict[str, Any], exhausted: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Move the oldest owed rows beyond the cap to the Done card's exhausted record.

    The payload stays with the debt. After the write the caller preserves a copy
    and discloses the typed transition for each returned row.
    """
    evicted: List[Dict[str, Any]] = []
    for stale in list(pending)[: max(0, len(pending) - PENDING_CAP)]:
        row = pending.pop(stale, None)
        if isinstance(row, dict):
            exhausted[str(stale)] = _exhausted_row(row, reason="outbox_capacity")
            evicted.append({**exhausted[str(stale)], "delivery_id": str(stale)})
    return evicted


def retire_producer(root: Any, *, delivery_prefix: str, system_type: str) -> int:
    """Retire a removed producer's unsent rows once at boot. Preserve payloads, sent facts and real receipts.
    Errors propagate so the migration cannot stamp a transition that did not commit."""
    path = pathlib.Path(root) / "state" / "terminal_deliveries.json"
    if not path.is_file():
        return 0
    retired = []

    def mutate(current):
        retired.clear()
        delivered = _delivered_rows(current, strict=True)
        pending = _mapping_rows(current, "pending", strict=True)
        exhausted = _mapping_rows(current, "exhausted", strict=True)
        for did, row in list(pending.items()):
            if (isinstance(row, dict) and did not in delivered and not row.get("emitted")
                    and (did.startswith(delivery_prefix) or row.get("system_type") == system_type)):
                exhausted[did] = _exhausted_row(pending.pop(did), reason="producer_retired")
                retired.append(did)
        return _registry_document(current, delivered, pending, exhausted=exhausted) if retired else None

    update_json_locked(path, mutate, strict_existing_dict=True)
    return len(retired)
