"""Durable terminal-outbox records, shared by delivery and one-time startup migrations.

Transport and chat disclosure belong to supervisor. This owner keeps delivered,
pending and retired payloads under the same registry lock; retirement proves no send.
"""
from __future__ import annotations

import hashlib
import json
import logging
import pathlib
from typing import Any, Dict, List, Optional

from ouroboros.finalization_timing import without_finalization_timing
from ouroboros.utils import update_json_locked, utc_now_iso

log = logging.getLogger(__name__)

_SCHEMA_VERSION = 4
_REGISTRY_CAP = 512
# Owe before enqueue, retire only on confirmed delivery; at capacity keep the
# newest pending rows and retain older ones under their exhausted disposition.
PENDING_CAP = 64


class InvalidAnswerSource(ValueError):
    """A ref or its readable bytes disagree with the sender's exact receipt."""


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
            or (record.get("terminal_origin") == "model_final" and record.get("terminal_record", text) != text)):
        raise InvalidAnswerSource("terminal answer source describes different words or provenance")
    return record


def registered_answer(root: Any, task_id: str, *, attempt: int | None = None) -> dict:
    """Outbox custody, never result prose. Unknown evidence still refuses a second generation."""
    from ouroboros.project_completion_facts import recorded_attempt
    from supervisor.terminal_delivery import delivery_id_for, terminal_answer_receipts

    def carried(source, basis):
        delivery = source.get("presence_delivery")
        return {"basis": basis, "delivery_id": str(source.get("delivery_id") or ""),
                "text": str(source.get("terminal_record") or source.get("text") or ""),
                "terminal_origin": str(source.get("terminal_origin") or ""),
                **({"presence_delivery": dict(delivery)} if isinstance(delivery, dict) else {}),
                **({"preserved_path": str(source["preserved_path"])} if source.get("preserved_path") else {})}

    def witness(did, basis="delivered"):
        return {"basis": basis, "text": "", "delivery_id": did, "terminal_origin": ""}

    receipts = terminal_answer_receipts(root, task_id)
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
                # Keep this exact receipt selected. The addressed outbox binding, not a new send, will retry it.
                return {**witness(did), "source_pending": {"ref": receipt["source_ref"], "text_sha256": identity[2]}}
            continue
        if record.get("terminal_origin") == "model_final" and not identity:
            continue  # legacy or malformed sender evidence proves no selected model answer
        return carried(record, "delivered")
    return unverified_outbox or (witness(unverified[-1]) if unverified else {})


def recovered_answer_identity(row: dict, recovery: dict) -> tuple[str, str, str, int] | None:
    """The exact recovered model answer that a sender receipt can prove; a send given up on can still return."""
    from ouroboros.project_completion_facts import recorded_attempt
    from supervisor.terminal_delivery import delivery_id_for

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


def matches_recovered_receipt(item: dict, identity: tuple[str, str, str, int], row: dict) -> bool:
    pending = row.get("_recovered_answer_source")
    return (model_answer_receipt_identity(item) == identity
            and (pending is None or pending.get("ref") == item.get("source_ref")))


def reconcile_recovered_answer_bindings(root: Any, bindings: dict[str, dict]) -> None:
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
    from ouroboros.utils import read_json_dict
    path = pathlib.Path(drive_root) / "state" / "terminal_deliveries.json"
    data = read_json_dict(path) if path.is_file() else {}
    if data is None:
        raise ValueError("registry file is malformed or is not an object")
    return data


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


def _dispatch_attempts(row: Dict[str, Any]) -> Optional[int]:
    """Prospective budget only: absence records no new entries; invalid is unknown."""
    value = row.get("dispatch_attempts", 0)
    return value if type(value) is int and value >= 0 else None


def _exhausted_row(row: Dict[str, Any], *, reason: str) -> Dict[str, Any]:
    """The registry's exhausted disposition of one owed row: its payload plus how it ended."""
    return {**row, "exhausted_at": utc_now_iso(), "reason": reason,
            "attempts": _dispatch_attempts(row) if "dispatch_attempts" in row else None,
            "attempts_basis": "recorded_replay_dispatch_entries", "preserved_path": ""}


def owed_row(event: Dict[str, Any]) -> Dict[str, Any]:
    """A newly owed row: the event's exact bytes, when it was owed and (Main aside) a fresh dispatch allowance."""
    row = {**without_finalization_timing(event), "registered_at": utc_now_iso()}
    if not event.get("terminal_projection_token"):
        row["dispatch_attempts"] = 0
    row.pop("type", None)
    return row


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
