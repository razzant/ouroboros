"""Receipt-backed dialogue writes; provider custody stays with the transport."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from itertools import islice
from pathlib import Path
from typing import Any

from ouroboros.utils import one_line, utc_now_iso
from ouroboros.store import StoreError, open_store

log = logging.getLogger(__name__)

DELIVERY_VERSION = 1
_FIELDS = frozenset({
    "schema_version", "delivery_id", "part_id", "state", "provider", "account_id",
    "conversation_id", "thread_id", "text", "format", "message", "origin",
})
_STATES = frozenset({"delivered", "accepted", "failed", "uncertain"})


class PresenceDeliveryConflict(ValueError):
    """A retained receipt identity already names different provider facts."""


def delivery_reporting_version(value: Any) -> int:
    if type(value) is not int or value not in (0, DELIVERY_VERSION):
        raise ValueError("delivery_reporting_version must be 0 or 1")
    return value


def _canonical(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def validate_delivery(payload: Any) -> dict[str, Any]:
    """Accept facts only, without interpreting provider text or granting power."""
    if not isinstance(payload, dict) or set(payload) != _FIELDS:
        raise ValueError("invalid presence delivery fields")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != DELIVERY_VERSION:
        raise ValueError("presence delivery schema_version must be 1")
    for key in _FIELDS - {"schema_version", "message", "origin"}:
        if not isinstance(payload[key], str):
            raise ValueError(f"presence delivery {key} must be a string")
    for key in ("delivery_id", "provider", "account_id", "conversation_id"):
        if not payload[key].strip():
            raise ValueError(f"presence delivery {key} is required")
    part = payload["part_id"]
    if part != "status" and not (part and part.isascii() and part.isdecimal()):
        raise ValueError("presence delivery part_id must be an index or status")
    if payload["state"] not in _STATES:
        raise ValueError("presence delivery state must be delivered, accepted, failed or uncertain")
    if not isinstance(payload["message"], dict):
        raise ValueError("presence delivery message must be an object")
    origin = payload["origin"]
    if not isinstance(origin, dict) or set(origin) - {"kind", "task_id", "source_event_id"}:
        raise ValueError("invalid presence delivery origin fields")
    if origin.get("kind") not in {"tool", "automatic"}:
        raise ValueError("presence delivery origin.kind must be tool or automatic")
    if any(not isinstance(value, str) for value in origin.values()):
        raise ValueError("presence delivery origin values must be strings")
    # Freeze caller facts before hashing/writing; arrival time is host-owned.
    return json.loads(_canonical(payload))


def _key(skill: str, payload: dict[str, Any]) -> tuple[str, ...]:
    return (skill, *(payload[key] for key in ("account_id", "delivery_id", "part_id", "state")))


def _client_id(key: tuple[str, ...]) -> str:
    """The one deterministic chat client id of a receipt identity."""
    return "presence-delivery:" + hashlib.sha256(_canonical({"key": key})).hexdigest()


def recorded_states(data_dir: Path, skill: str, account_id: str, delivery_id: str, part_id: str) -> set[str]:
    """The states this receipt identity already holds in canonical history, read by its indexed client ids and never
    written. Pending import or an unreadable store raises (``dialogue_store.require_imported``): unknown, not none."""
    from ouroboros import dialogue_store as ds

    ds.require_imported(Path(data_dir), "chat")
    found = set()
    for state in _STATES:
        key = (skill, account_id, delivery_id, part_id, state)
        for entry in ds.iter_probes(Path(data_dir), "chat", [("client_message_id", _client_id(key))]):
            parsed = _payload_from_row(entry.row)
            if parsed is not None and _key(*parsed) == key:
                found.add(state)
    return found


def _payload_from_row(row: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    if row.get("type") != "presence_delivery":
        return None
    transport = row.get("transport") or {}
    delivery = transport.get("delivery") or {}
    skill = delivery.get("skill")
    if not isinstance(skill, str) or row.get("source") != f"skill:{skill}":
        raise ValueError("presence delivery history has invalid skill provenance")
    payload = {
        "schema_version": delivery.get("schema_version"),
        **{key: delivery.get(key) for key in ("delivery_id", "part_id", "state")},
        **{key: transport.get(key) for key in (
            "provider", "account_id", "conversation_id", "thread_id", "message", "origin",
        )},
        "text": row.get("text"), "format": row.get("format"),
    }
    return skill, validate_delivery(payload)


def _verified_task(data_dir: Path, skill: str, origin: dict[str, str]) -> tuple[str, dict[str, str], dict]:
    task_id = origin.get("task_id", "")
    if not task_id:
        return "", {}, {}
    from ouroboros.dialogue_provenance import presence_provenance_from_task
    from ouroboros.task_results import load_task_result

    try:
        task = load_task_result(data_dir, task_id, strict=True) or {}
    except (OSError, ValueError, StoreError):
        return "", {}, {}
    provenance = presence_provenance_from_task(task)
    if provenance.get("transport_skill") != skill:
        return "", {}, {}
    metadata = task.get("metadata") or {}
    focus = (metadata.get("focus") or {}) if metadata.get("wake_cause") == "focus" else {}
    return task_id, provenance, focus


def _letter_owed(root: Path, skill: str, payload: dict[str, Any], chat: int) -> dict[str, Any]:
    """What a message that did not arrive owes the work that sent it, as its row of ``obligations.SENT_NOTES``; ``{}``, and
    a line in the log, when that work's own dispatch records hold no call of this skill. What cannot be read now raises,
    and the report comes again. The letter names the conversation by its ids alone: a place may read it. ``line``: its name
    for my human (``steering._refusal_line``), and the cause, quoted, so that no word of a provider is ever read as a code
    of the Host's own table. ``quiet``, mail alone: a reaction, or a Panic that stands or held the last restore."""
    from ouroboros.dialogue_provenance import RoomLabelResolver, _detail_words, reaction_fact
    from ouroboros.extension_surface_names import extension_name_prefix
    from ouroboros.installation_stop import held_input, installation_panic
    from ouroboros.promotion_intent import sender_name
    from ouroboros.tool_call_log import dispatch_times

    sender, unknown = payload["origin"]["task_id"], payload["state"] == "uncertain"
    if not (calls := list(islice(dispatch_times(root, sender, extension_name_prefix(skill)), 2))):
        log.warning("%s: no call of it by %s is on record, so nobody hears that its message did not arrive", skill, sender)
        return {}
    now, quote = utc_now_iso(), json.JSONEncoder(ensure_ascii=False).encode
    facts = {key: value for key, value in payload["message"].items() if key not in {"answered", "error"}}
    error, words, details, name = (one_line(part) for part in (
        payload["message"].get("error"), payload["text"], _detail_words(facts, "; "),
        RoomLabelResolver(root).label({"chat_id": chat, "transport": payload}).partition(" [chat_id=")[0]))
    thread = f', thread {payload["thread_id"]}' if payload["thread_id"] not in ("", "0") else ""  # "0" is none
    address = one_line(f'{payload["provider"]} {payload["conversation_id"]}{thread}')
    queued = f", queued {calls[0][:16].replace('T', ' ')} UTC," if len(calls) == 1 else ""
    about = f"essage from {sender_name(root, sender)} to {address}{queued}"
    why = f"{skill} reported {quote(error[:200]) if error else 'no cause'} at {now[:16].replace('T', ' ')} UTC"
    said = (f' It said: {quote(payload["text"])}' if words else " It had no words.") + (
        f" Its recorded facts: {quote(details)}" if details else "")
    first = words if len(words) <= 60 else words[:60].rsplit(" ", 1)[0] + "…"
    return {"teller": sender, "target": sender, "ts": now, "letter": (
                f"The program cannot tell whether the m{about} arrived: {why}. Read that conversation before repeating it."
                if unknown else f"M{about} was not delivered: {why}.") + said,
            "quiet": bool(reaction_fact(facts) or installation_panic(root) or held_input(root)),
            "line": {"chat": chat, "whom": name, "status": "unconfirmed" if unknown else "failed",
                     "said": f': "{first}"' if words else "", "reason": quote(error[:200]) if error and not unknown else ""}}


class PresenceDeliveryRecorder:
    """One Host context's disposable projection over canonical chat history.

    Only this Host receipt writer owns these keys. Other chat writers and
    rotation do not invalidate its incrementally maintained projection. A new
    Host probes the named receipt on its first use; an ambiguous required write discards the projection.

    ``record`` reports ``history_coverage``: ``indexed`` (the last rebuild plus this
    writer's own writes; concurrent chat writers are not re-scanned) or ``gapped``
    (a retained row was malformed, so ``duplicate=false`` is not proof of absence).
    Pending or failed imports raise rather than reading as empty history.
    Receipt reads probe their deterministic client id, never another room's history.
    """

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self._lock = threading.Lock()
        self._index: dict[tuple[str, ...], str] | None = None
        self._history_gapped = False
        self._checked: set[tuple[str, ...]] = set()

    def _rebuild(self, client_id: str) -> dict[tuple[str, ...], str]:
        from ouroboros import dialogue_store as ds

        index: dict[tuple[str, ...], str] = {}
        ds.require_imported(self.data_dir, "chat")
        self._history_gapped = bool(ds.range_coverage(self.data_dir, "chat")["gaps"])
        for entry in ds.iter_probes(self.data_dir, "chat", [("client_message_id", client_id)]):
            try:
                parsed = _payload_from_row(entry.row)
            except (TypeError, AttributeError, ValueError):
                self._history_gapped = True
                continue
            if parsed is None:
                continue
            skill, payload = parsed
            key = _key(skill, payload)
            digest = hashlib.sha256(_canonical(payload)).hexdigest()
            if key in index and index[key] != digest:
                raise OSError("conflicting retained presence delivery receipts")
            index[key] = digest
        return index

    def record(self, skill: str, value: Any) -> dict[str, Any]:
        """A message whose tool had answered before its bad end was known (``message.answered``, a literal ``true``) also owes
        its sender a letter, saved with the receipt. While that waits, its event leaves last, after the lock: one that
        fails raises, and the report comes again."""
        payload = validate_delivery(value)
        origin, answered = payload["origin"], payload["message"].get("answered") is True
        owes = answered and payload["state"] in {"failed", "uncertain"} and origin["kind"] == "tool" and origin.get("task_id")
        token = _client_id(_key(skill, payload)[:3]) if owes else ""
        recorded = self._record(skill, payload, token)
        if token:
            from ouroboros.obligations import SENT_NOTES
            with open_store(self.data_dir, write=False) as txn:
                debt = txn.get_row(SENT_NOTES, token)
            if debt:
                from supervisor.workers import get_event_q
                get_event_q(create=False).put({"type": "message_undelivered", "token": token, "debt": debt})
        return recorded

    def _record(self, skill: str, payload: dict[str, Any], token: str) -> dict[str, Any]:
        from ouroboros import obligations
        from ouroboros.presence_bindings import conversation_key as presence_conversation_key
        from ouroboros.presence_runner import presence_chat_id

        key = _key(skill, payload)
        digest = hashlib.sha256(_canonical(payload)).hexdigest()
        client_id = _client_id(key)
        conversation_key = presence_conversation_key(*(payload[key] for key in (
            "provider", "account_id", "conversation_id", "thread_id",
        )))
        chat_id = presence_chat_id(conversation_key)
        # a receipt this process holds has its letter, or needs none
        owed = _letter_owed(self.data_dir, skill, payload, chat_id) if token and key not in (self._index or {}) else {}
        with self._lock:
            if self._index is None:
                self._index, self._checked = {}, set()
            if key not in self._checked:
                self._index.update(self._rebuild(client_id))
                self._checked.add(key)
            previous = self._index.get(key)
            if previous is not None:
                if previous != digest:
                    raise PresenceDeliveryConflict("presence delivery identity already has different facts")
                from ouroboros.place_reply import record_late_delivery
                record_late_delivery(self.data_dir, skill, payload, client_id)
                return {"ok": True, "recorded": True, "duplicate": True,
                        "history_coverage": "gapped" if self._history_gapped else "indexed"}

            from supervisor.message_bus import log_chat

            task_id, provenance, focus = _verified_task(self.data_dir, skill, payload["origin"])
            delivery = {
                "schema_version": DELIVERY_VERSION, "skill": skill,
                **{key: payload[key] for key in ("delivery_id", "part_id", "state")},
                "reported_at": utc_now_iso(),
            }
            if provenance:
                delivery["presence_provenance"] = provenance
            transport = {
                **{key: payload[key] for key in (
                    "provider", "account_id", "conversation_id", "thread_id", "message", "origin",
                )},
                "conversation_key": conversation_key, "delivery": delivery,
            }
            sends_as = (focus.get("identity") or {}).get("sends_as")
            if sends_as:
                transport.update(sends_as=dict(sends_as), sends_as_owner=bool(focus.get("identity_owner")))
            if owed:  # saved before the history row: a stop in between loses nothing, the next start hands it over
                obligations.add(self.data_dir, obligations.SENT_NOTES, token, owed)
            try:
                # log_chat owns the append/rotation lock; never acquire it here.
                log_chat(
                    "out" if payload["state"] in {"delivered", "accepted"} else "system",
                    chat_id, 0,
                    payload["text"], fmt=payload["format"], source=f"skill:{skill}",
                    client_message_id=client_id,
                    transport=transport, task_id=task_id, record_type="presence_delivery",
                    drive_root=self.data_dir, require_write=True, ensure_record_boundary=True,
                )
            except Exception:
                # The append may have landed before the failure reached us.
                self._index = None
                self._history_gapped = False
                raise
            from ouroboros.place_reply import record_late_delivery
            record_late_delivery(self.data_dir, skill, payload, client_id)
            self._index[key] = digest
            return {"ok": True, "recorded": True, "duplicate": False,
                    "history_coverage": "gapped" if self._history_gapped else "indexed"}
