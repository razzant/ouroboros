"""Living-message cards (``show_card``): one durable record per card.

``state/cards/<card_id>.json`` keeps the card's identity, its current body and
revision, and the owner's presses; app bytes are content-addressed at
``state/cards/apps/<sha256>.html``. Pins ("Keep on Widgets", data, no review) live
in ``state/pinned_cards.json``. Every write is a locked read-modify-write
(``update_json_locked``): the tool writes from a worker process, the decision
ingress and the pin endpoints from the server. Reads never write.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import uuid
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional

from ouroboros.utils import read_json_dict, update_json_locked, utc_now_iso, write_bytes_atomic

CARDS_DIR = pathlib.Path("state") / "cards"
PINS_FILE = pathlib.Path("state") / "pinned_cards.json"
CARD_KINDS = ("components", "widget", "app")
MAX_SUBMISSIONS = 200  # per card; the oldest are dropped and counted
MAX_PINS = 50
MAX_APP_BYTES = 512 * 1024
_CARD_ID = re.compile(r"card_[0-9a-f]{16}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SHORT_FRACTION = re.compile(r"(?<=:[0-9]{2})\.([0-9]{1,5})(?=[+-])")
_BODY_KEYS = ("components", "data", "widget", "app")


class CardStoreError(ValueError):
    """A typed refusal (``code``) the tool and the endpoints word for their reader."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def valid_card_id(card_id: Any) -> bool:
    return isinstance(card_id, str) and _CARD_ID.fullmatch(card_id) is not None


def _card_path(root: Any, card_id: str) -> pathlib.Path:
    if not valid_card_id(card_id):
        raise CardStoreError("card_not_found", f"{card_id!r} is not a card id")
    return pathlib.Path(root) / CARDS_DIR / f"{card_id}.json"


def _update(path: pathlib.Path, mutate: Any, *, strict: bool = True) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)  # the sidecar lock lives beside the file
    return update_json_locked(path, mutate, strict_existing_dict=strict)


def load_card(root: Any, card_id: Any) -> Optional[Dict[str, Any]]:
    """The stored card, or None when the id is malformed or nothing is stored."""
    return read_json_dict(_card_path(root, card_id)) if valid_card_id(card_id) else None


def store_app_bytes(root: Any, data: bytes) -> Dict[str, Any]:
    """Keep one content-addressed copy of an app's HTML; returns ``{sha256, size}``."""
    digest = hashlib.sha256(data).hexdigest()
    path = pathlib.Path(root) / CARDS_DIR / "apps" / f"{digest}.html"
    if not path.is_file():
        write_bytes_atomic(path, data)
    return {"sha256": digest, "size": len(data)}


def read_app_bytes(root: Any, sha256: Any) -> Optional[bytes]:
    if not isinstance(sha256, str) or _SHA256.fullmatch(sha256) is None:
        return None
    path = pathlib.Path(root) / CARDS_DIR / "apps" / f"{sha256}.html"
    return path.read_bytes() if path.is_file() else None


def write_card(root: Any, *, chat_id: int, task_id: str, title: str, fallback_text: str, kind: str,
               body: Dict[str, Any], replace: str = "", same_room: Any = None) -> Dict[str, Any]:
    """Store a new card, or give an earlier card of the same room a new body (same id, revision + 1).

    ``body`` holds the kind's keys (``components`` and optional ``data``, ``widget`` or
    ``app``). A replaced card keeps its presses; the replacing task becomes its author,
    the task that receives later presses. ``same_room(card)`` says a card stored under
    another chat now lives in ``chat_id`` (its work moved into this Project), never a
    card of an unrelated room.
    """
    now = utc_now_iso()
    if not replace:
        card_id = "card_" + uuid.uuid4().hex[:16]
        record = {"card_id": card_id, "chat_id": chat_id, "task_id": task_id, "created_at": now,
                  "updated_at": now, "title": title, "fallback_text": fallback_text, "kind": kind,
                  **body, "submissions": [], "submissions_dropped": 0, "revision": 1}
        return _update(_card_path(root, card_id), lambda _current: record)

    def mutate(current: Dict[str, Any]) -> Dict[str, Any]:
        if not current:
            raise CardStoreError("CARD_REPLACE_NOT_FOUND", f"card {replace} does not exist")
        if current.get("chat_id") != chat_id and not (same_room and same_room(current)):
            raise CardStoreError("CARD_REPLACE_OTHER_CHAT", f"card {replace} belongs to another chat")
        for key in _BODY_KEYS:
            current.pop(key, None)
        current.update(body, title=title, fallback_text=fallback_text, kind=kind, task_id=task_id,
                       updated_at=now, revision=int(current.get("revision") or 0) + 1)
        return current

    if not valid_card_id(replace):
        raise CardStoreError("CARD_REPLACE_NOT_FOUND", f"{replace!r} is not a card id")
    return _update(_card_path(root, replace), mutate)


def _is_publication_row(row: Any, card_id: str) -> bool:
    return (isinstance(row, dict) and row.get("direction") == "out" and row.get("type") == "card"
            and isinstance(row.get("card"), dict) and row["card"].get("card_id") == card_id)


def _trim_publication_rows(record: Dict[str, Any]) -> None:
    """Keep a single copy for the current publication and each one named by a retained press."""
    if rows := record.get("publication_rows"):
        kept = {record.get("publication_pending")}
        kept.update((press.get("publication") or {}).get("publication_pending") for press in record.get("submissions", ()))
        record["publication_rows"] = {key: row for key, row in rows.items() if key in kept}


def record_publication(root: Any, card_id: str, chat_id: int, *, row: Dict[str, Any]) -> str:
    """Bind and retain the exact row before its append or live exposure; its pending name, or empty on conflict.

    The same bytes can be written on demand if the best-effort buffer loses them. A newer publisher can
    replace the current selection, never a recorded press's selection. The regular drain needs no sidecar.
    """
    from ouroboros.dialogue_retry import parse_pending, pending_key

    pending = pending_key("chat", row)
    if not pending or not _is_publication_row(row, card_id) or row.get("chat_id") != chat_id:
        raise ValueError("card publication must name its card in its own chat")
    stamp = parse_pending(pending)[2]
    if _publication_time(stamp) is None:
        raise ValueError("card publication must name a dated row in its own chat")

    def mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not current:
            return None
        if current.get("publication_pending") == pending:
            if pending in (current.get("publication_rows") or {}):
                return None
        elif not _earlier_publication(current, stamp):
            return None
        current["publication_chat_id"] = chat_id
        current["publication_pending"] = pending
        current.pop("publication_address", None)
        current.setdefault("publication_rows", {})[pending] = row
        _trim_publication_rows(current)
        return current

    record = _update(_card_path(root, card_id), mutate)
    return pending if (record.get("publication_chat_id"), record.get("publication_pending")) == (chat_id, pending) else ""


def _publication_time(stamp: str) -> Optional[datetime]:
    stamp = stamp[:-1] + "+00:00" if stamp.endswith("Z") else stamp
    # The bundled Python 3.10 reader only accepts a three- or six-digit fractional part.
    stamp = _SHORT_FRACTION.sub(lambda m: "." + m[1].ljust(6, "0"), stamp, count=1)
    try:
        moment = datetime.fromisoformat(stamp)
    except ValueError:
        return None
    return moment if moment.tzinfo is not None else None


def _earlier_publication(current: Dict[str, Any], stamp: str) -> bool:
    """Compare instants, preserving the bytes of the actual row's name for lookup."""
    from ouroboros.chat_chain import parse_address
    from ouroboros.dialogue_retry import parse_pending

    try:
        if named := current.get("publication_pending"):
            old_stamp = parse_pending(named)[2]
        elif named := current.get("publication_address"):
            old_stamp = parse_address(named)["ts"]
        else:
            return True
    except ValueError:
        return False
    before, after = _publication_time(old_stamp), _publication_time(stamp)
    return before is not None and after is not None and before < after


def _row_address_text(row: Dict[str, Any], *, exact: bool) -> str:
    from ouroboros.chat_chain import format_address, row_address

    address = row_address(row)
    if exact:
        return f"row:{address['chat_id']}@{address['ts']}#{address['row_sha256']}"
    return format_address(address)


def publication_address(root: Any, record: Dict[str, Any], *, exact: bool = False) -> str:
    """Read only the exact slot to which this publication bound itself; a held or lost row has no address."""
    from ouroboros.chat_chain import parse_address
    from ouroboros.dialogue_retry import parse_pending, resolve_pending

    room = record.get("publication_chat_id", record.get("chat_id"))
    try:
        if pending := record.get("publication_pending"):
            if parse_pending(pending)[:2] != ("chat", room):
                return ""
            saved = resolve_pending(root, pending)
            if saved is not None and _is_publication_row(saved.row, record["card_id"]):
                return _row_address_text(saved.row, exact=exact)
        elif address := record.get("publication_address"):
            if parse_address(address)["chat_id"] == room:
                return str(address)
    except ValueError:
        pass  # A bad name does not designate another row, even in the same slot.
    return ""


def restore_publication(root: Any, record: Dict[str, Any], publication: Dict[str, Any]) -> tuple[str, Any]:
    """After an authoritative miss, restore an evicted publication from its bound row, if available.

    Keep the original room and unread increment. A racing drain or another press may save the same row;
    the idempotent append returns that receipt. Only a newly saved row needs a live receipt.
    """
    from ouroboros import dialogue_retry, dialogue_store
    from ouroboros.store import acquisition_budget

    pending = publication["publication_pending"]
    room = publication.get("publication_chat_id", publication.get("chat_id"))
    rows = record.get("publication_rows")
    row = rows.get(pending) if isinstance(rows, dict) and isinstance(pending, str) else None
    if (not _is_publication_row(row, record["card_id"]) or row.get("chat_id") != room
            or dialogue_retry.pending_key("chat", row) != pending or dialogue_retry.holds_pending(root, pending)):
        return "", None
    # A standalone outgoing card is not a room_appearances candidate: known empty (not an owed derivation).
    with acquisition_budget(0):
        saved = dialogue_store.append(root, "chat", row, feed=True, idempotent=True, emit_live=False, appearances=[])
    return _row_address_text(saved.row, exact=True), None if saved.duplicate else saved


def find_submission(record: Dict[str, Any], request_id: str) -> Optional[Dict[str, Any]]:
    """The press recorded under ``request_id`` (a retry of it delivers that press again)."""
    return next((row for row in record.get("submissions") or []
                 if isinstance(row, dict) and row.get("request_id") == request_id), None)


def record_submission(root: Any, card_id: str, *, request_id: str, action_id: str, label: str,
                      values: Optional[Dict[str, Any]], once: bool, revision: Optional[int],
                      form_title: str = "", bubble_label: str = "",
                      entered: Optional[List[str]] = None, recover: bool = False) -> Dict[str, Any]:
    """Record one owner press of the card drawn at ``revision``, idempotent on ``request_id``.

    Returns ``{"record", "submission", "duplicate"}``; ``{"record", "stale"}`` (the current
    revision) when the card changed since it was drawn, so the press would name another
    control; or ``{"record", "winner"}`` when a ``once`` action was already pressed under
    another request. A press already recorded under ``request_id`` answers as a duplicate
    whatever the card became since. A recovery can only rejoin the matching recorded press; absence refuses.
    """
    outcome: Dict[str, Any] = {}

    def mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not current:
            raise CardStoreError("card_not_found", f"card {card_id} does not exist")
        prior = find_submission(current, request_id)
        if recover and (prior is None or prior.get("action_id") != action_id):
            raise CardStoreError("card_press_not_found", "the saved press is no longer available for this control")
        if prior is not None:
            outcome.update(submission=prior, duplicate=True)
            return None
        if int(current.get("revision") or 1) != revision:
            outcome.update(stale=int(current.get("revision") or 1))
            return None
        submissions = current.setdefault("submissions", [])
        winner = next((row for row in submissions if row.get("action_id") == action_id), None) if once else None
        if winner is not None:
            outcome.update(winner=winner)
            return None
        # The author and title the press was made on: a retry after a replace still reaches them.
        submission = {"request_id": request_id, "action_id": action_id, "label": label, "revision": revision,
                      **({"form_title": form_title} if form_title else {}),
                      **({"bubble_label": bubble_label} if bubble_label else {}),
                      "form": values is not None, **({"values": values} if values is not None else {}),
                      # Fields recorded as independently entered (#3769; ``[]`` is known, absent is unknown).
                      # Every submitted value, including an edited proposal, stays data.
                      **({"entered": [str(name) for name in entered]} if entered is not None else {}),
                      "at": utc_now_iso(), "delivered": "owed",
                      "task_id": str(current.get("task_id") or ""), "title": str(current.get("title") or "")}
        # A retry keeps the room and row that stood at acceptance, including when no row was yet named.
        submission["publication"] = {key: current[key] for key in
                                     ("card_id", "chat_id", "publication_chat_id", "publication_pending",
                                      "publication_address") if key in current}
        submissions.append(submission)
        dropped = max(0, len(submissions) - MAX_SUBMISSIONS)
        if dropped:
            del submissions[:dropped]
            _trim_publication_rows(current)
        current["submissions_dropped"] = int(current.get("submissions_dropped") or 0) + dropped
        outcome.update(submission=submission, duplicate=False)
        return current

    record = _update(_card_path(root, card_id), mutate)
    return {"record": record, **outcome}


def pin_mailbox_delivery(root: Any, card_id: str, request_id: str, *, recipient: str, drive: Any) -> bool:
    """Keep the first possible mailbox recipient before sending. Only a proven outcome can remove it."""
    pinned = False

    def mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        nonlocal pinned
        row = find_submission(current, request_id)
        if row is None or row.get("delivered") != "owed" or "mailbox_target" in row:
            return None
        row["mailbox_target"] = {"recipient": recipient, "drive": str(drive)}
        pinned = True
        return current

    _update(_card_path(root, card_id), mutate)
    return pinned


def mark_delivery(root: Any, card_id: str, request_id: str, delivered: str, reason: str = "") -> Dict[str, Any]:
    """Settle one press's delivery: ``delivered`` (mailbox), ``forwarded`` (owner message) or ``owed``.
    ``owed`` clears a mailbox target only after a proven non-delivery. ``reason`` ``awaiting_recipient_read``:
    it waits in a paused, held or queued author's mailbox."""
    def mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        row = find_submission(current, request_id)
        if row is None or row.get("delivered") != "owed":
            return None  # the recipient may have read and settled the press already
        if "mailbox_target" not in row and (row.get("delivered"), row.get("delivery_reason", "")) == (delivered, reason):
            return None
        row.pop("mailbox_target", None)
        row["delivered"] = delivered
        if reason:
            row["delivery_reason"] = reason
        else:
            row.pop("delivery_reason", None)
        return current

    return _update(_card_path(root, card_id), mutate)


def acknowledge_press(root: Any, card_id: str, request_id: str, *, recipient: str = "") -> None:
    """Its author read the press (the words entered its transcript): ``read_at`` stays, so a
    reason settled after this read never brings the wait back."""
    def mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        row = find_submission(current, request_id)
        if row is None or row.get("read_at"):
            return None
        if target := row.get("mailbox_target"):
            if recipient and target["recipient"] != recipient:
                return None
            row.pop("mailbox_target")
            row.update(delivered="delivered")
            row.pop("delivery_reason", None)
        row["read_at"] = utc_now_iso()
        return current

    if valid_card_id(card_id):
        _update(_card_path(root, card_id), mutate)


def owner_press_text(label: str, values: Optional[Dict[str, Any]]) -> str:
    """What the owner's own message says for a late press: the pressed label, then each value."""
    lines = [label]
    for key, value in (values or {}).items():
        shown = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        lines.append(f"{key}: {shown}")
    return "\n".join(lines)


def press_snapshot(submission: Dict[str, Any]) -> Dict[str, Any]:
    """The fields of the accepted submission that a reader needs after the card is replaced or pruned, with when the
    store accepted it (``at``): the press's own time, apart from when any delivery brought it (``safety_records._older``)."""
    values = submission.get("values")
    entered = submission.get("entered")
    revision = submission.get("revision")
    # Old snapshots supplied {} for both cases; only a raw store row kept whether values were present.
    # Even an old store row without values might be a form. Keep an unproved kind absent on every normalization.
    form = submission.get("form")
    if type(form) is not bool:
        form = True if (values or submission.get("form_title") or isinstance(entered, list)
                        or ("action_id" in submission and isinstance(values, dict))) else None
    return {"label": submission.get("label") or submission.get("action_id") or "",
            **{k: submission[k] for k in ("form_title", "bubble_label") if submission.get(k)},
            "title": submission.get("title") or "", "values": dict(values or {}),
            **({"form": form} if form is not None else {}),
            **({"revision": revision} if type(revision) is int and revision > 0 else {}),
            # Which fields were independently entered ([] included); a missing list stays absent.
            **({"entered": [str(name) for name in entered]} if isinstance(entered, list) else {}),
            **({"at": submission["at"]} if isinstance(submission.get("at"), str) and submission["at"] else {})}


def _press_data(snapshot: Dict[str, Any]) -> str:
    """A snapshot's label, values and typed-fields record as JSON: ``true`` never equals ``1``, nor ``1.0``, and a
    recorded ``[]`` never equals no record."""
    return json.dumps([snapshot["label"], snapshot["values"], snapshot.get("entered")], sort_keys=True, default=str)


def resolve_press_snapshot(embedded: Any, stored: Any) -> Optional[Dict[str, Any]]:
    """Fill a missing kind, caption or acceptance time from the exact store row (same data, revision and kind)."""
    exact = press_snapshot(stored) if stored else None
    if embedded is None:
        return exact
    if exact is None or _press_data(exact) != _press_data(embedded) or any(
            exact.get(k) is not None and embedded.get(k) is not None and exact[k] != embedded[k]
            for k in ("revision", "form")):
        return embedded
    return {**embedded, **{k: exact[k] for k in ("form", "title", "form_title", "at")
                           if k in exact and (k not in embedded or k == "title" and not embedded[k])}}


def is_card_press(client_message_id: Any) -> bool:
    """Whether an owner message is a press on a card: its words are the label the card's author wrote, not typed ones
    (``card_decision`` names each ``card_input:<card>:<request>``, a card of no task included)."""
    return str(client_message_id or "").startswith("card_input:")


def late_press_ref(value: Any) -> Optional[Dict[str, Any]]:
    """Typed provenance of a press whose card's author no longer holds it: ``{task_id, card_id, request_id}``."""
    if not isinstance(value, dict):
        return None
    ref = {key: str(value.get(key) or "").strip() for key in ("task_id", "card_id", "request_id")}
    if not (ref["task_id"] and ref["request_id"] and valid_card_id(ref["card_id"])):
        return None
    snapshot = value.get("submission")
    if isinstance(snapshot, dict) and isinstance(snapshot.get("label"), str) and isinstance(snapshot.get("values"), dict):
        return {**ref, "submission": press_snapshot(snapshot)}
    return ref


def card_press_name(root: Any, ref: Any) -> Optional[str]:
    """Title witnessed by the accepted press; empty for unavailable presentation, None for invalid provenance."""
    press = late_press_ref(ref)
    if press is None:
        return None
    if "submission" in press:
        return str(press["submission"]["title"])
    record = load_card(root, press["card_id"]) or {}
    row = find_submission(record, press["request_id"])
    return str(row.get("title", record.get("title")) or "") if row else ""


def living_submission(row: Any, root: Any):
    """The card, author, frozen submission and exact request id. Legacy incomplete mail reads only that request."""
    if not isinstance(row, Mapping):
        return None
    ref = late_press_ref(row.get("card_press")) or {}
    delivery = row.get("card_delivery") or {}
    if not ref and row.get("kind") != "card_input":
        return None
    card_id = ref.get("card_id") or delivery.get("card_id")
    request = ref.get("request_id") or delivery.get("request_id")
    if not card_id:  # a live pre-snapshot mailbox id is card_input:<card_id>:<request_id>
        _, _, rest = str(row.get("msg_id") or "").partition("card_input:")
        card_id, _, request = rest.partition(":")
    snap, asker = ref.get("submission"), ref.get("task_id")
    # A complete snapshot costs no read. Older carriers may lack the kind or the acceptance time.
    if (snap is None or not {"form", "at"} <= snap.keys()) and request and (drive := delivery.get("canonical_root") or root) and valid_card_id(card_id):
        stored = find_submission(load_card(drive, card_id) or {}, request)
        if stored and asker and stored.get("task_id") not in (None, "", asker):
            stored = None
        if snap is None and stored:
            asker = stored.get("task_id") or asker
        snap = resolve_press_snapshot(snap, stored)
    return card_id, asker, snap, request


def press_wait(row: Dict[str, Any]) -> str:
    """Delivery uncertainty or a paused reader's outstanding wait."""
    if row.get("read_at"):
        return ""
    return "mailbox_write_unconfirmed" if row.get("mailbox_target") else str(row.get("delivery_reason") or "")


def submissions_summary(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    """What a surface shows under a card: each press's action, label, time and delivery, and
    its ``request_id`` (an owed press is retried under it, after a reload too); ``reason_code``
    while it waits for its author to read it (``press_wait``)."""
    return [{"action_id": str(row.get("action_id") or ""), "label": str(row.get("label") or row.get("action_id") or ""),
             "at": str(row.get("at") or ""), "delivery": str(row.get("delivered") or "owed"),
             "request_id": str(row.get("request_id") or ""), **({"reason_code": press_wait(row)} if press_wait(row) else {})}
            for row in record.get("submissions") or [] if isinstance(row, dict)]


def pinned_cards(root: Any) -> List[Dict[str, Any]]:
    """Pinned component cards, oldest pin first: ``{card_id, title, components, data?, revision, pinned_at}``."""
    pins = (read_json_dict(pathlib.Path(root) / PINS_FILE) or {}).get("pins")
    return [dict(row) for row in pins if isinstance(row, dict) and valid_card_id(row.get("card_id"))] \
        if isinstance(pins, list) else []


def pin_card(root: Any, card_id: str) -> Dict[str, Any]:
    """Keep a component card on the Widgets page as a snapshot of its current body."""
    record = load_card(root, card_id)
    if record is None:
        raise CardStoreError("card_not_found", f"card {card_id} does not exist")
    if record.get("kind") != "components":
        raise CardStoreError("card_not_pinnable", "only a component card can be kept on Widgets; "
                             "ask Ouroboros to make an app into a skill" if record.get("kind") == "app"
                             else "a skill's widget already lives on the Widgets page")
    pin = {"card_id": card_id, "title": str(record.get("title") or ""), "components": record.get("components") or [],
           **({"data": record["data"]} if isinstance(record.get("data"), dict) else {}),
           "revision": int(record.get("revision") or 1), "pinned_at": utc_now_iso()}

    def mutate(current: Dict[str, Any]) -> Dict[str, Any]:
        pins = [row for row in current.get("pins") or [] if isinstance(row, dict) and row.get("card_id") != card_id]
        if len(pins) >= MAX_PINS:
            raise CardStoreError("pins_full", f"at most {MAX_PINS} cards can be kept; remove one first")
        return {"pins": [*pins, pin]}

    _update(pathlib.Path(root) / PINS_FILE, mutate, strict=False)  # a damaged list of pins starts anew
    return pin


def unpin_card(root: Any, card_id: str) -> bool:
    """Remove a pin; False when the card was not pinned."""
    removed: List[bool] = []

    def mutate(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        pins = [row for row in current.get("pins") or [] if isinstance(row, dict)]
        kept = [row for row in pins if row.get("card_id") != card_id]
        if len(kept) == len(pins):
            return None
        removed.append(True)
        return {"pins": kept}

    _update(pathlib.Path(root) / PINS_FILE, mutate, strict=False)  # a damaged list of pins starts anew
    return bool(removed)


__all__ = [
    "CARD_KINDS", "CardStoreError", "MAX_APP_BYTES", "MAX_PINS", "MAX_SUBMISSIONS", "acknowledge_press",
    "find_submission", "late_press_ref", "load_card", "mark_delivery", "pin_card", "pinned_cards", "press_wait",
    "publication_address", "read_app_bytes", "record_publication", "record_submission", "restore_publication",
    "store_app_bytes", "submissions_summary",
    "unpin_card", "valid_card_id", "write_card",
]
