"""Write-ahead live-message frames and the starter's per-run message journal.

The indexed current.sqlite set for one run owns both retry bytes and journal
rows. No event-log replay, mailbox write, wake predicate or engine cursor is
involved. Rows are retained with custody, including ambiguous deliveries.
"""
from __future__ import annotations

import hashlib
import json
import logging
import uuid
from typing import Any

from ouroboros import store
from ouroboros.delegate_custody import custody_root
from ouroboros.install_identity import require_owned_root
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)


def _set(run_id: str) -> str:
    return "delegate_messages-" + hashlib.sha256(run_id.encode("utf-8")).hexdigest()


def _peer_answer_pin_set(run_id: str) -> str:
    return "peer_answer_pins-" + hashlib.sha256(run_id.encode("utf-8")).hexdigest()


def _peer_answer_pin_id(starter_task_id: str, invocation_id: str, run_id: str, interaction_id: str) -> str:
    key = json.dumps([starter_task_id, invocation_id, run_id, interaction_id],
                     ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def claim_peer_answer_pin(ctx: Any, entry: Any, interaction_id: str, letter_id: str, raw_bytes: bytes) -> None:
    """Atomically compare-or-insert the SHA-256 of serialized peer reply ``letter_bytes`` before POST.

    Stores only the durable digest and identity keys in a dedicated per-run ``obligations`` set (never
    a copy of the answer text, never in live-message/owner-placement rows or starter journals). Matching
    bytes pass; different bytes raise ``peer_answer_conflict`` before POST; an unreadable/unwritable
    store raises ``peer_answer_pin_unavailable`` before POST.
    """
    from ouroboros.gateways.peer import _unavailable

    starter_task_id = str(getattr(entry, "task_id", "") or "").strip()
    invocation_id = str(getattr(entry, "invocation_id", "") or "").strip()
    run_id = str(getattr(entry, "run_id", "") or "").strip()
    iid = str(interaction_id or "").strip()
    lid = str(letter_id or "").strip()
    if not (starter_task_id and invocation_id and run_id and iid and lid and isinstance(raw_bytes, (bytes, bytearray))):
        raise _unavailable("peer_answer_pin_unavailable",
                           "peer answer identity is incomplete; nothing was sent")
    digest = hashlib.sha256(raw_bytes).hexdigest()
    set_name = _peer_answer_pin_set(run_id)
    pin_id = _peer_answer_pin_id(starter_task_id, invocation_id, run_id, iid)
    try:
        root = custody_root(ctx)
        require_owned_root(root)
        with store.open_store(root, write=True) as txn:
            existing = txn.get_row(set_name, pin_id)
            if existing is None:
                txn.put_row(set_name, pin_id, {
                    "schema": 1,
                    "kind": "peer_answer_pin",
                    "starter_task_id": starter_task_id,
                    "invocation_id": invocation_id,
                    "run_id": run_id,
                    "interaction_id": iid,
                    "letter_id": lid,
                    "letter_bytes_sha256": digest,
                    "delivery_state": "unconfirmed",
                    "pinned_at": utc_now_iso(),
                })
                return
    except Exception as exc:
        raise _unavailable("peer_answer_pin_unavailable",
                           f"could not record peer answer digest before send ({exc}); nothing was sent") from exc
    if (not isinstance(existing, dict) or existing.get("kind") != "peer_answer_pin"
            or not isinstance(existing.get("letter_bytes_sha256"), str)):
        raise _unavailable("peer_answer_pin_unavailable",
                           "recorded peer answer pin is unreadable; nothing was sent")
    if peer_answer_pin_matches(existing, entry, iid, lid, raw_bytes):
        return
    raise _unavailable(
        "peer_answer_conflict",
        "another answer was already pinned for this peer question; replacing it with different bytes "
        "is forbidden — retry the exact same answer or re-read with delegate_wait; nothing was sent",
    )


def peer_answer_pin_matches(pin: Any, entry: Any, interaction_id: str, letter_id: str, raw_bytes: bytes) -> bool:
    """Whether ``pin`` matches this starter, invocation, run, question, letter id and exact serialized bytes."""
    if not isinstance(pin, dict) or pin.get("kind") != "peer_answer_pin" or not isinstance(raw_bytes, (bytes, bytearray)):
        return False
    digest = hashlib.sha256(raw_bytes).hexdigest()
    return (pin.get("starter_task_id") == str(getattr(entry, "task_id", "") or "").strip()
            and pin.get("invocation_id") == str(getattr(entry, "invocation_id", "") or "").strip()
            and pin.get("run_id") == str(getattr(entry, "run_id", "") or "").strip()
            and pin.get("interaction_id") == str(interaction_id or "").strip()
            and pin.get("letter_id") == str(letter_id or "").strip()
            and pin.get("letter_bytes_sha256") == digest)


def read_peer_answer_pin(ctx: Any, entry: Any, interaction_id: str) -> dict | None:
    """Read the durable peer answer pin (digest and confirmation state only, never answer text)."""
    starter_task_id = str(getattr(entry, "task_id", "") or "").strip()
    invocation_id = str(getattr(entry, "invocation_id", "") or "").strip()
    run_id = str(getattr(entry, "run_id", "") or "").strip()
    iid = str(interaction_id or "").strip()
    if not (starter_task_id and invocation_id and run_id and iid):
        return None
    try:
        root = custody_root(ctx)
        with store.open_store(root, write=False) as txn:
            row = txn.get_row(_peer_answer_pin_set(run_id), _peer_answer_pin_id(starter_task_id, invocation_id, run_id, iid))
    except Exception:
        return None
    return dict(row) if isinstance(row, dict) and row.get("kind") == "peer_answer_pin" else None


def confirm_peer_answer_pin(ctx: Any, entry: Any, interaction_id: str, letter_id: str, msg_id: str) -> None:
    """Mark a matching peer answer pin confirmed once the receiver's LetterAnswerReceipt proves mailbox delivery."""
    starter_task_id = str(getattr(entry, "task_id", "") or "").strip()
    invocation_id = str(getattr(entry, "invocation_id", "") or "").strip()
    run_id = str(getattr(entry, "run_id", "") or "").strip()
    iid, lid, mid = str(interaction_id or "").strip(), str(letter_id or "").strip(), str(msg_id or "").strip()
    if not (starter_task_id and invocation_id and run_id and iid and lid and mid):
        return
    try:
        root = custody_root(ctx)
        require_owned_root(root)
        set_name = _peer_answer_pin_set(run_id)
        pin_id = _peer_answer_pin_id(starter_task_id, invocation_id, run_id, iid)
        with store.open_store(root, write=True) as txn:
            row = txn.get_row(set_name, pin_id)
            if (isinstance(row, dict) and row.get("kind") == "peer_answer_pin"
                    and row.get("starter_task_id") == starter_task_id and row.get("invocation_id") == invocation_id
                    and row.get("run_id") == run_id and row.get("interaction_id") == iid
                    and row.get("letter_id") == lid):
                row.update(delivery_state="confirmed", msg_id=mid, confirmed_at=row.get("confirmed_at") or utc_now_iso())
                txn.put_row(set_name, pin_id, row)
    except Exception:
        return


def _wire(frame: dict, text: str) -> str:
    # One JSON value: text cannot close the host frame or replace its fields.
    return json.dumps({"kind": "task_message", "frame": frame, "text": text},
                      ensure_ascii=False, sort_keys=True)


# A placed row's last frame: these outcomes end the row for that run; these may already be delivered (replayed
# under their id and bytes, never re-derived); any other (``not_active``, ``not_found``) takes a new frame.
PLACEMENT_ENDED = frozenset({"delivered", "accepted", "rejected", "unsupported"})
PLACEMENT_REPLAYS = frozenset({"delivery_unknown", "prepared"})


def _sender(ctx: Any, root: Any) -> tuple:
    """``(sender id, its record, its metadata, its configured binding)``, read before the write transaction."""
    sender = str(getattr(ctx, "task_id", "") or "")
    from ouroboros.task_status import load_effective_task_result

    own = load_effective_task_result(root, sender) or {}
    meta = getattr(ctx, "task_metadata", {}) or {}
    binding = meta.get("configured_subagent") or own.get("configured_subagent") or {}
    return sender, own, meta, binding if isinstance(binding, dict) else {}


def _new_row(ctx: Any, entry: Any, relation: str, text: str, reply_to: dict | None, owner_words: dict | None,
             facts: tuple) -> dict:
    sender, own, meta, binding = facts
    frame = {
        "message_id": uuid.uuid4().hex, "source_task_id": sender,
        "root_task_id": entry.root_task_id or own.get("root_task_id") or meta.get("root_task_id") or entry.task_id,
        "sender_role": str(own.get("delegation_role") or meta.get("delegation_role")
                           or ("subagent" if own.get("parent_task_id") or meta.get("parent_task_id")
                               else "root" if own else "unknown")),
        "row": str(binding.get("selected_subagent_id") or meta.get("subagent_id")
                   or meta.get("selected_subagent_id") or ""),
        "model": str(getattr(ctx, "active_model_override", "") or getattr(ctx, "active_model", "")
                     or getattr(ctx, "task_model_override", "") or meta.get("model") or ""),
        "ts": utc_now_iso(), "relation": relation,
    }
    if reply_to is not None:
        frame["reply_to"] = reply_to
    if owner_words is not None:
        frame["owner_words"] = owner_words
    wire = _wire(frame, text)
    return {"schema": 1, "run_id": entry.run_id, "starter_task_id": entry.task_id,
            "frame": frame, "text": text, "wire_text": wire,
            "wire_sha256": hashlib.sha256(wire.encode("utf-8")).hexdigest(),
            "outcome": "prepared", "note": "Prepared before send; delivery is not yet proven."}


def prepare(ctx: Any, entry: Any, relation: str, text: str, message_id: str,
            reply_to: dict | None, owner_words: dict | None = None) -> dict:
    """Commit before POST; an explicit key must replay an existing exact row.

    ``owner_words`` marks a frame that places my human's row (``place_frame``): the owner row's
    address and chat source, so the frame rows of a run answer which rows of my human's reached
    it and how; the same wire kind, one field more."""
    root = custody_root(ctx)
    require_owned_root(root)
    facts = _sender(ctx, root)
    with store.open_store(root, write=True) as txn:
        if message_id:
            row = txn.get_row(_set(entry.run_id), message_id)
            if row is None:
                raise ValueError("message_identity_unknown")
            frame = row.get("frame", {})
            if (frame.get("message_id") != message_id or row.get("run_id") != entry.run_id
                    or frame.get("source_task_id") != facts[0] or row.get("text") != text
                    or frame.get("reply_to") != reply_to or frame.get("owner_words") != owner_words
                    or row.get("starter_task_id") != entry.task_id
                    or row.get("wire_text") != _wire(frame, text)
                    or hashlib.sha256(row["wire_text"].encode("utf-8")).hexdigest() != row.get("wire_sha256")):
                raise ValueError("message_frame_conflict")
            return row
        row = _new_row(ctx, entry, relation, text, reply_to, owner_words, facts)
        txn.put_row(_set(entry.run_id), row["frame"]["message_id"], row)
    return row


def place_frame(ctx: Any, entry: Any, text: str, owner_words: dict, *, host: bool = False) -> tuple:
    """``(row, prior)``: the frame my human's row ``owner_words["address"]`` takes into ``entry``'s run as its
    starter's, chosen and written in ONE transaction, so two placers (the host at receipt, the starter's round top)
    never send one row twice: the run's last frame of that row when it may already be delivered
    (``PLACEMENT_REPLAYS``: its id and bytes again), ``None`` when that frame ended the row (``PLACEMENT_ENDED``)
    and this one does not complete it (``completing``), else a new frame. ``prior``: that last frame's outcome ("" for none). ``host``: a frame the host sends at receipt
    is ``untold`` until its starter's context holds its fact (``mark_told``)."""
    root = custody_root(ctx)
    require_owned_root(root)
    facts = _sender(ctx, root)
    with store.open_store(root, write=True) as txn:
        rows = [row for row in txn.set_rows(_set(entry.run_id)).values()
                if isinstance(words := row.get("frame", {}).get("owner_words"), dict)
                and words.get("address") == owner_words["address"]]
        last = max(rows, key=lambda row: str(row["frame"].get("ts") or ""), default=None)
        prior = str((last or {}).get("outcome") or "")
        if prior in PLACEMENT_ENDED and owner_words.get("completes") != last["frame"]["message_id"]:
            return None, prior
        replay = last is not None and prior in PLACEMENT_REPLAYS
        row = last if replay else _new_row(ctx, entry, "starter", text, None, owner_words, facts)
        if host:
            row["untold"] = True
        if host or not replay:
            txn.put_row(_set(entry.run_id), row["frame"]["message_id"], row)
    return row, prior


_PLACED_ATTACHMENTS = ("[Host fact: the attachments named above are retained by the host; the task that started "
                       "this session holds them and can be asked for them.]")


def projected_reply(quote: dict, root: Any) -> dict:
    """Pass-local source view for both the placement decision and its frame; never edits the retained owner row.
    The optional source read never waits behind a held progress commit (``acquisition_budget(0)``): a busy
    dialogue reads the target as unavailable, the frame keeps its ``unread`` marker, and the existing completing
    protocol delivers the source once a later read stands (``completing``). A free lock reads exactly as before."""
    from ouroboros.delegated_owner_projection import AUTHORED_SOURCE
    from ouroboros.owner_relay import with_reply_source
    from ouroboros.reply_source import session_target
    from ouroboros.store import acquisition_budget

    row = quote["owner_row"]
    target = row.get("_owner_reply_target") or row.get("reply_to")
    if not isinstance(target, dict) or not target:
        return quote
    with acquisition_budget(0):
        if target.get("excerpt"):
            shown = with_reply_source(row, root, again=True).get("_owner_reply_target") or target
        else:
            if proof := quote.get(AUTHORED_SOURCE):
                target = {**target, AUTHORED_SOURCE: proof}
            shown = session_target(target, row.get("_owner_source_root") or root)
    return {**quote, "projected_reply": shown}


def placement_text(quote: dict, address: str, went: str, root: Any = None) -> tuple:
    """``(text, owner_words)`` of one row's frame: its words whole under the carried line (``_quote_body``), the
    attachments' host fact when it carries files, and the frame's marker of the row (address, room, time): ``unread`` when
    the read of the source its words reply to found it unavailable (``source_available``: the typed fact, never its
    text), ``completes`` the frame this one gives that source for. The source is shown as my human saw
    it (``projected_reply``), from the row's own source root, else ``root``: the
    tree's reader its placer took the row from (``delegate_interactions._owed``, as ``completing``). The held row keeps
    the stored notice the checks read."""
    from ouroboros.delegated_owner_projection import AUTHORED_SOURCE
    from ouroboros.owner_relay import SOURCE_AVAILABLE, _quote_body, carried_quote_line

    shown = (quote if "projected_reply" in quote else projected_reply(quote, root)).get("projected_reply") or {}
    row = quote["owner_row"]
    if shown:
        row = {**row, "_owner_reply_target": {k: v for k, v in shown.items() if k != AUTHORED_SOURCE}}
    text = _quote_body(row, carried_quote_line(quote, address=address, fact={"went_to": went}))
    if quote.get("attachments"):
        text += ("\n[Host fact: this context frame names the saved files; it does not place them in the session.]"
                 if went else f"\n{_PLACED_ATTACHMENTS}")
    more = {"unread": shown.get(SOURCE_AVAILABLE) is False, "completes": quote.get("completes")}
    return text, {"address": address, "chat_id": quote["source"]["chat_id"], "ts": quote["source"]["ts"],
                  **{key: value for key, value in more.items() if value}}


def start_remainder(started: tuple[set, list], seen: dict, i: int, root: Any, row: tuple) -> dict | None:
    """Suppress only a START-attested version under this row's own identity, including what it answers. Otherwise
    place the same source reading we compared, with any live-only preview or card facts. Words START showed whole
    point to its stamp (``started_words``); a rebuilt row's event is its corpus copy, not its generated digest."""
    from ouroboros.delegated_owner_projection import frame_version, reply_coverage, started_words, with_card_facts
    from ouroboros.owner_quiz import answer_card_facts
    from ouroboros.owner_relay import SOURCE_AVAILABLE, origin_files
    from ouroboros.owner_words import _chat_words, answered_card_source
    from ouroboros.peer_letter_reply import captured as letter_capture
    from ouroboros.peer_letter_reply import is_key as letter_key

    (frames, bodies), (identities, address, quote, went) = started, row[:4]
    if i not in seen:
        quote = projected_reply(quote, root)
        try:
            held = quote["owner_row"]
            source_root = held.get("_owner_source_root") or root
            if reply := quote.get("projected_reply"):
                held = {**held, "_owner_reply_target": {**reply, "author": reply.get("author") or reply.get("author_label")}}
            words, *target = _chat_words(held, key=address, carrier=f"went to {went}" if went else "", source="owner_mailbox",
                                         root=source_root, attachments=origin_files(held, root))
            closed, (block, asker) = with_card_facts(target, root), answered_card_source(held, source_root)
            adds = closed != target or not answer_card_facts(block, str(asker or ""))  # else the frame alone says it
            target = closed
            named_by = [one for one in identities if isinstance(one, tuple) and one[0] in ("row_sha256", "governing_word")]
            reply = {} if words.get("reply_beside") else held.get("_owner_reply_target") or held.get("reply_to") or {}
            if target and target[0]["ref"] == reply.get("address") and SOURCE_AVAILABLE in reply and not reply.get("excerpt"):
                target[0][SOURCE_AVAILABLE] = reply[SOURCE_AVAILABLE]
            named = adds and (not reply or bool(target) and (letter_key(target[0].get("ref")) or bool(
                target[0]["text"] or not (reply.get("text") or reply.get("snippet")))))
            if target and letter_key(target[0].get("ref")):
                target[0][SOURCE_AVAILABLE] = letter_capture(target[0]) is not None
            versions = {frame_version(words, *target[:1], identity=one) for one in named_by} if named else set()
            if adds and target and target[0].get(SOURCE_AVAILABLE) is False:
                versions.update(reply_coverage(words, target[0], one) for one in named_by)
            if held.get("_owner_corpus_rebuilt"):  # its generated digest is no event
                words.pop("row_sha256", None)
            seen[i] = (versions, {**words, **(held.get("_owner_corpus_copy") or {})}, quote)
        except Exception:  # noqa: BLE001
            log.warning("owner words frame for %s not matched to its START; it is placed", address, exc_info=True)
            seen[i] = (set(), {}, quote)
    versions, words, quote = seen[i]
    if frames and not frames.isdisjoint(versions):
        return None
    text = started_words(words, bodies) if words else ""  # the session holds them: the frame gives what is new
    return {**quote, "owner_row": {**quote["owner_row"], "text": text}} if text else quote


def completing(last: dict, quote: dict, root: Any) -> dict | None:
    """The quote of the one frame that may follow a frame a session took (``delivered``, ``accepted``: taken, not proven
    read) while the source its words reply to (a passage's, or an ordinary Reply's whole message) was unavailable (its
    marker's ``unread``, the typed fact of that read): that source alone, once a new read finds it available
    (``projected_reply``; never its text), under the same row's handle; one the run was not there to
    take is made again. A completion that may already be delivered (``PLACEMENT_REPLAYS``) stays owed whatever a read
    finds now: ``place_frame`` replays its own id and bytes. ``None`` for any other ended frame: declined, unsupported, a
    completion that ended, or nothing newly available."""
    from ouroboros.owner_relay import SOURCE_AVAILABLE

    marker, outcome = last["frame"]["owner_words"], str(last.get("outcome") or "")
    pending = outcome in PLACEMENT_REPLAYS and bool(marker.get("completes"))
    taken = outcome in ("delivered", "accepted") and marker.get("unread") and last["frame"]["message_id"]
    completes = taken or outcome not in PLACEMENT_ENDED and marker.get("completes")
    if not completes:
        return None
    quote = projected_reply(quote, root) if not pending else quote
    if not pending and (quote.get("projected_reply") or {}).get(SOURCE_AVAILABLE) is not True:
        return None
    return {**quote, "attachments": [], "completes": completes, "owner_row": {
        **quote["owner_row"], "attachments": [], "text": "(Host: these words reached you in an earlier frame; the message they reply to, "
                                          "which could not be read then, is below.)"}}


def mark_told(ctx: Any, run_id: str, message_ids: list) -> None:
    """The starter's context now holds the fact line of these host-placed frames: ``untold`` is cleared."""
    with store.open_store(custody_root(ctx), write=True) as txn:
        for message_id in message_ids:
            row = txn.get_row(_set(run_id), message_id)
            if row is not None and row.pop("untold", None) is not None:
                txn.put_row(_set(run_id), message_id, row)


def record_outcome(ctx: Any, run_id: str, message_id: str, outcome: str, reason: str) -> None:
    with store.open_store(custody_root(ctx), write=True) as txn:
        row = txn.get_row(_set(run_id), message_id)
        if row is not None:
            row.update(outcome=outcome, reason=reason)
            row.pop("note", None)
            txn.put_row(_set(run_id), message_id, row)


def placed_words(ctx: Any, run_id: str) -> list:
    """The frames that placed my human's rows into ``run_id`` (those with ``owner_words``), oldest first:
    the reader of which rows of my human's a run has heard, and with which outcome."""
    with store.open_store(custody_root(ctx), write=False) as txn:
        rows = txn.set_rows(_set(run_id))
    return sorted((row for row in rows.values() if isinstance(row.get("frame", {}).get("owner_words"), dict)),
                  key=lambda row: str(row["frame"].get("ts") or ""))


def journal(ctx: Any, run_id: str) -> list:
    """The starter's own journal only; a message address grants no result access."""
    sender = str(getattr(ctx, "task_id", "") or "")
    with store.open_store(custody_root(ctx), write=False) as txn:
        rows = txn.set_rows(_set(run_id))
    return [{key: value for key, value in row.items() if key not in {"wire_text", "wire_sha256"}}
            for row in rows.values() if row.get("starter_task_id") == sender
            and row.get("frame", {}).get("source_task_id") != sender]


def author_wrote_to(root: Any, run_id: str) -> list:
    """What a review discloses of its own run: messages from the work it checks that landed, or may have, while the reviewer
    worked, in the stopped runs it continues too (it still holds their words); my human's words are not among them. Read
    once, when the seat settles, and never raises: the answer is paid for, and an unreadable journal is said to be unknown."""
    sent, seen = 0, set()
    try:
        with store.open_store(root, write=False) as txn:
            while run_id and run_id not in seen:
                seen.add(run_id)
                sent += sum(row.get("outcome") in {"delivered", "accepted", *PLACEMENT_REPLAYS}
                            and not row["frame"].get("owner_words") for row in txn.set_rows(_set(run_id)).values())
                run_id = str((txn.custody_row(run_id) or {}).get("continuation_of") or "")
    except Exception:  # noqa: BLE001
        log.warning("messages into review runs %s could not be read", seen, exc_info=True)
        sent = None
    return [] if sent == 0 else [{
        "kind": "capability_delta", "requested": "a reviewer nobody writes to while it works", "author_wrote_to_it": sent,
        "effective": f"messages from the work it checks: {sent}" if sent else "unknown: its messages could not be read",
        "reason": "author_wrote_to_it" if sent else "messages_unread"}]


def starter(root: Any, run: Any) -> Any:
    """The run's starter as a placer context (the host's, the body's): its frames name it."""
    from types import SimpleNamespace

    from ouroboros.task_status import load_effective_task_result

    meta = (load_effective_task_result(root, run.task_id) or {}).get("metadata")
    return SimpleNamespace(drive_root=root, task_id=run.task_id, task_metadata={
        **(meta if isinstance(meta, dict) else {}), "budget_drive_root": str(root)})


def pending_frames(ctx: Any, run_id: str) -> list:
    """The last frame of each of my human's rows in ``run_id`` that may still need sending (``PLACEMENT_REPLAYS``)."""
    last = {str(row["frame"]["owner_words"].get("address") or ""): row for row in placed_words(ctx, run_id)}
    return [row for row in last.values() if row.get("outcome") in PLACEMENT_REPLAYS]


def pending_runs(root: Any, run_ids: Any) -> set:
    """Runs owing owner frames, in one indexed read of the followed sets, without loading starters or journals.

    The last frame per owner address is authoritative, as in ``pending_frames``; process-local hints are not.
    """
    names = {_set(run_id): run_id for run_id in run_ids}
    if not names:
        return set()
    with store.open_store(root, write=False) as txn:
        return {names[row["set_name"]] for row in txn.conn.execute(
            "SELECT DISTINCT set_name FROM (SELECT set_name, json_extract(facts,'$.outcome') AS outcome, "
            "row_number() OVER (PARTITION BY set_name, json_extract(facts,'$.frame.owner_words.address') "
            "ORDER BY json_extract(facts,'$.frame.ts') DESC, rowid DESC) AS latest FROM obligations "
            "WHERE set_name IN (SELECT value FROM json_each(?)) "
            "AND json_type(facts,'$.frame.owner_words')='object') "
            "WHERE latest=1 AND outcome IN (?,?)", (json.dumps(list(names)), *sorted(PLACEMENT_REPLAYS)))}


def replay_frames(root: Any, run: Any) -> bool:
    """The body's send of my human's frames still pending for one run it observes: each replayed under its id
    and bytes in the placement's own session (``delegate_interactions._place_into_run``, with no capability read),
    its outcome recorded as the starter's round-top catch-up records it, idempotent with it. True when none stays
    pending. Never raises."""
    from ouroboros.delegate_interactions import _place_into_run

    try:
        ctx = starter(root, run)
        if pending := pending_frames(ctx, run.run_id):
            _place_into_run(ctx, run, [], replays=pending)
        return not pending_frames(ctx, run.run_id)
    except Exception:  # noqa: BLE001 — what it could not send waits for its next answered pass or the round top
        log.warning("owner words replay into run %s waits", run.run_id, exc_info=True)
        return False
