"""The durable copy and checkpoint codec of a work's held owner sources."""
from __future__ import annotations

import copy
import logging
import time

from ouroboros.answer_facts import AFTER_ANSWER, waiting_answer_context, with_answer_limits
from ouroboros.chat_chain import _FULL_DIGEST, row_address
from ouroboros.context_budget import HOST_TEXT_SHA_KEY, OWNER_INPUT_STAMP_KEY, REPLY_SOURCE_SHA_KEY

log = logging.getLogger(__name__)
_MAPS = ("held_owner_messages", "open_relays")
DIRECT = "_owner_direct_delivery"  # this work's own accepted chat input; never follows the quote to another work
REPLY_RECEIPT = "schedule_reply_receipt"  # kept on host succession; stripped with carried when relaying the row
ATTACHMENT_SELECTION_UPPER = "attachment_selection_chat_upper"  # exclusive canonical chat coordinate
FILES_UNDECIDED = "attachment_cut_unresolved"  # carried: True, words shown, their files pending; False once decided
PENDING_COPY = "copy pending: decided once this row's history can be read"
UNREADABLE = "place record unreadable: "  # among the seen ids, saved with them: every drain meets this letter again


def upgrade_unconfirmed_birth_rows(inherited, reached):
    """Keep inherited words and order; upgrade only an exact physical row now addressed here.

    Historical passive Replies and room-only rows keep their standing. The caller's dedup supplies any missing files.
    """
    by_digest = {row["row_sha256"]: row for row in reached if row["carrier"] == "held" and row.get("row_sha256")}
    for row in inherited:
        if row["carrier"].startswith("went to ") and row["carrier"].endswith(" (unconfirmed)"):
            if addressed := by_digest.get(row.get("row_sha256")):
                row.update(carrier="held", task_id=addressed["task_id"])
    return inherited


def post_answer_context(ctx):
    """Read the accepted answer intervals this work holds by value, without consulting a room."""
    from ouroboros.owner_words import FIELD

    metadata = getattr(ctx, "task_metadata", None) or {}
    held = getattr(ctx, "_held_owner_messages", None)
    return waiting_answer_context(metadata, metadata.get(FIELD), metadata.get("owner_corpus"),
                                  tuple(held.values()) if isinstance(held, dict) else ())


def stored_answer_context(record, task_id):
    """One persisted projection of restrictive evidence and interval completeness, with no new store read."""
    from ouroboros.answer_facts import WAITING_ANSWER_SEQ, continued_answer_metadata
    from ouroboros.owner_words import FIELD

    gaps = []
    metadata, held = record.get("metadata") or {}, record.get("held_owner_messages") or {}
    if not (isinstance(metadata, dict) and isinstance(held, dict)):
        return [], True
    metadata = continued_answer_metadata(record, task_id, metadata, gaps)
    local = waiting_answer_context(metadata) if not gaps else []
    incomplete = bool(gaps or (WAITING_ANSWER_SEQ in metadata and len(local) != len(metadata["late_answer"][AFTER_ANSWER])))
    if gaps:  # an unverified inline copy is not evidence of the opening's missing interval
        metadata = {key: value for key, value in metadata.items() if key != "late_answer"}
    return waiting_answer_context(metadata, record.get(FIELD, metadata.get(FIELD)),
                                  metadata.get("owner_corpus") or record.get("owner_corpus"),
                                  tuple(held.values())), incomplete


def uncarried(row) -> dict:
    """Strip this holder's carriage fact; another work cannot inherit it as a delivery."""
    return {key: value for key, value in (row or {}).items()
            if key != DIRECT and not (key == "carried" and isinstance(value, dict))}


def held_copy(row, root):
    """Copy a held row by value and keep the root that supplied its physical source."""
    from ouroboros.place_arrivals import SourceProjection
    body = row.source_body if isinstance(row, SourceProjection) else row
    return {**copy.deepcopy(body), "_owner_source_root": str(root) if root else ""}


def place_clock(row) -> dict:
    """A place row's own times beside its ``ts``, which its address is built from: ``received``, that very receipt, and
    ``sent_at`` and ``edited_at`` where its chat told them. One never stands for another; {} for any other row."""
    from ouroboros.dialogue_provenance import row_provenance
    from ouroboros.owner_citation import sent_time
    from ouroboros.presence_history import instant

    if row_provenance(row) != "place":
        return {}
    transport = row.get("transport") if isinstance(row.get("transport"), dict) else {}
    edited = instant((transport.get("message") or {}).get("edited_at"))
    clock = {"received": str(row.get("ts") or ""), "sent_at": sent_time(row), "edited_at": edited.isoformat() if edited else ""}
    return {key: when for key, when in clock.items() if when}


def ways_back(parts) -> set:
    """Which parts of a relayed note, its quotes in order and then the note itself, came from a room my human reads (one
    with no room, from a hidden work, too). Only those open a way back: nobody in a place or a skill's call reads a
    message to them."""
    from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID
    from ouroboros.dialogue_store import OWNER_ROOMS

    return {at for at, part in enumerate(parts) if HIDDEN_CHAT_ID <= int(
        (part.get("source") or {}).get("chat_id") or HIDDEN_CHAT_ID) <= OWNER_ROOMS[1]}


def owner_source_row(row) -> dict:
    """The held row before local carriage, Reply annotations or corpus reconstruction facts."""
    from ouroboros.answer_facts import REBUILT_ANSWER_STAMP
    from ouroboros.place_arrivals import SourceProjection

    if isinstance(row, SourceProjection):
        row = row.source_body
    return {key: value for key, value in uncarried(row).items() if key not in {
        "_owner_source_root", "_owner_reply_target", "_owner_corpus_rebuilt", "_owner_corpus_card", "_owner_corpus_copy", AFTER_ANSWER, REBUILT_ANSWER_STAMP}}


def owner_row_identity(row) -> dict:
    """Full canonical address before the holding work's delivery annotations."""
    return row_address(owner_source_row(row))


def read_held_state(ctx) -> dict | None:
    """Read own maps even when the independent check for predecessor Reply receipts remains pending."""
    task_id = str(getattr(ctx, "task_id", "") or "")
    if not (task_id and getattr(ctx, "drive_root", None)):
        return {}
    from ouroboros.store import StoreError
    from ouroboros.task_store import read_document
    from ouroboros.tool_access import canonical_data_root

    root = canonical_data_root(ctx)
    try:
        record = read_document(root, task_id) or {}
    except StoreError:
        log.warning("Held owner rows: record of %s unreadable", task_id, exc_info=True)
        return None
    own = {key: record[key] for key in _MAPS if isinstance(record.get(key), dict)}
    retry = getattr(ctx, "_held_reply_recovery", None)
    ctx._held_reply_recovery = None  # a readable absence is settled; an unavailable predecessor is not
    if record.get("timeout_retry_from"):
        try:
            inherited = _retry_reply_rows(root, task_id, record, retry or {}, read_document)
        except StoreError:
            ctx._held_reply_recovery = retry or {}  # empty: next read checks the record without a checkpoint
            log.warning("Held owner rows: retry source of %s unreadable", task_id, exc_info=True)
        else:
            current = own.get("held_owner_messages", {})
            if inherited:
                # Separate the proved first recipient from ordinary row precedence, here and when joining live rows.
                own["_retry_reply_rows"] = inherited  # read evidence only, not a persisted map
                merged = merge_rows(inherited, current)
                for address, proved in inherited.items():
                    merged[address] = _keep_retry_receipt(merged[address], proved)
                if merged != current:
                    own["held_owner_messages"] = merged
                    ctx._held_state_dirty = True
    return own


def is_addressed(fact) -> bool:
    """Only a positive host carriage fact can stand as an addressed row in this work."""
    from ouroboros.owner_mailbox import passive_facts

    return (isinstance(fact, dict) and fact.get("went_to") == "" and not passive_facts(fact)
            and not fact.get("delivery_unconfirmed") and not fact.get("enrich"))


def _reply_receipt(fact) -> dict:
    found = fact.get(REPLY_RECEIPT) if is_addressed(fact) and fact.get("work_reply") is True else None
    return found if isinstance(found, dict) else {}


def record_reply_receipt(ctx, held, row, root, source_root) -> None:
    """Keep where this holder first included the exact Reply beside its held row, not in the source or ACK."""
    from ouroboros.work_reply import received_place

    if not (isinstance(held, dict) and owner_row_identity(held) == owner_row_identity(row)
            and held.get("_owner_source_root") == str(source_root or "")):
        return
    holder = str(getattr(ctx, "task_id", "") or "")
    previous = held.get("carried")
    receipt = previous.get(REPLY_RECEIPT) if is_addressed(previous) else None
    if not (isinstance(receipt, dict) and receipt.get("holder") == holder):
        received = received_place(root, holder) if holder and root is not None and str(source_root) == str(root) else None
        receipt = {"holder": holder, "destination": received} if received else None
    held["carried"] = {"went_to": "", "work_reply": True,
                       **({REPLY_RECEIPT: receipt} if receipt else {})}


def transferred_reply_rows(rows, predecessor: str, successor: str, root) -> dict:
    """At an already proved host succession, transfer custody, never look up or change the original recipient."""
    from ouroboros.chat_chain import format_address
    from ouroboros.work_reply import recorded_reply_place

    transferred = {}
    for address, row in (rows.items() if isinstance(rows, dict) else ()):
        if not isinstance(row, dict) or row.get("_owner_source_root") != str(root):
            continue
        fact = row.get("carried")
        receipt = _reply_receipt(fact)
        destination = receipt.get("destination")
        if (receipt.get("holder") == predecessor and isinstance(destination, list) and len(destination) == 2
                and recorded_reply_place({"chat_id": destination[0], "project_id": destination[1]}) == destination
                and format_address(owner_row_identity(row)) == address):
            kept = {**receipt, "holder": successor, "first_holder": receipt.get("first_holder") or predecessor}
            transferred[address] = {**row, "carried": {**fact, REPLY_RECEIPT: kept}}
    return transferred


def _reply_recovery_source(state: dict) -> dict:
    """Keep only the frozen source's receipt-bearing rows, without trusting its recipient yet."""
    handoff = state.get("_working_handoff") or {}
    source = handoff.get("source_task_id")
    if not source or source != state.get("task_id"):
        return {}
    rows = state.get("held_owner_messages")
    return {"source_task_id": source, "held_owner_messages": {
        address: copy.deepcopy(row) for address, row in (rows.items() if isinstance(rows, dict) else ())
        if isinstance(row, dict) and _reply_receipt(row.get("carried"))}}


def _retry_reply_rows(root, task_id, record, state, read) -> dict:
    """Read one direct retry edge; follow older edges only for a named frozen working source."""
    from ouroboros.delegate_shared import confirmed_retry_successor
    from ouroboros.owner_continue import WORK_CHAIN_MAX_HOPS

    source = state.get("source_task_id")
    current, inherited, seen = task_id, {}, {task_id}
    while (prior := record.get("timeout_retry_from")) and prior not in seen and len(seen) < WORK_CHAIN_MAX_HOPS:
        prior_record = read(root, prior) or {}
        if confirmed_retry_successor(prior, prior_record, lambda tid: record if tid == current else {}) != current:
            break
        if current == task_id:
            inherited = transferred_reply_rows(prior_record.get("held_owner_messages"), prior, task_id, root)
        if prior == source:
            saved = transferred_reply_rows(state.get("held_owner_messages"), prior, task_id, root)
            return merge_rows(saved, inherited)
        if not source:
            break
        seen.add(prior)
        current, record = prior, prior_record
    return inherited


def takes_source(held: dict, late) -> bool:
    """Only a captured body for this row's exact Reply, not an answer card's display, can complete it."""
    from ouroboros import peer_letter_reply as peer_reply
    from ouroboros.chat_references import has_source
    from ouroboros.delegated_owner_projection import same_passage

    reply = held.get("reply_to") if isinstance(held.get("reply_to"), dict) else {}
    address = str(reply.get("address") or "")
    if peer_reply.is_key(address):
        return not peer_reply.captured(held.get("_owner_reply_target")) and peer_reply.carry(reply, late) is not reply
    if not (address.startswith("row:") and has_source(late) and not has_source(held.get("_owner_reply_target"))):
        return False
    original = {**reply, "author": reply.get("author") or reply.get("author_label") or late.get("author")}
    return same_passage(original, late)


def standing(row: dict) -> int:
    """Direct acceptance and direct Reply outrank a copy; absence of a fact alone grants no addressed input."""
    if row.get(DIRECT) is True:
        return 4
    fact = row.get("carried")
    if is_addressed(fact):
        return 3 if fact.get("work_reply") is True else 2
    return 0 if isinstance(fact, dict) else 1  # preserve legacy own/quoted rows against later passive copies


def merge_row(old, new):
    if not (isinstance(old, dict) and isinstance(new, dict)) or owner_row_identity(old) != owner_row_identity(new):
        return new
    if standing(old) > standing(new):
        old, new = new, old
    new = with_answer_limits(new, old.get(AFTER_ANSWER))
    prior, current = old.get("carried"), new.get("carried")
    first, latest = _reply_receipt(prior), _reply_receipt(current)
    if (old.get("_owner_source_root") == new.get("_owner_source_root")
            and first and is_addressed(current) and current.get("work_reply") is True
            and (not latest or latest.get("holder") == first.get("holder"))):
        new = {**new, "carried": {**current, REPLY_RECEIPT: first}}
    if isinstance(new.get("carried"), dict) and (files := _files_state(old, new)) is not None:
        new = {**new, "carried": {**new["carried"], FILES_UNDECIDED: files}}  # a decision, never its stale duty, wins
    target = old.get("_owner_reply_target")
    return {**new, "_owner_reply_target": target} if takes_source(new, target) else new


def merge_rows(older: dict, newer: dict) -> dict:
    """Keep both sets of rows; a later context copy cannot downgrade an exact addressed source."""
    return {**older, **{key: merge_row(older.get(key), value) for key, value in newer.items()}}


def _same_retry_source(row, proved) -> bool:
    return (isinstance(row, dict) and row.get("_owner_source_root") == proved.get("_owner_source_root")
            and owner_row_identity(row) == owner_row_identity(proved))


def _keep_retry_receipt(row, proved):
    """Only the checked retry edge may rebind this exact addressed Reply's first receipt."""
    if not _same_retry_source(row, proved) or row.get(DIRECT) is True:
        return row
    fact = row.get("carried")
    if is_addressed(fact) and fact.get("work_reply") is True:
        return {**row, "carried": {**fact, REPLY_RECEIPT: _reply_receipt(proved["carried"])}}
    return row


def _join_read_rows(held: dict, own: dict, *, live_newer: bool = False) -> None:
    durable = own["held_owner_messages"]
    merged = merge_rows(durable, held) if live_newer else merge_rows(held, durable)
    for address, proved in own.get("_retry_reply_rows", {}).items():
        # Keep newer local facts for the proved row; change only its receipt, not its standing or source.
        if not live_newer and _same_retry_source(held.get(address), proved):
            merged[address] = merge_row(durable[address], held[address])
        merged[address] = _keep_retry_receipt(merged[address], proved)
    held.update(merged)


def stamp_input(ctx, message: dict, row, *, addressed: bool, source=None) -> None:
    """Bind a rendered occurrence to the full physical owner source at its producer, before saving the transcript, and
    to the Reply source row its words name (``source``, ``reply_source.append_reply_source``'s row, perhaps delivered
    turns ago), as a direct Reply's reference row names it: a physical cut keeps that row while this one stands."""
    if isinstance(source, dict) and source.get(HOST_TEXT_SHA_KEY):
        message[REPLY_SOURCE_SHA_KEY] = source[HOST_TEXT_SHA_KEY]
    if row:
        digest = owner_row_identity(row)["row_sha256"]
        message[OWNER_INPUT_STAMP_KEY] = [digest, addressed]
        if isinstance(stands := getattr(ctx, "_restored_owner_inputs", None), dict):
            stands[digest] = addressed or stands.get(digest, False)


def input_standings(messages: list) -> dict:
    """A held row proves nothing about presence in the recovered transcript; index its producer stamps once."""
    standings = {}
    for message in messages:
        stamp = message.get(OWNER_INPUT_STAMP_KEY)
        if (message.get("role") == "user" and isinstance(stamp, list) and len(stamp) == 2
                and isinstance(stamp[0], str) and type(stamp[1]) is bool):
            standings[stamp[0]] = stamp[1] or standings.get(stamp[0], False)
    return standings


def read_restored_rows(ctx) -> None:
    """Read owed held rows or reconcile a pending retry receipt, independently of open relay returns."""
    retry_pending = getattr(ctx, "_held_reply_recovery", None) is not None
    if not retry_pending and not getattr(ctx, "_restored_held_read_pending", False):
        return
    own = read_held_state(ctx)
    if own is None:
        return
    if "held_owner_messages" in own:
        if not isinstance(held := getattr(ctx, "_held_owner_messages", None), dict):
            ctx._held_owner_messages = held = {}
        _join_read_rows(held, own)
    ctx._restored_held_read_pending = False


def settle_seed(ctx) -> bool:
    """Do not replace an unread record; retry its read, keeping the existing open-return rules."""
    seed = getattr(ctx, "_held_state_seed", None)
    if seed is None:
        return True
    own = read_held_state(ctx)
    if own is None:
        return False
    ctx._held_prebuild_read_pending = False
    if "held_owner_messages" in own and isinstance(held := getattr(ctx, "_held_owner_messages", None), dict):
        _join_read_rows(held, copy.deepcopy(own), live_newer=True)
    if "open_relays" in own:
        mine, relays = own["open_relays"], ctx._open_relays
        keep = (mine.keys() & relays.keys()) | (mine.keys() - seed) | (relays.keys() - seed)
        ctx._open_relays = {key: relays[key] if key in relays else copy.deepcopy(mine[key]) for key in keep}
    ctx._held_state_seed = None
    return True


def persist_held_state(ctx) -> None:
    """Retain initialized maps on this task's record, without a write on repeated unchanged state.

    A confirmed rollback on a busy store keeps the maps in memory for the next persist or terminal save.
    An unconfirmed write outcome still raises.
    """
    if not (getattr(ctx, "task_id", "") and getattr(ctx, "drive_root", None)):
        return
    if not settle_seed(ctx):
        ctx._held_state_dirty = True
        return
    from ouroboros.store import StoreBusy
    from ouroboros.task_store import patch_document
    from ouroboros.tool_access import canonical_data_root

    fields = {key: copy.deepcopy(value) for key in _MAPS if isinstance(value := getattr(ctx, f"_{key}", None), dict)}
    snapshot = tuple(fields.get(key) for key in _MAPS)
    if not fields or (getattr(ctx, "_held_state_persisted", None) == snapshot
                      and not getattr(ctx, "_held_state_dirty", False)):
        return

    def _mutate(current):
        if ((getattr(ctx, "_restore_accepted_owner_mail", False) or getattr(ctx, "_restored_held_read_pending", False))
                and "held_owner_messages" in fields
                and isinstance(rows := (current or {}).get("held_owner_messages"), dict)):
            fields["held_owner_messages"] = merge_rows(rows, fields["held_owner_messages"])
        if not current or all(current.get(key) == value for key, value in fields.items()):
            return None
        return {**current, **fields}

    try:
        patch_document(canonical_data_root(ctx), ctx.task_id, _mutate)
    except StoreBusy as exc:
        if getattr(exc, "rollback_confirmed", False) is not True:
            raise
        if not getattr(ctx, "_held_state_dirty", False):
            log.warning("Held owner sources of %s not persisted (store busy, %s); kept in memory until the next "
                        "persist or the terminal save", ctx.task_id, exc.reason)
        ctx._held_state_dirty = True
        return
    ctx._held_state_dirty = False
    if "held_owner_messages" in fields:
        held = ctx._held_owner_messages
        held.update((key, copy.deepcopy(row)) for key, row in fields["held_owner_messages"].items() if held.get(key) != row)
    ctx._held_state_persisted = tuple(fields.get(key) for key in _MAPS)


def flush_held_state(ctx) -> None:
    """Carry a held state a busy store refused earlier (``working_checkpoint.save_terminal``)."""
    if getattr(ctx, "_held_state_dirty", False):
        try:
            persist_held_state(ctx)
        except Exception:
            log.warning("Held owner sources of %s still unpersisted at the terminal save",
                        getattr(ctx, "task_id", ""), exc_info=True)


def keep_restored_reply_state(ctx, held: dict) -> bool:
    """Whether a restore set this work's reply map, seed and flush before its held map was first built: a restore sets
    the seed, None included, and base restore always installed a map, so no first build followed it. The rows built
    this late then join without a new seed, settle or write; they reach the record at the next ordinary persist, which
    settles the restored seed exactly as before."""
    if not hasattr(ctx, "_held_state_seed"):
        return False
    ctx._held_state_dirty = getattr(ctx, "_held_state_dirty", False) or getattr(ctx, "_held_state_persisted", None) != (
        held, ctx._open_relays)
    return True


def schedule_attachment_owner_words(ctx, *, session: bool) -> dict:
    """Fix the opening/later file boundary before reading owner words or copying files.

    A session still freezes room words for its work order; an API child reads its room at start.
    Neither read decides which file-bearing rows arrived later.
    """
    from ouroboros.held_note_sources import chat_upper
    from ouroboros.owner_words import governing_words_for_schedule
    from ouroboros.tool_access import canonical_data_root

    upper = chat_upper(canonical_data_root(ctx))
    return {**governing_words_for_schedule(ctx, session=session), ATTACHMENT_SELECTION_UPPER: upper}


def attachment_after_cut(upper, seq) -> bool:
    """Compare the first physical occurrence with the exclusive scheduling boundary."""
    return type(upper) is int and type(seq) is int and 0 <= upper <= seq


def attachment_source_after_cut(root, address, upper, *, digest: str) -> bool | None:
    """Seek the exact first occurrence by its indexed address; missing evidence never makes it later.

    ``None`` when the dialogue cannot be read now (a held writer, a migrating store): neither a birth file nor a
    later one is proven. The caller's acquisition budget applies: a birth view waits as ever and reads ``None`` as no
    later row; a delivery asks ``files_after_cut``, which never waits."""
    from ouroboros.chat_chain import parse_address, resolve_row
    from ouroboros.store import StoreBusy, StoreError, StoreMigrating

    if type(upper) is not int or upper < 0 or not isinstance(digest, str) or not _FULL_DIGEST.fullmatch(digest):
        return False
    try:
        if isinstance(address, str):
            address = parse_address(address)
        if not isinstance(address, dict) or not isinstance(prefix := address.get("row_sha256"), str) or not digest.startswith(prefix):
            return False
        # A hint may name a replay, not the earliest occurrence of the same row.
        _, found = resolve_row(root, {**address, "row_sha256": digest, "hint": {}})
    except (StoreBusy, StoreMigrating):
        return None
    except (OSError, StoreError, ValueError):
        return False
    return attachment_after_cut(upper, found.get("seq"))


def files_after_cut(root, row, upper) -> bool | None:
    """The cut check at delivery: it never waits behind a held progress commit (``None`` while unreadable)."""
    from ouroboros.store import acquisition_budget

    identity = owner_row_identity(row)
    with acquisition_budget(0):
        return attachment_source_after_cut(root, identity, upper, digest=identity["row_sha256"])


def files_undecided(row) -> bool:
    return isinstance(row, dict) and isinstance(fact := row.get("carried"), dict) and fact.get(FILES_UNDECIDED) is True


def _files_state(*rows):
    """Order-free (a merge may swap its rows by standing): any copy that records the decision outranks any copy of the
    duty, so neither a restored record nor a write-back that has not landed yet makes it pending again."""
    states = {fact.get(FILES_UNDECIDED) for row in rows if isinstance(fact := row.get("carried"), dict)}
    return False if False in states else True if True in states else None


def show_files_decision(row, files: list, *, pending: bool) -> None:
    """The files' decision shown with the words. A pending one names the files so (no copy, no birth receipt yet) and
    keeps the duty on the held row, persisted with it, for ``settle_carried_files``; words already in view keep the
    duty alone. A decision shown now records the end of a duty that a merged copy of the row carried. A recorded
    decision is never reopened."""
    fact = row.get("carried")
    if not pending:
        if isinstance(fact, dict) and FILES_UNDECIDED in fact:
            fact[FILES_UNDECIDED] = False
        return
    if isinstance(fact, dict) and fact.get(FILES_UNDECIDED) is not False:
        fact[FILES_UNDECIDED] = True
    for ref in files:
        ref["staged"] = PENDING_COPY


def leave_unread(ctx, entry: dict, controls: dict, seen: set) -> bool:
    """Whether a relay letter stays unread mail at this drain, neither shown nor acknowledged.

    A sealed close leaves a carried row to the next reader. And words quoted from a linked chat are my human's only by
    its place records, read here once per source for the whole letter. A record nobody can read, tried twice more, is no
    refusal: the letter waits whole for the next drain, and an ordinary finish that leaves without it says so. It may wake
    one more wait; then waits count it as seen, or a record that stays broken would wake this work for ever."""
    from ouroboros.dialogue_provenance import row_provenance
    from ouroboros.places import PlaceError, place_owner_accounts

    letter = str(entry.get("msg_id") or "")
    if entry.get("host_carried") and getattr(ctx, "_task_acceptance_sealed_fence_token", None):
        seen.discard(letter)
        return True
    roots = {str(root) for row in entry.get("owner_rows") or [] if row_provenance(row) == "place"
             and (root := row.get("_owner_source_root") or entry.get("relay_canonical_root"))}
    for pause in (0.05, 0.15, 0):
        try:
            entry["_place_accounts"] = {root: place_owner_accounts(root) for root in roots}
            seen.discard(UNREADABLE + letter)
            return False
        except PlaceError:
            time.sleep(pause)
    controls["mailbox_read_failed"] = True
    if UNREADABLE + letter not in seen:
        seen.add(UNREADABLE + letter)
        seen.discard(letter)
    return True


def settle_carried_files(ctx, messages: list) -> bool:
    """At each drain, decide the files that words already shown left pending, once their first occurrence reads
    without waiting: a later row stages its copy and shows the delivery, a birth file shows the birth receipt, an
    unreadable history keeps the duty. The words never show twice. The carried fact alone says whether the decision
    was shown: it records it (``False``) and every merge keeps that over a copy of the duty, so no second frame or
    read follows; no text in the transcript, which may quote the frame's header, counts for it. True when a decision
    was shown: no final, an authored stop included, may outrun it, so the drain asks one round to read it
    (``agent_note`` and ``files_decided``), no arrival of my human's; forced stops stay as they were."""
    held = getattr(ctx, "_held_owner_messages", None)
    pending = [(address, row) for address, row in held.items() if files_undecided(row)] if isinstance(held, dict) else []
    if not pending:
        return False
    from ouroboros import loop
    from ouroboros.chat_uploads import retained_attachments_note, row_attachments, selected_birth_files
    from ouroboros.delegate_documents import task_contract
    from ouroboros.tool_access import canonical_data_root

    root, upper = canonical_data_root(ctx), (getattr(ctx, "task_metadata", None) or {}).get(ATTACHMENT_SELECTION_UPPER)
    changed = False
    for address, row in pending:
        later = files_after_cut(root, row, upper)
        if later is None:
            continue  # still unreadable: the duty stays for the next drain
        header = f"[Host fact: the files of the row {address}, pending under its words, are decided]"
        if later:  # the root the words were decided under: a late card answer's files are found through it
            content = quote_content(ctx, {"relay_canonical_root": str(root)}, row, header)
        else:
            files = row_attachments(row, row.get("_owner_source_root") or root)
            selected_birth_files(ctx.drive_root, ctx.task_id, [{"attachments": files}], task_contract(ctx),
                                 late_rows=set())
            content = f"{header}\n{retained_attachments_note(files)}"
        loop._append_or_merge_user_message(messages, content, slot=ctx)
        row["carried"][FILES_UNDECIDED] = False
        changed = True
    if changed:
        persist_held_state(ctx)
    return changed


def quote_content(ctx, entry, row, body):
    """Stage the held row's files; only the exact addressed Reply registers an owner's input for the answer."""
    from ouroboros.artifacts import attachment_manifest_projection, render_attachment_lines
    from ouroboros.attachment_access import note_files
    from ouroboros.chat_chain import format_address
    from ouroboros.chat_uploads import row_attachments, stage_quoted
    from ouroboros.tools.vision_media import quoted_content

    if ctx is None or not row_attachments(row, row.get("_owner_source_root") or entry.get("relay_canonical_root")):
        return body  # a card answer row's files are its recorded winner's (``row_attachments``)
    manifest = stage_quoted(ctx, entry, row)
    body += "\n[Host attachment delivery]\n" + render_attachment_lines(
        attachment_manifest_projection(ctx.drive_root, ctx.task_id, manifest))
    source = (entry.get("relay") or {}).get("source") or {}
    address = source.get("address") if entry.get("work_reply") is True else None
    facts = {} if address and address == format_address(owner_row_identity(row)) else None
    content = quoted_content(entry, {"text": body, "attachment_manifest": manifest}, ctx.drive_root, ctx.task_id, attachment_facts=facts)
    if facts:
        note_files(ctx, facts, address)  # before the durable mailbox ACK
    return content


def capture_held_rows(ctx) -> dict:
    """An unbuilt or unreadable map is not an explicitly empty checkpoint map."""
    held = getattr(ctx, "_held_owner_messages", None)
    fields = {"held_owner_messages": dict(held)} if isinstance(held, dict) else {}
    if (retry := getattr(ctx, "_held_reply_recovery", None)) is not None:
        fields["held_reply_recovery"] = copy.deepcopy(retry)
    return fields


def restore_held_rows(ctx, state: dict) -> None:
    """Join source facts on restore independently of the open-return and confirmed-reply state."""
    same_work = bool(ctx.task_id and str(state.get("task_id") or "") == str(ctx.task_id))
    ctx._restore_accepted_owner_mail = same_work
    parked, live = state.get("held_owner_messages"), getattr(ctx, "_held_owner_messages", None)
    helper = (getattr(ctx, "task_metadata", None) or {}).get("delegation_role") == "subagent"
    # A provisional prebuild can already own a dictionary. The reply seed below is unrelated to whether its read finished.
    prebuild_pending = getattr(ctx, "_held_prebuild_read_pending", False)
    ctx._held_prebuild_read_pending = False
    reply_rows = isinstance(parked, dict) and any(
        isinstance(row, dict) and _reply_receipt(row.get("carried")) for row in parked.values())
    ctx._restored_held_read_pending = same_work and (
        prebuild_pending or not isinstance(live, dict) and (helper or not isinstance(parked, dict) or reply_rows))
    if not same_work:  # confirm the retry independently; source custody is not authority to return a reply
        ctx._held_owner_messages = merge_rows(copy.deepcopy(parked or {}), live if isinstance(live, dict) else {})
        ctx._held_reply_recovery = _reply_recovery_source(state) if state.get("_working_handoff") else None
    elif isinstance(live, dict):
        if isinstance(parked, dict):
            live.update(merge_rows(copy.deepcopy(parked), live))
    elif isinstance(parked, dict):
        ctx._held_owner_messages = copy.deepcopy(parked)
    if same_work and isinstance(retry := state.get("held_reply_recovery"), dict):
        ctx._held_reply_recovery = copy.deepcopy(retry)
    read_restored_rows(ctx)
    # Return addresses keep their checkpoint rules: the reply map rides every checkpoint, also where an unbuilt held map
    # is omitted, so its saved seed replaces this start's own and the paired flush follows the maps this context holds.
    # A checkpoint older than both maps changes neither.
    if "open_relays" in state:
        seed, held = state.get("held_state_seed"), getattr(ctx, "_held_owner_messages", None)
        ctx._held_state_seed = None if seed is None else set(seed)
        ctx._held_state_dirty = seed is not None or getattr(ctx, "_held_state_persisted", None) != (
            held if isinstance(held, dict) else None, ctx._open_relays)  # written at the next persist unless it holds them
