"""The durable copy and checkpoint codec of a work's held owner sources."""
from __future__ import annotations

import copy
import logging

from ouroboros.chat_chain import row_address
from ouroboros.context_budget import OWNER_INPUT_STAMP_KEY

log = logging.getLogger(__name__)
_MAPS = ("held_owner_messages", "open_relays")
DIRECT = "_owner_direct_delivery"  # this work's own accepted chat input; never follows the quote to another work


def uncarried(row) -> dict:
    """Strip this holder's carriage fact; another work cannot inherit it as a delivery."""
    return {key: value for key, value in (row or {}).items()
            if key != DIRECT and not (key == "carried" and isinstance(value, dict))}


def owner_source_row(row) -> dict:
    """The held row before local carriage, Reply annotations or corpus reconstruction facts."""
    from ouroboros.place_arrivals import SourceProjection

    if isinstance(row, SourceProjection):
        row = row.source_body
    return {key: value for key, value in uncarried(row).items() if key not in {
        "_owner_source_root", "_owner_reply_target", "_owner_corpus_rebuilt", "_owner_corpus_card", "_owner_corpus_copy"}}


def owner_row_identity(row) -> dict:
    """Full canonical address before the holding work's delivery annotations."""
    return row_address(owner_source_row(row))


def read_held_state(ctx) -> dict | None:
    """Read only this work's canonical record, preserving absence, emptiness and read failure."""
    task_id = str(getattr(ctx, "task_id", "") or "")
    if not (task_id and getattr(ctx, "drive_root", None)):
        return {}
    from ouroboros.store import StoreError
    from ouroboros.task_store import read_document
    from ouroboros.tool_access import canonical_data_root

    try:
        record = read_document(canonical_data_root(ctx), task_id) or {}
    except StoreError:
        log.warning("Held owner rows: record of %s unreadable", task_id, exc_info=True)
        return None
    return {key: record[key] for key in _MAPS if isinstance(record.get(key), dict)}


def is_addressed(fact) -> bool:
    """Only a positive host carriage fact can stand as an addressed row in this work."""
    from ouroboros.owner_mailbox import passive_facts

    return (isinstance(fact, dict) and fact.get("went_to") == "" and not passive_facts(fact)
            and not fact.get("delivery_unconfirmed") and not fact.get("enrich"))


def takes_source(held: dict, late) -> bool:
    """Only a captured body for this row's exact Reply, not an answer card's display, can complete it."""
    from ouroboros.chat_references import _same_selection, has_source

    reply = held.get("reply_to") if isinstance(held.get("reply_to"), dict) else {}
    address = str(reply.get("address") or "")
    if not (address.startswith("row:") and has_source(late) and not has_source(held.get("_owner_reply_target"))):
        return False
    original = {**reply, "author": reply.get("author") or reply.get("author_label") or late.get("author")}
    return _same_selection(original, late)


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
    target = old.get("_owner_reply_target")
    return {**new, "_owner_reply_target": target} if takes_source(new, target) else new


def merge_rows(older: dict, newer: dict) -> dict:
    """Keep both sets of rows; a later context copy cannot downgrade an exact addressed source."""
    return {**older, **{key: merge_row(older.get(key), value) for key, value in newer.items()}}


def stamp_input(ctx, message: dict, row, *, addressed: bool) -> None:
    """Bind a rendered occurrence to the full physical owner source at its producer, before saving the transcript."""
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
    """Read owed held rows from this work once (retry an unavailable read), without restoring reply addresses."""
    if not getattr(ctx, "_restored_held_read_pending", False):
        return
    own = read_held_state(ctx)
    if own is None:
        return
    if "held_owner_messages" in own:
        if not isinstance(held := getattr(ctx, "_held_owner_messages", None), dict):
            ctx._held_owner_messages = held = {}
        held.update(merge_rows(held, own["held_owner_messages"]))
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
        held.update(merge_rows(copy.deepcopy(own["held_owner_messages"]), held))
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


def capture_held_rows(ctx) -> dict:
    """An unbuilt or unreadable map is not an explicitly empty checkpoint map."""
    held = getattr(ctx, "_held_owner_messages", None)
    return {"held_owner_messages": dict(held)} if isinstance(held, dict) else {}


def restore_held_rows(ctx, state: dict) -> None:
    """Join only this same execution's prebuilt and parked owner rows, not its reply maps."""
    same_work = bool(ctx.task_id and str(state.get("task_id") or "") == str(ctx.task_id))
    ctx._restore_accepted_owner_mail = same_work
    parked, live = state.get("held_owner_messages"), getattr(ctx, "_held_owner_messages", None)
    helper = (getattr(ctx, "task_metadata", None) or {}).get("delegation_role") == "subagent"
    # A provisional prebuild can already own a dictionary. The reply seed below is unrelated to whether its read finished.
    prebuild_pending = getattr(ctx, "_held_prebuild_read_pending", False)
    ctx._held_prebuild_read_pending = False
    ctx._restored_held_read_pending = same_work and (
        prebuild_pending or not isinstance(live, dict) and (helper or not isinstance(parked, dict)))
    if not same_work:  # a historical new-ID retry keeps the former behavior, not current-work authority
        ctx._held_owner_messages = copy.deepcopy(parked or {})
    elif isinstance(live, dict):
        if isinstance(parked, dict):
            live.update(merge_rows(copy.deepcopy(parked), live))
    elif isinstance(parked, dict):
        ctx._held_owner_messages = copy.deepcopy(parked)
    read_restored_rows(ctx)
    # Return addresses keep their checkpoint rules: the reply map rides every checkpoint, also where an unbuilt held map
    # is omitted, so its saved seed replaces this start's own and the paired flush follows the maps this context holds.
    # A checkpoint older than both maps changes neither.
    if "open_relays" in state:
        seed, held = state.get("held_state_seed"), getattr(ctx, "_held_owner_messages", None)
        ctx._held_state_seed = None if seed is None else set(seed)
        ctx._held_state_dirty = seed is not None or getattr(ctx, "_held_state_persisted", None) != (
            held if isinstance(held, dict) else None, ctx._open_relays)  # written at the next persist unless it holds them
