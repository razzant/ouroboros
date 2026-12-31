"""Attention facts on accepted room rows, and indexed place activity projections.

No event ledger: the existing dialogue dedup record owns the intake decision.
The task store continues to own every focus that actually started.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from itertools import groupby
import json
import logging
from pathlib import Path
import re

from ouroboros import chat_chain, dialogue_store, store
from ouroboros.dialogue_provenance import MACHINE_ORIGIN, reaction_fact, row_provenance

_PLACE = "json_extract(body, '$.place_id')"
_ARRIVAL = "stream='chat' AND kind='place_arrival'"
_OPEN = "status NOT IN ('completed','failed','cancelled')"
# Imported earlier messages (``presence_history``) are arrivals carrying an immutable marker.
_IMPORTED = _ARRIVAL + " AND json_extract(body, '$.historical_import') IS NOT NULL"
# The reading order of a room holding imports (``gateway.history_chronology``): a row's provider send time and
# order from its immutable ``source_order`` block, else its ``ts`` and no order (-1, before every order); then
# its stored position. ``dialogue_room_reading`` keys these very expressions; ``reading_key`` mirrors them.
READING_TIME = "COALESCE(json_extract(body,'$.source_order.time'),ts)"
READING_ORDER = "COALESCE(json_extract(body,'$.source_order.order'),-1)"

# A place's captured rooms: the loose scan of ``dialogue_place_rooms`` (one seek per room) inside ONE statement that
# answers one row. Each row a cursor steps hands the interpreter lock over and takes it back, and on a busy server a
# take waits up to a switch interval: a statement per room made a place with a thousand rooms cost seconds.
_ROOM_SEEK = (f"SELECT chat_id FROM dialogue INDEXED BY dialogue_place_rooms WHERE {_ARRIVAL} AND {_PLACE}=?1 "
              "AND chat_id IS NOT NULL")
_PLACE_ROOMS = (f"WITH RECURSIVE room(chat_id) AS (SELECT ({_ROOM_SEEK} ORDER BY chat_id LIMIT 1) UNION ALL "
                f"SELECT ({_ROOM_SEEK} AND chat_id>room.chat_id ORDER BY chat_id LIMIT 1) FROM room "
                "WHERE chat_id IS NOT NULL) SELECT json_group_array(chat_id) FROM room WHERE chat_id IS NOT NULL")
# A place's newest arrival, and its newest 50 for the account candidates (``account_candidates``).
_RECENT = f"FROM dialogue INDEXED BY dialogue_place_recent WHERE {_ARRIVAL} AND {_PLACE}=? ORDER BY ts DESC"
_NEWEST = f"SELECT ts {_RECENT} LIMIT 1"
_NEWEST_BEFORE = (f"SELECT ts FROM dialogue INDEXED BY dialogue_place_recent WHERE {_ARRIVAL} AND {_PLACE}=? AND ts<? "
                  "ORDER BY ts DESC LIMIT 1")
_PEOPLE_FIELDS = ("json_extract(body,'$.sender_session_id') AS actor, json_extract(body,'$.sender_label') AS label, "
                  "json_extract(body,'$.transport.actor.is_bot') AS bot, json_extract(body,'$.transport.actor.kind') AS kind, "
                  "json_extract(body,'$.transport.actor.origin') AS origin, "
                  "json_extract(body,'$.historical_import.authorship') AS authorship")
_CANDIDATES = f"SELECT {_PEOPLE_FIELDS} {_RECENT} LIMIT 50"
# One conversation's arrivals of a place, newest first. A place may cover every chat of an account, so the busiest accounts
# bound the walk too: ``CHAT_SCAN_CAP`` arrivals of the place back, whosever chat they were in.
_CHAT_FLOOR = f"SELECT ts FROM dialogue INDEXED BY dialogue_place_recent WHERE {_ARRIVAL} AND {_PLACE}=? AND ts>=? ORDER BY ts DESC LIMIT 1 OFFSET ?"
_CHAT_SINCE = (f"SELECT stream,seq,length,body FROM dialogue INDEXED BY dialogue_place_recent WHERE {_ARRIVAL} AND {_PLACE}=? "
               "AND ts>=? AND json_extract(body,'$.transport.conversation_id')=? ORDER BY ts DESC LIMIT ?")
CHAT_ROW_CAP, CHAT_SCAN_CAP = 2000, 20000  # physical bounds of one check's read (about 50 ms and 200 ms), said where they bite


def _sql_id(key):
    path = f"'$.transport.message.{key}'"
    return (f"CASE WHEN json_type(body,{path}) IN ('text','integer') "
            f"THEN NULLIF(TRIM(CAST(json_extract(body,{path}) AS TEXT),char(9,10,11,12,13,32)),'') END")


_CHAT = "json_extract(body,'$.transport.conversation_id')"
_PROVIDER = "lower(json_extract(body,'$.transport.provider'))"
_ACCOUNT = "json_extract(body,'$.transport.account_id')"
_INCOMING = "(direction='in' AND (kind='place_arrival' OR json_extract(body,'$.source') GLOB 'presence:*'))"
_OUTGOING = "(kind='presence_delivery' AND direction='out')"
_BY_MESSAGE = f"stream='chat' AND ({_INCOMING} OR {_OUTGOING})"
_BY_PREVIOUS = f"stream='chat' AND {_INCOMING}"
_REPLACED = ("(json_type(body,'$.transport.message.replacement_text')='text' OR "
             "json_type(body,'$.transport.message.replacement_caption')='text')")
_MESSAGE_ID, _PREVIOUS = (_sql_id(key) for key in ('message_id', 'previous_source_event_id'))
_GESTURE_TARGET = f"COALESCE({_sql_id('reaction.target.message_id')},{_sql_id('target_message_id')})"
_OUT_ID = (f"CASE WHEN {_REPLACED} THEN COALESCE({_sql_id('target_message_id')},{_MESSAGE_ID},{_sql_id('provider_message_id')}) "
           "WHEN json_type(body,'$.transport.message.reaction')='object' THEN "
           f"COALESCE(NULLIF({_sql_id('provider_message_id')},{_GESTURE_TARGET}),NULLIF({_MESSAGE_ID},{_GESTURE_TARGET})) "
           f"ELSE COALESCE({_MESSAGE_ID},{_sql_id('provider_message_id')}) END")
_MESSAGE_KEY = f"CASE WHEN direction='in' THEN {_MESSAGE_ID} ELSE {_OUT_ID} END"
_BY_MESSAGE += f" AND ({_MESSAGE_KEY}) IS NOT NULL"
_BY_PREVIOUS += f" AND ({_PREVIOUS}) IS NOT NULL"
_MY_POSTS = (f"SELECT {_MESSAGE_KEY}, {_ACCOUNT}, json_extract(body,'$.transport.message'), "
             "json_extract(body,'$.text') FROM dialogue INDEXED BY dialogue_place_message "
             f"WHERE {_BY_MESSAGE} AND {_PROVIDER}=? AND {_CHAT}=? AND direction='out' "
             f"AND ({_MESSAGE_KEY}) IN (SELECT value FROM json_each(?)) LIMIT ?")
_LINK_LIMIT = 128  # versions and lookups of one addressed message, including aliases older connectors carried
# The events an older row's settlement keeps as ``from_bot`` (its heard decision, else its turn's record), each by the event's
# own identity: a task pointer alone ties no record to an event.
_BOT_HEARD = ("SELECT json_extract(body,'$.presence_event_identity') FROM dialogue INDEXED BY dialogue_task WHERE stream='chat' AND "
              "task_id IN (SELECT value FROM json_each(?)) AND direction='in' AND EXISTS (SELECT 1 FROM "
              "json_each(dispatch_input,'$.place_attention.facts') WHERE value='from_bot')")
_BOT_TURNS = ("SELECT json_extract(body,'$.metadata.presence_event_identity') FROM task_bodies WHERE task_id IN (SELECT value FROM "
              "json_each(?)) AND CASE WHEN json_valid(body) THEN EXISTS (SELECT 1 FROM "
              "json_each(body,'$.metadata.presence.event.facts') WHERE value='from_bot') END")


class RevisionReadBound(store.StoreError):
    """A linked version was outside the addressed read, so the standing words are unverified."""


def _place_rooms(conn, place_id):
    """The chat ids of ``place_id``'s captured rooms, ascending (``_PLACE_ROOMS``)."""
    return sorted(int(chat) for chat in json.loads(conn.execute(_PLACE_ROOMS, (place_id,)).fetchone()[0]))


def reading_key(row, position):
    """``(time, order, position)`` of a stored row, as ``READING_TIME`` and ``READING_ORDER`` read it (-1: no order)."""
    block = row.get('source_order') if isinstance(row.get('source_order'), dict) else {}
    time, order = block.get('time'), block.get('order')
    return (dialogue_store.facts(row)['ts'] if time is None else time, -1 if order is None else order, position)


class SourceProjection(dict):
    """A reader projection retains its original immutable row for source addressing."""
    def __init__(self, body, source):
        super().__init__(body, context_source_ref=source)
        self.source_body = body


def project_source(record):
    """Project a deferred source pointer without mutating the accepted source bytes: an arrival's from its dedup
    record, and a context recorded in the row itself (``chat_chain.ROW_CONTEXT``) as the row's exact address."""
    body = dialogue_store.decode(dialogue_store.body_text(record))
    if body.get("type") == "place_arrival" and "dispatch_input" in record.keys():
        extra = json.loads(record["dispatch_input"] or "{}")
        source = extra.get("place_context_source_ref") if isinstance(extra, dict) else None
    else:
        source = body.get("context_source_ref") if body.get("context_source_ref") == chat_chain.ROW_CONTEXT else None
    if source == chat_chain.ROW_CONTEXT:
        source = chat_chain.context_address(body)
    return SourceProjection(body, source) if isinstance(source, dict) else body


@contextmanager
def intake_lock(root, conversation_key):
    from ouroboros.presence_runner import _configured_gate
    gate = _configured_gate(Path(root))
    key, lock = gate._conversation("intake:" + conversation_key)
    with lock, gate._file_lock(gate._conversation_file(key)):
        yield


def _record(conn, task_id):
    return conn.execute("SELECT seq, body, dispatch_input FROM dialogue INDEXED BY dialogue_task "
                        "WHERE stream='chat' AND task_id=? AND direction='in' ORDER BY seq LIMIT 1",
                        (task_id,)).fetchone()


def heard_replay(root, task_id, identity="", continuation_version=0):
    """A heard arrival's final silent answer. An imported earlier message (its immutable
    ``historical_import`` marker, ``presence_history``) is heard too: a live replay of that
    revision answers silent before any attention, author mail or runner."""
    from ouroboros.presence_runner import PresenceTurnError, PresenceTurnResult
    if not dialogue_store.present(root):
        return None
    with dialogue_store.transaction(root, write=False) as conn:
        row = _record(conn, task_id)
    if row is None:
        return None
    facts = json.loads(row['dispatch_input'] or '{}').get('place_attention', {})
    body = dialogue_store.decode(row['body'])
    imported = isinstance(body.get('historical_import'), dict)
    if facts.get('decision') != 'heard' and not imported:
        return None
    if identity and body.get('presence_event_identity') != identity:
        raise PresenceTurnError('presence_event_identity_conflict', 'source_event_id', turn_ref=task_id)
    # The stored decision, even after the place's settings changed; an import records none (no claim).
    attention = {'decision': 'heard', 'reason': str(facts.get('reason') or '')} if facts.get('decision') == 'heard' else None
    return PresenceTurnResult(outcome='silent', text='', task_id=task_id,
                              delivery_reporting_version=0 if imported else facts.get('delivery_reporting_version', 0),
                              continuation_version=continuation_version, attention=attention)


def admitted_facts(root, task_id, identity):
    """The facts the Host admitted with a settled arrival, as its settlement keeps them: a heard arrival's attention
    record, else its turn's own record (``presence_runner._build_task``); () when neither names them. A turn record
    proves its identity as it is read (``presence_runner._stored_turn``), a heard one in the replay that follows."""
    from ouroboros.presence_runner import _stored_turn
    if dialogue_store.present(root):
        with dialogue_store.transaction(root, write=False) as conn:
            row = _record(conn, task_id)
        attention = json.loads(row['dispatch_input'] or '{}').get('place_attention', {}) if row is not None else {}
        if attention.get('decision') == 'heard':
            return tuple(attention.get('facts') or ())
    metadata = _stored_turn(root, task_id, identity).get('metadata')
    presence = metadata.get('presence') if isinstance(metadata, dict) else None
    event = presence.get('event') if isinstance(presence, dict) else None
    facts = event.get('facts') if isinstance(event, dict) else None
    return tuple(facts) if isinstance(facts, list) else ()


def _id(value):
    return str(value).strip() if type(value) in (str, int) else ''


def _told(event):
    """``(conversation, message, the names that tie the event to its message)``; no conversation for a row of no place."""
    from ouroboros.presence_message_facts import exact_route

    sent = event.get('transport') if row_provenance(event) == 'place' and isinstance(event.get('transport'), dict) else {}
    *here, _thread = exact_route(sent) or ('',)
    message = sent.get('message') or {}
    return tuple(here), message, {(kind, name) for kind, value in (
        ('message', message.get('message_id')), ('event', event.get('client_message_id')),
        ('event', message.get('previous_source_event_id'))) if (name := _id(value))}


def _about(events, by_name, names):
    """Follow all names of one message already loaded from this conversation, without more reads."""
    linked, seen, pending = {}, set(), set(names)
    while pending:
        name = pending.pop()
        seen.add(name)
        for at in by_name.get(name, ()):
            if at not in linked:
                linked[at] = events[at]
                pending.update(events[at][2] - seen)
    return linked, seen


def _address_indexes(root):
    """Whether a citation may read the index of messages now, building it only where the build is cheap. Only addressed
    evidence prepares these indexes; neither ordinary room reads nor intake builds them. A large store's first citation
    must not hold the store's write lock across CREATE INDEX's whole-table read (#6221): it answers from the chat read
    instead (``place_message_recent``), until maintenance has built the indexes."""
    with dialogue_store.transaction(root, write=False) as conn:
        found = _address_indexes_built(conn)
    if found:
        return True
    try:
        large = dialogue_store.path(root).stat().st_size > SMALL_STORE_BYTES
    except OSError:
        large = False  # a missing file is small: the build's own cutover would start it
    if large:
        return False
    build_address_indexes(root)
    return True


SMALL_STORE_BYTES = 64 * 1024 * 1024  # a dialogue file up to this size builds the two indexes inside its first citation,
# where the build costs a blink and no writer waits past its usual wait; a larger one leaves the build to maintenance
# (``build_address_indexes``, the job ``maintenance.JOBS`` runs): CREATE INDEX reads the whole dialogue table, and no
# chat row can be written while it runs (#6221).


class AddressIndexesPending(store.StoreError):
    """The store's index of messages is not built (a large store leaves its build to maintenance, #6221) and this
    message's chat read could not tell its standing words: they are unverified until the index is built."""


def _address_indexes_built(conn):
    """Whether both indexes exist on this connection, without building them."""
    return conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name IN "
                        "('dialogue_place_message','dialogue_place_previous')").fetchone()[0] == 2


def _address_indexes_ready(root):
    """Whether both indexes exist, without building them: one read of ``sqlite_master``."""
    with dialogue_store.transaction(root, write=False) as conn:
        return _address_indexes_built(conn)


def build_address_indexes(root):
    """The build itself: both indexes in one write transaction. The maintenance job runs it on a large store, at a
    moment no citation waits; a small store's first citation runs it too, where the table is still small enough."""
    with dialogue_store.transaction(root, write=True) as conn:
        conn.execute(f"CREATE INDEX IF NOT EXISTS dialogue_place_message ON dialogue({_PROVIDER},{_CHAT},"
                     f"direction,({_MESSAGE_KEY})) WHERE {_BY_MESSAGE}")
        conn.execute(f"CREATE INDEX IF NOT EXISTS dialogue_place_previous ON dialogue({_PROVIDER},{_CHAT},"
                     f"{_ACCOUNT},({_PREVIOUS})) WHERE {_BY_PREVIOUS}")


def address_indexes_due(root, row, facts, child):
    """Whether the two indexes are owed: a dialogue store exists without them. One read, never a build; the child's
    pass builds them (``build_address_indexes_job``), so a large store's first citation is never the build (#6221)."""
    if (row.get("state") or "") == "failed":
        return child
    try:
        if not dialogue_store.present(root):
            return False
        with dialogue_store.transaction(root, write=False, wait_sec=0) as conn:
            return not _address_indexes_built(conn)
    except Exception:
        logging.getLogger(__name__).debug("Address index facts unreadable; the next look asks again", exc_info=True)
        return False


def build_address_indexes_job(root, should_stop):
    """The maintenance job's run: the build once, ``done``; a contention or a fault keeps its retry (``_resumable``)."""
    build_address_indexes(root)
    return {"state": "done", "items": 0}


def _dialogue_indexes_present(root):
    """Whether the room readers' four indexes exist, without building them: their build is the room readers', never
    an addressed citation's (#6221 keeps every build of a first citation off the store's write lock)."""
    with dialogue_store.transaction(root, write=False) as conn:
        return len({row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index' AND name IN "
                                                   "('dialogue_place_rooms','dialogue_place_recent',"
                                                   "'dialogue_place_imported','dialogue_room_reading')")}) == 4


def _recent_versions(root, row, seq):
    """This message's versions as its own chat tells them since it was sent (``place_message_recent.since_it_was_sent``),
    or None where the chat cannot tell them. It never builds: on a large store the build belongs to maintenance (#6221)."""
    from ouroboros import place_message_recent
    if not _dialogue_indexes_present(root):
        return None
    return place_message_recent.since_it_was_sent(root, row, seq)


def _indexed_versions(conn, here, key):
    provider, account, conversation = here
    kind, name = key
    fields, route = "SELECT stream,seq,length,body FROM dialogue", (provider.lower(), conversation, account, name)
    if kind == 'message':
        return conn.execute(f"{fields} INDEXED BY dialogue_place_message WHERE {_BY_MESSAGE} AND {_PROVIDER}=? AND "
                            f"{_CHAT}=? AND direction='in' AND {_ACCOUNT}=? AND ({_MESSAGE_KEY})=? LIMIT ?",
                            (*route, _LINK_LIMIT + 1)).fetchall()
    return [*conn.execute(f"{fields} INDEXED BY dialogue_named WHERE stream='chat' AND client_message_id=? AND "
                          f"{_PROVIDER}=? AND {_CHAT}=? AND {_ACCOUNT}=? AND {_INCOMING} LIMIT ?",
                          (name, *route[:3], _LINK_LIMIT + 1)),
            *conn.execute(f"{fields} INDEXED BY dialogue_place_previous WHERE {_BY_PREVIOUS} AND {_PROVIDER}=? "
                          f"AND {_CHAT}=? AND {_ACCOUNT}=? AND ({_PREVIOUS})=? LIMIT ?", (*route, _LINK_LIMIT + 1))]


def _linked_versions(conn, row, seq, cache):
    """Resolve one message across its rooms: its events, all their tied names and whether the addressed read was whole."""
    here, message, names = _told(row)
    if (here, seq) in cache:
        return cache[here, seq]
    events, seen = {seq: (row, message, names)}, set()
    while names - seen and len(seen) < _LINK_LIMIT and len(events) <= _LINK_LIMIT:
        key = min(names - seen)
        seen.add(key)
        for record in _indexed_versions(conn, here, key):
            at = record['seq']
            if at in events:
                continue
            event = dialogue_store.decode(dialogue_store.body_text(record))
            there, message, tied = _told(event)
            if here == there and key in tied:
                events[at] = event, message, tied
                names = names | tied
    whole = not (names - seen) and len(events) <= _LINK_LIMIT
    if whole:
        for at in events:
            cache[here, at] = events, names, whole
    return events, names, whole


def _moment(text):
    from ouroboros.presence_history import instant

    return instant(text) or datetime.min.replace(tzinfo=timezone.utc)


def _telegram_number(transport):
    from ouroboros.presence_history import SOURCE_ORDER_LIMIT

    if str(transport.get('provider')).casefold() != 'telegram':
        return -1
    ident = _id((transport.get('message') or {}).get('message_id'))
    if re.fullmatch('[0-9]{1,16}', ident) and 0 < (number := int(ident)) < SOURCE_ORDER_LIMIT:
        return number
    return -1


def writing_key(row):
    """Send time and order for a citation (None and -1 when unknown). Keep the immutable block first. Older Telegram
    events can have only epoch seconds and a message number. The room and its index keep using ``reading_key``."""
    from ouroboros.presence_history import instant, source_order_block

    kept = row.get('source_order') if isinstance(row.get('source_order'), dict) else {}
    transport, received = row['transport'], dialogue_store.facts(row)['ts']
    message = transport.get('message') or {}
    block = source_order_block(message, received=received) or {}
    sent = kept.get('time') or block.get('time')
    order = kept.get('order') if kept.get('order') is not None else block.get('order')
    if str(transport.get('provider')).casefold() == 'telegram':
        epoch = message.get('sent_at_epoch')
        if not sent and not message.get('sent_at') and type(epoch) is int and 0 < epoch < 253402300800:
            # UTC through year 9999, independent of platform time_t.
            original = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=epoch)
            if (receipt := instant(received)) and original <= receipt:
                sent = original.isoformat()
    return sent, order if order is not None else _telegram_number(transport)


def names_author(message):
    """An original, even when the connector first saw it already edited. A change can name an editor instead."""
    from ouroboros.place_intake import observed_change
    from ouroboros.presence_message_facts import rewrites

    return not (observed_change(message) or rewrites(message, dated=False) or reaction_fact(message))


def _original(events):
    from ouroboros.presence_history import instant

    candidates = ((bool(instant(message.get('edited_at'))), _moment(writing_key(event)[0] or event.get('ts')), at, event)
                  for at, (event, message, _) in events.items() if names_author(message))
    return min(candidates, default=(None, None, None, None))[-2:]


def _version(event, at, message):
    """``(deleted, changed, when it was written, coordinate, words, whether that change is told for sure)``; None for an event
    that writes no words: a gesture, a change of state."""
    from ouroboros.place_intake import observed_change
    from ouroboros.presence_history import instant
    from ouroboros.presence_message_facts import deletes, rewrites

    words, edited = str(event.get('text') or '').strip(), instant(message.get('edited_at'))
    if not (words or rewrites(message)) and (observed_change(message) or reaction_fact(message)):
        return None
    gone, sure = deletes(message), bool(edited or message.get('previous_source_event_id') or message.get('event_kind') == 'edit')
    changed, sent = sure or rewrites(message), instant(writing_key(event)[0])
    received = _moment(dialogue_store.facts(event)['ts'])
    # A known edit clock outranks receipt, and only a known original clock can bound it below.
    when = (edited or received) if changed else (sent or received)
    if changed and sent:
        when = max(when, sent)
    return gone, changed, when, at, words, sure or gone or not changed


def _revision_keys(keys, events, originals):
    """Order keys only: an original and any exact named predecessor must sort before their revision.

    Walk successors first to put a delayed predecessor at its earliest successor's sort position.
    When that happens the predecessor gets a lower rank at that position. Unrelated rows retain their order.
    """
    from graphlib import CycleError, TopologicalSorter

    named, ambiguous = {}, set()
    for at, (row, _, _) in events.items():
        if name := _id(row.get('client_message_id')):
            if name in named:
                ambiguous.add(name)
            named[name] = at
    successors = {at: [] for at in keys}
    for at in keys:
        previous = _id(events[at][1].get('previous_source_event_id'))
        prior = named.get(previous) if previous not in ambiguous else None
        for before in {originals.get(at), prior}:
            if before in keys and before != at:
                successors[before].append(at)
    ordered = TopologicalSorter(successors)
    try:
        ordered.prepare()
    except CycleError:
        pass  # the sortable part remains available; the conflicting rows keep expressly uncertain positions
    positions = {}
    while ready := ordered.get_ready():
        for at in ready:
            position = keys[at], 0, at
            for after in successors[at]:
                key, rank, _ = positions[after]
                position = min(position, (key, rank - 1, at))
            positions[at] = position
        ordered.done(*ready)
    return positions


def message_now(root, row, seq, cache=None, linked=None):
    """What its chat stored of this place row's message since it was sent: ``(now, words, original, names)``. ``now``: the event
    that wrote the words standing now (a copy of them after it did not); ``words``: those words, None once deleted;
    ``original``: the event of the message as it was sent, None where only later ones were stored (whoever changes a message
    is not its author); ``names``: the exact message and event names in the linked revisions. None for a row of no place.

    Its events name it by the provider's id, or each other by ``previous_source_event_id``. A deletion stands; otherwise,
    revisions follow their predecessors, then clocks rank unrelated versions. No version: a
    gesture, a change of state without words, and an undated change to words the original or a dated change had, unless it
    names the event it revises (a link's preview). A thread is not part of a message's provider identity. ``linked``: these, read."""
    if not _told(row)[0]:
        return None
    if linked is None:
        if not _address_indexes(root):
            recent = _recent_versions(root, row, seq)
            if recent is None:
                raise AddressIndexesPending("The message's standing words are unverified until maintenance builds "
                                            "the store's index of messages")
            linked = recent[0]
    with dialogue_store.transaction(root, write=False) as conn:
        events, names, whole = linked or _linked_versions(conn, row, seq, {} if cache is None else cache)
    if not whole:
        raise RevisionReadBound('The linked message revisions exceed the addressed read bound')
    first, original = _original(events)
    versions = {at: value for at, (event, message, _) in events.items() if (value := _version(event, at, message))}
    keys = {at: version[:4] for at, version in versions.items()}
    positions = _revision_keys(keys, events, {at: first for at, version in versions.items() if version[1]})
    deleted = any(version[0] for version in versions.values())
    if not deleted and positions.keys() != keys.keys():
        raise store.StoreError('Cyclic linked message revisions')
    said = {words for *_, words, sure in versions.values() if sure}
    selected = [at for at, v in versions.items() if v[0] == deleted and (v[5] or v[4] not in said)]
    versions = [versions[at] for at in sorted(selected, key=lambda at: positions.get(at, (keys[at], 0, at)))]
    if not versions:
        return None
    *_, standing = (list(run) for _, run in groupby(versions, lambda version: (version[0], version[4])))
    gone, _changed, _when, at, words, _sure = standing[0]
    return events[at][0], None if gone else words, original, names


def _chat_since(root, row, here, since):
    """``({coordinate: event}, whole)``: this conversation's arrivals since ``since``, under every place that covers it (one
    connected later than another takes its new events); ``whole`` False where a bound left the oldest unread."""
    from ouroboros.places import account_in_place_scope, place_rows, row_place_id

    provider, account, conversation = here
    places = {row_place_id(row)} | {place.place_id for place in place_rows(root).values() if place.provider == provider
                                    and place.conversation_id in ('', conversation) and account_in_place_scope(place, account)}
    events, whole = {}, True
    with dialogue_store.transaction(root, write=False) as conn:
        for place_id in places:
            floor = conn.execute(_CHAT_FLOOR, (place_id, since, CHAT_SCAN_CAP)).fetchone()
            stored = conn.execute(_CHAT_SINCE, (place_id, floor[0] if floor else since, conversation, CHAT_ROW_CAP + 1)).fetchall()
            whole = whole and not floor and len(stored) <= CHAT_ROW_CAP
            events.update((record['seq'], dialogue_store.decode(dialogue_store.body_text(record))) for record in stored[:CHAT_ROW_CAP])
    return events, whole


def _later_position(message, changed, provider_time, place, when, anchor, sent, order):
    """Order originals by provider number if a clock is missing or tied; a change has its own clock."""
    from ouroboros.presence_history import instant

    sent_at = _moment(sent)
    if not changed and (not sent or not provider_time or when == sent_at):
        if min(order, place) >= 0:
            return place >= order, place == order
        if provider_time and sent:
            return True, True
    if sent:
        if not (instant(message.get('edited_at')) if changed else provider_time):
            return when >= sent_at, True  # receipt is an upper bound, not a send or edit time
        return when >= sent_at, False
    if (instant(message.get('edited_at')) if changed else provider_time) and when >= _moment(anchor['ts']):
        return True, False
    return True, True


def _undated_positions(events, chronology, positions):
    """A display key only. A later numbered neighbour can put an earlier word before its own delayed receipt,
    even when neither has a send clock. Propagate a known edit's upper bound to those neighbours too."""
    ordered = sorted((place, at) for at, (time, place) in chronology.items()
                     if place >= 0 and names_author(events[at][1]))
    upper = datetime.max.replace(tzinfo=timezone.utc)
    for _, at in reversed(ordered):
        if sent := chronology[at][0]:
            upper = _moment(sent)
        else:
            upper = positions[at] = min(upper, positions.get(at) or _moment(events[at][0].get('ts')))
    return positions


def later_in_chat(root, row, cache=None):
    """The events of this place row's chat written since its message, in the order they were written: ``(events, whole)``,
    ``whole`` False where the chat could not be read back to that message. Each item holds:
    what sorts it (the time it was written, the provider's order within one second); the row; the names that tie it to its
    message; ``"in that thread"`` for the shown message's thread or the one opened under it, ``"in that chat's flow"`` (a
    connector may give each post of a flow a thread of its own, named by the post), "" for another thread; and whether it
    changes or deletes a message, its linked original and whether that read reached a bound, and whether its
    placement relative to the selected message is uncertain. The shown message's own versions and gestures are left out."""
    here, message, names = _told(row)
    if not here or not _dialogue_indexes(root):
        return [], True
    said, order = writing_key(row)
    stored, whole = _chat_since(root, row, here, said or '')
    events = {at: (event, *facts[1:]) for at, event in stored.items() if (facts := _told(event))[0] == here}
    by_name = {}
    for at, (_, _, tied) in events.items():
        for name in tied:
            by_name.setdefault(name, []).append(at)
    own, _ = _about(events, by_name, names)
    threads = {str(row['transport'].get('thread_id') or ''), _id(message.get('message_id'))} - {''}
    chronology = {at: writing_key(event) for at, (event, *_) in events.items()}
    if order < 0 and _id(message.get('previous_source_event_id')):
        # A version without a number can still name its original. Never borrow an editor's order.
        orders = {chronology[at][1] for at in own if names_author(events[at][1])} - {-1}
        if len(orders) == 1:
            order, = orders
    cache, remaining, later = {} if cache is None else cache, _LINK_LIMIT, {}
    originals, keys, positions = {}, {}, {}
    indexed = _address_indexes_ready(root)  # the linked read seeks the store's index of messages; where it is not
    # built (a large store's first citation, #6221), a change's versions stay unread rather than build under the lock
    with dialogue_store.transaction(root, write=False) as conn:
        for at, (event, message, tied) in events.items():
            if not (version := _version(event, at, message)):
                continue
            _gone, changed, when, *_ = version
            time, place = chronology[at]
            keys[at] = (when, changed, place, at)
            include, uncertain = _later_position(message, changed, time, place, when, row, said, order)
            if at in own or not include:
                continue
            if changed:
                existing = (here, at) in cache
                revisions, tied, linked = (_linked_versions(conn, event, at, cache) if indexed and (existing or remaining)
                                           else ({}, tied, False))
                remaining -= int(not existing and remaining > 0)
                if not linked:
                    loaded, tied = _about(events, by_name, tied)
                    revisions = {**revisions, **loaded}
                first, original = _original(revisions)
                if names & tied:  # an exact link outside the chat window can still identify the selected message
                    continue
                originals[at] = first
                if first in chronology and not chronology[first][0]:
                    positions[first] = min(when, positions.get(first) or _moment(original['ts']))
            else:
                original, linked = None, True
            thread = str(event['transport'].get('thread_id') or '')
            where = "in that thread" if thread in threads else "in that chat's flow" if thread in ('', _id(message.get('message_id'))) else ""
            later[at] = event, tied, where, changed, original, linked, uncertain
    for at, position in _undated_positions(events, chronology, positions).items():
        if at in keys and not keys[at][1]:
            keys[at] = (position, *keys[at][1:])
    ranked = _revision_keys(keys, events, originals)
    return sorted((ranked.get(at, (keys[at], 0, at)), *details[:-1], details[-1] or at not in ranked)
                  for at, details in later.items()), whole


def _shared_numbers(provider, room, event):
    if provider == 'slack':  # a Slack channel has the same message timestamps when heard through another connection
        return room.startswith(('C', 'G'))
    if provider == 'telegram':
        kind = (event['transport'].get('conversation') or {}).get('chat_type')
        return kind in ('supergroup', 'channel') or not kind and bool(re.fullmatch(r'-[1-9]\d{12,15}', room))
    return False


def _receipt_mark(receipt, speech, event, *, linked_name=False):
    """True for a proved post/revision, text for an ambiguous replacement, False for an unrelated effect."""
    from ouroboros.presence_history import instant
    from ouroboros.presence_message_facts import rewrites

    message = event['transport'].get('message') or {}
    replacement = next((receipt[key] for key in ('replacement_text', 'replacement_caption')
                        if isinstance(receipt.get(key), str)), None)
    if replacement is not None:
        if not rewrites(message) and not message.get('previous_source_event_id'):
            return False  # a replacement writes a revision, not the post it targets
        at, edited = (instant(item.get('edited_at')) for item in (receipt, message))
        if at and edited:  # A chat can drop formatting; only the same time AND words identify the revision.
            return at == edited and (replacement == event.get('text') or
                                     'a delivery receipt has this edit time but different words')
        return (replacement == event.get('text') and
                'a delivery receipt may be for this revision; it does not identify the revision it changed')
    if linked_name:
        return False  # only a replacement receipt can identify this specific revision by an alias
    if isinstance(gesture := receipt.get('reaction'), dict):
        target = _id(gesture['target'].get('message_id')) if isinstance(gesture.get('target'), dict) else ''
        target = target or _id(receipt.get('target_message_id'))
        return bool(str(speech or '').strip() and target and target != _id(message.get('message_id')))
    return receipt.get('kind') != 'operation'


def _receipt_names(event, linked):
    """A post has its own id; a replacement may name the earlier id even if the edit has a new one."""
    message = event['transport'].get('message') or {}
    name = _id(message.get('message_id'))
    aliases = {alias for kind, alias in linked if kind == 'message'} if _id(message.get('previous_source_event_id')) else set()
    return name, aliases | ({name} if name else set())


def receipt_authorship(provider, account, room, event, names, receipts):
    """What the supplied receipts in this chat prove about one event, without opening any store."""
    name, ids = names
    shared = _shared_numbers(provider, room, event)
    marks = [_receipt_mark(receipt, speech, event, linked_name=ident != name)
             for ident in sorted(ids) for sender, receipt, speech in receipts.get(ident, ())
             if shared or sender == account]
    return True if True in marks else next((mark for mark in marks if mark), False)


def another_hand(root, events, posts=None):
    """One answer per ``(event, linked names)``: True a proved other writer, False no such evidence, or the reason it is unknown.

    Receipt identity is provider/chat/message, account too unless the provider shares numbering in this chat. A row older
    than its declared ``transport.facts`` can take ``from_bot`` only from a settlement that names this same event. ``posts``: those receipts, read."""
    from ouroboros.presence_message_facts import posted_via_app
    if not events:
        return []
    gap = ""
    if posts is None and not _address_indexes(root):
        posts, gap = _my_receipts_since(root, events)
        if posts is None:
            posts = []  # the chat cannot tell: no receipt read at all; ``gap`` marks every event unverified
    provider, account, room = (str(events[0][0]['transport'].get(key) or '') for key in ('provider', 'account_id', 'conversation_id'))
    provider = provider.lower()
    names = [_receipt_names(event, linked) for event, linked in events]
    lookup = sorted(set().union(*(ids for _, ids in names)))
    older = [event['task_id'] for event, _ in events if 'facts' not in event['transport'] and event.get('task_id')
             and event.get('presence_event_identity')]
    receipts = {}
    with dialogue_store.transaction(root, write=False) as conn:
        found = conn.execute(_MY_POSTS, (provider, room, json.dumps(lookup), CHAT_SCAN_CAP + 1)).fetchall() if posts is None else posts
        # As in require_imported: a permanently skipped line never becomes a row; pending segments can.
        incomplete = dialogue_store._unimported(conn, root, 'chat', 0, dialogue_store._bound(None))
        gap = (gap or ('retained chat history is incomplete; absence of a send receipt is unverified' if incomplete else
                       'the delivery receipt lookup reached its bound' if len(found) > CHAT_SCAN_CAP else ''))
        for ident, sender, receipt, speech in found[:CHAT_SCAN_CAP]:
            receipts.setdefault(ident, []).append((sender, json.loads(receipt), speech))
        bots = {identity for identity, in conn.execute(_BOT_HEARD, (json.dumps(older),))} if older else set()
    if older:
        with store.open_store(root, write=False) as txn:
            bots.update(identity for identity, in txn.conn.execute(_BOT_TURNS, (json.dumps(older),)))
    return [True if (identity := event.get('presence_event_identity')) and identity in bots and not posted_via_app(event)
            else receipt_authorship(provider, account, room, event, keys, receipts) or gap or False
            for (event, _), keys in zip(events, names)]


def _my_receipts_since(root, events):
    """My receipts for these events' message ids, read from the chat itself in windows while the store's index of
    messages is unbuilt (``place_message_recent._my_posts``); ``(None, reason)`` where the chat cannot tell: no event
    tells when it was sent, or more receipts of mine lie between then and now than one read reaches."""
    from ouroboros import place_message_recent
    from ouroboros.presence_history import instant
    provider, account, room = (str(events[0][0]['transport'].get(key) or '')
                               for key in ('provider', 'account_id', 'conversation_id'))
    lookup = sorted(set().union(*(_receipt_names(event, linked)[1] for event, linked in events)))
    sent = min((when for when in (instant(writing_key(event)[0] or event.get('ts')) for event, _ in events) if when),
               default=None)
    if sent is None:
        return None, "no event of this message tells when it was sent, so the chat cannot place my receipts"
    with dialogue_store.transaction(root, write=False) as conn:
        posts = place_message_recent._my_posts(conn, (provider.lower(), account, room),
                                              (sent - place_message_recent._CLOCKS).isoformat(), lookup)
    return ((posts, "") if posts is not None else
            (None, "more receipts of mine lie between the message and now than one read reaches"))


def heard_attention(root, seqs):
    """``{seq: place_attention}`` of these chat rows' heard decisions from their dedup records, in one read transaction
    (batched under SQLite's parameter floor), decoded after it closes. A row without one is absent from the answer:
    undecided, or a focus started (its task says so), never inferred."""
    seqs, retained = sorted({int(seq) for seq in seqs}), []
    if not seqs:
        return {}
    with dialogue_store.transaction(root, write=False) as conn:
        for start in range(0, len(seqs), 500):
            batch = seqs[start:start + 500]
            retained += conn.execute("SELECT seq,dispatch_input FROM dialogue WHERE stream='chat' AND seq IN ("
                                     + ','.join('?' for _ in batch) + ')', batch).fetchall()
    heard = {row['seq']: json.loads(row['dispatch_input'] or '{}').get('place_attention') for row in retained}
    return {seq: facts for seq, facts in heard.items() if isinstance(facts, dict) and facts.get('decision') == 'heard'}


def record_heard(root, task, event, reason, *, captured_task_id=None, recipient=''):
    from ouroboros.presence_runner import _stored_turn, presence_result_from_stored
    from dataclasses import replace
    identity = task['metadata']['presence_event_identity']
    arrival_id = captured_task_id or task['id']
    with intake_lock(root, event.conversation_key):
        # A certified retry has a new physical id, but custody still belongs to
        # that attempt while the immutable arrival keeps its original id.
        stored = _stored_turn(root, task['id'], identity)
        if stored:
            if stored.get('status') not in {'completed', 'failed'}:
                return None  # admitted custody is never overwritten by an attention decision
            return replace(presence_result_from_stored(stored, task['id']), continuation_version=event.continuation_version)
        with dialogue_store.transaction(root, write=True) as conn:
            row = _record(conn, arrival_id)
            if row is None or dialogue_store.decode(row['body']).get('presence_event_identity') != identity:
                raise ValueError('Place attention requires its captured event')
            facts = json.loads(row['dispatch_input'] or '{}')
            facts.setdefault('place_attention', {'decision': 'heard', 'reason': reason,
                             'facts': list(event.facts or ()),
                             'delivery_reporting_version': event.delivery_reporting_version,
                             **({'recipient': recipient} if recipient else {})})
            conn.execute("UPDATE dialogue SET dispatch_input=? WHERE stream='chat' AND seq=?",
                         (json.dumps(facts), row['seq']))
        return heard_replay(root, arrival_id, identity, event.continuation_version)


def arrival_recipient(root, captured_task_id):
    """Who holds this arrival (``place_recipient`` on its dedup record), else ``{}``: one source, one holder."""
    with dialogue_store.transaction(root, write=False) as conn:
        row = _record(conn, captured_task_id)
    return (json.loads(row['dispatch_input'] or '{}').get('place_recipient') or {}) if row is not None else {}


def pin_recipient(root, captured_task_id, conversation_key, pin, *, expect, admit=None):
    """Compare-and-set the holder after acquiring intake and dialogue locks; None means admission refused.

    The caller holds its mailbox lock. Check admission after all potentially blocking acquisition,
    before the first claim or a retry: a final close may have timed out while capture held intake.
    Each arrival has one holder, pinned on its room row before any mail is appended: a lost answer or a
    crash keeps the claimed holder, so a retry goes to it alone; a pre-claim refusal changes nothing.
    """
    with intake_lock(root, conversation_key), dialogue_store.transaction(root, write=True) as conn:
        row = _record(conn, captured_task_id)
        if row is None:
            raise ValueError('An arrival holder requires its captured event')
        facts = json.loads(row['dispatch_input'] or '{}')
        current = facts.get('place_recipient') or {}
        if admit is not None and not admit():
            return None
        if current != (expect or {}) or current == pin:
            return current
        if pin:
            facts['place_recipient'] = pin
        else:
            facts.pop('place_recipient', None)
        conn.execute("UPDATE dialogue SET dispatch_input=? WHERE stream='chat' AND seq=?", (json.dumps(facts), row['seq']))
        return pin or {}


def retain_focus_source(root, task_id, *, named=None):
    """The context source of an admitted focus, or of an arrival whose author's mail leaves facts out
    (``place_intake.offer_to_author``); heard-only arrivals name none. It is the arrival's own row, by its exact
    address (``chat_chain.context_address``); an arrival that retained a blob before keeps it. Returns the reference.

    The mark lives in the existing dedup record, so source row bytes and byte coordinates stay
    unchanged; dialogue_store projects it as the row's address for every row reader.
    Caller holds intake_lock through this operation (and a focus's running-task write). ``named``: the event's chat and
    id, by which its row is found when its place was connected while it waited: the row has the first place's task id."""
    with dialogue_store.transaction(root, write=False) as conn:
        row = _record(conn, task_id) or named and dialogue_store._existing_named(conn, *named)
    if row is None:
        raise ValueError('Focus requires its captured event')
    body = dialogue_store.decode(row['body'])
    held = body.get('context_source_ref') or json.loads(row['dispatch_input'] or '{}').get('place_context_source_ref')
    if held and held != chat_chain.ROW_CONTEXT:
        return held
    if not held:
        with dialogue_store.transaction(root, write=True) as conn:
            conn.execute("UPDATE dialogue SET dispatch_input=json_set(COALESCE(dispatch_input,'{}'), "
                         "'$.place_context_source_ref',json(?)) WHERE stream='chat' AND seq=?",
                         (json.dumps(chat_chain.ROW_CONTEXT), row['seq']))
    return chat_chain.context_address(body)


def _dialogue_indexes(root):
    if not dialogue_store.present(root):
        return False
    with dialogue_store.transaction(root, write=False) as conn:
        found = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index' AND name IN "
                                          "('dialogue_place_rooms','dialogue_place_recent','dialogue_place_imported',"
                                          "'dialogue_room_reading')")}
    if len(found) != 4:
        # One-time index build for room readers, including imported rows a store cutover brought back.
        with dialogue_store.transaction(root, write=True) as conn:
            conn.execute(f"CREATE INDEX IF NOT EXISTS dialogue_place_rooms ON dialogue({_PLACE},chat_id,seq DESC) WHERE {_ARRIVAL}")
            conn.execute(f"CREATE INDEX IF NOT EXISTS dialogue_place_recent ON dialogue({_PLACE},ts DESC) WHERE {_ARRIVAL}")
            conn.execute(f"CREATE INDEX IF NOT EXISTS dialogue_place_imported ON dialogue(chat_id,ts,seq) WHERE {_IMPORTED}")
            conn.execute(f"CREATE INDEX IF NOT EXISTS dialogue_room_reading ON dialogue(stream,chat_id,{READING_TIME},"
                         f"{READING_ORDER},seq) WHERE stream='chat'")
    return True


def holds_history_import(root, chat_id):
    """Whether a room holds imported earlier messages: one seek of their partial index.

    Its room then reads chronologically (``gateway.history_chronology.ChronologicalSource``), which
    seeks ``dialogue_room_reading``: this endpoint read builds the indexes first, as place reads do.
    """
    return _dialogue_indexes(root) and int(chat_id) in history_import_rooms(root, (chat_id,))


def history_import_rooms(root, chat_ids):
    """The rooms among ``chat_ids`` holding imported earlier messages, in one read that writes nothing:
    a seek per room. Until an import or a place read has built their index (``_dialogue_indexes``; a
    store cutover leaves it unbuilt) the store's place arrivals are walked by kind instead, never
    answering "none" for want of an index.

    A fact of the room, whichever of its rows a reader selected: memory reads these rooms by time
    as their endpoint does (``dialogue_provenance.in_reading_order``). Main (1, or no chat id)
    never reads by time; its reads leave arrivals out.
    """
    chats = {int(chat) for chat in chat_ids if chat is not None} - {1}
    if not chats or not dialogue_store.present(root):
        return set()
    with dialogue_store.transaction(root, write=False) as conn:
        return import_rooms_in(conn, chats)


def import_rooms_in(conn, chat_ids):
    """``history_import_rooms`` inside a caller's read transaction (one snapshot with the caller's own reads)."""
    chats = sorted({int(chat) for chat in chat_ids if chat is not None} - {1})
    if not chats:
        return set()
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='index' AND name='dialogue_place_imported'").fetchone():
        return {chat for chat in chats if conn.execute(f"SELECT 1 FROM dialogue INDEXED BY dialogue_place_imported "
                                                       f"WHERE {_IMPORTED} AND chat_id=? LIMIT 1", (chat,)).fetchone()}
    held = {row[0] for row in conn.execute(
        f"SELECT DISTINCT chat_id FROM dialogue INDEXED BY dialogue_kind WHERE {_IMPORTED}")}
    return set(chats) & held


def _open_counts(root, places):
    """``{place id: {room: open focuses}}`` of ``places`` (each over its own and its legacy bindings): one aggregate
    over indexed nonterminal focuses for them all, never task-document loads; None while the store is unknown."""
    if not (Path(root) / store.STORE_REL).exists() or store.migrating(root):
        return None
    with store.open_store(root, write=False) as txn:
        exists = txn.conn.execute("SELECT 1 FROM sqlite_master WHERE name='tasks_place_open'").fetchone()
    if not exists:
        with store.open_store(root, write=True) as txn:
            txn.conn.execute(f"CREATE INDEX IF NOT EXISTS tasks_place_open ON tasks(presence_binding_id,task_id) WHERE {_OPEN}")
    owners, counts = {}, {place.place_id: {} for place in places}
    for place in places:
        for binding in dict.fromkeys((place.place_id, *place.legacy_binding_ids)):
            owners.setdefault(binding, []).append(place.place_id)
    with store.open_store(root, write=False) as txn:
        rows = txn.conn.execute(
            "SELECT t.presence_binding_id AS binding,json_extract(b.body,'$.chat_id') AS room,COUNT(*) AS count "
            "FROM tasks t INDEXED BY tasks_place_open JOIN task_bodies b ON b.task_id=t.task_id WHERE " + _OPEN +
            " AND t.presence_binding_id IN (SELECT value FROM json_each(?)) "
            "AND json_extract(b.body,'$.metadata.wake_cause')='focus' "
            "AND COALESCE(t.parent_task_id,'')='' GROUP BY binding,room", (json.dumps(list(owners)),)).fetchall()
    for row in rows:
        if row['room'] is not None:
            for place_id in owners[row['binding']]:
                held = counts[place_id]
                held[int(row['room'])] = held.get(int(row['room']), 0) + int(row['count'])
    return counts


def _room_details(latest):
    """The room's words from its latest captured arrival; a missing title/name stays null."""
    transport = dialogue_store.decode(latest['body']).get('transport') or {}
    if not isinstance(transport, dict):
        transport = {}
    conversation = transport.get('conversation') or {}
    if not isinstance(conversation, dict):
        conversation = {}
    label = conversation.get('title') or conversation.get('name')
    return {'label': label if isinstance(label, str) else None, 'last_at': str(latest['ts'] or ''),
            'conversation_id': str(transport.get('conversation_id') or ''),
            'thread_id': str(transport.get('thread_id') or '')}


def _room_entry(chat_id, counts):
    """A room's index entry: its open focus count, None while the counts are unknown."""
    return {'room_chat_id': chat_id, 'unanswered_count': None if counts is None else counts.get(chat_id, 0),
            'address': f'chat:{chat_id}'}


def room_index(root, place, *, details=False):
    """One place's index entries (the views of a list read them through ``place_facts``). ``details`` is the
    owner's rooms read: the room's latest arrival by time, one seek per room (and, in a room holding
    imported messages, a walk of its time index down to the newest one, past only the room's
    own non-arrival rows), the body decoded after the transaction closes."""
    if not _dialogue_indexes(root):
        return []
    counts = _open_counts(root, [place])
    counts = None if counts is None else counts[place.place_id]
    rooms, latest = [], []
    # A loose index scan: one seek per captured room, independent of arrival
    # history size. A busy room with a million heard rows still takes one seek.
    with dialogue_store.transaction(root, write=False) as conn:
        for last in _place_rooms(conn, place.place_id):
            rooms.append(_room_entry(last, counts))
            if details:
                # Imported earlier messages are stored after the live ones they precede, so the
                # room's latest by time is its newest import or a live arrival above it in time.
                imported = conn.execute(f"SELECT body,ts FROM dialogue INDEXED BY dialogue_place_imported WHERE {_IMPORTED} "
                                        f"AND chat_id=? AND {_PLACE}=? ORDER BY ts DESC LIMIT 1",
                                        (last, place.place_id)).fetchone()
                if imported is None:
                    latest.append(conn.execute(f"SELECT body,ts FROM dialogue INDEXED BY dialogue_place_rooms WHERE {_ARRIVAL} "
                                               f"AND {_PLACE}=? AND chat_id=? ORDER BY seq DESC LIMIT 1",
                                               (place.place_id, last)).fetchone())
                else:
                    latest.append(conn.execute(f"SELECT body,ts FROM dialogue INDEXED BY dialogue_room_ts WHERE {_ARRIVAL} "
                                               f"AND chat_id=? AND ts>? AND {_PLACE}=? ORDER BY ts DESC LIMIT 1",
                                               (last, imported['ts'], place.place_id)).fetchone() or imported)
    for room, row in zip(rooms, latest):
        room.update(_room_details(row))
    return rooms


def place_facts(root, places, *, full=True):
    """What place views read from the stores, for all of ``places`` in one read of the open focuses and one dialogue
    transaction (a place's own reads took ten transactions): ``{place_id: facts}`` with ``rooms`` (``room_index``
    entries; None when that place's room read failed, logged), and for the owner's ``full`` view ``unanswered``,
    ``last_activity_at`` and ``account_candidates``. A brief list stays readable when its stores are not; a full one
    raises with them. No place, no read."""
    places = list(places)
    facts = {place.place_id: {'rooms': None} for place in places}
    if not places:
        return facts
    try:
        if not _dialogue_indexes(root):
            for fact in facts.values():
                fact['rooms'] = []
                if full:
                    fact.update(unanswered=0, last_activity_at='', account_candidates=[])
            return facts
        counts = _open_counts(root, places)
        with dialogue_store.transaction(root, write=False) as conn:
            for place in places:
                fact, held = facts[place.place_id], None if counts is None else counts[place.place_id]
                try:
                    fact['rooms'] = [_room_entry(last, held) for last in _place_rooms(conn, place.place_id)]
                except Exception:
                    logging.getLogger(__name__).warning("Place room index unavailable for %s", place.place_id,
                                                        exc_info=True)
                if full:
                    newest = conn.execute(_NEWEST, (place.place_id,)).fetchone()
                    fact.update(unanswered=None if held is None or fact['rooms'] is None else sum(held.values()),
                                last_activity_at=newest[0] if newest else '',
                                account_candidates=_people(conn.execute(_CANDIDATES, (place.place_id,)).fetchall()))
    except Exception:
        if full:
            raise
        logging.getLogger(__name__).warning("Place room index unavailable for %s",
                                            ", ".join(place.place_id for place in places), exc_info=True)
    return facts


def newest_arrivals(root, place_ids, *, before=""):
    """``{place_id: ts}`` of each place's newest arrival stamped before ``before`` (any, when empty), one seek of
    ``dialogue_place_recent`` each, in one read; a place with none is absent."""
    place_ids = list(dict.fromkeys(str(place_id) for place_id in place_ids))
    if not place_ids or not _dialogue_indexes(root):
        return {}
    with dialogue_store.transaction(root, write=False) as conn:
        found = {place_id: conn.execute(_NEWEST_BEFORE, (place_id, before)).fetchone() if before
                 else conn.execute(_NEWEST, (place_id,)).fetchone() for place_id in place_ids}
    return {place_id: row[0] for place_id, row in found.items() if row}


def recent_identity(root, place_id, account_id=""):
    """First valid credential declaration among the place's newest 50 captured arrivals (of one account when the call
    names it); None when nothing was declared there or the room cannot be read."""
    from ouroboros.places import validate_presence_identity

    try:
        if not _dialogue_indexes(root):
            return None
        with dialogue_store.transaction(root, write=False) as conn:
            # The window is the place's newest 50 arrivals whoever wrote them; a named account is picked out of it
            # after the transaction, so the read never walks further back for a quiet account.
            rows = conn.execute(f"SELECT json_type(body,'$.transport.identity'), json_extract(body,'$.transport.identity'), "
                                f"json_extract(body,'$.transport.account_id') FROM dialogue INDEXED BY dialogue_place_recent "
                                f"WHERE {_ARRIVAL} AND {_PLACE}=? ORDER BY ts DESC LIMIT 50", (place_id,)).fetchall()
    except (store.StoreError, OSError) as exc:
        # A supplementary fact: an own wake or a Safety check goes on without it rather than failing on the store.
        logging.getLogger(__name__).warning("Captured identity unavailable for %s: %s", place_id, exc)
        return None
    for kind, declared, account in rows:
        # json_extract hands back a stored string unquoted and a number natively: only a stored object is a declaration.
        if kind != 'object' or (account_id and account != account_id):
            continue
        try:
            return validate_presence_identity(json.loads(declared))
        except ValueError:
            continue
    return None


def account_candidates(root, place_id):
    """At most 20 people from the newest 50 arrivals: one index seek + 50 rows (one place's read of what
    ``place_facts`` reads for a list of views, with the same statement and filter).

    This is a recent UI suggestion, never owner identity evidence or a history
    scan. It uses the existing place/time index and stores no second actor list.
    Program actors and the connected account's own imported messages suggest no person; nor does a reaction's
    chat or anonymous aggregate actor.
    """
    if not _dialogue_indexes(root):
        return []
    with dialogue_store.transaction(root, write=False) as conn:
        rows = conn.execute(_CANDIDATES, (place_id,)).fetchall()
    return _people(rows)


_SINCE = (f"SELECT {_PEOPLE_FIELDS}, "
          "json_extract(body,'$.transport.message.reaction.schema_version') AS reaction, json_extract(body,'$.text') AS text "
          "FROM dialogue INDEXED BY dialogue_place_recent "
          f"WHERE {_ARRIVAL} AND {_PLACE}=? AND ts>=? ORDER BY ts DESC LIMIT ?")
PEOPLE_ROW_CAP = 2000  # per place: a busier week says «at least»


def recent_people(root, place_ids, *, days: int, now: float | None = None, services: dict | None = None) -> dict | None:
    """The people who wrote in these places in the last ``days`` (the switch's preview: «how many people wrote there
    lately»): ``{"by_place": {id: n}, "total": distinct across places, "capped": bool, "capped_places": [id]}``, or
    ``None`` when the index is unreadable. A reaction with no words is no writing (``dialogue_provenance``). ``services`` (place id → its service) keeps the same raw sender id on two services two people. One
    index range per place, at most ``PEOPLE_ROW_CAP`` newest rows each (``capped`` then); the same filter as
    ``account_candidates``: no bots, programs, connected account's own imports, chat or anonymous actor."""
    import time as _time
    from datetime import datetime, timezone

    if not _dialogue_indexes(root):
        return None
    since = datetime.fromtimestamp((now or _time.time()) - days * 86400, timezone.utc).isoformat()
    by_place, everyone, capped_places = {}, set(), []
    with dialogue_store.transaction(root, write=False) as conn:
        for place_id in dict.fromkeys(place_ids):
            rows = conn.execute(_SINCE, (place_id, since, PEOPLE_ROW_CAP)).fetchall()
            if len(rows) >= PEOPLE_ROW_CAP:
                capped_places.append(place_id)
            wrote = [row for row in rows if not (row["reaction"] == 1 and not str(row["text"] or "").strip())]
            people = {person["platform_actor_id"] for person in _people(wrote, limit=None)}
            by_place[place_id] = len(people)
            service = str((services or {}).get(place_id) or "")
            everyone |= {(service, actor) for actor in people}
    return {"by_place": by_place, "total": len(everyone), "capped": bool(capped_places), "capped_places": capped_places}


def _people(rows, limit=20):
    """``account_candidates`` of one place's newest 50 arrival rows (``limit=None``: every person among ``rows``)."""
    people = {}
    for row in rows:
        actor = str(row['actor'] or '')
        if (actor and not row['bot'] and row['origin'] != MACHINE_ORIGIN
                and row['authorship'] != 'platform_account' and actor not in people
                and row['kind'] not in {'chat', 'anonymous'}):
            people[actor] = {'platform_actor_id': actor, 'label': str(row['label'] or actor)}
    return list(people.values())[:limit]
