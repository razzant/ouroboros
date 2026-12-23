"""Attention facts on accepted room rows, and indexed place activity projections.

No event ledger: the existing dialogue dedup record owns the intake decision.
The task store continues to own every focus that actually started.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from itertools import groupby
import json
import logging
from operator import itemgetter
from pathlib import Path
from typing import NamedTuple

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


def _inbound_since(root, rooms, since):
    """``(coordinate, row)`` of each inbound row of ``rooms`` stored since ``since``, decoded one by one."""
    with dialogue_store.transaction(root, write=False) as conn:
        for record in conn.execute("SELECT stream,seq,length,body FROM dialogue INDEXED BY dialogue_room_ts WHERE stream='chat' AND "
                                   "chat_id IN (SELECT value FROM json_each(?)) AND ts>=? AND direction='in'",
                                   (json.dumps(sorted(rooms)), since)):
            yield record['seq'], dialogue_store.decode(dialogue_store.body_text(record))


class Told(NamedTuple):
    """One place message as its chat's stored events tell it: the event that wrote the words standing now, those words
    ("" for a file alone, None once deleted), when they were written, when the message was sent, and its original event
    (None where only later ones were stored: whoever made a change is not the author)."""
    now: dict
    words: str | None
    written: tuple
    sent: tuple
    original: dict | None


def thread_since(root, row, seq, authors=()):
    """The thread of the place row at ``seq`` since its message was sent: ``(mine, others)``. ``mine``: that message, a
    ``Told``; ``others``: those written or changed there after it was sent, oldest first, deleted ones left out. Every
    message with an event by ``authors`` (sender ids), or changed by nobody the connector named, is among them; whose
    words they are is the caller's to judge. ``(None, [])`` for a row of no place.

    An event names its message by the provider's id, or by the earlier event it revises (``previous_source_event_id``).
    Whatever order they came in, a deletion stands, else the change written last (its ``edited_at``, else its arrival),
    else the original. No version: a gesture, a change of state without words, and an undated change to words the original
    or a dated change had, unless it names the event it revises (a link's preview). The thread is this row's, the one its message opens, and the message that
    opened it, which a direct chat keeps in its flow; a change that lost its thread is looked for there and under its
    message's id. What such an author changed is read from its sending on, whoever sent it: that tells whose the message
    is, and whether its words changed at all."""
    from ouroboros.held_note_sources import room_of
    from ouroboros.place_intake import observed_change
    from ouroboros.presence_history import instant
    from ouroboros.presence_message_facts import deletes, exact_route, rewrites

    def told(event):
        """``(conversation, thread, message, its id)`` as an event tells them; no conversation for a row of no place."""
        sent = event.get('transport') if row_provenance(event) == 'place' and isinstance(event.get('transport'), dict) else {}
        *where, thread = exact_route(sent) or ('',)
        message = sent.get('message') or {}
        return where, thread, message, str(message.get('message_id') or '').strip()

    here, thread, _, ident = told(row)
    if not here:
        return None, []
    authors, threads = {'', *map(str, authors)}, {thread, ident or thread}
    since = min(reading_key(row, seq)[0], dialogue_store.facts(row)['ts'])

    def changes(message):
        return rewrites(message) or bool(message.get('previous_source_event_id'))

    def theirs(event):
        actor = event['transport'].get('actor') or {}
        return str(actor.get('platform_actor_id') or actor.get('id') or '').strip() in authors

    def heard(names, since, ids):
        """What bears on ``authors``' words in these threads: their own events, every change, and the messages ``ids``."""
        rooms = {room_of({**row['transport'], 'thread_id': name}) for name in names}
        return {at: event for at, event in _inbound_since(root, rooms, since) if (found := told(event))[0] == here
                and (theirs(event) or changes(found[2]) or found[3] in ids)}

    events = {**heard(threads | {''}, since, {ident}), seq: row}
    events |= heard({told(event)[3] for event in events.values() if told(event)[1] in threads} - threads - {''}, since, {ident})
    if changed := {told(event)[3]: reading_key(event, at)[0] for at, event in events.items() if theirs(event) and changes(told(event)[2])}:
        events |= heard(threads | {''}, min(changed.values()), set(changed))

    def moment(text):
        return instant(text) or datetime.min.replace(tzinfo=timezone.utc)

    versions, known, inside, mine = {}, {}, set(), None  # a message goes by the coordinate of its first event here
    for at, event in sorted(events.items()):
        _, place, message, own = told(event)
        words, revised = str(event.get('text') or '').strip(), str(message.get('previous_source_event_id') or '')
        if not (words or rewrites(message)) and (observed_change(message) or reaction_fact(message)):
            continue
        names = [name for name in (own and (own,), str(event.get('client_message_id') or '')) if name]
        of = next((known[name] for name in (*names, revised) if name in known), at)
        known.update(dict.fromkeys(names, of))
        mine = of if at == seq else mine
        if place in threads or own and own == thread:
            inside.add(of)
        rank, edited = 2 if deletes(message) else int(changes(message)), instant(message.get('edited_at'))
        time, order, _ = reading_key(event, at)
        sent = moment(time), order, at
        # A change is never older than its message, whatever its clock says.
        written = (max(edited or moment(dialogue_store.facts(event)['ts']), sent[0]), float('inf'), at) if rank else sent
        versions.setdefault(of, []).append((rank, written, None if rank == 2 else words, sent, event, rank != 1 or bool(edited or revised)))

    def stands(held):
        had = {words for _, _, words, _, _, dated in held if dated}
        held = sorted((version for version in held if version[5] or version[2] not in had), key=itemgetter(0, 1))
        rank, written, words, _, now, _ = [next(run) for _, run in groupby(held, itemgetter(2))][-1]  # who wrote these words first
        if rank and not written[0].microsecond:  # a change told to the second may be anywhere in it
            written = (written[0].replace(microsecond=999999), *written[1:])
        return Told(now, words, written, min(version[3] for version in held), held[0][4] if held[0][0] == 0 else None)

    if mine is None:
        return None, []
    messages = {of: stands(held) for of, held in versions.items()}
    mine = messages.pop(mine)
    return mine, sorted((said for of, said in messages.items() if of in inside and said.words is not None and said.written > mine.sent),
                        key=lambda said: said.written)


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


def retain_focus_source(root, task_id):
    """The context source of an admitted focus, or of an arrival whose author's mail leaves facts out
    (``place_intake.offer_to_author``); heard-only arrivals name none. It is the arrival's own row, by its exact
    address (``chat_chain.context_address``); an arrival that retained a blob before keeps it. Returns the reference.

    The mark lives in the existing dedup record, so source row bytes and byte coordinates stay
    unchanged; dialogue_store projects it as the row's address for every row reader.
    Caller holds intake_lock through this operation (and a focus's running-task write).
    """
    with dialogue_store.transaction(root, write=False) as conn:
        row = _record(conn, task_id)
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
        # One-time index build, including pre-upgrade captured arrivals and imported rows a
        # store cutover brought back. No body backfill and no second ledger; later reads only
        # seek these B-trees.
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
