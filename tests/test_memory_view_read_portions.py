"""How a read takes its pages never shows in what it read.

A memory view is captured from the dialogue store's addressed reads (``dialogue_store.rows_at`` and
``legacy_candidates_of``, through ``chat_chain.read_by_address``) and its probes; a history page is read by
``chat_chain.reading_tail``. Those reads take their rows a page at a time in one read transaction and parse them once it
closed, and how the pages are held and parsed is the reader's own business: it may change with the memory a read can
spend, never with what the mind sees. This module holds what every such change keeps:

- a read of many coordinates, or of old addresses, answers what each row's own read (``_SELECT``) gives, in coordinate
  order, however they were asked: in any order, twice, or naming what is not there;
- a page taken as its bytes is the UTF-8 of the text the page was read as before, and gives the rows that text and each
  row's own read (``_SELECT``) give: wide characters, a thread held by reference, a source pointer, packed progress;
- a read's lock covers taking its pages' bytes and nothing after; once it closed the pages are parsed in turn, and when
  the next one is, no buffer of a page parsed before it is alive, nor any of that page's records but the last one read;
- rows decode in the order they always did, so of two damaged rows the same one fails, after the same rows, as when a
  read parsed every page at once, and a winner whose row is gone fails after the rows before it;
- however a read groups its coordinates into pages, a page past SQLite's length limit is taken again in halves in the
  same read and every other page as before, so it answers the same; one row past it, a page refused for another reason
  and a read that lost its transaction fail (``StoreLost``);
- every coordinate of one read is read in one state of the store: a source pointer another connection rewrites between
  two of its pages, or once it closed, answers as it stood when the read began, in either journal;
- each role's view, a Presence turn's in its place too, is the one the reads as they were give
  (``memory_view_job.view_sha256``: the canonical view the short job sends and the request is built from);
- a capture reading the chronicle's records and stored tail facts a page at a time, and projecting the rows it reads
  live as they come, yields for each role the view, the chronicle sequence (outside the sha) and the counts of its
  reads that their whole reads gave (the control: those reads as they were, kept here).

The history is this repository's own small installation (``tests/_memory_inventory_shared``) with what a real
one carries and a synthetic one lacks: rows several times a page, rows whose body is heavy beside its words,
wide characters, a provider thread held by reference, a place read by time, and rows only an old address still names.
"""
from __future__ import annotations

import contextlib
import dataclasses
import datetime
import json
import sqlite3
import weakref
import zlib
from types import SimpleNamespace

import pytest

from ouroboros import chat_chain as cc, chronicle_store, dialogue_store as ds, memory_inventory as mi, memory_view as mv
from ouroboros import memory_view_conversations as mvc, memory_view_events as mve, memory_view_job as job, store
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.context_timing import counted, measured_sections, section_spans
from ouroboros.dialogue_provenance import in_reading_order, rooms_read_by_time
from ouroboros.place_arrivals import SourceProjection, holds_history_import
from ouroboros.tools.chronicle import page_covers
from tests import _memory_inventory_shared as shared
from tests._store_journal_shared import use_journal
from tests._turn_shapes import append_rows
from tests.test_memory_tail_facts import place_rows

_ROWS = 1_100  # more than two pages of a read's 500 coordinates, with a last page that is not whole
_START = datetime.datetime(2026, 9, 9, tzinfo=datetime.timezone.utc)


def _history(root, stop=None):
    """The installation with ``_ROWS`` open rows in Beta, a few in Main and Alpha, a place whose earlier message was
    imported late (stored after all of those, read before them) and a thread held by reference; the tail job stored
    their facts, or as many as it had when ``stop`` stopped it."""
    rooms = shared.world(root)

    def at(index):
        return (_START + datetime.timedelta(seconds=index)).isoformat()

    def row(index, chat_id):
        words = f"слово {index:05d} " + ("\U0001f642 " if index % 97 == 0 else "") + "and its sentence"
        heavy = {"provider_payload": [{"author": f"u{n}", "ts": at(index), "text": "провод " * 40} for n in range(12)]
                 } if index % 5 == 0 else {}
        return shared.msg(at(index), words, chat_id=chat_id, direction="out" if index % 2 else "in",
                          **({"task_id": f"w{chat_id}"} if index % 2 else {"client_message_id": f"c{chat_id}-{index}"}),
                          **heavy)

    append_rows(root, [row(index, rooms["beta"]) for index in range(_ROWS)]
                + [row(_ROWS + index, 1 if index % 2 else rooms["alpha"]) for index in range(40)])
    assert holds_history_import(root, place_rows(root)), "the place reads by time, through the index this read builds"
    thread = [{"user": f"U{n}", "ts": f"1700000{n:03d}.000100", "text": f"thread message {n} \U0001f9f5"} for n in range(30)]
    for index in range(3):  # ``append`` keeps the thread's messages once and the row by reference
        ds.append(root, "chat", shared.msg(at(_ROWS + 100 + index), f"in a thread {index}", chat_id=rooms["beta"],
                                           client_message_id=f"thread-{index}", transport={"conversation": {
                                               "thread_history": {"data": {"messages": thread[:10 * (index + 1)]}}}}))
    if stop is None:
        assert mi.fill_tail(root, lambda: False)["state"] == "done" and not mi.tail_owed(root)
    else:
        assert mi.fill_tail(root, stop)["state"] == "pending" and mi.tail_owed(root)
    return rooms


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    root = tmp_path_factory.mktemp("portions")
    return root, _history(root)


# --- the control: the reads as they were, a read's every page one text and all of them parsed at once ------------

# A page as it was read before it was taken as its bytes, one text (``dialogue_store._PAGE`` as it was).
_TEXT_PAGE = ("SELECT json_group_array(json_object('stream',stream,'seq',seq,'body',CASE WHEN typeof(body)='text' THEN body "
              "END,'body_hex',CASE WHEN typeof(body)='blob' THEN hex(body) END,'dispatch',dispatch,'dispatch_input',"
              "dispatch_input,'length',length)) FROM (SELECT stream,seq,body,dispatch,dispatch_input,length FROM dialogue ")


def _whole_probed(chosen, pages):
    """``dialogue_store._probed`` as it was: every page's records held at once, decoded in the probe's order."""
    records = {record["seq"]: record for record in ds._decoded(*pages)}
    return [ds._row(records[seq]) for seq in chosen]


def _as_they_were(patch):
    """The store's reads as they were: a read's every page one text, and all of them parsed at once."""
    whole = ds._decoded
    patch.setattr(ds, "_PAGE", _TEXT_PAGE)
    patch.setattr(ds, "_records", lambda pages: iter(whole(*pages)))
    patch.setattr(ds, "_probed", _whole_probed)


def test_an_addressed_read_answers_each_row_once_in_order_however_it_was_asked(history, monkeypatch):
    """Asked for none, one, 499, 500, 501 or 1,001 coordinates, or for every other one in reverse with repeats and two
    no row has, a read gives each row it finds once, by coordinate, as that row's own read does (``_SELECT``)."""
    root, rooms = history
    _read, alone, seqs, *_rest = _reads(root, rooms, monkeypatch)["addressed"]
    asks = [seqs[:count] for count in (0, 1, 499, 500, 501, 1_001)]
    for asked in (*asks, [*reversed(seqs[::2]), seqs[4], seqs[4], seqs[-1] + 1, 10 ** 15]):
        assert list(ds.rows_at(root, "chat", asked).items()) == [
            (seq, alone[seq]) for seq in sorted({*asked} & {*seqs})], len(asked)


# --- a page as its bytes: what the page as one text gave, and what each row's own read gives --------------------

_SOURCE = {"kind": "place_context", "id": "c1"}
_POINT = "UPDATE dialogue SET dispatch_input=? WHERE stream='chat' AND seq=?"


def _point(root, seq, source):
    """The intake's write of an arrival's source pointer beside its stored row (``place_arrivals.project_source``)."""
    with ds.transaction(root, write=True) as conn:
        conn.execute(_POINT, (json.dumps({"place_context_source_ref": source}), seq))


def _arrival(root, ts):
    seq = ds.append(root, "chat", shared.msg(ts, "a guest wrote", chat_id=4242, type="place_arrival", place_id="p1")).seq
    _point(root, seq, _SOURCE)
    return seq


def _mixed_store(root):
    """Rows of every shape a page carries: words beyond the 16-bit plane and with escapes, a thread held by reference,
    an arrival whose source pointer and dispatch live beside its row, and progress rows two of which are packed as one
    zlib stream each, as a later body leaves them (``tests/test_dialogue_packed_progress.py``)."""
    ts = "2026-09-09T00:00:{:02d}+00:00".format
    for n, text in enumerate(("слово и предложение", "\U0001f642 улыбка", 'é,  , "кавычки", \\ и \t', "words")):
        ds.append(root, "chat", shared.msg(ts(n), text, client_message_id=f"w{n}"))
    thread = [{"user": f"U{n}", "ts": f"1700000{n:03d}.000100", "text": f"thread message {n} \U0001f9f5"} for n in range(6)]
    for n in range(2):  # ``append`` keeps the thread's messages once and each row by reference
        ds.append(root, "chat", shared.msg(ts(10 + n), f"in a thread {n}", client_message_id=f"t{n}", transport={
            "conversation": {"thread_history": {"data": {"messages": thread[:3 * (n + 1)]}}}}))
    arrival = _arrival(root, ts(20))
    with ds.transaction(root, write=True) as conn:
        conn.execute("UPDATE dialogue SET dispatch='отправлено \U0001f642' WHERE stream='chat' AND seq=?", (arrival,))
    for n in range(3):
        ds.append(root, "progress", {"ts": ts(30 + n), "type": "send_message", "task_id": "task-a", "is_progress": True,
                                     "direction": "out", "chat_id": 1, "text": f"шаг {n}: ёмкий итог \U0001f642"})
    store.close_connections()
    with contextlib.closing(sqlite3.connect(ds.path(root))) as conn:
        for seq, body in conn.execute("SELECT seq, body FROM dialogue WHERE stream='progress' ORDER BY seq LIMIT 2").fetchall():
            conn.execute("UPDATE dialogue SET body=? WHERE stream='progress' AND seq=?", (zlib.compress(body.encode()), seq))
        conn.execute(f"PRAGMA user_version = {ds.PACKED_VERSION}")
        conn.commit()
    return arrival


def test_a_page_taken_as_its_bytes_gives_what_the_page_as_one_text_and_each_row_read_alone_give(tmp_path):
    """A page's bytes are the UTF-8 of the text the page was read as before, byte for byte, and give the rows that text
    gave and the rows each row's own read gives (``_SELECT``, no aggregate): words beyond the 16-bit plane, a thread
    held by reference, an arrival's source pointer and dispatch beside its row, packed progress rows. An addressed read
    and a probe answer those rows; the rows held by reference read whole as each row's own read does."""
    arrival = _mixed_store(tmp_path)
    alone = {}
    for stream, packed in (("chat", 0), ("progress", 2)):
        with ds.transaction(tmp_path, write=False) as conn:
            rows = [ds._row(record) for record in conn.execute(f"{ds._SELECT} WHERE stream=? ORDER BY seq", (stream,))]
            seqs = [row.seq for row in rows]
            where, params = f"WHERE stream=? AND seq IN ({','.join('?' * len(seqs))})", (stream, *seqs)
            text, page = conn.execute(_TEXT_PAGE + where + ")", params).fetchone()[0], ds._page(conn, where, params)
            blobs = conn.execute("SELECT count(*) FROM dialogue WHERE stream=? AND typeof(body)='blob'", (stream,)).fetchone()[0]
        assert type(page) is bytes and page == text.encode("utf-8") and max(map(ord, text)) > 0xFFFF, stream
        assert blobs == packed and [ds._row(record) for record in ds._decoded(page)] == rows, stream
        assert [ds._row(record) for record in sorted(json.loads(text), key=lambda record: record["seq"])] == rows, stream
        assert list(ds.rows_at(tmp_path, stream, reversed(seqs)).values()) == rows, stream
        alone[stream] = rows
    chat = alone["chat"]
    found = ds.rows_at(tmp_path, "chat", [row.seq for row in chat])
    assert isinstance(found[arrival].row, SourceProjection) and found[arrival].row["context_source_ref"] == _SOURCE
    assert found[arrival].dispatch == "отправлено \U0001f642"
    assert ds.probe_rows(tmp_path, "chat", [("chat_id", 1)], limit=100) == [row for row in reversed(chat)
                                                                             if row.row.get("chat_id") == 1]
    held = [row for row in chat if ds.ROW_SHA_KEY in row.row]
    assert len(held) == 2 and ds.whole_rows(tmp_path, [found[row.seq] for row in held]) == ds.whole_rows(tmp_path, held)
    assert [len(row.row["transport"]["conversation"]["thread_history"]["data"]["messages"])
            for row in ds.whole_rows(tmp_path, held)] == [3, 6]


# --- a page let go before the next is parsed, and rows decoded in the order they always were ----------------------

def _reads(root, rooms, monkeypatch):
    """Each read of the history that takes pages: the read, what it answers (each row's own read: ``_SELECT``), the
    coordinates it asks in the order it decodes them, its page, and the parameters beside a page's coordinates."""
    with ds.transaction(root, write=False) as conn:
        alone = {record["seq"]: ds._row(record) for record in conn.execute(f"{ds._SELECT} WHERE stream='chat'")}
        named = conn.execute("SELECT gen, line, seq FROM legacy_addresses").fetchall()
        beta = [seq for (seq,) in conn.execute("SELECT seq FROM dialogue WHERE stream='chat' AND chat_id=? "
                                               "ORDER BY seq", (rooms["beta"],))]
        listed = [seq for (seq,) in conn.execute("SELECT seq FROM dialogue WHERE stream='chat' "  # all but A2A
                                                 "AND (chat_id IS NULL OR chat_id>=0) ORDER BY seq")]
    pairs, old = sorted({(gen, line) for gen, line, _seq in named}), sorted({seq for _gen, _line, seq in named})
    gone, rows = ("no such generation", 1), [alone[seq].row for seq in listed]
    by_time = in_reading_order(rows, rooms_read_by_time(root, rows))  # a history page's answer, decoded by coordinate
    late, = (at for at, row in enumerate(rows) if "historical_import" in row)
    upper, keys, pages_at = ds.stream_end(root, "chat"), [("chat_id", rooms["beta"])], ds._pages_at
    assert len(listed) > 1_000 and len(beta) > 1_000 and 6 <= len(old) < 500 and set(old) <= set(alone)
    assert len(pairs) >= 10 and any(ds.ROW_SHA_KEY in row for row in rows), "old addresses, and a thread by reference"
    assert by_time.index(rows[late]) < 500 < 1_000 < late, "imported late: stored past two pages, read in the first"

    def old_addresses():
        with monkeypatch.context() as sized:  # three rows a page, so the few rows old addresses name take several
            sized.setattr(ds, "_pages_at", lambda conn, stream, seqs, size=500: pages_at(
                conn, stream, seqs, min(size, 3)))  # halves of a page taken again stay halves
            return ds.legacy_candidates_of(root, [*pairs, pairs[0], gone])

    return {
        "addressed": (lambda: ds.rows_at(root, "chat", list(alone)), {seq: alone[seq] for seq in sorted(alone)},
                      sorted(alone), 500, 1),
        "old addresses": (old_addresses, {pair: [alone[seq] for seq in sorted(
            seq for gen, line, seq in named if (gen, line) == pair)] for pair in sorted([*pairs, gone])}, old, 3, 1),
        "probe, newest first": (lambda: ds.probe_rows(root, "chat", keys, limit=len(beta)),
                                [alone[seq] for seq in reversed(beta)], beta[::-1], 500, 1),
        "probe, oldest first": (lambda: ds.probe_rows(root, "chat", keys, limit=len(beta), newest_first=False),
                                [alone[seq] for seq in beta], beta, 500, 1),
        "history page": (lambda: cc.reading_tail(root, upper=upper, want=len(listed)),
                         (by_time, len(listed)), listed, 500, 1),
    }


class _Marker:
    """Hangs on a page's buffer, which no weak reference reaches, and lives as long as the buffer does."""


class _Buffer(bytes):
    """A page as a read took it, with its marker."""


class _Record(dict):
    """A page's parsed record, which a weak reference reaches."""


def test_a_read_lets_each_page_and_its_records_go_before_it_parses_the_next(history, monkeypatch):
    """The lock of an addressed read, of old addresses read together, of a probe (newest or oldest first) and of a
    history page covers taking their pages' bytes and nothing after. Once it closed the pages are parsed in turn, and
    when the next one is, no buffer of a page parsed before it is alive, nor any of that page's records but the last
    one read; every row decodes then. A read's pages are its own (500 coordinates and a parameter for the stream,
    three for the few rows old addresses name), and it answers what each row's own read gives."""
    root, rooms = history
    reads, transaction, page, decode = _reads(root, rooms, monkeypatch), ds.transaction, ds._page, ds.decode
    held, taken, parsed, rows, buffers, records = [], [], [], [], [], []

    @contextlib.contextmanager
    def tracked(*args, **kwargs):
        with transaction(*args, **kwargs) as conn:
            held.append(1)
            try:
                yield conn
            finally:
                held.pop()

    def paged(conn, where, params):
        buffer = _Buffer(page(conn, where, params))
        buffer.marker = _Marker()
        taken.append((bool(held), len(params)))
        return buffer

    def loads(text, **kwargs):
        if not isinstance(text, _Buffer):
            return json.loads(text, **kwargs)
        parsed.append((bool(held), sum(ref() is not None for ref in buffers),
                       sum(ref() is not None for ref in records) <= 1))  # the loop's last record may still be held
        buffers.append(weakref.ref(text.marker))
        found = json.loads(text, object_hook=_Record)
        records.extend(map(weakref.ref, found))
        return found

    monkeypatch.setattr(ds, "transaction", tracked)
    monkeypatch.setattr(ds, "_page", paged)
    monkeypatch.setattr(ds, "json", SimpleNamespace(loads=loads, dumps=json.dumps))
    monkeypatch.setattr(ds, "decode", lambda body: rows.append(bool(held)) or decode(body))
    for name, (read, answer, order, size, beside) in reads.items():
        for kept in (taken, parsed, rows, buffers, records):
            kept.clear()
        answered = read()
        assert answered == answer and list(answered) == list(answer) and len(taken) >= 2, name
        assert taken == [(True, min(size, len(order) - start) + beside) for start in range(0, len(order), size)], name
        assert parsed == [(False, 0, True)] * len(taken), (name, parsed)  # in turn, each let go before the next
        assert rows and not any(rows), name


class _Damaged(Exception):
    """A row that does not decode."""


def test_rows_decode_in_their_order_so_damaged_rows_fail_as_when_every_page_was_parsed_at_once(history, monkeypatch):
    """Rows decode in the order they always did: an addressed read, old addresses and a history page by coordinate, a
    probe in its winners' order. Of two damaged rows on two pages the same one fails, after the same rows, as when a
    read parsed every page at once (the control), and a winner whose row is gone fails after every row before it."""
    root, rooms = history
    reads, row, pages_at, decoded, damaged = _reads(root, rooms, monkeypatch), ds._row, ds._pages_at, [], set()

    def decoding(record):
        decoded.append(record["seq"])
        if record["seq"] in damaged:
            raise _Damaged(record["seq"])
        return row(record)

    def outcome(read):
        decoded.clear()
        with pytest.raises((_Damaged, KeyError)) as failed:
            read()
        return failed.type, failed.value.args, list(decoded)

    monkeypatch.setattr(ds, "_row", decoding)
    for name, (read, _answer, order, size, _beside) in reads.items():
        damaged.clear()
        damaged.update((order[size + 1], order[-1]))  # on two pages, the first the second row of the second page
        paged = outcome(read)
        with monkeypatch.context() as control:
            _as_they_were(control)
            assert outcome(read) == paged == (_Damaged, (order[size + 1],), order[:size + 2]), (name, paged[:2])
    damaged.clear()
    beta, upper = reads["probe, oldest first"][2], ds.stream_end(root, "chat")
    for chosen in ([*beta, upper + 7], [*reversed(beta), -1]):  # a winner whose row is gone, after every row
        with ds.transaction(root, write=False) as conn:
            pages = pages_at(conn, "chat", chosen)
        assert outcome(lambda: ds._probed(chosen, list(pages))) == outcome(lambda: _whole_probed(
            chosen, list(pages))) == (KeyError, (chosen[-1],), chosen[:-1])


@pytest.mark.skipif(not hasattr(sqlite3.Connection, "setlimit"), reason="Connection.setlimit needs Python 3.11+")
def test_a_page_past_sqlites_length_limit_is_taken_again_in_halves_and_one_row_past_it_fails(history, monkeypatch):
    """However a read groups its coordinates into pages, a page past SQLite's length limit (lowered here to one byte
    below the read's widest page) is taken again in halves in the same read, and every other page by its one statement
    as before: the read answers what each row's own read gives, its rows decoded once each in the order they always
    were. One row past the limit fails the read as the store's loss, never an answer without that row."""
    root, rooms = history
    reads, transaction, page, row = _reads(root, rooms, monkeypatch), ds.transaction, ds._page, ds._row
    limit, statements, decoded = [0], [], []
    del reads["old addresses"]  # three small rows a page: their address listing may exceed a limit below them
    first = reads["addressed"][2][:1]
    with transaction(root, write=False) as conn:  # each read's pages under the default limit
        widths = {name: [len(taken) for taken in ds._pages_at(conn, "chat", order, size)]
                  for name, (_read, _answer, order, size, _beside) in reads.items()}
        one = len(ds._pages_at(conn, "chat", first)[0])

    @contextlib.contextmanager
    def limited(*args, **kwargs):
        with transaction(*args, **kwargs) as conn:
            default = conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, limit[0])
            try:
                yield conn
            finally:
                conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, default)

    monkeypatch.setattr(ds, "transaction", limited)
    monkeypatch.setattr(ds, "_page", lambda conn, where, params: statements.append(len(params)) or page(
        conn, where, params))
    monkeypatch.setattr(ds, "_row", lambda record: decoded.append(record["seq"]) or row(record))
    for name, (read, answer, order, size, beside) in reads.items():
        limit[0], expected = max(widths[name]) - 1, []
        for start, width in zip(range(0, len(order), size), widths[name]):  # past the limit: a statement per half too
            count = min(size, len(order) - start)
            expected += [count, (count + 1) // 2, count // 2] if width > limit[0] else [count]
        statements.clear()
        decoded.clear()
        assert read() == answer and decoded == order, name
        assert statements == [asked + beside for asked in expected], name
    limit[0] = one - 1
    with pytest.raises(ds.StoreLost, match="too big"):
        ds.rows_at(root, "chat", first)


@pytest.mark.parametrize(("count", "message", "lost", "taken"), [
    (8, "string or blob too big", False, [8, 4, 2, 2, 4, 2, 2]), (1, "string or blob too big", False, [1]),
    (8, "string or blob too big", True, [8]), (8, "query string is too large", False, [8]),
], ids=["length", "one-row", "lost-transaction", "another-reason"])
def test_a_refused_page_is_halved_only_past_the_length_limit_and_while_its_read_stands(
        history, monkeypatch, count, message, lost, taken):
    """Python 3.10 gives a refusal's reason only in its message, as the errors here do. A page past the length limit is
    taken again in halves, and a half past it in its own halves; one row past it, a read that lost its transaction and
    a page refused for another reason fail the read (``StoreLost``) with no further statement."""
    root, page, asked = history[0], ds._page, []
    rows = ds.rows_after(root, "chat", -1, limit=count)

    def refusing(conn, where, params):
        asked.append(len(params) - 1)  # the coordinates, beside the stream
        if asked[-1] <= 3 < count:
            return page(conn, where, params)
        if lost:
            conn.rollback()
        raise sqlite3.DataError(message)

    monkeypatch.setattr(ds, "_page", refusing)
    with contextlib.nullcontext() if len(taken) > 1 else pytest.raises(ds.StoreLost, match=message):
        assert list(ds.rows_at(root, "chat", [row.seq for row in rows]).values()) == rows
    assert asked == taken


@pytest.mark.parametrize("journal", ["WAL", "PERSIST"])
def test_a_source_pointer_rewritten_while_a_read_of_two_pages_runs_reads_as_it_stood_when_the_read_began(
        tmp_path, monkeypatch, journal):
    """An arrival's source pointer lives beside its row (``dispatch_input``), and another process's intake may rewrite
    it on its own connection while an addressed read of two pages runs. Between the two pages a WAL writer commits (c2)
    while the read keeps its snapshot, and a rollback-journal writer, which a reader blocks, is refused and changes
    nothing; the read's transaction closes before it parses a page, and a writer then commits (c3). The read answers
    the pointer as it stood when it began (c1); one taking its pages in a transaction each would answer a later one."""
    use_journal(monkeypatch, journal)
    ds.append(tmp_path, "chat", shared.msg("2026-09-09T00:00:00+00:00", "слово 0", client_message_id="c0"))
    append_rows(tmp_path, [shared.msg(f"2026-09-09T00:{n // 60:02d}:{n % 60:02d}+00:00", f"слово {n} \U0001f642",
                                      client_message_id=f"c{n}") for n in range(1, 500)])
    arrival = _arrival(tmp_path, "2026-09-09T01:00:00+00:00")  # the 501st coordinate: the read's second page
    seqs = [entry.seq for entry in ds.iter_rows(tmp_path, "chat")]
    before = ds.rows_at(tmp_path, "chat", seqs)
    assert len(seqs) == 501 and seqs[-1] == arrival and before[arrival].row["context_source_ref"] == _SOURCE
    assert store.wal_file(ds.path(tmp_path)) == (journal == "WAL")
    transaction, page, events, written = ds.transaction, ds._page, [], {}

    def rewrite(source_id):
        """The other intake, waiting for no lock: whether it wrote, and the pointer the store holds then."""
        with contextlib.closing(sqlite3.connect(ds.path(tmp_path), timeout=0)) as writer:
            # PERSIST is connection-local. A default DELETE writer may try to unlink a
            # journal the store still has open on Windows after it released the read.
            if journal == "PERSIST":
                writer.execute("PRAGMA journal_mode=PERSIST")
            assert writer.execute("PRAGMA journal_mode").fetchone()[0] == journal.lower()
            try:
                pointer = json.dumps({"place_context_source_ref": {**_SOURCE, "id": source_id}})
                writer.execute(_POINT, (pointer, arrival))
                writer.commit()
                status = "written"
            except sqlite3.OperationalError as exc:
                assert store.busy(exc), exc
                writer.rollback()
                status = "refused"
            stored = writer.execute("SELECT dispatch_input FROM dialogue WHERE stream='chat' AND seq=?", (arrival,))
            return status, json.loads(stored.fetchone()[0])["place_context_source_ref"]["id"]

    def paged(conn, where, params):
        events.append("page")
        captured = page(conn, where, params)
        if events == ["page"]:  # the read holds its first page; its second is still to take
            written["between"] = rewrite("c2")
        return captured

    @contextlib.contextmanager
    def reading(root, *, write, **kwargs):
        with transaction(root, write=write, **kwargs) as conn:
            yield conn
        if not write and "page" in events:  # the read's transaction closed on its pages
            events.append("closed")
            written["closed"] = rewrite("c3")

    def loads(text, **kwargs):
        if isinstance(text, bytes):
            events.append("parsed")
        return json.loads(text, **kwargs)

    with monkeypatch.context() as hooks:
        hooks.setattr(ds, "_page", paged)
        hooks.setattr(ds, "transaction", reading)
        hooks.setattr(ds, "json", SimpleNamespace(loads=loads, dumps=json.dumps))
        read = ds.rows_at(tmp_path, "chat", seqs)
    assert events == ["page", "page", "closed", "parsed", "parsed"], events
    assert written == {"between": ("written", "c2") if journal == "WAL" else ("refused", "c1"),
                       "closed": ("written", "c3")}, written
    assert read == before and read[arrival].row["context_source_ref"] == _SOURCE
    assert ds.row_at(tmp_path, "chat", arrival).row["context_source_ref"] == {**_SOURCE, "id": "c3"}


_PRESENCE = {"presence": {"binding_id": "b1", "event": {"provider": "telegram", "conversation_id": "c1"}}}
_VIEWS = {
    "integrator in Main": ("integrator", lambda rooms: 1),
    "integrator in a Project": ("integrator", lambda rooms: rooms["beta"]),
    "consciousness": ("consciousness", lambda rooms: 1),
    "child": ("child", lambda rooms: rooms["beta"]),
    "nanny": ("nanny", lambda rooms: rooms["beta"]),
    "presence in a place": ("presence", lambda rooms: 777),  # a chat of ordinary transport rows, no place arrival
}


def _turn(root, rooms, view):
    """``view``'s task and spec; a Presence turn's spec is the one its task gives (``view_spec_for_task``): its own
    role, in its place's conversation."""
    role, room_of = _VIEWS[view]
    room = room_of(rooms)
    if role != "presence":
        return {"id": "turn0001", "chat_id": room}, dataclasses.replace(mv.ROLE_DEFAULTS[role], room_id=str(room))
    task = {"id": "pres0001", "chat_id": room, "metadata": _PRESENCE}
    spec = mv.view_spec_for_task(task, root)
    assert (spec.role, spec.room_id) == (role, str(room)), spec
    return task, spec


@pytest.mark.parametrize("view", sorted(_VIEWS))
def test_a_capture_yields_the_view_the_reads_as_they_were_give(history, monkeypatch, view):
    """Each role's view, a Presence turn's in its place too, is the one the store's reads as they were give (the
    control), and a second capture in this process reads it again."""
    root, rooms = history
    (task, spec), asked, pages_at = _turn(root, rooms, view), [], ds._pages_at

    def captured():
        mv._STORIES.clear()
        snapshot = mv.capture_memory_view(root, dict(task), spec)
        assert snapshot.active, snapshot.store_status
        return job.view_sha256(snapshot), mv.snapshot_json(snapshot)

    with monkeypatch.context() as counting:
        counting.setattr(ds, "_pages_at", lambda conn, stream, seqs, size=500: asked.append(len(seqs)) or pages_at(
            conn, stream, seqs, size))
        paged = captured()
    with monkeypatch.context() as control:
        _as_they_were(control)
        assert captured() == paged, view
    assert captured() == paged, "a second capture in this process reads the same view"
    if spec.role in ("integrator", "consciousness"):
        assert max(asked) > 1_000, "the capture read more rows at once than two pages hold"


# --- the words of the other conversations, built as each body is parsed: those built from all bodies together -------

def _all_bodies(root, addresses, *, stream="chat"):
    """``chat_chain.rows_by_address`` as it was: every body of the selection parsed, then each address answered."""
    wanted = {}
    for address in addresses:
        norm = cc._normalized(address)
        wanted.setdefault(str(address["row_sha256"]), []).append(norm)
    norms = [norm for listed in wanted.values() for norm in listed]
    seqs = [norm["hint"]["seq"] for norm in norms if type(norm["hint"].get("seq")) is int]
    pairs = [cc._legacy_hint(norm) for norm in norms if type(norm["hint"].get("seq")) is not int and cc._legacy_hint(norm)]
    at, legacy, found = ds.rows_at(root, stream, seqs), ds.legacy_candidates_of(root, pairs), {}
    for key, listed in wanted.items():
        for norm in listed:
            seq = norm["hint"].get("seq")
            hinted = ([at[seq]] if seq in at else []) if type(seq) is int else legacy.get(cc._legacy_hint(norm), [])
            row = next((entry.row for entry in hinted if cc._hint_answers(entry.row, norm)), None)
            if row is None:
                row, _found = cc.resolve_row(root, norm, stream=stream)
            if row is not None:
                found[key] = row
                break
    return found


def _lines_of_all_bodies(shown, event_rooms, texts, root):
    """``memory_view_conversations._write_lines`` as it was, over every body at once."""
    from ouroboros.host_notice import coalesce_room_host_items
    from ouroboros.unanswered_owner_mail import annotate_unanswered_words

    for room in event_rooms:
        mve.finish_capture(room["events"], texts)
    by_room = {}
    for item, entry, author, earlier in shown:
        heading = {**author, "label": author["in_room"]} if "in_room" in author else None
        word = mv._spoken(entry, author, texts, root, heading=heading, reaction_excerpt=False)
        if earlier is not None:
            first, where = cc.format_address(earlier[0]), earlier[1] or item["room_id"]
            same = "the same words as" if earlier[1] is None else f"the same row as in room {where}:"
            word.update(again=first, again_room=where, line=f"{word['head']} delivered again: {same} {first}; "
                        f"memory_read(room_id='{where}', rows=true, from='{first}', to='{first}')")
        built = {**word, "id": f"{item['room_id']}:{word['address']}", "rank": author["rank"],
                 "counted": author.get("counted", False)}
        by_room.setdefault(id(item), (item, []))[1].append((entry[0]["row_sha256"], built))
    annotate_unanswered_words(root, [word for _item, pairs in by_room.values() for _sha, word in pairs])
    for item, pairs in by_room.values():
        item["words"].extend(coalesce_room_host_items(pairs, texts))


def _knotted(root):
    """Main and Beta as Alpha's focus reads them, with every row whose words need more than its own body or have none: a
    host notice repeated across the pages of a read, a room of arrivals alone, words delivered twice, one row two rooms
    hold, rows under the addresses an import gave them, and a row the store no longer has."""
    from ouroboros import host_notice
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.projects_registry import bind_task_to_project
    from tests.test_memory_waiting import _event_row

    rooms, ts = shared.world(root), "2026-09-08T00:{:02d}:00+00:00".format
    drift = host_notice.notice("worker_checkout_drift", step="restart", details="state baseline 6fbb, observed cc93")
    opening = "Start beta with the second inventory"
    for minute in range(24):
        ds.append(root, "chat", shared.msg(ts(minute), f"слово {minute} \U0001f642", client_message_id=f"k{minute}",
                                           chat_id=(1, rooms["beta"])[minute % 2]))
        if minute % 8 == 0:
            ds.append(root, "chat", {"ts": ts(minute), "direction": "system", "chat_id": 1, "notice": drift, "task_id": "",
                                     "type": "worker_readiness_notice", "text": "Recorded commit could not be compared."})
    for minute in (30, 31):
        ds.append(root, "chat", _event_row("harbor", "two", minute, "Ann", text="sent twice", chat_id=rooms["beta"]))
        ds.append(root, "chat", _event_row("harbor", "one", minute))
    ds.append(root, "chat", shared.msg(ts(40), opening, client_message_id="origin-b"))
    ref = build_owner_message_ref(chat_id=1, client_message_id="origin-b", ts=ts(40), text=opening)
    bind_task_to_project(root, "second", "beta", origin={"ref": ref, "text": opening, "snapshot": {"projectable": True}})
    gone = ds.append(root, "chat", shared.msg(ts(41), "erased since", client_message_id="gone")).seq
    ds.append(root, "chat", shared.msg(ts(42), "last word", client_message_id="last"))
    assert mi.fill_tail(root, lambda: False)["state"] == "done"
    with ds.transaction(root, write=True) as conn:
        conn.execute("DELETE FROM dialogue WHERE stream='chat' AND seq=?", (gone,))
    return rooms


def test_words_built_as_each_body_is_parsed_are_those_built_from_all_of_them(tmp_path, monkeypatch):
    """The other conversations of a focus, over pages of three rows: the same view as when every body of the selection
    was held at once. When a body is parsed none parsed before it is alive but the last one, the rows an event room
    samples, the host's notices, which are compared whole after the last, and the rows an import addressed, which are
    read together after the others."""
    rooms, pages_at, row_of, write = _knotted(tmp_path), ds._pages_at, ds._row, mvc._write_lines
    alive, most, writing = [], [], []
    imported = ds.legacy_addresses(tmp_path, [entry.seq for entry in ds.iter_rows(tmp_path, "chat")])
    spec = dataclasses.replace(mv.ROLE_DEFAULTS["integrator"], room_id=str(rooms["alpha"]))
    monkeypatch.setattr(ds, "_pages_at", lambda conn, stream, seqs, size=500: pages_at(conn, stream, seqs, min(size, 3)))

    def captured():
        mv._STORIES.clear()
        view = mv.capture_memory_view(tmp_path, {"id": "turn0001", "chat_id": rooms["alpha"]}, spec)
        assert view.active, view.store_status
        return view

    class Body(dict):
        """A parsed row, which a weak reference reaches."""

    def parsed(record):
        entry = row_of(record)
        if not writing or entry.seq in imported:  # a label's or this room's own read; the imported rows' one read
            return entry
        most.append(sum(ref() is not None for ref in alive))
        body = Body(entry.row)
        if entry.row.get("direction") != "system" and not str(entry.row.get("source")).startswith("presence:"):
            alive.append(weakref.ref(body))
        return entry._replace(row=body)

    with monkeypatch.context() as watched:
        watched.setattr(ds, "_row", parsed)
        watched.setattr(mvc, "_write_lines", lambda *args: writing.append(1) or write(*args))
        view = captured()
    assert len(alive) > 20 and max(most) <= 1, most
    words = [word for group in view.conversations for room in group["rooms"] for word in room["words"]]
    lines = "\n".join(word["line"] for word in words)
    assert "the same words as" in lines and "the same row as in room" in lines
    assert lines.count("(row unreadable by its address)") == 1 and "erased since" not in lines
    assert [len(word["positions"]) for word in words if word.get("positions")] == [3], "one notice stands for three"
    [event] = [room["events"] for group in view.conversations for room in group["rooms"] if room.get("events")]
    assert event["count"] == 2 and event["first"]["opening"] == "one title"
    with monkeypatch.context() as control:
        control.setattr(cc, "read_by_address", _all_bodies)
        control.setattr(mvc, "_write_lines", _lines_of_all_bodies)
        assert mv.snapshot_json(captured()) == mv.snapshot_json(view)


def test_an_addressed_read_is_over_before_its_first_body_is_parsed(tmp_path, monkeypatch):
    """The rows at coordinates come one at a time from one snapshot, taken before the reader returns: no lock is held
    while a caller prints them, and a row that does not parse fails where it is asked for, after the rows before it.
    Imported rows and addresses no hint answers are read after them, as often as the whole read did."""
    rooms, transaction, row_of, held, opened = _knotted(tmp_path), ds.transaction, ds._row, [], []

    @contextlib.contextmanager
    def tracked(*args, **kwargs):
        opened.append(1)
        with transaction(*args, **kwargs) as conn:
            held.append(1)
            try:
                yield conn
            finally:
                held.pop()

    by_room = mi.open_rows_by_room(tmp_path)
    addresses = [entry[0] for room in ("1", str(rooms["beta"])) for entry in by_room[room]]
    gone = [address for address in addresses if address["hint"].get("client_message_id") == "gone"]
    addresses += [*addresses[::7], *gone]  # an event room may name one row twice, and one the store no longer has
    monkeypatch.setattr(ds, "transaction", tracked)
    monkeypatch.setattr(ds, "_row", lambda record: pytest.fail("parsed under the lock") if held else row_of(record))
    rows = cc.read_by_address(tmp_path, addresses)
    assert len(opened) == 1, "the coordinates are read before it returns"
    given, reads = dict(rows), len(opened)
    assert given == _all_bodies(tmp_path, addresses) and len(opened) == 2 * reads
    assert [address["row_sha256"] in given for address in addresses].count(False) == 2, "one lost row, asked for twice"

    def torn(record):
        if record["seq"] == max(address["hint"].get("seq", 0) for address in addresses):
            raise _Damaged(record["seq"])
        return row_of(record)

    monkeypatch.setattr(ds, "_row", torn)
    opened.clear()
    rows, taken = cc.read_by_address(tmp_path, addresses), []
    with pytest.raises(_Damaged):
        taken.extend(rows)
    assert taken and len(opened) == 1, "the rows before the damaged one were given, and nothing was read after it"


def test_the_first_address_of_a_key_answers_for_it(tmp_path):
    """Two stored copies of one arrival have one content identity and may point at different sources."""
    first, second = (_arrival(tmp_path, "2026-09-09T01:00:00+00:00") for _copy in range(2))
    with ds.transaction(tmp_path, write=True) as conn:
        conn.execute(_POINT, (json.dumps({"place_context_source_ref": {**_SOURCE, "id": "c2"}}), second))
    rows = ds.rows_at(tmp_path, "chat", [first, second])
    copies = [cc.address_at(rows[seq].row, seq, None) for seq in (first, second)]
    assert first != second and copies[0]["row_sha256"] == copies[1]["row_sha256"]
    for order, source in ((copies, _SOURCE["id"]), (copies[::-1], "c2"), ([copies[1], *copies], "c2")):
        [(_sha, row)] = cc.read_by_address(tmp_path, order)
        assert row["context_source_ref"]["id"] == source


# --- the chronicle and the stored tail read in pages: the view, the sequence and the counts the whole reads gave ---

_WHOLE_RECORDS = "SELECT json_group_array(json_array(sequence,id,kind,room,target,body)) FROM records"
_WHOLE_SEALS = "SELECT json_group_array(json_array(room,row_ref)) FROM page_rows"
_WHOLE_STATE = "SELECT json_group_array(json_array(key,value)) FROM state"
_WHOLE_TAIL = ("SELECT json_group_array(json_array(pos,seq,row_sha256,json(legacy),json(meta),terminal)) "
               "FROM tail_rows")


class _WholeTail:
    def __init__(self, rows):
        self.held = sorted(json.loads(rows))

    def rows(self):
        return iter(self.held)

    def terminals(self):
        return (row for row in self.held if row[5] is not None)


class _WholeSnapshot(chronicle_store._Snapshot):
    """The control's snapshot as it was: a record's text kept beside its parsed record, the tail copied a read."""

    def body(self, row):
        bodies = self.__dict__.setdefault("bodies", {})
        if row[0] not in bodies:
            counted("records_parsed", key=row[0])
            bodies[row[0]] = json.loads(row[5])
        return bodies[row[0]]

def _whole_snapshot(store, tail, *, read_only=False, view_plan=None, compact_pages=False):
    """Control: fully materialize the snapshot, including terminal or full tail, without the scope or page readers."""
    terminal_only = chronicle_store._TAIL_SCOPES[tail]
    with (store._index(read_only=True) if read_only else store._index()) as db:
        texts = [db.execute(sql).fetchone()[0] for sql in chronicle_store._SNAPSHOT_SQL]
        records, seals, state = (db.execute(sql).fetchone()[0] for sql in (_WHOLE_RECORDS, _WHOLE_SEALS, _WHOLE_STATE))
        held = None if terminal_only is None else db.execute(
            _WHOLE_TAIL + (" WHERE terminal IS NOT NULL" if terminal_only else "")).fetchone()[0]
    folded, marks, *rest = (json.loads(text or "[]") for text in texts)
    return _WholeSnapshot([json.loads(records), folded, json.loads(seals), marks, json.loads(state),
                           *rest, [] if held is None else [_WholeTail(held)]], tail)


def _whole_tail(root, frontier, *, terminal_only=False):
    """The control: ``memory_inventory._read_tail`` as it was, every row read live held before any is projected,
    every row's meta copied."""
    def projected(entries):
        return [[pos, entry.seq, cc.source_row_id(entry.row), None if legacy is None else list(legacy),
                 mi.row_meta(entry.row), mi.terminal_status(entry.row)] for entry, legacy, pos in entries]

    def entry(fact):
        pos, seq, sha, legacy, meta, terminal = fact
        meta = dict(meta)
        if "source_keys" in meta:
            meta["source_keys"] = tuple(tuple(key) for key in meta["source_keys"])
        return pos, cc.address_at(meta, seq, legacy, sha=sha), meta, terminal

    store, source = ChronicleStore(root), mi._tail_source(root, frontier)
    end = ds.stream_end(root, "chat")
    held = store.tail_facts(source, terminal_only=terminal_only)
    if held is not None:
        state, stored = held
        anchor = state.get("anchor")
        live = list(cc.iter_stream(root, lower=anchor[0] if anchor else state["upper"], upper=end))
        first = live[0][0] if live else None
        if anchor is None or (first is not None and [first.seq, cc.source_row_id(first.row)] == anchor):
            gap = projected(live[1:] if anchor else live)
            if state.get("complete") and end > state["upper"]:
                store.extend_tail(state, gap, {**state, "upper": end, "anchor": gap[-1][1:3] if gap else anchor})
            rows = [entry(fact) for fact in stored + gap if not terminal_only or fact[5] is not None]
            counted("rows_read", 0 if terminal_only else len(rows))
            counted("rows_new", 0 if terminal_only else len(gap))
            return mi.Tail(rows, bool(state.get("complete")))
    lower = cc.position_boundary(root, source["frontier"])
    rows = [entry(fact) for fact in projected(cc.iter_stream(root, lower=lower, upper=end))
            if not terminal_only or fact[5] is not None]
    counted("rows_read", 0 if terminal_only else len(rows))
    return mi.Tail(rows, False)


def _seen(root, rooms, view):
    """One capture of ``view``: its sha, its canonical form, the chronicle sequence it read (outside the sha) and the
    counts of its reads."""
    task, spec = _turn(root, rooms, view)
    mv._STORIES.clear()
    with measured_sections():
        snapshot = mv.capture_memory_view(root, task, spec)
        work = section_spans()["work"]
    assert snapshot.active and snapshot.chronicle_sequence, snapshot.store_status
    return (job.view_sha256(snapshot), mv.snapshot_json(snapshot), snapshot.chronicle_sequence,
            {key: work.get(key) for key in ("rows_read", "rows_new", "rows_open", "records_parsed",
                                             "records_parsed_again")})


@pytest.mark.parametrize("fill", ["stopped midway", "done, rows appended since"])
def test_the_chronicle_and_the_tail_read_in_pages_yield_what_their_whole_reads_gave(tmp_path, monkeypatch, fill):
    """At one state of the installation, every role's view, the chronicle sequence it read and the counts of its reads
    are those the whole reads gave (the control: those reads as they were, never the new ones twice), with records
    and stored tail rows several pages each and rows read live past them. The comparison fails as it should when a
    record or a row is lost."""
    monkeypatch.setattr(mi, "_FILL_ROWS", 400)
    rooms = _history(tmp_path, stop=(lambda: True) if fill == "stopped midway" else None)
    addresses, store = {pos: address for address, _row, pos in cc.iter_rows(tmp_path)}, ChronicleStore(tmp_path)
    for room, first, last in ((str(rooms["beta"]), 30, 40), ("1", 10, 11)):
        covers = page_covers(tmp_path, room, from_addr=addresses[first], to_addr=addresses[last])["covers"]
        assert store.publish_page(room_id=room, text=f"Page {room} {first}-{last}.", covers=covers,
                                  author=shared.MIND).ok
    assert store.write_note(room_id="1", task_id="t1", text="The newest record.", author=shared.MIND).ok
    if fill != "stopped midway":
        append_rows(tmp_path, [shared.msg(f"2026-09-10T00:00:{n:02d}+00:00", f"после заполнения {n}",
                                          chat_id=rooms["beta"], client_message_id=f"late-{n}") for n in range(30)])
        monkeypatch.setattr(ChronicleStore, "extend_tail", lambda *_a, **_k: False)  # busy: the stored facts stay
    monkeypatch.setattr(chronicle_store, "_RECORD_PAGE", 3)
    monkeypatch.setattr(chronicle_store, "_TAIL_PAGE", 97)
    paged = {view: _seen(tmp_path, rooms, view) for view in sorted(_VIEWS)}
    work = paged["integrator in a Project"][3]
    assert work["rows_read"] > work["rows_new"] > 0 and work["records_parsed"], work  # stored rows, live rows, records
    with monkeypatch.context() as whole:
        whole.setattr(chronicle_store, "_read_snapshot", _whole_snapshot)
        whole.setattr(mi, "_read_tail", _whole_tail)
        assert {view: _seen(tmp_path, rooms, view) for view in sorted(_VIEWS)} == paged
    view = "integrator in a Project"
    with monkeypatch.context() as lost:  # the newest record (a note in Main) left out: the sequence shows it
        entered = chronicle_store._Snapshot.__init__
        lost.setattr(chronicle_store._Snapshot, "__init__", lambda self, tables, *scope, **kwargs: entered(
            self, [sorted(tables[0])[:-1], *tables[1:]], *scope, **kwargs))
        assert _seen(tmp_path, rooms, view)[2] < paged[view][2]
    with monkeypatch.context() as lost:  # the newest row read live left out: the view shows it
        projected = mi._projected
        lost.setattr(mi, "_projected", lambda entries, start: list(projected(entries, start))[:-1])
        assert _seen(tmp_path, rooms, view)[:2] != paged[view][:2]
