"""The scalar and body reads of filtered and paged chat history, in its public reading order."""
from __future__ import annotations

import contextlib
import itertools
import json
import re
import sqlite3
import threading

import pytest

from ouroboros import chat_chain as cc, dialogue_store as ds, place_arrivals, store
from ouroboros.contracts.chat_id_policy import is_a2a_chat_id
from ouroboros.dialogue_provenance import in_reading_order, rooms_read_by_time
from ouroboros.memory import Memory
from tests import _dialogue


def test_search_renders_only_the_transport_filtered_rows(monkeypatch):
    """#3736: ``chat_history`` with a transport filter and a search still answers the
    same rows, and the provenance render (``str.lower()`` over the rendered text)
    never runs for a row the cheap filter already rejected."""
    import ouroboros.dialogue_provenance as dprov
    import ouroboros.memory as memory_mod

    rendered = []
    real_text = dprov.dialogue_text

    def counting_text(entry, **kwargs):
        rendered.append(entry)
        return real_text(entry, **kwargs)

    monkeypatch.setattr(dprov, "dialogue_text", counting_text)

    match = memory_mod.chat_history_filter({"provider": "telegram", "date_from": "2026-01-01"}, "shared")
    assert match({"text": "telegram shared word", "ts": "2026-11-29T00:01:00Z",
                  "chat_id": 1, "transport": {"provider": "telegram"}})
    assert not match({"text": "slack shared word", "ts": "2026-11-29T00:02:00Z",
                      "chat_id": 1, "transport": {"provider": "slack"}})
    assert not match({"text": "older shared word", "ts": "2000-01-01T00:00:00Z",
                      "chat_id": 1, "transport": {"provider": "telegram"}})
    assert [entry["text"] for entry in rendered] == ["telegram shared word"]

    # the empty search never renders (the whole search branch stays lazy)
    rendered.clear()
    always = memory_mod.chat_history_filter({"provider": "slack"}, "")
    assert always({"text": "anything", "ts": "2026-11-29T00:00:00Z",
                   "chat_id": 1, "transport": {"provider": "slack"}})
    assert rendered == []


_TIMED = (1 << 40) + 7  # the first place room holding imported earlier messages in the timed shapes
_UNTIMED = (1 << 40) + 100  # the first place room of only live arrivals in the many-room shape


def _stamp(second):
    return f"2026-11-29T01:{second // 60:02d}:{second % 60:02d}Z"


def _reading_store(root, shape, *, indexed=True):
    """Invented benign rows over Main, an ordinary room, chat-less and A2A rows and place rooms, several sharing a time
    across rooms, sources and actors, and a late row stamped earlier, stored in one pass (a chain file the import takes).
    ``plain``: no room reads by time. ``timed``: one place room also holds imported earlier messages, stored last with
    provider times between the others. ``spike``: as ``timed``, and an early row is stamped far ahead of every other.
    ``rooms``: 24 rooms hold only imported messages stamped before every other row, beside 24 rooms of live arrivals."""
    timed = [_TIMED + room for room in range(24 if shape == "rooms" else 1)]
    places = [_UNTIMED + room for room in range(24)] if shape == "rooms" else timed
    rows = []

    def say(ts, chat_id, text, **extra):
        rows.append({"ts": ts, "chat_id": chat_id, "direction": "out", "text": text, **extra})

    say("2026-11-29T00:00:00Z", 1, "Main opens")
    if shape == "spike":
        say("2026-12-31T00:00:00Z", 501, "an early row stamped far ahead")
    for second in range(1, 61):
        say(_stamp(second), 1 if second % 3 else 501, f"live row {second}")
        if second % 9 == 0:
            say(_stamp(second), None, f"chat-less row {second}")
            say(_stamp(second), -42, f"A2A row {second}")
        if second % 2 == 0:
            say(_stamp(second), places[second % len(places)], f"arrival {second}", direction="in",
                type="place_arrival", source_order={"time": _stamp(second), "order": second},
                transport={"provider": "telegram", "actor": {"id": f"user-{second % 3}"}})
    if shape != "plain":
        for index, room in enumerate(timed):
            for second in (3 + index, 30 + index):  # stored after every other row, read at their provider times
                stamp = f"2026-11-29T00:00:{second:02d}Z" if shape == "rooms" else _stamp(second)
                say("2026-11-29T03:00:00Z", room, f"imported {index}-{second}", direction="in", type="place_arrival",
                    historical_import={"source": "invented"}, source_order={"time": stamp, "order": second})
    say("2026-11-29T01:00:30Z", 1, "a late row with an older time")
    _dialogue.seed(root, live={"chat": rows})
    _dialogue.import_all(root)
    if indexed:
        place_arrivals._dialogue_indexes(root)


def _whole_order(root):
    """The whole read: every row outside A2A in stored order, then ``in_reading_order`` (``Memory.chat_history``)."""
    rows = [entry.row for entry in ds.iter_rows(root, "chat") if not is_a2a_chat_id(entry.row.get("chat_id"))]
    return rows, in_reading_order(rows, rooms_read_by_time(root, rows))


@pytest.mark.parametrize("shape", ["plain", "timed", "spike", "rooms"])
def test_the_newest_rows_in_reading_order_are_the_whole_orders_tail(tmp_path, shape, monkeypatch):
    if shape == "rooms":
        real_merge = cc._merged_page

        def merge(conn, sql, chats, timed, upper, size):
            assert isinstance(timed, set), "each chat checks timed-room membership inside the read transaction"
            return real_merge(conn, sql, chats, timed, upper, size)

        monkeypatch.setattr(cc, "_merged_page", merge)
    _reading_store(tmp_path, shape)
    stored, order = _whole_order(tmp_path)
    assert (order == stored) == (shape == "plain"), "only a room holding imports reorders the stream"
    upper, total = ds.stream_end(tmp_path, "chat"), len(order)
    for want in (1, 2, 5, 13, 40, total - 1, total, total + 3):  # page sizes and both ends of the stream
        assert cc.reading_tail(tmp_path, upper=upper, want=want) == (order[-want:], total), (shape, want)
        for skip in (1, 4, want):  # an offset page: the window less its newest rows
            window = order[-want:]
            assert cc.reading_tail(tmp_path, upper=upper, want=want, skip=skip) == (
                window[:max(0, len(window) - skip)], total), (shape, want, skip)


@pytest.mark.parametrize("shape", ["plain", "spike", "rooms"])
def test_unfiltered_pages_are_the_whole_reads_pages(tmp_path, monkeypatch, shape):
    _reading_store(tmp_path, shape)
    memory = Memory(drive_root=tmp_path)
    calls = [{"count": 1}, {"count": 7}, {"count": 7, "offset": 7}, {"count": 100}, {"count": 7, "offset": 10_000},
             {"count": 3, "offset": -2}]
    bounded = [memory.chat_history(**call) for call in calls]
    token = re.search(r"snapshot=([0-9a-f]{64})", bounded[1]).group(1)
    bounded_next = memory.chat_history(count=7, offset=7, snapshot=token)
    monkeypatch.setattr(cc, "reading_tail", lambda *args, **kwargs: None)  # the read of every row
    assert [memory.chat_history(**call) for call in calls] == bounded
    assert memory.chat_history(count=7, offset=7, snapshot=token) == bounded_next
    assert bounded[1].startswith("Showing 7 of ") and "\n\n" in bounded_next


@pytest.mark.parametrize("shape, indexed", [("plain", True), ("rooms", True), ("timed", False)])
def test_a_page_past_the_offset_counts_and_orders_no_row(tmp_path, monkeypatch, shape, indexed):
    """The real ``chat_history`` handler past the last unfiltered page answers as the read of every row (total,
    snapshot and the exhausted notice) from the room-index count alone: no other tail statement, merge or body,
    even where the store has not built ``dialogue_room_reading``."""
    import types

    from ouroboros.tools.control_runtime import _chat_history

    _reading_store(tmp_path, shape, indexed=indexed)
    ctx = types.SimpleNamespace(drive_root=tmp_path, task_metadata={}, pending_events=[], task_id="t")
    asked, merged, decoded = [], [], []
    real_sql, real_merge, real_decode = cc._tail_sql, cc._merged_page, ds.decode

    class Statements(dict):
        def __getitem__(self, name):
            asked.append(name)
            return super().__getitem__(name)

    monkeypatch.setattr(cc, "_tail_sql", lambda: Statements(real_sql()))
    monkeypatch.setattr(cc, "_merged_page", lambda *args: merged.append(1) or real_merge(*args))
    monkeypatch.setattr(ds, "decode", lambda body: decoded.append(body) or real_decode(body))
    page = _chat_history(ctx, count=7, offset=10_000)
    assert (asked, merged, decoded) == (["counts"], [], []), (asked, len(merged), len(decoded))
    assert page.startswith("Showing 0 of ") and "matching history is exhausted at offset=10000" in page, page
    monkeypatch.undo()
    monkeypatch.setattr(cc, "reading_tail", lambda *args, **kwargs: None)  # the read of every row
    assert _chat_history(ctx, count=7, offset=10_000) == page


def test_filtered_pages_keep_their_rows_and_exact_totals(tmp_path):
    """A search (the rendered row, lower-cased), a transport or actor filter and a date bound (stamps shared across rooms
    included) answer each kept row in the whole order, and its exact total. A search and a transport or actor filter
    still read every row below the capture (the render has no index); a date bound reads every stamp and decodes only
    the rows it can keep (``chat_chain.dated_rows``)."""
    from ouroboros.deadline_utils import parse_deadline_ts
    from ouroboros.memory import chat_history_filter

    _reading_store(tmp_path, "timed")
    memory, (_stored, order) = Memory(drive_root=tmp_path), _whole_order(tmp_path)
    shared = _stamp(18)  # a live row, a chat-less row and an arrival share it
    assert sum(row["ts"] == shared for row in order) == 3
    by_hand = {"provider": lambda row: (row.get("transport") or {}).get("provider") == "telegram",
               "actor_id": lambda row: ((row.get("transport") or {}).get("actor") or {}).get("id") == "user-1",
               "date_from": lambda row: parse_deadline_ts(row["ts"]) >= parse_deadline_ts(shared)}
    calls = {"provider": {"provider": "telegram"}, "actor_id": {"actor_id": "user-1"}, "date_from": {"date_from": shared}}
    for name, call in calls.items():
        kept = [row for row in order if by_hand[name](row)]
        page = memory.chat_history(count=5, **call)
        assert kept and page.startswith(f"Showing {min(5, len(kept))} of {len(kept)} messages"), (name, page)
    for search in (" ", "IMPORTED"):
        kept = [row for row in order if chat_history_filter({}, search)(row)]
        page = memory.chat_history(count=5, search=search)
        assert kept and page.startswith(f"Showing {min(5, len(kept))} of {len(kept)} messages"), (search, page)
    assert "imported 0-30" in memory.chat_history(count=5, search="IMPORTED"), "the rendered row, lower-cased"


_NARROW, _WIDE = "2026-11-29T01:00:40Z", "2000-01-01T00:00:00Z"
_SLACK = {"provider": "slack", "account_id": "T1", "conversation_id": "C1", "thread_id": "th-1"}
_NO_TIME = object()


_PAST_RANGE = (("0001-01-01T00:00:00+01:00", 1, "before year one", {"provider": "legacy"}),
               ("9999-12-31T23:00:00-02:00", 501, "after year 9999", {"provider": "legacy"}))


def _append_dated(root, rows):
    for ts, chat_id, text, transport in rows:
        row = {"chat_id": chat_id, "direction": "out", "text": text, "transport": transport}
        ds.append(root, "chat", row if ts is _NO_TIME else {**row, "ts": ts})


def _dated_store(root, *, past_range=False):
    """``_reading_store``'s timed shape, then live rows a date bound must judge as the filter does: zones whose text sorts
    unlike their time, a naive time, a date alone, padding, a fraction, a number and a falsy one, no time, an unreadable
    one, UTF-8 text, the Presence recipe's transport (``presence_continuation._history_reader``) with its A2A and chat-less
    copies and another thread. In ``past_range`` two UTC conversions overflow after transport, actor and text match."""
    _reading_store(root, "timed")
    _append_dated(root, (
        ("2026-11-29T06:00:40+05:00", 1, "zone ahead", {"provider": "telegram"}),
        ("2026-11-28T23:00:45-02:00", 501, "zone behind", {"provider": "telegram"}),
        ("2026-11-29T01:00:42", None, "naive time", {}), ("2026-11-29", 1, "a date alone", {}),
        (" 2026-11-29T01:00:44Z ", 1, "padded", {}), ("2026-11-29T01:00:46.500000Z", 501, "a fraction", {}),
        (20261129, 1, "a number", {}), (0, 1, "a falsy number", {}), (_NO_TIME, 1, "no time", {}),
        ("yesterday", 1, "unreadable", {}), ("2026-11-29T01:00:48Z", 1, "Привет, мир 👋 — ÜNÏCÖDÉ", {}),
        ("2026-11-29T01:00:20Z", 1, "slack early", _SLACK), ("2026-11-29T01:00:49Z", -42, "slack a2a", _SLACK),
        ("2026-11-29T01:00:50Z", 1, "slack in thread", _SLACK), ("2026-11-29T01:00:51Z", None, "slack chat-less", _SLACK),
        ("2026-11-29T01:00:52Z", 501, "slack other thread", {**_SLACK, "thread_id": "th-2"}),
        *(_PAST_RANGE if past_range else ())))


_FILTERED_CALLS = {
    "narrow": {"count": 7, "date_from": _NARROW},
    "both ends": {"count": 100, "date_from": _NARROW, "date_to": "2026-11-29T01:00:50+00:00"},
    "to the first instant": {"count": 100, "date_to": "2026-11-29T00:00:00Z"},
    "provider and both ends": {"count": 5, "provider": "telegram", "date_from": "2026-11-29T01:00:20Z",
                               "date_to": "2026-11-29T01:00:58Z"},
    "recipe narrow": {"count": 100, **_SLACK, "date_from": _NARROW},
    "recipe wide": {"count": 100, **_SLACK, "date_from": _WIDE},
    "recipe wide, offset": {"count": 2, "offset": 1, **_SLACK, "date_from": _WIDE},
    "UTF-8 substring": {"count": 5, "date_from": _NARROW, "search": "ПРИВЕТ"},
    "substring of imports": {"count": 5, "date_from": _WIDE, "search": "imported"},
    "past the end": {"count": 5, "offset": 1000, "date_from": _NARROW},
    "actor": {"count": 5, "date_from": _NARROW, "actor_id": "user-1"},
    "unknown key": {"count": 5, "date_from": _NARROW, "unknown": "x"},
    "recipe, no date": {"count": 100, **_SLACK},
    "provider, no date, offset": {"count": 2, "offset": 1, "provider": "telegram"},
    "actor, no date": {"count": 5, "actor_id": "user-1"},
    "absent, no date": {"count": 5, "conversation_id": "C404"},
    "UTF-8 substring, no date": {"count": 5, "search": "ПРИВЕТ"},
    "substring of a recipe, no date": {"count": 5, "search": "THREAD", **_SLACK},
    "substring past the end, no date": {"count": 5, "offset": 1000, "search": "row"},
    "bad bound": {"count": 5, "date_from": "not a date"},
    "bound past year 1": {"count": 5, "date_to": "0001-01-01T00:00:00+01:00"},
}
_PAST_RANGE_CALLS = {
    "refused by provider first": {"count": 5, "provider": "telegram", "date_from": _WIDE},
    "refused by actor first": {"count": 5, "actor_id": "marker-actor", "search": "before year one", "date_from": _WIDE},
    "substring skips overflow": {"count": 5, "search": "in range", "date_from": _WIDE},
    "substring reaches overflow": {"count": 5, "search": "before year one", "date_from": _WIDE},
    "reached by the date check": {"count": 5, "date_from": _WIDE},
}


def _every_row(monkeypatch):
    """One reader of every row in stored order in place of the dated and the overlapped read: ``predicate`` alone decides."""
    for name in ("dated_rows", "whole_stream"):
        monkeypatch.setattr(cc, name, lambda root, *, upper, matches=None: ds.iter_rows(root, "chat", upper=upper))


def _narrow_windows(monkeypatch, coordinates=64):
    """``whole_stream`` reads a small store as a history longer than one window, whichever SQLite runs the test."""
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "WAL")
    monkeypatch.setattr(cc, "_WINDOW", coordinates)


def _limit_threads(monkeypatch, allowed):
    """From here the system starts ``allowed`` of ``whole_stream``'s threads and refuses the next: the ones it was asked for."""
    start, tried = threading.Thread.start, []

    def limited(thread):
        if thread.name.startswith("chat-stream"):
            tried.append(thread)
            if len(tried) > allowed:
                raise RuntimeError("can't start new thread")
        start(thread)

    monkeypatch.setattr(threading.Thread, "start", limited)
    return tried


def _importing_store(root):
    _dialogue.seed(root, archives={"chat_20261128T000000.jsonl": [
        {"ts": "2026-11-28T00:00:00Z", "chat_id": 1, "direction": "out", "text": "archived"}]})
    ds.ensure(root)
    ds.append(root, "chat", {"ts": "2026-11-29T01:00:41Z", "chat_id": 1, "direction": "out", "text": "live"})
    return Memory(drive_root=root)


def test_filtered_pages_are_the_read_of_every_rows_pages(tmp_path, monkeypatch):
    """A date bound, a transport filter (the Presence recipe, narrow and wide), an actor, a substring or an unknown key,
    alone or together, at any page and continued by its snapshot, answers byte for byte as one reader of every row in
    stored order, over a fully imported store and one still importing. The filter's own parse judges the stamps, so a
    zone, a naive time or a number keeps its row. The legacy substring and transport filters decide whether an
    overflowing time is reached. A bad bound of the caller's is refused before any read."""
    _narrow_windows(monkeypatch, 4096)
    _dated_store(tmp_path / "imported")
    (tmp_path / "past").mkdir()
    _append_dated(tmp_path / "past", (("2026-11-29T01:00:41Z", 1, "in range", {"provider": "telegram"}), *_PAST_RANGE))
    memory, past = (Memory(drive_root=tmp_path / name) for name in ("imported", "past"))
    pending = _importing_store(tmp_path / "importing")
    dated = {name: memory.chat_history(**call) for name, call in _FILTERED_CALLS.items()}
    token = re.search(r"snapshot=([0-9a-f]{64})", dated["narrow"]).group(1)
    dated_next = memory.chat_history(count=7, offset=7, date_from=_NARROW, snapshot=token)
    found = memory.chat_history(count=7, search="ROW")
    token_found = re.search(r"snapshot=([0-9a-f]{64})", found).group(1)
    found_next = memory.chat_history(count=7, offset=7, search="row", snapshot=token_found)
    dated_past = {name: past.chat_history(**call) for name, call in _PAST_RANGE_CALLS.items()}
    unknown = pending.chat_history(date_from=_WIDE)
    _every_row(monkeypatch)
    assert {name: memory.chat_history(**call) for name, call in _FILTERED_CALLS.items()} == dated
    assert memory.chat_history(count=7, offset=7, date_from=_NARROW, snapshot=token) == dated_next
    assert memory.chat_history(count=7, search="ROW") == found
    assert memory.chat_history(count=7, offset=7, search="row", snapshot=token_found) == found_next
    assert {name: past.chat_history(**call) for name, call in _PAST_RANGE_CALLS.items()} == dated_past
    assert pending.chat_history(date_from=_WIDE) == unknown
    assert unknown.startswith("Showing 1 of 1 observed messages") and "completeness unknown" in unknown
    assert any(line.endswith("live") for line in unknown.splitlines())
    assert dated["narrow"].startswith("Showing 7 of ") and dated_next.startswith("Showing 7 of "), dated_next
    assert dated["recipe narrow"].startswith("Showing 2 of 2 messages"), dated["recipe narrow"]
    assert dated["recipe wide"].startswith("Showing 3 of 3 messages"), dated["recipe wide"]
    assert "zone ahead" in dated["both ends"] and "zone behind" in dated["both ends"], "each at its time, not its text"
    assert "Привет" in dated["UTF-8 substring"], dated["UTF-8 substring"]
    assert "Привет" in dated["UTF-8 substring, no date"], dated["UTF-8 substring, no date"]
    assert dated["recipe, no date"].splitlines()[2:] == dated["recipe wide"].splitlines()[2:]
    assert found_next.startswith("Showing 7 of ") and found_next != found, found_next
    assert dated["bad bound"] == "⚠️ TOOL_ERROR (chat_history): date_from must be an ISO-8601 timestamp"
    assert dated["bound past year 1"].startswith("⚠️ TOOL_ERROR (chat_history): "), dated["bound past year 1"]
    assert dated_past["refused by provider first"].startswith("Showing 1 of 1 messages")
    assert dated_past["refused by actor first"].startswith("(no messages matching query).")
    skipped = dated_past["substring skips overflow"]
    assert skipped.startswith("Showing 1 of 1 messages") and "in range" in skipped
    error = "⚠️ TOOL_ERROR (chat_history): date value out of range"
    assert dated_past["substring reaches overflow"] == dated_past["reached by the date check"] == error


def test_a_dated_read_decodes_only_the_rows_its_stamps_can_keep(tmp_path, monkeypatch):
    """The stamps come from the room/time index alone (covering, no sort); a body is fetched and decoded only for a row
    outside A2A whose time the filter's own check keeps or cannot judge (the zones past year 1 and 9999, which the
    provider then refuses), narrow or wide, while the read of every row decodes them all."""
    from ouroboros.memory import chat_history_period

    _dated_store(tmp_path, past_range=True)
    _append_dated(tmp_path, ((_NARROW, chat, "page marker", {}) for chat in (None, 0) for _ in range(15)))
    upper, stored, memory, tally = ds.stream_end(tmp_path, "chat"), ds.counts(tmp_path)["chat"], Memory(tmp_path), {}
    monkeypatch.setattr(cc, "_PROBES", 13)
    with ds.transaction(tmp_path, write=False) as conn:
        for query, cursor in cc._STAMP_SCANS:  # chat-less rows, then every non-A2A chat
            plan = " | ".join(str(r[-1]) for r in conn.execute("EXPLAIN QUERY PLAN " + query, (*cursor, upper, 13)))
            assert "SEARCH" in plan and "COVERING INDEX dialogue_room_ts" in plan and "TEMP B-TREE" not in plan, plan
    rows = [entry.row for entry in ds.iter_rows(tmp_path, "chat") if not is_a2a_chat_id(entry.row.get("chat_id"))]

    def counted(name, real, size=lambda _result: 1):
        def call(*args, **kwargs):
            result = real(*args, **kwargs)
            tally[name] = tally.get(name, 0) + size(result)
            return result
        return call

    def fetched(in_period, row):
        try:
            return in_period(row.get("ts"))
        except Exception:  # undecided by its time: fetched, and the filter decides
            return True

    monkeypatch.setattr(ds, "_page", counted("bodies", ds._page, lambda page: len(json.loads(page))))
    monkeypatch.setattr(ds, "decode", counted("decodes", ds.decode))
    batches, scan, dated_rows = [], cc._stamp_pages, cc.dated_rows

    def measured(root, end):
        for batch in scan(root, end):
            batches.append(len(batch))
            yield batch

    monkeypatch.setattr(cc, "_stamp_pages", measured)
    pages, empty = {}, "2100-01-01T00:00:00Z"
    for bound in (_NARROW, _WIDE, empty):
        batches.clear()
        expected, tally = sum(fetched(chat_history_period({"date_from": bound}), row) for row in rows), {}
        pages[bound] = memory.chat_history(count=5, provider="telegram", date_from=bound)
        assert tally == {"bodies": expected, "decodes": expected} and expected < len(rows) < stored, (bound, tally)
        assert max(batches) == 13 and sum(batches) == len(rows), (bound, batches)
        assert pages[bound].startswith("(no messages matching query)." if bound == empty else "Showing 5 of ")
    batches.clear()
    tally = {}
    assert memory.chat_history(count=5, provider="telegram").startswith("Showing 5 of ")
    assert not batches and tally["decodes"] == stored
    _every_row(monkeypatch)
    for bound, page in pages.items():
        tally = {}
        assert memory.chat_history(count=5, provider="telegram", date_from=bound) == page, bound
        assert tally["decodes"] == stored, tally  # every row, A2A included, as before
    # An append after capture, even one sorting inside the index range, cannot enter that range.
    _append_dated(tmp_path, (("2026-11-29T01:00:41.123456Z", 0, "later marker", {}),))
    tally = {}
    assert list(dated_rows(tmp_path, upper=upper, matches=lambda stamp: stamp.endswith("41.123456Z"))) == []
    assert not tally


def test_an_exact_filter_judges_the_decoded_id_however_its_line_spells_it(tmp_path, monkeypatch):
    """The asked id is compared with ``str`` of the decoded value, which the stored line can spell otherwise (``\\u``
    escapes, an escaped slash, NUL, a number, a truth value, a list): the bytes of a line prove no row's absence."""
    _narrow_windows(monkeypatch, 1024)
    spellings = {"C7": ('"C7"', r'"\u00437"'), "a/b": ('"a/b"', r'"a\/b"'), "7": ("7", '"7"', r'"\u0037"'),
                 "1000.0": ("1e3", "1000.0", '"1000.0"'), "True": ("true", '"True"'), "x\0y": (r'"x\u0000y"',),
                 "['a']": ('["a"]',), "0": ('"0"',), "None": ('"None"',), "C404": ()}
    others = ('" C7 "', "0", "false", "null", '""')  # values no asked id equals: a falsy one reads as absent
    lines = [f'{{"ts":"{_stamp(0)}","chat_id":1,"direction":"in","text":"t","transport":{{"conversation_id":{spelling}}}}}\n'
             for spelled in (*spellings.values(), others) for spelling in spelled]
    _dialogue.seed(tmp_path, live={"chat": [*lines, f'{{"ts":"{_stamp(0)}","chat_id":1,"text":"no transport"}}\n']})
    _dialogue.import_all(tmp_path)
    memory = Memory(drive_root=tmp_path)
    for value, spelled in spellings.items():
        kept, page = len(spelled), memory.chat_history(count=9, conversation_id=value)
        assert page.startswith(f"Showing {kept} of {kept} messages" if kept else "(no messages matching query)."), (value, page)


def test_a_row_that_cannot_be_read_fails_every_query(tmp_path, monkeypatch):
    """A filter or search that no row answers is refused when a row cannot be decoded, although the row spells neither the
    id nor the words and SQLite may still read it as JSON. An arrival whose record names no source is a row like any other."""
    _narrow_windows(monkeypatch)
    for text in ("one", "two", "three"):
        ds.append(tmp_path, "chat", {"ts": _stamp(0), "chat_id": 1, "direction": "out", "text": text})
    monkeypatch.setattr(cc, "_WINDOW", ds.stream_end(tmp_path, "chat") - 1)  # all rows in one window, as in one page
    memory, calls = Memory(drive_root=tmp_path), ({"conversation_id": "C404"}, {"search": "absent"}, {"search": "arrival"})
    arrival, damaged = b'{"type":"place_arrival","text":"arrival"}', list(ds.iter_rows(tmp_path, "chat"))[1].seq
    refused = [("body", b"{", "TEXT"), ("body", b'{"text":"C4\xff4"}', "TEXT"), ("body", b'{"text":"x"}\0{', "TEXT"),
               ("body", arrival, "BLOB"), ("dispatch_input", b"{", "TEXT"), ("dispatch_input", b"{}", "BLOB")]
    read = [("dispatch_input", value, "TEXT") for value in (None, b"{}", b"[]", b'{"place_context_source_ref":null}')]
    for column, value, kind in refused + read:
        with ds.transaction(tmp_path, write=True) as conn:
            conn.execute("UPDATE dialogue SET body=CAST(? AS TEXT),dispatch_input=NULL WHERE stream='chat' AND seq=?", (arrival, damaged))
            conn.execute(f"UPDATE dialogue SET {column}=CAST(? AS {kind}) WHERE stream='chat' AND seq=?", (value, damaged))
        answers = [memory.chat_history(**call) for call in calls]
        starts = (["⚠️ TOOL_ERROR (chat_history): "] * 3 if (column, value, kind) in refused else
                  ["(no messages matching query)."] * 2 + ["Showing 1 of 1 messages"])
        assert all(map(str.startswith, answers, starts)), (column, value, answers)
        with monkeypatch.context() as alone:
            _every_row(alone)
            assert [memory.chat_history(**call) for call in calls] == answers, (column, value)


def test_overlapped_windows_answer_as_one_reader(tmp_path, monkeypatch):
    """``whole_stream`` gives one reader's rows in its order wherever a window ends, in windows narrower than a row and
    although a later window is read first. Every window is captured once, within its caller's wait budget, and at most
    ``_AHEAD`` run ahead of the consumer; a failed one raises after the rows before it and no thread outlives the read."""
    _narrow_windows(monkeypatch)
    _dated_store(tmp_path)
    upper, real, asked, later = list(ds.iter_rows(tmp_path, "chat"))[-1].seq, ds._page, [], threading.Event()
    alone = list(ds.iter_rows(tmp_path, "chat", upper=upper))
    for coordinates in (alone[1].seq, alone[1].seq + 1, 64):  # a row first in its window, last in it, over several
        monkeypatch.setattr(cc, "_WINDOW", coordinates)
        assert list(cc.whole_stream(tmp_path, upper=upper)) == alone, coordinates
    assert min(row.length for row in alone) > cc._WINDOW

    def windows(conn, where, bounds):
        asked.append(bounds[0])
        assert store.bounded_wait(60) == 5, "a window waits no longer than its caller may"
        if bounds[0] == 0:
            assert later.wait(60), "the second window waits for the first"
        page = real(conn, where, bounds)
        if bounds[0] == cc._WINDOW:
            later.set()
        return page

    monkeypatch.setattr(ds, "_page", windows)
    with store.acquisition_budget(5):
        assert list(cc.whole_stream(tmp_path, upper=upper)) == alone
        assert sorted(asked) == list(range(0, upper, cc._WINDOW))
        asked.clear()
        rows = cc.whole_stream(tmp_path, upper=upper)
        assert next(rows) == alone[0]
        rows.close()
    assert sorted(asked) == [cc._WINDOW * index for index in range(cc._AHEAD + 1)]
    broken, taken = alone[len(alone) // 2].seq, []

    def fail(conn, where, bounds):
        if bounds[0] <= broken < bounds[1]:
            raise ds.StoreLost("database disk image is malformed")
        return real(conn, where, bounds)

    monkeypatch.setattr(ds, "_page", fail)
    with pytest.raises(ds.StoreLost, match="malformed"):
        for row in cc.whole_stream(tmp_path, upper=upper):
            taken.append(row)
    assert taken == [row for row in alone if row.seq < broken]
    assert not [thread.name for thread in threading.enumerate() if thread.name.startswith("chat-stream")]


def _on_opening(monkeypatch, before):
    """``before(n)`` runs as the ``n``-th read of ``whole_stream``'s threads is opened, ahead of its snapshot; the list
    returned grows by one with each snapshot they take."""
    real, numbers, opened = ds.transaction, itertools.count(), []

    @contextlib.contextmanager
    def opening(*args, **kwargs):
        windowed = threading.current_thread().name.startswith("chat-stream")
        if windowed:
            before(next(numbers))
        with real(*args, **kwargs) as conn:
            if windowed:
                opened.append(True)
            yield conn

    monkeypatch.setattr(ds, "transaction", opening)
    return opened


def test_no_window_shows_an_older_state_than_a_lower_one(tmp_path, monkeypatch):
    """Every row is edited, the last one first, while a slow window is still being opened. One reader that finds a row
    edited finds all later ones edited; so do windows read at once, for none opens before a lower one has its snapshot."""
    _narrow_windows(monkeypatch)
    seqs = [ds.append(tmp_path, "chat", {"ts": _stamp(n), "chat_id": 1, "direction": "out", "text": "as sent"}).seq
            for n in range(cc._AHEAD + 2)]
    upper = ds.stream_end(tmp_path, "chat")
    assert len({seq // cc._WINDOW for seq in seqs}) == len(seqs), "a window holds one row at most"

    def edit():
        for seq in reversed(seqs):
            ds.revise_text(tmp_path, "chat", seq, "edited")

    def slow_first(number):
        if number == 0:
            threading.Event().wait(0.3)  # the others may open meanwhile, if they do not wait for this one
            editor = threading.Thread(target=edit)
            editor.start()
            editor.join()

    _on_opening(monkeypatch, slow_first)
    assert [row.row["text"] for row in cc.whole_stream(tmp_path, upper=upper)] == ["edited"] * len(seqs)


@pytest.mark.parametrize("refused", [0, 2, 7], ids=["the first", "one of the first", "a later one"])
def test_a_window_refused_before_its_snapshot_ends_the_read_in_its_turn(tmp_path, monkeypatch, refused):
    """The store stays busy from one window on. The rows before it are given, its refusal is raised, no window past it is
    asked for (each would wait out the same budget) and none waits for the snapshot it never had."""
    _narrow_windows(monkeypatch)
    _dated_store(tmp_path)
    upper, alone = ds.stream_end(tmp_path, "chat"), list(ds.iter_rows(tmp_path, "chat"))
    assert upper > (refused + cc._AHEAD) * cc._WINDOW
    numbers, taken = [], []

    def busy(number):
        numbers.append(number)
        if number >= refused:
            raise ds.StoreBusy("the store stays busy")

    opened = _on_opening(monkeypatch, busy)
    with pytest.raises(ds.StoreBusy, match="stays busy"):
        for row in cc.whole_stream(tmp_path, upper=upper):
            taken.append(row)
    assert taken == [row for row in alone if row.seq < refused * cc._WINDOW]
    assert numbers == list(range(refused + 1)) and len(opened) == refused
    assert not [thread.name for thread in threading.enumerate() if thread.name.startswith("chat-stream")]


def test_without_all_its_threads_the_caller_captures_each_window_once(tmp_path, monkeypatch):
    """A history of one window, a store without WAL and a container that refuses a thread, whichever one it is, are read
    by the caller alone: every window is captured once, in its order, and none by a thread that did start. The first two
    ask for no pool, and the last one's has ended before the caller reads. Without WAL, where each read waits for a commit,
    a window is as wide as the threads' together."""
    def read_alone(root, allowed, tried, width=1):
        upper, rows, real, captured = ds.stream_end(root, "chat"), list(ds.iter_rows(root, "chat")), ds._page, []
        pool, pools = cc.ThreadPoolExecutor, []

        def page(conn, where, bounds):
            captured.append((threading.current_thread(), bounds[0]))
            assert not any(thread.is_alive() for thread in asked)
            return real(conn, where, bounds)

        with monkeypatch.context() as limits:
            limits.setattr(ds, "_page", page)
            limits.setattr(cc, "ThreadPoolExecutor", lambda *args, **kwargs: pools.append(args) or pool(*args, **kwargs))
            asked = _limit_threads(limits, allowed)
            assert list(cc.whole_stream(root, upper=upper)) == rows
        assert captured == [(threading.current_thread(), lower) for lower in range(0, upper, width * cc._WINDOW)], allowed
        assert len(asked) == tried and len(pools) == bool(tried)
        return len(captured)

    _narrow_windows(monkeypatch, 1 << 20)
    _dated_store(tmp_path / "wal")
    assert read_alone(tmp_path / "wal", 0, 0) == 1
    monkeypatch.setattr(cc, "_WINDOW", 1024)
    for allowed in range(cc._AHEAD):
        assert read_alone(tmp_path / "wal", allowed, allowed + 1) > cc._AHEAD + 1
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "PERSIST")
    monkeypatch.setattr(cc, "_WINDOW", 16)
    for tier in (ds.TIER_ENFORCED, ds.TIER_NAME):
        (tmp_path / tier).mkdir()
        monkeypatch.setattr(ds, "probed_tier", lambda _root, tier=tier: tier)
        _append_dated(tmp_path / tier, ((_NARROW, 1, "one", {}), (_NARROW, 1, "two", {})))
        assert ds.header_tier(tmp_path / tier) == tier
        assert read_alone(tmp_path / tier, 0, 0, cc._AHEAD) > 1


@pytest.mark.parametrize("journal, coordinates, threads", [
    ("WAL", 512, True), ("WAL", 1 << 20, True), ("WAL", 512, False), ("PERSIST", 512, True),
], ids=["threads", "one window", "no thread", "no WAL"])
def test_a_window_past_the_length_limit_is_split_in_its_own_snapshot(tmp_path, monkeypatch, journal, coordinates, threads):
    """Whoever captures the windows, a row revised to more bytes than several of them span is read once, at its unchanged
    coordinate. Rows of a window that only together pass SQLite's length limit are all read, from the snapshot that was
    refused; a row past it alone fails the read after the rows of the windows before. ``coordinates``: what one read spans."""
    _narrow_windows(monkeypatch, coordinates if journal == "WAL" else coordinates // cc._AHEAD)
    monkeypatch.setattr(store, "_journal_mode", lambda *_: journal)
    seqs = [ds.append(tmp_path, "chat", {"ts": _stamp(n), "chat_id": 1, "direction": "out", "text": f"row {n}"}).seq
            for n in range(20)]
    long, beside = seqs[10], seqs[11]
    ds.revise_text(tmp_path, "chat", long, "a longer text " * 300)
    upper, real, alone = ds.stream_end(tmp_path, "chat"), ds._page, list(ds.iter_rows(tmp_path, "chat"))
    assert [row.seq for row in alone] == seqs and long // coordinates == beside // coordinates
    if not threads:
        _limit_threads(monkeypatch, 0)
    assert list(cc.whole_stream(tmp_path, upper=upper)) == alone
    with ds.transaction(tmp_path, write=False) as conn:
        limit = len(real(conn, "WHERE stream='chat' AND seq=?", (long,)))
    refused, revised = [], threading.Thread(target=ds.revise_text, args=(tmp_path, "chat", beside, "revised meanwhile"))

    def limited(conn, where, params):
        page = real(conn, where, params)
        if len(page) > limit:
            if not refused and journal == "WAL":  # another writer, between the refused page and the smaller ones
                revised.start()
                revised.join()
            refused.append(params)
            raise sqlite3.DataError("string or blob too big")
        return page

    monkeypatch.setattr(ds, "_page", limited)
    assert list(cc.whole_stream(tmp_path, upper=upper)) == alone and refused
    assert (ds.row_at(tmp_path, "chat", beside).row["text"] == "revised meanwhile") == (journal == "WAL")
    limit, taken = limit - 1, []
    with pytest.raises(ds.StoreLost, match="too big"):
        for row in cc.whole_stream(tmp_path, upper=upper):
            taken.append(row)
    assert taken == [row for row in alone if row.seq < long // coordinates * coordinates]
    assert bool(taken) == (upper > coordinates)


@pytest.mark.skipif(not hasattr(sqlite3.Connection, "setlimit"), reason="Connection.setlimit needs Python 3.11+")
def test_many_short_rows_are_read_where_the_list_of_their_coordinates_passes_the_length_limit(tmp_path, monkeypatch):
    """SQLite's own limit stands one byte below the JSON list of one page's coordinates, so below a window's too. A
    refused page is cut by its bounds, in the same read, and every row is read once, in order."""
    _dialogue.seed(tmp_path, live={"chat": [
        {"ts": _stamp(0), "chat_id": 1, "direction": "out", "text": f"row {n}"} for n in range(3_000)]})
    _dialogue.import_all(tmp_path)
    rows, upper, transaction = list(ds.iter_rows(tmp_path, "chat")), ds.stream_end(tmp_path, "chat"), ds.transaction
    assert len(rows) == 3_000 and upper <= cc._WINDOW, "one window holds them all"
    limit, reads = len(json.dumps([row.seq for row in rows[:cc._WINDOW_PAGE]], separators=(",", ":"))) - 1, []

    @contextlib.contextmanager
    def limited(*args, **kwargs):
        with transaction(*args, **kwargs) as conn:
            reads.append(conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, limit))
            try:
                yield conn
            finally:
                conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, reads[-1])

    monkeypatch.setattr(ds, "transaction", limited)
    assert list(cc.whole_stream(tmp_path, upper=upper)) == rows and len(reads) == 1


def test_a_window_of_many_short_rows_is_decoded_a_bounded_page_at_a_time(tmp_path, monkeypatch):
    """A window may hold more short rows than are to be decoded at once: its one read captures them ``_WINDOW_PAGE`` to
    a page, each row once, in order, and finds a page's end by the key its rows are read by."""
    _append_dated(tmp_path, [(_stamp(n), 1, f"row {n}", {}) for n in range(50)])
    rows, upper, transaction = list(ds.iter_rows(tmp_path, "chat")), ds.stream_end(tmp_path, "chat"), ds.transaction
    with transaction(tmp_path, write=False) as conn:
        plan = " | ".join(str(r[-1]) for r in conn.execute("EXPLAIN QUERY PLAN " + cc._PAGE_END, (0, upper, 1)))
    assert "PRIMARY KEY (stream=? AND seq>? AND seq<?)" in plan and "TEMP B-TREE" not in plan, plan
    decoded, reads, sizes = ds._decoded, [], []

    def counted(*pages):
        records = decoded(*pages)
        sizes.append(len(records))
        return records

    monkeypatch.setattr(cc, "_WINDOW_PAGE", 20)
    monkeypatch.setattr(ds, "_decoded", counted)
    monkeypatch.setattr(ds, "transaction", lambda *args, **kwargs: reads.append(kwargs) or transaction(*args, **kwargs))
    assert list(cc.whole_stream(tmp_path, upper=upper)) == rows and len(reads) == 1 and sizes == [20, 20, 10]


def test_only_an_undated_query_over_a_finished_import_reads_in_windows(tmp_path, monkeypatch):
    """A filter or a search of ``chat_history`` reads a finished import in windows, and a row that lands while it reads
    stays outside its frozen end. A page without a query, a date bound, another consumer's read of the whole stream and a
    history still importing keep their own readers."""
    root, real, landed, gate = tmp_path / "finished", ds.transaction, [], threading.RLock()
    _narrow_windows(monkeypatch)
    _append_dated(root, ((_NARROW, 1, "first row", {"provider": "telegram"}),))
    monkeypatch.setattr(cc, "_WINDOW", ds.stream_end(root, "chat") - 1)  # the second window could reach past the end
    memory, pending = Memory(drive_root=root), _importing_store(tmp_path / "importing")

    def landing(*args, **kwargs):
        if threading.current_thread().name.startswith("chat-stream"):
            with gate:  # no window is read before the row lands
                if not landed:
                    landed.append(True)
                    _append_dated(root, ((_NARROW, 1, "a row that landed", {"provider": "telegram"}),))
        return real(*args, **kwargs)

    monkeypatch.setattr(ds, "transaction", landing)
    page = memory.chat_history(search="ROW")
    assert landed and page.startswith("Showing 1 of 1 messages") and "landed" not in page, page
    assert memory.chat_history(search="ROW").startswith("Showing 2 of 2 messages")
    taken, windows = [], cc.whole_stream
    monkeypatch.setattr(cc, "whole_stream", lambda root, *, upper: taken.append(root) or windows(root, upper=upper))
    assert memory.chat_history(provider="telegram").startswith("Showing 2 of 2 messages") and taken == [root]
    memory.chat_history(), memory.chat_history(date_from=_WIDE), pending.chat_history(search="live")
    everything = memory.read_chat_generations()[0]
    assert memory.read_chat_generations(predicate=lambda row: True)[0] == everything and len(everything) == 2
    assert memory.read_chat_generations(exclude_a2a=True)[0] == everything and taken == [root]


def test_a_timed_store_without_its_reading_index_reads_every_row(tmp_path):
    _reading_store(tmp_path, "timed", indexed=False)
    assert cc.reading_tail(tmp_path, upper=ds.stream_end(tmp_path, "chat"), want=5) is None
    entries, coverage = Memory(drive_root=tmp_path).read_chat_generations(exclude_a2a=True, newest=5)
    assert "reading_tail" not in coverage and coverage["matched_rows"] == len(entries) > 5


def test_an_unfiltered_page_reads_scalar_keys_and_only_its_own_bodies(tmp_path, monkeypatch):
    """The many-room shape, one page of 5, against the read of every row. Counted apart: reading keys returned
    (``chat_chain._scalars``; neither SQLite's index visits nor its internal body parses are counted), bodies Python
    selects (``dialogue_store._page``) and decodes, and rows rendered."""
    import ouroboros.dialogue_provenance as dprov

    _reading_store(tmp_path, "rooms")
    stored, memory, tally = ds.counts(tmp_path)["chat"], Memory(drive_root=tmp_path), {}

    def counted(name, real, size=lambda _result: 1):
        def call(*args, **kwargs):
            result = real(*args, **kwargs)
            tally[name] = tally.get(name, 0) + size(result)
            return result
        return call

    monkeypatch.setattr(cc, "_scalars", counted("keys", cc._scalars, len))
    monkeypatch.setattr(ds, "_page", counted("bodies", ds._page, lambda page: len(json.loads(page))))
    monkeypatch.setattr(ds, "decode", counted("decodes", ds.decode))
    monkeypatch.setattr(dprov, "dialogue_text", counted("renders", dprov.dialogue_text))
    page = memory.chat_history(count=5)
    bounded, tally = tally, {}
    monkeypatch.setattr(cc, "reading_tail", lambda *args, **kwargs: None)
    assert memory.chat_history(count=5) == page
    whole = tally
    assert bounded["bodies"] == bounded["decodes"] == 5 and bounded["renders"] == whole["renders"] >= 5, bounded
    assert bounded["keys"] <= 5 + 27, bounded  # the window, each untimed chat's greatest below it; no timed row
    assert whole["decodes"] == stored and "keys" not in whole, whole


def test_an_offset_page_decodes_only_its_own_rows(tmp_path, monkeypatch):
    _reading_store(tmp_path, "rooms")
    memory, decoded, real = Memory(drive_root=tmp_path), [], ds.decode
    monkeypatch.setattr(ds, "decode", lambda body: decoded.append(body) or real(body))
    page = memory.chat_history(count=5, offset=20)
    assert len(decoded) == 5 and page.startswith("Showing 5 of "), page
    monkeypatch.setattr(cc, "reading_tail", lambda *args, **kwargs: None)
    assert memory.chat_history(count=5, offset=20) == page


def test_the_tail_statements_walk_their_indexes(tmp_path):
    _reading_store(tmp_path, "timed")
    big, sql = 1 << 62, cc._tail_sql()
    params = {"counts": (big,), "newest": (big, 5), "greatest": (big, "[1, 501]"), "greatest_null": (big,),
              "keys": ("[1, 2]",), "timed": (_TIMED, big, 5), "timed_since": (_TIMED, big, "2026-11-29T01:00:00Z", 5)}
    assert set(params) == set(sql)
    with ds.transaction(tmp_path, write=False) as conn:
        for name, statement in sql.items():
            plan = " | ".join(str(row[-1]) for row in conn.execute("EXPLAIN QUERY PLAN " + statement, params[name]))
            assert "TEMP B-TREE" not in plan, (name, plan)
            if name in ("greatest", "greatest_null", "timed", "timed_since"):
                assert "dialogue_room_reading" in plan, (name, plan)


def test_a_run_of_timed_rows_behind_the_untimed_rooms_is_not_walked(tmp_path):
    """Three untimed rooms, each with more rows than a page, behind a growing run of a timed room's rows: the same pages as
    the whole read's, chosen with the same SQLite work (instructions; the exact count, which visits every room-index
    entry, stands outside it)."""
    work = {}
    for run in (32, 256):
        root = tmp_path / str(run)
        rows = [{"ts": _stamp(second), "chat_id": (1, 501, 502)[second % 3], "direction": "out", "text": f"said {second}"}
                for second in range(120)]
        rows += [{"ts": _stamp(second), "chat_id": _TIMED, "direction": "in", "type": "place_arrival",
                  "text": f"arrival {second}", "source_order": {"time": _stamp(second), "order": second},
                  **({"historical_import": {"source": "invented"}} if second == 120 else {})}
                 for second in range(120, 120 + run)]
        _dialogue.seed(root, live={"chat": rows})
        _dialogue.import_all(root)
        place_arrivals._dialogue_indexes(root)
        _stored, order = _whole_order(root)
        upper, total, sql = ds.stream_end(root, "chat"), len(order), cc._tail_sql()
        assert total == 120 + run
        for want in (1, 5, run + 7, total):
            assert cc.reading_tail(root, upper=upper, want=want) == (order[-want:], total), (run, want)
        steps = []
        with ds.transaction(root, write=False) as conn:
            chats = dict(json.loads(conn.execute(sql["counts"], (upper,)).fetchone()[0]))
            conn.set_progress_handler(lambda: steps.append(1) or 0, 1)
            try:
                page = cc._merged_page(conn, sql, chats, [_TIMED], upper, 5)
            finally:
                conn.set_progress_handler(None, 0)
        assert len(page) == 5
        work[run] = len(steps)
    assert 0 < work[256] <= work[32] + 50, work


def test_project_source_checksum_keeps_legacy_utf8_and_distinguishes_posix_name_bytes():
    import hashlib

    from ouroboros.owner_relay import owner_row_source
    from ouroboros.project_dialogue import entry_matches_source_ref, owner_message_ref_is_valid

    row = {"ts": _stamp(1), "chat_id": 1, "direction": "in", "client_message_id": "opener"}
    literal = {**row, "text": r"café  C:\notes\name_\udcff.txt"}
    byte = {**row, "text": "café  C:\\notes\\name_\udcff.txt"}
    literal_ref, _ = owner_row_source(literal)
    byte_ref, _ = owner_row_source(byte)
    legacy_digest = hashlib.sha256(r"café C:\notes\name_\udcff.txt".encode("utf-8")).hexdigest()
    assert literal_ref["text_sha256"] == legacy_digest
    assert byte_ref["text_sha256"] != legacy_digest
    assert owner_message_ref_is_valid(byte_ref)
    assert entry_matches_source_ref(byte, [byte_ref])
    literal_ref.pop("row_sha256")  # Older refs can distinguish these rows only by the text checksum.
    assert entry_matches_source_ref(literal, [literal_ref])
    assert not entry_matches_source_ref(byte, [literal_ref])


def test_a_failed_history_read_is_a_typed_error_and_a_page_may_quote_one(tmp_path, monkeypatch):
    import sqlite3

    from ouroboros.tools.registry import ToolContext, ToolRegistry

    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="root", project_id="alpha",
                      task_metadata={"root_task_id": "root", "budget_drive_root": str(tmp_path)})
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    registry.set_context(ctx)
    quoted = "⚠️ TOOL_ERROR (chat_history): quoted by my human"
    byte_text = "Report: name_\udcff.txt"
    _dialogue.seed(tmp_path, live={"chat": [
        json.dumps({"ts": _stamp(index), "chat_id": 1, "direction": "in", "text": text}, ensure_ascii=True) + "\n"
        for index, text in enumerate((quoted, byte_text), 1)
    ]})
    _dialogue.import_all(tmp_path)
    good = registry.execute_result("chat_history", {})
    assert good.status == "ok" and quoted in good.text
    label = "[JSON literal] "
    [encoded] = [line[len(label):] for line in good.text.split("\n") if line.startswith(label)]
    assert json.loads(encoded).endswith(byte_text)
    assert good.text.startswith("Showing 2 of 2 messages")

    def broken(*_args, **_kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(Memory, "read_chat_generations", broken)
    failed = registry.execute_result("chat_history", {})
    assert (failed.status, failed.code) == ("error", "TOOL_ERROR")
    assert failed.meta["operation_outcome"] == "completed_no_effect"
    assert "disk I/O error" in failed.text
