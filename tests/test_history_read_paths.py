"""The scalar and body reads of dated and paged chat history, in its public reading order."""
from __future__ import annotations

import json
import re

import pytest

from ouroboros import chat_chain as cc, dialogue_store as ds, place_arrivals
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

    def counting_text(entry):
        rendered.append(entry)
        return real_text(entry)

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


_DATED_CALLS = {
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
    """The read of every row in stored order in place of the dated read: ``predicate`` alone decides, as before it."""
    monkeypatch.setattr(cc, "dated_rows", lambda root, *, upper, matches: ds.iter_rows(root, "chat", upper=upper))


def test_dated_pages_are_the_read_of_every_rows_pages(tmp_path, monkeypatch):
    """A date bound, alone or with a transport filter (the Presence recipe, narrow and wide), an actor, a substring or an
    unknown key, at any page and continued by its snapshot, answers byte for byte as the read of every row in stored
    order, over a fully imported store and one still importing. The filter's own parse judges the stamps, so a zone, a
    naive time or a number keeps its row. The legacy substring and transport filters decide whether an overflowing
    time is reached. A bad bound of the caller's is refused before any read."""
    _dated_store(tmp_path / "imported")
    (tmp_path / "past").mkdir()
    _append_dated(tmp_path / "past", (("2026-11-29T01:00:41Z", 1, "in range", {"provider": "telegram"}), *_PAST_RANGE))
    importing = tmp_path / "importing"
    _dialogue.seed(importing, archives={"chat_20261128T000000.jsonl": [
        {"ts": "2026-11-28T00:00:00Z", "chat_id": 1, "direction": "out", "text": "archived"}]})
    ds.ensure(importing)
    ds.append(importing, "chat", {"ts": "2026-11-29T01:00:41Z", "chat_id": 1, "direction": "out", "text": "live"})
    memory, past, pending = (Memory(drive_root=tmp_path / name) for name in ("imported", "past", "importing"))
    dated = {name: memory.chat_history(**call) for name, call in _DATED_CALLS.items()}
    token = re.search(r"snapshot=([0-9a-f]{64})", dated["narrow"]).group(1)
    dated_next = memory.chat_history(count=7, offset=7, date_from=_NARROW, snapshot=token)
    dated_past = {name: past.chat_history(**call) for name, call in _PAST_RANGE_CALLS.items()}
    unknown = pending.chat_history(date_from=_WIDE)
    _every_row(monkeypatch)
    assert {name: memory.chat_history(**call) for name, call in _DATED_CALLS.items()} == dated
    assert memory.chat_history(count=7, offset=7, date_from=_NARROW, snapshot=token) == dated_next
    assert {name: past.chat_history(**call) for name, call in _PAST_RANGE_CALLS.items()} == dated_past
    assert pending.chat_history(date_from=_WIDE) == unknown
    assert unknown.startswith("Showing 1 of 1 observed messages") and "completeness unknown" in unknown
    assert any(line.endswith("live") for line in unknown.splitlines())
    assert dated["narrow"].startswith("Showing 7 of ") and dated_next.startswith("Showing 7 of "), dated_next
    assert dated["recipe narrow"].startswith("Showing 2 of 2 messages"), dated["recipe narrow"]
    assert dated["recipe wide"].startswith("Showing 3 of 3 messages"), dated["recipe wide"]
    assert "zone ahead" in dated["both ends"] and "zone behind" in dated["both ends"], "each at its time, not its text"
    assert "Привет" in dated["UTF-8 substring"], dated["UTF-8 substring"]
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


def test_update_focus_retains_the_direct_page_and_refuses_one_past_its_bound(tmp_path, monkeypatch):
    """The ordinary ``update_focus`` fixture (``test_cross_focus_awareness``: a running root under the real admission):
    the retained source is the very bytes ``chat_history`` answers the same caller directly, both by the bounded read;
    a page whose answer passes the focus bound, counted on that answer, is refused and nothing is retained."""
    import types

    from ouroboros.task_results import STATUS_RUNNING, write_task_result
    from ouroboros.tools import project_journal as pj
    from ouroboros.tools.control_runtime import _chat_history
    from tests._store_shared import read_result

    served, real = [], cc.reading_tail
    monkeypatch.setattr(cc, "reading_tail", lambda *args, **kwargs: served.append(1) or real(*args, **kwargs))

    def running_root(name):
        data = tmp_path / name
        monkeypatch.setattr("ouroboros.config.DATA_DIR", data)
        write_task_result(data, "root", STATUS_RUNNING, project_id="alpha")
        return data, types.SimpleNamespace(task_id="root", drive_root=data, project_id="alpha", is_direct_chat=False,
                                           event_queue=None,
                                           task_metadata={"root_task_id": "root", "budget_drive_root": str(data)})

    normal, ctx = running_root("normal")
    _reading_store(normal, "timed")
    direct = _chat_history(ctx)
    assert type(direct) is str and direct.startswith("Showing 100 of ")
    assert pj._update_focus(ctx, "Reading the newest conversation", {"reader": "chat_history"}).startswith("OK: focus[root]")
    from tests._source_store_helpers import read_retained_source_bytes

    handle = read_result(normal, "root")["focus"]["source_handle"]
    assert read_retained_source_bytes(normal, "root", handle) == direct.encode("utf-8")

    large, ctx = running_root("large")
    _dialogue.seed(large, live={"chat": [{"ts": _stamp(index), "chat_id": 1, "direction": "out",
                                           "text": f"long answer {index} " + "x" * 3000} for index in range(100)]})
    _dialogue.import_all(large)
    direct = _chat_history(ctx)
    size = len(direct.encode("utf-8"))
    assert size > pj._FOCUS_SOURCE_MAX_BYTES
    refused = pj._update_focus(ctx, "Reading a page too large to retain", {"reader": "chat_history"})
    assert "FOCUS_SOURCE_UNRESOLVED" in refused and f"answered {size} bytes" in refused
    assert "focus" not in read_result(large, "root") and len(served) == 4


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


def test_update_focus_refuses_a_failed_history_read_and_keeps_the_pages_quoting_it(tmp_path, monkeypatch):
    """The same failure is an error at dispatch and no evidence for focus. A page quoting an error marker is a page;
    a workpad starting with the old diagnostic prose is its own bytes."""
    import sqlite3

    from ouroboros.project_facts import project_workpad_path
    from ouroboros.task_results import STATUS_RUNNING, write_task_result
    from ouroboros.tools import project_journal as pj
    from ouroboros.tools.registry import ToolContext, ToolRegistry
    from tests._store_shared import read_result

    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    write_task_result(tmp_path, "root", STATUS_RUNNING, project_id="alpha")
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
    retained, retain = [], pj._retain_focus_source
    monkeypatch.setattr(pj, "_retain_focus_source", lambda *args: retained.append(args[3]) or retain(*args))
    good = registry.execute_result("chat_history", {})
    assert good.status == "ok" and quoted in good.text
    label = "[JSON literal] "
    [encoded] = [line[len(label):] for line in good.text.split("\n") if line.startswith(label)]
    assert json.loads(encoded).endswith(byte_text)
    assert pj._update_focus(ctx, "Reading a page that quotes the words",
                            {"reader": "chat_history"}).startswith("OK: focus[")
    kept = read_result(tmp_path, "root")["focus"]
    assert retained == [good.text] and good.text.startswith("Showing 2 of 2 messages")
    reads = []

    def broken(*_args, **_kwargs):
        reads.append(1)
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(Memory, "read_chat_generations", broken)
    failed = registry.execute_result("chat_history", {})
    assert (failed.status, failed.code) == ("error", "TOOL_ERROR")
    assert failed.meta["operation_outcome"] == "completed_no_effect"
    assert "disk I/O error" in failed.text
    refused = pj._update_focus(ctx, "Reading what failed", {"reader": "chat_history"})
    assert refused == "⚠️ FOCUS_SOURCE_UNRESOLVED (update_focus): chat_history refused: " + failed.text.splitlines()[0]
    assert read_result(tmp_path, "root")["focus"] == kept and len(retained) == 1 and len(reads) == 2
    page = project_workpad_path("alpha")
    page.parent.mkdir(parents=True, exist_ok=True)
    # Workpad focus keeps the page's own line endings, independent of the host writing the fixture.
    previous = kept["source_handle"]
    pages = ["(error reading history: quoted by my human)" + ending for ending in ("\n", "\r\n")]
    for prose in pages:
        page.write_bytes(prose.encode("utf-8"))
        assert pj._update_focus(ctx, "A page that starts with the words",
                                {"reader": "workpad_read"}).startswith("OK: focus[")
        current = read_result(tmp_path, "root")["focus"]["source_handle"]
        assert current != previous
        previous = current
    assert retained[1:] == pages
