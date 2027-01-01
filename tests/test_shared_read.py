"""One message shown in two rooms is read once (DESIGN "Unread"; owner choice A).

A Project's notice to Main is one row counted unread in both rooms (``room_revisions``). Showing
it whole in one room records it read in each room it counted in (``read_ahead_revisions``)
without moving any room's cursor: the room's other unseen messages stay unread, and an unread
room no longer lands on it. The record is lossless and host-owned; only a room's own cursor
passing a revision drops it there. Read is neither an answer nor done.
"""
from __future__ import annotations

import json
import queue
import types
from unittest.mock import Mock

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from ouroboros import chat_chain, dialogue_store as ds, project_admission, projects_registry as registry
from ouroboros.gateway.router import collect_routes
from ouroboros.tools.control_runtime import _send_user_message
from tests.test_main_notice import host as host_fixture
from tests.test_room_appearances import _born_in, _ctx, _notice, _project, _read

host = host_fixture  # the real supervisor handler, bus and store


def _unread(visible, seen, spans):
    """``web/modules/read_ahead.js::unreadCount``: revisions past the cursor, less those read elsewhere."""
    top, floor = max(0, visible), max(0, seen or 0)
    return max(0, top - floor - sum(max(0, min(top, hi) - max(floor + 1, lo) + 1) for lo, hi in spans))


@pytest.fixture
def rooms(tmp_path, host):
    nova = _project(tmp_path, "nova")
    _born_in(tmp_path, "nova-root", nova)
    for text in ("p1: first finding.", "p2: second finding."):
        q = queue.Queue()
        assert _send_user_message(_ctx(tmp_path, "nova-root", nova, q), text).startswith("OK:")
        host.handle(q.get_nowait())
    m3 = _notice(tmp_path, host, "nova-root", nova, "m3: the Titan series are done.")
    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    with TestClient(app) as client:
        yield types.SimpleNamespace(root=tmp_path, nova=nova, m3=m3, client=client, host=host)


def _prefs(rooms, **body):
    response = rooms.client.post("/api/ui/preferences", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _revision(root, chat):
    return int((ds.room(root, chat) or {}).get("revision") or 0)


def test_reading_m3_in_main_leaves_p1_p2_unread_and_the_project_lands_on_p2(rooms):
    nova = str(rooms.nova)
    assert rooms.m3["room_revisions"] == {"1": 1, nova: 3}
    assert (_revision(rooms.root, rooms.nova), _revision(rooms.root, 1)) == (3, 1)
    # Before any reading the Main copy is not silent: unread in Main and in Nova.
    assert _read(rooms.root, rooms.nova)[1]["window"]["latest_message"]["history_id"]
    prefs = _prefs(rooms, shared_read=[rooms.m3["row_address"]])
    assert prefs["read_ahead_revisions"] == {"1": [[1, 1]], nova: [[3, 3]]}
    assert prefs["project_seen_revision"] == {} and prefs["main_seen_revision"] is None  # no cursor moved
    spans = prefs["read_ahead_revisions"][nova]
    assert _unread(3, 0, spans) == 2  # p1 and p2 stay unread in Nova
    # Opening Nova lands on its newest unread message, p2, never again on m3.
    page = _read(rooms.root, rooms.nova)[1]
    by_id = {row.get("history_id"): row.get("text") for row in page["messages"]}
    assert by_id[page["window"]["latest_message"]["history_id"]] == "p2: second finding."
    # Read is not an answer: the work keeps running, nothing is delivered to it.
    from ouroboros.task_results import load_task_result
    assert load_task_result(rooms.root, "nova-root")["status"] == "running"


def test_reading_m3_in_the_project_reads_it_in_main_without_moving_mains_cursor(rooms, host):
    q = queue.Queue()
    later = _ctx(rooms.root, "main-turn", 1, q)
    later.task_metadata = {"origin_message_ref": {"chat_id": 1, "client_message_id": "m1"}}
    _prefs(rooms, main_seen_revision=0)
    ds.append(rooms.root, "chat", {"ts": "2026-10-28T07:00:00Z", "direction": "out", "chat_id": 1,
                                   "task_id": "main-turn", "text": "An unrelated Main reply."}, feed=True)
    prefs = _prefs(rooms, shared_read=[rooms.m3["row_address"]])
    assert prefs["main_seen_revision"] == 0 and prefs["read_ahead_revisions"]["1"] == [[1, 1]]
    assert _unread(_revision(rooms.root, 1), prefs["main_seen_revision"], prefs["read_ahead_revisions"]["1"]) == 1


def test_read_ahead_is_lossless_and_only_a_rooms_own_cursor_drops_it(rooms, host):
    """More distinct read facts than any bound (225, never two adjacent revisions), posted in request-sized
    batches with a stale client and repeats between them: none is evicted or merged away, no cursor moves,
    p1 and p2 stay unread, and only a room's own cursor drops what it covers."""
    nova = str(rooms.nova)
    addresses = [_notice(rooms.root, host, "nova-root", rooms.nova, f"notice {index}")["row_address"] for index in range(450)]
    read = addresses[1::2]  # 225 distinct shared messages; their revisions in each room are pairwise non-adjacent
    for start in range(0, len(read), 50):
        _prefs(rooms, shared_read=read[start:start + 50])
        stale = _prefs(rooms, project_seen_revision={"nova": 0})  # another client's older cursor in between
        assert stale["project_seen_revision"].get("nova", 0) == 0
        _prefs(rooms, shared_read=read[max(0, start - 30):start + 10])  # repeats of facts already held
    prefs = _prefs(rooms, shared_read=read[-3:])
    held = prefs["read_ahead_revisions"][nova]
    assert len(held) == 225 and all(lo == hi for lo, hi in held)  # every distinct fact kept, none merged
    assert len(prefs["read_ahead_revisions"]["1"]) == 225  # the same messages in Main, Main's cursor unset
    assert prefs["project_seen_revision"].get("nova", 0) == 0 and prefs["main_seen_revision"] is None
    visible = _revision(rooms.root, rooms.nova)
    assert visible == 3 + 450 and _unread(visible, 0, held) == visible - 225  # p1, p2, m3 and 225 notices unread
    cursor = held[100][0]
    after = _prefs(rooms, project_seen_revision={"nova": cursor})["read_ahead_revisions"]
    assert after[nova] == [span for span in held if span[0] > cursor] and len(after[nova]) == 124
    assert after["1"] == prefs["read_ahead_revisions"]["1"]  # Main's facts are Main's cursor's to drop
    from ouroboros.gateway.ui_preferences import _stored_preferences
    stored = _stored_preferences(rooms.root / "state" / "ui_preferences.json")
    assert stored["read_ahead_revisions"] == after  # the record survives a re-read


@pytest.mark.parametrize("body, reason", [
    ({"read_ahead_revisions": {"1": [[1, 9]]}}, "recorded by the host"),
    ({"project_seen_revision": {"nova": "bad"}}, "values must be integers"),
    ({"shared_read": ["not-an-address"]}, "row addresses"),
    ({"shared_read": [f"row:{2**64}@2026-10-28T00:00:00Z#abcdefabcdef"]}, "out of range"),
    ({"shared_read": ["row:1@2026-10-28T00:00:00Z#abcdefabcdef"] * 65}, "at most 64"),
])
def test_read_facts_are_host_owned(rooms, body, reason):
    _prefs(rooms, sidebar_width=300)
    path = rooms.root / "state/ui_preferences.json"
    before = path.read_bytes()
    response = rooms.client.post("/api/ui/preferences", json={**body, "sidebar_width": 400})
    assert response.status_code == 400 and reason in response.text
    assert path.read_bytes() == before
    assert rooms.client.get("/api/ui/preferences").json()["read_ahead_revisions"] == {}


def test_bad_shared_timestamp_is_not_a_chat_range_error(rooms):
    _prefs(rooms, sidebar_width=300)
    path = rooms.root / "state/ui_preferences.json"
    before = path.read_bytes()
    body = {"shared_read": [rooms.m3["row_address"], "row:1@\ud800#abcdefabcdef"], "sidebar_width": 400}
    response = rooms.client.post("/api/ui/preferences", content=json.dumps(body),
                                 headers={"content-type": "application/json"})
    assert response.status_code == 400 and "UTF-8 timestamp" in response.text
    assert "out of range" not in response.text and path.read_bytes() == before


def test_a_message_counted_in_one_room_only_records_no_other_room(rooms):
    q = queue.Queue()
    assert _send_user_message(_ctx(rooms.root, "nova-root", rooms.nova, q), "p4: only in Nova.").startswith("OK:")
    rooms.host.handle(q.get_nowait())
    own = next(f for f in rooms.host.frames if f.get("content") == "p4: only in Nova.")
    assert "room_revisions" not in own  # ordinary speech: the room's own cursor reads it
    assert _prefs(rooms, shared_read=[own["row_address"]])["read_ahead_revisions"] == {}


def test_only_addressed_rooms_are_read_and_only_their_own_intervals_can_shrink(rooms, monkeypatch):
    first = rooms.m3["row_address"]
    second = _notice(rooms.root, rooms.host, "nova-root", rooms.nova, "Another notice.")["row_address"]
    quiet = _project(rooms.root, "quiet")
    ds.append(rooms.root, "chat", {"chat_id": quiet, "direction": "out", "text": "Elsewhere"}, feed=True)
    # An earlier ACK saved its cursor while pruning was unavailable. Leave its facts and unknown rooms alone.
    untouched = {str(quiet): [[1, 1]], "0": [[1, 2]], "-2": [[2, 3]], "777": [[4, 4]]}
    (rooms.root / "state/ui_preferences.json").write_text(json.dumps({
        "project_seen_revision": {"quiet": 1}, "read_ahead_revisions": untouched,
    }), encoding="utf-8")
    resolved, reads = [], []
    resolve, room = chat_chain.resolve_row, ds.room
    parse = Mock(wraps=project_admission.read_document)
    lookup = Mock(wraps=registry.read_mark_rooms)

    def resolving(root, address):
        resolved.append(address)
        return resolve(root, address)

    def addressed(root, chat):
        assert resolved == [first, second]
        reads.append(chat)
        return room(root, chat)

    def forbidden(*_args, **_kwargs):
        pytest.fail("a read ACK enumerated rooms or looked up Projects one by one")

    monkeypatch.setattr(ds, "rooms", forbidden)
    monkeypatch.setattr(registry, "list_reserved_projects", forbidden)
    monkeypatch.setattr(registry, "get_project", forbidden)
    monkeypatch.setattr(chat_chain, "resolve_row", resolving)
    monkeypatch.setattr(project_admission, "read_document", parse)
    monkeypatch.setattr(registry, "read_mark_rooms", lookup)
    monkeypatch.setattr(ds, "room", addressed)

    prefs = _prefs(rooms, shared_read=[first, second, first], main_seen_revision=0,
                   project_seen_revision={"nova": 3, "missing": 17})
    lookup.assert_called_once_with(rooms.root, {"nova": 3, "missing": 17}, {rooms.nova})
    parse.assert_called_once()
    assert sorted(reads) == [1, rooms.nova]
    assert prefs["project_seen_revision"] == {"quiet": 1, "nova": 3}
    assert prefs["read_ahead_revisions"] == {**untouched, "1": [[1, 2]], str(rooms.nova): [[4, 4]]}

    reads.clear()
    assert _prefs(rooms, main_seen_revision=1)["read_ahead_revisions"] == {
        **untouched, "1": [[2, 2]], str(rooms.nova): [[4, 4]]}
    assert reads == [1]
    parse.assert_called_once()  # no further parse for Main, even with read-ahead in several rooms
    reads.clear()
    assert _prefs(rooms, project_seen_revision={"nova": 999})["read_ahead_revisions"] == {**untouched, "1": [[2, 2]]}
    assert reads == [rooms.nova] and parse.call_count == 2
    lookup.assert_called_with(rooms.root, {"nova": 999}, set())


def test_a_readable_project_keeps_its_marks_beside_an_unreadable_room(rooms):
    path = registry._registry_path(rooms.root)
    # The same neighbour as in test_project_unread_latest_arrival.
    data = json.loads(path.read_text(encoding="utf-8"))
    data["projects"].append({"chat_id": rooms.nova + 1})
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        registry.by_ids(rooms.root, ["nova"])
    marked = _prefs(rooms, project_seen_revision={"nova": 2})
    assert marked["project_seen_revision"] == {"nova": 2}
    # Even a legacy room with an unusable launch route can have a clear identity.
    target = {"id": "nova", "working_dir": False, "routing_generation": "broken"}
    path.write_text(json.dumps({"projects": [target]}), encoding="utf-8")
    with pytest.raises(ValueError):
        registry.by_chats(rooms.root, [rooms.nova])
    shared = _prefs(rooms, shared_read=[rooms.m3["row_address"]])
    assert shared["read_ahead_revisions"] == {"1": [[1, 1]], str(rooms.nova): [[3, 3]]}
    assert rooms.client.get("/api/ui/preferences").json()["project_seen_revision"] == {"nova": 2}


def _assert_registry_refusal(rooms):
    path = rooms.root / "state/ui_preferences.json"
    before = path.read_bytes()
    # Look up just one side so that a collision on the other has to be detected independently.
    for required in ({"project_seen_revision": {"nova": 3}}, {"shared_read": [rooms.m3["row_address"]]}):
        body = {**required, "main_seen_revision": 99, "sidebar_width": 400}
        refused = rooms.client.post("/api/ui/preferences", json=body)
        assert refused.status_code == 503 and path.read_bytes() == before
        assert refused.json() == {"error": "dialogue history unavailable: cannot verify the Project address"}


def test_ambiguous_read_addresses_and_unknown_schema_refuse_the_whole_write(rooms):
    _prefs(rooms, shared_read=[rooms.m3["row_address"]])
    target = {"id": "nova"}  # even a derived chat must be unique
    for document in (
        {"projects": [{"id": "other", "chat_id": rooms.nova}, target]},
        {"projects": [target, {"id": "nova", "chat_id": rooms.nova + 1}]},
        {"projects": [{"chat_id": rooms.nova}, target]},
        {"projects": [target, {"id": "nova", "chat_id": False}]},
        {"projects": [target], "_schema_version": 999},
    ):
        registry._registry_path(rooms.root).write_text(json.dumps(document), encoding="utf-8")
        _assert_registry_refusal(rooms)


def test_a_legacy_project_at_chat_one_neither_advances_nor_supplies_mains_cursor(rooms):
    path = registry._registry_path(rooms.root)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["projects"].append({"id": "legacy", "chat_id": 1})
    path.write_text(json.dumps(data), encoding="utf-8")
    assert _prefs(rooms, project_seen_revision={"legacy": 999})["project_seen_revision"] == {}
    # Even an existing mark under that id cannot hide a message in Main.
    (rooms.root / "state/ui_preferences.json").write_text(
        json.dumps({"project_seen_revision": {"legacy": 1}}), encoding="utf-8")
    prefs = _prefs(rooms, shared_read=[rooms.m3["row_address"]])
    assert prefs["main_seen_revision"] is None
    assert prefs["read_ahead_revisions"] == {"1": [[1, 1]], str(rooms.nova): [[3, 3]]}
    assert _prefs(rooms, main_seen_revision=99)["read_ahead_revisions"] == {str(rooms.nova): [[3, 3]]}


def test_only_visible_reserved_stamps_count_even_after_project_deletion(rooms):
    # All of these have a real revision. A hidden, synthetic or outside chat gets no owner cursor.
    receipt = ds.append(rooms.root, "chat", {
        "ts": "2026-10-28T10:00:00Z", "chat_id": 1, "direction": "out", "text": "One shared row",
    }, feed=True, also_feed=[rooms.nova, 0, -7, 777], room_revisions=True)
    address = chat_chain.format_address(chat_chain.row_address(receipt.row))
    registry.begin_project_deletion(rooms.root, "nova")
    registry.complete_project_deletion(rooms.root, "nova")
    prefs = _prefs(rooms, shared_read=[address], project_seen_revision={"nova": 99})
    assert prefs["project_seen_revision"] == {}
    assert prefs["read_ahead_revisions"] == {"1": [[2, 2]], str(rooms.nova): [[4, 4]]}


def test_a_stamp_beyond_the_stored_revision_is_not_read_or_clamped_to_another_message(rooms, monkeypatch):
    room = ds.room

    def earlier(root, chat):
        actual = room(root, chat)
        return {**actual, "revision": 2} if chat == rooms.nova else actual

    monkeypatch.setattr(ds, "room", earlier)
    prefs = _prefs(rooms, shared_read=[rooms.m3["row_address"]])
    assert prefs["read_ahead_revisions"] == {"1": [[1, 1]]}
    assert prefs["project_seen_revision"] == {}


def test_a_project_ack_needs_no_census_or_reverse_lookup_and_keeps_uncovered_facts(rooms, monkeypatch):
    held = _prefs(rooms, shared_read=[rooms.m3["row_address"]])["read_ahead_revisions"]

    def unreadable(*_args, **_kwargs):
        raise ds.StoreError("dialogue store busy")

    # The old pruning pass could fail after a successful cursor read. That same read now
    # proves both the chat and the limit: only the interval it actually covers can go.
    monkeypatch.setattr(ds, "rooms", unreadable)
    monkeypatch.setattr(registry, "by_chats", unreadable)
    assert _prefs(rooms, project_seen_revision={"nova": 2})["read_ahead_revisions"] == held
    acked = _prefs(rooms, project_seen_revision={"nova": 3})
    assert acked["project_seen_revision"] == {"nova": 3}
    assert acked["read_ahead_revisions"] == {"1": held["1"]}


def test_an_unreadable_room_keeps_mains_cursor_and_all_intervals_and_refuses_required_reads(rooms, monkeypatch):
    held = _prefs(rooms, shared_read=[rooms.m3["row_address"]])["read_ahead_revisions"]

    def unreadable(*_args, **_kwargs):
        raise ds.StoreError("dialogue store busy")

    monkeypatch.setattr(ds, "room", unreadable)
    acked = _prefs(rooms, main_seen_revision=1)
    assert acked["main_seen_revision"] is None and acked["read_ahead_revisions"] == held
    path = rooms.root / "state/ui_preferences.json"
    before = path.read_bytes()
    for required in ({"project_seen_revision": {"nova": 3}}, {"shared_read": [rooms.m3["row_address"]]}):
        refused = rooms.client.post("/api/ui/preferences", json={**required, "sidebar_width": 400})
        assert refused.status_code == 503 and path.read_bytes() == before


def test_a_failed_room_read_refuses_the_whole_shared_write(rooms, monkeypatch):
    _prefs(rooms, sidebar_width=300)
    path = rooms.root / "state/ui_preferences.json"
    before = path.read_bytes()
    room = ds.room

    def busy(root, chat):
        if chat == rooms.nova:
            raise ds.StoreError("dialogue store busy")
        return room(root, chat)

    monkeypatch.setattr(ds, "room", busy)
    answer = rooms.client.post("/api/ui/preferences", json={
        "shared_read": [rooms.m3["row_address"]], "main_seen_revision": 1, "sidebar_width": 400})
    assert answer.status_code == 503 and path.read_bytes() == before


def test_main_drops_only_its_confirmed_interval_without_reading_even_a_torn_registry(rooms, monkeypatch):
    path = rooms.root / "state/ui_preferences.json"
    untouched = {"777": [[3, 5]], "0": [[1, 1]]}
    path.write_text(json.dumps({"read_ahead_revisions": untouched}), encoding="utf-8")
    _prefs(rooms, shared_read=[rooms.m3["row_address"]])
    receipt = ds.append(rooms.root, "chat", {
        "ts": "2026-10-28T10:00:00Z", "chat_id": 1, "direction": "out", "text": "Only Main",
    }, feed=True, room_revisions=True)
    address = chat_chain.format_address(chat_chain.row_address(receipt.row))
    registry._registry_path(rooms.root).write_text("{torn", encoding="utf-8")
    snapshot = Mock(wraps=project_admission._registry_snapshot)
    monkeypatch.setattr(project_admission, "_registry_snapshot", snapshot)
    other = {**untouched, str(rooms.nova): [[3, 3]]}
    empty = _prefs(rooms, main_seen_revision=0, project_seen_revision={}, shared_read=[])
    assert empty["read_ahead_revisions"] == {**other, "1": [[1, 1]]}
    stamped = _prefs(rooms, main_seen_revision=0, shared_read=[address])
    assert stamped["read_ahead_revisions"] == {**other, "1": [[1, 2]]}
    # Main's own cursor now proves coverage without a registry read. Losing the Project
    # mapping cannot justify removing any other room's facts or the rest of Main's span.
    acked = _prefs(rooms, main_seen_revision=1)
    assert acked["main_seen_revision"] == 1 and acked["read_ahead_revisions"] == {**other, "1": [[2, 2]]}
    snapshot.assert_not_called()
    _assert_registry_refusal(rooms)
    registry._registry_path(rooms.root).unlink()
    monkeypatch.setattr(project_admission, "could_be_first_registry", lambda *_: pytest.fail("searched past dialogue"))
    _assert_registry_refusal(rooms)
