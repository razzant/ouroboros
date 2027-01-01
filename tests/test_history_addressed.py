"""History, the logs tail and the task-event transports are addressed reads of the dialogue store.

A room's page, Main's page, a task's log tail and its event replay do the same SQL work whatever
other rooms wrote (statements and VM steps, ``tests.test_dialogue_addressed_readers.metered``);
the archive import's frontier is disclosed and never read past (never "no older rows"); a Project
room finds the rows of its bound tasks' descendants by the store's lineage.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from ouroboros import dialogue_import as di, dialogue_store as ds
from ouroboros.gateway import history_paging, logs
from ouroboros.gateway.history import make_chat_history_endpoint
from ouroboros.gateway.task_events import _TaskEventCursorFollower, iter_task_events
from ouroboros.projects_registry import bind_task_to_project, create_project
from ouroboros.task_results import write_task_result
from tests._dialogue import healthy_main_fixture, seed  # noqa: F401 -- the "healthy_main" fixture
from tests.test_chat_history_paging import isolated_runtime  # noqa: F401  (autouse: state/queue roots, no lifecycle row)
from tests.test_dialogue_addressed_readers import metered
from tests._cases import chosen_rows


def ts(minute: int) -> str:
    return f"2026-10-01T00:{minute:02d}:00Z"


def history(root, **params):
    response = asyncio.run(make_chat_history_endpoint(root)(SimpleNamespace(query_params=params)))
    return response.status_code, json.loads(response.body)


def test_an_exact_landing_and_its_page_follow_the_registered_binding(tmp_path, monkeypatch):
    from ouroboros import chat_chain, project_admission, projects_registry, room_messages, store_bindings
    from ouroboros.owner_relay import owner_row_source
    from tests._bindings import save_bindings

    project = create_project(tmp_path, "garden")
    chat = project["chat_id"]
    other = create_project(tmp_path, "other")["chat_id"]
    opening = ds.append(tmp_path, "chat", {"ts": ts(0), "chat_id": 1, "direction": "in",
                                          "text": "Open the garden", "client_message_id": "start"}).row
    answer = ds.append(tmp_path, "chat", {"ts": ts(1), "chat_id": 1, "direction": "out",
                                         "text": "Task answer", "task_id": "work"}).row
    write_task_result(tmp_path, "leaf", "running", parent_task_id="work", chat_id=1)
    ds.append(tmp_path, "progress", {"ts": ts(2), "chat_id": 1, "task_id": "leaf", "content": "Child work"})
    ref, text = owner_row_source(opening)
    # The table key alone names this legacy task. Its recorded chat is now a different Project's.
    save_bindings(tmp_path, {"bindings": {"work": {"project_id": "garden", "project_chat_id": other,
                                                   "source_ref": ref, "source_text": text, "source_projectable": True}}})
    address = chat_chain.format_address(chat_chain.row_address(answer))
    projects_registry.RoomResolver(tmp_path)("work")  # a previous live display must not decide an indexed read
    indexed = projects_registry.RoomResolver(tmp_path, indexed=True)
    assert indexed("work") == indexed("leaf") == chat
    assert [entry.row["text"] for entry in chat_chain.room_rows(tmp_path, chat)] == [text, "Task answer"]
    assert not list(chat_chain.room_rows(tmp_path, other))
    assert [entry.row["text"] for entry in chat_chain.room_rows(tmp_path, chat, only_tasks=["work"])] == ["Task answer"]
    assert room_messages.newest(tmp_path, chat) == ts(1) and not room_messages.newest(tmp_path, other)
    physical = store_bindings.projection(tmp_path)
    read, parses = project_admission.read_document, []
    with monkeypatch.context() as observe:
        observe.setattr(project_admission, "read_document", lambda file: parses.append(file.name) or read(file))
        status, exact = history(tmp_path, chat_id=chat, around=address)
        assert len(parses) == 1
    assert status == 200 and exact["anchor"]["state"] == "found"
    for page in (exact, history(tmp_path, chat_id=chat, cursor=exact["page_cursor"])[1]):
        assert [row["text"] for row in page["messages"] if row.get("row_address") == address] == ["Task answer"]
    for room in (1, other):
        status, moved = history(tmp_path, chat_id=room, around=address)
        assert status == 200 and moved["anchor"]["state"] == "moved" and moved["anchor"]["chat_id"] == chat
    for room in (chat, other):
        status, page = history(tmp_path, chat_id=room, n_human="1")
        assert status == 200
        texts = {row["text"] for row in page["messages"]}
        assert {text, "Task answer", "Child work"} & texts == ({text, "Task answer", "Child work"} if room == chat else set())
    assert physical is store_bindings.projection(tmp_path) and physical["work"]["project_chat_id"] == other


def test_an_old_main_row_found_by_address_survives_replay_after_admission_without_a_binding(tmp_path):
    from ouroboros import chat_chain

    chat = create_project(tmp_path, "garden")["chat_id"]
    saved = ds.append(tmp_path, "chat", {"ts": ts(1), "chat_id": 1, "direction": "out",
                                        "text": "Before admission", "task_id": "native"})
    foreign = ds.append(tmp_path, "chat", {"ts": ts(1), "chat_id": 1, "direction": "out", "text": "Main only"})
    address = chat_chain.format_address(chat_chain.row_address(saved.row))
    write_task_result(tmp_path, "native", "running", chat_id=chat)
    ds.append(tmp_path, "chat", {"ts": ts(2), "chat_id": chat, "direction": "out", "text": "Beside it"})
    status, page = history(tmp_path, chat_id=chat, around=address)
    assert status == 200 and page["anchor"]["history_id"] == f"chat:{saved.seq}"
    for _ in range(2):
        status, page = history(tmp_path, chat_id=chat, cursor=page["page_cursor"])
        assert status == 200
        assert [row["text"] for row in page["messages"] if row.get("row_address") == address] == ["Before admission"]
        assert sum(row["text"] == "Beside it" for row in page["messages"]) == 1
    # Coordinates are hints. Even an in-range one must pass membership on replay.
    state = history_paging._unpack_cursor(page["page_cursor"])
    for seq, expected in ((foreign.seq, 409), (True, 400), (state["before"]["chat"], 400)):
        token = history_paging.encode_cursor({**state, "pivots": {"chat": seq}})
        status, refused = history(tmp_path, chat_id=chat, cursor=token)
        assert status == expected and not refused["messages"]


@pytest.mark.parametrize("conflict", ["id", "chat", "missing-id"])
def test_an_ambiguous_reservation_never_places_speech_in_the_bindings_old_chat(tmp_path, conflict):
    from ouroboros import chat_chain, projects_registry
    from ouroboros.store import StoreError
    from tests._bindings import save_bindings

    project = create_project(tmp_path, "garden")
    chat, other = project["chat_id"], create_project(tmp_path, "shed")["chat_id"]
    row = ds.append(tmp_path, "chat", {"ts": ts(1), "chat_id": 1, "direction": "out",
                                      "text": "Task answer", "task_id": "work"}).row
    address = chat_chain.format_address(chat_chain.row_address(row))
    save_bindings(tmp_path, {"bindings": {"work": {"project_id": "garden", "project_chat_id": other}}})
    path = tmp_path / "state/projects.json"
    original = path.read_bytes()
    assert projects_registry.RoomResolver(tmp_path, indexed=True)("work") == chat
    data = json.loads(original)
    collision = {"id": {"id": "garden", "chat_id": chat + 1}, "chat": {"id": "rival", "chat_id": chat},
                 "missing-id": {"chat_id": chat}}
    data["projects"].append(collision[conflict])
    path.write_text(json.dumps(data), encoding="utf-8")
    gaps = set()
    assert not list(chat_chain.room_rows(tmp_path, other, gaps=gaps))
    assert "rooms_unreadable_bindings" in gaps
    with pytest.raises(StoreError):
        list(chat_chain.room_rows(tmp_path, other))
    status, refused = history(tmp_path, chat_id=other, around=address)
    assert status == 503 and refused["reason_code"] == "history_source_unavailable"
    path.write_bytes(original)
    assert [entry.row["text"] for entry in chat_chain.room_rows(tmp_path, chat)] == ["Task answer"]
    assert not list(chat_chain.room_rows(tmp_path, other))


def logs_tail(root, **params):
    request = SimpleNamespace(path_params={"name": "progress"}, query_params=params,
                              app=SimpleNamespace(state=SimpleNamespace(drive_root=root)))
    response = logs._logs_tail(request)
    return response.status_code, json.loads(response.body)


def events_v2(root, task_id, cursor=None):
    follower = _TaskEventCursorFollower(root, task_id, cursor or {"v": 2, "seq": 0, "view": "", "positions": {}})
    follower.refresh_view()
    return list(follower.read_events())


def own_room(root):
    """A Project with a bound task, five answers and five narration rows, beside five Main rows."""
    project = create_project(root, "own", name="Own")
    chat = project["chat_id"]
    write_task_result(root, "own-task", "running", chat_id=chat)
    bind_task_to_project(root, "own-task", project["id"], origin={"absent": "system"})
    for index in range(5):
        ds.append(root, "chat", {"ts": ts(index), "chat_id": chat, "direction": "out", "task_id": "own-task",
                                 "text": f"own answer {index}"})
        ds.append(root, "progress", {"ts": ts(index), "chat_id": chat, "task_id": "own-task", "content": f"own step {index}"})
        ds.append(root, "chat", {"ts": ts(index), "chat_id": 1, "direction": "in", "text": f"main {index}",
                                 "client_message_id": f"main-{index}"})
    return chat


def foreign_rooms(root, rooms: int, rows: int):
    """``rooms`` other Projects with ``rows`` answers and narration rows each: other rooms' history."""
    for room in range(rooms):
        chat = create_project(root, f"foreign-{room}", name=f"Foreign {room}")["chat_id"]
        for index in range(rows):
            ds.append(root, "chat", {"ts": ts(index), "chat_id": chat, "direction": "out",
                                     "task_id": f"foreign-task-{room}", "text": f"foreign {room} {index}"})
            ds.append(root, "progress", {"ts": ts(index), "chat_id": chat, "task_id": f"foreign-task-{room}",
                                         "content": f"foreign step {room} {index}"})


READERS = {
    "room": lambda root, chat: history(root, chat_id=str(chat)),
    "main": lambda root, chat: history(root),
    "logs": lambda root, chat: logs_tail(root, limit="20", task_id="own-task"),
    "events_v1": lambda root, chat: iter_task_events(root, "own-task"),
    "events_v2": lambda root, chat: events_v2(root, "own-task"),
}


def _check(reader, result):
    if reader in ("room", "main"):
        status, page = result
        assert status == 200 and page["window"]["complete"] is True
        texts = {row["text"] for row in page["messages"]}
        own = {f"own answer {i}" for i in range(5)} | {f"own step {i}" for i in range(5)}
        assert texts == (own if reader == "room" else {f"main {i}" for i in range(5)})
    elif reader == "logs":
        status, payload = result
        assert status == 200 and [row["content"] for row in payload["entries"]] == [f"own step {i}" for i in range(5)]
    else:
        rows = [row["data"].get("content") or row["data"].get("text") for row in result if row["type"] in ("progress", "message")]
        assert sorted(rows) == sorted([f"own step {i}" for i in range(5)] + [f"own answer {i}" for i in range(5)])


@pytest.mark.parametrize("reader", chosen_rows(sorted(READERS), 0, 2, 4))
def test_a_reader_does_equal_sql_work_whatever_other_rooms_wrote(tmp_path, monkeypatch, reader):
    """Two foreign Projects with one or thirty rows each: the room's page, Main's page (every chat no
    Project owns), the task's log tail and both event transports run the same statements and the same
    VM steps. The tests below vary the number of rooms instead."""
    counts = []
    for rows in (1, 30):
        root = tmp_path / str(rows)
        chat = own_room(root)
        foreign_rooms(root, 2, rows)
        with metered(monkeypatch) as measured:
            result = READERS[reader](root, chat)
        _check(reader, result)
        counts.append(dict(measured))
    assert counts[0] == counts[1] and counts[0]["steps"] > 0, counts


def _telegram(chat, minute):
    return {"ts": ts(minute), "chat_id": chat, "direction": "in", "text": "Phone",
            "source": "skill:telegram", "client_message_id": f"tg:123:{chat}:7"}


def _project_web(chat, minute):
    # A matching Telegram address in a web client id still belongs to the Project.
    return {"ts": ts(minute), "chat_id": chat, "direction": "in", "text": "Project",
            "source": "web", "client_message_id": f"tg:123:{chat}:8"}


def test_main_page_captures_a_reserved_room_once_for_both_streams(tmp_path, monkeypatch):
    from ouroboros.store_capture import Captured

    chat = create_project(tmp_path, "busy")["chat_id"]
    ds.append(tmp_path, "chat", _project_web(chat, 0))
    ds.append(tmp_path, "chat", {"ts": ts(1), "chat_id": 1, "direction": "in", "text": "Web"})
    ds.append(tmp_path, "progress", {"ts": ts(2), "chat_id": 1, "task_id": "focus", "content": "Working"})
    addresses, decode = [], Captured.tuples

    def counted(capture):
        rows = decode(capture)
        if "chat_id" in capture.columns:
            addresses.extend(row[capture.columns.index("chat_id")] for row in rows)
        return rows

    monkeypatch.setattr(Captured, "tuples", counted)
    status, page = history(tmp_path)
    assert status == 200 and [m["text"] for m in page["messages"]] == ["Web", "Working"]
    assert addresses.count(chat) == 1


def test_first_telegram_and_place_progress_cannot_fall_between_page_and_after(tmp_path, monkeypatch):
    chat = create_project(tmp_path, "reserved")["chat_id"]
    place = ds.PLACE_ROOMS[0]
    ds.append(tmp_path, "chat", {"ts": ts(0), "chat_id": 1, "direction": "in", "text": "Web"})
    ds.append(tmp_path, "chat", {"ts": ts(1), "chat_id": place, "direction": "in",
                                 "type": "place_arrival", "source": "presence:chat", "text": "Outside"})
    arrivals = {}
    discover = history_paging.main_room_probes

    def arrive(*args, **kwargs):
        probes = discover(*args, **kwargs)  # first arrivals at addresses the captured lists exclude
        arrivals["chat"] = ds.append(tmp_path, "chat", _telegram(chat, 2))
        arrivals["progress"] = ds.append(tmp_path, "progress", {"ts": ts(3), "chat_id": place,
                                                               "task_id": "focus", "content": "Working"})
        return probes

    with monkeypatch.context() as patch:
        patch.setattr(history_paging, "main_room_probes", arrive)
        status, first = history(tmp_path)
    assert status == 200 and first["window"]["complete"], first
    status, replay = history(tmp_path, cursor=first["page_cursor"])
    assert status == 200 and replay["messages"] == first["messages"] and replay["coverage"] == first["coverage"]
    status, after = history(tmp_path, cursor=first["after_cursor"])
    assert status == 200 and not after["has_more"], after
    assert [m["text"] for m in first["messages"]] == ["Web"]
    assert [m["text"] for m in after["messages"]] == ["Phone", "Working"]
    for stream, row in arrivals.items():
        start, delta = first["coverage"], after["coverage"]
        cut = start["upper"][stream]
        assert cut == start["spans"][stream]["to"] == delta["spans"][stream]["from"]
        assert delta["upper"][stream] == delta["spans"][stream]["to"] == row.end
        assert cut == row.seq
        assert {"source": stream, "offset": row.seq} in [m["history_position"] for m in after["messages"]]
    status, quiet = history(tmp_path, cursor=after["after_cursor"])
    assert status == 200 and quiet["messages"] == []


def test_main_cannot_certify_an_empty_store_before_cutover_planning(tmp_path, healthy_main):
    seed(tmp_path, archives={"chat_20260901T000000.jsonl": [
        {"ts": ts(0), "chat_id": 42, "direction": "in", "text": "Other DM"}]})
    ds.create(tmp_path)
    status, waiting = history(tmp_path)
    assert status == 503 and waiting["reason_code"] == "migrating" and not waiting["window"]["complete"]
    assert ds.meta(tmp_path, "cutover") is None
    assert di.run_dialogue_import(tmp_path)["state"] == "done"
    status, ready = history(tmp_path)
    assert status == 200 and [m["text"] for m in ready["messages"]] == ["Other DM"]


@pytest.mark.parametrize("room", ["project", "place"])
def test_history_and_search_distinguish_an_empty_root_from_a_stopped_cutover(tmp_path, healthy_main, room):
    from ouroboros.gateway.chat_search import make_chat_search_endpoint

    chat = create_project(tmp_path, "garden")["chat_id"] if room == "project" else ds.PLACE_ROOMS[0]

    def search():
        request = SimpleNamespace(query_params={"chat_id": str(chat), "q": "needle"})
        response = asyncio.run(make_chat_search_endpoint(tmp_path)(request))
        return response.status_code, json.loads(response.body)

    status, empty = history(tmp_path, chat_id=chat)
    code, result = search()
    assert status == code == 200 and not empty["messages"] and not result["candidates"]
    assert "chat_importing" not in empty["window"]["truncated_by"] and result["searched"]["beginning"]
    assert not ds.present(tmp_path)

    row = {"ts": ts(0), "chat_id": chat, "direction": "in", "text": "archived needle"}
    if room == "place":
        row.update(type="place_arrival", source="presence:chat",
                   historical_import={"version": 1, "authorship": "participant", "received_at": ts(1)})
    seed(tmp_path, archives={"chat_20260901T000000.jsonl": [row]})
    ds.create(tmp_path)
    status, waiting = history(tmp_path, chat_id=chat)
    code, result = search()
    assert status == code == 503 and waiting["reason_code"] == result["reason_code"] == "migrating"
    assert not waiting["window"]["complete"] and result["searched"]["importing"] and not result["searched"]["beginning"]
    assert ds.meta(tmp_path, "cutover") is None

    assert di.run_dialogue_import(tmp_path)["state"] == "done"
    status, ready = history(tmp_path, chat_id=chat)
    code, result = search()
    assert status == code == 200 and [m["text"] for m in ready["messages"]] == ["archived needle"]
    assert ready["coverage"]["spans"]["chat"]["chain"].startswith("dialog-chrono-") is (room == "place")
    assert [m["history_id"] for m in result["candidates"]] == [ready["messages"][0]["history_id"]]


@pytest.mark.parametrize("frontier", ["chat", "progress"])
def test_main_replay_keeps_backfill_that_lands_after_address_capture(tmp_path, monkeypatch, frontier):
    """Replay a page issued before an upgrade. Only the stream under test is still importing."""
    place = ds.PLACE_ROOMS[0]
    complete, pending = tmp_path / "complete", tmp_path / "pending"
    for root in (complete, pending):
        chat = create_project(root, "reserved")["chat_id"]
        archives = {"chat_20260901T000000.jsonl": [
            _telegram(chat, 0), {"ts": ts(2), "chat_id": 42, "direction": "in", "text": "Other DM"}]}
        live = {"chat": [
            {"ts": ts(2), "chat_id": place, "direction": "in", "type": "place_arrival", "text": "Outside"},
            {"ts": ts(3), "chat_id": 1, "direction": "in", "text": "Web"},
        ]}
        progress = [{"ts": ts(1), "chat_id": place, "content": "Working"}]
        if frontier == "chat":
            live["progress"] = progress
        else:
            archives["progress_20260901T000000.jsonl"] = progress
        seed(root, archives=archives, live=live)
        di.cutover(root)
    assert di.run_dialogue_import(complete)["state"] == "done"
    if frontier == "progress":
        assert di.import_segment(pending, "chat", "chat_20260901T000000.jsonl")["status"] == "done"
    status, page = history(complete)
    assert status == 200 and [m["text"] for m in page["messages"]] == ["Phone", "Working", "Other DM", "Web"]
    discover = history_paging.main_room_probes

    def backfill(*args, **kwargs):
        probes = discover(*args, **kwargs)
        assert [segment["stream"] for segment in di.pending_segments(pending)] == [frontier]
        assert di.run_dialogue_import(pending)["state"] == "done"
        return probes

    with monkeypatch.context() as patch:
        patch.setattr(history_paging, "main_room_probes", backfill)
        status, waiting = history(pending, cursor=page["page_cursor"])
    assert status == 503 and waiting["reason_code"] == "migrating" and waiting["next_cursor"] == page["page_cursor"]
    status, replay = history(pending, cursor=page["page_cursor"])
    assert status == 200 and replay["coverage"] == page["coverage"], replay
    assert [m["history_id"] for m in replay["messages"]] == [m["history_id"] for m in page["messages"]]


def test_main_after_retries_when_an_earlier_archive_extends_past_the_cursor(tmp_path, monkeypatch):
    chat = create_project(tmp_path, "reserved")["chat_id"]
    first = {"ts": ts(0), "chat_id": 1, "direction": "in", "text": "First"}
    delayed = {**first, "ts": ts(1), "text": "Delayed"}
    seed(tmp_path, archives={"chat_99991231T235959.jsonl": [delayed]}, live={"chat": [first]})
    di.cutover(tmp_path)
    web = ds.append(tmp_path, "chat", {**first, "ts": ts(2), "text": "Café"})
    status, page = history(tmp_path)
    assert status == 200 and page["coverage"]["upper"]["chat"] == web.end
    cursor = page["after_cursor"]

    # The matching first line lets the new archive keep base zero. Its last row starts
    # at the old upper cut, beyond the end of the still pending, later-sorting archive.
    seed(tmp_path, archives={"chat_00010101T000000.jsonl": [first, delayed, web.row, _telegram(chat, 3)]},
         live={"chat": [{**first, "ts": ts(4), "chat_id": chat, "text": "Project only"}]})
    di.cutover(tmp_path)
    later, earlier = di.pending_segments(tmp_path)
    assert earlier["base"] == 0 < later["base"] and later["base"] + later["size"] == web.seq
    assert earlier["size"] > web.end
    discover = history_paging.main_room_probes

    def backfill(*args, **kwargs):
        probes = discover(*args, **kwargs)
        assert di.run_dialogue_import(tmp_path)["state"] == "done"
        return probes

    with monkeypatch.context() as patch:
        patch.setattr(history_paging, "main_room_probes", backfill)
        status, waiting = history(tmp_path, cursor=cursor)
    assert status == 503 and waiting["reason_code"] == "migrating" and waiting["next_cursor"] == cursor
    status, after = history(tmp_path, cursor=cursor)
    assert status == 200 and [m["text"] for m in after["messages"]] == ["Phone"]
    assert after["messages"][0]["history_position"] == {"source": "chat", "offset": web.end}
    status, quiet = history(tmp_path, cursor=after["after_cursor"])
    assert status == 200 and not quiet["messages"]


def test_main_keeps_pending_bridges_but_only_discloses_a_terminal_mismatch(tmp_path):
    from ouroboros import chat_chain

    chat = create_project(tmp_path, "reserved")["chat_id"]
    quiet = create_project(tmp_path, "quiet")["chat_id"]
    bad, waiting = "chat_20260901T000000.jsonl", "chat_20260902T000000.jsonl"
    seed(tmp_path, archives={bad: [_telegram(quiet, 0)], waiting: [_telegram(chat, 1)]},
         live={"chat": [{"ts": ts(2), "chat_id": 1, "direction": "in", "text": "Web"}]})
    di.cutover(tmp_path)
    (tmp_path / "archive" / bad).write_bytes(b"")
    assert di.import_segment(tmp_path, "chat", bad)["status"] == "mismatch"

    def bridges():
        return {key for column, key in chat_chain.room_keys(tmp_path, 1)[0] if column == "telegram_inbound_chat"}

    assert bridges() == {chat, quiet}  # a mismatch must not mask a pending segment
    assert di.import_segment(tmp_path, "chat", waiting)["status"] == "done"
    assert bridges() == {chat}
    status, page = history(tmp_path)
    assert status == 200 and [m["text"] for m in page["messages"]] == ["Phone", "Web"]
    assert not page["window"]["complete"] and "segment_unimportable" in page["coverage"]["spans"]["chat"]["gaps"]


def test_main_uses_actual_reservations_even_outside_current_project_numbers(tmp_path):
    from ouroboros import chat_chain
    from tests._room_archive_world import project_row, write_registry

    chats = [42, ds.PLACE_ROOMS[0], ds.PLACE_ROOMS[1] + 1]
    (tmp_path / "state").mkdir(exist_ok=True)
    write_registry(tmp_path, [project_row(f"old-{i}", f"Old {i}", chat_id=chat) for i, chat in enumerate(chats)])
    seed(tmp_path, live={"chat": [_telegram(chat, i) for i, chat in enumerate(chats)]})
    di.cutover(tmp_path)
    keys = chat_chain.room_keys(tmp_path, 1)[0]
    assert {key for kind, key in keys if kind == "telegram_inbound_chat"} == set(chats)
    status, page = history(tmp_path)
    assert status == 200 and [m["text"] for m in page["messages"]] == ["Phone"] * len(chats)


@pytest.mark.parametrize("indexed", [True, False], ids=["indexed", "before-maintenance"])
def test_memory_keeps_old_transport_words_while_main_displays_project_question_pointers(tmp_path, indexed):
    from ouroboros import chat_chain

    chat = create_project(tmp_path, "forms")["chat_id"]
    # An old unmarked conversation can have a number now used for places. Memory checks provenance,
    # while browser chat skips the place range. Only the browser adds a pointer to a Project question.
    seed(tmp_path, live={"chat": [
        {"ts": ts(0), "chat_id": "main", "direction": "in", "text": "Legacy"},
        {"ts": ts(1), "chat_id": ds.PLACE_ROOMS[0], "direction": "in", "text": "Old transport"},
        {"ts": ts(2), "chat_id": ds.PLACE_ROOMS[0], "direction": "in", "text": "Outside", "source": "presence:chat"},
        _telegram(chat, 3),
        _project_web(chat, 4),
        {"ts": ts(5), "chat_id": chat, "direction": "out", "type": "quiz", "task_id": "ask",
         "text": "Choose", "quiz": {"quiz_id": "q", "question": "Choose", "options": ["One", "Two"]}},
    ]})
    di.cutover(tmp_path)
    if not indexed:
        with ds.transaction(tmp_path, write=True) as conn:
            conn.execute("DROP INDEX dialogue_telegram_inbound")
    assert [row["text"] for _, row, _ in chat_chain.iter_room_rows(tmp_path, 1)] == ["Legacy", "Old transport", "Phone"]
    assert [row["text"] for _, row, _ in chat_chain.iter_room_rows(tmp_path, chat)] == ["Project", "Choose"]
    status, page = history(tmp_path)
    assert status == 200, page
    legacy, phone, pointer = page["messages"]
    assert [legacy["text"], phone["text"]] == ["Legacy", "Phone"]
    assert (pointer["system_type"], pointer["project_chat_id"], pointer["quiz_id"]) == ("project_question_pointer", chat, "q")


@pytest.mark.parametrize("growth", ["quiet_projects", "chat_only_places"])
def test_main_page_sql_work_stays_bounded_as_unrelated_rooms_grow(tmp_path, monkeypatch, growth):
    """A reservation alone adds no Telegram conversation. A place arrival alone adds no narration."""
    from ouroboros.gateway.chat_search import search_room
    from tests._cost_meter import vm_allowance
    from tests._room_archive_world import project_row, write_registry

    # Keep the Telegram index nonempty at both sizes, with a real hit on a Project number.
    shared = project_row("shared", "Shared")
    chat = shared["chat_id"]
    steps = {}
    for size in (1, 512):
        root = tmp_path / str(size)
        (root / "state").mkdir(parents=True)
        projects = size if growth == "quiet_projects" else 1
        places = size if growth == "chat_only_places" else 1
        write_registry(root, [shared, *(project_row(f"quiet-{i}", f"Quiet {i}") for i in range(projects))])
        seed(root, live={
            "chat": [{"ts": ts(0), "chat_id": 1, "direction": "in", "text": "Main"},
                     _telegram(chat, 1),
                     *({"ts": ts(3), "chat_id": ds.PLACE_ROOMS[0] + i, "direction": "in",
                        "type": "place_arrival", "source": "presence:chat", "text": f"Elsewhere {i}",
                        "client_message_id": f"tg:place:{i}"}
                       for i in range(places))],
            "progress": [{"ts": ts(2), "chat_id": 1, "content": "Working"}],
        })
        di.cutover(root)
        with metered(monkeypatch) as measured:
            status, page = history(root)
            search = search_room(root, 1, "Phone")
        assert status == 200 and page["window"]["complete"], page
        assert [row["text"] for row in page["messages"]] == ["Main", "Phone", "Working"]
        assert [row["history_id"] for row in search["candidates"]] == [page["messages"][1]["history_id"]]
        steps[size] = measured["steps"]
    assert min(steps.values()) > 0
    assert steps[512] <= steps[1] + vm_allowance(512), steps


def test_quiet_main_after_seeks_past_repeated_telegram_and_place_progress(tmp_path, monkeypatch):
    """Both indexes hold the same two addresses. A DISTINCT walk would pay for every earlier row."""
    from tests._cost_meter import vm_allowance

    steps = {}
    for size in (1, 512):
        root = tmp_path / str(size)
        chat = create_project(root, "reserved")["chat_id"]
        place = ds.PLACE_ROOMS[0]
        seed(root, live={
            "chat": [{**_telegram(chat, 0), "client_message_id": f"tg:123:{chat}:{i}"} for i in range(size)],
            "progress": [{"ts": ts(1), "chat_id": place, "content": f"Step {i}"} for i in range(size)],
        })
        di.cutover(root)
        status, page = history(root, n_human="1", n_progress="1")
        assert status == 200 and page["after_cursor"], page
        with metered(monkeypatch) as measured:
            status, quiet = history(root, cursor=page["after_cursor"])
        assert status == 200 and not quiet["messages"] and quiet["after_cursor"], quiet
        assert quiet["coverage"]["upper"] == page["coverage"]["upper"]
        steps[size] = measured["steps"]
    assert min(steps.values()) > 0 and steps[512] <= steps[1] + vm_allowance(512), steps


def test_a_project_page_does_equal_sql_work_with_one_or_thirty_other_rooms(tmp_path, monkeypatch):
    counts = []
    for rooms in (1, 30):
        root = tmp_path / str(rooms)
        chat = own_room(root)
        foreign_rooms(root, rooms, 10)
        with metered(monkeypatch) as measured:
            status, page = history(root, chat_id=str(chat))
        assert status == 200 and [row["text"] for row in page["messages"] if not row.get("is_progress")] == [
            f"own answer {index}" for index in range(5)]
        counts.append(dict(measured))
    assert counts[0] == counts[1] and counts[0]["steps"] > 0, counts


def test_the_import_frontier_is_disclosed_and_never_read_past(tmp_path, monkeypatch, healthy_main):
    """Before the archive job ran, a recent page that reaches the frontier says so (one whose quota
    and window end above it does not); the older page that would cross it answers 503 migrating
    with its cursor; after the import the same cursor reads the archived rows and the recent page
    is complete."""
    def row(minute, text):
        return {"ts": ts(minute), "chat_id": 1, "direction": "in", "text": text, "client_message_id": text}

    seed(tmp_path, archives={"chat_20260901T000000.jsonl": [row(0, "archived 0"), row(1, "archived 1")]},
         live={"chat": [row(2, "live 2"), row(3, "live 3")]})
    di.cutover(tmp_path)
    with monkeypatch.context() as narrow:
        narrow.setattr(history_paging, "_RECENT_WINDOW_BYTES", 1)
        status, bounded = history(tmp_path, n_human="1")
    assert status == 200 and [m["text"] for m in bounded["messages"]] == ["live 3"]
    assert "chat_importing" not in bounded["window"]["truncated_by"], "the page did not reach the frontier"
    assert bounded["has_more"] is True

    status, recent = history(tmp_path)
    assert status == 200 and [m["text"] for m in recent["messages"]] == ["live 2", "live 3"]
    assert "chat_importing" in recent["window"]["truncated_by"] and recent["window"]["complete"] is False
    assert recent["has_more"] is True and recent["next_cursor"]
    frontier = recent["coverage"]["spans"]["chat"]["from"]
    assert frontier == (tmp_path / "archive" / "chat_20260901T000000.jsonl").stat().st_size
    assert "progress_importing" not in recent["window"]["truncated_by"], "the progress stream has no archive"

    status, older = history(tmp_path, cursor=recent["next_cursor"])
    assert status == 503 and older["reason_code"] == "migrating"
    assert older["next_cursor"] == recent["next_cursor"] and older["has_more"] is True and older["messages"] == []

    assert di.run_dialogue_import(tmp_path)["state"] == "done"
    status, older = history(tmp_path, cursor=recent["next_cursor"])
    assert status == 200 and [m["text"] for m in older["messages"]] == ["archived 0", "archived 1"]
    assert older["has_more"] is False and older["coverage"]["spans"]["chat"]["from"] == 0
    status, complete = history(tmp_path)
    assert status == 200 and complete["window"] == {"complete": True, "truncated_by": [], "teams": {}}
    assert [m["text"] for m in complete["messages"]] == ["archived 0", "archived 1", "live 2", "live 3"]


def test_an_older_cursor_minted_before_the_import_reads_on_after_it(tmp_path):
    """A page cursor from the older body (its coordinates are the store's) names a range below the
    frontier: the replay says still importing until the job ran, then replays the same rows."""
    def row(minute, text):
        return {"ts": ts(minute), "chat_id": 1, "direction": "in", "text": text, "client_message_id": text}

    seed(tmp_path, archives={"chat_20260901T000000.jsonl": [row(0, "archived 0"), row(1, "archived 1")]},
         live={"chat": [row(2, "live 2")]})
    assert di.run_dialogue_import(tmp_path)["state"] == "done"
    status, page = history(tmp_path, n_human="1")
    status, older = history(tmp_path, cursor=page["next_cursor"])
    assert status == 200 and [m["text"] for m in older["messages"]] == ["archived 1"]
    frozen = older["page_cursor"]
    # The same conversation on a root whose archive job has not run yet (an upgrade in progress).
    other = tmp_path / "other"
    seed(other, archives={"chat_20260901T000000.jsonl": [row(0, "archived 0"), row(1, "archived 1")]},
         live={"chat": [row(2, "live 2")]})
    di.cutover(other)
    status, waiting = history(other, cursor=frozen)
    assert status == 503 and waiting["reason_code"] == "migrating" and waiting["next_cursor"] == frozen
    assert di.run_dialogue_import(other)["state"] == "done"
    status, replayed = history(other, cursor=frozen)
    assert status == 200 and [m["history_id"] for m in replayed["messages"]] == [m["history_id"] for m in older["messages"]]


def test_task_events_v2_waits_at_the_frontier_and_resumes_after_the_import(tmp_path):
    """A pending segment the task may have rows in is disclosed once and never crossed; the
    cursor stays before it, and the import's rows arrive at their coordinates afterwards."""
    seed(tmp_path, archives={"progress_20260901T000000.jsonl": [
        {"ts": ts(0), "task_id": "root", "content": "archived step"}]})
    write_task_result(tmp_path, "root", "running", ts=ts(0))
    di.cutover(tmp_path)
    ds.append(tmp_path, "progress", {"ts": ts(1), "task_id": "root", "content": "live step"})
    first = events_v2(tmp_path, "root")
    gaps = [row for row in first if row["type"] == "history_gap"]
    assert [gap["reason"] for gap in gaps] == ["still_importing"] and gaps[0]["source"] == "progress"
    assert [row["data"]["content"] for row in first if row["type"] == "progress"] == []
    position = first[-1]["cursor"]["positions"][str(tmp_path)]["progress"]
    assert position == 0, "nothing below the frontier is skipped"
    assert di.run_dialogue_import(tmp_path)["state"] == "done"
    resumed = events_v2(tmp_path, "root", first[-1]["cursor"])
    assert [row["data"]["content"] for row in resumed if row["type"] == "progress"] == ["archived step", "live step"]
    assert not any(row["type"] == "history_gap" for row in resumed)
    assert resumed[-1]["cursor"]["positions"][str(tmp_path)]["progress"] == ds.stream_end(tmp_path, "progress")
    events = iter_task_events(tmp_path, "root")
    assert [row["data"]["content"] for row in events if row["type"] == "progress"] == ["archived step", "live step"]
    assert [row["line"] for row in events if row["type"] == "progress"] == [1, 2]


def test_task_events_v1_discloses_the_frontier_once_and_omits_unsettled_lines(tmp_path):
    seed(tmp_path, archives={"progress_20260901T000000.jsonl": [
        {"ts": ts(0), "task_id": "root", "content": "archived step"}]})
    write_task_result(tmp_path, "root", "running", ts=ts(0))
    di.cutover(tmp_path)
    ds.append(tmp_path, "progress", {"ts": ts(1), "task_id": "root", "content": "live step"})
    from ouroboros.gateway.task_events import _TaskEventFollower

    follower = _TaskEventFollower(tmp_path, "root")
    rows = follower.full_merge()
    assert [row["data"].get("content") for row in rows if row["type"] == "progress"] == ["live step"]
    assert all("line" not in row for row in rows if row["type"] == "progress"), "an unsettled count is no number"
    notices = follower.take_notices()
    assert [notice["reason"] for notice in notices] == ["still_importing"] and follower.take_notices() == []
    assert di.run_dialogue_import(tmp_path)["state"] == "done"
    rows = follower.full_merge()
    assert [row["line"] for row in rows if row["type"] == "progress"] == [1, 2]
    assert follower.take_notices() == []


def test_a_project_room_finds_its_bound_tasks_descendants_by_the_stores_lineage(tmp_path, monkeypatch):
    """A grandchild's narration the supervisor recorded under Main with its task id alone belongs
    to the room its root was turned into; Main keeps none of it."""
    from ouroboros import chat_chain
    from ouroboros.store import StoreBusy

    project = create_project(tmp_path, "room", name="Room")
    write_task_result(tmp_path, "par", "running", root_task_id="par", chat_id=1)
    bind_task_to_project(tmp_path, "par", project["id"], origin={"absent": "system"})
    write_task_result(tmp_path, "kid", "running", delegation_role="subagent", parent_task_id="par", root_task_id="par")
    write_task_result(tmp_path, "grandkid", "running", delegation_role="subagent", parent_task_id="kid", root_task_id="par")
    params = {"chat_id": str(project["chat_id"]), "n_human": "0"}
    cursor = history(tmp_path, **params)[1]["after_cursor"]
    ds.append(tmp_path, "progress", {"ts": ts(1), "chat_id": 1, "task_id": "grandkid", "content": "deep work",
                                     "is_progress": True, "role": "system"})
    ds.append(tmp_path, "progress", {"ts": ts(2), "chat_id": 1, "task_id": "stranger", "content": "someone else"})

    def busy(*_args, **_kwargs):
        raise StoreBusy("lineage busy", reason="contention")

    with monkeypatch.context() as fault:
        fault.setattr(chat_chain, "_reached", busy)
        for token in (None, cursor):
            status, failed = history(tmp_path, **params, cursor=token)
            assert status == 503 and failed["reason_code"] == "history_source_unavailable"
            assert not failed["window"]["complete"] and "after_cursor" not in failed
            assert failed["next_cursor"] == token, "retry the same read without skipping the grandchild"
    status, resumed = history(tmp_path, **params, cursor=cursor)
    assert status == 200 and any(row["text"] == "deep work" for row in resumed["messages"])
    status, room = history(tmp_path, **params)
    assert status == 200 and [row["text"] for row in room["messages"] if row.get("is_progress")] == ["deep work"]
    status, main = history(tmp_path, n_human="0")
    assert status == 200 and [row["text"] for row in main["messages"] if row.get("is_progress")] == ["someone else"]


def _physical_rows(payload):
    assert all(row.get("system_type") == "task_evidence" for row in payload["messages"] if "history_id" not in row)
    return [(row["history_id"], row["history_position"], row["text"])
            for row in payload["messages"] if "history_id" in row]


def test_project_first_descendant_rows_between_lens_and_stream_freeze_are_never_skipped(tmp_path, monkeypatch):
    """A child spawned after ``room_lens`` prepared the Project plan but before stream ends freeze is
    discovered once the streams freeze; one spawned after the freeze lands in the next ``after`` delta."""
    from ouroboros.gateway import history as history_mod

    project = create_project(tmp_path, "race-room", name="Race room")
    chat = project["chat_id"]
    write_task_result(tmp_path, "par", "running", root_task_id="par", chat_id=1)
    bind_task_to_project(tmp_path, "par", project["id"], origin={"absent": "system"})
    opening = ds.append(tmp_path, "chat", {"ts": ts(0), "chat_id": chat, "direction": "out",
                                           "task_id": "par", "text": "Opening"})
    real_lens, RealHistorySource = history_mod.room_lens, history_paging.HistorySource
    from ouroboros import chat_chain
    reach = chat_chain._reached
    early, late, frozen_streams = {}, {}, set()
    spawned_early = spawned_late = False

    def after_both_cuts(*args, **kwargs):
        assert frozen_streams == {"chat", "progress"}
        return reach(*args, **kwargs)

    def lens_then_spawn(*args, **kwargs):
        nonlocal spawned_early
        built = real_lens(*args, **kwargs)
        if not spawned_early:
            spawned_early = True
            write_task_result(tmp_path, "before-freeze", "running", delegation_role="subagent",
                              parent_task_id="par", root_task_id="par")
            early["chat"] = ds.append(tmp_path, "chat", {"ts": ts(1), "chat_id": 1, "direction": "out",
                                                         "task_id": "before-freeze", "text": "Chat before freeze"})
            early["progress"] = ds.append(tmp_path, "progress", {"ts": ts(2), "chat_id": 1,
                                                                 "task_id": "before-freeze", "content": "Step before freeze"})
        return built

    class FreezeThenSpawnSource(RealHistorySource):
        def __init__(self, root, source, lens, upper=None):
            nonlocal spawned_late
            super().__init__(root, source, lens, upper)
            frozen_streams.add(source)
            if not spawned_late and frozen_streams >= {"chat", "progress"}:
                spawned_late = True
                write_task_result(tmp_path, "after-freeze", "running", delegation_role="subagent",
                                  parent_task_id="par", root_task_id="par")
                late["chat"] = ds.append(tmp_path, "chat", {"ts": ts(3), "chat_id": 1, "direction": "out",
                                                            "task_id": "after-freeze", "text": "Chat after freeze"})
                late["progress"] = ds.append(tmp_path, "progress", {"ts": ts(4), "chat_id": 1,
                                                                    "task_id": "after-freeze", "content": "Step after freeze"})

    with monkeypatch.context() as patch:
        patch.setattr(history_mod, "room_lens", lens_then_spawn)
        patch.setattr(history_paging, "HistorySource", FreezeThenSpawnSource)
        patch.setattr(chat_chain, "_reached", after_both_cuts)
        status, first = history(tmp_path, chat_id=str(chat))
    assert status == 200 and all(not span["gaps"] for span in first["coverage"]["spans"].values()), first
    assert _physical_rows(first) == [
        (f"chat:{opening.seq}", {"source": "chat", "offset": opening.seq}, "Opening"),
        (f"chat:{early['chat'].seq}", {"source": "chat", "offset": early["chat"].seq}, "Chat before freeze"),
        (f"progress:{early['progress'].seq}", {"source": "progress", "offset": early["progress"].seq}, "Step before freeze"),
    ]
    status, replay = history(tmp_path, chat_id=str(chat), cursor=first["page_cursor"])
    assert status == 200 and _physical_rows(replay) == _physical_rows(first)
    assert replay["messages"] == first["messages"] and replay["coverage"] == first["coverage"]
    status, after = history(tmp_path, chat_id=str(chat), cursor=first["after_cursor"])
    assert status == 200 and _physical_rows(after) == [
        (f"chat:{late['chat'].seq}", {"source": "chat", "offset": late["chat"].seq}, "Chat after freeze"),
        (f"progress:{late['progress'].seq}", {"source": "progress", "offset": late["progress"].seq}, "Step after freeze"),
    ]
    for stream, row in late.items():
        cut = first["coverage"]["upper"][stream]
        assert cut == first["coverage"]["spans"][stream]["to"] == after["coverage"]["spans"][stream]["from"] == row.seq
        assert after["coverage"]["upper"][stream] == after["coverage"]["spans"][stream]["to"] == row.end


def test_quiet_project_after_skips_descendants_while_preserving_repairs_receipts_and_gaps(tmp_path, monkeypatch):
    from ouroboros import chat_annotations, chat_chain, room_appearances
    from ouroboros.gateway import history as history_mod
    from tests._store_shared import seed_result

    project = create_project(tmp_path, "quiet-room", name="Quiet room")
    chat = project["chat_id"]
    question = {"quiz_id": "q1", "question": "Which?", "options": ["a", "b"]}
    seed_result(tmp_path, "asker", {"task_id": "asker", "status": "running", "chat_id": chat, "ts": ts(0),
                                    "owner_quiz": {"q1": {**question, "state": "open"}}})
    write_task_result(tmp_path, "tree-root", "running", root_task_id="tree-root", chat_id=1)
    write_task_result(tmp_path, "kid-1", "running", delegation_role="subagent",
                      parent_task_id="tree-root", root_task_id="tree-root")
    write_task_result(tmp_path, "kid-2", "running", delegation_role="subagent",
                      parent_task_id="kid-1", root_task_id="tree-root")
    bind_task_to_project(tmp_path, "asker", project["id"], origin={"absent": "system"})
    bind_task_to_project(tmp_path, "tree-root", project["id"], origin={"absent": "system"})

    steer = ds.append(tmp_path, "chat", {"ts": ts(0), "chat_id": chat, "direction": "in", "text": "Steer",
                                         "client_message_id": "owner-1"})
    steer_address = chat_chain.format_address(chat_chain.row_address(steer.row))
    assert chat_annotations.append_chat_annotation(
        tmp_path, "owner-1", action="steer_task", status="delivered", routing_token="act-1",
        source_chat_id=chat, source_row_address=steer_address,
    )
    quiz_row = ds.append(tmp_path, "chat", {"ts": ts(1), "chat_id": chat, "direction": "out", "type": "quiz",
                                            "task_id": "asker", "text": "Which?", "quiz": {**question, "state": "open"}})
    ds.append(tmp_path, "progress", {"ts": ts(1), "chat_id": chat, "task_id": "asker", "content": "waiting"})
    ds.append(tmp_path, "progress", {"ts": ts(2), "chat_id": 1, "task_id": "kid-1", "content": "kid work"})

    status, first = history(tmp_path, chat_id=str(chat), repair="settled")
    assert status == 200 and first["window"]["complete"] and first["window"]["truncated_by"] == []
    assert "asker" in (history_paging._unpack_cursor(first["after_cursor"]).get("held") or {})
    owner_row = next(m for m in first["messages"] if m.get("client_message_id") == "owner-1")
    assert owner_row["chat_annotation"]["status"] == "delivered"
    assert owner_row["chat_annotation"]["source_row_address"] == steer_address

    captured_pages, gap_calls = [], []
    real_select, real_read_gaps = history_mod.select_history_page, room_appearances.read_gaps

    def observe_select(*args, **kwargs):
        page = real_select(*args, **kwargs)
        captured_pages.append(page)
        return page

    def observe_gaps(root, chat_id, keys, lower, upper):
        missing = real_read_gaps(root, chat_id, keys, lower, upper)
        gap_calls.append((chat_id, tuple(keys), lower, upper, set(missing)))
        return missing

    with monkeypatch.context() as quiet_guard:
        quiet_guard.setattr(chat_chain, "_reached",
                            lambda *_a, **_k: pytest.fail("quiet after must not enumerate descendants"))
        quiet_guard.setattr(history_mod, "select_history_page", observe_select)
        quiet_guard.setattr(room_appearances, "read_gaps", observe_gaps)
        status, quiet = history(tmp_path, chat_id=str(chat), cursor=first["after_cursor"], repair="settled")
        assert status == 200 and quiet["messages"] == [] and "repairs" not in quiet
        assert not quiet["window"]["complete"] and quiet["window"]["truncated_by"] == ["page"]
        assert "asker" in (history_paging._unpack_cursor(quiet["after_cursor"]).get("held") or {})
        chat_keys = captured_pages[-1]["lens"]["chat"].keys
        progress_keys = captured_pages[-1]["lens"]["progress"].keys
        assert ("appearance", f"room:{chat}") in chat_keys
        for keys in (chat_keys, progress_keys):
            assert not any(val in {"kid-1", "kid-2", "task:kid-1", "task:kid-2"} for _col, val in keys)
        cut_chat = first["coverage"]["upper"]["chat"]
        assert len(gap_calls) == 1
        gap_chat, gap_keys, gap_lower, gap_upper, gap_missing = gap_calls[0]
        assert gap_chat == chat and f"room:{chat}" in gap_keys
        assert (gap_lower, gap_upper, gap_missing) == (cut_chat, cut_chat, set())

        # Settling a held task without new dialogue bytes still projects repairs without enumerating descendants.
        seed_result(tmp_path, "asker", {"task_id": "asker", "status": "completed", "chat_id": chat, "ts": ts(0),
                                        "owner_quiz": {"q1": {**question, "state": "closed"}}})
        status, repaired = history(tmp_path, chat_id=str(chat), cursor=quiet["after_cursor"], repair="settled")
        assert status == 200 and repaired["messages"] == []
        closed = next(row for row in repaired["repairs"] if row.get("msg_type") == "quiz")
        assert closed["history_id"] == f"chat:{quiz_row.seq}" and closed["quiz"]["state"] == "closed"

        # Annotation changes still reset the quiet delta.
        assert chat_annotations.append_chat_annotation(
            tmp_path, "owner-1", action="steer_task", status="failed", routing_token="act-2",
            source_chat_id=chat, source_row_address=steer_address,
        )
        status, notes_reset = history(tmp_path, chat_id=str(chat), cursor=repaired["after_cursor"], repair="settled")
        assert status == 409 and notes_reset["reason_code"] == "history_delta_reset"
        assert notes_reset["detail"] == "notes_changed"

    # Once either stream end advances, descendant expansion resumes and captures new descendant rows.
    _, fresh = history(tmp_path, chat_id=str(chat), repair="settled")
    write_task_result(tmp_path, "kid-3", "running", delegation_role="subagent",
                      parent_task_id="kid-2", root_task_id="tree-root")
    prog_moved = ds.append(tmp_path, "progress", {"ts": ts(5), "chat_id": 1,
                                                  "task_id": "kid-3", "content": "progress moved"})
    status, delta_prog = history(tmp_path, chat_id=str(chat), cursor=fresh["after_cursor"], repair="settled")
    assert status == 200 and _physical_rows(delta_prog) == [
        (f"progress:{prog_moved.seq}", {"source": "progress", "offset": prog_moved.seq}, "progress moved"),
    ]

    write_task_result(tmp_path, "kid-4", "running", delegation_role="subagent",
                      parent_task_id="kid-2", root_task_id="tree-root")
    chat_moved = ds.append(tmp_path, "chat", {"ts": ts(6), "chat_id": 1, "direction": "out",
                                              "task_id": "kid-4", "text": "chat moved"})
    status, delta_chat = history(tmp_path, chat_id=str(chat), cursor=delta_prog["after_cursor"], repair="settled")
    assert status == 200 and _physical_rows(delta_chat) == [
        (f"chat:{chat_moved.seq}", {"source": "chat", "offset": chat_moved.seq}, "chat moved"),
    ]

    # A real pending appearance (``appearances=None``) must surface in both coverage and window on an empty quiet after.
    ds.append(tmp_path, "chat", {"ts": ts(7), "chat_id": 1, "direction": "out", "task_id": "tree-root",
                                 "type": "main_notice", "text": "Unindexed notice."}, appearances=None)
    status, deriving = history(tmp_path, chat_id=str(chat), repair="settled")
    assert status == 200 and deriving.get("after_cursor")
    assert "appearances_deriving" in deriving["coverage"]["spans"]["chat"]["gaps"]
    assert "chat_appearances_deriving" in deriving["window"]["truncated_by"]
    with monkeypatch.context() as quiet_guard:
        quiet_guard.setattr(chat_chain, "_reached",
                            lambda *_a, **_k: pytest.fail("quiet after must not enumerate descendants"))
        status, quiet_deriving = history(tmp_path, chat_id=str(chat), cursor=deriving["after_cursor"], repair="settled")
        assert status == 200 and quiet_deriving["messages"] == []
        cut = deriving["coverage"]["upper"]["chat"]
        assert (quiet_deriving["coverage"]["spans"]["chat"]["from"],
                quiet_deriving["coverage"]["spans"]["chat"]["to"]) == (cut, cut)
        assert "appearances_deriving" in quiet_deriving["coverage"]["spans"]["chat"]["gaps"]
        assert not quiet_deriving["window"]["complete"]
        assert "chat_appearances_deriving" in quiet_deriving["window"]["truncated_by"]

        assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
        status, quiet_cleared = history(tmp_path, chat_id=str(chat), cursor=quiet_deriving["after_cursor"],
                                        repair="settled")
        assert status == 200 and quiet_cleared["messages"] == []
        assert quiet_cleared["coverage"]["spans"]["chat"]["gaps"] == []
        assert quiet_cleared["window"]["truncated_by"] == ["page"]


def test_project_history_and_search_cross_500_descendant_frontier_under_999_variable_floor(tmp_path, monkeypatch):
    import contextlib
    import sqlite3
    from ouroboros import store, task_store
    from ouroboros.gateway.chat_search import search_room

    project = create_project(tmp_path, "wide-room", name="Wide room")
    chat = project["chat_id"]
    with store.open_store(tmp_path, write=True) as txn:
        txn.store_task({"task_id": "par", "status": "running", "root_task_id": "par", "chat_id": 1, "_schema_version": 1})
        for i in range(520):
            txn.store_task({"task_id": f"c-{i:03d}", "status": "running", "delegation_role": "subagent",
                            "parent_task_id": "par", "_schema_version": 1})
        txn.store_task({"task_id": "deep-leaf", "status": "completed", "parent_task_id": "c-515", "_schema_version": 1})
    bind_task_to_project(tmp_path, "par", project["id"], origin={"absent": "system"})
    chat_row = ds.append(tmp_path, "chat", {"ts": ts(1), "chat_id": 1, "direction": "out",
                                            "task_id": "deep-leaf", "text": "plover beyond 500 frontier"})
    prog_row = ds.append(tmp_path, "progress", {"ts": ts(2), "chat_id": 1,
                                                "task_id": "deep-leaf", "content": "step beyond 500"})

    real_open = store.open_store
    seen = []

    @contextlib.contextmanager
    def limited_open(*args, **kwargs):
        with real_open(*args, **kwargs) as txn:
            conn = txn.conn
            if not hasattr(conn, "setlimit"):  # Python 3.10 exercises the same tree with its native limit.
                yield txn
                return
            key = sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER
            prior = conn.setlimit(key, 999)
            try:
                seen.append(conn.getlimit(key))
                yield txn
            finally:
                conn.setlimit(key, prior)

    monkeypatch.setattr(store, "open_store", limited_open)
    monkeypatch.setattr(task_store, "open_store", limited_open)
    status, page = history(tmp_path, chat_id=str(chat))
    assert status == 200 and _physical_rows(page) == [
        (f"chat:{chat_row.seq}", {"source": "chat", "offset": chat_row.seq}, "plover beyond 500 frontier"),
        (f"progress:{prog_row.seq}", {"source": "progress", "offset": prog_row.seq}, "step beyond 500"),
    ]
    found = search_room(tmp_path, chat, "plover")
    assert [(row["history_id"], row["text"]) for row in found["candidates"]] == [
        (f"chat:{chat_row.seq}", "plover beyond 500 frontier"),
    ]
    if hasattr(sqlite3.Connection, "setlimit"):
        assert set(seen) == {999}


def test_nul_task_ids_isolate_prefix_collisions_across_history_search_and_chat_chain(tmp_path):
    """Descendant probes find candidates. Only the room rule can put them in the Project."""
    from ouroboros import chat_chain, store
    from ouroboros.gateway.chat_search import search_room
    from ouroboros.projects_registry import RoomResolver
    from ouroboros.room_membership import row_rooms

    garden = create_project(tmp_path, "garden")["chat_id"]
    yard = create_project(tmp_path, "yard")["chat_id"]
    plain, bound, child = "pfx", "pfx\x00bound", "kid\x00nul"
    with store.open_store(tmp_path, write=True) as txn:
        for task, parent, root in ((plain, "", ""), ("decoy", plain, plain), (bound, "", ""),
                                   ("middle", bound, ""), (child, "middle", ""), ("leaf", child, ""),
                                   ("root-only", "", child)):
            txn.store_task({"task_id": task, "parent_task_id": parent, "root_task_id": root,
                            "status": "running", "chat_id": 1, "_schema_version": 1})
    bind_task_to_project(tmp_path, plain, "yard", origin={"absent": "system"})
    bind_task_to_project(tmp_path, bound, "garden", origin={"absent": "system"})

    # The root hint looks up that key's explicit binding, not its parents. Both the leaf
    # and root-only are reached through child, but only the leaf inherits the Project.
    rows = []
    for task, text, room in ((plain, "plain", yard), ("decoy", "decoy", yard), (bound, "bound", garden),
                             (child, "child", garden), ("leaf", "leaf", garden), ("root-only", "unbound", 1),
                             ("missing", "saved hint", garden)):
        link = {"task_id": task, **({"root_task_id": bound} if task == "missing" else {})}
        for stream, content in (("chat", {"direction": "out", "text": text}), ("progress", {"content": text})):
            entry = ds.append(tmp_path, stream, {"ts": ts(len(rows)), "chat_id": 1, **link, **content})
            rows.append((room, stream, entry, text))
    for task, room in ((plain, yard), (bound, garden)):
        text = f"reply to {room}"
        entry = ds.append(tmp_path, "chat", {
            "ts": ts(len(rows)), "chat_id": 1, "direction": "in", "client_message_id": f"rep-{room}", "text": text,
            "reply_to": {"address": f"task:{task}", "task_id": task, "target_home": "work"},
        }, appearances=[f"task:{task}"])
        rows.append((room, "chat", entry, text))

    # Classify every physical row without the candidate query, then exercise the public readers.
    rooms = RoomResolver(tmp_path, indexed=True)
    projects = {garden, yard}
    for room, stream, entry, text in rows:
        assert row_rooms(1, entry.row, projects, rooms) & projects == ({room} if room != 1 else set()), text
    for chat in (garden, yard):
        expected = [(f"{stream}:{entry.seq}", {"source": stream, "offset": entry.seq}, text)
                    for room, stream, entry, text in rows if room == chat]
        status, page = history(tmp_path, chat_id=str(chat))
        assert status == 200 and _physical_rows(page) == expected
        messages = [(key, text) for key, pos, text in expected if pos["source"] == "chat"]
        found = search_room(tmp_path, chat, "reply to")
        assert [(row["history_id"], row["text"]) for row in found["candidates"]] == messages[::-1]
        assert [row["text"] for _, row, _ in chat_chain.iter_room_rows(tmp_path, chat)] == [s for _, s in messages]


@pytest.mark.parametrize("reader,address", [(reader, address) for reader in ("history", "search")
                                            for address in ("exact", "partial")] + [("around", "partial")])
def test_a_project_opening_is_addressed_only_after_the_import_frontier_is_frozen(tmp_path, monkeypatch, healthy_main,
                                                                                reader, address):
    """An import that finishes between resolving a Project's opening and the frontier's snapshot is never a clean absence.

    An exact address is left to the lens, after the freeze. A partial one is resolved while the room's bindings are
    read, before it: an import that finishes right after that read must not turn "not yet" into "no such row".
    """
    from ouroboros import chat_chain, project_dialogue
    from ouroboros.gateway.chat_search import make_chat_search_endpoint
    from ouroboros.owner_relay import owner_row_source
    from tests._bindings import save_bindings

    chat = create_project(tmp_path, "garden")["chat_id"]
    opening = {"ts": ts(0), "chat_id": 1, "direction": "in", "text": "orchard", "client_message_id": "start"}
    seed(tmp_path, archives={"chat_20260901T000000.jsonl": [opening]},
         live={"chat": [{"ts": ts(1), "chat_id": chat, "direction": "in", "text": "later"}]})
    di.cutover(tmp_path)
    ref, text = owner_row_source(opening)
    if address == "partial":
        ref = {key: value for key, value in ref.items() if key != "row_sha256"}
    save_bindings(tmp_path, {"bindings": {"work": {"project_id": "garden", "project_chat_id": chat,
                                                   "source_ref": ref, "source_text": text, "source_projectable": True}}})
    resolved = history_paging if address == "exact" else project_dialogue
    resolve, finished = resolved.owner_message_entries, []

    def finish_import(*args, **kwargs):
        try:
            return resolve(*args, **kwargs)  # what the opening resolves to while the import is still pending
        finally:
            if not finished:
                finished.append(di.run_dialogue_import(tmp_path))

    def search():
        response = asyncio.run(make_chat_search_endpoint(tmp_path)(
            SimpleNamespace(query_params={"chat_id": str(chat), "q": "orchard"})))
        return response.status_code, json.loads(response.body)

    # A pending archive must not hide a readable suffix merely because the opening is partial.
    code, tail = history(tmp_path, chat_id=chat, n_human="10")
    assert code == 200 and any(m.get("text") == "later" for m in tail["messages"]), tail
    assert "chat_importing" in tail["window"]["truncated_by"]
    link = chat_chain.format_address(chat_chain.row_address(opening))
    with monkeypatch.context() as patch:
        patch.setattr(resolved, "owner_message_entries", finish_import)
        if reader == "around":
            status, page = history(tmp_path, chat_id=chat, around=link)
        else:
            status, page = history(tmp_path, chat_id=chat, n_human="10") if reader == "history" else search()
    assert finished, "the opening was never resolved"  # the race this test arranges actually happened
    if reader == "around":
        assert status == 503, page
        code, landed = history(tmp_path, chat_id=chat, around=link)
        assert code == 200 and landed["anchor"]["state"] == "found", landed
    elif reader == "history":
        assert status == 503 or "chat_importing" in page["window"]["truncated_by"], page
        if address == "partial" and status == 200:
            # The retained text is visible, but this read could not prove a physical address.
            [copy] = [m for m in page["messages"] if m.get("text") == text]
            assert copy["origin_projected"] and "source_row_address" not in copy and "row_address" not in copy
    else:
        assert status == 503 or (page["searched"]["importing"] and not page["searched"]["beginning"]), page
    # The frontier was frozen before the opening was resolved; the next read, with the import finished, shows the row.
    status, page = history(tmp_path, chat_id=chat, n_human="10")
    code, found = search()
    assert status == code == 200, (page, found)
    assert [row["text"] for row in found["candidates"]] == ["orchard"], found
    assert found["candidates"][0]["history_id"] in {m.get("history_id") for m in page["messages"]}


@pytest.mark.parametrize("task_id, role, child", [("plain\x00old", "", False), ("other!old", "subagent", True)])
def test_a_historical_task_id_is_placed_by_the_document_the_read_holds(tmp_path, task_id, role, child):
    """A row whose id the live validator refuses keeps both cursors: its author comes from the document this read holds."""
    from ouroboros import store

    garden = create_project(tmp_path, "garden")["chat_id"]
    with store.open_store(tmp_path, write=True) as txn:
        txn.store_task({"task_id": task_id, "parent_task_id": "parent" if child else "", "root_task_id": "", "status": "running",
                        "chat_id": 1, "delegation_role": role, "_schema_version": 1})
    bind_task_to_project(tmp_path, task_id, "garden", origin={"absent": "system"})
    for minute in range(3):
        ds.append(tmp_path, "chat", {"ts": ts(minute), "chat_id": garden, "direction": "in", "text": f"in {minute}"})
    row = ds.append(tmp_path, "chat", {"ts": ts(3), "chat_id": 1, "direction": "out", "text": "answer",
                                       "task_id": task_id})
    status, page = history(tmp_path, chat_id=garden, n_human="1")
    assert status == 200, page
    assert page["next_cursor"] and page["after_cursor"], page["window"]
    assert "projection_failed" not in page["coverage"]["spans"]["chat"]["gaps"], page["coverage"]
    code, older = history(tmp_path, chat_id=garden, n_human="1", cursor=page["next_cursor"])
    assert code == 200 and any(m.get("text", "").startswith("in ") for m in older["messages"])
    newest = f"chat:{row.seq}"
    assert (page["window"].get("latest_message") or {}).get("history_id") == (None if child else newest)
    answer, = (m for m in page["messages"] if m.get("history_id") == newest)
    if child:
        assert (answer.get("delegation_role"), answer.get("parent_task_id")) == (role, "parent"), answer
        assert not answer.get("task_terminal_status")
    code, quiet = history(tmp_path, chat_id=garden, n_human="1", cursor=page["after_cursor"])
    assert code == 200 and not quiet["messages"], quiet


@pytest.mark.parametrize('task', ['child', 'other!old'])
def test_child_lineage_is_not_a_receipt_for_a_different_attempt(tmp_path, task):
    from ouroboros import store

    room = create_project(tmp_path, 'garden')['chat_id']
    with store.open_store(tmp_path, write=True) as txn:
        txn.store_task({'task_id': task, 'parent_task_id': 'parent', 'root_task_id': 'parent',
                        'chat_id': room, 'delegation_role': 'subagent', '_schema_version': 1,
                        'status': 'running', '_attempt': 2, 'subagent_role': 'reader',
                        'executor_route': 'codex', 'model': 'second',
                        'effort_level': 'high', 'coordinator_billing': 'subscription'})
    bind_task_to_project(tmp_path, task, 'garden', origin={'absent': 'system'})
    ds.append(tmp_path, 'progress', {'ts': ts(0), 'chat_id': room, 'task_id': 'parent', 'content': 'parent'})
    observation = {'task_id': task, 'task_attempt': '1', 'run_id': 'run', 'attempt_id': 'a1',
                   'harness_id': 'first', 'phase': 'running', 'revision': 1}
    ds.append(tmp_path, 'progress', {'ts': ts(1), 'chat_id': room, 'task_id': task, 'content': 'step 1',
                                     'executor_observation': observation, 'subagent_role': 'original'})
    ds.append(tmp_path, 'chat', {'ts': ts(2), 'chat_id': room, 'task_id': task, 'direction': 'system',
                                 'type': 'task_summary', 'task_attempt': 1, 'text': 'First attempt',
                                 'task_terminal_status': 'failed', 'model': 'first', 'rounds': 3})
    ds.append(tmp_path, 'progress', {'ts': ts(3), 'chat_id': room, 'task_id': task,
                                     'task_attempt': 2, 'content': 'step 2'})
    status, page = history(tmp_path, chat_id=room)
    assert status == 200, page
    first, second = [m for m in page['messages'] if m.get('task_id') == task and m.get('is_progress')]
    summary, = (m for m in page['messages'] if m.get('text') == 'First attempt')
    assert [first['task_attempt'], summary['task_attempt'], second['task_attempt']] == [1, 1, 2]
    assert first['executor_observation'] == observation
    assert (summary['model'], summary['rounds'], summary['task_terminal_status']) == ('first', 3, 'failed')
    for row in (first, summary, second):
        assert (row['subagent_task_id'], row['parent_task_id'], row['root_task_id']) == (task, 'parent', 'parent')
        assert row['delegation_role'] == 'subagent'
        assert row['subagent_role'] == ('original' if row is first else 'reader')
    execution = {'executor_route', 'requested_executor_route', 'effort_level', 'coordinator_billing',
                 'coordinator_route', 'use_local_model', 'model_lane', 'actual_substrate', 'execution_evidence'}
    assert not execution.intersection(summary)
    assert not (execution | {'model', 'task_terminal_status'}).intersection(first)
    if task == 'child':
        assert second['executor_route'] == 'codex' and second['model'] == 'second'
    else:
        assert not (execution | {'model', 'task_terminal_status'}).intersection(second)


@pytest.mark.parametrize("key,typed,original,child", [
    ("pfx\x00mixed", "root", "subagent", False),
    ("pfx\x00child", "subagent", "root", True),
    ("pfx\x00only", "subagent", None, True),
    ("raw\x00child", "", "subagent", True),
    ("pad-39", "subagent", "root", True),
    ("valid", "", "subagent", True),
])
def test_padded_speaker_uses_the_same_role_as_search_and_message_dating(
        tmp_path, monkeypatch, healthy_main, key, typed, original, child):
    from ouroboros import room_messages, task_store
    from ouroboros.gateway.chat_search import search_room
    from ouroboros.projects_registry import RoomResolver
    from tests._store_shared import seed_result

    padded = f" {key} "
    seed_result(tmp_path, key, {"chat_id": 1, "status": "running", "delegation_role": typed,
                                "parent_task_id": "parent" if typed == "subagent" else "", "model": "new"})
    if original:
        seed_result(tmp_path, padded, {"chat_id": 1, "status": "running", "metadata": {
            "delegation_role": original, "parent_task_id": "old-parent", "model": "old"}})
    previous = ds.append(tmp_path, "chat", {"ts": ts(0), "chat_id": 1, "direction": "out", "text": "Before"})
    entry = ds.append(tmp_path, "chat", {"ts": ts(1), "chat_id": 1, "direction": "out",
                                         "task_id": padded, "text": "Garden"})
    assert bool(room_messages.classified([entry.row], RoomResolver(tmp_path, strict=True))) is not child
    candidates = {c["history_id"] for c in search_room(tmp_path, 1, "Garden")["candidates"]}
    assert (f"chat:{entry.seq}" in candidates) is not child
    reads, display = [], task_store.display_documents

    def capture(root, ids, *args):
        reads.extend(ids)
        return display(root, ids, *args)

    monkeypatch.setattr(task_store, "display_documents", capture)
    status, page = history(tmp_path)
    assert status == 200 and page["after_cursor"], page
    assert page["window"]["latest_message"]["history_id"] == f"chat:{(previous if child else entry).seq}"
    answer, = (m for m in page["messages"] if m.get("text") == "Garden")
    assert (answer.get("delegation_role") == "subagent") is child
    if child:
        assert answer["parent_task_id"] == ("parent" if typed else "old-parent")
    assert not {"model", "executor_route", "task_attempt", "task_terminal_status"} & answer.keys()
    assert reads.count(padded) == (0 if typed else 1)


@pytest.mark.parametrize("older", [False, True])
def test_historical_speakers_share_one_metadata_read_even_below_the_page(tmp_path, monkeypatch, healthy_main, older):
    from ouroboros import store, task_store
    from tests._store_shared import seed_old_task

    answer = ds.append(tmp_path, "chat", {"ts": ts(0), "chat_id": 1, "direction": "out", "text": "Root"})
    tasks = {f" legacy\x00{i} " for i in range(12)}
    with store.open_store(tmp_path, write=True) as txn:
        for task in tasks:
            seed_old_task(txn, task, chat_id=1, metadata={"delegation_role": "subagent", "parent_task_id": "p"})
    for i, task in enumerate(sorted(tasks), 1):
        ds.append(tmp_path, "chat", {"ts": ts(i), "chat_id": 1, "direction": "out", "task_id": task, "text": "Note"})
    ds.append(tmp_path, "chat", {"ts": ts(20), "chat_id": 1, "direction": "in", "text": "Owner"})
    batches, display = [], task_store.display_documents

    def count(root, ids, *args):
        if batch := tasks.intersection(ids):
            batches.append(batch)
        return display(root, ids, *args)

    monkeypatch.setattr(task_store, "display_documents", count)
    monkeypatch.setattr(history_paging, "_RECENT_WINDOW_BYTES", 1)
    status, page = history(tmp_path, n_human="1" if older else "20")
    assert status == 200 and page["after_cursor"], page
    assert page["window"]["latest_message"] == {"history_id": f"chat:{answer.seq}", "out_of_order": older}
    assert batches == [tasks]
    children = [m for m in page["messages"] if m.get("delegation_role") == "subagent"]
    assert {m["task_id"] for m in children} == (set() if older else tasks)

    def unavailable(root, ids, *args):
        if batch := tasks.intersection(ids):
            batches.append(batch)
            raise store.StoreError("metadata unavailable")
        return display(root, ids, *args)

    batches.clear()
    monkeypatch.setattr(task_store, "display_documents", unavailable)
    status, page = history(tmp_path, n_human="1" if older else "20")
    assert status == 200 and page["window"]["latest_message"] is None
    assert not page.get("after_cursor") and not page.get("next_cursor")
    assert batches == [tasks]


def test_a_missing_historical_task_is_distinct_from_an_unreadable_one(tmp_path, monkeypatch, healthy_main):
    from ouroboros import task_store, store

    row = ds.append(tmp_path, "chat", {"ts": ts(0), "chat_id": 1, "direction": "out", "text": "answer",
                                       "task_id": "gone\x00old", "task_terminal_status": "completed"})
    status, page = history(tmp_path, n_human="1")
    assert status == 200 and page["window"]["latest_message"]["history_id"] == f"chat:{row.seq}"
    assert page["messages"][0]["task_terminal_status"] == "completed"
    read = task_store.display_documents

    from ouroboros.task_reads import TaskReads
    asked, views = [], TaskReads.views

    def count(reader, ids):
        if "gone\x00old" in ids:
            asked.append(ids)
        return views(reader, ids)

    monkeypatch.setattr(TaskReads, "views", count)
    for minute in range(1, 9):
        ds.append(tmp_path, "chat", {"ts": ts(minute), "chat_id": 1, "direction": "out", "text": "answer",
                                     "task_id": "gone\x00old"})

    failures = []

    def unavailable(root, ids, *args, **kwargs):
        if "gone\x00old" in ids:
            failures.append(ids)
            raise error("unreadable task")
        return read(root, ids, *args, **kwargs)

    error = store.StoreError
    monkeypatch.setattr(task_store, "display_documents", unavailable)
    status, page = history(tmp_path, n_human="20")
    assert status == 200 and page["window"]["latest_message"] is None
    assert not page.get("after_cursor") and not page.get("next_cursor")
    assert not any(m.get("task_terminal_status") for m in page["messages"])
    assert len(asked) == len(failures) == 1
    assert "projection_failed" in page["coverage"]["spans"]["chat"]["gaps"], page["coverage"]
    error = store.StoreMigrating
    status, page = history(tmp_path, n_human="20")
    assert status == 503 and page["reason_code"] == "migrating"


def test_hidden_numbered_summary_keeps_its_own_child_identity_and_publication(tmp_path, healthy_main):
    from tests._store_shared import seed_result

    task = "old!child"
    seed_result(tmp_path, task, {"status": "completed", "chat_id": 1, "_attempt": 2,
                                 "model": "second", "executor_route": "codex", "metadata": {
                                     "delegation_role": "subagent", "parent_task_id": "parent",
                                     "root_task_id": "root", "role": "reader"}})
    ds.append(tmp_path, "chat", {"ts": ts(1), "chat_id": 1, "direction": "system", "type": "task_summary",
                                 "text": "Old ending", "summary_kind": "terminal_result_projection",
                                 "outcome_authority": "canonical_task_result_after_finalization",
                                 "task_id": task, "task_attempt": 1, "subagent_role": "writer",
                                 "outcome_final": True, "outcome_phase": "cancelled", "status": "cancelled"})
    status, page = history(tmp_path)
    assert status == 200, page
    receipt, = (row for row in page["messages"] if row.get("summary_kind") == "terminal_result_projection")
    assert (receipt["delegation_role"], receipt["parent_task_id"], receipt["root_task_id"],
            receipt["subagent_task_id"], receipt["subagent_role"]) == ("subagent", "parent", "root", task, "writer")
    assert receipt["task_attempt"] == 1 and receipt["historical_terminal"]["status"] == "cancelled"
    assert not {"task_terminal_status", "current_outcome", "executor_route", "model", "coordinator_billing"} & receipt.keys()


@pytest.mark.parametrize('reading', ['history', 'fallback', 'search'])
def test_project_keeps_the_partial_opening_resolved_before_a_late_rival(tmp_path, monkeypatch, reading):
    from ouroboros import chat_chain
    from ouroboros.gateway.chat_search import search_room
    from ouroboros.project_dialogue import build_owner_message_ref
    from tests._bindings import save_bindings

    chat = create_project(tmp_path, 'garden')['chat_id']
    row = {'ts': ts(0), 'chat_id': 1, 'direction': 'in', 'text': 'orchard'}
    first = ds.append(tmp_path, 'chat', row)
    if reading == 'fallback':
        ds.append(tmp_path, 'chat', {'ts': ts(2), 'chat_id': chat, 'direction': 'in', 'text': 'later'})
    ref = build_owner_message_ref(chat_id=1, client_message_id='', ts='', text='orchard')
    save_bindings(tmp_path, {'bindings': {'work': {'project_id': 'garden', 'project_chat_id': chat,
                                                   'source_ref': ref, 'source_text': 'orchard'}}})
    freeze = history_paging.HistorySource.__init__
    rivals = []

    def append_after_freeze(reader, *args, **kwargs):
        freeze(reader, *args, **kwargs)
        if reader.source == 'chat' and not rivals:
            rivals.append(ds.append(tmp_path, 'chat', {**row, 'ts': ts(1)}))

    monkeypatch.setattr(history_paging.HistorySource, '__init__', append_after_freeze)
    if reading != 'search':
        code, page = history(tmp_path, chat_id=chat, n_human='1')
        assert code == 200, page
        rows = page['messages']
        assert not any(r.get('system_type') == 'origin_omission' for r in rows), rows
    else:
        rows = search_room(tmp_path, chat, 'orchard')['candidates']
    assert rivals
    [shown] = [r for r in rows if r['text'] == 'orchard']
    if reading == 'fallback':
        assert shown['origin_projected'] and shown['source_row_address'] == chat_chain.format_address(chat_chain.row_address(row))
    else:
        assert shown['history_id'] == f'chat:{first.seq}'
    assert not search_room(tmp_path, chat, 'orchard')['candidates']  # now the rival is in scope


def test_a_failed_opening_read_is_not_retried_while_rendering_the_copy(tmp_path, monkeypatch):
    from ouroboros import project_dialogue
    from tests._bindings import save_bindings

    chat = create_project(tmp_path, "garden")["chat_id"]
    row = {"ts": ts(0), "chat_id": 1, "direction": "in", "text": "orchard"}
    ds.append(tmp_path, "chat", row)
    ref = project_dialogue.build_owner_message_ref(chat_id=1, client_message_id="", ts="", text=row["text"])
    save_bindings(tmp_path, {"bindings": {"work": {"project_id": "garden", "project_chat_id": chat,
                                                   "source_ref": ref, "source_text": row["text"]}}})
    lookup = project_dialogue.owner_message_entries

    def fail_once(root, refs):
        monkeypatch.setattr(project_dialogue, "owner_message_entries", lookup)
        raise ds.StoreError("opening unavailable")

    monkeypatch.setattr(project_dialogue, "owner_message_entries", fail_once)
    code, page = history(tmp_path, chat_id=chat)
    assert code == 200 and "projection_failed" in page["coverage"]["spans"]["chat"]["gaps"]
    assert any(m.get("system_type") == "origin_omission" for m in page["messages"])
    assert all(m.get("text") != "orchard" for m in page["messages"])
    assert any(m.get("text") == "orchard" for m in history(tmp_path, chat_id=chat)[1]["messages"])


def test_pending_partial_opening_does_not_hold_an_unrelated_link(tmp_path, monkeypatch):
    from ouroboros import chat_chain, place_arrivals
    from ouroboros.owner_relay import owner_row_source
    from tests._bindings import save_bindings

    chat = create_project(tmp_path, 'garden')['chat_id']
    original = {'ts': ts(0), 'chat_id': 1, 'direction': 'in', 'text': 'orchard', 'client_message_id': 'start'}
    other = {'ts': ts(1), 'chat_id': 1, 'direction': 'out', 'text': 'elsewhere'}
    seed(tmp_path, archives={'chat_20260901T000000.jsonl': [original]}, live={'chat': [other]})
    di.cutover(tmp_path)
    ref, text = owner_row_source(original)
    del ref['row_sha256']
    save_bindings(tmp_path, {'bindings': {'work': {'project_id': 'garden', 'project_chat_id': chat,
                                                   'source_ref': ref, 'source_text': text, 'source_projectable': True}}})
    link = chat_chain.format_address(chat_chain.row_address(other))
    for room in (chat, 42):
        monkeypatch.setattr(place_arrivals, 'holds_history_import', lambda *_: pytest.fail('no page to prepare'))
        code, moved = history(tmp_path, chat_id=room, around=link)
        assert code == 200 and moved['anchor']['state'] == 'moved' and moved['anchor']['chat_id'] == 1, moved
        assert di.pending_segments(tmp_path)


def test_a_miss_before_archive_commit_cannot_prove_a_link_absent(tmp_path, monkeypatch):
    from ouroboros import chat_chain

    row = {'ts': ts(0), 'chat_id': 1, 'direction': 'in', 'text': 'orchard'}
    seed(tmp_path, archives={'chat_20260901T000000.jsonl': [row]})
    di.cutover(tmp_path)
    require = ds.require_imported
    imports = []

    def finish_before_coverage(root, stream, **kw):
        if stream == 'chat' and not imports:
            imports.append(di.run_dialogue_import(root))
        require(root, stream, **kw)

    monkeypatch.setattr(ds, 'require_imported', finish_before_coverage)
    found, target = chat_chain.resolve_history_row(tmp_path, chat_chain.format_address(chat_chain.row_address(row)))
    assert imports and found == row and target['source'] == 'chat', target


def test_damaged_legacy_handoff_keeps_the_rest_of_the_page(tmp_path, healthy_main):
    from ouroboros import store

    task = "other!old"
    with store.open_store(tmp_path, write=True) as txn:
        txn.store_task({"task_id": task, "chat_id": 1, "status": "running", "_schema_version": 1})
        txn.conn.execute("INSERT INTO task_handoffs(task_id,op_id,kind,facts) VALUES (?,?,?,?)",
                         (task, "op", "launch_handoffs", "{"))
    ds.append(tmp_path, "chat", {"ts": ts(0), "chat_id": 1, "direction": "in", "text": "Hello"})
    ds.append(tmp_path, "chat", {"ts": ts(1), "chat_id": 1, "direction": "out", "text": "answer", "task_id": task})
    status, page = history(tmp_path)
    assert status == 200 and any(m.get("text") == "Hello" for m in page["messages"]), page
    assert not page.get("after_cursor") and "projection_failed" in page["coverage"]["spans"]["chat"]["gaps"]
