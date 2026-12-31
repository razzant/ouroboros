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
    from ouroboros import task_store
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
        fault.setattr(task_store, "task_facts", busy)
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
