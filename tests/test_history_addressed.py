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
    VM steps. Main's lens enumerates the store's rooms (one row per chat, never history), so the
    number of rooms is fixed here; the Project room's cost is also equal with one or thirty rooms."""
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
