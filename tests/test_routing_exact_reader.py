"""Open the exact readers Main offers, including moves and uncertain appearances."""
import json
from unittest.mock import patch

import pytest

from ouroboros import chat_chain, dialogue_store as ds, project_admission, room_appearances
from ouroboros import server_routing_context as routing, store, store_bindings
from ouroboros.owner_relay import owner_row_source
from ouroboros.projects_registry import create_project
from ouroboros.task_results import write_task_result
from ouroboros.tools.chronicle import chronicle_tools
from ouroboros.tools.registry import ToolContext
from tests._bindings import save_bindings


def test_main_reader_follows_admission_without_a_binding(tmp_path):
    room = create_project(tmp_path, "garden", settings={})["chat_id"]
    stamp = "2026-10-01T00:01:00Z"
    saved = ds.append(tmp_path, "chat", {"ts": stamp, "direction": "out", "chat_id": 1,
                                         "task_id": "native", "text": "Before admission"})
    ds.append(tmp_path, "chat", {"ts": stamp, "direction": "out", "chat_id": 1, "text": "Main only"})
    ds.append(tmp_path, "chat", {"ts": stamp, "direction": "in", "chat_id": -7, "text": "Peer only"})
    write_task_result(tmp_path, "native", "running", chat_id=room)

    rows, gaps = [], set()
    routing._recent_routing_dialogue(tmp_path, rows, gaps)
    assert not gaps
    admitted, main, peer = (row["reader"] for row in rows)
    address = chat_chain.format_address(chat_chain.row_address(saved.row))
    assert admitted == {"tool": "memory_read", "arguments": {
        "room_id": str(room), "rows": True, "from": address, "to": address}}
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="reader", current_chat_id=1)
    handlers = {entry.name: entry.handler for entry in chronicle_tools()}

    def read(reader, **filters):
        return handlers[reader["tool"]](ctx, **{**reader["arguments"], **filters})

    expected = f"{address}] Before admission"
    result = read(admitted)
    assert result.endswith(expected) and len(result.splitlines()) == 3
    assert read(admitted, task_id="native", period={"from": stamp, "to": stamp}).endswith(expected)
    assert read(main).endswith("] Main only")
    for reader, chat in ((admitted, 1), (main, room), (peer, room), (peer, -7)):
        result = read(reader, room_id=str(chat))
        assert "did not return that row" in result and len(result.splitlines()) == 2
    for filters in ({"task_id": "another"}, {"period": {"from": "2026-10-01T00:02:00Z"}}):
        result = read(admitted, **filters)
        assert "complete: no further rows" in result and len(result.splitlines()) == 2


def _rooms(root, *extra):
    path = root / "state/projects.json"
    path.parent.mkdir(exist_ok=True)
    records = [dict(id=pid, chat_id=chat) for pid, chat in (("alpha", 71), ("beta", 82), *extra)]
    path.write_text(json.dumps({"projects": records}), encoding="utf-8")


def _read(root, row, chat):
    ctx = ToolContext(repo_dir=root, drive_root=root, task_id="reader", current_chat_id=1)
    read = next(entry.handler for entry in chronicle_tools() if entry.name == "memory_read")
    address = chat_chain.format_address(chat_chain.row_address(row))
    return read(ctx, room_id=str(chat), rows=True, **{"from": address, "to": address})


@pytest.mark.parametrize("reply, gap", [
    ({"address": "bad"}, "rooms_unreadable_reply"),
    ({"work_task_id": "broken"}, "rooms_unreadable_bindings"),
])
def test_only_an_undecided_project_needs_the_extra_reply(tmp_path, reply, gap):
    _rooms(tmp_path)
    bindings = {"own": dict(project_id="beta", project_chat_id=82), "broken": None}
    save_bindings(tmp_path, {"bindings": bindings})
    row = ds.append(tmp_path, "chat", {"ts": "now", "direction": "in", "chat_id": 1, "text": "My reply",
                                        "task_id": "own", "reply_to": reply}).row
    own, main, other = (_read(tmp_path, row, chat) for chat in (82, 1, 71))
    assert row["text"] in own and "incomplete:" not in own
    assert "did not return that row" in main and "incomplete:" not in main
    assert "did not return that row" in other and chat_chain.ROOM_RULE_GAPS[gap] in other

    bindings["opening"] = dict(project_id="alpha", project_chat_id=71, source_ref=owner_row_source(row)[0])
    save_bindings(tmp_path, {"bindings": bindings})
    opened = _read(tmp_path, row, 71)
    assert row["text"] in opened and "incomplete:" not in opened
    later = ds.append(tmp_path, "chat", {**row, "ts": "later"}, appearances=None).row
    pending = _read(tmp_path, later, 82)
    assert row["text"] in pending and pending.count("incomplete:") == 1
    assert room_appearances.GAP_DETAILS[room_appearances.APPEARANCES_DERIVING] in pending


@pytest.mark.parametrize("state", ["failed", "owed"])
def test_an_unpublished_binding_import_cannot_confirm_an_opening(tmp_path, state):
    _rooms(tmp_path)
    row = ds.append(tmp_path, "chat", dict(ts="now", direction="in", chat_id=1, text="Opening")).row
    opening = dict(project_id="alpha", project_chat_id=71, source_ref=owner_row_source(row)[0])
    save_bindings(tmp_path, {"bindings": {"first": opening}})
    assert row["text"] in _read(tmp_path, row, 71)
    with store.open_store(tmp_path, write=True) as txn:
        txn.set_meta(store_bindings.IMPORT, {"state": state})
    result = _read(tmp_path, row, 71)
    assert "did not return that row" in result and row["text"] not in result
    assert chat_chain.ROOM_RULE_GAPS["rooms_unreadable_bindings"] in result
    main = _read(tmp_path, row, 1)
    assert row["text"] in main and "incomplete:" not in main
    moved = ds.append(tmp_path, "chat", {**row, "task_id": "first", "ts": "later"}).row
    main = _read(tmp_path, moved, 1)
    assert "did not return that row" in main and chat_chain.ROOM_RULE_GAPS["rooms_unreadable_bindings"] in main


def test_an_unimported_legacy_move_prevents_an_inference_of_main(tmp_path):
    _rooms(tmp_path)
    write_task_result(tmp_path, "work", "running", chat_id=1)
    row = ds.append(tmp_path, "chat", dict(ts="now", direction="out", chat_id=1, text="Pending", task_id="work")).row
    assert row["text"] in _read(tmp_path, row, 1)
    store_bindings.legacy_path(tmp_path).write_text(json.dumps({"bindings": {
        "work": dict(project_id="alpha", project_chat_id=71)}}), encoding="utf-8")
    result = _read(tmp_path, row, 1)
    assert "did not return that row" in result and chat_chain.ROOM_RULE_GAPS["rooms_unreadable_bindings"] in result
    with store_bindings.one_read():
        assert _read(tmp_path, row, 1) == result


def test_a_string_opening_of_a_rival_does_not_move_the_work(tmp_path):
    _rooms(tmp_path, ("rival", 71))
    save_bindings(tmp_path, {"bindings": {"legacy": dict(project_id="alpha", project_chat_id="71")}})
    row = ds.append(tmp_path, "chat", dict(ts="now", direction="out", chat_id=82, text="In beta", task_id="legacy")).row
    assert "In beta" in _read(tmp_path, row, 82)
    with pytest.raises(store.StoreError, match="Ambiguous Project reservation"):
        _read(tmp_path, row, 71)


def test_a_foreign_admission_does_not_need_the_targets_opening(tmp_path):
    _rooms(tmp_path)
    write_task_result(tmp_path, "writer", "running", chat_id=71)
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("UPDATE task_bodies SET body='{' WHERE task_id='writer'")
    row = ds.append(tmp_path, "chat", dict(ts="now", direction="in", chat_id=1, text="Replying",
                                         reply_to={"work_task_id": "writer", "chat_id": 71})).row
    assert chat_chain.ROOM_RULE_GAPS["rooms_unreadable_reply"] in _read(tmp_path, row, 71)
    refused = _read(tmp_path, row, 82)
    assert "did not return that row" in refused and "incomplete:" not in refused


def test_a_store_failure_is_not_an_import_receipt(tmp_path):
    _rooms(tmp_path)
    row = ds.append(tmp_path, "chat", dict(ts="now", direction="in", chat_id=1, text="Opening")).row
    with patch.object(store_bindings, "select_in", side_effect=store.StoreMigrating("other store")):
        with pytest.raises(store.StoreMigrating, match="other store"):
            _read(tmp_path, row, 71)


def test_source_matches_follow_current_ids_in_one_registry_read(tmp_path):
    _rooms(tmp_path)
    row = ds.append(tmp_path, "chat", dict(ts="now", direction="in", chat_id=1, text="Opening")).row
    opening = dict(project_id="alpha", project_chat_id="82", source_ref=owner_row_source(row)[0])
    save_bindings(tmp_path, {"bindings": {"first": opening}})
    with patch.object(project_admission, "read_document", wraps=project_admission.read_document) as read:
        old = _read(tmp_path, row, 82)
    read.assert_called_once()
    assert "did not return that row" in old and "incomplete:" not in old
    assert row["text"] in _read(tmp_path, row, 71)

    _rooms(tmp_path, ("rival", 71))
    uncertain = _read(tmp_path, row, 82)
    assert "did not return that row" in uncertain
    assert chat_chain.ROOM_RULE_GAPS["rooms_unreadable_bindings"] in uncertain
    foreign = ds.append(tmp_path, "chat", dict(ts="then", direction="out", chat_id=71, text="Elsewhere")).row
    refused = _read(tmp_path, foreign, 82)
    assert "did not return that row" in refused and "incomplete:" not in refused


@pytest.mark.parametrize("rival", [("rival", 71), ("alpha", 93)])
@pytest.mark.parametrize("moved", [False, True])
def test_competing_claims_elsewhere_do_not_affect_a_known_project(tmp_path, rival, moved):
    _rooms(tmp_path, rival)
    if moved:
        save_bindings(tmp_path, {"bindings": {"other": dict(project_id="alpha", project_chat_id=71)}})
    else:
        write_task_result(tmp_path, "other", "running", chat_id=71)
    row = ds.append(tmp_path, "chat", dict(ts="now", direction="out", chat_id=1, text="Elsewhere", task_id="other")).row
    refused = _read(tmp_path, row, 82)
    assert "did not return that row" in refused and "incomplete:" not in refused
    assert chat_chain.ROOM_RULE_GAPS["rooms_unreadable_bindings"] in _read(tmp_path, row, 1)
