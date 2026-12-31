"""The routing hints keep display semantics without asking for the entire Project list."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ouroboros import dialogue_store as ds
from ouroboros import project_admission as admission
from ouroboros import project_routing_reads as reads
from ouroboros import projects_registry as registry
from ouroboros import server_owner_routing as owner
from ouroboros import server_routing_context as routing
from ouroboros import store
from ouroboros.live_works import name_work_rooms
from ouroboros.task_results import write_task_result


def _write(root, rows):
    path = registry._registry_path(root)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"projects": rows}), encoding="utf-8")


def _no_census(*args, **kwargs):
    pytest.fail("a display lookup requested a full list")


def test_window_keeps_effective_activity_ties_and_the_exact_count(tmp_path, monkeypatch):
    rows = [dict(id=f"p-{i:02}", chat_id=2000 + i, last_active_at="2025") for i in range(50)]
    rows[0]["pinned"] = True
    rows += [None, {"id": "bad", "chat_id": True}, {"id": "gone", "lifecycle": "deleting"},
             {"id": "closed", "chat_id": 3001, "closed": {}, "last_active_at": "2026", "working_dir": False},
             {"id": "same", "name": "older", "chat_id": 3002, "updated_at": "2020"},
             {"id": "same", "name": "first", "chat_id": 3002, "created_at": "2021"},
             {"id": "same", "name": "second", "chat_id": 3002, "created_at": "2021"},
             {"id": "tie", "chat_id": 3003}, {"id": "legacy", "last_active_at": "2028"}]
    _write(tmp_path, rows)
    with ds.transaction(tmp_path, write=True) as conn:
        for chat, at in ((3001, "2022"), (3002, "2027"), (3003, "2025"), (1, "2099"), (2050, "2023")):
            ds.touch_room(conn, chat, None, at, 2)
    expected = [{key: row[key] for key in ("id", "chat_id", "lifecycle", "name", "working_dir") if key in row}
                for row in registry.list_projects(tmp_path)]
    monkeypatch.setattr(ds, "rooms", _no_census)
    monkeypatch.setattr(registry, "list_reserved_projects", _no_census)
    captures = []
    capture = reads.capture

    def measured(*args):
        captures.append(capture(*args))
        return captures[-1]

    monkeypatch.setattr(reads, "capture", measured)
    with patch.object(admission, "display_row", wraps=admission.display_row) as projected:
        actual, total, gap = reads.routing_window(tmp_path)
    clocks, = captures
    assert {chat for chat, *_ in clocks.tuples()} == {3002, 3003}
    assert projected.call_count == len(actual) == 40 and total == len(expected) == 56 and not gap
    assert actual == expected[:40]
    assert [row["name"] for row in actual[1:4]] == ["first", "second", "older"]
    assert [row["id"] for row in actual[4:7]] == ["closed", "tie", "p-49"]
    assert reads.routing_window(tmp_path, limit=3) == (expected[:3], total, False)


@pytest.mark.parametrize("limit", [1, 2], ids=["between", "in"])
def test_legacy_registry_time_and_chat_do_not_hide_dialogue_activity(tmp_path, limit):
    _write(tmp_path, [{"id": "a", "chat_id": 2**63, "last_active_at": "20\udcff"},
                      {"id": "b", "chat_id": 8, "last_active_at": "19"}])
    with ds.transaction(tmp_path, write=True) as conn:
        ds.touch_room(conn, 8, None, "21", 2)
    rows, total, gap = reads.routing_window(tmp_path, limit=limit)
    assert total == 2 and not gap
    assert [row["id"] for row in rows] == ["b", "a"][:limit]


@pytest.mark.parametrize("failure", [store.StoreBusy, store.StoreMigrating])
def test_only_foreground_can_fall_back_to_the_same_registry_read(tmp_path, monkeypatch, failure):
    _write(tmp_path, [{"id": "a", "last_active_at": "2026"}, {"id": "z", "updated_at": "2027"}])
    waits = []

    def unavailable(*args, **kwargs):
        waits.append(store.bounded_wait(10))
        raise failure("dialogue unavailable")

    monkeypatch.setattr(ds, "transaction", unavailable)
    monkeypatch.setattr(routing, "_recent_root_results", lambda ctx: ([], {}))
    with patch.object(admission, "read_document", wraps=admission.read_document) as parse:
        manifest = routing._main_routing_manifest(SimpleNamespace(DRIVE_ROOT=tmp_path), routing.RootSnapshot(),
                                                   foreground=True)
    parse.assert_called_once()
    assert waits and not any(waits)
    assert [p["project_id"] for p in manifest["projects"]] == ["a", "z"]
    assert "Project dialogue activity unavailable at foreground intake; using registry order" in (
        manifest["omissions"]["dialogue_gaps"])
    with pytest.raises(failure):
        reads.routing_window(tmp_path)
    with patch.object(ds, "transaction", side_effect=store.StoreLost("lost")), pytest.raises(store.StoreLost):
        reads.routing_window(tmp_path, foreground=True)


def test_names_and_chat_lookup_have_different_winners_and_keep_gaps(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "list_reserved_projects", _no_census)
    monkeypatch.setattr(ds, "transaction", _no_census)
    _write(tmp_path, [None, {"id": "x", "chat_id": 7, "name": "Old", "updated_at": "2023"},
                      {"id": "x", "chat_id": 8, "lifecycle": "tombstoned", "updated_at": "2024"},
                      {"id": "y", "chat_id": 7, "closed": {}}, {"id": "z", "chat_id": 7, "lifecycle": None}])
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path)
    assert routing._project_id_for_registered_chat(ctx, "7") == "y"
    assert routing._project_id_for_registered_chat(ctx, 8) == ""
    rows = [{"task_id": tid} for tid in ("placed", "missing")]
    name_work_rooms(tmp_path, rows, {"placed": {"project_id": "x"}, "missing": {"project_id": "other"}}, {})
    assert rows[0]["project_name"] == rows[1]["project_name"] == "" and "unavailable" not in rows[0]
    assert rows[1]["unavailable"] == {"project": "LookupError"}
    _write(tmp_path, [None, {"id": "x", "chat_id": True}])
    with pytest.raises(ValueError):
        reads.display_reservations(tmp_path, ["x"], require_readable=True)
    registry._registry_path(tmp_path).unlink()
    registry._registry_witness_path(tmp_path).touch()
    with pytest.raises(FileNotFoundError):
        reads.display_reservations(tmp_path, ["x"], require_readable=True)


def test_owner_gate_shares_one_main_window_even_on_failure_and_skips_it_in_a_project(tmp_path, monkeypatch):
    turns = []
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, handle_chat_direct=lambda *a, **kw: turns.append(kw["task_metadata"]))
    monkeypatch.setattr(owner, "addressable_roots", lambda ctx: routing.RootSnapshot())
    monkeypatch.setattr(owner, "_root_results_exist", _no_census)
    monkeypatch.setattr(registry, "list_projects", _no_census)
    monkeypatch.setattr(routing, "_latest_project_task_result", lambda *_: None)
    monkeypatch.setattr(routing, "_recent_routing_dialogue", lambda *_: None)  # independent history read

    def turn(chat):
        owner._route_owner_message(object(), ctx, {"chat_id": chat, "text": "Hello", "client_message_id": "m"})
        return turns.pop()

    def main_turn(failure=None):
        with patch.object(reads, "routing_window", wraps=reads.routing_window, side_effect=failure) as window:
            metadata = turn(1)
            window.assert_called_once_with(tmp_path, foreground=True)
            return metadata

    def results_with_project_gap(failure=None):
        manifest = main_turn(failure)["main_routing_manifest"]
        assert manifest["error"] == "routing_manifest_unavailable"
        assert manifest["omissions"]["projects"] is None
        assert not manifest["omissions"].get("final_results_error")
        assert manifest["root_tasks"] == []
        return manifest["final_results"]

    with patch.object(owner, "_root_results_exist", return_value=False):
        assert "main_routing_manifest" not in main_turn()
    _write(tmp_path, [{"id": "here", "chat_id": 3001}])
    with patch.object(reads, "routing_window", wraps=reads.routing_window) as window:
        assert "project_routing_manifest" in turn(3001)
        window.assert_not_called()
    assert main_turn()["main_routing_manifest"]["projects"][0]["project_id"] == "here"

    # The gap alone must keep the manifest, even before there is any work.
    gone = {"id": "gone", "chat_id": 6, "lifecycle": "tombstoned"}
    for damage in ([None, {"id": "bad", "chat_id": True}], [gone, None],
                   [{"id": "bad", "chat_id": 7, "lifecycle": "unknown"}]):
        _write(tmp_path, damage)
        assert results_with_project_gap() == []
    _write(tmp_path, [gone, {"id": "leaving", "chat_id": 7, "lifecycle": "deleting"}])
    assert reads.routing_window(tmp_path) == ([], 0, False)
    registry._registry_path(tmp_path).unlink()
    registry._registry_witness_path(tmp_path).touch()
    assert results_with_project_gap() == []

    _write(tmp_path, [{"id": "here", "chat_id": 3001}])
    write_task_result(tmp_path, "done", "completed", root_task_id="done", chat_id=1)
    result, = results_with_project_gap(ValueError("unreadable"))
    assert (result["task_id"], result["status"]) == ("done", "completed")
