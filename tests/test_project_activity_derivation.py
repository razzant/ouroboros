"""Room activity and unread are dialogue facts; no second archive scan or registry rewrite."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from ouroboros import dialogue_import as di, dialogue_store as ds, maintenance
from ouroboros import projects_registry as pr, store, store_bindings
from tests._bindings import break_bindings, save_bindings
from tests._dialogue import import_all, seed


def _summary(root, project):
    return pr.projects_summary(root, chat_id=project["chat_id"])[0]


@pytest.mark.parametrize("stream", ["chat", "progress"])
def test_imported_activity_uses_room_facts_and_never_rewrites_the_registry(tmp_path, stream):
    active = pr.create_project(tmp_path, "legacy", origin="reconcile")
    quiet = pr.create_project(tmp_path, "quiet", origin="reconcile")
    seed(tmp_path, archives={f"{stream}_20260101T000000.jsonl": [{"chat_id": active["chat_id"], "text": "old words"}]})
    before = (tmp_path / "state/projects.json").read_bytes()
    with pytest.raises(ds.StoreMigrating, match="still importing"):
        _summary(tmp_path, active)
    import_all(tmp_path)
    assert _summary(tmp_path, active)["has_thread_activity"] is True
    assert _summary(tmp_path, quiet)["has_thread_activity"] is False
    assert (tmp_path / "state/projects.json").read_bytes() == before
    assert "activity_backfill" not in maintenance.JOBS


def test_new_progress_is_activity_but_not_unread_and_read_marker_is_not_activity(tmp_path):
    active = pr.create_project(tmp_path, "telemetry", origin="reconcile")
    quiet = pr.create_project(tmp_path, "quiet", origin="reconcile")
    ds.mark_room_read(tmp_path, quiet["chat_id"], 0)
    assert not _summary(tmp_path, quiet)["has_thread_activity"]
    ds.append(tmp_path, "progress", {"chat_id": active["chat_id"], "text": "working"})
    assert _summary(tmp_path, active)["has_thread_activity"]
    assert _summary(tmp_path, active)["visible_revision"] == 0


def test_owner_created_and_bound_rooms_stay_visible_without_dialogue(tmp_path):
    fresh = pr.create_project(tmp_path, "fresh", origin="owner_ui")
    bound = pr.create_project(tmp_path, "bound", origin="reconcile")
    assert _summary(tmp_path, fresh)["has_thread_activity"]
    assert not _summary(tmp_path, bound)["has_thread_activity"]
    pr.bind_task_to_project(tmp_path, "task", "bound", bound["chat_id"], origin={"absent": "system"})
    assert _summary(tmp_path, bound)["has_thread_activity"]


def test_addressed_activity_and_misses_leave_foreign_binding_facts_unread(tmp_path):
    rooms = {pid: pr.create_project(tmp_path, pid, origin="owner_ui" if pid == "owner" else "reconcile")
             for pid in ("owner", "seen", "revision", "time", "seq", "quiet")}
    pr.update_project(tmp_path, "seen", thread_activity_seen=True)
    with ds.transaction(tmp_path, write=True) as conn:
        ds.touch_room(conn, rooms["revision"]["chat_id"], None, "", 1)
        ds.touch_room(conn, rooms["time"]["chat_id"], None, "2026-01-01T00:00:00Z", 0)
        ds.touch_room(conn, rooms["seq"]["chat_id"], 0, "", 0)
    save_bindings(tmp_path, {"bindings": {"other": {"project_id": "foreign"}}})
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("UPDATE task_bindings SET facts='{' WHERE task_id='other'")
    with patch.object(store_bindings, "display", wraps=store_bindings.display) as display, \
            patch.object(store_bindings, "project_activity", wraps=store_bindings.project_activity) as lookup:
        for pid in ("owner", "seen", "revision", "time", "seq"):
            assert _summary(tmp_path, rooms[pid])["has_thread_activity"]
            assert pr.projects_summary(tmp_path, project_id=pid, by_message=True)[0]["has_thread_activity"]
        assert pr.projects_summary(tmp_path, chat_id=0) == pr.projects_summary(tmp_path, project_id="absent") == []
        assert pr.projects_summary(tmp_path, project_id="quiet", closed=True) == []
        lookup.assert_not_called()
        assert "has_thread_activity" not in _summary(tmp_path, rooms["quiet"])  # damaged facts could name any room
        lookup.assert_called_once_with(tmp_path, {"quiet"})
        display.assert_not_called()
        listed = {row["id"]: row for row in pr.projects_summary(tmp_path)}
        assert set(listed) == set(rooms) and "has_thread_activity" not in listed["quiet"]
        assert all(listed[pid]["has_thread_activity"] for pid in rooms if pid != "quiet")
        assert lookup.call_count == 2 and lookup.call_args.args[1] == {"quiet"}
        display.assert_not_called()


@pytest.mark.parametrize("importing", [False, True])
def test_a_busy_lookup_omits_the_activity_only_a_binding_could_prove(tmp_path, importing):
    active = pr.create_project(tmp_path, "active", origin="owner_ui")
    bound = pr.create_project(tmp_path, "bound")
    moved = pr.create_project(tmp_path, "moved")
    quiet = pr.create_project(tmp_path, "quiet")
    if importing:
        seed(tmp_path, archives={"chat_20260101T000000.jsonl": [{"chat_id": 1, "text": "old"}]})
    ds.mark_room_read(tmp_path, bound["chat_id"], 0)
    save_bindings(tmp_path, {"bindings": {
        "old": {"project_id": "bound", "project_chat_id": str(bound["chat_id"])},
        "moved": {"project_id": "moved", "project_chat_id": quiet["chat_id"]},
    }})
    assert _summary(tmp_path, active)["has_thread_activity"]
    assert pr.projects_summary(tmp_path, project_id="absent") == []
    assert store_bindings.last_known(tmp_path) == {}

    def busy(*_args, **_kwargs):
        assert store.bounded_wait(store.STORE_WAIT_SEC) == 0, "a display never waits"
        raise store.StoreBusy("database is locked", reason="contention")

    with store_bindings.one_read():
        with patch.object(store, "open_store", side_effect=busy):
            assert "has_thread_activity" not in _summary(tmp_path, bound)  # nor does an unfinished import raise here
        # Contention did not settle this read. A binding names the Project even with an old chat spelling.
        with patch.object(ds, "transaction", wraps=ds.transaction) as reads, \
                patch.object(ds, "probe_rows", side_effect=AssertionError("activity needs no stored body")):
            assert _summary(tmp_path, bound)["has_thread_activity"]
            reads.assert_called_once()  # only the room facts, the binding already proves activity
        with patch.object(store, "open_store", side_effect=AssertionError("one current read")):
            assert pr.projects_summary(tmp_path, project_id="bound")[0]["has_thread_activity"]
    with patch.object(store, "open_store", side_effect=busy) as attempt:
        assert "has_thread_activity" not in _summary(tmp_path, moved)  # the map read above is not current evidence
        assert _summary(tmp_path, active)["has_thread_activity"]
        attempt.assert_called_once()
    assert _summary(tmp_path, moved)["has_thread_activity"]  # bound by its Project id, whatever chat its row names
    if not importing:
        assert _summary(tmp_path, quiet)["has_thread_activity"] is False  # another Project names this chat


def test_unreadable_bindings_withhold_one_field_and_a_lock_reads_no_store(tmp_path):
    room, bound = (pr.create_project(tmp_path, pid, origin="reconcile") for pid in ("room", "bound"))
    save_bindings(tmp_path, {"bindings": {"task": {"project_id": "bound"}}})
    whole = [_summary(tmp_path, project) for project in (room, bound)]
    assert [row["has_thread_activity"] for row in whole] == [False, True]

    def under_lock(project):
        with store_bindings.read_before(tmp_path), \
                patch.object(store, "open_store", side_effect=AssertionError("the lock spans memory only")):
            return _summary(tmp_path, project)

    assert [under_lock(row) for row in whole] == whole
    break_bindings(tmp_path)
    for read in (lambda project: _summary(tmp_path, project), under_lock):
        assert [read(row) for row in whole] == [
            {key: value for key, value in row.items() if key != "has_thread_activity"} for row in whole]
    with patch.object(store_bindings, "project_activity", wraps=store_bindings.project_activity) as lookup:
        listed = pr.projects_summary(tmp_path)
        assert len(listed) == 2 and all("has_thread_activity" not in row for row in listed)
        lookup.assert_called_once()
    ds.append(tmp_path, "progress", {"chat_id": room["chat_id"], "text": "working"})  # untimed: only a probe sees it
    assert _summary(tmp_path, room)["has_thread_activity"] is True
    ds.mark_room_read(tmp_path, bound["chat_id"], 0)
    with patch.object(ds, "transaction", wraps=ds.transaction) as reads, \
            patch.object(ds, "_unimported", side_effect=AssertionError("history cannot repair missing bindings")):
        listed = {row["id"]: row for row in pr.projects_summary(tmp_path)}
    assert reads.call_count == 2  # one room snapshot and one progress probe for both rooms
    assert listed["room"]["has_thread_activity"] is True
    assert "has_thread_activity" not in listed["bound"]


def test_a_bad_legacy_binding_cannot_hide_a_confirmed_room_or_prove_another_inactive(tmp_path):
    bound, quiet = (pr.create_project(tmp_path, pid, origin="reconcile") for pid in ("bound", "quiet"))
    save_bindings(tmp_path, {"bindings": {"bad": "not a row", "good": {"project_id": "bound"}}})
    assert _summary(tmp_path, bound)["has_thread_activity"] is True
    assert "has_thread_activity" not in _summary(tmp_path, quiet)
    listed = {row["id"]: row for row in pr.projects_summary(tmp_path)}
    assert listed["bound"]["has_thread_activity"] is True and "has_thread_activity" not in listed["quiet"]


def test_revision_and_order_follow_sql_commits_without_touching_registry(tmp_path):
    older = pr.create_project(tmp_path, "older", origin="reconcile")
    newer = pr.create_project(tmp_path, "newer", origin="reconcile")
    pr.update_project(tmp_path, "older", last_active_at="2000-01-01T00:00:00Z")
    pr.update_project(tmp_path, "newer", last_active_at="2000-01-02T00:00:00Z")
    before = (tmp_path / "state/projects.json").read_bytes()
    ds.append(tmp_path, "chat", {"chat_id": older["chat_id"], "direction": "out", "text": "new answer",
                                 "ts": "2026-10-17T00:00:00Z"}, feed=True)
    assert pr.projects_summary(tmp_path)[0]["id"] == "older"
    assert _summary(tmp_path, older)["visible_revision"] == 1
    assert pr.get_project(tmp_path, "older")["visible_revision"] == 1
    assert _summary(tmp_path, newer)["visible_revision"] == 0
    assert (tmp_path / "state/projects.json").read_bytes() == before


@pytest.mark.parametrize("damage", ["invalid", "mismatch"])
def test_unknown_history_never_proves_room_inactive(tmp_path, damage):
    project = pr.create_project(tmp_path, "unknown", origin="reconcile")
    name = "chat_20260101T000000.jsonl"
    seed(tmp_path, archives={name: ["{broken\n"]})
    ds.ensure(tmp_path)
    if damage == "mismatch":
        (tmp_path / "archive" / name).write_text("changed after cutover\n", encoding="utf-8")
    di.run_dialogue_import(tmp_path)
    with pytest.raises(ds.StoreError, match="gaps|could not be imported"):
        _summary(tmp_path, project)
    assert "has_thread_activity" not in pr.projects_summary(tmp_path)[0]
    # Positive current evidence remains readable even when older coverage is unknown.
    ds.append(tmp_path, "chat", {"chat_id": project["chat_id"], "direction": "in", "text": "known words"})
    assert _summary(tmp_path, project)["has_thread_activity"]


@pytest.mark.parametrize("stream", ["chat", "progress"])
@pytest.mark.parametrize("addressed,pending_rest", [(False, False), (True, False), (False, True), (True, True)])
def test_archive_import_during_binding_lookup_never_certifies_active_room_inactive(
    tmp_path, stream, addressed, pending_rest,
):
    active = pr.create_project(tmp_path, "active", origin="owner_ui")
    imported = pr.create_project(tmp_path, "imported", origin="reconcile")
    quiet = pr.create_project(tmp_path, "quiet", origin="reconcile")
    segment = f"{stream}_20260102T000000.jsonl"
    archives = {segment: [{"chat_id": imported["chat_id"], "text": "archived first words"}]}
    if pending_rest:
        archives[f"{stream}_20260101T000000.jsonl"] = [{"chat_id": 1, "text": "still pending"}]
    seed(tmp_path, archives=archives)
    ds.ensure(tmp_path)
    real_display = store_bindings.display_activity

    def import_during_lookup(root, project_ids):
        assert di.import_segment(root, stream, segment)["status"] == "done"
        return real_display(root, project_ids)

    with patch.object(store_bindings, "display_activity", side_effect=import_during_lookup) as lookup:
        if addressed:
            row = _summary(tmp_path, imported)
        else:
            listed = {row["id"]: row for row in pr.projects_summary(tmp_path)}
    if addressed:
        lookup.assert_called_once_with(tmp_path, {"imported"})
        assert row["has_thread_activity"] is True
        if pending_rest:
            with pytest.raises(ds.StoreMigrating, match="still importing"):
                _summary(tmp_path, quiet)
        else:
            assert _summary(tmp_path, quiet)["has_thread_activity"] is False
    else:
        lookup.assert_called_once_with(tmp_path, {"imported", "quiet"})
        assert listed[active["id"]]["has_thread_activity"] is True
        assert listed[imported["id"]]["has_thread_activity"] is True
        if pending_rest:
            assert "has_thread_activity" not in listed["quiet"]
        else:
            assert listed["quiet"]["has_thread_activity"] is False
