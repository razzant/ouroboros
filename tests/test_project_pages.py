"""The Project page as a web or terminal client receives it."""
from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from ouroboros import cli_rooms, dialogue_history_evidence, dialogue_store as ds, project_admission, project_pages
from ouroboros import projects_registry as registry, room_messages, store, store_bindings, store_capture
from ouroboros.gateway.router import collect_routes
from tests._bindings import break_bindings, save_bindings
from tests._client_contract import BY_TOKEN, DOCUMENT, assert_bound, declared
from tests._dialogue import import_all, seed

PATH = "/api/projects/page"
TOKEN = "POST " + PATH
CLOSED = {"at": "earlier", "by": "owner", "note": "Finished"}


@pytest.fixture
def client(tmp_path):
    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    with TestClient(app) as active:
        yield active


def _write(root, *rows):
    path = root / "state/projects.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"projects": rows}), encoding="utf-8")
    return path


def _room(n, **fields):
    return {"id": f"p-{n:03}", "chat_id": 1000 + n, "name": f"Garden {n}", "origin": "owner_ui",
            "created_at": "2026-01-01", "last_active_at": "2026-01-02", **fields}


def _page(client, status=200, **body):
    response = client.post(PATH, json={"mode": "browse", **body})
    assert response.status_code == status, response.text
    assert assert_bound(TOKEN, response) == ("ProjectPageResponse" if status == 200 else "ErrorResponse")
    result = response.json()
    if status == 409:
        assert result["error_code"] == "project_catalog_changed"
    for row in result.get("projects", []):
        assert set(row) <= declared("ProjectSummary")
    return result


def _ids(page):
    return [p["chat_id"] - 1000 for p in page["projects"]]


def test_pins_and_keep_do_not_spend_the_page_or_move_the_boundary(client, tmp_path):
    client.app.state.served_ui = SimpleNamespace(serving_profile_scope=lambda: "profile")
    path = _write(tmp_path, _room(1), _room(2, pinned=True), _room(3, closed=CLOSED),
                  _room(4, lifecycle="deleting"), _room(5, pinned=True), _room(6, pinned=1),
                  _room(7, lifecycle="tombstoned", pinned=True))
    before = path.read_bytes()
    first = _page(client, limit=2, after=None, keep=[1001, 1006, 1005, 1001, 1007, 9999])
    assert first["complete"] and first["profile_scope"] == "profile" and first["catalog_revision"]
    assert _ids(first) == [5, 2, 6, 4, 1]
    assert first["total"] == 6 and first["remaining"] == 2 and first["next_key"]
    assert first["projects"][2]["pinned"] is False
    assert first["projects"][3]["lifecycle"] == "deleting"
    second = _page(client, after=first["next_key"], limit=1, keep=[1006, 1002, 1003])
    assert _ids(second) == [3, 6, 2] and second["projects"][0]["closed"] == CLOSED
    assert second["remaining"] == 1 and second["total"] == 6
    last = _page(client, after=second["next_key"])
    assert _ids(last) == [1] and last["remaining"] == 0 and last["next_key"] is None
    assert last["catalog_revision"] == second["catalog_revision"] == first["catalog_revision"]
    assert path.read_bytes() == before
    cli = _page(client, mode="cli", limit=2, keep=[1004, 1003, 1007])
    assert _ids(cli) == [6, 5] and cli["total"] == 4 and cli["remaining"] == 2
    assert _ids(_page(client, mode="cli", after=cli["next_key"])) == [2, 1]


def test_browse_uses_the_same_main_route_for_ordinary_and_kept_rooms(tmp_path):
    from unittest.mock import call

    from ouroboros import room_choices, route_choice

    _write(tmp_path, _room(1), _room(2), _room(3))
    main = ("local-model", True)
    with patch.object(route_choice, "following_route", wraps=route_choice.following_route) as follow:
        page = project_pages.project_page(tmp_path, mode="browse", limit=1, keep=[1001], main_route=main)
    assert call("main") not in follow.call_args_list
    assert _ids(page) == [3, 1]
    expected = room_choices.processing_target({"kind": "main"}, main).token
    assert expected and all(row["processing_target"] == expected for row in page["projects"])
    assert all("processing_main_route" not in row for row in page["projects"])


def test_find_uses_the_display_name_and_cli_uses_whole_casefolded_substrings(client, tmp_path):
    _write(tmp_path, _room(1, name="Café\u20dd\u2003Ａlpha", pinned=True), _room(2, name="alpha CAFe\u0301"),
           _room(3, name="other", pinned=True), _room(4, name="Straße"), _room(5, name=""))
    match = _page(client, mode="find", query="  pHa\ufeffcaFÉ ", limit=1, keep=[1003, 1001])
    assert _ids(match) == [1, 2, 3] and match["total"] == 2 and match["next_key"] is None
    assert _ids(_page(client, mode="find", query="p-00")) == [5]
    assert _ids(_page(client, mode="find", query="alpha\u0085cafe")) == []
    assert _ids(_page(client, mode="find", query="STRASSE")) == []
    assert _ids(_page(client, mode="cli", query="STRASSE")) == [4]
    assert _ids(_page(client, mode="cli", query="P-003")) == [3]
    assert _ids(_page(client, mode="cli", query="pha caf")) == [2]
    assert _ids(_page(client, mode="cli", query="caf pha")) == []


@pytest.mark.parametrize("unusable", [{"chat_id": 1}, {"working_dir": "/bad\x00path"}], ids=["main", "nul"])
def test_cli_skips_unusable_open_rooms_before_paging_and_keep(client, tmp_path, unusable):
    newest = _room(3, pinned=True, **unusable)
    _write(tmp_path, _room(1), _room(2), newest)
    first = _page(client, mode="cli", limit=1)
    assert _ids(first) == [2] and first["next_key"]
    last = _page(client, mode="cli", limit=1, after=first["next_key"])
    assert _ids(last) == [1] and last["next_key"] is None
    match = _page(client, mode="cli", query="P-001", keep=[newest["chat_id"]])
    assert _ids(match) == [1] and match["next_key"] is None
    miss = _page(client, mode="cli", query="Garden 3")
    assert not miss["projects"] and miss["next_key"] is None
    for page in (first, last, match, miss):
        assert not page["complete"] and page["total"] is page["remaining"] is None

    listed = client.get("/api/projects?all=1").json()
    assert listed["complete"] and [p["id"] for p in listed["projects"]] == ["p-003", "p-002", "p-001"]
    for mode in ("browse", "find"):
        web = _page(client, mode=mode, query="Garden")
        assert web["complete"] and web["total"] == 3 and web["projects"] == listed["projects"]


def test_cli_search_can_select_a_legacy_chat_beside_main(client, tmp_path):
    client.app.state.served_ui = SimpleNamespace(serving_profile_scope=lambda: "profile")
    _write(tmp_path, _room(3, chat_id=1, name="Straße map"), _room(2),
           _room(1, chat_id=27, name="Straße", working_dir="/work/Old folder ", routing_generation=7))

    def request(method, path, body):
        assert (method, path) == ("POST", PATH)
        return _page(client, **body)

    ask = AsyncMock(side_effect=["STRASSE", "1"])
    notices = []
    selected = asyncio.run(cli_rooms.pick_project(
        SimpleNamespace(request=request), ask, notices.append, profile_scope="profile"))
    assert selected == cli_rooms.Room(27, "p-001", "Straße", "/work/Old folder ", 7)
    assert any("incomplete" in line for line in notices)


def test_cli_closed_and_deleting_rooms_do_not_leave_gaps(client, tmp_path):
    _write(tmp_path, {"id": "legacy"}, _room(2, chat_id=1, closed=CLOSED),
           _room(3, working_dir="/bad\x00path", lifecycle="deleting"))
    page = _page(client, mode="cli", keep=[1, 1003])
    assert page["complete"] and page["total"] == 1 and page["remaining"] == 0
    [row] = page["projects"]
    assert row["id"] == "legacy" and row["working_dir"] == "" and row["routing_generation"] == 0


@pytest.mark.parametrize("duplicate", [{"id": "p-002"}, {"chat_id": 1002}])
def test_search_checks_identity_even_among_excluded_rooms(client, tmp_path, duplicate):
    _write(tmp_path, _room(1), _room(2, closed=CLOSED), _room(3, **duplicate))
    ds.ensure(tmp_path)
    with patch.object(room_messages, "project_snapshot", wraps=room_messages.project_snapshot) as rooms:
        _page(client, 503, mode="cli", query="Garden 1")
        rooms.assert_not_called()


@pytest.mark.parametrize("mode", ["find", "cli"])
@pytest.mark.parametrize("dated", [False, True])
def test_search_clock_covers_all_matches_and_is_independent_of_keep(client, tmp_path, mode, dated):
    _write(tmp_path, _room(1), _room(2), _room(3), _room(4, name="Other"), _room(5, name="Other"))
    with ds.transaction(tmp_path, write=True) as conn:
        if dated:
            ds._set_meta(conn, room_messages.GENERATION_KEY, room_messages.GENERATION)
        room_messages.note(conn, [(1004, "2026-03-01")])
        ds.touch_room(conn, 1004, None, "2026-03-01", 7)
    search = dict(mode=mode, query="garden", limit=1)
    first = _page(client, **search, keep=[1004, 1001, 1004])
    assert _ids(first) == [3, 4, 1] and first["total"] == 3 and first["remaining"] == 2
    assert first["projects"][1]["visible_revision"] == 7
    with ds.transaction(tmp_path, write=True) as conn:
        for chat in (1004, 1005):
            room_messages.note(conn, [(chat, "2026-04-01")])
            ds.touch_room(conn, chat, None, "2026-04-01", 1)
    second = _page(client, **search, after=first["next_key"], keep=[1005])
    assert _ids(second) == [2, 5] and second["projects"][1]["last_active_at"] == "2026-04-01"
    last = _page(client, **search, after=second["next_key"])
    assert _ids(last) == [1] and last["next_key"] is None
    assert first["catalog_revision"] == second["catalog_revision"] == last["catalog_revision"]
    with ds.transaction(tmp_path, write=True) as conn:
        # The first message can predate creation. This room was below the boundary.
        room_messages.note(conn, [(1001, "2025-01-01")])
        ds.touch_room(conn, 1001, None, "2026-05-01", 1)
    _page(client, 409, **search, after=first["next_key"])
    assert _ids(_page(client, mode=mode, query="garden")) == ([3, 2, 1] if dated else [1, 3, 2])


def test_search_returns_every_matching_pin_and_pages_empty_timestamps(client, tmp_path):
    _write(tmp_path, *(_room(i, pinned=i > 2, created_at="") for i in range(1, 55)), _room(55, name="Other"))
    with ds.transaction(tmp_path, write=True) as conn:
        ds._set_meta(conn, room_messages.GENERATION_KEY, room_messages.GENERATION)
        room_messages.note(conn, [(1003, "2026-01-01")])  # date without a rooms row
        ds.touch_room(conn, 1054, None, "", 2)  # revision without a date
    first = _page(client, mode="find", query="garden", limit=1)
    assert _ids(first) == [3, *range(54, 3, -1), 2]
    assert first["projects"][1]["visible_revision"] == 2
    assert first["total"] == 54 and first["remaining"] == 1
    assert _ids(_page(client, mode="find", query="garden", after=first["next_key"])) == [1]


def test_search_folds_like_the_browser_before_splitting_words(client, tmp_path):
    _write(tmp_path, _room(1, name="ΟΣ\u0301"), _room(2, name="οσ"), _room(3, name="Ο\u0301ΣΑ"),
           _room(4, name="a\u0300\ufeffb\u20dd"), _room(5, name="a\u0085b"))
    assert _ids(_page(client, mode="find", query="\ufeffΟΣ\u20dd")) == [1]  # final sigma
    assert _ids(_page(client, mode="find", query="οσ")) == [3, 2]
    assert _ids(_page(client, mode="find", query="a\u0085b")) == [5]
    assert _ids(_page(client, mode="find", query="\u0301\ufeffb\ufeffa")) == [5, 4]
    assert _ids(_page(client, mode="find", query="\u20dd\u0301")) == [5, 4, 3, 2, 1]


def test_legacy_names_use_the_same_label_for_display_and_selection(client, tmp_path):
    missing = _room(1, origin="reconcile")
    del missing["name"]
    _write(tmp_path, missing, _room(2, name=None), _room(3, name=42), _room(4, name=False),
           _room(5, name=["Café"]), _room(6, name="Known"))
    names = {p["id"]: p["name"] for p in _page(client)["projects"]}
    assert names == {f"p-{n:03}": registry.project_thread_name(tmp_path, 1000 + n) for n in range(1, 7)}
    assert _ids(_page(client, mode="find", query="p-00")) == [4, 2, 1]
    assert _ids(_page(client, mode="find", query="42")) == [3]
    assert _ids(_page(client, mode="find", query="cafe")) == [5]
    assert _ids(_page(client, mode="cli", query="42")) == [3]


def test_first_use_is_empty_but_a_lost_registry_proves_no_absence(client, tmp_path):
    path = tmp_path / "state/projects.json"
    with patch.object(ds, "transaction", side_effect=AssertionError("first use needs no dialogue transaction")):
        first = _page(client, keep=[1001])
    assert first["complete"] and first["projects"] == [] and first["next_key"] is None
    assert first["total"] == first["remaining"] == 0
    assert not path.exists() and not ds.path(tmp_path).exists()
    path.parent.mkdir(exist_ok=True)
    path.with_name("project_task_bindings.json").write_text("{}", encoding="utf-8")
    lost = _page(client, keep=[1001])
    assert not lost["complete"] and lost["projects"] == [] and lost["next_key"] is None
    assert lost["total"] is lost["remaining"] is None
    path.with_name("projects.json.committed").touch()
    _page(client, 503)
    assert not path.exists()


@pytest.mark.parametrize("stream", ["chat", "progress"])
def test_reading_before_cutover_leaves_the_legacy_sources_alone(client, tmp_path, stream):
    seed(tmp_path, live={stream: [{"chat_id": 1001, "text": "Old"}]})
    legacy = tmp_path / ds.LIVE_REL[stream]
    before = legacy.read_bytes()
    page = _page(client, keep=[1001])
    assert not page["complete"] and page["total"] is None and not page["projects"]
    assert not (tmp_path / "state/projects.json").exists()
    _write(tmp_path)  # An actual empty registry can answer without a clock.
    empty = _page(client, keep=[1001])
    assert empty["complete"] and empty["total"] == empty["remaining"] == 0
    _write(tmp_path, _room(1))
    _page(client, 503)  # the room needs a clock that is not available yet
    assert not ds.present(tmp_path) and legacy.read_bytes() == before


def test_unprepared_history_needs_a_reusable_registry_to_prove_an_empty_page(client, tmp_path):
    seed(tmp_path, live={"chat": [{"chat_id": 1001, "text": "Old"}]})
    _write(tmp_path)
    with patch.object(registry, "_reply_registry_identity", return_value=17), \
            patch.object(registry, "registry_reusable", return_value=False):
        page = _page(client)
    assert not page["complete"] and page["total"] is page["remaining"] is None


def test_cutover_publishing_during_the_legacy_scan_does_not_certify_an_empty_clock(client, tmp_path):
    _write(tmp_path, _room(1))
    scan = dialogue_history_evidence._pending_dialogue_files

    def crossed(root):
        with ds.transaction(root, write=True) as conn:
            ds.touch_room(conn, 1001, None, "2026-04-01", 7)
        return scan(root)

    with patch.object(dialogue_history_evidence, "_pending_dialogue_files", side_effect=crossed) as inspect:
        _page(client, 503)
        inspect.assert_called_once_with(tmp_path)
    assert _page(client)["projects"][0]["visible_revision"] == 7


def test_a_dangling_store_link_is_not_first_use(client, tmp_path):
    _write(tmp_path, _room(1))
    try:
        ds.path(tmp_path).symlink_to("missing.sqlite")
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Creating a symlink requires a privilege on this Windows host")
        raise
    _page(client, 503)
    assert ds.path(tmp_path).is_symlink()


def test_each_clock_uses_its_own_dates_and_rejects_an_old_boundary(client, tmp_path):
    _write(tmp_path, _room(1), _room(2, created_at="2026-02-01"), _room(3, last_active_at="2026-02-02"))
    first = _page(client, limit=1)
    assert first["basis"] == "activity" and _ids(first) == [3]
    ds.append(tmp_path, "chat", {"ts": "2026-07-01", "chat_id": 1, "direction": "in", "text": "Main"})
    assert _ids(_page(client, after=first["next_key"])) == [2, 1]
    ds.append(tmp_path, "progress", {"ts": "2026-12-01", "chat_id": 1002, "text": "Busy"})
    _page(client, 409, after=first["next_key"])
    current = _page(client, limit=1)
    assert _ids(current) == [2] and "last_message_at" not in current["projects"][0]
    assert room_messages.run(tmp_path, lambda: False)["state"] == "done"
    _page(client, 409, after=current["next_key"])
    dated = _page(client, limit=1)
    assert dated["basis"] == "message" and dated["projects"][0]["last_message_source"] == "created"
    assert dated["projects"][0]["last_message_at"] == "2026-02-01"
    ds.append(tmp_path, "chat", {"ts": "2026-01-15", "chat_id": 1001, "direction": "in", "text": "First"}, feed=True)
    _page(client, 409, after=dated["next_key"])
    messages = _page(client, limit=1)
    ds.append(tmp_path, "progress", {"ts": "2026-12-02", "chat_id": 1003, "text": "Later"})
    ds.append(tmp_path, "chat", {"ts": "2026-12-03", "chat_id": 1, "direction": "in", "text": "Main only"})
    following = _page(client, after=messages["next_key"])
    assert _ids(following) == [1, 3]
    assert following["projects"][0]["last_message_source"] == "message"
    assert following["projects"][0]["visible_revision"] == 1
    assert messages["projects"] + following["projects"] == client.get("/api/projects?all=1").json()["projects"]


def test_concurrent_message_cannot_give_a_room_its_new_revision_in_the_old_order(client, tmp_path, monkeypatch):
    _write(tmp_path, _room(1), _room(2))
    with ds.transaction(tmp_path, write=True) as conn:
        ds._set_meta(conn, room_messages.GENERATION_KEY, room_messages.GENERATION)
        room_messages.note(conn, [(1002, "2026-01-02")])
    transaction, writes = ds.transaction, []

    @contextmanager
    def after_dates(root, *, write, **kwargs):
        # Commit immediately after the read holding the dates releases its lock. With
        # separate transactions the following room read would pick up revision 1.
        statements = []
        with transaction(root, write=write, **kwargs) as conn:
            if not write:
                conn.set_trace_callback(statements.append)
            try:
                yield conn
            finally:
                if not write:
                    conn.set_trace_callback(None)
        if not writes and any("FROM room_messages" in sql or "JOIN room_messages" in sql for sql in statements):
            writes.append(root)
            ds.append(root, "chat", {"ts": "2026-01-03", "chat_id": 1001, "direction": "in", "text": "New"}, feed=True)

    monkeypatch.setattr(ds, "transaction", after_dates)
    page = _page(client, limit=1, keep=[1001])
    assert writes == [tmp_path] and _ids(page) == [2, 1]
    old = page["projects"][1]
    assert old["visible_revision"] == 0 and old["last_message_source"] == "created"
    _page(client, 409, after=page["next_key"])
    current = _page(client)
    assert _ids(current) == [1, 2] and current["projects"][0]["visible_revision"] == 1


def test_first_message_at_creation_changes_the_source_even_without_a_table_before_it(client, tmp_path):
    _write(tmp_path, _room(1), _room(2))
    with ds.transaction(tmp_path, write=True) as conn:
        ds._set_meta(conn, room_messages.GENERATION_KEY, room_messages.GENERATION)
    before = _page(client, limit=1)
    assert before["basis"] == "message" and before["projects"][0]["last_message_source"] == "created"
    ds.append(tmp_path, "chat", {"ts": "2026-01-01", "chat_id": 1002, "direction": "in", "text": "One"}, feed=True)
    _page(client, 409, after=before["next_key"])
    assert _page(client)["projects"][0]["last_message_source"] == "message"


def test_a_corrected_away_date_invalidates_the_key_even_if_the_global_counter_stands(client, tmp_path):
    _write(tmp_path, _room(1), _room(2))
    with ds.transaction(tmp_path, write=True) as conn:
        ds._set_meta(conn, room_messages.GENERATION_KEY, room_messages.GENERATION)
        room_messages.note(conn, [(1001, "2026-03-01"), (99, "2026-04-01")])
        ds.touch_room(conn, 99, None, "2026-04-01", 1)
    times, facts = room_messages.project_snapshot(tmp_path, [1001, 1002])
    assert times == {1001: "2026-03-01"} and facts == {}
    assert room_messages.read(tmp_path, chat_id=1001)[0] == times
    before = _page(client, limit=1)
    assert _ids(before) == [1]
    assert room_messages.reread(tmp_path, 1001, replace=True)  # no real message behind the date
    _page(client, 409, after=before["next_key"])
    assert _ids(_page(client, limit=1)) == [2]


def test_coverage_is_not_exhaustion_and_missing_history_is_not_inactivity(client, tmp_path):
    _write(tmp_path, _room(1, origin="reconcile"), _room(2), {"id": "../invalid"})
    seed(tmp_path, archives={"progress_20260101T000000.jsonl": ["{broken\n"]})
    ds.ensure(tmp_path)
    partial = _page(client, limit=1)
    assert not partial["complete"] and partial["total"] is partial["remaining"] is None
    assert _ids(partial) == [2] and partial["projects"][0]["has_thread_activity"] is True
    last = _page(client, after=partial["next_key"])
    assert _ids(last) == [1] and not last["complete"] and last["next_key"] is None
    assert "has_thread_activity" not in last["projects"][0]
    import_all(tmp_path)
    _page(client, 409, after=partial["next_key"])
    assert "has_thread_activity" not in _page(client)["projects"][1]
    ds.append(tmp_path, "progress", {"chat_id": 1001, "text": "Working"})
    with patch.object(ds, "probe_rows", side_effect=AssertionError("activity needs no stored body")):
        assert _page(client, mode="find", query="Garden 1")["projects"][0]["has_thread_activity"]


@pytest.mark.parametrize("stream", ["chat", "progress"])
def test_torn_history_changes_activity_coverage_but_the_whole_registry_was_searched(client, tmp_path, stream):
    _write(tmp_path, _room(1, origin="reconcile"), _room(2))
    seed(tmp_path, archives={f"{stream}_20260101T000000.jsonl": ['{"chat_id": 1001, "te']})
    ds.ensure(tmp_path)
    before = _page(client, limit=1)
    assert before["complete"] and before["remaining"] == 1
    import_all(tmp_path)
    coverage = ds.range_coverage(tmp_path, stream)
    assert coverage["imported"] and coverage["gaps"] == 1
    _page(client, 409, after=before["next_key"])
    page = _page(client, limit=1)
    assert page["complete"] and page["total"] == 2 and page["remaining"] == 1
    assert page["projects"][0]["has_thread_activity"] is True
    last = _page(client, after=page["next_key"])
    assert _ids(last) == [1] and last["complete"] and last["remaining"] == 0 and last["next_key"] is None
    assert "has_thread_activity" not in last["projects"][0]
    miss = _page(client, mode="find", query="absent", keep=[1001, 1099])
    assert miss["complete"] and miss["total"] == miss["remaining"] == 0 and _ids(miss) == [1]
    assert "has_thread_activity" not in miss["projects"][0]


@contextmanager
def _activity_probes():
    transaction, probes = ds.transaction, []

    @contextmanager
    def traced(*args, **kwargs):
        with transaction(*args, **kwargs) as conn:
            statements = []
            conn.set_trace_callback(statements.append)
            try:
                yield conn
            finally:
                conn.set_trace_callback(None)
            probes.extend(sql for sql in statements if "FROM dialogue " in sql)

    with patch.object(ds, "transaction", traced), \
            patch.object(ds, "_unimported", side_effect=AssertionError("the page already checked coverage")):
        yield probes


@pytest.mark.parametrize("pending", [False, True])
def test_page_probes_only_unproved_room_rows_in_one_query(client, tmp_path, pending):
    _write(tmp_path, _room(1, origin="reconcile", pinned=True), _room(2, origin="reconcile", name="Kept"),
           _room(3, origin="reconcile"), _room(4), _room(5, origin="reconcile"),
           _room(6, origin="reconcile", name="Outside"))
    if pending:
        seed(tmp_path, archives={"chat_20260101T000000.jsonl": [{"chat_id": 1, "text": "Old"}]})
    save_bindings(tmp_path, {"bindings": {"task": {"project_id": "p-005"}}})
    for chat in (1001, 1004, 1005, 1006):
        ds.mark_room_read(tmp_path, chat, 0)
    ds.append(tmp_path, "progress", {"chat_id": 1002, "text": "Working"})
    with _activity_probes() as probes:
        page = _page(client, mode="find", query="garden", keep=[1002])
    [probe] = probes
    assert {chat for chat in range(1001, 1007) if str(chat) in probe} == {1001, 1002}
    rooms = {row["chat_id"]: row for row in page["projects"]}
    for chat in (1002, 1004, 1005):  # untimed progress, owner, binding
        assert rooms[chat]["has_thread_activity"] is True
    for chat in (1001, 1003):  # read marker only, no room row
        if pending:
            assert "has_thread_activity" not in rooms[chat]
        else:
            assert rooms[chat]["has_thread_activity"] is False


def test_page_of_quiet_projects_without_room_rows_needs_no_dialogue_transaction(client, tmp_path):
    _write(tmp_path, _room(1, origin="reconcile"), _room(2, origin="reconcile"))
    with patch.object(ds, "transaction", side_effect=AssertionError("no room rows to probe")):
        page = _page(client)
    assert [row["has_thread_activity"] for row in page["projects"]] == [False, False]


def test_failed_progress_probe_keeps_proven_activity_on_a_complete_page(client, tmp_path):
    _write(tmp_path, _room(1, origin="reconcile"), _room(2, origin="reconcile"), _room(3))
    save_bindings(tmp_path, {"bindings": {"task": {"project_id": "p-002"}}})
    ds.mark_room_read(tmp_path, 1001, 0)
    snapshot = project_pages._room_snapshot(tmp_path, [1001, 1002, 1003], has_projects=True)
    with patch.object(project_pages, "_room_snapshot", return_value=snapshot), \
            patch.object(ds, "transaction", side_effect=ds.StoreError("progress unavailable")) as probe:
        page = _page(client)
        probe.assert_called_once()
    rooms = {row["chat_id"]: row for row in page["projects"]}
    assert page["complete"] and "has_thread_activity" not in rooms[1001]
    assert rooms[1002]["has_thread_activity"] is rooms[1003]["has_thread_activity"] is True


@pytest.mark.parametrize("bad", ["not a row", {"project_id": " p-001 "}], ids=["not-object", "padded-id"])
def test_bad_imported_binding_beside_a_quiet_pin_keeps_the_older_search_target(client, tmp_path, bad):
    _write(tmp_path, _room(1, origin="reconcile", pinned=True),
           _room(2, name="Older", origin="reconcile", last_active_at="2025-12-01", closed=CLOSED),
           _room(3, origin="reconcile"), _room(4))
    legacy = store_bindings.legacy_path(tmp_path)
    legacy.write_text(json.dumps({"_schema_version": 1, "bindings": {
        "bad": bad, "task": {"task_id": "task", "project_id": "p-002", "project_chat_id": "1002"},
    }}), encoding="utf-8")
    store_bindings.prepare(tmp_path)
    assert not legacy.exists()
    ds.mark_room_read(tmp_path, 1002, 0)
    with patch.object(store_bindings, "display_activity", wraps=store_bindings.display_activity) as bindings, \
            patch.object(store_bindings, "projection", side_effect=AssertionError("no whole binding map")), \
            _activity_probes() as probes:
        match = _page(client, mode="find", query="older", keep=[1001, 1004])
        bindings.assert_called_once_with(tmp_path, {"p-001", "p-002"})
        assert not probes  # only the bound room has a room row
    assert match["complete"] and match["total"] == 1 and _ids(match) == [2, 4, 1]
    bound, owner, pin = match["projects"]
    assert bound["has_thread_activity"] is owner["has_thread_activity"] is True
    assert "has_thread_activity" not in pin
    first = _page(client, limit=1)
    assert _ids(first) == [1, 4] and first["remaining"] == 2
    assert _ids(_page(client, after=first["next_key"])) == [3, 2]
    with pytest.raises(ValueError, match="Project binding is unavailable"):
        registry.project_task_bindings(tmp_path, strict=True)


def test_a_skipped_room_does_not_turn_an_empty_search_into_proof(client, tmp_path):
    path = _write(tmp_path, _room(1), _room(2, lifecycle="unknown"))
    page = _page(client, mode="find", query="missing")
    assert page["projects"] == [] and not page["complete"] and page["total"] is page["remaining"] is None
    assert page["next_key"] is None
    path.write_text("not JSON", encoding="utf-8")
    _page(client, 503)
    _write(tmp_path, _room(1, origin="reconcile"))
    assert _page(client)["projects"][0]["has_thread_activity"] is False
    with patch.object(store, "open_store", side_effect=ValueError("unexpected binding failure")):
        _page(client, 503)


def test_unavailable_bindings_leave_only_unproved_activity_unknown(client, tmp_path):
    _write(tmp_path, _room(1, origin="reconcile"), _room(2, origin="reconcile"), _room(3))
    ds.append(tmp_path, "progress", {"chat_id": 1002, "text": "Working"})
    break_bindings(tmp_path)
    with patch.object(store_bindings, "display", side_effect=AssertionError("a stale map cannot prove absence")):
        page = _page(client)
    assert page["complete"] and page["total"] == 3
    by_id = {p["chat_id"]: p for p in page["projects"]}
    assert "has_thread_activity" not in by_id[1001]
    assert by_id[1002]["has_thread_activity"] is by_id[1003]["has_thread_activity"] is True
    with patch.object(room_messages, "project_snapshot", side_effect=ds.StoreError("unreadable")):
        _page(client, 503)


def test_a_kept_room_still_opens_by_exact_address_without_reading_the_whole_list(client, tmp_path):
    _write(tmp_path, _room(1, closed=CLOSED, processing_choice="economy", processing_choice_copied=True),
           _room(2), _room(3, working_dir=7))
    page = _page(client, mode="find", query="Garden 2", limit=1, keep=[1001])
    assert _ids(page) == [2, 1] and page["total"] == 1 and page["remaining"] == 0
    kept = page["projects"][1]
    assert kept["processing_choice_copied"] and kept["closed"] == CLOSED
    with patch.object(ds, "rooms", side_effect=AssertionError("read one room")), \
            patch.object(store_bindings, "display", side_effect=AssertionError("activity already known")), \
            patch.object(room_messages, "read", wraps=room_messages.read) as dates:
        for key in ("id=p-001", "chat_id=1001"):
            reply = client.get("/api/projects?" + key)
            assert assert_bound("GET /api/projects", reply) == "ProjectListResponse"
            [addressed] = reply.json()["projects"]
            assert set(addressed.pop("processing_main_route")) == {"model", "use_local"}
            assert addressed == kept
            dates.assert_called_once_with(tmp_path, chat_id=1001)
            dates.reset_mock()


def test_query_catalogue_and_concurrent_registry_changes_require_a_restart(client, tmp_path, monkeypatch):
    _write(tmp_path, _room(1), _room(2))
    after = _page(client, mode="find", query="garden", limit=1)["next_key"]
    _page(client, 409, mode="find", query="Garden", after=after)
    _page(client, 409, mode="cli", query="garden", after=after)
    _write(tmp_path, _room(1, pinned=True), _room(2))
    _page(client, 409, mode="find", query="garden", after=after)
    read = project_pages._room_snapshot

    def crossing(root, chats, *, has_projects):
        _write(root, _room(1), _room(2), _room(3))
        return read(root, chats, has_projects=has_projects)

    monkeypatch.setattr(project_pages, "_room_snapshot", crossing)
    _page(client, 409)


def test_page_contract_rejects_invalid_bodies_before_reading(client):
    assert BY_TOKEN[TOKEN]["request"]["schemas"] == ["ProjectPageRequest"]
    assert DOCUMENT["schemas"]["ProjectPageRequest"]["required"] == ["mode"]
    assert set(BY_TOKEN[TOKEN]["responses"]) == {"200", "400", "409", "503"}
    with patch.object(project_admission, "_registry_snapshot") as source:
        for bad in ("{", "null", "[]", "{}", '{"mode":"other"}'):
            response = client.post(PATH, content=bad)
            assert response.status_code == 400 and assert_bound(TOKEN, response) == "ErrorResponse"
        for key, values in (("limit", (0, 201, None, True, 1.5)), ("keep", (None, 1, ["1"], [False])),
                            ("query", (None, 1)), ("after", ([], "", "not:a:key", "e30="))):
            for value in values:
                _page(client, 400, **{key: value})
        source.assert_not_called()


def test_one_read_per_source_and_only_selected_summaries_off_the_loop(client, tmp_path, monkeypatch):
    _write(tmp_path, *(_room(i, processing_choice="economy", processing_choice_copied=True) for i in range(240)))
    ds.ensure(tmp_path)
    formatted = []
    project_cognition = registry.project_cognition

    def count(project, baseline):
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        formatted.append(project["id"])
        return project_cognition(project, baseline)

    monkeypatch.setattr(registry, "project_cognition", count)
    with patch.object(project_admission, "_registry_snapshot", wraps=project_admission._registry_snapshot) as source, \
            patch.object(room_messages, "project_snapshot", wraps=room_messages.project_snapshot) as rooms, \
            patch.object(room_messages, "read", side_effect=AssertionError("no separate clock read")), \
            patch.object(store_bindings, "display_activity", side_effect=AssertionError("activity already known")), \
            patch.object(store_bindings, "projection", wraps=store_bindings.projection) as bindings:
        page = _page(client, keep=[1001, 1001])
        for read in (source, rooms):
            read.assert_called_once()
        bindings.assert_not_called()
    assert len(formatted) == len(page["projects"]) == 51 and page["remaining"] == 190
    assert page["projects"][0]["processing_choice_copied"] is True
    assert "profile_scope" not in page
    assert len(_page(client, mode="cli")["projects"]) == 30
    assert len(_page(client, limit=200)["projects"]) == 200
    assert len(project_pages.project_page(tmp_path, mode="find", query="Garden")["projects"]) == 50


def test_sparse_snapshot_filters_unrequested_rooms_after_releasing_the_read(tmp_path, monkeypatch):
    with ds.transaction(tmp_path, write=True) as conn:
        ds._set_meta(conn, room_messages.GENERATION_KEY, room_messages.GENERATION)
        room_messages.note(conn, [(1001, "2026-04-01"), (1002, "2026-04-02")])
        ds.touch_room(conn, 1002, None, "2026-04-02", 6)
        ds.touch_room(conn, 1003, None, "2026-04-03", 7)
    transaction = ds.transaction

    def refused(*args, **kwargs):
        pytest.fail("decoded or re-encoded a room selection under the dialogue lock")

    @contextmanager
    def guarded(*args, **kwargs):
        guard = SimpleNamespace(loads=refused, dumps=refused)
        with transaction(*args, **kwargs) as conn, patch.object(room_messages, "json", guard), \
                patch.object(store_capture, "json", guard):
            yield conn

    monkeypatch.setattr(ds, "transaction", guarded)
    times, facts = room_messages.project_snapshot(tmp_path, range(1001, 1065, 2))
    assert times == {1001: "2026-04-01"}
    assert set(facts) == {1003} and facts[1003]["revision"] == 7


def test_page_sql_work_with_empty_projects_and_unrelated_rooms(client, tmp_path, monkeypatch):
    """Vary registry and dialogue separately. Count SQLite work, including empty probes."""
    transaction, ticks = ds.transaction, []

    @contextmanager
    def measured(*args, **kwargs):
        with transaction(*args, **kwargs) as conn:
            conn.set_progress_handler(lambda: ticks.append(1) or 0, 10)
            try:
                yield conn
            finally:
                conn.set_progress_handler(None, 0)

    def measure(mode):
        ticks.clear()
        page = _page(client, mode=mode, query="" if mode == "browse" else "Rose", limit=1)
        assert _ids(page) == [1] and page["projects"][0]["visible_revision"] == 7
        assert page["projects"][0]["last_message_source"] == "message"
        assert ticks
        return len(ticks)

    def registered(count):
        others = (_room(i, closed=CLOSED) if i % 2 else _room(i) for i in range(2, count + 1))
        _write(tmp_path, _room(1, name="Rose"), *others)
        return {mode: measure(mode) for mode in ("find", "cli", "browse")}

    with transaction(tmp_path, write=True) as conn:
        ds._set_meta(conn, room_messages.GENERATION_KEY, room_messages.GENERATION)
        room_messages.note(conn, [(1001, "2026-04-01")])
        ds.touch_room(conn, 1001, None, "2026-04-01", 7)
    monkeypatch.setattr(ds, "transaction", measured)
    small, large = registered(64), registered(2048)
    for mode in small:
        assert large[mode] <= small[mode] + 20, mode

    # A scan of all stored rooms would look cheap above. Populate nonmatches,
    # then leave only the Projects at the two ends of the range in the registry.
    with transaction(tmp_path, write=True) as conn:
        room_messages.note(conn, [(chat, "2026-05-01") for chat in range(1002, 3048)])
        for chat in range(1002, 3048):
            ds.touch_room(conn, chat, None, "2026-05-01", 1)
    for mode in ("find", "cli"):
        assert measure(mode) <= small[mode] + 20, mode
    _write(tmp_path, _room(1, name="Rose"), _room(2048))
    assert measure("browse") <= small["browse"] + 20
