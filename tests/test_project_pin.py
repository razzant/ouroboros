"""Persistent Project pins use the existing partial update and sidebar projection."""
from concurrent.futures import ThreadPoolExecutor
import json
import pathlib
import typing

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from ouroboros.gateway.client_contracts import ProjectUpdateRequest
from ouroboros.gateway.contracts import ProjectEntry
from ouroboros.gateway.router import collect_routes
from ouroboros.gateway.schema import validate_ingress
from ouroboros import projects_registry as registry
from tests._bindings import load_bindings
from tests._client_contract import assert_bound

WEB_MODULES = pathlib.Path(__file__).resolve().parents[1] / "web" / "modules"


@pytest.fixture
def pin_client(tmp_path):
    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    with TestClient(app) as client:
        yield client, tmp_path


def _covered(url, complete):
    """What a list answer says of its registry read's coverage: only the complete list (``all=1``) says it."""
    return {"complete": complete} if "all=1" in url else {}


def test_pin_partial_update_persists_without_changing_room_authority(pin_client):
    client, root = pin_client
    before = registry.create_project(root, "alpha", name="Alpha", working_dir="/example")
    saved = client.post("/api/projects/alpha/update", json={"pinned": True})
    assert saved.status_code == 200
    pinned = saved.json()["project"]
    for key in ("name", "working_dir", "chat_id", "routing_generation", "routing_incarnation", "last_active_at", "visible_revision"):
        assert pinned[key] == before[key]
    assert pinned["pinned"] is True
    assert client.get("/api/projects").json()["projects"][0]["pinned"] is True
    assert client.post("/api/projects/alpha/update", json={"name": "Renamed"}).json()["project"]["pinned"] is True
    assert client.post("/api/projects/alpha/update", json={"pinned": False}).json()["project"]["name"] == "Renamed"
    assert registry.get_project(root, "alpha")["pinned"] is False


@pytest.mark.parametrize("value", ["true", 0, {}])
def test_pin_is_strict_boolean_and_refuses_atomically(pin_client, value):
    client, root = pin_client
    registry.create_project(root, "alpha", name="Original")
    path = root / "state/projects.json"
    before = path.read_bytes()
    response = client.post("/api/projects/alpha/update", json={"name": "Should not save", "pinned": value})
    assert response.status_code == 400
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="boolean"):
        registry.update_project(root, "alpha", pinned=value)
    assert path.read_bytes() == before


def test_pin_missing_deleting_and_racing_delete_are_not_success(pin_client, monkeypatch):
    client, root = pin_client
    assert client.post("/api/projects/missing/update", json={"pinned": True}).status_code == 404
    registry.create_project(root, "alpha")
    original = registry.update_project

    def delete_first(*args, **kwargs):
        registry.begin_project_deletion(root, "alpha")
        return original(*args, **kwargs)

    monkeypatch.setattr(registry, "update_project", delete_first)
    assert client.post("/api/projects/alpha/update", json={"pinned": True}).status_code == 409
    assert registry.get_reserved_project(root, "alpha")["pinned"] is False
    assert client.post("/api/projects/alpha/update", json={"pinned": True}).status_code == 404


def test_an_owner_edit_waits_off_the_event_loop_through_a_long_writer_hold(pin_client, monkeypatch):
    """A busy registry writer delays the owner's edit past the background wait instead of failing it, and the
    wait runs in a worker thread, so the server's event loop keeps serving every other request."""
    import asyncio
    import inspect
    import threading

    from ouroboros import project_registry_recovery as recovery
    from ouroboros.gateway import projects as projects_gateway

    client, root = pin_client
    registry.create_project(root, "alpha")
    original, waits = registry.update_project, []
    background_wait = inspect.signature(original).parameters["lock_wait_sec"].default

    def observed(*args, **kwargs):
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()  # no loop in this thread: the edit is not on the server's event loop
        waits.append(kwargs["lock_wait_sec"])
        return original(*args, **kwargs)

    monkeypatch.setattr(registry, "update_project", observed)
    held, release = threading.Event(), threading.Event()

    def hold_writer():
        with recovery.writer_lock(registry._registry_path(root)):
            held.set()
            release.wait(10)

    holder = threading.Thread(target=hold_writer)
    holder.start()
    try:
        assert held.wait(10)
        with pytest.raises(TimeoutError):
            original(root, "alpha", pinned=True, lock_wait_sec=0.2)  # a short wait meets the busy writer
        threading.Timer(0.5, release.set).start()
        assert client.post("/api/projects/alpha/update", json={"pinned": True}).status_code == 200
    finally:
        release.set()
        holder.join(10)
    assert waits == [projects_gateway.OWNER_EDIT_LOCK_WAIT_SEC] and waits[0] > background_wait
    assert registry.get_project(root, "alpha")["pinned"] is True


def test_empty_or_invalid_updates_preserve_pin(pin_client):
    client, root = pin_client
    registry.create_project(root, "alpha")
    registry.update_project(root, "alpha", pinned=True)
    for body in ({}, {"other": True}, {"name": ""}, {"name": "x" * 81}):
        assert client.post("/api/projects/alpha/update", json=body).status_code == 400
        assert registry.get_project(root, "alpha")["pinned"] is True


def test_pins_do_not_exhaust_recent_slice_or_disappear_at_cap(pin_client):
    client, root = pin_client
    # One registry write seeds scale without making the test about creation cost.
    registry.create_project(root, "seed", origin="owner_ui")
    path = root / "state/projects.json"
    data = json.loads(path.read_text())
    template = data["projects"][0]
    data["projects"] = [{**template, "id": f"pin-{i}", "chat_id": 10000 + i,
                         "pinned": True, "last_active_at": "2026-01-01T00:00:00Z"}
                        for i in range(55)]
    data["projects"] += [{**template, "id": f"recent-{i}", "chat_id": 20000 + i,
                          "last_active_at": f"2026-10-01T00:{i:02}:00Z"} for i in range(55)]
    path.write_text(json.dumps(data))
    listed = registry.projects_summary(root, include_pinned=True)
    assert len(listed) == 105
    assert all(row["pinned"] for row in listed[:55])
    assert [row["id"] for row in listed[55:]] == [f"recent-{i}" for i in reversed(range(5, 55))]
    api_rows = client.get("/api/projects").json()["projects"]
    assert len(api_rows) == 110 and sum(row["pinned"] for row in api_rows) == 55
    assert api_rows[0]["id"] == "recent-54"  # ordinary enumeration keeps recency
    assert all(not row["pinned"] for row in registry.projects_summary(root))
    addressed = registry.projects_summary(root, chat_id=10000)
    assert addressed[0]["id"] == "pin-0" and addressed[0]["pinned"] is True


def test_legacy_and_concurrent_partial_updates_keep_neighbour_fields(pin_client):
    client, root = pin_client
    for pid in ("alpha", "beta"):
        registry.create_project(root, pid, name=pid)
    path = root / "state/projects.json"
    raw = json.loads(path.read_text())
    for row in raw["projects"]:
        row.pop("pinned")
    path.write_text(json.dumps(raw))
    before = path.read_bytes()
    assert not any(row["pinned"] for row in registry.projects_summary(root))
    assert path.read_bytes() == before  # legacy reads never migrate the file
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda pid: registry.update_project(root, pid, pinned=True), ("alpha", "beta")))
    assert all(registry.get_project(root, pid)["pinned"] for pid in ("alpha", "beta"))
    assert [registry.get_project(root, pid)["name"] for pid in ("alpha", "beta")] == ["alpha", "beta"]


def test_pin_contract_is_optional_and_update_is_partial(pin_client):
    """The served ABI and its ingress validator agree: pinned is an optional
    strict boolean on the row, and an update names name and/or pinned (the handler requires one)."""
    client, _ = pin_client
    document = client.get("/api/contract").json()
    schemas = document["schemas"]
    # ProjectEntry is published inline wherever a row is answered: the list and the update.
    listed = schemas["ProjectListResponse"]["properties"]["projects"]["items"]
    answered = [s for s in schemas["ProjectUpdateResponse"]["properties"]["project"]["anyOf"] if s["type"] == "object"]
    for entry in (listed, *answered):
        assert entry["properties"]["pinned"] == {"type": "boolean"} and "pinned" not in entry.get("required", [])
        assert entry["properties"]["choice_generation"] == {"type": "integer"}
        assert entry["properties"]["processing_choice_cleared"] == {"type": "boolean"}
        assert entry["properties"]["processing_choice_copied"] == {"type": "boolean"}
        assert entry["properties"]["processing_target"] == {"type": "string"}
        assert set(entry["properties"]["processing_withheld"]["enum"]) == {"fast", "ultrafast"}
        assert set(entry["properties"]["processing_main_route"]["required"]) == {"model", "use_local"}
        assert {"processing_target", "processing_withheld", "processing_main_route"}.isdisjoint(entry.get("required", ()))
    assert len(answered) == 1
    update = schemas["ProjectUpdateRequest"]
    assert update["properties"] == {"name": {"type": "string"}, "pinned": {"type": "boolean"}, "closed": {"type": "boolean"}}
    assert not update.get("required")
    route = {f"{e['method']} {e['path']}": e for e in document["http"]}["POST /api/projects/{project_id}/update"]
    assert route["request"]["schemas"] == ["ProjectUpdateRequest"]
    assert set(route["responses"]) == {"200", "400", "404", "409", "500"}
    for body in ({"pinned": True}, {"pinned": False}, {"name": "Renamed"}, {"name": "Renamed", "pinned": True}):
        assert validate_ingress(body, ProjectUpdateRequest) == [], body
    for value in ("true", 1, 0, None, [], {}):
        assert validate_ingress({"pinned": value}, ProjectUpdateRequest) == ["pinned must be a JSON boolean"], value
    assert set(typing.get_type_hints(ProjectUpdateRequest)) == {"name", "pinned", "closed"}
    assert not ProjectUpdateRequest.__required_keys__


def test_an_answered_row_carries_only_published_fields(pin_client):
    """An update answers the full registry row, here of a room whose title was too long to keep."""
    from ouroboros.project_admission import named_project_view

    client, root = pin_client
    title = "Планы для сада и яблоневого участка " * 3
    pid = named_project_view(root, title)["project_id"]
    registry.create_project(root, pid, chosen_from=title)
    assert client.post("/api/owner/chat-processing", json={"project_id": pid, "processing": ""}).is_success
    row = client.post(f"/api/projects/{pid}/update", json={"pinned": True}).json()["project"]
    assert row["choice_generation"] == 1 and row["processing_choice_cleared"] is True
    assert row["name"] == title[:79].rstrip() + "…" and row["name_is_fallback"] is True and row["name_key"]
    assert set(row) - set(typing.get_type_hints(ProjectEntry)) == set()
    [listed] = client.get(f"/api/projects?id={pid}").json()["projects"]
    assert listed["name"] == row["name"] and listed["name_is_fallback"] is True and "name_key" not in listed
    renamed = client.post(f"/api/projects/{pid}/update", json={"name": listed["name"]}).json()["project"]
    assert renamed["name"] == row["name"] and renamed["name_is_fallback"] is False and "name_key" not in renamed
    assert named_project_view(root, title)["project"] is None


def _seed_rooms(root, count=500):
    """One registry write of ``count`` (at least 301) neutral rooms (newest last), a few pinned or closed, one deleting
    and one tombstoned; returns the ids by role. Only identity, recency and lifecycle vary."""
    registry.create_project(root, "seed", origin="owner_ui")
    path = root / "state/projects.json"
    data = json.loads(path.read_text())
    template = data["projects"][0]
    rows = []
    for i in range(count):
        row = {**template, "id": f"room-{i:03}", "chat_id": 30000 + i, "name": f"Neutral room {i:03}",
               "last_active_at": f"2026-01-{1 + i // 60:02}T00:{i % 60:02}:00Z"}
        if i in (7, 300):
            row["pinned"] = True
        if i in (5, 250):
            row["closed"] = {"at": "2026-02-01T00:00:00Z", "by": "owner", "note": "Closed by owner."}
        rows.append(row)
    rows[3]["lifecycle"] = "deleting"
    rows[4]["lifecycle"] = "tombstoned"
    rows[0]["name"] = "Ünïcode ROOM — Плановые Работы"
    data["projects"] = rows
    path.write_text(json.dumps(data))
    return {"deep": "room-002", "deleting": "room-003", "tombstoned": "room-004", "closed": "room-005",
            "unicode": "room-000"}


def test_complete_list_and_exact_id_reach_every_room_beyond_both_caps(pin_client):
    """The sidebar feed keeps pins + 50, the plain list keeps 200; `all=1` and `id=` reach every other room
    (closed ones too) with its own chat id, a deleting room says so, a tombstone and an unknown id answer none."""
    client, root = pin_client
    ids = _seed_rooms(root)
    feed = registry.projects_summary(root, include_pinned=True)
    assert len(feed) == 2 + 50 and ids["deep"] not in {row["id"] for row in feed}
    capped = client.get("/api/projects?start=200&limit=20").json()["projects"]
    assert len(capped) == 200 and capped == client.get("/api/projects").json()["projects"]  # paging is not a parameter
    assert client.get("/api/projects?all=0").json()["projects"] == capped  # only the explicit form lifts the cap
    complete = client.get("/api/projects?all=1").json()["projects"]
    listed = {row["id"]: row for row in complete}
    assert len(complete) == 499 and ids["tombstoned"] not in listed
    assert [row["id"] for row in complete] == [row["id"] for row in registry.projects_summary(root, limit=None)]
    assert [(row["last_active_at"], row["id"]) for row in complete] == sorted(
        ((row["last_active_at"], row["id"]) for row in complete), reverse=True)
    assert listed[ids["deleting"]]["lifecycle"] == "deleting" and "closed" in listed[ids["closed"]]
    assert {row["id"] for row in capped} < set(listed) and set(listed) >= {row["id"] for row in feed}
    for role in ("deep", "closed", "unicode"):
        exact = client.get(f"/api/projects?id={ids[role]}").json()["projects"]
        assert [(row["id"], row["chat_id"], row["lifecycle"]) for row in exact] == [
            (ids[role], listed[ids[role]]["chat_id"], "active")]
        assert set(exact[0].pop("processing_main_route")) == {"model", "use_local"}
        assert exact[0] == listed[ids[role]]  # every other field matches the list
    assert [row["lifecycle"] for row in client.get(f"/api/projects?id={ids['deleting']}").json()["projects"]] == ["deleting"]
    for absent in (ids["tombstoned"], "never-created", "", "../state"):
        assert client.get("/api/projects", params={"id": absent}).json() == {"projects": []}, absent
    # The addressed room by chat id keeps its meaning: active rooms only.
    assert client.get("/api/projects?chat_id=30003").json() == {"projects": []}
    assert client.get("/api/projects?chat_id=30002").json()["projects"][0]["id"] == ids["deep"]


def _projects_response(client, suffix, status=200):
    response = client.get(f"/api/projects{suffix}")
    assert response.status_code == status, suffix
    assert_bound("GET /api/projects", response)
    return response.json()


def test_unreadable_registry_is_an_error_for_lists_and_both_lookups(pin_client):
    client, root = pin_client
    project = registry.create_project(root, "room-002", name="Neutral room 002", origin="owner_ui")
    assert len(_projects_response(client, "?all=1")["projects"]) == 1
    (root / "state/projects.json").write_text("{not json")
    for suffix in ("", "?all=1", "?id=room-002", f"?chat_id={project['chat_id']}"):
        assert set(_projects_response(client, suffix, 500)) == {"error"}, suffix


def test_foreign_route_damage_allows_exact_project_hits_and_misses(pin_client):
    client, root = pin_client
    legacy = registry.create_project(root, "legacy", origin="owner_ui")
    path = root / "state/projects.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    [closed] = data["projects"]
    del closed["chat_id"]  # the reservation still uses the id derived at creation
    closed["closed"] = {"at": "2026-02-01T00:00:00Z", "by": "owner", "note": "Done"}
    data["projects"].extend([
        {"id": "healthy", "name": "Healthy", "chat_id": 42, "origin": "owner_ui", "delete_error": 7},
        {"id": "other", "chat_id": 8, "working_dir": 7},
        {"id": "broken-generation", "chat_id": 10, "routing_generation": "broken"},
    ])
    path.write_text(json.dumps(data), encoding="utf-8")
    for pid, chat in (("healthy", 42), ("legacy", legacy["chat_id"])):
        by_id = _projects_response(client, f"?id={pid}")
        by_chat = _projects_response(client, f"?chat_id={chat}")
        assert by_chat == by_id
        [row] = by_chat["projects"]
        assert (row["id"], row["chat_id"], row["lifecycle"]) == (pid, chat, "active")
        if pid == "legacy":
            assert row["closed"] == closed["closed"]
        else:
            assert row["delete_error"] == "7"
    for suffix in ("?id=missing", "?chat_id=9"):
        assert _projects_response(client, suffix) == {"projects": []}


@pytest.mark.parametrize("lifecycle", ["active", "deleting", "tombstoned"])
def test_both_lookups_check_the_matched_route_before_filtering_lifecycle(pin_client, lifecycle):
    client, root = pin_client
    chat = registry.create_project(root, "target", origin="owner_ui")["chat_id"]
    path = root / "state/projects.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    [target] = data["projects"]
    target["lifecycle"] = lifecycle
    path.write_text(json.dumps(data), encoding="utf-8")
    queries = ("?id=target", f"?chat_id={chat}")
    by_id, by_chat = [_projects_response(client, query) for query in queries]
    assert [row["lifecycle"] for row in by_id["projects"]] == ([] if lifecycle == "tombstoned" else [lifecycle])
    assert by_chat == (by_id if lifecycle == "active" else {"projects": []})

    for damage in ({"working_dir": 7}, {"routing_generation": "broken"}):
        data["projects"] = [{**target, **damage}]
        path.write_text(json.dumps(data), encoding="utf-8")
        for query in queries:
            _projects_response(client, query, 500)


@pytest.mark.parametrize("neighbor", [
    pytest.param({"id": "other", "chat_id": 9}, id="duplicate-project"),
    pytest.param({"id": "third", "chat_id": 8}, id="duplicate-chat"),
    pytest.param({"id": "third", "chat_id": 0}, id="invalid-chat"),
    pytest.param({"chat_id": 9}, id="missing-project"),
])
def test_invalid_neighbor_identity_blocks_both_lookups_even_on_a_miss(pin_client, neighbor):
    client, root = pin_client
    chat = registry.create_project(root, "healthy", origin="owner_ui")["chat_id"]
    path = root / "state/projects.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["projects"].append({"id": "other", "chat_id": 8})
    path.write_text(json.dumps(data), encoding="utf-8")
    queries = {"?id=healthy": ["healthy"], f"?chat_id={chat}": ["healthy"], "?id=missing": [], "?chat_id=10": []}
    for query, expected in queries.items():
        rows = _projects_response(client, query)["projects"]
        assert [row["id"] for row in rows] == expected
    data["projects"].append(neighbor)
    path.write_text(json.dumps(data), encoding="utf-8")
    for query in queries:
        _projects_response(client, query, 500)


@pytest.mark.parametrize("url", ["/api/projects", "/api/projects?all=1"])
def test_project_list_accepts_known_empty_and_hides_tombstones(pin_client, url):
    from unittest.mock import patch

    from ouroboros import project_admission

    client, root = pin_client
    path = root / "state/projects.json"
    for initialized in (False, True):
        if initialized:
            path.parent.mkdir(exist_ok=True)
            path.write_text('{"projects": []}', encoding="utf-8")
        assert path.exists() is initialized
        with patch.object(project_admission, "_registry_snapshot",
                          wraps=project_admission._registry_snapshot) as snapshot:
            assert registry.readable_rooms(root) == set()
            snapshot.assert_called_once()
        response = client.get(url)
        assert response.status_code == 200 and response.json() == {"projects": [], **_covered(url, True)}
    project = registry.create_project(root, "hidden", origin="owner_ui")
    registry.begin_project_deletion(root, project["id"])
    registry.complete_project_deletion(root, project["id"])
    assert registry.readable_rooms(root) == {project["chat_id"]}
    response = client.get(url)
    assert response.status_code == 200 and response.json() == {"projects": [], **_covered(url, True)}


@pytest.mark.parametrize("url", ["/api/projects", "/api/projects?all=1"])
def test_project_list_refuses_unreadable_rooms_then_recovers(pin_client, url):
    client, root = pin_client
    project = registry.create_project(root, "visible", name="Visible room", origin="owner_ui")
    path = root / "state/projects.json"
    intact = path.read_bytes()
    assert path.with_name("projects.json.committed").is_file()
    healthy = client.get(url)
    assert healthy.status_code == 200 and [p["id"] for p in healthy.json()["projects"]] == [project["id"]]
    assert {key: value for key, value in healthy.json().items() if key != "projects"} == _covered(url, True)

    invalid = {"chat_id": 7}  # no valid reservation identity
    for source, detail in ((None, "Project registry is missing beside its commit witness"),
                           (json.dumps({"projects": [invalid]}).encode(), "Project registry contains no readable room")):
        if source is None:
            path.unlink()
        else:
            path.write_bytes(source)
        assert registry.readable_rooms(root) is None
        response = client.get(url)
        assert response.status_code == 500 and response.json() == {"error": detail}
        assert (path.read_bytes() if path.exists() else None) == source

    data = json.loads(intact)
    data["projects"].append(invalid)
    path.write_text(json.dumps(data), encoding="utf-8")
    assert registry.readable_rooms(root) == {project["chat_id"]}
    beside = client.get(url)
    assert beside.status_code == 200 and beside.json() == {**healthy.json(), **_covered(url, False)}

    path.write_bytes(intact)
    restored = client.get(url)
    assert restored.status_code == 200 and restored.json() == healthy.json()


@pytest.mark.parametrize("url", ["/api/projects", "/api/projects?all=1"])
def test_project_list_refuses_a_damaged_lifecycle_instead_of_claiming_no_projects(pin_client, url):
    """A room can reserve its history address even when its visibility is unknown."""
    client, root = pin_client
    registry.create_project(root, "seed", origin="owner_ui")
    path = root / "state/projects.json"
    data = json.loads(path.read_text())
    template = data["projects"][0]

    def write(rows):
        path.write_text(json.dumps({**data, "projects": rows}), encoding="utf-8")

    write([{**template, "id": "damaged", "chat_id": 40001, "lifecycle": "unknown"}])
    response = client.get(url)
    assert response.status_code == 500 and "invalid lifecycle" in response.json()["error"], response.json()
    assert registry.readable_rooms(root) == {40001}  # the reservation is still vouched for, never dropped
    write([{**template, "id": "damaged", "chat_id": 40001, "lifecycle": "unknown"},
           {**template, "id": "gone", "chat_id": 40002, "lifecycle": "tombstoned"}])
    response = client.get(url)
    assert response.status_code == 500 and "invalid lifecycle" in response.json()["error"]
    write([{**template, "id": "gone", "chat_id": 40002, "lifecycle": "tombstoned"}])
    assert client.get(url).json() == {"projects": [], **_covered(url, True)}  # only tombstones: legitimately empty
    write([])
    assert client.get(url).json() == {"projects": [], **_covered(url, True)}  # a provably empty registry
    write([{**template, "id": "healthy", "chat_id": 40010},
           {**template, "id": "damaged", "chat_id": 40011, "lifecycle": "unknown"}])
    response = client.get(url)
    assert response.status_code == 200 and [row["id"] for row in response.json()["projects"]] == ["healthy"]
    assert response.json().get("complete") == _covered(url, False).get("complete"), "the damaged room is unknown"


def test_the_complete_list_says_whether_its_one_registry_read_covered_every_row(pin_client):
    """``all=1`` carries the coverage of the read its rows came from: a healthy room beside one the registry cannot
    read is listed with ``complete: false`` (the missing room is unknown, not gone), a fully read registry says true,
    and each answer reads the registry once (its coverage never comes from a second, possibly different, read)."""
    from unittest.mock import patch

    from ouroboros import project_admission

    client, root = pin_client
    for pid in ("alpha", "beta"):
        registry.create_project(root, pid, origin="owner_ui")
    path = root / "state/projects.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = {row["id"]: row for row in data["projects"]}
    for written, listed, complete in (([rows["beta"], {**rows["alpha"], "chat_id": 0}], ["beta"], False),
                                      ([rows["beta"], rows["alpha"]], ["alpha", "beta"], True)):
        path.write_text(json.dumps({**data, "projects": written}), encoding="utf-8")
        with patch.object(project_admission, "_registry_snapshot", wraps=project_admission._registry_snapshot) as read:
            answer = client.get("/api/projects?all=1")
        assert answer.status_code == 200 and answer.json()["complete"] is complete, answer.json()
        assert sorted(row["id"] for row in answer.json()["projects"]) == listed
        read.assert_called_once()
        assert "complete" not in client.get("/api/projects").json(), "the capped list proves no absence"


def test_a_missing_registry_proves_no_project_absent_unless_the_root_never_had_one(pin_client):
    """A client erases every saved Project copy a ``complete`` list leaves out, so a missing registry file answers
    ``complete: true`` only where the registry's own first-use determination says this root never had one: a registry
    lost while its task bindings survive, or one whose first use a history still importing leaves unconfirmed, lists
    the same empty rows with ``complete: false``. A fresh root, a registry read whole and one with a skipped row answer
    as before; the proof is no second registry read; the sidebar's display convention (the tool's list) is unchanged."""
    from unittest.mock import patch

    from ouroboros import project_admission

    client, root = pin_client
    assert client.get("/api/projects?all=1").json() == {"projects": [], "complete": True}  # first use: none ever
    chat = root / "logs/chat.jsonl"  # an older body's history the store has not imported yet
    chat.parent.mkdir(exist_ok=True)
    chat.write_text(json.dumps({"ts": "2026-09-12T00:00:00Z", "chat_id": 1, "direction": "in", "text": "hi"}) + "\n",
                    encoding="utf-8")
    assert client.get("/api/projects?all=1").json() == {"projects": [], "complete": False}, "first use unconfirmed"
    chat.unlink()
    assert client.get("/api/projects?all=1").json() == {"projects": [], "complete": True}
    project = registry.create_project(root, "alpha", origin="owner_ui")
    registry.bind_task_to_project(root, "task-alpha", project["id"], origin={"absent": "system"})
    path = root / "state/projects.json"
    whole = client.get("/api/projects?all=1").json()
    assert [row["id"] for row in whole["projects"]] == ["alpha"] and whole["complete"] is True
    intact = path.read_text(encoding="utf-8")
    data = json.loads(intact)
    path.write_text(json.dumps({**data, "projects": [*data["projects"], {"chat_id": 7}]}), encoding="utf-8")
    skipped = client.get("/api/projects?all=1").json()
    assert [row["id"] for row in skipped["projects"]] == ["alpha"] and skipped["complete"] is False
    path.write_text(intact, encoding="utf-8")
    for name in ("projects.json", "projects.json.committed", "projects.json.lock"):  # lost with its witness
        (root / "state" / name).unlink(missing_ok=True)
    assert load_bindings(root)["bindings"]["task-alpha"]["project_id"] == "alpha", "the bindings outlive the registry"
    with patch.object(project_admission, "_registry_snapshot", wraps=project_admission._registry_snapshot) as read:
        lost = client.get("/api/projects?all=1")
    read.assert_called_once()
    assert lost.status_code == 200 and lost.json() == {"projects": [], "complete": False}, "a lost registry"
    assert client.get("/api/projects").json() == {"projects": []}  # the rows every client receives, as before
    assert registry.list_sidebar_projects(root, require_readable=True, with_coverage=True) == ([], True)


def test_every_list_answer_names_the_serving_profile_and_none_without_one(pin_client):
    """Each branch answers with the serving generation's frozen data-profile scope, as history does (#3294), so a
    client erases saved words only of the profile that answered; an app that applied none names none."""
    from types import SimpleNamespace

    client, root = pin_client
    project = registry.create_project(root, "alpha", origin="owner_ui")
    urls = ("/api/projects", "/api/projects?all=1", f"/api/projects?id={project['id']}", "/api/projects?id=gone",
            "/api/projects?id=../state", f"/api/projects?chat_id={project['chat_id']}", "/api/projects?chat_id=7")
    for scope in (None, "profile-a", ""):
        if scope is not None:
            client.app.state.served_ui = SimpleNamespace(serving_profile_scope=lambda scope=scope: scope)
        for url in urls:
            answer = client.get(url)
            assert answer.status_code == 200 and answer.json().get("profile_scope") == (scope or None), (scope, url)
