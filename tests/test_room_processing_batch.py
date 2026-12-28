"""An owner's reversible processing edit compares the room as read, even after it closes."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from ouroboros import projects_registry as registry
from ouroboros.gateway.router import collect_routes
from tests._client_contract import assert_bound
from tests._task_settings_helpers import isolated_runtime  # noqa: F401 -- sealed settings and network

BATCH = "/api/owner/chat-processing/batch"
SINGLE = "/api/owner/chat-processing"
MODEL = {"kind": "model", "model": "vendor/blue", "use_local": False}
CLOSED = {"at": "earlier", "by": "owner", "note": "finished"}
SEED = {"processing_choice": "economy", "processing_choice_copied": True}
SCOPE = "a" * 16


@pytest.fixture
def client(isolated_runtime):  # noqa: F811
    app = Starlette(routes=collect_routes(data_dir=isolated_runtime))
    app.state.drive_root = isolated_runtime
    app.state.served_ui = SimpleNamespace(serving_profile_scope=lambda: SCOPE)
    with TestClient(app) as client:
        yield client


def _seed(client, rows):
    path = registry._registry_path(client.app.state.drive_root)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"projects": rows, "unrelated": "preserve"}), encoding="utf-8")
    return path


def _post(client, body, status=200):
    response = client.post(BATCH, json=body)
    assert response.status_code == status, response.text
    assert_bound("POST " + BATCH, response)
    return response.json()


def _read(client, ids="*", **kwargs):
    return _post(client, {"action": "read", "project_ids": ids, **kwargs})["rooms"]


def _set(client, rooms, tier="fast"):
    return _post(client, {"action": "set", "rooms": rooms, "processing": tier})


def _restore(client, rooms):
    return _post(client, {"action": "restore", "rooms": rooms})


def _state(tier="", copied=False, generation=0, **changes):
    return {"model_choice": MODEL, "model_choice_copied": False, "processing_choice": tier,
            "processing_choice_copied": copied, "choice_generation": generation, **changes}


@pytest.mark.parametrize("action", ["set", "restore"])
def test_another_profile_can_reuse_the_same_room_id_and_generation(client, monkeypatch, action):
    """Recreate the two admitted profiles on either side of Reset, without running Reset."""
    from ouroboros.server_web import ServedUI, data_profile_scope

    monkeypatch.setattr("ouroboros.server_process.record_applied_restart_settings", lambda *_: None)
    root = client.app.state.drive_root
    ui = ServedUI(Path(__file__).resolve().parents[1])

    def start(identity):
        row = {"id": "garden", "routing_incarnation": identity, "model_choice": MODEL, **SEED}
        path = _seed(client, [row])
        state = dict(evolution_mode_enabled=False, evolution_owner_stopped=False, bg_consciousness_enabled=False,
                     owner_id=None, owner_chat_id=None, owner_external_id=None, owner_external_chat_id=None)
        (path.parent / "state.json").write_text(json.dumps(dict(state, initialization_id=identity)))
        (path.parent / "state.initialized.json").write_text(json.dumps(dict(phase="complete", initialization_id=identity)))
        ui.apply(client.app, {})
        scope = client.get("/api/projects?id=garden").json()["profile_scope"]
        assert scope and scope == data_profile_scope(root)
        return path, scope

    _, old = start("1" * 32)
    stale = {"action": "set", "processing": "fast", "rooms": _read(client)}
    if action == "restore":
        stale = {"action": "restore", "rooms": _post(client, stale)["rooms"]}
    path, new = start("2" * 32)
    assert new != old
    if action == "restore":
        assert client.post(SINGLE, json={"project_id": "garden", "processing": "fast"}).is_success
    assert stale["rooms"][0]["expected"] == _read(client)[0]["expected"]
    before = path.read_bytes()
    refusal = _post(client, stale, 409)
    assert refusal["saved"] is False and refusal["code"] == "profile_scope_changed"
    assert path.read_bytes() == before


def test_profile_is_required_on_each_group_and_at_the_serving_door(client):
    path = _seed(client, [{"id": "one", "model_choice": MODEL}, {"id": "two", "model_choice": MODEL, **SEED}])
    read = {"action": "read", "project_ids": "*"}
    first, last = _post(client, read)["rooms"]
    body = {"action": "set", "processing": "fast", "rooms": [first, last]}
    before = path.read_bytes()
    old = {**last, "profile_scope": "b" * 16}
    assert _post(client, {**body, "rooms": [first, old]}, 409)["code"] == "profile_scope_changed"
    del old["profile_scope"]
    assert _post(client, {**body, "rooms": [first, old]}, 400)["saved"] is False
    del client.app.state.served_ui
    for request in (read, body, {"action": "restore", "rooms": [{**first, "previous": SEED}]}):
        assert _post(client, request, 409)["code"] == "profile_scope_unavailable"
    assert path.read_bytes() == before


@pytest.mark.parametrize("route, choice", [(SINGLE, {"processing": "fast"}), ("/api/owner/chat-model", MODEL)])
def test_corrupt_generation_does_not_mean_a_missing_project(client, route, choice):
    path = _seed(client, [{"id": "garden", "choice_generation": False}])
    before = path.read_bytes()
    for pid, status, code in (("missing", 404, "project_unavailable"), ("garden", 409, "project_choices_unreadable")):
        response = client.post(route, json={"project_id": pid, **choice})
        assert response.status_code == status, response.text
        assert_bound("POST " + route, response)
        assert response.json()["saved"] is False and response.json()["code"] == code
    assert path.read_bytes() == before


def test_addressed_edits_validate_the_target_and_all_reservations_only(client):
    path = _seed(client, [{"id": "here", "model_choice": MODEL, **SEED}, {"id": "other", "working_dir": 42}])
    receipt = _set(client, _read(client, ["here"]))
    assert _restore(client, receipt["rooms"])["updated_count"] == 1
    assert json.loads(path.read_bytes())["projects"][1] == {"id": "other", "working_dir": 42}
    before = path.read_bytes()
    for ids in (["other"], "*"):
        assert _post(client, {"action": "read", "project_ids": ids}, 409)["saved"] is False
    assert path.read_bytes() == before
    _seed(client, [{"id": "here", "chat_id": 23}, {"id": "other", "chat_id": 23}])
    before = path.read_bytes()
    assert _post(client, {"action": "read", "project_ids": ["here"]}, 409)["saved"] is False
    assert _post(client, {"action": "restore", "rooms": receipt["rooms"]}, 409)["saved"] is False
    assert path.read_bytes() == before


def test_wildcard_skips_archived_and_closed_routes_but_still_checks_lifecycle(client):
    from ouroboros.composer_cognition import update_projects_model_choice

    skipped = [{"id": "gone", "lifecycle": registry.PROJECT_TOMBSTONED, "working_dir": 42, "closed": CLOSED},
               {"id": "going", "lifecycle": registry.PROJECT_DELETING, "routing_generation": None},
               {"id": "closed", "closed": CLOSED, "working_dir": 42, "model_choice": MODEL}]
    here = {"id": "here", "model_choice": MODEL}
    path = _seed(client, [here, *skipped])
    read = {"action": "read", "project_ids": "*"}
    result = _post(client, read)
    assert result["archived_skipped_count"] == 2 and result["closed_skipped_count"] == 1
    assert [group["project_ids"] for group in result["rooms"]] == [["here"]]
    changed = update_projects_model_choice(client.app.state.drive_root, "*", {"kind": "main"})
    assert changed["sample_project_ids"] == ["here"]
    assert json.loads(path.read_bytes())["projects"][1:] == skipped
    before = path.read_bytes()
    assert _post(client, {**read, "project_ids": ["closed"]}, 409)["saved"] is False
    group = {"project_ids": ["closed"], "profile_scope": SCOPE, "expected": _state(), "previous": SEED}
    assert _post(client, {"action": "restore", "rooms": [group]}, 409)["saved"] is False
    assert path.read_bytes() == before
    _seed(client, [here, {"id": "unknown", "lifecycle": [], "closed": CLOSED}])
    assert _post(client, read, 409)["saved"] is False


def test_old_writer_left_a_copy_marker_without_an_ordinary_tier(client):
    from ouroboros.composer_cognition import update_projects_model_choice

    other = {**MODEL, "model": "other/model"}
    rows = [{"id": "here", "model_choice": MODEL, **SEED},
            {"id": "cleared", "model_choice": other, "processing_choice_copied": True},
            {"id": "ultra", "model_choice": other, "processing_choice": "ultrafast", "processing_choice_copied": True}]
    path = _seed(client, rows)
    before = path.read_bytes()
    assert _read(client, match_model="vendor/")[0]["project_ids"] == ["here"]
    for pid, tier in (("cleared", ""), ("ultra", "ultrafast")):
        assert _read(client, [pid])[0]["expected"] == _state(tier, model_choice=other)
        [project] = client.get(f"/api/projects?id={pid}").json()["projects"]
        assert project["processing_choice"] == tier and "processing_choice_copied" not in project
    assert before == path.read_bytes()
    changed = _set(client, _read(client, ["here", "cleared"]))
    assert changed["rooms"][1]["previous"] == {"processing_choice": "", "processing_choice_copied": False}
    # A downgrade changed the second room again. Preserve its raw row while its neighbour is restored.
    data = json.loads(path.read_bytes())
    data["projects"][1] = rows[1]
    path.write_text(json.dumps(data))
    restored = _restore(client, changed["rooms"])
    assert restored["updated_count"] == 1 and restored["conflicts"] == [{"project_id": "cleared", "reason": "changed"}]
    assert json.loads(path.read_bytes())["projects"][1:] == rows[1:]
    switched = update_projects_model_choice(client.app.state.drive_root, "*", MODEL, match_model="other/")
    assert switched["updated_count"] == 2
    assert _read(client, ["ultra"])[0]["expected"] == _state("ultrafast", generation=1)


def test_a_delayed_legacy_migration_respects_both_kinds_of_batch_clear(client):
    from ouroboros.composer_cognition import ensure_project_processing_migrated
    from ouroboros.startup_migrations import stamp

    root = client.app.state.drive_root
    path = _seed(client, [{"id": "set", "model_choice": MODEL, **SEED}, {"id": "restore", "model_choice": MODEL},
                          {"id": "legacy", "model_choice": MODEL, "processing_choice": ""}])
    stamp(root, retired_global_processing_rooms_pending="standard")
    assert _set(client, _read(client, ["set"]), "")["ok"]
    assert _restore(client, _set(client, _read(client, ["restore"]))["rooms"])["ok"]
    assert ensure_project_processing_migrated(root) == 1
    first, second, legacy = json.loads(path.read_bytes())["projects"]
    assert not first.get("processing_choice") and not second.get("processing_choice")
    assert legacy["processing_choice"] == "standard"


def test_pending_tier_survives_a_deleted_rooms_broken_route(client):
    from ouroboros.composer_cognition import ensure_project_processing_migrated
    from ouroboros.startup_migrations import stamp, watermarks

    root = client.app.state.drive_root
    here = {"id": "here", "chat_id": 23, "model_choice": MODEL, "processing_choice": ""}
    gone = {"id": "gone", "lifecycle": registry.PROJECT_TOMBSTONED, "working_dir": 42}
    stamp(root, retired_global_processing_rooms_pending="standard")
    for invalid in ({**gone, "chat_id": 23}, {"id": "unknown", "lifecycle": None},
                    {"id": "bad", "model_choice": {"kind": "model", "model": ""}}):
        path = _seed(client, [here, invalid])
        before = path.read_bytes()
        with pytest.raises(ValueError):
            ensure_project_processing_migrated(root)
        assert path.read_bytes() == before
        assert not watermarks(root).get("retired_global_processing_rooms_v1")
    path = _seed(client, [here, gone])
    assert ensure_project_processing_migrated(root) == 1
    assert json.loads(path.read_bytes())["projects"] == [{**here, "processing_choice": "standard"}, gone]
    marks = watermarks(root)
    assert marks["retired_global_processing_rooms_v1"] == 1 and marks["retired_global_processing_rooms_pending"] == ""


def test_batch_default_survives_a_failed_migration_before_any_pending_mark(client):
    from ouroboros import config
    from ouroboros.composer_cognition import ensure_project_processing_migrated
    from ouroboros.startup_migrations import watermarks

    root = client.app.state.drive_root
    path = _seed(client, [{"id": "here", "model_choice": MODEL, "processing_choice": ""},
                          {"id": "broken", "model_choice": {**MODEL, "model": ""}}])
    config.SETTINGS_PATH.write_text(json.dumps({"OUROBOROS_PROCESSING_PREFERENCE": "fast"}))
    with pytest.raises(ValueError, match="broken"):
        ensure_project_processing_migrated(root)
    assert not watermarks(root).get("retired_global_processing_rooms_pending")

    read = _read(client, ["here"])
    receipt = _set(client, read, "")
    assert client.post("/api/owner/chat-model", json={**MODEL, "project_id": "broken"}).is_success
    migrated = ensure_project_processing_migrated(root)
    here, repaired = json.loads(path.read_bytes())["projects"]
    assert here.get("processing_choice", "") == ""
    assert migrated == 1 and repaired["processing_choice"] == "fast"
    assert receipt["updated_count"] == 1 and here["processing_choice_cleared"]
    assert not _set(client, read, "")["ok"]


def test_batch_default_on_a_blank_room_cancels_its_pending_tier_once(client):
    from ouroboros.composer_cognition import ensure_project_processing_migrated, update_projects_model_choice
    from ouroboros.startup_migrations import stamp

    root = client.app.state.drive_root
    path = _seed(client, [{"id": "here", "model_choice": MODEL}, {"id": "other", "model_choice": MODEL},
                          {"id": "follows"}, {"id": "rules", "model_choice": {"kind": "rules"}}])
    stamp(root, retired_global_processing_rooms_pending="standard")
    ids = ["here", "follows", "rules"]
    receipt = _set(client, _read(client, ids), "")
    assert receipt["updated_count"] == 3 and receipt["unchanged_count"] == 0
    assert [group["project_ids"] for group in receipt["rooms"]] == [[pid] for pid in ids]
    assert receipt["rooms"][0] == {"project_ids": ["here"], "profile_scope": SCOPE, "expected": _state(generation=1),
                                   "previous": {"processing_choice": "", "processing_choice_copied": False}}
    before = path.read_bytes()
    assert _set(client, _read(client, ids), "")["unchanged_count"] == 3
    for _ in range(2):
        assert _restore(client, receipt["rooms"])["unchanged_count"] == 3
    assert path.read_bytes() == before
    assert update_projects_model_choice(root, ["follows", "rules"], MODEL)["updated_count"] == 2
    assert ensure_project_processing_migrated(root) == 1
    here, other, follows, rules = json.loads(path.read_bytes())["projects"]
    for row in (here, follows, rules):
        assert row["processing_choice_cleared"] and "processing_choice" not in row
    assert other["processing_choice"] == "standard"


def test_real_route_publishes_exact_receipts_and_restores_previous_copies_without_reopening(client):
    from ouroboros.test_evidence import diagnostic_directory

    path = _seed(client, [{"id": "alpha", "model_choice": MODEL, **SEED}, {"id": "beta", "model_choice": MODEL}])
    contract = client.get("/api/contract").json()
    route = next(r for r in contract["http"] if r["path"] == BATCH)
    assert route["method"] == "POST" and route["auth"] == "gate"
    assert route["request"]["schemas"] == ["OwnerChatProcessingBatchRequest"]
    schema = contract["schemas"]["OwnerChatProcessingBatchRequest"]["properties"]
    assert schema["processing"]["enum"] == ["", "standard", "fast", "economy"]
    assert "profile_scope" in schema["rooms"]["items"]["required"]
    assert set(schema["rooms"]["items"]["properties"]["expected"]["required"]) == set(_state())

    read = {"action": "read", "project_ids": "*"}
    snapshot = _post(client, read)
    rooms = snapshot["rooms"]
    assert rooms == [{"project_ids": ["alpha"], "profile_scope": SCOPE, "expected": _state("economy", True), "closed": False},
                     {"project_ids": ["beta"], "profile_scope": SCOPE, "expected": _state(), "closed": False}]
    change = {"action": "set", "processing": "fast", "rooms": rooms}
    receipt = _post(client, change)
    assert receipt == {"ok": True, "updated_count": 2, "unchanged_count": 0, "conflicts": [], "rooms": [
        {"project_ids": ["alpha"], "profile_scope": SCOPE, "expected": _state("fast", generation=1), "previous": SEED},
        {"project_ids": ["beta"], "profile_scope": SCOPE, "expected": _state("fast", generation=1),
         "previous": {"processing_choice": "", "processing_choice_copied": False}}]}
    assert _read(client) == [{"project_ids": ["alpha", "beta"], "profile_scope": SCOPE,
                              "expected": _state("fast", generation=1), "closed": False}]
    registry.update_project(client.app.state.drive_root, "alpha", closed=CLOSED)
    before = path.read_bytes()
    assert _read(client, ["alpha"])[0]["closed"] is True
    refused = _set(client, _read(client, ["beta", "alpha"]), "standard")
    assert not refused["ok"] and refused["conflicts"] == [{"project_id": "alpha", "reason": "closed"}]
    assert before == path.read_bytes()

    restore = {"action": "restore", "rooms": receipt["rooms"]}
    restored = _post(client, restore)
    assert restored["ok"] and restored["updated_count"] == 2
    assert [row["expected"] for row in restored["rooms"]] == [_state("economy", True, 2), _state(generation=2)]
    data = json.loads(path.read_bytes())
    first, second = data["projects"]
    assert first["closed"] == CLOSED and first["closures"] == 1
    assert first["processing_choice_copied"] and first["processing_choice"] == "economy"
    assert "processing_choice" not in second and "processing_choice_copied" not in second
    assert data["unrelated"] == "preserve"
    before = path.read_bytes()
    assert _restore(client, receipt["rooms"])["updated_count"] == 0
    assert not _set(client, rooms)["ok"]
    assert before == path.read_bytes()
    example = {"method": "POST", "path": BATCH, "read": [read, snapshot], "set": [change, receipt],
               "closed_before_restore": "alpha", "restore": [restore, restored]}
    output = diagnostic_directory(path.parent / "example", "room-choices")
    (output / "requests-and-receipts.json").write_text(json.dumps(example, indent=2), encoding="utf-8")


def test_legacy_restore_requires_the_exact_after_state_and_survives_a_personal_reselection(client):
    ids = ["closed", "picked", "moved", "claimed", "already", "different", "local", "copied", "model", "absent", "deleted"]
    rows = [{"id": pid, "model_choice": MODEL, "processing_choice": "fast"} for pid in ids if pid != "absent"]
    rows[0]["closed"] = CLOSED
    rows[3]["model_choice_copied"] = True
    rows[5]["processing_choice"] = "standard"
    rows[6]["model_choice"] = {**MODEL, "use_local": True}
    rows[7]["processing_choice_copied"] = True
    rows[-1]["lifecycle"] = registry.PROJECT_TOMBSTONED
    path = _seed(client, rows)
    original = [{"project_ids": ids, "profile_scope": SCOPE, "expected": _state("fast"), "previous": SEED}]
    # The old page, including an explicit re-selection of the value that the batch set.
    for pid in ("picked", "already"):
        result = client.post(SINGLE, json={"project_id": pid, "processing": "fast"})
        assert result.status_code == 200 and result.json()["previous_processing_choice"] == "fast"
    for model in ("vendor/green", MODEL["model"]):
        assert client.post("/api/owner/chat-model", json={**MODEL, "model": model, "project_id": "moved"}).is_success
    assert client.post("/api/owner/chat-model", json={**MODEL, "project_id": "model"}).is_success
    assert client.post(SINGLE, json={"project_id": "already", "processing": "economy"}).is_success
    prior = json.loads(path.read_bytes())["projects"]
    result = _restore(client, original)
    assert not result["ok"] and result["updated_count"] == 1
    assert result["conflicts"] == [{"project_id": pid, "reason": "unavailable" if pid in ("absent", "deleted") else "changed"}
                                    for pid in ids[1:]]
    current = json.loads(path.read_bytes())["projects"]
    assert current[0] == {**prior[0], **SEED, "choice_generation": 1}
    assert current[1:] == prior[1:]
    # Even if the old after-state returns, neither repeating the receipt nor a stale forward write may win.
    assert client.post(SINGLE, json={"project_id": "closed", "processing": "fast"}).is_success
    before = path.read_bytes()
    assert not _restore(client, original)["updated_count"]
    assert before == path.read_bytes()


def test_set_claims_a_seed_and_can_clear_to_default_but_a_stale_set_moves_nothing(client):
    path = _seed(client, [{"id": "seed", "model_choice": MODEL, **SEED}, {"id": "other", "model_choice": MODEL},
                          {"id": "blank", "model_choice": MODEL}])
    assert client.post(SINGLE, json={"project_id": "other", "processing": ""}).is_success
    original = _read(client)
    claimed = _set(client, _read(client, ["seed"]), "economy")
    assert claimed["updated_count"] == 1 and claimed["rooms"][0]["previous"] == SEED
    assert _read(client, ["seed"])[0]["expected"] == _state("economy", generation=1)
    before = path.read_bytes()
    stale = _set(client, original)
    assert not stale["ok"] and stale["conflicts"] == [{"project_id": "seed", "reason": "changed"}]
    assert path.read_bytes() == before
    (path.parent / "migrations.json").write_text("{torn")  # a room choice needs only the registry
    cleared = _set(client, _read(client), "")
    assert cleared["updated_count"] == 2 and cleared["unchanged_count"] == 1
    assert [g["expected"] for g in cleared["rooms"]] == [_state(generation=2), _state(generation=1)]
    first, other, blank = json.loads(path.read_bytes())["projects"]
    assert "processing_choice" not in first and "processing_choice_copied" not in first
    assert blank["processing_choice_cleared"] is True
    assert other == json.loads(before)["projects"][1]


def test_lost_commit_reply_is_unconfirmed_and_a_repeat_stays_conditional(client, monkeypatch):
    _seed(client, [{"id": "here", "model_choice": MODEL}])
    rooms, save = _read(client), registry._save

    def lost(*args):
        save(*args)
        raise OSError("synthetic lost response")

    monkeypatch.setattr(registry, "_save", lost)
    result = _post(client, {"action": "set", "rooms": rooms, "processing": "fast"}, 503)
    assert result["saved"] is None
    assert _read(client)[0]["expected"] == _state("fast", generation=1)
    assert _set(client, rooms)["updated_count"] == 0


def test_the_owner_route_requires_access_and_cannot_select_a_legacy_writer(client, monkeypatch):
    from ouroboros.server_auth import NetworkAuthGate

    path = _seed(client, [{"id": "here", "model_choice": MODEL}])
    before = path.read_bytes()
    body = {"action": "set", "rooms": _read(client), "processing": "fast"}
    monkeypatch.setenv("OUROBOROS_NETWORK_PASSWORD", "test-only")
    with TestClient(NetworkAuthGate(client.app), client=("198.51.100.7", 50000)) as remote:
        assert remote.post(BATCH, json=body).status_code == 401
    single = next(route for route in client.app.routes if route.path == SINGLE)
    with TestClient(Starlette(routes=[single])) as old:
        assert old.post(BATCH, json=body).status_code == 404
    assert path.read_bytes() == before


def test_bad_requests_never_write_or_escalate_to_ultrafast(client, monkeypatch):
    path = _seed(client, [{"id": "first", "model_choice": MODEL}, {"id": "last", "model_choice": MODEL}])
    first, last = ({"project_ids": [pid], "profile_scope": SCOPE, "expected": _state()} for pid in ("first", "last"))
    before = path.read_bytes()
    set_request = {"action": "set", "processing": "fast", "rooms": [first, last]}
    bad_requests = [
        {**set_request, "processing": "ultrafast"}, {**set_request, "processing": None},
        {**set_request, "rooms": []}, {**set_request, "rooms": [first, first]},
        {**set_request, "scope": "main_chat"}, {**set_request, "match_model": "something_else"},
        {"action": "restore", "rooms": [first]}, {"action": "restore", "project_ids": "*"},
        {"action": "restore", "rooms": [{**first, "previous": SEED},
                                         {**last, "previous": {**SEED, "processing_choice": "ultrafast"}}]},
        {"action": "restore", "rooms": [{**first, "previous": {**SEED, "processing_choice": ""}}]},
    ]
    for expected in ({"model_choice": {"kind": "model", "model": MODEL["model"]}},
                     {"choice_generation": -1}, {"choice_generation": False}, {"processing_choice_copied": "false"}):
        bad_requests.append({**set_request, "rooms": [first, {**last, "expected": _state(**expected)}]})
    for key in _state():
        partial = _state()
        del partial[key]
        bad_requests.append({**set_request, "rooms": [first, {**last, "expected": partial}]})
    for bad in bad_requests:
        assert _post(client, bad, 400)["saved"] is False
    assert before == path.read_bytes()
    monkeypatch.setenv("OUROBOROS_SETTINGS_SHA256", "0" * 64)
    assert _post(client, set_request, 409)["saved"] is False
    assert before == path.read_bytes()


def test_existing_ultrafast_and_an_ambiguous_registry_never_turn_into_bulk_edits(client):
    rows = [{"id": "first", "model_choice": MODEL}, {"id": "last", "processing_choice": "ultrafast"}]
    path = _seed(client, rows)
    before = path.read_bytes()
    rooms = _read(client)
    result = _set(client, rooms)
    assert result["conflicts"] == [{"project_id": "last", "reason": "ultrafast"}]
    assert result["updated_count"] == 0 and before == path.read_bytes()
    for broken in ({"id": "first"}, {"id": "last", "choice_generation": "0"},
                   {"id": "last", "processing_choice": "unknown"}, {"id": "last", "processing_choice_copied": 1},
                   {"id": "last", "model_choice": {"kind": "rules", "fallback": {"kind": "unknown"}}},
                   {"id": "last", "processing_choice_cleared": "yes"}):
        path = _seed(client, [rows[0], broken])
        before = path.read_bytes()
        refusal = _post(client, {"action": "set", "rooms": rooms, "processing": ""}, 409)
        assert refusal["code"] == "project_choices_unreadable" and refusal["saved"] is False
        assert before == path.read_bytes()


def test_agent_browser_cannot_use_the_owner_batch(monkeypatch):
    from ouroboros import browser_policy

    monkeypatch.setattr(browser_policy, "browser_url_block_reason", lambda *a, **k: "")
    monkeypatch.setattr(browser_policy, "runtime_service_kind", lambda *a: "main")
    request = SimpleNamespace(method="POST", url="http://example.invalid" + BATCH)
    assert "BROWSER_OWNER_CONTROL_BLOCKED" in browser_policy.browser_request_block_reason(
        request, None, restricted=False, runtime_mode="standard")


def test_one_registry_commit_for_a_large_mixed_selection_and_none_for_noops(client, monkeypatch):
    from ouroboros.composer_cognition import update_projects_model_choice

    rows = [{"id": f"room-{n}", "chat_id": 10000 + n, "routing_incarnation": f"{n:032x}",
             "model_choice": MODEL, "model_choice_copied": True,
             **(SEED if n % 2 else {})} for n in range(1400)]
    rows.extend([{"id": "follows"}, {"id": "rules", "model_choice": {"kind": "rules", "fallback": MODEL}},
                 {"id": "closed", "closed": CLOSED}, {"id": "deleting", "lifecycle": registry.PROJECT_DELETING},
                 {"id": "deleted", "lifecycle": registry.PROJECT_TOMBSTONED},
                 {"id": "local", "model_choice": {**MODEL, "use_local": True}}])
    path = _seed(client, rows)
    locks, saves = [], []
    lock, save = registry._file_write_lock, registry._save

    @contextmanager
    def counted_lock(*args):
        locks.append(True)
        with lock(*args):
            yield

    def counted_save(*args):
        saves.append(True)
        return save(*args)

    monkeypatch.setattr(registry, "_file_write_lock", counted_lock)
    monkeypatch.setattr(registry, "_save", counted_save)
    read = _post(client, {"action": "read", "project_ids": "*", "match_model": "vendor/"})
    assert read["following_main_skipped_count"] == read["rules_skipped_count"] == read["closed_skipped_count"] == 1
    assert read["archived_skipped_count"] == 2 and len(read["rooms"]) == 2
    assert not locks and not saves
    result = _set(client, read["rooms"])
    assert result["updated_count"] == 1400 and len(locks) == len(saves) == 1
    assert len(result["rooms"]) == 2 and len(json.dumps(result)) < 24000
    expected = _read(client, match_model="vendor/")
    noop = _set(client, expected)
    assert noop["unchanged_count"] == 1400 and not noop["rooms"] and len(saves) == 1
    assert len(locks) == 2
    restored = _restore(client, result["rooms"])
    assert restored["updated_count"] == 1400 and len(saves) == 2 and len(locks) == 3
    data = json.loads(path.read_bytes())
    assert data["projects"][:1400] == [
        {**r, "choice_generation": 2, **({} if "processing_choice" in r else {"processing_choice_cleared": True})}
        for r in rows[:1400]
    ]
    assert data["projects"][1400:] == rows[1400:]
    moved = update_projects_model_choice(client.app.state.drive_root, "*", {"kind": "main"}, match_model="vendor/")
    assert len(saves) == 3 and len(locks) == 4
    assert moved["updated_count"] == moved["copied_cleared_count"] == 1400
    assert len(moved["before"]) == 2 and len(json.dumps(moved)) < 24000
    assert {pid for group in moved["before"] for pid in group["project_ids"]} == {r["id"] for r in rows[:1400]}
    assert json.loads(path.read_bytes())["projects"][1400:] == rows[1400:]
