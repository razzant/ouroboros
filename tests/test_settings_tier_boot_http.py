"""Owner writes while the first Update boot can still roll back."""

import copy
import json
from threading import Event

import pytest

from ouroboros import config, provider_connections
from ouroboros import settings_tier_boot as boot
from ouroboros.task_results import load_task_result
from tests import test_owner_processing_custody as work
from tests import test_processing_payment_source as roles
from tests import test_processing_tier_choice as main
from tests import test_room_processing_batch as rooms
from tests import test_subagents_fast_settings as agents
from tests._task_settings_helpers import assisted_update as assisted_update
from tests._task_settings_helpers import isolated_runtime  # noqa: F401 -- sealed profile and network

room = main.room
batch_client = rooms.client
_model_host = work._model_host
work_host = work.host
role_client = roles.role_client
old_fast_roles = roles.old_fast_roles
row_client = agents.row_client


@pytest.fixture
def isolated_settings(monkeypatch):
    """Use the same sealed profile for the Settings clients and the boot marker."""
    from ouroboros.gateway import settings

    monkeypatch.setattr(settings, "DATA_DIR", config.DATA_DIR)
    config.reset_runtime_mode_baseline_for_tests()
    yield config.SETTINGS_PATH
    config.reset_runtime_mode_baseline_for_tests()


@pytest.fixture(autouse=True)
def no_marker(monkeypatch):
    from supervisor import update_merge

    monkeypatch.setattr(boot, "_pending", None)
    monkeypatch.setattr(update_merge, "_update_tx_marker_path", lambda: config.DATA_DIR / "update-transaction.json")


def _begin(root):
    owner, source = Event(), "a" * 40
    tx = {"phase": "pending_boot_smoke", "attempt_id": "first", "merge_commit": source}
    boot.begin(root, owner, "valid", tx, source)
    assert boot.preserving(root)
    return owner


def _confirm(owner):
    observed = {"outcome": "applied", "attempt_id": "first", "commit": "a" * 40}
    boot.confirm(owner, {"finalized": True, "observed": observed})
    assert not boot.preserving(config.DATA_DIR)


def _held(response, *, card=False):
    assert response.status_code == 409, response.text
    body = response.json()
    if not card:
        assert body["saved"] is False
    message = body["error"].lower()
    assert "updat" in message and ("retry" in message or "again" in message), body
    assert boot.preserving(config.DATA_DIR)


def _settings_state():
    return (json.loads(config.SETTINGS_PATH.read_bytes()),
            provider_connections.recorded_role_fast(provider_connections.settings_snapshot()))


@pytest.mark.parametrize("tier", ["fast", "ultrafast"])
def test_main_tier_waits_for_update(room, tier):
    root, client = room
    owner = _begin(root)
    assert main._main_tier(client, "economy").status_code == 200
    shown = main._binding()
    before = _settings_state()
    assert json.loads(before[0][main.ROLES])["main"] == "economy"
    _held(main._main_tier(client, tier, shown))
    assert _settings_state() == before
    _confirm(owner)
    saved = main._main_tier(client, tier, shown)
    assert saved.status_code == 200, saved.text
    assert main.processing_tiers(main._saved())["main"] == tier
    assert _settings_state()[1]["main"]


@pytest.mark.parametrize("tier", ["fast", "ultrafast"])
def test_main_chat_tier_waits_for_update(room, tier):
    root, client = room
    owner = _begin(root)
    assert main._room_pick(client, "standard").status_code == 200
    before = _settings_state()
    assert before[0][main.MAIN_CHAT_TIER] == "standard"
    body = {**main.MAIN_CHAT, "processing": tier, "if_target": main._shown(client)["processing_target"]}
    if tier == "ultrafast":
        body["confirmed"] = main._asked()
    _held(client.post(main.CHAT_PROCESSING, json=body))
    assert _settings_state() == before
    _confirm(owner)
    saved = client.post(main.CHAT_PROCESSING, json=body)
    assert saved.status_code == 200, saved.text
    assert main._saved()[main.MAIN_CHAT_TIER].startswith(tier + "@")


@pytest.mark.parametrize("row", ["light", "fallback:0"])
def test_role_bind_waits_for_update(old_fast_roles, role_client, row):
    read, request = old_fast_roles
    owner = _begin(config.DATA_DIR)
    assert role_client.post("/api/settings", json={"TOTAL_BUDGET": 21}).status_code == 200
    meta = read()
    assert row in meta["role_fast_withheld"]
    url, body = request(row, meta)
    before = _settings_state()
    tiers = json.loads(before[0][main.ROLES])
    assert tiers["light"] == tiers["fallback"][0] == "fast"
    _held(role_client.post(url, json=body))
    assert _settings_state() == before
    assert read()["fast_bind_ids"] == meta["fast_bind_ids"]
    _confirm(owner)
    saved = role_client.post(url, json=body)
    assert saved.status_code == 200, saved.text
    assert read()["fast_bind_ids"]["roles"] == {row: body["fast_bind_id"]}


@pytest.mark.parametrize("agent", ["helper", "reviewer"])
def test_agent_pick_or_bind_keeps_literal_standard_until_update(row_client, agent):
    client, path, app = row_client
    app.state.bind_host = "127.0.0.1"
    stored = json.loads(path.read_bytes())
    roster = json.loads(stored[agents.ROSTER])
    reviewer, helper = roster["items"]
    reviewer.update(route={"kind": "api_model", "target_id": "claudexor::codex=review"}, processing_preference="fast")
    helper.update(route={"kind": "agent_session", "target_id": "codex=help"}, processing_preference="standard")
    stored[agents.ROSTER] = agents.normalize_configured_subagents(roster)[1]
    path.write_text(json.dumps(stored), encoding="utf-8")
    owner = _begin(config.DATA_DIR)
    assert client.post("/api/settings", json={"TOTAL_BUDGET": 33}).status_code == 200
    before = _settings_state()
    assert before[0]["TOTAL_BUDGET"] == 33
    catalog = json.loads(before[0][agents.ROSTER])
    assert [r["processing_preference"] for r in catalog["items"]] == ["fast", "standard"]
    versions, token = agents._versions(client)
    body = {"agent_fast": agent, "if_unchanged": {agents.ROSTER: token}}
    if agent == "helper":
        catalog["items"][1]["processing_preference"] = "fast"
        url = "/api/settings"
        body[agents.ROSTER] = catalog
    else:
        url = main.MODELS
        body.update(settings={agents.ROSTER: catalog}, fast_bind_id="b" * 32)
    _held(client.post(url, json=body))
    assert _settings_state() == before and agents._versions(client) == (versions, token)
    _confirm(owner)
    saved = client.post(url, json=body)
    assert saved.status_code == 200, saved.text
    assert agents._read(client)[0][agent] == "active"
    if agent == "reviewer":
        doc = client.get("/api/settings").json()
        assert doc["_meta"]["fast_bind_ids"]["agents"] == {agent: body["fast_bind_id"]}
        assert json.loads(_settings_state()[0][agents.ROSTER])["items"][1]["processing_preference"] == "standard"


@pytest.mark.parametrize("edit", ["program", "pinned_account", "literal_fast", "same_program"])
def test_legacy_session_tier_at_boot_uses_its_real_payer(row_client, edit):
    client, path, app = row_client
    app.state.bind_host = "127.0.0.1"
    stored = json.loads(path.read_bytes())
    roster = json.loads(stored[agents.ROSTER])
    helper = roster["items"][1]
    helper.update(route={"kind": "agent_session", "target_id": "codex=help"},
                  processing_preference="standard" if edit == "literal_fast" else "fast")
    stored[agents.ROSTER] = agents.normalize_configured_subagents(roster)[1]
    path.write_text(json.dumps(stored), encoding="utf-8")
    owner = _begin(config.DATA_DIR)
    if edit == "program":
        helper["route"]["target_id"] = "claude=other"
    elif edit == "pinned_account":
        helper["route"]["credential_profile_id"] = "fixture-other"
    elif edit == "literal_fast":
        helper["processing_preference"] = "fast"
    else:
        helper["route"]["target_id"] = "codex=other"

    before = _settings_state()
    reply = client.post("/api/settings", json={agents.ROSTER: roster})
    if edit != "same_program":
        _held(reply)
        assert _settings_state() == before
        _confirm(owner)
        reply = client.post("/api/settings", json={agents.ROSTER: roster})
    assert reply.status_code == 200, reply.text
    saved = json.loads(_settings_state()[0][agents.ROSTER])["items"][1]
    assert saved["route"]["target_id"] == helper["route"]["target_id"]
    assert saved["processing_preference"] == "fast"


def test_legacy_fast_checks_default_for_delegation_but_not_an_explicit_local_agent(row_client):
    from ouroboros.remote_placement import _assignments, assignment_facets, processing_recipient

    client, path, app = row_client
    app.state.bind_host = "127.0.0.1"
    stored = json.loads(path.read_bytes())
    roster = json.loads(stored[agents.ROSTER])
    helper = roster["items"][1]
    helper.update(route={"kind": "agent_session", "target_id": "codex=help"}, processing_preference="fast")
    stored.update({agents.ROSTER: agents.normalize_configured_subagents(roster)[1],
                   "OUROBOROS_ENGINE_CONNECTIONS": [{"name": "desk", "ssh_host": "desk.invalid", "trusted": True}],
                   "OUROBOROS_ENGINE_TRUST": {"desk": {"store": "11111111-2222-4333-8444-555555555555", "principal": "uid:1001"}}})
    path.write_text(json.dumps(stored), encoding="utf-8")
    _begin(config.DATA_DIR)
    key = "OUROBOROS_NEW_SESSIONS_COMPUTER"
    settings = {**stored, key: "desk"}
    assert processing_recipient("desk", settings)
    route = _assignments(stored)["helper"].row.route
    assert assignment_facets("helper", route, settings, review=False)["engine"] == "desk"
    assert not assignment_facets("helper", route, settings, review=True).get("engine")
    before = path.read_bytes()
    _held(client.post("/api/settings", json={key: "desk"}))
    assert path.read_bytes() == before
    ok = client.post("/api/settings", json={key: "desk", "OUROBOROS_SUBAGENT_COMPUTERS": {"helper": "local"}})
    assert ok.status_code == 200, ok.text
    assert json.loads(path.read_bytes())[key] == "desk"


def test_api_decommission_does_not_expose_an_environment_replacement(row_client, monkeypatch):
    client, path, _app = row_client
    saved = json.loads(path.read_bytes())
    saved["OPENAI_API_KEY"] = "fixture-old"
    path.write_text(json.dumps(saved), encoding="utf-8")
    _begin(config.DATA_DIR)
    with monkeypatch.context() as env:
        env.setenv("OPENAI_API_KEY", "fixture-launch")
        before = path.read_bytes()
        _held(client.post("/api/settings", json={"OPENAI_API_KEY": ""}))
        assert path.read_bytes() == before
    closed = client.post("/api/settings", json={"OPENAI_API_KEY": ""})
    assert closed.status_code == 200, closed.text
    assert not json.loads(path.read_bytes()).get("OPENAI_API_KEY")


@pytest.mark.parametrize("action", ["fast", "ultrafast", "set", "bind"])
def test_project_acceleration_waits_for_update(batch_client, action):
    client = batch_client
    owner = _begin(config.DATA_DIR)
    old = "fast" if action == "bind" else "economy"
    path = rooms._seed(client, [{"id": "one", "model_choice": rooms.SUBSCRIPTION, "processing_choice": old}])
    if action in ("fast", "ultrafast"):
        [project] = client.get("/api/projects?id=one").json()["projects"]
        url = rooms.SINGLE
        body = {"project_id": "one", "processing": action, "if_target": project["processing_target"]}
    else:
        url = rooms.BATCH
        body = {"action": action, "rooms": rooms._read(client)}
        if action == "set":
            body["processing"] = "fast"
    before = path.read_bytes()
    _held(client.post(url, json=body))
    assert path.read_bytes() == before
    _confirm(owner)
    if action == "bind":
        stale = {**body, "rooms": [{**body["rooms"][0], "profile_scope": "b" * 16}]}
        assert rooms._post(client, stale, 409)["code"] == "profile_scope_changed"
        assert path.read_bytes() == before
    saved = client.post(url, json=body)
    assert saved.status_code == 200 and saved.json()["ok"], saved.text
    [row] = json.loads(path.read_bytes())["projects"]
    assert row["processing_accelerated"]["tier"] == body.get("processing", "fast")
    assert row["processing_accelerated"]["chosen_on"] == [rooms.SUBSCRIPTION["model"], False]


@pytest.mark.parametrize("action", ["fast", "ultrafast", "bind"])
def test_work_acceleration_waits_for_update(work_host, action):
    root = work_host[0]
    owner = _begin(root)
    if action == "bind":
        task = work.queued(work_host, _attempt=1, task_attempt=1, metadata=work._legacy_work())
        body = {"processing": "fast", "bind_existing": True, "if_current": work._codex_condition()}
    else:
        task = work.queued(work_host, metadata={"lead": {"source": "main"}, "processing": work.ROOM_ECONOMY.copy()})
        body = {"processing": action, "if_target": work._token(work.A)}
    before, durable = copy.deepcopy(task), load_task_result(root, "work")
    _held(work.act(work_host, "processing", **body), card=True)
    assert task == before and load_task_result(root, "work") == durable
    _confirm(owner)
    saved = work.act(work_host, "processing", **body)
    assert saved.status_code == 200, saved.text
    choice = load_task_result(root, "work")["metadata"]["processing"]
    assert choice == task["metadata"]["processing"]
    assert choice["bound_tier"] == body["processing"]
    assert choice["chosen_on"] == [work.CODEX if action == "bind" else work.A, False]


@pytest.mark.parametrize("bulk", [False, True])
def test_model_only_edit_cannot_hide_flat_room_fast_during_first_update(batch_client, bulk):
    from ouroboros.composer_cognition import update_projects_model_choice

    client = batch_client
    root = client.app.state.drive_root
    path = rooms._seed(client, [
        {"id": "one", "model_choice": rooms.SUBSCRIPTION, "processing_choice": "fast"},
        {"id": "two", "model_choice": rooms.SUBSCRIPTION, "processing_choice": "fast", "processing_choice_copied": True},
    ])
    owner = _begin(config.DATA_DIR)
    path_only = {"kind": "model", "model": "claudexor::codex=another", "use_local": False}
    reselected = client.post(main.CHAT_MODEL, json={"project_id": "one", **rooms.SUBSCRIPTION})
    assert reselected.status_code == 200, reselected.text
    assert json.loads(path.read_bytes())["projects"][0]["processing_choice"] == "fast"
    before = path.read_bytes()
    if bulk:
        with pytest.raises(boot.ProcessingUpdatePending):
            update_projects_model_choice(root, ["two", "one"], path_only)
    else:
        _held(client.post(main.CHAT_MODEL, json={"project_id": "one", **path_only}))
    assert path.read_bytes() == before
    assert client.post(main.CHAT_MODEL, json={"project_id": "two", **path_only}).status_code == 200
    assert not json.loads(path.read_bytes())["projects"][1].get("processing_choice")
    _confirm(owner)
    assert client.post(main.CHAT_MODEL, json={"project_id": "one", **path_only}).status_code == 200
    assert json.loads(path.read_bytes())["projects"][0]["processing_accelerated"]["tier"] == "fast"


def test_capability_ack_during_update(batch_client):
    _begin(config.DATA_DIR)
    before = _settings_state()
    ack = batch_client.post("/api/owner/capability-ack", json={
        "provider": "openrouter", "model": "vendor/acked", "max_output_tokens": 2048})
    assert ack.status_code == 200 and ack.json()["ack"]["max_output_tokens"] == 2048, ack.text
    assert _settings_state() == before and boot.preserving(config.DATA_DIR)


def test_model_only_edit_with_flat_work_fast_waits_when_the_payer_changes(work_host):
    root = work_host[0]
    owner = _begin(root)
    task = work.queued(work_host, metadata=work._legacy_work())
    durable, mirror = load_task_result(root, "work"), copy.deepcopy(task)
    moved = {"model": work.A, "use_local": False}
    _held(work.act(work_host, "set", **moved), card=True)
    assert load_task_result(root, "work") == durable and task == mirror
    _confirm(owner)
    saved = work.act(work_host, "set", **moved)
    assert saved.status_code == 200, saved.text
    assert load_task_result(root, "work")["metadata"]["lead"]["model"] == work.A


# The edits that would lend an older Fast to a payer nobody chose, and the name that connection has in Settings.
PAYER_EDITS = {"legacy-key": "OpenAI", "new-fallback": "OpenAI", "room-only-key": "OpenAI",
               "room-only-address": "OpenAI-compatible endpoint · studio"}


def _payer_edit(path, change):
    """Leave a document in the older spelling and return the Settings body of one such edit."""
    stored = json.loads(path.read_bytes())
    roster = json.loads(stored[agents.ROSTER])
    roster["items"][0].update(route={"kind": "api_model", "target_id": "openai::gpt-5.2"},
                               processing_preference="fast" if change == "legacy-key" else "economy")
    roster["items"][1]["processing_preference"] = "economy"
    stored.update({agents.ROSTER: agents.normalize_configured_subagents(roster)[1],
                   "OUROBOROS_MODEL_FALLBACKS": "claudexor::codex=spare", "OPENAI_API_KEY": "fixture-before",
                   "OUROBOROS_CONNECTIONS": [{"kind": "openai-compatible", "name": "studio", "api_key": "fixture-key",
                                              "base_url": "https://studio.example/v1"}]})
    path.write_text(json.dumps(stored), encoding="utf-8")
    if change == "room-only-address":
        return {"OUROBOROS_CONNECTIONS": [{**stored["OUROBOROS_CONNECTIONS"][0],
                                           "base_url": "https://replacement.example/v1"}]}
    if change == "new-fallback":
        return {"OUROBOROS_MODEL_FALLBACKS": "openai::gpt-5.2"}
    return {"OPENAI_API_KEY": "fixture-after"}


@pytest.mark.parametrize("change", PAYER_EDITS)
def test_early_settings_save_cannot_expose_flat_fast_to_new_payer(row_client, change):
    client, path, _app = row_client
    modified = _payer_edit(path, change)
    owner = _begin(config.DATA_DIR)
    budget = client.post("/api/settings", json={"TOTAL_BUDGET": 33})
    assert budget.status_code == 200, budget.text
    before = path.read_bytes()
    _held(client.post("/api/settings", json=modified))
    assert path.read_bytes() == before
    _confirm(owner)
    saved = client.post("/api/settings", json=modified)
    assert saved.status_code == 200, saved.text
    assert json.loads(json.loads(path.read_bytes())[agents.ROSTER])["items"][1]["processing_preference"] == "economy"


@pytest.mark.parametrize("marker", ["absent", "other-profile"])
def test_no_hold_outside_the_updating_profile(room, marker):
    root, client = room
    if marker == "other-profile":
        _begin(root / "other")
    assert not boot.preserving(root)
    assert main._main_tier(client, "fast", main._binding()).status_code == 200
    assert _settings_state()[1]["main"]


@pytest.mark.parametrize("phase,compatible,held", [
    ("pending_boot_smoke", True, True), ("assisted_resolution", True, False),
    ("assisted_resolution", False, True), ("committing_assisted", False, True),
])
def test_first_settings_save_with_env_credentials_respects_the_reader_being_restored(row_client, monkeypatch, phase, compatible, held):
    from supervisor import git_ops

    client, path, _app = row_client
    path.unlink()
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-launch")
    monkeypatch.setattr(git_ops, "current_drive_root", lambda: config.DATA_DIR)
    monkeypatch.setattr(boot, "_previous_reader_binds_tiers", lambda _repo, _revision, **_kw: compatible)
    monkeypatch.setattr(boot, "read_marker", lambda: ("valid", {"phase": phase, "pre_update_sha": "a" * 40}))
    changed = client.post("/api/settings", json={"OPENAI_API_KEY": "fixture-disk"})
    if held:
        _held(changed)
        assert not path.exists()
        ordinary = client.post("/api/settings", json={"TOTAL_BUDGET": 33})
        assert ordinary.status_code == 200, ordinary.text
        assert "OPENAI_API_KEY" not in json.loads(path.read_bytes())
    else:
        assert changed.status_code == 200, changed.text
        assert json.loads(path.read_bytes())["OPENAI_API_KEY"] == "fixture-disk"


def test_same_connection_model_change_cannot_move_legacy_flat_work_ultrafast(work_host):
    root = work_host[0]
    owner = _begin(root)
    metadata = work._legacy_work()
    metadata["processing"]["tier"] = "ultrafast"
    work.queued(work_host, metadata=metadata)
    original = load_task_result(root, "work")
    model = metadata["lead"]["model"]
    target = {"model": model + "-other", "use_local": False}
    _held(work.act(work_host, "set", **target), card=True)
    assert load_task_result(root, "work") == original
    _confirm(owner)
    assert work.act(work_host, "set", **target).status_code == 200


@pytest.mark.parametrize("started_after_restart", [True, False])
def test_rollback_restart_handoff_uses_boot_order_not_head_for_key_save(row_client, monkeypatch, started_after_restart):
    from ouroboros import server_process
    from supervisor import git_ops

    client, path, _app = row_client
    old, candidate = "a" * 40, "b" * 40
    stored = json.loads(path.read_bytes())
    path.write_text(json.dumps({**stored, "OPENAI_API_KEY": "fixture-before"}), encoding="utf-8")
    prior = path.read_bytes()
    monkeypatch.setattr(git_ops, "current_drive_root", lambda: config.DATA_DIR)
    monkeypatch.setattr(server_process, "server_source_baseline", lambda: old)
    handoff = {
        "phase": "marker_cleanup_retry", "gate_blocked_reason": "rollback_restart_pending",
        "pre_update_sha": old, "merge_commit": candidate,
    }
    if started_after_restart:
        boot.begin(config.DATA_DIR, Event(), "valid", handoff, old)
    else:
        # A resolver may have imported the uncommitted merge with unchanged HEAD.
        boot.begin(config.DATA_DIR, Event(), "valid", {**handoff, "phase": "committing_assisted"}, old)
    monkeypatch.setattr(boot, "read_marker", lambda: ("valid", handoff))
    reply = client.post("/api/settings", json={"OPENAI_API_KEY": "fixture-after"})
    _held(reply)
    assert path.read_bytes() == prior
    if started_after_restart:
        # Only the restored boot removes the completed rollback marker.
        monkeypatch.setattr(boot, "read_marker", lambda: ("absent", {}))
        reply = client.post("/api/settings", json={"OPENAI_API_KEY": "fixture-after"})
        assert reply.status_code == 200, reply.text
        assert json.loads(path.read_bytes())["OPENAI_API_KEY"] == "fixture-after"


KEY = {"OPENROUTER_API_KEY": "synthetic-next"}  # the access that an unfinished assisted Update may be waiting for


def _save(client, body, token=None):
    return client.post("/api/settings", json=body if token is None else {**body, boot.RECOVERY_FIELD: token})


def _offered(response, name="OpenRouter"):
    """Asked, not saved: which connection and what it can cost, with a one-shot answer and nothing the edit holds."""
    assert response.status_code == 409, response.text
    offer = response.json()
    assert offer.keys() == {"error", "saved", "code", "message", boot.RECOVERY_FIELD}
    assert (offer["saved"], offer["code"]) == (False, boot.RECOVERY_CODE) and offer["error"]
    assert name in offer["message"] and "Fast" in offer["message"] and "charge more" in offer["message"]
    assert "fixture" not in response.text and "synthetic" not in response.text
    return offer[boot.RECOVERY_FIELD]


def _pending(response):
    """Exactly the refusal every client already knows: there is nothing in it to confirm."""
    _held(response)
    assert response.json() == {"error": boot.RETRY, "saved": False, "code": boot.CODE}


def _late(response):
    """An answer with no question left to it: refused before any write, with nothing in it to confirm."""
    assert response.status_code == 409, response.text
    assert response.json() == {"error": boot.LATE_ANSWER, "saved": False, "code": boot.CODE}


def _files():
    """The settings and the record of their connections: a question leaves both byte for byte."""
    record = config.DATA_DIR / "state" / "connection_revisions.json"
    return config.SETTINGS_PATH.read_bytes(), record.read_bytes() if record.exists() else None


@pytest.mark.parametrize("change", PAYER_EDITS)
def test_unfinished_assisted_update_saves_only_the_provider_change_its_owner_answered(row_client, assisted_update, change):
    client, path, _app = row_client
    edit, name = _payer_edit(path, change), PAYER_EDITS[change]
    assert _save(client, {"TOTAL_BUDGET": 33}).status_code == 200  # an unrelated save is never asked about
    before = _files()
    token = _offered(_save(client, edit), name)
    # A general confirmation, a guess and the answer to another change are not this answer.
    assert _offered(_save(client, {**edit, "confirmed": True}), name) != token
    assert _offered(_save(client, edit, "0" * 32), name) == token
    assert _offered(_save(client, {**edit, "TOTAL_BUDGET": 34}, token), name) != token
    assert _files() == before and "fixture" not in repr(boot._recoveries)  # memory holds no key either

    saved = _save(client, edit, token)
    assert saved.status_code == 200, saved.text
    document = json.loads(path.read_bytes())
    if change == "room-only-address":
        [row] = provider_connections.connection_rows(document["OUROBOROS_CONNECTIONS"])
        assert row["base_url"] == edit["OUROBOROS_CONNECTIONS"][0]["base_url"]
    else:
        assert edit.items() <= document.items()
    assert document["TOTAL_BUDGET"] == 33
    if change == "legacy-key":  # the agent's older Fast stays spelled as it was, and gains no proof
        assert json.loads(document[agents.ROSTER])["items"][0]["processing_preference"] == "fast"
        assert agents.AGENT_FAST not in document
    for kept in (saved.text, path.read_text(encoding="utf-8")):
        assert token not in kept and boot.RECOVERY_FIELD not in kept.lower()
    path.write_bytes(before[0])
    assert _offered(_save(client, edit, token), name) != token  # it was good for one save


def test_a_read_token_guards_the_answered_save_and_never_answers_for_it(row_client, assisted_update):
    client, path, app = row_client
    app.state.bind_host = "127.0.0.1"
    before = path.read_bytes()
    stale = _save(client, {**KEY, "if_unchanged": {"TOTAL_BUDGET": "stale"}})
    assert (stale.status_code, stale.json()["code"]) == (409, "settings_changed_elsewhere"), stale.text
    assert boot.RECOVERY_FIELD not in stale.json()
    guarded = {**KEY, "if_unchanged": {agents.ROSTER: agents._versions(client)[1]}}
    token = _offered(_save(client, guarded))
    assert path.read_bytes() == before
    assert _save(client, guarded, token).status_code == 200


def test_an_answered_key_keeps_the_old_tier_spelling_without_its_fast(row_client, assisted_update):
    from supervisor import update_merge

    client, path, app = row_client
    app.state.bind_host = "127.0.0.1"
    stored = {**json.loads(path.read_bytes()), main.ROLES: json.dumps({"main": "fast"})}
    path.write_text(json.dumps(stored), encoding="utf-8")
    revisions = provider_connections.plan_connection_revisions(None, {}, stored)["after"]
    proof = provider_connections.fast_payer((stored["OUROBOROS_MODEL"], False), revisions=revisions,
                                            settings=stored, document=stored)
    provider_connections.record_connection_revisions(stored, revisions, role_fast={"main": proof},
                                                     payload=path.read_bytes())

    def fast():
        """Main's tier as spelled on disk, and whether this version would use it."""
        document, proofs = _settings_state()
        withheld = client.get("/api/settings").json()["_meta"]["role_fast_withheld"]
        assert ("main" in proofs) is ("main" not in withheld)
        return json.loads(document[main.ROLES])["main"], "main" in proofs

    assert proof and fast() == ("fast", True)
    assert _save(client, KEY, _offered(_save(client, KEY))).status_code == 200
    assert fast() == ("fast", False)
    # Once no older version can return, the word is respelled and still means nothing on the new key.
    update_merge._update_tx_marker_path().unlink()
    assert _save(client, {"TOTAL_BUDGET": 34}).status_code == 200
    assert fast() == (None, False) and _settings_state()[0]["_role_acceleration"] == {"main": "fast"}


LANDED = "d" * 40


@pytest.mark.parametrize("marker,asks", [
    ({"phase": "materializing_assisted"}, True),
    ({"phase": "committing_assisted"}, True),
    ({"phase": "committing_assisted", "head": LANDED}, False),  # the commit is there before its marker says so
    ({"phase": "committing_assisted", "merge_commit": LANDED}, False),
    ({"phase": "committing_assisted", "postcommit_resume": {"stage": "smoke"}}, False),
    ({"phase": "pending_boot_smoke", "merge_commit": LANDED}, False),
    ({"phase": "rolling_back"}, False),
    ({"phase": "marker_cleanup_retry", "gate_blocked_reason": "rollback_restart_pending"}, False),
    ({"assisted_recovery_hold": "orphan_rollback_pending"}, False),
    ({"assisted_recovery_hold": "git_unverified"}, False),
    ({"attempt_id": ""}, False),
    ({"pre_update_sha": "unknown"}, False),
    ({"_schema_version": 99}, False),
    ("{", False),
])
def test_only_an_assisted_update_without_a_commit_asks(row_client, assisted_update, marker, asks):
    from supervisor import update_merge

    client, path, _app = row_client
    if isinstance(marker, dict):
        assisted_update(**marker)
    else:
        update_merge._update_tx_marker_path().write_text(marker, encoding="utf-8")
    before = path.read_bytes()
    (_offered if asks else _pending)(_save(client, KEY))
    assert path.read_bytes() == before


def test_an_answer_belongs_to_its_attempt_and_previous_commit(row_client, assisted_update):
    client, path, _app = row_client
    before = path.read_bytes()
    token = _offered(_save(client, KEY))
    for marker in ({"attempt_id": "second"}, {"pre_update_sha": "e" * 40, "head": "e" * 40}):
        assisted_update(**marker)
        assert _offered(_save(client, KEY, token)) != token
    assisted_update(phase="committing_assisted", head=LANDED)
    _pending(_save(client, KEY, token))
    assert path.read_bytes() == before
    assisted_update(phase="committing_assisted")  # the same attempt a phase later, still without its commit
    assert _save(client, KEY, token).status_code == 200


@pytest.mark.parametrize("waiting,same_update,asks", [
    ("assisted_provider", True, True), ("assisted_dispatch", True, False), ("assisted_dispatch", False, True)])
def test_the_boots_own_wait_says_whether_a_provider_is_missing(row_client, assisted_update, waiting, same_update, asks):
    from ouroboros.gateway import update_progress
    from supervisor.update_recovery import assisted_hold_identity

    client, _path, _app = row_client
    # A hold that an interrupted boot left does not hide what this one is waiting for.
    left = {"assisted_recovery_hold": "projection_pending"} if waiting == "assisted_provider" else {}
    transaction = assisted_update(**left)
    stop = Event()
    update_progress.finalizer_started(stop)
    bound = assisted_hold_identity(transaction if same_update else {**transaction, "attempt_id": "earlier"})
    assert update_progress.defer_boot(stop.is_set, assisted_wait=(waiting, bound), body_stop=stop)
    (_offered if asks else _pending)(_save(client, KEY))


@pytest.mark.parametrize("row", ["helper", "role"])
def test_a_provider_change_cannot_bring_new_fast_with_it(row_client, assisted_update, row):
    client, path, _app = row_client
    before = path.read_bytes()
    if row == "role":
        addition = {main.ROLES: {"vision": "fast"}}
    else:
        roster = json.loads(json.loads(before)[agents.ROSTER])
        roster["items"][1]["processing_preference"] = "fast"
        addition = {agents.ROSTER: roster}
    _pending(_save(client, {**KEY, **addition}))
    assert path.read_bytes() == before


def _older_fast(path):
    """Fast as an earlier version spelled it, on Vision and on one agent. Returns the roster to edit."""
    stored = json.loads(path.read_bytes())
    roster = json.loads(stored[agents.ROSTER])
    roster["items"][1]["processing_preference"] = "fast"
    stored.update({main.ROLES: json.dumps({"vision": "fast"}), "OPENAI_API_KEY": "fixture-old",
                   agents.ROSTER: agents.normalize_configured_subagents(roster)[1]})
    path.write_text(json.dumps(stored), encoding="utf-8")
    return roster


@pytest.mark.parametrize("change", ["role lowered", "role reset", "agent lowered", "agent moved", "agent removed"])
def test_a_provider_question_covers_no_tier_and_no_accelerated_agent(row_client, assisted_update, change):
    """Either change is an ordinary save of its own. Together, the question would name only the provider."""
    client, path, _app = row_client
    roster = _older_fast(path)
    if change.startswith("role"):
        edit = {main.ROLES: {"vision": "economy" if change == "role lowered" else ""}}
    else:
        if change == "agent lowered":
            roster["items"][1]["processing_preference"] = "standard"
        elif change == "agent moved":
            roster["items"][1]["route"]["target_id"] = "openai/other"
        else:
            roster["items"].pop()
        edit = {agents.ROSTER: roster}
    before = _files()
    token = _offered(_save(client, KEY))
    for answer in (None, token):
        _pending(_save(client, {**KEY, **edit}, answer))
    assert _files() == before
    alone = _save(client, edit)
    assert alone.status_code == 200, alone.text
    _offered(_save(client, KEY))


@pytest.mark.parametrize("beside", ["same tiers sent back", "role moved to another provider"])
def test_a_tier_nobody_picked_does_not_block_the_provider_question(row_client, assisted_update, beside):
    client, path, _app = row_client
    _older_fast(path)
    moved = beside != "same tiers sent back"
    edit = {**KEY, **({"OUROBOROS_MODEL_VISION": "openai::gpt-5.2"} if moved else {main.ROLES: {"vision": "fast"}})}
    saved = _save(client, edit, _offered(_save(client, edit)))
    assert saved.status_code == 200, saved.text
    document = json.loads(path.read_bytes())
    # The writer always ends a Fast whose role now pays elsewhere; the other keeps its older spelling.
    assert (json.loads(document[main.ROLES]).get("vision") or "") == ("" if moved else "fast")
    assert not document.get("_role_acceleration")


@pytest.mark.parametrize("change", ["unrelated budget", "recovery key"])
def test_an_implicit_main_chat_fast_needs_no_new_disk_choice(row_client, assisted_update, change):
    client, path, _app = row_client
    original = {"OUROBOROS_PROCESSING_PREFERENCE": "fast", "OUROBOROS_MAIN_CHAT_MODEL": "openai/gpt-5.6-luna"}
    path.write_text(json.dumps(original), encoding="utf-8")
    if change == "recovery key":
        before = _files()
        offered = _offered(_save(client, KEY))
        assert _files() == before
        response = _save(client, KEY, offered)
    else:
        response = _save(client, {"TOTAL_BUDGET": 35})
    assert response.status_code == 200, response.text
    saved = json.loads(path.read_bytes())
    assert all(saved.get(key) == value for key, value in original.items())
    assert "OUROBOROS_MAIN_CHAT_PROCESSING" not in saved
    assert not saved.get("_role_acceleration")


@pytest.mark.parametrize("since", ["the update ended", "the previous version proved compatible", "another change"])
def test_an_answer_without_its_question_never_becomes_an_ordinary_save(row_client, assisted_update, monkeypatch, since):
    from ouroboros import git_observation
    from supervisor import update_merge

    client, _path, _app = row_client
    before, edit = _files(), KEY
    token = _offered(_save(client, KEY))
    if since == "the update ended":
        update_merge._update_tx_marker_path().unlink()
    elif since == "another change":
        edit = {"TOTAL_BUDGET": 33}  # inside the same unfinished Update, and nothing to ask about
    else:
        manifest = json.dumps({"version": 1, "reads": sorted(boot._BOUND_TIER_READS)}).encode()
        monkeypatch.setattr(git_observation, "read_target_files",
                            lambda _repo, _commit, paths: dict.fromkeys(paths, manifest))
        monkeypatch.setattr(boot, "_reader_cache", {})
    for answer in (token, "0" * 32, "", None):  # the field itself is an answer, whatever it holds
        _late(client.post("/api/settings", json={**edit, boot.RECOVERY_FIELD: answer}))
    assert _files() == before
    assert _save(client, edit).status_code == 200


def test_the_question_comes_before_the_receipts_and_rooms_a_save_keeps(row_client, assisted_update, monkeypatch):
    from ouroboros import composer_cognition, review_pool_receipts

    client, _path, _app = row_client
    kept = []

    def noted(module, name):
        real = getattr(module, name)
        monkeypatch.setattr(module, name, lambda *args, **kwargs: (kept.append(name), real(*args, **kwargs))[1])

    noted(review_pool_receipts, "persist_write_receipts")
    noted(composer_cognition, "preserve_project_cognition")
    token = _offered(_save(client, KEY))
    _pending(_save(client, {**KEY, main.ROLES: {"vision": "economy"}}))
    _late(_save(client, {"TOTAL_BUDGET": 33}, token))
    assert kept == []
    assert _save(client, KEY, token).status_code == 200
    assert set(kept) == {"persist_write_receipts", "preserve_project_cognition"}


def test_a_previous_version_that_binds_tiers_needs_no_question(row_client, assisted_update, monkeypatch):
    from ouroboros import git_observation

    client, path, _app = row_client
    manifest = json.dumps({"version": 1, "reads": sorted(boot._BOUND_TIER_READS)}).encode()
    monkeypatch.setattr(git_observation, "read_target_files", lambda _repo, _commit, paths: dict.fromkeys(paths, manifest))
    assert _save(client, KEY).status_code == 200
    assert json.loads(path.read_bytes())["OPENROUTER_API_KEY"] == KEY["OPENROUTER_API_KEY"]


def test_withdrawing_a_provider_is_saved_without_a_question(row_client, assisted_update):
    client, path, _app = row_client
    path.write_text(json.dumps({**json.loads(path.read_bytes()), "OPENAI_API_KEY": "fixture-old"}), encoding="utf-8")
    assert _save(client, {"OPENAI_API_KEY": ""}).status_code == 200
    assert not json.loads(path.read_bytes()).get("OPENAI_API_KEY")


def test_no_other_writer_is_offered_the_question(row_client, assisted_update):
    from ouroboros.gateway.owner_settings import _owner_update_settings

    client, path, _app = row_client
    stored = json.loads(path.read_bytes())
    path.write_text(json.dumps({**stored, "OPENAI_API_KEY": "fixture-before"}), encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(boot.ProcessingUpdatePending) as refused:
        _owner_update_settings(lambda current: {**current, **KEY}, authored_keys=tuple(KEY))
    assert (refused.value.code, refused.value.offer) == (boot.CODE, {})
    _pending(client.post(main.MODELS, json={"settings": {"OUROBOROS_MODEL": "openai::gpt-5.2", "USE_LOCAL_MAIN": False}}))
    assert path.read_bytes() == before
