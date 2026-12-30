"""The Agents editor and a conditional catalogue save choose Fast on a server-verified payment source."""

import json

import pytest

from ouroboros.configured_subagents import SUBAGENTS_SETTING as ROSTER, normalize_configured_subagents
from ouroboros.remote_placement import AGENT_FAST, AGENT_REVISIONS, COMPUTERS_KEY
from tests._settings_http import isolated_settings as isolated_settings, settings_app


@pytest.fixture
def row_client(isolated_settings, monkeypatch):
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from ouroboros import config
    from ouroboros.gateway import safety_settings, settings

    for key in config.SETTINGS_DEFAULTS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(settings, "_unrecognised_review_models", lambda *_: [])
    monkeypatch.setattr("ouroboros.pricing.spend_coverage", lambda *_a, **_k: ([], []))
    rows = [{"subagent_id": key, "recommended_use": key, "review_eligible": key == "reviewer",
             "route": {"kind": "api_model", "target_id": f"openai/{key}"}} for key in ("reviewer", "helper")]
    isolated_settings.write_text(json.dumps({
        "OPENROUTER_API_KEY": "synthetic-router", "OUROBOROS_MODEL": "openai/main",
        ROSTER: normalize_configured_subagents({"enabled": True, "items": rows})[1],
    }), encoding="utf-8")
    config.initialize_runtime_mode_baseline("pro")
    app = settings_app(monkeypatch, isolated_settings)
    app.routes.extend([Route("/api/settings", settings.api_settings_get, methods=["GET"]),
                       Route("/api/owner/safety-model", safety_settings.api_owner_safety_model, methods=["POST"])])
    with TestClient(app) as client:
        yield client, isolated_settings, app


def _read(client):
    response = client.get("/api/settings")
    assert response.status_code == 200 and AGENT_FAST not in response.text
    meta = response.json()["_meta"]
    revision = next(row["revision"] for row in meta["connections"] if row["id"] == "openrouter")
    return meta["available_subagents"]["fast"], {ROSTER: meta["tokens"][ROSTER], "connection": revision}


def _versions(client):
    response = client.get("/api/settings")
    assert response.status_code == 200 and AGENT_REVISIONS not in response.text
    meta = response.json()["_meta"]
    return meta["available_subagents"]["processing_revisions"], meta["tokens"][ROSTER]


@pytest.mark.parametrize("endpoint", ["/api/settings", "/api/owner/safety-model"])
@pytest.mark.parametrize("recorded", [False, True], ids=["first-write", "existing-revisions"])
def test_before_the_first_fast_only_the_api_pick_depends_on_key_history(row_client, endpoint, recorded):
    client, path, _ = row_client
    if recorded:
        assert client.post("/api/settings", json={"TOTAL_BUDGET": 20}).status_code == 200
    stored = json.loads(path.read_bytes())
    catalog = json.loads(stored[ROSTER])
    _, shown = _read(client)
    for key in ("synthetic-replacement", stored["OPENROUTER_API_KEY"]):
        assert client.post("/api/settings", json={"OPENROUTER_API_KEY": key}).status_code == 200
    current = _read(client)[1]["connection"]
    assert current != shown["connection"]  # identical dispatch, different payer revision

    def save(guard, **pick):
        fields = {ROSTER: catalog}
        body = fields if endpoint == "/api/settings" else {"settings": fields}
        return client.post(endpoint, json={**body, "if_unchanged": guard, **pick})

    helper = catalog["items"][1]
    helper["processing_preference"] = "fast"
    before = path.read_bytes()
    refused = save({**shown, "connection": current}, agent_fast="helper")  # the stale roster alone must refuse
    assert (refused.status_code, refused.json()["code"], refused.json()["saved"]) == (409, "settings_changed_elsewhere", False)
    missing = save({ROSTER: shown[ROSTER]}, agent_fast="helper")
    assert missing.status_code == 400 and missing.json()["saved"] is False
    assert path.read_bytes() == before

    helper["processing_preference"] = "economy"
    saved = save({ROSTER: shown[ROSTER]}, agent_processing="helper")
    assert saved.status_code == 200, saved.text
    _, fresh = _read(client)
    assert saved.json()["changes"][ROSTER]["token"] == fresh[ROSTER]
    helper["processing_preference"] = "fast"
    assert save(fresh, agent_fast="helper").status_code == 200
    assert _read(client)[0] == {"helper": "active"}


def test_even_an_unbound_fast_keeps_the_whole_roster_guarded_on_key_change(row_client):
    client, path, _ = row_client
    stored = json.loads(path.read_bytes())
    catalog = json.loads(stored[ROSTER])
    catalog["items"][1]["processing_preference"] = "fast"
    stored[ROSTER] = normalize_configured_subagents(catalog)[1]
    path.write_text(json.dumps(stored), encoding="utf-8")
    status, shown = _read(client)
    assert status == {"helper": "unbound"}
    assert client.post("/api/settings", json={"OPENROUTER_API_KEY": "synthetic-replacement"}).status_code == 200
    before = path.read_bytes()
    catalog["items"][1].pop("processing_preference")
    response = client.post("/api/settings", json={ROSTER: catalog, "if_unchanged": {ROSTER: shown[ROSTER]}})
    assert response.status_code == 409 and response.json()["saved"] is False
    assert path.read_bytes() == before


def test_roster_markers_are_parsed_once_but_never_supply_another_documents_proof(monkeypatch):
    from ouroboros import remote_placement as placement

    rows = [{"subagent_id": key, "processing_preference": ""} for key in ("first", "next")]
    raw = json.dumps({"items": rows})
    choice = {"processing_chosen_on": ["claudexor::codex=sample", False]}
    saved = {ROSTER: raw, AGENT_FAST: dict.fromkeys(("first", "next"), choice)}
    reads, original = [], placement._roster_rows

    def read(value):
        reads.append(value)
        return original(value)

    monkeypatch.setattr(placement, "_roster_rows", read)
    assert placement.agent_fast_choices(saved) == saved[AGENT_FAST]
    assert all(placement.agent_fast_source(saved, key) == choice for key in saved[AGENT_FAST])
    assert not placement.agent_fast_source({**saved, AGENT_FAST: {}}, "first")
    assert reads == [raw]
    draft = {**saved, ROSTER: {"items": rows}}
    assert placement.agent_fast_source(draft, "first") == choice
    del rows[0]["processing_preference"]
    assert not placement.agent_fast_source(draft, "first")


@pytest.mark.parametrize("source,stale", [
    ("saved", False), ("saved", True), ("shadowed", True), ("other-provider", False),
    ("named-shadowed", False), ("launch", False), ("named-launch", True), ("mixed", False),
])
def test_first_agent_fast_save_and_dispatch_agree_on_the_payer(row_client, monkeypatch, source, stale):
    from ouroboros import config, provider_connections as connections
    from ouroboros.llm_routing import resolve_target
    from ouroboros.model_slots import processing_on_target, send_processing_options
    from ouroboros.reviewer_slot_config import catalog_review_row
    from ouroboros.subagent_runtime import run_processing, select_subagent_snapshot

    client, path, _ = row_client
    saved = json.loads(path.read_bytes())
    if stale:
        path.write_text(config.serialize_settings(saved), encoding="utf-8")
        prior = connections.plan_connection_revisions(None, {}, saved)["after"]
        connections.record_connection_revisions(saved, prior)
        assert connections.recorded_revisions(connections.settings_snapshot()) == prior
    monkeypatch.setattr("ouroboros.route_health._session_boot_id", lambda: "a" * 12)
    name, expected_key = "openrouter", "synthetic-router"
    if source in ("launch", "shadowed"):
        monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic-launch")
        if source == "launch":
            del saved["OPENROUTER_API_KEY"]
            expected_key = "synthetic-launch"
    elif source in ("named-launch", "named-shadowed", "other-provider"):
        name = "openrouter@work"
        row = {"kind": "openrouter", "name": "work", "api_key": expected_key}
        if source != "named-launch":
            saved["OUROBOROS_CONNECTIONS"] = [row]
        else:
            expected_key = "synthetic-launch"
        kind = "openai" if source == "other-provider" else "openrouter"
        monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps([{**row, "kind": kind, "api_key": "synthetic-launch"}]))
    elif source == "mixed":
        name = "openai"
        saved["OPENAI_API_KEY"] = expected_key
        monkeypatch.setenv("OPENAI_API_SURFACE", "responses")
    model = name + "::helper"
    catalog = json.loads(saved[ROSTER])
    catalog["items"][1]["route"]["target_id"] = model
    saved[ROSTER] = normalize_configured_subagents(catalog)[1]
    path.write_text(json.dumps(saved), encoding="utf-8")
    assert connections.recorded_revisions(connections.settings_snapshot()) is None
    meta = client.get("/api/settings").json()["_meta"]
    condition = {ROSTER: meta["tokens"][ROSTER],
                 "connection": next(c["revision"] for c in meta["connections"] if c["id"] == name)}
    catalog["items"][1]["processing_preference"] = "fast"
    reply = client.post("/api/settings", json={ROSTER: catalog, "agent_fast": "helper", "if_unchanged": condition})
    assert reply.status_code == 200, reply.text
    assert reply.json()["changes"][ROSTER]["token"] == _versions(client)[1]
    settings = config.load_settings(strict=True)
    actor, _ = select_subagent_snapshot(settings, subagent_id="helper")
    metadata = {"configured_subagent": actor, "delegation_role": "subagent"}
    for boot in ("a", "b"):
        monkeypatch.setattr("ouroboros.route_health._session_boot_id", lambda value=boot: value * 12)
        active = boot == "a" or source not in ("launch", "named-launch", "mixed")
        expected = "fast" if active else ""
        assert _read(client)[0] == {"helper": "active" if active else "held"}
        assert run_processing(actor) == catalog_review_row(settings, "helper").processing_preference == expected
        options = send_processing_options(metadata, model, False, "subagent:helper")
        target = resolve_target(model, require_configured=True)
        assert target["api_key"] == expected_key
        assert bool(options.get("processing_connection")) == active
        assert processing_on_target(target, options["processing_preference"], options.get("processing_connection")) == expected
    if source == "shadowed":
        assert client.post("/api/settings", json={"OPENROUTER_API_KEY": "synthetic-replacement"}).status_code == 200
        assert _read(client)[0] == {"helper": "held"} and not run_processing(actor)
        assert not processing_on_target(resolve_target(model), "fast", options["processing_connection"])


@pytest.mark.parametrize("source,failure", [
    ("saved", "write"), ("saved", "revision"), ("launch", "write"), ("subscription", "write"),
    ("carried", "write"), ("rotated", "write"), ("expired", "write"),
])
def test_agent_fast_reports_a_missing_api_confirmation_after_commit(row_client, monkeypatch, source, failure):
    from ouroboros import provider_connections as connections, utils

    client, path, _ = row_client
    saved = json.loads(path.read_bytes())
    if source in ("launch", "expired"):
        monkeypatch.setattr("ouroboros.route_health._session_boot_id", lambda: "a" * 12)
        monkeypatch.setenv("OPENROUTER_API_KEY", saved.pop("OPENROUTER_API_KEY"))
        path.write_text(json.dumps(saved), encoding="utf-8")
    catalog = json.loads(saved[ROSTER])
    helper = catalog["items"][1]
    helper["processing_preference"] = "fast"
    _, condition = _read(client)
    if source == "subscription":
        helper["route"]["target_id"] = "claudexor::codex=helper"
        condition.pop("connection")
    request = {ROSTER: catalog, "agent_fast": "helper", "if_unchanged": condition}
    if source in ("carried", "rotated", "expired"):
        assert client.post("/api/settings", json=request).status_code == 200
        assert _read(client)[0] == {"helper": "active"}
        if source == "expired":
            monkeypatch.setattr("ouroboros.route_health._session_boot_id", lambda: "b" * 12)
        request = {"OPENROUTER_API_KEY": "synthetic-replacement"} if source == "rotated" else {"TOTAL_BUDGET": 33}
    write = utils.atomic_write_json

    def damage_record(path, payload, *args, **kwargs):
        if path == connections._revisions_path():
            if failure == "write":
                raise OSError("synthetic revision write failure")
            payload = {**payload, "revisions": {}}
        return write(path, payload, *args, **kwargs)

    monkeypatch.setattr(utils, "atomic_write_json", damage_record)
    response = client.post("/api/settings", json=request)
    assert json.loads(path.read_bytes())[AGENT_FAST]["helper"]["choice_id"]
    assert _read(client)[0] == {"helper": "active" if source == "subscription" else "held"}
    if source in ("subscription", "rotated", "expired"):
        assert response.status_code == 200, response.text
    else:
        error = response.json()
        assert response.status_code == 500 and error["saved"] is True
        assert error["status"] == "saved_with_post_commit_error" and error["post_commit_failed"] == "Fast confirmation"


@pytest.mark.parametrize("endpoint", ["/api/settings", "/api/owner/safety-model"])
def test_a_return_to_the_same_agent_tier_is_a_new_choice(row_client, endpoint):
    client, path, _ = row_client
    catalog = json.loads(json.loads(path.read_bytes())[ROSTER])
    helper = catalog["items"][1]

    def save(token, **controls):
        fields = {ROSTER: catalog}
        body = fields if endpoint == "/api/settings" else {"settings": fields}
        return client.post(endpoint, json={**body, "if_unchanged": {ROSTER: token}, **controls})

    versions, token = _versions(client)
    assert versions == {}
    seen = set()

    def choose(tier, **controls):
        nonlocal token
        if tier:
            helper["processing_preference"] = tier
        else:
            helper.pop("processing_preference", None)
        saved = save(token, **controls)
        assert saved.status_code == 200 and not saved.json().get("no_changes"), saved.text
        versions, token = _versions(client)
        assert set(versions) == {"helper"} and versions["helper"] not in seen
        assert token == saved.json()["changes"][ROSTER]["token"]
        seen.add(versions["helper"])
        return token

    first_economy = choose("economy")
    assert save(token).status_code == 200 and _versions(client)[1] == first_economy
    choose("standard")
    choose("economy")
    before = path.read_bytes()
    helper.pop("processing_preference")
    assert save(first_economy).status_code == 409 and path.read_bytes() == before
    choose("economy", agent_processing="helper")
    for tier in ("standard", ""):
        choose(tier)
        choose(tier, agent_processing="helper")
    before = path.read_bytes()
    for invalid in ({"agent_processing": "missing"}, {AGENT_REVISIONS: {}}, {"agent_processing": []}):
        assert save(token, **invalid).status_code == 400
    assert path.read_bytes() == before


def test_assignment_versions_follow_only_the_saved_row_across_writers(row_client):
    from ouroboros import config

    client, path, _ = row_client
    catalog = json.loads(json.loads(path.read_bytes())[ROSTER])
    helper = catalog["items"][1]
    helper.update(route={"kind": "agent_session", "target_id": "codex=helper"}, processing_preference="economy")

    def save(**fields):
        response = client.post("/api/settings", json=fields)
        assert response.status_code == 200, response.text
        return _versions(client)[0]

    initial = save(**{ROSTER: catalog})
    assert set(initial) == {"helper"}
    catalog["items"].reverse()
    assert save(**{ROSTER: catalog}) == save(TOTAL_BUDGET=33) == initial
    placed = save(**{COMPUTERS_KEY: {"helper": "local"}})
    assert set(placed) == {"helper"} and placed != initial
    catalog["items"][1]["processing_preference"] = "standard"
    both = save(**{ROSTER: catalog})
    assert both["helper"] == placed["helper"] and both["reviewer"]
    helper["route"]["target_id"] = "codex=other"
    config.save_settings({**json.loads(path.read_bytes()), ROSTER: normalize_configured_subagents(catalog)[1],
                          AGENT_REVISIONS: initial})
    changed = _versions(client)[0]
    assert changed["reviewer"] == both["reviewer"] and changed["helper"] != both["helper"]
    catalog["items"].remove(helper)
    assert save(**{ROSTER: catalog}) == {"reviewer": both["reviewer"]}
    catalog["items"].append(helper)
    recreated = save(**{ROSTER: catalog})
    assert recreated["helper"] != changed["helper"] and recreated["reviewer"] == both["reviewer"]


@pytest.mark.parametrize("endpoint", ["/api/owner/safety-model", "/api/settings"])
def test_fast_reselection_binds_only_the_named_agent_and_shown_api(row_client, endpoint):
    from ouroboros.provider_connections import live_connection_account

    client, path, _ = row_client
    stored = json.loads(path.read_text(encoding="utf-8"))
    catalog = json.loads(stored[ROSTER])
    for row in catalog["items"]:
        row["processing_preference"] = "fast"
    stored[ROSTER] = normalize_configured_subagents(catalog)[1]
    path.write_text(json.dumps(stored), encoding="utf-8")

    def post(**extra):
        fields = {ROSTER: catalog}
        body = {"settings": fields} if endpoint.startswith("/api/owner/") else fields
        return client.post(endpoint, json={**body, **extra})

    old = {"helper": "unbound", "reviewer": "unbound"}
    assert _read(client)[0] == old
    assert post().status_code == 200  # an ordinary save by an editor that only knows the catalogue
    status, shown = _read(client)
    assert status == old
    before = path.read_bytes()
    for attempt in (
        post(agent_fast="helper"),
        post(agent_fast="helper", if_unchanged={ROSTER: shown[ROSTER]}),
        post(agent_fast="helper", if_unchanged=shown, **{AGENT_FAST: {"helper": {"processing_connection": "forged"}}}),
        post(agent_processing="helper", if_unchanged=shown),
        post(agent_fast="missing", if_unchanged=shown),
    ):
        assert attempt.status_code == 400, attempt.text
    assert path.read_bytes() == before
    chosen = post(agent_fast="helper", if_unchanged=shown)
    assert chosen.status_code == 200 and not chosen.json().get("no_changes"), chosen.text
    status, current = _read(client)
    original_versions = _versions(client)[0]
    assert set(original_versions) == {"helper"}
    assert status == {**old, "helper": "active"}
    assert shown[ROSTER] != current[ROSTER] == chosen.json()["changes"][ROSTER]["token"]
    proof = json.loads(path.read_text(encoding="utf-8"))[AGENT_FAST]
    choice_id = proof["helper"].pop("choice_id")
    revision = live_connection_account("openai/helper")
    assert revision.startswith("api:openrouter#") and proof == {
        "helper": {"processing_chosen_on": ["openai/helper", False], "processing_connection": revision}}
    assert json.loads(json.loads(path.read_text(encoding="utf-8"))[ROSTER])["items"][1]["processing_preference"] == ""
    public = client.get("/api/settings").json()
    assert json.loads(public[ROSTER])["items"][1]["processing_preference"] == "fast"
    assert public["_meta"]["available_subagents"]["candidate"]["items"][1]["processing_preference"] == "fast"
    assert revision not in chosen.text and AGENT_FAST not in chosen.text
    assert choice_id and choice_id not in chosen.text and choice_id not in json.dumps(public)
    assert post(agent_fast="reviewer", if_unchanged=shown).status_code == 409
    unchanged = post(if_unchanged=current)
    assert unchanged.status_code == 200 and ROSTER not in (unchanged.json().get("changes") or {})
    assert _read(client) == (status, current)

    # A later personal Fast supersedes a scheduled restore even on the very same connection.
    original = current
    again = post(agent_fast="helper", if_unchanged=original)
    assert again.status_code == 200 and not again.json().get("no_changes"), again.text
    active, current = _read(client)
    repeated_versions = _versions(client)[0]
    assert repeated_versions["helper"] != original_versions["helper"]
    assert active == status and current["connection"] == original["connection"]
    assert original[ROSTER] != current[ROSTER] == again.json()["changes"][ROSTER]["token"]
    saved = path.read_bytes()
    repeated = json.loads(saved)[AGENT_FAST]
    new_id = repeated["helper"].pop("choice_id")
    assert new_id and new_id != choice_id and repeated == proof
    catalog["items"][1]["processing_preference"] = "standard"
    assert post(if_unchanged={ROSTER: original[ROSTER]}).status_code == 409
    assert path.read_bytes() == saved and _read(client) == (status, current)
    catalog["items"][1]["processing_preference"] = "fast"

    assert client.post("/api/settings", json={"OPENROUTER_API_KEY": "replacement-fixture-key"}).status_code == 200
    status, rotated = _read(client)
    assert _versions(client)[0] == repeated_versions
    assert status == {**old, "helper": "held"} and rotated["connection"] != current["connection"]
    stale = {**rotated, "connection": current["connection"]}
    assert post(agent_fast="helper", if_unchanged=stale).status_code == 409
    assert post(if_unchanged=rotated).status_code == 200
    assert _read(client)[0] == status
    # Restoring the original bytes does not restore their dispatch revision or a stale editor's authority.
    assert client.post("/api/settings", json={"OPENROUTER_API_KEY": stored["OPENROUTER_API_KEY"]}).status_code == 200
    assert _read(client)[0] == status and live_connection_account("openai/helper") != revision
    assert post(agent_fast="helper", if_unchanged=current).status_code == 409
    _, rotated = _read(client)
    assert post(agent_fast="helper", if_unchanged=rotated).status_code == 200
    assert _read(client)[0] == {**old, "helper": "active"}
    assert live_connection_account("openai/helper") != revision
    catalog["items"][1]["processing_preference"] = "standard"
    assert post().status_code == 200
    assert AGENT_FAST not in json.loads(path.read_text(encoding="utf-8"))
    assert _read(client)[0] == {"reviewer": "unbound"}


@pytest.mark.parametrize("endpoint", ["/api/settings", "/api/owner/safety-model"])
@pytest.mark.parametrize("reselect", [False, True])
def test_bind_saves_only_matching_local_agents_and_conditional_restore_preserves_omission(row_client, endpoint, reselect):
    from ouroboros.model_slots import FAST_BIND_PREFIX
    from ouroboros.subagent_runtime import run_processing, select_subagent_snapshot

    client, path, _ = row_client
    stored = json.loads(path.read_bytes())
    roster = json.loads(stored[ROSTER])
    first, second = roster["items"]
    first.update(route={"kind": "api_model", "target_id": "claudexor::codex=review"}, processing_preference="fast")
    second.update(route={"kind": "agent_session", "target_id": "codex=help"}, processing_preference="fast")
    roster["items"].extend({"subagent_id": key, "recommended_use": key, "processing_preference": tier,
                            "route": {"kind": "api_model", "target_id": f"openai/{key}"}}
                           for key, tier in (("legacy", "fast"), ("other", "economy")))
    stored[ROSTER] = normalize_configured_subagents(roster)[1]
    path.write_text(json.dumps(stored), encoding="utf-8")
    original = json.loads(stored[ROSTER])

    def read():
        doc = client.get("/api/settings").json()
        meta = doc["_meta"]
        assert meta["fast_bind_ids"]["roles"] == {}
        return (json.loads(doc[ROSTER]), {ROSTER: meta["tokens"][ROSTER]},
                meta["fast_bind_ids"]["agents"], meta["available_subagents"]["fast"])

    def post(catalog, guard, **fields):
        payload = {ROSTER: catalog}
        body = {"settings": payload} if endpoint.startswith("/api/owner/") else payload
        return client.post(endpoint, json={**body, "if_unchanged": guard, **fields})

    shown, condition, ids, status = read()
    revisions = {}
    assert shown == original and not ids and status == dict.fromkeys(("reviewer", "helper", "legacy"), "unbound")
    for key, ident in (("reviewer", "a" * 32), ("helper", "b" * 32)):
        request = {"agent_fast": key, "fast_bind_id": ident}
        saved = post(shown, condition, **request)
        assert saved.status_code == 200, saved.text
        data = json.loads(path.read_bytes())
        assert data[AGENT_FAST][key]["choice_id"] == FAST_BIND_PREFIX + ident
        assert run_processing(select_subagent_snapshot(data, subagent_id=key)[0]) == "fast"
        assert post(shown, condition, **request).status_code == 409
        current, guard, markers, states = read()
        assert current == shown and markers == {**ids, key: ident} and states == {**status, key: "active"}
        installed = _versions(client)[0]
        assert installed == {**revisions, key: installed[key]}
        revisions = installed
        assert condition != guard == {ROSTER: saved.json()["changes"][ROSTER]["token"]}
        assert post(current, guard, agent_fast=key, fast_bind_id="c" * 32).status_code == 409
        condition, ids, status = guard, markers, states

    restore = json.loads(stored[ROSTER])
    for row in restore["items"][:2]:
        del row["processing_preference"]
    if reselect:
        chosen = post(shown, condition, agent_fast="helper")
        assert chosen.status_code == 200, chosen.text
        current, guard, markers, states = read()
        assert current == original and states == status and markers == {"reviewer": ids["reviewer"]}
        installed = _versions(client)[0]
        assert installed["reviewer"] == revisions["reviewer"] and installed["helper"] != revisions["helper"]
        assert guard != condition and guard[ROSTER] == chosen.json()["changes"][ROSTER]["token"]
        before = path.read_bytes()
        assert post(restore, condition).status_code == 409
        assert path.read_bytes() == before
    else:
        done = post(restore, condition)
        assert done.status_code == 200, done.text
        current, guard, markers, states = read()
        assert current == restore == json.loads(json.loads(path.read_bytes())[ROSTER])
        assert guard != condition and not markers and states == {"legacy": "unbound"}


@pytest.mark.parametrize("endpoint", ["/api/settings", "/api/owner/safety-model"])
def test_bind_refuses_a_changed_roster_or_a_different_payer(row_client, endpoint):
    client, path, _ = row_client
    stored = json.loads(path.read_bytes())
    roster = json.loads(stored[ROSTER])
    roster["items"][0]["processing_preference"] = "fast"  # paid API
    roster["items"][1].update(route={"kind": "agent_session", "target_id": "codex"}, processing_preference="fast")
    stored[ROSTER] = normalize_configured_subagents(roster)[1]
    path.write_text(json.dumps(stored), encoding="utf-8")
    before = path.read_bytes()
    condition = {ROSTER: _read(client)[1][ROSTER]}
    request = {"agent_fast": "helper", "fast_bind_id": "a" * 32, "if_unchanged": condition}

    def refuse(catalog=roster, **controls):
        body = {ROSTER: catalog}
        if endpoint.startswith("/api/owner/"):
            body = {"settings": body}
        result = client.post(endpoint, json={**body, **request, **controls})
        assert result.status_code in (400, 409) and result.json()["saved"] is False, result.text
        assert path.read_bytes() == before

    refuse(agent_fast="reviewer")
    refuse(agent_fast="missing")
    refuse(if_unchanged={})
    refuse(if_unchanged={**condition, "connection": _read(client)[1]["connection"]})
    refuse(fast_bind_id="A" * 32)
    refuse(allow_empty_review_pool=True)
    refuse(recipient_confirmation={})
    refuse(**{COMPUTERS_KEY: {"helper": "local"}})
    refuse(**{AGENT_FAST: {}})
    for index, edit in ((0, {"recommended_use": "changed"}), (1, {"access": "readonly"}),
                        (1, {"route": {"kind": "agent_session", "target_id": "claude"}})):
        changed = json.loads(stored[ROSTER])
        changed["items"][index].update(edit)
        refuse(changed)
    stored[COMPUTERS_KEY] = '{"helper":"elsewhere"}'
    path.write_text(json.dumps(stored), encoding="utf-8")
    before = path.read_bytes()
    refuse(if_unchanged={ROSTER: _read(client)[1][ROSTER]})
    del stored[COMPUTERS_KEY]
    for row in roster["items"]:
        row.pop("processing_preference")
    stored[ROSTER] = normalize_configured_subagents(roster)[1]
    path.write_text(json.dumps(stored), encoding="utf-8")
    before = path.read_bytes()
    refuse(json.loads(client.get("/api/settings").json()[ROSTER]), if_unchanged={ROSTER: _read(client)[1][ROSTER]})


def test_agent_fast_accepts_a_subscription_choice_without_a_key_but_never_a_stale_computer(row_client):
    from ouroboros.gateway.owner_settings import setting_tokens

    client, path, _ = row_client
    catalog = json.loads(json.loads(path.read_text(encoding="utf-8"))[ROSTER])
    helper = catalog["items"][1]
    helper.update(route={"kind": "agent_session", "target_id": "codex"}, processing_preference="fast")
    tokens = client.get("/api/settings").json()["_meta"]["tokens"]
    request = {"settings": {ROSTER: catalog, COMPUTERS_KEY: {"helper": "local"}}, "agent_fast": "helper",
               "if_unchanged": {key: tokens[key] for key in (ROSTER, COMPUTERS_KEY)}}
    saved = client.post("/api/owner/safety-model", json=request)
    assert saved.status_code == 200, saved.text
    status, current = _read(client)
    assert status == {"helper": "active"}
    assert saved.json()["changes"][ROSTER]["token"] == current[ROSTER]
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored[AGENT_FAST]["helper"]["processing_chosen_on"] == ["claudexor::codex=", False]
    # An unchanged engine name and unchanged Agents JSON cannot attest a replacement computer.
    engine = {"name": "desk", "ssh_host": "desk.invalid", "trusted": True}
    trust = {"store": "11111111-2222-4333-8444-555555555555", "principal": "uid:1001"}

    def token(principal):
        facts = {**stored, COMPUTERS_KEY: '{"helper":"desk"}', "OUROBOROS_ENGINE_CONNECTIONS": [engine],
                 "OUROBOROS_ENGINE_TRUST": {"desk": {**trust, "principal": principal}}}
        return setting_tokens(facts, (ROSTER,), effective=facts)[ROSTER]

    assert token("uid:1001") != token("uid:1002")


def test_binding_fast_after_standard_changes_the_restore_token_but_keeps_the_same_actor(row_client):
    from ouroboros.gateway.owner_settings import setting_tokens
    from ouroboros.remote_placement import bind_agent_fast, carry_agent_fast
    from ouroboros.subagent_runtime import select_subagent_snapshot

    _, path, _ = row_client
    catalog = json.loads(json.loads(path.read_bytes())[ROSTER])
    helper = catalog["items"][1]
    helper.update(route={"kind": "agent_session", "target_id": "codex"}, processing_preference="fast")
    fast = {ROSTER: normalize_configured_subagents(catalog)[1]}
    first = dict(fast)
    bind_agent_fast(first, "helper", {})
    helper["processing_preference"] = "standard"
    off = {ROSTER: normalize_configured_subagents(catalog)[1]}
    carry_agent_fast(off, first, set())
    assert AGENT_FAST not in off
    carry_agent_fast(fast, off, set())
    bind_agent_fast(fast, "helper", {})
    assert first[ROSTER] == fast[ROSTER]
    assert first[AGENT_FAST]["helper"]["choice_id"] != fast[AGENT_FAST]["helper"]["choice_id"]
    assert setting_tokens(first, (ROSTER,), effective=first) != setting_tokens(fast, (ROSTER,), effective=fast)
    snapshot, _ = select_subagent_snapshot(fast, subagent_id="helper")
    assert fast[AGENT_FAST]["helper"]["choice_id"] not in json.dumps(snapshot)
    earlier, _ = select_subagent_snapshot(first, subagent_id="helper")
    earlier.pop("selected_at")
    snapshot.pop("selected_at")
    assert snapshot == earlier


def test_a_bound_legacy_second_checker_keeps_owner_control_of_its_tier(row_client):
    from ouroboros.safety_config import resolve_safety_second_check

    client, path, _ = row_client
    doc = json.loads(path.read_bytes())
    roster = json.loads(doc[ROSTER])
    roster["items"][1].update(rechecks_flags=True, delivery="packet", processing_preference="fast",
                              route={"kind": "api_model", "target_id": "claudexor::codex=check"})
    doc[ROSTER] = normalize_configured_subagents(roster)[1]
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert resolve_safety_second_check(doc)["processing_held"]
    choices = json.loads(doc[ROSTER])
    response = client.post("/api/owner/safety-model", json={
        "settings": {ROSTER: choices}, "agent_fast": "helper", "fast_bind_id": "a" * 32,
        "if_unchanged": {ROSTER: _read(client)[1][ROSTER]}})
    assert response.status_code == 200, response.text
    saved = path.read_bytes()
    assert resolve_safety_second_check(json.loads(saved))["processing"] == "fast"
    guard = {ROSTER: _read(client)[1][ROSTER]}
    del choices["items"][1]["processing_preference"]
    refused = client.post("/api/settings", json={ROSTER: choices, "if_unchanged": guard})
    assert refused.status_code == 400 and "owner-controlled" in refused.json()["error"]
    assert path.read_bytes() == saved
    cleared = client.post("/api/owner/safety-model", json={"settings": {ROSTER: choices}, "if_unchanged": guard})
    assert cleared.status_code == 200, cleared.text
    assert not resolve_safety_second_check(json.loads(path.read_bytes()))["processing"]


def test_task_and_reviewer_read_the_catalog_and_its_choice_as_one_document(row_client, monkeypatch):
    from ouroboros import composer_cognition, config, settings_integrity as integrity
    from ouroboros.reviewer_slot_config import catalog_review_row
    from ouroboros.subagent_runtime import run_processing, runtime_subagent_settings, select_subagent_snapshot

    client, path, _ = row_client
    catalog = json.loads(client.get("/api/settings").json()[ROSTER])
    catalog["items"][1].update(route={"kind": "agent_session", "target_id": "codex"}, processing_preference="fast")
    result = client.post("/api/owner/safety-model", json={
        "settings": {ROSTER: catalog}, "if_unchanged": {ROSTER: _read(client)[1][ROSTER]}, "agent_fast": "helper"})
    assert result.status_code == 200, result.text
    saved = config.load_settings(strict=True)
    legacy = {ROSTER: normalize_configured_subagents(catalog)[1]}
    monkeypatch.setattr(integrity, "_actor_project", lambda scope: "synthetic")
    monkeypatch.setattr(composer_cognition, "read_cognition", lambda *a, **kw: composer_cognition.cognition_from_settings({}))

    def captured(initial, live, expected):
        task = integrity.task_settings_snapshot(initial, {})
        task.answers["cached"] = True
        actor = integrity.actor_settings_snapshot(task, {}, path.parent)
        with integrity.task_settings_scope(actor):
            assert integrity._TASK_SETTINGS.get().answers == {"cached": True}
            settings = runtime_subagent_settings(settings_reader=lambda: live)
            snapshot, _ = select_subagent_snapshot(settings, subagent_id="helper")
            assert run_processing(snapshot) == catalog_review_row(settings, "helper").processing_preference == expected

    captured(saved, legacy, "fast")
    captured(legacy, saved, "")
    captured({}, saved, "fast")  # recovery after a failed reload
    captured({AGENT_FAST: saved[AGENT_FAST]}, legacy, "")


def test_an_old_writer_cannot_revive_a_companion_by_writing_fast_again(row_client):
    from ouroboros.subagent_runtime import run_processing, select_subagent_snapshot

    client, path, _ = row_client
    catalog = json.loads(client.get("/api/settings").json()[ROSTER])
    row = catalog["items"][1]
    row.update(route={"kind": "agent_session", "target_id": "codex"}, processing_preference="fast")

    def choose():
        condition = {ROSTER: _read(client)[1][ROSTER]}
        response = client.post("/api/owner/safety-model", json={
            "settings": {ROSTER: catalog}, "if_unchanged": condition, "agent_fast": "helper"})
        assert response.status_code == 200, response.text
        assert _read(client)[0] == {"helper": "active"}
        stored = json.loads(path.read_text(encoding="utf-8"))
        assert run_processing(select_subagent_snapshot(stored, subagent_id="helper")[0]) == "fast"
        return stored

    saved = choose()
    # The old parser can read the exact stored JSON. Its writer omits the empty field and
    # passes through unknown document keys, including the now stale choice.
    legacy, normalized = normalize_configured_subagents(saved[ROSTER])
    assert legacy.items[1].processing_preference == ""
    assert "processing_preference" not in json.loads(normalized)["items"][1]
    for tier in ("standard", "fast"):
        row["processing_preference"] = tier
        saved[ROSTER] = normalize_configured_subagents(catalog)[1]
        path.write_text(json.dumps(saved), encoding="utf-8")
        expected = "standard" if tier == "standard" else ""
        assert run_processing(select_subagent_snapshot(saved, subagent_id="helper")[0]) == expected
    assert _read(client)[0] == {"helper": "unbound"}
    choose()
