"""Owner settings surfaces preserve ordinary provider and roster decisions."""
import copy
import json
from unittest.mock import ANY

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from tests._safety_fixtures import settings_install as install_fixture
from tests._task_settings_helpers import save_role_choices
from tests.test_packet_only_review_pool import READING, WARNING
from tests.test_safety_second_check import catalog

install = install_fixture
ROSTER_CHANGED = {"OUROBOROS_SUBAGENTS": {"withheld": "structure", "token": ANY}}


@pytest.fixture
def settings_client(install, monkeypatch):
    from ouroboros import config
    from ouroboros.gateway import safety_settings, settings

    monkeypatch.setenv(config.BOOT_RUNTIME_MODE_ENV_KEY, "light")
    monkeypatch.setattr(settings, "_apply_settings_save_side_effects", lambda *a, **kw: None)
    monkeypatch.setattr(settings, "_start_supervisor_if_needed_for_request", lambda *a, **kw: False)
    install.write_text(json.dumps({"OPENROUTER_API_KEY": "fixture-router", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"}))
    app = Starlette(routes=[
        Route("/api/settings", settings.api_settings_get, methods=["GET"]),
        Route("/api/settings", settings.api_settings_post, methods=["POST"]),
        Route("/api/owner/safety-model", safety_settings.api_owner_safety_model, methods=["POST"]),
    ])
    app.state.drive_root = app.state.repo_dir = install.parent
    with TestClient(app) as client:
        yield client, install


@pytest.mark.parametrize(("chosen", "surface"), [({}, "responses"), ({"OPENAI_API_SURFACE": "chat_completions"}, "chat_completions")],
                         ids=["new_key", "chosen_chat"])
@pytest.mark.parametrize(("resend_shown", "mode"), [(False, "light"), (False, "pro"), (True, "advanced")])
def test_provider_switch_reproposes_checker_but_explicit_edit_is_refused(settings_client, monkeypatch, mode, resend_shown,
                                                                         chosen, surface):
    from ouroboros import config
    from ouroboros.provider_models import OPENAI_DIRECT_DEFAULTS, OPENAI_RESPONSES_DIRECT_DEFAULTS

    # A key new to this install is saved on Responses and proposes that profile; a chosen Chat keeps the Chat table.
    profile = {"responses": OPENAI_RESPONSES_DIRECT_DEFAULTS, "chat_completions": OPENAI_DIRECT_DEFAULTS}[surface]
    client, path = settings_client
    monkeypatch.setenv(config.BOOT_RUNTIME_MODE_ENV_KEY, mode)
    body = config.load_settings() if resend_shown else {}
    body.update(OPENROUTER_API_KEY="", OPENAI_API_KEY="fixture-openai", **chosen)
    before = path.read_bytes()
    # Even explicitly choosing the new provider's proposal is an authored edit.
    denied = client.post("/api/settings", json={**body, "OUROBOROS_MODEL_LIGHT": profile["light"]})
    assert denied.status_code == 400 and "owner-controlled" in denied.json()["error"]
    assert path.read_bytes() == before
    allowed = client.post("/api/settings", json=body)
    assert allowed.status_code == 200, allowed.json()
    stored = json.loads(path.read_text())
    assert stored["OPENAI_API_KEY"] == "fixture-openai" and not stored["OPENROUTER_API_KEY"]
    assert stored["OPENAI_API_SURFACE"] == surface
    assert "OUROBOROS_MODEL_LIGHT" not in stored
    assert config.safety_configuration(stored)[0] == profile["light"]
    events = [json.loads(line) for line in (path.parent / "logs" / "events.jsonl").read_text().splitlines()]
    event = next(row for row in events if row.get("action") == "safety_settings")
    assert event["checker"] == profile["light"]
    # The proposal follows access back as well; provider spelling is not an owner choice.
    restored = client.post("/api/settings", json={"OPENAI_API_KEY": "", "OPENROUTER_API_KEY": "fixture-router"})
    assert restored.status_code == 200, restored.json()
    assert config.safety_configuration(json.loads(path.read_text()))[0] == config.safety_configuration(json.loads(before))[0]


def test_dedicated_safety_recheck_is_owner_guarded_refuses_remote_and_retires_legacy_mark(settings_client):
    """OUROBOROS_MODEL_SAFETY_RECHECK is owner-only outside Cyber Pro, refuses remote engines, and atomically clears
    any legacy Agents rechecks_flags mark when saved (including explicit Off)."""
    client, path = settings_client
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["OUROBOROS_SUBAGENTS"] = json.dumps(catalog())
    path.write_text(json.dumps(saved), encoding="utf-8")

    # Generic /api/settings outside Cyber Pro ignores OUROBOROS_MODEL_SAFETY_RECHECK and leaves disk unchanged;
    # direct non-owner save guard also refuses it.
    from ouroboros.safety_config import SupervisorOwnerRefusal, _guard_safety_configuration
    denied = client.post("/api/settings", json={"OUROBOROS_MODEL_SAFETY_RECHECK": "anthropic/claude-opus-5.5"})
    assert denied.status_code == 200 and denied.json().get("ignored_keys", {}).get("OUROBOROS_MODEL_SAFETY_RECHECK") == "POST /api/owner/safety-model"
    assert "OUROBOROS_MODEL_SAFETY_RECHECK" not in json.loads(path.read_text(encoding="utf-8"))
    with pytest.raises(SupervisorOwnerRefusal):
        _guard_safety_configuration({**saved, "OUROBOROS_MODEL_SAFETY_RECHECK": "anthropic/claude-opus-5.5"}, stored=saved)

    # Remote engine is refused on /api/owner/safety-model.
    remote = client.post("/api/owner/safety-model", json={"settings": {
        "OUROBOROS_MODEL_SAFETY_RECHECK": "claudexor@studio::codex=gpt-6.2-sol",
    }})
    assert remote.status_code == 400 and remote.json().get("code") == "remote_route_role_invalid"

    # Owner write saves dedicated top-level keys and retires legacy rechecks_flags atomically.
    ok = client.post("/api/owner/safety-model", json={"settings": {
        "OUROBOROS_MODEL_SAFETY_RECHECK": "anthropic/claude-opus-5.5",
        "OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT": "",
        "OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING": "standard",
    }})
    assert ok.status_code == 200, ok.json()
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["OUROBOROS_MODEL_SAFETY_RECHECK"] == "anthropic/claude-opus-5.5"
    assert stored["OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING"] == "standard"
    sub = json.loads(stored["OUROBOROS_SUBAGENTS"])
    assert not any(item.get("rechecks_flags") for item in sub["items"])

    # Explicit Off clears dedicated key cleanly, even when combined with a legacy marked roster in the same save.
    combined_off = client.post("/api/owner/safety-model", json={"settings": {
        "OUROBOROS_MODEL_SAFETY_RECHECK": "",
        "OUROBOROS_SUBAGENTS": catalog(review_eligible=True),
    }})
    assert combined_off.status_code == 200, combined_off.json()
    stored_after = json.loads(path.read_text(encoding="utf-8"))
    assert stored_after["OUROBOROS_MODEL_SAFETY_RECHECK"] == ""
    assert not any(item.get("rechecks_flags") for item in json.loads(stored_after["OUROBOROS_SUBAGENTS"])["items"])

    # Whole-document save omitting dedicated Second check preserves stored value (does not drop it silently).
    ok2 = client.post("/api/owner/safety-model", json={"settings": {
        "OUROBOROS_MODEL_SAFETY_RECHECK": "anthropic/claude-opus-5.5",
    }})
    assert ok2.status_code == 200
    from ouroboros import config as _cfg
    current_doc = json.loads(path.read_text(encoding="utf-8"))
    omitted = {k: v for k, v in current_doc.items() if k != "OUROBOROS_MODEL_SAFETY_RECHECK"}
    prepared = _cfg.prepare_settings_for_persist(omitted)
    assert prepared["OUROBOROS_MODEL_SAFETY_RECHECK"] == "anthropic/claude-opus-5.5"

    # Under a managed deployment fixed checker, all three dedicated Second check keys (including Off) are refused,
    # while unrelated writes preserve dormant stored choices across policy removal.
    from ouroboros import deployment_policy as _dp
    pol_path = path.parent.parent / "managed_policy.json"
    pol_path.write_text(json.dumps({"version": 1, "safety": {"checker": {"model": "openai/org-checker"}}}), encoding="utf-8")
    orig_state = _dp._STATE
    try:
        _dp._STATE = ("ok", _dp.parse_policy(pol_path.read_bytes(), path=str(pol_path)))
        for bad_payload in (
            {"OUROBOROS_MODEL_SAFETY_RECHECK": ""},
            {"OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT": "pin-a"},
            {"OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING": "fast"},
        ):
            refused = client.post("/api/owner/safety-model", json={"settings": bad_payload})
            assert refused.status_code == 403, (bad_payload, refused.json())
        assert json.loads(path.read_text(encoding="utf-8"))["OUROBOROS_MODEL_SAFETY_RECHECK"] == "anthropic/claude-opus-5.5"
    finally:
        _dp._STATE = orig_state


def test_second_check_storage_keeps_the_owner_guard_and_projection(settings_client):
    from ouroboros import config
    from ouroboros.safety_config import SAFETY_RECHECK_KEYS, SupervisorOwnerRefusal
    from ouroboros.settings_integrity import read_settings_json_strict

    client, path = settings_client
    model, account, tier = SAFETY_RECHECK_KEYS
    fields = {model: "openrouter::vendor/check", account: "", tier: "fast"}
    tokens = client.get("/api/settings").json()["_meta"]
    guard = {key: tokens["tokens"][key] for key in fields}
    guard["connection"] = next(row["revision"] for row in tokens["connections"] if row["id"] == "openrouter")
    chosen = client.post("/api/owner/safety-model", json={
        "settings": fields, "role_options": "safety_recheck", "if_unchanged": guard})
    assert chosen.status_code == 200, chosen.text
    before = path.read_bytes()
    assert json.loads(before)[tier] is None
    saved = read_settings_json_strict(path)
    assert saved[tier] == config._settings_file_value(tier, "") == "fast"
    env = {}
    config.apply_settings_to_env(config.load_settings(strict=True), environ=env)
    assert env[tier] == "fast"
    with pytest.raises(SupervisorOwnerRefusal):
        config.save_settings({**saved, tier: ""})
    assert path.read_bytes() == before
    assert "safety_recheck" not in client.get("/api/settings").json()["_meta"]["role_fast_withheld"]


def test_catalog_owner_endpoint_uses_same_roster_judgement(settings_client):
    client, path = settings_client
    valid = catalog(review_eligible=True)
    invalid = copy.deepcopy(valid)
    invalid["items"].append({**invalid["items"][0], "subagent_id": "twin", "rechecks_flags": False, "review_eligible": False})
    before = path.read_bytes()
    generic = client.post("/api/settings", json={"OUROBOROS_SUBAGENTS": invalid})
    owner = client.post("/api/owner/safety-model", json={"settings": {"OUROBOROS_SUBAGENTS": invalid}})
    assert generic.status_code == owner.status_code == 400
    assert "same engine" in generic.json()["error"]
    assert owner.json()["error"] == generic.json()["error"]
    assert path.read_bytes() == before
    accepted = client.post("/api/owner/safety-model", json={"settings": {"OUROBOROS_SUBAGENTS": valid}})
    assert accepted.status_code == 200
    assert accepted.json() == {"ok": True, "changes": ROSTER_CHANGED, "warnings": [WARNING]}
    stored = json.loads(json.loads(path.read_text())["OUROBOROS_SUBAGENTS"])
    assert stored["items"][0]["rechecks_flags"] is True


@pytest.mark.parametrize(("slot", "lane"), [("vision", {}), ("consciousness", {"USE_LOCAL_CONSCIOUSNESS": False})])
def test_role_route_and_options_are_one_guarded_owner_write(settings_client, slot, lane):
    from ouroboros.config import load_settings
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, MODEL_PROCESSING_PREFERENCES_KEY, model_role_option
    from ouroboros.route_choice import following_route

    client, path = settings_client
    key = f"OUROBOROS_MODEL_{slot.upper()}"
    model, windows = "anthropic::claude-new", MODEL_CONTEXT_WINDOWS_KEY
    url = "/api/owner/safety-model"
    saved = {**json.loads(path.read_text()), key: "openai::gpt-old", **dict.fromkeys(lane, True),
             MODEL_ACCOUNTS_KEY: {"light": "studio-01"}, MODEL_PROCESSING_PREFERENCES_KEY: {"light": "standard"},
             windows: {"light": 64000}, "OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE": "10m"}
    path.write_text(json.dumps(saved))
    patch = {key: model, **lane, windows: {"light": 64000, slot: 32000}}

    def read_tokens():
        response = client.get("/api/settings")
        assert response.status_code == 200, response.json()
        tokens = response.json()["_meta"]["tokens"]
        return {name: tokens[name] for name in (*patch, MODEL_ACCOUNTS_KEY, MODEL_PROCESSING_PREFERENCES_KEY)}

    old = read_tokens()
    assert client.post(url, json={"settings": patch}).status_code == 409
    # An independent write between the browser's read and combined Save changes the same map.
    raced = {"light": 48000, slot: 40000}
    conditions = {windows: old[windows]}
    before = path.read_bytes()
    generic = client.post("/api/settings", json={windows: raced, "if_unchanged": conditions})
    assert generic.status_code == 400 and "owner-controlled" in generic.json()["error"]
    assert path.read_bytes() == before
    rival = client.post(url, json={"settings": {windows: raced}, "if_unchanged": conditions})
    assert rival.status_code == 200, rival.json()
    before = path.read_bytes()
    refused = client.post(url, json={"settings": patch, "if_unchanged": old})
    assert refused.status_code == 409 and refused.json()["code"] == "settings_changed_elsewhere"
    assert refused.json()["saved"] is False and path.read_bytes() == before
    assert following_route(slot, read=load_settings().get) == (saved[key], bool(lane))
    # The existing placement check still applies when a new route is a companion to the option map.
    tokens = read_tokens()
    remote = client.post(url, json={"settings": {**patch, key: "claudexor@lab::codex=gpt-test"}, "if_unchanged": tokens})
    assert remote.status_code == 400 and remote.json()["code"] == "remote_route_role_invalid"
    assert path.read_bytes() == before
    assert client.post(url, json={"settings": {**patch, "TOTAL_BUDGET": 55}, "if_unchanged": tokens}).status_code == 400

    accepted = client.post(url, json={"settings": {**patch, windows: {**raced, slot: 32000}}, "if_unchanged": tokens})
    assert accepted.status_code == 200, accepted.json()
    assert {key, windows} <= accepted.json()["changes"].keys()
    actual = load_settings()
    assert following_route(slot, read=actual.get) == (model, False)
    assert [model_role_option(windows, role, settings=actual) for role in ("light", slot)] == [48000, 32000]
    assert model_role_option(MODEL_ACCOUNTS_KEY, "light", settings=actual) == "studio-01"
    assert model_role_option(MODEL_PROCESSING_PREFERENCES_KEY, "light", settings=actual) == "standard"
    assert json.loads(path.read_text())["OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE"] == "10m"


TIERS = "OUROBOROS_MODEL_PROCESSING_PREFERENCES"


def checker_on_one_key(path, tiers, confirmed=(), light="openai::light"):
    """An empty Safety over Light and Main on one OpenAI key; ``confirmed``: the rows whose Fast the owner chose."""
    path.write_text(json.dumps({"OPENAI_API_KEY": "fixture-openai", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full",
                                "OUROBOROS_MODEL": "openai::main", "OUROBOROS_MODEL_LIGHT": light, TIERS: tiers}))
    save_role_choices({role: ("openai::main" if role == "main" else light, False) for role in confirmed})


def checker_tier(model="openai::light"):
    from ouroboros.model_slots import resolve_processing_preference

    return resolve_processing_preference("safety", model=model, use_local=False)


@pytest.mark.parametrize(("light", "confirmed", "saved", "posted", "asks"), [
    ("openai::light", "light", {"light": "fast", "safety": "fast"}, {"light": "fast"}, ("", "fast")),
    ("openai::light", "light", {"light": "fast"}, {"light": "fast", "safety": "fast"}, ("fast", "")),
    ("", "main", {"main": "fast", "light": "fast"}, {"main": "fast"}, ("", "fast")),
    ("", "main", {"main": "fast"}, {"main": "fast", "light": "fast"}, ("fast", "")),
], ids=["own_row_to_light", "light_to_own_row", "light_to_main", "main_to_light"])
def test_only_the_owner_moves_the_checkers_fast_to_another_row(settings_client, light, confirmed, saved, posted, asks):
    """The word stays ``fast``, but another row's Fast is another choice: one confirmed for its own payer, or none."""
    client, path = settings_client
    checker_on_one_key(path, saved, (confirmed,), light)
    model = light or "openai::main"
    assert client.post("/api/settings", json={"TOTAL_BUDGET": "25"}).status_code == 200 and checker_tier(model) == asks[0]
    before = path.read_bytes()
    refused = client.post("/api/settings", json={TIERS: posted})
    assert refused.status_code == 400 and "owner-controlled" in refused.json()["error"]
    assert path.read_bytes() == before and checker_tier(model) == asks[0]
    moved = client.post("/api/owner/safety-model", json={"settings": {TIERS: posted}})
    assert moved.status_code == 200, moved.json()
    assert checker_tier(model) == asks[1]


@pytest.mark.parametrize("tier", ["economy", "standard"])
def test_a_portable_tier_reaches_the_checker_from_any_row(settings_client, tier):
    client, path = settings_client
    checker_on_one_key(path, {"light": tier, "safety": tier})
    saved = client.post("/api/settings", json={TIERS: {"light": tier}})
    assert saved.status_code == 200, saved.json()
    assert checker_tier() == tier


@pytest.mark.parametrize("confirmed", [(), ("light",)], ids=["held", "confirmed"])
def test_unsetting_a_held_fast_does_not_hand_the_checker_to_the_launch(settings_client, monkeypatch, confirmed):
    """An operator's launch Fast needs no choice, so dropping the unconfirmed saved row above it would start Fast."""
    client, path = settings_client
    checker_on_one_key(path, {"light": "fast"}, confirmed)
    monkeypatch.setenv(TIERS, json.dumps({"light": "fast"}))
    before = path.read_bytes()
    answer = client.post("/api/settings", json={"unset": [TIERS]})
    if confirmed:
        assert answer.status_code == 200 and TIERS not in json.loads(path.read_text()), answer.json()
    else:
        assert answer.status_code == 400 and "owner-controlled" in answer.json()["error"]
        assert path.read_bytes() == before
    assert checker_tier() == ("fast" if confirmed else "")


def test_a_provider_switch_leaves_a_proposed_checkers_fast_behind(settings_client):
    """Light is only proposed, so the switch moves it to the new key's model. Its Fast was chosen for the old payer."""
    from ouroboros import config

    client, path = settings_client
    path.write_text(json.dumps({**json.loads(path.read_text()), TIERS: {"light": "fast", "vision": "economy"}}))
    save_role_choices({"light": (config.load_settings()["OUROBOROS_MODEL_LIGHT"], False)})
    saved = client.post("/api/settings", json={"OPENROUTER_API_KEY": "", "OPENAI_API_KEY": "fixture-openai"})
    assert saved.status_code == 200, saved.json()
    tiers = json.loads(json.loads(path.read_text())[TIERS])
    assert (tiers.get("light") or "", tiers["vision"]) == ("", "economy")


def test_replacing_the_key_or_keeping_the_checker_is_no_edit_of_its_fast(settings_client):
    """A replaced key leaves the declared tier with its row. Naming the model Safety already follows
    (``remote_recipients._keep_checker``) gives the checker its own row; that row without the name is an edit."""
    from ouroboros.safety_config import SupervisorOwnerRefusal, _guard_safety_configuration
    from ouroboros.settings_integrity import read_settings_json_strict

    checker_on_one_key(settings_client[1], {"light": "fast"}, ("light",))
    saved = read_settings_json_strict(settings_client[1])
    own_row = {TIERS: {"light": "fast", "safety": "fast"}}
    for edit in ({"OPENAI_API_KEY": "fixture-replaced"}, {**own_row, "OUROBOROS_MODEL_SAFETY": "openai::light"}):
        _guard_safety_configuration({**saved, **edit}, stored=saved)
    with pytest.raises(SupervisorOwnerRefusal):
        _guard_safety_configuration({**saved, **own_row}, stored=saved)


@pytest.mark.parametrize("unconfirmed", [None, False, "true"])
def test_empty_review_pool_needs_same_explicit_confirmation(settings_client, unconfirmed):
    client, path = settings_client
    empty = catalog(review_eligible=False)
    generic = client.post("/api/settings", json={"OUROBOROS_SUBAGENTS": empty})
    body = {"settings": {"OUROBOROS_SUBAGENTS": empty}, "allow_empty_review_pool": unconfirmed}
    before = path.read_bytes()
    owner = client.post("/api/owner/safety-model", json=body)
    assert owner.status_code == generic.status_code == 400
    assert owner.json()["error"] == generic.json()["error"]
    assert path.read_bytes() == before
    accepted = client.post("/api/owner/safety-model", json={**body, "allow_empty_review_pool": True})
    assert accepted.status_code == 200 and accepted.json() == {"ok": True, "changes": ROSTER_CHANGED}
    assert "allow_empty_review_pool" not in json.loads(path.read_text())
    from ouroboros.configured_subagents import parse_configured_subagents
    assert not parse_configured_subagents(json.loads(path.read_text())["OUROBOROS_SUBAGENTS"]).items[0].review_eligible
    # Reposting the unchanged catalog is not another empty-pool decision.
    repeated = client.post("/api/owner/safety-model", json={"settings": body["settings"]})
    assert repeated.status_code == 200 and repeated.json() == {"ok": True, "changes": {}}


def test_a_pool_left_to_packet_reviewers_saves_with_the_generic_saves_warning(settings_client):
    """Unmarking the last reviewer that reads the repository is saved and said. Every save over such a pool repeats it,
    through this door as through the generic one, until a reading reviewer is marked again."""
    client, path = settings_client
    reading = READING["a reading API reviewer"]
    packet_only = copy.deepcopy(reading)
    del packet_only["items"][1]["review_eligible"]

    def save(settings):
        answer = client.post("/api/owner/safety-model", json={"settings": settings})
        assert answer.status_code == 200, answer.json()
        return answer.json()

    for roster, said in ((reading, {}), (packet_only, {"warnings": [WARNING]})):
        assert save({"OUROBOROS_SUBAGENTS": roster}) == {"ok": True, "changes": ROSTER_CHANGED, **said}
        assert json.loads(json.loads(path.read_text())["OUROBOROS_SUBAGENTS"]) == roster
    generic = client.post("/api/settings", json={"TOTAL_BUDGET": "25"})
    assert generic.status_code == 200 and generic.json()["warnings"] == [WARNING]
    assert save({"OUROBOROS_MODEL_LIGHT": "fixture/checker"})["warnings"] == [WARNING]
    assert save({"OUROBOROS_SUBAGENTS": reading}) == {"ok": True, "changes": ROSTER_CHANGED}


def test_operator_checker_is_not_replaced_by_generic_save_of_the_disk_default(settings_client, monkeypatch):
    from ouroboros import config

    client, path = settings_client
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "operator/checker")
    assert config.load_settings()["OUROBOROS_MODEL_LIGHT"] == "operator/checker"
    before = path.read_bytes()
    denied = client.post("/api/settings", json={"OUROBOROS_MODEL_LIGHT": config.SETTINGS_DEFAULTS["OUROBOROS_MODEL_LIGHT"]})
    assert denied.status_code == 400 and "owner-controlled" in denied.json()["error"]
    assert path.read_bytes() == before
    allowed = client.post("/api/settings", json={"OUROBOROS_MODEL_HEAVY": "unrelated"})
    assert allowed.status_code == 200, allowed.json()
    assert config.load_settings()["OUROBOROS_MODEL_LIGHT"] == "operator/checker"


COMPATIBLE = {"OPENAI_COMPATIBLE_API_KEY": "fixture-compatible", "OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:9/v1"}
SERVED = "openai-compatible::served-model"
ANTHROPIC_MAIN = "anthropic::claude-opus-5-5"
EXPLICIT_CHECKER = "anthropic::fictional-checker"
# (document, the operator's Main, the connection edit). The operator's variable is Main, so no saved document authors
# a model slot: the checker follows Light, which follows the connections that serve (blank when none reaches the
# shipped OpenRouter ids), exactly as beside a saved Main.
CONNECTION_EDITS = {
    "router_removed_beside_compatible": ({"OPENROUTER_API_KEY": "fixture-router", **COMPATIBLE}, SERVED,
                                         {"OPENROUTER_API_KEY": ""}),
    "compatible_added_beside_sole_direct": ({"ANTHROPIC_API_KEY": "fixture-anthropic"}, ANTHROPIC_MAIN, COMPATIBLE),
    "router_removed_beside_two_direct": (
        {"OPENROUTER_API_KEY": "fixture-router", "ANTHROPIC_API_KEY": "fixture-anthropic", "OPENAI_API_KEY": "fixture-openai"},
        ANTHROPIC_MAIN, {"OPENROUTER_API_KEY": ""}),
}


@pytest.mark.parametrize("resend_shown", [False, True], ids=["changed_fields", "whole_form"])
@pytest.mark.parametrize("edit", CONNECTION_EDITS)
def test_an_operators_main_is_effective_state_when_only_the_provider_connections_change(
        settings_client, monkeypatch, edit, resend_shown):
    """An unchanged operator's Main stands on both sides of a provider-only save, as a saved Main does (the audited
    re-proposal of unauthored slots, DEVELOPMENT 06): the checker Safety inherits follows the connections. What the
    owner's door alone may do stays refused here: an explicit checker edit, in that very save."""
    from ouroboros import config

    client, path = settings_client
    document, main, change = CONNECTION_EDITS[edit]
    path.write_text(json.dumps({"OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full", **document}))
    monkeypatch.setenv("OUROBOROS_MODEL", main)  # an operator's variable: no saved document names Main
    resolved = lambda: config.safety_configuration(config.load_settings())[:2]  # noqa: E731
    body = lambda **more: {**(config.load_settings() if resend_shown else {}), **change, **more}  # noqa: E731
    inherited = resolved()
    assert not {"OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_SAFETY"} & set(json.loads(path.read_text()))

    assert client.post("/api/settings", json={"TOTAL_BUDGET": "25"}).status_code == 200 and resolved() == inherited
    before = path.read_bytes()
    refused = client.post("/api/settings", json=body(OUROBOROS_MODEL_LIGHT=EXPLICIT_CHECKER))
    assert refused.status_code == 400 and "owner-controlled" in refused.json()["error"]
    assert path.read_bytes() == before and resolved() == inherited

    saved = client.post("/api/settings", json=body())
    assert saved.status_code == 200, saved.json()
    stored = json.loads(path.read_text())
    assert all((stored.get(key) or None) == (value or None) for key, value in change.items())
    assert not {"OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_SAFETY"} & set(stored)
    assert resolved() == (main, False), "the inherited checker follows the connections, to the operator's Main"

    # Naming the checker stays the owner's door.
    pinned = client.post("/api/owner/safety-model", json={"settings": {"OUROBOROS_MODEL_SAFETY": EXPLICIT_CHECKER}})
    assert pinned.status_code == 200, pinned.json()
    assert json.loads(path.read_text())["OUROBOROS_MODEL_SAFETY"] == EXPLICIT_CHECKER and resolved() == (EXPLICIT_CHECKER, False)


def test_owner_roster_save_retires_legacy_lanes_only_with_catalog(settings_client):
    client, path = settings_client
    path.write_text(json.dumps({**json.loads(path.read_text()), "OUROBOROS_REVIEWER_SLOTS": "invalid legacy lanes"}))
    model_only = client.post("/api/owner/safety-model", json={"settings": {"OUROBOROS_MODEL_LIGHT": "fixture/checker"}})
    assert model_only.status_code == 200, model_only.json()
    assert json.loads(path.read_text())["OUROBOROS_REVIEWER_SLOTS"] == "invalid legacy lanes"
    roster = client.post("/api/owner/safety-model", json={"settings": {"OUROBOROS_SUBAGENTS": catalog(review_eligible=True)}})
    assert roster.status_code == 200 and roster.json() == {"ok": True, "warnings": [WARNING], "changes": {
        **ROSTER_CHANGED, "OUROBOROS_REVIEWER_SLOTS": {"old": "invalid legacy lanes", "token": ANY}}}
    assert "OUROBOROS_REVIEWER_SLOTS" not in json.loads(path.read_text())


@pytest.mark.parametrize("remote", [False, True])
def test_owner_checker_save_preserves_startup_ready_route(settings_client, remote):
    client, path = settings_client
    path.write_text(json.dumps({
        "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full", "LOCAL_MODEL_SOURCE": "fixture",
        "OPENROUTER_API_KEY": "fixture-router" if remote else "",
        "USE_LOCAL_MAIN": True, "USE_LOCAL_LIGHT": False, "USE_LOCAL_FALLBACK": False,
    }))
    before = path.read_bytes()
    response = client.post("/api/owner/safety-model", json={"settings": {"USE_LOCAL_MAIN": False}})
    main_off = {"USE_LOCAL_MAIN": {"old": True, "new": False, "token": ANY}}
    if remote:
        assert response.status_code == 200 and response.json() == {"ok": True, "changes": main_off}
        assert json.loads(path.read_text())["USE_LOCAL_MAIN"] is False
    else:
        assert response.status_code == 400
        assert response.json()["error"] == "Local-only setups must route at least one model to the local runtime."
        assert path.read_bytes() == before
    allowed = client.post("/api/owner/safety-model", json={"settings": {"USE_LOCAL_MAIN": False, "USE_LOCAL_LIGHT": True}})
    light_on = {"USE_LOCAL_LIGHT": {"old": False, "new": True, "token": ANY}}
    assert allowed.status_code == 200 and allowed.json() == {"ok": True, "changes": {
        **light_on, **({} if remote else main_off)}}
    stored = json.loads(path.read_text())
    assert stored["USE_LOCAL_MAIN"] is False and stored["USE_LOCAL_LIGHT"] is True


def test_owner_checker_readiness_counts_an_environment_provider(settings_client, monkeypatch):
    from ouroboros import config
    from ouroboros.server_runtime import has_startup_ready_provider

    client, path = settings_client
    path.write_text(json.dumps({"OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full",
                               "LOCAL_MODEL_SOURCE": "fixture", "USE_LOCAL_MAIN": True,
                               "USE_LOCAL_LIGHT": False, "USE_LOCAL_FALLBACK": False}))
    body = {"settings": {"USE_LOCAL_MAIN": False}}
    before = path.read_bytes()
    assert client.post("/api/owner/safety-model", json=body).status_code == 400
    assert path.read_bytes() == before
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-environment-provider")
    assert has_startup_ready_provider({**config.load_settings(), **body["settings"]})
    allowed = client.post("/api/owner/safety-model", json=body)
    assert allowed.status_code == 200 and allowed.json() == {"ok": True, "changes": {
        "USE_LOCAL_MAIN": {"old": True, "new": False, "token": ANY}}}
    stored = json.loads(path.read_text())
    assert stored["USE_LOCAL_MAIN"] is False
    assert stored.get("OPENROUTER_API_KEY") != "fixture-environment-provider"
# --- Finding 6 (wave-2 regression_surface): an unchanged environment Main derives sibling proposals like a disk Main ---

def test_proposal_input_seeds_an_unauthored_main_from_the_effective_snapshot():
    """The proposal access takes an UNAUTHORED Main at its effective value (the gateway snapshot carries an operator's
    environment Main the raw documents lack); an authored Main keeps the write's own value, never the snapshot's."""
    from ouroboros.safety_config import _proposal_input

    effective = {"OUROBOROS_MODEL": "openrouter@a::vendor/model"}
    assert _proposal_input({}, {}, {}, None, effective)["OUROBOROS_MODEL"] == "openrouter@a::vendor/model"
    assert _proposal_input({}, {}, {}, effective, None)["OUROBOROS_MODEL"] == "openrouter@a::vendor/model"
    authored = _proposal_input({"OUROBOROS_MODEL": "disk::m"}, {"OUROBOROS_MODEL": "written::m"},
                               {"OUROBOROS_MODEL": "written::m"}, None, effective)
    assert authored["OUROBOROS_MODEL"] == "written::m"


def test_removing_a_builtin_key_beside_named_connections_treats_env_main_like_disk_main():
    """A compatible endpoint and two named OpenRouter connections: removing the built-in key is a provider-only save.
    An unchanged environment-supplied Main must resolve exactly like the identical disk-saved Main (no owner prompt),
    while an explicit checker edit still requires the owner."""
    import json as _json

    from ouroboros.safety_config import safety_configuration_requires_owner

    conns = _json.dumps([{"kind": "openrouter", "name": "a", "api_key": "ka"},
                         {"kind": "openrouter", "name": "b", "api_key": "kb"}])
    main = "openrouter@a::vendor/model"
    base = {"OUROBOROS_CONNECTIONS": conns, "OPENAI_COMPATIBLE_BASE_URL": "https://compatible.invalid/v1",
            "OPENAI_COMPATIBLE_API_KEY": "fixture"}
    before = {**base, "OUROBOROS_MODEL": main, "OPENROUTER_API_KEY": "builtin-router"}
    after = {**base, "OUROBOROS_MODEL": main}  # the built-in OpenRouter key is gone; Main itself unchanged
    disk_prev = {**base, "OUROBOROS_MODEL": main}
    env_prev = dict(base)  # Main lives only in the operator environment, absent from the disk document
    disk = safety_configuration_requires_owner(disk_prev, {}, before=before, after=after)
    env = safety_configuration_requires_owner(env_prev, {}, before=before, after=after)
    assert disk == env, "an unchanged environment Main resolves like the identical disk-saved Main"
    assert env is False, "a provider-only save beside an unchanged Main is not a checker edit"
    # An explicit Light edit is still owner-controlled: the exception never authorizes a chosen checker change.
    edited = safety_configuration_requires_owner(env_prev, {"OUROBOROS_MODEL_LIGHT": "openrouter@b::other/model"},
                                                 before=before, after={**after, "OUROBOROS_MODEL_LIGHT": "openrouter@b::other/model"})
    assert edited is True


@pytest.mark.parametrize("with_legacy_mark", [False, True], ids=["empty_roster", "marked_roster"])
def test_scoped_second_check_fast_saves_with_matching_guards(settings_client, monkeypatch, with_legacy_mark):
    """A scoped Second check Fast write saves with only the three dedicated tokens when the saved catalog is empty,
    preserves a legacy mark across unrelated checker writes, and retires a legacy mark atomically when the current
    roster token is supplied alongside the dedicated triple."""
    from ouroboros.gateway import settings as gw_settings
    from ouroboros.safety_config import SAFETY_RECHECK_KEYS, SAFETY_RECHECK_PROCESSING_KEY, resolve_safety_second_check
    from ouroboros.settings_integrity import read_settings_json_strict

    monkeypatch.setattr(gw_settings, "_unrecognised_review_models", lambda *_: [])
    monkeypatch.setattr("ouroboros.pricing.spend_coverage", lambda *_a, **_k: ([], []))
    client, path = settings_client
    empty_catalog = {"enabled": True, "items": []}
    dedicated_fast = {
        "OUROBOROS_MODEL_SAFETY_RECHECK": "claudexor::codex=gpt-6.3-astra",
        "OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT": "work",
        "OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING": "fast",
    }

    if with_legacy_mark:
        installed = client.post("/api/owner/safety-model", json={
            "settings": {"OUROBOROS_SUBAGENTS": catalog(review_eligible=True)},
        })
        assert installed.status_code == 200, installed.text
        primary_save = client.post("/api/owner/safety-model", json={
            "settings": {"OUROBOROS_MODEL_SAFETY": EXPLICIT_CHECKER},
        })
        assert primary_save.status_code == 200, primary_save.text
        after_primary = read_settings_json_strict(path)
        assert any(item.get("rechecks_flags") for item in json.loads(after_primary["OUROBOROS_SUBAGENTS"])["items"])
        guard_keys = (*SAFETY_RECHECK_KEYS, "OUROBOROS_SUBAGENTS")
    else:
        path.write_text(json.dumps({
            **read_settings_json_strict(path),
            "OUROBOROS_SUBAGENTS": json.dumps(empty_catalog),
        }), encoding="utf-8")
        guard_keys = SAFETY_RECHECK_KEYS

    shown_resp = client.get("/api/settings")
    assert shown_resp.status_code == 200, shown_resp.text
    shown = shown_resp.json()
    if not with_legacy_mark:
        assert json.loads(shown["OUROBOROS_SUBAGENTS"]) == empty_catalog
        assert shown["_meta"]["available_subagents"]["automatic"] is False
    guard = {key: shown["_meta"]["tokens"][key] for key in guard_keys}

    saved = client.post("/api/owner/safety-model", json={
        "settings": dedicated_fast, "role_options": "safety_recheck", "if_unchanged": guard,
    })
    assert saved.status_code == 200, saved.text
    assert json.loads(path.read_bytes())[SAFETY_RECHECK_PROCESSING_KEY] is None
    stored = read_settings_json_strict(path)
    assert {key: stored[key] for key in SAFETY_RECHECK_KEYS} == dedicated_fast
    items = json.loads(stored["OUROBOROS_SUBAGENTS"])["items"]
    assert len(items) == (1 if with_legacy_mark else 0)
    assert not any(item.get("rechecks_flags") for item in items)
    assert "safety_recheck" not in client.get("/api/settings").json()["_meta"]["role_fast_withheld"]
    resolved = resolve_safety_second_check(stored)
    assert resolved["processing"] == "fast" and "processing_held" not in resolved


@pytest.mark.parametrize("send_stale_roster_token", [False, True], ids=["missing_roster_token", "stale_empty_roster_token"])
def test_scoped_second_check_fast_refuses_when_legacy_mark_added_after_empty_read(
        settings_client, monkeypatch, send_stale_roster_token):
    """If an editor reads an authored empty catalog and another client installs a legacy rechecks_flags mark before
    the scoped Second check Fast save arrives, the server refuses with 409 whether the request omits the roster token
    or sends the earlier empty-catalog token."""
    from ouroboros.gateway import settings as gw_settings
    from ouroboros.safety_config import SAFETY_RECHECK_KEYS
    from ouroboros.settings_integrity import read_settings_json_strict

    monkeypatch.setattr(gw_settings, "_unrecognised_review_models", lambda *_: [])
    monkeypatch.setattr("ouroboros.pricing.spend_coverage", lambda *_a, **_k: ([], []))
    client, path = settings_client
    empty_catalog = {"enabled": True, "items": []}
    path.write_text(json.dumps({
        **read_settings_json_strict(path),
        "OUROBOROS_SUBAGENTS": json.dumps(empty_catalog),
    }), encoding="utf-8")

    before_resp = client.get("/api/settings")
    assert before_resp.status_code == 200, before_resp.text
    before = before_resp.json()
    assert json.loads(before["OUROBOROS_SUBAGENTS"]) == empty_catalog
    assert before["_meta"]["available_subagents"]["automatic"] is False
    before_tokens = before["_meta"]["tokens"]
    stale_guard = {key: before_tokens[key] for key in SAFETY_RECHECK_KEYS}
    if send_stale_roster_token:
        stale_guard["OUROBOROS_SUBAGENTS"] = before_tokens["OUROBOROS_SUBAGENTS"]

    install_mark = client.post("/api/owner/safety-model", json={
        "settings": {"OUROBOROS_SUBAGENTS": catalog(review_eligible=True)},
    })
    assert install_mark.status_code == 200, install_mark.text
    after_tokens = client.get("/api/settings").json()["_meta"]["tokens"]
    assert {key: after_tokens[key] for key in SAFETY_RECHECK_KEYS} == {
        key: before_tokens[key] for key in SAFETY_RECHECK_KEYS
    }
    marked_bytes = path.read_bytes()

    refused = client.post("/api/owner/safety-model", json={
        "settings": {
            "OUROBOROS_MODEL_SAFETY_RECHECK": "claudexor::codex=gpt-6.3-astra",
            "OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT": "work",
            "OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING": "fast",
        },
        "role_options": "safety_recheck",
        "if_unchanged": stale_guard,
    })
    assert (refused.status_code, refused.json()["code"], refused.json()["saved"]) == (
        409, "settings_changed_elsewhere", False,
    )
    assert path.read_bytes() == marked_bytes
    stored = read_settings_json_strict(path)
    assert "OUROBOROS_MODEL_SAFETY_RECHECK" not in stored
    assert any(item.get("rechecks_flags") for item in json.loads(stored["OUROBOROS_SUBAGENTS"])["items"])


@pytest.mark.parametrize(
    ("initial_dedicated", "save_payload"),
    [
        ({}, {
            "OUROBOROS_MODEL_SAFETY_RECHECK": "openai::gpt-5.6",
            "OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT": "",
            "OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING": "standard",
        }),
        ({
            "OUROBOROS_MODEL_SAFETY_RECHECK": "openai::gpt-5.6",
            "OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT": "",
            "OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING": "standard",
        }, {
            "OUROBOROS_MODEL_SAFETY_RECHECK": "openai::gpt-5.6",
            "OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT": "",
            "OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING": "",
        }),
        ({
            "OUROBOROS_MODEL_SAFETY_RECHECK": "openai::gpt-5.6",
            "OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT": "",
            "OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING": "fast",
        }, {
            "OUROBOROS_MODEL_SAFETY_RECHECK": "openai::gpt-5.7",
            "OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT": "",
            "OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING": "fast",
        }),
        ({}, {
            "OUROBOROS_MODEL_SAFETY_RECHECK": "",
            "OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT": "",
            "OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING": "",
        }),
    ],
    ids=["non_fast_standard", "default_tier_reset", "model_edit_keeping_fast", "turn_off_reset"],
)
def test_conditional_dedicated_second_check_saves_refuse_concurrent_legacy_mark(
        settings_client, monkeypatch, initial_dedicated, save_payload):
    """Conditional dedicated Second check saves (including combined unmarked roster submissions) refuse to retire a
    concurrently added legacy rechecks_flags mark without the current roster token; unmarked roster edits avoid false
    409 rejections, and token-verified or unconditioned saves still retire the legacy mark."""
    from ouroboros.gateway import settings as gw_settings
    from ouroboros.safety_config import SAFETY_RECHECK_KEYS
    from ouroboros.settings_integrity import read_settings_json_strict

    monkeypatch.setattr(gw_settings, "_unrecognised_review_models", lambda *_: [])
    monkeypatch.setattr("ouroboros.pricing.spend_coverage", lambda *_a, **_k: ([], []))
    client, path = settings_client
    unmarked_catalog = catalog(rechecks_flags=False, review_eligible=True)
    path.write_text(json.dumps({
        **read_settings_json_strict(path),
        "OPENAI_API_KEY": "fixture-openai",
        "OUROBOROS_SUBAGENTS": json.dumps(unmarked_catalog),
        **initial_dedicated,
    }), encoding="utf-8")
    initial_bytes = path.read_bytes()

    before_tokens = client.get("/api/settings").json()["_meta"]["tokens"]
    dedicated_guard = {key: before_tokens[key] for key in SAFETY_RECHECK_KEYS}

    # Unmarked roster edits do not trigger false 409 rejections when Web sends only the 3 dedicated tokens.
    extra_unmarked = copy.deepcopy(unmarked_catalog)
    extra_unmarked["items"].append({
        **extra_unmarked["items"][0],
        "subagent_id": "reviewer_two",
        "route": {"kind": "api_model", "target_id": "openrouter::vendor/reviewer-two"},
    })
    assert client.post("/api/owner/safety-model", json={"settings": {"OUROBOROS_SUBAGENTS": extra_unmarked}}).status_code == 200
    allowed = client.post("/api/owner/safety-model", json={"settings": save_payload, "if_unchanged": dedicated_guard})
    assert allowed.status_code == 200, allowed.text

    # Restore baseline and install a concurrent legacy mark while the 3 dedicated tokens remain unchanged.
    path.write_bytes(initial_bytes)
    re_read = client.get("/api/settings").json()["_meta"]["tokens"]
    dedicated_guard = {key: re_read[key] for key in SAFETY_RECHECK_KEYS}
    stale_guard = {**dedicated_guard, "OUROBOROS_SUBAGENTS": re_read["OUROBOROS_SUBAGENTS"]}
    assert client.post("/api/owner/safety-model", json={
        "settings": {"OUROBOROS_SUBAGENTS": catalog(rechecks_flags=True, review_eligible=True)},
    }).status_code == 200
    after_mark_tokens = client.get("/api/settings").json()["_meta"]["tokens"]
    assert {key: after_mark_tokens[key] for key in SAFETY_RECHECK_KEYS} == dedicated_guard
    marked_bytes = path.read_bytes()

    combined_unmarked = {**save_payload, "OUROBOROS_SUBAGENTS": unmarked_catalog}
    for payload_variant in (save_payload, combined_unmarked):
        for bad_guard in (dedicated_guard, stale_guard):
            refused = client.post("/api/owner/safety-model", json={"settings": payload_variant, "if_unchanged": bad_guard})
            assert (refused.status_code, refused.json()["code"], refused.json()["saved"]) == (
                409, "settings_changed_elsewhere", False,
            )
            assert path.read_bytes() == marked_bytes

    verified = client.post("/api/owner/safety-model", json={
        "settings": combined_unmarked,
        "if_unchanged": {**dedicated_guard, "OUROBOROS_SUBAGENTS": after_mark_tokens["OUROBOROS_SUBAGENTS"]},
    })
    assert verified.status_code == 200, verified.text
    assert not any(i.get("rechecks_flags") for i in json.loads(read_settings_json_strict(path)["OUROBOROS_SUBAGENTS"])["items"])

    path.write_bytes(marked_bytes)
    unconditioned = client.post("/api/owner/safety-model", json={"settings": combined_unmarked})
    assert unconditioned.status_code == 200, unconditioned.text
    assert not any(i.get("rechecks_flags") for i in json.loads(read_settings_json_strict(path)["OUROBOROS_SUBAGENTS"])["items"])


@pytest.mark.parametrize("surface", ["safety_recheck", "main", "light", "fallback", "websearch"])
def test_fast_save_minting_first_connection_revision_returns_old_to_new_receipt(
        settings_client, monkeypatch, surface):
    """When a Settings role or Second check Fast save mints the first saved connection revision for settings.json,
    the write receipt carries the verified old -> new connection_revisions transition and matching tier proof token,
    and a failed Fast confirmation post-commit step never emits connection_revisions."""
    from ouroboros import provider_connections as pc
    from ouroboros.gateway import settings as gw_settings
    from ouroboros.gateway.owner_effort import MAIN_BINDING_KEYS
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as ROLES, MODEL_ROLE_OPTION_KEYS
    from ouroboros.safety_config import SAFETY_RECHECK_KEYS

    monkeypatch.setattr(gw_settings, "_unrecognised_review_models", lambda *_: [])
    monkeypatch.setattr("ouroboros.pricing.spend_coverage", lambda *_a, **_k: ([], []))
    client, path = settings_client
    path.write_text(json.dumps({
        "OPENAI_API_KEY": "fixture-openai",
        "OPENROUTER_API_KEY": "fixture-router",
        "OUROBOROS_MODEL": "openai::gpt-main",
        "USE_LOCAL_MAIN": False,
        "OUROBOROS_MODEL_LIGHT": "openai::gpt-light",
        "USE_LOCAL_LIGHT": False,
        "OUROBOROS_MODEL_FALLBACKS": "openrouter::vendor/a, openai::gpt-b",
        "USE_LOCAL_FALLBACK": False,
        "OUROBOROS_WEBSEARCH_BACKEND": "auto",
        "OUROBOROS_WEBSEARCH_MODEL": "openai::gpt-search",
        "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full",
    }), encoding="utf-8")
    assert pc.recorded_revisions(pc.settings_snapshot()) is None

    before = client.get("/api/settings").json()["_meta"]
    old_revs = {row["id"]: row["revision"] for row in before["connections"]}
    old_tokens = before["tokens"]

    if surface == "safety_recheck":
        model_k, account_k, tier_k = SAFETY_RECHECK_KEYS
        url = "/api/owner/safety-model"
        body = {
            "settings": {model_k: "openai::gpt-check", account_k: "", tier_k: "fast"},
            "role_options": "safety_recheck",
            "if_unchanged": {**{k: old_tokens[k] for k in SAFETY_RECHECK_KEYS}, "connection": old_revs["openai"]},
        }
    elif surface == "main":
        url = "/api/owner/safety-model"
        body = {
            "settings": {ROLES: {"main": "fast"}},
            "role_options": "main",
            "role_fast": "main",
            "if_unchanged": {**{k: old_tokens[k] for k in MAIN_BINDING_KEYS}, "connection": old_revs["openai"]},
        }
    elif surface == "light":
        url = "/api/owner/safety-model"
        guard_keys = ("OUROBOROS_MODEL_LIGHT", "USE_LOCAL_LIGHT", ROLES)
        body = {
            "settings": {ROLES: {"light": "fast"}},
            "role_options": "light",
            "role_fast": "light",
            "if_unchanged": {**{k: old_tokens[k] for k in guard_keys}, "connection": old_revs["openai"]},
        }
    elif surface == "fallback":
        url = "/api/settings"
        guard_keys = ("OUROBOROS_MODEL_FALLBACKS", "USE_LOCAL_FALLBACK", *MODEL_ROLE_OPTION_KEYS)
        body = {
            ROLES: {"fallback": ["fast", ""]},
            "role_options": "fallback",
            "role_fast": "fallback:0",
            "if_unchanged": {**{k: old_tokens[k] for k in guard_keys}, "connection": old_revs["openrouter"]},
        }
    else:
        url = "/api/settings"
        guard_keys = ("OUROBOROS_WEBSEARCH_BACKEND", "OUROBOROS_WEBSEARCH_MODEL", ROLES)
        body = {
            ROLES: {"websearch": "fast"},
            "role_options": "websearch",
            "role_fast": "websearch",
            "if_unchanged": {**{k: old_tokens[k] for k in guard_keys}, "connection": old_revs["openai"]},
        }

    with monkeypatch.context() as fail_publish:
        fail_publish.setattr(pc, "record_connection_revisions", lambda *_a, **_kw: None)
        failed = client.post(url, json=body)
    assert failed.status_code == 500 and failed.json()["saved"] is True
    assert failed.json()["post_commit_failed"] == "Fast confirmation"
    assert "connection_revisions" not in failed.json()

    assert pc.recorded_revisions(pc.settings_snapshot()) is None
    retry_meta = client.get("/api/settings").json()["_meta"]
    retry_revs = {row["id"]: row["revision"] for row in retry_meta["connections"]}
    retry_tokens = retry_meta["tokens"]
    retry_guard = {k: (retry_revs[v.partition("#")[0]] if k == "connection" else retry_tokens[k])
                   for k, v in body["if_unchanged"].items()}
    reply = client.post(url, json={**body, "if_unchanged": retry_guard})
    assert reply.status_code == 200, reply.text
    receipt = reply.json()

    after = client.get("/api/settings").json()["_meta"]
    new_revs = {row["id"]: row["revision"] for row in after["connections"]}
    tier_key = SAFETY_RECHECK_KEYS[2] if surface == "safety_recheck" else ROLES
    assert new_revs["openai"] != retry_revs["openai"]
    assert new_revs["openrouter"] != retry_revs["openrouter"]
    assert after["tokens"]["OUROBOROS_MODEL_FALLBACKS"] != retry_tokens["OUROBOROS_MODEL_FALLBACKS"]
    assert receipt["changes"][tier_key]["token"] != retry_tokens[tier_key]
    assert receipt["changes"][tier_key]["token"] == after["tokens"][tier_key]
    assert receipt["connection_revisions"]["openai"] == {"old": retry_revs["openai"], "new": new_revs["openai"]}
    assert receipt["connection_revisions"]["openrouter"] == {
        "old": retry_revs["openrouter"],
        "new": new_revs["openrouter"],
    }
