"""QwenCloud's key and the shared settings seams (#5018): the explicit profile on the real Settings POST, the
compatible keys without it (the built-in pair and the legacy OpenAI fold among them) as they were, and the role
proposals of an install the key is added to.

Synthetic values on the real Settings POST (``gateway/settings.py``), the setup wizard's ``validate_setup_payload``
and ``server_runtime.provider_slot_proposals``; nothing is sent to any provider.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros.provider_connections import connection_rows as _rows
from ouroboros.compatible_profiles import key_move_profile
from ouroboros.secret_masking import mask_settings_secret
from ouroboros.server_runtime import provider_slot_proposals
from ouroboros.settings_setup_contract import validate_setup_payload
from tests import test_deployment_policy as policy
from tests.test_deployment_policy import _owner_app, stored, write_document

install = policy.install  # its isolated data root, as a fixture here


def connection_rows(value) -> list:
    return list(_rows(value))

QWEN = "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1"
FRANKFURT = "https://eu-central-1.maas.qwencloudapi.com/compatible-mode/v1"
GENERIC = "https://llm.example.com/v1"
KEY = "sk-qwen-synthetic"
MOVED = "QWENCLOUD_KEY_ADDRESS_CHANGED"
ROW = {"kind": "openai-compatible", "name": "qwencloud", "label": "QwenCloud", "base_url": QWEN, "api_key": KEY,
       "profile": "qwencloud"}
MANUAL = {"kind": "openai-compatible", "name": "manual", "base_url": QWEN, "api_key": KEY}  # typed by hand, no profile
LAB = {"kind": "openai-compatible", "name": "lab", "base_url": GENERIC, "api_key": "sk-lab"}


def test_one_endpoint_identity_reads_the_shared_fixture():
    """The server's twin of the page's ``qwenCloudDraftProblem`` move check (web/tests/settings_accounts.test.js)."""
    cases = json.loads((Path(__file__).resolve().parent.parent / "web/tests/fixtures/qwencloud_urls.json").read_text())
    rows = [({**ROW, "base_url": a}, {**ROW, "base_url": b}, moves) for a, b, moves in cases["key_moves"]]
    assert [(a["base_url"], b["base_url"]) for a, b, moves in rows if bool(key_move_profile(a, b)) is not moves] == []


def _app(install, monkeypatch):
    from ouroboros.gateway import settings as settings_gateway

    for name in ("_start_supervisor_if_needed_for_request", "_apply_settings_to_env", "_apply_settings_save_side_effects"):
        monkeypatch.setattr(settings_gateway, name, lambda *_a, **_k: None)
    monkeypatch.setattr(settings_gateway, "apply_runtime_provider_defaults", lambda value: (value, False, []))
    app = _owner_app(install)
    app.router.routes.insert(0, Route("/api/settings", settings_gateway.api_settings_get, methods=["GET"]))
    return app


def test_settings_saves_the_profile_at_one_endpoint_and_keeps_its_key_only_there(install, monkeypatch):
    saved = {"TOTAL_BUDGET": 50, "DEEPSEEK_API_KEY": "sk-deepseek-synthetic"}
    write_document(install, saved)
    typed = {**ROW, "base_url": " HTTPS://AP-SOUTHEAST-1.maas.qwencloudapi.com/compatible-mode/v1/\n"}
    with TestClient(_app(install, monkeypatch)) as client:
        added = client.post("/api/settings", json={"OUROBOROS_CONNECTIONS": [typed, LAB]})
        assert added.status_code == 200, added.text
        assert connection_rows(stored(install)["OUROBOROS_CONNECTIONS"]) == [ROW, LAB]  # canonical, profile kept
        assert {key: stored(install).get(key) for key in saved} == saved  # nothing else written
        shown = connection_rows(client.get("/api/settings").json()["OUROBOROS_CONNECTIONS"])
        assert shown[0]["profile"] == "qwencloud" and shown[0]["api_key"] != KEY
        back = client.post("/api/settings", json={"OUROBOROS_CONNECTIONS": shown})  # the page's own round trip
        assert back.status_code == 200 and connection_rows(stored(install)["OUROBOROS_CONNECTIONS"]) == [ROW, LAB]
        before = stored(install)
        plain = {key: value for key, value in shown[0].items() if key != "profile"}
        for rows in ([{**shown[0], "base_url": FRANKFURT}, shown[1]], [plain, shown[1]],
                     [shown[0], {**shown[1], "base_url": QWEN, "profile": "qwencloud"}]):
            answer = client.post("/api/settings", json={"OUROBOROS_CONNECTIONS": rows})
            assert (answer.status_code, answer.json()["code"]) == (409, MOVED), answer.text
            assert KEY not in answer.text and stored(install) == before
        for row in ({**shown[0], "base_url": GENERIC}, {**shown[0], "profile": "dashscope"}):
            answer = client.post("/api/settings", json={"OUROBOROS_CONNECTIONS": [row, shown[1]]})
            assert (answer.status_code, answer.json()["code"]) == (400, "connections_invalid") and stored(install) == before
        fresh = client.post("/api/settings", json={"OUROBOROS_CONNECTIONS": [{**shown[0], "base_url": FRANKFURT,
                                                                                 "api_key": "sk-qwen-frankfurt"}, shown[1]]})
        assert fresh.status_code == 200
        assert connection_rows(stored(install)["OUROBOROS_CONNECTIONS"])[0] == {
            **ROW, "base_url": FRANKFURT, "api_key": "sk-qwen-frankfurt"}  # a typed key goes where it is typed


PAIRS = {"dedicated": ("OPENAI_COMPATIBLE_API_KEY", "OPENAI_COMPATIBLE_BASE_URL"),
         "legacy": ("OPENAI_API_KEY", "OPENAI_BASE_URL")}


@pytest.mark.parametrize("pair", PAIRS)
def test_the_built_in_pairs_and_a_hand_typed_key_at_that_address_save_as_before(install, monkeypatch, pair):
    """No profile, no QwenCloud rule: the address alone writes as it did, as the legacy OpenAI fold does it (its key's
    Save and its Base URL's auto-save are separate writes), and a named key typed at it moves with its masked key."""
    key, base = PAIRS[pair]
    with TestClient(_app(install, monkeypatch)) as client:
        for change in ({base: FRANKFURT}, {base: GENERIC}, {base: ""}):
            write_document(install, {"TOTAL_BUDGET": 50, base: QWEN, key: KEY})
            shown = client.get("/api/settings").json()
            for body in (change, {**change, key: shown[key]}):  # the address alone, or with the key sent back masked
                answer = client.post("/api/settings", json=body)
                assert answer.status_code == 200, (body, answer.text)
                assert stored(install)[key] == KEY and stored(install)[base] == change[base]
        write_document(install, {"TOTAL_BUDGET": 50, "OUROBOROS_CONNECTIONS": [MANUAL]})
        [shown] = connection_rows(client.get("/api/settings").json()["OUROBOROS_CONNECTIONS"])
        answer = client.post("/api/settings", json={"OUROBOROS_CONNECTIONS": [{**shown, "base_url": FRANKFURT}]})
        assert answer.status_code == 200 and connection_rows(stored(install)["OUROBOROS_CONNECTIONS"]) == [
            {**MANUAL, "base_url": FRANKFURT}]


def test_setup_saves_the_built_in_pair_at_that_address_as_before():
    draft = {"OUROBOROS_MODEL": "openai-compatible::qwen3.8-flash", "TOTAL_BUDGET": 10}
    for key, base in PAIRS.values():
        prepared, error = validate_setup_payload({**draft, base: FRANKFURT, key: mask_settings_secret(key, KEY)},
                                                 {base: QWEN, key: KEY})
        assert error is None and prepared.get(key, KEY) == KEY


ROLES = ("OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS")
SUBAGENTS = json.dumps({"items": [{"subagent_id": "qwen-helper", "route": {
    "kind": "api_model", "target_id": "openai-compatible@qwencloud::qwen3.8-flash"}}]})
DEEPSEEK = {"DEEPSEEK_API_KEY": "sk-deepseek-synthetic"}
STATES = {
    "deepseek": DEEPSEEK,
    "deepseek+anthropic": {**DEEPSEEK, "ANTHROPIC_API_KEY": "sk-ant-synthetic"},
    "openrouter": {"OPENROUTER_API_KEY": "sk-or-synthetic"},
    "manual+deepseek": {**DEEPSEEK, "OUROBOROS_CONNECTIONS": [MANUAL]},
    "manual+anthropic": {"ANTHROPIC_API_KEY": "sk-ant-synthetic", "OUROBOROS_CONNECTIONS": [MANUAL]},
    "builtin-compatible+deepseek": {**DEEPSEEK, "OPENAI_COMPATIBLE_BASE_URL": QWEN, "OPENAI_COMPATIBLE_API_KEY": KEY},
    "deepseek, main chosen": {**DEEPSEEK, "OUROBOROS_MODEL": "deepseek::deepseek-pro"},
}
USES = {"unused": {}, "main": {"OUROBOROS_MODEL": "openai-compatible@qwencloud::qwen3.8-flash"},
        "agent only": {"OUROBOROS_SUBAGENTS": SUBAGENTS}}


@pytest.mark.parametrize("by_key_only", [False, True], ids=["effective", "key-only"])
@pytest.mark.parametrize("use", USES)
@pytest.mark.parametrize("state", STATES)
def test_a_qwencloud_key_moves_no_proposal_for_a_role_it_was_not_chosen_for(state, use, by_key_only):
    """Every proposal for a role the owner has not chosen stays what the install proposed before the key was added,
    whether the key is unused, chosen for Main or named only by an agent; an authored value is never proposed over."""
    before = {**STATES[state], **USES[use]}
    rows = [*before.get("OUROBOROS_CONNECTIONS", []), ROW]
    # Before the key no Main chose it: a Main naming an absent row is a removed row's, which recruits no other key.
    alone = provider_slot_proposals(dict(STATES[state] if use == "main" else before), by_key_only=by_key_only)
    beside = provider_slot_proposals({**before, "OUROBOROS_CONNECTIONS": rows}, by_key_only=by_key_only)
    assert {role: beside[role] for role in ROLES} == {role: alone[role] for role in ROLES}


def test_a_qwencloud_key_alone_proposes_what_any_compatible_key_alone_does():
    """With no other provider its Light and Fallbacks follow Main (blank), as a generic compatible install's do."""
    alone, generic = (provider_slot_proposals({"OUROBOROS_CONNECTIONS": [row]}) for row in (ROW, LAB))
    assert {role: alone[role] for role in ROLES} == {role: generic[role] for role in ROLES}
    assert alone["OUROBOROS_MODEL_LIGHT"] == alone["OUROBOROS_MODEL_FALLBACKS"] == ""
