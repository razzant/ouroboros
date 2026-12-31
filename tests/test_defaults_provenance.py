"""Shipped defaults reach only what nobody chose: the owner's defaults decisions at the consumers.

Each test drives a product seam over a real settings file and environment — the task-start
snapshot every route consumer reads, the Settings save, the owner-endpoint write seam, the
read seam's factory catalog and the review pool built from it, a delegated row's dispatch,
the LLM route resolver, the onboarding preset compiler and setup contract, the Colab
builder — never a private helper alone.

* A saved model value survives as written, blank and default-equal included; only the
  spelling migration onto the exclusive provider applies. A route without access stays
  honestly unavailable.
* An absent value follows the configured access on every read; a save that does not edit
  a slot or a never-configured catalog does not author it (an Agents edit or the wizard's
  Finish does), and an incidental writer lands only its own field under the lock.
* The factory catalog follows the reachable Main (no imaginary OpenRouter panel), carries
  the wizard's Auto helpers on a never-configured install, and keeps its reviewer count and
  effort; a local row runs locally for review and delegation alike. The process's own
  projection of it is no operator catalog, and no Light helper stands in for a Main without access.
* A dedicated compatible endpoint is one pair with its own key (blank = no auth).
* An unused advisory model never refuses a preset; a catalog with none of the generations
  the policy names is a typed refusal, never a fallback to an older one.
"""

from __future__ import annotations

import json
import os

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from tests._safety_fixtures import pin_safety_model, settings_install as install_fixture
from tests._cases import chosen_rows
install = install_fixture

from ouroboros import config as cfg
from ouroboros import review_pool_migration as m
from ouroboros.provider_models import ANTHROPIC_DIRECT_DEFAULTS, OPENAI_DIRECT_DEFAULTS
from ouroboros.settings_defaults import OPENROUTER_HELPER_DEFAULTS, OPENROUTER_REVIEW_DEFAULTS, SETTINGS_DEFAULTS

SUBAGENTS = "OUROBOROS_SUBAGENTS"
SLOTS = ("OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS")
ANTHROPIC = (ANTHROPIC_DIRECT_DEFAULTS["main"], ANTHROPIC_DIRECT_DEFAULTS["light"], ANTHROPIC_DIRECT_DEFAULTS["fallback"])
OPENAI = (OPENAI_DIRECT_DEFAULTS["main"], OPENAI_DIRECT_DEFAULTS["light"], OPENAI_DIRECT_DEFAULTS["fallback"])
SHIPPED = tuple(SETTINGS_DEFAULTS[key] for key in SLOTS)
ROUTER_HELPERS = [model for _row_id, model, _use in OPENROUTER_HELPER_DEFAULTS]  # beside a reachable OpenRouter
ONLY = "_local_fallback_only"  # the local runtime chosen alone as the fallback, as the document holds it


def _write(path, document):
    path.write_text(json.dumps(document), encoding="utf-8")


def _saved(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _task_start():
    """What a task starts with: the normalized projection every route consumer reads."""
    from ouroboros.subagent_runtime import apply_task_start_settings

    return apply_task_start_settings()


def _slots(snapshot):
    return tuple(snapshot.settings.get(key) for key in SLOTS)


def _items(settings):
    return json.loads(settings[SUBAGENTS])["items"] if str(settings.get(SUBAGENTS) or "").strip() else []


def _pool_targets(settings):
    from ouroboros.reviewer_slot_config import review_pool_rows

    return [row.target_id for row in review_pool_rows(settings)]


# --- 2A: saved values survive, absent values follow the configured access ----------------


@pytest.mark.parametrize("document, key, expected", [
    ({"ANTHROPIC_API_KEY": "k", "OUROBOROS_MODEL": "anthropic::claude-opus-4-8"},
     "OUROBOROS_MODEL", "anthropic::claude-opus-4-8"),
    ({"OPENAI_API_KEY": "k", "OUROBOROS_MODEL_LIGHT": "openai::gpt-5.4-mini"},
     "OUROBOROS_MODEL_LIGHT", "openai::gpt-5.4-mini"),
    ({"ANTHROPIC_API_KEY": "k", "OUROBOROS_MODEL": "anthropic::claude-opus-5"},
     "OUROBOROS_MODEL", "anthropic::claude-opus-5"),
], ids=["former-anthropic-default", "former-openai-light", "pre-refresh-default"])
def test_a_saved_model_name_survives_even_when_it_equals_a_default(install, document, key, expected):
    _write(install, document)
    assert _task_start().settings[key] == expected


def test_an_explicit_route_without_access_stays_unavailable_not_rerouted(install):
    from ouroboros.provider_models import model_has_credentials
    from ouroboros.settings_integrity import task_settings_scope

    _write(install, {"ANTHROPIC_API_KEY": "k", "OUROBOROS_MODEL": "google/gemini-3.8-flash"})
    snapshot = _task_start()
    assert snapshot.settings["OUROBOROS_MODEL"] == "google/gemini-3.8-flash"
    with task_settings_scope(snapshot):
        assert model_has_credentials("google/gemini-3.8-flash") is False


@pytest.mark.parametrize("dotted, direct", [("claude-opus-4.6", "claude-opus-4-6"), ("claude-opus-5.5", "claude-opus-5-5"),
                                            ("claude-sonnet-5.5", "claude-sonnet-5-5"),
                                            ("claude-haiku-4.5", "claude-haiku-4-5")])
def test_spelling_migration_onto_the_exclusive_provider_is_not_a_generation_replacement(install, dotted, direct):
    from ouroboros.llm import LLMClient

    _write(install, {"ANTHROPIC_API_KEY": "k", "OUROBOROS_MODEL": f"anthropic/{dotted}"})
    assert _task_start().settings["OUROBOROS_MODEL"] == f"anthropic::{direct}"
    assert LLMClient()._resolve_remote_target(f"anthropic::{dotted}")["resolved_model"] == direct
    assert LLMClient()._resolve_remote_target(f"anthropic/{dotted}")["resolved_model"] == (
        f"anthropic/{dotted}"), "the router keeps its own slug"


def test_every_shipped_direct_default_is_reached_from_the_routers_spelling_of_the_same_model():
    """The id the router lists for a model a direct key proposes (Anthropic with a dot, Z.ai as ``z-ai``) moves onto
    exactly that proposal; an id that differs from the provider's own in more than the dot stays as written."""
    import re

    from ouroboros.provider_models import ZAI_DIRECT_DEFAULTS, migrate_model_value

    for provider, vendor, defaults in (("anthropic", "anthropic", ANTHROPIC_DIRECT_DEFAULTS), ("zai", "z-ai", ZAI_DIRECT_DEFAULTS)):
        for direct in filter(None, defaults.values()):
            native = direct.partition("::")[2]
            listed = re.sub(r"-(\d+)-(\d+)$", r"-\1.\2", native) if provider == "anthropic" else native
            assert migrate_model_value(provider, f"{vendor}/{listed}") == direct
    assert migrate_model_value("aimlapi", "aimlapi::anthropic/claude-sonnet-5.5") == "aimlapi::anthropic/claude-sonnet-5.5"
    assert migrate_model_value("anthropic", "anthropic/claude-3.7-sonnet") == "anthropic::claude-3.7-sonnet"


def test_saved_blank_light_and_fallbacks_keep_their_meaning_end_to_end(install, monkeypatch):
    """Blank Light inherits Main; blank Fallbacks is "no cross-model fallback" — through the
    loader, the environment projection and the chain parser, even beside the legacy alias."""
    from ouroboros.model_slots import get_fallback_models, get_light_model, parse_fallback_chain
    from ouroboros.settings_integrity import task_settings_scope

    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACK", "anthropic::claude-legacy-alias")
    _write(install, {"ANTHROPIC_API_KEY": "k", "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_FALLBACKS": ""})
    snapshot = _task_start()
    assert _slots(snapshot) == (ANTHROPIC[0], "", "")
    with task_settings_scope(snapshot):
        assert get_light_model() == ANTHROPIC[0]
        assert parse_fallback_chain() == [] and get_fallback_models() == []


def test_the_legacy_fallback_alias_still_serves_a_process_with_no_modern_chain(monkeypatch):
    from ouroboros.model_slots import parse_fallback_chain

    monkeypatch.delenv("OUROBOROS_MODEL_FALLBACKS", raising=False)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACK", "a/one, b/two")
    assert parse_fallback_chain() == ["a/one", "b/two"]


@pytest.mark.parametrize(("env", "expected", "document"), [
    pytest.param({"ANTHROPIC_API_KEY": "k"}, ANTHROPIC, None, id='anthropic-no-file'),
    pytest.param({"OPENAI_API_KEY": "k"}, OPENAI, {}, id='openai-raw-empty'),
    pytest.param({"OPENROUTER_API_KEY": "k"}, SHIPPED, {"TOTAL_BUDGET": 50.0}, id='openrouter-unrelated-key'),
    pytest.param({"GIGACHAT_ACCESS_TOKEN": "k"}, ("gigachat::GigaChat-2-Max",) * 3, None, id='gigachat-launch-token'),
    pytest.param({"ANTHROPIC_API_KEY": "k", "GIGACHAT_ACCESS_TOKEN": "k"}, ANTHROPIC, None,
                 id='a-key-beside-that-token'),
    pytest.param({"ANTHROPIC_API_KEY": "k"}, ANTHROPIC, {"OPENAI_BASE_URL": "https://forgotten.example/v1"},
                 id='anthropic-beside-an-address-without-its-key'),
])
def test_absent_slots_follow_the_configured_access_on_every_read(install, monkeypatch, document, env, expected):
    if document is not None:
        _write(install, document)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert _slots(_task_start()) == expected


def test_a_local_only_install_leaves_unauthored_light_and_fallbacks_on_main(install):
    _write(install, {"USE_LOCAL_MAIN": True, "LOCAL_MODEL_SOURCE": "/models/m.gguf"})
    assert _slots(_task_start())[1:] == ("", "")
    _write(install, {"USE_LOCAL_MAIN": True, "LOCAL_MODEL_SOURCE": "/models/m.gguf",
                     "OUROBOROS_MODEL_LIGHT": "openai/gpt-5.6-luna"})
    assert _task_start().settings["OUROBOROS_MODEL_LIGHT"] == "openai/gpt-5.6-luna", "a saved choice is kept"


def _settings_app(monkeypatch):
    from ouroboros.gateway import settings as settings_mod

    monkeypatch.setattr(settings_mod, "_start_supervisor_if_needed_for_request", lambda *_a, **_k: False)
    monkeypatch.setattr(settings_mod, "_apply_settings_save_side_effects", lambda *_a, **_k: None)
    app = Starlette(routes=[Route("/api/settings", endpoint=settings_mod.api_settings_post, methods=["POST"])])
    app.state.drive_root = cfg.DATA_DIR
    app.state.repo_dir = cfg.DATA_DIR
    return app


def test_a_settings_save_that_does_not_edit_a_slot_does_not_author_it(install, monkeypatch):
    """The Settings form posts every model role; a slot absent on disk and posted back exactly
    as the save read it stays unauthored, so switching provider keys moves its proposal along —
    also after this process projected the proposals (our echo, no operator's variable)."""
    from ouroboros.server_runtime import apply_runtime_provider_defaults

    _write(install, {"OPENROUTER_API_KEY": "sk-or-present-key"})
    assert _slots(_task_start()) == SHIPPED
    shown = apply_runtime_provider_defaults(cfg.load_settings())[0]
    assert tuple(shown[key] for key in SLOTS) == SHIPPED
    # Keep this defaults test independent of the owner-only inherited-checker ratchet.
    pin_safety_model()
    response = TestClient(_settings_app(monkeypatch)).post("/api/settings", json={
        "OPENROUTER_API_KEY": "", "ANTHROPIC_API_KEY": "sk-ant-present-key",
        **{key: shown[key] for key in SLOTS}})
    assert response.status_code == 200, response.text
    stored = json.loads(install.read_text(encoding="utf-8"))
    assert not set(SLOTS) & set(stored), stored
    assert _slots(_task_start()) == ANTHROPIC
    # An edited slot is authored; the untouched ones still are not.
    response = TestClient(_settings_app(monkeypatch)).post("/api/settings", json={
        **{key: _task_start().settings[key] for key in SLOTS}, "OUROBOROS_MODEL_LIGHT": ""})
    assert response.status_code == 200, response.text
    stored = json.loads(install.read_text(encoding="utf-8"))
    assert stored["OUROBOROS_MODEL_LIGHT"] == "" and "OUROBOROS_MODEL" not in stored
    assert _slots(_task_start()) == (ANTHROPIC[0], "", ANTHROPIC[2])


@pytest.mark.parametrize("document", [
    {"ANTHROPIC_API_KEY": "sk-ant-present-key", "DEEPSEEK_API_KEY": "sk-ds-present-key"},
    # The legacy compatible pair still saved with its connection switched off: no compatible access is left.
    {"ANTHROPIC_API_KEY": "sk-ant-present-key", "DEEPSEEK_API_KEY": "sk-ds-present-key",
     "OPENAI_API_KEY": "sk-legacy-present-key", "OPENAI_BASE_URL": "http://127.0.0.1:9/v1",
     "OUROBOROS_CONNECTIONS": [{"kind": "openai-compatible", "name": "default", "enabled": False}]},
], ids=["two-direct-keys", "legacy-pair-connection-off"])
def test_several_direct_keys_keep_unauthored_light_and_fallbacks_on_main_across_saves(install, monkeypatch, document):
    """Owner 2026-11-22: several direct keys and no router run Light on Main and no fallback chain. Settings saves
    that post those slots back as shown author neither, so OpenRouter brings its defaults and takes them away."""
    main = "anthropic::claude-opus-5-5"
    _write(install, {**document, "OUROBOROS_MODEL": main})
    pin_safety_model()
    client = _settings_client(monkeypatch)

    def save(**changes):
        shown = client.get("/api/settings").json()
        response = client.post("/api/settings", json={**{slot: shown[slot] for slot in SLOTS}, **changes})
        assert response.status_code == 200, response.text
        assert not set(SLOTS[1:]) & set(json.loads(install.read_text(encoding="utf-8")))
        return _slots(_task_start())

    assert _slots(_task_start()) == (main, "", "")
    assert save(TOTAL_BUDGET="25") == (main, "", "")
    assert save(OPENROUTER_API_KEY="sk-or-present-key") == (main, *SHIPPED[1:])
    assert save(OPENROUTER_API_KEY="") == (main, "", "")


@pytest.mark.parametrize("pinned", [False, True], ids=["inherited-checker", "pinned-checker"])
@pytest.mark.parametrize("operator_main", [False, True], ids=["saved-main", "operator-main"])
def test_a_compatible_server_keeps_unauthored_light_and_fallbacks_on_main_across_ordinary_saves(
        install, monkeypatch, operator_main, pinned):
    """A compatible server and no router (owner 2026-11-29): Light and Fallbacks stay unauthored and blank through an
    unrelated Settings save, and the checker it inherits (Light, so Main) is the same one before and after it, whether
    Main is saved or an operator's variable and whether the owner pinned the checker. Adding OpenRouter brings its
    shipped ids, as beside several direct keys."""
    from ouroboros.safety_config import safety_configuration

    main = "openai-compatible::served-model"
    if operator_main:
        monkeypatch.setenv("OUROBOROS_MODEL", main)
    _write(install, {"OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:9/v1", **({} if operator_main else {"OUROBOROS_MODEL": main})})
    if pinned:
        pin_safety_model()
    client = _settings_client(monkeypatch)
    checker = lambda: safety_configuration(cfg.load_settings())[:2]  # noqa: E731
    assert _slots(_task_start()) == (main, "", "") and checker() == (("fixture/checker" if pinned else main), False)
    before = checker()

    def save(**changes):
        shown = client.get("/api/settings").json()
        response = client.post("/api/settings", json={**{slot: shown[slot] for slot in SLOTS}, **changes})
        assert response.status_code == 200, response.text
        assert not set(SLOTS[1:]) & set(json.loads(install.read_text(encoding="utf-8")))
        return _slots(_task_start())

    assert save(TOTAL_BUDGET="25") == (main, "", "") and checker() == before
    assert save(OPENROUTER_API_KEY="sk-or-present-key") == (main, *SHIPPED[1:])


def test_a_provider_save_beside_an_old_global_tier_lets_the_proposed_light_keep_the_checkers_tier(install, monkeypatch):
    """A document with the retired global tier and no role map: adding OpenRouter proposes Light, which then takes the
    old tier as its own, so the checker following it moves only by that proposal and the save is no Safety change."""
    from ouroboros.model_slots import resolve_processing_preference

    legacy, main = "OUROBOROS_PROCESSING_PREFERENCE", "openai-compatible::served-model"
    monkeypatch.delenv(legacy, raising=False)
    _write(install, {"OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:9/v1", "OUROBOROS_MODEL": main, legacy: "fast"})
    client = _settings_client(monkeypatch)
    tier = lambda: resolve_processing_preference("safety", settings=cfg.load_settings())  # noqa: E731
    assert tier() == "fast"
    shown = client.get("/api/settings").json()
    response = client.post("/api/settings", json={**{slot: shown[slot] for slot in SLOTS},
                                                  "OPENROUTER_API_KEY": "sk-or-present-key"})
    assert response.status_code == 200, response.text
    saved = cfg.role_tier_document(_saved(install))
    assert saved[legacy] == "fast" and "OUROBOROS_MODEL_PROCESSING_PREFERENCES" not in saved
    assert _slots(_task_start()) == (main, *SHIPPED[1:]) and tier() == "fast"


@pytest.mark.parametrize("saved, posted, warned", [
    ({"OUROBOROS_MODEL_HEAVY": "openai/gpt-5.5"}, {"TOTAL_BUDGET": 25}, False),
    ({}, {"OUROBOROS_MODEL": "openai/fixture-main"}, True),
    ({}, {"OUROBOROS_MODEL_FALLBACKS": "google/fixture-spare,openai/fixture-spare"}, True),
    ({}, {"OUROBOROS_MODEL": "openai/fixture-main", "OPENROUTER_API_KEY": "sk-or-present-key"}, False),
], ids=["only-the-retired-heavy-cleared", "main-respelled", "a-later-fallback-respelled", "the-router-serves-that-id"])
def test_a_save_speaks_of_normalized_routing_only_when_it_respelled_a_slot(install, monkeypatch, saved, posted, warned):
    _write(install, {"OPENAI_API_KEY": "sk-openai-present-key", **dict(zip(SLOTS, OPENAI)), **saved})
    pin_safety_model()
    response = _settings_client(monkeypatch).post("/api/settings", json=posted)
    assert response.status_code == 200, response.text
    said = [text for text in response.json().get("warnings", []) if text.startswith("Normalized direct-provider routing")]
    assert len(said) == warned


@pytest.mark.parametrize("key, value, runs", [
    ("OUROBOROS_MODEL", "anthropic::claude-operator-main", "anthropic::claude-operator-main"),
    ("OUROBOROS_MODEL_LIGHT", "anthropic::claude-operator-light", "anthropic::claude-operator-light"),
    ("OUROBOROS_MODEL", "anthropic/claude-sonnet-5", "anthropic::claude-sonnet-5"),  # read respelled onto the provider
], ids=["main", "light", "respelled"])
def test_an_operator_variable_slot_survives_an_unrelated_save_in_this_process_and_every_next_task(
        install, monkeypatch, key, value, runs):
    """An operator's variable sets a slot the document does not (2A). An unrelated Settings save posts it back as GET
    showed it: it is neither authored nor replaced by a proposal, so this process and each next task run it as the
    operator wrote it — the projection never records the operator's value, respelled or not, as our echo."""
    monkeypatch.setenv(key, value)
    _write(install, {"ANTHROPIC_API_KEY": "sk-ant-present-key"})
    client = _settings_client(monkeypatch)
    shown = client.get("/api/settings").json()
    response = client.post("/api/settings", json={"TOTAL_BUDGET": "25", **{slot: shown[slot] for slot in SLOTS}})
    assert response.status_code == 200, response.text
    assert key not in json.loads(install.read_text(encoding="utf-8"))
    assert [_task_start().settings[key] for _task in range(2)] == [runs, runs]


@pytest.mark.parametrize("as_shown", [False, True], ids=["box-only", "row-as-shown"])
def test_the_fallback_box_moves_a_chain_nobody_chose_and_keeps_a_chosen_one(install, monkeypatch, as_shown):
    """Main on a named engine and Fallbacks never chosen: the ticked box proposes ``<Main> (local)``, and a typed network
    chain on another computer is still refused. Clearing the box, alone as the Models page posts it or beside that chain
    as shown, leaves the chain unchosen rather than reading the label as a network id on another computer: no chain while
    the box is clear, the label once it is ticked again. Remove saves no chain, and that blank stays through both. The
    local model ticked on the only, new fallback (Settings › Models) keeps the blank on its read token and saves the choice
    beside it, which names the lane; clearing the box ends the choice, and the blank means no chain again."""
    main, key = "claudexor@studio::codex=fixture-main", "OUROBOROS_MODEL_FALLBACKS"
    _write(install, {"OUROBOROS_MODEL": main, "OPENAI_API_KEY": "sk-openai-present-key", "USE_LOCAL_FALLBACK": True})
    pin_safety_model()
    client = _settings_client(monkeypatch)

    def save(**changes):
        response = client.post("/api/settings", json=changes)
        assert response.status_code == 200, response.text
        return _saved(install).get(key), _task_start().settings[key]

    shown = client.get("/api/settings").json()[key]
    assert shown == f"{main} (local)"
    refused = client.post("/api/settings", json={key: "claudexor@studio::codex=fixture-spare", "USE_LOCAL_FALLBACK": False})
    assert refused.status_code == 400 and refused.json()["code"] == "remote_route_role_invalid", refused.text
    assert save(USE_LOCAL_FALLBACK=False, **({key: shown} if as_shown else {})) == (None, "")
    assert save(USE_LOCAL_FALLBACK=True) == (None, shown)
    assert save(**{key: "", "USE_LOCAL_FALLBACK": False}) == ("", ""), "Remove"
    for box in (False, True):
        assert save(USE_LOCAL_FALLBACK=box) == ("", ""), "a blank saved without the choice is no chain"
    read = client.get("/api/settings").json()
    assert read["_meta"]["effects"][ONLY] == "next_call", "its Save says it applies from the next model call"
    chosen = client.post("/api/settings", json={ONLY: True, "if_unchanged": {key: read["_meta"]["tokens"][key]}})
    assert chosen.status_code == 200, chosen.text
    assert "no_changes" not in chosen.json(), "the choice alone moves the chain in force"
    assert (_saved(install).get(key), _saved(install).get(ONLY), _task_start().settings[key]) == ("", True, shown)
    assert save(USE_LOCAL_FALLBACK=False) == ("", "") and ONLY not in _saved(install)


def test_a_save_read_before_the_local_only_choice_is_refused_and_keeps_it(install, monkeypatch):
    """The local-only choice changes the effective chain and its token even though the saved chain stays blank.
    A save using the earlier token is refused; the same edit using the new token replaces the local-only choice."""
    main, key = "claudexor::codex=fixture-main", "OUROBOROS_MODEL_FALLBACKS"
    _write(install, {"OUROBOROS_MODEL": main, "OPENAI_API_KEY": "sk-openai-present-key", key: "", "USE_LOCAL_FALLBACK": True})
    pin_safety_model()
    client = _settings_client(monkeypatch)
    keys = (key, "USE_LOCAL_FALLBACK")
    stale = {k: v for k, v in client.get("/api/settings").json()["_meta"]["tokens"].items() if k in keys}
    assert set(stale) == set(keys), stale
    chosen = client.post("/api/settings", json={ONLY: True, "if_unchanged": {key: stale[key]}})
    assert chosen.status_code == 200 and "no_changes" not in chosen.json(), chosen.text
    network = {key: "openai::fixture-reserve", "USE_LOCAL_FALLBACK": False}
    refused = client.post("/api/settings", json={**network, "if_unchanged": stale})
    assert refused.status_code == 409 and refused.json()["code"] == "settings_changed_elsewhere", refused.text
    assert (_saved(install)[key], _saved(install).get(ONLY), _saved(install)["USE_LOCAL_FALLBACK"]) == ("", True, True)
    fresh = {k: v for k, v in client.get("/api/settings").json()["_meta"]["tokens"].items() if k in keys}
    assert fresh[key] != stale[key] and fresh["USE_LOCAL_FALLBACK"] == stale["USE_LOCAL_FALLBACK"]
    landed = client.post("/api/settings", json={**network, "if_unchanged": fresh})
    assert landed.status_code == 200, landed.text
    assert (_saved(install)[key], ONLY in _saved(install)) == ("openai::fixture-reserve", False)


def test_a_local_only_fallback_cleared_again_keeps_an_operators_chain_off(install, monkeypatch):
    """A saved blank keeps off the paid chain an operator's variable names. The local model ticked on the only, new
    fallback (Settings › Models) keeps that blank beside the choice that names the lane; clearing the box ends the
    choice, so the next start runs no chain."""
    main, key = "claudexor::codex=fixture-main", "OUROBOROS_MODEL_FALLBACKS"
    _write(install, {"OUROBOROS_MODEL": main, "OPENAI_API_KEY": "sk-openai-present-key", key: ""})
    pin_safety_model()
    client = _settings_client(monkeypatch)

    def start():  # the server's, with the operator's variable as its shell sets it
        monkeypatch.setenv(key, "openai::operator-reserve")
        return _task_start().settings[key]

    assert start() == ""
    token = client.get("/api/settings").json()["_meta"]["tokens"][key]
    ticked = client.post("/api/settings", json={"USE_LOCAL_FALLBACK": True, ONLY: True, "if_unchanged": {key: token}})
    assert ticked.status_code == 200, ticked.text
    assert (_saved(install)[key], _saved(install)[ONLY], start()) == ("", True, f"{main} (local)")
    cleared = client.post("/api/settings", json={"USE_LOCAL_FALLBACK": False})
    assert cleared.status_code == 200, cleared.text
    assert (_saved(install)[key], ONLY in _saved(install), start()) == ("", False, "")


@pytest.mark.parametrize("found, off, on", [
    ({"OUROBOROS_MODEL_FALLBACKS": ""}, "", "claudexor::codex=fixture-main (local)"),
    ({}, "openai::fixture-reserve", "openai::fixture-reserve"),
], ids=["saved-blank", "never-saved"])
def test_a_local_only_fallback_keeps_the_chain_it_found_through_a_cold_start(install, monkeypatch, found, off, on):
    """The local model ticked on the only, new fallback, the app started again with the operator's usual
    variables, the box cleared, started again. The chain found stays the owner's or the administrator's through all of
    it: a saved blank keeps the operator's paid chain off on every start, the lane named beside it from the choice only
    while the box stays ticked; a chain never saved keeps the operator's variable, and no choice is stored for it."""
    from ouroboros.settings_integrity import PROJECTED_PROPOSALS_ENV, PROJECTED_SETTINGS_ENV

    main, key = "claudexor::codex=fixture-main", "OUROBOROS_MODEL_FALLBACKS"
    _write(install, {"OUROBOROS_MODEL": main, "OPENAI_API_KEY": "sk-openai-present-key", **found})
    pin_safety_model()

    def launch():  # a new process from the operator's shell: its variable set, nothing an earlier one projected
        for name in (PROJECTED_PROPOSALS_ENV, PROJECTED_SETTINGS_ENV):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv(key, "openai::fixture-reserve")
        return _settings_client(monkeypatch)

    def state():
        document = _saved(install)
        return document.get(key, "absent"), document.get(ONLY), _task_start().settings[key]

    chain = found.get(key, "absent")
    client = launch()
    assert state() == (chain, None, off)
    tokens = client.get("/api/settings").json()["_meta"]["tokens"]
    ticked = client.post("/api/settings", json={"USE_LOCAL_FALLBACK": True, ONLY: True,
                                                "if_unchanged": {k: tokens[k] for k in (key, "USE_LOCAL_FALLBACK")}})
    assert ticked.status_code == 200, ticked.text
    choice = True if found else None
    assert state() == (chain, choice, on)
    client = launch()
    assert state() == (chain, choice, on), "the start keeps the chain the choice stood beside"
    cleared = client.post("/api/settings", json={"USE_LOCAL_FALLBACK": False})
    assert cleared.status_code == 200, cleared.text
    assert state() == (chain, None, off)
    launch()
    assert state() == (chain, None, off), "no paid chain the owner did not choose comes on"


def test_an_owner_endpoint_write_does_not_materialize_unauthored_slots_or_the_factory_catalog(install, monkeypatch):
    from ouroboros.gateway.owner_settings import _owner_update_settings

    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-only-credential")
    _write(install, {"OUROBOROS_UI_LANGUAGE": ""})
    _owner_update_settings(lambda current: {**current, "OUROBOROS_UI_LANGUAGE": "ru"})
    stored = json.loads(install.read_text(encoding="utf-8"))
    assert stored["OUROBOROS_UI_LANGUAGE"] == "ru"
    assert not set(SLOTS) & set(stored) and not str(stored.get(SUBAGENTS) or "").strip(), stored
    assert not stored.get("OPENAI_API_KEY"), "the environment's credential is not written into the document"
    settings = cfg.load_settings()
    assert _slots(_task_start()) == OPENAI
    assert _pool_targets(settings) == [OPENAI[0]]


# D: an unrelated Settings save leaves a never-configured catalog to the read; an Agents edit or the wizard's
# Finish authors one, and a saved one stays the owner's (owner decision, quiz 8cda9017).


def _settings_client(monkeypatch):
    from ouroboros.gateway import onboarding as gw_onboarding
    from ouroboros.gateway import safety_settings
    from ouroboros.gateway import settings as settings_mod

    app = _settings_app(monkeypatch)
    app.router.routes += [
        Route("/api/settings", endpoint=settings_mod.api_settings_get, methods=["GET"]),
        Route("/api/owner/safety-model", endpoint=safety_settings.api_owner_safety_model, methods=["POST"]),
        Route("/api/onboarding/subagents/preview", endpoint=gw_onboarding.api_onboarding_subagents_preview,
              methods=["POST"]),
        Route("/api/onboarding/complete", endpoint=gw_onboarding.api_onboarding_complete, methods=["POST"])]
    return TestClient(app)


@pytest.mark.parametrize("posted", ["omitted", "as-read", "as-object"])
def test_an_unrelated_settings_save_leaves_a_never_configured_catalog_to_the_read(install, monkeypatch, posted):
    """Settings posts the catalog it loaded with every save. Posted back unchanged (as read, or as the page's
    object) or not at all, a never-configured install's factory catalog stays off the document, so a later Main
    and access change moves it: at the next task start, and in the canonical settings view, which
    ``GET /api/review-pool`` reads. No catalog fetch checks its ids for an owner's typo: nobody typed them."""
    from ouroboros.gateway import settings as settings_mod

    checked = []
    monkeypatch.setattr(settings_mod, "_unrecognised_review_models", lambda models: checked.append(models) or [])
    _write(install, {"ANTHROPIC_API_KEY": "sk-ant-present-key"})
    pin_safety_model()
    client = _settings_client(monkeypatch)
    for changes in ({"TOTAL_BUDGET": "25"},
                    {"OPENAI_API_KEY": "sk-openai-present-key", "ANTHROPIC_API_KEY": "", "OUROBOROS_MODEL": OPENAI[0]}):
        shown = client.get("/api/settings").json()[SUBAGENTS]
        catalog = {"omitted": {}, "as-read": {SUBAGENTS: shown}, "as-object": {SUBAGENTS: json.loads(shown)}}[posted]
        response = client.post("/api/settings", json={**changes, **catalog})
        assert response.status_code == 200, response.text
        assert SUBAGENTS not in json.loads(install.read_text(encoding="utf-8"))
        assert client.get("/api/settings").json()["_meta"]["available_subagents"]["automatic"] is True
    assert SUBAGENTS not in os.environ
    assert _pool_targets(None) == [OPENAI[0]] and checked == []
    assert _pool_targets(_task_start().settings) == [OPENAI[0]]


WIZARD = {"ANTHROPIC_API_KEY": "sk-ant-present-key", "OUROBOROS_MODEL": ANTHROPIC[0], "TOTAL_BUDGET": 25.0,
          "OUROBOROS_PER_TASK_COST_USD": 5.0, "OUROBOROS_REVIEW_ENFORCEMENT": "advisory",
          "OUROBOROS_RUNTIME_MODE": "advanced", "subscriptionsConnected": False}
AGENTS_EDITS = {  # the owner's edit of the shown factory catalog in Settings → Agents
    "reviewer-effort": lambda catalog: next(row for row in catalog["items"] if row.get("review_eligible")).update(
        effort="xhigh"),
    "helper-removed": lambda catalog: catalog["items"].pop(0),
    "delegation-off": lambda catalog: catalog.update(enabled=False),
    "emptied": lambda catalog: catalog.update(items=[]),
}


@pytest.mark.parametrize("origin", chosen_rows([*AGENTS_EDITS, "saved-equal-to-factory", "wizard-finish"], 0, 3, 5))
def test_an_authored_catalog_stays_the_owners_through_a_main_and_access_change(install, monkeypatch, origin):
    from ouroboros.configured_subagents import canonical_subagents
    from ouroboros.gateway import onboarding
    from ouroboros import skill_starter

    client = _settings_client(monkeypatch)
    if origin == "wizard-finish":  # Finish saves the catalog the wizard displayed
        starters, scheduled = [], []
        # This settings test never launches background work (including a real hub fetch).
        monkeypatch.setattr(skill_starter, "schedule_starter", lambda *a, **kw: scheduled.append((a, kw)))
        monkeypatch.setattr(onboarding, "after_onboarding", lambda root, ids, **_k: starters.append((root, ids)))
        catalog = client.post("/api/onboarding/subagents/preview", json=WIZARD).json()["available_subagents"]
        response = client.post("/api/onboarding/complete", json={**WIZARD, SUBAGENTS: catalog})
        assert len(starters) == 1 and starters[0][1] is None
        assert scheduled == []
    else:
        _write(install, {"ANTHROPIC_API_KEY": "sk-ant-present-key"})
        catalog = json.loads(client.get("/api/settings").json()[SUBAGENTS])
        if origin == "saved-equal-to-factory":  # saved before: the owner's even where it equals the factory
            _write(install, {"ANTHROPIC_API_KEY": "sk-ant-present-key", SUBAGENTS: json.dumps(catalog)})
            response = client.post("/api/settings", json={"TOTAL_BUDGET": "25", SUBAGENTS: catalog})
        else:
            AGENTS_EDITS[origin](catalog)
            response = client.post("/api/settings", json={SUBAGENTS: catalog,
                                                          "allow_empty_review_pool": origin == "emptied"})
    assert response.status_code == 200, response.text
    read = client.get("/api/settings").json()
    assert read["_meta"]["available_subagents"]["automatic"] is False, "saved, so Settings says Saved"
    pin_safety_model()
    response = client.post("/api/settings", json={
        "OPENAI_API_KEY": "sk-openai-present-key", "ANTHROPIC_API_KEY": "", "OUROBOROS_MODEL": OPENAI[0],
        SUBAGENTS: read[SUBAGENTS]})
    assert response.status_code == 200, response.text
    saved = canonical_subagents(catalog)
    assert canonical_subagents(json.loads(install.read_text(encoding="utf-8"))[SUBAGENTS]) == saved
    assert canonical_subagents(_task_start().settings[SUBAGENTS]) == saved


MOVED = {"OPENAI_API_KEY": "sk-openai-present-key", "ANTHROPIC_API_KEY": "", "OUROBOROS_MODEL": OPENAI[0]}


@pytest.mark.parametrize("saved, elsewhere, lands", [
    (False, MOVED, False), (False, {"TOTAL_BUDGET": "25"}, True), (False, {}, True), (True, MOVED, True),
], ids=["automatic-moved", "automatic-beside-an-unrelated-save", "automatic-unchanged", "saved-stays"])
def test_an_agents_edit_lands_only_on_the_roster_it_was_read_from(install, monkeypatch, saved, elsewhere, lands):
    """A never-configured roster moves with Main and access while its key stays absent from the document. The edit that
    unmarks the last reviewer waits for the owner's answer; confirmed after another window moved the roster, it would
    author routes this install left. Its read token binds the roster in force: either door refuses the edit, and the
    same edit of a fresh read saves. A saved roster does not move, so its edit still lands. Taking that save back
    answers the token the next read shows."""
    from ouroboros.configured_subagents import canonical_subagents

    _write(install, {"ANTHROPIC_API_KEY": "sk-ant-present-key"})
    client = _settings_client(monkeypatch)
    if saved:
        _write(install, {**_saved(install), SUBAGENTS: client.get("/api/settings").json()[SUBAGENTS]})
    pin_safety_model()

    def unmarked():
        """One read's roster with nobody left to review, and that read's token: what the page sends."""
        read = client.get("/api/settings").json()
        roster = json.loads(read[SUBAGENTS])
        for row in roster["items"]:
            row.pop("review_eligible", None)
        return roster, {"if_unchanged": {SUBAGENTS: read["_meta"]["tokens"][SUBAGENTS]}}

    def owner_door(roster, rest):
        return client.post("/api/owner/safety-model", json={"settings": {SUBAGENTS: roster}, **rest})

    roster, bound = unmarked()
    asked = owner_door(roster, bound)
    assert asked.status_code == 400 and asked.json()["code"] == "empty_review_pool", asked.text
    if elsewhere:
        assert client.post("/api/settings", json=elsewhere).status_code == 200
    before, confirmed = install.read_bytes(), {"allow_empty_review_pool": True}
    if not lands:
        for refused in (owner_door(roster, {**bound, **confirmed}),
                        client.post("/api/settings", json={SUBAGENTS: roster, **bound, **confirmed})):
            assert refused.status_code == 409, refused.text
            assert refused.json()["code"] == "settings_changed_elsewhere" and refused.json()["saved"] is False
            assert install.read_bytes() == before and SUBAGENTS not in _saved(install)
        assert _pool_targets(None) == [OPENAI[0]], "the roster the other window left is the one in force"
        roster, bound = unmarked()
    landed = owner_door(roster, {**bound, **confirmed})
    assert landed.status_code == 200, landed.text
    authored = _items(_saved(install))
    assert canonical_subagents({"enabled": True, "items": authored}) == canonical_subagents(roster)
    assert {row["route"]["target_id"].partition("::")[0] for row in authored} == {"anthropic" if lands else "openai"}
    undone = client.post("/api/settings", json={
        "unset": [SUBAGENTS], "if_unchanged": {SUBAGENTS: landed.json()["changes"][SUBAGENTS]["token"]}})
    assert undone.status_code == 200 and SUBAGENTS not in _saved(install), undone.text
    assert undone.json()["changes"][SUBAGENTS]["token"] == unmarked()[1]["if_unchanged"][SUBAGENTS]


def test_an_operator_catalog_stays_the_environments_through_a_settings_save(install, monkeypatch):
    operator = json.dumps({"enabled": True, "items": [{
        "subagent_id": "operator", "recommended_use": "Operator row.", "review_eligible": True, "effort": "high",
        "route": {"kind": "api_model", "target_id": "anthropic::claude-operator"}}]}, indent=1)
    monkeypatch.setenv(SUBAGENTS, operator)
    _write(install, {"ANTHROPIC_API_KEY": "sk-ant-present-key"})
    pin_safety_model()
    client = _settings_client(monkeypatch)
    response = client.post("/api/settings", json={
        "OPENAI_API_KEY": "sk-openai-present-key", SUBAGENTS: client.get("/api/settings").json()[SUBAGENTS]})
    assert response.status_code == 200, response.text
    assert SUBAGENTS not in json.loads(install.read_text(encoding="utf-8"))
    assert os.environ[SUBAGENTS] == operator, "byte for byte: no echo of ours the next read would skip"
    assert client.get("/api/settings").json()["_meta"]["available_subagents"]["automatic"] is False
    assert _pool_targets(_task_start().settings) == ["anthropic::claude-operator"]


SAVED_CHOICES = {"ANTHROPIC_API_KEY": "sk-ant-present-key", "OUROBOROS_MODEL_FALLBACKS": "",
                 "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full",
                 "OUROBOROS_MODEL_LIGHT": SETTINGS_DEFAULTS["OUROBOROS_MODEL_LIGHT"],
                 "OUROBOROS_RUNTIME_MODE": "pro"}  # the owner's pending next-boot mode


def _incidental_write(writer, value):
    import launcher
    from ouroboros.tools.control_runtime import _set_tool_timeout

    confirm = lambda _title, _message: True  # noqa: E731 — the owner confirmed the native dialog
    return {"launcher-runtime-mode": lambda: launcher._request_runtime_mode_change(value, confirm),
            "launcher-auto-grant": lambda: launcher._request_auto_grant_reviewed_skills_change(False, confirm),
            "tool-timeout": lambda: _set_tool_timeout(None, value)}[writer]()


def _running_in(monkeypatch, mode):
    import launcher

    monkeypatch.setattr(launcher, "get_runtime_mode", lambda: mode)
    monkeypatch.setattr(cfg, "_BOOT_RUNTIME_MODE", mode)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", mode)


@pytest.mark.parametrize("writer, key, value", [  # each value differs from its shipped default
    ("launcher-runtime-mode", "OUROBOROS_RUNTIME_MODE", "light"),
    ("launcher-auto-grant", "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS", "false"),
    ("tool-timeout", "OUROBOROS_TOOL_TIMEOUT_SEC", 900),
])
def test_an_incidental_writer_lands_its_key_not_the_reads_proposals(install, monkeypatch, writer, key, value):
    """The launcher's two natively confirmed owner decisions and the agent's ``set_tool_timeout`` each
    change one key, read and written inside the settings lock. Only that key is authored: the proposals
    (unauthored slots, a never-configured install's factory catalog) follow the next access change, every
    saved value — blank, default-equal, another provider's id, the pending next-boot mode — stays as
    written, and an owner write landing while the writer reads is not reverted."""
    import threading

    from ouroboros.gateway import owner_settings

    _running_in(monkeypatch, "advanced")
    _write(install, SAVED_CHOICES)
    assert _pool_targets(cfg.load_settings()) == [ANTHROPIC[0]], "the read mints the factory panel"
    read, landed = owner_settings._owner_read_settings_raw, threading.Event()

    def owner_write():
        while True:
            try:
                owner_settings._owner_update_settings(
                    owner_settings.fields_on_saved_document({"OUROBOROS_UI_LANGUAGE": "ru"}))
                return landed.set()
            except owner_settings.SettingsLockUnavailable:  # "Retry in a moment": a busy disk holds the first writer
                continue

    def read_beside_a_concurrent_owner_write(*args, **kwargs):
        document = read(*args, **kwargs)
        if not getattr(read_beside_a_concurrent_owner_write, "started", False):
            read_beside_a_concurrent_owner_write.started = True
            threading.Thread(target=owner_write, daemon=True).start()
            landed.wait(0.3)  # after a read outside the lock it lands now; inside the lock it waits its turn
        return document

    monkeypatch.setattr(owner_settings, "_owner_read_settings_raw", read_beside_a_concurrent_owner_write)
    _incidental_write(writer, value)
    assert landed.wait(60)
    stored = json.loads(install.read_text(encoding="utf-8"))
    assert stored == {**SAVED_CHOICES, key: value, "OUROBOROS_UI_LANGUAGE": "ru"}, stored
    if writer == "tool-timeout":  # the process takes the field alone: no saved mode reaches the environment
        assert (os.environ["OUROBOROS_TOOL_TIMEOUT_SEC"], os.environ["OUROBOROS_RUNTIME_MODE"]) == ("900", "advanced")
    owner_settings._owner_update_settings(lambda current: {**current, "OPENROUTER_API_KEY": "sk-or-present-key"},
                           allow_safety_lowering=True)
    assert _task_start().settings["OUROBOROS_MODEL"] == SHIPPED[0]
    assert _pool_targets(cfg.load_settings()) == list(OPENROUTER_REVIEW_DEFAULTS["triad"])


@pytest.mark.parametrize("writer, key, value", [
    ("launcher-runtime-mode", "OUROBOROS_RUNTIME_MODE", "pro"),
    ("launcher-auto-grant", "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS", "false"),
    ("tool-timeout", "OUROBOROS_TOOL_TIMEOUT_SEC", 900),
])
def test_an_incidental_writer_creating_the_document_authors_no_other_choice(install, monkeypatch, writer, key, value):
    """An environment-configured install has no document: the writer creates one with its key, the
    optional bounds and the new install's Safety levels as they resolve now (a document's presence turns
    their absence into the legacy finite values and ``full``), never a default over an environment
    choice — the running Access is not raised."""
    _running_in(monkeypatch, "light")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-env-key")
    _incidental_write(writer, value)
    bounds = {
        **{bound: SETTINGS_DEFAULTS[bound] for bound in ("OUROBOROS_MAX_ROUNDS", "OUROBOROS_TASK_ABS_CEILING_SEC")},
        "OUROBOROS_CONTEXT_MODE": "low",
        "OUROBOROS_CONTEXT_MODE_AUTO_LOW": "false",
        "OUROBOROS_SAFETY_MODE": "light",
        "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full",
    }
    assert json.loads(install.read_text(encoding="utf-8")) == {**bounds, key: value}
    settings = cfg.load_settings()
    assert {bound: settings[bound] for bound in bounds} == bounds
    assert settings["OUROBOROS_RUNTIME_MODE"] == (value if key == "OUROBOROS_RUNTIME_MODE" else "light")
    assert _slots(_task_start()) == ANTHROPIC


# --- what the code before the entry-by-entry respelling left on disk ----------------------
#
# Both documents were written by that code (e210776aa4a), only the keys are invented: its boot over a file of the
# comma-list era, and its Settings save from an OpenRouter key to one OpenAI key.

LEFT_BY_ITS_BOOT = {
    "OPENAI_API_KEY": "fixture-openai-key", "OUROBOROS_MODEL": "openai/gpt-5.6-terra",
    "OUROBOROS_MODEL_LIGHT": "openai/gpt-5.6-luna",
    "OUROBOROS_MODEL_FALLBACKS": "openai/gpt-5.6-sol, google/gemini-3.6-flash,openai/gpt-5.6-sol,openai/gpt-5.6-luna",
    "OUROBOROS_MODEL_HEAVY": "openai/gpt-5.5",
    "OUROBOROS_REVIEW_MODELS": "openai/gpt-5.6-luna,google/gemini-3.6-flash,anthropic/claude-sonnet-5",
    "OUROBOROS_SCOPE_REVIEW_MODELS": "openai/gpt-5.6-terra", "OUROBOROS_SCOPE_REVIEW_MODEL": "openai/gpt-5.6-terra",
    "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"}
LEFT_BY_ITS_SAVE = {
    "OPENROUTER_API_KEY": "", "OUROBOROS_MODEL": "openai::gpt-5.6-terra", "OUROBOROS_MODEL_LIGHT": "openai::gpt-5.6-luna",
    "OUROBOROS_MODEL_FALLBACKS": "openai::gpt-5.6-sol, google/gemini-3.6-flash,openai/gpt-5.6-sol,openai/gpt-5.6-luna",
    "OUROBOROS_MODEL_HEAVY": "openai/gpt-5.5", "OUROBOROS_MODEL_SAFETY": "fixture/checker", "TOTAL_BUDGET": 25.0,
    "OPENAI_API_KEY": "fixture-openai-key", "OPENAI_API_SURFACE": "chat_completions"}


@pytest.mark.parametrize("left", [LEFT_BY_ITS_BOOT, LEFT_BY_ITS_SAVE], ids=["comma-lists-and-router-ids", "half-respelled-chain"])
def test_an_earlier_document_runs_on_its_one_key_and_a_save_writes_that_down(install, monkeypatch, left):
    """Every entry of the old chain the one key serves runs on it, in its own place; another vendor's stays as saved,
    honestly without access. The retired lists choose no reviewer and the retired Heavy default no helper. After a save
    the next read finds nothing left to change."""
    from ouroboros.model_slots import parse_fallback_chain
    from ouroboros.provider_models import model_has_credentials
    from ouroboros.server_runtime import apply_runtime_provider_defaults
    from ouroboros.settings_defaults import RETIRED_COMMA_LIST_SETTING_KEYS
    from ouroboros.settings_integrity import task_settings_scope

    chain = ["openai::gpt-5.6-sol", "google/gemini-3.6-flash", "openai::gpt-5.6-sol", "openai::gpt-5.6-luna"]

    def as_it_runs():
        snapshot = _task_start()
        settings = dict(snapshot.settings)
        assert _slots(snapshot) == ("openai::gpt-5.6-terra", "openai::gpt-5.6-luna", ",".join(chain))
        assert _pool_targets(settings) == ["openai::gpt-5.6-terra"] and settings["OUROBOROS_MODEL_HEAVY"] == ""
        assert not set(RETIRED_COMMA_LIST_SETTING_KEYS) & set(settings)
        assert apply_runtime_provider_defaults(settings)[1:] == (False, [])
        with task_settings_scope(snapshot):
            assert parse_fallback_chain() == chain
            assert [model_has_credentials(model) for model in chain] == [True, False, True, True]

    _write(install, left)
    as_it_runs()
    pin_safety_model()
    client = _settings_client(monkeypatch)
    shown = client.get("/api/settings").json()
    response = client.post("/api/settings", json={"TOTAL_BUDGET": "26", **{slot: shown[slot] for slot in SLOTS}})
    assert response.status_code == 200, response.text
    assert _saved(install)["OUROBOROS_MODEL_FALLBACKS"] == ",".join(chain)
    as_it_runs()


def test_each_read_of_an_old_document_takes_the_access_of_its_own_environment(install, monkeypatch):
    """A comma-list document names no reviewer: its rows come from the access of the read. GigaChat's launch token is
    access only where the bound environment holds it, and one process reads under more than one, so the decision kept
    for one read never answers the other."""
    from ouroboros.settings_integrity import settings_read_environ

    _write(install, {"OUROBOROS_REVIEW_MODELS": "openai/a,openai/b"})
    monkeypatch.setenv("GIGACHAT_ACCESS_TOKEN", "k")
    for _again in range(2):
        assert _pool_targets(cfg.load_settings()) == ["gigachat::GigaChat-2-Max"]
        with settings_read_environ({}):
            assert _pool_targets(cfg.load_settings())[0] == SHIPPED[0]
    # A key beside it in that environment, built-in or named, keeps the review where it was before the token counted.
    named = json.dumps([{"kind": "anthropic", "name": "one", "api_key": "k"}])
    for beside in ({"OPENROUTER_API_KEY": "k"}, {"OUROBOROS_CONNECTIONS": named, "OUROBOROS_MODEL": "anthropic@one::m"}):
        with settings_read_environ(beside):
            before = _pool_targets(cfg.load_settings())
        with settings_read_environ({**beside, "GIGACHAT_ACCESS_TOKEN": "k"}):
            assert _pool_targets(cfg.load_settings()) == before and len(before) > 1
    monkeypatch.delenv("GIGACHAT_ACCESS_TOKEN")
    # Where a saved Main names GigaChat, the token alone decides whether it can review.
    _write(install, {"ANTHROPIC_API_KEY": "k", "OUROBOROS_MODEL": "gigachat::GigaChat-2-Max",
                     "OUROBOROS_REVIEW_MODELS": "openai/a,openai/b"})
    for environ in ({"GIGACHAT_ACCESS_TOKEN": "k"}, {}, {"GIGACHAT_ACCESS_TOKEN": "k"}):
        with settings_read_environ(environ):
            assert ("gigachat::GigaChat-2-Max" in _pool_targets(cfg.load_settings())) is bool(environ)


# --- C / 3A / 4A: the factory catalog over the effective configuration -------------------


@pytest.mark.parametrize("variable, reviewer, document", [
    ("OPENAI_API_KEY", OPENAI[0], None), ("OPENAI_API_KEY", OPENAI[0], {}),
    ("GIGACHAT_ACCESS_TOKEN", "gigachat::GigaChat-2-Max", None)], ids=["no-file", "raw-empty", "gigachat-launch-token"])
def test_environment_credentials_reach_the_factory_catalog_with_or_without_a_document(
        install, monkeypatch, variable, reviewer, document):
    if document is not None:
        _write(install, document)
    monkeypatch.setenv(variable, "k")
    settings = cfg.load_settings()
    assert _pool_targets(settings) == [reviewer]
    assert not install.exists() or json.loads(install.read_text()) == document, "a settings read writes nothing"


def test_a_never_configured_install_gets_the_wizards_auto_helpers_beside_unchanged_reviewers(install, monkeypatch):
    from ouroboros.configured_subagents import PRIMARY_RECOMMENDATION, SCOUT_RECOMMENDATION

    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    items = _items(cfg.load_settings())
    actors = [row for row in items if not row.get("review_eligible")]
    reviewers = [row for row in items if row.get("review_eligible")]
    assert [(row["subagent_id"], row["route"]["target_id"], row.get("effort", ""), row["recommended_use"])
            for row in actors] == [
        ("primary-builder", ANTHROPIC[0], "", PRIMARY_RECOMMENDATION),
        ("fast-scout", ANTHROPIC[1], "", SCOUT_RECOMMENDATION)]
    # A direct provider without a mixed panel reviews on its Main once (owner Q5=A).
    assert [(row["route"]["target_id"], row["effort"]) for row in reviewers] == [(ANTHROPIC[0], "high")]
    # A Light that is Main adds no second helper; the reviewer seat stays one.
    _write(install, {"OUROBOROS_MODEL_LIGHT": ""})
    items = _items(cfg.load_settings())
    assert [row["subagent_id"] for row in items if not row.get("review_eligible")] == ["primary-builder"]
    assert sum(1 for row in items if row.get("review_eligible")) == 1


@pytest.mark.parametrize("stored", [
    {"enabled": True, "items": []},
    {"enabled": False, "items": [{"subagent_id": "mine", "recommended_use": "Owner row.",
                                  "route": {"kind": "api_model", "target_id": "anthropic::claude-opus-5"}}]},
    # The three Main rows the former factory saved stay three (owner Q5=A: saved rows untouched).
    {"enabled": True, "items": [{"subagent_id": f"review-{n}", "recommended_use": "Reviews.", "effort": "high",
                                 "route": {"kind": "api_model", "target_id": "anthropic::claude-opus-5"},
                                 "review_eligible": True, "minted_from": "factory_default"} for n in (1, 2, 3)]},
], ids=["explicit-empty", "delegation-off", "saved-former-three-main-rows"])
def test_an_owner_catalog_is_never_repopulated(install, monkeypatch, stored):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")  # nor do the router's helpers join a saved catalog
    _write(install, {SUBAGENTS: json.dumps(stored)})
    assert json.loads(cfg.load_settings()[SUBAGENTS]) == stored


def test_several_direct_providers_without_a_main_get_no_imaginary_router_panel(install, monkeypatch, caplog):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    with caplog.at_level("WARNING"):
        settings = cfg.load_settings()
    assert _pool_targets(settings) == [] and not set(_pool_targets(settings)) & set(OPENROUTER_REVIEW_DEFAULTS["triad"])
    assert _items(settings) == [], "nothing is minted, so the install stays never-configured"
    assert "OUROBOROS_MODEL" in caplog.text


@pytest.mark.parametrize("env, main, pool", [
    ({"OPENAI_API_KEY": "k", "ANTHROPIC_API_KEY": "k", "OUROBOROS_MODEL": "anthropic::claude-opus-5"},
     "anthropic::claude-opus-5", ["anthropic::claude-opus-5"]),
    ({"OUROBOROS_MODEL": "claudexor::codex=gpt-5.6-sol"}, "claudexor::codex=gpt-5.6-sol",
     ["claudexor::codex=gpt-5.6-sol"]),  # no provider panel: Main once, never copies of it (owner Q5=A)
    ({"OPENROUTER_API_KEY": "k", "ANTHROPIC_API_KEY": "k"}, SETTINGS_DEFAULTS["OUROBOROS_MODEL"],
     list(OPENROUTER_REVIEW_DEFAULTS["triad"])),
], ids=["mixed-direct-chosen-main", "managed-main", "router-plus-direct"])
def test_the_factory_panel_follows_the_chosen_main_without_replacing_it(install, monkeypatch, env, main, pool):
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    settings = cfg.load_settings()
    assert _task_start().settings["OUROBOROS_MODEL"] == main
    assert _pool_targets(settings) == pool


def test_a_local_factory_row_runs_locally_for_review_and_delegation(install):
    from ouroboros.reviewer_slot_config import review_pool_slots
    from ouroboros.settings_integrity import task_settings_scope
    from ouroboros.subagent_runtime import resolve_configured_actor_dispatch, select_subagent_snapshot

    _write(install, {"USE_LOCAL_MAIN": True, "LOCAL_MODEL_SOURCE": "/models/m.gguf", "OUROBOROS_MODEL": "qwen-local"})
    snapshot = _task_start()
    with task_settings_scope(snapshot):
        settings = dict(snapshot.settings)
        assert _pool_targets(settings) == ["qwen-local (local)"]
        assert all(slot.use_local for slot in review_pool_slots(settings))
        row = select_subagent_snapshot(settings, subagent_id="review-1")[0]
        dispatch = resolve_configured_actor_dispatch(
            {"id": "child", "configured_subagent": row, "task_constraint": {}}, task_type="task")
    assert not dispatch.blocked and dispatch.lane.use_local_model is True and dispatch.lane.model == "qwen-local"


# --- D: the compatible endpoint is one pair --------------------------------------------


def test_a_dedicated_compatible_endpoint_never_takes_another_pairs_key(install, monkeypatch):
    from ouroboros.llm import LLMClient
    from ouroboros.provider_models import provider_has_credentials, provider_has_credentials_in_settings
    from ouroboros.subagent_runtime import resolve_configured_actor_dispatch

    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-official-openai-key")
    target = LLMClient()._resolve_remote_target("openai-compatible::served-model")
    assert (target["api_key"], target["base_url"]) == ("", "http://127.0.0.1:9/v1")
    assert provider_has_credentials("openai-compatible") is True
    assert provider_has_credentials_in_settings("openai-compatible", {"OPENAI_COMPATIBLE_BASE_URL": "http://x/v1"})
    dispatch = resolve_configured_actor_dispatch({"id": "child", "task_constraint": {}, "configured_subagent": {
        "schema": 1, "selected_subagent_id": "compat", "config_fingerprint": "f",
        "route": {"kind": "api_model", "target_id": "openai-compatible::served-model"}}}, task_type="task")
    assert not dispatch.blocked
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "sk-compatible-key")
    assert LLMClient()._resolve_remote_target("openai-compatible::m")["api_key"] == "sk-compatible-key"


def test_the_legacy_openai_compatible_pair_still_routes(monkeypatch):
    from ouroboros.llm import LLMClient
    from ouroboros.provider_models import provider_has_credentials

    for key in ("OPENAI_COMPATIBLE_BASE_URL", "OPENAI_COMPATIBLE_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://legacy.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-legacy-pair-key")
    target = LLMClient()._resolve_remote_target("openai-compatible::m")
    assert (target["api_key"], target["base_url"]) == ("sk-legacy-pair-key", "https://legacy.example/v1")
    assert provider_has_credentials("openai-compatible") is True
    monkeypatch.delenv("OPENAI_BASE_URL")
    assert provider_has_credentials("openai-compatible") is False, "a key without an endpoint is no route"


# --- 1A / A: subscription presets ------------------------------------------------------
#
# A preset names only discovered ids. This older Codex fixture lacks the newer Sol models.

INSTALLED_CODEX = ("gpt-5.6", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-5.5", "gpt-5.4", "gpt-5.4-mini")


def test_an_unused_advisory_model_never_refuses_the_preset():
    from ouroboros.subscription_install_presets import HarnessDiscovery, compile_install_preset

    for harness, model in (("codex", "gpt-5.6-sol"), ("claude", "claude-opus-5-5")):
        preset = compile_install_preset([HarnessDiscovery(harness, (model,))])
        assert preset.ok, preset.refusal
        assert preset.receipt["version"] == "4" and "advisory" not in preset.receipt["surfaces"]
        # A sole harness takes one triad seat (owner Q5=A), never three copies of one model.
        assert [(row["target_id"], row["effort"]) for row in preset.receipt["surfaces"]["triad"]] == [
            (f"{harness}={model}", "medium")]


def test_a_codex_catalog_without_the_newer_sol_still_gets_its_fresh_preset():
    from ouroboros.subscription_install_presets import HarnessDiscovery, compile_install_preset

    preset = compile_install_preset([HarnessDiscovery("codex", INSTALLED_CODEX)])
    assert preset.ok, preset.refusal
    surfaces = preset.receipt["surfaces"]
    assert {row["target_id"] for name in ("subagent", "triad", "scope") for row in surfaces[name]} == {
        "codex=gpt-5.6-sol"}


def test_a_catalog_without_the_named_generations_is_a_typed_refusal_never_an_older_one():
    from ouroboros.subscription_install_presets import HarnessDiscovery, compile_install_preset

    preset = compile_install_preset([HarnessDiscovery("claude", ("claude-opus-5", "claude-sonnet-5"))])
    assert not preset.ok and preset.settings_keys() == {}
    assert preset.refusal.code == "model_not_in_discovery"
    assert preset.refusal.candidates == ("claude-opus-5-6", "claude-opus-5-5")


def test_the_zero_key_preset_replaces_only_todays_shipped_main_never_a_saved_former_one():
    """The session catalog's default stands in only for a Main equal to the CURRENT shipped id without its key
    (``compile_model_settings``). A Main saved under an earlier release (Gemini 3.8 Flash, before Hydrogen) is
    the owner's value like any other: kept, honestly without access, never reset from a table of former defaults."""
    from ouroboros.subscription_install_presets import HarnessDiscovery, compile_install_preset

    catalog = [{"value": "claudexor::codex=gpt-5.6-sol", "is_default": True, "input_modalities": ["text"]}]
    discovery = [HarnessDiscovery("codex", INSTALLED_CODEX)]
    former = {**SETTINGS_DEFAULTS, "OUROBOROS_MODEL": "google/gemini-3.8-flash"}
    assert former["OUROBOROS_MODEL"] != SETTINGS_DEFAULTS["OUROBOROS_MODEL"]
    kept = compile_install_preset(discovery, settings=former, model_catalog=catalog)
    assert kept.ok, kept.refusal
    assert kept.model_settings == {}
    fresh = compile_install_preset(discovery, settings=dict(SETTINGS_DEFAULTS), model_catalog=catalog)
    assert fresh.ok, fresh.refusal
    assert fresh.model_settings["OUROBOROS_MODEL"] == "claudexor::codex=gpt-5.6-sol"


# --- 4A: the wizard and the Colab bootstrap ----------------------------------------------


def test_the_wizard_proposes_no_router_ids_for_several_direct_providers():
    from ouroboros.setup_bootstrap import build_setup_bootstrap

    defaults = build_setup_bootstrap({}, fresh_install=True)["modelDefaults"]
    assert defaults["direct-multi"]["main"] == "" and not any(defaults["direct-multi"].values())


def test_the_colab_document_proposes_for_unauthored_slots_and_keeps_saved_blanks(install):
    """An OpenAI-only Colab runs OpenAI's ids in the roles nobody chose, and a saved blank Light stays blank. The
    document saves the Main it proposes and the first launch's factory catalog; an unset Light and Fallbacks stay
    unsaved, so the server's read of the written Drive file (as the quickstart publishes it) proposes them."""
    from ouroboros.colab_bootstrap import build_colab_settings, write_colab_settings

    settings = build_colab_settings({"OPENAI_API_KEY": "k"}, drive_document_present=False)
    assert [row["subagent_id"] for row in _items(settings) if not row.get("review_eligible")] == [
        "primary-builder", "fast-scout"]
    assert _pool_targets(settings) == [OPENAI[0]]
    write_colab_settings(install.parent, settings)
    saved = _saved(install)
    assert saved[SLOTS[0]] == OPENAI[0] and set(SLOTS[1:]).isdisjoint(saved)
    assert _slots(_task_start()) == OPENAI
    kept = build_colab_settings({"OPENAI_API_KEY": "k"}, existing={"OUROBOROS_MODEL_LIGHT": ""})
    write_colab_settings(install.parent, kept)
    assert _saved(install)["OUROBOROS_MODEL_LIGHT"] == ""
    assert _task_start().settings["OUROBOROS_MODEL_LIGHT"] == ""


# --- continuation: the contract gaps the first candidate left open -------------------------
#
# D: the legacy compatible endpoint is the legacy PAIR — a dedicated key never rides it.

LEGACY_PAIR = {"OPENAI_BASE_URL": "https://legacy.example/v1", "OPENAI_API_KEY": "sk-legacy-official-key"}
DEDICATED_KEY = "sk-dedicated-compatible-key"


def _catalog_fetch(settings, monkeypatch):
    """The ``(api_key, base_url)`` the model-catalog probe of the compatible lane would send."""
    import asyncio

    from ouroboros.gateway import models as gw_models

    sent = []

    async def fetch(_client, provider, _label, api_key, base_url, *, record_image_input=False):
        assert record_image_input is False
        sent.append((provider, api_key, base_url))
        return []

    monkeypatch.setattr(gw_models, "_fetch_openai_compatible_model_catalog", fetch)
    for source, spec in gw_models._provider_specs(dict(settings)):
        if source["id"] == "openai-compatible":
            asyncio.run(spec(None))
    return [(key, base) for provider, key, base in sent if provider == "openai-compatible"]


@pytest.mark.parametrize("source", ["environment", "document"])
def test_a_dedicated_key_never_rides_the_legacy_endpoint(install, monkeypatch, source):
    """Both keys beside the legacy base URL: the legacy endpoint takes the legacy key — in the
    task-start capture, the ambient resolver, the explicit-mapping resolver, readiness and the
    model-catalog probe alike."""
    from ouroboros.llm import LLMClient
    from ouroboros.provider_models import provider_has_credentials, provider_has_credentials_in_settings
    from ouroboros.settings_integrity import task_settings_scope

    pair = {**LEGACY_PAIR, "OPENAI_COMPATIBLE_API_KEY": DEDICATED_KEY}
    if source == "environment":
        for key, value in pair.items():
            monkeypatch.setenv(key, value)
    else:
        _write(install, pair)
    snapshot = _task_start()
    legacy = (LEGACY_PAIR["OPENAI_API_KEY"], LEGACY_PAIR["OPENAI_BASE_URL"])
    with task_settings_scope(snapshot):
        target = LLMClient()._resolve_remote_target("openai-compatible::served-model")
        assert (target["api_key"], target["base_url"]) == legacy
        assert provider_has_credentials("openai-compatible") is True
    target = LLMClient()._resolve_remote_target("openai-compatible::served-model", settings=dict(snapshot.settings))
    assert (target["api_key"], target["base_url"]) == legacy
    assert provider_has_credentials_in_settings("openai-compatible", dict(snapshot.settings)) is True
    assert _catalog_fetch(snapshot.settings, monkeypatch) == [legacy]


def test_a_dedicated_pair_keeps_its_blank_key_and_a_key_alone_is_no_endpoint(install, monkeypatch):
    from ouroboros.llm import LLMClient
    from ouroboros.provider_models import provider_has_credentials, provider_has_credentials_in_settings

    dedicated = {**LEGACY_PAIR, "OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:9/v1", "OPENAI_COMPATIBLE_API_KEY": ""}
    target = LLMClient()._resolve_remote_target("openai-compatible::m", settings=dedicated)
    assert (target["api_key"], target["base_url"]) == ("", "http://127.0.0.1:9/v1"), "blank = no auth, no borrowing"
    assert _catalog_fetch(dedicated, monkeypatch) == [("", "http://127.0.0.1:9/v1")]
    key_only = {"OPENAI_COMPATIBLE_API_KEY": DEDICATED_KEY, "OPENAI_API_KEY": "sk-official-only"}
    assert provider_has_credentials_in_settings("openai-compatible", key_only) is False
    for key, value in key_only.items():
        monkeypatch.setenv(key, value)
    assert provider_has_credentials("openai-compatible") is False
    assert _catalog_fetch(key_only, monkeypatch) == []


# 4A: an unrelated router key does not take the factory panel away from the chosen Main.


def _review_rows(settings):
    return [row for row in _items(settings) if row.get("review_eligible")]


def test_a_router_key_beside_a_chosen_direct_main_keeps_the_mains_provider_panel(install, monkeypatch):
    from ouroboros.provider_models import compute_direct_review_seats, provider_for_model

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-unrelated-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-present-key")
    _write(install, {"OUROBOROS_MODEL": "anthropic::claude-opus-5"})
    settings = cfg.load_settings()
    panel = [model for _role, model in compute_direct_review_seats("anthropic", "anthropic::claude-opus-5",
                                                                   settings["OUROBOROS_MODEL_LIGHT"])]
    assert _pool_targets(settings) == panel and {provider_for_model(model) for model in panel} == {"anthropic"}
    assert [row["effort"] for row in _review_rows(settings)] == ["high"]
    assert _task_start().settings["OUROBOROS_MODEL"] == "anthropic::claude-opus-5"


def test_a_router_key_beside_a_local_main_keeps_the_local_rows_local_for_review_and_delegation(install, monkeypatch):
    from ouroboros.reviewer_slot_config import review_pool_slots
    from ouroboros.settings_integrity import task_settings_scope
    from ouroboros.subagent_runtime import resolve_configured_actor_dispatch, select_subagent_snapshot

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-unrelated-key")
    _write(install, {"USE_LOCAL_MAIN": True, "LOCAL_MODEL_SOURCE": "/models/m.gguf", "OUROBOROS_MODEL": "qwen-local"})
    snapshot = _task_start()
    with task_settings_scope(snapshot):
        settings = dict(snapshot.settings)
        assert _pool_targets(settings) == ["qwen-local (local)"]
        assert all(slot.use_local for slot in review_pool_slots(settings))
        row = select_subagent_snapshot(settings, subagent_id="review-1")[0]
        dispatch = resolve_configured_actor_dispatch(
            {"id": "child", "configured_subagent": row, "task_constraint": {}}, task_type="task")
    assert not dispatch.blocked and dispatch.lane.use_local_model is True and dispatch.lane.model == "qwen-local"


def test_a_router_key_beside_a_managed_main_keeps_its_account_pin(install, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-unrelated-key")
    _write(install, {"OUROBOROS_MODEL": "claudexor::codex=gpt-5.6-sol",
                     "OUROBOROS_MODEL_ACCOUNTS": {"main": "account-a"}})
    rows = _review_rows(cfg.load_settings())
    assert [row["route"] for row in rows] == [{"kind": "api_model", "target_id": "claudexor::codex=gpt-5.6-sol",
                                               "credential_profile_id": "account-a"}]
    assert [row["effort"] for row in rows] == ["high"]


def test_a_router_main_keeps_the_diverse_router_panel(install, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-present-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-present-key")
    _write(install, {"OUROBOROS_MODEL": "openai/gpt-5.6"})
    assert _pool_targets(cfg.load_settings()) == list(OPENROUTER_REVIEW_DEFAULTS["triad"])


@pytest.mark.parametrize("env, main", [
    ({"ANTHROPIC_API_KEY": "sk-ant-present-key"}, "openai::gpt-5.6"),
    ({"OPENROUTER_API_KEY": "sk-or-present-key"}, "anthropic::claude-opus-5"),
], ids=["exclusive-provider", "router-key"])
def test_an_explicit_main_without_access_is_named_never_replaced_by_another_panel(install, monkeypatch, caplog,
                                                                                  env, main):
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    _write(install, {"OUROBOROS_MODEL": main})
    with caplog.at_level("WARNING"):
        settings = cfg.load_settings()
    assert _pool_targets(settings) == [] and _items(settings) == []
    assert "OUROBOROS_MODEL" in caplog.text
    assert _task_start().settings["OUROBOROS_MODEL"] == main


# 4A: the compiler's other consumers — the wizard and the Settings draft — never build a helper
# from Light for a Main without access; a session keeps its Light companion.

UNREACHABLE_MAIN = {"ANTHROPIC_API_KEY": "sk-ant-present-key", "OUROBOROS_MODEL": "openai::gpt-5.6",
                    "OUROBOROS_MODEL_LIGHT": ANTHROPIC[1]}


def test_no_light_helper_stands_in_for_a_main_without_access_in_the_wizard_or_the_settings_draft(install, monkeypatch):
    from ouroboros.gateway import onboarding as gw_onboarding
    from ouroboros.gateway import settings as settings_mod

    app = _settings_app(monkeypatch)
    app.router.routes += [Route("/api/settings", endpoint=settings_mod.api_settings_get, methods=["GET"]),
                          Route("/api/onboarding/subagents/preview",
                                endpoint=gw_onboarding.api_onboarding_subagents_preview, methods=["POST"])]
    client = TestClient(app)
    preview = client.post("/api/onboarding/subagents/preview",
                          json={**UNREACHABLE_MAIN, "subscriptionsConnected": False})
    assert preview.status_code == 503 and preview.json()["code"] == "main_without_access", preview.text
    assert "OUROBOROS_MODEL" in preview.json()["detail"] and preview.json()["can_skip"] is True
    _write(install, UNREACHABLE_MAIN)
    draft = client.get("/api/settings").json()["_meta"]["available_subagents"]
    assert draft["candidate"] is None and [row["code"] for row in draft["diagnostics"]] == ["main_without_access"]


def test_a_session_keeps_its_light_companion_and_a_reachable_main_its_helpers():
    from ouroboros.configured_subagents import configured_subagents_dict, resolve_settings_subagent_candidate
    from ouroboros.subscription_install_presets import HarnessDiscovery, compile_install_preset

    preset = compile_install_preset([HarnessDiscovery("codex", ("gpt-5.6-sol",))], settings=UNREACHABLE_MAIN)
    assert preset.ok, preset.refusal
    assert [row["route"]["target_id"] for row in preset.receipt["available_subagents"]["items"]
            if not row.get("review_eligible")] == ["codex=gpt-5.6-sol", ANTHROPIC[1]]
    reachable = {**SETTINGS_DEFAULTS, **UNREACHABLE_MAIN, "OUROBOROS_MODEL": ANTHROPIC[0]}
    resolution, diagnostics = resolve_settings_subagent_candidate(reachable)
    assert [row["route"]["target_id"] for row in configured_subagents_dict(resolution.config)["items"]] == [
        ANTHROPIC[0], ANTHROPIC[1]] and not diagnostics
    # A saved blank Main runs as the shipped Main, beside a legacy session too (``model_slots._main_model``).
    blank = {**SETTINGS_DEFAULTS, "OPENROUTER_API_KEY": "sk-or-present-key", "OUROBOROS_MODEL": "",
             "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_SUBAGENT_HARNESS": "codex=gpt-5.6-sol"}
    resolution, _diagnostics = resolve_settings_subagent_candidate(blank)
    assert [row.route.target_id for row in resolution.config.items] == ["codex=gpt-5.6-sol", SHIPPED[0], *ROUTER_HELPERS]


# 2A: a saved blank Main is the owner's value — kept by GET, unrelated saves and reloads.


def test_a_saved_blank_main_survives_get_unrelated_saves_and_reload(install, monkeypatch):
    from ouroboros.gateway.owner_settings import _owner_update_settings
    from ouroboros.model_slots import _main_model
    from ouroboros.settings_integrity import task_settings_scope

    monkeypatch.setenv("OUROBOROS_MODEL", "anthropic::claude-operator-main")  # the saved blank beats it
    _write(install, {"ANTHROPIC_API_KEY": "sk-ant-present-key", "OUROBOROS_MODEL": ""})
    client = _settings_client(monkeypatch)
    shown = client.get("/api/settings").json()
    assert shown["OUROBOROS_MODEL"] == ""
    saved = client.post("/api/settings", json={**{key: shown[key] for key in SLOTS}, "TOTAL_BUDGET": "25"})
    assert saved.status_code == 200, saved.text
    assert json.loads(install.read_text(encoding="utf-8"))["OUROBOROS_MODEL"] == ""
    _owner_update_settings(lambda current: {**current, "OUROBOROS_UI_LANGUAGE": "ru"})
    assert json.loads(install.read_text(encoding="utf-8"))["OUROBOROS_MODEL"] == ""
    snapshot = _task_start()
    assert snapshot.settings["OUROBOROS_MODEL"] == ""
    with task_settings_scope(snapshot):
        # Read through the declared interface (``model_slots._main_model``), as the runtime reads it.
        assert _main_model() == SETTINGS_DEFAULTS["OUROBOROS_MODEL"]


# 4A: a local-only setup proposes Light/Fallbacks that follow the local Main, everywhere.


LOCAL_ALL = {"LOCAL_MODEL_SOURCE": "/models/m.gguf", "USE_LOCAL_MAIN": True, "USE_LOCAL_LIGHT": True,
             "USE_LOCAL_CONSCIOUSNESS": True, "USE_LOCAL_FALLBACK": True}


def test_a_local_only_setup_proposes_blank_light_and_fallbacks_at_boot_wizard_and_colab(install, monkeypatch):
    from ouroboros.colab_bootstrap import build_colab_settings, write_colab_settings
    from ouroboros.settings_setup_contract import derive_provider_profile
    from ouroboros.setup_bootstrap import build_setup_bootstrap

    _write(install, LOCAL_ALL)
    boot = _slots(_task_start())
    assert derive_provider_profile(LOCAL_ALL) == "local"
    wizard = build_setup_bootstrap(LOCAL_ALL, fresh_install=True)["modelDefaults"]["local"]
    colab = build_colab_settings({}, existing=dict(LOCAL_ALL))
    assert boot == (SETTINGS_DEFAULTS["OUROBOROS_MODEL"], "", "")
    assert (wizard["main"], wizard["light"], wizard["fallback"]) == boot
    write_colab_settings(install.parent, colab)  # Light and Fallbacks stay unsaved; the server's read proposes them
    assert set(SLOTS[1:]).isdisjoint(_saved(install))
    assert _slots(_task_start()) == boot
    # A saved choice stays; a router key makes the shipped Light reachable again (mixed setup).
    _write(install, {**LOCAL_ALL, "OUROBOROS_MODEL_LIGHT": "my-light (local)"})
    assert _task_start().settings["OUROBOROS_MODEL_LIGHT"] == "my-light (local)"
    _write(install, LOCAL_ALL)
    for key in SLOTS:  # a new process: the last read's projection is not this document's (conftest restores)
        os.environ.pop(key, None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-present-key")
    assert _slots(_task_start()) == SHIPPED


# Parent relay: the second read of a running process — load → project → change → reload.


def test_a_saved_blank_light_and_fallbacks_beat_the_processs_earlier_projection(install):
    """The task start projects this read's slots into the process environment; a later saved
    blank is the owner's value and wins over that projection and over an operator variable alike."""
    from ouroboros.gateway.owner_settings import _owner_update_settings

    _write(install, {"OPENROUTER_API_KEY": "sk-or-present-key"})
    assert _slots(_task_start()) == SHIPPED
    _owner_update_settings(lambda current: {**current, "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_FALLBACKS": ""},
                           allow_safety_lowering=True)
    stored = json.loads(install.read_text(encoding="utf-8"))
    assert (stored["OUROBOROS_MODEL_LIGHT"], stored["OUROBOROS_MODEL_FALLBACKS"]) == ("", "")
    assert _slots(_task_start()) == (SHIPPED[0], "", "")
    assert _slots(_task_start()) == (SHIPPED[0], "", ""), "and the next projection keeps them"
    os.environ["OUROBOROS_MODEL_LIGHT"] = "operator/light"  # an operator variable (conftest restores the env)
    assert _slots(_task_start()) == (SHIPPED[0], "", "")


def test_unauthored_slots_follow_an_access_change_after_the_process_projected_them(install):
    """A projected proposal is this process's echo, not a choice: when an owner write swaps the
    access, the absent slots move to the new access's proposals on the next task start. An
    operator's variable for an absent slot still counts."""
    from ouroboros.gateway.owner_settings import _owner_update_settings

    _write(install, {"ANTHROPIC_API_KEY": "sk-ant-present-key"})
    assert _slots(_task_start()) == ANTHROPIC
    _owner_update_settings(lambda current: {**current, "OPENROUTER_API_KEY": "sk-or-present-key"},
                           allow_safety_lowering=True)
    assert not set(SLOTS) & set(json.loads(install.read_text(encoding="utf-8")))
    assert _slots(_task_start()) == SHIPPED
    assert _slots(_task_start()) == SHIPPED
    os.environ["OUROBOROS_MODEL"] = "anthropic::claude-operator-main"  # an operator variable (conftest restores)
    assert _task_start().settings["OUROBOROS_MODEL"] == "anthropic::claude-operator-main"


@pytest.mark.parametrize("catalog", [None, ""], ids=["absent", "blank"])
def test_a_factory_catalog_follows_an_access_change_and_an_operator_catalog_still_wins(install, monkeypatch, catalog):
    """A never-configured catalog follows access without an environment copy. Blank keeps the same
    proposal semantics as absence; an operator's catalog still wins, and a saved empty list stays."""
    from ouroboros.gateway.owner_settings import _owner_update_settings, fields_on_saved_document

    document = {"ANTHROPIC_API_KEY": "sk-ant-present-key"}
    if catalog is not None:
        document[SUBAGENTS] = catalog
    _write(install, document)
    assert _pool_targets(_task_start().settings) == [ANTHROPIC[0]]
    assert SUBAGENTS not in os.environ
    assert _pool_targets(None) == [ANTHROPIC[0]]
    _owner_update_settings(fields_on_saved_document({"OPENROUTER_API_KEY": "sk-or-present-key"}),
                           allow_safety_lowering=True)
    assert _pool_targets(_task_start().settings) == list(OPENROUTER_REVIEW_DEFAULTS["triad"])
    _write(install, {"ANTHROPIC_API_KEY": "sk-ant-present-key", SUBAGENTS: json.dumps({"enabled": True, "items": []})})
    assert _items(_task_start().settings) == [] and _items(_task_start().settings) == []
    operator = json.dumps({"enabled": True, "items": [{
        "subagent_id": "operator", "recommended_use": "Operator row.", "review_eligible": True, "effort": "high",
        "route": {"kind": "api_model", "target_id": "anthropic::claude-operator"}}]})
    _write(install, {"ANTHROPIC_API_KEY": "sk-ant-present-key"})
    monkeypatch.setenv(SUBAGENTS, operator)
    for _task in range(2):
        assert _pool_targets(_task_start().settings) == ["anthropic::claude-operator"]


def test_the_wizards_scout_keeps_its_own_lights_binding(install, monkeypatch):
    """A distinct managed Light keeps its own account pin without turning role Fast
    into an agent override. A local Light keeps its local label."""
    _write(install, {"OUROBOROS_MODEL": "claudexor::codex=gpt-5.6-sol",
                     "OUROBOROS_MODEL_LIGHT": "claudexor::claude=claude-opus-5-5",
                     "OUROBOROS_MODEL_ACCOUNTS": {"main": "account-a", "light": "account-b"},
                     "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"light": "fast"}})
    actors = {row["subagent_id"]: row for row in _items(cfg.load_settings()) if not row.get("review_eligible")}
    assert actors["primary-builder"]["route"] == {"kind": "api_model", "target_id": "claudexor::codex=gpt-5.6-sol",
                                                  "credential_profile_id": "account-a"}
    assert actors["fast-scout"]["route"] == {"kind": "api_model", "target_id": "claudexor::claude=claude-opus-5-5",
                                             "credential_profile_id": "account-b"}
    assert not actors["fast-scout"].get("processing_preference")
    assert not actors["primary-builder"].get("processing_preference")
    m._MIGRATIONS_SEEN.clear()
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-present-key")
    _write(install, {"OUROBOROS_MODEL_LIGHT": "qwen-light", "USE_LOCAL_LIGHT": True, "LOCAL_MODEL_SOURCE": "/m.gguf"})
    actors = {row["subagent_id"]: row for row in _items(cfg.load_settings()) if not row.get("review_eligible")}
    assert actors["fast-scout"]["route"] == {"kind": "api_model", "target_id": "qwen-light (local)"}
    assert actors["primary-builder"]["route"] == {"kind": "api_model", "target_id": SETTINGS_DEFAULTS["OUROBOROS_MODEL"]}


# 3A: rows the same in EVERY setting are not duplicated — the whole binding, not the model name —
# and the wizard's preview builds the very helpers the headless catalog does.

MANAGED = "claudexor::codex=gpt-5.6-sol"
ON_ROUTER = {row_id: {"route": {"kind": "api_model", "target_id": model}} for row_id, model, _use in OPENROUTER_HELPER_DEFAULTS}


def _helpers(items):
    """Each helper's binding; a managed route spells "no pin" as an empty pin field or none."""
    return {row["subagent_id"]: {"route": {key: value for key, value in row["route"].items() if value},
                                 **({"processing_preference": row["processing_preference"]}
                                    if row.get("processing_preference") else {})}
            for row in items if not row.get("review_eligible")}


def _on(pin="", processing=""):
    return {"route": {"kind": "api_model", "target_id": MANAGED, **({"credential_profile_id": pin} if pin else {})},
            **({"processing_preference": processing} if processing else {})}


@pytest.mark.parametrize("difference, expected", [
    ({"OUROBOROS_MODEL_ACCOUNTS": {"main": "account-a", "light": "account-b"}},
     {"primary-builder": _on("account-a"), "fast-scout": _on("account-b"), **ON_ROUTER}),
    ({"OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"light": "economy"}},
     {"primary-builder": _on(), "fast-scout": _on(processing="economy"), **ON_ROUTER}),
    ({"OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"light": "fast"}},
     {"primary-builder": _on(), **ON_ROUTER}),
    ({"OUROBOROS_MODEL_ACCOUNTS": {"main": "account-a", "light": "account-a"}},
     {"primary-builder": _on("account-a"), **ON_ROUTER}),
], ids=["other-account", "other-processing", "role-fast-alone", "same-binding"])
def test_a_light_on_mains_model_is_a_second_helper_only_when_its_binding_differs(install, difference, expected):
    from ouroboros.gateway import onboarding as gw_onboarding

    draft = {"OPENROUTER_API_KEY": "sk-or-present-key", "OUROBOROS_MODEL": MANAGED,
             "OUROBOROS_MODEL_LIGHT": MANAGED, **difference}
    _write(install, draft)
    assert _helpers(_items(cfg.load_settings())) == expected, "the headless never-configured catalog"
    app = Starlette(routes=[Route("/api/onboarding/subagents/preview",
                                  endpoint=gw_onboarding.api_onboarding_subagents_preview, methods=["POST"])])
    preview = TestClient(app).post("/api/onboarding/subagents/preview",
                                   json={**draft, "subscriptionsConnected": False})
    assert preview.status_code == 200, preview.text
    assert _helpers(preview.json()["available_subagents"]["items"]) == expected, "the wizard's preset"


def test_the_settings_draft_keeps_the_compiled_helpers_without_an_unpinned_twin():
    """The Settings draft for a configuration without a catalog (``GET /api/settings``) composes
    the same helpers; the legacy Light stand-in adds no unpinned twin of a row that runs it."""
    from ouroboros.configured_subagents import configured_subagents_dict, resolve_settings_subagent_candidate

    settings = {**SETTINGS_DEFAULTS, "OPENROUTER_API_KEY": "sk-or-present-key", "OUROBOROS_MODEL": MANAGED,
                "OUROBOROS_MODEL_LIGHT": MANAGED, "OUROBOROS_MODEL_ACCOUNTS": {"main": "account-a", "light": "account-b"},
                "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"light": "fast"}}
    resolution, _diagnostics = resolve_settings_subagent_candidate(settings)
    assert _helpers(configured_subagents_dict(resolution.config)["items"]) == {
        "primary-builder": _on("account-a"), "fast-scout": _on("account-b"), **ON_ROUTER}
