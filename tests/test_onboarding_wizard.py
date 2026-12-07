import pathlib

import pytest

from ouroboros.onboarding_wizard import build_onboarding_html, prepare_onboarding_settings
from ouroboros.settings_setup_contract import (
    SKIP_SUBSCRIPTION_PRESETS_FIELD,
    SUBSCRIPTIONS_CONNECTED_FIELD,
    build_setup_bootstrap,
    build_setup_contract,
)


REPO = pathlib.Path(__file__).resolve().parents[1]


def _base_payload() -> dict:
    return {
        "OPENROUTER_API_KEY": "",
        "OPENAI_API_KEY": "",
        "ANTHROPIC_API_KEY": "",
        "MINIMAX_API_KEY": "",
        "MINIMAX_REGION": "",
        "TOTAL_BUDGET": 10,
        "OUROBOROS_PER_TASK_COST_USD": 20,
        "OUROBOROS_REVIEW_ENFORCEMENT": "blocking",  # a stale client's key: retired, never written
        "LOCAL_MODEL_SOURCE": "",
        "LOCAL_MODEL_FILENAME": "",
        "LOCAL_MODEL_CONTEXT_LENGTH": 16384,
        "LOCAL_MODEL_N_GPU_LAYERS": -1,
        "LOCAL_MODEL_CHAT_FORMAT": "",
        "LOCAL_ROUTING_MODE": "cloud",
        "OUROBOROS_MODEL": "openai::gpt-5.5",
        "OUROBOROS_MODEL_HEAVY": "openai::gpt-5.5",
        "OUROBOROS_MODEL_LIGHT": "openai::gpt-5.5-mini",
        "OUROBOROS_MODEL_FALLBACKS": "openai::gpt-5.5-mini",
    }


def test_setup_local_launch_uses_the_port_kept_by_completion():
    saved = {"LOCAL_MODEL_SOURCE": "/models/A.gguf", "LOCAL_MODEL_PORT": 9000}
    initial = build_setup_bootstrap(saved, "desktop")["initialState"]
    payload = {**_base_payload(), "LOCAL_MODEL_SOURCE": initial["localSource"], "LOCAL_ROUTING_MODE": "all"}
    prepared, error = prepare_onboarding_settings(payload, saved)
    assert error is None
    assert initial["localPort"] == prepared["LOCAL_MODEL_PORT"] == 9000


def test_prepare_onboarding_settings_requires_runnable_config():
    prepared, error = prepare_onboarding_settings(_base_payload(), {})

    assert prepared == {}
    assert error == "Connect Codex, an API provider, or a local model before continuing."


def test_prepare_onboarding_settings_accepts_openai_only_setup():
    payload = _base_payload()
    payload["OPENAI_API_KEY"] = "sk-openai-1234567890"

    prepared, error = prepare_onboarding_settings(payload, {})

    assert error is None
    assert prepared["OPENAI_API_KEY"] == "sk-openai-1234567890"
    assert prepared["OUROBOROS_MODEL"] == "openai::gpt-5.5"
    assert prepared["TOTAL_BUDGET"] == 10.0
    assert prepared["OUROBOROS_PER_TASK_COST_USD"] == 20.0
    assert "OUROBOROS_REVIEW_ENFORCEMENT" not in prepared, "the retired key is never written"
    assert prepared["OUROBOROS_MODEL_CONSCIOUSNESS"] == ""
    # Onboarding no longer manages auto-grant; the global SSOT default applies.
    assert "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS" not in prepared


def test_settings_default_auto_grant_is_true():
    from ouroboros.config import SETTINGS_DEFAULTS

    assert SETTINGS_DEFAULTS["OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS"] == "true"


def test_prepare_onboarding_settings_preserves_existing_auto_grant_choice():
    payload = _base_payload()
    payload["OPENAI_API_KEY"] = "sk-openai-1234567890"

    prepared, error = prepare_onboarding_settings(
        payload,
        {"OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS": "false"},
    )

    assert error is None
    # Onboarding does not override an explicit existing choice.
    assert prepared["OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS"] == "false"


@pytest.mark.parametrize(("key", "value", "error"), [
    ("TOTAL_BUDGET", 0, "Budget must be greater than zero."),
    ("TOTAL_BUDGET", 0.005, "Budget must be at least 0.01."),
    ("OUROBOROS_PER_TASK_COST_USD", -1, "Per-task cost cap must be greater than zero."),
])
def test_prepare_onboarding_settings_rejects_invalid_budget_values(key, value, error):
    payload = _base_payload()
    payload["OPENAI_API_KEY"] = "sk-openai-1234567890"
    payload[key] = value

    prepared, actual_error = prepare_onboarding_settings(payload, {})

    assert prepared == {}
    assert actual_error == error


def test_prepare_onboarding_settings_accepts_cloudru_only_setup():
    payload = _base_payload()
    payload["CLOUDRU_FOUNDATION_MODELS_API_KEY"] = "cloudru-key-1234567890"
    payload["OUROBOROS_MODEL"] = "cloudru::zai-org/GLM-4.7"
    payload["OUROBOROS_MODEL_HEAVY"] = "cloudru::zai-org/GLM-4.7"
    payload["OUROBOROS_MODEL_LIGHT"] = "cloudru::zai-org/GLM-4.7"
    payload["OUROBOROS_MODEL_FALLBACKS"] = "cloudru::zai-org/GLM-4.7"

    prepared, error = prepare_onboarding_settings(payload, {})

    assert error is None
    assert prepared["CLOUDRU_FOUNDATION_MODELS_API_KEY"] == "cloudru-key-1234567890"
    assert prepared["OUROBOROS_MODEL"] == "cloudru::zai-org/GLM-4.7"


def test_prepare_onboarding_settings_accepts_minimax_only_setup():
    payload = _base_payload()
    payload.update({
        "MINIMAX_API_KEY": "minimax-key-1234567890",
        "MINIMAX_REGION": "CN_ZH",
        "OUROBOROS_MODEL": "minimax::MiniMax-M3",
        "OUROBOROS_MODEL_HEAVY": "minimax::MiniMax-M3",
        "OUROBOROS_MODEL_LIGHT": "minimax::MiniMax-M2.7",
        "OUROBOROS_MODEL_FALLBACKS": "minimax::MiniMax-M2.7",
    })

    prepared, error = prepare_onboarding_settings(payload, {})

    assert error is None
    assert prepared["MINIMAX_API_KEY"] == "minimax-key-1234567890"
    assert prepared["MINIMAX_REGION"] == "cn_zh"
    assert prepared["OUROBOROS_MODEL"] == "minimax::MiniMax-M3"
    assert prepared["OUROBOROS_MODEL_LIGHT"] == "minimax::MiniMax-M2.7"


def test_prepare_onboarding_settings_rejects_non_string_credentials():
    # A JSON object/array/number in a credential slot is a malformed API post:
    # str()-ing it used to persist "{'nested': ...}" as a working key with no
    # error. The validator now refuses with an honest message instead.
    for bad in ({"nested": "abcdefghij"}, ["sk-x"], 123, True):
        payload = _base_payload()
        payload.update({
            "DEEPSEEK_API_KEY": bad,
            "OUROBOROS_MODEL": "deepseek::deepseek-v4-pro",
        })
        prepared, error = prepare_onboarding_settings(payload, {})
        assert prepared == {}
        assert error == "DeepSeek API Key must be a text value."


def test_prepare_onboarding_settings_accepts_deepseek_only_setup():
    payload = _base_payload()
    payload.update({
        "DEEPSEEK_API_KEY": "sk-deepseek-key-1234567890",
        "OUROBOROS_MODEL": "deepseek::deepseek-v4-pro",
        "OUROBOROS_MODEL_LIGHT": "deepseek::deepseek-v4-flash",
        "OUROBOROS_MODEL_FALLBACKS": "deepseek::deepseek-v4-flash",
    })

    prepared, error = prepare_onboarding_settings(payload, {})

    assert error is None
    assert prepared["DEEPSEEK_API_KEY"] == "sk-deepseek-key-1234567890"
    assert prepared["OUROBOROS_MODEL"] == "deepseek::deepseek-v4-pro"
    assert prepared["OUROBOROS_MODEL_LIGHT"] == "deepseek::deepseek-v4-flash"


def test_prepare_onboarding_settings_rejects_unknown_minimax_region():
    payload = _base_payload()
    payload["MINIMAX_API_KEY"] = "minimax-key-1234567890"
    payload["MINIMAX_REGION"] = "unknown"

    prepared, error = prepare_onboarding_settings(payload, {})

    assert prepared == {}
    assert error == "MiniMax Region must be global_en or cn_zh."


def test_prepare_onboarding_settings_accepts_anthropic_only_setup():
    payload = _base_payload()
    payload["ANTHROPIC_API_KEY"] = "sk-ant-1234567890"
    payload["OUROBOROS_MODEL"] = "anthropic::claude-opus-4-6"
    payload["OUROBOROS_MODEL_HEAVY"] = "anthropic::claude-opus-4-6"
    payload["OUROBOROS_MODEL_LIGHT"] = "anthropic::claude-sonnet-4-6"
    payload["OUROBOROS_MODEL_FALLBACKS"] = "anthropic::claude-sonnet-4-6"

    prepared, error = prepare_onboarding_settings(payload, {})

    assert error is None
    assert prepared["ANTHROPIC_API_KEY"] == "sk-ant-1234567890"
    assert prepared["OUROBOROS_MODEL"] == "anthropic::claude-opus-4-6"


def test_prepare_onboarding_settings_rejects_local_only_cloud_routing():
    payload = _base_payload()
    payload["LOCAL_MODEL_SOURCE"] = "Qwen/Qwen2.5-7B-Instruct-GGUF"
    payload["LOCAL_MODEL_FILENAME"] = "qwen2.5-7b-instruct-q3_k_m.gguf"
    payload["LOCAL_ROUTING_MODE"] = "cloud"

    prepared, error = prepare_onboarding_settings(payload, {})

    assert prepared == {}
    assert error == "Local-only setups must route at least one model to the local runtime."


def test_prepare_onboarding_settings_rejects_consciousness_only_local_routing():
    payload = _base_payload()
    payload["LOCAL_MODEL_SOURCE"] = "Qwen/Qwen2.5-7B-Instruct-GGUF"
    payload["LOCAL_MODEL_FILENAME"] = "qwen2.5-7b-instruct-q3_k_m.gguf"
    payload["LOCAL_ROUTING_MODE"] = "cloud"
    payload["USE_LOCAL_CONSCIOUSNESS"] = True

    prepared, error = prepare_onboarding_settings(payload, {})

    assert prepared == {}
    assert error == "Local-only setups must route at least one model to the local runtime."


def test_prepare_onboarding_settings_sets_all_local_routes():
    payload = _base_payload()
    payload["LOCAL_MODEL_SOURCE"] = "Qwen/Qwen2.5-7B-Instruct-GGUF"
    payload["LOCAL_MODEL_FILENAME"] = "qwen2.5-7b-instruct-q3_k_m.gguf"
    payload["LOCAL_ROUTING_MODE"] = "all"

    prepared, error = prepare_onboarding_settings(payload, {})

    assert error is None
    assert prepared["USE_LOCAL_MAIN"] is True
    assert prepared["USE_LOCAL_LIGHT"] is True
    assert prepared["USE_LOCAL_CONSCIOUSNESS"] is True
    assert prepared["USE_LOCAL_FALLBACK"] is True


def test_onboarding_never_authors_or_rewrites_legacy_heavy():
    payload = _base_payload()
    payload["LOCAL_MODEL_SOURCE"] = "Qwen/Qwen2.5-7B-Instruct-GGUF"
    payload["LOCAL_MODEL_FILENAME"] = "qwen2.5-7b-instruct-q3_k_m.gguf"
    payload["LOCAL_ROUTING_MODE"] = "all"
    payload["OUROBOROS_MODEL_HEAVY"] = "incoming/zombie-heavy"
    payload["USE_LOCAL_HEAVY"] = False
    current = {
        "OUROBOROS_MODEL_HEAVY": "owner/legacy-heavy",
        "USE_LOCAL_HEAVY": True,
    }

    prepared, error = prepare_onboarding_settings(payload, current)

    assert error is None
    assert prepared["OUROBOROS_MODEL_HEAVY"] == "owner/legacy-heavy"
    assert prepared["USE_LOCAL_HEAVY"] is True


def test_prepare_onboarding_settings_preserves_non_wizard_provider_fields():
    """The wizard only edits fields it actually exposes. Settings fields
    that live in ``settings_ui.js`` but not in the wizard (``OPENAI_BASE_URL``,
    ``CLOUDRU_FOUNDATION_MODELS_BASE_URL``) must survive re-running onboarding.
    ``OPENAI_COMPATIBLE_*`` are now wizard-managed and come from the payload."""
    payload = _base_payload()
    payload["OPENAI_API_KEY"] = "sk-openai-1234567890"
    payload["OPENAI_COMPATIBLE_BASE_URL"] = "https://compat.example/v1"
    payload["OPENAI_COMPATIBLE_API_KEY"] = "compat-secret-xyz"
    current = {
        "OPENAI_BASE_URL": "https://legacy.example/v1",
        "CLOUDRU_FOUNDATION_MODELS_BASE_URL": "https://cloud.example/v1",
    }

    prepared, error = prepare_onboarding_settings(payload, current)

    assert error is None
    # Non-wizard fields are preserved from current settings.
    assert prepared["OPENAI_BASE_URL"] == "https://legacy.example/v1"
    assert prepared["CLOUDRU_FOUNDATION_MODELS_BASE_URL"] == "https://cloud.example/v1"
    # Compatible fields come from the wizard payload.
    assert prepared["OPENAI_COMPATIBLE_BASE_URL"] == "https://compat.example/v1"
    assert prepared["OPENAI_COMPATIBLE_API_KEY"] == "compat-secret-xyz"


_LEGACY_PAIR = {"OPENAI_BASE_URL": "http://127.0.0.1:8080/v1", "OPENAI_API_KEY": "sk-legacy-pair-0123456789"}


@pytest.mark.parametrize("saved, profile, dedicated, legacy", [
    # The legacy pair alone: its address arrives read-only, never in the dedicated field.
    (_LEGACY_PAIR, "openai-compatible", "", "http://127.0.0.1:8080/v1"),
    # Both pairs: the dedicated one is the endpoint (compatible_endpoint); the saved legacy address is still a fact.
    ({"OPENAI_API_KEY": "sk-official-0123456789"}, "openai", "", ""),
    ({}, "openrouter", "", ""),
])
def test_the_bootstrap_carries_a_legacy_address_without_moving_it(saved, profile, dedicated, legacy):
    state = build_setup_bootstrap(saved, "web")["initialState"]
    assert state["providerProfile"] == profile
    assert (state["compatibleBaseUrl"], state["legacyCompatibleBaseUrl"]) == (dedicated, legacy)
    # No key is copied into another pair's field, and none leaves the server.
    assert state["compatibleApiKey"] == ""
    assert state["openaiKey"] == ("***set***" if saved.get("OPENAI_API_KEY") else "")


def test_a_finish_that_edits_nothing_keeps_the_legacy_pair_exactly():
    """CLIENT_CONTRACT §4's mapping, by a client that does not know the additive field, and the
    builtin draft that also carries the address: completion keeps the saved pair as saved, whatever
    address a body names, and manufactures no dedicated pair."""
    saved = {**_LEGACY_PAIR, "OUROBOROS_MODEL": "openai-compatible::legacy-model"}
    bootstrap = build_setup_bootstrap(saved, "web")
    contract, state = bootstrap["contract"], bootstrap["initialState"]
    body = {row["settingKey"]: state[row["stateKey"]]
            for name in ("providerFields", "modelSlots", "budgetFields") for row in contract[name]}
    assert "reviewEnforcement" not in state and "reviewModes" not in contract
    body.update(OUROBOROS_RUNTIME_MODE=state["runtimeMode"])
    assert "OPENAI_BASE_URL" not in body
    for payload in (body, {**body, "OPENAI_BASE_URL": state["legacyCompatibleBaseUrl"]},
                    {**body, "OPENAI_BASE_URL": "http://127.0.0.1:1/v1"}):
        prepared, error = prepare_onboarding_settings(payload, saved)
        assert error is None
        assert {key: prepared[key] for key in _LEGACY_PAIR} == _LEGACY_PAIR
        assert prepared["OPENAI_COMPATIBLE_BASE_URL"] == prepared["OPENAI_COMPATIBLE_API_KEY"] == ""
        assert prepared["OUROBOROS_MODEL"] == "openai-compatible::legacy-model"


def test_prepare_onboarding_settings_accepts_openai_compatible_setup():
    """An OpenAI-compatible base URL alone (no key) is a valid remote provider."""
    payload = _base_payload()
    payload["OPENAI_COMPATIBLE_BASE_URL"] = "http://localhost:11434/v1"
    payload["OUROBOROS_MODEL"] = "openai-compatible::llama3"
    payload["OUROBOROS_MODEL_HEAVY"] = "openai-compatible::llama3"
    payload["OUROBOROS_MODEL_LIGHT"] = "openai-compatible::llama3"
    payload["OUROBOROS_MODEL_FALLBACKS"] = "openai-compatible::llama3"

    prepared, error = prepare_onboarding_settings(payload, {})

    assert error is None
    assert prepared["OPENAI_COMPATIBLE_BASE_URL"] == "http://localhost:11434/v1"
    assert prepared["OPENAI_COMPATIBLE_API_KEY"] == ""
    assert prepared["OUROBOROS_MODEL"] == "openai-compatible::llama3"


def test_setup_saves_the_compatible_consent_as_the_id_of_the_address_it_names():
    """The first-run screen's consent box rides the draft as ``OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED`` (the base URL
    as typed). Completion saves it as the id of that address, as Settings does (``llm_ollama_guard.consent_token``),
    withdraws it when the body sends it empty, keeps a saved one for a client that does not know the field, and never
    takes it for access: an address nobody can send to is still no provider."""
    from ouroboros.llm_ollama_guard import CONSENT_LABEL, consent_token

    address = "http://gateway.lan:8080/v1"
    key = "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED"
    field = next(row for row in build_setup_contract("web")["providerFields"] if row["settingKey"] == key)
    assert field["label"] == CONSENT_LABEL, "the contract, the box and the refusal's words name the consent alike"
    payload = {**_base_payload(), "OPENAI_COMPATIBLE_BASE_URL": address, "OUROBOROS_MODEL": "openai-compatible::any",
               "OUROBOROS_MODEL_LIGHT": "openai-compatible::any", "OUROBOROS_MODEL_FALLBACKS": ""}
    prepared, error = prepare_onboarding_settings({**payload, key: address}, {})
    assert error is None and prepared[key] == consent_token(address) != address, "saved as the id of the address, never the address"
    # The id read back and posted again stays; the typed address of a saved one names the same id.
    saved = {"OPENAI_COMPATIBLE_BASE_URL": address, key: prepared[key]}
    assert prepare_onboarding_settings({**payload, key: prepared[key]}, saved)[0][key] == consent_token(address)
    assert prepare_onboarding_settings({**payload, key: address}, saved)[0][key] == consent_token(address)
    # An older client keeps what is saved; an empty value is the withdrawal.
    assert prepare_onboarding_settings(payload, saved)[0][key] == consent_token(address)
    assert prepare_onboarding_settings({**payload, key: ""}, saved)[0][key] == ""
    # Another address was typed: the consent the box carries names that address, never the old one's.
    other = "http://other.lan:8080/v1"
    moved = prepare_onboarding_settings({**payload, "OPENAI_COMPATIBLE_BASE_URL": other, key: other}, saved)[0]
    assert moved[key] == consent_token(other) and moved[key] != consent_token(address)
    # A consent alone connects nothing.
    alone, refused = prepare_onboarding_settings({**_base_payload(), key: address}, {})
    assert alone == {} and refused == "Connect Codex, an API provider, or a local model before continuing."
    # The setup state starts without one, so a client that maps the contract sends none.
    state = build_setup_bootstrap({}, "web")["initialState"]
    assert state["compatibleContinueUnconfirmed"] == ""
    assert build_setup_bootstrap(saved, "web")["initialState"]["compatibleContinueUnconfirmed"] == consent_token(address)
    # The box stands for the address shown: a saved consent that names another address is not mounted as given, on
    # the built-in key or a row, so a token alone never ticks it and the owner can give one for the address they see.
    rows = [{"kind": "openai-compatible", "name": name, "base_url": url, "continue_unconfirmed": consent_token(address)}
            for name, url in (("stands", address), ("moved", other))]
    stale = build_setup_bootstrap({**saved, "OPENAI_COMPATIBLE_BASE_URL": other, "OUROBOROS_CONNECTIONS": rows}, "web")
    assert stale["initialState"]["compatibleContinueUnconfirmed"] == ""
    assert [row.get("continue_unconfirmed", "") for row in stale["initialState"]["connections"]] == [consent_token(address), ""]
    assert [row["continue_unconfirmed"] for row in rows] == [consent_token(address)] * 2, "the saved rows are not edited"


def test_a_named_rows_consent_is_saved_as_the_id_of_its_address_and_never_with_the_default_keys():
    """A key added in the first-run card keeps its own consent in its row (``continue_unconfirmed``), canonical like the
    built-in one, and the built-in key's consent is another field."""
    from ouroboros.llm_ollama_guard import consent_token

    address = "http://gateway.lan:8080/v1"
    row = {"kind": "openai-compatible", "name": "lab", "base_url": address, "continue_unconfirmed": address}
    prepared, error = prepare_onboarding_settings({**_base_payload(), "OUROBOROS_CONNECTIONS": [row]}, {})
    assert error is None
    assert prepared["OUROBOROS_CONNECTIONS"] == [{**row, "continue_unconfirmed": consent_token(address)}]
    assert prepared.get("OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED", "") == ""


def test_setup_keeps_how_long_ollama_holds_the_model_loaded():
    """Chosen on the key's page in Settings and no field of setup: a later Start keeps it, on the built-in connection
    and in the row a client posts back; a key removed in setup takes it along, as Remove in Settings does."""
    key, row = "OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE", {"kind": "openai-compatible", "name": "lab",
                                                       "base_url": "http://lab.lan/v1", "ollama_keep_alive": "30m"}
    assert key not in {field["settingKey"] for field in build_setup_contract("web")["providerFields"]}
    prepared, error = prepare_onboarding_settings({**_base_payload(), "OUROBOROS_CONNECTIONS": [row]}, {key: "15m"})
    assert error is None and (prepared[key], prepared["OUROBOROS_CONNECTIONS"]) == ("15m", [row])
    prepared, error = prepare_onboarding_settings(
        {**_base_payload(), "OPENAI_API_KEY": "sk-openai-1234567890", "OUROBOROS_MODEL": "openai::gpt-5.5",
         "OPENAI_COMPATIBLE_BASE_URL": ""}, {key: "15m", "OPENAI_COMPATIBLE_BASE_URL": "http://home.lan:11434/v1"})
    assert error is None and (prepared["OPENAI_COMPATIBLE_BASE_URL"], prepared[key]) == ("", "")


def test_prepare_onboarding_settings_accepts_empty_light():
    """Role-model (v6.39): only Main is required; empty Light falls back to Main, so
    the owner is not forced to fill every slot (mirrors the relaxed JS validateModelsStep
    and the live desktop launcher path)."""
    payload = _base_payload()
    payload["OPENAI_API_KEY"] = "sk-openai-1234567890"
    payload["OUROBOROS_MODEL"] = "openai::gpt-5.5"
    payload["OUROBOROS_MODEL_LIGHT"] = ""

    prepared, error = prepare_onboarding_settings(payload, {})

    assert error is None
    assert prepared["OUROBOROS_MODEL"] == "openai::gpt-5.5"


def test_prepare_onboarding_settings_still_requires_main_model():
    payload = _base_payload()
    payload["OPENAI_API_KEY"] = "sk-openai-1234567890"
    payload["OUROBOROS_MODEL"] = ""

    prepared, error = prepare_onboarding_settings(payload, {})

    assert prepared == {}
    assert "Main model" in error


def test_prepare_onboarding_settings_rejects_openai_compatible_key_without_base_url():
    payload = _base_payload()
    payload["OPENAI_COMPATIBLE_API_KEY"] = "compat-secret-xyz"

    prepared, error = prepare_onboarding_settings(payload, {})

    assert prepared == {}
    assert error == "Connect Codex, an API provider, or a local model before continuing."


def test_onboarding_frontend_uses_base_url_first_compatible_validation():
    payload = {**_base_payload(), "OPENAI_COMPATIBLE_BASE_URL": "http://localhost:41001/v1",
               "OPENAI_COMPATIBLE_API_KEY": "x", "OUROBOROS_MODEL": "openai-compatible::private-model"}
    prepared, error = prepare_onboarding_settings(payload, {})
    assert error is None
    assert prepared["OPENAI_COMPATIBLE_API_KEY"] == "x"


def test_build_onboarding_html_serves_a_real_page_with_linked_modules():
    """ONE onboarding host: the page LINKS its stylesheet and its ES module from
    /onboarding/static (the core's builtin tree, whatever main interface is selected)
    instead of inlining them, so the wizard's steps can import ordinary web/modules/*
    code. The bootstrap stays inline (it is per-install state)."""
    html = build_onboarding_html({})

    assert '<script type="module" src="/onboarding/static/modules/onboarding_wizard.js"></script>' in html
    assert '<link rel="stylesheet" href="/onboarding/static/onboarding.css">' in html
    assert 'src="/static/' not in html and 'href="/static/' not in html and "'/static/" not in html
    assert '"contract": {' in html
    assert '"providerFields": [' in html
    assert "openai::gpt-5.6-terra" in html
    assert "openai::gpt-5.6-luna" in html
    assert "anthropic::claude-sonnet-5" in html
    assert "minimax::MiniMax-M3" in html
    assert "minimax::MiniMax-M3.1-Flash" in html
    # The wizard's own source is no longer copied into the page body.
    assert "const STEP_ORDER = bootstrap.stepOrder" not in html


def test_onboarding_bootstrap_cannot_break_out_of_its_inline_script():
    """A stored provider value containing ``</script>`` must not close the
    element. ensure_ascii does not escape ``<``; the renderer does."""
    html = build_onboarding_html({"OPENAI_COMPATIBLE_BASE_URL": "https://x/</script><b>"})

    assert "</script><b>" not in html
    assert "\\u003c/script>\\u003cb>" in html


def test_bootstrap_freshness_is_explicit_display_provenance():
    from ouroboros.settings_defaults import SETTINGS_DEFAULTS

    settings = {"OUROBOROS_MODEL": SETTINGS_DEFAULTS["OUROBOROS_MODEL"]}
    assert build_setup_bootstrap(settings)["freshInstall"] is False
    fresh = build_setup_bootstrap({}, fresh_install=True)
    assert fresh["freshInstall"] is True
    assert fresh["initialState"]["mainModel"] == settings["OUROBOROS_MODEL"]
    assert '"freshInstall": true' in build_onboarding_html({}, fresh_install=True)


def test_reopened_wizard_shows_the_saved_vision_choice_and_defaults_only_a_missing_slot():
    """PR #1560 owner decision: an existing install's Vision choice, empty included,
    survives a reopened wizard. A loaded document carries every slot, so its blank is
    saved "inherit Main"; only a slot the document lacks takes the profile default."""
    from ouroboros.server_runtime import apply_runtime_provider_defaults, propose_unauthored_model_slots
    from ouroboros.settings_defaults import SETTINGS_DEFAULTS

    # What the loader reads for a document holding only the key: its unauthored slots on Z.ai's proposals.
    loaded = propose_unauthored_model_slots({**SETTINGS_DEFAULTS, "ZAI_API_KEY": "sk-zai-test-value"}, authored=())
    saved, _changed, _keys = apply_runtime_provider_defaults(loaded)
    initial = build_setup_bootstrap(saved, "web")["initialState"]
    assert (initial["providerProfile"], initial["mainModel"], initial["visionModel"]) == ("zai", "zai::glm-5.3", "")
    custom = build_setup_bootstrap({**saved, "OUROBOROS_MODEL_VISION": "zai::glm-ocr"}, "web")["initialState"]
    assert custom["visionModel"] == "zai::glm-ocr"
    missing = build_setup_bootstrap({"ZAI_API_KEY": "sk-zai-test-value"}, "web", fresh_install=True)["initialState"]
    assert missing["visionModel"] == "zai::glm-5.3-flash"


def test_onboarding_steps_and_stylesheet_keep_their_owner_facing_shape():
    contract = build_setup_contract("web")
    titles = {step["title"] for step in contract["steps"]}
    rails = {step["railCopy"] for step in contract["steps"]}
    css = (REPO / "web" / "onboarding.css").read_text(encoding="utf-8")

    assert {"Connect your accounts", "Choose models", "Choose access", "Review limits"} <= titles
    assert {"Subscriptions + API", "model slots"} <= rails
    # The rail names each step by one short word, so seven fit one line; the step heads keep their titles.
    assert [step["railTitle"] for step in contract["steps"]] == [
        "Accounts", "Models", "Access", "Consciousness", "Skills", "Limits", "Review"]
    assert all(" " not in step["railTitle"] for step in contract["steps"])
    # A phone's rail shows the current pill alone with «N of M» (no sideways rail of clipped pills).
    phone = css.split("@media (max-width: 720px)", 1)[1].split("\n}\n", 1)[0]
    assert ".wizard-step {\n    display: none;" in phone and ".wizard-step.active {" in phone and ".wizard-step-of {" in phone
    assert "scroll-snap-type" not in phone


def test_setup_contract_exports_active_model_slots_only():
    contract = build_setup_contract("web")
    setting_keys = {slot["settingKey"] for slot in contract["modelSlots"]}

    assert "OUROBOROS_MODEL_HEAVY" not in setting_keys
    assert "OUROBOROS_MODEL_HEAVY" not in repr(contract["modelSlots"])
    assert all("heavy" not in defaults for defaults in build_setup_bootstrap({}, "web")["modelDefaults"].values())
    assert all(len(mode["flags"]) == 4 for mode in contract["localRoutingModes"])


# --------------------------------------------------------------------------
# The Agents step (phase 3C)
# --------------------------------------------------------------------------


def test_agents_share_accounts_in_the_seven_step_onboarding():
    """Subscriptions and API access share the first step, then the same role editors; Consciousness (owner decision
    2026-11-20) and Skills (owner 2026-11-21) are their own steps between access and limits, each only where setup
    offers it."""
    contract = build_setup_contract("web")
    ids = [step["id"] for step in contract["steps"]]
    assert ids == ["accounts", "models", "review_mode", "consciousness", "skills", "budget", "summary"]
    assert build_setup_bootstrap({}, "web")["stepOrder"] == ids
    assert build_setup_bootstrap({}, "web", starter_choice=False)["stepOrder"] == [i for i in ids if i != "skills"]
    assert build_setup_bootstrap({}, "web", starter_choice=False, consciousness_first_state=False)["stepOrder"] == [
        "accounts", "models", "review_mode", "budget", "summary"]
    assert "coding agent" not in repr(contract).lower()
    assert contract["steps"][0]["title"] == "Connect your accounts"


def test_wizard_declares_the_subscription_intent_the_endpoint_expects():
    """The completion payload carries exactly the two declarations the shared
    setup contract names, and the owner's explicit escape hatch has a button."""
    source = (REPO / "web/modules/onboarding_wizard.js").read_text(encoding="utf-8")

    assert f"{SUBSCRIPTIONS_CONNECTED_FIELD}: state.agentsConnected.length > 0" in source
    assert f"{SKIP_SUBSCRIPTION_PRESETS_FIELD}: state.skipSubscriptionPresets" in source
    assert 'id="skip-presets-btn"' in source
    assert "Skip agent defaults" in source and "Use Main for reviewers" not in source
    recovery = source.split("async function prepareMainReviewers", 1)[1].split("async function saveWizard", 1)[0]
    assert "await agentsStep?.setSkipPresets(true, { replaceReviewers: true })" in recovery
    assert "render()" in recovery and "completeOnboardingAtomically" not in recovery
    save = source.split("async function saveWizard", 1)[1]
    assert "setSkipPresets(true)" not in save


def test_build_onboarding_html_accepts_web_host_mode():
    html = build_onboarding_html({}, host_mode="web")

    assert '"hostMode": "web"' in html
    assert '"supportsLocalRuntimeControls": true' in html


def test_setup_contract_groups_rarely_used_providers():
    """The provider-field ``group`` column drives the onboarding layout:
    Cloud.ru and both OpenAI-compatible fields collapse under "More options"
    while OpenRouter stays pinned at index 0 of the always-visible group."""
    contract = build_setup_contract("web")
    fields = contract["providerFields"]

    assert fields[0]["settingKey"] == "OPENROUTER_API_KEY"
    assert {field["settingKey"]: field["group"] for field in fields} == {
        "OPENROUTER_API_KEY": "primary",
        "OPENAI_API_KEY": "primary",
        "OPENAI_API_SURFACE": "more",
        "CLOUDRU_FOUNDATION_MODELS_API_KEY": "more",
        "GIGACHAT_CREDENTIALS": "more",
        "GIGACHAT_USER": "more",
        "GIGACHAT_PASSWORD": "more",
        "MINIMAX_API_KEY": "more",
        "MINIMAX_REGION": "more",
        "DEEPSEEK_API_KEY": "more",
        "ZAI_API_KEY": "more",
        "ZAI_PLAN": "more",
        "ANTHROPIC_API_KEY": "primary",
        "OPENAI_COMPATIBLE_BASE_URL": "more",
        "OPENAI_COMPATIBLE_API_KEY": "more",
        "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED": "more",
    }


def test_setup_contract_has_no_secret_values():
    contract = build_setup_contract("web")
    text = repr(contract)
    budget_fields = {field["settingKey"]: field for field in contract["budgetFields"]}
    assert budget_fields["TOTAL_BUDGET"]["note"] == budget_fields["OUROBOROS_PER_TASK_COST_USD"]["note"]
    assert "known spend" in budget_fields["TOTAL_BUDGET"]["note"]
    assert "not counted as $0" in budget_fields["TOTAL_BUDGET"]["note"]

    assert contract["hostMode"] == "web"
    assert "providerFields" in contract
    # The budgets have one editor in the app, the Costs rows, which find a field by its ``stateKey``: the contract
    # names no Settings input for them (the second editor in Settings is gone).
    assert all("settingsInputId" not in field for field in contract["budgetFields"])
    assert [field["stateKey"] for field in contract["budgetFields"]] == ["totalBudget", "perTaskCostUsd"]
    assert budget_fields["TOTAL_BUDGET"]["min"] == "0.01"
    assert budget_fields["TOTAL_BUDGET"]["step"] == "any"
    assert "settingsInputId" in contract["providerFields"][0]
    assert "OPENROUTER_API_KEY" in text
    assert "sk-or-v1-super-secret" not in text
    assert "sk-ant-super-secret" not in text
    empty_bootstrap = build_setup_bootstrap({}, "web")
    suggestions = empty_bootstrap["modelSuggestions"]
    assert "anthropic/claude-sonnet-5" in suggestions
    assert "anthropic::claude-sonnet-5" in suggestions
    assert "minimax::MiniMax-M3" in suggestions
    assert "minimax::MiniMax-M3.1-Flash" in suggestions
    assert "deepseek::deepseek-v4-pro" in suggestions
    assert "deepseek::deepseek-v4-flash" in suggestions
    assert empty_bootstrap["initialState"]["totalBudget"] == 200.0
    assert empty_bootstrap["initialState"]["perTaskCostUsd"] == 50.0
    assert budget_fields["TOTAL_BUDGET"]["default"] == 200.0
    assert budget_fields["OUROBOROS_PER_TASK_COST_USD"]["default"] == 50.0

    configured_value = "minimax-hidden-value"
    bootstrap = build_setup_bootstrap({"MINIMAX_API_KEY": configured_value}, "web")
    initial = bootstrap["initialState"]
    assert initial["providerProfile"] == "minimax"
    assert initial["mainModel"] == "minimax::MiniMax-M3"
    assert initial["lightModel"] == "minimax::MiniMax-M3.1-Flash"

    deepseek_bootstrap = build_setup_bootstrap({"DEEPSEEK_API_KEY": "ds-hidden-value"}, "web")
    deepseek_initial = deepseek_bootstrap["initialState"]
    assert deepseek_initial["providerProfile"] == "deepseek"
    assert deepseek_initial["mainModel"] == "deepseek::deepseek-v4-pro"
    assert deepseek_initial["lightModel"] == "deepseek::deepseek-flash"


# --- The served page must not hand back a stored credential -----------------
# The onboarding page is an unauthenticated GET on every host, and a non-loopback
# bind without OUROBOROS_NETWORK_PASSWORD is a supported configuration — so any
# client on the LAN could read whatever the bootstrap carries.

_SECRET_CANARIES = {
    "OPENROUTER_API_KEY": "sk-or-SECRETCANARY123",
    "OPENAI_API_KEY": "sk-openai-SECRETCANARY124",
    "OPENAI_COMPATIBLE_API_KEY": "compat-SECRETCANARY125",
    "CLOUDRU_FOUNDATION_MODELS_API_KEY": "cloudru-SECRETCANARY126",
    "MINIMAX_API_KEY": "minimax-SECRETCANARY127",
    "DEEPSEEK_API_KEY": "sk-ds-SECRETCANARY133",
    "ZAI_API_KEY": "sk-zai-SECRETCANARY134",
    "ANTHROPIC_API_KEY": "sk-ant-SECRETCANARY128",
    "GIGACHAT_CREDENTIALS": "giga-SECRETCANARY129",
    "GIGACHAT_PASSWORD": "gigapw-SECRETCANARY130",
    "GITHUB_TOKEN": "ghp-SECRETCANARY131",
    "OUROBOROS_NETWORK_PASSWORD": "netpw-SECRETCANARY132",
}


def test_every_secret_class_field_is_covered_by_the_canary_sweep():
    """The sweep below is only a class proof while it actually covers the class.

    Both authorities: the canonical credential keys, and every password-typed
    provider field (a new provider is usually added as the latter first).
    """
    from ouroboros.settings_setup_contract import (
        SECRET_SETTING_KEYS,
        secret_provider_setting_keys,
    )

    assert SECRET_SETTING_KEYS <= set(_SECRET_CANARIES)
    assert secret_provider_setting_keys() <= set(_SECRET_CANARIES)


def test_the_served_wizard_never_carries_a_stored_credential():
    """Not one masked field — every secret-class field, on the renderer both
    page routes share."""
    html = build_onboarding_html(dict(_SECRET_CANARIES), host_mode="web")

    leaked = sorted(key for key, value in _SECRET_CANARIES.items() if value in html)
    assert leaked == [], f"credential served verbatim in the onboarding page: {leaked}"


def test_a_configured_credential_is_reported_as_a_marker_not_a_prefix():
    """The wizard still learns WHICH providers are configured — that is the only
    fact it needs — and the marker leaks nothing about the value: no prefix, no
    length, nothing that narrows a guess."""
    from ouroboros.settings_setup_contract import (
        CONFIGURED_SECRET_PLACEHOLDER,
        secret_provider_setting_keys,
    )

    bootstrap = build_setup_bootstrap(dict(_SECRET_CANARIES), "web")
    state = bootstrap["initialState"]
    by_key = {field["settingKey"]: field for field in bootstrap["contract"]["providerFields"]}

    assert bootstrap["secretPlaceholder"] == CONFIGURED_SECRET_PLACEHOLDER
    for setting_key in secret_provider_setting_keys():
        value = state[by_key[setting_key]["stateKey"]]
        assert value == CONFIGURED_SECRET_PLACEHOLDER, setting_key
        # Not a redaction of the secret: no leading characters of it survive.
        assert not _SECRET_CANARIES[setting_key].startswith(value[:4])

    # An UNCONFIGURED provider still reads as unconfigured, or the wizard would
    # claim every key is set.
    empty = build_setup_bootstrap({}, "web")["initialState"]
    assert empty[by_key["OPENROUTER_API_KEY"]["stateKey"]] == ""


def test_a_wizard_save_that_touches_no_credential_leaves_the_stored_one_intact():
    """The untouched field posts the MARKER back. It must resolve to the stored
    secret — byte for byte — and the marker must never reach settings.json."""
    from ouroboros.settings_setup_contract import (
        CONFIGURED_SECRET_PLACEHOLDER,
        secret_provider_setting_keys,
    )

    stored = dict(_SECRET_CANARIES)
    payload = _base_payload()
    for setting_key in secret_provider_setting_keys():
        payload[setting_key] = CONFIGURED_SECRET_PLACEHOLDER

    prepared, error = prepare_onboarding_settings(payload, stored)

    assert error is None
    for setting_key in secret_provider_setting_keys():
        assert prepared[setting_key] == stored[setting_key], setting_key
    assert CONFIGURED_SECRET_PLACEHOLDER not in prepared.values()


def test_the_marker_can_never_become_a_credential():
    """With nothing stored, the marker resolves to EMPTY rather than being
    written as if the owner had typed it — otherwise a client echoing back what
    it was served could author a fake key, and the install would look configured
    while every provider call failed."""
    from ouroboros.settings_setup_contract import CONFIGURED_SECRET_PLACEHOLDER

    payload = _base_payload()
    payload["OPENROUTER_API_KEY"] = CONFIGURED_SECRET_PLACEHOLDER
    payload["OPENAI_API_KEY"] = "sk-openai-1234567890"

    prepared, error = prepare_onboarding_settings(payload, {})

    assert error is None
    assert prepared["OPENROUTER_API_KEY"] == ""
    assert prepared["OPENAI_API_KEY"] == "sk-openai-1234567890"


def test_the_generic_settings_merge_also_refuses_to_store_a_mask():
    """The other save path the wizard can take. Same rule, so the class is closed
    wherever a masked value is echoed back, not just in the setup validator."""
    from ouroboros.gateway.settings import _merge_settings_payload

    merged = _merge_settings_payload(
        {"OPENROUTER_API_KEY": "sk-or-v1-stored"},
        {"OPENROUTER_API_KEY": "***set***", "ANTHROPIC_API_KEY": "***set***"},
    )

    assert merged["OPENROUTER_API_KEY"] == "sk-or-v1-stored"
    assert merged.get("ANTHROPIC_API_KEY", "") == ""


def test_clearing_a_credential_field_still_clears_the_stored_secret():
    """The marker means "untouched", never "locked": an emptied field is an
    explicit owner decision and must still delete the stored key."""
    stored = {"OPENROUTER_API_KEY": "sk-or-v1-stored", "OPENAI_API_KEY": "sk-openai-1234567890"}
    payload = _base_payload()
    payload["OPENROUTER_API_KEY"] = ""
    payload["OPENAI_API_KEY"] = "sk-openai-1234567890"

    prepared, error = prepare_onboarding_settings(payload, stored)

    assert error is None
    assert prepared["OPENROUTER_API_KEY"] == ""


def test_api_settings_exposes_setup_contract_without_secrets(tmp_path):
    from unittest.mock import patch

    import server as srv
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    import ouroboros.gateway.settings as gw_settings

    secret = "sk-or-v1-super-secret-token"
    # `server.api_settings_get` copies the server module's current bindings
    # onto `ouroboros.gateway.settings` before delegating, so the provider-defaults
    # fake is patched in both namespaces. The gateway module binds no settings
    # reader of its own: the route reads `settings_read_view` (patched below),
    # and a copied loader lands on a name nothing reads.
    patches = [
        patch.object(srv, "apply_runtime_provider_defaults", lambda settings: (dict(settings), False, [])),
        patch.object(gw_settings, "settings_read_view", return_value=({"OPENROUTER_API_KEY": secret}, {})),
        patch.object(gw_settings, "apply_runtime_provider_defaults", lambda settings: (dict(settings), False, [])),
        patch("ouroboros.server_auth.get_configured_network_password", return_value=""),
    ]
    for item in patches:
        item.start()
    try:
        app = Starlette(routes=[Route("/api/settings", endpoint=srv.api_settings_get, methods=["GET"])])
        app.state.drive_root = tmp_path
        with TestClient(app) as client:
            response = client.get("/api/settings")
        assert response.status_code == 200
        assert secret not in response.text
        contract = response.json()["_meta"]["setup_contract"]
        assert contract["providerFields"][0]["settingKey"] == "OPENROUTER_API_KEY"
        assert secret not in repr(contract)
    finally:
        for item in patches:
            item.stop()


def _launcher_hosts_onboarding_on_the_live_server() -> bool:
    host = REPO / "ouroboros" / "launcher_onboarding.py"
    if not host.exists() or not (REPO / "launcher.py").exists():
        return False
    source = host.read_text(encoding="utf-8")
    return all(marker in source for marker in (
        "has_startup_ready_provider(settings)",
        "prepare_onboarding_settings(data, settings)",
        "def present_first_run_onboarding(",
    ))

_LAUNCHER_HOSTS_ONBOARDING = _launcher_hosts_onboarding_on_the_live_server()

@pytest.mark.skipif(
    not _LAUNCHER_HOSTS_ONBOARDING,
    reason="launcher.py does not host onboarding (may be an older bundle or post-refactor version)",
)
def test_launcher_points_first_run_onboarding_at_the_live_server():
    """The desktop setup window loads the SAME served page a browser owner sees,
    at the authoritative loopback port — not a detached pre-server document."""
    source = (REPO / "ouroboros" / "launcher_onboarding.py").read_text(encoding="utf-8")
    launcher_source = (REPO / "launcher.py").read_text(encoding="utf-8")

    assert "_present_first_run_onboarding(" in launcher_source
    assert 'url=f"http://127.0.0.1:{port}/onboarding"' in source
    assert "has_startup_ready_provider(settings)" in source
    assert "prepare_onboarding_settings(data, settings)" in source
    # The desktop bridge is window lifecycle + the disclosed legacy save only.
    assert "def claude_code_status(self) -> dict:" not in source
    assert "def install_claude_code(self) -> dict:" not in source
    assert "def fetch_compatible_models(self" not in source


# --- v6.82.0 rev.3-2: the wizard save authors safety "light" for NEW installs ---


def _fresh_settings_path(monkeypatch, tmp_path):
    from ouroboros import config as cfg

    monkeypatch.setattr(cfg, "SETTINGS_PATH", tmp_path / "settings.json")
    return cfg


def test_fresh_install_is_eligible_for_light_but_the_shared_validator_never_authors_it(
    monkeypatch, tmp_path,
):
    """A fresh install (no settings file) is ELIGIBLE for the new-install "light"
    coverage, but only the DESKTOP launcher authors it: the shared validator is also
    the web/Docker path, which posts through the non-owner generic /api/settings.
    SETTINGS_DEFAULTS itself stays "full" (rev.3-2)."""
    from ouroboros.config import SETTINGS_DEFAULTS
    from ouroboros.settings_setup_contract import wizard_authors_safety_light

    assert SETTINGS_DEFAULTS["OUROBOROS_SAFETY_MODE"] == "full"
    _fresh_settings_path(monkeypatch, tmp_path)  # no file on disk
    assert wizard_authors_safety_light() is True

    payload = _base_payload()
    payload["OPENAI_API_KEY"] = "sk-openai-1234567890"
    prepared, error = prepare_onboarding_settings(payload, {"OUROBOROS_SAFETY_MODE": "full"})

    assert error is None
    # The validator passes the CURRENT value through untouched — no authorship here.
    assert prepared["OUROBOROS_SAFETY_MODE"] == "full"


def test_wizard_save_respects_explicitly_stored_safety_mode(monkeypatch, tmp_path):
    """An install whose settings file explicitly carries a safety mode keeps it —
    re-running the wizard never lowers (or raises) an explicit owner choice."""
    import json

    cfg = _fresh_settings_path(monkeypatch, tmp_path)
    cfg.SETTINGS_PATH.write_text(json.dumps({"OUROBOROS_SAFETY_MODE": "full"}), encoding="utf-8")

    payload = _base_payload()
    payload["OPENAI_API_KEY"] = "sk-openai-1234567890"
    prepared, error = prepare_onboarding_settings(payload, {"OUROBOROS_SAFETY_MODE": "full"})

    assert error is None
    assert prepared["OUROBOROS_SAFETY_MODE"] == "full"


def test_wizard_authored_light_persists_and_generic_save_still_refuses(monkeypatch, tmp_path):
    """End-to-end persist seam: the launcher's wizard save names the key as authored
    and is allowed past the full->light ratchet; a plain (non-authored) save of the
    same lowering keeps raising PermissionError (the ratchet is untouched)."""
    import json

    from ouroboros import config as cfg

    monkeypatch.setattr(cfg, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    monkeypatch.delenv("OUROBOROS_SAFETY_MODE", raising=False)

    with pytest.raises(PermissionError, match="OUROBOROS_SAFETY_MODE lowering refused"):
        cfg.save_settings({"OUROBOROS_SAFETY_MODE": "light", "TOTAL_BUDGET": 10})

    cfg.save_settings(
        {"OUROBOROS_SAFETY_MODE": "light", "TOTAL_BUDGET": 10},
        onboarding_safety_default=True,
    )
    stored = json.loads(cfg.SETTINGS_PATH.read_text(encoding="utf-8"))
    assert stored["OUROBOROS_SAFETY_MODE"] == "light"

    # The narrow flag authorizes EXACTLY the fresh-install light authorship: once a
    # settings file exists it cannot lower again, and it can never authorize "off".
    with pytest.raises(PermissionError, match="OUROBOROS_SAFETY_MODE lowering refused"):
        cfg.save_settings(
            {"OUROBOROS_SAFETY_MODE": "off", "TOTAL_BUDGET": 10},
            onboarding_safety_default=True,
        )
    cfg.SETTINGS_PATH.unlink()
    with pytest.raises(PermissionError, match="OUROBOROS_SAFETY_MODE lowering refused"):
        cfg.save_settings(
            {"OUROBOROS_SAFETY_MODE": "off", "TOTAL_BUDGET": 10},
            onboarding_safety_default=True,
        )


def test_web_onboarding_host_never_authors_light(monkeypatch, tmp_path):
    """The web/Docker wizard posts the SAME payload through generic /api/settings,
    which drops the owner-only safety key — so a fresh web setup keeps Full. Pinned
    because the shared validator (used by both hosts) must never author it."""
    from ouroboros.gateway import settings as gw_settings

    _fresh_settings_path(monkeypatch, tmp_path)
    payload = _base_payload()
    payload["OPENAI_API_KEY"] = "sk-openai-1234567890"
    prepared, error = prepare_onboarding_settings(payload, {"OUROBOROS_SAFETY_MODE": "full"})
    assert error is None
    assert prepared["OUROBOROS_SAFETY_MODE"] == "full"
    # And the generic settings surface (the web wizard's save path) drops the key.
    source = pathlib.Path(gw_settings.__file__).read_text(encoding="utf-8")
    assert '"OUROBOROS_SAFETY_MODE",' in source


def test_settings_save_refuses_lock_timeout_without_deleting_the_owner_lock(
    monkeypatch, tmp_path,
):
    """A contending writer keeps both its lock and the prior settings bytes."""
    from ouroboros import config as cfg

    settings_path = tmp_path / "settings.json"
    settings_path.write_text('{"TOTAL_BUDGET": 7}', encoding="utf-8")
    lock_path = tmp_path / "settings.json.lock"
    lock_path.write_text("other-writer", encoding="utf-8")
    monkeypatch.setattr(cfg, "SETTINGS_PATH", settings_path)
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    monkeypatch.setattr(cfg, "_acquire_settings_lock", lambda timeout=2.0: None)

    with pytest.raises(TimeoutError, match="settings lock"):
        cfg.save_settings({"TOTAL_BUDGET": 99})

    assert settings_path.read_text(encoding="utf-8") == '{"TOTAL_BUDGET": 7}'
    assert lock_path.read_text(encoding="utf-8") == "other-writer"


def test_the_launcher_onboarding_module_authors_no_onboarding_settings():
    """CHANGED SUBJECT (D-8 closure). This used to pin that the desktop wizard
    save callback bound `save_settings` and passed the fresh-install safety
    default. That callback is gone: every host completes through
    `POST /api/onboarding/complete`, which authors the default itself.

    What is worth pinning now is the inverse, and it has since gone all the way:
    the module persists NOTHING. Its pre-server normalization is applied to the
    process environment and re-derived by every reader, so `save_settings` is no
    longer bound at all and the setup window gets a lifecycle bridge with no
    persistence."""
    from ouroboros import launcher_onboarding

    assert getattr(launcher_onboarding, "save_settings", None) is None
    source = pathlib.Path(launcher_onboarding.__file__).read_text(encoding="utf-8")
    assert "def save_wizard" not in source
    assert "onboarding_safety_default" not in source
    assert "prepare_onboarding_settings" not in source
    assert "save_settings(" not in source


def test_wizard_rejects_a_newly_typed_short_key():
    """The length check still guards a credential the owner actually authored."""
    payload = _base_payload()
    payload["OPENAI_API_KEY"] = "short"

    prepared, error = prepare_onboarding_settings(payload, {})

    assert prepared == {}
    assert error == "OpenAI API key looks too short."


def test_wizard_is_not_deadlocked_by_a_short_key_already_on_disk():
    """A stored too-short key must not veto the save that replaces it.

    build_initial_setup_state prefills every provider field from disk, so an
    untouched field posts the stored value back. Rejecting it discards the WHOLE
    payload — including the replacement typed in the same form — which makes the
    offending value the one value the wizard can never overwrite.

    The stored fixture deliberately carries ONLY the short key: a stored
    OPENAI_COMPATIBLE_BASE_URL would make has_startup_ready_provider() true and
    the wizard would never open for this install in the first place.
    """
    stored = {
        "OPENAI_COMPATIBLE_API_KEY": "ollama",
    }

    # 1. An unrelated change saves even though the short key rides along untouched.
    payload = _base_payload()
    payload["OPENAI_COMPATIBLE_API_KEY"] = "ollama"
    payload["OPENAI_COMPATIBLE_BASE_URL"] = "http://127.0.0.1:4000/v1"
    payload["OPENAI_API_KEY"] = "sk-openai-1234567890"

    prepared, error = prepare_onboarding_settings(payload, stored)

    assert error is None
    assert prepared["OPENAI_COMPATIBLE_API_KEY"] == "ollama"

    # 2. The owner can replace the short key with a real one.
    payload["OPENAI_COMPATIBLE_API_KEY"] = "sk-replacement-key-1234"

    prepared, error = prepare_onboarding_settings(payload, stored)

    assert error is None
    assert prepared["OPENAI_COMPATIBLE_API_KEY"] == "sk-replacement-key-1234"


def test_wizard_still_rejects_shortening_a_stored_key():
    """Editing a stored key DOWN to a too-short value is authorship, not a prefill."""
    stored = {"OPENAI_API_KEY": "sk-openai-1234567890"}
    payload = _base_payload()
    payload["OPENAI_API_KEY"] = "sk-short"

    prepared, error = prepare_onboarding_settings(payload, stored)

    assert prepared == {}
    assert error == "OpenAI API key looks too short."


def test_onboarding_frontend_exempts_unchanged_prefilled_keys_from_length_check():
    """The client-side mirror of the length check carries the same authorship rule.

    validateProvidersStep() runs the identical <10 rule against state prefilled
    from disk and blocks Next/Save BEFORE the payload reaches the server, so the
    server-side exemption alone leaves the wizard deadlocked. The JS must skip
    the length check for a value equal to its INITIAL_STATE prefill — and only
    for that value, so a newly typed short key is still rejected client-side.
    """
    source = (REPO / "web/modules/onboarding_wizard.js").read_text(encoding="utf-8")

    assert "value.length < 10 && value !== trim(INITIAL_STATE[field.stateKey])" in source

    # The exemption is now load-bearing for EVERY configured install, not just
    # legacy short keys: a prefilled field holds the configured-marker, which is
    # shorter than the minimum. Without the exemption the wizard would refuse to
    # advance on any install that already has a provider key.
    from ouroboros.settings_setup_contract import CONFIGURED_SECRET_PLACEHOLDER

    assert len(CONFIGURED_SECRET_PLACEHOLDER) < 10


def test_browser_render_smoke_fixture_is_the_live_bootstrap():
    """web/tests/onboarding_wizard_render.test.js boots the wizard module under a
    DOM stand-in with THIS fixture as ``window.__OURO_ONBOARDING_BOOTSTRAP__``.
    The fixture must be byte-for-byte the bootstrap the server injects for a
    fresh desktop install, so the browser smoke walks the real step order and
    field lists; regenerate it with
    ``python -c 'import json; from ouroboros.settings_setup_contract import
    build_setup_bootstrap; print(json.dumps(build_setup_bootstrap({}, "desktop"),
    indent=2, sort_keys=True))'`` when the contract changes."""
    import json
    import pathlib

    from ouroboros.settings_setup_contract import build_setup_bootstrap

    fixture_path = (
        pathlib.Path(__file__).resolve().parents[1]
        / "web" / "tests" / "fixtures" / "onboarding_bootstrap.json"
    )
    live = json.dumps(build_setup_bootstrap({}, "desktop"), indent=2, sort_keys=True) + "\n"
    assert fixture_path.read_text(encoding="utf-8") == live, (
        "web/tests/fixtures/onboarding_bootstrap.json drifted from build_setup_bootstrap({}, 'desktop')"
    )


def test_named_only_setup_masks_and_rehydrates_credentials_by_identity():
    rows = [
        {"kind": "openai-compatible", "name": "alpha", "label": "Long local reasoning server", "base_url": "http://localhost:41001/v1"},
        {"kind": "openai-compatible", "name": "beta", "base_url": "http://localhost:41002/v1", "api_key": "beta-SECRETCANARY"},
    ]
    settings = {"OUROBOROS_CONNECTIONS": rows, "OUROBOROS_MODEL": "openai-compatible@alpha::same-model",
                "OUROBOROS_MODEL_LIGHT": "openai-compatible@beta::same-model", "OUROBOROS_MODEL_FALLBACKS": ""}
    bootstrap = build_setup_bootstrap(settings, "web")
    assert "beta-SECRETCANARY" not in build_onboarding_html(settings, "web")
    assert bootstrap["initialState"]["connections"][0] == rows[0]
    masked = bootstrap["initialState"]["connections"]
    assert masked[1]["api_key"] != rows[1]["api_key"]
    payload = {**_base_payload(), **settings, "OUROBOROS_CONNECTIONS": masked}
    prepared, error = prepare_onboarding_settings(payload, settings)
    assert error is None
    assert prepared["OUROBOROS_CONNECTIONS"] == rows
    assert prepared["OUROBOROS_MODEL_LIGHT"] == settings["OUROBOROS_MODEL_LIGHT"]
    assert prepared["OUROBOROS_MODEL_FALLBACKS"] == ""
    # Omitting the field from an older wizard retains the rows; an explicit empty list clears them.
    payload.pop("OUROBOROS_CONNECTIONS")
    assert prepare_onboarding_settings(payload, settings)[0]["OUROBOROS_CONNECTIONS"] == rows
    payload.update(OPENAI_API_KEY="sk-openai-1234567890", OUROBOROS_CONNECTIONS=[])
    assert prepare_onboarding_settings(payload, settings)[0]["OUROBOROS_CONNECTIONS"] == []


@pytest.mark.parametrize("rows", [None, [{"kind": "openai-compatible", "name": "one", "api_key": 42}],
    [{"kind": "openai-compatible", "name": "one"}] * 2])
def test_onboarding_rejects_malformed_connection_draft_without_partial_settings(rows):
    prepared, error = prepare_onboarding_settings({**_base_payload(), "OPENAI_API_KEY": "sk-valid-1234567890",
                                                   "OUROBOROS_CONNECTIONS": rows}, {})
    assert prepared == {} and error


@pytest.mark.parametrize("row", [
    {"kind": "openai-compatible", "name": "one", "api_key": "x"},
    {"kind": "openai-compatible", "name": "one", "base_url": "http://localhost:41001/v1", "enabled": False},
])
def test_named_connection_needs_an_enabled_endpoint_for_remote_access(row):
    prepared, error = prepare_onboarding_settings({**_base_payload(), "OUROBOROS_CONNECTIONS": [row]}, {})
    assert prepared == {} and error == "Connect Codex, an API provider, or a local model before continuing."


def test_onboarding_seeds_a_new_openai_key_on_responses_and_keeps_an_existing_choice():
    """A key new to this install starts on Responses; a key the install already had keeps the API it ran (Chat
    when never chosen), and a client that does not send the field never clears a saved one."""
    from ouroboros.settings_setup_contract import derive_provider_profile

    payload = {**_base_payload(), "OPENAI_API_KEY": "sk-openai-1234567890"}
    prepared, error = prepare_onboarding_settings(payload, {})
    assert error is None and prepared["OPENAI_API_SURFACE"] == "responses"
    assert derive_provider_profile(prepared) == "openai-responses"
    prepared, error = prepare_onboarding_settings(payload, {"OPENAI_API_KEY": "sk-openai-1234567890"})
    assert error is None and prepared["OPENAI_API_SURFACE"] == ""
    assert derive_provider_profile(prepared) == "openai"
    kept, error = prepare_onboarding_settings(payload, {"OPENAI_API_KEY": "sk-openai-1234567890",
                                                        "OPENAI_API_SURFACE": "responses"})
    assert error is None and kept["OPENAI_API_SURFACE"] == "responses"
    refused, error = prepare_onboarding_settings({**payload, "OPENAI_API_SURFACE": "auto"}, {})
    assert refused == {} and error == "OpenAI API must be chat_completions or responses."


def test_the_responses_profile_is_offered_beside_the_unchanged_chat_profile():
    bootstrap = build_setup_bootstrap({}, "desktop")
    assert bootstrap["modelDefaults"]["openai"]["main"] == "openai::gpt-5.6-terra"
    assert (bootstrap["modelDefaults"]["openai-responses"]["main"], bootstrap["modelDefaults"]["openai-responses"]["light"],
            bootstrap["modelDefaults"]["openai-responses"]["fallback"]) == (
        "openai::gpt-6.1-terra", "openai::gpt-6-luna", "openai::gpt-6.1-sol")
