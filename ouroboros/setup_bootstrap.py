"""What the setup page opens with: the bootstrap of the first-run wizard, derived from the settings in force and the
saved document, written nowhere. What a finished setup may save is ``settings_setup_contract``."""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional

from ouroboros.config import SETTINGS_DEFAULTS, retained_tier_fact
from ouroboros.gateway.secret_rows import mask_connections
from ouroboros.local_model_launch import local_model_settings
from ouroboros.model_slots import (
    MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, MODEL_PROCESSING_PREFERENCES_KEY, normalize_model_role_options,
)
from ouroboros.provider_connections import connection_rows
from ouroboros.provider_models import CONNECTIONS_KEY, PROVIDER_KINDS
from ouroboros.secret_masking import CONFIGURED_SECRET_PLACEHOLDER
from ouroboros.settings_integrity import operator_variables, skill_environ
from ouroboros.settings_setup_contract import (
    CONNECTIONS_READ_FIELD, MONTHLY_BUDGET_KEY, ONBOARDING_COMPLETED_KEY, TIERS_READ_FIELD, _BUDGET_FIELDS,
    _COMPATIBLE_CONSENT, _MODEL_DEFAULTS, _MODEL_SLOTS, _PROVIDER_FIELDS, _SAVED_LOCAL_MIX, _STEP_ORDER, _monthly_of,
    _saved_local_flags, _string, build_setup_contract, derive_local_routing_mode, derive_provider_profile,
    model_defaults_for_profile, parse_budget_setting, secret_provider_setting_keys, setup_tier_read_token,
)

# Local presets (12.11.2026): the current Qwen generation, trained to 262,144 tokens with full attention in one
# layer of four, so a long window costs little memory. Each opens at 80,000 (owner, 29.11.2026): a fresh install's
# first turn needs about 34K tokens of input beside the reply's room, and the memory guard keeps 20,000 for memory.
# Measured memory: a Qwen3.5-9B server held 12.7 GB at 80,000 against 12.3 GB at 65,536 (29.11.2026); Qwen3.8-27B
# held 19.45 GB resident at 65,536; the 35B-A3B is not measured (``memoryGb`` null). Their GGUF files need a llama-cpp-python runtime
# from mid-2026 or later (0.3.36 loads the 27B).
_LOCAL_PRESETS: Dict[str, Dict[str, Any]] = {
    preset_id: {"label": f"{name} Q4_K_M ({file_gb:g} GB file)", "source": source, "filename": filename, "contextLength": 80000,
                "chatFormat": "", "fileGb": file_gb, "memoryGb": memory_gb, "memoryContextLength": measured_at}
    for preset_id, name, source, filename, file_gb, memory_gb, measured_at in (
        ("qwen35-9b", "Qwen3.5-9B", "unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf", 5.7, 12.7, 80000),
        ("qwen38-27b", "Qwen3.8-27B", "unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-Q4_K_M.gguf", 16.6, 19.45, 65536),
        ("qwen36-35b-a3b", "Qwen3.6-35B-A3B", "unsloth/Qwen3.6-35B-A3B-GGUF", "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", 22.0, None, None),
    )
}


_MODEL_SUGGESTIONS = list(dict.fromkeys(("google/gemini-4-hydrogen", "google/gemini-3.8-flash", "x-ai/grok-4.6", "openai/gpt-6.1-sol", "openai/gpt-6-luna", "openai/gpt-6.1-terra", "anthropic/claude-opus-5.5", "openai/gpt-5.6-terra", "openai/gpt-5.6-sol", "openai/gpt-5.6-luna", "openai::gpt-6.1-terra", "openai::gpt-6.1-sol", "openai::gpt-6-luna", "openai::gpt-5.6-terra", "openai::gpt-5.6-sol", "openai::gpt-5.6-luna", "anthropic/claude-sonnet-5", "anthropic/claude-opus-5", "anthropic::claude-sonnet-5-5", "anthropic::claude-sonnet-5", "anthropic::claude-opus-5-5", "anthropic::claude-opus-5", "anthropic::claude-opus-4-6", "deepseek/deepseek-v4-pro", "deepseek::deepseek-v4-pro", "deepseek::deepseek-flash", "deepseek::deepseek-v4-flash", "zai::glm-5.3", "zai::glm-5.3-flash", "openai-compatible::meta-llama/compatible", "cloudru::zai-org/GLM-4.7", "minimax::MiniMax-M3", "minimax::MiniMax-M3.1-Flash")))


def _own_address_kinds(settings: Mapping[str, Any]) -> list[str]:
    """The provider kinds whose built-in key this install sends to an address of its own, not to the vendor's. Setup
    does not show that address, so it tries no key there by itself."""
    from ouroboros.openrouter_attribution import is_public_openrouter_api, openrouter_base_url

    addresses = {kind: spec.flat_key("base_url") for kind, spec in PROVIDER_KINDS.items()} | {"openai": "OPENAI_BASE_URL"}
    own = [kind for kind, key in addresses.items()
           if key and _string(settings.get(key)) not in ("", _string(SETTINGS_DEFAULTS.get(key)))]
    return own if is_public_openrouter_api(openrouter_base_url()) else ["openrouter", *own]


def build_initial_setup_state(settings: dict, host_mode: str = "desktop", document: Optional[dict] = None) -> dict:
    profile = derive_provider_profile(settings)
    defaults = model_defaults_for_profile(profile)
    local_source = _string(settings.get("LOCAL_MODEL_SOURCE"))
    local_filename = _string(settings.get("LOCAL_MODEL_FILENAME"))
    local_preset = next(
        (preset_id for preset_id, preset in _LOCAL_PRESETS.items() if local_source == preset["source"] and local_filename == preset["filename"]),
        "custom" if local_source else "",
    )
    try:
        raw_context_length = settings.get("LOCAL_MODEL_CONTEXT_LENGTH", SETTINGS_DEFAULTS["LOCAL_MODEL_CONTEXT_LENGTH"])
        local_context_length = int(raw_context_length if raw_context_length not in (None, "") else SETTINGS_DEFAULTS["LOCAL_MODEL_CONTEXT_LENGTH"])
    except (TypeError, ValueError):
        local_context_length = int(SETTINGS_DEFAULTS["LOCAL_MODEL_CONTEXT_LENGTH"])
    launch = local_model_settings(settings)
    budget_state: dict[str, float] = {}
    for field in _BUDGET_FIELDS:
        value, error = parse_budget_setting(field["settingKey"], settings.get(field["settingKey"]), use_default_for_blank=True)
        budget_state[field["stateKey"]] = float(field["default"] if error or value is None else value)
    state = {
        "connections": mask_connections(list(connection_rows(settings.get(CONNECTIONS_KEY)))),
        # Read-only here: an older install's endpoint, paired with OPENAI_API_KEY while the dedicated
        # address is empty (``compatible_endpoint``). No provider field: completion keeps it as saved.
        "legacyCompatibleBaseUrl": _string(settings.get("OPENAI_BASE_URL")),
        "ownAddressKinds": _own_address_kinds(settings),
        "providerProfile": profile,
        "runtimeMode": _string(settings.get("OUROBOROS_RUNTIME_MODE")) or str(SETTINGS_DEFAULTS["OUROBOROS_RUNTIME_MODE"]),
        "skillsRepoPath": _string(settings.get("OUROBOROS_SKILLS_REPO_PATH")),
        "localPreset": local_preset,
        "localSource": local_source,
        "localFilename": local_filename,
        "localContextLength": local_context_length,
        "localGpuLayers": launch["LOCAL_MODEL_N_GPU_LAYERS"],
        "localPort": launch["LOCAL_MODEL_PORT"],
        "localChatFormat": _string(settings.get("LOCAL_MODEL_CHAT_FORMAT")),
        "localRoutingMode": derive_local_routing_mode(settings),
    }
    # A credential is reported as CONFIGURED, never handed back. The onboarding
    # page is served by an unauthenticated GET on every host, and on a supported
    # non-loopback bind without a network password that page is retrievable by
    # anyone on the LAN — so the bootstrap must carry the same "configured or
    # not" fact /api/settings carries, and nothing more. The wizard needs only
    # that fact: which providers are already set up.
    secret_keys = secret_provider_setting_keys()
    state.update({
        field["stateKey"]: (
            CONFIGURED_SECRET_PLACEHOLDER
            if field["settingKey"] in secret_keys and _string(settings.get(field["settingKey"]))
            else _string(settings.get(field["settingKey"]))
        )
        for field in _PROVIDER_FIELDS
    })
    # The consent box stands for the endpoint shown: a saved consent that names another endpoint (one changed outside
    # this form) is not mounted as given, on the built-in key or a row, so the box is never ticked by a token alone.
    from ouroboros.llm_ollama_guard import CONSENT_FIELD, consented
    from ouroboros.provider_models import compatible_endpoint

    mounted = next(field["stateKey"] for field in _PROVIDER_FIELDS if field["settingKey"] == _COMPATIBLE_CONSENT)
    if not consented(compatible_endpoint(lambda key: _string(settings.get(key)))[1], state[mounted]):
        state[mounted] = ""
    for row in state["connections"]:
        if CONSENT_FIELD in row and not consented(row.get("base_url"), row[CONSENT_FIELD]):
            del row[CONSENT_FIELD]
    state.update(budget_state)
    state["modelAccounts"] = normalize_model_role_options(MODEL_ACCOUNTS_KEY, settings.get(MODEL_ACCOUNTS_KEY))[0]
    state["modelContextWindows"] = normalize_model_role_options(MODEL_CONTEXT_WINDOWS_KEY, settings.get(MODEL_CONTEXT_WINDOWS_KEY))[0]
    state["modelProcessingPreferences"] = normalize_model_role_options(MODEL_PROCESSING_PREFERENCES_KEY, settings.get(MODEL_PROCESSING_PREFERENCES_KEY))[0]
    if retained := retained_tier_fact(document):  # the map above holds its fill; the wizard redraws it on new routes
        state["retainedTier"] = retained
    if document is not None:
        from ouroboros.gateway.owner_settings import setting_tokens

        state[CONNECTIONS_READ_FIELD] = setting_tokens(document, [CONNECTIONS_KEY], effective=settings)[CONNECTIONS_KEY]
        state[TIERS_READ_FIELD] = setup_tier_read_token(settings, document, retained=retained)
    # A loaded settings document carries every slot (defaults-merged), so a blank one
    # is a saved "inherit Main" and shows as saved; only a slot the document lacks
    # takes the profile default. A fresh install's wizard proposes its defaults itself.
    state.update({slot["stateKey"]: _string(settings[slot["settingKey"]]) if slot["settingKey"] in settings
                  else defaults[slot["slot"]] for slot in _MODEL_SLOTS})
    # The model slots the wizard proposes and may move to another key or a subscription's model (#2969): set by
    # neither the stored ``document`` (``settings`` when none is given) nor an operator's own variable. Any other
    # value, blank included, is kept.
    chosen = set(settings if document is None else document) | set(
        operator_variables(skill_environ(), [slot["settingKey"] for slot in _MODEL_SLOTS]))
    state["automaticModels"] = [slot["stateKey"] for slot in _MODEL_SLOTS if slot["settingKey"] not in chosen]
    # The Fallback shown is Main's local label that the local-only choice reads as, no saved chain: the wizard names it
    # untouched in ``propose_models`` until the owner edits that role's route (``gateway/onboarding._prepared_settings``).
    from ouroboros.server_runtime import local_fallback_only

    state["localFallbackOnly"] = bool(local_fallback_only(settings if document is None else document, settings))
    # The shown named keys the operator's launch supplies (``provider_connections.launch_connection_ids``): Turn off,
    # never Remove. Ids only, and only of rows ``connections`` already shows.
    from ouroboros.provider_connections import launch_connection_ids
    from ouroboros.provider_models import connection_id

    shown = {connection_id(_string(row.get("kind")), _string(row.get("name"))) for row in state["connections"]}
    state["launchBackedConnections"] = sorted(launch_connection_ids() & shown)
    return state


def consciousness_offer(settings: dict, *, enabled: Optional[bool] = None, first_state: bool = True) -> dict:
    """The setup's Consciousness switch, on its Limits step. It is offered only while the next boot mints a first state
    (``first_state``: ``state_initialization.first_state_pending``) and setup has never completed here; where any state
    exists the switch is absent, whatever the state says, and Dashboard › Consciousness changes it. ``enabled`` is the control as the
    state shows it, ``None`` where it is offered (no state yet: the switch starts on) and when unknown. The limits are
    the ones consciousness runs under now, as the runtime's own readers report them; the words are the host's
    (``first_run_words``)."""
    from ouroboros.runtime_limits import (
        get_consciousness_autonomy, get_consciousness_daily_usd, get_consciousness_max_tasks,
    )

    from ouroboros.consciousness_view import first_run_words

    offered = first_state and not _string(settings.get(ONBOARDING_COMPLETED_KEY))
    return {"offered": offered,
            "enabled": enabled if isinstance(enabled, bool) and not offered else None,
            "autonomy": get_consciousness_autonomy(), "dailyUsd": get_consciousness_daily_usd(),
            "maxTasks": get_consciousness_max_tasks(), "words": first_run_words(get_consciousness_autonomy())}


def spending_limit(settings: Mapping[str, Any], document: Optional[Mapping[str, Any]] = None, *,
                   fresh_install: bool = False) -> dict:
    """The one limit the setup's Limits step shows: the setting its sum is saved under, and the sum that rules there now
    (``null``: none does). A new install starts with a sum for each month that nobody has saved yet, so its page sends
    that sum even untouched (``sendUntouched``), unless the launch already limits it; on any other install only an edit
    is sent, and what rules stays the kind it is."""
    total = float(SETTINGS_DEFAULTS["TOTAL_BUDGET"])
    row = {"settingKey": MONTHLY_BUDGET_KEY, "period": "month", "value": total, "default": total,
           "min": "0.01", "step": "any", "zone": "", "sendUntouched": True}
    if monthly := _monthly_of(settings if document is None else document):
        return {**row, "value": monthly.limit_usd, "zone": monthly.zone, "sendUntouched": False}
    if fresh_install and not _string(skill_environ().get("TOTAL_BUDGET")):
        return row
    try:
        value = float(settings.get("TOTAL_BUDGET", total))
    except (TypeError, ValueError):
        value = total
    if not math.isfinite(value):
        value = total
    return {**row, "settingKey": "TOTAL_BUDGET", "period": "total", "value": value if value > 0 else None,
            "sendUntouched": False}


def build_setup_bootstrap(settings: dict, host_mode: str = "desktop", *, fresh_install: bool = False,
                          consciousness_enabled: Optional[bool] = None, consciousness_first_state: bool = True,
                          document: Optional[dict] = None, starter_choice: bool = True) -> dict:
    """The wizard's bootstrap. ``starter_choice``: completion honors the starter ticks here
    (``skill_starter.starter_choice_open``); without it the Skills step is absent."""
    from ouroboros.deployment_policy import policy_state

    normalized_host = "web" if host_mode == "web" else "desktop"
    offer = consciousness_offer(settings, enabled=consciousness_enabled, first_state=consciousness_first_state)
    contract, state = build_setup_contract(normalized_host), build_initial_setup_state(settings, normalized_host, document)
    if state["localRoutingMode"] == _SAVED_LOCAL_MIX:
        contract["localRoutingModes"].append({"value": _SAVED_LOCAL_MIX, "buttonLabel": "As in Settings",
                                              "label": "As set in Settings", "flags": _saved_local_flags(settings)})
    return {
        "hostMode": normalized_host,
        # Display provenance only; completion re-proves install eligibility.
        # Unknown/legacy callers preserve existing model choices conservatively.
        "freshInstall": fresh_install,
        "supportsLocalRuntimeControls": normalized_host == "web",
        "stepOrder": [step for step in _STEP_ORDER if starter_choice or step != "skills"],
        "modelDefaults": {key: dict(value) for key, value in _MODEL_DEFAULTS.items()},
        "localPresets": {key: dict(value) for key, value in _LOCAL_PRESETS.items()},
        "modelSuggestions": list(_MODEL_SUGGESTIONS),
        # The wizard must recognize its own "already configured" marker without
        # hardcoding it: a prefilled credential field holds this string, not a key.
        "secretPlaceholder": CONFIGURED_SECRET_PLACEHOLDER,
        "contract": contract,
        "initialState": state,
        "consciousnessOffer": offer,
        "spendingLimit": spending_limit(settings, document, fresh_install=fresh_install),
        "deployment": policy_state(),
    }
