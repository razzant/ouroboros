"""Shared Settings/Onboarding setup contract and payload validation."""

from __future__ import annotations

import json
import math
import os
import re
import time
from hashlib import sha256
from typing import Any, Dict, Mapping, NamedTuple, Optional, Tuple

from ouroboros.budget_period import month_key, next_reset
from ouroboros.config import SETTINGS_DEFAULTS, VALID_RUNTIME_MODES, tier_edit_facts
from ouroboros.review_run_isolation import run_cap_from_env
from ouroboros.settings_scales import UNLIMITED, UNLIMITED_ALIASES, monthly_sum
from ouroboros.provider_models import (
    CONNECTIONS_KEY, DIRECT_PROVIDER_DEFAULTS, MINIMAX_REGION_ENDPOINTS, OPENAI_RESPONSES_DIRECT_DEFAULTS, PROVIDER_KINDS, choice_error,
)
from ouroboros.secret_masking import (
    CONFIGURED_SECRET_PLACEHOLDER,
    MASKED_SECRET_SETTING_KEYS as SECRET_SETTING_KEYS,
    looks_masked_settings_secret,
)
from ouroboros.model_slots import (
    MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, MODEL_PROCESSING_PREFERENCES_KEY,
    normalize_model_role_options,
)
from ouroboros.provider_models import parse_claudexor_model, provider_for_model
from ouroboros.provider_connections import canonical_builtin_consent, configured_connections, connection_rows, normalize_connections
from ouroboros.gateway.secret_rows import rehydrate_connections, typed_connection_secrets
from ouroboros.settings_integrity import skill_environ


# The monthly sum is the owner's choice. The save that sets it writes the other three beside it, and removing the month
# removes all four. None of them is ever read from an environment.
MONTHLY_BUDGET_KEY = "OUROBOROS_MONTHLY_BUDGET_USD"
BUDGET_TIMEZONE_KEY = "OUROBOROS_BUDGET_TIMEZONE"
MONTHLY_BUDGET_SINCE_KEY = "OUROBOROS_MONTHLY_BUDGET_SINCE"
MONTHLY_BUDGET_RAISED_AT_KEY = "OUROBOROS_MONTHLY_BUDGET_RAISED_AT"
CONSCIOUSNESS_DAILY_KEY = "OUROBOROS_CONSCIOUSNESS_DAILY_USD"
MONTHLY_BUDGET_FACTS = (BUDGET_TIMEZONE_KEY, MONTHLY_BUDGET_SINCE_KEY, MONTHLY_BUDGET_RAISED_AT_KEY)


class MonthlyBudget(NamedTuple):
    """The saved monthly sum and what its save wrote beside it."""

    limit_usd: float
    zone: str  # its months turn at this zone's midnight, whatever zone the server or a reader is in
    since: str  # the instant of the first save, ISO-8601 UTC as written
    raised_at: str  # the instant of the last save that raised the sum


class _SavedLimits(NamedTuple):
    """The money limits of one verified settings document, with the stamp of the file they were read from."""

    stamp: Tuple[Any, ...] = ()
    total: str = ""
    monthly: Optional[MonthlyBudget] = None


_SAVED_LIMITS = _SavedLimits()


def _monthly_of(document: Mapping[str, Any]) -> Optional[MonthlyBudget]:
    """A finite sum above zero is a month; an absent key, ``unlimited`` or a damaged value is none."""
    from ouroboros.client_surface import normalize_timezone_name

    if (limit := monthly_sum(document.get(MONTHLY_BUDGET_KEY))) is None:
        return None
    zone, since, raised_at = (str(document.get(key) or "").strip() for key in MONTHLY_BUDGET_FACTS)
    return MonthlyBudget(limit, normalize_timezone_name(zone) or "UTC", since, raised_at)


def _saved_limits() -> Tuple[_SavedLimits, bool]:
    """The money limits of the owner's CURRENT saved document, and whether that document answered this time.

    They are immediate settings, but a worker process re-projects the
    settings document into its environment only when a task STARTS, so for the
    hours a task runs that environment answers with the budget of its first
    minute: an owner who topped the budget up mid-run watched the task stop at
    the old number. The document itself is the one channel every process already
    shares (``loop_tool_execution._get_tool_timeout`` reads it through the
    loader on every tool call; the MCP reload stat-gates it), so it is asked
    first, for all the limits at once. The read is unlocked (saves are
    atomic, and only writers need the settings lock) and re-parses only when the
    file changed, so a reservation costs one ``stat``.

    A missing file, a refused integrity pin or a failed read is ``False`` and is
    never remembered, because a settings hiccup must never become a money-path
    exception nor a sticky answer. Beside it stand the values this process last
    verified of this same file: the total leaves such a moment to the
    environment (the last verified projection of the document), the month, which
    no environment holds, goes on as last verified."""
    global _SAVED_LIMITS
    from ouroboros import config
    from ouroboros.settings_integrity import read_settings_json_verified

    path, kept = config.SETTINGS_PATH, _SAVED_LIMITS
    if kept.stamp[:1] != (str(path),):
        kept = _SavedLimits()  # another document's values answer for nothing here
    try:
        found = path.stat()
    except OSError:
        return kept, False
    stamp = (str(path), found.st_dev, found.st_ino, found.st_mtime_ns, found.st_size)
    if kept.stamp != stamp:
        try:
            document = read_settings_json_verified(path)
        except Exception:
            return kept, False
        if not isinstance(document, dict):
            # Without a pin the verified reader answers None for an absent,
            # unreadable or undecodable file instead of raising: the same
            # failure, the same rule.
            return kept, False
        saved = document.get("TOTAL_BUDGET")
        _SAVED_LIMITS = kept = _SavedLimits(stamp, "" if saved is None else str(saved).strip(), _monthly_of(document))
    return kept, True


def _total_budget(saved: _SavedLimits, answered: bool) -> Optional[float]:
    raw = saved.total if answered else ""
    if not raw:
        # A verified document without the key ("") leaves it to an operator's own launch variable, one a save
        # shadowed included, never to this process tree's projection of an earlier save
        # (``settings_integrity.skill_environ``, as the server reads it after an Undo); with no verified document
        # the environment answers as it is (a launch-only install, the last verified projection).
        raw = str((skill_environ() if answered else os.environ).get("TOTAL_BUDGET", "") or "").strip()
    default = float(SETTINGS_DEFAULTS["TOTAL_BUDGET"])
    if not raw:
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value):
        return default
    return value if value > 0 else None


def saved_total_budget_usd() -> Optional[float]:
    """The total budget itself, whether or not a month rules: the limit that belongs beside all-time spending (in an
    isolated run, whose ledger is its own, the run's cap). None when the owner set no limit.

    Lives beside this setting's owner-facing declaration below, because the
    question it answers is what the declared default MEANS at runtime. Every
    reader used to invent its own fallback for an absent key and they disagreed
    threefold on the same install ($1, no limit at all, $200): the same machine
    could reject a task at round one on the loop's money axis while the ledger
    fence still allowed $200 of work. An absent key is not an owner decision,
    so absence (no saved value and no launch variable) resolves to the product
    default here. A non-positive value IS an owner decision and keeps its
    historical meaning of no finite global budget.
    """
    run_cap = run_cap_from_env()
    return _total_budget(*_saved_limits()) if run_cap is None else run_cap


def monthly_budget() -> Optional[MonthlyBudget]:
    """The monthly sum that rules now; None while none is set and under an isolated run's own cap.

    A failed read of the document keeps the month this process last verified. The total's answer to such a moment, the
    environment, would measure all-time spending against a total nobody raises any more once a month is set, and
    would stop paid work until the next month over one unlucky read (Windows: a file opened while a writer replaces it).
    """
    return None if run_cap_from_env() is not None else _saved_limits()[0].monthly


def budget_month(now: Optional[float] = None) -> str:
    """The month whose money the limit in force counts, ``"2026-12"`` in the zone the sum was set in; ``""`` while no
    month rules and all-time spending counts. The clock names it at each question, so nothing runs on the first."""
    monthly = monthly_budget()
    return "" if monthly is None else month_key(time.time() if now is None else now, monthly.zone)


def month_ends(now: Optional[float] = None) -> Optional[float]:
    """When the month whose money the limit counts ends and that money starts over; None while no month rules."""
    monthly = monthly_budget()
    return None if monthly is None else next_reset(time.time() if now is None else now, monthly.zone)


def resolve_total_budget_usd() -> Optional[float]:
    """The effective global money limit, or None when the owner set no limit.

    While a monthly sum is set it takes the place of the total budget, and the limit
    counts one month's money instead of all of it (``budget_month``). The usage store
    measures its global spend the same way (``usage_days.DayReads.limit_bucket``), so
    a reader that pairs the two needs to know nothing of months.

    A run cap a launcher set BEFORE settings load (``review_run_isolation``; its one
    producer is the isolated contributor review lane) is that process tree's whole
    global limit and the saved document is not consulted: the isolated ledger
    starts empty, so a saved budget would otherwise become a fresh
    allowance there. An unreadable cap is a zero allowance, never "no limit".
    """
    run_cap = run_cap_from_env()
    if run_cap is not None:
        return run_cap
    saved, answered = _saved_limits()
    return saved.monthly.limit_usd if saved.monthly else _total_budget(saved, answered)


def limit_key() -> str:
    """The setting that holds the limit in force, so nobody is sent to raise a number that no longer decides."""
    return MONTHLY_BUDGET_KEY if budget_month() else "TOTAL_BUDGET"


def limit_identity() -> Tuple[Optional[float], str]:
    """What an answer held about the limit has to match to be used again: the limit and the month it counts. The number
    alone does not tell December's $200 from January's."""
    return resolve_total_budget_usd(), budget_month()


def _rows(keys: tuple[str, ...], specs: tuple[tuple[Any, ...], ...]) -> list[dict]:
    rows = []
    for spec in specs:
        if len(spec) != len(keys):
            raise ValueError(f"setup contract row has {len(spec)} fields, expected {len(keys)}")
        rows.append(dict(zip(keys, spec)))
    return rows


_MODEL_DEFAULTS = {
    "openrouter": {
        "main": str(SETTINGS_DEFAULTS["OUROBOROS_MODEL"]),
        "light": str(SETTINGS_DEFAULTS["OUROBOROS_MODEL_LIGHT"]),
        "vision": str(SETTINGS_DEFAULTS["OUROBOROS_MODEL_VISION"]),
        "consciousness": str(SETTINGS_DEFAULTS["OUROBOROS_MODEL_CONSCIOUSNESS"]),
        "fallback": str(SETTINGS_DEFAULTS["OUROBOROS_MODEL_FALLBACKS"]),
    },
    # Every direct provider's own defaults (provider_models.DIRECT_PROVIDER_DEFAULTS), never a second list;
    # an OpenAI connection on Responses has its own (``direct_provider_defaults``).
    **{kind: {key: value for key, value in defaults.items() if key != "heavy"}
       for kind, defaults in {**DIRECT_PROVIDER_DEFAULTS, "openai-responses": OPENAI_RESPONSES_DIRECT_DEFAULTS}.items()},
    # No defaults: model names are server-specific; user must fill all slots.
    "openai-compatible": {"main": "", "light": "", "vision": "", "fallback": ""},
    # Several direct providers and no router: the owner chooses Main; no provider is guessed.
    "direct-multi": {"main": "", "light": "", "vision": "", "fallback": ""},
}
# Local-only: Light follows the local Main and Fallbacks is no chain (the boot proposal,
# server_runtime.provider_slot_proposals); Main keeps the shipped id as the local label.
_MODEL_DEFAULTS["local"] = {**_MODEL_DEFAULTS["openrouter"], "light": "", "fallback": ""}
for _profile_defaults in _MODEL_DEFAULTS.values():
    _profile_defaults.setdefault("consciousness", "")
    _profile_defaults.setdefault("vision", "")
    _profile_defaults.setdefault("safety", "")

# ``railTitle`` names a step in the rail (one line for all four); ``title`` heads the step itself. Models, their tiers
# and the agents have no step: setup proposes them, and Settings changes them.
_STEPS = _rows(("id", "title", "railTitle", "railCopy", "copy", "footer"), (
    ("accounts", "Sign in", "Sign in", "", "One plan, one API key or a local model is enough to start.", ""),
    ("skills", "What I start with", "Skills", "", "Connect your phone, and untick what you don't need.", "Add or remove skills any time in Extensions."),
    ("budget", "How much may I do?", "Limits", "", "Already set. Change anything, now or later.", ""),
    ("summary", "This is how I'll work.", "Review", "", "Change any line, or start.", ""),
))
_STEP_ORDER = [step["id"] for step in _STEPS]

# The "group" column drives onboarding layout only: "primary" fields render in
# the always-visible access grid, "more" fields render inside the collapsed
# "More options" disclosure. Every input stays mounted in the DOM either way.
_PROVIDER_FIELDS = _rows(("id", "stateKey", "settingKey", "settingsInputId", "label", "placeholder", "note", "inputType", "group"), (
    ("openrouter-key", "openrouterKey", "OPENROUTER_API_KEY", "s-openrouter", "OpenRouter API Key", "sk-or-v1-...", "Best when you want one router for OpenAI, Anthropic, Google, and more.", "password", "primary"),
    ("openai-key", "openaiKey", "OPENAI_API_KEY", "s-openai", "OpenAI API Key", "sk-...", "", "password", "primary"),
    # Drawn as the key card's API strip under the key, never as a text field: only its label names it, in a refusal.
    ("openai-api-surface", "openaiApiSurface", "OPENAI_API_SURFACE", "s-openai-api-surface", "OpenAI API", "", "", "text", "more"),
    ("cloudru-key", "cloudruKey", "CLOUDRU_FOUNDATION_MODELS_API_KEY", "s-cloudru-key", "Cloud.ru Foundation Models API Key", "Cloud.ru API key", "", "password", "more"),
    # GigaChat is ready with an authorization key, or a user and password (provider_models.PROVIDER_KINDS).
    ("gigachat-credentials", "gigachatCredentials", "GIGACHAT_CREDENTIALS", "s-gigachat-credentials", "GigaChat Authorization Key", "Base64 client_id:secret", "", "password", "more"),
    ("gigachat-user", "gigachatUser", "GIGACHAT_USER", "s-gigachat-user", "GigaChat User", "username", "Basic auth instead of an authorization key, with the password below.", "text", "more"),
    ("gigachat-password", "gigachatPassword", "GIGACHAT_PASSWORD", "s-gigachat-password", "GigaChat Password", "password", "Basic auth, with the user above.", "password", "more"),
    ("minimax-key", "minimaxKey", "MINIMAX_API_KEY", "s-minimax-key", "MiniMax API Key", "MiniMax API key", "", "password", "more"),
    ("minimax-region", "minimaxRegion", "MINIMAX_REGION", "s-minimax-region", "MiniMax Region", "global_en or cn_zh", "Choose global_en for the global endpoint or cn_zh for the China endpoint.", "text", "more"),
    ("deepseek-key", "deepseekKey", "DEEPSEEK_API_KEY", "s-deepseek-key", "DeepSeek API Key", "sk-...", "", "password", "more"),
    ("aimlapi-key", "aimlapiKey", "AIMLAPI_API_KEY", "s-aimlapi-key", "AI/ML API Key", "...", "AI/ML API chooses the provider for each request. This connection does not request zero data retention.", "password", "more"),
    ("zai-key", "zaiKey", "ZAI_API_KEY", "s-zai-key", "Z.ai API Key (GLM)", "...", "", "password", "more"),
    ("zai-plan", "zaiPlan", "ZAI_PLAN", "s-zai-plan", "Z.ai Plan", "payg or coding", "Choose payg (pay-as-you-go, default) or coding (Coding Plan endpoint; officially intended for supported coding tools only).", "text", "more"),
    ("anthropic-key", "anthropicKey", "ANTHROPIC_API_KEY", "s-anthropic", "Anthropic API Key", "sk-ant-...", "Saved for models routed straight to Anthropic, and for Claude tooling.", "password", "primary"),
    ("openai-compatible-url", "compatibleBaseUrl", "OPENAI_COMPATIBLE_BASE_URL", "s-compatible-url", "OpenAI-compatible Base URL", "http://localhost:11434/v1", "Base URL for your OpenAI-compatible endpoint (e.g. Ollama, LM Studio, vLLM). Required whenever a slot uses the OpenAI-compatible endpoint as its source.", "url", "more"),
    ("openai-compatible-key", "compatibleApiKey", "OPENAI_COMPATIBLE_API_KEY", "s-compatible-key", "OpenAI-compatible API Key", "Leave empty for no auth", "API key for the endpoint. Leave empty if your server does not require authentication.", "password", "more"),
    # Drawn as the compatible card's consent box, never as a text field. It holds the base URL the owner lets Ouroboros
    # send to although its server names no program (saved as that address's id); empty withdraws it.
    ("openai-compatible-continue", "compatibleContinueUnconfirmed", "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED", "s-compatible-continue", "Continue via the compatible API without confirmation that history is preserved", "", "The Base URL you let Ouroboros send to although that server names no program, saved as the address's id. Empty withdraws it; it never opens an address where Ollama was seen.", "text", "more"),
))
# The built-in compatible key's consent: a field of the draft, sent or absent (an older client never clears a saved one).
_COMPATIBLE_CONSENT = PROVIDER_KINDS["openai-compatible"].flat_key("continue_unconfirmed")

# Secret-key membership and its configured marker are re-exported from the
# leaf wire contract so onboarding, Settings, repair, and persistence cannot drift.

_PROFILE_SPECS = {
    "openrouter": ("OpenRouter", "OpenRouter is present, so the next step keeps router-style defaults while still saving any extra direct keys you paste here.", "OpenRouter-style routing remains active. OpenRouter stays the source for ids such as openai/gpt-5.6-terra or anthropic/claude-sonnet-5."),
    "openai": ("OpenAI", "OpenAI is present, so the next step prefills OpenAI's own model ids.", "OpenAI-only setup detected. These defaults are explicit and official."),
    "gigachat": ("GigaChat", "GigaChat is present, so the next step prefills GigaChat's own model ids.", "GigaChat-only setup detected. These defaults use GigaChat's own model ids."),
    "cloudru": ("Cloud.ru Foundation Models", "Cloud.ru is present, so the next step prefills Cloud.ru's own model ids.", "Cloud.ru-only setup detected. These defaults use Cloud.ru's own model ids."),
    "minimax": ("MiniMax", "MiniMax is present, so the next step prefills MiniMax's own model ids.", "MiniMax-only setup detected. These defaults include MiniMax-M3 and MiniMax-M3.1-Flash."),
    "deepseek": ("DeepSeek", "DeepSeek is present, so the next step prefills DeepSeek's own model ids.", "DeepSeek-only setup detected. These defaults use deepseek-v4-pro for main work and deepseek-flash for the light lane."),
    "zai": ("Z.ai (GLM)", "Z.ai is present, so the next step prefills Z.ai's own GLM model ids.", "Z.ai-only setup detected. These defaults use glm-5.3 for main work and glm-5.3-flash for the light lane. The plan setting selects the pay-as-you-go or Coding Plan endpoint."),
    "aimlapi": ("AI/ML API", "AI/ML API is present, so the next step prefills model ids from its catalog.", "AI/ML API-only setup detected. These defaults use anthropic/claude-sonnet-5.5 for main work and google/gemini-3.8-flash for the light lane."),
    "anthropic": ("Anthropic", "Anthropic is present, so the next step prefills Anthropic's own model ids.", "Anthropic-only setup detected. These defaults are explicit and official."),
    "openai-compatible": ("OpenAI-compatible endpoint", "An OpenAI-compatible base URL is configured. Enter the model names your server exposes in the next step.", "OpenAI-compatible endpoint detected. Choose the OpenAI-compatible endpoint as the source and enter the model names your server exposes. The model list is whatever your server supports."),
    "direct-multi": ("Direct multi-provider", "Multiple direct providers are present, so the next step keeps your model values editable without forcing one provider family.", "Multiple direct providers are configured. Start here, then split model slots across them if you want."),
    "local": ("Local-first", "No remote key is present yet, so local-only setup remains available below.", "Local-only setup detected. Review the model values and local routing before launch."),
}

_MODEL_SLOTS = _rows(("slot", "stateKey", "settingKey", "inputId", "label", "note", "settingsInputId", "settingsToggleId"), (
    ("main", "mainModel", "OUROBOROS_MODEL", "main-model", "Main Model", "Primary reasoning and long-form work.", "s-model", "s-local-main"),
    ("light", "lightModel", "OUROBOROS_MODEL_LIGHT", "light-model", "Light Model", "Memory consolidation, Light subagents, review verdicts, duplicate checks, names and translation; Safety when it inherits. Empty uses Main.", "s-model-light", "s-local-light"),
    ("safety", "safetyModel", "OUROBOROS_MODEL_SAFETY", "safety-model", "Safety Supervisor", "Empty uses the Light model.", "s-model-safety", ""),
    ("vision", "visionModel", "OUROBOROS_MODEL_VISION", "vision-model", "Vision Model", "Reads images for models that cannot; empty uses Main for them. A separate model gets video, audio and PDF files only when one is chosen here; empty sends them to none.", "s-model-vision", ""),
    ("consciousness", "consciousnessModel", "OUROBOROS_MODEL_CONSCIOUSNESS", "consciousness-model", "Consciousness Model", "High-horizon background consciousness. Empty uses Main.", "s-model-consciousness", "s-local-consciousness"),
    ("fallback", "fallbackModel", "OUROBOROS_MODEL_FALLBACKS", "fallback-model", "Fallback Model", "Fallback and resilience path.", "s-model-fallback", "s-local-fallback"),
))

_RUNTIME_MODES = _rows(("value", "label", "tone", "className", "copy"), (
    ("light", "Light", "Safest", "light", "Works on your projects. Never changes its own code."),
    ("advanced", "Advanced", "Default", "advanced", "May grow its own skills and outer layer."),
    ("pro", "Pro", "Power", "pro", "May change its protected core. Asks for a review before committing new code."),
    ("cyber_pro", "Cyber Pro", "Maximum power", "cyber-pro", "Full say over itself and this computer. Asks for reviews when it judges."),
))

_LOCAL_ROUTING_MODES = _rows(("value", "buttonLabel", "label", "flags"), (
    ("cloud", "Cloud only", "Cloud models only", (False, False, False, False)),
    ("fallback", "Fallback local", "Fallback model local", (False, False, False, True)),
    ("all", "All models local", "All active models local", (True, True, True, True)),
))

_ACTIVE_LOCAL_KEYS = (
    "USE_LOCAL_MAIN", "USE_LOCAL_LIGHT", "USE_LOCAL_CONSCIOUSNESS", "USE_LOCAL_FALLBACK",
)
_SAVED_LOCAL_MIX = "saved"  # any other mixture, made in Settings: setup shows it and keeps it, and never makes one

_BUDGET_NOTE = (
    "Spending limits use known spend only: confirmed and estimated prices count toward the applicable limit; "
    "known $0 local calls are priced at $0 and do not use the limit. Unpriced calls stay without a price "
    "and are not counted as $0: they add nothing to known spend, so unpriced spending alone never triggers a limit. "
    "Open reservations and unresolved charges are not counted as spending. The Total Budget covers all work: once "
    "known spend reaches it, new paid calls are refused, API calls with an unknown price included (a call that "
    "sends an image or other media to a model whose tariff charges media separately among them), while known $0 "
    "calls and subscription or local calls on a route that has charged nothing continue; a route whose receipt "
    "shows a charge is refused from its next call, so a tariff that turns paid overshoots by one call. The Per-task "
    "Cost Cap covers one task's whole tree, subagents included: once that tree's known spend reaches it, every new "
    "model call of the tree is refused, known $0 and unpriced calls included. A resumable task pauses with its work saved; "
    "without a continuation it ends budget-exhausted. Calls already in flight settle normally and can overshoot the "
    "limit. Raising the cap does not resume a paused task; it must be resumed explicitly."
)

_BUDGET_FIELDS = [
    {
        "stateKey": "totalBudget",
        "settingKey": "TOTAL_BUDGET",
        "inputId": "total-budget",
        "title": "Total budget",
        "label": "Total Budget (USD)",
        # Owner 2026-10-03 Q4-A / 2026-10-07: the cap is the limit itself,
        # decided on known spend; no default share of the wallet or margin.
        "note": _BUDGET_NOTE,
        "default": float(SETTINGS_DEFAULTS["TOTAL_BUDGET"]),
        "min": "0.01",
        "step": "any",
    },
    {
        "stateKey": "perTaskCostUsd",
        "settingKey": "OUROBOROS_PER_TASK_COST_USD",
        "inputId": "per-task-budget",
        "title": "Per-task cost cap",
        "label": "Per-task Cost Cap (USD)",
        "note": _BUDGET_NOTE,
        "default": float(SETTINGS_DEFAULTS.get("OUROBOROS_PER_TASK_COST_USD", 50.0)),
        "min": "0.01",
        "step": "any",
    },
]
_BUDGET_FIELDS_BY_KEY = {field["settingKey"]: field for field in _BUDGET_FIELDS}
BUDGET_SETTING_KEYS = tuple(_BUDGET_FIELDS_BY_KEY)

# Agent SUBSCRIPTION intent (install-time presets, D-3/D-4). These two
# are NOT settings keys — they are wizard→server declarations about the
# onboarding run itself, so they are declared here (one setup vocabulary for
# every host) instead of being invented separately by each caller. The server
# never trusts the first one as authority for anything but "look at the daemon";
# what a connected subscription actually IS gets re-read from Claudexor.
SUBSCRIPTIONS_CONNECTED_FIELD = "subscriptionsConnected"
SKIP_SUBSCRIPTION_PRESETS_FIELD = "skipSubscriptionPresets"

# The durable "onboarding finished here" fact, written by every completion —
# including one that connected no subscription and one that skipped the preset.
# Absence of a working provider is a state an OLD install reaches too, so it
# cannot be the latch on its own; this key is what closes the window for good.
ONBOARDING_COMPLETED_KEY = "OUROBOROS_ONBOARDING_COMPLETED_AT"
# Which completion attempt wrote that fact: the id the CLIENT made before sending, so it can
# still ask about its own save when the answer is lost. The same write carries it.
ONBOARDING_ATTEMPT_KEY = "OUROBOROS_ONBOARDING_ATTEMPT_ID"
ATTEMPT_ID_FIELD = "attempt_id"
# The token of the tier source and effective role map setup read; a draft that sends it posts that map only
# as the owner's choice, and Start refuses it once the saved tiers moved (``gateway/onboarding._tiers_refusal``).
TIERS_READ_FIELD = "role_tiers_if_unchanged"
CONNECTIONS_READ_FIELD = "connections_if_unchanged"
# The setup's Consciousness switch (owner decision 2026-11-20): the optional completion field, and the completion fact
# that carries "on" into the first state a mint creates (``state_initialization.first_state``). It counts only while
# that first state is still to come; afterwards the state's flag alone decides and the fact is history.
CONSCIOUSNESS_CHOICE_FIELD = "consciousness"
ONBOARDING_CONSCIOUSNESS_KEY = "OUROBOROS_ONBOARDING_CONSCIOUSNESS"
# What the page Start was pressed on said of itself (``client_surface.normalize_client_surface``: the language and time
# zone among it), as JSON: it reaches the first meeting as a message's own surface reaches a turn.
SURFACE_FIELD = "client_surface"
ONBOARDING_SURFACE_KEY = "OUROBOROS_ONBOARDING_SURFACE"
_ATTEMPT_ID = re.compile(r"[A-Za-z0-9_-]{16,128}")

_SUBSCRIPTION_FIELDS = _rows(("id", "payloadKey", "label", "note"), (
    ("subscriptions-connected", SUBSCRIPTIONS_CONNECTED_FIELD, "Agent subscription connected", "Set by the wizard when at least one agent account was signed in during onboarding. The server re-reads the live account state before applying anything."),
    ("skip-subscription-presets", SKIP_SUBSCRIPTION_PRESETS_FIELD, "Finish without agent defaults", "Completes onboarding without moving reviewers and subagents onto the connected subscriptions. Everything stays editable in Settings afterwards."),
))

def _string(value: Any) -> str:
    return str(value or "").strip()


_truthy = lambda value: value is True or _string(value).lower() in {"1", "true", "yes", "on"}


def parse_budget_setting(
    key: str,
    raw_value: Any,
    *,
    use_default_for_blank: bool = False,
) -> Tuple[float | None, str | None]:
    """Parse one shared budget setting for onboarding and Settings saves."""
    field = _BUDGET_FIELDS_BY_KEY[key]
    name = "Budget" if key == "TOTAL_BUDGET" else "Per-task cost cap"
    if raw_value is None or raw_value == "":
        if use_default_for_blank:
            raw_value = field["default"]
        else:
            return None, f"{name} must be a number."
    if isinstance(raw_value, bool):
        return None, f"{name} must be a number."
    try:
        value = float(raw_value)
    except (TypeError, ValueError, OverflowError):
        return None, f"{name} must be a number."
    if not math.isfinite(value):
        return None, f"{name} must be a number."
    if value <= 0:
        return None, f"{name} must be greater than zero."
    min_value = float(field.get("min") or 0)
    if min_value > 0 and value < min_value:
        return None, f"{name} must be at least {field['min']}."
    return value, None


def parse_monthly_budget(raw_value: Any) -> Any:
    """The sum for each month a save names, or ``unlimited``, which removes the month. A blank is neither: nobody loses
    a limit to an emptied field. Raises ``ValueError`` with the sentence the owner reads."""
    if str(raw_value).strip().lower() in UNLIMITED_ALIASES:
        return UNLIMITED
    if (amount := monthly_sum(raw_value)) is None:
        raise ValueError("The limit for each month is a sum in dollars above zero. To have none, remove the monthly limit.")
    return amount


def parse_consciousness_daily(raw_value: Any) -> Tuple[float | None, str | None]:
    """What Consciousness may spend in 24 hours. Zero is an answer: it does not wake on its own."""
    try:
        value = math.nan if isinstance(raw_value, bool) else float(raw_value)
    except (TypeError, ValueError, OverflowError):
        value = math.nan
    if not math.isfinite(value) or value < 0:
        return None, "The daily limit of Consciousness must be a sum in dollars, zero or more."
    return value, None


def secret_provider_setting_keys() -> frozenset:
    """Provider fields whose stored value must never leave the server verbatim.

    The union of the canonical secret keys and every password-typed provider
    field, so the rule holds for a field added on either side: a new credential
    listed in ``SECRET_SETTING_KEYS`` is covered even if someone renders it as a
    text input, and a new password input is covered before anyone remembers to
    add its key to the canonical set.
    """
    return frozenset(
        field["settingKey"]
        for field in _PROVIDER_FIELDS
        if field["settingKey"] in SECRET_SETTING_KEYS
        or (field.get("inputType") or "password") == "password"
    )


def derive_provider_profile(settings: dict) -> str:
    """The profile the settings propose: what the connections that serve NOW (enabled and credentialed, built-in key
    or named row, the legacy compatible pair included, as ``provider_connections.configured_connections`` reads them)
    say. OpenRouter, then a compatible endpoint, several kinds, the one kind, a local model alone, else OpenRouter's
    shipped defaults. Several keys of one kind are one kind; a profiled compatible row (QwenCloud, Kimi Code) counts
    only when nothing else serves, as in the wizard's ``setupProviderProfile`` and ``exclusive_direct_kind``. A flat key
    the default override switched off does not serve."""
    from ouroboros.compatible_profiles import profile_of
    from ouroboros.provider_connections import BUILTIN_CONNECTION, direct_provider_defaults, find_row
    from ouroboros.provider_models import proposal_connection

    rows = list(connection_rows(settings.get("OUROBOROS_CONNECTIONS")))
    served = [(kind, name) for kind, name in configured_connections(settings) if kind in _PROFILE_SPECS]
    counted = [(kind, name) for kind, name in served
               if not (name and name != BUILTIN_CONNECTION and profile_of(find_row(rows, kind, name)))]
    serving = counted or served
    kinds = list(dict.fromkeys(kind for kind, _name in serving))
    if "openrouter" in kinds:
        return "openrouter"
    if "openai-compatible" in kinds:
        return "openai-compatible"
    if len(kinds) > 1:
        return "direct-multi"
    if kinds == ["openai"]:
        # The surface is the serving key's own (the built-in one, or the only named one); several named keys and no
        # built-in one leave it unguessed (``proposal_connection`` is None), so the chat profile stays.
        if direct_provider_defaults("openai", settings, proposal_connection("openai", settings)) is OPENAI_RESPONSES_DIRECT_DEFAULTS:
            return "openai-responses"
    return kinds[0] if kinds else ("local" if _string(settings.get("LOCAL_MODEL_SOURCE")) else "openrouter")


def _saved_local_flags(settings: Mapping[str, Any]) -> tuple[bool, ...]:
    return tuple(_truthy(settings.get(key)) for key in _ACTIVE_LOCAL_KEYS)


def derive_local_routing_mode(settings: dict) -> str:
    flags = _saved_local_flags(settings)
    known = next((item["value"] for item in _LOCAL_ROUTING_MODES if item["flags"] == flags), "")
    return known or (_SAVED_LOCAL_MIX if _string(settings.get("LOCAL_MODEL_SOURCE")) else "cloud")


def local_routing_flags(mode: str, has_local: bool, settings: Mapping[str, Any]) -> tuple[bool, ...]:
    if not has_local:
        return (False, False, False, False)
    if mode == _SAVED_LOCAL_MIX:
        return _saved_local_flags(settings)
    for item in _LOCAL_ROUTING_MODES:
        if item["value"] == mode:
            return tuple(bool(flag) for flag in item["flags"])  # type: ignore[return-value]
    return (False, False, False, False)


_LOCAL_MODEL_KEYS = ("LOCAL_MODEL_SOURCE", "LOCAL_MODEL_FILENAME", "LOCAL_MODEL_CHAT_FORMAT")


def draft_routing_mode(data: Mapping[str, Any]) -> str:
    """Which roles a setup draft runs on the local model. One that names neither a routing, nor a local model, nor a Main
    keeps them where they run; a Main sent without a routing runs on the network, as it always did."""
    return _string(data.get("LOCAL_ROUTING_MODE")) or (
        "cloud" if data.get("OUROBOROS_MODEL") or "LOCAL_MODEL_SOURCE" in data else _SAVED_LOCAL_MIX)


def draft_local_model(data: Mapping[str, Any], current_settings: Mapping[str, Any]) -> Tuple[Dict[str, str], tuple[bool, ...]]:
    """``(source, file name and chat format, the roles on it)`` of a setup draft. A draft that does not name the source
    keeps the saved model; an empty source takes it away."""
    held = data if "LOCAL_MODEL_SOURCE" in data else {**current_settings, **data}
    local = {key: _string(held.get(key)) for key in _LOCAL_MODEL_KEYS}
    if not local["LOCAL_MODEL_SOURCE"]:
        local = dict.fromkeys(_LOCAL_MODEL_KEYS, "")
    return local, local_routing_flags(draft_routing_mode(data), bool(local["LOCAL_MODEL_SOURCE"]), current_settings)


def model_defaults_for_profile(profile: str) -> dict:
    return dict(_MODEL_DEFAULTS.get(profile) or _MODEL_DEFAULTS["openrouter"])


def _budget_note() -> str:
    """How the limits in force count: the month's stands in the total's place while one rules."""
    if not budget_month():
        return _BUDGET_NOTE
    return _BUDGET_NOTE.replace("The Total Budget covers all work: once known spend reaches it,",
                                "The limit for each month covers all work: once the known spend of the month reaches it,") + (
        " A task the monthly limit stopped goes on by itself when the month starts over or you raise that limit above what is spent.")


def build_setup_contract(host_mode: str = "desktop") -> dict:
    """The choices Settings and the wizard offer: under a deployment policy only the Access levels it allows,
    and a Supervisor slot its checker fixes is ``managed`` (shown, never edited or written)."""
    from ouroboros.deployment_policy import CHECKER_KEY, checker, choice_refusal, current
    from ouroboros.kimi_code import effort_contract

    managed_checker = checker() is not None
    return {
        "scopedModelCatalogs": True,
        "nativeSessionAccountScope": "work" if getattr(current(), "execution", None) is not None else "owned",
        "version": 1,
        "hostMode": "web" if host_mode == "web" else "desktop",
        "steps": [dict(item) for item in _STEPS],
        "providerFields": [dict(item) for item in _PROVIDER_FIELDS],
        # A Kimi key is a named compatible row, so its effort rules ride the compatible profile (``kimi_code``).
        "providerProfiles": {key: {"label": spec[0], "providerCopy": spec[1], "modelCopy": spec[2],
                                   **({"kimiEffort": effort_contract()} if key == "openai-compatible" else {})}
                             for key, spec in _PROFILE_SPECS.items()},
        "modelSlots": [{**item, "managed": managed_checker and item["settingKey"] == CHECKER_KEY} for item in _MODEL_SLOTS],
        "runtimeModes": [dict(item) for item in _RUNTIME_MODES
                         if not choice_refusal("OUROBOROS_RUNTIME_MODE", item["value"])],
        "localRoutingModes": [dict(item) for item in _LOCAL_ROUTING_MODES],
        "budgetFields": [{**item, "note": _budget_note()} for item in _BUDGET_FIELDS],
        "subscriptionFields": [dict(item) for item in _SUBSCRIPTION_FIELDS],
    }


def parse_subscription_intent(data: dict) -> Tuple[bool, bool]:
    """``(subscriptions_connected, skip_presets)`` from a wizard payload.

    Both default to False, and both are DECLARATIONS, not decisions: the first
    only tells the server to go look at the live Claudexor account state, and
    the second is the owner's explicit "finish without agent defaults" escape
    hatch. Neither can make the server apply a preset an install is not
    eligible for."""
    return (
        _truthy(data.get(SUBSCRIPTIONS_CONNECTED_FIELD)),
        _truthy(data.get(SKIP_SUBSCRIPTION_PRESETS_FIELD)),
    )


def parse_completion_attempt(data: Any) -> Tuple[str, str]:
    """``(attempt_id, error)`` from a completion payload: ``("", "")`` when the client
    sent none (older clients complete as before), an error for a malformed one."""
    raw = data.get(ATTEMPT_ID_FIELD) if isinstance(data, dict) else None
    if raw in (None, ""):
        return "", ""
    if isinstance(raw, str) and _ATTEMPT_ID.fullmatch(raw):
        return raw, ""
    return "", "attempt_id must be 16-128 letters, digits, '-' or '_'."


def completion_facts(data: dict, attempt_id: str, *, first_state_pending: bool) -> dict:
    """The onboarding completion facts one completion writes in its single settings write: when, which client attempt,
    the setup's Consciousness switch and the page Start was pressed on. The last two count only when
    ``first_state_pending`` (decided before this write): then the switch is the first state's pending choice, ``true``
    writing "on" and ``false`` clearing an earlier attempt's "on". Where a state exists neither changes anything, so
    setup never lifts an owner or Panic stop."""
    from ouroboros.client_surface import normalize_client_surface
    from ouroboros.utils import utc_now_iso

    choice, surface = data.get(CONSCIOUSNESS_CHOICE_FIELD), normalize_client_surface(data.get(SURFACE_FIELD))
    return {ONBOARDING_COMPLETED_KEY: utc_now_iso(), ONBOARDING_ATTEMPT_KEY: attempt_id,
            **({ONBOARDING_SURFACE_KEY: json.dumps(surface, ensure_ascii=False) if surface else ""} if first_state_pending else {}),
            **({ONBOARDING_CONSCIOUSNESS_KEY: "on" if choice else ""}
               if first_state_pending and isinstance(choice, bool) else {})}


def setup_tier_read_token(settings: Mapping[str, Any], document: Mapping[str, Any],
                          *, retained: Optional[dict] = None) -> str:
    """Bind setup's tier source and effective map from the same read, without binding unrelated settings."""
    return sha256(json.dumps(tier_edit_facts(document, settings, retained=retained), sort_keys=True,
                             ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]


def draft_access(data: dict, current_settings: dict, *, posted_out: list | None = None) -> Tuple[Any, Dict[str, str], set, str | None]:
    """A setup draft's access as it would be saved: its connection rows and its provider fields, every kept
    secret restored from ``current_settings`` (an untouched field posts back its marker; a row keeps its secret by
    kind and name). ``(connections, keys, typed, error)``: what the validator below prepares and what the draft's
    own catalog read asks the providers with (``gateway/onboarding.api_onboarding_model_catalog``); ``typed`` is
    the secrets this draft carries as text its author typed, never a restored one."""
    secret_keys = secret_provider_setting_keys()
    keys: Dict[str, str] = {}
    typed: set = set()
    connections = current_settings.get("OUROBOROS_CONNECTIONS", [])
    if "OUROBOROS_CONNECTIONS" in data:
        connections, error = normalize_connections(data["OUROBOROS_CONNECTIONS"])
        if error:
            return [], {}, typed, error
        posted = [] if posted_out is None else posted_out
        try:
            connections = rehydrate_connections(connections, current_settings.get(CONNECTIONS_KEY), posted_out=posted)
        except ValueError as exc:
            return [], {}, typed, str(exc)
        typed |= typed_connection_secrets(posted)
    for field in _PROVIDER_FIELDS:
        setting_key = field["settingKey"]
        if setting_key not in data and setting_key not in secret_keys:
            keys[setting_key] = _string(current_settings.get(setting_key))
            continue
        raw_value = data.get(setting_key, CONFIGURED_SECRET_PLACEHOLDER)  # an omitted secret is kept too
        if raw_value is not None and not isinstance(raw_value, str):
            # A JSON object/array/number here is a malformed API post, never a
            # credential: str()-ing it would persist unusable garbage as a
            # "successful" setup. Honest rejection over silent stringification.
            return [], {}, typed, f"{field['label']} must be a text value."
        value = _string(raw_value)
        # An untouched credential field posts back the marker it was prefilled
        # with. It means "keep the stored secret" and NEVER "store this string":
        # resolving it to the stored value here — before the has-remote gate
        # and the prepared merge — is what keeps the marker out
        # of settings.json on every host, since every save path (the atomic
        # completion endpoint, the desktop bridge) shares this validator. With
        # nothing stored the marker resolves to empty, so it cannot become a key.
        if setting_key in secret_keys and looks_masked_settings_secret(
                setting_key, raw_value, current=current_settings.get(setting_key)):
            value = str(current_settings.get(setting_key) or "")
        elif setting_key in secret_keys and value:
            typed.add(value)
        keys[setting_key] = value
    if ("OPENAI_COMPATIBLE_API_KEY" not in data
            and keys["OPENAI_COMPATIBLE_BASE_URL"] != _string(current_settings.get("OPENAI_COMPATIBLE_BASE_URL"))):
        keys["OPENAI_COMPATIBLE_API_KEY"] = ""  # a saved key never goes to another address than the one it was saved for
    return connections, keys, typed, None


def validate_setup_payload(data: dict, current_settings: dict) -> Tuple[dict, str | None]:
    """The validated wizard draft as an effective view, not a document to persist."""
    choices, error = validate_setup_choices(data, current_settings)
    return ({**current_settings, **choices}, None) if error is None else ({}, error)


def validate_setup_choices(data: dict, current_settings: dict, *, posted_out: list | None = None) -> Tuple[dict, str | None]:
    """The fields the wizard authors (the flat provider fields it names, every role), apart from the read it builds on.
    A field the draft leaves out is kept as saved: a role stays out of the answer, a limit keeps its saved sum, zero too.

    Requires a remote key or URL, a local model source, or an agent subscription (a pending connection or
    a selected Claudexor model); a local-only setup must route at least one active
    lane locally. Main is required unless a subscription is pending; Light, Vision,
    Consciousness and Fallback are not validated, so empty keeps its inheritance
    semantics. Enforcement and runtime mode are closed enums, budgets finite and
    positive, the MiniMax region is closed, and a Hugging Face local source needs a
    filename. A key is taken as it is: whether it is right only its provider can say,
    and the wizard asks before Continue (``web/modules/onboarding_key_check.js``)."""
    subscriptions_connected, skip_presets = parse_subscription_intent(data)
    pending_subscription = subscriptions_connected and not skip_presets
    if not isinstance(data.get(CONSCIOUSNESS_CHOICE_FIELD, False), bool):
        return {}, "consciousness must be true or false."
    selected_subscription = provider_for_model(_string(data.get("OUROBOROS_MODEL")), use_local=False) == "claudexor"
    if selected_subscription:
        try:
            parse_claudexor_model(_string(data.get("OUROBOROS_MODEL")))
        except ValueError as exc:
            return {}, str(exc)
    connections, keys, _typed, error = draft_access(data, current_settings, posted_out=posted_out)
    if error:
        return {}, error
    local, local_roles = draft_local_model(data, current_settings)
    local_source, local_filename = local["LOCAL_MODEL_SOURCE"], local["LOCAL_MODEL_FILENAME"]
    raw_runtime_mode = _string(data.get("OUROBOROS_RUNTIME_MODE"))
    runtime_mode = raw_runtime_mode.lower() if raw_runtime_mode else _string(current_settings.get("OUROBOROS_RUNTIME_MODE")) or str(SETTINGS_DEFAULTS["OUROBOROS_RUNTIME_MODE"])

    has_remote = any(
        _string(value)
        for setting_key, value in keys.items()
        if setting_key not in {"OPENAI_COMPATIBLE_API_KEY", _COMPATIBLE_CONSENT, "MINIMAX_REGION", "ZAI_PLAN",
                               "OPENAI_API_SURFACE", "GIGACHAT_USER", "GIGACHAT_PASSWORD"}
    )
    has_remote = has_remote or bool(configured_connections({**keys, "OUROBOROS_CONNECTIONS": connections}))
    has_local = bool(local_source)
    if not has_remote and not has_local and not (pending_subscription or selected_subscription):
        return {}, "Connect ChatGPT, an API provider, or a local model before continuing."
    minimax_region = keys.get("MINIMAX_REGION", "").lower()
    if minimax_region and minimax_region not in MINIMAX_REGION_ENDPOINTS:
        return {}, "MiniMax Region must be global_en or cn_zh."
    keys["MINIMAX_REGION"] = minimax_region
    if not keys.get("OPENAI_API_SURFACE"):  # no choice sent (or an older client) never clears a saved one
        keys["OPENAI_API_SURFACE"] = _string(current_settings.get("OPENAI_API_SURFACE"))
    if surface_error := choice_error("openai", "api_surface", keys.get("OPENAI_API_SURFACE")):
        return {}, f"OpenAI API {surface_error}."
    keys["OPENAI_API_SURFACE"] = keys.get("OPENAI_API_SURFACE", "").lower()
    from ouroboros.local_model_launch import names_a_local_file  # a path on this computer, as Start reads it

    if has_local and "/" in local_source and not names_a_local_file(local_source) and not local_filename:
        return {}, "Local HuggingFace sources need a GGUF filename."
    if runtime_mode not in VALID_RUNTIME_MODES:
        return {}, f"Choose a runtime mode from {sorted(VALID_RUNTIME_MODES)}."

    models = {slot["settingKey"]: _string(data[slot["settingKey"]]) for slot in _MODEL_SLOTS if slot["settingKey"] in data}
    # Role-model (v6.39): only Main is required. Light/Consciousness fall back to
    # Main when empty, and Fallbacks carries a resilience default (empty = no cross-model
    # fallback) — so the owner is not forced to fill every slot. Mirrors the relaxed
    # onboarding-wizard validateModelsStep.
    if not models.get("OUROBOROS_MODEL", _string(current_settings.get("OUROBOROS_MODEL"))) and not pending_subscription:
        return {}, "Confirm the Main model before starting Ouroboros."
    from ouroboros.remote_placement import save_route_error  # where a route may name another computer, as in Settings

    use_local = dict(zip(_ACTIVE_LOCAL_KEYS, local_roles))
    judged = {**models, **use_local}
    if data.get("OUROBOROS_SUBAGENTS"):
        judged["OUROBOROS_SUBAGENTS"] = data["OUROBOROS_SUBAGENTS"]
    if route_error := save_route_error(judged, current_settings):
        return {}, route_error

    limits: dict[str, Any] = {}
    for key, field in _BUDGET_FIELDS_BY_KEY.items():
        if key in data:
            limits[key], error = parse_budget_setting(key, data[key], use_default_for_blank=True)
            if error:
                return {}, error
        else:  # zero, "no limit", is as saved as any sum
            limits[key] = field["default"] if current_settings.get(key) in (None, "") else current_settings[key]
    if MONTHLY_BUDGET_KEY in data:
        try:
            limits[MONTHLY_BUDGET_KEY] = parse_monthly_budget(data[MONTHLY_BUDGET_KEY])
        except ValueError as exc:
            return {}, str(exc)
    if CONSCIOUSNESS_DAILY_KEY in data:
        limits[CONSCIOUSNESS_DAILY_KEY], error = parse_consciousness_daily(data[CONSCIOUSNESS_DAILY_KEY])
        if error:
            return {}, error

    def _in_force(key: str) -> Any:  # an omitted number keeps the saved one; only an install without one: the default
        saved = current_settings.get(key)  # (owner, 29.11.2026, «Только новое умолчание»; Astra r6 A1)
        return saved if saved not in (None, "") else SETTINGS_DEFAULTS[key]

    try:
        local_context_length = int(data.get("LOCAL_MODEL_CONTEXT_LENGTH") or _in_force("LOCAL_MODEL_CONTEXT_LENGTH"))
        raw_gpu_layers = data.get("LOCAL_MODEL_N_GPU_LAYERS")  # a blank field keeps the saved number, a typo an error
        local_gpu_layers = int(raw_gpu_layers if raw_gpu_layers not in (None, "")
                               else _in_force("LOCAL_MODEL_N_GPU_LAYERS"))
    except (TypeError, ValueError):
        return {}, "Local model context length and GPU layers must be integers."

    if has_local and not has_remote and not selected_subscription and not any(use_local.values()):
        return {}, "Local-only setups must route at least one model to the local runtime."

    prepared = {key: value for key, value in keys.items() if key in data or not value and _string(current_settings.get(key))}
    if "OUROBOROS_CONNECTIONS" in data:
        prepared["OUROBOROS_CONNECTIONS"] = connections
    if not isinstance(data.get(TIERS_READ_FIELD, ""), str):
        return {}, "Reload setup: its processing tiers were read without a token."
    for key in (MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, MODEL_PROCESSING_PREFERENCES_KEY):
        if key in data:
            try:
                prepared[key] = normalize_model_role_options(key, data[key])[1]
            except ValueError as exc:
                return {}, str(exc)
    prepared.update(models)
    effective = {**current_settings, **prepared}
    if _COMPATIBLE_CONSENT in data:
        canonical_builtin_consent(effective, data)  # a consent the body names is saved as the id of its endpoint
        prepared[_COMPATIBLE_CONSENT] = effective[_COMPATIBLE_CONSENT]
    if _string(current_settings.get("OPENAI_COMPATIBLE_BASE_URL")) and not _string(effective.get("OPENAI_COMPATIBLE_BASE_URL")):
        prepared["OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE"] = ""  # goes with the address it was chosen for, as Settings' Remove
    from ouroboros.provider_connections import seed_new_api_surfaces

    if "OPENAI_API_SURFACE" in seed_new_api_surfaces(effective, current_settings):  # a key new to this install starts on Responses
        prepared["OPENAI_API_SURFACE"] = effective["OPENAI_API_SURFACE"]
    if "OUROBOROS_CONNECTIONS" in prepared:
        prepared["OUROBOROS_CONNECTIONS"] = effective["OUROBOROS_CONNECTIONS"]
    prepared.update(limits)
    prepared.update({
        "OUROBOROS_RUNTIME_MODE": runtime_mode,
        "OUROBOROS_SKILLS_REPO_PATH": _string(data.get("OUROBOROS_SKILLS_REPO_PATH", current_settings.get("OUROBOROS_SKILLS_REPO_PATH"))),
        **local,
        **use_local,
    })
    if has_local:  # without a local model its saved window and GPU layers stay as they are (owner, 29.11.2026)
        prepared.update(LOCAL_MODEL_CONTEXT_LENGTH=local_context_length, LOCAL_MODEL_N_GPU_LAYERS=local_gpu_layers)
    return prepared, None
