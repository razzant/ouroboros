"""Ouroboros — the closed scales a settings value is clamped to.

Reasoning effort, prompt-cache tier, runtime mode, safety-supervisor coverage and the
optional positive bounds (a positive integer or "unlimited") are ordered or enumerated
vocabularies. Each one is defined once here, with the
clamp that turns any caller-supplied or environment-supplied text into a member
of it, so an unknown value can never reach a consumer.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Mapping, Optional

from ouroboros.settings_defaults import SETTINGS_DEFAULTS
from ouroboros.settings_integrity import runtime_setting

# v6.57.0 — EFFORT_SCALE: ORDERED reasoning-effort SSOT (low→high), the single place a tier is
# defined (settings, llm.py builder, switch_model enum, subagent lanes). `ultra` = the codex
# vendor tier above `max`; above-ceiling tiers adapt per route (API wire recovery / delegated).
EFFORT_SCALE: tuple[str, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")

# The primary effort and independently ordered helper bounds (``effort_range``).
EFFORT_RANGE_KEYS: tuple[str, ...] = ("OUROBOROS_EFFORT_MIN", "OUROBOROS_EFFORT_TASK", "OUROBOROS_EFFORT_MAX")
EFFORT_FORMAT_KEY = "_effort_range_format"  # disk format, never an environment setting or owner knob
# The tiers the owner's range control offers; `minimal` stays a runtime tier a stored value may name.
OWNER_EFFORT_TIERS: tuple[str, ...] = tuple(tier for tier in EFFORT_SCALE if tier != "minimal")
# Who decided one actor's effort (``choose_effort``); task records and chat frames carry it verbatim.
EFFORT_SOURCES: tuple[str, ...] = ("auto", "pin", "model_name", "cyber")
# The lane-era global review effort, kept ONLY as the frozen legacy skill-review fingerprint
# literal: an empty reviewer row reviews at the range's top, never here.
REVIEW_POOL_DEFAULT_EFFORT = "high"


def effort_rank(value: str) -> int:
    """Index of an effort in EFFORT_SCALE (−1 if unknown). Strength-ordering SSOT."""
    v = str(value or "").strip().lower()
    return EFFORT_SCALE.index(v) if v in EFFORT_SCALE else -1


def clamp_effort_to(value: str, ceiling: str) -> str:
    """Clamp ``value`` down to ``ceiling`` on EFFORT_SCALE; unknown inputs pass through."""
    vi, ci = effort_rank(value), effort_rank(ceiling)
    return ceiling if (vi >= 0 and ci >= 0 and vi > ci) else str(value or "").strip().lower()


def effort_one_step_down(value: str) -> str:
    """Next-lower effort on EFFORT_SCALE (reject-and-retry walk); floors at `none`."""
    idx = effort_rank(value)
    return EFFORT_SCALE[idx - 1] if idx > 0 else ("none" if idx == 0 else "medium")


def requested_effort(value: Any) -> str:
    """A caller's explicit starting effort for a new root task, as its EFFORT_SCALE tier.

    The field is optional and its caller decides whether it was supplied; a value that
    WAS supplied must name a tier — blank, unknown or non-string raises ``ValueError``
    before the caller's first effect, never a silent default. It is a request: the
    route may adapt it, and what was applied is recorded apart from it.
    """
    tier = value.strip().lower() if isinstance(value, str) else ""
    if tier not in EFFORT_SCALE:
        raise ValueError(f"reasoning_effort must be one of {', '.join(EFFORT_SCALE)}; got {value!r}")
    return tier


def _tier(value: Any) -> str:
    """``value`` as an EFFORT_SCALE tier, '' for blank or unknown."""
    text = str(value or "").strip().lower()
    return text if text in EFFORT_SCALE else ""


def normalize_legacy_effort_settings(settings: Mapping[str, Any], *, legacy_order: bool = False) -> dict[str, Any]:
    """Materialize the old effective bounds BEFORE defaults erase their absence.

    Legacy partial choices widened their bounds around Main. A marked document
    keeps independent bounds even when a partial save leaves one inherited.
    """
    result = dict(settings)
    if settings.get(EFFORT_FORMAT_KEY) == 1:
        # The room projection carries the values without the disk marker.
        for key in EFFORT_RANGE_KEYS:
            if key in result:
                result[key] = _tier(result[key]) or SETTINGS_DEFAULTS[key]
        return result
    if legacy_order or (any(key in settings for key in EFFORT_RANGE_KEYS) and not all(
            _tier(settings.get(key)) for key in (EFFORT_RANGE_KEYS[0], EFFORT_RANGE_KEYS[2]))):
        low, primary, high = (_tier(settings.get(key)) or str(SETTINGS_DEFAULTS[key]) for key in EFFORT_RANGE_KEYS)
        result.update(zip(EFFORT_RANGE_KEYS, (min(low, primary, key=effort_rank), primary,
                                             max(high, primary, key=effort_rank))))
    return result


def normalize_effort_document(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Keep pre-independent effective bounds, even after old writers filled defaults.

    Call after selecting authored sources, before defaults hide absence. The returned
    format marker survives ordinary saves; canonical actor/project triples need none.
    """
    return {**normalize_legacy_effort_settings(settings, legacy_order=settings.get(EFFORT_FORMAT_KEY) != 1),
            EFFORT_FORMAT_KEY: 1}


def effort_range(settings: Optional[Mapping[str, Any]] = None) -> dict[str, str]:
    """Snapshot-aware primary level and helper bounds; only the bounds are ordered.

    Missing legacy bounds retain their former effective values. Unknown tiers
    take their defaults. Reversed helper bounds sort without moving the primary.
    """
    raw = settings if settings is not None else {key: runtime_setting(key) for key in EFFORT_RANGE_KEYS
                                                if runtime_setting(key) is not None}
    values = normalize_legacy_effort_settings(raw)
    low, primary, high = (_tier(values.get(key)) or str(SETTINGS_DEFAULTS[key]) for key in EFFORT_RANGE_KEYS)
    return {"min": min(low, high, key=effort_rank), "recommended": primary, "max": max(low, high, key=effort_rank)}


def clamp_effort_into(value: str, rng: Mapping[str, str]) -> str:
    """``value`` at the nearest bound of ``rng`` when it lies outside; unknown passes through."""
    rank = effort_rank(value)
    if rank < 0:
        return str(value or "").strip().lower()
    if rank < effort_rank(rng["min"]):
        return rng["min"]
    if rank > effort_rank(rng["max"]):
        return rng["max"]
    return EFFORT_SCALE[rank]


def choose_effort(
    requested: Any = "", *, pin: Any = "", model_named: Any = "",
    default_top: bool = False, binds: Optional[bool] = None,
    rng: Optional[Mapping[str, str]] = None, primary: Any = "",
) -> tuple[str, str]:
    """Ranked effort decision: ``(level, source)``, ``source`` in EFFORT_SOURCES.

    Persistent session reasoning has no rank; its dispatch decision belongs to ``persistent_reasoning``.

    A level encoded in the model name wins in every mode. An owner pin — a row's ``effort``,
    an explicit root effort — wins over ``requested`` while the range binds; in Cyber Pro an
    explicit request beats the pin and silence still sits on it. Otherwise the request is
    clamped into the range while it binds (``auto``) and applied as asked in Cyber Pro
    (``cyber``); with no request the helper starts nearest the primary within its bounds —
    ``primary``, the level its delegating work runs at, when that is a known tier, else the
    range's — or at ``max`` for ``default_top`` roles (reviewers, evolution, consciousness). Blank or
    unknown tiers read as absent; callers refuse an unknown request on their own surface.
    ``binds`` defaults to the runtime mode (``runtime_mode_policy.effort_range_binds``);
    ``rng`` to the task's snapshot read.
    """
    requested, pin, model_named = _tier(requested), _tier(pin), _tier(model_named)
    if model_named:
        return model_named, "model_name"
    if binds is None:
        from ouroboros.runtime_mode_policy import effort_range_binds

        binds = effort_range_binds()
    binding = bool(binds)
    if pin and (binding or not requested):
        return pin, "pin"
    rng = dict(rng) if rng is not None else effort_range()
    if requested:
        return (clamp_effort_into(requested, rng), "auto") if binding else (requested, "cyber")
    return (rng["max"] if default_top else clamp_effort_into(_tier(primary) or rng["recommended"], rng)), "auto"


def effort_fact(requested: Any, level: str, source: str) -> dict[str, str]:
    """One actor's recorded effort decision ``{requested, applied, source}``."""
    return {"requested": _tier(requested), "applied": str(level or ""), "source": str(source or "")}


def effort_fact_says(fact: Mapping[str, Any]) -> bool:
    """Whether a decision is worth a line: a request that was moved into the range or set
    aside by a pin or a model name. A request that simply applied, a pin or a name deciding
    with nothing asked, and the plain default are noise (the fact's fields still ride)."""
    requested = _tier(fact.get("requested"))
    return bool(requested) and requested != str(fact.get("applied") or "")


def effort_fact_phrase(fact: Mapping[str, Any], rng: Optional[Mapping[str, str]] = None) -> str:
    """The one clause for a decision worth saying (``effort_fact_says``); '' otherwise."""
    if not effort_fact_says(fact):
        return ""
    requested = _tier(fact.get("requested"))
    applied, source = str(fact.get("applied") or ""), str(fact.get("source") or "")
    if source == "model_name":
        return f"effort {applied}: the level in the model name; requested {requested} not applied"
    if source == "pin":
        return f"effort {applied}: pinned by my human; requested {requested} not applied"
    bounds = dict(rng) if rng is not None else effort_range()
    return f"effort {applied}: your request {requested} moved into my human's range {bounds['min']}..{bounds['max']}"


def resolve_effort(task_type: str, *, settings: Optional[Mapping[str, Any]] = None) -> str:
    """The effort a role starts on with no pin, request or model-named level: the range's
    recommended level for ordinary work (a chat turn, a root task, a Light synthesis), its
    top for an evolution task and a consciousness wake (``effort_range``)."""
    rng = effort_range(settings)
    return rng["max"] if (task_type or "").strip().lower() in ("evolution", "consciousness") else rng["recommended"]


# Prompt-cache TTL scale (owner decision 2026-08-08): 'default' = bare markers (provider default tier), '5m'/'1h' =
# the two documented Anthropic ephemeral tiers. Deliberately NO 'auto' (dead until an adaptive design exists) and NO '24h' (Anthropic would clamp it — a value that mostly lies).
PROMPT_CACHE_TTL_SCALE: tuple[str, ...] = ("default", "5m", "1h")


def resolve_prompt_cache_ttl(stored: Any = None) -> str:
    """The owner-configured global prompt-cache TTL ('default' | '5m' | '1h'); ``stored`` is a settings document's
    own value, read by the same rule where a document and not the runtime is asked (the model catalog).

    Validated like ``resolve_effort``: an unknown value falls back to the shipped default.
    Consumed ONLY by the finalizer (``llm.LLMClient._normalize_payload_cache_ttl``), by
    ``review_helpers.cached_prompt_blocks`` (its marker gets stamped to the same value anyway),
    by ``effort_evidence.session_prompt_cache_ttl_request`` for native session starts, by
    ``claudexor_model_source.cache_choices`` for model requests to Claude Code (no marker carries it there),
    and by ``usage_accounting._reservation_cost`` as the payload-free admission fallback
    (payload-carrying sites use the finalizer's applied TTL) — never by per-builder marking
    sites (docs/DEVELOPMENT.md cache-friendliness invariant)."""
    default = str(SETTINGS_DEFAULTS["OUROBOROS_PROMPT_CACHE_TTL"])
    raw = str((runtime_setting("OUROBOROS_PROMPT_CACHE_TTL", default) if stored is None else stored) or "").strip().lower()
    return raw if raw in PROMPT_CACHE_TTL_SCALE else default


# ``cyber_pro`` is the owner-selected high-power access level; it remains an ordinary member of the
# same closed scale so every consumer shares one vocabulary and rank.
VALID_RUNTIME_MODES = ("light", "advanced", "pro", "cyber_pro")

# Lower rank = stricter scope. ``save_settings`` refuses agent self-elevation.
_RUNTIME_MODE_RANK = {"light": 0, "advanced": 1, "pro": 2, "cyber_pro": 3}


def normalize_runtime_mode(value: Any) -> str:
    """Clamp caller-supplied runtime mode to the canonical closed enum."""
    default_val = str(SETTINGS_DEFAULTS["OUROBOROS_RUNTIME_MODE"])
    text = str(value or "").strip().lower()
    return text if text in VALID_RUNTIME_MODES else default_val


def mode_word(value: Any) -> str:
    """The word a closed choice was given; a stored "no" (``false``, ``no``, ``0``) says ``off``, a blank says nothing."""
    text = "" if value is None else str(value).strip().lower()
    return "off" if text in {"false", "no", "0"} else text


VALID_SUBAGENTS_MODES = ("off", "auto", "swarm")
VALID_TASK_REVIEW_MODES = ("off", "auto", "required")


def normalize_subagents_mode(value: Any) -> str:
    text = mode_word(value)
    return text if text in VALID_SUBAGENTS_MODES else str(SETTINGS_DEFAULTS["OUROBOROS_SUBAGENTS_MODE"])


def normalize_task_review_mode(value: Any) -> str:
    """A blank stays one: nobody chose it, so what the launch says still counts."""
    text = mode_word(value)
    return text if not text or text in VALID_TASK_REVIEW_MODES else str(SETTINGS_DEFAULTS["OUROBOROS_TASK_REVIEW_MODE"])


VALID_SAFETY_MODES = ("full", "light", "off")


def normalize_safety_mode(value: Any) -> str:
    """A coverage level as written (full / light / off); any other text, blank included, reads ``full``: a typo
    never lowers coverage. The value of an ABSENT key is the reader's to supply (``defaults_for_settings_document``)."""
    text = str(value or "").strip().lower()
    return text if text in VALID_SAFETY_MODES else "full"


_SAFETY_MODE_RANK = {"full": 2, "light": 1, "off": 0}


# Effect vocabulary shared by the owner gateway and task-local runtime readers.
IMMEDIATE_SETTINGS = frozenset({
    "TOTAL_BUDGET",
    "OUROBOROS_MONTHLY_BUDGET_USD",
    "OUROBOROS_SUBAGENTS_MODE",  # live room rounds/admissions; never a task snapshot authority
    # The interface language is read live by the gateway (every /api/ui/i18n read) and by
    # the Telegram skill; a running task's runtime block keeps the tag it started with.
    "OUROBOROS_UI_LANGUAGE",
    # The OUTER per-call tool cap reads settings.json BEFORE env on every tool
    # call in every process (loop_tool_execution.py), so a saved change bites
    # the currently running task's next tool call. The inner shell subprocess
    # timeout still prefers the worker env (next task) — disclosed residual.
    "OUROBOROS_TOOL_TIMEOUT_SEC",
    # model_concurrency._cap() reads the settings document at every physical call in every
    # process, so a saved cap reaches running work at its next call, not at the next task.
    "OUROBOROS_MODEL_MAX_CONCURRENCY",
    # The owner's cap on acting tasks and his number of one root's acting subagents: the supervisor reads them on
    # every assignment pass and subagent admission.
    "OUROBOROS_MAX_WORKERS",
    "OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT",
    "GITHUB_TOKEN",
    "GITHUB_REPO",
    "OUROBOROS_UPDATE_CHANNEL",
    # The save handler hot-reconfigures MCP itself before responding
    # (_apply_settings_save_side_effects), and worker processes re-check the
    # settings mtime on their next tool-schema read; a reconfigure failure is
    # surfaced as a save warning instead of silently keeping the claim.
    "MCP_ENABLED",
    "MCP_SERVERS",
    "MCP_TOOL_TIMEOUT_SEC",
})

RESTART_REQUIRED_SETTINGS = frozenset({
    "OUROBOROS_SERVER_HOST",
    # The host-service port is bound once at server startup.
    "OUROBOROS_HOST_SERVICE_PORT",
    # The main interface is selected once per server generation (server_web.ServedUI.apply).
    "OUROBOROS_UI_DIR",
    # Workers adopt the server's extension generation before task-start settings
    # refresh; a changed repository path still requires a restart of the pool.
    "OUROBOROS_SKILLS_REPO_PATH",
    "LOCAL_MODEL_SOURCE",
    "LOCAL_MODEL_FILENAME",
    "LOCAL_MODEL_PORT",
    "LOCAL_MODEL_N_GPU_LAYERS",
    "LOCAL_MODEL_CONTEXT_LENGTH",
    "LOCAL_MODEL_CHAT_FORMAT",
    # The consciousness keys (autonomy, allowance, concurrency, wake-up bounds) are
    # deliberately NOT here: the alarm clock reads them at each decision
    # (consciousness.tick / set_next_wakeup), so a save applies without a restart.
})


# Presentation only: these getters run in the clock, outside an actor snapshot. A launched
# wake keeps its admission facts; bounds apply when scheduling again, a shorter longest wait to a pending sleep too.
CONSCIOUSNESS_CLOCK_SETTINGS = frozenset({
    "OUROBOROS_CONSCIOUSNESS_AUTONOMY", "OUROBOROS_CONSCIOUSNESS_DAILY_USD",
    "OUROBOROS_CONSCIOUSNESS_MAX_TASKS", "OUROBOROS_BG_WAKEUP_MIN", "OUROBOROS_BG_WAKEUP_MAX",
})


def setting_effect(key: str) -> str:
    """When an owner choice is consumed; never changes the actor's snapshot policy."""
    from ouroboros.model_slots import MODEL_CONTEXT_WINDOWS_KEY
    from ouroboros.route_choice import ROUTE_SETTING_KEYS

    if key in RESTART_REQUIRED_SETTINGS:
        return "local_model" if key.startswith("LOCAL_MODEL_") else "restart"
    if key == "OUROBOROS_RUNTIME_MODE":
        return "restart"
    if key in CONSCIOUSNESS_CLOCK_SETTINGS:
        return "next_wake"
    if key in IMMEDIATE_SETTINGS or key in {
        "OUROBOROS_NETWORK_PASSWORD",  # server_auth.NetworkAuthGate: every request
        "OUROBOROS_FINALIZATION_GRACE_SEC",  # queue.refresh_timeouts_from_settings -> queue_timeouts
        # supervisor/queue_timeouts._enforce_task_timeouts_locked reads get_task_abs_ceiling_sec() on every
        # pass, outside any actor snapshot: a saved lower ceiling ends the work that is already running (#6659).
        "OUROBOROS_TASK_ABS_CEILING_SEC",
        "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS",  # config._settings_flag_enabled: disk on every read
        "OUROBOROS_ENGINE_SILENT_PERIODS",  # remote_session_policy: a remote start reads disk; begun ones keep theirs
    }:
        return "now"
    if (key in ROUTE_SETTING_KEYS and key != MODEL_CONTEXT_WINDOWS_KEY) or key == LOCAL_FALLBACK_ONLY_KEY:  # it moves the chain
        return "next_call"
    if key == "OUROBOROS_EXTRA_CA_BUNDLE":  # also a Claudexor's next own start (claudexor_ca), never a restart of ours
        return "next_task_engine"
    if key == "OUROBOROS_CLAUDE_MODEL_SOURCE":  # only that next own start (claudexor_model_source); Settings says so
        return "next_task_engine"
    return "next_task"


# Optional positive bounds: a positive integer, or the literal "unlimited" for no bound. ONE
# vocabulary for every such knob — the shared paid-review-cycle cap (review_cycles.py), the task
# round limit and the absolute task lifetime — so the Settings UI, the settings write boundary and
# every runtime reader spell "no limit" alike. "none" is deliberately NOT an alias: it reads as
# "zero" as easily as "no cap".
UNLIMITED = "unlimited"
UNLIMITED_ALIASES = frozenset({UNLIMITED, "inf", "∞"})


def parse_positive_or_unlimited(raw: Any) -> Optional[int]:
    """Strict parser: positive-integer text → int; an unlimited alias → None.

    Raises ``ValueError`` for anything else (empty, zero, negative, non-integer,
    unknown word) so each caller decides between its own fail-closed read and a
    400 at the write boundary."""
    text = str(raw if raw is not None else "").strip().lower()
    if text in UNLIMITED_ALIASES:
        return None
    if not text:
        raise ValueError("empty bound")
    value = int(text)  # ValueError on non-integer text (incl. "true"/"1.5")
    if value < 1:
        raise ValueError(f"bound must be a positive integer, got {value}")
    return value


def monthly_sum(value: Any) -> Optional[float]:
    """The sum for each month a settings value names: a finite amount above zero, else ``None``, no month
    (``unlimited``, an absent key or a damaged one)."""
    try:
        amount = float(str(value).strip())
    except ValueError:
        return None
    return amount if math.isfinite(amount) and amount > 0 else None


# The task round limit and the absolute task lifetime ship as "unlimited" (#1196): a fresh
# install — no settings document yet — bounds a task by money, deadlines, Stop/Panic and the idle
# rail, not by its age or round count. A document an earlier release wrote without one of these
# keys ran under that release's finite default, so readers keep THAT value as the key's default for
# such a document (``defaults_for_settings_document``) and as the typed fallback for a malformed
# value: an update never silently lifts a bound an install was running under, a typo never means
# "no bound", and a read never rewrites the document.
OPTIONAL_BOUND_LEGACY: dict[str, int] = {
    "OUROBOROS_MAX_ROUNDS": 200,
    "OUROBOROS_TASK_ABS_CEILING_SEC": 21600,
}
_WARNED_OPTIONAL_BOUNDS: set = set()


def optional_bound_value(key: str, raw: Any) -> Optional[int]:
    """One read of an optional bound or an owner's number: ``None`` = no bound, else a positive int.

    An integral float is its integer (a harness may write ``10800.0``). Blank or null means
    no number only for an owner's number (``OWNER_NUMBERS``). Everything else the strict parser
    refuses — including blank/null for other bounds — is a typo, never "no bound": it takes the
    key's finite legacy value, reported once per process and value."""
    owner_number = key in OWNER_NUMBERS
    if owner_number and (raw is None or isinstance(raw, str) and not raw.strip()):
        return None
    value = int(raw) if isinstance(raw, float) and raw.is_integer() else raw
    try:
        return parse_positive_or_unlimited(value)
    except (TypeError, ValueError):
        fallback = OWNER_NUMBERS[key] if owner_number else OPTIONAL_BOUND_LEGACY[key]
        if (key, repr(raw)) not in _WARNED_OPTIONAL_BOUNDS:
            _WARNED_OPTIONAL_BOUNDS.add((key, repr(raw)))
            logging.getLogger(__name__).warning(
                "%s=%r is not a positive integer or %s; using the finite fallback %s",
                key, raw, "blank" if owner_number else repr(UNLIMITED), fallback)
        return fallback


# Defaults that an existing settings document keeps when it omits the key: optional numeric bounds stay on their
# finite legacy values, and existing installs without an explicit context-mode choice stay on Max (while brand-new
# installs without settings.json start on Low, owner 30.11.2026 2B + 1A), and without a saved coverage of the
# owner's work stay on Full (a brand-new install starts on Light, owner 07.12.2026).
EXISTING_DOCUMENT_DEFAULTS: dict[str, Any] = {
    **OPTIONAL_BOUND_LEGACY,
    "OUROBOROS_CONTEXT_MODE": "max",
    "OUROBOROS_SAFETY_MODE": "full",
}


def defaults_for_settings_document(document_present: bool) -> dict:
    """The defaults a reader merges under the settings document: the shipped values, with each
    existing-document legacy default while a document exists (``EXISTING_DOCUMENT_DEFAULTS``).
    A writer that creates a document keeps each bound and fresh-install choice in force: a whole
    document carries its merged value, an owner's partial write saves it where its absence would
    move the value in force (``gateway.owner_authorship``), and the context-mode compatibility
    pass only rewrites an existing document. Every view carries the format markers, so the first
    save of a fresh install keeps a cap or GPU layer number it sets."""
    defaults = {**SETTINGS_DEFAULTS, **{marker: 1 for _key, _saved, marker in (*_UNCHOSEN_SAVED, *_UNCHOSEN_LAUNCH)}}
    if document_present:
        defaults.update(EXISTING_DOCUMENT_DEFAULTS)
    return defaults


# The owner's optional cap on acting project tasks (pool-capacity Q1 = D): blank, the shipped default, is no number
# (the machine's memory is the limit, ``supervisor.pool_admission``), a positive integer the cap ("unlimited" reads
# blank), anything else a typo that reads finite, never "no cap" (the ``OPTIONAL_BOUND_LEGACY`` rule). A document
# without the format marker was written while the settings form saved 10 on every save: its 10 reads once as blank
# (owner decision 09.11, migration A; Colab's first-launch 1 likewise, ``colab_bootstrap``); 40, say, stays the cap.
OWNER_CAP_KEY = "OUROBOROS_MAX_WORKERS"
OWNER_CAP_LEGACY = 10
OWNER_CAP_FORMAT_KEY = "_owner_cap_format"  # disk format, never an environment setting or owner knob
# The owner's number of one root's acting subagents (owner, 21.11.2026, item 47): the same shape. Blank, the shipped
# default, is no number (how many helpers to call is the mind's; the pool's memory admission and the hard cap of
# ``runtime_limits.MAX_ACTIVE_SUBAGENTS_HARD_CAP`` still bound the tree); a typo reads the earlier default 6.
SUBAGENT_CAP_KEY = "OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT"
SUBAGENT_CAP_LEGACY = 6
SUBAGENT_CAP_FORMAT_KEY = "_subagent_cap_format"  # disk format: a 6 saved before it was the form's, not a choice
# The owner's longest wait between wake-ups, seconds (owner, 22.12.2026): the same shape. Blank, the shipped default, is
# no number: how long to sleep is the mind's. A typo reads the earlier default, four hours.
WAKE_MAX_KEY = "OUROBOROS_BG_WAKEUP_MAX"
WAKE_MAX_LEGACY = 14400
WAKE_MAX_FORMAT_KEY = "_wake_max_format"  # disk format: a 14400 saved before it was the form's, not a choice
# The owner's optional numbers: blank is no number, a typo reads the finite value given here.
OWNER_NUMBERS: dict[str, int] = {OWNER_CAP_KEY: OWNER_CAP_LEGACY, SUBAGENT_CAP_KEY: SUBAGENT_CAP_LEGACY,
                                 WAKE_MAX_KEY: WAKE_MAX_LEGACY}


# «Requests at once per model» (owner, 13.11.2026, 5A and 6A): blank, the shipped default, is no number of the
# owner's. A route to a provider's API then has no limit of the host's (the provider keeps its own); a model served on
# this computer keeps ``MODEL_CAP_LOCAL`` (its server computes only what its slots allow). A whole number is the limit
# for both, zero or less none for either, as before; anything else is a typo that reads finite. A document without
# the format marker was written while every shipped default was saved: its 3 reads once as blank; 5, say, stays.
MODEL_CAP_KEY = "OUROBOROS_MODEL_MAX_CONCURRENCY"
MODEL_CAP_LOCAL = 1  # the built-in server holds one inference lock
MODEL_CAP_LEGACY = 3  # shipped before the owner's choice became optional; also the finite malformed-value fallback
MODEL_CAP_FORMAT_KEY = "_model_cap_format"  # disk format, never an environment setting or owner knob
# An optional number whose earlier shipped value every document carries: (key, that value, the marker that ends it).
_UNCHOSEN_SAVED = ((OWNER_CAP_KEY, OWNER_CAP_LEGACY, OWNER_CAP_FORMAT_KEY), (MODEL_CAP_KEY, MODEL_CAP_LEGACY, MODEL_CAP_FORMAT_KEY),
                   (SUBAGENT_CAP_KEY, SUBAGENT_CAP_LEGACY, SUBAGENT_CAP_FORMAT_KEY), (WAKE_MAX_KEY, WAKE_MAX_LEGACY, WAKE_MAX_FORMAT_KEY))
# The built-in model's GPU layers have the same history: a value they shipped with (``LOCAL_GPU_LEGACY``) saved
# without the marker that makes it the owner's reads once as today's Auto (-1) inside the document (owner,
# 29.11.2026), so the document still outranks an environment that mirrors the old value. A saved window stays: only
# a document without one opens at the 80,000 default (owner, 29.11.2026).
LOCAL_GPU_KEY = "LOCAL_MODEL_N_GPU_LAYERS"
LOCAL_GPU_LEGACY = (0,)  # every shipped default before Auto: the processor
LOCAL_GPU_FORMAT_KEY = "_local_gpu_layers_format"  # disk format, never an environment setting or owner knob
_UNCHOSEN_LAUNCH = ((LOCAL_GPU_KEY, LOCAL_GPU_LEGACY, LOCAL_GPU_FORMAT_KEY),)
# The local runtime chosen alone as the fallback, kept beside a saved blank Fallbacks chain so the chain stays blank on
# disk (``server_runtime.local_fallback_only``; an older reader reads no chain). Never an environment setting or knob.
LOCAL_FALLBACK_ONLY_KEY = "_local_fallback_only"


def unchosen_saved_document(raw: Any) -> Any:
    """The read seam's migration of a document from before an optional number (no format marker): the value the
    shipped default saved for it (the owner cap's 10, the model limit's 3, the per-root subagent number's 6, the longest
    wait's 14400) reads as blank, and a GPU layer number of ``_UNCHOSEN_LAUNCH`` as today's default, whatever its spelling. A read stays a
    read; every view carries the markers (``defaults_for_settings_document``), so the next whole-document save ends
    the migration, and a partial save writes the blank the migration read."""
    if not isinstance(raw, Mapping):
        return raw
    blank = {key: "" for key, saved, marker in _UNCHOSEN_SAVED
             if raw.get(marker) != 1 and raw.get(key) in (saved, str(saved))}
    today = {key: SETTINGS_DEFAULTS[key] for key, legacy, marker in _UNCHOSEN_LAUNCH
             if raw.get(marker) != 1 and saved_number(raw.get(key)) in legacy}
    return {**raw, **blank, **today} if blank or today else raw


def saved_number(value: Any) -> Optional[int]:
    """A whole number as a settings document may spell it (``0``, ``"00"``, ``" 0 "``, ``0.0``), else ``None``."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    try:
        return int(value.strip() if isinstance(value, str) else value) if type(value) in (int, str) else None
    except ValueError:
        return None


def model_cap_value(raw: Any) -> Optional[int]:
    """One read of the model limit: ``None`` = not chosen, else a whole number (zero or less: no limit). An
    unlimited alias reads blank; a typo takes the finite ``MODEL_CAP_LEGACY``, reported once per process and value."""
    if raw is None or isinstance(raw, str) and (not raw.strip() or raw.strip().lower() in UNLIMITED_ALIASES):
        return None
    try:
        if isinstance(raw, bool) or isinstance(raw, float) and not raw.is_integer():
            raise ValueError(raw)
        return int(raw)
    except (TypeError, ValueError):
        if (MODEL_CAP_KEY, repr(raw)) not in _WARNED_OPTIONAL_BOUNDS:
            _WARNED_OPTIONAL_BOUNDS.add((MODEL_CAP_KEY, repr(raw)))
            logging.getLogger(__name__).warning(
                "%s=%r is not a whole number or blank; using the finite fallback %s", MODEL_CAP_KEY, raw, MODEL_CAP_LEGACY)
        return MODEL_CAP_LEGACY


OPTIONAL_VALUE_KEYS = frozenset({*OPTIONAL_BOUND_LEGACY, *OWNER_NUMBERS, MODEL_CAP_KEY})  # spelled by the next function


def document_optional_value(key: str, value: Any) -> Any:
    """The document spelling of an optional bound or cap: its number, else "unlimited" (a bound) or blank (an
    owner's number, the model limit); a typo reads finite."""
    if key == MODEL_CAP_KEY:
        cap = model_cap_value(value)
        return "" if cap is None else cap
    bound = optional_bound_value(key, value)
    if bound is not None:
        return bound
    return "" if key in OWNER_NUMBERS else UNLIMITED
