"""One-time owner notices about what an update leaves an install running (#1334, #1335).

An update may change a shipped default without changing what an existing
install actually runs: a settings document an earlier release wrote keeps the
finite round/lifetime bounds it ran under. That is not migrated silently or
behind the owner's back; it is stated ONCE, factually, in the owner's chat.
The same holds for the memory the old dialogue writer left: the chronicle
imports it unchanged, it keeps working in that format and is folded gradually,
and the owner hears once how much of it there is and that Ouroboros can be asked
to keep folding it, part by part. The per-call ceiling went the other way: the
owner retired it on every install, a configured value included, so each install
with a settings document hears once what bounds a command, an in-slot wait and the
silence before attention now. Blocking reviews went that way too: an install that had them
hears once that the setting is gone and what still holds. An empty Light model follows its local box
for every call since the owner's decision of 15 Nov 2026: an install whose box is ticked under a cloud
Main hears once which calls moved to its local model. The limit of requests at once per model
became the owner's own number: an install whose document still shows the 3 earlier releases saved by
themselves hears once that it now reads as not set. A role nobody set no longer takes an API key's defaults
beside a subscription Main: an install whose Light or Fallback models ran on a key that way hears once where they
run now. An install without a settings file runs the work its owner gives it on Outgoing (owner, 7 Dec 2026), and an
older one whose level no variable and no deployment floor holds hears once that it moved there (owner, 8 Dec 2026).
(Which reviewers run is no longer a notice
of this module: the review lanes became rows of the subagent catalog, and the
migration's own one-time report — ``server_maintenance._startup_review_pool_notice``
— says which rows run now.)

The facts are only what the document, the environment and the imported memory
show — a key absent from the document, an invalid value, a saved value, an
environment variable, the imported legacy sections. A saved value is never
presented as proof of a manual choice. Delivery follows the existing
retired-settings notice (``server_maintenance``): nothing is sent while no owner
chat is bound, and nothing is marked then but the notices judged at the first start of their
version (``light_local_notice``, ``subscription_roles_notice``); ``state.json`` records each notice only after
it was handed to the owner-chat writer, so a failed write is retried at a later
boot rather than claimed as published.

A fresh install owes no news of an earlier release (owner decision 2026-11-20): every key is
in exactly one of two tuples. ``BORN_SETTLED_NOTICE_KEYS`` are stamped on a created first state
(``state_initialization.first_state``, a re-mint after loss and an owner Reset included); a birth
stamp is not a delivery, and no chat receipt exists for it. ``JUDGED_BY_FACTS_NOTICE_KEYS`` are
never stamped: they disclose what this install's document, environment or memory shows,
whatever its age, so a wizard-less operator still hears them once.
"""

from __future__ import annotations

import logging
import os
import pathlib
from typing import Any, Dict, List, Mapping, Optional

from ouroboros import host_notice

log = logging.getLogger(__name__)
_Words = str | tuple[str, dict]

OPTIONAL_BOUNDS_NOTICE_KEY = "optional_bounds_notified"
LEGACY_MEMORY_NOTICE_KEY = "legacy_memory_notified"
COMMAND_TIMEOUT_NOTICE_KEY = "command_timeout_notified"
REVIEW_ENFORCEMENT_NOTICE_KEY = "review_enforcement_notified"
LIGHT_LOCAL_NOTICE_KEY = "light_local_box_notified"
MODEL_CAP_NOTICE_KEY = "model_cap_notified"
SUBAGENT_CAP_NOTICE_KEY = "subagent_cap_notified"
WAKE_MAX_NOTICE_KEY = "wake_max_notified"
SUBSCRIPTION_ROLES_NOTICE_KEY = "subscription_roles_notified"
PROCESSING_PREFERENCE_RETIRED_NOTICE_KEY = "processing_preference_retired_notified"
PROCESSING_PREFERENCE_RETIRED_HEADLESS_LOGGED_KEY = "processing_preference_retired_headless_logged"
FILELESS_COVERAGE_NOTICE_KEY = "fileless_coverage_notified"
BORN_SETTLED_NOTICE_KEYS = (COMMAND_TIMEOUT_NOTICE_KEY, LIGHT_LOCAL_NOTICE_KEY, SUBSCRIPTION_ROLES_NOTICE_KEY,
                            FILELESS_COVERAGE_NOTICE_KEY)
JUDGED_BY_FACTS_NOTICE_KEYS = (OPTIONAL_BOUNDS_NOTICE_KEY, REVIEW_ENFORCEMENT_NOTICE_KEY, MODEL_CAP_NOTICE_KEY,
                               SUBAGENT_CAP_NOTICE_KEY, WAKE_MAX_NOTICE_KEY, LEGACY_MEMORY_NOTICE_KEY,
                               PROCESSING_PREFERENCE_RETIRED_NOTICE_KEY)
_CALL_CEILING_KEY = "OUROBOROS_PER_CALL_TIMEOUT_CEILING_SEC"
_REVIEW_ENFORCEMENT_KEY = "OUROBOROS_REVIEW_ENFORCEMENT"
_PROCESSING_PREFERENCE_KEY = "OUROBOROS_PROCESSING_PREFERENCE"
# The old dialogue writer's retelling; its cursor file alone holds no retelling to tell about.
_LEGACY_MEMORY_FILES = ("dialogue_blocks.json", "dialogue_summary.md")
_NOT_PIECES = frozenset({"gap", "cursor_gap"})

_BOUND_LABELS = {
    "OUROBOROS_MAX_ROUNDS": ("Max Rounds per Task", "rounds"),
    "OUROBOROS_TASK_ABS_CEILING_SEC": ("Task Lifetime Limit", "seconds"),
}


def _line(code: str, mark: str, template: str, *, said: bool, **values: Any) -> _Words:
    text, meta = host_notice.phrase(code, template, **values)
    text = f"{mark} {text}"
    return (text, meta) if said else text


def _composed(code: str, parts: list[tuple[str, dict]], *, said: bool) -> _Words:
    text, meta = host_notice.composed(code, [{"template": template, "values": values} for template, values in parts])
    text = "⚙️ " + text
    return (text, meta) if said else text


def optional_bound_facts(document: Optional[Mapping[str, Any]], settings: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Every FINITE optional task bound with the plain fact of where it comes from.

    ``document`` is the raw settings document as written (``None`` = none on
    disk) and ``settings`` the startup ``load_settings()`` view, which already
    applied the launch environment to keys the document leaves unset — the
    process environment itself is useless here, because startup projects the
    merged settings into it. Presence is independent of validity: even null or
    blank is ``saved_invalid``. An absent key equal to the document default is
    ``document_absent_key``; any other finite value can only come from the
    environment. Both runtime getters apply an accepted value as written, so the
    parsed startup view is the effective bound.
    """
    from ouroboros.settings_scales import OPTIONAL_BOUND_LEGACY, optional_bound_value, parse_positive_or_unlimited

    facts: List[Dict[str, Any]] = []
    for key, legacy in OPTIONAL_BOUND_LEGACY.items():
        present = isinstance(document, Mapping) and key in document
        raw = document[key] if present else settings.get(key, legacy if document is not None else "unlimited")
        value = optional_bound_value(key, settings.get(key, raw))
        if value is None:
            continue  # unlimited, including a fresh install's shipped default
        if present:
            try:
                parse_positive_or_unlimited(int(raw) if isinstance(raw, float) and raw.is_integer() else raw)
                origin = "saved"
            except (TypeError, ValueError):
                origin = "saved_invalid"
        elif document is not None and value == legacy:
            origin = "document_absent_key"
        else:
            origin = "env"
        facts.append({"key": key, "value": value, "origin": origin, "raw": raw})
    return facts


def optional_bounds_notice(facts: List[Dict[str, Any]], *, said: bool = False) -> _Words:
    """The owner-facing sentence for ``optional_bound_facts`` ('' when nothing is finite)."""
    if not facts:
        return ""
    why = {
        "saved": "saved in your settings",
        "env": "set by an environment variable",
        "document_absent_key": "the key is absent from your settings file; this is its effective value",
    }
    parts: list[tuple[str, dict]] = [("Task limits on this install:", {})]
    for index, fact in enumerate(facts):
        label, unit = _BOUND_LABELS.get(fact["key"], ("{key}", ""))
        origin = str(fact["origin"])
        reason = ("the value {raw} is not a positive number or 'unlimited', so the finite fallback applies"
                  if origin.endswith("_invalid") else why.get(origin, "{origin}"))
        values = {"bound": fact["value"], **({"key": fact["key"]} if not unit else {})}
        if origin.endswith("_invalid"):
            values["raw"] = repr(fact["raw"]).replace("  ", " ")
        elif origin not in why:
            values["origin"] = origin.replace("  ", " ")
        tail = "." if index == len(facts) - 1 else ";"
        parts.append((f"{label} = {{bound}} {unit} ({reason}){tail}".replace("  ", " "), values))
    parts.append(("New installs ship without these limits (unlimited); nothing was changed here. "
                  "Change them in Dashboard → Costs → More.", {}))
    return _composed("optional_bounds_notice", parts, said=said)


def command_timeout_notice(document: Optional[Mapping[str, Any]], settings: Mapping[str, Any], *, said: bool = False) -> _Words:
    """The owner-facing sentence that the per-call ceiling is retired (3A; 30 Oct: await B, silence A).

    Owed once to every install with a settings document, whatever the value or its origin: the
    owner retired the ceiling everywhere, a manually saved value included, and an install that
    ran under the implicit default need not have saved the key, so the document is the only fact.
    A first state is born with it settled (``BORN_SETTLED_NOTICE_KEYS``): a fresh install hears
    nothing. The words claim no ceiling of this install: they say what earlier versions did and
    name a value only where the document carries one (the read seam no longer honors the key,
    ``RETIRED_SETTING_KEYS``). An install without a settings document hears nothing.
    """
    if document is None:
        return ""
    value, idle = document.get(_CALL_CEILING_KEY), settings.get("OUROBOROS_TASK_IDLE_TIMEOUT_SEC")
    shown = "; {ceiling} s in this install's settings" if str(value if value is not None else "").strip() else ""
    idle_shown = " ({idle} s here)" if str(idle if idle is not None else "").strip() else ""
    values = {**({"ceiling": value} if shown else {}), **({"idle": idle} if idle_shown else {})}
    return _line("command_timeout_notice", "⏱️",
                 f"The separate per-call ceiling of earlier versions (1800 s by default{shown}) is retired. run_command, "
                 "run_script and verify_and_record run for the timeout a call asks for, else Tool Timeout, narrowed only "
                 "by the task's own deadline or execution budget; a task whose deadline or budget is spent, or a timeout "
                 "this platform cannot wait on, starts no command. An in-slot await_messages wait lasts as long as it asks, "
                 f"within the deadline and Stop. A task is flagged idle after Idle Timeout{idle_shown} of silence, no longer "
                 "after at least that ceiling plus two minutes.", said=said, **values)


def review_enforcement_notice(document: Optional[Mapping[str, Any]], environ: Mapping[str, str], *, said: bool = False) -> _Words:
    """The owner-facing sentence that Blocking left the product, owed once to an install that had it.

    Read the value the install ran with, before the read seam drops the retired key: the raw document's
    non-empty value (a saved choice outranked the environment), else the process environment (an exported
    variable of a Docker unit, a Colab cell or a benchmark adapter). Only ``blocking``, whatever its case or
    spaces, owes it; another value, or no value in either place, is silent.
    """
    saved = document.get(_REVIEW_ENFORCEMENT_KEY) if isinstance(document, Mapping) else None
    value = saved if str(saved if saved is not None else "").strip() else environ.get(_REVIEW_ENFORCEMENT_KEY)
    if str(value if value is not None else "").strip().lower() != "blocking":
        return ""
    return _line("review_enforcement_notice", "⚙️",
            "This install had reviews set to Blocking. That setting is gone with this update: a reviewer's serious "
            "finding, or a review that gave no answer, no longer stops Ouroboros. Outside Cyber Pro it still asks for a "
            "review before changing its own code and reads the answer first; when it disagrees, it goes ahead and says "
            "why. Each time it goes ahead over a serious finding or without an answer, the work card, the restart "
            "message and the Update window name it.", said=said)


def processing_preference_retired_notice(
    document: Optional[Mapping[str, Any]],
    settings: Mapping[str, Any],
    environ: Mapping[str, str],
    *, said: bool = False,
) -> _Words:
    """One-time owner notice that global ``OUROBOROS_PROCESSING_PREFERENCE`` is retired.

    Silent unless the raw settings document or launch environment carries a valid non-empty tier.
    """
    from ouroboros.model_slots import (
        MODEL_PROCESSING_PREFERENCES_KEY, ROLE_FOLLOWS, _effective_slot_view, _follow_chain, _role_breaks_follow,
        chat_takes_retired_processing, launch_fast_roles, model_role_option, normalize_model_role_options,
        normalize_processing_preference, resolve_processing_preference,
    )

    tier_words = {"standard": "Standard", "fast": "Fast", "economy": "Flex"}
    role_names = {"main": "Main", "light": "Light", "vision": "Vision",
                  "consciousness": "Consciousness", "safety": "Safety", "websearch": "Web search"}
    saved_raw = document.get(_PROCESSING_PREFERENCE_KEY) if isinstance(document, Mapping) else None
    saved = ""
    if saved_raw is not None:
        try:
            saved = normalize_processing_preference(saved_raw)
        except ValueError:
            saved = ""
    if saved:
        label = tier_words.get(saved, saved)
        raw_prefs: Dict[str, Any] = {}
        try:
            raw_prefs = normalize_model_role_options(
                MODEL_PROCESSING_PREFERENCES_KEY,
                (document or {}).get(MODEL_PROCESSING_PREFERENCES_KEY),
            )[0]
        except ValueError:
            raw_prefs = {}
        # Judge which roles break follow on the same proposed-slot view the runtime routes with.
        eff = _effective_slot_view(document or {})
        eff.update(dict(settings or {}))
        try:  # a role the launch map sets keeps that tier: neither the old one nor Main's
            own = normalize_model_role_options(
                MODEL_PROCESSING_PREFERENCES_KEY, eff.get(MODEL_PROCESSING_PREFERENCES_KEY))[0]
        except ValueError:
            own = {}
        # A matching launch choice can supply Fast independently of the retired setting.
        launched = launch_fast_roles(document or {}) if saved == "fast" else set()
        kept: List[str] = []
        follow_main_ordinary: List[str] = []
        safety_label = ""
        if "main" not in launched and not raw_prefs.get("main") and own.get("main") == saved:
            kept.append("Main")
        for role in (*ROLE_FOLLOWS, "websearch"):
            if _role_breaks_follow(role, settings=eff):
                if role not in launched and not raw_prefs.get(role) and own.get(role) == saved:
                    kept.append(role_names[role])
            elif role in ROLE_FOLLOWS and not raw_prefs.get(role) and not own.get(role):
                chain = _follow_chain(role, settings=eff)
                if role == "safety" and ("main" not in chain or own.get("light")):  # Light's own tier ends it
                    try:
                        safety_tier = resolve_processing_preference("safety", settings=eff)
                    except ValueError:
                        safety_tier = ""
                    safety_label = tier_words.get(safety_tier, "Ultrafast" if safety_tier == "ultrafast" else "Route default")
                else:
                    follow_main_ordinary.append(role_names[role])
        main_chat_kept = chat_takes_retired_processing(document or {})
        if main_chat_kept and saved != "fast":
            kept.append("Main Chat")
        try:
            main_tier = str(model_role_option(MODEL_PROCESSING_PREFERENCES_KEY, "main", settings=eff) or "")
        except ValueError:
            main_tier = ""
        main_label = tier_words.get(main_tier, "Ultrafast" if main_tier == "ultrafast" else "Route default")
        code = "processing_preference_retired_notice"
        clauses: list[tuple[str, dict]] = []
        if kept:
            if saved == "fast":
                clauses.append(("Fast is inactive for {roles}", {"roles": ", ".join(kept)}))
            else:
                clauses.append(("{roles} kept {tier}", {"roles": ", ".join(kept), "tier": label}))
        if follow_main_ordinary:
            if main_tier == "ultrafast":
                non_safety = [r for r in follow_main_ordinary if r != "Safety"]
                if non_safety:
                    clauses.append(("{roles} follow Main at Route default (Ultrafast is not inherited)",
                                    {"roles": ", ".join(non_safety)}))
                if "Safety" in follow_main_ordinary:
                    clauses.append(("Safety follows Main (Ultrafast)", {}))
            elif main_tier == "fast":
                clauses.append(("{roles} follow Main's processing choice", {"roles": ", ".join(follow_main_ordinary)}))
            else:
                clauses.append(("{roles} now follow Main ({tier})", {"roles": ", ".join(follow_main_ordinary), "tier": main_label}))
        if safety_label == "Fast":
            clauses.append(("Safety follows Light's processing choice", {}))
        elif safety_label:
            clauses.append(("Safety follows Light ({tier})", {"tier": safety_label}))
        if not clauses and main_tier != "fast":
            clauses.append(("Main's tier ({tier}) now drives roles that follow Main", {"tier": main_label}))
        parts = [("Global Processing ({tier}) is retired.", {"tier": label})]
        parts.extend((template + ".", values) for template, values in clauses)
        if main_chat_kept:
            if saved == "fast":
                parts.append(("The Fast choice in Main Chat has no recorded connection.", {}))
            else:
                parts.append(("Choose Main's model reference and Default to follow Main's ordinary tier in Main Chat.", {}))
        elif eff.get("OUROBOROS_MAIN_CHAT_MODEL") and not eff.get("OUROBOROS_MAIN_CHAT_PROCESSING"):
            parts.append(("Main Chat has its own model and Default uses that route's tier instead of the old global tier.", {}))
        if saved == "fast":
            parts.append(("The old global setting did not record a connection." if kept else
                          "The old global Fast setting is inactive because it did not record a connection.", {}))
            parts.append(("To use Fast, choose it again for the connection you want in Settings → Models. "
                          "For an individual room, choose it in the chat.", {}))
        else:
            parts.append(("Existing active concrete Project rooms kept their prior tier, while Web search on Auto, Fallback "
                          "models, and Subagents without their own tier keep their caller's or route default. "
                          "Adjust per-role tiers in Settings → Models.", {}))
        return _composed(code, parts, said=said)
    env_raw = environ.get(_PROCESSING_PREFERENCE_KEY)
    env_val = ""
    if env_raw is not None:
        try:
            env_val = normalize_processing_preference(env_raw)
        except ValueError:
            env_val = ""
    if not env_val:
        return ""
    label = tier_words.get(env_val, env_val)
    return _line("processing_preference_retired_notice", "⚙️",
                 "Environment variable {key}={setting} ({tier}) is retired. Roles following Main now inherit Main's "
                 "tier first; the environment variable remains active only as a fallback for independent routes "
                 "until you configure OUROBOROS_MODEL_PROCESSING_PREFERENCES.",
                 said=said, key=_PROCESSING_PREFERENCE_KEY, setting=env_val, tier=label)


def light_local_notice(settings: Mapping[str, Any], *, said: bool = False) -> _Words:
    """The owner-facing sentences that an empty Light model now follows its local box for every call (owner,
    2026-11-15), owed once to an install this moves: a cloud Main, an empty Light and its box ticked. Before, only
    some Light calls read the box (project names, interface translation, a Presence Light turn); memory
    consolidation, the Light subagents, the reading of review verdicts, duplicate checks and an inheriting Safety
    Supervisor ran on Main, and the sentences name those. The Safety ones are said only where a check is asked and
    inherits Light (its own model, a deployment's checker and Safety off in both modes do not move), the Fallback
    walk only where a chain is set; the last one only while no local model is configured. Judged once, at the first
    start of this version (``startup_upgrade_notices``): a box ticked later is the owner's own act under the rule,
    never news, and an install with no owner chat bound yet is not told afterwards."""
    from ouroboros.deployment_policy import checker
    from ouroboros.route_choice import box_checked, following_route
    from ouroboros.settings_scales import normalize_safety_mode

    def text(key: str) -> str:
        return str(settings.get(key) or "").strip()

    main, main_local = following_route("main", read=settings.get)
    if (text("OUROBOROS_MODEL_LIGHT") or not box_checked(settings.get("USE_LOCAL_LIGHT")) or main_local
            or main.endswith(" (local)")):  # a Main stored with its local label already runs locally
        return ""
    checks = checker() is None and not text("OUROBOROS_MODEL_SAFETY") and any(
        normalize_safety_mode(settings.get(key)) != "off"
        for key in ("OUROBOROS_SAFETY_MODE", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"))
    parts: list[tuple[str, dict]] = [
        ("An empty Light model now follows its “Use the local model for this role” box everywhere.", {}),
        ("Here the box is ticked and Main is a cloud model, so " + ("Safety checks, " if checks else "")
         + "memory consolidation, Light subagents, review verdict reading and duplicate checks now run on the local "
         "model too, instead of {model}.", {"model": main or "Main"}),
    ]
    if checks:
        parts.append(("A Safety check the local model does not answer goes to your Fallback models and holds the action "
                      "if none answers." if text("OUROBOROS_MODEL_FALLBACKS")
                      else "A Safety check the local model does not answer holds the action.", {}))
    if not text("LOCAL_MODEL_SOURCE"):
        parts.append(("No local model is configured: until you add one or untick the box, "
                      + ("every Safety check goes that way and these calls get no answer." if checks
                         else "these calls get no answer."), {}))
    parts.append(("Untick the box under Light in Settings › Models to keep them on Main.", {}))
    return _composed("light_local_box_notice", parts, said=said)


def subscription_roles_notice(document: Optional[Mapping[str, Any]], settings: Mapping[str, Any], *, said: bool = False) -> _Words:
    """The owner-facing sentence that roles nobody set now stay on a subscription Main (owner: after an update the
    old automatic assignments go too, for a role set nowhere), owed once to an older install this moves: an unset
    Light or Fallback chain whose earlier proposal a key here served (``server_runtime.provider_slot_proposals`` by
    the key alone; an entry no key serves ran there before too). A role saved, blank included, set by an operator's
    variable or run locally by its box moves nothing. Judged once at the first start of this version, like
    ``light_local_notice``; a fresh install is born with it marked. It names routes, never a price."""
    from ouroboros.config import _parse_model_list
    from ouroboros.deployment_policy import checker
    from ouroboros.provider_models import model_has_credentials_in_settings
    from ouroboros.route_choice import box_checked
    from ouroboros.server_runtime import provider_slot_proposals, subscription_slot_defaults
    from ouroboros.settings_integrity import operator_variables
    from ouroboros.settings_scales import normalize_safety_mode

    view = dict(settings)
    if not subscription_slot_defaults(view):
        return ""
    held = set(document or {}) | set(operator_variables(os.environ, ("OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS")))
    before = provider_slot_proposals(view, by_key_only=True)

    def keyed(key: str, box: str) -> List[str]:  # the entries of its earlier proposal a key here served
        return [] if key in held or box_checked(view.get(box)) else [
            model for model in _parse_model_list(before.get(key, ""))
            if model_has_credentials_in_settings(model, view, use_local=False)]

    light, chain = keyed("OUROBOROS_MODEL_LIGHT", "USE_LOCAL_LIGHT"), keyed("OUROBOROS_MODEL_FALLBACKS", "USE_LOCAL_FALLBACK")
    checks = checker() is None and not str(view.get("OUROBOROS_MODEL_SAFETY") or "").strip() and any(
        normalize_safety_mode(view.get(key)) != "off"
        for key in ("OUROBOROS_SAFETY_MODE", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"))
    if not (light or chain):
        return ""
    parts: list[tuple[str, dict]] = [
        ("Main runs on a subscription here, so roles you have not set no longer run on an API key by default:", {}),
    ]
    if light:
        who = "Light and the Safety checks that follow it now run" if checks else "Light now runs"
        parts.append((who + " on Main instead of {model}" + (";" if chain else "."), {"model": light[0]}))
    if chain:
        parts.append(("the Fallback models {models} are no longer tried.", {"models": ", ".join(chain)}))
    parts.append(("To put a role on a key again, choose its model in Settings › Models.", {}))
    return _composed("subscription_roles_notice", parts, said=said)


def fileless_coverage_notice(document: Optional[Mapping[str, Any]], environ: Mapping[str, str], *, said: bool = False) -> _Words:
    """The line owed once to an older install moved to Outgoing (``light``; owner, 7 and 8 Dec 2026): no settings
    document (``None``), no ``OUROBOROS_SAFETY_MODE`` in ``environ`` (an empty one is none) and no deployment floor
    refusing ``light``. One whose owner chat is not bound at a start hears it at the first start that finds one bound;
    a save that creates the file before that start leaves it untold, on ``light``."""
    from ouroboros.deployment_policy import choice_refusal

    if document is not None or environ.get("OUROBOROS_SAFETY_MODE") or choice_refusal("OUROBOROS_SAFETY_MODE", "light"):
        return ""
    return _line("fileless_coverage_notice", "🛡️",
            "Since this update an install without a settings file runs the work you give it on Outgoing: the Safety "
            "Supervisor reads outgoing actions first, but no longer the selected commands and edits it read on "
            "+ Commands. This install has no settings file, so the work you give it now runs that way. To go back, "
            "choose + Commands for “Work you gave it” in Settings › Permissions and checks.", said=said)


def model_cap_notice(document: Optional[Mapping[str, Any]], settings: Mapping[str, Any], *, said: bool = False) -> _Words:
    """The owner-facing sentence that a saved 3 in "Requests at once per model" reads as not set (owner 13.11, 6A).

    Owed while the document still shows the value the read seam blanks: the seam itself is asked
    (``settings_scales.unchosen_saved_document``), never a second copy of its rule, and the startup view must read
    the limit as not chosen. The words claim no choice: the 3 is the number earlier releases saved by themselves.
    A save that writes the blank or the format marker before delivery ends that evidence (Colab's launch writes its
    document whole before the server starts), and such an install hears nothing: a blank shows no 3.
    """
    from ouroboros.settings_scales import MODEL_CAP_KEY, model_cap_value, unchosen_saved_document

    if not isinstance(document, Mapping) or document.get(MODEL_CAP_KEY) in (None, ""):
        return ""
    if unchosen_saved_document(document).get(MODEL_CAP_KEY) != "" or model_cap_value(settings.get(MODEL_CAP_KEY)) is not None:
        return ""
    return _line("model_cap_notice", "⚙️",
            '"Requests at once per model" held 3 on this install, the number earlier versions saved by themselves. '
            "It now reads as not set: Ouroboros no longer limits API models (the provider's own limits still apply), "
            "and the built-in local model and your own server, once it has said it is a local engine and the app "
            "reaches it directly, take one request at a time. If 3 was your choice, enter it again in Settings → "
            "Models → More.", said=said)


def _number_lifted(key: str, document: Optional[Mapping[str, Any]], settings: Mapping[str, Any]) -> bool:
    """The rule of ``model_cap_notice`` for an owner's number: the document still shows the one the read seam blanks
    (``settings_scales.unchosen_saved_document``) and the startup view reads none; a blank shows no number."""
    from ouroboros.settings_scales import optional_bound_value, unchosen_saved_document

    return (isinstance(document, Mapping) and document.get(key) not in (None, "")
            and unchosen_saved_document(document).get(key) == "" and optional_bound_value(key, settings.get(key)) is None)


def wake_max_notice(document: Optional[Mapping[str, Any]], settings: Mapping[str, Any], *, said: bool = False) -> _Words:
    """The owner-facing sentence that a saved four hours of longest wait reads as no number (owner 22.12.2026)."""
    from ouroboros.settings_scales import WAKE_MAX_KEY

    if not _number_lifted(WAKE_MAX_KEY, document, settings):
        return ""
    return _line("wake_max_notice", "⚙️",
            "The longest wait between wake-ups held 4 hours on this install, the number earlier versions saved by "
            "themselves. It is lifted: Ouroboros now decides how long to sleep, and your messages and schedules reach it "
            "as before. To set a longest wait again, enter it in Dashboard › Consciousness › Wakes every.", said=said)


def subagent_cap_notice(document: Optional[Mapping[str, Any]], settings: Mapping[str, Any], *, said: bool = False) -> _Words:
    """The owner-facing sentence that a saved 6 in "At once, for one task" reads as no number (owner 21.11.2026)."""
    from ouroboros.settings_scales import SUBAGENT_CAP_KEY

    if not _number_lifted(SUBAGENT_CAP_KEY, document, settings):
        return ""
    return _line("subagent_cap_notice", "⚙️",
            '"At once, for one task" held 6 on this install, the number earlier versions saved by themselves. '
            "That limit of six subagents at once for one task is lifted: Ouroboros now decides how many to call, and "
            "this computer's memory still limits them. To set a number again, enter it in Settings → Agents → "
            "More: subagent limits and folders → At once, for one task.", said=said)


def legacy_memory_facts(root: Any) -> Optional[Dict[str, Any]]:
    """How much memory the old dialogue writer left, as the chronicle imported it; ``None`` = unknown.

    Without a chronicle journal and without the old writer's block or summary file
    there is no old memory: nothing is read or created. Otherwise the journal is
    activated by the same import the first memory view runs; while that import is
    pending (another importer holds the legacy lock) or refused, the facts stay
    unknown, so the notice stays owed for a later boot. A piece is one imported
    ``legacy`` section (gaps and transfers' records are not pieces), a period is one old block, and the
    span is the sections' chat-row time bounds, else the block labels the old
    writer wrote (in period order). A model is never asked.
    """
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.memory_inventory import legacy_pointer_rows

    root = pathlib.Path(root)
    store = ChronicleStore(root)
    if not store.log_path.exists() and not any((root / "memory" / name).exists() for name in _LEGACY_MEMORY_FILES):
        return None
    if store.ensure_activated().get("kind") != "activation":
        return None
    pieces = [pointer for pointer in legacy_pointer_rows(store)
              if pointer.get("kind") == "legacy" and pointer.get("legacy_type") not in _NOT_PIECES
              and not pointer.get("transfer")]
    spans = [((pointer.get("covers") or {}).get("raw_range") or {}).get("ts_span") or {} for pointer in pieces]
    starts = [span["start"][:10] for span in spans if isinstance(span.get("start"), str)]
    ends = [span["end"][:10] for span in spans if isinstance(span.get("end"), str)]
    labels = [str(pointer["range_text"]).strip() for pointer in pieces
              if isinstance(pointer.get("range_text"), str) and pointer["range_text"].strip()]
    return {"pieces": len(pieces),
            "periods": len({pointer["legacy_block"] for pointer in pieces if type(pointer.get("legacy_block")) is int}),
            "start": min(starts) if starts else None, "end": max(ends) if ends else None,
            "labels": [labels[0], labels[-1]] if labels else []}


def legacy_memory_notice(facts: Optional[Mapping[str, Any]], *, said: bool = False) -> _Words:
    """The owner-facing sentence for ``legacy_memory_facts`` ('' when there is no old memory to tell about)."""
    if not facts or not facts.get("pieces"):
        return ""

    n = int(facts["pieces"])
    amount = "{n} piece" if n == 1 else "{n} pieces"
    values: dict[str, Any] = {"n": n}
    if facts.get("periods"):
        periods = values["periods"] = int(facts["periods"])
        amount += " over {periods} period" if periods == 1 else " over {periods} periods"
    start, end, labels = facts.get("start"), facts.get("end"), list(facts.get("labels") or [])
    if start and end:
        amount += " ({start} to {end})" if start != end else " ({start})"
        values.update(start=start, **({"end": end} if start != end else {}))
    elif labels:
        amount += " (labelled {start} … {end})" if labels[0] != labels[-1] else " (labelled {start})"
        values.update(start=labels[0], **({"end": labels[-1]} if labels[0] != labels[-1] else {}))
    # Facts only: one request folds a part, not the whole (on the acceptance stand 23 of 377
    # retellings), and the host knows neither the time nor the price of the rest; the mind
    # sees its story status and can say how much is left.
    return _line("legacy_memory_notice", "🧠",
            "Memory: what Ouroboros remembered before this update is kept in its previous format — "
            f"{amount}. It works as it is and is folded into the new format gradually, part by part. "
            "You can ask Ouroboros to keep folding it; it will tell you how much is left.", said=said, **values)


def _raw_settings_document() -> Optional[Dict[str, Any]]:
    """The settings document exactly as written (no defaults, no coercion), ``None`` if absent."""
    from ouroboros import config
    from ouroboros.settings_integrity import read_settings_json_verified

    if not config.SETTINGS_PATH.exists():
        return None
    raw = read_settings_json_verified(config.SETTINGS_PATH)
    return dict(raw) if isinstance(raw, dict) else {}


def startup_upgrade_notices(settings: Mapping[str, Any]) -> None:
    """Send each still-owed one-time notice to the bound owner chat (never raises)."""
    try:
        from ouroboros.utils import utc_now_iso
        from supervisor import message_bus
        from ouroboros.notice_receipts import recorded
        from supervisor.state import control_value, load_state, update_state

        state = load_state()
        known, owner_chat = control_value(state, "owner_chat_id")
        if not known or not owner_chat:
            # Display-only backup values never authorize delivery. The Light rule is judged at the first start of
            # this version: an upgraded install with no owner to tell yet (a first state is born with it marked) ran
            # no work under the old rule, so it is marked now and a box it has or gets is never told as news.
            headless_logged = False
            if (not state.get(PROCESSING_PREFERENCE_RETIRED_NOTICE_KEY)
                    and not state.get(PROCESSING_PREFERENCE_RETIRED_HEADLESS_LOGGED_KEY)):
                headless_text = processing_preference_retired_notice(_raw_settings_document(), settings or {}, os.environ)
                if headless_text:
                    log.info("%s", headless_text)
                    headless_logged = True

            def judged(st: dict) -> None:  # the subscription roles' rule too: judged at the same first start
                for marker in (LIGHT_LOCAL_NOTICE_KEY, SUBSCRIPTION_ROLES_NOTICE_KEY):
                    st.setdefault(marker, utc_now_iso())
                if headless_logged:
                    st.setdefault(PROCESSING_PREFERENCE_RETIRED_HEADLESS_LOGGED_KEY, utc_now_iso())

            if known and (headless_logged
                          or not (state.get(LIGHT_LOCAL_NOTICE_KEY) and state.get(SUBSCRIPTION_ROLES_NOTICE_KEY))):
                update_state(judged)  # an unconfirmed state (a recovery, a stale read) leaves them owed
            return
        owner_chat = int(owner_chat)
        owed = []
        if not state.get(OPTIONAL_BOUNDS_NOTICE_KEY):
            text = optional_bounds_notice(optional_bound_facts(_raw_settings_document(), settings or {}), said=True)
            if text:
                owed.append((OPTIONAL_BOUNDS_NOTICE_KEY, text, "optional_bounds_notice"))
        if not state.get(COMMAND_TIMEOUT_NOTICE_KEY):
            text = command_timeout_notice(_raw_settings_document(), settings or {}, said=True)
            if text:
                owed.append((COMMAND_TIMEOUT_NOTICE_KEY, text, "command_timeout_notice"))
        if not state.get(REVIEW_ENFORCEMENT_NOTICE_KEY):
            text = review_enforcement_notice(_raw_settings_document(), os.environ, said=True)
            if text:
                owed.append((REVIEW_ENFORCEMENT_NOTICE_KEY, text, "review_enforcement_notice"))
        if not state.get(PROCESSING_PREFERENCE_RETIRED_NOTICE_KEY):
            text = processing_preference_retired_notice(_raw_settings_document(), settings or {}, os.environ, said=True)
            if text:
                owed.append((PROCESSING_PREFERENCE_RETIRED_NOTICE_KEY, text, "processing_preference_retired_notice"))
        if not state.get(MODEL_CAP_NOTICE_KEY):
            text = model_cap_notice(_raw_settings_document(), settings or {}, said=True)
            if text:
                owed.append((MODEL_CAP_NOTICE_KEY, text, "model_cap_notice"))
        if not state.get(SUBAGENT_CAP_NOTICE_KEY):
            text = subagent_cap_notice(_raw_settings_document(), settings or {}, said=True)
            if text:
                owed.append((SUBAGENT_CAP_NOTICE_KEY, text, "subagent_cap_notice"))
        if not state.get(WAKE_MAX_NOTICE_KEY):
            text = wake_max_notice(_raw_settings_document(), settings or {}, said=True)
            if text:
                owed.append((WAKE_MAX_NOTICE_KEY, text, "wake_max_notice"))
        if not state.get(FILELESS_COVERAGE_NOTICE_KEY):
            text = fileless_coverage_notice(_raw_settings_document(), os.environ, said=True)
            if text:
                owed.append((FILELESS_COVERAGE_NOTICE_KEY, text, "fileless_coverage_notice"))
        if not state.get(LEGACY_MEMORY_NOTICE_KEY) and message_bus.DATA_DIR:
            try:
                text = legacy_memory_notice(legacy_memory_facts(message_bus.DATA_DIR), said=True)
            except Exception:  # an unreadable journal leaves this notice owed, never the others
                log.debug("legacy memory facts unavailable", exc_info=True)
                text = ""
            if text:
                owed.append((LEGACY_MEMORY_NOTICE_KEY, text, "legacy_memory_notice"))
        if not state.get(LIGHT_LOCAL_NOTICE_KEY):  # judged once: an install it does not move is marked unsent
            owed.append((LIGHT_LOCAL_NOTICE_KEY, light_local_notice(settings or {}, said=True), "light_local_box_notice"))
        if not state.get(SUBSCRIPTION_ROLES_NOTICE_KEY):  # judged once, as the Light rule is
            owed.append((SUBSCRIPTION_ROLES_NOTICE_KEY, subscription_roles_notice(_raw_settings_document(), settings or {}, said=True),
                         "subscription_roles_notice"))
        for key, line, system_type in owed:
            # require_write: a chat row that could not be written raises, so the
            # notice stays owed instead of being marked as published.
            if line and not recorded(message_bus.DATA_DIR, owner_chat, system_type):
                text, meta = line
                message_bus.send_with_budget(owner_chat, text, role="system", system_type=system_type,
                                             progress_meta=meta, require_write=True, ensure_record_boundary=True)

            def _mark(st: dict, marker: str = key) -> None:
                st[marker] = utc_now_iso()

            update_state(_mark)
    except Exception:
        log.debug("one-time upgrade notice failed", exc_info=True)
